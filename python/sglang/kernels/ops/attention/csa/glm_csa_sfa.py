"""Adapter for the OpenTileAgent sparse-MLA (SFA) operators.

The operators implement the same attention as ``GlmCsaAttention._attend``:
softmax over a raw KV window plus selected compressed blocks, with an
attention sink.  They read the compressed KV from a paged cache and take the
raw and compressed top-k indices separately, so the caller must split the
unified top-k that :class:`GlmCsaIndexer` returns.

The operator directories live outside the sglang tree.  Set
``SGLANG_GLM_CSA_SFA_DIR`` to the directory containing
``sparsemla_prefill/sfa_native_o.py`` and
``sparsemla_decode/sfa_decode_o.py`` (default:
``/mnt/share/z00890001/codeagent/opentile``).  ``ascend_o_runtime`` must be
installed in the environment.  If the decode import fails, :func:`sfa_available`
returns ``False`` and the caller keeps the eager ``_attend`` path.  The prefill
operator is opt-in via ``SGLANG_GLM_CSA_SFA_PREFILL=1``; when the KV cache is
packed MXFP8 the ``sfa_mx.o`` runtime is the preferred prefill operator,
otherwise prefill falls back to the eager ``_attend`` path.

Packed-MX prefill (``sfa_mx.o``) is the prefill runtime for an MXFP8-packed
compressed cache.  The framework-owned wrapper lives in
:mod:`.glm_csa_sfa_mxfp8` (a sibling module in this package); this adapter only
converts the framework's padded 3-D window into the operator's flat 2-D form at
the call boundary.  The only supported layout is **bf16 raw window + MXFP8
(``uint8``) comp cache**: the raw ``kv_ring`` is never packed, and the packed
comp rows are handed to the operator unconverted (no dequantization).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Union

import torch

from .glm_csa_sfa_decode_mxfp8 import (
    available as _mxfp8_decode_available,
    decode_op as _mxfp8_decode_op,
    run_decode as _mxfp8_decode_run,
)
from .glm_csa_sfa_mxfp8 import (
    available as _mxfp8_prefill_available,
    run_prefill as _mxfp8_prefill_run,
)

_DEFAULT_ROOT = "/workspace/opentile"
# Directory holding the torch-native reference ops (``torch_native_sfa.py`` and
# ``torch_native_sfa_mxfp8.py``) used by the ``native`` implementation.
_DEFAULT_NATIVE_ROOT = "/workspace/glm_ops"

# ``opentile`` (default) uses the OpenTileAgent SFA operators; ``native`` uses
# the torch reference ops (bf16 or MXFP8, picked by the KV dtype); ``eager``
# forces the reference ``GlmCsaAttention._attend`` path.
_SFA_IMPL_ENV = "SGLANG_GLM_CSA_SFA_IMPL"
_SFA_IMPLS = ("opentile", "native", "eager")

# Independent A/B switches for the two packed-MX CCE operators.  Each only
# gates its own operator: turning one off falls back to the previously selected
# implementation for that phase without affecting the other phase.
#   SGLANG_GLM_CSA_SFA_PREFILL_MXFP8   default follows SGLANG_GLM_CSA_SFA_PREFILL
#   SGLANG_GLM_CSA_SFA_DECODE_MXFP8    default on when the decode object resolves
_PREFILL_MXFP8_ENV = "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8"
_DECODE_MXFP8_ENV = "SGLANG_GLM_CSA_SFA_DECODE_MXFP8"


def _env_toggle(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return default


def _mxfp8_decode_enabled() -> bool:
    """Whether the packed-MX decode operator may be selected."""
    return _env_toggle(_DECODE_MXFP8_ENV, True) and _mxfp8_decode_available()


def _sfa_impl() -> str:
    """Selected SFA implementation from ``SGLANG_GLM_CSA_SFA_IMPL``."""
    impl = os.environ.get(_SFA_IMPL_ENV, "").strip().lower() or "opentile"
    if impl not in _SFA_IMPLS:
        print(
            f"GLM-CSA: unknown {_SFA_IMPL_ENV}={impl!r}; expected one of "
            f"{_SFA_IMPLS}, falling back to 'opentile'"
        )
        return "opentile"
    return impl


def _load_native_ops():
    """Import the torch-native ``sfa_native`` ops, or ``(None, None)``.

    Returns ``(bf16_op, mxfp8_op)``.  The bf16 op has the ten-argument sglang
    signature; the MXFP8 op takes the same arguments plus ``mx_block``.
    """
    root = Path(os.environ.get("SGLANG_GLM_CSA_SFA_NATIVE_DIR", _DEFAULT_NATIVE_ROOT))
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    bf16 = None
    mxfp8 = None
    try:
        from torch_native_sfa import sfa_native as bf16  # noqa: F401
    except Exception:
        bf16 = None
    try:
        from torch_native_sfa_mxfp8 import sfa_native_mxfp8 as mxfp8  # noqa: F401
    except Exception:
        mxfp8 = None
    return bf16, mxfp8


def _load_ops():
    """Import the prefill/decode entry points, or ``(None, None)``."""
    root = Path(os.environ.get("SGLANG_GLM_CSA_SFA_DIR", _DEFAULT_ROOT))
    for sub in ("sparsemla_prefill", "sparsemla_decode"):
        path = root / sub
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    prefill = None
    decode = None
    try:
        # Newer opentile decode exposes ``sfa`` with optional sink + LSE;
        # older builds only have ``sfa_native`` (mandatory sink, no LSE).
        from sfa_decode_o import sfa as decode  # noqa: F401
    except Exception:
        try:
            from sfa_decode_o import sfa_native as decode  # noqa: F401
        except Exception:
            decode = None
    try:
        from sfa_native_o import sfa_native as prefill  # noqa: F401
    except Exception:
        prefill = None
    return prefill, decode


def _load_opentile_mxfp8():
    """Load the MXFP8 fused SFA CCE library once; return the op or ``None``
    plus a reason.

    The ``.so`` path comes from ``SGLANG_GLM_CSA_MXFP8_SO``.  On success the op
    is registered as ``torch.ops.cce.mxfp8_sparse_flash_attention_tnd`` and
    returns ``(out, lse)``.
    """
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None, "not an NPU build"

    path = os.environ.get("SGLANG_GLM_CSA_MXFP8_SO", "").strip()
    if not path:
        return None, "SGLANG_GLM_CSA_MXFP8_SO is not set"
    if not os.path.isfile(path):
        return None, f"{path} not found"
    try:
        torch.ops.load_library(path)
    except Exception as exc:  # pragma: no cover - depends on the build
        return None, f"failed to load {path}: {exc}"
    if hasattr(torch.ops, "cce") and hasattr(
        torch.ops.cce, "mxfp8_sparse_flash_attention_tnd"
    ):
        return torch.ops.cce.mxfp8_sparse_flash_attention_tnd, None
    return None, f"{path} did not register torch.ops.cce.mxfp8_sparse_flash_attention_tnd"


_PREFILL, _DECODE = _load_ops()
_NATIVE_BF16, _NATIVE_MXFP8 = _load_native_ops()
_OPENTILE_MXFP8, _OPENTILE_MXFP8_REASON = _load_opentile_mxfp8()

# One-shot trace so a run confirms the packed MXFP8 fused op is actually used
# instead of the bf16 / native fallbacks.  Printed once per process.
_MXFP8_FUSED_LOGGED = False


def _opentile_mxfp8_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                             blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                             decode=False):
    """Adapt the OpenTileAgent MXFP8 fused op to the sglang call convention.

    Two differences from the sglang contract: the op requires a 3-D
    ``comp_cache`` ``[num_pages, page_size, row]`` (the pool view is 4-D
    ``[M, 1, 1, row]``), and it returns ``(out, lse)`` while callers expect a
    single ``out``.  With ``page_size == 1`` the op's ``comp_idx // page_size``
    equals the pool's block id, so the index semantics match unchanged.
    """
    if _OPENTILE_MXFP8 is None:
        raise RuntimeError(
            f"opentile MXFP8 SFA op unavailable: {_OPENTILE_MXFP8_REASON}. "
            "For packed-MX KV set SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR (or "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR) to the directory holding "
            "sfa_decode_o.py + sfa_decode.o"
        )
    if comp_cache.dim() == 4:
        comp_cache = comp_cache.squeeze(-2)
    # The fused op rejects any ``requires_grad`` input ("forward-only").  This
    # path is not wrapped in ``no_grad`` (it runs under graph capture), so the
    # tensors derived from nn.Parameters still track grad; detach them all at
    # the boundary.
    out, _lse = _OPENTILE_MXFP8(
        q.detach(), cu_seqlens, req_indices, raw_window.detach(),
        comp_cache, blk_table, raw_idx, comp_idx, float(softmax_scale),
        None if attn_sink is None else attn_sink.detach(), 32,
    )
    return out


def _native_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                     blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                     decode=False):
    """torch-native entry: pick bf16 or MXFP8 by the comp-cache dtype.

    ``comp_cache.dtype == uint8`` means the pool stored packed MXFP8 rows; any
    other dtype is the bf16 path.  The raw window is bf16 either way.  This
    mirrors the pool's dtype-as-contract dispatch, so callers pass the tensors
    unchanged.  ``decode`` is forwarded so the loaded ops can serve the two
    modes with different kernels.
    """
    if comp_cache.dtype == torch.uint8:
        if _NATIVE_MXFP8 is None:
            raise RuntimeError(
                "native SFA: packed MXFP8 KV needs torch_native_sfa_mxfp8; "
                "set SGLANG_GLM_CSA_SFA_NATIVE_DIR to the glm_ops directory"
            )
        return _NATIVE_MXFP8(
            q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
            raw_idx, comp_idx, float(softmax_scale), attn_sink,
            decode=decode,
        )
    if _NATIVE_BF16 is None:
        raise RuntimeError(
            "native SFA: torch_native_sfa unavailable; set "
            "SGLANG_GLM_CSA_SFA_NATIVE_DIR to the glm_ops directory"
        )
    return _NATIVE_BF16(
        q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
        raw_idx, comp_idx, float(softmax_scale), attn_sink,
        decode=decode,
    )


def _prefill_mxfp8_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                            blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                            decode=False, cache=None, raw_idx_global=False):
    """MXFP8 prefill entry: flatten the 3-D window and globalize raw_idx.

    The operator's contract is **bf16 raw window + MXFP8-packed comp cache**
    (``uint8`` rows of ``528`` bytes).  ``run_sfa`` builds one padded
    ``[batch, raw_width, D]`` bf16 window per layer, while the operator takes the
    flat 2-D form with global row ids, so this is a zero-copy ``reshape`` plus an
    index shift by the request base; ``-1`` padding is preserved.  When
    ``update_prefill`` already built the global ``sfa_raw_idx_flat``
    (``raw_idx_global``) the shift is skipped.

    The raw window is bf16 even though the comp cache is packed: only the
    compressed *cache* is MXFP8 (see ``_raw_ring`` / ``write_raw_kv_ring``).
    This path is prefill-only: decode uses the decode operator.
    """
    if not _mxfp8_prefill_available():
        raise RuntimeError(
            "packed-MX prefill SFA unavailable; set "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR (or "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_SO) and enable "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1 (or the legacy "
            "SGLANG_GLM_CSA_SFA_PREFILL=1)"
        )
    if decode:
        raise RuntimeError("packed-MX prefill SFA cannot serve decode")
    if raw_window.dtype != torch.bfloat16:
        raise RuntimeError(
            "packed-MX prefill SFA needs a bf16 raw window (the comp cache is "
            f"the packed side); got raw={raw_window.dtype}"
        )
    if comp_cache.dtype != torch.uint8:
        raise RuntimeError(
            "packed-MX prefill SFA needs a uint8 packed comp cache; "
            f"got comp={comp_cache.dtype}"
        )
    if raw_window.dim() == 3:
        batch, raw_width, row_width = raw_window.shape
        raw_window = raw_window.reshape(batch * raw_width, row_width)
        if not raw_idx_global:
            shift = req_indices.to(torch.int32)[:, None] * raw_width
            raw_idx = torch.where(raw_idx >= 0, raw_idx + shift, raw_idx)
    elif raw_window.dim() != 2:
        raise ValueError(
            f"raw_window must be [batch, W, row] or [T_kv, row], got {raw_window.dim()}-D"
        )
    return _mxfp8_prefill_run(
        q, req_indices, raw_window, comp_cache, blk_table,
        raw_idx, comp_idx, float(softmax_scale), attn_sink, cache=cache,
    )


def _decode_mxfp8_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                           blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                           decode=True):
    """MXFP8 decode entry: pass the framework tensors straight through.

    The operator takes the padded 3-D bf16 window ``[T, W, D]``, the packed
    ``uint8`` comp cache, the per-token block table and request-local
    ``raw_idx``, which is exactly what the graph path and ``run_sfa`` build.
    ``decode`` is accepted only so the generic dispatcher can share one
    signature; the operator has no such kwarg.
    """
    if not decode:
        raise RuntimeError("packed-MX decode SFA cannot serve prefill")
    return _mxfp8_decode_run(
        q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
        raw_idx, comp_idx, float(softmax_scale), attn_sink,
    )


def sfa_available() -> bool:
    """Whether the selected decode SFA implementation is usable.

    The decode operator is the one used for token generation; prefill is
    optional (the eager ``_attend`` path covers it).  ``native`` needs the
    torch-native bf16 op (the MXFP8 op is only required when the KV is packed).
    ``opentile`` falls back to the MXFP8 fused op when the KV is packed and the
    bf16 decode op is absent.
    """
    impl = _sfa_impl()
    if impl == "eager":
        return False
    # The framework-owned packed-MX decode op is independent of the legacy
    # bf16 op; a packed-only install must not be reported unavailable.
    if _mxfp8_decode_enabled():
        return True
    if impl == "native":
        return _NATIVE_BF16 is not None
    return _DECODE is not None or _OPENTILE_MXFP8 is not None


def sfa_lse_available() -> bool:
    """Whether the decode op supports ``attn_sink=None`` + ``return_lse=True``.

    The DCP partial needs the sink-free output and the local LSE so the ranks
    can merge with one sink term.  Older opentile builds expose only
    ``sfa_native`` (mandatory sink, no LSE), which cannot serve the DCP path.
    """
    if _sfa_impl() == "eager":
        return False
    if _DECODE is None:
        return False
    import inspect

    try:
        params = inspect.signature(_DECODE).parameters
    except (TypeError, ValueError):
        return False
    return "attn_sink" in params and "return_lse" in params


def sfa_dcp_ready() -> bool:
    """The single gate for every DCP decode path.

    DCP decode is only supported on the fused SFA operator: it needs a
    sink-free partial plus the local natural-log LSE to merge across ranks.
    Every place that decides whether to take a DCP path uses this predicate, so
    the graph-path gate (``forward``), the per-forward metadata prep
    (``prepare_graph_metadata``) and the partial call itself can never disagree.
    """
    return sfa_lse_available()


def require_sfa_dcp(reason: str = "") -> None:
    """Raise a diagnostic error when the fused SFA op cannot serve DCP."""
    detail = f" ({reason})" if reason else ""
    raise RuntimeError(
        "GLM-CSA's DCP decode requires the fused SFA decode operator with "
        "attn_sink=None + return_lse=True" + detail + ". Installed build does "
        "not provide it; install a matching opentile (sparsemla_decode) build, "
        "avoid SGLANG_GLM_CSA_SFA_IMPL=eager, or disable --dcp-size."
    )


def sfa_partial_op(
    q: torch.Tensor,
    cu_seqlens: torch.Tensor,
    req_indices: torch.Tensor,
    raw_window: torch.Tensor,
    comp_cache: torch.Tensor,
    blk_table: torch.Tensor,
    raw_idx: torch.Tensor,
    comp_idx: torch.Tensor,
    softmax_scale: float,
):
    """Sink-free SFA partial: returns ``(out, lse)`` excluding the sink."""
    op = _DECODE
    if op is None or not sfa_lse_available():
        raise RuntimeError("SFA decode op does not support LSE / optional sink")
    return op(
        q,
        cu_seqlens,
        req_indices,
        raw_window,
        comp_cache,
        blk_table,
        raw_idx,
        comp_idx,
        float(softmax_scale),
        attn_sink=None,
        return_lse=True,
    )


def _prefill_opted_in() -> bool:
    return os.environ.get("SGLANG_GLM_CSA_SFA_PREFILL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _prefill_mxfp8_enabled() -> bool:
    """Whether the packed-MX prefill CCE operator may be selected.

    Defaults to the legacy ``SGLANG_GLM_CSA_SFA_PREFILL`` opt-in; the dedicated
    switch overrides it so prefill and decode can be A/B'd independently.
    """
    return _env_toggle(_PREFILL_MXFP8_ENV, _prefill_opted_in())


def sfa_prefill_mxfp8_available() -> bool:
    """Whether a packed-MX prefill operator is usable.

    Prefers the framework-owned ``sfa_mx.o`` runtime; the ``native``
    implementation's MXFP8 op is accepted as a fallback.  Independent of decode
    availability.  ``SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=0`` disables only the CCE
    operator, leaving the native fallback unchanged.
    """
    if _sfa_impl() == "eager":
        return False
    if _prefill_mxfp8_enabled() and _mxfp8_prefill_available():
        return True
    if not _prefill_opted_in():
        return False
    return _sfa_impl() == "native" and _NATIVE_MXFP8 is not None


def sfa_prefill_available() -> bool:
    """Whether the prefill SFA operator may serve prefill.

    The prefill operator is opt-in: on the trimmed g123 model it is 2x slower
    than the eager ``_attend`` path for 1k prompts and 11-17x slower for
    8k-16k prompts, while the eager path is itself 1.5-3x faster than the
    pre-SFA baseline.  Set ``SGLANG_GLM_CSA_SFA_PREFILL=1`` to enable it once
    the kernel is fast enough.
    """
    if not _prefill_opted_in() or _sfa_impl() == "eager":
        return False
    return (_PREFILL is not None or _NATIVE_BF16 is not None) and sfa_available()


def _cat_pad(tensors: Sequence[torch.Tensor], width: int, device) -> torch.Tensor:
    """Concatenate ``[L_i, k_i]`` index tensors, right-padding to ``width``."""
    if not tensors:
        return torch.empty((0, width), dtype=torch.int32, device=device)
    rows = []
    for t in tensors:
        if t.shape[1] < width:
            pad = torch.full(
                (t.shape[0], width - t.shape[1]),
                -1,
                dtype=t.dtype,
                device=device,
            )
            t = torch.cat([t, pad], dim=1)
        rows.append(t)
    return torch.cat(rows, dim=0).to(torch.int32)


def run_sfa(
    *,
    q: torch.Tensor,
    raw_windows: Union[torch.Tensor, Sequence[torch.Tensor]],
    comp_cache: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    raw_indices: Union[torch.Tensor, Sequence[torch.Tensor]],
    comp_indices: Union[torch.Tensor, Sequence[torch.Tensor]],
    lens: Sequence[int],
    softmax_scale: float,
    attn_sink: torch.Tensor,
    decode: bool,
    lens_t: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
    bufs: Optional[dict] = None,
    raw_idx_t: Optional[torch.Tensor] = None,
    blk_table_t: Optional[torch.Tensor] = None,
    raw_idx_global: bool = False,
) -> torch.Tensor:
    """Run the SFA operator over one batch.

    ``q``:             ``[T, H, D]`` bf16, already normed and RoPE-free.
    ``raw_windows``:   either a pre-padded ``[batch, slab_rows, D]`` 3-D tensor
                       (prefill path -- used directly, no copy) or a sequence of
                       per-request ``[slab_i, D]`` 2-D tensors (decode / verify
                       -- padded into a ``[batch, slab_rows, D]`` buffer).
    ``comp_cache``:    ``[num_blocks, 1, 1, D]`` bf16, or ``[.., D + D/mx_block]``
                       ``uint8`` when ``--kv-cache-dtype mxfp8`` -- the pool's
                       ``comp_cache_view`` passed through unchanged.
    ``block_tables``:  one ``[nblk_i]`` int tensor per request, each entry the
                       compressed block id (``block_end_slot // ratio``).
    ``raw_indices``:   one ``[L_i, raw_topk]`` int tensor per request, rows into
                       that request's raw slab, ``-1`` padded.
    ``comp_indices``:  one ``[L_i, comp_topk]`` int tensor per request, local
                       block ids (0..nblk_i-1), ``-1`` padded.
    ``lens``:          query rows per request, in ``q`` order.
    ``attn_sink``:     ``[H]`` fp32.
    ``decode``:        pick the decode operator (one token per request) or the
                       prefill operator (variable-length rows).
    """
    impl = _sfa_impl()
    # Single supported layout: the raw window is **bf16** ``[..., D]`` rows and
    # the compressed cache is the pool's encoding (bf16, or ``uint8`` packed
    # when ``--kv-cache-dtype mxfp8``).  Only the compressed cache is packed;
    # the raw window never is (see ``_raw_ring`` / ``write_raw_kv_ring``).  The
    # operators consume whichever comp encoding they are given -- the packed-MX
    # runtime takes ``uint8`` rows directly, so nothing is dequantized here.
    # Packed-MX prefill has its own runtime (prefill-only).  Decode stays on the
    # existing decode operator, so this branch is gated on ``not decode``.
    packed_prefill = (
        not decode
        and comp_cache.dtype == torch.uint8
        and _prefill_mxfp8_enabled()
        and _mxfp8_prefill_available()
        and impl != "eager"
    )
    # Packed-MX decode has its own framework-owned runtime (sfa_decode.o).  It
    # already accepts the framework's padded 3-D window, so it takes precedence
    # over the legacy opentile fused op and the torch-native reference.
    packed_decode = (
        decode
        and comp_cache.dtype == torch.uint8
        and impl != "eager"
        and _mxfp8_decode_enabled()
    )
    # ``decode`` is a keyword on the dispatch wrappers (they use it to pick a
    # kernel / select a runtime) but NOT on the bare ``sfa_native`` ops the
    # wrappers stand in for: both bare prefill and decode ops are already
    # mode-selected and take the ten positional arguments only.  Passing
    # ``decode`` to a bare op raises ``unexpected keyword argument`` on the
    # shipped operator, so ``pass_decode`` marks whether ``op`` is a wrapper.
    pass_decode = False
    if packed_prefill:
        op = _prefill_mxfp8_dispatch
        pass_decode = True
    elif packed_decode:
        op = _decode_mxfp8_dispatch
        pass_decode = True
    elif impl == "native":
        op = _native_dispatch
        pass_decode = True
    elif impl == "opentile" and decode and comp_cache.dtype == torch.uint8:
        # Packed MXFP8 KV (decode only): use the MXFP8 fused op (adapted to the
        # sglang call convention).  The prefill op keeps its own path.
        op = _opentile_mxfp8_dispatch
        pass_decode = True
    else:
        op = _DECODE if decode else _PREFILL
    if op is None:
        raise RuntimeError(
            "SFA operators are unavailable; install ascend_o_runtime and point "
            "SGLANG_GLM_CSA_SFA_DIR at the OpenTileAgent directory (or set "
            "SGLANG_GLM_CSA_SFA_IMPL=native + SGLANG_GLM_CSA_SFA_NATIVE_DIR)"
        )
    if not decode and comp_cache.dtype == torch.uint8 and op is _PREFILL:
        raise RuntimeError(
            "packed-MX prefill needs the sfa_mx.o runtime; set "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR (or "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_SO) and enable "
            "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1 (or the legacy "
            "SGLANG_GLM_CSA_SFA_PREFILL=1)"
        )

    device = q.device
    batch = len(lens)
    if batch == 0:
        return q.new_zeros(q.shape)
    # When the pre-built tensors are given (``raw_idx_t`` / ``blk_table_t`` /
    # ``lens_t``), the per-request lists are ignored, so skip the length check.
    if not (
        raw_idx_t is not None
        and blk_table_t is not None
        and lens_t is not None
    ):
        _nw = (
            raw_windows.shape[0]
            if isinstance(raw_windows, torch.Tensor)
            else len(raw_windows)
        )
        _bt = (
            block_tables.shape[0]
            if isinstance(block_tables, torch.Tensor)
            else len(block_tables)
        )
        _ri = (
            raw_indices.shape[0]
            if isinstance(raw_indices, torch.Tensor)
            else len(raw_indices)
        )
        _ci = (
            comp_indices.shape[0]
            if isinstance(comp_indices, torch.Tensor)
            else len(comp_indices)
        )
        if not (_nw == _bt == _ri == _ci == batch):
            raise ValueError(
                "SFA per-request inputs must all have one entry per request"
            )

    head_dim = q.shape[2]
    # ``raw_windows`` arrives in one of two forms:
    #   * a pre-padded ``[batch, slab_rows, D]`` 3-D tensor (prefill path from
    #     ``_prefill_raw_slab``) -- use it directly, no alloc / copy;
    #   * a sequence of per-request ``[slab_i, D]`` 2-D tensors (decode / verify
    #     ring slabs) -- pad into a ``[batch, slab_rows, D]`` buffer below.
    # The operator always consumes the padded 3-D layout, so the pre-padded
    # form skips a redundant allocation + per-request copy.
    if isinstance(raw_windows, torch.Tensor) and raw_windows.ndim == 3:
        raw_window = raw_windows
    else:
        slab_rows = max((t.shape[0] for t in raw_windows), default=0)
        slab_rows = max(slab_rows, 1)
        # The raw window is always bf16 ``head_dim`` rows: neither the compressor
        # ring nor the SFA pack it, even when the compressed *cache* is MXFP8.
        raw_row_dtype = torch.bfloat16
        raw_row_width = head_dim
        # Reuse the caller's per-forward scratch buffers when given: the batch /
        # window shape is layer independent, so every CSA layer would otherwise
        # allocate and zero the same two tensors again.  Padding rows are never
        # read (the indices point only at valid rows), but they are zeroed so a
        # stale row can never leak into a later forward.
        raw_shape = (batch, slab_rows, raw_row_width)
        if bufs is not None:
            raw_key = ("raw", raw_shape, raw_row_dtype)
            raw_window = bufs.get(raw_key)
            if raw_window is None:
                raw_window = torch.zeros(
                    raw_shape, dtype=raw_row_dtype, device=device
                )
                bufs[raw_key] = raw_window
            else:
                raw_window.zero_()
        else:
            raw_window = torch.zeros(
                raw_shape, dtype=raw_row_dtype, device=device
            )
        # Prefill hands every request the *same* ``[chunk ; ring]`` slab, so
        # broadcast it in a single copy instead of B identical copies.
        shared = bool(raw_windows) and all(t is raw_windows[0] for t in raw_windows)
        if shared:
            raw_window[:] = raw_windows[0]
        else:
            for i, t in enumerate(raw_windows):
                n = t.shape[0]
                if n:
                    raw_window[i, :n] = t

    if blk_table_t is not None:
        # Prebuilt once per forward by ``update_prefill`` (layer independent).
        blk_table = blk_table_t
    else:
        max_blocks = max((t.numel() for t in block_tables), default=0)
        max_blocks = max(max_blocks, 1)
        blk_shape = (batch, max_blocks)
        if bufs is not None:
            blk_key = ("blk", blk_shape)
            blk_table = bufs.get(blk_key)
            if blk_table is None:
                blk_table = torch.zeros(
                    blk_shape, dtype=torch.int32, device=device
                )
                bufs[blk_key] = blk_table
            else:
                # Padded block ids are never referenced (``comp_idx`` stays
                # below ``nblk``), so the same buffer can be reused.
                blk_table.zero_()
        else:
            blk_table = torch.zeros(
                blk_shape, dtype=torch.int32, device=device
            )
        for i, t in enumerate(block_tables):
            if t.numel():
                blk_table[i, : t.numel()] = t.to(torch.int32)

    # ``comp_indices`` may arrive as a single pre-concatenated ``[T, k]`` 2-D
    # tensor (prefill path from ``_eager_batched_indexer``) or as a sequence of
    # per-request ``[L_i, k_i]`` tensors (decode / verify).  The single-tensor
    # form skips the cat/pad.
    if isinstance(comp_indices, torch.Tensor) and comp_indices.ndim == 2:
        comp_idx = comp_indices.to(torch.int32)
    else:
        comp_topk = max((t.shape[1] for t in comp_indices), default=1)
        comp_idx = _cat_pad(comp_indices, comp_topk, device)
    if raw_idx_t is not None:
        # Prebuilt once per forward (layer independent).  ``raw_idx_global``
        # says whether it is already shifted into the flat 2-D window.
        raw_idx = raw_idx_t
    else:
        raw_topk = max((t.shape[1] for t in raw_indices), default=1)
        raw_idx = _cat_pad(raw_indices, raw_topk, device)

    # The caller (``GlmCsaMetadata.update_prefill``) already built these once
    # per forward; rebuilding them here costs a synchronous host->device copy
    # per CSA layer (the trace's 40 ms ``aclrtSynchronizeStream``).
    #
    # That prebuilt path only exists for *prefill* (``update_prefill``); decode
    # and target-verify build their metadata in ``GlmCsaMetadata.update``, which
    # has no ``sfa_lens_t``, so they land here on every CSA layer.  A
    # ``torch.tensor(list(lens))`` is a host->device copy, which ACL rejects
    # inside a captured graph (``aclrtMemcpy`` 107030 / "operation not permitted
    # when a stream is capturing"), and the decode / verify graph is captured
    # around the model forward.  Those two modes carry one fixed row count per
    # entry (1 for decode, ``dn`` for target-verify), so build it from a
    # constant instead -- no host->device transfer.
    if lens_t is None:
        if decode and len(set(lens)) <= 1:
            lens_t = torch.full(
                (batch,),
                int(lens[0]) if batch else 1,
                dtype=torch.int32,
                device=device,
            )
        else:
            lens_t = torch.tensor(list(lens), dtype=torch.int32, device=device)
    if cu_seqlens is None:
        cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = torch.cumsum(lens_t, dim=0)
    if req_indices is None:
        # A tensor ``repeats`` makes ``repeat_interleave`` size its output from a
        # device value, which torch_npu reads back with ``LocalScalarDenseNpu``
        # (a synchronising sync ACL rejects mid-capture: 107027 "stream is
        # captured").  Decode / target-verify carry one uniform row count, so use
        # the scalar form -- its output shape is host-computable and it stays
        # capture-safe.  Prefill's ragged counts keep the tensor form (never
        # captured).
        if decode and len(set(lens)) <= 1:
            req_indices = torch.repeat_interleave(
                torch.arange(batch, dtype=torch.int32, device=device),
                int(lens[0]) if batch else 1,
            )
        else:
            req_indices = torch.repeat_interleave(
                torch.arange(batch, dtype=torch.int32, device=device), lens_t
            )

    # ``decode`` rides along as a keyword only for the dispatch wrappers, which
    # use it to tell the two callers apart from the arguments alone (after the
    # padding above both arrive as a 3-D ``[batch, W, width]`` raw window, so
    # the rank no longer identifies the mode).  The bare ``sfa_native`` ops are
    # already mode-selected and take the ten positional arguments only (see
    # ``pass_decode`` above), so they get no keyword.
    args = (
        q.contiguous(),
        cu_seqlens,
        req_indices,
        raw_window.contiguous(),
        comp_cache.contiguous(),
        blk_table,
        raw_idx,
        comp_idx,
        float(softmax_scale),
        attn_sink.to(torch.float32).reshape(-1).contiguous(),
    )
    if not pass_decode:
        return op(*args)
    kwargs = {"decode": decode}
    if op is _prefill_mxfp8_dispatch:
        # Reuse meta/scale/out across the ~40 CSA layers of this forward, and
        # tell the dispatcher whether raw_idx is already global.
        kwargs["cache"] = bufs
        kwargs["raw_idx_global"] = raw_idx_global
    return op(*args, **kwargs)


def localize_dcp_comp_indices(
    comp_idx: torch.Tensor,
    comp_blocks: torch.Tensor,
    blocks_per_page: int,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Keep only the compressed blocks this DCP rank owns; ``-1`` otherwise.

    ``comp_idx``: ``[L, K]`` local ids into ``comp_blocks`` (``-1`` padding).
    ``comp_blocks``: ``[N]`` global compressed block ids for the request.
    """
    if dcp_size == 1:
        return comp_idx
    if comp_blocks.numel() == 0:
        return torch.full_like(comp_idx, -1)
    from sglang.srt.layers.dcp.layout import dcp_block_is_local

    local = dcp_block_is_local(comp_blocks, blocks_per_page, dcp_size, dcp_rank)
    keep = local[comp_idx.clamp(min=0).long()]
    return torch.where(
        (comp_idx >= 0) & keep, comp_idx, torch.full_like(comp_idx, -1)
    )


def dcp_merge_sfa(
    out_r: torch.Tensor,
    lse_r: torch.Tensor,
    sink: torch.Tensor,
    group,
) -> torch.Tensor:
    """Sink-aware DCP merge via ``cp_lse_ag_out_rs_mla_npu``.

    One all-to-all of ``(out, lse)`` plus a fused Triton LSE merge with the
    sink folded in.  A rank that owns none of the global top-k contributes an
    exact empty partial (see :func:`mask_empty_partial`), so it adds no weight.

    ``sglang.srt.layers.dcp.comm`` imports this package's
    ``glm_csa_dcp_remap`` at module scope, so importing ``comm`` here at module
    scope would close a cycle back into ``csa/__init__.py``.  Resolve it inside
    the call instead: by the time a merge actually runs, ``comm`` is fully
    initialised.
    """
    from sglang.srt.layers.dcp.comm import cp_lse_ag_out_rs_mla_npu

    return cp_lse_ag_out_rs_mla_npu(out_r, lse_r, group, attn_sink=sink)


__all__ = [
    "sfa_available",
    "sfa_lse_available",
    "sfa_dcp_ready",
    "require_sfa_dcp",
    "sfa_partial_op",
    "sfa_prefill_available",
    "sfa_prefill_mxfp8_available",
    "run_sfa",
    "sfa_decode_op",
    "localize_dcp_comp_indices",
    "dcp_merge_sfa",
]


def _opentile_decode_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                              blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                              decode=False):
    """Decode-side opentile dispatch: MXFP8 fused op for packed KV, else bf16.

    The graph path selects the operator once but the comp-cache dtype is only
    known at call time, so this wrapper picks the implementation per call.  The
    raw window is bf16 in both cases.
    """
    if comp_cache.dtype == torch.uint8:
        return _opentile_mxfp8_dispatch(
            q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
            raw_idx, comp_idx, softmax_scale, attn_sink,
        )
    if _DECODE is None:
        raise RuntimeError(
            "opentile bf16 decode SFA op unavailable; set SGLANG_GLM_CSA_SFA_DIR"
        )
    return _DECODE(
        q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
        raw_idx, comp_idx, softmax_scale, attn_sink,
    )


def _decode_dispatch(q, cu_seqlens, req_indices, raw_window, comp_cache,
                     blk_table, raw_idx, comp_idx, softmax_scale, attn_sink,
                     decode=True):
    """Dtype-aware decode entry used by the graph path.

    A packed ``uint8`` comp cache goes to the framework-owned ``sfa_decode.o``
    runtime; a bf16 comp cache keeps the selected legacy implementation
    (torch-native or opentile).  The raw window is bf16 in both cases, so no
    dequantization happens here.  ``decode`` is forwarded only to the
    implementations that take it; the packed-MX operator has no such kwarg.
    """
    if comp_cache.dtype == torch.uint8 and _mxfp8_decode_enabled():
        return _decode_mxfp8_dispatch(
            q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
            raw_idx, comp_idx, softmax_scale, attn_sink,
        )
    if _sfa_impl() == "native":
        return _native_dispatch(
            q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
            raw_idx, comp_idx, softmax_scale, attn_sink, decode=decode,
        )
    return _opentile_decode_dispatch(
        q, cu_seqlens, req_indices, raw_window, comp_cache, blk_table,
        raw_idx, comp_idx, softmax_scale, attn_sink,
    )


def sfa_decode_op():
    """The raw decode operator callable, or ``None``.

    The graph-safe decode path calls this directly with pre-assembled batched
    tensors, bypassing :func:`run_sfa`'s per-request python padding loop.
    Returns the torch-native dispatcher under ``SGLANG_GLM_CSA_SFA_IMPL=native``;
    under ``opentile`` it returns a dtype-aware dispatcher that routes a packed
    MXFP8 comp cache to the fused MXFP8 op.  When the framework-owned packed-MX
    decode runtime is configured it is preferred for uint8 comp KV.  The raw
    window is bf16 in every case.
    """
    impl = _sfa_impl()
    if impl == "eager":
        return None
    if _mxfp8_decode_enabled():
        return _decode_dispatch
    if impl == "native":
        return _native_dispatch if _NATIVE_BF16 is not None else None
    if _DECODE is None and _OPENTILE_MXFP8 is None:
        return None
    return _opentile_decode_dispatch


# Startup capability print, after every predicate is defined so the effective
# (toggle-aware) state is visible.  ``on``/``off`` separates "switch disabled"
# from "not installed".
print(
    f"GLM-CSA SFA: impl={_sfa_impl()} "
    f"bf16_decode={'ok' if _DECODE is not None else 'none'} "
    f"prefill={'ok' if _PREFILL is not None else 'none'} "
    f"prefill_mxfp8={'on' if sfa_prefill_mxfp8_available() else 'off'} "
    f"(switch={_env_toggle(_PREFILL_MXFP8_ENV, _prefill_opted_in())}) "
    f"decode_mxfp8={'on' if _mxfp8_decode_enabled() else 'off'} "
    f"(switch={_env_toggle(_DECODE_MXFP8_ENV, True)}) "
    f"native_bf16={'ok' if _NATIVE_BF16 is not None else 'none'} "
    f"native_mxfp8={'ok' if _NATIVE_MXFP8 is not None else 'none'} "
    f"fused_mxfp8={'ok' if _OPENTILE_MXFP8 is not None else _OPENTILE_MXFP8_REASON}",
    flush=True,
)
