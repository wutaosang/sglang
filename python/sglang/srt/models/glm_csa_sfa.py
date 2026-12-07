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
operator is opt-in via ``SGLANG_GLM_CSA_SFA_PREFILL=1``; by default prefill
uses the eager ``_attend`` path, which is much faster on the current kernel.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import torch

_DEFAULT_ROOT = "/mnt/share/z00890001/codeagent/opentile"

# ``opentile`` (default) uses the OpenTileAgent SFA operators; ``eager`` forces
# the reference ``GlmCsaAttention._attend`` path.
_SFA_IMPL_ENV = "SGLANG_GLM_CSA_SFA_IMPL"
_SFA_IMPLS = ("opentile", "eager")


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
        from sfa_decode_o import sfa_native as decode  # noqa: F401
    except Exception:
        decode = None
    try:
        from sfa_native_o import sfa_native as prefill  # noqa: F401
    except Exception:
        prefill = None
    return prefill, decode


_PREFILL, _DECODE = _load_ops()


def sfa_available() -> bool:
    """Whether the decode SFA operator imported successfully.

    The decode operator is the one used for token generation; prefill is
    optional (the eager ``_attend`` path covers it).
    """
    if _sfa_impl() == "eager":
        return False
    return _DECODE is not None


def sfa_prefill_available() -> bool:
    """Whether the prefill SFA operator may serve prefill.

    The prefill operator is opt-in: on the trimmed g123 model it is 2x slower
    than the eager ``_attend`` path for 1k prompts and 11-17x slower for
    8k-16k prompts, while the eager path is itself 1.5-3x faster than the
    pre-SFA baseline.  Set ``SGLANG_GLM_CSA_SFA_PREFILL=1`` to enable it once
    the kernel is fast enough.
    """
    if os.environ.get("SGLANG_GLM_CSA_SFA_PREFILL", "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    return _PREFILL is not None and sfa_available()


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
    raw_windows: Sequence[torch.Tensor],
    comp_cache: torch.Tensor,
    block_tables: Sequence[torch.Tensor],
    raw_indices: Sequence[torch.Tensor],
    comp_indices: Sequence[torch.Tensor],
    lens: Sequence[int],
    softmax_scale: float,
    attn_sink: torch.Tensor,
    decode: bool,
) -> torch.Tensor:
    """Run the SFA operator over one batch.

    ``q``:             ``[T, H, D]`` bf16, already normed and RoPE-free.
    ``raw_windows``:   one ``[raw_len_i, D]`` bf16 tensor per request (the
                       normalised raw-window KV).
    ``comp_cache``:    ``[num_blocks, 1, 1, D]`` bf16, the pool's
                       ``comp_cache_view``.
    ``block_tables``:  one ``[nblk_i]`` int tensor per request, each entry the
                       compressed block id (``block_end_slot // ratio``).
    ``raw_indices``:   one ``[L_i, raw_topk]`` int tensor per request, local
                       indices into that request's raw window, ``-1`` padded.
    ``comp_indices``:  one ``[L_i, comp_topk]`` int tensor per request, local
                       block ids (0..nblk_i-1), ``-1`` padded.
    ``lens``:          query rows per request, in ``q`` order.
    ``attn_sink``:     ``[H]`` fp32.
    ``decode``:        pick the decode operator (one token per request) or the
                       prefill operator (variable-length rows).
    """
    op = _DECODE if decode else _PREFILL
    if op is None:
        raise RuntimeError(
            "SFA operators are unavailable; install ascend_o_runtime and point "
            "SGLANG_GLM_CSA_SFA_DIR at the OpenTileAgent directory"
        )

    device = q.device
    batch = len(lens)
    if batch == 0:
        return q.new_zeros(q.shape)
    if not (
        len(raw_windows) == len(block_tables) == len(raw_indices)
        == len(comp_indices) == batch
    ):
        raise ValueError("SFA per-request inputs must all have one entry per request")

    head_dim = q.shape[2]
    raw_width = max((t.shape[0] for t in raw_windows), default=0)
    raw_width = max(raw_width, 1)
    raw_window = q.new_zeros((batch, raw_width, head_dim))
    for i, t in enumerate(raw_windows):
        if t.shape[0]:
            raw_window[i, : t.shape[0]] = t

    max_blocks = max((t.numel() for t in block_tables), default=0)
    max_blocks = max(max_blocks, 1)
    blk_table = torch.zeros((batch, max_blocks), dtype=torch.int32, device=device)
    for i, t in enumerate(block_tables):
        if t.numel():
            blk_table[i, : t.numel()] = t.to(torch.int32)

    raw_topk = max((t.shape[1] for t in raw_indices), default=1)
    comp_topk = max((t.shape[1] for t in comp_indices), default=1)
    raw_idx = _cat_pad(raw_indices, raw_topk, device)
    comp_idx = _cat_pad(comp_indices, comp_topk, device)

    lens_t = torch.tensor(list(lens), dtype=torch.int32, device=device)
    cu_seqlens = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = torch.cumsum(lens_t, dim=0)
    req_indices = torch.repeat_interleave(
        torch.arange(batch, dtype=torch.int32, device=device), lens_t
    )

    return op(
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


__all__ = ["sfa_available", "sfa_prefill_available", "run_sfa", "sfa_decode_op"]


def sfa_decode_op():
    """The raw decode operator callable (``sfa_native``), or ``None``.

    The graph-safe decode path calls this directly with pre-assembled batched
    tensors, bypassing :func:`run_sfa`'s per-request python padding loop.
    """
    return _DECODE
