"""TileLang / DeepGEMM compressor path for GLM-CSA (experimental).

This module integrates the standalone TileLang compressor kernels delivered
under this package into the GLM-CSA attention backend
(:mod:`sglang.srt.layers.attention.glm_csa_backend`):

* ``compress_prefill/linear_compress_rmsnorm_prefill.py`` -- ``build_kernel``:
  the full-in-kernel CSA compressor.  Projection (Cube GEMM, BF16 or W8A8
  MXFP8 inside the kernel), overlap pooling, RMSNorm and the compressed-cache
  write all run in a single launch.  It takes a flat ``slot`` row table, sizes
  its state ring from ``state_cache.shape[1]`` and -- when ``want_raw`` is set
  -- also emits the normalised raw projection ``kv_raw``.  Serves prefill /
  chunked prefill / captured verify, and a true decode step when the decode
  kernel cannot serve it.
* ``compress_prefill/csa_dim.py`` -- ``csa_compress`` / ``csa_compress_d512``:
  the older zero-host-metadata variant that dispatches on ``norm_w`` width and
  sizes a 2-wave L2-resident ``WORK_BUF`` from a flat ``[b, row]`` space.  It
  has no ``want_raw`` output, so it is **not** wired here.
* ``compress_prefill/compressor.py`` -- ``compressor_prefill``: the older
  multi-kernel TileLang + DeepGEMM prefill / chunk-prefill variant (kept for
  reference; no longer wired here).
* ``compressor-decode-q6-mxfp8/linear_compress_rmsnorm_decode.py`` -- a single
  launch decode / target-verify compressor (``build_kernel``); the
  pre-quantized (``weight_dtype=1, quant_mode=1``) path is validated on the
  950DT.  Also serves fixed-width verify and draft-extend windows.

The backend's ``_compressor_v2`` branch runs the **main** compressor with an
MXFP8 input and the **indexer** compressor with a BF16 input, both feeding
:meth:`GlmCsaAttnBackend._scatter_comp`.  This module reproduces that contract
for the ``tilelang`` compressor implementation
(``SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang``).

Cache addressing
----------------
Both delivered kernels treat the compressed cache as a flat ``[rows, stride]``
row table and write the ``slot`` row -- i.e. the per-block ``slot`` **is** the
cache row index (the decode kernel's ``scatter`` does this; ``csa_compress``
writes ``comp_flat[slot]`` directly).  The GLM-CSA pool addresses a
compressed block by ``block_id = block_end_slot // ratio`` and stores it at
``csa_comp_kv[block_id]``.  The two agree when every closed block is written at
``slot = block_id`` (the request-local block ids are offset by
``floor(start_pos / 2)`` to recover the global ``block_id``).

The fp32 per-request ring (``state_cache``) is shared directly with the
delivered kernels: both address it as ``[bank, pos % ring_size, 4*D]``, so the
pool's ``get_csa_state_view`` (``[num_banks, csa_ring_size, 2*coff*D]``) and
``req_pool_indices`` as the bank table are passed through unchanged.  The
delivered kernels recompute the raw window only for their own ``kv_fun_ring_cache``
(which GLM-CSA does not consume -- the graph rebuilds the raw window from the
fp32 ring, exactly as on the ``compressor_v2`` path), so their raw output is
routed to a scratch buffer and only the ring write matters.

The delivered kernels are stateful: they own the per-request fp32 ring
(``state_cache``) and, for the main instance, the raw window
(``kv_fun_ring_cache``).  The graph reads the raw window back out of the fp32
ring, so the main kernel must publish history before writing its own rows --
which the delivered kernels do -- and a single writer must own the ring for a
whole forward.  When ``tilelang`` is selected both instances therefore use the
delivered kernels (an all-or-nothing choice per forward); the availability
probe (below) gates it and falls back to ``compressor_v2`` / ``eager`` for both.

Implementation switches
-----------------------
* ``SGLANG_GLM_CSA_COMPRESSOR_IMPL`` -- ``compressor_v2`` (default), ``eager``
  or ``tilelang``.
* ``SGLANG_GLM_CSA_COMPRESSOR_TL_PATH`` -- ``auto`` (default), ``prefill`` or
  ``decode`` selects which delivered main kernel serves the request.  ``auto``
  uses decode for fixed-width steps through the kernel's advertised limit
  (up to eight rows per request). Prefill also handles wider windows.
* ``SGLANG_GLM_CSA_COMPRESSOR_TL_MXFP8`` -- ``1`` feeds the main compressor an
  MXFP8 input (needs a linear-layout MXFP8 checkpoint: E4M3 + UE8M0), ``0``
  (default) keeps the BF16 input.  BF16 is the default so ``IMPL=tilelang``
  matches ``IMPL=compressor_v2`` numerically; MXFP8 is an opt-in, lossy
  acceleration mode.
* ``SGLANG_GLM_CSA_COMPRESSOR_TL_STRICT`` -- ``1`` makes a requested MXFP8 main
  path fail (instead of downgrading to BF16) when the checkpoint cannot supply
  it.

Every helper is *lazy*: importing this module never touches ``tilelang`` or
``torch_npu``.  The availability probe runs out of process so a malformed
install cannot take the launcher down.
"""

from __future__ import annotations

import functools
import importlib
import os
import subprocess
import sys
import textwrap
from typing import Optional, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PREFILL_DIR = os.path.join(_HERE, "compress_prefill")
_DECODE_DIR = os.path.join(_HERE, "compressor-decode-q6-mxfp8")

_TL_PATH_ENV = "SGLANG_GLM_CSA_COMPRESSOR_TL_PATH"
_TL_MXFP8_ENV = "SGLANG_GLM_CSA_COMPRESSOR_TL_MXFP8"
_TL_STRICT_ENV = "SGLANG_GLM_CSA_COMPRESSOR_TL_STRICT"

MX_BLOCK = 32            # UE8M0 scale group (projection and KV-cache packing)
_PAGE = 128              # delivered kernels' compressed-cache page size
_DECODE_MAX_Q = 8        # largest fixed-width schedule supported by the glue
_SCALE_PROBED = set()    # layer ids already scale-probed (debug)


# ---------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def mxfp8_enabled() -> bool:
    """Whether the main compressor may consume an MXFP8 (W8A8) hidden state.

    Default **on**: the GLM-CSA checkpoint stores ``compressor.wkv`` / ``wgate``
    as E4M3 + UE8M0, and the tilelang kernels read that layout directly, so the
    MXFP8 path is the checkpoint's own format — no weight conversion happens.
    The switch only *disables* it (``SGLANG_GLM_CSA_COMPRESSOR_TL_MXFP8=0``) for
    a BF16 comparison run; :func:`_resolve_main_weights` still requires the
    stored weights to actually be MXFP8 before taking the W8A8 path.
    """
    return _env_flag(_TL_MXFP8_ENV, True)


def strict_enabled() -> bool:
    return _env_flag(_TL_STRICT_ENV, False)


def _tilelang_path() -> str:
    path = os.environ.get(_TL_PATH_ENV, "auto").strip().lower() or "auto"
    return path if path in ("auto", "prefill", "decode") else "auto"


# ---------------------------------------------------------------------------
# availability probe
# ---------------------------------------------------------------------------
_PROBE_SRC = textwrap.dedent(
    """
    import importlib.util
    import sys

    if importlib.util.find_spec("tilelang") is None:
        sys.exit(3)
    if importlib.util.find_spec("torch_npu") is None:
        sys.exit(3)
    import torch_npu  # noqa: F401 - registers the NPU device
    sys.path.insert(0, {prefill!r})
    sys.path.insert(0, {decode!r})
    import linear_compress_rmsnorm_prefill  # noqa: F401 - compress_prefill
    import linear_compress_rmsnorm_decode  # noqa: F401
    sys.exit(0)
    """
)


@functools.lru_cache(maxsize=1)
def _probe() -> Tuple[bool, str]:
    """Probe the delivered kernels in a throwaway interpreter (never raises)."""
    src = _PROBE_SRC.format(prefill=_PREFILL_DIR, decode=_DECODE_DIR)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", src], capture_output=True, timeout=180
        )
    except Exception as exc:  # noqa: BLE001 - never break the launcher
        return False, f"probe failed to start: {exc}"
    if proc.returncode == 0:
        return True, ""
    if proc.returncode == 3:
        return False, "tilelang / torch_npu not importable"
    tail = (proc.stderr or proc.stdout or b"").decode("utf-8", "ignore").strip()
    return False, f"probe exit {proc.returncode}: {tail[-400:]}"


def available() -> bool:
    return _probe()[0]


def unavailable_reason() -> str:
    return _probe()[1]


def checkpoint_is_mxfp8(layer) -> bool:
    lin = getattr(layer.compressor, "wkv", None)
    w = getattr(lin, "weight", None)
    if w is None or w.dtype != torch.float8_e4m3fn:
        return False
    scale = getattr(lin, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(lin, "weight_scale", None)
    return scale is not None and scale.dtype == torch.uint8


# ---------------------------------------------------------------------------
# lazily imported delivered kernels (server process)
# ---------------------------------------------------------------------------
def _ensure_subdir_on_path(directory: str) -> None:
    if directory not in sys.path:
        sys.path.insert(0, directory)


@functools.lru_cache(maxsize=1)
def _prefill_build_kernel():
    """``build_kernel`` of ``compress_prefill/linear_compress_rmsnorm_prefill.py``.

    Unlike ``csa_compress`` this entry exposes ``want_raw``, so the main
    instance can emit the normalised raw projection (``kv_raw``) that the SFA
    raw window consumes, in the same launch as the cache write.  It takes the
    same ``(x, cu_seqlens, start_pos)`` + keyword contract as the decode kernel.
    """
    _ensure_subdir_on_path(_PREFILL_DIR)
    return importlib.import_module("linear_compress_rmsnorm_prefill").build_kernel


@functools.lru_cache(maxsize=1)
def _decode_module():
    _ensure_subdir_on_path(_DECODE_DIR)
    return importlib.import_module("linear_compress_rmsnorm_decode")


@functools.lru_cache(maxsize=1)
def _decode_build_kernel():
    return _decode_module().build_kernel


# ---------------------------------------------------------------------------
# weight preparation
# ---------------------------------------------------------------------------
def _mxfp8_weight(linear) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(fp8 [N, K], uint8 UE8M0 [N, K/32])`` for an MXFP8 linear, else None.

    The NPU MXFP8 loader (``NPUMXFP8LinearMethod.process_weights_after_loading``)
    re-lays the checkpoint out for the NPU matmul:
      * ``weight``            ``[N, K]``  ->  ``[K, N]`` (transposed)
      * ``weight_scale_inv``  ``[N, K/32]`` -> ``[K/64, N, 2]`` (transposed, paired)
    Older builds keep the ``[N, K]`` / ``[N, K/32]`` layout.  This helper undoes
    either layout back to ``(weight [N, K], scale [N, K/32])`` so the tilelang
    kernels (which take the row-major ``[N, K]`` weight) can consume it.

    A block-FP8 checkpoint (fp32 block scales) is not representable here and
    returns ``None``.
    """
    w = getattr(linear, "weight", None)
    if w is None or w.dtype != torch.float8_e4m3fn or w.dim() != 2:
        return None
    scale = getattr(linear, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(linear, "weight_scale", None)
    if scale is None or scale.dtype != torch.uint8:
        return None
    a, b = w.shape
    if scale.dim() == 3:
        # NPU post-load: weight [K, N], scale [K/64, N, 2] (K = in, N = out).
        if scale.shape[1] == b and a % 64 == 0:
            n, k = b, a
            # [K/64, N, 2] -> [N, K/32]; the two bytes are consecutive K groups.
            s = scale.permute(1, 0, 2).reshape(n, k // MX_BLOCK)
            wt = w.t()
            if s.shape != (n, k // MX_BLOCK):
                return None
            return wt.detach().contiguous(), s.detach().contiguous()
        return None
    # 2D scale: only the canonical row-major [N, K/32] layout is accepted.
    n, k = w.shape
    if k % MX_BLOCK:
        return None
    s = scale.reshape(n, -1)
    if s.shape != (n, k // MX_BLOCK):
        # Transposed 2-D weight [K, N] with [K, N/32] scale is not a valid
        # UE8M0 per-32-K layout; reject rather than mis-read.
        return None
    return w.detach().contiguous(), s.detach().contiguous()


def _bf16_weight(linear) -> torch.Tensor:
    # A W8A8_MXFP8 checkpoint stores ``weight`` as E4M3 with a UE8M0 per-32-K
    # ``weight_scale_inv``.  A bare ``.to(bfloat16)`` would keep the fp8 bit
    # patterns and DROP the scale -> garbage.  Dequantise exactly when the weight
    # is fp8; otherwise pass the (already bf16) weight through unchanged.
    w = linear.weight
    if w.dtype == torch.float8_e4m3fn:
        mxfp = _mxfp8_weight(linear)
        if mxfp is not None:
            wq, s = mxfp  # [N, K] fp8, [N, K/32] uint8 UE8M0
            n, k = wq.shape
            ng = k // MX_BLOCK
            scale = torch.pow(
                torch.tensor(2.0, device=wq.device),
                (s.to(torch.int32) - 127).float(),
            ).unsqueeze(-1)  # [N, ng, 1]
            deq = (
                wq.to(torch.float32).reshape(n, ng, MX_BLOCK) * scale
            ).reshape(n, k)
            return deq.to(torch.bfloat16).contiguous()
        # fp8 weight without an analogue scale: fall back to a plain cast (caller
        # is responsible for the checkpoint contract).
    return w.detach().to(torch.bfloat16).contiguous()


def refresh_norm_weight(comp):
    """Refresh the small BF16 gamma without changing the captured address."""
    weight = comp.norm.weight.detach()
    cached = getattr(comp, "_csa_norm_bf16", None)
    if cached is None or cached.device != weight.device or cached.shape != weight.shape:
        cached = torch.empty(weight.shape, device=weight.device, dtype=torch.bfloat16)
        comp._csa_norm_bf16 = cached
    cached.copy_(weight)


def _norm_weight(comp) -> torch.Tensor:
    cached = getattr(comp, "_csa_norm_bf16", None)
    if cached is not None and cached.device == comp.norm.weight.device:
        return cached
    return comp.norm.weight.detach().to(torch.bfloat16).contiguous()


def _ape(comp) -> torch.Tensor:
    return comp.ape.detach().to(torch.float32).contiguous()


# ---------------------------------------------------------------------------
# per-request geometry (host side; mirrors the delivered prefill contract)
# ---------------------------------------------------------------------------
def _is_npu_stream_capturing() -> bool:
    """Whether the current NPU stream is being captured into a graph.

    The glue must not issue a synchronising ``tolist()`` (D2H) while capturing:
    ACL rejects it with ``aclrtMemcpy`` 107030 / "operation not permitted when a
    stream is capturing".  ``torch_npu`` exposes the check as
    ``torch.npu.is_current_stream_capturing()``; a non-NPU build or an erroring
    probe simply reports ``False``.
    """
    try:
        npu = getattr(torch, "npu", None)
        check = getattr(npu, "is_current_stream_capturing", None)
        if check is None:
            return False
        return bool(check())
    except Exception:  # noqa: BLE001 - never let a probe decide correctness
        return False


class _Geometry:
    """Per-request geometry for one compressor call.

    The closed-block *count* and *slots* come straight from the caller as device
    tensors (``comp_offsets`` ``[B]``, ``block_ids`` ``[B, K]``).  The caller
    builds ``comp_offsets`` exactly as the delivered kernels require --
    ``floor((s+u)/2) - floor(s/2)`` (``s`` = start_pos, ``u`` = seqused, ``r``
    = ratio) -- so it is passed through unchanged; the kernels re-derive and
    check it on the eager path and skip the check mid-capture.  The eager path
    also reads the small per-request scalars (``start_pos`` / ``lengths`` /
    ``batch``) to the host, because the delivered kernel's work / inner-buffer
    sizing and the JIT cache key need plain ints.

    A ghost (DP-padding) request carries ``start_pos == -1`` and
    ``comp_offsets == 0``, so it writes neither the ring nor a cache row.

    **Graph-safe mode** (``graph_n_tokens`` set): the caller is inside a captured
    decode / verify graph, so ``Tensor.tolist()`` (a synchronising D2H that ACL
    rejects mid-capture, ``aclrtMemcpy`` 107030) is forbidden.  Every quantity the
    glue needs is then either a capture-time constant (``batch`` / ``n_tokens``
    / ``max_q`` -- the graph fixes them) or kept as the caller's device tensor:
    ``start_pos`` (with ghosts zeroed by a device ``where``), ``seqused``,
    ``comp_offsets``, ``slot`` and ``state_indices`` are passed through unchanged.
    """

    __slots__ = ("batch", "lengths", "starts", "comp_offsets", "slot",
                 "state_indices", "_device", "_graph", "_start_pos_t")

    def __init__(self, start_pos, seqused, cu_seqlens, block_ids, comp_offsets,
                 req_pool_indices, *, graph_n_tokens=None,
                 starts=None, lengths=None, start_pos_t=None):
        self.comp_offsets = comp_offsets
        self.slot = block_ids.to(torch.int32)
        # The state ring is bank-indexed by ``req_pool_indices`` (the same banks
        # the SFA raw-window gather uses), NOT a dense ``arange(batch)``.
        self.state_indices = req_pool_indices.to(torch.int32)
        self._device = start_pos.device
        if graph_n_tokens is None and _is_npu_stream_capturing():
            # Capture detected even though the caller did not pass
            # ``graph_n_tokens``.  The graph path sets that flag from the graph
            # metadata, but a caller that reaches here without one (e.g.
            # ``_eager_compress`` falling back because ``_prefill_metadata``
            # does not describe this batch) would otherwise fall through to the
            # ``tolist()`` reads below -- a synchronising D2H that ACL rejects
            # mid-capture (``aclrtMemcpy`` 107030).  The token count is a
            # capture-time constant, so derive it from the device tensor.
            graph_n_tokens = int(start_pos.shape[0])
        if graph_n_tokens is not None:
            # Graph path: no host reads.  Fixed shapes come from the capture;
            # the values ride on the caller's device tensors.
            self._graph = True
            self.batch = int(start_pos.shape[0])
            self.lengths = None
            self.starts = None
            # Ghost (start_pos < 0) -> 0 without a host round trip.  The forward
            # metadata prebuilds this same tensor once, so prefer it.
            self._start_pos_t = (
                start_pos_t
                if start_pos_t is not None
                else torch.where(
                    start_pos < 0, torch.zeros_like(start_pos), start_pos
                ).to(torch.int32).contiguous()
            )
            return
        self._graph = False
        # ``start_pos_t`` is the ghost-cleaned device copy ``GlmCsaMetadata``
        # already built once per forward.  Keeping it here avoids rebuilding it
        # from the host ``starts`` list on every compressor launch (two pageable
        # H2D copies sat between q_prolog and the compressor kernels).
        self._start_pos_t = start_pos_t
        if starts is not None and lengths is not None:
            # Prebuilt once per forward by ``GlmCsaMetadata``: the three
            # ``tolist()`` below are synchronising D2H, and every CSA layer used
            # to repeat them.  The caller already applied the ghost rule.
            self.starts = starts
            self.lengths = lengths
            self.batch = len(starts)
            if self.batch != len(lengths) or self.batch != int(start_pos.numel()):
                raise ValueError("inconsistent compressor geometry")
            return
        raw_start = start_pos.tolist()
        used = seqused.tolist()
        bounds = cu_seqlens.tolist()
        lengths = [b - a for a, b in zip(bounds, bounds[1:])]
        batch = len(raw_start)
        if batch != len(used) or batch != len(lengths):
            raise ValueError("inconsistent compressor geometry")
        self.batch = batch
        self.lengths = lengths
        # Ghost (start_pos < 0) is zeroed so it closes no block and writes no row.
        self.starts = [0 if s < 0 else s for s in raw_start]

    def start_pos_t(self) -> torch.Tensor:
        if self._start_pos_t is not None:
            return self._start_pos_t
        return torch.as_tensor(self.starts, dtype=torch.int32, device=self._device)

    def comp_offsets_t(self) -> torch.Tensor:
        return self.comp_offsets.to(torch.int32)


# ---------------------------------------------------------------------------
# delivered kernels (decode / prefill)
# ---------------------------------------------------------------------------
def _as_paged(comp_cache: torch.Tensor, stride: int):
    """``(paged_view, flush)`` for the kernels' ``[pages, 128, 1, stride]``.

    The pool pads the compressed cache to a whole number of indexer key blocks
    (``page_size // ratio`` = 64 with the default ``page_size``), which is not
    necessarily a multiple of the kernels' 128-row page.  When it is not, the
    real rows are copied into a page-aligned scratch, the kernels run on that
    scratch, and ``flush`` copies the written rows back.  The kernels only write
    the ``slot``-addressed rows (``slot // 128``, ``slot % 128``), all within the
    first ``rows`` positions, so nothing is lost.
    """
    rows = comp_cache.shape[0]
    if rows % _PAGE == 0:
        return comp_cache.view(-1, _PAGE, 1, stride), (lambda: None)
    pages = -(-rows // _PAGE)
    paged = torch.zeros(
        (pages * _PAGE, stride), dtype=comp_cache.dtype, device=comp_cache.device
    )
    paged[:rows].copy_(comp_cache)

    def flush() -> None:
        comp_cache.copy_(paged[:rows])

    return paged.view(-1, _PAGE, 1, stride), flush


def _select_path(is_decode: bool, max_q: int) -> str:
    if not is_decode or not 1 <= max_q <= _DECODE_MAX_Q or _tilelang_path() == "prefill":
        return "prefill"
    # Older deliveries only guarantee q <= 6. Keep the common path lazy.
    if max_q > 6 and max_q > getattr(_decode_module(), "MAX_FIXED_Q", 6):
        return "prefill"
    return "decode"


def _raw_ring(layer, geo: "_Geometry", max_q: int, pool, quant_mode: int):
    """The persistent ``raw_kv_ring`` as the kernel's ``kv_fun_ring_cache``.

    The kernel contract is ``[B, W_ring, D]`` **bf16**: it writes
    ``RING_CACHE[b, pos % W_ring]`` and emits ``raw_idx = pos % W_ring``.  The
    ring row dtype does not follow ``quant_mode`` (which only selects the
    compressed *cache* encoding): the raw window is always bf16, so a packed
    ``quant_mode=1`` pool still hands the kernel bf16 rows.

    The pool keeps the ring batch-indexed exactly for this (and for the SFA's
    ``raw_window[batch, W, D]``), so this is a zero-copy slice of the first
    ``geo.batch`` rows -- no scratch copy, and the SFA reads back what the
    kernel wrote.
    """
    ring = pool.get_csa_raw_kv_ring(layer.layer_id)
    if ring.dtype != torch.bfloat16:
        # The raw window is bf16 end to end (compressor kernel + SFA); a
        # non-bf16 ring means the pool allocated the wrong layout.
        raise ValueError(
            f"GLM-CSA raw_kv_ring must be bfloat16, got {ring.dtype} "
            f"(quant_mode={quant_mode} only affects the compressed cache)"
        )
    if ring.shape[-1] != layer.head_dim:
        raise ValueError(
            f"GLM-CSA raw_kv_ring row width {ring.shape[-1]} != head_dim "
            f"{layer.head_dim}; the raw window is unpacked bf16"
        )
    return ring[: geo.batch]


def _run_instance(
    *,
    path: str,
    comp,
    dim: int,
    state_view: torch.Tensor,
    comp_cache: torch.Tensor,
    x_in: torch.Tensor,
    x_scale,
    wkv,
    wgate,
    wkv_scale,
    wgate_scale,
    quant_mode: int,
    geo: "_Geometry",
    seqused,
    cu_seqlens,
    is_main: bool,
    raw_cache,
    max_q: int,
    device,
    want_raw: bool = False,
    weight_mxfp8: Optional[bool] = None,
    head_args=None,
):
    """Run one instance through the delivered kernels.

    ``path == "decode"`` uses the single-launch decode kernel, which addresses
    the compressed cache as ``[pages, 128, 1, stride]`` (``comp_cache`` is the
    ``[rows, stride]`` pool view, reshaped here).  Every other path uses the
    prefill kernel ``compress_prefill/linear_compress_rmsnorm_prefill.py``,
    which takes the same flat row table, does the cache write itself and -- when
    ``want_raw`` is set -- also emits the normalised raw projection the SFA raw
    window needs (``[T, D]`` bf16 over the packed chunk).

    Returns the raw projection when ``want_raw`` is set, else ``None``.

    ``weight_mxfp8`` says how the *weights* are encoded and is deliberately
    independent of ``x_in.dtype``: the kernels derive the W8A8 path from
    ``weight_dtype`` and then pick online activation quantisation whenever the
    activation is bf16 (``online = mx and x.dtype == bfloat16`` inside the
    kernel).  Decoupling the two is what allows a bf16 activation to be
    quantised *inside* the kernel instead of by a separate ``mxfp8_quant_rows``
    launch.  When omitted it falls back to the old dtype-derived guess (an fp8
    activation implies MXFP8 weights).
    """
    stride = comp_cache.shape[-1]
    cache4, flush = _as_paged(comp_cache, stride)
    state_indices = geo.state_indices
    start_pos_t = geo.start_pos_t()
    comp_offsets = geo.comp_offsets_t()
    eps = float(comp.eps)
    ape = _ape(comp)
    norm_w = _norm_weight(comp)
    if weight_mxfp8 is None:
        weight_mxfp8 = x_in.dtype == torch.float8_e4m3fn
    weight_dtype = 1 if weight_mxfp8 else 0

    if path == "decode":
        # The decode kernel (``linear_compress_rmsnorm_decode.py``) serves both
        # instance widths: ``wide = dim == 512`` only selects the optimisations
        # (dual-vector, large MX tile, raw-window emission).  Only the wide
        # main instance carries the raw ring -- the D=128 indexer passes
        # ``is_main=False`` and therefore no ``kv_fun_ring_cache`` (the kernel
        # rejects raw buffers for ``not wide``).  ``kv_raw`` is the optional
        # bf16 output gated by ``want_raw``; decode discards it, so it is never
        # requested.
        want_raw = 0
        if not is_main and raw_cache is not None:
            raise ValueError("raw ring is only supported for the main (D=512) instance")
        kernel = _decode_build_kernel()(
            max_reqs=geo.batch,
            hidden=x_in.shape[1],
            dim=dim,
            slots=state_view.shape[0],
            capacity=state_view.shape[1],
            cache_rows=cache4.shape[0] * _PAGE,
            eps=eps,
            # ``launch`` rejects a non-positive ``max_q_len``; ``max_q`` is the
            # prefill/host-derived budget and is ``>= 1`` in practice, but the
            # indexer instance now shares this path and must never pass 0.
            max_q_len=max(int(max_q), 1),
            weight_dtype=weight_dtype,
            quant_mode=quant_mode,
            want_raw=want_raw,
            fuse_weights=head_args is not None,
        )
        raw_args = head_args or {}
        kv_raw = None
        if is_main:
            # D=512 (wide) always carries the persistent raw ring plus the
            # per-token ``raw_idx`` (``pos % W_ring`` per request); ``launch``
            # requires both.  The decode kernel writes the current raw window
            # straight into ``raw_kv_ring`` (``raw_cache``).
            #
            # ``raw_idx`` is a **write-only** output of the decode kernel
            # (``linear_compress_rmsnorm_decode.py`` only ever stores into
            # ``Idx`` at L484 / L505, it never reads it back), and the
            # ``raw_idx`` the SFA consumes is built by the backend in
            # ``GlmCsaMetadata.update``.  ``launch`` merely checks the shape /
            # dtype, so an uninitialised buffer satisfies the contract -- the
            # same treatment the prefill branch gives ``raw_idx_scratch``
            # below.  The old ``_decode_raw_idx_scratch`` builder burned an
            # ``arange`` / ``cast`` / ``select`` / ``scatter`` chain here every
            # layer for a value nobody reads.
            if raw_cache is None:
                raise ValueError("the main decode instance requires the raw ring")
            raw_idx = torch.empty(
                (x_in.shape[0], 3), dtype=torch.int32, device=device
            )
            raw_args = dict(kv_fun_ring_cache=raw_cache, raw_idx=raw_idx)
            if want_raw:
                kv_raw = torch.empty(
                    (max(x_in.shape[0], 1), dim), dtype=torch.bfloat16, device=device
                )
                raw_args["kv_raw"] = kv_raw
        if want_raw and not is_main:
            raise ValueError("want_raw requires D=512")
        kernel(
            x_in, cu_seqlens, start_pos_t,
            wkv=wkv, wgate=wgate, ape=ape, norm_w=norm_w,
            state_cache=state_view, state_indices=state_indices,
            slot=geo.slot, comp_offsets=comp_offsets,
            seqused=seqused, comp_cache=cache4,
            x_scale=x_scale, wkv_scale=wkv_scale, wgate_scale=wgate_scale,
            **raw_args,
        )
        flush()
        return kv_raw

    # ---- prefill / chunked-prefill / captured verify -----------------------
    # One launch does the projection (BF16 or W8A8 MXFP8 inside the kernel),
    # the overlap pooling, the RMSNorm and the cache write for this instance.
    # ``quant_mode`` selects the *cache* encoding while ``want_raw`` selects the
    # continuous bf16 ``kv_raw`` output, so a MXFP8 main instance still emits the
    # normalised raw projection the SFA raw window consumes -- that is what lets
    # the caller skip its own ``wkv`` projection for prefill.
    #
    # A target-verify graph can fix ``dn > _DECODE_MAX_Q`` and routes here too.
    # ``launch`` detects capture itself (``torch.npu.is_current_stream_capturing``)
    # and then skips every host-side geometry check, so it is replayable
    # mid-capture (no D2H, ``aclrtMemcpy`` 107030).  ``want_raw`` stays off
    # inside a graph (it is only set off-graph), so the graph path allocates no
    # ``kv_raw``.
    kv_raw = None
    t_tokens = x_in.shape[0]
    if want_raw:
        kv_raw = torch.empty((t_tokens, dim), dtype=torch.bfloat16, device=device)
    if not is_main:
        # D=128 indexer: no raw window (and ``want_raw`` requires D=512).
        kv_raw = None
    # ``build_kernel`` checks ``raw_idx`` against the exact token count.  This is
    # the kernel's own per-token window index scratch; the ``raw_idx`` the SFA
    # consumes is rebuilt by the backend from the ring slot positions.
    raw_idx_scratch = torch.empty((t_tokens, 3), dtype=torch.int32, device=device)
    kernel = _prefill_build_kernel()(
        max_reqs=geo.batch,
        hidden=x_in.shape[1],
        dim=dim,
        slots=state_view.shape[0],
        capacity=state_view.shape[1],
        cache_rows=cache4.shape[0] * _PAGE,
        eps=eps,
        max_q_len=max_q,
        weight_dtype=weight_dtype,
        quant_mode=quant_mode,
        want_raw=1 if kv_raw is not None else 0,
    )
    raw_args = {}
    if dim == 512:
        # ``build_kernel`` requires the persistent raw ring and ``raw_idx`` for
        # the wide build, and ``kv_raw`` exactly when ``want_raw=1``.
        raw_args = dict(kv_fun_ring_cache=raw_cache, raw_idx=raw_idx_scratch)
        if kv_raw is not None:
            raw_args["kv_raw"] = kv_raw
    kernel(
        x_in, cu_seqlens, start_pos_t,
        wkv=wkv, wgate=wgate, ape=ape, norm_w=norm_w,
        state_cache=state_view, state_indices=state_indices,
        slot=geo.slot, comp_offsets=comp_offsets,
        seqused=seqused, comp_cache=cache4,
        x_scale=x_scale, wkv_scale=wkv_scale, wgate_scale=wgate_scale,
        **raw_args,
    )
    flush()
    return kv_raw


def _resolve_main_weights(layer):
    """Resolve the main instance's projection from the *stored* weight format.

    Returns ``(use_mxfp8, wk, wg)`` where ``use_mxfp8`` selects a W8A8 MXFP8
    projection (``wk`` / ``wg`` are ``(fp8, scale)`` pairs and the caller
    quantizes ``x``), or ``use_mxfp8=False`` with ``wk`` / ``wg`` ``None`` for a
    BF16 projection.

    The GLM-CSA checkpoint stores the main compressor projections as MXFP8
    (``weight`` E4M3 ``[N, K]`` + ``weight_scale`` UE8M0 ``[N, K/32]``) while the
    indexer compressor stays BF16.  The tilelang kernels consume both formats
    natively, so the stored format decides the path and the weights are never
    converted: dequantising the checkpoint to BF16 (the old
    ``_ensure_bf16_weights`` route) is lossy, irreversible (it destroys the fp8
    weight and its scale in place) and slower.

    ``SGLANG_GLM_CSA_COMPRESSOR_TL_MXFP8=0`` still forces the BF16 path for
    mixed checkpoints; a BF16 checkpoint simply has no MXFP8 weights to use.
    """
    comp = layer.compressor
    wk = _mxfp8_weight(comp.wkv)
    wg = _mxfp8_weight(comp.wgate)
    if wk is not None and wg is not None:
        if mxfp8_enabled():
            return True, wk, wg
        # Explicit opt-out (or a mixed checkpoint where only one projection is
        # quantised): keep BF16, but never rewrite the stored parameters.
        return False, None, None
    if mxfp8_enabled() and strict_enabled():
        raise RuntimeError(
            "GLM-CSA: tilelang MXFP8 main compressor requested but the "
            "compressor weights are not E4M3 + UE8M0 (linear layout); load an "
            f"MXFP8 checkpoint or set {_TL_MXFP8_ENV}=0 / unset {_TL_STRICT_ENV}"
        )
    return False, None, None


# ---------------------------------------------------------------------------
# public entry point used by the backend
# ---------------------------------------------------------------------------
def prepare_indexer_heads(indexer, x, pool):
    """Optional graph-local output, produced only by the packed D128 path."""
    from sglang.srt.layers.linear import ReplicatedLinear
    from .glm_csa_graph_ops import is_nd

    proj = indexer.weights_proj
    if (
        _select_path(pool.csa_ring_size >= 8, 6) != "decode"
        or x.shape != (96, 7168)
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or indexer.head_dim != 128
        or indexer.n_heads != 64
        or type(proj) is not ReplicatedLinear
        or proj.bias is not None
        or proj.weight.dtype != torch.bfloat16
        or proj.weight.shape != (64, 7168)
        or not proj.weight.is_contiguous()
        or not is_nd(x, proj.weight)
    ):
        return None
    return dict(head_weight=proj.weight, head_out=x.new_empty((96, 64)))


def run(
    *,
    layer,
    x: torch.Tensor,
    pool,
    req_pool_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seqused_clean: torch.Tensor,
    start_pos_clean: torch.Tensor,
    max_new_blocks: int,
    block_ids: torch.Tensor,
    comp_offsets: torch.Tensor,
    is_decode: bool,
    max_q: int,
    graph_n_tokens: int = None,
    starts=None,
    lengths=None,
    start_pos_t=None,
    head_args=None,
) -> Optional[torch.Tensor]:
    """Run the main (BF16 / opt-in MXFP8) and indexer (BF16) compressors.

    Writes this layer's compressed-KV pool rows (main and indexer) and refreshes
    both fp32 rings.  ``block_ids[b, j]`` is the global compressed-block id
    (``block_end_slot // ratio``) of request ``b``'s ``j``-th closed block and is
    passed straight through as the kernel's write ``slot`` (both the decode
    kernel's ``scatter`` and ``csa_compress`` flatten the cache and write the
    ``slot`` row, so the slot *is* the pool row); only the first
    ``comp_offsets[b]`` columns are read.

    ``graph_n_tokens`` is set when this runs inside a captured decode / verify
    graph (``forward_graph``).  It carries the capture-fixed token count ``T``
    and switches :class:`_Geometry` to its no-host-read mode, so the whole call
    is replayable (``is_decode`` / ``max_q`` are already capture-time constants).

    ``starts`` / ``lengths`` / ``start_pos_t`` are optional prebuilt geometry
    from :class:`GlmCsaMetadata` (one per forward, layer independent).  Passing
    them avoids the three synchronising ``tolist()`` reads that ``_Geometry``
    would otherwise repeat for every CSA layer; ``start_pos_t`` is the
    ghost-cleaned device copy the graph path consumes.

    Returns the main instance's normalised raw projection ``[T, D]`` bf16 on the
    prefill path (the kernel emits it via ``want_raw``), ``None`` for decode /
    verify / graph.  The caller concatenates it with the ring snapshot to build
    the prefill SFA raw window instead of projecting ``wkv`` again.

    Kernel mapping: ``is_decode`` picks the kernel for **both** instances --
    prefill / chunked prefill run the main D=512 and the indexer D=128
    compressor on the prefill kernel, decode / target-verify run both on the
    decode kernel (``_select_path`` still gates an oversized verify batch back to
    prefill).  The decode kernel is width-generic (``wide = dim == 512`` only
    switches on the wide-only optimisations).

    The raw projection is a **prefill-only** product: decode does not need it
    (the raw window is rebuilt from the fp32 ``csa_state`` ring), and the decode
    kernel cannot emit it -- it writes that window straight into
    ``raw_kv_ring``.  So ``want_raw`` is requested only on the prefill kernel;
    a chunk that routes to decode never asks for it.

    Either way the delivered kernels write the per-request ``raw_kv_ring``
    (``pool.get_csa_raw_kv_ring``): prefill stores each request's newest
    ``ring_size`` slots by ``position % ring_size``, decode/verify stores the
    current raw window.  The backend reads that ring back for the SFA window.
    """
    if x.dim() != 2 or x.shape[1] != layer.hidden_size:
        raise ValueError("tilelang compressor expects [T, hidden]")
    if int(getattr(pool, "csa_dcp_size", 1)) != 1:
        # The pool shards the main comp cache into page-interleaved local rows
        # under DCP, which the delivered kernel's flat slot cannot express.  DCP
        # is bf16-only anyway (``glm_csa_memory_pool`` forbids DCP + MXFP8), so
        # reject it loudly instead of writing the wrong row.
        raise RuntimeError(
            "GLM-CSA: the tilelang compressor does not support decode context "
            "parallelism (DCP); use SGLANG_GLM_CSA_COMPRESSOR_IMPL=compressor_v2"
        )
    device = x.device

    geo = _Geometry(
        start_pos_clean, seqused_clean, cu_seqlens, block_ids, comp_offsets,
        req_pool_indices,
        graph_n_tokens=graph_n_tokens,
        starts=starts,
        lengths=lengths,
        start_pos_t=start_pos_t,
    )
    path = _select_path(is_decode, max_q)
    if head_args is not None and path != "decode":
        raise ValueError("Fused indexer weights require a decode compressor")

    # ---- main instance (D=512): MXFP8 weights, online activation quant -----
    comp = layer.compressor
    mxfp8, wk, wg = _resolve_main_weights(layer)
    if mxfp8:
        # Online quantisation: hand the kernel the **bf16** activation and let
        # it quantise in-core (``online = mx and x.dtype == bfloat16``).  The
        # separate ``mxfp8_quant_rows`` launch chain (fp32 amax -> exponent ->
        # ldexp -> fp8, ~8 kernels per layer) disappears, and the scale recipe
        # is by construction the kernel's own ROUND_UP one.  ``x_scale`` must
        # stay ``None``: the kernels reject an externally supplied scale when
        # they are quantising themselves.
        x_main = x.to(torch.bfloat16)
        x_scale = None
        wkv, wkv_scale = wk
        wgate, wgate_scale = wg
        if not _SCALE_PROBED:
            _SCALE_PROBED.add(layer.layer_id)
            print(
                f"[scale-probe L{layer.layer_id}] "
                f"wkv={wkv.dtype} {tuple(wkv.shape)} c={wkv.is_contiguous()} | "
                f"wks={wkv_scale.dtype} {tuple(wkv_scale.shape)} c={wkv_scale.is_contiguous()} d={wkv_scale.device} | "
                f"wgs={wgate_scale.dtype} {tuple(wgate_scale.shape)} c={wgate_scale.is_contiguous()} | "
                f"x={x_main.dtype} {tuple(x_main.shape)} | "
                f"xs={None if x_scale is None else (x_scale.dtype, tuple(x_scale.shape), x_scale.is_contiguous())} | "
                f"dim={layer.head_dim} hidden={x.shape[1]}"
            )
    else:
        x_main = x.to(torch.bfloat16).contiguous()
        x_scale = wkv_scale = wgate_scale = None
        wkv, wgate = _bf16_weight(comp.wkv), _bf16_weight(comp.wgate)
    # ``quant_mode`` follows the compressed-cache encoding (uint8 pool => packed
    # rows); the raw ring row dtype must match it, or ``launch`` rejects it.
    quant_mode_main = 1 if pool.csa_kv_mxfp8 else 0
    raw_cache = _raw_ring(layer, geo, max_q, pool, quant_mode_main)
    i = pool.csa_index(layer.layer_id)
    # The raw projection is only consumed on the prefill path (the decode /
    # verify raw window is rebuilt from the fp32 ``csa_state`` ring), so emit it
    # there and skip the caller's own ``wkv`` projection.
    # Graph-safe mode still writes the D=512 raw projection; it only skips
    # host reads.  build_kernel/launch require kv_raw for the wide build, so
    # keep want_raw on for every non-decode path, captured or not.
    want_main_raw = path != "decode"
    main_raw = _run_instance(
        path=path, comp=comp, dim=layer.head_dim,
        state_view=pool.get_csa_state_view(layer.layer_id),
        comp_cache=pool.csa_comp_kv[i],
        x_in=x_main, x_scale=x_scale, wkv=wkv, wgate=wgate,
        wkv_scale=wkv_scale, wgate_scale=wgate_scale,
        quant_mode=quant_mode_main,
        geo=geo, seqused=seqused_clean, cu_seqlens=cu_seqlens,
        is_main=True, raw_cache=raw_cache,
        max_q=max_q, device=device,
        want_raw=want_main_raw,
        weight_mxfp8=mxfp8,
    )

    # ---- indexer instance (D=128): BF16 weights, packed uint8 cache --------
    # The indexer compressor's ``w_kv``/``w_gate`` are **BF16** (only the main
    # D=512 compressor ships MXFP8 weights), so ``weight_mxfp8=False`` here --
    # explicitly, not inferred from the activation dtype.
    #
    # ``quant_mode`` is a *separate* knob that only selects the output row
    # encoding: the MXFP8 indexer key cache (``SGLANG_GLM_CSA_INDEXER_P128``, on
    # by default) holds packed ``[D + D/mx_block]`` = 132B uint8 rows that
    # ``mxfp8_mqa`` reads, so the write side must pack too.  ``build_kernel``
    # takes them independently (``mx = bool(weight_dtype)``,
    # ``packed = bool(quant_mode)``), and ``build_compress_d128`` has the
    # matching ``OUT_COLS = 132`` branch, so bf16-in / packed-out is supported.
    # With the env disabled the cache stays bf16 ``[rows, D]`` and so does the
    # write.
    comp_i = layer.indexer.compressor
    indexer_quant = 1 if getattr(pool, "csa_indexer_p128", False) else 0
    # The indexer compressor is stored as BF16 in the checkpoint; the kernels
    # consume it directly, so nothing is converted here either.  It follows the
    # same stage -> kernel mapping as the main instance: prefill runs both on
    # the prefill kernel and decode runs both on the decode kernel (it accepts
    # both widths; ``is_main=False`` simply carries no raw ring / ``raw_idx``).
    _run_instance(
        path=path, comp=comp_i, dim=layer.indexer.head_dim,
        state_view=pool.get_csa_idx_state_view(layer.layer_id),
        comp_cache=pool.csa_idx_comp_kv[i],
        x_in=x_main.contiguous(), x_scale=None,
        wkv=_bf16_weight(comp_i.wkv), wgate=_bf16_weight(comp_i.wgate),
        wkv_scale=None, wgate_scale=None,
        quant_mode=indexer_quant,
        geo=geo, seqused=seqused_clean, cu_seqlens=cu_seqlens,
        is_main=False, raw_cache=None,
        max_q=max_q, device=device,
        want_raw=False,
        weight_mxfp8=False,
        head_args=head_args,
    )
    return main_raw
