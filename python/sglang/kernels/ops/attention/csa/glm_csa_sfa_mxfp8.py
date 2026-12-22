"""Framework-owned packed-MX32 prefill SFA runtime.

This module owns the call into the external CCE object ``sfa_mx.o``.  It does
**not** import the operator's test runtime (``sfa_native_runtime.py``); the
object is loaded directly through ``ascend_o_runtime`` and the ABI is defined
here, once.

The runtime is split into three lifetimes so a forward never rebuilds the same
state per layer:

* process  -- the resolved ``Kernel`` handle (``_kernel``, ``lru_cache``);
* forward  -- the 11-element ``meta``, the ``scale`` scalar and the output
              buffer (:class:`SfaMxfp8State`, cached in the forward's
              ``sfa_bufs`` dict by :func:`run_prefill`);
* layer    -- the layer-dependent tensors (its packed raw window, compressed
              cache view and compressed indices) plus the attention sink.

Only the layer step runs per CSA layer; it performs no allocation and no
host->device copy.

The operator is prefill-only: decode keeps using the existing decode operator.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch

# ---- ABI / operator constants (mirror the CCE entry, not the test runtime) --
DIM = 512
MX_BLOCK = 32
PACKED_WIDTH = DIM + DIM // MX_BLOCK  # 528
HEADS = (16, 64, 128)
# Total key budget (raw_idx + comp_idx widths) and the comp-only budget.
MAX_KEYS = 1056
MAX_COMP_IDX = 1024
DYN_UB_BYTES = 245760
FIXED_BLOCKS = 32
_ARG_NAMES = (
    "q",
    "req_indices",
    "raw_window",
    "comp_cache",
    "block_table",
    "raw_idx",
    "comp_idx",
    "attn_sink",
    "meta",
    "scale",
    "out",
)

_SO_ENV = "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_SO"
_DIR_ENVS = (
    "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR",
    "SGLANG_GLM_CSA_SFA_NATIVE_DIR",
)
_SO_NAME = "sfa_mx.o"

# The operator's public test entry caps each packed pool at 2^22 rows (the
# range it was validated on); ``prepare_mx_inputs`` itself only requires the
# int32 meta contract.  Keep the validated cap by default and make it
# overridable for deployments that have validated larger pools.
_MAX_POOL_ROWS_ENV = "SGLANG_GLM_CSA_SFA_PREFILL_MAX_POOL_ROWS"
_TESTED_POOL_ROWS = 4 * 1024 * 1024


def _pool_row_cap() -> int:
    value = os.environ.get(_MAX_POOL_ROWS_ENV, "").strip()
    if value:
        try:
            return max(1, int(value))
        except ValueError as exc:
            raise ValueError(
                f"{_MAX_POOL_ROWS_ENV} must be an integer, got {value!r}"
            ) from exc
    return _TESTED_POOL_ROWS


@lru_cache(maxsize=None)
def _binary_path() -> Optional[str]:
    """Absolute path to ``sfa_mx.o``, or ``None`` when it cannot be found.

    ``SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_SO`` names the object directly; otherwise
    the first of ``_DIR_ENVS`` that contains ``sfa_mx.o`` wins.
    """
    explicit = os.environ.get(_SO_ENV, "").strip()
    if explicit:
        path = Path(explicit)
        return str(path.resolve()) if path.is_file() else None
    for env in _DIR_ENVS:
        root = os.environ.get(env, "").strip()
        if not root:
            continue
        path = Path(root) / _SO_NAME
        if path.is_file():
            return str(path.resolve())
    return None


def available() -> bool:
    """Whether the packed-MX prefill object can be located and loaded.

    Cheap enough for the prefill gate: the object path is cached and the
    runtime import is only attempted once per (device, heads).
    """
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return False
    path = _binary_path()
    if path is None:
        return False
    try:
        import ascend_o_runtime  # noqa: F401
    except Exception:
        return False
    return True


@lru_cache(maxsize=None)
def _kernel(device: int, heads: int, binary: str):
    """Resolve the ``sfa_h{heads}`` entry once per process/device."""
    from ascend_o_runtime import Arg, Kernel

    kernel = Kernel(
        obj=Path(binary),
        symbol=f"sfa_h{heads}",
        abi="cce_args",
        args=[Arg.ptr(name) for name in _ARG_NAMES],
        fallback_mix_aic=False,
        # Exact keyword expected by ``ascend_o_runtime.Kernel`` (the operator's
        # own loader passes the same spelling).
        dyn_ubuf_bytes=DYN_UB_BYTES,
    )
    kernel.resolve(device)
    return kernel


class SfaMxfp8State:
    """Forward-lifetime buffers shared by every CSA layer."""

    __slots__ = ("meta", "scale", "out", "heads", "device", "_host_inputs")

    def __init__(self, meta, scale, out, heads, device, host_inputs):
        self.meta = meta
        self.scale = scale
        self.out = out
        self.heads = heads
        self.device = device
        # Keep the immutable pinned sources alive with the forward's state.
        self._host_inputs = host_inputs


def _device_of(q: torch.Tensor) -> int:
    if q.device.type == "npu" and q.device.index is not None:
        return q.device.index
    import torch_npu

    return torch_npu.npu.current_device()


def _as_int32(name, tensor):
    """Return a contiguous int32 tensor, rejecting non-integer index tensors."""
    if tensor.dtype == torch.int32:
        return tensor if tensor.is_contiguous() else tensor.contiguous()
    if tensor.dtype not in (torch.int64, torch.int16, torch.int8):
        raise ValueError(f"{name} must be an integer tensor, got {tensor.dtype}")
    return tensor.to(torch.int32).contiguous()


def _validate(q, req_indices, raw_window, comp_cache, blk_table, raw_idx, comp_idx, attn_sink):
    pass
    # if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[2] != DIM or q.shape[1] not in HEADS:
    #     raise ValueError(f"q must be BF16 [T, 16/64/128, {DIM}]")
    # if req_indices.ndim != 1 or req_indices.numel() != len(q):
    #     raise ValueError("req_indices must be 1-D with one entry per query token")
    # if raw_window.ndim != 2 or raw_window.dtype != torch.uint8 or raw_window.shape[1] != PACKED_WIDTH:
    #     raise ValueError(f"raw_window must be uint8 [T_kv, {PACKED_WIDTH}] (flat packed rows)")
    # if comp_cache.ndim not in (3, 4) or comp_cache.dtype != torch.uint8:
    #     raise ValueError(f"comp_cache must be uint8 [P,S,{PACKED_WIDTH}] or [P,S,1,{PACKED_WIDTH}]")
    # if comp_cache.shape[-1] != PACKED_WIDTH:
    #     raise ValueError(f"comp_cache row width must be {PACKED_WIDTH}")
    # if blk_table.ndim != 2 or raw_idx.ndim != 2 or comp_idx.ndim != 2:
    #     raise ValueError("block_table, raw_idx and comp_idx must be rank 2")
    # if raw_idx.shape[0] != len(q) or comp_idx.shape[0] != len(q):
    #     raise ValueError("raw_idx / comp_idx must have one row per query token")
    # if raw_idx.shape[1] > 64 or comp_idx.shape[1] > 1024:
    #     raise ValueError("raw_idx / comp_idx widths exceed the operator contract (64 / 1024)")
    # if raw_idx.shape[1] + comp_idx.shape[1] > MAX_KEYS:
    #     raise ValueError(f"raw_idx + comp_idx widths exceed {MAX_KEYS}")
    # cap = _pool_row_cap()
    # raw_rows = raw_window.shape[0]
    # comp_rows = comp_cache.shape[0] * comp_cache.shape[1]
    # if raw_rows > cap:
    #     raise ValueError(
    #         f"packed raw window has {raw_rows} rows, above the {cap}-row cap; "
    #         f"reduce the batch/window or raise {_MAX_POOL_ROWS_ENV}"
    #     )
    # if comp_rows > cap:
    #     raise ValueError(
    #         f"packed comp cache has {comp_rows} rows, above the {cap}-row cap; "
    #         "reduce --max-total-tokens (comp rows ~= max_total_tokens / ratio) "
    #         f"or raise {_MAX_POOL_ROWS_ENV} once the operator is validated for it"
    #     )
    # if attn_sink is None or attn_sink.dtype != torch.float32 or attn_sink.numel() != q.shape[1]:
    #     raise ValueError(f"attn_sink must be float32 [{q.shape[1]}]")


def _build_state(q, raw_window, comp_cache, blk_table, raw_idx, comp_idx, softmax_scale, device):
    tokens, heads, dim = q.shape
    batch = blk_table.shape[0]
    pages, page_size = comp_cache.shape[0], comp_cache.shape[1]
    raw_rows = raw_window.shape[0]
    if raw_rows >= (1 << 31) - 1 or pages * page_size >= 1 << 31:
        raise ValueError("packed KV pool geometry exceeds the int32 meta contract")
    # Flat raw KV is marked by the complement of the row count.
    raw_extent = ~raw_rows
    # ``device`` is an int; ``torch.tensor(device=<int>)`` is ambiguous across
    # backends, so build the NPU device explicitly (as the operator does).
    npu = torch.device(f"npu:{device}")
    # Constructing tensors directly on NPU synchronizes the prefill stream.
    # Queue both H2D copies on the same current stream as the SFA launch.
    host_meta = torch.tensor(
        [
            tokens,
            heads,
            dim,
            batch,
            raw_extent,
            pages,
            page_size,
            blk_table.shape[1],
            raw_idx.shape[1],
            comp_idx.shape[1],
            MX_BLOCK,
        ],
        dtype=torch.int32,
        device="cpu",
        pin_memory=True,
    )
    host_scale = torch.tensor(
        [float(softmax_scale)], dtype=torch.float32, device="cpu", pin_memory=True
    )
    meta = host_meta.to(device=npu, non_blocking=True)
    scale = host_scale.to(device=npu, non_blocking=True)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    return SfaMxfp8State(meta, scale, out, heads, device, (host_meta, host_scale))


def _state_key(q, raw_window, comp_cache, blk_table, raw_idx, comp_idx, device):
    return (
        "sfa_mxfp8_state",
        q.shape,
        q.dtype,
        raw_window.shape[0],
        comp_cache.shape[0],
        comp_cache.shape[1],
        blk_table.shape[1],
        raw_idx.shape[1],
        comp_idx.shape[1],
        MX_BLOCK,
        device,
    )


def run_prefill(
    q: torch.Tensor,
    req_indices: torch.Tensor,
    raw_window: torch.Tensor,
    comp_cache: torch.Tensor,
    blk_table: torch.Tensor,
    raw_idx: torch.Tensor,
    comp_idx: torch.Tensor,
    softmax_scale: float,
    attn_sink: torch.Tensor,
    *,
    cache: Optional[dict] = None,
) -> torch.Tensor:
    """Run bf16-raw SFA prefill for one CSA layer.

    ``raw_window`` must be the flat 2-D bf16 window ``[T_kv, D]`` and
    ``raw_idx`` must already hold global row ids into it (the framework's
    ``sfa_raw_idx_flat``).  ``cache`` is the forward's ``sfa_bufs`` dict: the
    first layer builds :class:`SfaMxfp8State`, the rest reuse it.
    """
    device = _device_of(q)
    npu = torch.device(f"npu:{device}")
    # Normalise at the ABI boundary: the framework already provides NPU int32
    # tensors, so these are no-ops in the hot path but keep the wrapper safe for
    # callers that hand in int64 / non-contiguous views.
    if q.device != npu or not q.is_contiguous():
        q = q.to(device=npu).contiguous()
    if raw_window.device != npu or not raw_window.is_contiguous():
        raw_window = raw_window.to(device=npu).contiguous()
    if comp_cache.device != npu or not comp_cache.is_contiguous():
        comp_cache = comp_cache.to(device=npu).contiguous()
    req_indices = _as_int32("req_indices", req_indices)
    blk_table = _as_int32("blk_table", blk_table)
    raw_idx = _as_int32("raw_idx", raw_idx)
    comp_idx = _as_int32("comp_idx", comp_idx)
    if req_indices.device != npu:
        req_indices = req_indices.to(npu)
    if blk_table.device != npu:
        blk_table = blk_table.to(npu)
    if raw_idx.device != npu:
        raw_idx = raw_idx.to(npu)
    if comp_idx.device != npu:
        comp_idx = comp_idx.to(npu)
    if attn_sink is not None:
        attn_sink = attn_sink.to(device=npu, dtype=torch.float32).reshape(-1).contiguous()
    _validate(q, req_indices, raw_window, comp_cache, blk_table, raw_idx, comp_idx, attn_sink)
    if len(q) == 0:
        return q.new_zeros(q.shape)

    key = _state_key(q, raw_window, comp_cache, blk_table, raw_idx, comp_idx, device)
    state = cache.get(key) if cache is not None else None
    if state is None:
        state = _build_state(
            q, raw_window, comp_cache, blk_table, raw_idx, comp_idx, softmax_scale, device
        )
        if cache is not None:
            cache[key] = state

    binary = _binary_path()
    if binary is None:
        raise RuntimeError("packed-MX prefill SFA object (sfa_mx.o) disappeared after load")
    kernel = _kernel(device, state.heads, binary)
    import torch_npu

    stream = torch_npu.npu.current_stream(device)
    for tensor in (
        q,
        req_indices,
        raw_window,
        comp_cache,
        blk_table,
        raw_idx,
        comp_idx,
        attn_sink,
        state.meta,
        state.scale,
        state.out,
    ):
        tensor.record_stream(stream)
    kernel(
        FIXED_BLOCKS,
        q,
        req_indices,
        raw_window,
        comp_cache,
        blk_table,
        raw_idx,
        comp_idx,
        attn_sink,
        state.meta,
        state.scale,
        state.out,
        device=device,
    )
    return state.out


__all__ = ["available", "run_prefill", "SfaMxfp8State"]
