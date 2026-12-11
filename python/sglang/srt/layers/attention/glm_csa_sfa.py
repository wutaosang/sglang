"""Select fused SFA for GLM-CSA and prepare its uncaptured inputs."""

from __future__ import annotations

from functools import lru_cache
from inspect import signature
from typing import Optional, Sequence

import torch
from sglang.kernels.ops.attention.csa import glm_csa_sfa as ops


def fused_decode_op(comp_cache: torch.Tensor):
    """Select a fused decode entry based on the cache's storage dtype."""
    if comp_cache.dtype == torch.uint8:
        if ops._mxfp8_decode_enabled():
            return ops._decode_mxfp8_dispatch
        if ops._OPENTILE_MXFP8 is not None:
            return ops._opentile_mxfp8_dispatch
        raise RuntimeError(
            "GLM-CSA needs fused MXFP8 decode SFA. Set "
            "SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR, or configure the fused "
            "OpenTile MXFP8 library with SGLANG_GLM_CSA_MXFP8_SO."
        )
    if ops._DECODE is None:
        raise RuntimeError(
            "GLM-CSA needs fused BF16 decode SFA. Install ascend_o_runtime "
            "and set SGLANG_GLM_CSA_SFA_DIR."
        )
    return ops._DECODE


@lru_cache(maxsize=1)
def require_fused_dcp_decode() -> None:
    """DCP needs OpenTile partial output and the local LSE."""
    try:
        params = signature(ops._DECODE).parameters
    except (TypeError, ValueError):
        params = {}
    if "attn_sink" not in params or "return_lse" not in params:
        raise RuntimeError(
            "GLM-CSA DCP decode and verify need the fused OpenTile decode "
            "operator with optional sink and return_lse support."
        )


def fused_sfa_partial(
    q,
    cu_seqlens,
    req_indices,
    raw_window,
    comp_cache,
    block_table,
    raw_idx,
    comp_idx,
    softmax_scale,
):
    require_fused_dcp_decode()
    return ops._DECODE(
        q,
        cu_seqlens,
        req_indices,
        raw_window,
        comp_cache,
        block_table,
        raw_idx,
        comp_idx,
        float(softmax_scale),
        attn_sink=None,
        return_lse=True,
    )


def _pad_rows(
    rows: Sequence[torch.Tensor],
    dtype: torch.dtype,
    bufs: Optional[dict],
    name: str,
    *,
    clear_padding: bool,
) -> torch.Tensor:
    """Pad request-local tensors and reuse a batch buffer across layers."""
    width = max(1, max(row.shape[0] for row in rows))
    shape = (len(rows), width, *rows[0].shape[1:])
    key = (name, shape, dtype)
    result = None if bufs is None else bufs.get(key)
    if result is None:
        result = rows[0].new_zeros(shape, dtype=dtype)
        if bufs is not None:
            bufs[key] = result
    elif clear_padding:
        result.zero_()
    for i, row in enumerate(rows):
        result[i, : row.shape[0]].copy_(row)
    return result


def run_fused_sfa(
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
    lens_t: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
    bufs: Optional[dict] = None,
    raw_idx_t: Optional[torch.Tensor] = None,
    blk_table_t: Optional[torch.Tensor] = None,
    raw_idx_global: bool = False,
) -> torch.Tensor:
    """Run the fused prefill or decode operator on request-local inputs."""
    if not lens:
        return q.new_zeros(q.shape)
    packed_prefill = not decode and comp_cache.dtype == torch.uint8
    if decode:
        op = fused_decode_op(comp_cache)
    elif packed_prefill:
        if not ops._mxfp8_prefill_available():
            raise RuntimeError(
                "GLM-CSA needs fused MXFP8 prefill SFA. Set "
                "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR or "
                "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_SO."
            )
        op = ops._prefill_mxfp8_dispatch
    else:
        op = ops._PREFILL
        if op is None:
            raise RuntimeError(
                "GLM-CSA needs fused BF16 prefill SFA. Install ascend_o_runtime "
                "and set SGLANG_GLM_CSA_SFA_DIR."
            )

    # Packed prefill reads only the rows referenced by the supplied indices.
    raw_window = _pad_rows(
        raw_windows,
        raw_windows[0].dtype,
        bufs,
        "raw",
        clear_padding=not packed_prefill,
    )
    if blk_table_t is None:
        blk_table_t = _pad_rows(
            block_tables,
            torch.int32,
            bufs,
            "blk",
            clear_padding=not packed_prefill,
        )
    if raw_idx_t is None:
        raw_width = max(t.shape[1] for t in raw_indices)
        raw_idx_t = ops._cat_pad(raw_indices, raw_width, q.device)
    comp_width = max(t.shape[1] for t in comp_indices)
    comp_idx = ops._cat_pad(comp_indices, comp_width, q.device)

    if lens_t is None:
        lens_t = torch.tensor(lens, dtype=torch.int32, device=q.device)
    if cu_seqlens is None:
        cu_seqlens = torch.zeros(len(lens) + 1, dtype=torch.int32, device=q.device)
        cu_seqlens[1:] = lens_t.cumsum(0)
    if req_indices is None:
        req_indices = torch.arange(
            len(lens), dtype=torch.int32, device=q.device
        ).repeat_interleave(lens_t)

    args = (
        q.contiguous(),
        cu_seqlens,
        req_indices,
        raw_window.contiguous(),
        comp_cache.contiguous(),
        blk_table_t,
        raw_idx_t,
        comp_idx,
        float(softmax_scale),
        attn_sink.to(torch.float32).reshape(-1).contiguous(),
    )
    if packed_prefill:
        return op(*args, cache=bufs, raw_idx_global=raw_idx_global)
    return op(*args)
