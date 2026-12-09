"""DCP decode helpers for GLM-CSA: empty-rank masking and the LSE merge.

Borrowed from vLLM-Ascend PR 18665 (DeepSeek-V4 C4/Indexer DCP): a rank that
owns none of a token's selected rows contributes an exact empty partial
``(0, -inf)`` so the LSE merge gives it zero weight even when the attention
kernel uses a finite disabled-sink sentinel.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

try:  # Triton is optional on CPU-only development hosts.
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - import guard
    triton = None
    tl = None
    _HAS_TRITON = False


def empty_partial_mask(
    comp_idx_local: torch.Tensor,
    raw_idx: torch.Tensor,
) -> torch.Tensor:
    """``[T]`` bool: this rank selected neither a comp block nor a raw row."""
    has_comp = (comp_idx_local >= 0).any(dim=-1)
    has_raw = (raw_idx >= 0).any(dim=-1)
    return ~(has_comp | has_raw)


def apply_empty_mask(
    out: torch.Tensor,
    lse: torch.Tensor,
    empty: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out = torch.where(empty[:, None, None], torch.zeros_like(out), out)
    lse = torch.where(empty[:, None], torch.full_like(lse, float("-inf")), lse)
    return out, lse


def _use_mask_triton(tensor: torch.Tensor) -> bool:
    if not _HAS_TRITON or tensor.device.type != "npu":
        return False
    return os.environ.get(
        "SGLANG_GLM_CSA_DCP_MASK_TRITON", "1"
    ).strip().lower() not in ("0", "false", "no", "off")


if _HAS_TRITON:

    @triton.jit
    def _mask_empty_kernel(
        out_ptr,
        lse_ptr,
        comp_ptr,
        raw_ptr,
        K: tl.constexpr,
        W: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BK: tl.constexpr,
        BW: tl.constexpr,
        BH: tl.constexpr,
        BL: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Fused empty-rank mask: one program per token.

        Computes the two ``any`` reductions over the comp/raw index rows and,
        only when the token is empty for this rank, zeroes ``out[t]`` and sets
        ``lse[t]`` to ``-inf``.  Non-empty rows are left untouched.
        """
        t = tl.program_id(0)
        offs_k = tl.arange(0, BK)
        c = tl.load(comp_ptr + t * K + offs_k, mask=offs_k < K, other=-1)
        has_comp = tl.max((c >= 0).to(tl.int32), axis=0)
        offs_w = tl.arange(0, BW)
        r = tl.load(raw_ptr + t * W + offs_w, mask=offs_w < W, other=-1)
        has_raw = tl.max((r >= 0).to(tl.int32), axis=0)
        if has_comp + has_raw == 0:
            # Tile the ``[H, D]`` block so each 2D store fits in UB, and write
            # ``lse`` with one vector store.  A per-head loop issues H scalar
            # ``lse`` stores, which are latency-bound on NPU and dominate the
            # kernel (~27us vs ~2us vectorized).
            offs_d = tl.arange(0, BD)
            md = offs_d < D
            zero = tl.zeros((BH, BD), dtype=tl.float32)
            for i in tl.static_range(0, (H + BH - 1) // BH):
                offs_h = i * BH + tl.arange(0, BH)
                tl.store(
                    out_ptr + t * H * D + offs_h[:, None] * D + offs_d[None, :],
                    zero,
                    mask=(offs_h < H)[:, None] & md[None, :],
                )
            offs_l = tl.arange(0, BL)
            tl.store(
                lse_ptr + t * H + offs_l,
                tl.full((BL,), -float("inf"), dtype=tl.float32),
                mask=offs_l < H,
            )


def mask_empty_partial(
    out: torch.Tensor,
    lse: torch.Tensor,
    comp_idx_local: torch.Tensor,
    raw_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Make a rank with no selected rows an exact empty contribution.

    ``out``: ``[T, H, D]``, ``lse``: ``[T, H]``; a token is empty for this
    rank when it selected neither a local comp block nor a raw-window row.
    Device-only (no host sync) so it stays graph-capturable.  On NPU the
    reductions and the masking are fused into one Triton kernel.
    """
    if _use_mask_triton(out):
        T, H, D = out.shape
        K = comp_idx_local.shape[-1]
        W = raw_idx.shape[-1]
        if T > 0:
            _mask_empty_kernel[(T,)](
                out,
                lse,
                comp_idx_local.contiguous(),
                raw_idx.contiguous(),
                K,
                W,
                H,
                D,
                triton.next_power_of_2(max(K, 1)),
                triton.next_power_of_2(max(W, 1)),
                # Keep each 2D out-tile within UB; ``lse`` is tiny so it can
                # be one store.
                min(triton.next_power_of_2(max(H, 1)), 16),
                triton.next_power_of_2(max(H, 1)),
                triton.next_power_of_2(max(D, 1)),
            )
        return out, lse
    return apply_empty_mask(out, lse, empty_partial_mask(comp_idx_local, raw_idx))


def use_merge_triton(tensor: torch.Tensor) -> bool:
    if not _HAS_TRITON or tensor.device.type != "npu":
        return False
    return os.environ.get(
        "SGLANG_GLM_CSA_DCP_MERGE_TRITON", "1"
    ).strip().lower() not in ("0", "false", "no", "off")


if _HAS_TRITON:

    @triton.jit
    def _merge_partials_kernel(
        gathered_ptr,
        sink_ptr,
        out_ptr,
        T,
        S0,
        S1,
        S2,
        D: tl.constexpr,
        WORLD: tl.constexpr,
        LOCAL: tl.constexpr,
        HAS_SINK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused post-all-to-all LSE merge.

        ``gathered`` is ``[WORLD*LOCAL, D+1, T]`` (the all-to-all output):
        row ``s*LOCAL + h`` holds source ``s``'s partial for this rank's local
        head ``h``; the last ``D`` entry along dim 1 is its LSE.  Writes
        ``[T, LOCAL, D]`` in the output dtype.  ``S0/S1/S2`` are the input
        strides, so a non-contiguous view is consumed without a copy.
        """
        pid = tl.program_id(0)
        t = pid // LOCAL
        h = pid % LOCAL
        offs = tl.arange(0, BLOCK_D)
        dmask = offs < D

        m = -float("inf")
        for s in tl.static_range(WORLD):
            lse = tl.load(
                gathered_ptr + (s * LOCAL + h) * S0 + D * S1 + t * S2
            )
            m = tl.maximum(m, lse)
        if HAS_SINK:
            m = tl.maximum(m, tl.load(sink_ptr + h))

        out_base = (t * LOCAL + h) * D
        if m <= -1e30:
            tl.store(
                out_ptr + out_base + offs,
                tl.zeros((BLOCK_D,), dtype=tl.float32),
                mask=dmask,
            )
        else:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            den = 0.0
            for s in tl.static_range(WORLD):
                base = (s * LOCAL + h) * S0
                lse = tl.load(gathered_ptr + base + D * S1 + t * S2)
                w = tl.exp(lse - m)
                val = tl.load(
                    gathered_ptr + base + offs * S1 + t * S2,
                    mask=dmask,
                    other=0.0,
                )
                acc += w * val
                den += w
            if HAS_SINK:
                den += tl.exp(tl.load(sink_ptr + h) - m)
            tl.store(out_ptr + out_base + offs, acc / den, mask=dmask)


def merge_dcp_partials_triton(
    gathered: torch.Tensor,
    sink_local: Optional[torch.Tensor],
    world_size: int,
    local_heads: int,
    head_dim: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Merge the all-to-all partials without the permute/split copies."""
    batch_size = gathered.shape[2]
    out = torch.empty(
        (batch_size, local_heads, head_dim),
        dtype=out_dtype,
        device=gathered.device,
    )
    if sink_local is None:
        sink_ptr = out  # unused; keep a valid pointer
        has_sink = False
    else:
        sink_ptr = sink_local.float().contiguous()
        has_sink = True
    block = triton.next_power_of_2(max(head_dim, 1))
    s0, s1, s2 = gathered.stride()
    _merge_partials_kernel[(batch_size * local_heads,)](
        gathered,
        sink_ptr,
        out,
        batch_size,
        s0,
        s1,
        s2,
        head_dim,
        world_size,
        local_heads,
        has_sink,
        BLOCK_D=block,
    )
    return out


def _use_remap_triton(tensor: torch.Tensor) -> bool:
    if not _HAS_TRITON or tensor.device.type != "npu":
        return False
    return os.environ.get(
        "SGLANG_GLM_CSA_DCP_REMAP_TRITON", "1"
    ).strip().lower() not in ("0", "false", "no", "off")


if _HAS_TRITON:

    @triton.jit
    def _remap_comp_kernel(
        comp_ptr,
        first_ptr,
        out_ptr,
        K: tl.constexpr,
        BPP: tl.constexpr,
        DCP: tl.constexpr,
        RANK: tl.constexpr,
        SPAN: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused global compressed-block id -> this rank's relative local id.

        One program per query row: owner check, page-interleaved global->local
        mapping and the ``-1`` mask in a single pass.
        """
        t = tl.program_id(0)
        first = tl.load(first_ptr + t).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        ci = tl.load(comp_ptr + t * K + offs, mask=mask, other=-1).to(tl.int64)
        keep = (ci >= 0) & (((ci // BPP) % DCP) == RANK)
        local = (ci // SPAN) * BPP + (ci % BPP)
        out = tl.where(keep, local - first, -1)
        tl.store(out_ptr + t * K + offs, out.to(tl.int32), mask=mask)


def remap_comp_indices_graph(
    comp_idx: torch.Tensor,
    first_local: torch.Tensor,
    blocks_per_page: int,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Graph-path remap of global compressed block ids to local relative ids.

    ``comp_idx``: ``[T, K]`` global block ids (``-1`` padding).
    ``first_local``: ``[T]`` (or ``[T, 1]``) first local physical block id of
    each row's compacted local block table.
    """
    if dcp_size == 1:
        return comp_idx.to(torch.int32)
    if _use_remap_triton(comp_idx):
        T, K = comp_idx.shape
        out = torch.empty((T, K), dtype=torch.int32, device=comp_idx.device)
        if T > 0 and K > 0:
            _remap_comp_kernel[(T,)](
                comp_idx.contiguous(),
                first_local.reshape(-1).contiguous(),
                out,
                K,
                blocks_per_page,
                dcp_size,
                dcp_rank,
                blocks_per_page * dcp_size,
                triton.next_power_of_2(K),
            )
        return out
    ci = comp_idx.to(torch.long)
    first = first_local.reshape(-1, 1)
    keep = (ci >= 0) & ((ci // blocks_per_page) % dcp_size == dcp_rank)
    span = blocks_per_page * dcp_size
    local = (ci // span) * blocks_per_page + (ci % blocks_per_page)
    return torch.where(
        keep, local - first, torch.full_like(ci, -1)
    ).to(torch.int32)
