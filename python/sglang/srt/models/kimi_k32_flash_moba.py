# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.2-Flash MoBA routing and NPU block-sparse attention helpers.

The operators in this module are deliberately kept outside
``kimi_k32_flash.py``: the routing cache update and block selection are the
K3.2-specific pieces that can later be moved to ``sgl-kernel-npu`` after the
model path has been validated.  The attention kernel itself is the existing
generic block-sparse attention operator; its block IDs are the logical 4-token
blocks selected here.
"""

from __future__ import annotations

from typing import Optional

import torch

MOBA_BLOCK_SIZE = 4
MOBA_TOPK = 512
# The CANN generic block-sparse attention paged-KV layout always stores 128
# tokens per physical page (PA_BBND [P, 128, Hkv, D]).  SGLang may use a
# larger page size, in which case each physical SGLang page contributes several
# consecutive 128-token kernel pages.
GBSA_PAGE_SIZE = 128

# Bound the routing score matrix.  At 250k context a request has ~62k routing
# blocks; one score tile stays small regardless of the number of query rows.
_ROUTE_SCORE_ELEMENTS = 4 << 20
_ROUTE_GATHER_BLOCKS = 1 << 16
_ROUTE_CHUNK_BLOCKS = 1 << 13


def moba_num_route_blocks(
    k_buffer: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
) -> int:
    """Number of 4-token routing blocks in a layer's physical KV buffer.

    The NPU pool exposes a per-layer view as either ``[slots, H, D]`` (FIA)
    or ``[pages, page_size, H, D]`` (stacked); counting elements avoids relying
    on a particular leading dimension.  K3.2 has one shared KV head.
    """
    if k_buffer.numel() % (num_kv_heads * head_dim) != 0:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA KV buffer element count is not a multiple "
            f"of {num_kv_heads} * {head_dim}."
        )
    num_slots = k_buffer.numel() // (num_kv_heads * head_dim)
    return (num_slots + block_size - 1) // block_size


def ensure_moba_route_cache(
    route_cache: Optional[torch.Tensor],
    k_buffer: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    scratch_rows: int = 1,
) -> torch.Tensor:
    """Return a ``[route_blocks + scratch_rows, head_dim]`` cache.

    The trailing rows are scratch targets for the graph-safe routing update:
    padded decode rows write their unchanged values there, so they can never
    race a real request that targets block 0.  Real routing block ids always
    stay in the first ``route_blocks`` rows.  A decode graph reserves one
    scratch row per padded batch row so every update target is unique; the
    larger allocation is made by the capture-preparation hook.

    A growing or dtype-changing KV pool can be addressed through the same
    physical slot indices as before.  Preserve those populated rows when the
    device is unchanged; rows for newly allocated blocks are written before
    they can be selected.  If the existing cache already covers the buffer,
    reuse it without clearing any routing keys.
    """
    num_route_blocks = moba_num_route_blocks(
        k_buffer,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
    )
    required_rows = num_route_blocks + max(1, int(scratch_rows))
    if (
        route_cache is not None
        and route_cache.ndim == 2
        and route_cache.shape[0] >= required_rows
        and route_cache.shape[1] == head_dim
        and route_cache.dtype == k_buffer.dtype
        and route_cache.device == k_buffer.device
    ):
        return route_cache
    new_cache = torch.empty(
        (required_rows, head_dim),
        dtype=k_buffer.dtype,
        device=k_buffer.device,
    )
    if route_cache is not None and route_cache.device == new_cache.device:
        if route_cache.ndim == 2 and route_cache.shape[1] == head_dim:
            rows = min(route_cache.shape[0], new_cache.shape[0])
            new_cache[:rows].copy_(route_cache[:rows].to(new_cache.dtype))
    return new_cache


def moba_kv_cache_pages(
    k_buffer: torch.Tensor,
    *,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """View a per-layer K buffer as the kernel's 128-token paged layout.

    ``k_buffer`` may be the FIA per-layer view ``[slots, H, D]`` or the
    stacked NPU layout ``[pages, SGLang_page, H, D]``.  Return one contiguous
    ``[kernel_pages, kernel_page, H, D]`` view; K is also V for K3.2.
    """
    if page_size % GBSA_PAGE_SIZE != 0:
        raise ValueError(
            f"MoBA KV page size must be a multiple of {GBSA_PAGE_SIZE}; "
            f"got {page_size}."
        )
    elements_per_slot = num_kv_heads * head_dim
    if k_buffer.numel() % elements_per_slot != 0:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA KV buffer element count is not a multiple "
            f"of {elements_per_slot}."
        )
    num_slots = k_buffer.numel() // elements_per_slot
    if num_slots % page_size != 0:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA KV buffer has a partial SGLang page; "
            f"got {num_slots} slots for page_size={page_size}."
        )
    return k_buffer.reshape(
        num_slots // page_size, page_size, num_kv_heads, head_dim
    )


def reorder_moba_query(
    query: torch.Tensor,
    num_heads: int,
    *,
    main_dim: int = 192,
    tail_dim: int = 64,
) -> torch.Tensor:
    """Convert checkpoint query rows to ``[token, head, main|tail]`` order.

    The checkpoint stores one ``query`` matrix whose output rows are all
    heads' 192-wide main parts followed by all heads' 64-wide tail parts.
    Splitting by head before concatenation is required; a single
    ``view(tokens, num_heads, 256)`` would mix rows from different heads.
    """
    main, tail = query.split(
        [num_heads * main_dim, num_heads * tail_dim], dim=-1
    )
    return torch.cat(
        [
            main.view(query.shape[0], num_heads, main_dim),
            tail.view(query.shape[0], num_heads, tail_dim),
        ],
        dim=-1,
    )


def build_moba_page_table(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    max_seq_len: int,
    *,
    page_size: int = GBSA_PAGE_SIZE,
) -> torch.Tensor:
    """Map logical 128-token KV pages to physical kernel page ids.

    SGLang may allocate a larger page (for example 256 tokens); in that case
    each SGLang page is a contiguous group of kernel pages, so a token slot's
    kernel page id is simply ``slot // 128``.
    """
    if page_size != GBSA_PAGE_SIZE:
        raise ValueError(
            f"build_moba_page_table expects page_size={GBSA_PAGE_SIZE}, got {page_size}."
        )
    max_pages = (max_seq_len + page_size - 1) // page_size
    return (
        req_to_token[
            req_indices.long(),
            : max_pages * page_size : page_size,
        ].to(torch.int32)
        // page_size
    ).clamp(min=0).contiguous()


def moba_request_slices(
    seq_lens,
    req_rows,
    *,
    num_real: int,
) -> list[tuple[int, int, int, int]]:
    """Map active batch rows to ``(request_index, start, end, kv_len)``.

    ``seq_lens`` and ``req_rows`` cover the metadata requests in order.  A DP
    batch can carry zero-length dummy requests (``seq_len == 0``), and MLP sync
    padding can append rows after the real token prefix (``num_real``).  Only
    active, positive-length requests become slices; padded rows are skipped and
    callers must scatter outputs back to the original row positions.
    """
    request_slices: list[tuple[int, int, int, int]] = []
    row_cursor = 0
    for i, (seq_len, num_rows) in enumerate(zip(seq_lens, req_rows)):
        seq_len = int(seq_len)
        num_rows = int(num_rows)
        if num_rows <= 0 or row_cursor >= num_real:
            row_cursor += max(num_rows, 0)
            continue
        end = min(row_cursor + num_rows, num_real)
        if seq_len > 0 and end > row_cursor:
            request_slices.append((i, row_cursor, end, seq_len))
        row_cursor = end
    return request_slices


def update_moba_route_cache(
    k_buffer: torch.Tensor,
    route_cache: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    *,
    block_size: int = MOBA_BLOCK_SIZE,
    num_tokens: int | None = None,
) -> None:
    """Refresh the block-mean routing keys for blocks completed this forward.

    ``k_buffer`` is the token-major K cache (K is also V for these layers) and
    ``route_cache`` is indexed by ``slot // block_size``.  The caller guarantees
    that a page is a multiple of ``block_size`` tokens, so the four slots of a
    block are contiguous.  ``positions`` are absolute token positions.
    """
    if num_tokens is None:
        num_tokens = positions.shape[0]
    if num_tokens <= 0 or route_cache is None:
        return
    positions = positions[:num_tokens]
    out_cache_loc = out_cache_loc[:num_tokens]
    complete = positions % block_size == block_size - 1
    if not complete.any():
        return
    slots = out_cache_loc[complete].long()
    # A token at the end of a block always has slot % block_size == block_size-1
    # because pages are block aligned.  Guard the invariant explicitly: routing
    # cache updates must never silently read across a page boundary.
    if bool((slots % block_size != block_size - 1).any()):
        raise RuntimeError(
            "Kimi-K3.2-Flash MoBA routing cache requires block-aligned KV "
            "pages; received a token slot that is not at a block end."
        )
    offsets = torch.arange(block_size, device=slots.device)
    rows = k_buffer[slots[:, None] - (block_size - 1) + offsets[None, :]]
    means = rows.float().mean(dim=1)
    # A real KV pool keeps the head axis: [slots, 1, dim] -> [blocks, 1, dim].
    # The routing cache is kept as [blocks, dim] because this architecture's
    # full-attention layers have one shared KV head.
    if means.ndim == 3 and means.shape[1] == 1:
        means = means.squeeze(1)
    route_cache[slots // block_size] = means.to(route_cache.dtype)


def update_moba_route_cache_graph_safe(
    k_buffer: torch.Tensor,
    route_cache: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    seq_lens: Optional[torch.Tensor] = None,
    *,
    block_size: int = MOBA_BLOCK_SIZE,
    num_tokens: int | None = None,
) -> None:
    """Refresh completed block-mean keys without host control flow.

    This is the decode-graph variant of :func:`update_moba_route_cache`.  A
    decode step has one token per request, so every row can be handled with
    fixed-shape tensor operations: a data-dependent mask selects completed real
    blocks, padded rows target the reserved scratch row, and the existing rows
    are preserved by an ``index_select``/``torch.where``/``index_copy_``
    update.  Neither the number of completed blocks nor the padded-row count
    is read on the host.

    ``seq_lens`` marks real rows (``> 0``); when omitted, a positive position is
    used instead.  Callers must pass the live device tensors/tables that the
    graph runner refreshes before replay.  ``route_cache`` must have the extra
    scratch rows produced by :func:`ensure_moba_route_cache`; with one scratch
    row per padded batch row the update never submits duplicate write indices.
    """
    if num_tokens is None:
        num_tokens = positions.shape[0]
    if num_tokens <= 0 or route_cache is None:
        return
    positions = positions[:num_tokens]
    out_cache_loc = out_cache_loc[:num_tokens].long()
    if seq_lens is None:
        real_rows = positions > 0
    else:
        real_rows = seq_lens[:num_tokens] > 0
    complete = positions % block_size == block_size - 1
    real = real_rows & complete
    offsets = torch.arange(block_size, device=positions.device)
    if k_buffer.ndim == 3 and k_buffer.shape[1] == 1:
        k_rows = k_buffer[:, 0, :]
    elif k_buffer.ndim == 2:
        k_rows = k_buffer
    else:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA KV buffer must be [slots, head_dim] or "
            f"[slots, 1, head_dim], got {tuple(k_buffer.shape)}."
        )
    if k_rows.shape[0] < block_size:
        return
    num_route_blocks = (k_rows.shape[0] + block_size - 1) // block_size
    if route_cache.shape[0] < num_route_blocks + 1:
        return
    # Padded rows carry dummy cache slots (often zero).  Clamp the gather to a
    # valid block end so the recorded graph never reads outside the buffer;
    # their computed means are masked out below.  Use a flat index_select
    # rather than advanced indexing: the NPU kernel path handles the 1-D
    # gather form without relying on multi-dimensional IndexPut support.
    gather_slots = out_cache_loc.clamp(min=block_size - 1, max=k_rows.shape[0] - 1)
    starts = gather_slots - (block_size - 1)
    flat_indices = (starts[:, None] + offsets[None, :]).reshape(-1)
    rows = k_rows.index_select(0, flat_indices).view(
        num_tokens, block_size, k_rows.shape[1]
    )
    means = rows.float().mean(dim=1).to(route_cache.dtype)
    # Give every padded row its own scratch row when the capture-preparation
    # hook reserved enough capacity.  On a legacy one-row cache fall back to
    # all padded rows writing that row's previous value back (duplicates of
    # identical data), which keeps the routing blocks correct.
    scratch_base = num_route_blocks
    scratch_rows = route_cache.shape[0] - scratch_base
    row_ids = torch.arange(num_tokens, device=positions.device)
    pad_target = scratch_base + (row_ids % scratch_rows)
    block_target = (out_cache_loc.clamp_min(0) // block_size).clamp(
        max=num_route_blocks - 1
    )
    target = torch.where(real, block_target, pad_target)
    target = target.clamp(max=route_cache.shape[0] - 1)
    old = route_cache.index_select(0, target)
    route_cache.index_copy_(0, target, torch.where(real[:, None], means, old))


def rebuild_moba_route_keys(
    k_buffer: torch.Tensor,
    route_cache: torch.Tensor,
    route_ids: torch.Tensor,
    *,
    block_size: int = MOBA_BLOCK_SIZE,
) -> None:
    """Restore complete-block means from the receiver's physical KV slots."""
    k_rows = k_buffer.reshape(-1, k_buffer.shape[-1])
    offsets = torch.arange(block_size, device=k_rows.device)
    for block_ids in route_ids.long().split(_ROUTE_CHUNK_BLOCKS):
        slots = block_ids[:, None] * block_size + offsets
        means = k_rows[slots].float().mean(dim=1).to(route_cache.dtype)
        route_cache.index_copy_(0, block_ids, means)


def _select_moba_blocks_gathered(
    q_pooled: torch.Tensor,
    cur_blocks: torch.Tensor,
    route_ids: torch.Tensor,
    route_cache: torch.Tensor,
    topk: int,
    max_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    num_rows = q_pooled.shape[0]
    history = topk - 1
    keys = route_cache.index_select(0, route_ids[:max_blocks].long()).float()
    k = min(history, max_blocks)
    selected = torch.full(
        (num_rows, k), -1, dtype=torch.int32, device=device
    )
    columns = torch.arange(max_blocks, device=device)
    tile_rows = max(1, min(num_rows, _ROUTE_SCORE_ELEMENTS // max_blocks))
    for lo in range(0, num_rows, tile_rows):
        hi = min(lo + tile_rows, num_rows)
        scores = q_pooled[lo:hi].float() @ keys.t()
        scores.masked_fill_(
            columns[None, :] >= cur_blocks[lo:hi, None], float("-inf")
        )
        picked = scores.topk(k, dim=-1).indices
        picked = torch.where(
            picked < cur_blocks[lo:hi, None],
            picked,
            torch.full_like(picked, -1),
        )
        selected[lo:hi] = picked.to(torch.int32)
    return selected


def _select_moba_blocks_chunked(
    q_pooled: torch.Tensor,
    cur_blocks: torch.Tensor,
    route_ids: torch.Tensor,
    route_cache: torch.Tensor,
    topk: int,
    max_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Memory-bounded fallback for contexts beyond ~260k tokens.

    The gathered path is one GEMM per query tile and is what the 250k serving
    profile uses.  Beyond that, route keys are gathered in column chunks and
    merged into a running top-k so neither the gathered keys nor the score
    matrix grows with the full context.
    """
    num_rows = q_pooled.shape[0]
    history = topk - 1
    selected = torch.full(
        (num_rows, history), -1, dtype=torch.int32, device=device
    )
    # Keep the running selection and one score chunk in a small row tile.
    tile_rows = max(1, min(num_rows, 8))
    for lo in range(0, num_rows, tile_rows):
        hi = min(lo + tile_rows, num_rows)
        rows = q_pooled[lo:hi].float()
        row_cur = cur_blocks[lo:hi, None]
        best_values = torch.full(
            (hi - lo, history), float("-inf"), device=device, dtype=torch.float32
        )
        best_indices = torch.full(
            (hi - lo, history), -1, device=device, dtype=torch.int32
        )
        for start in range(0, max_blocks, _ROUTE_CHUNK_BLOCKS):
            stop = min(start + _ROUTE_CHUNK_BLOCKS, max_blocks)
            chunk_ids = route_ids[start:stop].long()
            chunk_keys = route_cache.index_select(0, chunk_ids).float()
            chunk_scores = rows @ chunk_keys.t()
            chunk_cols = torch.arange(start, stop, device=device)
            chunk_scores.masked_fill_(chunk_cols[None, :] >= row_cur, float("-inf"))
            candidate_values = torch.cat([best_values, chunk_scores], dim=1)
            candidate_indices = torch.cat(
                [best_indices, chunk_cols[None, :].expand(hi - lo, -1)], dim=1
            )
            best_values, positions = candidate_values.topk(history, dim=-1)
            best_indices = candidate_indices.gather(1, positions)
        best_indices = torch.where(
            best_indices < row_cur,
            best_indices,
            torch.full_like(best_indices, -1),
        )
        selected[lo:hi] = best_indices.to(torch.int32)
    return selected


def select_moba_blocks(
    q_pooled: torch.Tensor,
    positions: torch.Tensor,
    route_ids: torch.Tensor,
    route_cache: torch.Tensor,
    *,
    block_size: int = MOBA_BLOCK_SIZE,
    topk: int = MOBA_TOPK,
) -> torch.Tensor:
    """Select the current block plus ``topk - 1`` earlier blocks per query.

    Returns int32 ``[num_rows, topk]`` with the current block first and -1
    padding for shorter histories.  ``route_ids[b]`` maps logical block ``b``
    of this request to its physical routing-cache entry.
    """
    num_rows = q_pooled.shape[0]
    device = q_pooled.device
    block_ids = torch.full(
        (num_rows, topk), -1, dtype=torch.int32, device=device
    )
    if num_rows == 0:
        return block_ids
    cur_blocks = torch.div(positions, block_size, rounding_mode="floor")
    # The current block is always read (causally masked by the attention
    # kernel).  Only earlier complete blocks participate in the top-k.
    block_ids[:, 0] = cur_blocks.to(torch.int32)
    max_blocks = int(cur_blocks.max().item())
    if max_blocks <= 0:
        return block_ids

    if max_blocks <= _ROUTE_GATHER_BLOCKS:
        selected = _select_moba_blocks_gathered(
            q_pooled,
            cur_blocks,
            route_ids,
            route_cache,
            topk,
            max_blocks,
            device,
        )
        width = selected.shape[1]
    else:
        selected = _select_moba_blocks_chunked(
            q_pooled,
            cur_blocks,
            route_ids,
            route_cache,
            topk,
            max_blocks,
            device,
        )
        width = selected.shape[1]
    block_ids[:, 1 : 1 + width] = selected
    return block_ids


def moba_block_sparse_attention(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    pages: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    num_kv_heads: int,
    page_size: int,
    block_size: int,
    max_seqlen_q: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Run the NPU generic block-sparse attention kernel for MoBA.

    ``block_ids`` is int32 ``[total_rows, 512]`` (current block first, -1 pad)
    and ``pages`` maps the request's logical 128-token KV pages to physical
    page ids.  The kernel's right-aligned causal mask supplies the per-row
    causal mask; every block in the list is read, while the current block's
    future tokens are masked.  Unlike the old Python fallback, this never
    materializes the query or key tensors in their expanded per-head form.
    """
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "Kimi-K3.2-Flash MoBA block-sparse attention requires FP16/BF16 "
            f"queries; got {q.dtype}."
        )
    if k_buffer.dtype != q.dtype:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA block-sparse attention requires the query "
            f"and KV dtypes to match (got q={q.dtype}, kv={k_buffer.dtype})."
        )
    if page_size % GBSA_PAGE_SIZE != 0:
        raise ValueError(
            "Kimi-K3.2-Flash generic block-sparse attention requires the "
            f"SGLang KV page size to be a multiple of {GBSA_PAGE_SIZE} tokens; "
            f"got page_size={page_size}."
        )
    k_cache = moba_kv_cache_pages(
        k_buffer,
        page_size=GBSA_PAGE_SIZE,
        num_kv_heads=num_kv_heads,
        head_dim=q.shape[2],
    )
    num_pages = k_cache.shape[0]
    if pages.shape[1] > num_pages:
        raise ValueError(
            "Kimi-K3.2-Flash MoBA page table needs "
            f"{pages.shape[1]} kernel pages, but the KV cache has only "
            f"{num_pages}; increase --max-total-tokens or lower the context length."
        )
    from sgl_kernel_npu.operators import attention

    sorted_ids, valid_counts = attention.qsa_sort_count_groups(
        block_ids.contiguous()
    )
    # Build the schedule from the sorted IDs and actual valid counts so short
    # rows schedule fewer selected blocks.
    schedule = attention.generic_block_sparse_attention_metadata(
        sorted_ids,
        valid_counts,
        q.shape[1],
        num_kv_heads,
        q.shape[2],
        [1, block_size],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=pages.shape[1] * GBSA_PAGE_SIZE,
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seq_lens,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        residual_block_mode=0,
        is_consistent_topk=False,
        softmax_precision=0,
    )

    out, _ = attention.generic_block_sparse_attention(
        q.contiguous(),
        k_cache,
        k_cache,
        sorted_ids,
        valid_counts,
        [1, block_size],
        metadata=schedule,
        block_table=pages,
        softmax_scale=softmax_scale,
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seq_lens,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        residual_block_mode=0,
        is_consistent_topk=False,
        softmax_precision=0,
    )
    return out
