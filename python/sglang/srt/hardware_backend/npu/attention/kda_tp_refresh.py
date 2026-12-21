# SPDX-License-Identifier: Apache-2.0
"""Prepare TP8 decode and verify metadata once, before the first KDA layer."""

import torch
import triton
import triton.language as tl
from sglang.srt.kda_layout import KdaCheck, _CHECK_INDEX


@triton.jit
def _owner_desc(
    Requests,
    Mapping,
    Positions,
    Binding,
    Out,
    EpRows,
    owner,
    capacity,
    num_requests,
    WIDTH: tl.constexpr,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    mask = i < B
    req = tl.load(Requests + i, mask, 0)
    start = tl.load(Positions + i, mask, 0).to(tl.int64)
    if WIDTH == 1:
        start -= 1
    live = req > 0
    # Write the EP mask contiguously in owner-local token order, including
    # holes and idle ranks. Only request IDs determine which rows are live.
    if WIDTH == 1:
        tl.store(EpRows + i, live, mask)
    else:
        t = tl.arange(0, TOKEN_BLOCK)
        token_mask = t < B * WIDTH
        token_req = tl.load(Requests + t // WIDTH, token_mask, 0)
        tl.store(EpRows + t, token_req > 0, token_mask)
    u = tl.load(Mapping + req, live & (req < num_requests), 0).to(tl.int64)
    slot = tl.minimum(tl.maximum(u, 0), capacity)
    stride = capacity + 1
    row = tl.load(Binding + slot)
    generation = tl.load(Binding + stride + slot)
    prefix = tl.load(Binding + 2 * stride + slot)
    bound = (req == row) & (start == prefix) & (u > 0) & (u <= capacity)
    k = tl.where(bound, u + owner * capacity, -1)
    # A stale live request must fail on every peer, never turn into padding.
    tl.store(Out + 4 * i, tl.where(live, k, 0), mask)
    tl.store(Out + 4 * i + 1, tl.where(live, generation, 0), mask)
    tl.store(Out + 4 * i + 2, tl.where(live, start, 0), mask)
    tl.store(Out + 4 * i + 3, tl.where(live, WIDTH, 0), mask)


@triton.jit
def _refresh_rows(
    Desc,
    Generation,
    Lazy,
    Flags,
    Src,
    Dst,
    Pad,
    Slots,
    Query,
    Pending,
    History,
    Ready,
    Prefix,
    rank,
    capacity,
    WIDTH: tl.constexpr,
    B: tl.constexpr,
    PEERS: tl.constexpr,
    BLOCK: tl.constexpr,
    DESCRIPTOR: tl.constexpr,
    PENDING: tl.constexpr,
):
    # One program observes all eight owners. Every output, including the
    # unused tail, is overwritten on every graph replay.
    i = tl.arange(0, BLOCK)
    mask = i < 8 * B
    k = tl.load(Desc + 4 * i, mask, 0)
    gen = tl.load(Desc + 4 * i + 1, mask, 0)
    start = tl.load(Desc + 4 * i + 2, mask, 0)
    width = tl.load(Desc + 4 * i + 3, mask, 0)
    owner = i // B
    lo = owner * capacity
    inside = (k > lo) & (k <= lo + capacity)
    slot = tl.where(inside, k, 0).to(tl.int32)
    current = tl.load(Generation + slot)
    # Compare only within the owner's B rows. Never narrow an untrusted k.
    j = tl.arange(0, PEERS)
    peer = owner[:, None] * B + j[None, :]
    other = tl.load(Desc + 4 * peer, mask[:, None] & (j[None, :] < B), 0)
    unique = tl.sum((other == k[:, None]).to(tl.int32), 1) == 1
    live = width != 0
    valid = (
        inside & unique & (width == WIDTH) & (gen > 0) & (start >= 0) & (gen == current)
    )
    bad = tl.sum((live & ~valid).to(tl.int32), 0)
    # Sticky error bits belong to the pool and survive later good replays.
    tl.store(Flags + DESCRIPTOR, 1, bad != 0)
    if Src is None:
        # Mode B consumes rank-major slots directly, including interior holes.
        # Do not touch the packed path's optional permutation/offset buffers.
        dst = i
    else:
        # Stable partition. B <= 16 bounds the reduction to 128 rows.
        prefix = tl.sum(((i[None, :] <= i[:, None]) & valid[None, :]).to(tl.int32), 1)
        count = tl.sum(valid.to(tl.int32), 0)
        dst = tl.where(valid, prefix - 1, count + i - prefix)
        tl.store(Dst + i, dst, mask)
        tl.store(Src + dst, i, mask)
        tl.store(Pad + i, i >= count, mask)
        tl.store(Query + i, tl.minimum(i, count) * WIDTH, mask)
        tl.store(Query + 8 * B, count * WIDTH)
    tl.store(Slots + dst, tl.where(valid, slot, -1), mask)
    if WIDTH == 1:
        # Only valid, unique owner-local slots can advance the committed prefix.
        local = valid & (owner == rank)
        u = tl.where(local, slot - lo, 0)
        pos = tl.load(Prefix + u, local, 0)
        tl.store(Prefix + u, pos + 1, local)
    else:
        q = tl.load(Lazy + slot, valid, 0)
        bad_q = tl.sum(((q < 0) | (q > WIDTH)).to(tl.int32), 0)
        tl.store(Flags + PENDING, 1, bad_q != 0)
        tl.store(Ready, (bad == 0) & (bad_q == 0))
        q = tl.minimum(tl.maximum(q, 0), WIDTH)
        tl.store(Pending + dst, q, mask)
        tl.store(History + dst, tl.where(q > 0, q, WIDTH), mask)


def try_refresh(rows, requests, req_pool, positions):
    """Return the local EP mask or None before launching any collective."""
    pool = rows.pool
    flags = getattr(getattr(pool, "mamba_pool", pool), "kda_failures", None)
    mapping = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
    lazy = getattr(pool, "megakda_lazy_pending", None)
    binding, generation = pool.kda_owner_binding, pool.kda_generation
    b, width, cap = rows.bucket, rows.width, rows.capacity
    if (
        rows._diag is not None
        or rows.group.world_size != 8
        or b > 16
        or width > 16
        or flags is None
        or flags.numel() != len(KdaCheck)
        or (width > 1 and (lazy is None or lazy.numel() != generation.numel() + 1))
        or binding.shape != (3, cap + 1)
        or generation.numel() >= 2**31
        or not isinstance(mapping, torch.Tensor)
        or mapping.ndim != 1
        or requests.shape != (b,)
        or positions.shape != (b,)
        or any(
            t.device != rows.desc.device or not t.is_contiguous()
            for t in (mapping, requests, positions, flags, lazy, binding, generation)
            if t is not None
        )
    ):
        return None

    ep_rows = torch.empty(b * width, device=rows.desc.device, dtype=torch.bool)
    local = torch.empty_like(rows.desc[:b])
    _owner_desc[(1,)](
        requests,
        mapping,
        positions,
        binding,
        local,
        ep_rows,
        rows.group.rank_in_group,
        cap,
        mapping.numel(),
        width,
        b,
        16,
        triton.next_power_of_2(b * width),
    )
    rows.group.all_gather_into_tensor(rows.desc, local)
    _refresh_rows[(1,)](
        rows.desc,
        generation,
        lazy,
        flags,
        None if rows.fused else rows.src,
        None if rows.fused else rows.dst,
        None if rows.fused else rows.pad,
        rows.slots,
        rows.query_start_loc,
        rows.pending,
        rows.history,
        rows.ready,
        binding[2],
        rows.group.rank_in_group,
        cap,
        width,
        b,
        triton.next_power_of_2(b),
        triton.next_power_of_2(8 * b),
        _CHECK_INDEX[KdaCheck.DESCRIPTOR],
        _CHECK_INDEX[KdaCheck.PENDING],
    )
    rows._replay_gather = None
    return ep_rows
