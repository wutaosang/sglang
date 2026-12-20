# SPDX-License-Identifier: Apache-2.0
"""Ascend TP8 CSA window validation and cross-layer ring snapshots."""

from functools import partial
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from sglang.srt.kda_layout import _CHECK_INDEX, KdaCheck


@triton.jit
def _window_metadata(
    Rows,
    Prefix,
    Positions,
    Tokens,
    Mapping,
    Flags,
    SavedRows,
    Slots,
    Valid,
    LiveCount,
    Offsets,
    Cols,
    Loc,
    ZeroKeep,
    batch,
    restore_count,
    token_capacity,
    block_capacity,
    physical_capacity,
    requests,
    slots,
    token_stride,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    RING: tl.constexpr,
    WIDTH: tl.constexpr,
    PROPOSAL: tl.constexpr,
    CHECK_WINDOW: tl.constexpr,
    CHECK_PROPOSAL: tl.constexpr,
    CHECK_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_LENGTH: tl.constexpr = False,
):
    # One program owns all three sticky flags. Every lane covers one token.
    i = tl.arange(0, BLOCK)
    b = i // WIDTH
    q = i % WIDTH
    mask = b < batch
    row = tl.load(Rows + b, mask, 0).to(tl.int64)
    p = tl.load(Prefix + b, mask, 0).to(tl.int64)
    if POST_LENGTH:
        p = p - WIDTH
    pos = p + q
    end = p + WIDTH
    ok = (p >= 0) & (end <= token_capacity) & (end // RATIO <= block_capacity)
    if Positions is not None:
        if PROPOSAL:
            actual = tl.load(Positions + b, mask, 0)
            live_owner = mask & (row > 0)
            bad_start = tl.sum((live_owner & (actual != p)).to(tl.int32), 0)
            if bad_start != 0:
                tl.store(Flags + CHECK_PROPOSAL, 1)
        else:
            actual = tl.load(Positions + i, mask, 0)
            ok = ok & (actual == pos)

    # Validate the entire owner range, including the first cell of a new page.
    # OOB request/position inputs must never reach an unmasked memory access.
    live = mask & (row > 0)
    safe = live & (row < requests)
    read = safe & (pos >= 0) & (pos < token_capacity)
    physical = tl.load(Tokens + row * token_stride + pos, read, 0)
    ok = ok & read & (physical >= PAGE) & (physical < physical_capacity)
    ok = ok & ((physical % PAGE) == (pos % PAGE))
    bad_window = tl.sum((mask & (row != 0) & ~ok).to(tl.int32), 0)
    if bad_window != 0:
        tl.store(Flags + CHECK_WINDOW, 1)

    slot = tl.load(Mapping + row, safe, 0).to(tl.int64)
    slot_ok = (slot > 0) & (slot < slots)
    slot = tl.where(slot_ok, slot, 0)
    count = tl.sum((live & (q == 0)).to(tl.int32), 0)
    bad_slot = tl.sum((live & ~slot_ok).to(tl.int32), 0)
    bad_count = (restore_count != batch) & (count != restore_count)
    if (bad_slot != 0) | bad_count:
        tl.store(Flags + CHECK_SLOT, 1)

    first = mask & (q == 0)
    tl.store(SavedRows + b, row, first)
    tl.store(Slots + b, slot, first)
    tl.store(Valid + b, live, first)
    tl.store(LiveCount, count)
    if ZeroKeep is not None:
        tl.store(ZeroKeep + b, 0, first)
    # Even invalid prefixes must address a legal ring column during rollback.
    col = pos % RING
    col = tl.where(col < 0, col + RING, col)
    tl.store(Offsets + i, i, i < WIDTH)
    tl.store(Cols + i, col, mask)
    tl.store(Loc + i, slot * RING + col, mask)


@triton.jit
def _snapshot_rings(
    State,
    Index,
    Raw,
    Work,
    SavedState,
    SavedIndex,
    Slots,
    Loc,
    batch,
    layer_stride,
    work_stride,
    WIDTH: tl.constexpr,
    RING: tl.constexpr,
    D_STATE: tl.constexpr,
    D_INDEX: tl.constexpr,
    D_RAW: tl.constexpr,
    B_STATE: tl.constexpr,
    B_INDEX: tl.constexpr,
    B_RAW: tl.constexpr,
):
    # The last program for each (layer, request) stages the complete raw
    # history. Other programs back up the rows the compressor may overwrite.
    pid = tl.program_id(0)
    owner = pid // (WIDTH + 1)
    q = pid % (WIDTH + 1)
    layer = (owner // batch).to(tl.int64)
    row = owner % batch
    if q == WIDTH:
        slot = tl.load(Slots + row)
        src = (layer * layer_stride + slot * RING) * D_RAW
        dst = (layer * work_stride + row * RING) * D_RAW
        k = tl.arange(0, B_RAW)
        raw = tl.load(Raw + src + k, k < RING * D_RAW, 0)
        tl.store(Work + dst + k, raw, k < RING * D_RAW)
    else:
        src = layer * layer_stride + tl.load(Loc + row * WIDTH + q)
        dst = owner.to(tl.int64) * WIDTH + q
        i = tl.arange(0, B_STATE)
        j = tl.arange(0, B_INDEX)
        x = tl.load(State + src * D_STATE + i, i < D_STATE, 0)
        y = tl.load(Index + src * D_INDEX + j, j < D_INDEX, 0)
        tl.store(SavedState + dst * D_STATE + i, x, i < D_STATE)
        tl.store(SavedIndex + dst * D_INDEX + j, y, j < D_INDEX)


def snapshot_plan(pool, table, rows, prefix, width, role, positions, ratio, max_nblk):
    """Return a launch only for the flat request map and sticky TP8 check ABI."""
    ring = pool.csa_ring_pool
    tokens = table.req_to_token
    mapping = getattr(table, "req_index_to_mamba_index_mapping", None)
    flags = getattr(getattr(pool, "mamba_pool", pool), "kda_failures", None)
    bs = rows.numel()
    proposal = role == "proposal"
    if (
        not getattr(table, "holds_state_slots", False)
        or not isinstance(mapping, torch.Tensor)
        or flags is None
        or flags.shape != (len(KdaCheck),)
        or flags.dtype != torch.bool
        or not 0 < bs * width <= 1024
        or rows.ndim != 1
        or prefix.shape != rows.shape
        or tokens.ndim != 2
        or tokens.stride(1) != 1
        or mapping.shape != (tokens.shape[0],)
        or tokens.dtype not in (torch.int32, torch.int64)
        or tokens.device != rows.device
        or (
            positions is not None
            and (
                positions.ndim != 1
                or (
                    positions.numel() != bs
                    if proposal
                    else positions.numel() < bs * width
                )
            )
        )
        or any(
            t.dtype not in (torch.int32, torch.int64)
            or not t.is_contiguous()
            or t.device != rows.device
            for t in (rows, prefix, mapping, positions)
            if t is not None
        )
    ):
        return None
    state, idx, raw, work = (
        ring.state,
        ring.idx_state,
        ring.raw_state,
        pool.csa_raw_batch,
    )
    if (
        not flags.is_contiguous()
        or flags.device != rows.device
        or any(
            t.ndim != 4 or not t.is_contiguous() or t.device != rows.device
            for t in (state, idx, raw, work)
        )
        or state.shape[:3] != idx.shape[:3]
        or state.shape[:3] != raw.shape[:3]
        or raw.shape[1:3] != (pool.csa_num_request_slots, pool.csa_ring_size)
        or work.shape[0] != raw.shape[0]
        or work.shape[2:] != raw.shape[2:]
        or state.dtype != torch.float32
        or idx.dtype != torch.float32
        or raw.dtype != torch.bfloat16
        or work.dtype != raw.dtype
        or max(state.shape[-1], idx.shape[-1], raw.shape[-1] * pool.csa_ring_size)
        > 8192
    ):
        return None
    return partial(
        _snapshot,
        pool,
        rows,
        prefix,
        width,
        role,
        positions,
        tokens,
        mapping,
        flags,
        ratio,
        max_nblk,
    )


def _snapshot(
    pool,
    rows,
    prefix,
    width,
    role,
    positions,
    tokens,
    mapping,
    flags,
    ratio,
    max_nblk,
    storage,
    restore_count,
    *,
    post_length=False,
):
    bs, ring_size = rows.numel(), pool.csa_ring_size
    # One open window per pool, stream-ordered through commit. Cache the
    # last shape per role so alternating teacher/proposal widths stay warm.
    cache = getattr(pool, "_csa_window_metadata", None)
    if cache is None:
        cache = pool._csa_window_metadata = {}
    key = (bs, width, rows.dtype, prefix.dtype, rows.device)
    previous, snap = cache.get(role, (None, None))
    if previous != key:
        slots = rows.new_empty(bs, dtype=torch.int64)
        snap = SimpleNamespace(
            rows=torch.empty_like(
                rows, dtype=torch.int64 if role == "target" else rows.dtype
            ),
            slots=slots,
            cols=slots.new_empty((bs, width)),
            loc=slots.new_empty((bs, width)),
            width=width,
            offsets=slots.new_empty(width),
            valid=rows.new_empty(bs, dtype=torch.bool),
            live_count=slots.new_empty(()),
            zero_keep=None if role == "target" else torch.empty_like(prefix),
        )
        cache[role] = (key, snap)
    snap = SimpleNamespace(**vars(snap), restore_count=restore_count)
    slots, loc = snap.slots, snap.loc
    blocks = min(pool.csa_comp_kv[0].shape[0], pool.csa_idx_comp_kv[0].shape[0])
    _window_metadata[(1,)](
        rows,
        prefix,
        positions,
        tokens,
        mapping,
        flags,
        snap.rows,
        slots,
        snap.valid,
        snap.live_count,
        snap.offsets,
        snap.cols,
        loc,
        snap.zero_keep,
        bs,
        restore_count,
        tokens.shape[1],
        min(tokens.shape[1] // ratio, max_nblk),
        blocks * ratio,
        tokens.shape[0],
        pool.csa_num_request_slots,
        tokens.stride(0),
        ratio,
        pool.csa_page_size,
        ring_size,
        width,
        role == "proposal",
        _CHECK_INDEX[KdaCheck.WINDOW],
        _CHECK_INDEX[KdaCheck.PROPOSAL],
        _CHECK_INDEX[KdaCheck.SLOT],
        max(32, triton.next_power_of_2(bs * width)),
        post_length,
    )
    ring = pool.csa_ring_pool
    state, idx, raw, work = (
        ring.state,
        ring.idx_state,
        ring.raw_state,
        pool.csa_raw_batch,
    )
    _snapshot_rings[(state.shape[0] * bs * (width + 1),)](
        state,
        idx,
        raw,
        work,
        storage[0],
        storage[1],
        slots,
        loc,
        bs,
        raw.shape[1] * ring_size,
        work.shape[1] * ring_size,
        width,
        ring_size,
        state.shape[-1],
        idx.shape[-1],
        raw.shape[-1],
        triton.next_power_of_2(state.shape[-1]),
        triton.next_power_of_2(idx.shape[-1]),
        triton.next_power_of_2(raw.shape[-1] * ring_size),
    )
    return snap
