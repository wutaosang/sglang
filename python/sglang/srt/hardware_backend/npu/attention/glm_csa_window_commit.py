# SPDX-License-Identifier: Apache-2.0
"""Commit a CSA speculative window in owner order, including graph-padded NEXTN batches."""

import torch
import triton
import triton.language as tl
from sglang.srt.kda_layout import KdaCheck

_ACCEPT_FLAG = list(KdaCheck).index(KdaCheck.ACCEPT)


@triton.jit
def _csa_commit_rows(
    OpenRows,
    Slots,
    Rows,
    Accept,
    Counts,
    Failures,
    n,
    restore_count,
    bs,
    width,
    accept_offset,
    FLAG: tl.constexpr,
    BLOCK: tl.constexpr,
    PADDED: tl.constexpr = False,
):
    # A single program validates the whole submission before publishing any
    # acceptance counts. The stable rank skips holes without sorting on device.
    i = tl.arange(0, BLOCK)
    # The saved request IDs define the live lanes, including interior holes.
    # Reuse the order check's load instead of round-tripping a separate bool mask.
    expected = tl.load(OpenRows + i, i < bs, 0)
    live = (expected > 0).to(tl.int32)
    slots = tl.load(Slots + i, i < bs, 0).to(tl.int32)
    before = i[:, None] > i[None, :]
    if PADDED:
        # Captured inputs have one lane per physical owner. Ignore reserved
        # rows for acceptance but restore their ring cells once.
        rank = i
        active = i < bs
        submit = active & (live != 0)
    else:
        rank = tl.sum((before & (live[None, :] != 0)).to(tl.int32), axis=1)
        total = tl.sum(live, axis=0)
        rank = tl.where(live != 0, rank, total + i - rank)
        active = (i < bs) & (rank < restore_count)
        submit = active & (rank < n)
    actual = tl.load(Rows + rank, submit, 0)
    accepted = tl.load(Accept + rank, submit, 0) + accept_offset
    # Two live owners may not write to the same slot. Multiple padding lanes
    # may deliberately point to the reserved slot, so only coalesce their writes.
    alias = before & active[None, :] & (slots[:, None] == slots[None, :])
    repeated = tl.sum(alias.to(tl.int32), axis=1) > 0
    bad = submit & ((actual != expected) | (accepted < 0) | (accepted > width))
    bad = bad | (submit & ((slots == 0) | repeated))
    ok = tl.sum(bad.to(tl.int32), 0) == 0
    if not PADDED:
        ok = ok & (n == total) & (n <= restore_count)
    if not ok:
        tl.store(Failures + FLAG, 1)
    accepted = tl.where(ok & submit, accepted.to(tl.int32), 0)
    # -1 skips padding outside restore_count. -2 requests a unique writer
    # for overlapping rejected rows, including duplicate reserved slots.
    count = tl.where(active, tl.where(repeated, -2, accepted), -1)
    tl.store(Counts + i, count, i < bs)


@triton.jit
def _csa_commit_window(
    Counts,
    Loc,
    State,
    Index,
    Raw,
    Work,
    SavedState,
    SavedIndex,
    bank_rows,
    work_rows,
    tokens,
    WIDTH: tl.constexpr,
    RING: tl.constexpr,
    D_STATE: tl.constexpr,
    D_INDEX: tl.constexpr,
    D_RAW: tl.constexpr,
    PUBLISH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each instance owns one (layer, batch row, token) in the open window.
    token = tl.program_id(0)
    layer = tl.program_id(1)
    row = token // WIDTH
    accepted = tl.load(Counts + row)
    if accepted != -1:
        loc = tl.load(Loc + token).to(tl.int32)
        dst = layer * bank_rows + loc
        src = layer * tokens + token
        work = layer * work_rows + row * RING + loc % RING
        raw = tl.arange(0, D_RAW)
        if token % WIDTH < accepted:
            # State and index are already in place. A proposal is temporary.
            if PUBLISH:
                value = tl.load(Work + work * D_RAW + raw)
                tl.store(Raw + dst * D_RAW + raw, value)
        else:
            # Raw has not yet been published, so it is its own rollback copy.
            value = tl.load(Raw + dst * D_RAW + raw)
            tl.store(Work + work * D_RAW + raw, value)
            write = accepted != -2
            if accepted == -2:
                j = tl.arange(0, BLOCK)
                prev = tl.load(Loc + j, j < token, -1)
                active = tl.load(Counts + j // WIDTH, j < token, -1) != -1
                write = tl.sum(((prev == loc) & active).to(tl.int32), axis=0) == 0
            if write:
                h = tl.arange(0, D_STATE)
                v = tl.load(SavedState + src * D_STATE + h)
                tl.store(State + dst * D_STATE + h, v)
                k = tl.arange(0, D_INDEX)
                u = tl.load(SavedIndex + src * D_INDEX + k)
                tl.store(Index + dst * D_INDEX + k, u)


def commit_window(
    pool, snap, rows, accept_lens, accept_offset=0, *, graph_storage=None
):
    """Return False before any writes when the layout needs the generic path."""
    bs, width = snap.rows.numel(), snap.width
    n = rows.numel()
    flags = getattr(getattr(pool, "mamba_pool", pool), "kda_failures", None)
    if (
        flags is None
        or flags.numel() <= _ACCEPT_FLAG
        or flags.dtype != torch.bool
        or not 0 < bs <= 64
        or not 0 < width <= 8
        or n != accept_lens.numel()
        or n > bs
        or (graph_storage is not None and (n != bs or snap.restore_count != bs))
        or rows.ndim != 1
        or accept_lens.ndim != 1
    ):
        return False
    ring, work = pool.csa_ring_pool, pool.csa_raw_batch
    state, index, raw = ring.state, ring.idx_state, ring.raw_state
    saved, saved_idx = (
        pool._snapshot_storage if graph_storage is None else graph_storage
    )
    tokens = bs * width
    layers, slots, ring_size, ds = state.shape
    di, dr = index.shape[-1], raw.shape[-1]
    if (
        not all(0 < d <= 4096 and d & (d - 1) == 0 for d in (ds, di, dr))
        or state.shape[:3] != index.shape[:3]
        or raw.shape[:3] != state.shape[:3]
        or work.shape[0] != layers
        or work.shape[1] < bs
        or work.shape[2:] != raw.shape[2:]
        or saved.shape[0] < tokens
        or saved.shape[1:] != (layers, ds)
        or saved_idx.shape[0] < tokens
        or saved_idx.shape[1:] != (layers, di)
        or snap.loc.numel() != tokens
        or snap.slots.numel() != bs
        or max(state.numel(), index.numel(), raw.numel(), work.numel()) >= 2**31
        or any(
            t.device != rows.device or not t.is_contiguous()
            for t in (
                rows,
                accept_lens,
                snap.rows,
                snap.slots,
                snap.loc,
                flags,
                state,
                index,
                raw,
                work,
                saved,
                saved_idx,
            )
        )
    ):
        return False

    counts = rows.new_empty((bs,), dtype=torch.int32)
    _csa_commit_rows[(1,)](
        snap.rows,
        snap.slots,
        rows if n else snap.rows,
        accept_lens if n else snap.rows,
        counts,
        flags,
        n,
        snap.restore_count,
        bs,
        width,
        accept_offset,
        _ACCEPT_FLAG,
        triton.next_power_of_2(bs),
        graph_storage is not None,
    )
    if snap.restore_count:
        _csa_commit_window[(tokens, layers)](
            counts,
            snap.loc,
            state,
            index,
            raw,
            work,
            saved,
            saved_idx,
            slots * ring_size,
            work.shape[1] * ring_size,
            tokens,
            width,
            ring_size,
            ds,
            di,
            dr,
            snap.role != "proposal",
            triton.next_power_of_2(tokens),
        )
    return True
