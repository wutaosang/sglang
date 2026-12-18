"""Fixed-width GLM CSA graph metadata for the TileLang compressor."""

import triton
import triton.language as tl


@triton.jit
def _compressor_metadata(
    Live,
    Start,
    Lens,
    Slots,
    Reqs,
    Table,
    Ghost,
    CleanStart,
    CleanLen,
    Cycle,
    RowRequest,
    BlockIds,
    Counts,
    BS: tl.constexpr,
    DN: tl.constexpr,
    N: tl.constexpr,
    RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE_R: tl.constexpr,
    STRIDE_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per query. The first N lanes of each request also own its
    # closed-block grid. TileLang writes directly to those blocks.
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = t < BS * DN
    r = t // DN
    j = t % DN
    live = tl.load(Live + r, valid, 0).to(tl.int1)
    start = tl.load(Start + r, valid, -1)
    length = tl.load(Lens + r, valid, 0)
    slot = tl.load(Slots + r, valid, 0)
    # A real request can have an empty prefix. Only reserved rows are ghosts.
    tl.store(Ghost + t, ~live, valid)
    tl.store(RowRequest + t, r, valid)

    length = tl.where(live, length, 0)
    start = tl.maximum(start, 0)
    first = start // RATIO
    count = (start + length) // RATIO - first
    head = valid & (j == 0)
    # cu_seqlens has BS segments, even for a multi-token verify window.
    tl.store(Cycle + r, slot, head)
    tl.store(CleanStart + r, start, head)
    tl.store(CleanLen + r, length, head)
    tl.store(Counts + r, tl.minimum(count, N), head)

    closed = valid & (j < N) & (j < count)
    req = tl.load(Reqs + r, closed, 0).to(tl.int64)
    end = tl.minimum((first + j + 1) * RATIO - 1, WIDTH - 1)
    loc = tl.load(Table + req * STRIDE_R + end * STRIDE_C, closed, 0)
    # Triton signed division truncates toward zero. Preserve the -1 sentinel.
    block_id = tl.where(closed & (loc >= 0), loc // RATIO, -1)
    tl.store(BlockIds + r * N + j, block_id, valid & (j < N))


@triton.jit
def _raw_window(
    Positions,
    Ghost,
    RawIdx,
    KeyLens,
    T: tl.constexpr,
    W: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    MAX_NBLK: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < T * W
    t = i // W
    pos = tl.load(Positions + t * STRIDE, valid, 0).to(tl.int32)
    ghost = tl.load(Ghost + t, valid, 1).to(tl.int1)
    # Match torch.floor_divide for negative padding positions too.
    x = pos + 1
    visible = tl.where(x < 0, -((-x + RATIO - 1) // RATIO), x // RATIO)
    absolute = tl.maximum(visible - 1, 0) * RATIO + i % W
    keep = (absolute <= pos) & ~ghost
    tl.store(RawIdx + i, tl.where(keep, absolute % RING, -1), valid)
    keys = tl.where(ghost, 0, tl.minimum(visible, MAX_NBLK))
    tl.store(KeyLens + t, keys, valid & (i % W == 0))


def prepare_compressor(meta, table, ratio):
    block = 128
    _compressor_metadata[(triton.cdiv(meta.T, block),)](
        meta.valid,
        meta.start_pos,
        meta.lens,
        meta.state_slots,
        meta.reqs,
        table,
        meta.ghost,
        meta.start_pos_clean,
        meta.seqused_clean,
        meta.cycle_table,
        meta.row_request,
        meta.comp_block_ids,
        meta.comp_offsets_i32,
        meta.bs,
        meta.dn,
        meta.max_new,
        ratio,
        table.shape[1],
        table.stride(0),
        table.stride(1),
        block,
    )


def update_raw_window(meta, positions, ratio):
    if positions.ndim != 1:
        positions = positions.reshape(-1)
    assert positions.numel() == meta.T
    block = 128
    _raw_window[(triton.cdiv(meta.T * meta.raw_width, block),)](
        positions,
        meta.ghost,
        meta.raw_idx,
        meta.indexer_key_lens,
        meta.T,
        meta.raw_width,
        ratio,
        meta._ring_size,
        meta.max_nblk,
        positions.stride(0),
        block,
    )
