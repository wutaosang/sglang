"""Fixed-width GLM CSA graph metadata for the TileLang compressor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _request_slots(
    Requests,
    Lengths,
    Mapping,
    Failed,
    Reqs,
    SeqLens,
    Live,
    Slots,
    KernelSlots,
    NUM_FLAGS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < BS
    req = tl.load(Requests + row, mask, 0)
    length = tl.load(Lengths + row, mask, 0)
    live = req > 0
    if Failed is not None:
        # Read sticky errors from this replay, after the ring snapshot.
        flags = tl.arange(0, BLOCK)
        bad = tl.load(Failed + flags, flags < NUM_FLAGS, 0).to(tl.int32)
        live = live & (tl.sum(bad, 0) == 0)
    req = tl.where(live, req, 0)
    slot = req
    if Mapping is not None:
        slot = tl.load(Mapping + req, mask & live, 0)
    tl.store(Reqs + row, req, mask)
    tl.store(SeqLens + row, length, mask)
    tl.store(Live + row, live, mask)
    tl.store(Slots + row, slot, mask)
    tl.store(KernelSlots + row, tl.where(live, slot, -1), mask)


def prepare_request_slots(meta, batch, pool, req_pool):
    # Both built-in request pools expose the same flat request -> state map.
    # Keep the generic get_mamba_indices path for alternate pool layouts.
    if req_pool is None:
        return False
    mapping = None
    if getattr(req_pool, "holds_state_slots", False):
        mapping = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
        if not isinstance(mapping, torch.Tensor) or mapping.ndim != 1:
            return False
    reqs, lengths = batch.req_pool_indices, batch.seq_lens
    if (
        any(
            t.ndim != 1 or not t.is_contiguous() or t.device != meta.reqs.device
            for t in (reqs, lengths, mapping)
            if t is not None
        )
        or min(reqs.numel(), lengths.numel()) < meta.bs
    ):
        return False
    failures = getattr(getattr(pool, "mamba_pool", None), "kda_failures", None)
    block = 128
    if failures is not None and (
        failures.numel() > block
        or failures.device != reqs.device
        or not failures.is_contiguous()
    ):
        return False
    _request_slots[(triton.cdiv(meta.bs, block),)](
        reqs,
        lengths,
        mapping,
        failures,
        meta.reqs,
        meta.seq_lens,
        meta.valid,
        meta.state_slots,
        meta.kernel_slots,
        failures.numel() if failures is not None else 0,
        meta.bs,
        block,
    )
    return True


@triton.jit
def _visible(pos, RATIO: tl.constexpr):
    # Match torch.floor_divide for negative padding positions too.
    x = pos + 1
    return tl.where(x < 0, -((-x + RATIO - 1) // RATIO), x // RATIO)


@triton.jit
def _compressor_metadata(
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
    Positions,
    RawIdx,
    KeyLens,
    SafeEnd,
    W: tl.constexpr,
    RING: tl.constexpr,
    MAX_NBLK: tl.constexpr,
    STRIDE: tl.constexpr,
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
    # Request IDs already include padding and sticky failure masking. Use
    # the same ID for visibility and the closed-block table lookup.
    req = tl.load(Reqs + r, valid, 0).to(tl.int64)
    live = req > 0
    if Positions is None:
        start = tl.load(Start + r, valid, -1)
    else:
        # Every lane reads positions directly. There is no cross-program
        # dependency on the head lane writing Start or Ghost.
        start = tl.load(Positions + r * DN * STRIDE, valid, -1).to(tl.int32)
        start = tl.where(live, start, -1)
        tl.store(Start + r, start, valid & (j == 0))
        pos = tl.load(Positions + t * STRIDE, valid, 0).to(tl.int32)
        visible = _visible(pos, RATIO)
        base = tl.maximum(visible - 1, 0) * RATIO
        for lane in tl.static_range(W):
            absolute = base + lane
            idx = tl.where((absolute <= pos) & live, absolute % RING, -1)
            tl.store(RawIdx + t * W + lane, idx, valid)
        keys = tl.where(live, tl.minimum(visible, MAX_NBLK), 0)
        tl.store(KeyLens + t, keys, valid)
        if SafeEnd is not None:
            tl.store(SafeEnd + t, tl.maximum(keys, 1), valid)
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
    SafeEnd,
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
    visible = _visible(pos, RATIO)
    absolute = tl.maximum(visible - 1, 0) * RATIO + i % W
    keep = (absolute <= pos) & ~ghost
    tl.store(RawIdx + i, tl.where(keep, absolute % RING, -1), valid)
    keys = tl.where(ghost, 0, tl.minimum(visible, MAX_NBLK))
    head = valid & (i % W == 0)
    tl.store(KeyLens + t, keys, head)
    if SafeEnd is not None:
        tl.store(SafeEnd + t, tl.maximum(keys, 1), head)


def prepare_compressor(meta, table, ratio, positions=None):
    fused = positions is not None
    if fused:
        positions = positions.reshape(-1)
        assert positions.numel() == meta.T
    block = 128
    _compressor_metadata[(triton.cdiv(meta.T, block),)](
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
        positions,
        meta.raw_idx if fused else None,
        meta.indexer_key_lens if fused else None,
        meta.indexer_safe_end if fused else None,
        meta.raw_width if fused else 0,
        meta._ring_size if fused else 1,
        meta.max_nblk if fused else 0,
        positions.stride(0) if fused else 0,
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
        meta.indexer_safe_end,
        meta.T,
        meta.raw_width,
        ratio,
        meta._ring_size,
        meta.max_nblk,
        positions.stride(0),
        block,
    )
