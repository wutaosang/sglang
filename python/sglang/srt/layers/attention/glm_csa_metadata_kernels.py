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


# ---------------------------------------------------------------------------
# Variable-length (prefill / extend) metadata: the whole batch in ONE launch.
#
# ``GlmCsaMetadata.update_prefill`` used to build its geometry from ~60 small
# tensor ops, four device-to-host syncs (``tolist`` on start_pos / cu_seqlens,
# ``bool()`` on the alignment probe) and one gather + ``indexer_page_table``
# call per request.  Every scalar it needs is already known on the host
# (``seq_lens_cpu`` / ``extend_seq_lens_cpu``), so the fused path computes it
# in Python, packs it into ONE pinned int64 ``[13, B + 1]`` staging buffer,
# uploads it with a single copy and lets ``_prefill_meta_kernel`` derive every
# device tensor from that buffer plus ``req_to_token``.
#
# The grid is partitioned along axis 0 (axis 1 only extends the first block):
#
#   [0, n_req)                  one BLOCK_B slice of requests
#     axis 1 == 0               -> the [B] / [B + 1] tensors
#     axis 1 == c               -> compressor grid cells j in [c*B_N, (c+1)*B_N)
#   [n_req, + n_hist)           (request, block-chunk): history block slabs,
#                               per-request key pages, block_table_real
#   [.., + n_rows)              the [num_comp_rows] compressor rows
#   [.., + n_lanes)             T * W raw-window lanes
#
# No program reads what another program writes: the row / lane partitions search
# the *host-uploaded* prefix sums instead of the device ``cu_seqlens`` /
# ``comp_offsets`` produced by the request partition, so the launch needs no
# ordering between programs.
# ---------------------------------------------------------------------------

# Rows of the int64 staging buffer (``Geo``); the last entry is the row count.
# These are read inside ``@triton.jit`` kernels, so they must be ``tl.constexpr``
# globals (plain ints are rejected by the Triton frontend).
_GEO_REQS = tl.constexpr(0)
_GEO_SEQ = tl.constexpr(1)
_GEO_LEN = tl.constexpr(2)
_GEO_DENSE = tl.constexpr(3)
_GEO_REALPOS = tl.constexpr(4)
_GEO_CU = tl.constexpr(5)
_GEO_COMPOFF = tl.constexpr(6)
_GEO_NBLKOFF = tl.constexpr(7)
_GEO_PAGEOFF = tl.constexpr(8)
_GEO_SFACU = tl.constexpr(9)
_GEO_SFALEN = tl.constexpr(10)
_GEO_NBLKHIST = tl.constexpr(11)
# Row 12 is host-only: the compact list of real request ids (``sfa_slab_request_rows``).
GEO_REALIDX_ROW = 12
GEO_ROWS = 13
_MAX_I64 = tl.constexpr(0x1FFFFFFFFFFFFFFF)


@triton.jit
def _count_le(Offs, idx, n, BLOCK: tl.constexpr):
    """For each lane of ``idx``: how many of the non-decreasing int64 entries
    ``Offs[:n]`` are ``<= idx``.  Chunked over ``n`` so it needs only a
    [BLOCK, BLOCK] tile; ``Offs`` must hold a sentinel-free prefix row."""
    cnt = tl.zeros([BLOCK], dtype=tl.int32)
    for c in range(0, n, BLOCK):
        b = c + tl.arange(0, BLOCK)
        o = tl.load(Offs + b, mask=b < n, other=0)
        o = tl.where(b < n, o, _MAX_I64)
        cnt += tl.sum((o[None, :] <= idx[:, None]).to(tl.int32), axis=1)
    return cnt


@triton.jit
def _prefill_meta_kernel(
    Geo,
    GEO_STRIDE,
    Table,
    TABLE_W,
    STRIDE_TR,
    STRIDE_TC,
    Positions,
    POS_STRIDE,
    StateSlots,
    SeqLens,
    Lens,
    Reqs,
    CuSeqlens,
    StartPos,
    SequsedClean,
    StartPosClean,
    CleanStartT,
    Cycle,
    KernelSlots,
    CompBStart,
    CompNblk,
    CompOffsets,
    CompOffsetsI32,
    LocalLensT,
    CompRowIdx,
    CompValidG,
    CompClosedG,
    CompBlockEnd,
    CompSlotsNew,
    CompBlockIds,
    CompRowFlat,
    CompSlotFlat,
    RowToSlot,
    CompValid,
    CompBlockKv,
    CompBlockIdx,
    RowRequest,
    KeyLens,
    RawIdxRows,
    SfaRawIdxLocal,
    SfaRawIdxFlat,
    SfaReqIndices,
    SfaLensT,
    SfaCuSeqlens,
    ReqCompSlots,
    ReqBlockIds,
    ReqPages,
    BlockTableReal,
    SfaBlockTable,
    BS,
    T,
    N_ROWS,
    MAX_NEW,
    RATIO,
    MAX_NBLK,
    CP_SIZE,
    CP_RANK,
    RAW_ROWS_MAX,
    PAGE_K: tl.constexpr,
    PAGE_W,
    SFA_M,
    SHARED_LAYOUT,
    DUMMY_KV,
    DUMMY_IDX,
    N_REQ_PROGS,
    N_HIST_PROGS,
    N_ROW_PROGS,
    HIST_CHUNKS,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    WIDTH: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    # ---- partition 1: per-request scalars and the compressor grid ---------
    if pid0 < N_REQ_PROGS:
        b = pid0 * BLOCK_B + tl.arange(0, BLOCK_B)
        bm = b < BS
        req = tl.load(Geo + _GEO_REQS * GEO_STRIDE + b, mask=bm, other=0)
        seq = tl.load(Geo + _GEO_SEQ * GEO_STRIDE + b, mask=bm, other=0)
        ln = tl.load(Geo + _GEO_LEN * GEO_STRIDE + b, mask=bm, other=0)
        start = seq - ln
        ghost = start < 0
        start_c = tl.where(ghost, 0, start)
        ln_c = tl.where(ghost, 0, ln)
        if pid1 == 0:
            slot = tl.load(StateSlots + b, mask=bm, other=0)
            tl.store(Reqs + b, req, bm)
            tl.store(SeqLens + b, seq.to(tl.int32), bm)
            tl.store(Lens + b, ln.to(tl.int32), bm)
            cu0 = tl.load(Geo + _GEO_CU * GEO_STRIDE + b, mask=bm, other=0)
            cu1 = tl.load(Geo + _GEO_CU * GEO_STRIDE + b + 1, mask=bm, other=0)
            tl.store(CuSeqlens + b, cu0.to(tl.int32), bm)
            tl.store(CuSeqlens + b + 1, cu1.to(tl.int32), bm)
            tl.store(StartPos + b, start.to(tl.int32), bm)
            tl.store(SequsedClean + b, ln_c.to(tl.int32), bm)
            tl.store(StartPosClean + b, start_c.to(tl.int32), bm)
            tl.store(CleanStartT + b, start_c.to(tl.int32), bm)
            tl.store(Cycle + b, slot.to(tl.int32), bm)
            tl.store(KernelSlots + b, tl.where(ghost, -1, slot), bm)
            tl.store(CompBStart + b, start_c // RATIO, bm)
            tl.store(
                CompNblk + b, (start_c + ln_c) // RATIO - start_c // RATIO, bm
            )
            offs = tl.load(Geo + _GEO_COMPOFF * GEO_STRIDE + b, mask=bm, other=0)
            tl.store(CompOffsets + b, offs, bm)
            nblk = (start_c + ln_c) // RATIO - start_c // RATIO
            tl.store(CompOffsetsI32 + b, tl.minimum(nblk, MAX_NEW).to(tl.int32), bm)
            tl.store(LocalLensT + b, tl.load(Geo + _GEO_SFALEN * GEO_STRIDE + b, mask=bm, other=0).to(tl.int32), bm)
            # compact SFA request axis (real requests only)
            rp = tl.load(Geo + _GEO_REALPOS * GEO_STRIDE + b, mask=bm, other=-1)
            real = rp >= 0
            slen = tl.load(Geo + _GEO_SFALEN * GEO_STRIDE + b, mask=bm, other=0)
            tl.store(SfaLensT + rp, slen.to(tl.int32), bm & real)
            sc0 = tl.load(Geo + _GEO_SFACU * GEO_STRIDE + b, mask=bm, other=0)
            sc1 = tl.load(Geo + _GEO_SFACU * GEO_STRIDE + b + 1, mask=bm, other=0)
            # ``b`` is the request index, the slab wants the compact real
            # index ``rp``: a ghost before the last real request would leave
            # the tail of the prefix flat (missing the ghost's predecessors).
            tl.store(SfaCuSeqlens + rp, sc0.to(tl.int32), bm & real)
            tl.store(SfaCuSeqlens + rp + 1, sc1.to(tl.int32), bm & real)

        # compressor grid cells [b, j] for this axis-1 chunk
        j = pid1 * BLOCK_N + tl.arange(0, BLOCK_N)
        cell = bm[:, None] & (j < MAX_NEW)[None, :]
        first = start_c // RATIO
        nblk = (start_c + ln_c) // RATIO - first
        row = tl.load(Geo + _GEO_COMPOFF * GEO_STRIDE + b, mask=bm, other=0)
        end = (first[:, None] + j[None, :].to(tl.int64) + 1) * RATIO - 1
        end_c = tl.minimum(end, TABLE_W - 1)
        loc = tl.load(
            Table + req[:, None] * STRIDE_TR + end_c * STRIDE_TC, mask=cell, other=-1
        )
        closed = end <= (start_c + ln_c - 1)[:, None]
        loc = tl.where(closed, loc, -1).to(tl.int64)
        off2 = b[:, None] * MAX_NEW + j[None, :]
        tl.store(CompRowIdx + off2, row[:, None] + j[None, :], cell)
        tl.store(CompValidG + off2, j[None, :] < nblk[:, None], cell)
        tl.store(CompClosedG + off2, closed, cell)
        tl.store(CompBlockEnd + off2, end, cell)
        tl.store(CompSlotsNew + off2, loc, cell)
        tl.store(
            CompBlockIds + off2,
            tl.where(closed, loc // RATIO, -1).to(tl.int32),
            cell,
        )
        tl.store(CompRowFlat + off2, row[:, None] + j[None, :], cell)
        tl.store(CompSlotFlat + off2, loc, cell)

    # ---- partition 2: history block slabs, key pages, block tables ---------
    elif pid0 < N_REQ_PROGS + N_HIST_PROGS:
        if pid1 == 0:
            h = pid0 - N_REQ_PROGS
            bi = h // HIST_CHUNKS
            c = h - bi * HIST_CHUNKS
            req = tl.load(Geo + _GEO_REQS * GEO_STRIDE + bi)
            nblk = tl.load(Geo + _GEO_NBLKHIST * GEO_STRIDE + bi)
            noff = tl.load(Geo + _GEO_NBLKOFF * GEO_STRIDE + bi)
            poff = tl.load(Geo + _GEO_PAGEOFF * GEO_STRIDE + bi)
            rp = tl.load(Geo + _GEO_REALPOS * GEO_STRIDE + bi)
            # block slabs: one entry per history block of the request
            j = c * BLOCK_N + tl.arange(0, BLOCK_N)
            jm = j < nblk
            end = tl.minimum((j + 1).to(tl.int64) * RATIO - 1, TABLE_W - 1)
            slot = tl.load(
                Table + req * STRIDE_TR + end * STRIDE_TC, mask=jm, other=0
            ).to(tl.int64)
            blk = slot // RATIO
            tl.store(ReqCompSlots + noff + j, slot, jm)
            tl.store(ReqBlockIds + noff + j, blk.to(tl.int32), jm)
            # key pages: one page per PAGE_K blocks (unique column per lane)
            p = c * (BLOCK_N // PAGE_K) + tl.arange(0, BLOCK_N // PAGE_K)
            j0 = p * PAGE_K
            pm = j0 < nblk
            end0 = tl.minimum((j0 + 1).to(tl.int64) * RATIO - 1, TABLE_W - 1)
            slot0 = tl.load(
                Table + req * STRIDE_TR + end0 * STRIDE_TC, mask=pm, other=0
            ).to(tl.int64)
            page = (slot0 // RATIO // PAGE_K).to(tl.int32)
            tl.store(ReqPages + poff + p, page, pm)
            if rp >= 0:
                tl.store(
                    BlockTableReal + rp * PAGE_W + p,
                    tl.where(pm, page, 0),
                    p < PAGE_W,
                )
                if SHARED_LAYOUT == 0:
                    tl.store(
                        SfaBlockTable + rp * SFA_M + j,
                        tl.where(jm, blk, 0).to(tl.int32),
                        j < SFA_M,
                    )

    # ---- partition 3: compressor rows [0, num_comp_rows) ------------------
    elif pid0 < N_REQ_PROGS + N_HIST_PROGS + N_ROW_PROGS:
        if pid1 == 0:
            r = (pid0 - N_REQ_PROGS - N_HIST_PROGS) * BLOCK_R + tl.arange(0, BLOCK_R)
            rm = r < N_ROWS
            b = _count_le(Geo + _GEO_COMPOFF * GEO_STRIDE, r, BS, BLOCK_R) - 1
            ok = rm & (b >= 0)
            bb = tl.where(ok, b, 0)
            req = tl.load(Geo + _GEO_REQS * GEO_STRIDE + bb, mask=ok, other=0)
            seq = tl.load(Geo + _GEO_SEQ * GEO_STRIDE + bb, mask=ok, other=0)
            ln = tl.load(Geo + _GEO_LEN * GEO_STRIDE + bb, mask=ok, other=0)
            start_c = tl.maximum(seq - ln, 0)
            ln_c = tl.where(seq - ln < 0, 0, ln)
            j = r - tl.load(Geo + _GEO_COMPOFF * GEO_STRIDE + bb, mask=ok, other=0)
            first = start_c // RATIO
            nblk = (start_c + ln_c) // RATIO - first
            jm = ok & (j >= 0) & (j < nblk)
            end = tl.minimum(
                (first + j + 1).to(tl.int64) * RATIO - 1, TABLE_W - 1
            )
            loc = tl.load(
                Table + req * STRIDE_TR + end * STRIDE_TC, mask=jm, other=-1
            ).to(tl.int64)
            closed = jm & (end <= start_c + ln_c - 1)
            rts = tl.where(closed, loc, -1)
            tl.store(RowToSlot + r, rts, rm)
            valid = closed
            tl.store(CompValid + r, valid, rm)
            blk = tl.where(valid, loc // RATIO, 0)
            tl.store(CompBlockKv + r, tl.where(valid, blk, DUMMY_KV), rm)
            tl.store(CompBlockIdx + r, tl.where(valid, blk, DUMMY_IDX), rm)

    # ---- partition 4: raw-window lanes, row -> request map -------------------
    else:
        if pid1 == 0:
            i = (
                pid0 - N_REQ_PROGS - N_HIST_PROGS - N_ROW_PROGS
            ) * BLOCK_Q + tl.arange(0, BLOCK_Q)
            im = i < T * WIDTH
            t = i // WIDTH
            lane = i % WIDTH
            tm = t < T
            b = _count_le(Geo + _GEO_CU * GEO_STRIDE, t, BS, BLOCK_Q) - 1
            ok = tm & (b >= 0)
            bb = tl.where(ok, b, 0)
            cu = tl.load(Geo + _GEO_CU * GEO_STRIDE + bb, mask=ok, other=0)
            q = t - cu
            seq = tl.load(Geo + _GEO_SEQ * GEO_STRIDE + bb, mask=ok, other=0)
            ln = tl.load(Geo + _GEO_LEN * GEO_STRIDE + bb, mask=ok, other=0)
            prefix = seq - ln
            base = tl.minimum(prefix, 2) - prefix
            dense = tl.load(Geo + _GEO_DENSE * GEO_STRIDE + bb, mask=ok, other=0)
            rp = tl.load(Geo + _GEO_REALPOS * GEO_STRIDE + bb, mask=ok, other=-1)
            pos = tl.load(Positions + t * POS_STRIDE, mask=tm, other=0).to(tl.int64)
            # DP/TP padding rows (t >= sum(lens)) saturate ``_count_le`` to the
            # last request; ``live`` clips them like the eager builder, which
            # publishes 0 in ``row_request`` and no slab row for them.
            live = ok & (q < ln)
            tl.store(RowRequest + t, tl.where(live, dense, 0).to(tl.int32), tm)
            bvis = (pos + 1) // RATIO
            tl.store(KeyLens + t, tl.minimum(bvis, MAX_NBLK).to(tl.int32), tm)
            absolute = tl.maximum(
                tl.where(bvis <= 0, 0, (bvis - 1) * RATIO), 0
            ) + lane.to(tl.int64)
            vis = ok & (absolute <= pos)
            raw = tl.where(vis, absolute + base, -1).to(tl.int32)
            tl.store(RawIdxRows + i, raw, im)
            # packed SFA rows: this CP rank's rows of the real requests. The
            # interleave layout selects absolute rows ``t = cu + q`` with
            # ``t % CP_SIZE == CP_RANK``, so their slab order is the global
            # rank-aligned index ``(t - CP_RANK) // CP_SIZE`` -- it already
            # includes each request's prefix (the count of rank-aligned rows
            # the previous requests hold), so ``sfa_cu`` must NOT be added on
            # top or every request after the first lands past its slab.
            local_sel = live & (rp >= 0) & (((q + cu) % CP_SIZE) == CP_RANK)
            prow = (q + cu - CP_RANK) // CP_SIZE
            flat = tl.where(
                raw >= 0, raw.to(tl.int64) + rp * RAW_ROWS_MAX, -1
            ).to(tl.int32)
            tl.store(SfaRawIdxLocal + prow * WIDTH + lane, raw, local_sel)
            tl.store(SfaRawIdxFlat + prow * WIDTH + lane, flat, local_sel)
            tl.store(SfaReqIndices + prow, rp.to(tl.int32), local_sel & (lane == 0))


def build_prefill_metadata(
    meta,
    geo,
    table,
    positions,
    state_slots,
    ratio,
    cp_size,
    cp_rank,
    nblk_max,
    page_k,
    page_w,
    sfa_m,
    shared_layout,
    raw_rows_max,
    dummy_kv,
    dummy_idx,
    block_table_real=None,
    sfa_block_table=None,
):
    """One launch: derive every prefill tensor of ``meta`` from the host-side
    staging buffer ``geo`` (see ``_prefill_meta_kernel``) and ``req_to_token``.

    ``meta.raw_idx_rows`` / ``meta.req_comp_slots_flat`` / ``meta.req_block_ids_flat``
    / ``meta.req_pages_flat`` / ``meta.clean_start_t`` are the fused-path scratch
    buffers allocated by ``GlmCsaMetadata.update_prefill``.
    """
    # The caller publishes its freshly (re)sized tables here: the kernel must
    # not read them off ``meta``, whose attributes are refreshed only after
    # the launch.
    # Tile sizes are capped by the Ascend UB (≈216 KB, and the BiShengIR
    # pipeline enables multi-buffer on top).  ``_count_le`` materialises a
    # ``[BLOCK, BLOCK]`` int64 broadcast, so BLOCK_R / BLOCK_Q dominate the
    # footprint; 128² overflowed UB, 32² is ~16x smaller.  BLOCK_N must stay
    # >= PAGE_K because partition 2 uses ``BLOCK_N // PAGE_K`` in ``tl.arange``.
    block_b, block_n, block_r, block_q = 16, max(128, page_k), 32, 32
    n_req = triton.cdiv(meta.bs, block_b)
    hist_chunks = max(1, triton.cdiv(nblk_max, block_n))
    n_hist = meta.bs * hist_chunks
    n_rows = triton.cdiv(meta.num_comp_rows, block_r)
    n_lanes = triton.cdiv(meta.T * meta.raw_width, block_q)
    _prefill_meta_kernel[
        (
            n_req + n_hist + n_rows + n_lanes,
            max(1, triton.cdiv(meta.max_new, block_n)),
        )
    ](
        geo,
        geo.shape[1],
        table,
        table.shape[1],
        table.stride(0),
        table.stride(1),
        positions,
        positions.stride(0),
        state_slots,
        meta.seq_lens,
        meta.lens,
        meta.reqs,
        meta.cu_seqlens,
        meta.start_pos,
        meta.seqused_clean,
        meta.start_pos_clean,
        meta.clean_start_t,
        meta.cycle_table,
        meta.kernel_slots,
        meta.comp_b_start,
        meta.comp_nblk,
        meta.comp_offsets,
        meta.comp_offsets_i32,
        meta._pf_local_lens_t,
        meta.comp_row_idx,
        meta.comp_valid_g,
        meta.comp_closed_g,
        meta.comp_block_end,
        meta.comp_slots_new,
        meta.comp_block_ids,
        meta.comp_row_flat,
        meta.comp_slot_flat,
        meta.row_to_slot,
        meta.comp_valid,
        meta.comp_block_kv,
        meta.comp_block_idx,
        meta.row_request,
        meta.indexer_key_lens,
        meta.raw_idx_rows,
        meta.sfa_raw_idx_local,
        meta.sfa_raw_idx_flat,
        meta.sfa_req_indices,
        meta.sfa_lens_t,
        meta.sfa_cu_seqlens,
        meta.req_comp_slots_flat,
        meta.req_block_ids_flat,
        meta.req_pages_flat,
        block_table_real,
        sfa_block_table,
        meta.bs,
        meta.T,
        meta.num_comp_rows,
        meta.max_new,
        ratio,
        meta.max_nblk,
        cp_size,
        cp_rank,
        raw_rows_max,
        PAGE_K=page_k,
        PAGE_W=page_w,
        SFA_M=sfa_m,
        SHARED_LAYOUT=1 if shared_layout else 0,
        DUMMY_KV=dummy_kv,
        DUMMY_IDX=dummy_idx,
        N_REQ_PROGS=n_req,
        N_HIST_PROGS=n_hist,
        N_ROW_PROGS=n_rows,
        HIST_CHUNKS=hist_chunks,
        BLOCK_B=block_b,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        BLOCK_Q=block_q,
        WIDTH=meta.raw_width,
        num_warps=4,
    )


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
