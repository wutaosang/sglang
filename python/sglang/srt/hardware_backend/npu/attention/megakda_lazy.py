"""NEXTN working slots are private. Only prefill checkpoints enter Radix."""

import triton
import triton.language as tl


@triton.jit
def _publish_pending(
    pending,
    slots,
    lengths,
    n,
    limit,
    slot_stride: tl.constexpr,
    length_stride: tl.constexpr,
    from_step: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    slot = tl.load(slots + i * slot_stride, i < n, other=-1)
    count = tl.load(lengths + i * length_stride, i < n, other=0).to(tl.int32)
    if from_step:
        count += 1
    valid = (i < n) & (slot >= 0) & (slot < limit) & (count > 0)
    tl.store(pending + slot, count, mask=valid)


@triton.jit
def _prepare_verify(
    pending,
    slots,
    starts,
    indices,
    accepted,
    history,
    n,
    padded,
    limit,
    slot_stride: tl.constexpr,
    start_stride: tl.constexpr,
    verify_tokens: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    slot = tl.load(slots + i * slot_stride, i < n, other=-1)
    begin = tl.load(starts + i * start_stride, i < n, other=0)
    end = tl.load(starts + (i + 1) * start_stride, i < n, other=0)
    live = (i < n) & (end > begin) & (slot >= 0) & (slot < limit)
    count = tl.load(pending + slot, live, other=0)
    tl.store(indices + i, tl.where(live, slot, -1), i < padded)
    tl.store(accepted + i, count, i < padded)
    # Prefill/COW stores the three history rows at the end of the conv window.
    tl.store(history + i, tl.where(count > 0, count, verify_tokens), i < padded)


def commit(pool, slots, lengths, *, from_step=False):
    pending = pool.megakda_lazy_pending
    n = lengths.numel()
    if n:
        _publish_pending[(1,)](
            pending,
            slots,
            lengths,
            n,
            pending.numel() - 1,
            slots.stride(0),
            lengths.stride(0),
            from_step,
            max(32, triton.next_power_of_2(n)),
        )


def prepare_verify(pending, slots, starts, indices, accepted, history, verify_tokens):
    padded = indices.numel()
    _prepare_verify[(1,)](
        pending,
        slots,
        starts,
        indices,
        accepted,
        history,
        slots.numel(),
        padded,
        pending.numel() - 1,
        slots.stride(0),
        starts.stride(0),
        verify_tokens,
        max(32, triton.next_power_of_2(padded)),
    )


@triton.jit
def _write_rows(
    dest,
    slots,
    src,
    row_stride: tl.constexpr,
    head_stride: tl.constexpr,
    head_size: tl.constexpr,
    row_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    if slot > 0:
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        val = tl.load(src + row * row_size + col, col < row_size, other=0)
        # Ring windows use only the first T records of each L-record head.
        dst_col = (col // head_size) * head_stride + (col % head_size)
        tl.store(dest + slot * row_stride + dst_col, val, col < row_size)


def write_rows(dest, slots, values):
    """Graph-safe scatter to a 1-based pool. Invalid rows issue no stores."""
    if (
        dest.shape[1:] != values.shape[1:]
        or slots.numel() != values.shape[0]
        or not dest[0, 0].is_contiguous()
        or not values.is_contiguous()
    ):
        raise ValueError("Invalid KDA row scatter layout")
    block = 1024
    row_size = values[0].numel()
    _write_rows[(slots.numel(), triton.cdiv(row_size, block))](
        dest,
        slots,
        values,
        dest.stride(0),
        dest.stride(1),
        values.stride(1),
        row_size,
        block,
    )
