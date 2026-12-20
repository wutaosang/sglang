# SPDX-License-Identifier: Apache-2.0
"""Publish and commit KDA TP8 acceptance around one ordered AllGather."""

import torch
import triton
import triton.language as tl
from sglang.srt.kda_layout import KdaCheck

_COMMIT_FLAG = list(KdaCheck).index(KdaCheck.COMMIT)


@triton.jit
def _kda_tp_publish_counts(
    LocalDesc,
    Lengths,
    OwnerCounts,
    WireCounts,
    n,
    stride,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    live = tl.load(LocalDesc + row * 4 + 3, row < B, other=0) != 0
    raw = tl.load(Lengths + row * stride, row < n, other=0)
    # Prefix rank over live rows only. This small triangular reduction avoids
    # a device scan and handles holes before, between and after requests.
    prior = (row[None, :] <= row[:, None]) & live[None, :]
    ordinal = tl.sum(prior.to(tl.int32), axis=1) - 1
    matched = tl.sum(live.to(tl.int32), axis=0) == n
    index = tl.where(live & matched, ordinal, 0)
    count = tl.load(Lengths + index * stride, live & matched, other=0).to(tl.int32)
    tl.store(OwnerCounts + row, raw, row < B)
    # Mismatches must reach every head, including an entirely idle owner.
    tl.store(WireCounts + row, tl.where(matched, count, -1), row < B)


@triton.jit
def _kda_tp_commit(
    Desc,
    Accepted,
    Generation,
    Pending,
    Prefix,
    Ready,
    Failed,
    owner,
    capacity,
    width,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Exactly one program owns the round. No state writes until the reduction
    # has validated every owner and consumed the previous ready bit.
    row = tl.arange(0, BLOCK)
    mask = row < 8 * B
    k = tl.load(Desc + row * 4, mask, other=0)
    generation = tl.load(Desc + row * 4 + 1, mask, other=0)
    live = tl.load(Desc + row * 4 + 3, mask, other=0) != 0
    count = tl.load(Accepted + row, mask, other=0)
    in_range = (k > 0) & (k <= 8 * capacity)
    slot = tl.where(in_range, k, 0).to(tl.int32)
    current = tl.load(Generation + slot)
    ok = in_range & (generation == current) & (count > 0) & (count <= width)
    bad = tl.where(live, ~ok, count != 0)
    # Ascend may load torch.bool as a byte. Keep all downstream masks i1.
    ready = tl.load(Ready).to(tl.int32) != 0
    valid = ready & (tl.sum(bad.to(tl.int32), axis=0) == 0)
    # refresh establishes unique, owner-local live slots before setting ready.
    # Never touch sink slots, including for invalid or already consumed rounds.
    publish = valid & live
    tl.store(Pending + slot, count, publish)
    local = publish & (row >= owner * B) & (row < (owner + 1) * B)
    u = tl.minimum(tl.maximum(slot - owner * capacity, 0), capacity)
    start = tl.load(Prefix + u, local, other=0)
    tl.store(Prefix + u, start + count.to(tl.int64), local)
    # A later valid round must never clear a previous failure.
    tl.store(Failed, 1, ~valid)
    tl.store(Ready, 0)


def try_commit(rows, accept_lens):
    """Return False before any device work if the ordinary path is required."""
    pool = rows.pool
    flags = getattr(getattr(pool, "mamba_pool", pool), "kda_failures", None)
    pending = pool.megakda_lazy_pending
    generation, binding = pool.kda_generation, pool.kda_owner_binding
    b, rank = rows.bucket, rows.group.rank_in_group
    if (
        rows.group.world_size != 8
        or b > 64
        or generation.numel() >= 2**31
        or flags is None
        or pending is None
        or pending.numel() != generation.numel() + 1
        or binding.shape != (3, rows.capacity + 1)
        or not all(t.is_contiguous() for t in (generation, pending, binding, flags))
        or accept_lens.dtype not in (torch.int32, torch.int64)
        or accept_lens.device != rows.desc.device
    ):
        return False

    if rows._wire_counts is None:
        rows._wire_counts = torch.empty_like(rows.owner_counts)
    # Empty tensors may have null data pointers. Supply a valid, masked input
    # even on a rank with no local acceptances. All ranks still participate.
    n = accept_lens.numel()
    lengths = accept_lens if n else rows.accepted
    _kda_tp_publish_counts[(1,)](
        rows.desc[rank * b :],
        lengths,
        rows.owner_counts,
        rows._wire_counts,
        n,
        lengths.stride(0),
        b,
        max(16, triton.next_power_of_2(b)),
    )
    rows.group.all_gather_into_tensor(rows.accepted, rows._wire_counts)
    _kda_tp_commit[(1,)](
        rows.desc,
        rows.accepted,
        generation,
        pending,
        binding[2],
        rows.ready,
        flags[_COMMIT_FLAG],
        rank,
        rows.capacity,
        rows.width,
        b,
        max(32, triton.next_power_of_2(8 * b)),
    )
    return True
