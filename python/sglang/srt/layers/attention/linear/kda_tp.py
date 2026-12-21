"""Target-only KDA head parallelism. Owner and compact row numbers never alias."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from sglang.srt.kda_layout import KdaCheck

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.model_executor.forward_batch_info import ForwardMode


@dataclass(frozen=True)
class KdaHeadLayout:
    group: GroupCoordinator
    ordered_ranks: tuple[int, ...]
    h: int
    tp: int
    heads: int
    layers: tuple[int, ...]

    @classmethod
    def from_group(cls, group, heads, layers):
        ranks = tuple(group.ranks)
        tp = group.world_size
        h = group.rank_in_group
        if (
            tp != 8
            or len(ranks) != tp
            or len(set(ranks)) != tp
            or not 0 <= h < tp
            or heads <= 0
            or heads % tp
            or not layers
        ):
            raise ValueError("GLM KDA requires eight ordered ranks and divisible heads")
        return cls(group, ranks, h, tp, heads, tuple(layers))

    @property
    def head_range(self):
        n = self.heads // self.tp
        return self.h * n, (self.h + 1) * n


@dataclass(frozen=True)
class KdaBatchView:
    """The fields the GLM KDA path reads. Never replace owner metadata."""

    forward_mode: ForwardMode
    spec_info: object
    kda_rows: KdaTPBatch
    attn_cp_metadata = None
    mamba_track_mask = None

    @property
    def logical_forward_mode(self):
        return self.forward_mode

    @property
    def batch_size(self):
        return self.kda_rows.slots.numel()


class KdaTPBatch:
    """One static bucket per backend. One compute stream owns it through commit."""

    def __init__(
        self,
        group: GroupCoordinator,
        pool: MambaPool,
        bucket: int,
        width: int,
        *,
        fused: bool = False,
    ):
        self.group, self.pool = group, pool
        self.bucket, self.width = bucket, width
        self.fused = fused
        self.capacity = pool.kda_owner_capacity
        n = bucket * group.world_size
        device = pool.kda_generation.device
        if (
            bucket < 1
            or width < 1
            or pool.kda_generation.numel() != group.world_size * self.capacity + 1
        ):
            raise ValueError("Inconsistent owner bucket or KDA generation table")
        # These tensors must survive graph-private scratch reuse after the
        # forward, including when the next replay changes bucket or request.
        self.desc = torch.empty((n, 4), dtype=torch.int64, device=device)
        self._diag = None
        if (
            os.getenv("GLM_KDA_DIAG") == "1"
            and getattr(pool, "kda_failures", None) is not None
        ):
            # All eight owners must opt in together. Keep the ordinary four
            # columns intact for the model and append only integer metadata.
            self._diag = self.desc.new_empty((n, 8))
            if getattr(pool, "kda_descriptor_detail", None) is None:
                pool.kda_descriptor_detail = self.desc.new_zeros(15)
        self.ready = torch.zeros((), dtype=torch.bool, device=device)
        self.indices = torch.arange(n, device=device)
        self.slots = torch.empty(n, dtype=torch.int32, device=device)
        self.query_start_loc = None
        if not fused:
            self.src = torch.empty_like(self.indices)
            self.dst = torch.empty_like(self.indices)
            self.query_start_loc = torch.empty(n + 1, dtype=torch.int32, device=device)
            self.pad = torch.empty(n, dtype=torch.bool, device=device)
        self.accepted = torch.empty_like(self.slots)
        self.owner_counts = torch.empty_like(self.slots[:bucket])
        self._wire_counts = None
        self.pending = torch.empty_like(self.slots)
        self.history = torch.empty_like(self.slots)
        if fused and width == 1:
            # Direct decode updates the working state in place, without a ring.
            self.pending.zero_()
            self.history.fill_(1)
        # MegaKDA Mode B writes every layer's local output into this one
        # bucket-private buffer (out=), allocated at the first launch.
        self.out_local = None
        self._replay_gather = None

    @property
    def mamba_cache_indices(self):
        return self.slots

    def replay_gather(self, ring):
        # Build once in the first fallback layer. Capture records these ops
        # after the descriptor gather, so replay observes the new slot order.
        if self._replay_gather is None:
            self._replay_gather = _replay_indices(self.slots, ring, self.width)
        return self._replay_gather

    def _current_generation(self, slots):
        return self.pool.kda_generation.index_select(
            0, slots.clamp(0, self.pool.kda_generation.numel() - 1)
        )

    def refresh(self, requests, owner_slots, positions):
        """AG once before the first layer. Keep k/gen/P/width in owner order."""
        if any(t.numel() != self.bucket for t in (requests, owner_slots, positions)):
            raise ValueError("Owner request, slot and position rows must match B")
        live = requests > 0
        u = owner_slots.long()
        k = u + self.group.rank_in_group * self.capacity
        row, generation, prefix = self.pool.kda_owner_binding.index_select(
            1, u.clamp(0, self.capacity)
        ).unbind()
        # Verify seq_lens excludes the draft chain. Plain decode includes
        # its input token. Both must start at the next committed position.
        start = positions.long() - int(self.width == 1)
        bound = (requests == row) & (prefix == start)
        k = torch.where(bound & (u > 0) & (u <= self.capacity), k, -1)
        desc = torch.stack(
            (
                k,
                generation,
                start,
                torch.full_like(k, self.width),
            ),
            dim=1,
        )
        desc.masked_fill_(~live[:, None], 0)
        if self._diag is None:
            self.group.all_gather_into_tensor(self.desc, desc)
        else:
            local = torch.stack((requests.long(), u, row, prefix), dim=1)
            self.group.all_gather_into_tensor(
                self._diag, torch.cat((desc, local), dim=1)
            )
            self.desc.copy_(self._diag[:, :4])
        slots, generation, starts, widths = self.desc.unbind(dim=1)
        valid = widths != 0
        owner_start = (self.indices // self.bucket) * self.capacity
        # Only rows belonging to the same owner can duplicate a valid k.
        blocks = slots.view(self.group.world_size, self.bucket)
        unique = (blocks[:, :, None] == blocks[:, None, :]).sum(-1).flatten() == 1
        ok = (
            (slots > owner_start)
            & (slots <= owner_start + self.capacity)
            & (generation > 0)
            & (starts >= 0)
            & (self._current_generation(slots) == generation)
            & (widths == self.width)
            & unique
        )
        descriptors_ok = (~valid | ok).all()
        if self._diag is not None:
            self._record_descriptor(valid & ~ok, descriptors_ok, owner_start, unique)
        KdaCheck.DESCRIPTOR.require(self.pool, descriptors_ok)
        valid = valid & ok
        self._replay_gather = None
        if self.fused:
            # Mode B reads rank-major rows in place. A hole must never
            # address slot zero, or any slot owned by a previous generation.
            pad = ~valid
            self.slots.copy_(slots.masked_fill(pad, -1))
        else:
            self._pack_slots(valid, slots)
            pad = self.pad
        if self.width == 1:
            self._advance_prefix(valid.long())
            return
        q = self.pool.megakda_lazy_pending.index_select(
            0, self.slots.long().clamp_min(0)
        )
        self.pending.copy_(q.masked_fill(pad, 0))
        pending_ok = ((self.pending >= 0) & (self.pending <= self.width)).all()
        KdaCheck.PENDING.require(self.pool, pending_ok)
        # Keep Conv history indices safe until a failed check reaches the host.
        self.pending.clamp_(0, self.width)
        # P writes the three valid Conv4 taps at the right of T+2.
        self.history.copy_(torch.where(self.pending > 0, self.pending, self.width))
        self.ready.copy_(descriptors_ok & pending_ok)

    def _pack_slots(self, valid, slots):
        # Stable partition, including a *permutation* of all unused tail rows.
        # Every index passed to scatter is unique even on an empty group.
        prefix = valid.long().cumsum(0)
        count = prefix[-1]
        self.dst.copy_(torch.where(valid, prefix - 1, count + self.indices - prefix))
        self.src.scatter_(0, self.dst, self.indices)
        self.pad.copy_(self.indices >= count)
        self.slots.copy_(slots.index_select(0, self.src))
        self.slots.masked_fill_(self.pad, -1)
        self.query_start_loc[0].zero_()
        self.query_start_loc[1:].copy_(
            torch.minimum(self.indices + 1, count) * self.width
        )

    def _record_descriptor(self, bad, descriptors_ok, owner_start, unique):
        # Graph-safe first error latch shared across buckets. A later overlap
        # launch must not overwrite the bad row, even if it too fails.
        idx = bad.int().argmax().reshape(1)
        packet = self._diag.index_select(0, idx).flatten()
        u = packet[5:6]
        raw_k = owner_start.index_select(0, idx) + u
        # An out-of-range u must not read the next owner's generation.
        raw_k = torch.where((u > 0) & (u <= self.capacity), raw_k, 0)
        table_gen = self._current_generation(raw_k)
        pending = self.pool.megakda_lazy_pending
        prev = (
            pending.index_select(0, raw_k.clamp(0, pending.numel() - 1)).long()
            if pending is not None
            else torch.zeros_like(idx)
        )
        snapshot = torch.cat(
            (
                torch.full_like(idx, self.bucket),
                torch.full_like(idx, self.width),
                torch.full_like(idx, self.capacity),
                idx,
                packet,
                table_gen,
                unique.index_select(0, idx).long(),
                prev,
            )
        )
        first = self.pool.kda_descriptor_detail
        first.copy_(torch.where((first[0] == 0) & ~descriptors_ok, snapshot, first))

    def _advance_prefix(self, increments):
        n = self.group.rank_in_group
        local = slice(n * self.bucket, (n + 1) * self.bucket)
        u = (self.desc[local, 0] - n * self.capacity).clamp(0, self.capacity)
        # Padding contributes zero to the reserved sink, including idle ranks.
        self.pool.kda_owner_binding[2].scatter_add_(0, u, increments[local].long())

    def forward(self, x, owner, local_heads):
        """Exchange hidden rows only inside the attention boundary."""
        if x.ndim != 2 or x.shape[0] != self.bucket * self.width:
            raise ValueError("KDA owner hidden shape must be [B * width, H]")
        n, w, h = self.slots.numel(), self.width, x.shape[1]
        gathered = x.new_empty((n * w, h))
        self.group.all_gather_into_tensor(gathered, x.contiguous())
        packed = gathered.view(n, w, h).index_select(0, self.src)
        packed.masked_fill_(self.pad[:, None, None], 0)
        view = KdaBatchView(owner.forward_mode, owner.spec_info, self)
        partial = local_heads(packed.view(n * w, h), view)
        if partial.shape != gathered.shape:
            raise ValueError(
                "KDA local projection must preserve the physical token shape"
            )
        rs_input = partial.reshape(n, w, h).index_select(0, self.dst)
        rs_input.masked_fill_((self.desc[:, 3] == 0)[:, None, None], 0)
        output = x.new_empty(x.shape)
        self.group.reduce_scatter_tensor(output, rs_input.view(n * w, h))
        return output

    def commit(self, accept_lens):
        """Publish counts (including root) exactly once in original owner order."""
        if accept_lens.ndim != 1 or accept_lens.numel() > self.bucket or self.width < 2:
            raise ValueError("Invalid KDA accepted-length shape or verify width")
        if self.desc.device.type == "npu":
            from sglang.srt.hardware_backend.npu.attention.kda_tp_commit import (
                try_commit,
            )

            if try_commit(self, accept_lens):
                return
        self.owner_counts.zero_()
        self.owner_counts[: accept_lens.numel()].copy_(accept_lens)
        k, gen, _, widths = self.desc.unbind(dim=1)
        live = widths != 0
        local = live.view(self.group.world_size, self.bucket)[self.group.rank_in_group]
        ordinals = local.long().cumsum(0) - 1
        counts = self.owner_counts.index_select(0, ordinals.clamp_min(0))
        counts.masked_fill_(~local, 0)
        # Publish a mismatched owner count to all heads before validating it.
        counts.masked_fill_(local.sum() != accept_lens.numel(), -1)
        self.group.all_gather_into_tensor(self.accepted, counts)
        ok = (
            (self.accepted > 0)
            & (self.accepted <= self.width)
            & (self._current_generation(k) == gen)
            & (k > 0)
            & (k < self.pool.kda_generation.numel())
        )
        valid_round = self.ready & torch.where(live, ok, self.accepted == 0).all()
        KdaCheck.COMMIT.require(self.pool, valid_round)
        slots = torch.where(live & valid_round, k, -1).int()
        if slots.device.type == "cpu":
            _write_rows(self.pool.megakda_lazy_pending, slots, self.accepted)
        else:
            from sglang.srt.hardware_backend.npu.attention.megakda_lazy import commit

            commit(self.pool, slots, self.accepted, from_step=False)
        self._advance_prefix(torch.where(live & valid_round, self.accepted, 0))
        self.ready.zero_()


def _write_rows(dest, slots, values):
    """Write complete rows, leaving all padding (including slot zero) untouched."""
    if dest.device.type == "cpu":
        mask = slots > 0
        dest.index_copy_(0, slots[mask].long(), values[mask].to(dest.dtype))
    else:
        from sglang.srt.hardware_backend.npu.attention.megakda_lazy import write_rows

        write_rows(dest, slots, values.contiguous())


def _normalized(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _recur(state, k, v, g, beta):
    # The pool stores [V,K]. The raw ring stores K before L2 normalization.
    k = _normalized(k)
    decayed = state * g.exp().unsqueeze(-2)
    delta = (v.float() - (decayed * k.unsqueeze(-2)).sum(-1)) * beta.unsqueeze(-1)
    # Reuse the private decay buffer. The old state is still needed by
    # rows whose accepted prefix ended before this step.
    return decayed.add_(delta.unsqueeze(-1) * k.unsqueeze(-2))


def _replay_indices(slots, ring, width):
    gather = slots.long().clamp_min(0)
    heads, length = ring.shape[1:3]
    if width == length:
        return gather, None
    # Flatten [slot, head, time] before indexing. Slicing the full pool to
    # :width first would present a non-contiguous input to device index_select.
    head = torch.arange(heads, device=slots.device)
    step = torch.arange(width, device=slots.device)
    start = (gather[:, None] * heads + head) * length
    return gather, (start[:, :, None] + step).flatten()


def lazy_kda_verify(layer, cache, slots, pending, width, qkv, a, b, *, indices=None):
    """Static-width ReplaySSM for shapes outside the native MegaKDA envelope.

    All loops depend on the configured width. Only masked row stores touch the
    persistent pool. Each layer reads the same pending counts frozen at AG.
    """
    rows = slots.numel()
    heads, dim = layer.num_v_heads, layer.head_k_dim
    if indices is None:
        indices = _replay_indices(slots, cache.replayssm_rawk, width)
    gather, records = indices
    state = cache.temporal.index_select(0, gather).float()
    rings = (
        cache.replayssm_rawk,
        cache.replayssm_rawv,
        cache.replayssm_g,
        cache.replayssm_beta,
    )
    if records is None:
        old = [ring.index_select(0, gather) for ring in rings]
    else:
        old = [
            ring.flatten(0, 2)
            .index_select(0, records)
            .view(rows, heads, width, *ring.shape[3:])
            for ring in rings
        ]
    for i in range(width):
        state = torch.where(
            (pending > i)[:, None, None, None],
            _recur(state, *(r[:, :, i] for r in old)),
            state,
        )
    del old
    _write_rows(cache.temporal, slots, state)

    conv = cache.conv[0]
    if conv.shape[1] != width + 2 or layer.conv_weights.shape[-1] != 4:
        raise ValueError("GLM lazy replay requires Conv4 and a T+2 history")
    prev = conv.index_select(0, gather)
    history_end = torch.where(pending > 0, pending, width).long()
    offsets = history_end[:, None] - 1 + torch.arange(3, device=slots.device)
    history = prev.gather(1, offsets[:, :, None].expand(-1, -1, prev.shape[2]))
    x = torch.cat((history, qkv.view(rows, width, -1)), dim=1)
    _write_rows(conv, slots, x[:, 1:])
    # Match MegaKDA's FP32 Conv4 taps and pairwise accumulation before
    # rounding the activated K/V records to the ring dtype.
    taps = layer.conv_weights.float()
    y = x[:, :width].float() * taps[:, 0] + x[:, 1 : width + 1].float() * taps[:, 1]
    y += x[:, 2 : width + 2].float() * taps[:, 2] + x[:, 3:].float() * taps[:, 3]
    if layer.bias is not None:
        y = y + layer.bias
    q, k, v = F.silu(y).to(qkv.dtype).view(rows, width, 3, heads, dim).unbind(2)
    gate = a.float().reshape(rows, width, heads, dim) + layer.dt_bias.view(heads, dim)
    rate = layer.A_log.view(heads, 1).float().exp()
    if layer.lower_bound is None:
        g = -rate * F.softplus(gate)
    else:
        g = layer.lower_bound * torch.sigmoid(rate * gate)
    beta = b.float().reshape(rows, width, heads).sigmoid()
    for ring, values in zip(rings, (k, v, g, beta)):
        _write_rows(ring[:, :, :width], slots, values.transpose(1, 2))
    outputs = []
    for i in range(width):
        state = _recur(state, k[:, i], v[:, i], g[:, i], beta[:, i])
        outputs.append((state * _normalized(q[:, i]).unsqueeze(-2)).sum(-1) * dim**-0.5)
    return (
        torch.stack(outputs, dim=1).reshape(1, rows * width, heads, dim).to(qkv.dtype)
    )
