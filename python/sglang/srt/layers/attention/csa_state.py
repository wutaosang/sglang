from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import torch

from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class CsaCompressorState:
    """Compressor rings that follow the Mamba slot through prefix cache handoffs."""

    def __init__(
        self, rings: Iterable[tuple[str, torch.Tensor, int]], num_slots: int
    ) -> None:
        # Extra banks reserved for graph padding have no persisted state IDs.
        self.rings = tuple(
            (name, ring[:num_slots], layer_id) for name, ring, layer_id in rings
        )

    def reset_slots(self, indices: torch.Tensor) -> None:
        indices = indices.long()
        for _, ring, _ in self.rings:
            ring.index_fill_(0, indices, 0)

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        src_index = src_index.long()
        dst_index = dst_index.long()
        for _, ring, _ in self.rings:
            ring.index_copy_(0, dst_index, ring.index_select(0, src_index))

    def get_cpu_slots(self, indices: torch.Tensor) -> tuple[torch.Tensor, ...]:
        indices = indices.long()
        return tuple(
            ring.index_select(0, indices).to("cpu", non_blocking=True)
            for _, ring, _ in self.rings
        )

    def load_cpu_slots(
        self, data: tuple[torch.Tensor, ...], indices: torch.Tensor
    ) -> None:
        indices = indices.long()
        for (_, ring, _), rows in zip(self.rings, data, strict=True):
            ring.index_copy_(0, indices, rows.to(ring.device, non_blocking=True))

    def iter_transfer_state_entries(self):
        for name, ring, layer_id in self.rings:
            yield name, ring, None, layer_id


def csa_state_slots(
    request_ids: torch.Tensor,
    *,
    token_to_kv_pool=None,
    req_to_token_pool=None,
) -> torch.Tensor:
    """Map CSA state to persistent slots while leaving token lookup request-indexed."""
    if token_to_kv_pool is None:
        token_to_kv_pool = get_token_to_kv_pool()
    if not token_to_kv_pool.csa_state_is_mamba_slotted:
        return request_ids
    if req_to_token_pool is None:
        req_to_token_pool = get_req_to_token_pool()
    # The GLM paged window allocator uses static state IDs. This also works
    # when the CSA metadata hook runs before the KDA metadata hook.
    return req_to_token_pool.get_mamba_indices(request_ids.long())


def track_csa_state(
    forward_batch: ForwardBatch,
    *,
    state: torch.Tensor,
    state_slots: torch.Tensor,
    query_lengths: torch.Tensor,
    sequence_lengths: torch.Tensor,
    projected: torch.Tensor | None = None,
) -> None:
    """Save the ring at the KDA checkpoint boundary.

    Decode copies the working ring after the compressor. Prefill passes the
    current chunk's projections and snapshots before overwriting the old ring.
    Target verify checkpoints are handled by the accepted-state commit.
    """
    if (
        not get_token_to_kv_pool().csa_state_is_mamba_slotted
        or forward_batch.mamba_track_mask is None
        or forward_batch.mamba_track_indices is None
        or forward_batch.forward_mode.is_target_verify()
    ):
        return
    tracked = get_attn_backend().linear_attn_backend.state_tracking_indices
    if tracked is None:
        return

    rows = state_slots.numel()
    mask = forward_batch.mamba_track_mask[:rows] & (tracked[:rows] > 0)
    destination = torch.where(mask, tracked[:rows], 0).long()
    source = torch.where(mask, state_slots, 0).long()
    if forward_batch.forward_mode.is_decode():
        snapshot = state.index_select(0, source)
    else:
        lengths = forward_batch.mamba_track_aligned_lens()
        if lengths is None:
            return
        if projected is None:
            raise ValueError("CSA prefill checkpoint requires compressor projections")
        snapshot = _prefill_ring_snapshot(
            state, source, query_lengths, sequence_lengths, lengths[:rows], projected
        )
    _write_snapshot(state, destination, snapshot, mask)


def _write_snapshot(
    state: torch.Tensor,
    destination: torch.Tensor,
    snapshot: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    # Inactive graph rows all target the reserved zero slot and write zeros.
    destination = torch.where(mask, destination, 0).long()
    snapshot = snapshot.masked_fill(~mask[:, None, None], 0)
    state.index_copy_(0, destination, snapshot)


def commit_csa_verify_state(
    state: torch.Tensor,
    candidate: torch.Tensor,
    *,
    working_slots: torch.Tensor,
    track_slots: torch.Tensor | None,
    seq_lens: torch.Tensor,
    accept_lens: torch.Tensor,
    steps_to_track: torch.Tensor | None,
    verify_width: int,
) -> None:
    """Commit the accepted part of a request-major verify to both ring views."""
    offsets = torch.arange(verify_width, device=state.device)
    ring_positions = (seq_lens[:, None].long() + offsets) % state.shape[1]
    staging_rows = torch.arange(seq_lens.numel(), device=state.device)[:, None]
    banks = working_slots.long()
    cache_rows = banks[:, None]
    candidates = candidate[staging_rows, ring_positions]
    original = state[cache_rows, ring_positions]
    if track_slots is not None and steps_to_track is not None:
        # Prefix tracking can fall before the last accepted token. Form the
        # checkpoint from the old ring and the earlier accepted projections.
        checkpoint_lengths = (steps_to_track + 1).clamp_min(0).minimum(accept_lens)
        snapshot = state.index_select(0, banks)
        prefix = offsets[None, :] < checkpoint_lengths[:, None]
        snapshot[staging_rows, ring_positions] = torch.where(
            prefix[..., None], candidates, original
        )
        mask = (checkpoint_lengths > 0) & (track_slots > 0)
        _write_snapshot(state, track_slots, snapshot, mask)

    accepted = offsets[None, :] < accept_lens[:, None]
    state[cache_rows, ring_positions] = torch.where(
        accepted[..., None], candidates, original
    )


def _prefill_ring_snapshot(
    state: torch.Tensor,
    source: torch.Tensor,
    query_lengths: torch.Tensor,
    sequence_lengths: torch.Tensor,
    aligned_lengths: torch.Tensor,
    projected: torch.Tensor,
) -> torch.Tensor:
    ring_size = state.size(1)
    prefix_lengths = sequence_lengths - query_lengths
    aligned_lengths = aligned_lengths.clamp_min(0).minimum(query_lengths)
    boundary = prefix_lengths + aligned_lengths
    columns = torch.arange(ring_size, device=state.device)
    # Use the last chronological position before the boundary for each
    # physical ring column, so the snapshot retains its original offsets.
    last = boundary[:, None] - 1
    positions = last - (last - columns).remainder(ring_size)
    old = state.index_select(0, source)
    token_offsets = (query_lengths.cumsum(0) - query_lengths)[:, None]
    token_indices = token_offsets + positions - prefix_lengths[:, None]
    token_indices = token_indices.clamp(0, projected.size(0) - 1).flatten().long()
    new = projected.index_select(0, token_indices).view_as(old)
    snapshot = torch.where(
        (positions >= prefix_lengths[:, None])[..., None], new.to(old.dtype), old
    )
    return snapshot.masked_fill((positions < 0)[..., None], 0)
