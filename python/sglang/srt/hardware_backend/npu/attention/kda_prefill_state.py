"""Per-request Conv state for Ascend KDA extend."""

from contextlib import contextmanager

import torch


@contextmanager
def active_conv_window(state, slots, history):
    """Remap the kernel's cache ids to a private batch while PD reads other rows."""
    live = slots > 0
    ids = slots.clamp_min(0).long()
    local = torch.arange(slots.numel(), device=slots.device, dtype=slots.dtype)
    local = torch.where(live, local, -1)
    rows = state.index_select(0, ids)
    window = rows[:, -history:, :].contiguous()
    yield window, local
    rows[:, -history:, :].copy_(window)
    # Preserve the padding sink even when a kernel modifies its unused work rows.
    rows = torch.where(live[:, None, None], rows, state[:1])
    state.index_copy_(0, ids, rows)


@contextmanager
def prefill_conv_window(state, slots, history):
    from sglang.srt.runtime_context import get_disagg

    if get_disagg().kda_direct:
        with active_conv_window(state, slots, history) as active:
            yield active
        return
    window = state[:, -history:, :].contiguous()
    yield window, slots
    state[:, -history:, :] = window
