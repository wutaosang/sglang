"""Per-request PLE side states (short-conv window, N-gram context),
addressed by the request's MambaPool slot and registered on that pool,
so every slot lifecycle event carries them along."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, List, Optional, Protocol, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

# State layer IDs are serialized as uint32 by the disaggregation protocols.
# Reserve the largest value for PLE's request-wide N-gram state, which is not
# owned by any model layer.
PLE_NGRAM_STATE_LAYER_ID = (1 << 32) - 1

# The parts a KV pool's layer router names these states by.
SHORT_CONV_PART = "short_conv"
NGRAM_PART = "ngram"


class SlotIndexedState(Protocol):
    """Per-request state addressed by MambaPool slot index,
    carried through every slot handoff;
    every method must be a no-op when the backing tensor is None (a disabled pool)."""

    def reset_slots(self, indices: torch.Tensor) -> None: ...

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None: ...

    def get_cpu_slots(self, indices: torch.Tensor) -> Any: ...

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None: ...

    def iter_transfer_state_entries(self): ...


class ShortConvPool:
    def __init__(
        self,
        *,
        size: int,
        state_shape: Optional[Tuple[int, int]],
        layer_ids: List[int],
        dtype: torch.dtype,
        device: str,
        spec_state_size: int = 0,
        enable_memory_saver: bool = False,
        speculative_num_draft_tokens: Optional[int] = None,
    ):
        self.size = size
        self.device = device
        self.layer_map = {layer_id: i for i, layer_id in enumerate(layer_ids)}
        self.conv_state = None
        self.intermediate_conv_state = None
        if not layer_ids or state_shape is None:
            return

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.conv_state = torch.zeros(
                size=(len(layer_ids), size + 1) + state_shape,
                dtype=dtype,
                device=device,
            )
            if speculative_num_draft_tokens is not None:
                self.intermediate_conv_state = torch.zeros(
                    size=(
                        len(layer_ids),
                        spec_state_size + 1,
                        speculative_num_draft_tokens,
                    )
                    + state_shape,
                    dtype=dtype,
                    device=device,
                )

    @property
    def enabled(self) -> bool:
        return self.conv_state is not None

    def layer_cache(self, layer_id: int) -> torch.Tensor:
        assert self.conv_state is not None
        assert layer_id in self.layer_map
        return self.conv_state[self.layer_map[layer_id]]

    def layer_intermediate_cache(self, layer_id: int) -> Optional[torch.Tensor]:
        if self.intermediate_conv_state is None:
            return None
        assert layer_id in self.layer_map
        return self.intermediate_conv_state[self.layer_map[layer_id]]

    def clear(self):
        # Deliberate no-op: flush_cache() can run while GPU_MEMORY_TYPE_KV_CACHE is
        # paused, and conv_state lives under that tag; reset_slots owns per-slot init.
        pass

    # SlotIndexedState: slot is dim 1, behind the layer dim.

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.conv_state is not None and indices.numel() > 0:
            self.conv_state[:, indices] = 0

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.conv_state is not None:
            self.conv_state[:, dst_index] = self.conv_state[:, src_index]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.conv_state is None:
            return None
        return self.conv_state[:, indices].to("cpu", non_blocking=True)

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.conv_state is None or data is None:
            return
        self.conv_state[:, indices] = data.to(self.conv_state.device, non_blocking=True)

    def iter_transfer_state_entries(self):
        """Yield replicated per-layer state for PD transfer."""
        if self.conv_state is None:
            return
        for layer_id, layer_index in self.layer_map.items():
            yield (
                "ple_short_conv",
                self.conv_state[layer_index],
                None,
                layer_id,
            )


class NGramPool:
    def __init__(
        self,
        *,
        size: int,
        context_len: int,
        eos_token_id: int,
        device: str,
        spec_state_size: int = 0,
        enable_memory_saver: bool = False,
        speculative_num_draft_tokens: Optional[int] = None,
    ):
        self.size = size
        self.context_len = context_len
        self.eos_token_id = eos_token_id
        self.device = device
        self.context = None
        self.intermediate_context = None
        if context_len <= 0:
            return

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.context = torch.full(
                (size + 1, context_len),
                eos_token_id,
                dtype=torch.long,
                device=device,
            )
            if speculative_num_draft_tokens is not None:
                self.intermediate_context = torch.full(
                    (spec_state_size + 1, speculative_num_draft_tokens, context_len),
                    eos_token_id,
                    dtype=torch.long,
                    device=device,
                )

    @property
    def enabled(self) -> bool:
        return self.context is not None

    def get_context(self, indices: torch.Tensor) -> torch.Tensor:
        assert self.context is not None
        return self.context.index_select(0, indices.to(dtype=torch.long))

    def set_context(self, indices: torch.Tensor, context: torch.Tensor):
        if self.context is not None and indices.numel() > 0:
            self.context[indices.to(dtype=torch.long)] = context.to(
                device=self.context.device, dtype=self.context.dtype
            )

    def set_intermediate_context(
        self, context: torch.Tensor, indices: Optional[torch.Tensor] = None
    ):
        if self.intermediate_context is not None and context.numel() > 0:
            context = context.to(device=self.context.device, dtype=self.context.dtype)
            if indices is None:
                self.intermediate_context[: context.shape[0], : context.shape[1]].copy_(
                    context
                )
            else:
                self.intermediate_context[
                    indices.to(device=self.context.device, dtype=torch.long),
                    : context.shape[1],
                ] = context

    def clear(self):
        # Deliberate no-op: see ShortConvPool.clear(). reset_slots restores the EOS
        # fill per slot.
        pass

    # SlotIndexedState: slot is dim 0, no layer dim.

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.context is not None and indices.numel() > 0:
            self.context[indices.to(dtype=torch.long)] = self.eos_token_id

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.context is not None:
            src = src_index.to(dtype=torch.long)
            dst = dst_index.to(dtype=torch.long)
            self.context[dst] = self.context[src]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.context is None:
            return None
        return self.context[indices.to(dtype=torch.long)].to("cpu", non_blocking=True)

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.context is None or data is None:
            return
        self.context[indices.to(dtype=torch.long)] = data.to(
            self.context.device, non_blocking=True
        )

    def iter_transfer_state_entries(self):
        """Yield replicated request-wide N-gram history for PD transfer."""
        if self.context is not None:
            yield "ple_ngram", self.context, None, PLE_NGRAM_STATE_LAYER_ID


class CsaRingPool:
    """The CSA continuation rings, addressed by MambaPool slot.

    A CSA layer keeps a short raw-window ring beside its compressed KV, and that
    ring is request state exactly as a KDA layer's conv/SSM state is: it
    describes the request at its current position, a prefix hit has to hand it
    back, and a copy-on-write has to move it with the slot.  Registering it on
    the state pool as a slot sibling gives it every one of those, because the
    pool already carries siblings through clear / copy / host round-trip / PD
    transfer -- the same path ``ShortConvPool`` and ``NGramPool`` take.

    Layout is ``[num_layers, size + 1, ring_size, width]``: the slot axis sits
    behind the layer axis, exactly like ``ShortConvPool``'s, and slot 0 is the
    pool's reserved row.  ``ring_size`` rows is all a ring ever holds, so a slot
    copy carries a whole window and never needs the position it was taken at.
    """

    def __init__(
        self,
        *,
        size: int,
        layer_ids,
        ring_size: int,
        head_dim: int,
        index_head_dim: int,
        coff: int,
        device: str,
        enable_memory_saver: bool = False,
    ):
        self.size = int(size)
        self.ring_size = int(ring_size)
        # The state entry numbers a part's layer axis from 0; the pool's own
        # layer map keeps the model ids so the backend can look a layer up.
        self.layer_map = {layer_id: i for i, layer_id in enumerate(layer_ids)}
        self.head_width = 2 * int(coff) * int(head_dim)
        self.index_width = 2 * int(coff) * int(index_head_dim)
        # The normalised raw window is one head's worth: ``wkv[D:2D]``.
        self.raw_width = int(head_dim)
        self.state = None
        self.idx_state = None
        self.raw_state = None
        if not self.layer_map:
            return

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=device)
        )
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            # ``empty``, not ``zeros``: the compressor fills these rows, and a
            # memset here would be recorded into the decode graph and wipe the
            # compressor's output on every replay.  The reserved slot 0 is never
            # written, so it is zeroed once and stays that way -- it is also the
            # redirect target for a graph's invalid window lanes.
            shape = (len(self.layer_map), self.size + 1, self.ring_size)
            self.state = torch.empty(
                (*shape, self.head_width), dtype=torch.float32, device=device
            )
            self.idx_state = torch.empty(
                (*shape, self.index_width), dtype=torch.float32, device=device
            )
            # The raw window the SFA reads, ``wkv[D:2D]`` normalised.  It is a
            # projection of ``state`` (``raw_window``), kept materialised because
            # the SFA wants it per query and the compressor already has it in
            # registers -- but it is *derived* state, so it must ride with the
            # slot: a hit that restored ``state`` and left this behind would have
            # the SFA read another request's window.
            self.raw_state = torch.empty(
                (*shape, self.raw_width), dtype=torch.bfloat16, device=device
            )
            self.state[:, 0].zero_()
            self.idx_state[:, 0].zero_()
            self.raw_state[:, 0].zero_()

    @property
    def enabled(self) -> bool:
        return self.state is not None

    def layer_cache(self, layer_id: int) -> torch.Tensor:
        """One layer's rings, ``[size + 1, ring_size, width]``."""
        assert self.state is not None, "CSA ring pool is disabled"
        return self.state[self.layer_map[layer_id]]

    def layer_index_cache(self, layer_id: int) -> torch.Tensor:
        assert self.idx_state is not None, "CSA ring pool is disabled"
        return self.idx_state[self.layer_map[layer_id]]

    def layer_raw_cache(self, layer_id: int) -> torch.Tensor:
        """One layer's raw window, ``[size + 1, ring_size, head_dim]`` bf16."""
        assert self.raw_state is not None, "CSA ring pool is disabled"
        return self.raw_state[self.layer_map[layer_id]]

    def clear(self):
        # Deliberate no-op, same reason as ShortConvPool: the tensor lives under
        # GPU_MEMORY_TYPE_KV_CACHE and may be paused; reset_slots owns per-slot
        # initialisation.
        pass

    # SlotIndexedState: slot is dim 1, behind the layer dim.

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.state is not None and indices.numel() > 0:
            self.state[:, indices] = 0
            self.idx_state[:, indices] = 0
            self.raw_state[:, indices] = 0

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.state is not None:
            self.state[:, dst_index] = self.state[:, src_index]
            self.idx_state[:, dst_index] = self.idx_state[:, src_index]
            self.raw_state[:, dst_index] = self.raw_state[:, src_index]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.state is None:
            return None
        return (
            self.state[:, indices].to("cpu", non_blocking=True),
            self.idx_state[:, indices].to("cpu", non_blocking=True),
            self.raw_state[:, indices].to("cpu", non_blocking=True),
        )

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.state is None or data is None:
            return
        state_cpu, idx_cpu, raw_cpu = data
        self.state[:, indices] = state_cpu.to(self.state.device, non_blocking=True)
        self.idx_state[:, indices] = idx_cpu.to(
            self.idx_state.device, non_blocking=True
        )
        self.raw_state[:, indices] = raw_cpu.to(
            self.raw_state.device, non_blocking=True
        )

    def iter_transfer_state_entries(self):
        """Yield replicated per-layer ring state for PD transfer."""
        if self.state is None:
            return
        for layer_id, layer_index in self.layer_map.items():
            yield ("glm_csa_ring", self.state[layer_index], None, layer_id)
            yield ("glm_csa_index_ring", self.idx_state[layer_index], None, layer_id)
            yield ("glm_csa_raw_ring", self.raw_state[layer_index], None, layer_id)
