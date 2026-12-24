# SPDX-License-Identifier: Apache-2.0
"""Owner-sharded MoBA KV cache for Kimi K3.2 Ascend PD prefill."""

import logging

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.layers.cp.utils import get_layer_owner, get_layer_shard_range
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class LayerSplitNPUMoBATokenToKVPool(NPUMHATokenToKVPool):
    """Keep each MoBA layer on its CP owner and share prefix K on demand."""

    def __init__(self, *, layer_num, layer_shard_rank, layer_shard_size, **kwargs):
        self.layer_shard_enabled = True
        self.layer_shard_rank = layer_shard_rank
        self.layer_shard_size = layer_shard_size
        self.total_moba_layers = layer_num
        start, end = get_layer_shard_range(
            layer_shard_rank, layer_shard_size, layer_num
        )
        self.layer_shard_start = start
        super().__init__(
            layer_num=end - start, start_layer=start, end_layer=end - 1, **kwargs
        )
        logger.info(
            "MoBA KV layer split CP%d/%d owns compact layers [%d, %d) of %d",
            layer_shard_rank,
            layer_shard_size,
            start,
            end,
            layer_num,
        )

    def _create_buffers(self):
        super()._create_buffers()
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.remote_key_buffer = torch.empty_like(self.k_buffer[0])

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        return k_size + self.remote_key_buffer.nbytes, v_size

    def set_kv_buffer(
        self, layer, loc_info, cache_k, cache_v, *args, layer_id_override=None, **kwargs
    ):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        if self.start_layer <= layer_id < self.start_layer + self.layer_num:
            super().set_kv_buffer(
                layer,
                loc_info,
                cache_k,
                cache_v,
                *args,
                layer_id_override=layer_id,
                **kwargs,
            )

    def gather_key_buffer(self, layer_id, prefix_bound, loc, key):
        owner = get_layer_owner(layer_id, self.layer_shard_size, self.total_moba_layers)
        is_owner = owner == self.layer_shard_rank
        if is_owner:
            buffer = self.get_key_buffer(layer_id)
        else:
            buffer = self.remote_key_buffer
        rows = buffer.view(-1, self.head_dim)
        if prefix_bound:
            group = get_parallel().attn_cp_group
            torch.distributed.broadcast(
                rows[:prefix_bound], src=group.ranks[owner], group=group.device_group
            )
        if not is_owner:
            # K was already gathered in sequence order. Only the owner keeps
            # these writes past this layer; the other ranks use one scratch.
            rows.index_copy_(
                0, loc.long(), key.reshape(-1, self.head_dim).to(rows.dtype)
            )
        return rows
