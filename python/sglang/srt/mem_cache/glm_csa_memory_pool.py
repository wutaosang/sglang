"""KV pool carrying the GLM-CSA compressed-attention caches.

GLM-CSA is a hybrid KDA + compressed-attention model.  The KDA layers keep
their recurrent state in the :class:`MambaPool` (the Kimi-K3 path), while the
CSA layers need a token-addressed cache for the learned ratio-2 compressor:

* ``raw``  -- the per-token ``wkv`` / ``wgate`` projections (both halves of the
  overlap layout), so a cached prefix can be re-compressed and its raw window
  read back after a radix-cache hit.
* ``comp`` -- the per-block compressed KV, stored at the slot of the block's
  last token.  That slot is owned by the radix tree, so the compressed entries
  of a cached prefix travel with the full-KV pages.

Every buffer is indexed by the same physical slot ids the radix cache hands
out, which is what makes prefix caching work: a matched prefix reuses the same
slots and therefore the same CSA state.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MambaPool


class GlmCsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid KDA + CSA pool: mamba state plus token-addressed CSA caches."""

    @staticmethod
    def glm_csa_bytes_per_token(
        *,
        head_dim: int,
        index_head_dim: int,
        num_layers: int,
        element_size: int,
    ) -> int:
        """Per-token CSA cost: raw kv+score (2D each) and one compressed row
        per token (the block-end slot is charged for every token so the buffer
        stays slot-addressed)."""
        per_layer = (
            4 * head_dim  # raw kv (2D) + raw score (2D)
            + 4 * index_head_dim  # indexer raw kv (2D) + raw score (2D)
            + head_dim  # compressed kv (block-end slot)
            + index_head_dim  # compressed indexer kv (block-end slot)
        )
        return per_layer * element_size * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids,
        device: str,
        mamba_pool: MambaPool,
        glm_csa_index_head_dim: int,
        glm_csa_ratio: int = 2,
        **kwargs,
    ):
        if glm_csa_index_head_dim <= 0:
            raise ValueError("GLM-CSA needs a positive index_head_dim")
        if glm_csa_ratio <= 0:
            raise ValueError("GLM-CSA needs a positive compress ratio")
        self.csa_head_dim = int(head_dim)
        self.csa_index_head_dim = int(glm_csa_index_head_dim)
        self.csa_ratio = int(glm_csa_ratio)
        # Placeholders so ``super().__init__`` (which calls the overridden
        # ``get_kv_size_bytes``) can see the buffers before they exist.
        self.csa_kv = []
        self.csa_score = []
        self.csa_idx_kv = []
        self.csa_idx_score = []
        self.csa_comp_kv = []
        self.csa_idx_comp_kv = []
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            **kwargs,
        )
        num_layers = len(self.full_attention_layer_id_mapping)

        def alloc(rows: int, cols: int) -> torch.Tensor:
            return torch.empty((rows, cols), dtype=dtype, device=device)

        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.csa_kv = [alloc(size, 2 * self.csa_head_dim) for _ in range(num_layers)]
            self.csa_score = [
                alloc(size, 2 * self.csa_head_dim) for _ in range(num_layers)
            ]
            self.csa_idx_kv = [
                alloc(size, 2 * self.csa_index_head_dim) for _ in range(num_layers)
            ]
            self.csa_idx_score = [
                alloc(size, 2 * self.csa_index_head_dim) for _ in range(num_layers)
            ]
            # Compressed rows are addressed by the block's last-token slot.
            self.csa_comp_kv = [
                alloc(size, self.csa_head_dim) for _ in range(num_layers)
            ]
            self.csa_idx_comp_kv = [
                alloc(size, self.csa_index_head_dim) for _ in range(num_layers)
            ]
        self.mem_usage = self.get_kv_size_bytes() / (1024**3)

    def _csa_index(self, layer_id: int) -> int:
        return self.full_attention_layer_id_mapping[layer_id]

    def set_csa_token(
        self,
        layer_id: int,
        loc: torch.Tensor,
        kv: torch.Tensor,
        score: torch.Tensor,
        idx_kv: torch.Tensor,
        idx_score: torch.Tensor,
    ) -> None:
        i = self._csa_index(layer_id)
        self.csa_kv[i][loc] = kv
        self.csa_score[i][loc] = score
        self.csa_idx_kv[i][loc] = idx_kv
        self.csa_idx_score[i][loc] = idx_score

    def get_csa_token(self, layer_id: int, loc: torch.Tensor):
        i = self._csa_index(layer_id)
        return (
            self.csa_kv[i][loc],
            self.csa_score[i][loc],
            self.csa_idx_kv[i][loc],
            self.csa_idx_score[i][loc],
        )

    def set_csa_comp(
        self,
        layer_id: int,
        loc: torch.Tensor,
        comp: torch.Tensor,
        idx_comp: torch.Tensor,
    ) -> None:
        i = self._csa_index(layer_id)
        self.csa_comp_kv[i][loc] = comp
        self.csa_idx_comp_kv[i][loc] = idx_comp

    def get_csa_comp(self, layer_id: int, loc: torch.Tensor):
        i = self._csa_index(layer_id)
        return self.csa_comp_kv[i][loc], self.csa_idx_comp_kv[i][loc]

    def get_kv_size_bytes(self):
        base = super().get_kv_size_bytes()
        if not isinstance(base, tuple):
            element_size = torch._utils._element_size(self.dtype)
            csa = self.glm_csa_bytes_per_token(
                head_dim=self.csa_head_dim,
                index_head_dim=self.csa_index_head_dim,
                num_layers=len(self.full_attention_layer_id_mapping),
                element_size=element_size,
            )
            return base + csa * self.size
        # MHA-style (k, v) tuple: charge the CSA bytes on the k side.
        k_size, v_size = base
        element_size = torch._utils._element_size(self.dtype)
        csa = self.glm_csa_bytes_per_token(
            head_dim=self.csa_head_dim,
            index_head_dim=self.csa_index_head_dim,
            num_layers=len(self.full_attention_layer_id_mapping),
            element_size=element_size,
        )
        return k_size + csa * self.size, v_size
