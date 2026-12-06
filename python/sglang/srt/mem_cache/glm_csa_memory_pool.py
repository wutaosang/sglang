"""KV pool carrying the GLM-CSA compressed-attention caches.

GLM-CSA is a hybrid KDA + compressed-attention model.  The KDA layers keep
their recurrent state in the :class:`MambaPool` (the Kimi-K3 path), while the
CSA layers need a token-addressed cache for the learned ratio-2 compressor:

* ``state`` -- the per-token ``wkv`` / ``wgate`` projections in the layout the
  fused ``compressor_v2`` operator consumes: fp32 ``[P, C, 2*coff*D]`` where
  ``C`` is the pool page size.  Slot ``s`` lives at flat row ``s + C`` and is
  addressed by block ``s // C + 1`` (block 0 is the operator's "unallocated"
  sentinel).  Keeping the projections slot-addressed is what makes prefix
  caching work: a matched prefix reuses the same slots and therefore the same
  compressor state.
* ``comp`` -- the per-block compressed KV.  It is addressed by the block index
  ``slot // ratio`` derived from the block's last-token slot, so it still
  follows the radix slots while needing only ``size / ratio`` rows instead of
  one row per token.

Every buffer is addressed by the same physical slot ids the radix cache hands
out.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MambaPool

# The NPU ``lightning_indexer`` requires ``block_size`` (the key's second axis,
# i.e. rows per key page) to be a multiple of 16 and within (0, 1024], and it
# selects whole pages.  ``block_size`` is therefore derived from the pool's
# token page size as ``page_size // ratio`` -- the number of compressed blocks
# one token page holds -- the same relationship DeepSeek-V4.1's index-K pool
# relies on (it pages at ``page_size // compress_ratio``).
INDEXER_MIN_BLOCK = 16
INDEXER_MAX_BLOCK = 1024


def indexer_block_size(page_size: int, ratio: int) -> int:
    """Rows per indexer key page, from the token page size and compress ratio.

    The compressed buffers are block-indexed (``block_end_slot // ratio``), so
    one token page contributes ``page_size // ratio`` consecutive blocks, which
    is the natural page width for the operator.  Small page sizes fall below
    the operator's floor: ``page_size=1`` yields 0, hence the explicit error
    rather than a silent guess.
    """
    blocks_per_page = page_size // ratio
    if blocks_per_page < INDEXER_MIN_BLOCK:
        raise ValueError(
            f"GLM-CSA's NPU indexer needs at least {INDEXER_MIN_BLOCK} compressed "
            f"blocks per key page; page_size={page_size} with ratio={ratio} gives "
            f"{blocks_per_page}. Raise --page-size to at least "
            f"{INDEXER_MIN_BLOCK * ratio}, or set "
            "SGLANG_GLM_CSA_INDEXER_IMPL=eager (or "
            "SGLANG_GLM_CSA_DISABLE_NPU_INDEXER=1) to use the eager top-k."
        )
    if blocks_per_page > INDEXER_MAX_BLOCK:
        raise ValueError(
            f"GLM-CSA's NPU indexer supports at most {INDEXER_MAX_BLOCK} rows per "
            f"key page; page_size={page_size} with ratio={ratio} gives "
            f"{blocks_per_page}. Lower --page-size."
        )
    return blocks_per_page


class GlmCsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid KDA + CSA pool: mamba state plus token-addressed CSA caches."""

    @staticmethod
    def glm_csa_bytes_per_token(
        *,
        head_dim: int,
        index_head_dim: int,
        num_layers: int,
        element_size: int,
        ratio: int = 2,
    ) -> int:
        """Per-token CSA cost in bytes.

        The raw ``wkv`` / ``wgate`` projections are fp32 (the fused compressor
        requires an fp32 state cache); the compressed rows stay in the pool
        dtype and are block-indexed.
        """
        raw_bytes = (4 * head_dim + 4 * index_head_dim) * 4  # fp32 kv+score
        comp_bytes = (
            (head_dim + ratio - 1) // ratio
            + (index_head_dim + ratio - 1) // ratio
        ) * element_size
        return (raw_bytes + comp_bytes) * num_layers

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
        self._indexer_block_size: Optional[int] = None
        # Only the NPU operator path needs a page-servable key layout, so the
        # page size is checked lazily (see ``indexer_block_size``) rather than
        # here: the eager fallback works at any page size.
        self.csa_page_size = int(page_size)
        # GLM-CSA uses the ratio-2 overlap transform, i.e. coff=2.  The state
        # row is ``[kv (coff*D) | score (coff*D)]``.
        self.csa_coff = 2
        # The compressor state cache must be page-aligned with the radix slots:
        # a logical block maps to exactly one physical page.  ``page_size`` is
        # the pool's allocation granularity.
        self.csa_block_size = max(int(page_size), 1)
        self.csa_num_state_blocks = (
            size + self.csa_block_size - 1
        ) // self.csa_block_size + 1
        # Placeholders so ``super().__init__`` (which calls the overridden
        # ``get_kv_size_bytes``) can see the buffers before they exist.
        self.csa_state = []
        self.csa_idx_state = []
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
            # ``state_rows`` >= size + C so that slot ``s`` maps to flat row
            # ``s + C`` (the first C rows are the sentinel block 0).
            state_rows = self.csa_num_state_blocks * self.csa_block_size
            self.csa_state = [
                torch.empty(
                    (state_rows, 2 * self.csa_coff * self.csa_head_dim),
                    dtype=torch.float32,
                    device=device,
                )
                for _ in range(num_layers)
            ]
            self.csa_idx_state = [
                torch.empty(
                    (state_rows, 2 * self.csa_coff * self.csa_index_head_dim),
                    dtype=torch.float32,
                    device=device,
                )
                for _ in range(num_layers)
            ]
            # Compressed rows are addressed by the block index
            # ``block_end_slot // ratio``; one row per ``ratio`` tokens.  One
            # extra row is the dummy target for masked scatter writes, and the
            # count is padded up to a whole number of indexer key pages so
            # ``indexer_key_view`` can reshape the buffer without a copy.
            comp_rows = size // self.csa_ratio + 2
            try:
                block = indexer_block_size(self.csa_page_size, self.csa_ratio)
            except ValueError:
                # Page size cannot serve the operator (eager path only); no
                # padding to do.
                block = 1
            comp_rows = -(-comp_rows // block) * block
            self.csa_comp_kv = [
                alloc(comp_rows, self.csa_head_dim) for _ in range(num_layers)
            ]
            self.csa_idx_comp_kv = [
                alloc(comp_rows, self.csa_index_head_dim) for _ in range(num_layers)
            ]
        self.mem_usage = self.get_kv_size_bytes() / (1024**3)

    def csa_index(self, layer_id: int) -> int:
        return self.full_attention_layer_id_mapping[layer_id]

    # Backwards-compatible alias used by the indexer key helpers.
    _csa_index = csa_index

    def indexer_block_size(self) -> int:
        """Rows per indexer key page, ``page_size // ratio`` (cached).

        Raises when the pool's token page size cannot serve the operator; the
        message names the flag to change.  Deferred out of ``__init__`` so a
        small page size still starts on the eager path.
        """
        if self._indexer_block_size is None:
            self._indexer_block_size = indexer_block_size(
                self.csa_page_size, self.csa_ratio
            )
        return self._indexer_block_size

    def indexer_key_view(self, layer_id: int) -> torch.Tensor:
        """This layer's compressed indexer keys in the operator's ``PA_BSND``
        layout, ``[num_pages, block_size, 1, index_head_dim]``.

        ``csa_idx_comp_kv`` is already block-indexed (one row per compressed
        block at ``block_end_slot // ratio``), so it is contiguous by block and
        serving it to the operator needs only a reshape -- no second copy, and
        the compressor's writes stay visible.

        ``block_size`` is ``page_size // ratio``: one token page's worth of
        compressed blocks is one key page.  The operator selects whole pages
        and requires ``block_size`` to be a multiple of 16, so a block must know
        its page and its row within it; that pair is exactly
        ``[block // block_size, block % block_size]``, which
        :meth:`indexer_block_table` derives from the same block ids the
        compressor writes to.
        """
        i = self._csa_index(layer_id)
        rows = self.csa_idx_comp_kv[i].shape[0]
        block = self.indexer_block_size()
        if rows % block != 0:
            raise ValueError(
                f"GLM-CSA indexer key needs {rows} rows to be a multiple of {block}"
            )
        return self.csa_idx_comp_kv[i].view(
            rows // block, block, 1, self.csa_index_head_dim
        )

    def indexer_block_table(self, block_slots: torch.Tensor) -> torch.Tensor:
        """A request's compressed blocks as the operator's ``block_table``.

        ``block_slots``: ``[B]`` physical slot of each block's **last token**,
        from the radix path.  Returns ``[1, B]`` int32 of compressed block ids;
        the operator derives the page and the row inside it from this number.
        """
        block = block_slots // self.csa_ratio
        return block.to(torch.int32).view(1, block_slots.shape[0])

    # ------------------------------------------------------------------
    # compressor state (fp32, slot-addressed)
    # ------------------------------------------------------------------
    def get_csa_state_view(self, layer_id: int) -> torch.Tensor:
        """``[P, C, 2*coff*D]`` fp32 view consumed by ``compressor_v2``."""
        i = self.csa_index(layer_id)
        return self.csa_state[i].view(
            self.csa_num_state_blocks, self.csa_block_size, -1
        )

    def get_csa_idx_state_view(self, layer_id: int) -> torch.Tensor:
        i = self.csa_index(layer_id)
        return self.csa_idx_state[i].view(
            self.csa_num_state_blocks, self.csa_block_size, -1
        )

    def get_csa_raw(self, layer_id: int, loc: torch.Tensor) -> torch.Tensor:
        """Full ``[n, 2*coff*D]`` fp32 projection for the given slots."""
        i = self.csa_index(layer_id)
        return self.csa_state[i][loc.long() + self.csa_block_size]

    def get_csa_raw_slots(
        self,
        layer_id: int,
        slots: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Gather full projections for ``[..., ]`` slot ids, masking invalid."""
        i = self.csa_index(layer_id)
        idx = slots.long().clamp(min=0) + self.csa_block_size
        raw = self.csa_state[i][idx]
        return torch.where(valid.unsqueeze(-1), raw, torch.zeros_like(raw))

    # ------------------------------------------------------------------
    # compressed blocks
    # ------------------------------------------------------------------
    def set_csa_comp(
        self,
        layer_id: int,
        loc: torch.Tensor,
        comp: torch.Tensor,
        idx_comp: torch.Tensor,
    ) -> None:
        i = self.csa_index(layer_id)
        block = loc // self.csa_ratio
        self.csa_comp_kv[i][block] = comp
        self.csa_idx_comp_kv[i][block] = idx_comp

    def get_csa_comp(self, layer_id: int, loc: torch.Tensor):
        i = self.csa_index(layer_id)
        block = loc // self.csa_ratio
        return self.csa_comp_kv[i][block], self.csa_idx_comp_kv[i][block]

    def comp_cache_view(self, layer_id: int) -> torch.Tensor:
        """This layer's compressed KV in the SFA operator's paged layout.

        ``[num_blocks, 1, 1, head_dim]`` over the block-addressed
        ``csa_comp_kv``.  Each compressed block is one row, so the operator's
        ``page_size`` is 1 and a block-table entry is the compressed block id
        (``block_end_slot // ratio``) directly.

        This is a pure view of the kv-pool's buffer, so it follows the pool's
        block addressing and is independent of the token ``page_size``: a
        server run with ``--page-size 128`` still has one row per compressed
        block, and the block table still holds global compressed rows.
        """
        i = self._csa_index(layer_id)
        return self.csa_comp_kv[i].view(-1, 1, 1, self.csa_head_dim)

    def get_kv_size_bytes(self):
        base = super().get_kv_size_bytes()
        if not isinstance(base, tuple):
            element_size = torch._utils._element_size(self.dtype)
            csa = self.glm_csa_bytes_per_token(
                head_dim=self.csa_head_dim,
                index_head_dim=self.csa_index_head_dim,
                num_layers=len(self.full_attention_layer_id_mapping),
                element_size=element_size,
                ratio=self.csa_ratio,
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
            ratio=self.csa_ratio,
        )
        return k_size + csa * self.size, v_size
