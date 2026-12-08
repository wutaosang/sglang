"""KV pool carrying the GLM-CSA compressed-attention caches.

GLM-CSA is a hybrid KDA + compressed-attention model.  The KDA layers keep
their recurrent state in the :class:`MambaPool` (the Kimi-K3 path), while the
CSA layers need a token-addressed cache for the learned ratio-2 compressor:

* ``state`` -- the per-token ``wkv`` / ``wgate`` projections in the layout the
  fused ``compressor_v2`` operator consumes: fp32 ``[num_banks, ring_size,
  2*coff*D]``.  Unlike the previous slot-addressed design (one row per token,
  ``O(size)`` rows), the state now lives in a **per-request ring buffer**
  (``cache_mode=2``) of ``ring_size`` rows per request.  Only the recent
  ``2*ratio-1+draft_n`` tokens are ever read back by the raw window, so the
  ring only needs to be that wide; older per-token projections are transient
  compressor scratch and are never accessed again.
* ``comp`` -- the per-block compressed KV.  It is addressed by the block index
  ``slot // ratio`` derived from the block's last-token slot, so it still
  follows the radix slots while needing only ``size / ratio`` rows instead of
  one row per token.

The compressed buffers (``comp``) are addressed by the same physical slot ids
the radix cache hands out; the raw state buffers (``state``) are addressed by
``req_pool_idx * ring_size + position % ring_size``.
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MambaPool,
    NoOpMHATokenToKVPool,
    NoOpMLATokenToKVPool,
)
from sglang.srt.runtime_context import get_parallel, get_spec

logger = logging.getLogger(__name__)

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
            "SGLANG_GLM_CSA_INDEXER_IMPL=eager to use the eager top-k."
        )
    if blocks_per_page > INDEXER_MAX_BLOCK:
        raise ValueError(
            f"GLM-CSA's NPU indexer supports at most {INDEXER_MAX_BLOCK} rows per "
            f"key page; page_size={page_size} with ratio={ratio} gives "
            f"{blocks_per_page}. Lower --page-size."
        )
    return blocks_per_page


def _glm_csa_ring_size(ratio: int, coff: int, num_draft_tokens: int) -> int:
    """Rows per request ring for the compressor state.

    The ring must hold:
    * the compressor's own history window: ``coff * ratio`` tokens; and
    * the raw attention window: ``2 * ratio - 1 + num_draft_tokens`` tokens
      (the union of all draft queries' individual ``2*ratio-1`` windows).

    Without speculative decoding the raw window is ``2*ratio-1`` and the
    compressor dominates (``coff*ratio = 4`` for the default ratio=2, coff=2).
    """
    compressor_need = coff * ratio
    raw_need = 2 * ratio - 1 + max(num_draft_tokens, 0)
    ring = max(compressor_need, raw_need)
    # Round up to a multiple of ratio so the ring stays block-aligned.
    return -(-ring // ratio) * ratio


def _glm_csa_graph_batch_ceiling() -> int:
    """Largest *request* batch a captured graph can replay with.

    ``compressor_v2`` requires ``state_cache.dim0 >= batchSize`` where dim0 is
    the per-request bank count, and ``batchSize`` is the request batch of the
    call.  A captured graph replays with a fixed, padded batch rather than the
    live request count: ``get_batch_sizes_to_capture`` rounds the request pool
    up to a multiple of the attention-TP width, so with attn_tp=8 and a pool of
    4 requests the graph runs batch 8.

    Only the decode/verify capture is relevant.  The prefill capture is
    token-bucketed (thousands of tokens), and ``--disable-prefill-cuda-graph``
    or a token bound there says nothing about the request batch this operator
    sees.  Falls back to 0 (no constraint) when the config is unavailable.
    """
    ceiling = 0
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule

        cuda_graph_config = getattr(get_exec().graph, "cuda_graph_config", None)
        cfg = getattr(cuda_graph_config, "decode", None)
        max_bs = getattr(cfg, "max_bs", None) if cfg is not None else None
        if max_bs:
            ceiling = int(max_bs)
        # The scheduler may admit more concurrent requests than the largest
        # captured batch; those fall back to eager, but a bank must still
        # exist for every live request.
        max_running = getattr(get_schedule(), "max_running_requests", None)
        if max_running:
            ceiling = max(ceiling, int(max_running))
    except Exception:  # noqa: BLE001 - sizing must never break pool init
        return 0
    return ceiling


class GlmCsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid KDA + CSA pool: mamba state plus ring-buffered CSA caches."""

    @staticmethod
    def glm_csa_bytes_per_token(
        *,
        head_dim: int,
        index_head_dim: int,
        num_layers: int,
        element_size: int,
        ratio: int = 2,
    ) -> int:
        """Per-token compressed-block cost in bytes.

        Only the block-indexed compressed KV is charged per token; the
        per-request ring buffer for the raw state is a fixed overhead
        (see :meth:`_csa_ring_bytes`) and is added in
        :meth:`get_kv_size_bytes`.
        """
        comp_bytes = (
            (head_dim + ratio - 1) // ratio
            + (index_head_dim + ratio - 1) // ratio
        ) * element_size
        return comp_bytes * num_layers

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
        num_request_slots: int = 0,
        **kwargs,
    ):
        if glm_csa_index_head_dim <= 0:
            raise ValueError("GLM-CSA needs a positive index_head_dim")
        if glm_csa_ratio <= 0:
            raise ValueError("GLM-CSA needs a positive compress ratio")
        self.csa_head_dim = int(head_dim)
        self.csa_index_head_dim = int(glm_csa_index_head_dim)
        self.csa_ratio = int(glm_csa_ratio)
        # Decode context parallelism: compressed blocks are page-interleaved
        # across the DCP ranks exactly like the full KV pages (owner =
        # page % dcp_size).  ``dcp_size == 1`` keeps the global ids.
        parallel = get_parallel()
        self.csa_dcp_size = int(parallel.dcp_size) if parallel.dcp_enabled else 1
        self.csa_dcp_rank = int(parallel.dcp_rank) if parallel.dcp_enabled else 0
        self.csa_blocks_per_page = max(
            int(page_size) // self.csa_ratio, 1
        )
        self._indexer_block_size: Optional[int] = None
        # Only the NPU operator path needs a page-servable key layout, so the
        # page size is checked lazily (see ``indexer_block_size``) rather than
        # here: the eager fallback works at any page size.
        self.csa_page_size = int(page_size)
        # GLM-CSA uses the ratio-2 overlap transform, i.e. coff=2.  The state
        # row is ``[kv (coff*D) | score (coff*D)]``.
        self.csa_coff = 2
        # The compressed-block cache is page-aligned with the radix slots:
        # a logical block maps to exactly one physical page.  ``page_size`` is
        # the pool's allocation granularity.
        self.csa_block_size = max(int(page_size), 1)
        # Ring-buffer sizing for the per-request compressor state.  The ring
        # only needs to hold the recent window the raw attention reads plus
        # the compressor's own history, NOT one row per token.
        spec = get_spec()
        num_draft_tokens = (
            0
            if spec.speculative_algorithm is None
            else (spec.speculative_num_draft_tokens or 0)
        )
        self.csa_ring_size = _glm_csa_ring_size(
            self.csa_ratio, self.csa_coff, num_draft_tokens
        )
        if num_request_slots <= 0:
            num_request_slots = 1
        # ``compressor_v2`` in RING_BUFFER mode requires
        # ``state_cache.dim0 >= batchSize``, where dim0 is one bank per
        # request.  ``num_request_slots`` comes from the request pool, which is
        # sized for the *real* request count; a captured graph, however,
        # replays with a batch padded up to the graph's own max batch.  With
        # attention TP > 1 that padded batch is a multiple of attn_tp and can
        # exceed the request-pool rows, which the operator rejects at tiling
        # time ("dim 0 should not be less than batchSize").  Size the banks for
        # the larger of the two so a replay never asks for a bank that does not
        # exist.
        # Set SGLANG_GLM_CSA_RING_BANKS=pool to reproduce the original
        # behaviour (banks follow the request pool only); used by the
        # regression test that pins the compressor_v2 dim0 >= batchSize rule.
        if os.environ.get("SGLANG_GLM_CSA_RING_BANKS", "").strip().lower() == "pool":
            self.csa_num_request_slots = int(num_request_slots)
        else:
            self.csa_num_request_slots = max(
                int(num_request_slots), _glm_csa_graph_batch_ceiling()
            )
        if self.csa_num_request_slots > int(num_request_slots):
            # Visible once at startup: explains why the ring is larger than the
            # request pool.  compressor_v2 needs one bank per padded graph row.
            logger.info(
                "GLM-CSA ring banks raised from %d (request pool) to %d "
                "(graph batch ceiling) so compressor_v2 sees "
                "state_cache.dim0 >= batchSize",
                int(num_request_slots),
                self.csa_num_request_slots,
            )
        # Placeholders so ``super().__init__`` (which calls the overridden
        # ``get_kv_size_bytes``) can see the buffers before they exist.
        self.csa_state = []
        self.csa_idx_state = []
        self.csa_comp_kv = []
        self.csa_idx_comp_kv = []
        # The CSA full-attention layers have no K/V projections in the
        # checkpoint (only compressor/indexer/wq/wo); they never read or write
        # a per-token full KV cache.  ``HybridLinearKVPool`` would otherwise
        # allocate a real pool for every full-attention layer, which is pure
        # dead memory.  Use the no-op placeholder pool instead: it keeps the
        # base-class interfaces working while reporting zero KV bytes.
        # The pool class must match the branch ``HybridLinearKVPool`` takes:
        # with the MLA backend it indexes the full pool by ``kv_lora_rank`` /
        # ``qk_rope_head_dim``, so a NoOp MHA pool would reject the constructor.
        kwargs["full_kv_pool_class"] = (
            NoOpMLATokenToKVPool
            if kwargs.get("use_mla", False)
            else NoOpMHATokenToKVPool
        )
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
            # Per-request ring: ``[num_request_slots * ring_size, 2*coff*D]``.
            # Each request owns ``ring_size`` contiguous rows; position ``p``
            # maps to row ``req_pool_idx * ring_size + p % ring_size``.
            state_rows = self.csa_num_request_slots * self.csa_ring_size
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
            # ``size`` is this rank's token rows; the logical block ids span
            # all DCP ranks, so allocate one page-interleaved share here.  Pad
            # the global count to a whole number of page groups first so every
            # rank owns the same number of pages.
            global_comp_rows = size * self.csa_dcp_size // self.csa_ratio + 2
            try:
                block = indexer_block_size(self.csa_page_size, self.csa_ratio)
            except ValueError:
                # Page size cannot serve the operator (eager path only); no
                # padding to do.
                block = 1
            group_span = block * self.csa_dcp_size
            global_comp_rows = -(-global_comp_rows // group_span) * group_span
            comp_rows = global_comp_rows // self.csa_dcp_size
            self.csa_comp_kv = [
                alloc(comp_rows, self.csa_head_dim) for _ in range(num_layers)
            ]
            # The indexer key cache stays full/replicated under DCP (each rank
            # holds a copy) so the indexer can rank the whole compressed
            # history without a cross-rank merge; only the SFA comp cache is
            # sharded.
            indexer_rows = global_comp_rows
            self.csa_idx_comp_kv = [
                alloc(indexer_rows, self.csa_index_head_dim)
                for _ in range(num_layers)
            ]
        self.mem_usage = self.get_kv_size_bytes() / (1024**3)

    def csa_index(self, layer_id: int) -> int:
        return self.full_attention_layer_id_mapping[layer_id]

    # Backwards-compatible alias used by the indexer key helpers.
    _csa_index = csa_index

    def csa_block_is_local(self, block: torch.Tensor) -> torch.Tensor:
        """Whether each global compressed block id belongs to this DCP rank.

        Blocks are page-interleaved like the full KV pages: block ``b`` lives
        in token page ``b // blocks_per_page``, which rotates across the DCP
        ranks.  ``-1`` padding is never local.
        """
        if self.csa_dcp_size == 1:
            return block >= 0
        return (block >= 0) & (
            (block // self.csa_blocks_per_page) % self.csa_dcp_size
            == self.csa_dcp_rank
        )

    def csa_block_to_local(self, block: torch.Tensor) -> torch.Tensor:
        """Map a global compressed block id to this rank's local block id.

        Inverse of the page-interleaved ownership above; ``dcp_size == 1`` is
        the identity.
        """
        if self.csa_dcp_size == 1:
            return block
        bpp = self.csa_blocks_per_page
        span = bpp * self.csa_dcp_size
        return (block // span) * bpp + block % bpp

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
        and requires ``block_size`` to be a multiple of 16.  Its block table
        holds page indices, so :meth:`indexer_block_table` maps the compressor's
        block ids to the page that contains each block.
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

    def indexer_page_table(
        self,
        block_slots: torch.Tensor,
        key_lens: Optional[torch.Tensor] = None,
        *,
        check_align: bool = False,
    ) -> torch.Tensor:
        """Map compressed blocks to the operator's key page indices.

        ``block_slots`` is ``[N]`` (one request) or ``[B, N]`` (batched decode)
        of each block's **last token** physical slot.  The block axis is
        replaced by the page axis: one entry per ``indexer_block_size()``
        compressed blocks.

        ``check_align`` enables the page-alignment guard.  It performs a host
        read, so the graph-captured paths leave it off; the eager call site
        turns it on.  ``key_lens`` (optional) marks active rows so padded graph
        rows are not checked.

        ``lightning_indexer``'s ``PA_BSND`` block table indexes whole key
        pages, exactly like the native ``_paged_sequence`` reference: it reads
        ``key_view[block_table[b, i]]`` as ``block_size`` consecutive rows and
        concatenates the pages before truncating to
        ``actual_seq_lengths_key``.  It does **not** split an entry into
        ``(page, row)``.  A compressed block id is therefore not a valid table
        entry: with ``block_size = page_size // ratio`` it is ``block_size``
        times larger than the page that contains it, so the operator reads far
        past ``key_view`` (the observed MTE invalid-GM-address fault).

        A physical token page produces exactly ``block_size`` consecutive
        compressed blocks, so taking every ``block_size``-th block yields the
        page of each logical page group while preserving order; the operator's
        ``ceil(key_lens / block_size)`` page reads then cover exactly the
        request's compressed history.  This requires the first block of every
        request to start a page: a request whose prefix-cache hit begins inside
        a page would otherwise read rows that precede its history.  The eager
        path enables the check below; the graph path relies on the allocator
        guarantee because a host read is not capture-safe.
        """
        block = block_slots // self.csa_ratio
        block_size = self.indexer_block_size()
        if check_align and block.numel():
            first = block[..., 0] if block.dim() > 1 else block[0]
            if key_lens is not None:
                first = first[key_lens > 0]
            if first.numel() and bool((first % block_size != 0).any()):
                raise ValueError(
                    "GLM-CSA indexer needs every request's first compressed "
                    f"block to be page-aligned (block_size={block_size}); got "
                    "a request whose first block starts inside a key page. "
                    "This happens when a prefix-cache hit starts mid-page; "
                    "use SGLANG_GLM_CSA_INDEXER_IMPL=eager or gather the "
                    "request's compressed rows into a page-aligned buffer."
                )
        pages = block[..., ::block_size] // block_size
        # The indexer key cache is full, so the table indexes the global pages
        # directly.
        return pages.to(torch.int32)

    def csa_block_table(self, block_slots: torch.Tensor) -> torch.Tensor:
        """Physical compressed block ids for the SFA ``blk_table``.

        Non-DCP: the global block id ``slot // ratio``.  DCP: the compacted
        local physical block ids of this rank's owned blocks.  The SFA's
        ``comp_idx`` indexes this table, so it must map a request-relative
        block index to the pool row the operator reads.
        """
        block = (block_slots // self.csa_ratio).to(torch.int64)
        if self.csa_dcp_size == 1:
            return block.to(torch.int32)
        bpp = self.csa_blocks_per_page
        d = self.csa_dcp_size
        if block.dim() == 1:
            p0 = block[0] // bpp
            off = (self.csa_dcp_rank - p0) % d
            first_local = (p0 + off) // d * bpp
            num_pages = max(block.numel() // bpp, 1)
            local_width = ((num_pages + d - 1) // d) * bpp
            idx = torch.arange(local_width, device=block.device)
            return (first_local + idx).to(torch.int32)
        p0 = block[:, 0] // bpp
        off = (self.csa_dcp_rank - p0) % d
        first_local = (p0 + off) // d * bpp
        num_pages = max(block.shape[1] // bpp, 1)
        local_width = ((num_pages + d - 1) // d) * bpp
        idx = torch.arange(local_width, device=block.device)
        return (first_local[:, None] + idx[None, :]).to(torch.int32)

    def indexer_block_table(
        self, block_slots: torch.Tensor, *, check_align: bool = False
    ) -> torch.Tensor:
        """A single request's compressed blocks as ``[1, P]`` page indices.

        ``check_align`` is off by default because this method is also called
        from graph-captured verify paths; the eager path turns it on.
        """
        page = self.indexer_page_table(block_slots, check_align=check_align)
        return page.view(1, page.shape[0])

    # ------------------------------------------------------------------
    # compressor state (fp32, per-request ring buffer — cache_mode=2)
    # ------------------------------------------------------------------
    def get_csa_state_view(self, layer_id: int) -> torch.Tensor:
        """``[num_banks, ring_size, 2*coff*D]`` fp32 view consumed by
        ``compressor_v2`` in RING_BUFFER (cache_mode=2) mode.

        Each bank is one request's ring; the cycle ``state_block_table`` the
        operator receives is just ``req_pool_indices`` (one bank id per
        request), and the in-bank offset comes from ``start_pos % ring_size``.
        """
        i = self.csa_index(layer_id)
        return self.csa_state[i].view(
            self.csa_num_request_slots, self.csa_ring_size, -1
        )

    def get_csa_idx_state_view(self, layer_id: int) -> torch.Tensor:
        i = self.csa_index(layer_id)
        return self.csa_idx_state[i].view(
            self.csa_num_request_slots, self.csa_ring_size, -1
        )

    def csa_state_loc(
        self, req_pool_idx: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Map ``(req_pool_idx, position)`` to a flat ring row.

        ``state_loc = req_pool_idx * ring_size + position % ring_size``.
        Negative positions (sentinels) are mapped to row 0 of bank 0, which is
        overwritten on every forward and therefore safe as a scratch row.
        """
        safe_pos = positions.clamp(min=0)
        return (
            req_pool_idx.long() * self.csa_ring_size + safe_pos.long() % self.csa_ring_size
        )

    def get_csa_raw_by_pos(
        self,
        layer_id: int,
        req_pool_idx: torch.Tensor,
        positions: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Gather full ``[..., 2*coff*D]`` fp32 projections from the ring.

        ``req_pool_idx`` and ``positions`` broadcast to the gather shape.
        ``valid`` masks out positions outside the sequence (sentinels).
        """
        i = self.csa_index(layer_id)
        state_loc = self.csa_state_loc(req_pool_idx, positions)
        raw = self.csa_state[i][state_loc]
        return torch.where(valid.unsqueeze(-1), raw, torch.zeros_like(raw))

    def get_csa_idx_raw_by_pos(
        self,
        layer_id: int,
        req_pool_idx: torch.Tensor,
        positions: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Same as :meth:`get_csa_raw_by_pos` for the indexer state."""
        i = self.csa_index(layer_id)
        state_loc = self.csa_state_loc(req_pool_idx, positions)
        raw = self.csa_idx_state[i][state_loc]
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
        # The SFA comp cache is sharded: only the owning rank stores a block,
        # at its page-interleaved local row.
        owned = self.csa_block_is_local(block)
        local = self.csa_block_to_local(block)[owned]
        if local.numel():
            self.csa_comp_kv[i][local] = comp[owned]
        # The indexer key cache is full: write every block at its global id.
        self.csa_idx_comp_kv[i][block] = idx_comp

    def get_csa_comp(self, layer_id: int, loc: torch.Tensor):
        """Local SFA comp rows + the indexer key rows for ``loc``.

        The comp rows are this rank's shard; callers that need the full comp
        history for prefill must use :meth:`gather_csa_comp`.  The indexer key
        cache is full, so its rows are read at the global block id.
        """
        i = self.csa_index(layer_id)
        block = loc // self.csa_ratio
        local = self.csa_block_to_local(block)
        comp = self.csa_comp_kv[i][local]
        idx = self.csa_idx_comp_kv[i][block]
        return comp, idx

    def gather_csa_comp(
        self, layer_id: int, loc: torch.Tensor, group
    ) -> torch.Tensor:
        """Gather the full SFA comp rows for ``loc`` across the DCP group.

        Prefill runs replicated compute over the whole compressed history while
        each rank stores only its page-interleaved shard.  Each rank places its
        owned rows at their global position and the group all-reduces the sum;
        every block has exactly one owner, so the result is the full ``comp``.
        """
        i = self.csa_index(layer_id)
        block = (loc // self.csa_ratio).to(torch.long)
        if self.csa_dcp_size == 1:
            return self.csa_comp_kv[i][block]
        owned = self.csa_block_is_local(block)
        local = self.csa_block_to_local(block)
        send = torch.zeros(
            (block.numel(), self.csa_head_dim),
            dtype=self.csa_comp_kv[i].dtype,
            device=block.device,
        )
        if bool(owned.any()):
            send[owned] = self.csa_comp_kv[i][local[owned]]
        return group.all_reduce(send)

    def comp_cache_view(self, layer_id: int) -> torch.Tensor:
        """This layer's compressed KV in the SFA operator's paged layout.

        ``[num_blocks, 1, 1, head_dim]`` over the block-addressed
        ``csa_comp_kv``.  Each compressed block is one row, so the operator's
        ``page_size`` is 1 and a block-table entry is the compressed block id
        (``block_end_slot // ratio``) directly.

        This is a pure view of the kv-pool's buffer, so it follows the pool's
        block addressing and is independent of the token ``page_size``: a
        server run with ``--page-size 128`` still has one row per compressed
        block.

        Under DCP this view is this rank's page-interleaved shard, and the
        block table passed alongside it (``csa_block_table``) holds the
        compacted local physical block ids.  Prefill needs the full history and
        uses :meth:`gather_csa_comp` instead of this view.
        """
        i = self._csa_index(layer_id)
        return self.csa_comp_kv[i].view(-1, 1, 1, self.csa_head_dim)

    def _csa_ring_bytes(self) -> int:
        """Total bytes of the two per-request ring buffers (all layers)."""
        num_layers = len(self.full_attention_layer_id_mapping)
        per_row_main = 2 * self.csa_coff * self.csa_head_dim * 4  # fp32
        per_row_idx = 2 * self.csa_coff * self.csa_index_head_dim * 4
        rows = self.csa_num_request_slots * self.csa_ring_size
        return rows * (per_row_main + per_row_idx) * num_layers

    def get_kv_size_bytes(self):
        base = super().get_kv_size_bytes()
        element_size = torch._utils._element_size(self.dtype)
        num_layers = len(self.full_attention_layer_id_mapping)
        # Compressed blocks: block-indexed, charged per token.
        comp_per_token = (
            (self.csa_head_dim + self.csa_ratio - 1) // self.csa_ratio
            + (self.csa_index_head_dim + self.csa_ratio - 1) // self.csa_ratio
        ) * element_size * num_layers
        comp_total = comp_per_token * self.size
        ring_total = self._csa_ring_bytes()
        if not isinstance(base, tuple):
            return base + comp_total + ring_total
        # MHA-style (k, v) tuple: charge everything on the k side.
        k_size, v_size = base
        return k_size + comp_total + ring_total, v_size
