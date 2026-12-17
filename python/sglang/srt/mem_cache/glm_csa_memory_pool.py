"""KV pool carrying the GLM-CSA compressed-attention caches.

GLM-CSA is a hybrid KDA + compressed-attention model.  The KDA layers keep
their recurrent state in the :class:`MambaPool` (the Kimi-K3 path), while the
CSA layers need a set of token/block-addressed caches.  Five cache classes:

* ``comp`` -- the per-block compressed KV (main, ``D``; MXFP8 packs it to
  ``uint8 [D + D/mx_block]``), addressed by the block index ``slot // ratio``
  derived from the block's last-token slot.  One row per ``ratio`` tokens.
* ``state`` -- the per-token ``wkv`` / ``wgate`` projections in the layout the
  fused ``compressor_v2`` operator consumes: fp32 ``[num_slots, ring_size,
  2*coff*D]``.  The compressor keeps the ring history here (``cache_mode=2``).
* ``idx_comp`` / ``idx_state`` -- the same two for the indexer (``dim=128``,
  never packed; the indexer key keeps the compute dtype).
* ``raw_kv_ring`` -- **the canonical raw-attention window**: the normalised
  ``wkv[D:2D]`` projection per ring slot, bf16 ``[num_slots, ring_size, D]``
  (``uint8`` packed under MXFP8).  The tilelang compressor fills it -- prefill
  stores each request's newest slots, decode/verify stores the current window
  -- and the SFA operator reads it directly.  This is what lets the caller stop
  re-deriving the window from ``state``.

``ring_size = 2*coff - 1 + num_draft_tokens`` (``3`` for the default
``coff=2`` / no speculative decoding), wide enough for the compressor's
``coff*ratio`` history *and* the ``2*ratio-1`` raw window of a
``num_draft_tokens``-wide verify batch.

The compressed buffers (``comp``) are addressed by the same physical slot ids
the radix cache hands out; the ring buffers (``state`` / ``raw_kv_ring``) are
addressed by ``req_pool_idx * ring_size + position % ring_size``.
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
    DEFAULT_MX_BLOCK,
    indexer_p128_enabled,
    mx_dequant_rows,
    mx_quant_rows,
    mx_row_width,
)
from sglang.srt.layers.cp.utils import get_layer_shard_range
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MambaPool,
    NoOpMHATokenToKVPool,
    NoOpMLATokenToKVPool,
)
from sglang.srt.mem_cache.ple_state_pool import CsaRingPool
from sglang.srt.runtime_context import get_parallel, get_server_args, get_spec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

# ``indexer_page_table(check_align=True)`` performs a device ``any()`` + host
# bool read to validate page alignment.  That read drains the queue (visible as
# ``aten::is_nonzero`` bubbles in the prefill profile), so it is off by default
# and only enabled for debugging.
_CHECK_ALIGN_ENABLED = os.environ.get("SGLANG_GLM_CSA_CHECK_ALIGN", "0") == "1"

# The NPU ``lightning_indexer`` requires ``block_size`` (the key's second axis,
# i.e. rows per key page) to be a multiple of 16 and within (0, 1024], and it
# selects whole pages.  ``block_size`` is therefore derived from the pool's
# token page size as ``page_size // ratio`` -- the number of compressed blocks
# one token page holds -- the same relationship DeepSeek-V4.1's index-K pool
# relies on (it pages at ``page_size // compress_ratio``).
INDEXER_MIN_BLOCK = 16
INDEXER_MAX_BLOCK = 1024

# ``mxfp8_mqa.score_paged`` fixes a key page to 128 blocks (``fused_cache
# (pages,128,1,132)``).  The MXFP8 indexer path therefore requires
# ``indexer_block_size == 128`` (``--page-size 256`` at ratio 2).
INDEXER_MXFP8_BLOCKS_PER_PAGE = 128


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
    """Rows per request ring shared by the compressor state and ``raw_kv_ring``.

    The width is ``2*coff - 2 + num_draft_tokens`` (``2*coff-1 == 3`` for the
    fixed ``coff=2``, so it is ``1 + num_draft_tokens``):

    * the raw window of a query at ``p`` reaches back over ``2 * ratio - 1``
      tokens, and a target-verify batch carries ``num_draft_tokens`` consecutive
      positions per request, so the oldest row a query still reads sits
      ``2*ratio-1 + (num_draft_tokens-1)`` positions below the newest one;
    * the compressor needs its overlap predecessor: while closing the current
      block it also reads the previous block's ``ratio`` tokens.

    The decode kernel additionally caps a request's token span at
    ``ring_size - 2`` (``linear_compress_rmsnorm_decode.py``: ``q_limit =
    ring_rows - 2``), so ``num_draft_tokens`` verify rows need
    ``ring_size >= num_draft_tokens + 2``.  That is exactly what
    ``2*coff - 2 + num_draft_tokens`` gives, and it also lands ``q_limit`` on
    the kernel's ``full_segments`` gate (``bound == 6``) for ``D = 6``.

    ``num_draft_tokens`` must be the *max* draft width this run may use (see the
    caller: adaptive spec can raise it above the startup value).
    """
    assert coff == 2, "GLM-CSA fixes coff=2 (ratio-2 overlap transform)"
    ring = 2 * coff - 2 + max(int(num_draft_tokens), 0)
    # Also never narrower than the raw window or the compressor's overlap span
    # (``2*ratio``): a token position must never alias a still-live row, and the
    # decode kernel needs ``ring_rows >= 3`` (``q_limit >= 1``).
    ring = max(ring, 2 * ratio - 1, 2 * ratio, 3)
    return ring


def _glm_csa_max_draft_width() -> int:
    """Largest target-verify ``dn`` (draft tokens per request) this run may use.

    The ring must be sized for the *peak* draft width, not the startup value:
    adaptive speculative decoding captures each candidate step with its own
    overridden ``speculative_num_draft_tokens`` (``max(candidate_steps) + 1``),
    so a ring sized off the startup record can be too small at runtime (see
    ``resolve_num_tokens_per_req``: "buffers being sized must follow the
    override rather than the startup values").  Falls back to the runtime spec
    bag and finally to a ``max(steps, draft_tokens) + 1`` floor, so we never
    under-size even if the resolved server args are unavailable.
    """
    spec = get_spec()
    steps = int(getattr(spec, "speculative_num_steps", 0) or 0)
    draft = int(getattr(spec, "speculative_num_draft_tokens", 0) or 0)
    # With any speculative algorithm each verify batch carries at least the
    # seed row plus one per step, i.e. ``steps + 1``; the configured draft
    # width is normally equal or one larger.  ``max`` covers tree / UNO paths
    # that report ``steps + 1`` as the forward width.
    floor = max(draft, steps + 1) if (draft or steps) else 0
    try:
        from sglang.srt.arg_groups.overrides import (
            max_speculative_num_draft_tokens,
        )

        resolved = max_speculative_num_draft_tokens(get_server_args())
        if resolved is not None:
            floor = max(floor, int(resolved))
    except Exception:  # noqa: BLE001 - sizing must never break pool init
        pass
    return floor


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
        mxfp8: bool = False,
        mx_block: int = DEFAULT_MX_BLOCK,
    ) -> int:
        """Per-token compressed-block cost in bytes.

        Only the block-indexed compressed KV is charged per token; the
        per-request ring buffer for the raw state is a fixed overhead
        (see :meth:`_csa_ring_bytes`) and is added in
        :meth:`get_kv_size_bytes`.

        Under MXFP8 the main compressed row is a packed ``uint8`` row of
        ``head_dim + head_dim/mx_block`` bytes; the indexer key cache keeps the
        compute dtype (bf16, 2 bytes) rather than the fp8 ``element_size``.
        One compressed row serves ``ratio`` tokens.
        """
        if mxfp8:
            main_row_bytes = mx_row_width(head_dim, mx_block)
            idx_element_size = 2  # bf16
        else:
            main_row_bytes = head_dim * element_size
            idx_element_size = element_size
        comp_bytes = (
            (main_row_bytes + ratio - 1) // ratio
            + (index_head_dim + ratio - 1) // ratio * idx_element_size
        )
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
        glm_csa_kv_mxfp8: bool = False,
        glm_csa_mx_block: int = DEFAULT_MX_BLOCK,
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
        # DCP shards the SFA comp cache across ranks while MXFP8 packs the rows
        # into bytes; the two are not combined.  Fail loud instead of silently
        # taking one branch and producing wrong memory accounting.
        if parallel.dcp_enabled and glm_csa_kv_mxfp8:
            raise ValueError(
                "GLM-CSA decode context parallelism (DCP) does not support "
                "MXFP8 KV cache (glm_csa_kv_mxfp8).  Disable one of them."
            )
        self.csa_blocks_per_page = max(int(page_size) // self.csa_ratio, 1)
        # MXFP8 KV: the compressed cache (and the persistent raw window) store
        # packed ``uint8`` rows ``[fp8_e4m3 data | E8M0 scales]``.  The indexer
        # key cache is unaffected (it has its own format).
        self.csa_kv_mxfp8 = bool(glm_csa_kv_mxfp8)
        self.csa_mx_block = int(glm_csa_mx_block)
        self.csa_comp_row_width = (
            mx_row_width(self.csa_head_dim, self.csa_mx_block)
            if self.csa_kv_mxfp8
            else self.csa_head_dim
        )
        # Indexer K cache MXFP8 132B-row layout (on by default; see
        # ``glm_csa_mxfp8.indexer_p128_enabled``).  When on, ``csa_idx_comp_kv``
        # stores ``[rows, D + D/mx_block]`` uint8 rows (one block per row:
        # ``128B e4m3 payload | 4B E8M0 scales``) that ``mxfp8_mqa`` reads back;
        # when off it keeps bf16 for the ``lightning_indexer`` path.  The env
        # alone decides the stored format; the operator is assumed available
        # when the switch is on, so the stored bytes and the scorer that reads
        # them are always in agreement.
        self.csa_indexer_p128 = bool(indexer_p128_enabled())
        # One-shot guard: the scorer assumes each request's compressed blocks
        # are page-contiguous, which is only true when the first block starts a
        # page (``indexer_block_size()`` blocks).  That check needs a host read,
        # so it runs once on the first page table build (catching a misconfigured
        # --chunked-prefill-size early) and never again, keeping the per-token
        # path sync-free.
        self._indexer_align_checked = False
        self.csa_index_row_width = (
            mx_row_width(self.csa_index_head_dim, self.csa_mx_block)
            if self.csa_indexer_p128
            else self.csa_index_head_dim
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
        # the compressor's own history, NOT one row per token.  Size it for the
        # *peak* target-verify draft width (adaptive spec can exceed the startup
        # value), not the startup ``speculative_num_draft_tokens`` alone.
        num_draft_tokens = _glm_csa_max_draft_width()
        self.csa_ring_size = _glm_csa_ring_size(
            self.csa_ratio, self.csa_coff, num_draft_tokens
        )
        # The decode kernel caps a request's token span at
        # ``ring_size - 2``; a target-verify batch runs ``dn`` tokens per
        # request, so a ring sized from a missed draft width fails there with
        # "invalid packed geometry".  Log both once so a sizing regression is
        # visible at startup instead of as a kernel error.
        logger.info(
            "GLM-CSA ring: ratio=%d coff=%d max_draft=%d -> ring_size=%d "
            "(decode q_limit=%d)",
            self.csa_ratio,
            self.csa_coff,
            num_draft_tokens,
            self.csa_ring_size,
            self.csa_ring_size - 2,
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
        # Pre-verify ring snapshot (state + raw), filled by
        # ``snapshot_verify_rings`` and consumed by ``restore_verify_rings``.
        self._verify_snapshot = None
        # The ring is a slot sibling of the state pool once it is built (see
        # ``_build_ring_pool``); ``None`` until then, and on a model whose state
        # pool has no room for one.
        self.csa_ring_pool: Optional[CsaRingPool] = None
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
        # Per-request raw-window ring (``raw_kv_ring``): one row-set per *batch
        # position*, holding the *normalised* raw KV window ``wkv[D:2D]`` (bf16)
        # or its packed ``uint8`` form under MXFP8.  The tilelang compressor
        # fills it (prefill: the newest rows of every request; decode/verify: the
        # current raw window) and the SFA operator reads it back directly.  It
        # replaces the old transient ``ring_raw`` snapshot and the separate
        # ``csa_raw_packed`` buffer.
        self.csa_raw_kv_ring = []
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
            # ---- continuation rings, addressed by state slot ----------------
            # The ring is request state, so it lives on the state pool as a slot
            # sibling: the pool carries a sibling through clear / copy / host
            # round-trip / PD transfer, which is exactly what a prefix hit and a
            # copy-on-write need.  ``build_ring_pool`` registers it and raises if
            # there is no state pool to hang it on -- a private ring would serve
            # requests while silently losing its window on every slot handoff,
            # which is a wrong answer, not a degraded one.
            self.csa_ring_pool = self.build_ring_pool(device=device)
            # ``[slot * ring_size, width]`` per layer: the addressing the
            # compressor kernels and every caller below already use.
            self.csa_state = [
                self.csa_ring_pool.layer_cache(layer_id).reshape(
                    -1, self.csa_ring_pool.head_width
                )
                for layer_id in self.csa_ring_pool.layer_map
            ]
            self.csa_idx_state = [
                self.csa_ring_pool.layer_index_cache(layer_id).reshape(
                    -1, self.csa_ring_pool.index_width
                )
                for layer_id in self.csa_ring_pool.layer_map
            ]
            self.csa_num_request_slots = self.csa_ring_pool.size + 1
            # ---- raw_kv_ring: the per-forward view of the raw window ---------
            # ``[max_batch, ring_size, row_width]``: one row-set per *batch
            # position* (row == the request's index in the forward batch, NOT a
            # pool bank), holding the normalised raw KV ``wkv[D:2D]`` in
            # **bf16**.  It is bf16 regardless of ``csa_kv_mxfp8``: the tilelang
            # compressor's ``kv_fun_ring_cache`` (``RING_CACHE: [B, W, D]
            # bfloat16``) and the SFA ``raw_window`` only accept bf16 rows, so
            # the ring is never packed even when the compressed KV cache is
            # MXFP8.  This matches the kernel contract ``[B, W, D]`` (it
            # writes ``RING_CACHE[b, pos % W]`` and emits ``raw_idx = pos % W``)
            # and the SFA contract ``raw_window[batch, W, D]`` -- so the kernel
            # writes it with no copy and the SFA reads it with no copy.
            #
            # It is only a *view*: the durable copy lives on the state slot
            # (``csa_ring_pool.raw_state``), so a prefix hit restores it like the
            # rest of the ring.  ``gather_raw_kv_ring`` fills a batch from the
            # slots before the compressor runs and ``scatter_raw_kv_ring`` writes
            # it back afterwards.
            #
            # ``max_batch`` (= ``csa_num_request_slots``) already covers the
            # request pool and the padded graph batch, so a replay never runs
            # past the rows.
            raw_row_width = self.csa_head_dim
            raw_dtype = torch.bfloat16
            # Per layer: each CSA layer has its own ``wkv`` raw projection.
            # ``empty`` (not ``zeros``): under graph capture a memset would be
            # recorded and wipe the compressor's ring output on every replay.
            # The compressor writes every row the SFA can reach; unreachable
            # lanes (an invalid ``raw_idx``) are skipped by the operator.
            self.csa_raw_kv_ring = [
                torch.zeros(
                    (self.csa_num_request_slots, self.csa_ring_size, raw_row_width),
                    dtype=raw_dtype,
                    device=device,
                )
                for _ in range(num_layers)
            ]
            # Compressed rows are addressed by the block index
            # ``block_end_slot // ratio``; one row per ``ratio`` tokens.  One
            # extra row is the dummy target for masked scatter writes, and the
            # count is padded up to a whole number of indexer key pages so
            # ``indexer_key_view`` can reshape the buffer without a copy.
            try:
                block = indexer_block_size(self.csa_page_size, self.csa_ratio)
            except ValueError:
                # Page size cannot serve the operator (eager path only); no
                # padding to do.
                block = 1
            # The indexer key page width is ``block`` (``page_size // ratio``);
            # ``comp_rows`` is padded to a whole number of pages below so
            # ``indexer_key_view`` reshapes without a copy.
            if self.csa_dcp_size > 1:
                # Decode context parallelism (bf16 only; not combined with
                # MXFP8).  ``size`` is this rank's token rows while the logical
                # block ids span all DCP ranks, so allocate one page-interleaved
                # share here.  Pad the global count to a whole number of page
                # groups first so every rank owns the same number of pages.
                if self.csa_indexer_p128:
                    raise ValueError(
                        "GLM-CSA MXFP8 indexer (SGLANG_GLM_CSA_INDEXER_P128) does "
                        "not support decode context parallelism (DCP)."
                    )
                global_comp_rows = size * self.csa_dcp_size // self.csa_ratio + 2
                group_span = block * self.csa_dcp_size
                global_comp_rows = -(-global_comp_rows // group_span) * group_span
                comp_rows = global_comp_rows // self.csa_dcp_size
                self.csa_comp_kv = [
                    alloc(comp_rows, self.csa_head_dim) for _ in range(num_layers)
                ]
                # The indexer key cache stays full/replicated under DCP (each
                # rank holds a copy) so the indexer can rank the whole
                # compressed history without a cross-rank merge; only the SFA
                # comp cache is sharded.
                indexer_rows = global_comp_rows
                self.csa_idx_comp_kv = [
                    alloc(indexer_rows, self.csa_index_head_dim)
                    for _ in range(num_layers)
                ]
            else:
                comp_rows = size // self.csa_ratio + 2
                comp_rows = -(-comp_rows // block) * block
                # Packed rows must start at zero so partially filled pages
                # cannot dequantize uninitialized bytes into NaNs.
                self.csa_comp_kv = self._alloc_compressed_layer_buffers(
                    comp_rows,
                    self.csa_comp_row_width,
                    torch.uint8 if self.csa_kv_mxfp8 else dtype,
                    device,
                    zero_init=self.csa_kv_mxfp8,
                )
                if self.csa_indexer_p128:
                    index_dtype = torch.uint8
                else:
                    index_dtype = torch.bfloat16 if self.csa_kv_mxfp8 else dtype
                self.csa_idx_comp_kv = self._alloc_compressed_layer_buffers(
                    comp_rows,
                    self.csa_index_row_width,
                    index_dtype,
                    device,
                    zero_init=True,
                )
        self.mem_usage = self.get_kv_size_bytes() / (1024**3)
        _num_all_layers = len(self.full_attention_layer_id_mapping)
        _base_bytes = HybridLinearKVPool.get_kv_size_bytes(self)
        if isinstance(_base_bytes, tuple):
            _base_bytes = _base_bytes[0] + _base_bytes[1]
        _csa_gb = self.mem_usage - _base_bytes / (1024**3)
        logger.info(
            "GLM-CSA cache pool %s: owned_layers=%d cache_layers=%d/%d "
            "mem_usage=%.3f GB (csa=%.3f GB, base=%.3f GB)",
            type(self).__name__,
            getattr(self, "_num_owned_layers", _num_all_layers),
            self.csa_num_cache_layers,
            _num_all_layers,
            self.mem_usage,
            _csa_gb,
            _base_bytes / (1024**3),
        )

    @property
    def csa_num_cache_layers(self) -> int:
        return len(self.full_attention_layer_id_mapping)

    def _alloc_compressed_layer_buffers(
        self,
        rows: int,
        width: int,
        dtype: torch.dtype,
        device: str,
        *,
        zero_init: bool,
    ) -> list[torch.Tensor]:
        alloc = torch.zeros if zero_init else torch.empty
        return [
            alloc((rows, width), dtype=dtype, device=device)
            for _ in self.full_attention_layer_id_mapping
        ]

    def compressed_broadcast_rows(
        self, block_ids: Sequence[torch.Tensor | None]
    ) -> int | None:
        """The physical row bound for non-local compressed-cache reads."""
        return None

    def broadcast_compressed_layer(
        self, layer_id: int, used_rows: int | None
    ) -> None:
        """Make this layer's compressed rows available before attention."""

    def consume_compressed_prefetch(self, layer_id: int, forward_batch) -> bool:
        """Wait before a compressor can write to the shared remote scratch."""
        return False

    def prefetch_next_compressed_layer(
        self, layer_id: int, page_ids: torch.Tensor, forward_batch
    ) -> None:
        """Start the next layer's historical cache broadcast after attention."""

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
        if self.csa_indexer_p128:
            # MXFP8 132B-row: one key page is ``indexer_block_size()`` blocks,
            # each row the packed ``[128B payload | 4B scales]`` byte row the
            # ``mxfp8_mqa`` scorer reads.  ``score_paged`` hard-fixes a page to
            # 128 blocks (``fused_cache (pages,128,1,132)``), so the page width
            # must be exactly 128 -- which holds at ``--page-size 256`` with
            # ratio 2.  Fail loud here instead of a shape error deep in the
            # operator if a different page size is configured.
            block = self.indexer_block_size()
            if block != INDEXER_MXFP8_BLOCKS_PER_PAGE:
                raise ValueError(
                    "GLM-CSA MXFP8 indexer needs 128 compressed blocks per key "
                    f"page (mxfp8_mqa fixes a page to 128), got {block}; use "
                    "--page-size 256 with ratio 2."
                )
            if self.csa_index_row_width != 132:
                raise ValueError(
                    "GLM-CSA MXFP8 indexer needs a 132B row (head_dim 128 + "
                    f"128/32 scales), got row_width {self.csa_index_row_width} "
                    f"for head_dim {self.csa_index_head_dim}"
                )
            if rows % block != 0:
                raise ValueError(
                    f"GLM-CSA MXFP8 indexer key needs {rows} rows to be a "
                    f"multiple of {block}"
                )
            return self.csa_idx_comp_kv[i].view(
                rows // block, block, 1, self.csa_index_row_width
            )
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
        block_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map compressed blocks to the operator's key page indices.

        ``block_slots`` is ``[N]`` (one request) or ``[B, N]`` (batched decode)
        of each block's **last token** physical slot.  The block axis is
        replaced by the page axis: one entry per ``indexer_block_size()``
        compressed blocks.

        ``check_align`` requests the page-alignment guard.  It performs a
        device ``any()`` + host read, so it only runs when
        ``SGLANG_GLM_CSA_CHECK_ALIGN=1``; graph-captured paths leave it off.
        ``key_lens`` (optional) marks active rows so padded graph rows are not
        checked.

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
        a page would otherwise read rows that precede its history.  The check
        below is debug-only; the graph path relies on the allocator guarantee
        because a host read is not capture-safe.
        """
        # ``block_ids`` is the caller's already-resolved ``block_slots // ratio``
        # (prefill metadata keeps one per request), so the redundant floor-div
        # is skipped.  ``check_align`` is a host-sync debug guard: it reads the
        # device ``any()`` result, which stalls the queue, so it is opt-in via
        # ``SGLANG_GLM_CSA_CHECK_ALIGN=1`` rather than on every eager forward.
        block = block_ids if block_ids is not None else block_slots // self.csa_ratio
        if self.csa_indexer_p128:
            # MXFP8 132B-row: one key page is ``indexer_block_size()``
            # consecutive compressed blocks.  ``mxfp8_mqa`` lays a request's
            # keys as ``visible`` contiguous slots across its pages, so block b
            # lives in page ``b // bs`` -- take every ``bs``-th block and divide.
            # This requires each request's blocks to be physically
            # page-contiguous, which holds at ``page_size = 128 * ratio`` (one
            # token page = 128 compressed blocks); ``page_size=256, ratio=2`` is
            # the supported setting.
            bs = self.indexer_block_size()
            # One-shot alignment check: the first page-table build always reads
            # the first block ids back to host (once), so a request whose blocks
            # do not start a page fails loudly here instead of scoring the wrong
            # page silently.  Later builds only re-check when the debug env is on.
            do_check = check_align and (
                _CHECK_ALIGN_ENABLED or not self._indexer_align_checked
            )
            if do_check and block.numel():
                first = block[..., 0] if block.dim() > 1 else block[0]
                if key_lens is not None:
                    first = first[key_lens > 0]
                if first.numel() and bool((first % bs != 0).any()):
                    raise ValueError(
                        "GLM-CSA MXFP8 indexer needs every request's first "
                        f"compressed block to be page-aligned ({bs} blocks/page); "
                        "got a request whose first block starts inside a key page. "
                        "Use --page-size 256 with --chunked-prefill-size >= page_size."
                    )
                self._indexer_align_checked = True
            page = block[..., ::bs] // bs
            return page if page.dtype == torch.int32 else page.to(torch.int32)
        block_size = self.indexer_block_size()
        if check_align and _CHECK_ALIGN_ENABLED and block.numel():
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
        # ``block_ids`` is already int32, so the page division stays int32 and
        # the trailing ``.to(int32)`` copy is skipped; only the fallback
        # ``block_slots // ratio`` (int64) needs the cast.
        page = block[..., ::block_size] // block_size
        return page if page.dtype == torch.int32 else page.to(torch.int32)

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
    def csa_layer_ids(self):
        """The model's CSA layer ids, in the order this pool indexes them."""
        mapping = getattr(self, "full_attention_layer_id_mapping", None)
        if not mapping:
            return ()
        return tuple(sorted(mapping, key=mapping.get))

    # ------------------------------------------------------------------
    # PD disaggregation: what a decode peer needs besides the ring
    # ------------------------------------------------------------------
    def _csa_transfer_layer_ids(self) -> tuple[int, ...]:
        return self.csa_layer_ids()

    def get_contiguous_buf_infos(self):
        """The PD owner entries: ``csa_comp_kv`` then ``csa_idx_comp_kv`` per CSA layer.

        The full-attention layers carry no per-token KV, so the NoOp full pool
        publishes nothing -- but a decode cannot attend from the ring alone:
        every block older than the raw window is read from the compressed
        caches, and the indexer picks those blocks from its key cache. Both
        are block-indexed (one row per ``ratio`` tokens at
        ``block_end_slot // ratio``), so one token page is ``page_size //
        ratio`` consecutive rows starting at ``page * page_size // ratio``.
        That is exactly the page addressing the KV transfer already uses
        (``dst_ptr + page * item_len`` with the radix page ids), so the two
        caches register as KV entries with that many rows as the item.

        The per-request continuation ring is not here: ``csa_ring_pool`` is a
        slot sibling of the mamba pool and rides the state entries.

        Only complete blocks are ever read back: a page's last block may be
        open at handoff, and the decode's compressor closes and rewrites it
        from the ring it receives with the state.
        """
        if self.csa_dcp_size > 1:
            raise NotImplementedError(
                "GLM-CSA PD transfer does not support decode context "
                "parallelism: the compressed caches are page-interleaved "
                "shards under DCP, which the page-addressed KV entries cannot "
                "name."
            )
        if self.page_size % self.csa_ratio:
            raise ValueError(
                "GLM-CSA PD transfer needs --page-size divisible by the "
                f"compress ratio ({self.csa_ratio}); got "
                f"page_size={self.page_size}."
            )
        blocks_per_page = self.page_size // self.csa_ratio
        ptrs, lens, item_lens = [], [], []
        layer_ids = self._csa_transfer_layer_ids()
        for cache in (self.csa_comp_kv, self.csa_idx_comp_kv):
            for layer_id in layer_ids:
                buf = cache[self.csa_index(layer_id)]
                ptrs.append(buf.data_ptr())
                lens.append(buf.nbytes)
                item_lens.append(buf[0].nbytes * blocks_per_page)
        return ptrs, lens, item_lens

    def get_kv_layer_ids(self):
        """Model layer id per owner entry, aligned with
        ``get_contiguous_buf_infos``: every CSA layer's compressed-KV entry,
        then every layer's indexer-key entry (ids repeat across the two
        groups, and the peers pair occurrences in order)."""
        return list(self._csa_transfer_layer_ids()) * 2

    def build_ring_pool(self, *, device: str) -> "CsaRingPool":
        """Build the ring as a sibling of the state pool, and register it.

        Registering it on the state pool is what gives a CSA ring the slot
        lifecycle: the pool clears, copies (the radix cache's copy-on-write),
        round-trips to host and ships to a PD peer every registered sibling
        alongside its own conv/SSM rows.  Adding it is the whole mechanism --
        no caller has to copy a ring by hand on any of those paths.

        Raises when there is nothing to attach it to.  A ring that is not on the
        state pool still serves requests, but every slot handoff -- a hit, a
        copy-on-write, a host round trip -- silently loses its window, so the
        model would answer from another request's raw window with nothing
        raising.  That is a wrong answer rather than a degraded one, so it is
        refused at startup instead.
        """
        state_pool = getattr(self, "mamba_pool", None)
        if state_pool is None:
            raise RuntimeError(
                "GLM-CSA needs a state sub-pool (mamba_pool) to carry its "
                "continuation rings; this pool has none"
            )
        layers = self.csa_layer_ids()
        if not layers:
            raise RuntimeError(
                "GLM-CSA: this pool reports no CSA layers, so it has no ring to "
                "build; the layer mapping is empty"
            )
        # Reuse a sibling only when it indexes exactly this pool's layers. A
        # draft shares the target's state pool but owns a private pool whose
        # local layer id is [0]; reusing the target's ring (target layer ids)
        # would make that lookup miss and, worse, alias the draft onto a
        # target layer's rings.
        siblings = getattr(state_pool, "_slot_siblings", ())
        for sibling in siblings:
            if isinstance(sibling, CsaRingPool) and set(sibling.layer_map) == set(
                layers
            ):
                return sibling
        size = int(getattr(state_pool, "size", 0) or 0)
        if size <= 0:
            raise RuntimeError(
                "GLM-CSA: the state sub-pool reports no slots (size=%d), so the "
                "continuation rings have nowhere to live" % size
            )
        ring = CsaRingPool(
            size=size,
            layer_ids=layers,
            ring_size=self.csa_ring_size,
            head_dim=self.csa_head_dim,
            index_head_dim=self.csa_index_head_dim,
            coff=self.csa_coff,
            device=device,
            enable_memory_saver=bool(
                getattr(state_pool, "enable_memory_saver", False)
            ),
        )
        if not ring.enabled:
            raise RuntimeError(
                "GLM-CSA: the continuation ring pool built with no layers enabled"
            )
        state_pool.register_slot_state(ring)
        logger.info(
            "GLM-CSA: rings registered on the state pool as a slot sibling "
            "(%d slots x %d rows x %d layers); a prefix hit now restores them",
            size + 1,
            self.csa_ring_size,
            len(layers),
        )
        return ring

    def get_csa_state_view(self, layer_id: int) -> torch.Tensor:
        """``[num_banks, ring_size, 2*coff*D]`` fp32 view consumed by
        ``compressor_v2`` in RING_BUFFER (cache_mode=2) mode.

        Each bank is one request's ring; the cycle ``state_block_table`` the
        operator receives names the request's *state slot* (the ring is a slot
        sibling of the state pool), and the in-bank offset comes from
        ``start_pos % ring_size``.
        """
        return self.csa_ring_pool.layer_cache(layer_id)

    def get_csa_idx_state_view(self, layer_id: int) -> torch.Tensor:
        """``[num_banks, ring_size, 2*coff*index_head_dim]``, the indexer's half."""
        return self.csa_ring_pool.layer_index_cache(layer_id)

    # ------------------------------------------------------------------
    # raw_kv_ring: the raw-window cache (batch-indexed)
    # ------------------------------------------------------------------
    def get_csa_raw_kv_ring(self, layer_id: int) -> torch.Tensor:
        """This layer's raw-window ring, ``[max_batch, ring_size, row]``.

        Row 0 indexes the *batch position* (the request's slot in the current
        forward batch), matching both the tilelang compressor's
        ``kv_fun_ring_cache`` (``[B, W, D]``) and the SFA's ``raw_window``
        (``[batch, W, D]``).  ``row`` is always ``D`` bf16: the raw window is
        never MXFP8-packed, even when ``csa_kv_mxfp8`` packs the compressed
        cache.  The kernel writes it with no copy and the SFA reads it with no
        copy; callers slice the first ``batch`` rows.
        """
        i = self.csa_index(layer_id)
        return self.csa_raw_kv_ring[i]

    def raw_kv_ring_view(self, layer_id: int) -> torch.Tensor:
        """This layer's raw-window ring, ``[max_batch, ring_size, row]``."""
        return self.get_csa_raw_kv_ring(layer_id)

    def gather_raw_kv_ring(self, layer_id: int, slots: torch.Tensor) -> None:
        """Load each batch row's window from its request's *state slot*.

        The raw window is derived state (``raw_window`` over ``csa_state``) but it
        lives on the slot, so a prefix hit restores it with everything else.  The
        compressor and the SFA still consume it batch-indexed, so a forward must
        begin by pulling the requests' rows into the batch view -- without this
        the SFA would read whatever request held that batch row last.

        ``slots`` is the batch's state slots, in batch order.
        """
        ring = self.csa_ring_pool
        if ring is None or ring.raw_state is None or slots.numel() == 0:
            return
        n = int(slots.shape[0])
        batch_view = self.csa_raw_kv_ring[self.csa_index(layer_id)]
        batch_view[:n] = ring.layer_raw_cache(layer_id)[slots.to(torch.long)]

    def scatter_raw_kv_ring(self, layer_id: int, slots: torch.Tensor) -> None:
        """Write each batch row's window back to its request's state slot.

        Pairs with :meth:`gather_raw_kv_ring`: the compressor writes the batch
        view, so the slot only learns its new window once the forward is done.
        """
        ring = self.csa_ring_pool
        if ring is None or ring.raw_state is None or slots.numel() == 0:
            return
        n = int(slots.shape[0])
        batch_view = self.csa_raw_kv_ring[self.csa_index(layer_id)]
        ring.layer_raw_cache(layer_id)[slots.to(torch.long)] = batch_view[:n]

    def csa_state_loc(
        self, state_slot: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Map ``(state_slot, position)`` to a flat ``csa_state`` ring row.

        ``state_loc = state_slot * ring_size + position % ring_size``.  The ring
        is a slot sibling of the state pool, so ``state_slot`` is the request's
        state-pool slot (``_csa_state_slots``), not its request row; that is
        what lets the prefix tree hold the ring and a copy-on-write move it.
        The raw window rides on the same slot (``gather_raw_kv_ring``); the
        batch-indexed ``raw_kv_ring`` is only a per-forward view of it.
        """
        safe_pos = positions.clamp(min=0)
        return (
            state_slot.long() * self.csa_ring_size + safe_pos.long() % self.csa_ring_size
        )

    def write_raw_kv_ring(
        self,
        layer_id: int,
        ring_loc: torch.Tensor,
        raw: torch.Tensor,
    ) -> None:
        """Store normalised raw-window rows into the batch-indexed ring.

        ``ring_loc`` is a flat ``[N]`` address into the
        ``[max_batch * ring_size, row]`` flattened ring (``batch * ring_size +
        pos % ring_size``); ``raw`` is ``[N, D]`` bf16/fp32.

        The ring is **always bf16 ``[D]`` rows**, independent of
        ``csa_kv_mxfp8``: the tilelang compressor's ``kv_fun_ring_cache`` and the
        SFA's ``raw_window`` both take bf16 rows, so no packing happens here even
        when the compressed KV cache itself is MXFP8-packed.  Used by the eager
        compressor path; the tilelang kernel writes the ring itself.
        """
        i = self.csa_index(layer_id)
        flat = self.csa_raw_kv_ring[i].reshape(-1, self.csa_raw_kv_ring[i].shape[-1])
        # The ring is always bf16 ``[D]`` rows (never MXFP8-packed), so no
        # quantise step applies here even when the compressed cache is packed.
        raw = raw.reshape(-1, raw.shape[-1]).to(flat.dtype)
        flat[ring_loc.reshape(-1)] = raw

    # ------------------------------------------------------------------
    # target-verify ring snapshots
    # ------------------------------------------------------------------

    def snapshot_verify_rings(
        self, state_loc: torch.Tensor, raw_loc: torch.Tensor
    ) -> None:
        """Save the ring rows a verify forward is about to overwrite.

        ``state_loc`` addresses the per-request ``csa_state`` ring and
        ``raw_loc`` the batch-indexed ``raw_kv_ring``; both are flat ``[N]``.
        The rows are kept per layer (each layer owns its own rings) together
        with the addresses, so a commit can restore exactly the rows the
        accepted draft tokens leave behind.

        The raw window is snapshotted twice: the batch view (what the next
        decode reads) and the slot copy the compressor scatters back into after
        the forward.  Restoring only the former would be undone by that scatter,
        leaving a rejected draft token in the request's window.
        """
        state_loc = state_loc.to(torch.long)
        raw_loc = raw_loc.to(torch.long).clone()
        ring_pool = self.csa_ring_pool
        raw_slot_vals = None
        if ring_pool is not None and ring_pool.raw_state is not None:
            raw_slot_vals = [
                ring_pool.raw_state[ring_pool.layer_map[layer_id]]
                .reshape(-1, ring_pool.raw_width)[state_loc]
                .clone()
                for layer_id in self.csa_layer_ids()
            ]
        self._verify_snapshot = (
            state_loc.clone(),
            raw_loc,
            [state[state_loc].clone() for state in self.csa_state],
            [
                state[state_loc].clone()
                for state in self.csa_idx_state
            ],
            [
                ring.reshape(-1, ring.shape[-1])[raw_loc].clone()
                for ring in self.csa_raw_kv_ring
            ],
            raw_slot_vals,
        )

    def restore_verify_rings(self, keep: torch.Tensor) -> None:
        """Put the saved rows back, except the ones ``keep`` marks as accepted.

        ``keep`` is a ``[N]`` bool mask over the snapshot's addresses: ``True``
        means a draft token was accepted, so the ring keeps the row the verify
        wrote there; ``False`` restores the pre-verify contents so a rejected
        token leaves no trace in the window the next decode reads.
        """
        snapshot = getattr(self, "_verify_snapshot", None)
        if snapshot is None:
            return
        state_loc, raw_loc, state_vals, idx_vals, raw_vals, raw_slot_vals = snapshot
        restore = ~keep.to(torch.bool)
        if not bool(restore.any()):
            return
        sel = restore.nonzero(as_tuple=True)[0]
        for state, vals in zip(self.csa_state, state_vals):
            state[state_loc[sel]] = vals[sel]
        for state, vals in zip(self.csa_idx_state, idx_vals):
            state[state_loc[sel]] = vals[sel]
        for ring, vals in zip(self.csa_raw_kv_ring, raw_vals):
            ring.reshape(-1, ring.shape[-1])[raw_loc[sel]] = vals[sel]
        # The slot copy too: ``scatter_raw_kv_ring`` runs after this and would
        # otherwise write the rejected window back into the request's slot.
        ring_pool = self.csa_ring_pool
        if raw_slot_vals is not None and ring_pool is not None:
            for layer_id, vals in zip(self.csa_layer_ids(), raw_slot_vals):
                raw = ring_pool.raw_state[ring_pool.layer_map[layer_id]].reshape(
                    -1, ring_pool.raw_width
                )
                raw[state_loc[sel]] = vals[sel]

    def clear_verify_snapshot(self) -> None:
        self._verify_snapshot = None

    # ------------------------------------------------------------------
    # compressor state (fp32, per-request ring buffer — cache_mode=2)
    # ------------------------------------------------------------------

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
        if self.csa_kv_mxfp8:
            if comp.dtype != torch.uint8:
                comp = mx_quant_rows(comp, self.csa_mx_block)
            self.csa_comp_kv[i][block] = comp
        else:
            # The SFA comp cache is sharded under DCP: only the owning rank
            # stores a block, at its page-interleaved local row.  With
            # ``dcp_size == 1`` every block is owned and this is identity.
            owned = self.csa_block_is_local(block)
            local = self.csa_block_to_local(block)[owned]
            if local.numel():
                self.csa_comp_kv[i][local] = comp[owned]
        # The indexer key cache is full: write every block at its global id.
        if self.csa_indexer_p128:
            # MXFP8 132B-row: quantize each block to one packed
            # ``[128B payload | 4B scales]`` row and write it at its global row
            # (one block per cache row -- no interleaving, plain block-indexed
            # write).
            self.csa_idx_comp_kv[i][block] = mx_quant_rows(
                idx_comp, self.csa_mx_block
            )
        else:
            self.csa_idx_comp_kv[i][block] = idx_comp

    def get_csa_comp(self, layer_id: int, loc: torch.Tensor):
        """Local SFA comp rows + the indexer key rows for ``loc``.

        The comp rows are this rank's shard; callers that need the full comp
        history for prefill must use :meth:`gather_csa_comp`.  The indexer key
        cache is full, so its rows are read at the global block id.
        """
        i = self.csa_index(layer_id)
        block = loc // self.csa_ratio
        if self.csa_kv_mxfp8:
            comp = self.csa_comp_kv[i][block]
            comp = mx_dequant_rows(comp, self.csa_head_dim, self.csa_mx_block)
            return comp, self._gather_indexer_key(i, block)
        local = self.csa_block_to_local(block)
        comp = self.csa_comp_kv[i][local]
        return comp, self._gather_indexer_key(i, block)

    def _gather_indexer_key(self, i: int, block: torch.Tensor) -> torch.Tensor:
        """Indexer key rows for ``block`` in bf16, from either cache format.

        The MXFP8 132B-row cache stores one packed uint8 row per block, so this
        gathers the block rows directly (plain block-indexed read, no host
        sync) and dequantizes them to ``[len(block), D]`` bf16; the bf16 cache
        is read directly.
        """
        if not self.csa_indexer_p128:
            return self.csa_idx_comp_kv[i][block]
        if block.numel() == 0:
            return torch.empty(
                (0, self.csa_index_head_dim),
                dtype=torch.bfloat16,
                device=self.csa_idx_comp_kv[i].device,
            )
        packed = self.csa_idx_comp_kv[i][block]  # [n, D + D/mx_block] uint8
        return mx_dequant_rows(packed, self.csa_index_head_dim, self.csa_mx_block)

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

    # ------------------------------------------------------------------
    # compressed blocks
    # ------------------------------------------------------------------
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
        return self.csa_comp_kv[i].view(-1, 1, 1, self.csa_comp_row_width)

    def _csa_ring_bytes(self) -> int:
        """Total bytes of the continuation rings (all layers)."""
        num_layers = len(self.full_attention_layer_id_mapping)
        per_row_main = 2 * self.csa_coff * self.csa_head_dim * 4  # fp32
        per_row_idx = 2 * self.csa_coff * self.csa_index_head_dim * 4
        # The ring is a sibling of the state pool: ``size + 1`` slots (slot 0 is
        # the pool's reserved row) x ``ring_size`` rows, with no trailing pad.
        rows = self.csa_num_request_slots * self.csa_ring_size
        total = rows * (per_row_main + per_row_idx) * num_layers
        # raw_kv_ring: ``[max_batch, ring_size, row]`` per layer, ``D`` bf16
        # (unpacked) or ``D + D/mx_block`` uint8 (MXFP8 packed).
        raw_row_bytes = (
            self.csa_comp_row_width
            if self.csa_kv_mxfp8
            else self.csa_head_dim * torch._utils._element_size(torch.bfloat16)
        )
        total += rows * raw_row_bytes * num_layers
        return total

    def _csa_comp_row_bytes(self) -> int:
        """Bytes per compressed block row for the main (attention) cache."""
        if self.csa_kv_mxfp8:
            return self.csa_comp_row_width  # uint8 packed row
        return self.csa_head_dim * torch._utils._element_size(self.dtype)

    def get_kv_size_bytes(self):
        base = super().get_kv_size_bytes()
        element_size = torch._utils._element_size(self.dtype)
        # Compressed blocks: block-indexed, charged per token.  The main cache
        # is packed under MXFP8 (one uint8 row per block); the indexer key
        # cache keeps the compute dtype (bf16 under MXFP8, else the pool
        # dtype).  One compressed row serves ``ratio`` tokens, so charge
        # ``ceil(row_bytes / ratio)`` per token.
        main_row_bytes = self._csa_comp_row_bytes()
        if self.csa_indexer_p128:
            # Indexer rows are packed uint8 (payload|scales), 132 bytes/block.
            idx_row_bytes = self.csa_index_row_width
        else:
            idx_element_size = (
                torch._utils._element_size(torch.bfloat16)
                if self.csa_kv_mxfp8
                else element_size
            )
            idx_row_bytes = self.csa_index_head_dim * idx_element_size
        comp_per_token = (
            (main_row_bytes + self.csa_ratio - 1) // self.csa_ratio
            + (idx_row_bytes + self.csa_ratio - 1) // self.csa_ratio
        ) * self.csa_num_cache_layers
        comp_total = comp_per_token * self.size
        ring_total = self._csa_ring_bytes()
        if not isinstance(base, tuple):
            return base + comp_total + ring_total
        # MHA-style (k, v) tuple: charge everything on the k side.
        k_size, v_size = base
        return k_size + comp_total + ring_total, v_size


class LayerSplitGlmCsaTokenToKVPool(GlmCsaTokenToKVPool):
    """Keep owned compressed-cache layers and one scratch buffer per cache."""

    def __init__(
        self,
        *,
        full_attention_layer_ids: Sequence[int],
        layer_shard_group: GroupCoordinator,
        **kwargs,
    ):
        parallel = get_parallel()
        if not parallel.enable_cp_tp_group_sharing:
            raise ValueError("CSA cache layer split requires GLM-CSA prefill CP support.")
        if (
            layer_shard_group is None
            or layer_shard_group.world_size <= 1
            or (parallel.dcp_enabled and parallel.dcp_size > 1)
        ):
            raise ValueError(
                "CSA cache layer split requires an attention CP group "
                "with at least two ranks and DCP disabled."
            )
        self._layer_shard_group = layer_shard_group
        num_layers = len(full_attention_layer_ids)
        cp_size = layer_shard_group.world_size
        self._layer_owner_ranks = [0] * num_layers
        for rank in range(cp_size):
            start, end = get_layer_shard_range(rank, cp_size, num_layers)
            self._layer_owner_ranks[start:end] = [rank] * (end - start)
        self._num_owned_layers = self._layer_owner_ranks.count(
            layer_shard_group.rank_in_group
        )
        super().__init__(full_attention_layer_ids=full_attention_layer_ids, **kwargs)
        self._csa_layers = self.csa_layer_ids()
        self._pending_csa_prefetch = None

    def _csa_transfer_layer_ids(self) -> tuple[int, ...]:
        # Scratch may hold another layer. Register only durable owner buffers.
        rank = self._layer_shard_group.rank_in_group
        return tuple(
            layer_id
            for layer_id, owner in zip(self._csa_layers, self._layer_owner_ranks)
            if owner == rank
        )

    @staticmethod
    def max_csa_cache_layers(num_layers: int, cp_size: int) -> int:
        """Count the largest shard plus any remote scratch for a shared budget."""
        _, largest_shard = get_layer_shard_range(0, cp_size, num_layers)
        return min(num_layers, largest_shard + 1)

    @property
    def csa_num_cache_layers(self) -> int:
        has_remote_layers = self._num_owned_layers < len(self._layer_owner_ranks)
        return self._num_owned_layers + int(has_remote_layers)

    def _alloc_compressed_layer_buffers(
        self,
        rows: int,
        width: int,
        dtype: torch.dtype,
        device: str,
        *,
        zero_init: bool,
    ) -> list[torch.Tensor]:
        alloc = torch.zeros if zero_init else torch.empty
        # Retain compact layer indices for the compressor and attention kernels.
        # The first buffer beyond the owned range is shared by all remote layers.
        buffers = [
            alloc((rows, width), dtype=dtype, device=device)
            for _ in range(self.csa_num_cache_layers)
        ]
        local_rank = self._layer_shard_group.rank_in_group
        owned = iter(buffers)
        return [
            next(owned) if owner == local_rank else buffers[self._num_owned_layers]
            for owner in self._layer_owner_ranks
        ]

    def compressed_broadcast_rows(
        self, block_ids: Sequence[torch.Tensor | None]
    ) -> int:
        """Exclusive physical bound, rounded for paged indexer reads."""
        maxima = [ids.amax() for ids in block_ids if ids is not None and ids.numel()]
        if not maxima:
            return 0
        used_rows = int(torch.stack(maxima).amax()) + 1
        page_rows = self._compressed_cache_page_rows()
        return (used_rows + page_rows - 1) // page_rows * page_rows

    def _compressed_cache_page_rows(self) -> int:
        try:
            return self.indexer_block_size()
        except ValueError:
            # Pools with an eager-only indexer have unpadded, block-addressed rows.
            return 1

    def compressed_prefetch_pages(
        self, prefix_blocks: Sequence[torch.Tensor | None]
    ) -> torch.Tensor:
        page_rows = self._compressed_cache_page_rows()
        pages = [
            ids // page_rows for ids in prefix_blocks if ids is not None and ids.numel()
        ]
        if not pages:
            return torch.empty(0, dtype=torch.long, device=self.device)
        # Every CP rank plans from the global request table in the same order.
        return torch.unique(torch.cat(pages).to(torch.long), sorted=True)

    def broadcast_compressed_layer(
        self, layer_id: int, used_rows: int | None
    ) -> None:
        if not used_rows:
            return

        i = self.csa_index(layer_id)
        owner = self._layer_owner_ranks[i]
        # The owner broadcasts its history after this forward's compressor writes.
        self._layer_shard_group.broadcast(self.csa_comp_kv[i][:used_rows], src=owner)
        self._layer_shard_group.broadcast(self.csa_idx_comp_kv[i][:used_rows], src=owner)

    def broadcast_graph_compressed_layer(
        self, layer_id: int, page_ids: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Provide graph-shaped indexer/attention views from the layer owner."""
        i = self.csa_index(layer_id)
        owner = self._layer_owner_ranks[i]
        group = self._layer_shard_group
        keys = self.indexer_key_view(layer_id)
        blocks = self.comp_cache_view(layer_id)
        if page_ids is None:
            # No packing benefit when the capture bucket covers the whole pool.
            group.broadcast(keys, src=owner)
            group.broadcast(blocks, src=owner)
            return keys, blocks

        page_rows = self.indexer_block_size()
        pages = blocks.view(-1, page_rows, 1, blocks.shape[-1])
        is_owner = group.rank_in_group == owner
        if is_owner:
            keys = keys.index_select(0, page_ids)
            pages = pages.index_select(0, page_ids)
        else:
            keys = keys.new_empty((page_ids.numel(), *keys.shape[1:]))
            pages = pages.new_empty((page_ids.numel(), *pages.shape[1:]))
        group.broadcast(keys, src=owner)
        group.broadcast(pages, src=owner)
        return keys, pages.view(-1, 1, 1, blocks.shape[-1])

    def consume_compressed_prefetch(self, layer_id: int, forward_batch) -> bool:
        pending = self._pending_csa_prefetch
        if pending is None:
            return False

        prefetched_layer, batch, page_ids, transfers = pending
        matches = prefetched_layer == layer_id and batch is forward_batch
        for work, _, _ in transfers:
            work.wait()
        if matches:
            # Restore the original physical page IDs before the local compressor
            # appends this chunk. The indexer and SFA still use their old tables.
            for _, destination, packed in transfers:
                if destination is not None:
                    destination.index_put_((page_ids,), packed)
        self._pending_csa_prefetch = None
        return matches

    def prefetch_next_compressed_layer(
        self, layer_id: int, page_ids: torch.Tensor, forward_batch
    ) -> None:
        self._prefetch_compressed_layer(
            self.csa_index(layer_id) + 1, page_ids, forward_batch
        )

    def prefetch_first_compressed_layer(
        self, page_ids: torch.Tensor, forward_batch
    ) -> None:
        self._prefetch_compressed_layer(0, page_ids, forward_batch)

    def _prefetch_compressed_layer(
        self, index: int, page_ids: torch.Tensor, forward_batch
    ) -> None:
        if page_ids.numel() == 0 or index >= len(self._csa_layers):
            return

        layer_id = self._csa_layers[index]
        pending = self._pending_csa_prefetch
        if pending is not None:
            pending_layer, pending_batch, _, _ = pending
            if pending_layer == layer_id and pending_batch is forward_batch:
                return
            self.consume_compressed_prefetch(layer_id, forward_batch)

        group = self._layer_shard_group
        owner = self._layer_owner_ranks[index]
        is_owner = group.rank_in_group == owner
        page_rows = self._compressed_cache_page_rows()
        transfers = []
        for cache in (self.csa_comp_kv, self.csa_idx_comp_kv):
            table = cache[index]
            pages = table.view(-1, page_rows * table.shape[-1])
            if is_owner:
                packed = pages.index_select(0, page_ids)
            else:
                packed = pages.new_empty((page_ids.numel(), pages.shape[1]))
            work = torch.distributed.broadcast(
                packed,
                src=group.ranks[owner],
                group=group.device_group,
                async_op=True,
            )
            transfers.append((work, None if is_owner else pages, packed))
        self._pending_csa_prefetch = layer_id, forward_batch, page_ids, transfers
