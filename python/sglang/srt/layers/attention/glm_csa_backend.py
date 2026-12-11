"""Attention compute backend for GLM-CSA (g123) on NPU.

This module is the "attention compute" half of the CSA full-attention layer,
split out of ``sglang.srt.models.glm_csa_attention`` after the pattern of the
upstream ``GlmCsaAttnBackend``. The model layer owns the learnable projections
(``wq_a`` / ``wq_b`` / ``compressor`` / ``indexer`` / ``wo_a`` / ``wo_b``) and
hands the projected tensors here; this backend owns the key-cache gathers, the
fused compressor, indexer and SFA calls, and the
per-forward graph metadata.

NPU operator stack:

* ``compressor_v2`` (cann_ops_transformer) -- the fused ratio-2 overlap
  compressor.
* ``lightning_indexer`` (``indexer.forward_npu``) -- the fused block-ranking
  indexer.
* ``sfa_decode_op`` (opentile) -- the fused sparse-flash-attention decode
  operator; decode + target-verify graph paths go through it.

Two forward routes:

* ``_forward_chain`` -- decode / target verify. Captured batches share fixed
  metadata tensors, refreshed by ``init_forward_metadata_in_graph``.
* ``_forward_prefill`` -- prefill and extend batches. This route and uncaptured
  chain batches share the variable-length input preparation for fused SFA.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
from sglang.kernels.ops.attention.csa.glm_csa_dcp_remap import (
    mask_empty_partial,
    remap_comp_indices_graph,
)
from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import mx_quant_rows
from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
    dcp_merge_sfa,
    localize_dcp_comp_indices,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.glm_csa_sfa import (
    fused_decode_op,
    fused_sfa_partial,
    require_fused_dcp_decode,
    run_fused_sfa,
)
from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.glm_csa_attention import GlmCsaAttention
    from sglang.srt.speculative.spec_info import SpecInput


# Bucket width shared by ``_build_indexer_buckets`` (metadata) and the
# ``forward_npu_batched`` fallback, so the two cannot drift apart.
_INDEXER_BUCKET_SIZE = 8

try:  # vendor name used when the wheel is built with --vendor_name=glmcsa
    from cann_ops_transformer_glmcsa import compressor_v2 as _compressor_v2
except ImportError:  # default vendor name
    try:
        from cann_ops_transformer import compressor_v2 as _compressor_v2
    except ImportError:  # pragma: no cover - surfaced lazily in forward
        _compressor_v2 = None


def _dcp_decode_enabled(forward_batch) -> bool:
    """Whether this batch should use the DCP attention path.

    Target verify uses the same per-query-row partial + cross-rank merge as
    decode: the graph metadata is already unified over ``dn`` rows, and the
    sharded comp/indexer caches must be merged across the DCP group in both
    modes.
    """
    return (
        get_parallel().dcp_enabled
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
    )


def _local_attn_sink(layer) -> torch.Tensor:
    """This TP rank's sink slice (the full vector is kept when DCP is on)."""
    sink = layer.attn_sink
    if sink.numel() == layer.n_heads:
        parallel = get_parallel()
        local = layer.n_local_heads
        rank = parallel.attn_tp_rank
        return sink[rank * local : (rank + 1) * local]
    return sink


def _dcp_sink_group(layer, dcp_group) -> torch.Tensor:
    """Full head-group attention sink for the DCP merge.

    With DCP the sink is replicated (``numel == n_heads``), so no collective
    is needed; fall back to gathering a TP shard for older checkpoints.
    """
    sink = layer.attn_sink.float().reshape(-1)
    if sink.numel() == layer.n_heads:
        return sink
    return dcp_group.all_gather(sink.reshape(1, -1), dim=1).reshape(-1)


# ---------------------------------------------------------------------------
# per-forward metadata (shared by every CSA layer)
# ---------------------------------------------------------------------------
class GlmCsaMetadata:
    """Per-forward CSA metadata shared by every CSA layer.

    Two shapes share one class:

    * **graph** (decode / target-verify): fixed ``(B, dn)``.  Each shape owns its
      metadata buffers.  :meth:`update` refreshes the buffers and builds the
      block tables from the live inputs inside the graph.
    * **prefill / extend**: variable-length per request.  The same ``[B]``
      tensors (``seq_lens`` / ``reqs`` / ``lens`` / ``cu_seqlens`` /
      ``start_pos`` / ``cycle_table`` / ``*_clean``) and the compressor
      row->slot grid are filled by :meth:`update_prefill`; the per-request
      gathers (compressed slots, indexer pages, raw-window indices) are kept as
      Python lists because their lengths vary per request.

    Either way the layer-independent gathers run once per forward instead of
    once per CSA layer.  ``is_prefill`` says which update built the buffers.
    """

    def __init__(
        self,
        bs: int,
        dn: int,
        max_nblk: int,
        raw_width: int,
        ratio: int,
        device,
        *,
        T: Optional[int] = None,
        is_prefill: bool = False,
    ):
        self.bs = bs
        self.dn = dn
        self.T = bs * dn if T is None else T
        self.max_nblk = max_nblk
        self.raw_width = raw_width
        self.ratio = ratio
        self.is_prefill = is_prefill
        # compressor metadata
        self.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.reqs = torch.empty(bs, dtype=torch.int64, device=device)
        # cu_seqlens = [0, dn, 2*dn, ..., B*dn] for the fixed-dn graph path;
        # update_prefill overwrites it with the variable-length cumsum.
        self.lens = torch.full((bs,), dn, dtype=torch.int32, device=device)
        self.cu_seqlens = torch.arange(
            0, (bs + 1) * dn, dn, dtype=torch.int32, device=device
        )
        self.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
        # k index over the compressor's per-request block slots.
        self.max_new = (dn + ratio - 1) // ratio
        self.i_new = torch.arange(self.max_new, dtype=torch.int64, device=device)
        # query-row expansion of per-request tensors (T = B * dn)
        self.reqs_q = torch.empty(self.T, dtype=torch.int64, device=device)
        # raw window (per query row, fixed raw_width)
        self.raw_start = torch.empty(self.T, dtype=torch.int32, device=device)
        self.raw_abs = torch.empty(
            self.T, raw_width, dtype=torch.int32, device=device
        )
        self.raw_valid = torch.empty(
            self.T, raw_width, dtype=torch.bool, device=device
        )
        self.raw_idx = torch.empty(
            self.T, raw_width, dtype=torch.int32, device=device
        )
        # compressed blocks (per request, fixed max_nblk).  Prefill uses the
        # per-request lists instead, so skip the potentially large allocation.
        self.comp_slots = (
            None
            if is_prefill
            else torch.empty(bs, max_nblk, dtype=torch.int64, device=device)
        )
        self.block_table = None  # set in update (indexer key page table)
        self.block_table_q = None  # set in update (expand to T)
        # Prefill's ghost-dropped requests packed to a dense ``[B_real, P]``
        # request-level page table, the form the MXFP8 MQA operator takes.  Set
        # on first prefill update (the page width is data dependent).
        self.block_table_real = None
        # MXFP8 MQA decode-graph scratch: the tilelang scorer needs a fixed
        # ``PagedWorkspace`` and ``[T, pitch]`` fp32 logits buffer that survive
        # graph replay, so they are cached on the metadata and (re)allocated in
        # ``update`` when the batch/page width changes.  ``None`` until the
        # MXFP8 indexer path is active.
        self.mxfp8_workspace = None
        self.mxfp8_logits = None
        self.mxfp8_scratch_key = None
        # SFA's compressed block table: physical block ids (DCP: local shard).
        self.csa_block_table = None
        self.csa_block_table_q = None
        # SFA constants (fixed, set once)
        self.cu_seqlens_q = torch.arange(
            0, self.T + 1, dtype=torch.int32, device=device
        )
        self.req_indices = torch.arange(self.T, dtype=torch.int32, device=device)
        # Request index of each query row, i.e. the ``request`` argument of the
        # MXFP8 MQA operator.  It is a running index over the *ghost-dropped*
        # requests (0..B_real-1), not the pool index ``reqs``: the operator
        # indexes the request-level block table with it.  Both updates fill it
        # in place from ``lens``; a prefill batch can grow ``T``, so
        # ``update_prefill`` reallocates when the query row count changes.
        self.row_request = torch.empty(self.T, dtype=torch.int32, device=device)
        # ghost mask (per query row)
        self.ghost = torch.empty(self.T, 1, dtype=torch.bool, device=device)
        # fixed index buffers (constants, set once)
        self.j_raw = torch.arange(raw_width, dtype=torch.int32, device=device)
        self.block_end = torch.arange(
            ratio - 1,
            (max_nblk + 1) * ratio - 1,
            ratio,
            dtype=torch.int64,
            device=device,
        )
        # Raw-window ring addresses are refilled by update() for each replay.
        # Invalid fp32 reads use the trailing zero row. Packed reads and writes
        # have separate redirects so writes never overwrite the zero row.
        self.raw_loc = None
        self.raw_read_loc = None
        self.raw_packed_read_loc = None
        self.raw_packed_write_loc = None
        if not is_prefill:
            shape = (self.T, raw_width)
            self.raw_loc = torch.empty(shape, dtype=torch.int64, device=device)
            self.raw_read_loc = torch.empty_like(self.raw_loc)
            self.raw_packed_read_loc = torch.empty_like(self.raw_loc)
            self.raw_packed_write_loc = torch.empty_like(self.raw_loc)

        # ---- hoisted, layer-independent per-forward buffers -----------------
        # The compressor's ``cache_mode=2`` ring bank ids: one bank per
        # request, i.e. the request pool indices. Identical for every CSA
        # layer, so compute once per forward instead of once per layer.
        self.cycle_table = torch.empty(bs, dtype=torch.int32, device=device)
        # Ghost-cleaned compressor inputs (DP-padded requests arrive as
        # seq_len==0 with start_pos==-1; zero their window/start so the
        # operator and the row->slot mapping skip them). Per-request, layer
        # independent. ``start_pos`` keeps the raw value above; these two hold
        # the cleaned values the compressor and scatter read.
        self.seqused_clean = torch.empty(bs, dtype=torch.int32, device=device)
        self.start_pos_clean = torch.empty(bs, dtype=torch.int32, device=device)
        # Indexer operator inputs from forward_npu, all layer independent:
        # a constant TND cumulative query-length array (one token per batch
        # entry) and the per-query causal key length in compressed blocks.
        self.indexer_cu_seqlens_q = torch.arange(
            1, self.T + 1, dtype=torch.int32, device=device
        )
        self.indexer_key_lens = torch.empty(self.T, dtype=torch.int32, device=device)
        # Compressor row -> cache slot, fully resolved once per forward.
        #
        # ``compressor_v2`` (TND mode) allocates
        #     num_rows = min(T, T // ratio + B)          # csrc/compressor.cpp
        # output rows.  ``B`` and ``dn`` are fixed by the (bs, dn) metadata key
        # and the graph capture, so ``num_rows`` is a capture-time constant and
        # the whole row->slot map is layer independent.
        #
        # Of those rows only ``sum(nblk)`` are actually filled by the operator;
        # the rest stay uninitialised.  ``comp_valid`` marks the filled ones.
        # Invalid rows are redirected to the pool's dummy (last) row and left
        # unmasked, so a stale/NaN row can never reach a real cache row.
        # Everything below is constant except the final writes into this
        # layer's cache.
        self.num_comp_rows = min(self.T, self.T // ratio + bs)
        self.comp_b_start = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_nblk = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_offsets = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_row_idx = torch.empty(
            bs, self.max_new, dtype=torch.int64, device=device
        )
        self.comp_valid_g = torch.empty(
            bs, self.max_new, dtype=torch.bool, device=device
        )
        self.comp_block_end = torch.empty(
            bs, self.max_new, dtype=torch.int64, device=device
        )
        self.comp_slots_new = torch.empty(
            bs, self.max_new, dtype=torch.int64, device=device
        )
        # final row_to_slot [num_comp_rows] and its derived masks/indices
        self.row_to_slot = torch.full(
            (self.num_comp_rows,), -1, dtype=torch.int64, device=device
        )
        self.scatter_scratch = torch.empty(
            self.num_comp_rows + 1, dtype=torch.int64, device=device
        )
        self.comp_valid = torch.empty(
            self.num_comp_rows, dtype=torch.bool, device=device
        )
        self.comp_block_kv = torch.empty(
            self.num_comp_rows, dtype=torch.int64, device=device
        )
        self.comp_block_idx = torch.empty(
            self.num_comp_rows, dtype=torch.int64, device=device
        )

        # ---- prefill-only per-request lists (None on the graph path) --------
        self.reqs_list = None
        self.seq_lens_list = None
        self.lens_list = None
        self.has_ghost = False
        self.req_comp_slots = None
        self.req_block_ids = None
        self.req_pages = None
        self.req_nblk = None
        self.real_pages = None
        self.real_counts = None
        self.real_lens = None
        self.total_real = 0
        self.raw_prefill = None
        # Batched-indexer bucket plan (page table / key lens / row gather) and
        # SFA sequence tensors + scratch buffers.  All layer independent, so
        # ``update_prefill`` builds them once per forward.
        self.indexer_buckets = None
        self.sfa_lens_t = None
        self.sfa_cu_seqlens = None
        self.sfa_req_indices = None
        # Layer-independent SFA index tensors, built once per forward:
        # ``raw_idx_local`` is the per-request-local concatenation (bf16 path),
        # ``raw_idx_flat`` additionally shifts each request into the flat 2-D
        # packed-MX window (global row ids), and ``block_table`` is the padded
        # physical block table shared by both paths.
        self.sfa_raw_idx_local = None
        self.sfa_raw_idx_flat = None
        self.sfa_block_table = None
        self.sfa_bufs = {}
        # Attention output scratch, reused by every CSA layer of this forward
        # (the layer consumes it immediately and never holds it across layers).
        self.attn_out = None

    def _ensure_comp_grid(self, max_new: int) -> None:
        """(Re)allocate the row->slot grid when ``max_new`` changes.

        The graph path fixes ``max_new`` from ``dn``; prefill derives it from
        the batch's extend lengths, so the buffers are reallocated only when a
        longer chunk arrives.
        """
        if self.comp_offsets is not None and self.max_new == max_new:
            return
        self.max_new = max_new
        bs = self.bs
        device = self.seq_lens.device
        self.i_new = torch.arange(max_new, dtype=torch.int64, device=device)
        self.comp_b_start = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_nblk = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_offsets = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_row_idx = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )
        self.comp_valid_g = torch.empty(
            bs, max_new, dtype=torch.bool, device=device
        )
        self.comp_block_end = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )
        self.comp_slots_new = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )

    def update(
        self,
        forward_batch,
        req_to_token: torch.Tensor,
        positions: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        ratio: int,
        is_verify: bool,
    ) -> None:
        """In-place refresh from the live forward_batch (all device ops)."""
        bs = self.bs
        dn = self.dn
        T = self.T
        device = self.seq_lens.device
        # compressor metadata
        self.seq_lens.copy_(forward_batch.seq_lens.to(torch.int32))
        self.reqs.copy_(forward_batch.req_pool_indices.to(torch.int64))
        # start_pos: decode = seq_lens - 1, verify = seq_lens; ghost -> -1
        if is_verify:
            base_start = self.seq_lens.clone()
        else:
            base_start = self.seq_lens - 1
        self.start_pos.copy_(
            torch.where(
                self.seq_lens == 0,
                torch.full_like(base_start, -1),
                base_start,
            )
        )
        # query-row expansion of per-request ids
        self.reqs_q.copy_(
            self.reqs[:, None].expand(bs, dn).reshape(T)
        )
        # MXFP8 MQA request index: fixed-dn layout, one entry per query row, a
        # running request id over the ghost-dropped requests.  Uses the
        # ghost-cleaned token count computed just below (a ghost contributes
        # zero rows), so real rows stay densely indexed.  Filled after
        # ``seqused_clean`` (see the ``row_request`` block below).
        # raw window (per query row)
        b_visible = (positions + 1) // ratio               # [T]
        self.raw_start.copy_(
            torch.where(
                b_visible <= 0,
                torch.zeros_like(b_visible),
                ratio * (b_visible - 1),
            ).to(torch.int32)
        )
        self.raw_abs.copy_(
            self.raw_start[:, None] + self.j_raw[None, :]
        )
        self.raw_valid.copy_(self.raw_abs <= positions[:, None])
        # Request bank broadcast over the window lanes, and the ring address
        # ``req * ring_size + pos % ring_size``.  Both are layer independent, so
        # every CSA layer indexes its own state ring with this buffer directly.
        ring = pool.csa_ring_size
        state_zero_row = pool.csa_num_request_slots * ring
        packed_scratch_row = state_zero_row
        packed_zero_row = packed_scratch_row + 1
        self.raw_loc.copy_(
            (self.reqs_q[:, None] * ring) + self.raw_abs.long().clamp(min=0) % ring
        )
        # fp32-ring read address: valid lanes reuse ``raw_loc``, invalid lanes
        # redirect to ``csa_state``'s trailing zero row.  Built once per
        # forward so the non-mxfp8 graph path can gather without a per-layer
        # ``torch.where`` + ``zeros_like`` mask.
        self.raw_read_loc.copy_(
            torch.where(
                self.raw_valid,
                self.raw_loc,
                torch.full_like(self.raw_loc, state_zero_row),
            )
        )
        # Packed-ring addresses: valid lanes reuse ``raw_loc`` (the real ring
        # slot), invalid lanes redirect to the scratch/zero trailing rows.
        # Built once per forward; the per-layer gather/scatter indexes these
        # directly, dropping the per-layer ``torch.where`` + ``zeros_like``.
        self.raw_packed_read_loc.copy_(
            torch.where(
                self.raw_valid,
                self.raw_loc,
                torch.full_like(self.raw_loc, packed_zero_row),
            )
        )
        self.raw_packed_write_loc.copy_(
            torch.where(
                self.raw_valid,
                self.raw_loc,
                torch.full_like(self.raw_loc, packed_scratch_row),
            )
        )
        self.raw_idx.copy_(
            torch.where(
                self.raw_valid,
                self.j_raw[None, :].expand(T, self.raw_width),
                torch.full(
                    (T, self.raw_width), -1, dtype=torch.int32, device=device
                ),
            )
        )
        # compressed blocks: batched paged gather [B, max_nblk]
        self.comp_slots.copy_(
            req_to_token[
                self.reqs[:, None].expand(bs, self.max_nblk),
                self.block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]
        )
        # Table gathers and query-row expansion run in the graph for the live inputs.
        self.block_table = pool.indexer_page_table(self.comp_slots)
        num_pages = self.block_table.shape[1]
        self.block_table_q = (
            self.block_table[:, None, :].expand(bs, dn, num_pages).reshape(T, num_pages)
        )
        # SFA reads ``comp_cache[blk_table[comp_idx]]``: the table must hold
        # physical block ids (page_size is 1), not the indexer's page indices.
        self.csa_block_table = pool.csa_block_table(self.comp_slots)
        num_blocks = self.csa_block_table.shape[1]
        self.csa_block_table_q = (
            self.csa_block_table[:, None, :]
            .expand(bs, dn, num_blocks)
            .reshape(T, num_blocks)
        )
        # ghost mask (per query row)
        self.ghost.copy_(
            (self.seq_lens == 0)[:, None].expand(bs, dn).reshape(T, 1)
        )

        # ---- hoisted, layer-independent scratch (graph-safe) ----------------
        # Ghost-cleaned compressor inputs: same zeroing the fused operator and
        # the row->slot map need, done once per forward for every CSA layer.
        # ``ghost`` == (start_pos < 0); reuse the existing start_pos value.
        ghost = self.start_pos < 0
        self.seqused_clean.copy_(
            torch.where(ghost, torch.zeros_like(self.lens), self.lens)
        )
        self.start_pos_clean.copy_(
            torch.where(ghost, torch.zeros_like(self.start_pos), self.start_pos)
        )
        # cache_mode=2 ring bank ids == request pool indices.
        self.cycle_table.copy_(self.reqs.to(torch.int32))
        # Indexer operator per-query causal key length (compressed blocks).
        self.indexer_key_lens.copy_(
            ((positions + 1) // ratio)
            .clamp(max=self.max_nblk)
            .to(torch.int32)
        )
        # MXFP8 MQA request index: fixed-dn layout, one entry per query row,
        # the request id each row belongs to.  ``self.block_table`` is
        # ``[bs, P]`` over ALL requests (ghost included, row = request id), so
        # ``row_request`` must repeat each request id ``dn`` times -- the same
        # row order as ``block_table_q = block_table.expand(bs, dn, P)``.  It
        # must NOT be ghost-dropped: a ghost request still owns its ``dn`` rows
        # here and is masked out by ``visible == 0``, but its row must line up
        # with its (dummy) block-table row.  Fixed ``dn`` also keeps this
        # capture-safe (no dependence on per-batch ``lens``).
        self.row_request.fill_(0)
        self.row_request[:T].copy_(
            torch.repeat_interleave(
                torch.arange(bs, dtype=torch.int32, device=device), dn
            )[:T]
        )
        # Compressor row -> cache slot, resolved end to end (was
        # ``_row_to_slot`` + the index half of ``_scatter_comp``).
        #
        # The ghost-cleaned start_pos/seqused are used so ghost rows close no
        # block (nblk == 0 -> every cell invalid) and never touch the cache.
        # ``num_comp_rows`` is the operator's allocated row count, so the
        # scatter target is a capture-fixed buffer and no per-layer trim is
        # needed.  Rows the operator left uninitialised are marked invalid,
        # moved to the dummy (last) pool row there.
        self.comp_b_start.copy_(self.start_pos_clean // ratio)
        self.comp_nblk.copy_(
            (self.start_pos_clean + self.seqused_clean) // ratio
            - self.comp_b_start
        )
        offsets = torch.cumsum(self.comp_nblk, dim=0) - self.comp_nblk
        self.comp_row_idx.copy_(offsets[:, None] + self.i_new[None, :])
        self.comp_valid_g.copy_(self.i_new[None, :] < self.comp_nblk[:, None])
        self.comp_block_end.copy_(
            (self.comp_b_start[:, None] + self.i_new[None, :] + 1) * ratio - 1
        )
        self.comp_slots_new.copy_(
            req_to_token[
                self.reqs[:, None].expand(bs, self.max_new),
                self.comp_block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]
        )
        # Only the slot of a valid cell is needed, so there is no separate mask
        # grid to build: invalid cells and cells past the operator's row count
        # are dropped by ``flat_row`` below, which sends them to the spare lane.
        comp_row_flat = self.comp_row_idx.view(-1)
        comp_slot_flat = self.comp_slots_new.view(-1)
        # Scatter the [B, max_new] grid into [num_comp_rows].  Cells that are
        # invalid or past the operator's row count go to the extra +1 lane and
        # are dropped.  ``scatter_scratch`` is reset to -1 (== invalid slot)
        # first and keeps it wherever nothing is written, so the stale-slot
        # reset and the drop lane cost one ``fill_`` plus one scalar where.
        self.scatter_scratch.fill_(-1)
        flat_row = torch.where(
            self.comp_valid_g.reshape(-1) & (comp_row_flat < self.num_comp_rows),
            comp_row_flat,
            self.num_comp_rows,
        )
        self.scatter_scratch.scatter_(0, flat_row, comp_slot_flat)
        self.row_to_slot.copy_(self.scatter_scratch[: self.num_comp_rows])
        # Derived, constant masks / indices.  The dummy slot depends only on the
        # pool row count (identical for every CSA layer), so it is resolved
        # here from layer 0 without needing the layer.
        self.comp_valid.copy_(self.row_to_slot >= 0)
        blk = self.row_to_slot // ratio
        dummy_kv = pool.csa_comp_kv[0].shape[0] - 1
        dummy_idx = pool.csa_idx_comp_kv[0].shape[0] - 1
        # The indexer key cache is full: write every completed block at its
        # global id.  The SFA comp cache is sharded under DCP, so route each row
        # to its page-interleaved local id and send non-owned rows to the dummy
        # row (``dcp_size == 1`` is the identity, everything owned).
        self.comp_block_idx.copy_(torch.where(self.comp_valid, blk, dummy_idx))
        owned = self.comp_valid & pool.csa_block_is_local(blk)
        local_kv = pool.csa_block_to_local(blk)
        self.comp_block_kv.copy_(
            torch.where(owned, local_kv, torch.full_like(blk, dummy_kv))
        )

    def update_prefill(
        self,
        forward_batch,
        req_to_token: torch.Tensor,
        positions: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        ratio: int,
    ) -> None:
        """In-place refresh for a prefill / extend batch.

        Reuses every ``[B]`` buffer the graph path already has
        (``seq_lens`` / ``reqs`` / ``lens`` / ``cu_seqlens`` / ``start_pos`` /
        ``cycle_table`` / ``*_clean``) and the same compressor row->slot grid.
        The variable-length per-request gathers are stored as lists on this
        object so each CSA layer only touches its own cache.
        """
        bs = self.bs
        device = self.seq_lens.device

        # Host mirrors first: the scheduler keeps CPU copies, so this is a
        # plain host read instead of a D2H sync.
        rp_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
        reqs = (
            rp_cpu.tolist()
            if rp_cpu is not None
            else forward_batch.req_pool_indices.tolist()
        )
        seq_lens_cpu = forward_batch.seq_lens_cpu
        seq_lens = (
            seq_lens_cpu.tolist()
            if seq_lens_cpu is not None
            else forward_batch.seq_lens.tolist()
        )
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
        lens = list(lens)
        # A MIXED (chunked-prefill) batch lists the extend rows first and
        # appends the running decode rows, one token each.
        if len(lens) < bs:
            lens += [1] * (bs - len(lens))

        self.reqs_list = reqs
        self.seq_lens_list = seq_lens
        self.lens_list = lens
        self.reqs.copy_(torch.tensor(reqs, dtype=torch.int64, device=device))
        self.seq_lens.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=device))
        self.lens.copy_(torch.tensor(lens, dtype=torch.int32, device=device))
        self.cu_seqlens[0] = 0
        self.cu_seqlens[1:].copy_(self.lens.cumsum(0))
        self.start_pos.copy_(self.seq_lens - self.lens)
        # MXFP8 MQA request index of each query row.  ``block_table_real`` (built
        # below) packs the *ghost-dropped* requests into rows ``0..B_real-1``, so
        # ``row_request`` must be that same dense id, not the raw request index:
        # a ghost (zero-length) request owns no row, and a real request's dense
        # id is its rank among the real requests.  ``self.lens`` maps each dense
        # id back to its query rows.  Ghosts contribute zero rows, so their
        # ``-1`` never lands; trailing unused rows default to 0 (never read,
        # ``visible == 0``).
        n_rows = positions.shape[0]
        if self.row_request.numel() != n_rows:
            self.row_request = torch.empty(
                n_rows, dtype=torch.int32, device=device
            )
        dense = [-1] * bs
        real_id = 0
        for i, (total_len, length) in enumerate(zip(seq_lens, lens)):
            if length > 0 and total_len > 0:
                dense[i] = real_id
                real_id += 1
        self.row_request.fill_(0)
        self.row_request[:n_rows].copy_(
            torch.repeat_interleave(
                torch.tensor(dense, dtype=torch.int32, device=device),
                self.lens.to(torch.int64),
            )[:n_rows]
        )
        max_new = max(
            ((length + ratio - 1) // ratio for length in lens), default=0
        )
        self._ensure_comp_grid(max_new)
        self.has_ghost = any(
            length == 0 or total_len == 0
            for total_len, length in zip(seq_lens, lens)
        ) or sum(lens) != positions.shape[0]

        # Ghost-cleaned compressor inputs (same as the graph update).
        ghost = self.start_pos < 0
        self.seqused_clean.copy_(
            torch.where(ghost, torch.zeros_like(self.lens), self.lens)
        )
        self.start_pos_clean.copy_(
            torch.where(ghost, torch.zeros_like(self.start_pos), self.start_pos)
        )
        self.cycle_table.copy_(self.reqs.to(torch.int32))
        self.indexer_key_lens.copy_(
            ((positions + 1) // ratio).clamp(max=self.max_nblk).to(torch.int32)
        )

        # Compressor row -> block-end slot grid (identical formula to update()).
        # Prefill's T is variable, so the operator's row count and the derived
        # row->slot buffers are (re)allocated when it changes.
        T = positions.shape[0]
        num_comp_rows = min(T, T // ratio + bs)
        if self.num_comp_rows != num_comp_rows:
            self.num_comp_rows = num_comp_rows
            self.row_to_slot = torch.full(
                (num_comp_rows,), -1, dtype=torch.int64, device=device
            )
            self.scatter_scratch = torch.empty(
                num_comp_rows + 1, dtype=torch.int64, device=device
            )
            self.comp_valid = torch.empty(
                num_comp_rows, dtype=torch.bool, device=device
            )
            self.comp_block_kv = torch.empty(
                num_comp_rows, dtype=torch.int64, device=device
            )
            self.comp_block_idx = torch.empty(
                num_comp_rows, dtype=torch.int64, device=device
            )
        self.comp_b_start.copy_(self.start_pos_clean // ratio)
        self.comp_nblk.copy_(
            (self.start_pos_clean + self.seqused_clean) // ratio
            - self.comp_b_start
        )
        self.comp_offsets.copy_(torch.cumsum(self.comp_nblk, dim=0) - self.comp_nblk)
        self.comp_row_idx.copy_(
            self.comp_offsets[:, None] + self.i_new[None, :]
        )
        self.comp_valid_g.copy_(self.i_new[None, :] < self.comp_nblk[:, None])
        self.comp_block_end.copy_(
            (self.comp_b_start[:, None] + self.i_new[None, :] + 1) * ratio - 1
        )
        self.comp_slots_new.copy_(
            req_to_token[
                self.reqs[:, None].expand(bs, self.max_new),
                self.comp_block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]
        )
        comp_row_flat = self.comp_row_idx.view(-1)
        comp_slot_flat = self.comp_slots_new.view(-1)
        # Scatter the [B, max_new] grid into [num_comp_rows]; invalid cells and
        # cells past the operator's row count go to the spare lane.
        self.scatter_scratch.fill_(-1)
        flat_row = torch.where(
            self.comp_valid_g.reshape(-1) & (comp_row_flat < self.num_comp_rows),
            comp_row_flat,
            self.num_comp_rows,
        )
        self.scatter_scratch.scatter_(0, flat_row, comp_slot_flat)
        self.row_to_slot.copy_(self.scatter_scratch[: self.num_comp_rows])
        self.comp_valid.copy_(self.row_to_slot >= 0)
        blk = self.row_to_slot // ratio
        dummy_kv = pool.csa_comp_kv[0].shape[0] - 1
        dummy_idx = pool.csa_idx_comp_kv[0].shape[0] - 1
        self.comp_block_kv.copy_(torch.where(self.comp_valid, blk, dummy_kv))
        self.comp_block_idx.copy_(torch.where(self.comp_valid, blk, dummy_idx))

        # Per-request compressed block ids / indexer page tables.  These depend
        # only on req_to_token / reqs / seq_lens, so every CSA layer shares them.
        req_comp_slots = [None] * bs
        req_block_ids = [None] * bs
        req_pages = [None] * bs
        req_nblk = [0] * bs
        for req_i, (rp, total_len, length) in enumerate(zip(reqs, seq_lens, lens)):
            if length == 0 or total_len == 0:
                continue
            nblk = total_len // ratio
            req_nblk[req_i] = nblk
            if nblk > 0:
                b = torch.arange(nblk, device=device)
                block_end = ((b + 1) * ratio - 1).long()
                comp_slots = req_to_token[rp, block_end].to(torch.long)
                req_comp_slots[req_i] = comp_slots
                req_block_ids[req_i] = (comp_slots // ratio).to(torch.int32)
                req_pages[req_i] = pool.indexer_page_table(
                    comp_slots,
                    check_align=True,
                    block_ids=req_block_ids[req_i],
                )
            else:
                req_comp_slots[req_i] = torch.empty(
                    0, dtype=torch.long, device=device
                )
                req_block_ids[req_i] = torch.empty(
                    0, dtype=torch.int32, device=device
                )
                req_pages[req_i] = torch.empty(
                    0, dtype=torch.int32, device=device
                )
        self.req_comp_slots = req_comp_slots
        self.req_block_ids = req_block_ids
        self.req_pages = req_pages
        self.req_nblk = req_nblk

        # Batched-indexer inputs: the real (non-ghost) requests only.
        real_pages = []
        real_counts = []
        real_lens = []
        for req_i, (total_len, length) in enumerate(zip(seq_lens, lens)):
            if length == 0 or total_len == 0:
                continue
            real_pages.append(req_pages[req_i])
            real_counts.append(req_nblk[req_i])
            real_lens.append(length)
        self.real_pages = real_pages
        self.real_counts = real_counts
        self.real_lens = real_lens
        self.total_real = sum(real_lens)

        # Request-level page table for the MXFP8 MQA operator: ghost-dropped
        # requests packed densely and right-padded to the widest request's page
        # count.  ``row_request`` (a running id over these packed requests)
        # indexes this table, so its rows must stay in the same ghost-dropped
        # order.  Padded columns are 0 (a valid page that ``visible`` never
        # reaches), so the operator never reads them.
        if real_pages:
            # One ``pad_sequence`` right-pads every request to the widest page
            # count with ``0`` (a valid, never-read page), replacing a per-request
            # Python copy loop (B device copies -> 1 op).  A zero-page request
            # (nblk == 0) becomes an all-padding row, which ``visible == 0``
            # never reads.
            self.block_table_real = torch.nn.utils.rnn.pad_sequence(
                real_pages, batch_first=True, padding_value=0
            ).to(torch.int32)
        else:
            self.block_table_real = torch.zeros(
                (0, 0), dtype=torch.int32, device=device
            )

        # Prefill raw-window indices.  The per-query window is built from the
        # current chunk's projection, so only the (layer-independent) index and
        # mask tensors live here; the layer supplies ``raw_chunk`` / ``ring_raw``.
        width = self.raw_width
        ring_size = pool.csa_ring_size
        j = torch.arange(width, device=device)
        raw_prefill = [None] * bs
        offset = 0
        for req_i, (total_len, length) in enumerate(zip(seq_lens, lens)):
            if length == 0 or total_len == 0:
                continue
            prefix_len = total_len - length
            num_q = length
            r = (prefix_len + 1) % ratio
            blk_idx = (torch.arange(num_q, device=device) + r) // ratio
            b_min = (prefix_len + 1) // ratio
            num_b = (r + num_q - 1) // ratio + 1
            b_vals = b_min + torch.arange(num_b, device=device)
            raw_start_b = torch.where(
                b_vals == 0,
                torch.zeros_like(b_vals),
                ratio * (b_vals - 1),
            )
            abs_b = raw_start_b[:, None] + j[None, :]
            in_chunk = abs_b >= prefix_len
            chunk_local = (offset + (abs_b - prefix_len)).clamp(
                min=0, max=positions.shape[0] - 1
            )
            ring_idx = abs_b % ring_size
            abs_idx = raw_start_b[blk_idx][:, None] + j[None, :]
            visible = abs_idx <= positions[offset : offset + num_q][:, None]
            local = blk_idx[:, None] * width + j[None, :]
            raw_idx = torch.where(
                visible, local, torch.full_like(local, -1)
            ).long()
            raw_prefill[req_i] = _RawWindowIndex(
                chunk_local=chunk_local,
                ring_idx=ring_idx,
                in_chunk=in_chunk,
                raw_idx=raw_idx,
                num_b=num_b,
            )
            offset += num_q
        self.raw_prefill = raw_prefill

        # ---- SFA / batched-indexer per-forward inputs (layer independent) --
        # These depend only on the batch, so build them once here instead of
        # once per CSA layer (``run_sfa`` / ``forward_npu_batched``).
        real_idx = [
            i
            for i, (total_len, length) in enumerate(zip(seq_lens, lens))
            if length != 0 and total_len != 0
        ]
        nreal = len(real_idx)
        if nreal:
            # Slice the device ``lens`` buffer rather than re-uploading the
            # host list: no synchronous H2D per forward.
            real_mask = (self.lens > 0) & (self.seq_lens > 0)
            self.sfa_lens_t = self.lens[real_mask].to(torch.int32)
            self.sfa_cu_seqlens = torch.zeros(
                nreal + 1, dtype=torch.int32, device=device
            )
            self.sfa_cu_seqlens[1:] = self.sfa_lens_t.cumsum(0)
            # ``repeat_interleave`` reduces ``lens`` and reads the total back
            # to the host to size its output (``aten::sum`` + ``aten::item``
            # D2H); ``searchsorted`` maps every row to its request on device
            # with the total already known from the host list.
            total_real = sum(real_lens)
            self.sfa_req_indices = (
                torch.searchsorted(
                    self.sfa_cu_seqlens,
                    torch.arange(total_real, dtype=torch.int32, device=device),
                    right=True,
                ) - 1
            ).to(torch.int32)
        else:
            self.sfa_lens_t = torch.empty(0, dtype=torch.int32, device=device)
            self.sfa_cu_seqlens = torch.zeros(1, dtype=torch.int32, device=device)
            self.sfa_req_indices = torch.empty(
                0, dtype=torch.int32, device=device
            )

        # Hoist the layer-independent SFA index tensors.  Building them inside
        # ``run_sfa`` would repeat a cat/pad (raw_idx) and a block-table fill
        # once per CSA layer; ``comp_idx`` stays per layer because the indexer
        # output is layer dependent.
        raw_rows_max = max(
            (raw_prefill[i].num_b * width for i in real_idx), default=0
        )
        raw_rows_max = max(raw_rows_max, 1)
        if nreal:
            local_rows = []
            flat_rows = []
            for req_pos, req_i in enumerate(real_idx):
                t = raw_prefill[req_i].raw_idx.to(torch.int32)
                local_rows.append(t)
                shift = req_pos * raw_rows_max
                flat_rows.append(torch.where(t >= 0, t + shift, t))
            self.sfa_raw_idx_local = torch.cat(local_rows, dim=0)
            self.sfa_raw_idx_flat = torch.cat(flat_rows, dim=0)
            max_blocks = max((req_nblk[i] for i in real_idx), default=0)
            max_blocks = max(max_blocks, 1)
            blk = torch.zeros(
                (nreal, max_blocks), dtype=torch.int32, device=device
            )
            for req_pos, req_i in enumerate(real_idx):
                ids = req_block_ids[req_i]
                if ids.numel():
                    blk[req_pos, : ids.numel()] = ids
            self.sfa_block_table = blk
        else:
            self.sfa_raw_idx_local = torch.empty(
                (0, width), dtype=torch.int32, device=device
            )
            self.sfa_raw_idx_flat = torch.empty(
                (0, width), dtype=torch.int32, device=device
            )
            self.sfa_block_table = torch.empty(
                (0, 1), dtype=torch.int32, device=device
            )
        self.sfa_bufs = {}
        # Built lazily by ``_select_extend`` on the first layer that
        # needs it, so an eager/opentile indexer never pays for it.
        self.indexer_buckets = None

    def _build_indexer_buckets(
        self,
        req_pages,
        req_nblk,
        lens,
        seq_lens,
        positions,
        device,
        bucket_size: int = _INDEXER_BUCKET_SIZE,
    ) -> list:
        """Layer-independent bucket plan for ``forward_npu_batched``.

        The page table / causal key length / row gather depend only on the
        batch, so build them once per forward instead of once per CSA layer.
        """
        real = [
            i
            for i, (total_len, length) in enumerate(zip(seq_lens, lens))
            if length != 0 and total_len != 0
        ]
        if not real:
            return []
        starts = []
        off = 0
        for i in real:
            starts.append(off)
            off += lens[i]
        pos = positions[:off]
        order = sorted(
            range(len(real)), key=lambda k: req_pages[real[k]].shape[0]
        )
        buckets = []
        for b0 in range(0, len(order), bucket_size):
            bucket = order[b0 : b0 + bucket_size]
            page_max = max(req_pages[real[k]].shape[0] for k in bucket)
            nblk_max = max(req_nblk[real[k]] for k in bucket)
            if page_max == 0 or nblk_max == 0:
                continue
            rows = []
            row_idx = []
            key_lens = []
            for k in bucket:
                i = real[k]
                L = lens[i]
                bt = req_pages[i]
                p_i = bt.shape[0]
                if p_i < page_max:
                    bt = torch.cat([bt, bt.new_zeros(page_max - p_i)])
                rows.append(bt.unsqueeze(0).expand(L, page_max))
                row_idx.append(
                    torch.arange(starts[k], starts[k] + L, device=device)
                )
                pos_i = pos[starts[k] : starts[k] + L]
                key_lens.append(
                    ((pos_i + 1) // self.ratio)
                    .clamp(max=req_nblk[i])
                    .to(torch.int32)
                )
            flat = torch.cat(rows, dim=0).contiguous()
            ridx = torch.cat(row_idx)
            kl = torch.cat(key_lens)
            buckets.append(
                {
                    "flat_block_table": flat,
                    "row_idx": ridx,
                    "key_lens": kl,
                    "cu_seqlens_q": torch.arange(
                        1, ridx.numel() + 1, dtype=torch.int32, device=device
                    ),
                    "nblk_max": nblk_max,
                }
            )
        return buckets


class _RawWindowIndex:
    """Layer-independent index tensors for one request's prefill raw window."""

    __slots__ = ("chunk_local", "ring_idx", "in_chunk", "raw_idx", "num_b")

    def __init__(self, chunk_local, ring_idx, in_chunk, raw_idx, num_b):
        self.chunk_local = chunk_local
        self.ring_idx = ring_idx
        self.in_chunk = in_chunk
        self.raw_idx = raw_idx
        self.num_b = num_b


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CsaLayerInputs:
    """Inputs shared by the compressor and indexer for one layer."""

    hidden_states: torch.Tensor
    q_lora: torch.Tensor
    positions: torch.Tensor


class GlmCsaAttnBackend(AttentionBackend):
    """Compressed sparse attention for the full-attention layers of GLM-CSA."""

    # Eager batches can use CPU lengths. Captured CSA kernels read device
    # metadata refreshed by init_forward_metadata_in_graph.
    needs_cpu_seq_lens = True
    needs_npu_graph_seq_len_update = False

    def __init__(self, runner: ModelRunner):
        super().__init__()
        pool = runner.token_to_kv_pool
        if not isinstance(pool, GlmCsaTokenToKVPool):
            raise TypeError(
                f"GLM-CSA needs a GlmCsaTokenToKVPool, got {type(pool).__name__}"
            )
        self.token_to_kv_pool = pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.kv_cache_dtype = runner.kv_cache_dtype

        config = runner.model_config.hf_text_config
        self._csa_ratio = int(getattr(config, "compress_ratio", 2))
        self._csa_raw_width = 2 * self._csa_ratio - 1
        self._csa_max_nblk_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
        )
        self._req_to_token = self.req_to_token_pool.req_to_token
        self._max_context_blocks = self._req_to_token.shape[1] // self._csa_ratio
        self._max_graph_blocks = min(self._max_context_blocks, self._csa_max_nblk_cap)

        self._graph_metadata_cache: dict[tuple[int, int], GlmCsaMetadata] = {}
        self._prefill_metadata: Optional[GlmCsaMetadata] = None

    def _graph_block_count(self, req_to_token: torch.Tensor) -> int:
        if req_to_token is self._req_to_token:
            return self._max_graph_blocks
        return min(req_to_token.shape[1] // self._csa_ratio, self._csa_max_nblk_cap)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        """CSA metadata is allocated per capture shape in the in-graph hook."""

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 0

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ) -> None:
        """Target verify reads the staged sequence lengths and positions."""

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        """Prepare per-batch metadata for an uncaptured forward."""
        self._prepare_csa_metadata(forward_batch)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        """Refresh CSA metadata using the current requests and token positions.

        Some pre-planned NPU replays stage their inputs without calling the
        out-of-graph hook again. The captured update reads those live inputs.
        """
        self._prepare_csa_metadata(forward_batch)

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        csa_inputs: CsaLayerInputs,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(q, layer, forward_batch, csa_inputs)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        csa_inputs: CsaLayerInputs,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(q, layer, forward_batch, csa_inputs)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        csa_inputs: CsaLayerInputs,
        **kwargs,
    ) -> torch.Tensor:
        return self._forward(q, layer, forward_batch, csa_inputs)

    def _forward(
        self,
        q: torch.Tensor,
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        csa_inputs: CsaLayerInputs,
    ) -> torch.Tensor:
        """Run the CSA chain or prefill path for this batch."""
        pool = get_token_to_kv_pool()
        assert isinstance(pool, GlmCsaTokenToKVPool), (
            f"GLM-CSA requires the GlmCsaTokenToKVPool; got {type(pool).__name__}"
        )
        if self._is_chain_mode(forward_batch.forward_mode):
            return self._forward_chain(q, layer, forward_batch, csa_inputs, pool)
        return self._forward_prefill(q, layer, forward_batch, csa_inputs, pool)

    def _prepare_csa_metadata(self, forward_batch: ForwardBatch) -> None:
        # Use the scalar token positions; CSA's raw window is not indexed by
        # the three separate mRoPE coordinate arrays.
        positions = forward_batch.positions
        if positions.dim() > 1:
            positions = positions.reshape(-1)

        mode = forward_batch.forward_mode
        if self._is_chain_mode(mode):
            if self._uses_decode_graph(forward_batch):
                self._prepare_chain(forward_batch, positions)
        elif mode.is_extend():
            self._prefill_metadata = self._build_extend_metadata(
                forward_batch, positions
            )

    @staticmethod
    def _is_chain_mode(mode: ForwardMode) -> bool:
        return mode.is_decode() or mode.is_target_verify()

    def _uses_decode_graph(self, forward_batch: ForwardBatch) -> bool:
        return getattr(
            forward_batch, "can_run_decode_cuda_graph", False
        ) and self._is_chain_mode(forward_batch.forward_mode)

    @staticmethod
    def _chain_geometry(forward_batch: ForwardBatch) -> Optional[tuple[int, int]]:
        """Return request count and fixed query width for decode or verify."""
        dn = 1
        if forward_batch.forward_mode.is_target_verify():
            spec_info = forward_batch.spec_info
            if spec_info is None or (dn := int(spec_info.draft_token_num)) <= 0:
                return None
        return forward_batch.batch_size, dn

    def _build_chain_metadata(
        self,
        bs: int,
        dn: int,
        max_blocks: int,
        device: torch.device,
    ) -> GlmCsaMetadata:
        return GlmCsaMetadata(
            bs,
            dn,
            max_blocks,
            self._csa_raw_width,
            self._csa_ratio,
            device,
        )

    def _prepare_chain(
        self, forward_batch: ForwardBatch, positions: torch.Tensor
    ) -> None:
        shape = self._chain_geometry(forward_batch)
        if shape is None:
            return

        req_to_token = get_req_to_token_pool().req_to_token
        pool = get_token_to_kv_pool()
        device = forward_batch.seq_lens.device
        max_blocks = self._graph_block_count(req_to_token)
        meta = self._graph_metadata_cache.get(shape)
        if (
            meta is None
            or meta.max_nblk != max_blocks
            or meta.seq_lens.device != device
        ):
            bs, dn = shape
            meta = self._build_chain_metadata(bs, dn, max_blocks, device)
            self._graph_metadata_cache[shape] = meta
        meta.update(
            forward_batch,
            req_to_token,
            positions,
            pool,
            self._csa_ratio,
            forward_batch.forward_mode.is_target_verify(),
        )

    def _get_graph_metadata(self, bs: int, dn: int) -> Optional[GlmCsaMetadata]:
        return self._graph_metadata_cache.get((bs, dn))

    def _build_extend_metadata(
        self, forward_batch: ForwardBatch, positions: torch.Tensor
    ) -> GlmCsaMetadata:
        """Build/refresh the variable-length prefill metadata.

        Runs once per forward from the eager ``init_forward_metadata`` entry
        (prefill does not use the decode graph capture path), so the host-side
        reads in :meth:`GlmCsaMetadata.update_prefill` are safe.
        """
        device = forward_batch.seq_lens.device
        ratio = self._csa_ratio
        raw_width = self._csa_raw_width
        req_to_token = get_req_to_token_pool().req_to_token
        max_nblk = (
            self._max_context_blocks
            if req_to_token is self._req_to_token
            else req_to_token.shape[1] // ratio
        )
        pool = get_token_to_kv_pool()
        bs = forward_batch.batch_size
        T = positions.shape[0]
        meta = self._prefill_metadata
        if (
            meta is None
            or not meta.is_prefill
            or meta.bs != bs
            or meta.T != T
            or meta.max_nblk != max_nblk
            or meta.raw_width != raw_width
        ):
            meta = GlmCsaMetadata(
                bs,
                1,
                max_nblk,
                raw_width,
                ratio,
                device,
                T=T,
                is_prefill=True,
            )
        meta.update_prefill(forward_batch, req_to_token, positions, pool, ratio)
        return meta

    # ------------------------------------------------------------------
    # raw-window gathers (eager path)
    # ------------------------------------------------------------------
    @staticmethod
    def _write_raw_packed(
        layer,
        pool: GlmCsaTokenToKVPool,
        req_pool_idx: torch.Tensor,
        positions: torch.Tensor,
        valid: torch.Tensor,
        write_loc: torch.Tensor = None,
        raw_loc: torch.Tensor = None,
    ) -> None:
        """Refresh the persistent packed raw ring for ``positions`` (MXFP8).

        Scheme A: after the compressor has published this forward's ``wkv``
        rows into the fp32 ring, normalise and pack the raw half into the
        packed raw ring, so the SFA operator reads packed rows directly instead
        of re-deriving them each forward.  No-op on the bf16 path.

        ``write_loc`` is the pre-resolved packed-ring write address (layer
        independent, built once per forward by :class:`GlmCsaMetadata`):
        valid lanes point at the real ring slot, invalid lanes at the scratch
        row.  When supplied, :meth:`write_csa_raw_packed` skips its per-layer
        ``torch.where`` redirect.

        ``raw_loc`` is the pre-resolved fp32 ring address (layer independent).
        When supplied, the raw-window half is gathered directly (no
        ``torch.where`` / ``zeros_like`` mask, no ``Slice`` of the full state
        row) via :meth:`get_csa_raw_window_unmasked` + :meth:`norm_window`:
        invalid lanes are discarded by the write redirect anyway, so masking
        them would only pay for a ``ZerosLike`` + ``SelectV2`` whose result is
        thrown away.
        """
        if not pool.csa_kv_mxfp8:
            return
        if raw_loc is not None:
            # Graph path: half-row gather on the pre-resolved ring address,
            # then normalise -- skips the full-row gather + Slice + mask.
            half = layer.compressor.head_dim
            raw = layer.compressor.norm_window(
                pool.get_csa_raw_window_unmasked(
                    layer.layer_id, raw_loc, half, half
                )
            )                                                      # [..., D] bf16
        else:
            # Eager path: full-row gather + mask + Slice + normalise.
            raw_full = pool.get_csa_raw_unmasked(
                layer.layer_id, req_pool_idx, positions
            )                                                      # [..., 2*coff*D]
            raw = layer.compressor.raw_window(raw_full)            # [..., D] bf16
        pool.write_csa_raw_packed(
            layer.layer_id, req_pool_idx, positions, raw, valid, write_loc
        )

    @staticmethod
    def raw_window_by_query(
        layer,
        pool,
        req_pool_idx: torch.Tensor,
        positions: torch.Tensor,
    ):
        """Gather each query's own raw window from the per-request ring.

        Returns ``(raw_kv_full, raw_idx)`` where ``raw_kv_full`` is
        ``[L * raw_width, 2*coff*D]`` and ``raw_idx`` is ``[L, raw_width]`` of
        local indices into it (-1 where the lane is invisible).
        """
        ratio = layer.compress_ratio
        width = layer.raw_width
        j = torch.arange(width, device=positions.device)
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        abs_idx = raw_start[:, None] + j[None, :]                 # [L, W]
        visible = abs_idx <= positions[:, None]                   # [L, W]
        # Accept either a python int (eager per-request loop) or a tensor.
        if not torch.is_tensor(req_pool_idx):
            req_pool_idx = torch.full(
                (positions.shape[0],),
                int(req_pool_idx),
                dtype=torch.long,
                device=positions.device,
            )
        raw_kv_full = pool.get_csa_raw_by_pos(
            layer.layer_id,
            req_pool_idx[:, None].expand_as(abs_idx),
            abs_idx,
            visible,
        )                                                         # [L, W, 2*coff*D]
        raw_kv_full = raw_kv_full.reshape(
            positions.shape[0] * width, -1
        )                                                         # [L*W, 2*coff*D]
        # Each query owns a contiguous `width`-long slice of the gather.
        local = (
            torch.arange(positions.shape[0], device=positions.device)[:, None]
            * width
            + j[None, :]
        )
        raw_idx = torch.where(
            visible, local, torch.full_like(local, -1)
        ).long()
        return raw_kv_full, raw_idx

    @staticmethod
    def raw_window_by_query_prefill(
        layer,
        positions: torch.Tensor,
        start_pos: int,
        chunk_offset: int,
        raw_chunk: torch.Tensor,
        ring_raw: torch.Tensor,
        index=None,
    ):
        """Prefill raw window built from the current chunk's projection.

        The per-request ring only keeps ``ring_size`` recent tokens, so a
        prefill chunk longer than the ring overwrites the rows earlier queries
        still need.  Build each query's window from the chunk's own ``wkv``
        projection instead, and fall back to the ring snapshot (taken before
        the compressor wrote this chunk) for the few prefix positions the
        first queries still look at.

        ``raw_chunk``: ``[T_chunk, D]`` normalised raw projection for the whole
        packed chunk; this request occupies ``[chunk_offset, chunk_offset+L)``
        and absolute positions ``[start_pos, start_pos+L)``.
        ``ring_raw``:  ``[ring_size, D]`` normalised ring snapshot for this
        request, holding the prefix tail.
        """
        ratio = layer.compress_ratio
        width = layer.raw_width
        device = positions.device

        # ``index`` is the layer-independent index/mask set that
        # ``GlmCsaMetadata.update_prefill`` built once per forward; only the
        # two layer-dependent gathers and the select remain here.
        if index is not None:
            chunk_vals = raw_chunk[index.chunk_local]                 # [num_b, W, D]
            ring_vals = ring_raw[index.ring_idx]                      # [num_b, W, D]
            vals = torch.where(
                index.in_chunk.unsqueeze(-1), chunk_vals, ring_vals
            )
            raw_kv = vals.reshape(index.num_b * width, -1)
            return raw_kv, index.raw_idx

        num_q = positions.shape[0]
        j = torch.arange(width, device=device)

        # Consecutive queries share most of their window: query ``p`` looks at
        # the compressed block ``(p + 1) // ratio``, and only every ``ratio``-th
        # query advances to a new block.  Materialise one window per distinct
        # block instead of one per query, then point every query at the block
        # rows it actually sees.  ``start_pos`` is a python int, so deriving the
        # block range costs no device sync.
        r = (start_pos + 1) % ratio
        blk_idx = (torch.arange(num_q, device=device) + r) // ratio   # [L]
        b_min = (start_pos + 1) // ratio
        num_b = (r + num_q - 1) // ratio + 1
        b_vals = b_min + torch.arange(num_b, device=device)           # [num_b]
        raw_start_b = torch.where(
            b_vals == 0,
            torch.zeros_like(b_vals),
            ratio * (b_vals - 1),
        )
        abs_b = raw_start_b[:, None] + j[None, :]                     # [num_b, W]

        in_chunk = abs_b >= start_pos
        chunk_local = (chunk_offset + (abs_b - start_pos)).clamp(
            min=0, max=raw_chunk.shape[0] - 1
        )
        chunk_vals = raw_chunk[chunk_local]                           # [num_b, W, D]
        ring_vals = ring_raw[abs_b % ring_raw.shape[0]]               # [num_b, W, D]
        vals = torch.where(in_chunk.unsqueeze(-1), chunk_vals, ring_vals)
        raw_kv = vals.reshape(num_b * width, -1)                      # [num_b*W, D]

        # Lanes past the causal cut are masked by ``raw_idx == -1`` in both
        # consumers (``attend`` and SFA), so they need no explicit zeroing.
        abs_idx = raw_start_b[blk_idx][:, None] + j[None, :]          # [L, W]
        visible = abs_idx <= positions[:, None]                       # [L, W]
        local = blk_idx[:, None] * width + j[None, :]
        raw_idx = torch.where(
            visible, local, torch.full_like(local, -1)
        ).long()
        return raw_kv, raw_idx

    # ------------------------------------------------------------------
    # torch sparse attention (eager + non-SFA path)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # fused compressor_v2 path
    # ------------------------------------------------------------------
    @staticmethod
    def compress_and_scatter(
        layer,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
        max_new_blocks: int,
        cycle_table: torch.Tensor = None,
        seqused_clean: torch.Tensor = None,
        start_pos_clean: torch.Tensor = None,
        comp_meta: GlmCsaMetadata = None,
    ) -> None:
        """Run the fused compressor for main + indexer and scatter the rows.

        ``state_cache`` is the per-request ring buffer (``cache_mode=2``): the
        operator writes per-token projections into each request's ring, where
        the raw window reads them back within the ring's recent window.

        The ``*_clean`` / ``cycle_table`` arguments are the layer-independent
        per-forward tensors that :class:`GlmCsaMetadata` builds once (see
        :meth:`GlmCsaMetadata.update`).  When omitted (eager path) they
        are computed here so the operator/scatter still gets the same inputs.
        ``comp_meta`` supplies the pre-resolved row map / block indices; without
        it the map is derived inline from the operator's output row count.
        """
        if _compressor_v2 is None:
            raise RuntimeError(
                "GLM-CSA needs the ops-transformer compressor_v2 operator; "
                "build/install cann_ops_transformer_glmcsa first"
            )
        ratio = layer.compress_ratio
        # DP attention pads every rank to the same batch shape, so padded rows
        # arrive as ghost requests: seq_len == 0 but one decode token, hence
        # ``start_pos == -1``.  They own no cache; zero their window so the
        # operator and the row->slot mapping skip them instead of writing at a
        # negative position.
        if start_pos_clean is None or seqused_clean is None:
            ghost = start_pos < 0
            seqused_clean = torch.where(
                ghost, torch.zeros_like(seqused), seqused
            )
            start_pos_clean = torch.where(
                ghost, torch.zeros_like(start_pos), start_pos
            )
        # cache_mode=2 (RING_BUFFER): the cycle table is simply the request
        # pool indices — one bank id per request.  The in-bank offset comes
        # from ``start_pos % ring_size`` inside the operator.
        if cycle_table is None:
            cycle_table = rp.to(torch.int32).contiguous()

        wkv, wgate = layer.compressor.op_weights()
        comp = _compressor_v2(
            x,
            wkv,
            wgate,
            pool.get_csa_state_view(layer.layer_id),
            ratio,
            ape=layer.compressor.ape,
            state_block_table=cycle_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused_clean,
            start_pos=start_pos_clean,
            coff=layer.compressor.coff,
            cache_mode=2,
        )
        comp = layer.compressor.norm(comp)

        iwkv, iwgate = layer.indexer.compressor.op_weights()
        idx_comp = _compressor_v2(
            x,
            iwkv,
            iwgate,
            pool.get_csa_idx_state_view(layer.layer_id),
            ratio,
            ape=layer.indexer.compressor.ape,
            state_block_table=cycle_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused_clean,
            start_pos=start_pos_clean,
            coff=layer.indexer.compressor.coff,
            cache_mode=2,
        )
        idx_comp = layer.indexer.compressor.norm(idx_comp)

        if comp_meta is not None:
            # Graph path: block indices are layer independent and already
            # resolved in the metadata (invalid rows -> dummy row).
            comp_block_kv = comp_meta.comp_block_kv
            comp_block_idx = comp_meta.comp_block_idx
        else:
            # Eager path: resolve block indices inline from the row map.
            row_to_slot = GlmCsaAttnBackend._row_to_slot(
                layer,
                req_to_token,
                rp,
                start_pos_clean,
                seqused_clean,
                max_new_blocks,
                comp.shape[0],
            )
            ratio = layer.compress_ratio
            i = pool.csa_index(layer.layer_id)
            valid = row_to_slot >= 0
            blk = row_to_slot // ratio
            dummy_kv = pool.csa_comp_kv[i].shape[0] - 1
            dummy_idx = pool.csa_idx_comp_kv[i].shape[0] - 1
            # Indexer keys go to the global id; the SFA comp cache is sharded
            # under DCP, so route the KV write to the local id and send
            # non-owned rows to the dummy row (``dcp_size == 1`` is identity).
            owned = valid & pool.csa_block_is_local(blk)
            local_kv = pool.csa_block_to_local(blk)
            comp_block_kv = torch.where(
                owned, local_kv, torch.full_like(blk, dummy_kv)
            )
            comp_block_idx = torch.where(
                valid, blk, torch.full_like(blk, dummy_idx)
            )
        GlmCsaAttnBackend._scatter_comp(
            layer, pool, comp, idx_comp, comp_block_kv, comp_block_idx
        )

    @staticmethod
    def _row_to_slot(
        layer,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        start_pos: torch.Tensor,
        seqused: torch.Tensor,
        max_new_blocks: int,
        num_rows: int,
    ) -> torch.Tensor:
        """Map each packed ``compressor_v2`` output row to its block-end slot.

        The TH output packs completed blocks request-major.  Rows that do not
        complete a block (or the operator's padding rows) map to -1.

        Eager / standalone fallback only: the graph path resolves the whole map
        in :meth:`GlmCsaMetadata.update`, where ``num_rows`` is a
        capture-time constant.
        """
        ratio = layer.compress_ratio
        b_start = start_pos // ratio
        nblk = (start_pos + seqused) // ratio - b_start
        offsets = torch.cumsum(nblk, dim=0) - nblk
        i = torch.arange(max_new_blocks, device=start_pos.device)
        row_idx = offsets[:, None] + i[None, :]
        valid = i[None, :] < nblk[:, None]
        block_end = (b_start[:, None] + i[None, :] + 1) * ratio - 1
        # Flatten to a 1-D gather: a 2-D ``req_to_token[rp[:, None], block_end]``
        # broadcasts a [B, 1] index against [B, N].  aclnn's AI Core Index
        # kernel only handles equal-shape indices and falls back to the AI CPU
        # kernel for the broadcast case (~2 us -> ~100-300 us per call).
        ctx = req_to_token.shape[1]
        lin = (
            rp.to(torch.long)[:, None] * ctx
            + block_end.clamp(min=0, max=ctx - 1)
        ).reshape(-1)
        slots = req_to_token.view(-1).gather(0, lin).view(block_end.shape)
        out = torch.full(
            (num_rows + 1,), -1, dtype=torch.long, device=start_pos.device
        )
        flat_row = torch.where(
            valid, row_idx, torch.full_like(row_idx, num_rows)
        ).reshape(-1).long()
        flat_slot = torch.where(
            valid, slots, torch.full_like(slots, -1)
        ).reshape(-1).long()
        out.scatter_(0, flat_row, flat_slot)
        return out[:num_rows]

    @staticmethod
    def _scatter_comp(
        layer,
        pool: GlmCsaTokenToKVPool,
        comp: torch.Tensor,
        idx_comp: torch.Tensor,
        comp_block_kv: torch.Tensor,
        comp_block_idx: torch.Tensor,
    ) -> None:
        """Write this layer's compressed rows into the comp cache.

        ``comp_block_kv`` / ``comp_block_idx`` are the block indices for each
        compressor output row, with invalid rows (operator padding, ghost
        requests, cells past the operator's row count) already redirected to
        the pool's dummy row.  The writes are unguarded on purpose: whatever
        the operator left in those rows lands only in the dummy row, which no
        request can address, so masking it with
        ``torch.where(... , torch.zeros_like(...))`` would cost a
        ``ZerosLike`` plus a ``SelectV2`` per write for nothing.

        Graph path: ``comp_block_kv`` / ``comp_block_idx`` come from the
        metadata (resolved once per forward in
        :meth:`GlmCsaMetadata.update`).  Eager path: resolved inline in
        :meth:`compress_and_scatter` from ``_row_to_slot``'s output.
        """
        i = pool.csa_index(layer.layer_id)
        # Pack the compressed rows for the MXFP8 cache before the write (the
        # dummy rows receive whatever the operator left, harmless: unreachable).
        if pool.csa_kv_mxfp8:
            comp = mx_quant_rows(comp, pool.csa_mx_block)
        pool.csa_comp_kv[i].index_put_((comp_block_kv,), comp)
        idx_cache = pool.csa_idx_comp_kv[i]
        if pool.csa_indexer_p128:
            # MXFP8 132B-row: quantize each block to one packed
            # ``[128B payload | 4B scales]`` uint8 row and write it at its block
            # id (plain block-indexed write -- one block per cache row, no
            # interleaving).  Dummy rows (from ``comp_block_idx``) receive
            # quantized garbage the operator never reads.
            idx_cache.index_put_(
                (comp_block_idx,), mx_quant_rows(idx_comp, pool.csa_mx_block)
            )
        else:
            idx_cache.index_put_((comp_block_idx,), idx_comp)

    @staticmethod
    def _mxfp8_scratch(meta, block_table: torch.Tensor, rows: int):
        """Capture-fixed ``(workspace, logits_out)`` for the MXFP8 scorer.

        The tilelang scorer writes into a reusable workspace and a ``[rows,
        pitch]`` fp32 logits buffer.  Both must keep the same address across
        graph capture and replay, so they are cached on the (per-forward) metadata
        and only reallocated when the batch size or page width changes.
        """
        from sglang.kernels.ops.attention.csa.glm_csa_indexer_ops import (
            alloc_mxfp8_paged_workspace,
            mxfp8_logits_pitch,
        )

        page_width = int(block_table.shape[1])
        # Key on the full block-table extent (rows * page_width), not page_width
        # alone: the workspace is sized from ``block_table.numel()`` (pages), so
        # two batches with the same page width but a different request count
        # must not share one.
        key = (rows, page_width, block_table.numel(), block_table.device)
        if meta.mxfp8_scratch_key != key or meta.mxfp8_workspace is None:
            meta.mxfp8_workspace = alloc_mxfp8_paged_workspace(block_table, rows)
            pitch = mxfp8_logits_pitch(page_width * 128)
            meta.mxfp8_logits = torch.empty(
                (rows, pitch), dtype=torch.float32, device=block_table.device
            )
            meta.mxfp8_scratch_key = key
        return meta.mxfp8_workspace, meta.mxfp8_logits

    # ------------------------------------------------------------------
    # graph-safe decode / target-verify path
    # ------------------------------------------------------------------
    def _forward_chain(
        self,
        q: torch.Tensor,
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
    ) -> torch.Tensor:
        """Run decode or target verify on a fixed-width token chain."""
        dcp_decode = _dcp_decode_enabled(forward_batch)
        if dcp_decode:
            require_fused_dcp_decode()

        x, positions = csa_inputs.hidden_states, csa_inputs.positions
        if not self._uses_decode_graph(forward_batch):
            return self._forward_uncaptured(
                q, layer, csa_inputs, pool, forward_batch, dcp_decode=dcp_decode
            )

        shape = self._chain_geometry(forward_batch)
        assert shape is not None, "TARGET_VERIFY graph path needs draft_token_num > 0"
        B, dn = shape
        assert B * dn == x.shape[0], (B * dn, x.shape[0])

        device = x.device
        ratio = layer.compress_ratio
        req_to_token = get_req_to_token_pool().req_to_token
        # Decode lengths include the current token; verify lengths exclude
        # the draft window.
        is_verify = forward_batch.forward_mode.is_target_verify()

        meta = self._get_graph_metadata(B, dn)
        if meta is None:
            # Direct graph-safe calls can run without the framework hooks.
            meta = self._build_chain_metadata(
                B, dn, self._graph_block_count(req_to_token), device
            )
            meta.update(
                forward_batch, req_to_token, positions, pool, ratio, is_verify
            )

        # ------------------------------------------------------------------
        # 0. Decode DCP: issue the q all-gather on the side comm stream up
        #    front so it overlaps the compressor / raw-window / indexer work
        #    below; the SFA partial waits for it right before consuming q.
        # ------------------------------------------------------------------
        q_group_pre = None
        q_group_evt = None
        if dcp_decode:
            parallel = get_parallel()
            if parallel.dcp_size > 1:
                from sglang.srt.layers.dcp.comm import (
                    all_gather_dcp_async_start,
                )

                q_group_pre = torch.empty(
                    (q.shape[0], q.shape[1] * parallel.dcp_size, q.shape[2]),
                    dtype=q.dtype,
                    device=q.device,
                )
                q_group_evt = all_gather_dcp_async_start(
                    (q.contiguous(),), parallel.dcp_group, (q_group_pre,)
                )

        # ------------------------------------------------------------------
        # 1. Compressor (layer-dependent: writes this layer's state rows).
        #    Metadata (cu_seqlens / lens / start_pos / reqs / max_new), the
        #    ghost-cleaned inputs / cycle table and the row->slot grid are
        #    shared, so only the two operator calls and the writes remain.
        # ------------------------------------------------------------------
        self.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            meta.reqs,
            meta.cu_seqlens,
            meta.lens,
            meta.start_pos,
            meta.max_new,
            cycle_table=meta.cycle_table,
            seqused_clean=meta.seqused_clean,
            start_pos_clean=meta.start_pos_clean,
            comp_meta=meta,
        )

        # ------------------------------------------------------------------
        # 2. Raw window gather (layer-dependent: reads this layer's raw
        #    cache). The ring addresses / validity are shared, so the gather
        #    reads only the raw-window half of each state row.
        # ------------------------------------------------------------------
        # Refresh the persistent packed raw ring (no-op on the bf16 path).
        # The write address (invalid -> scratch row) and the fp32 ring address
        # are pre-resolved in the metadata, so the scatter skips its per-layer
        # ``torch.where`` and the raw-window gather is a half-row read (no
        # full-row gather + Slice + mask).
        self._write_raw_packed(
            layer,
            pool,
            meta.reqs_q[:, None],
            meta.raw_abs,
            meta.raw_valid,
            write_loc=meta.raw_packed_write_loc,
            raw_loc=meta.raw_loc,
        )
        if pool.csa_kv_mxfp8:
            # Read the packed rows the SFA operator consumes directly.  The
            # read address (invalid -> zero row) is pre-resolved in the
            # metadata, so the gather returns a zero payload for invalid lanes
            # without a per-layer ``torch.where`` / ``zeros_like`` mask.
            raw_kv = pool.get_csa_raw_packed_by_loc(
                layer.layer_id, meta.raw_packed_read_loc,
            )                                                      # [T, W, row] uint8
        else:
            # Non-mxfp8 graph path: gather the raw-window half on the
            # pre-resolved fp32 ring address (``raw_read_loc`` redirects
            # invalid lanes to ``csa_state``'s trailing zero row), then
            # normalise.  ``raw_read_loc`` is layer independent, so this drops
            # the per-layer ``torch.where`` + ``zeros_like`` mask that
            # ``get_csa_raw_window_by_loc`` would insert.
            half = layer.compressor.head_dim
            raw_kv = layer.compressor.norm_window(
                pool.get_csa_raw_window_unmasked(
                    layer.layer_id, meta.raw_read_loc, half, half
                )
            )                                                      # [T, W, D]

        # The indexer ranks the full history even when DCP shards SFA KV.
        comp_idx = self._select_chain(layer, csa_inputs, pool, meta)

        # ------------------------------------------------------------------
        # 4. SFA fused operator (layer-dependent: attention compute +
        #    this layer's comp_cache). Shared: cu_seqlens_q / req_indices /
        #    block_table_q / raw_idx.
        # ------------------------------------------------------------------
        if dcp_decode:
            out = self._dcp_decode_graph_attention(
                layer,
                q,
                raw_kv,
                meta.raw_idx,
                meta.csa_block_table_q,
                comp_idx,
                meta.cu_seqlens_q,
                meta.req_indices,
                pool,
                q_group_pre=q_group_pre,
                q_group_evt=q_group_evt,
            )
        else:
            comp_cache = pool.comp_cache_view(layer.layer_id).contiguous()
            op = fused_decode_op(comp_cache)
            out = op(
                q.contiguous(),                                    # [T,H,D]
                meta.cu_seqlens_q,                                 # [T+1]
                meta.req_indices,                                  # [T]
                raw_kv.contiguous(),                               # [T,W,D]
                comp_cache,                                       # [M,1,1,D]
                meta.csa_block_table_q,                            # [T,P]
                meta.raw_idx,                                      # [T,W]
                comp_idx,                                          # [T,K]
                float(layer.softmax_scale),
                _local_attn_sink(layer).to(torch.float32).reshape(-1).contiguous(),
            )                                                      # [T,H,D]

        # Zero DP-padded ghost requests (seq_len == 0) without host sync.
        # ``masked_fill_`` is a single in-place op; the previous
        # ``torch.where(ghost, zeros_like(out), out)`` cost a ``ZerosLike``
        # plus a ``SelectV2`` per layer for the same effect.  ``out`` is the
        # SFA operator's fresh output (no aliasing), so the in-place fill is
        # safe, and NaN-safe: masked positions are overwritten with 0
        # regardless of what the operator left there.
        out.masked_fill_(meta.ghost.unsqueeze(-1), 0)
        return out                                                 # [T,H,D]

    def _select_chain(
        self,
        layer: GlmCsaAttention,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
        metadata: GlmCsaMetadata,
    ) -> torch.Tensor:
        """Select request-relative blocks from the fixed-width chain tables."""
        key_view = pool.indexer_key_view(layer.layer_id)
        x, qr = csa_inputs.hidden_states, csa_inputs.q_lora
        if pool.csa_indexer_p128:
            workspace, logits_out = self._mxfp8_scratch(
                metadata, metadata.block_table, x.shape[0]
            )
            selected = layer.indexer.forward_npu_mxfp8(
                x=x,
                qr=qr,
                positions=csa_inputs.positions,
                fused_cache=key_view,
                block_table=metadata.block_table,
                row_request=metadata.row_request,
                ratio=layer.compress_ratio,
                visible=metadata.indexer_key_lens,
                workspace=workspace,
                logits_out=logits_out,
                mode="decode",
            )
            return selected.to(torch.int32)
        selected = layer.indexer.forward_npu(
            x=x,
            qr=qr,
            positions=csa_inputs.positions,
            key_view=key_view,
            block_table=metadata.block_table_q,
            num_blocks=metadata.max_nblk,
            ratio=layer.compress_ratio,
            key_lens=metadata.indexer_key_lens,
            cu_seqlens_q=metadata.indexer_cu_seqlens_q,
        )
        return selected.to(torch.int32)

    @staticmethod
    def _dcp_decode_graph_attention(
        layer,
        q: torch.Tensor,            # [T, h_local, D]
        raw_kv: torch.Tensor,       # [T, W, D]
        raw_idx: torch.Tensor,      # [T, W]
        block_table: torch.Tensor,  # [T, P] compressed block ids
        comp_idx: torch.Tensor,     # [T, K] indices into block_table
        cu_seqlens_q: torch.Tensor, # [T+1] int32
        req_indices: torch.Tensor,  # [T] int32
        pool: GlmCsaTokenToKVPool,
        q_group_pre=None,
        q_group_evt=None,
    ) -> torch.Tensor:
        """Graph-safe DCP decode attention.

        Reuses the batched compressor/raw/indexer metadata from
        :meth:`forward_graph`, then: gather q/sink across the DCP group, keep
        only this rank's compressed blocks, run a batched sink-free partial,
        and merge with one all-to-all (or AG+RS).  No host sync and every
        shape is fixed by capture-time constants.

        The indexer key cache is full under DCP, so ``comp_idx`` holds global
        block ids and the owner filter below maps them to this rank's local
        relative block ids.
        """
        parallel = get_parallel()
        dcp_size = parallel.dcp_size
        dcp_rank = parallel.dcp_rank
        dcp_group = parallel.dcp_group

        # Each rank computes every head of its DCP group on its own block
        # slice, so q/sink are gathered across the group first.  The q gather
        # was issued on the side comm stream at the top of ``forward_graph``;
        # wait for it here, right before the SFA partial consumes it.
        if q_group_pre is not None:
            from sglang.srt.layers.dcp.comm import all_gather_dcp_async_wait

            all_gather_dcp_async_wait(q_group_evt)
            q_group = q_group_pre                          # [T, H_group, D]
        else:
            q_group = dcp_group.all_gather(
                q.contiguous(), dim=1
            )                                              # [T, H_group, D]
        sink_group = _dcp_sink_group(layer, dcp_group)      # [H_group]

        # ``comp_idx`` holds global block ids (the indexer cache is full).
        # Keep the blocks this rank owns and map them to local relative ids
        # into ``block_table`` (the compacted local shard).  The owner check,
        # page-interleaved remap and ``-1`` mask are fused into one kernel.
        bpp = pool.csa_page_size // layer.compress_ratio
        comp_idx_local = remap_comp_indices_graph(
            comp_idx,
            block_table[:, :1].to(torch.long),
            bpp,
            dcp_size,
            dcp_rank,
        )

        # The raw window is replicated; count it on rank 0 only, otherwise the
        # merge would add the raw contribution once per rank.
        if dcp_rank == 0:
            raw_idx_dcp = raw_idx
        else:
            raw_idx_dcp = torch.full_like(raw_idx, -1)

        out_r, lse_r = fused_sfa_partial(
            q_group,
            cu_seqlens_q,
            req_indices,
            raw_kv,
            pool.comp_cache_view(layer.layer_id),
            block_table,
            raw_idx_dcp,
            comp_idx_local,
            layer.softmax_scale,
        )
        # A rank that owns none of the global top-k for a token must contribute
        # an exact empty partial; the attention kernel may otherwise return a
        # finite disabled-sink LSE (PR 18665).  The mask is fused into one
        # Triton kernel (reductions + writes) and applied before the merge.
        out_r, lse_r = mask_empty_partial(
            out_r, lse_r, comp_idx_local, raw_idx_dcp
        )
        # ``dcp_merge_sfa`` runs one all-to-all of (out, lse) plus the fused
        # LSE merge; its fixed send/recv buffers keep it graph-capturable.
        return dcp_merge_sfa(out_r, lse_r, sink_group, dcp_group)

    # ------------------------------------------------------------------
    # Prefill and the variable-length inputs used outside graph capture
    # ------------------------------------------------------------------
    def _forward_prefill(
        self,
        q: torch.Tensor,
        layer: GlmCsaAttention,
        forward_batch: ForwardBatch,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
    ) -> torch.Tensor:
        return self._forward_uncaptured(q, layer, csa_inputs, pool, forward_batch)

    def _forward_uncaptured(
        self,
        q: torch.Tensor,
        layer: GlmCsaAttention,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
        forward_batch: ForwardBatch,
        *,
        dcp_decode: bool = False,
    ) -> torch.Tensor:
        """Prepare per-request input and run fused SFA outside graphs."""
        x = csa_inputs.hidden_states
        req_to_token = get_req_to_token_pool().req_to_token
        mode = forward_batch.forward_mode
        is_prefill = mode.is_extend() and not mode.is_target_verify()

        cached_prefill = self._prefill_metadata if is_prefill else None
        if cached_prefill is not None and not cached_prefill.is_prefill:
            cached_prefill = None
        prefill = cached_prefill
        if prefill is not None and (
            prefill.bs != forward_batch.batch_size or prefill.T != x.shape[0]
        ):
            prefill = None
        if prefill is not None:
            request_slots_t = prefill.reqs
            request_slots = prefill.reqs_list
            seq_lens, query_lens = prefill.seq_lens_list, prefill.lens_list
            seq_lens_t, query_lens_t = prefill.seq_lens, prefill.lens
        else:
            request_slots_t = forward_batch.req_pool_indices.to(torch.int64)
            host_slots = getattr(forward_batch, "req_pool_indices_cpu", None)
            if host_slots is None:
                host_slots = forward_batch.req_pool_indices
            request_slots = host_slots.tolist()
            seq_lens, query_lens, seq_lens_t, query_lens_t = self._uncaptured_lengths(
                forward_batch, request_slots_t.numel(), x.device
            )

        raw_chunk, ring_raw = None, None
        if is_prefill:
            # Snapshot prefix rows before the compressor overwrites the ring.
            raw_chunk, ring_raw = self._eager_prepare_raw_window(
                layer, x, pool, request_slots_t
            )
        self._compress_extend(
            layer,
            x,
            pool,
            req_to_token,
            request_slots_t,
            seq_lens_t,
            query_lens_t,
            query_lens,
            prefill,
        )

        return self._attend(
            layer,
            q,
            csa_inputs,
            pool,
            req_to_token,
            request_slots,
            seq_lens,
            query_lens,
            raw_chunk,
            ring_raw,
            is_prefill=is_prefill,
            cached_prefill=cached_prefill,
            dcp_decode=dcp_decode,
        )

    # ------------------------------------------------------------------
    # Uncaptured forward preparation
    # ------------------------------------------------------------------
    @staticmethod
    def _uncaptured_lengths(
        forward_batch: ForwardBatch,
        batch_size: int,
        device: torch.device,
    ) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
        """Return effective context and query lengths for host and device consumers."""
        mode = forward_batch.forward_mode
        seq_lens_t = forward_batch.seq_lens.to(torch.int32)
        seq_lens_cpu = forward_batch.seq_lens_cpu
        seq_lens = (
            seq_lens_cpu.tolist()
            if seq_lens_cpu is not None
            else forward_batch.seq_lens.tolist()
        )

        if mode.is_decode():
            lens = [1] * batch_size
            lens_t = torch.ones(batch_size, dtype=torch.int32, device=device)
        elif mode.is_target_verify():
            # NPU target-verify: seq_lens excludes the draft window; each
            # request contributes spec_info.draft_token_num rows.
            draft_n = int(forward_batch.spec_info.draft_token_num)
            lens = [draft_n] * batch_size
            lens_t = torch.full(
                (batch_size,), draft_n, dtype=torch.int32, device=device
            )
            seq_lens = [int(v) + draft_n for v in seq_lens]
            seq_lens_t = seq_lens_t + draft_n
        else:
            lens = forward_batch.extend_seq_lens_cpu
            if lens is None:
                lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
            lens = list(lens)
            # A MIXED (chunked-prefill) batch lists the extend rows first and
            # appends the running decode rows, one token each.
            if len(lens) < batch_size:
                lens += [1] * (batch_size - len(lens))
            extend_lens_t = forward_batch.extend_seq_lens
            lens_t = (
                extend_lens_t.to(torch.int32)
                if extend_lens_t is not None
                else torch.tensor(lens, dtype=torch.int32, device=device)
            )
            if lens_t.numel() < batch_size:
                lens_t = torch.cat(
                    [
                        lens_t,
                        torch.ones(
                            batch_size - lens_t.numel(),
                            dtype=torch.int32,
                            device=device,
                        ),
                    ]
                )

        return seq_lens, lens, seq_lens_t, lens_t

    @staticmethod
    def _eager_prepare_raw_window(layer, x, pool, rp_t):
        """Prefill raw-window inputs: this chunk's projection + ring snapshot.

        The per-request ring keeps only ``ring_size`` rows, so a chunk longer
        than the ring would overwrite the rows earlier queries still read.  The
        chunk projection is therefore the primary source, and the ring snapshot
        (taken before the compressor writes this chunk) covers the few prefix
        positions the first queries still look at.
        """
        wkv, _ = layer.compressor.op_weights()
        raw_proj = torch.nn.functional.linear(
            x.to(wkv.dtype), wkv[layer.head_dim : 2 * layer.head_dim]
        )
        raw_chunk = layer.compressor.norm(raw_proj.to(torch.bfloat16))
        ring_state = pool.get_csa_state_view(layer.layer_id)
        ring_raw = layer.compressor.raw_window(ring_state[rp_t])
        return raw_chunk, ring_raw

    def _compress_extend(
        self,
        layer: GlmCsaAttention,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        request_slots: torch.Tensor,
        seq_lens: torch.Tensor,
        query_lens: torch.Tensor,
        query_lens_cpu: list[int],
        prefill: Optional[GlmCsaMetadata],
    ) -> None:
        """Compress a variable-length batch, using the cached prefill grid when available."""
        if prefill is not None:
            self.compress_and_scatter(
                layer,
                x,
                pool,
                req_to_token,
                prefill.reqs,
                prefill.cu_seqlens,
                prefill.lens,
                prefill.start_pos,
                prefill.max_new,
                cycle_table=prefill.cycle_table,
                seqused_clean=prefill.seqused_clean,
                start_pos_clean=prefill.start_pos_clean,
                comp_meta=prefill,
            )
            return

        cu_seqlens = torch.zeros(
            request_slots.numel() + 1, dtype=torch.int32, device=x.device
        )
        cu_seqlens[1:] = query_lens.cumsum(0)
        start_pos = seq_lens - query_lens
        # ``ceil(length / ratio)`` is a safe upper bound for the number of
        # blocks a request can complete; it only needs the host-side ``lens``
        # list, so no device sync is required.  ``_row_to_slot`` masks the
        # extra columns out.
        max_new = max(
            (
                (length + layer.compress_ratio - 1) // layer.compress_ratio
                for length in query_lens_cpu
            ),
            default=0,
        )
        self.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            request_slots,
            cu_seqlens,
            query_lens,
            start_pos,
            max_new,
        )

    @staticmethod
    def _uncaptured_block_tables(
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        request_slots: list[int],
        seq_lens: list[int],
        query_slices: dict[int, slice],
        ratio: int,
    ) -> tuple[
        list[Optional[torch.Tensor]],
        list[Optional[torch.Tensor]],
        list[Optional[torch.Tensor]],
    ]:
        """Build the compressed slot, block and page tables for real requests."""
        device = req_to_token.device
        batch_size = len(request_slots)
        comp_slots = [None] * batch_size
        block_ids = [None] * batch_size
        pages = [None] * batch_size
        for req_i in query_slices:
            n = seq_lens[req_i] // ratio
            if n > 0:
                b = torch.arange(n, device=device)
                block_end = ((b + 1) * ratio - 1).long()
                # 1-D gather instead of ``req_to_token[rp, block_end]``: the
                # scalar rp broadcast against [nblk] forces aclnn Index onto
                # its AI CPU kernel.
                ctx = req_to_token.shape[1]
                lin = request_slots[req_i] * ctx + block_end
                slots = req_to_token.view(-1).gather(0, lin).to(torch.long)
                comp_slots[req_i] = slots
                block_ids[req_i] = (slots // ratio).to(torch.int32)
                pages[req_i] = pool.indexer_page_table(
                    slots, check_align=True, block_ids=block_ids[req_i]
                )
            else:
                comp_slots[req_i] = torch.empty(0, dtype=torch.long, device=device)
                block_ids[req_i] = torch.empty(0, dtype=torch.int32, device=device)
                pages[req_i] = torch.empty(0, dtype=torch.int32, device=device)

        return comp_slots, block_ids, pages

    def _select_extend(
        self,
        layer: GlmCsaAttention,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
        key_view: torch.Tensor,
        pages: list[Optional[torch.Tensor]],
        seq_lens: list[int],
        query_slices: dict[int, slice],
        total_real: int,
        prefill: Optional[GlmCsaMetadata],
    ) -> tuple[Optional[torch.Tensor], set[int]]:
        """Rank the compressed history in as few fused calls as possible.

        ``lightning_indexer`` scores pre-compressed blocks from the pool and
        covers every real request; ``csa_indexer.o`` fuses from raw hidden
        states and covers only initial-prefill requests (``prefix_len == 0``).
        Both return request-local block ids. Requests outside the batched
        calls are ranked by the per-request fused indexer.

        Returns ``(comp_idx_all, indexed_in_batch)``; ``comp_idx_all`` is ``None``
        when no batched path applies.
        """
        x, q_lora, positions = (
            csa_inputs.hidden_states,
            csa_inputs.q_lora,
            csa_inputs.positions,
        )
        comp_idx_all = None
        indexed_in_batch = set()

        ratio = layer.compress_ratio
        if not layer.indexer.use_indexer_opentile():
            # MXFP8 path: score all real prefill rows in one ``score_paged`` call.
            # The request-level table + per-row request id let one launch cover
            # every request. The attention loop reuses the request-relative
            # block ids for requests marked in ``indexed_in_batch``.
            if (
                pool.csa_indexer_p128
                and prefill is not None
                and prefill.block_table_real is not None
                and prefill.row_request is not None
            ):
                visible = ((positions[:total_real] + 1) // ratio).to(torch.int32)
                # Trim the request-level table to the pages actually reachable
                # (ceil(max visible / 128)).  ``score_paged`` sizes its logits
                # buffer and per-request base from the table's page span, so a
                # table widened by one long request would make every short row
                # scan the full width; trimming keeps a long prefill's logits
                # to the real history instead of ``max(P_i)*128``.  A request
                # with ``L`` tokens has comp blocks ``0..L//ratio``, so its max
                # ``visible = L // ratio`` -- computed from the host ``seq_lens``
                # list to avoid a device ``.item()`` sync.
                max_visible = max(
                    (
                        seq_lens[i] // ratio
                        for i, rows in query_slices.items()
                        if rows.stop > rows.start and seq_lens[i] > 0
                    ),
                    default=0,
                )
                page_width = max(1, (max_visible + 127) // 128)
                block_table = prefill.block_table_real[:, :page_width]
                workspace, logits_out = self._mxfp8_scratch(
                    prefill,
                    block_table,
                    total_real,
                )
                comp_idx_all = layer.indexer.forward_npu_mxfp8(
                    x=x[:total_real],
                    qr=q_lora[:total_real],
                    positions=positions[:total_real],
                    fused_cache=key_view,
                    block_table=block_table,
                    row_request=prefill.row_request[:total_real],
                    ratio=ratio,
                    visible=visible,
                    workspace=workspace,
                    logits_out=logits_out,
                    mode="prefill",
                ).to(torch.int32)
                return comp_idx_all, set(query_slices)
            if pool.csa_indexer_p128:
                return comp_idx_all, indexed_in_batch
            real_pages = [pages[i] for i in query_slices]
            real_counts = [
                prefill.req_nblk[i] if prefill is not None else seq_lens[i] // ratio
                for i in query_slices
            ]
            real_lens = [rows.stop - rows.start for rows in query_slices.values()]
            # Build the bucket plan on the first layer that needs it; later
            # layers reuse the cached copy on the shared metadata.
            buckets = None
            if prefill is not None:
                buckets = prefill.indexer_buckets
                if buckets is None:
                    buckets = prefill._build_indexer_buckets(
                        prefill.req_pages,
                        prefill.req_nblk,
                        prefill.lens_list,
                        prefill.seq_lens_list,
                        positions,
                        x.device,
                    )
                    prefill.indexer_buckets = buckets
            idx_q_all, idx_w_all = layer.indexer._projections(
                x[:total_real], q_lora[:total_real]
            )
            comp_idx_all = layer.indexer.forward_npu_batched(
                q=idx_q_all,
                weights=idx_w_all,
                positions=positions[:total_real],
                key_view=key_view,
                block_tables=real_pages,
                block_counts=real_counts,
                lens=real_lens,
                ratio=ratio,
                bucket_size=_INDEXER_BUCKET_SIZE,
                buckets=buckets,
            )
            indexed_in_batch.update(query_slices)
        else:
            # Only requests whose full sequence is in this chunk can be fused
            # from raw hidden states; chunked-prefill rows fall back below.
            sel_reqs = [
                i
                for i, rows in query_slices.items()
                if seq_lens[i] == rows.stop - rows.start
            ]
            if sel_reqs:
                if len(sel_reqs) == len(query_slices):
                    sel_x = x[:total_real]
                    sel_qr = q_lora[:total_real]
                else:
                    sel_x = torch.cat([x[query_slices[i]] for i in sel_reqs], dim=0)
                    sel_qr = torch.cat(
                        [q_lora[query_slices[i]] for i in sel_reqs], dim=0
                    )
                sel_lens = torch.tensor(
                    [query_slices[i].stop - query_slices[i].start for i in sel_reqs],
                    dtype=torch.int32,
                    device=x.device,
                )
                idx_opentile = layer.indexer.forward_indexer_opentile_batched(
                    sel_x, sel_qr, sel_lens, ratio
                )
                comp_idx_all = torch.full(
                    (total_real, layer.indexer.index_topk),
                    -1,
                    dtype=torch.long,
                    device=x.device,
                )
                sel_off = 0
                for i in sel_reqs:
                    rows = query_slices[i]
                    length = rows.stop - rows.start
                    comp_idx_all[rows] = idx_opentile[sel_off : sel_off + length]
                    sel_off += length
                indexed_in_batch.update(sel_reqs)

        return comp_idx_all, indexed_in_batch

    def _attend(
        self,
        layer: GlmCsaAttention,
        q: torch.Tensor,
        csa_inputs: CsaLayerInputs,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        request_slots: list[int],
        seq_lens: list[int],
        query_lens: list[int],
        raw_chunk: Optional[torch.Tensor],
        ring_raw: Optional[torch.Tensor],
        *,
        is_prefill: bool,
        cached_prefill: Optional[GlmCsaMetadata],
        dcp_decode: bool,
    ) -> torch.Tensor:
        """Select compressed blocks, run fused SFA and restore DP padding."""
        x, q_lora, positions = (
            csa_inputs.hidden_states,
            csa_inputs.q_lora,
            csa_inputs.positions,
        )
        key_view = pool.indexer_key_view(layer.layer_id)
        query_slices: dict[int, slice] = {}
        total_real = 0
        for req_i, (_, total_len, length) in enumerate(
            zip(request_slots, seq_lens, query_lens)
        ):
            # DP ghost requests carry no cache. Keep the original request
            # index for the block tables and compact the query rows.
            if length == 0 or total_len == 0:
                continue
            query_slices[req_i] = slice(total_real, total_real + length)
            total_real += length
        if not query_slices:
            return torch.zeros_like(q)

        batch_size = len(request_slots)
        num_queries = sum(query_lens)
        indexer_prefill = cached_prefill
        if indexer_prefill is not None and (
            indexer_prefill.bs != batch_size or indexer_prefill.T != num_queries
        ):
            indexer_prefill = None

        if indexer_prefill is not None:
            comp_slots = indexer_prefill.req_comp_slots
            block_ids = indexer_prefill.req_block_ids
            pages = indexer_prefill.req_pages
        else:
            comp_slots, block_ids, pages = self._uncaptured_block_tables(
                pool,
                req_to_token,
                request_slots,
                seq_lens,
                query_slices,
                layer.compress_ratio,
            )

        comp_idx_all, indexed_in_batch = None, set()
        if is_prefill:
            comp_idx_all, indexed_in_batch = self._select_extend(
                layer,
                csa_inputs,
                pool,
                key_view,
                pages,
                seq_lens,
                query_slices,
                total_real,
                indexer_prefill,
            )

        # Decode DCP: each rank owns a page-interleaved slice of the compressed
        # blocks, runs a sink-free partial attention over its slice, and the
        # ranks merge with one sink term.  Prefill stays replicated.
        if dcp_decode:
            parallel = get_parallel()
            dcp_size = parallel.dcp_size
            dcp_rank = parallel.dcp_rank
            dcp_group = parallel.dcp_group
            # Each rank computes every head of its DCP group on its own block
            # slice, so q and the sink are gathered across the group first.
            # Issue the q all-gather on the side comm stream and let the
            # per-request indexer below run while it is in flight.
            q_evt = None
            if dcp_size > 1:
                from sglang.srt.layers.dcp.comm import (
                    all_gather_dcp_async_start,
                )

                q_group = torch.empty(
                    (q.shape[0], q.shape[1] * dcp_size, q.shape[2]),
                    dtype=q.dtype,
                    device=q.device,
                )
                q_evt = all_gather_dcp_async_start(
                    (q.contiguous(),), dcp_group, (q_group,)
                )
            else:
                q_group = q
            sink_group = _dcp_sink_group(layer, dcp_group)
            blocks_per_page = pool.csa_page_size // layer.compress_ratio
            # Keep partials in fp32 through the merge; the final cast to the
            # model dtype happens once, like the non-DCP path.
            out_r = torch.zeros(
                q_group.shape, dtype=torch.float32, device=q.device
            )
            lse_r = torch.full(
                (q_group.shape[0], q_group.shape[1]),
                float("-inf"),
                dtype=torch.float32,
                device=q.device,
            )

        # Prefill under DCP still computes over the full compressed history.
        # Gather one compact cache for all requests and map each request's local
        # block ids to its slice of that cache.
        comp_cache = layer._comp_cache_view(pool)
        dcp_prefill = is_prefill and get_parallel().dcp_enabled
        if dcp_prefill:
            nonempty = [i for i in query_slices if comp_slots[i].numel()]
            if nonempty:
                full_comp = pool.gather_csa_comp(
                    layer.layer_id,
                    torch.cat([comp_slots[i] for i in nonempty]),
                    get_parallel().dcp_group,
                )
                comp_cache = full_comp[:, None, None, :]
                block_ids = list(block_ids)
                start = 0
                for i in nonempty:
                    end = start + comp_slots[i].numel()
                    block_ids[i] = torch.arange(
                        start, end, dtype=torch.int32, device=q.device
                    )
                    start = end

        # DP padding rows must stay zero through the output projection.
        attn_prefill = cached_prefill
        if attn_prefill is not None and (
            attn_prefill.bs != batch_size or attn_prefill.T != q.shape[0]
        ):
            attn_prefill = None
        if attn_prefill is not None:
            has_ghost = attn_prefill.has_ghost
        else:
            has_ghost = num_queries != q.shape[0] or any(
                seq == 0 or length == 0 for seq, length in zip(seq_lens, query_lens)
            )
        # Prefill raw-window indices come from the shared per-forward metadata;
        # decode/verify build them inline in ``raw_window_by_query``.
        raw_index = None if attn_prefill is None else attn_prefill.raw_prefill

        sfa_raw_windows = []
        sfa_block_tables = []
        sfa_raw_indices = []
        sfa_comp_indices = []
        sfa_lens = []

        for req_i, rows in query_slices.items():
            rp = request_slots[req_i]
            offset, end = rows.start, rows.stop
            length = end - offset
            prefix_len = seq_lens[req_i] - length
            pos_i = positions[rows]
            slots = comp_slots[req_i]
            nblk = slots.numel()

            # Raw window: ``raw_idx`` is a local offset into the gather, so the
            # run it indexes is sized by the window, not by the chunk length.
            # Prefill reads this chunk's projection (the ring is too small for
            # a long chunk); decode/verify read the ring.
            if is_prefill:
                raw_kv, raw_idx = self.raw_window_by_query_prefill(
                    layer,
                    pos_i,
                    prefix_len,
                    offset,
                    raw_chunk,
                    ring_raw[req_i],
                    index=None if raw_index is None else raw_index[req_i],
                )
            else:
                raw_kv_full, raw_idx = self.raw_window_by_query(
                    layer, pool, rp, pos_i
                )
                raw_kv = layer.compressor.raw_window(raw_kv_full)
            if pool.csa_kv_mxfp8:
                raw_kv = mx_quant_rows(raw_kv, pool.csa_mx_block)

            if req_i in indexed_in_batch:
                comp_idx = comp_idx_all[offset:end]
            elif nblk == 0:
                comp_idx = torch.full(
                    (length, layer.indexer.index_topk),
                    -1,
                    dtype=torch.int32,
                    device=x.device,
                )
            elif pool.csa_indexer_p128:
                ratio = layer.compress_ratio
                comp_idx = layer.indexer.forward_npu_mxfp8(
                    x=x[offset:end],
                    qr=q_lora[offset:end],
                    positions=pos_i,
                    fused_cache=key_view,
                    block_table=pages[req_i].view(1, -1),
                    row_request=torch.zeros(length, dtype=torch.int32, device=x.device),
                    ratio=ratio,
                    visible=((pos_i + 1) // ratio).to(torch.int32),
                    mode="prefill",
                )
            else:
                comp_idx = layer.indexer.forward_npu(
                    x=x[offset:end],
                    qr=q_lora[offset:end],
                    positions=pos_i,
                    key_view=key_view,
                    block_table=pages[req_i].view(1, -1),
                    num_blocks=nblk,
                    ratio=layer.compress_ratio,
                )

            if dcp_decode:
                raw_len = raw_kv.shape[0]
                # The comp cache holds only this rank's page-interleaved shard,
                # so the SFA block table must be the compacted *local* block
                # ids, and ``comp_idx`` must index that table.
                block_table_i = (
                    pool.csa_block_table(slots)
                    if nblk > 0
                    else torch.empty(0, dtype=torch.int32, device=x.device)
                )
                comp_idx_local = comp_idx
                if nblk > 0 and comp_idx_local.numel() > 0:
                    comp_blocks = (slots // layer.compress_ratio).to(
                        torch.long
                    )
                    comp_idx_local = localize_dcp_comp_indices(
                        comp_idx_local,
                        comp_blocks,
                        blocks_per_page,
                        dcp_size,
                        dcp_rank,
                    )
                    # Global relative id -> local relative id.
                    first_local = block_table_i[0].to(torch.long)
                    gblk = comp_blocks[
                        comp_idx_local.clamp(min=0).long()
                    ]
                    local_phys = pool.csa_block_to_local(gblk)
                    comp_idx_local = torch.where(
                        comp_idx_local >= 0,
                        local_phys - first_local,
                        comp_idx_local,
                    )
                # The raw window is replicated across DCP ranks; only rank 0
                # counts it, or the merge would add it once per rank.
                raw_idx_dcp = (
                    raw_idx if dcp_rank == 0 else torch.full_like(raw_idx, -1)
                )
                cu_i = torch.tensor(
                    [0, length], dtype=torch.int32, device=x.device
                )
                req_i_idx = torch.zeros(
                    length, dtype=torch.int32, device=x.device
                )
                raw_i = raw_kv.view(1, raw_len, -1)
                blk_i = block_table_i.view(1, -1)
                if q_evt is not None:
                    from sglang.srt.layers.dcp.comm import (
                        all_gather_dcp_async_wait,
                    )

                    all_gather_dcp_async_wait(q_evt)
                out_i, lse_i = fused_sfa_partial(
                    q_group[offset:end],
                    cu_i,
                    req_i_idx,
                    raw_i,
                    pool.comp_cache_view(layer.layer_id),
                    blk_i,
                    raw_idx_dcp,
                    comp_idx_local,
                    layer.softmax_scale,
                )
                out_i = out_i.float()
                out_i, lse_i = mask_empty_partial(
                    out_i, lse_i, comp_idx_local, raw_idx_dcp
                )
                out_r[offset:end] = out_i
                lse_r[offset:end] = lse_i
            elif is_prefill:
                sfa_raw_windows.append(raw_kv)
                sfa_block_tables.append(block_ids[req_i])
                sfa_raw_indices.append(raw_idx)
                sfa_comp_indices.append(comp_idx)
                sfa_lens.append(length)
            else:
                # Decode SFA treats each query as its own request, including
                # every row of an uncaptured target-verify batch.
                width = layer.raw_width
                raw_base = torch.arange(length, device=x.device)[:, None] * width
                raw_idx = torch.where(raw_idx >= 0, raw_idx - raw_base, raw_idx)
                sfa_raw_windows.extend(raw_kv.reshape(length, width, -1).unbind())
                sfa_block_tables.extend([block_ids[req_i]] * length)
                sfa_raw_indices.extend(raw_idx.split(1))
                sfa_comp_indices.extend(comp_idx.split(1))
                sfa_lens.extend([1] * length)

        if dcp_decode:
            # The a2a merge returns this rank's h_local heads, so no head
            # slicing is needed after the merge.
            merged = dcp_merge_sfa(
                out_r[:offset], lse_r[:offset], sink_group, dcp_group
            )
            out = torch.zeros_like(q)
            out[:offset] = merged
            return out

        # The sequence tensors and scratch buffers are prebuilt once per
        # forward; reuse them in the SFA adapter across layers.
        sfa_meta = (
            attn_prefill
            if (
                raw_index is not None
                and attn_prefill.sfa_lens_t is not None
                and len(attn_prefill.sfa_lens_t) == len(sfa_lens)
            )
            else None
        )
        sfa_out = run_fused_sfa(
            q=q[:total_real],
            raw_windows=sfa_raw_windows,
            comp_cache=comp_cache,
            block_tables=sfa_block_tables,
            raw_indices=sfa_raw_indices,
            comp_indices=sfa_comp_indices,
            lens=sfa_lens,
            softmax_scale=layer.softmax_scale,
            attn_sink=_local_attn_sink(layer),
            decode=not is_prefill,
            lens_t=None if sfa_meta is None else sfa_meta.sfa_lens_t,
            cu_seqlens=(
                None if sfa_meta is None else sfa_meta.sfa_cu_seqlens
            ),
            req_indices=(
                None if sfa_meta is None else sfa_meta.sfa_req_indices
            ),
            # Layer-independent index tensors built once in
            # ``update_prefill``: the packed-MX path uses the global flat
            # raw_idx, the bf16 path the request-local one.
            raw_idx_t=(
                None
                if sfa_meta is None
                else (
                    sfa_meta.sfa_raw_idx_flat
                    if pool.csa_kv_mxfp8
                    else sfa_meta.sfa_raw_idx_local
                )
            ),
            blk_table_t=(
                None if sfa_meta is None or dcp_prefill else sfa_meta.sfa_block_table
            ),
            raw_idx_global=bool(
                pool.csa_kv_mxfp8 and sfa_meta is not None
            ),
            bufs=None if sfa_meta is None else sfa_meta.sfa_bufs,
        )
        if not has_ghost:
            return sfa_out

        # The layer consumes this scratch result before the next CSA layer.
        if raw_index is None:
            out = torch.zeros_like(q)
        else:
            out = attn_prefill.attn_out
            if out is None or out.shape != q.shape or out.dtype != q.dtype:
                out = torch.zeros_like(q)
                attn_prefill.attn_out = out
            else:
                out[total_real:].zero_()
        out[:total_real] = sfa_out
        return out
