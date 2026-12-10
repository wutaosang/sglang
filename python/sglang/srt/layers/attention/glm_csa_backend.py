"""Attention compute backend for GLM-CSA (g123) on NPU.

This module is the "attention compute" half of the CSA full-attention layer,
split out of ``sglang.srt.models.glm_csa_attention`` after the pattern of the
upstream ``GlmCsaAttnBackend``. The model layer owns the learnable projections
(``wq_a`` / ``wq_b`` / ``compressor`` / ``indexer`` / ``wo_a`` / ``wo_b``) and
hands the projected tensors here; this backend owns the key-cache gathers, the
compressor dispatch, the indexer call, the SFA / torch attention kernel and the
per-forward graph metadata.

NPU operator stack:

* ``compressor_v2`` (cann_ops_transformer) -- the fused ratio-2 overlap
  compressor; required for the graph path.
* ``lightning_indexer`` (``indexer.forward_npu``) -- the fused block-ranking
  indexer.
* ``sfa_decode_op`` (opentile) -- the fused sparse-flash-attention decode
  operator; decode + target-verify graph paths go through it.

Two forward routes:

* ``forward_graph`` -- a pure-device decode / target-verify path that captures
  into a CUDA / NPU graph. Layer-independent metadata is built once per forward
  by ``prepare_graph_metadata`` and read by every CSA layer.
* ``forward_eager`` -- the host-side per-request reference path for prefill /
  EXTEND / MIXED, and as a fallback when the graph path is disabled.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.csa.glm_csa_dcp_remap import (
    mask_empty_partial,
    remap_comp_indices_graph,
)
from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
    indexer_p128_enabled,
    mx_quant_rows,
)
from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
    dcp_merge_sfa,
    localize_dcp_comp_indices,
    require_sfa_dcp,
    run_sfa,
    sfa_available,
    sfa_dcp_ready,
    sfa_decode_op,
    sfa_partial_op,
    sfa_prefill_available,
    sfa_prefill_mxfp8_available,
)
from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.glm_csa_attention import GlmCsaAttention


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


# ---------------------------------------------------------------------------
# compressor implementation switch (used only by the backend)
# ---------------------------------------------------------------------------
_COMPRESSOR_IMPL_ENV = "SGLANG_GLM_CSA_COMPRESSOR_IMPL"
# ``compressor_v2`` (default) uses the fused ops-transformer operator; ``eager``
# is the plain PyTorch reference (no graph capture).
_COMPRESSOR_IMPLS = ("compressor_v2", "eager")


def _compressor_impl() -> str:
    """Selected compressor implementation from ``SGLANG_GLM_CSA_COMPRESSOR_IMPL``.

    * ``compressor_v2`` (default) -- the fused ops-transformer operator; required
      for the decode / verify graph paths.
    * ``eager`` -- the PyTorch reference, for numerical alignment and for
      environments without the operator.  It uses host-side per-request loops,
      so the graph fast paths are disabled.
    """
    impl = os.environ.get(_COMPRESSOR_IMPL_ENV, "").strip().lower() or "compressor_v2"
    if impl not in _COMPRESSOR_IMPLS:
        print_info_once(
            f"GLM-CSA: unknown {_COMPRESSOR_IMPL_ENV}={impl!r}; expected one of "
            f"{_COMPRESSOR_IMPLS}, falling back to 'compressor_v2'"
        )
        return "compressor_v2"
    return impl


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


@dataclass(frozen=True)
class _GlmCsaGraphIndices:
    """Read-only indices owned by the backend, shared across capture sizes."""

    ratio: int
    j_raw: torch.Tensor
    block_end: torch.Tensor
    i_new: torch.Tensor
    cu_seqlens_q: torch.Tensor
    req_indices: torch.Tensor
    indexer_cu_seqlens_q: torch.Tensor
    _batch_layouts: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )

    @classmethod
    def allocate(
        cls,
        ratio: int,
        raw_width: int,
        max_nblk: int,
        max_new: int,
        max_num_tokens: int,
        device: torch.device,
    ) -> _GlmCsaGraphIndices:
        return cls(
            ratio=ratio,
            j_raw=torch.arange(raw_width, dtype=torch.int32, device=device),
            block_end=torch.arange(
                ratio - 1,
                (max_nblk + 1) * ratio - 1,
                ratio,
                dtype=torch.int64,
                device=device,
            ),
            i_new=torch.arange(max_new, dtype=torch.int64, device=device),
            cu_seqlens_q=torch.arange(
                max_num_tokens + 1, dtype=torch.int32, device=device
            ),
            req_indices=torch.arange(max_num_tokens, dtype=torch.int32, device=device),
            indexer_cu_seqlens_q=torch.arange(
                1, max_num_tokens + 1, dtype=torch.int32, device=device
            ),
        )

    def prepare_batch_layout(self, max_bs: int, dn: int) -> None:
        layout = self._batch_layouts.get(dn)
        if layout is not None:
            lens, _, _ = layout
            if lens.numel() >= max_bs:
                return
        device = self.j_raw.device
        lens = torch.full((max_bs,), dn, dtype=torch.int32, device=device)
        cu_seqlens = torch.arange(
            0, (max_bs + 1) * dn, dn, dtype=torch.int32, device=device
        )
        row_request = torch.arange(
            max_bs, dtype=torch.int32, device=device
        ).repeat_interleave(dn)
        self._batch_layouts[dn] = (lens, cu_seqlens, row_request)

    def batch_layout(
        self, bs: int, dn: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        layout = self._batch_layouts.get(dn)
        if layout is None:
            return None
        lens, cu_seqlens, row_request = layout
        if lens.numel() < bs:
            return None
        return lens[:bs], cu_seqlens[: bs + 1], row_request[: bs * dn]


@dataclass
class _GlmCsaGraphBlockTables:
    """Storage shared by capture sizes within one backend."""

    comp_slots: torch.Tensor
    block_table: torch.Tensor
    csa_block_table_q: torch.Tensor
    block_table_q: Optional[torch.Tensor] = None

    @classmethod
    def allocate(
        cls,
        max_bs: int,
        max_tokens: int,
        max_nblk: int,
        pool: GlmCsaTokenToKVPool,
        device: torch.device,
    ) -> _GlmCsaGraphBlockTables:
        page_size = pool.indexer_block_size()
        pages = (max_nblk + page_size - 1) // page_size
        csa_blocks = pool.csa_block_table_width(max_nblk)
        return cls(
            comp_slots=torch.empty(max_bs, max_nblk, dtype=torch.int64, device=device),
            block_table=torch.empty(max_bs, pages, dtype=torch.int32, device=device),
            csa_block_table_q=torch.empty(
                max_tokens, csa_blocks, dtype=torch.int32, device=device
            ),
        )

    def indexer_table_for_queries(self, bs: int, dn: int) -> torch.Tensor:
        if dn == 1:
            return self.block_table[:bs]
        if self.block_table_q is None:
            self.block_table_q = self.block_table.new_empty(
                (self.csa_block_table_q.shape[0], self.block_table.shape[1])
            )
        return self.block_table_q[: bs * dn]


# ---------------------------------------------------------------------------
# per-forward metadata (shared by every CSA layer)
# ---------------------------------------------------------------------------
class GlmCsaMetadata:
    """Per-forward CSA metadata shared by every CSA layer.

    Two shapes share one class:

    * **graph** (decode / target-verify): fixed ``(B, dn)``.  Every buffer is
      batched over ``T = B * dn`` and updated in place with ``copy_`` so the
      captured tensor pointers stay valid across replays.  Built by
      :meth:`update`.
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
        graph_indices: Optional[_GlmCsaGraphIndices] = None,
        graph_tables: Optional[_GlmCsaGraphBlockTables] = None,
    ):
        self.bs = bs
        self.dn = dn
        self.T = bs * dn if T is None else T
        self.max_nblk = max_nblk
        self.raw_width = raw_width
        self.ratio = ratio
        self.is_prefill = is_prefill
        graph_layout = None
        if (
            graph_indices is not None
            and not is_prefill
            and graph_indices.j_raw.device == torch.device(device)
            and self.T == bs * dn
        ):
            graph_layout = graph_indices.batch_layout(bs, dn)
        self._uses_shared_graph_layout = graph_layout is not None
        # compressor metadata
        self.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.reqs = torch.empty(bs, dtype=torch.int64, device=device)
        # cu_seqlens = [0, dn, 2*dn, ..., B*dn] for the fixed-dn graph path;
        # update_prefill overwrites it with the variable-length cumsum.
        if graph_layout is None:
            self.lens = torch.full((bs,), dn, dtype=torch.int32, device=device)
            self.cu_seqlens = torch.arange(
                0, (bs + 1) * dn, dn, dtype=torch.int32, device=device
            )
        else:
            self.lens, self.cu_seqlens, graph_row_request = graph_layout
        self.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
        # k index over the compressor's per-request block slots.
        self.max_new = (dn + ratio - 1) // ratio
        if (
            graph_indices is None
            or is_prefill
            or graph_indices.ratio != ratio
            or graph_indices.j_raw.device != torch.device(device)
            or graph_indices.j_raw.numel() != raw_width
            or graph_indices.block_end.numel() < max_nblk
            or graph_indices.i_new.numel() < self.max_new
            or graph_indices.req_indices.numel() < self.T
        ):
            graph_indices = _GlmCsaGraphIndices.allocate(
                ratio, raw_width, max_nblk, self.max_new, self.T, device
            )
        self.i_new = graph_indices.i_new[: self.max_new]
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
        if graph_tables is not None:
            self.comp_slots = graph_tables.comp_slots[:bs]
        elif is_prefill:
            self.comp_slots = None
        else:
            self.comp_slots = torch.empty(
                bs, max_nblk, dtype=torch.int64, device=device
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
        self._uses_shared_graph_tables = graph_tables is not None
        if graph_tables is not None:
            self.block_table = graph_tables.block_table[:bs]
            self.block_table_q = graph_tables.indexer_table_for_queries(bs, dn)
            self.csa_block_table_q = graph_tables.csa_block_table_q[: self.T]
            # Each request's query rows carry the same SFA block ids.
            num_blocks = self.csa_block_table_q.shape[1]
            self.csa_block_table = self.csa_block_table_q.view(bs, dn, num_blocks)[:, 0]
        # SFA constants (fixed, set once)
        self.cu_seqlens_q = graph_indices.cu_seqlens_q[: self.T + 1]
        self.req_indices = graph_indices.req_indices[: self.T]
        # Request index of each query row, i.e. the ``request`` argument of the
        # MXFP8 MQA operator.  It is a running index over the *ghost-dropped*
        # requests (0..B_real-1), not the pool index ``reqs``: the operator
        # indexes the request-level block table with it.  Both updates fill it
        # in place from ``lens``; a prefill batch can grow ``T``, so
        # ``update_prefill`` reallocates when the query row count changes.
        # A shared graph layout already holds the fixed request ids.
        self.row_request = (
            torch.empty(self.T, dtype=torch.int32, device=device)
            if graph_layout is None
            else graph_row_request
        )
        # ghost mask (per query row)
        self.ghost = torch.empty(self.T, 1, dtype=torch.bool, device=device)
        # fixed index buffers (constants, set once)
        self.j_raw = graph_indices.j_raw
        self.block_end = graph_indices.block_end[:max_nblk]
        # Raw-window ring addresses, fully resolved once per forward.
        #   ``state_loc = req_pool_idx * ring_size + pos % ring_size``
        # Both halves are layer independent (they depend only on the batch and
        # the positions), so the per-layer gather indexes this buffer directly
        # instead of redoing the multiply/modulo -- and broadcasting the request
        # bank over the window lanes is also done here, not per layer.
        self.raw_loc = None      # [T, raw_width], set on first update
        # fp32-ring read address with invalid lanes redirected to the trailing
        # zero row of ``csa_state``.  Layer independent; lets the non-mxfp8
        # graph path use ``get_csa_raw_window_unmasked`` (no per-layer
        # ``torch.where`` + ``zeros_like`` mask).  Set on first update.
        self.raw_read_loc = None  # [T, raw_width], invalid -> zero row
        # Packed-ring addresses for the MXFP8 path, layer independent.  Read
        # lanes redirect invalid positions to the trailing zero row (kept
        # all-zero, never written) so the per-layer gather needs no mask; write
        # lanes redirect to the scratch row one before it (garbage is fine,
        # nothing reads it).  Both are set on first update.
        self.raw_packed_read_loc = None   # [T, raw_width], invalid -> zero row
        self.raw_packed_write_loc = None  # [T, raw_width], invalid -> scratch row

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
        self.indexer_cu_seqlens_q = graph_indices.indexer_cu_seqlens_q[: self.T]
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
        self.attn_out_has_ghost = None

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
        if self.raw_loc is None:
            self.raw_loc = torch.empty(
                T, self.raw_width, dtype=torch.int64, device=device
            )
            # fp32-ring read address (invalid -> csa_state zero row).
            self.raw_read_loc = torch.empty(
                T, self.raw_width, dtype=torch.int64, device=device
            )
            self._ring_size = pool.csa_ring_size
            # Trailing zero row of ``csa_state`` (allocated as state_rows + 1).
            self._state_zero_row = (
                pool.csa_num_request_slots * pool.csa_ring_size
            )
            # Packed-ring addresses share the same base as ``raw_loc`` but
            # redirect invalid lanes to the packed ring's trailing rows.
            self.raw_packed_read_loc = torch.empty(
                T, self.raw_width, dtype=torch.int64, device=device
            )
            self.raw_packed_write_loc = torch.empty(
                T, self.raw_width, dtype=torch.int64, device=device
            )
            # Trailing row indices of ``csa_raw_packed``: scratch (write target)
            # is the second-to-last row, zero (read fallback) is the last row.
            # ``csa_raw_packed`` is allocated as ``state_rows + 2`` rows, so:
            #   scratch_row = num_request_slots * ring_size
            #   zero_row    = num_request_slots * ring_size + 1
            self._packed_scratch_row = (
                pool.csa_num_request_slots * pool.csa_ring_size
            )
            self._packed_zero_row = self._packed_scratch_row + 1
        ring = self._ring_size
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
                torch.full_like(self.raw_loc, self._state_zero_row),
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
                torch.full_like(self.raw_loc, self._packed_zero_row),
            )
        )
        self.raw_packed_write_loc.copy_(
            torch.where(
                self.raw_valid,
                self.raw_loc,
                torch.full_like(self.raw_loc, self._packed_scratch_row),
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
        if self.comp_slots is None:
            self.comp_slots = torch.empty(
                bs, self.max_nblk, dtype=torch.int64, device=device
            )
        self.comp_slots.copy_(
            req_to_token[
                self.reqs[:, None].expand(bs, self.max_nblk),
                self.block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]
        )
        # block_table: pool maps comp_slots to page indices [B, P].
        block_table = pool.indexer_page_table(self.comp_slots)
        # SFA reads ``comp_cache[blk_table[comp_idx]]``: the table must hold
        # physical block ids (page_size is 1), not the indexer's page indices.
        csa_block_table = pool.csa_block_table(self.comp_slots)
        num_pages = block_table.shape[1]
        num_blocks = csa_block_table.shape[1]
        # Expand to [T, P] (each request's pages repeated for its dn query rows).
        if self._uses_shared_graph_tables:
            self.block_table.copy_(block_table)
            if dn != 1:
                self.block_table_q.view(bs, dn, num_pages).copy_(block_table[:, None])
            self.csa_block_table_q.view(bs, dn, num_blocks).copy_(
                csa_block_table[:, None]
            )
        else:
            # These tensors are owned by the graph pool; rebuild them instead
            # of copying into an address from an earlier capture.
            self.block_table = block_table
            self.block_table_q = (
                block_table[:, None, :].expand(bs, dn, num_pages).reshape(T, num_pages)
            )
            self.csa_block_table = csa_block_table
            self.csa_block_table_q = (
                csa_block_table[:, None, :]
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
        if not self._uses_shared_graph_layout:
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
        # Built lazily by ``_eager_batched_indexer`` on the first layer that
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


@dataclass
class _EagerBatch:
    """Per-request row layout of an eager batch (decode / verify / prefill)."""

    rp_t: torch.Tensor
    seq_lens_t: torch.Tensor
    batch_size: int
    reqs: list
    seq_lens: list
    lens: list
    lens_t: torch.Tensor
    is_decode: bool
    is_prefill: bool


@dataclass
class _EagerIndexMeta:
    """Per-request compressed-block metadata for the eager attention loop."""

    comp_slots: list
    block_ids: list
    pages: list
    nblk: list
    real_reqs: list
    req_offsets: list
    total_real: int
    key_view: Optional[torch.Tensor]
    batched: bool
    batched_opentile: bool
    indexer_buckets: Optional[list] = None
    # MXFP8 MQA operator inputs: a request-level page table ``[B_real, P]``
    # (ghost-dropped, padded) and the per-query-row request index that selects
    # its row.  ``None`` keeps the row-level ``lightning_indexer`` path.
    block_table_real: Optional[torch.Tensor] = None
    row_request: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------
class GlmCsaAttnBackend:
    """Compressed sparse attention compute backend for GLM-CSA on NPU.

    Two roles, one class:

    * **Framework attention backend** — when the model has CSA layers,
      :func:`attn_backend_wrapper` wraps the resolved full-attention backend
      (e.g. ``AscendAttnBackend``) with this class so the framework's standard
      ``init_forward_metadata_out_graph`` / ``init_forward_metadata_in_graph``
      lifecycle calls reach CSA's per-forward graph-metadata prep.  The wrapper
      delegates every non-CSA method to the inner backend via ``__getattr__``,
      so standard full-attention layers (MLA) and the framework's generic
      backend queries keep working unchanged.

    Before the instance-based refactor:

    * **CSA compute library** — the static/class methods (``forward``,
      ``forward_graph``, ``forward_eager``, ``compress_and_scatter`` …) are
      called directly by :class:`GlmCsaAttention` layers.  They take the owning
      layer as their first argument and read its projections, so they need no
      instance state.

    The graph-metadata cache and the config constants are class-level so the
    static compute methods and the framework lifecycle methods share them
    without an instance.
    """

    # Before the instance-based refactor:
    # ---- graph-metadata cache (shared by all CSA layers in this process) ----

    # ------------------------------------------------------------------
    # framework backend wrapper
    # ------------------------------------------------------------------
    def __init__(self, runner: ModelRunner, inner: AttentionBackend):
        """Create a framework attention backend wrapping ``inner``.

        ``inner`` is the resolved full-attention backend (e.g. ``AscendAttnBackend``);
        every non-CSA attribute is delegated to it via ``__getattr__``.

        Before the instance-based refactor, the constructor and ``configure`` were documented as follows.

        Create a framework attention backend wrapping ``inner_backend``.

        ``runner`` reads the CSA config constants (compress_ratio, raw_width,
        max_nblk_cap) and publishes them to the class so the static compute
        methods and ``prepare_graph_metadata`` share them.  ``inner_backend``
        is the resolved full-attention backend (e.g. ``AscendAttnBackend``);
        every non-CSA attribute is delegated to it via ``__getattr__``.

        Publish the config-wide CSA constants. Called from
        :meth:`GlmCsaAttention.__init__` (every CSA layer shares the same
        ratio / raw_width, so the last call wins and they all agree).
        """
        # Before the instance-based refactor:
        # Use object.__setattr__ to avoid triggering __getattr__ during init.
        self._inner = inner
        config = runner.model_config.hf_text_config
        self._csa_ratio = int(getattr(config, "compress_ratio", 2))
        self._csa_raw_width = 2 * self._csa_ratio - 1
        self._csa_max_nblk_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
        )
        self._prefill_metadata: Optional[GlmCsaMetadata] = None
        self._graph_metadata_cache: dict[tuple[int, int], GlmCsaMetadata] = {}
        self._graph_indices: Optional[_GlmCsaGraphIndices] = None
        self._graph_tables: Optional[_GlmCsaGraphBlockTables] = None
        self._graph_max_bs = 0
        self._graph_max_tokens = 0

    def __getattr__(self, name):
        """Delegate unknown attributes to the inner full-attention backend.

        Called only when normal attribute lookup fails (i.e. the attribute is
        not defined on this class).  This lets the framework's generic backend
        queries (``forward_decode``, ``init_cuda_graph_state``, flag
        properties, …) pass through to the wrapped backend unchanged.
        """
        return getattr(object.__getattribute__(self, "_inner"), name)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._inner.init_cuda_graph_state(max_bs, max_num_tokens)
        self._graph_max_bs = max(self._graph_max_bs, max_bs)
        self._graph_max_tokens = max(self._graph_max_tokens, max_num_tokens)
        req_to_token = self._inner.req_to_token_pool.req_to_token
        device = req_to_token.device
        ratio = self._csa_ratio
        max_nblk = min(req_to_token.shape[1] // ratio, self._csa_max_nblk_cap)
        max_new = (max_num_tokens + ratio - 1) // ratio

        indices = self._graph_indices
        if (
            indices is None
            or indices.j_raw.device != device
            or indices.block_end.numel() < max_nblk
            or indices.i_new.numel() < max_new
            or indices.req_indices.numel() < max_num_tokens
        ):
            # Allocate outside capture so every graph can read these indices independently.
            new_indices = _GlmCsaGraphIndices.allocate(
                ratio, self._csa_raw_width, max_nblk, max_new, max_num_tokens, device
            )
            if indices is not None and indices.j_raw.device == device:
                new_indices._batch_layouts.update(indices._batch_layouts)
            self._graph_indices = indices = new_indices

        if max_bs > 0 and max_num_tokens > 0 and max_num_tokens % max_bs == 0:
            indices.prepare_batch_layout(max_bs, max_num_tokens // max_bs)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        """Eager entry point — delegate to inner, then CSA prep (graph-gated)."""
        self._inner.init_forward_metadata(forward_batch)
        self._prepare_csa_metadata(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> None:
        """Allocate CSA graph buffers before capture and delegate inner prep.

        Refresh CSA data inside the graph. Some pre-planned NPU replays
        restage inputs without calling this hook again.
        """
        self._inner.init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        if in_capture:
            self._prepare_graph_metadata(forward_batch, positions=None)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        """Graph-recordable metadata prep (inside graph, before model forward).

        This is where CSA's per-forward graph metadata is built: it runs inside
        ``with graph.capture()`` before the model's layer loop, so the
        layer-independent buffers (paged-slot gathers, block tables, raw-window
        indices, SFA cu_seqlens/req_indices, ghost mask) are ready when the
        first CSA layer reads them.  All device ops, no host sync — safe inside
        graph capture.
        """
        self._inner.init_forward_metadata_in_graph(forward_batch)
        self._prepare_csa_metadata(forward_batch)

    def _prepare_csa_metadata(self, forward_batch: ForwardBatch) -> None:
        """Build/refresh CSA graph metadata from ``forward_batch``.

        Uses ``forward_batch.positions`` (1D ``[T]``).  CSA's raw-window
        indexing is per-token (the three mrope dimensions share the same
        token position via ``expand``), so the 1D positions are correct even
        for mrope models — using ``mrope_positions`` (2D ``[3, T]``) would
        break the ``[T]``-shaped metadata buffers.

        Builds the prefill metadata for extend batches and the graph metadata
        for decode / target-verify; :meth:`prepare_graph_metadata` decides
        which.
        """
        positions = forward_batch.positions
        # Defensive: some code paths hand a 2D (mrope) positions tensor; CSA
        # only needs the 1D token positions.
        if positions.dim() > 1:
            positions = positions.reshape(-1)
        mode = forward_batch.forward_mode
        if mode.is_extend() and not mode.is_target_verify():
            self._prepare_prefill_metadata(forward_batch, positions)
            return
        self._prepare_graph_metadata(forward_batch, positions)

    def _prepare_graph_metadata(
        self, forward_batch: ForwardBatch, positions: Optional[torch.Tensor]
    ) -> None:
        """Build/refresh the per-forward CSA metadata shared by all CSA layers.

        With no positions, bind stable buffer views before capture. Each
        metadata instance keeps its views if a later capture needs more space.

        Called from :meth:`init_forward_metadata_in_graph` (the framework's
        standard graph-recordable metadata prep, which runs inside
        ``with graph.capture()`` before the model's layer loop) and from
        :meth:`init_forward_metadata` (the eager entry point).  Decode /
        target-verify publishes ``None`` unless the graph path will be taken,
        and its update is all device ops (no host sync, safe inside capture).

        ``positions`` is the same tensor the layers receive (already remapped
        for mrope if applicable), so the raw-window indices match the eager
        path.

        Prefill / extend builds the variable-length metadata here (the eager
        entry point runs this once per forward, before the layer loop); the
        graph path below is decode / target-verify only.
        """
        mode = forward_batch.forward_mode
        # Mirror the graph-path gate in forward(): the graph path requires
        # can_run_decode_cuda_graph + SFA + compressor_v2, and only serves
        # decode / target_verify. If any condition fails the layers take the
        # eager route, so there is no point building metadata here.
        #
        # DCP decode has its own graph-safe path that does NOT need the generic
        # SFA prefill op, so gate it on ``sfa_dcp_ready()`` — the same predicate
        # ``forward`` uses for DCP. Without this the metadata would be skipped
        # while a DCP graph path still runs, forcing a per-layer rebuild inside
        # graph capture (unstable buffer addresses).
        dcp_decode = (
            get_parallel().dcp_enabled and forward_batch.forward_mode.is_decode()
        )
        if not (
            getattr(forward_batch, "can_run_decode_cuda_graph", False)
            and (sfa_available() or (dcp_decode and sfa_dcp_ready()))
            and _compressor_impl() == "compressor_v2"
        ):
            return
        if not (mode.is_decode() or mode.is_target_verify()):
            return
        device = forward_batch.seq_lens.device
        ratio = self._csa_ratio
        raw_width = self._csa_raw_width
        if positions is None:
            req_to_token = self._inner.req_to_token_pool.req_to_token
            pool = self._inner.token_to_kv_pool
        else:
            req_to_token = get_req_to_token_pool().req_to_token
            pool = get_token_to_kv_pool()
        max_nblk = min(req_to_token.shape[1] // ratio, self._csa_max_nblk_cap)

        if mode.is_target_verify():
            spec_info = forward_batch.spec_info
            if spec_info is None:
                return
            dn = int(spec_info.draft_token_num)
            if dn <= 0:
                return
            is_verify = True
        else:
            dn = 1
            is_verify = False

        bs = forward_batch.batch_size
        key = (bs, dn)
        meta = self._graph_metadata_cache.get(key)
        if (
            meta is None
            or meta.max_nblk != max_nblk
            or meta.raw_width != raw_width
            or (positions is None and not meta._uses_shared_graph_tables)
        ):
            tables = None
            if positions is None:
                tables = self._graph_tables
                max_bs = max(bs, self._graph_max_bs)
                max_tokens = max(bs * dn, self._graph_max_tokens)
                if (
                    tables is None
                    or tables.comp_slots.device != device
                    or tables.comp_slots.shape[0] < max_bs
                    or tables.comp_slots.shape[1] != max_nblk
                    or tables.csa_block_table_q.shape[0] < max_tokens
                ):
                    tables = _GlmCsaGraphBlockTables.allocate(
                        max_bs, max_tokens, max_nblk, pool, device
                    )
                    self._graph_tables = tables
            meta = GlmCsaMetadata(
                bs,
                dn,
                max_nblk,
                raw_width,
                ratio,
                device,
                graph_indices=self._graph_indices,
                graph_tables=tables,
            )
            self._graph_metadata_cache[key] = meta
        if positions is not None:
            meta.update(forward_batch, req_to_token, positions, pool, ratio, is_verify)

    def _get_graph_metadata(self, bs: int, dn: int) -> Optional[GlmCsaMetadata]:
        return self._graph_metadata_cache.get((bs, dn))

    def _prepare_prefill_metadata(
        self, forward_batch: ForwardBatch, positions: torch.Tensor
    ) -> None:
        """Build/refresh the variable-length prefill metadata.

        Runs once per forward from the eager ``init_forward_metadata`` entry
        (prefill does not use the decode graph capture path), so the host-side
        reads in :meth:`GlmCsaMetadata.update_prefill` are safe.
        """
        device = forward_batch.seq_lens.device
        ratio = self._csa_ratio
        raw_width = self._csa_raw_width
        req_to_token = get_req_to_token_pool().req_to_token
        max_nblk = req_to_token.shape[1] // ratio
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
            self._prefill_metadata = meta
        meta.update_prefill(forward_batch, req_to_token, positions, pool, ratio)

    # ------------------------------------------------------------------
    # raw-window gathers (eager path)
    # ------------------------------------------------------------------
    @staticmethod
    def raw_window_indices(
        layer, positions: torch.Tensor, raw_cache_start: int
    ) -> torch.Tensor:
        ratio = layer.compress_ratio
        width = layer.raw_width
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        j = torch.arange(width, device=positions.device)
        abs_idx = raw_start[:, None] + j[None, :]
        valid = abs_idx <= positions[:, None]
        local = abs_idx - raw_cache_start
        return torch.where(valid, local, torch.full_like(local, -1)).long()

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
    @staticmethod
    def attend(
        layer,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk: torch.Tensor,
    ) -> torch.Tensor:
        """NoPE sparse attention over the gathered raw + compressed KV.

        q: ``[L, H, D]``, kv: ``[N, D]``, topk: ``[L, K]``.  Chunk the query
        axis so the gathered ``[L, K, D]`` KV and ``[L, H, K]`` scores stay
        bounded for long prefills.
        """
        head_dim = layer.head_dim
        num_q = q.shape[0]
        if topk.shape[1] == 0 or kv.shape[0] == 0:
            return q.new_zeros((num_q, q.shape[1], head_dim))

        sink = _local_attn_sink(layer).float().view(1, -1, 1)
        softmax_scale = layer.softmax_scale
        out = q.new_empty((num_q, q.shape[1], head_dim))
        chunk = 256
        for start in range(0, num_q, chunk):
            end = min(start + chunk, num_q)
            tk = topk[start:end]
            valid = tk >= 0
            safe = tk.clamp(min=0)
            selected = kv[safe].masked_fill(~valid.unsqueeze(-1), 0)  # [c, K, D]
            # One fp32 copy shared by the score and the output einsum.
            selected_f = selected.float()

            scores = torch.einsum("lhd,lkd->lhk", q[start:end].float(), selected_f)
            scores = scores * softmax_scale
            scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))

            scores_with_sink = torch.cat(
                [scores, sink.expand(end - start, -1, 1)], dim=-1
            )
            prob = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
            prob = prob.masked_fill(~valid.unsqueeze(1), 0)
            out[start:end] = torch.einsum(
                "lhk,lkd->lhd", prob, selected_f
            ).to(q.dtype)
        return out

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
        if _compressor_impl() == "eager":
            GlmCsaAttnBackend._compress_and_scatter_eager(
                layer, x, pool, req_to_token, rp, cu_seqlens, seqused, start_pos
            )
            return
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
    def _compress_and_scatter_eager(
        layer,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
    ) -> None:
        """PyTorch reference for the fused compressor (``COMPRESSOR_IMPL=eager``).

        Writes the same ring-addressed fp32 state rows and the same compressed
        blocks as ``compressor_v2``.  It walks the batch on the host, so it is
        only used outside graph capture.

        Ordering matters: the overlap tail is read from the ring *before* this
        chunk's rows are written.  A chunk longer than the ring wraps over its
        own earlier rows, so writing first would overwrite the very tail the
        first block needs.  The block's own rows are sliced from the
        projections computed above rather than read back from the ring, for the
        same reason.
        """
        ratio = layer.compress_ratio
        head_dim = layer.head_dim
        indexer_head_dim = layer.indexer.head_dim
        li = pool.csa_index(layer.layer_id)
        kv, sc = layer.compressor.project(x)
        ikv, isc = layer.indexer.compressor.project(x)
        kv = kv.float()
        sc = sc.float()
        ikv = ikv.float()
        isc = isc.float()

        # One host read for the whole batch instead of two ``aten::item``
        # calls per request.
        seqused_l = seqused.tolist()
        start_pos_l = start_pos.tolist()
        offset = 0
        for i in range(len(seqused_l)):
            n = seqused_l[i]
            sp = start_pos_l[i]
            if n <= 0:
                continue
            if sp < 0:
                # DP padding ghost: one token, no cache, no state write.
                offset += n
                continue

            rpi = rp[i]
            b_start = sp // ratio
            b_end = (sp + n) // ratio
            nb = b_end - b_start
            pos_start = b_start * ratio

            # Overlap tail of the block before this chunk's first one, read
            # before the ring is written (see the docstring).
            if nb > 0 and b_start > 0:
                prev_positions = torch.arange(
                    pos_start - ratio, pos_start, device=x.device
                )
                prev_loc = pool.csa_state_loc(
                    torch.full_like(prev_positions, rpi), prev_positions
                )
                prev_rows = pool.csa_state[li][prev_loc]
                prev_kv = prev_rows[:, : 2 * head_dim]
                prev_sc = prev_rows[:, 2 * head_dim :]
                iprev_rows = pool.csa_idx_state[li][prev_loc]
                iprev_kv = iprev_rows[:, : 2 * indexer_head_dim]
                iprev_sc = iprev_rows[:, 2 * indexer_head_dim :]
            else:
                prev_kv = prev_sc = iprev_kv = iprev_sc = None

            # Now publish this chunk's projections into the ring.
            positions = torch.arange(sp, sp + n, device=x.device)
            state_loc = pool.csa_state_loc(
                torch.full_like(positions, rpi), positions
            )
            rows = torch.cat([kv[offset : offset + n], sc[offset : offset + n]], dim=-1)
            irows = torch.cat(
                [ikv[offset : offset + n], isc[offset : offset + n]], dim=-1
            )
            pool.csa_state[li][state_loc] = rows
            pool.csa_idx_state[li][state_loc] = irows

            if nb > 0:
                # Block rows come straight from this chunk.  The span
                # [pos_start, b_end*ratio) always ends inside the chunk because
                # b_end*ratio <= sp + n.
                local_start = pos_start - sp
                local_end = b_end * ratio - sp
                sl = slice(offset + local_start, offset + local_end)
                shape = (nb, ratio, -1)
                kv_b = kv[sl].view(shape)
                sc_b = sc[sl].view(shape)
                idx_kv_b = ikv[sl].view(shape)
                idx_sc_b = isc[sl].view(shape)

                comp = layer.compressor.compress_blocks(
                    kv_b, sc_b, prev_kv, prev_sc
                )
                idx_comp = layer.indexer.compressor.compress_blocks(
                    idx_kv_b, idx_sc_b, iprev_kv, iprev_sc
                )

                comp_slots = req_to_token[
                    rpi,
                    (b_start + 1) * ratio - 1 : b_end * ratio : ratio,
                ].to(torch.long)
                pool.set_csa_comp(layer.layer_id, comp_slots, comp, idx_comp)

            offset += n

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
    def forward_graph(
        self,
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: GlmCsaTokenToKVPool,
        dcp_decode: bool = False,
    ) -> torch.Tensor:
        """Unified pure-device decode / target-verify path for graph replay.

        Decode contributes one query row per request (``dn = 1``); target
        verify contributes ``dn = draft_token_num`` rows.  Both go through the
        same code: every query row is treated as its own SFA "request", so the
        fused decode operator call is identical and only the batch size
        ``T = B * dn`` differs.

        Layer-independent metadata (paged-slot gathers, block-table builds,
        raw-window indices, SFA cu_seqlens/req_indices, ghost mask) is built
        once per forward by :meth:`prepare_graph_metadata` and read here via
        :meth:`get_graph_metadata`; this layer only does the layer-dependent
        cache gathers (raw KV, indexer keys, comp cache), the compressor write,
        the indexer call, the SFA attention.

        No ``.tolist()``, no per-request python loop, no host sync.  Shapes are
        fixed by capture-time constants (``dn``, ``B``, ``raw_width``,
        ``max_nblk``, ``index_topk``).

        Returns ``[T, n_local_heads, head_dim]`` (before the output projection,
        which the model layer runs).
        """
        B = forward_batch.batch_size
        device = x.device
        ratio = layer.compress_ratio
        req_to_token = get_req_to_token_pool().req_to_token

        # Decode's seq_lens includes the new token; target-verify's excludes
        # the draft window.
        if forward_batch.forward_mode.is_target_verify():
            dn = int(forward_batch.spec_info.draft_token_num)
            assert dn > 0, "TARGET_VERIFY graph path needs draft_token_num > 0"
            is_verify = True
        else:
            dn = 1
            is_verify = False
        T = B * dn
        assert T == x.shape[0], (T, x.shape[0])

        # Layer-independent metadata, built once per forward by
        # prepare_graph_metadata. Has a fallback for standalone eager tests.
        meta = self._get_graph_metadata(B, dn)
        if meta is None:
            max_nblk_cap = int(
                os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
            )
            meta = GlmCsaMetadata(
                B,
                dn,
                min(req_to_token.shape[1] // ratio, max_nblk_cap),
                layer.raw_width,
                ratio,
                device,
                graph_indices=self._graph_indices,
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

        # ------------------------------------------------------------------
        # 3. Indexer (layer-dependent: reads this layer's key_view). The
        #    block table (page-indexed, expanded to T) is shared.  The indexer
        #    key cache is full under DCP (only the SFA comp cache is sharded),
        #    so every path ranks the whole compressed history and returns
        #    global block ids.
        # ------------------------------------------------------------------
        if pool.csa_indexer_p128:
            # MXFP8 path: score the packed 132B-row cache with ``mxfp8_mqa``.  The
            # request-level page table (``meta.block_table`` is already [B, P])
            # and the per-row request id (``meta.row_request``) are built in
            # ``update``.  The workspace + logits buffers are capture-fixed, so
            # they are resolved once per (batch, page width) here.
            workspace, logits_out = self._mxfp8_scratch(
                meta, meta.block_table, x.shape[0]
            )
            comp_idx = layer.indexer.forward_npu_mxfp8(
                x=x,
                qr=q_lora,
                positions=positions,
                fused_cache=pool.indexer_key_view(layer.layer_id),
                block_table=meta.block_table,
                row_request=meta.row_request,
                ratio=ratio,
                visible=meta.indexer_key_lens,
                workspace=workspace,
                logits_out=logits_out,
                mode="decode",
            ).to(torch.int32)                                      # [T, K]
        else:
            comp_idx = layer.indexer.forward_npu(
                x=x,
                qr=q_lora,
                positions=positions,
                key_view=pool.indexer_key_view(layer.layer_id),
                block_table=meta.block_table_q,
                num_blocks=meta.max_nblk,
                ratio=ratio,
                key_lens=meta.indexer_key_lens,
                cu_seqlens_q=meta.indexer_cu_seqlens_q,
            ).to(torch.int32)                                      # [T, K]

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
            op = sfa_decode_op()
            if op is None:
                raise RuntimeError(
                    "SFA decode op unavailable on the graph path "
                    "(sfa_available() should have gated entry)"
                )
            out = op(
                q.contiguous(),                                    # [T,H,D]
                meta.cu_seqlens_q,                                 # [T+1]
                meta.req_indices,                                  # [T]
                raw_kv.contiguous(),                               # [T,W,D]
                pool.comp_cache_view(layer.layer_id).contiguous(), # [M,1,1,D]
                meta.csa_block_table_q,                            # [T,P]
                meta.raw_idx,                                      # [T,W]
                comp_idx,                                          # [T,K]
                float(layer.softmax_scale),
                _local_attn_sink(layer).to(torch.float32).reshape(-1).contiguous(),
                decode=True,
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

        # DCP decode only runs on the fused SFA op (sink-free + LSE); the
        # entry gates ensure it is available, so there is no fallback here.
        if not sfa_dcp_ready():
            require_sfa_dcp("decode graph path")
        out_r, lse_r = sfa_partial_op(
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
    # eager path (prefill / EXTEND / MIXED / fallback)
    # ------------------------------------------------------------------
    def forward_eager(
        self,
        layer,
        q: torch.Tensor,           # [T, H, D]
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: GlmCsaTokenToKVPool,
        dcp_decode: bool = False,
    ) -> torch.Tensor:
        """Host-side per-request reference path.

        Used for prefill / EXTEND / MIXED and as a fallback when the graph
        path is disabled (no SFA, eager compressor, or non-decode/verify
        mode). Walks the batch on the host, so it is graph-breaking and must
        not run inside capture/replay.

        The work is split into phases, each in its own ``_eager_*`` helper:

        1. :meth:`_eager_batch_layout` -- per-request row layout + host mirrors.
        2. :meth:`_eager_prepare_raw_window` -- prefill chunk projection and the
           pre-write ring snapshot.
        3. :meth:`_eager_compress` -- one fused compressor call for the batch.
        4. :meth:`_eager_index_meta` -- per-request compressed-block metadata.
        5. :meth:`_eager_batched_indexer` -- the fewest fused indexer calls.
        6. :meth:`_eager_attention` -- per-request SFA / eager attention.

        Returns ``[T, n_local_heads, head_dim]`` (before the output
        projection, which the model layer runs).
        """
        req_to_token = get_req_to_token_pool().req_to_token
        batch = self._eager_batch_layout(forward_batch, x)

        # The prefill raw window is built from this chunk's own ``wkv``
        # projection; snapshot the ring before the compressor writes it.
        raw_chunk = None
        ring_raw = None
        if batch.is_prefill:
            raw_chunk, ring_raw = self._eager_prepare_raw_window(
                layer, x, pool, batch.rp_t
            )

        self._eager_compress(layer, x, pool, req_to_token, batch)

        # SFA has a separate variable-length prefill operator; use it for
        # extend / chunked-prefill only when explicitly opted in.  Under DCP
        # the SFA comp cache is sharded, so the prefill operator would only see
        # this rank's slice; prefill instead uses the eager path over the
        # gathered full comp history.
        if pool.csa_kv_mxfp8:
            # The packed-MX prefill runtime only accepts H in {16,64,128},
            # head_dim 512 and MX32 rows; anything else falls back to eager.
            prefill_sfa = (
                sfa_prefill_mxfp8_available()
                and pool.csa_mx_block == 32
                and q.shape[2] == 512
                and q.shape[1] in (16, 64, 128)
                # Kernel budget: comp_idx width <= 1024 and
                # raw_idx(3) + comp_idx(index_topk) <= 1056.
                and getattr(getattr(layer, "indexer", None), "index_topk", 0)
                <= 1024
                and getattr(getattr(layer, "indexer", None), "index_topk", 0) + 3
                <= 1056
            )
        else:
            prefill_sfa = sfa_prefill_available()
        use_sfa = (sfa_available() and batch.is_decode) or (
            prefill_sfa
            and batch.is_prefill
            and not get_parallel().dcp_enabled
        )
        # Zero-init only when DP attention padded the batch with ghost rows
        # (seq_len == 0) that the per-request loop never writes.  Those rows
        # flow into wo_b's attn_tp all-reduce and the MoE a2a, where a NaN/Inf
        # would escape the row boundary and could poison collective
        # communication.  Zeros keep them inert; without ghosts ``empty_like``
        # avoids a full-buffer memset that the loop would overwrite anyway.
        # Prefill reuses the value ``update_prefill`` already computed.
        glm_meta = self._prefill_metadata
        if (
            glm_meta is not None
            and glm_meta.is_prefill
            and glm_meta.bs == batch.batch_size
            and glm_meta.T == q.shape[0]
        ):
            has_ghost = glm_meta.has_ghost
        else:
            has_ghost = any(
                length == 0 or total_len == 0
                for total_len, length in zip(batch.seq_lens, batch.lens)
            ) or sum(batch.lens) != q.shape[0]

        meta = self._eager_index_meta(layer, pool, req_to_token, batch)
        comp_idx_all, idx_is_local = self._eager_batched_indexer(
            layer, x, q_lora, positions, batch, meta
        )
        return self._eager_attention(
            layer,
            q,
            x,
            q_lora,
            positions,
            pool,
            batch,
            meta,
            comp_idx_all,
            idx_is_local,
            raw_chunk,
            ring_raw,
            use_sfa,
            has_ghost,
            dcp_decode,
        )

    # ------------------------------------------------------------------
    # eager path phases (called by forward_eager)
    # ------------------------------------------------------------------
    def _eager_batch_layout(self, forward_batch, x) -> _EagerBatch:
        """Resolve the per-request row layout of an eager batch.

        Builds the device-side compressor inputs (``rp_t`` / ``seq_lens_t`` /
        ``lens_t``) and the host mirrors the per-request loop needs, so the
        rest of the eager path never re-derives them.
        """
        # Prefill reuses the per-forward metadata built once by
        # ``prepare_graph_metadata``; only fall through to the inline build
        # when it is absent (decode/verify eager, or standalone tests).
        meta = self._prefill_metadata
        if (
            meta is not None
            and meta.is_prefill
            and meta.bs == forward_batch.batch_size
            and meta.T == x.shape[0]
        ):
            return _EagerBatch(
                rp_t=meta.reqs,
                seq_lens_t=meta.seq_lens,
                batch_size=meta.bs,
                reqs=meta.reqs_list,
                seq_lens=meta.seq_lens_list,
                lens=meta.lens_list,
                lens_t=meta.lens,
                is_decode=False,
                is_prefill=True,
            )
        # Build the compressor metadata on device from the tensors the batch
        # already carries.  This path runs once per layer, so doing the
        # ``cumsum`` / ``start_pos`` arithmetic on device avoids a per-layer
        # host-side python loop plus an H2D copy of the result.
        rp_t = forward_batch.req_pool_indices.to(torch.int64)
        seq_lens_t = forward_batch.seq_lens.to(torch.int32)
        batch_size = rp_t.shape[0]

        # Host mirrors for the per-request loop.  Prefer the CPU copies the
        # scheduler maintains so this is a plain host read (no D2H); only fall
        # back to ``.tolist()`` when a mirror is absent.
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

        mode = forward_batch.forward_mode
        if mode.is_decode():
            lens = [1] * batch_size
            lens_t = torch.ones(batch_size, dtype=torch.int32, device=x.device)
        elif mode.is_target_verify():
            # NPU target-verify: seq_lens excludes the draft window; each
            # request contributes spec_info.draft_token_num rows.
            draft_n = int(forward_batch.spec_info.draft_token_num)
            lens = [draft_n] * batch_size
            lens_t = torch.full(
                (batch_size,), draft_n, dtype=torch.int32, device=x.device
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
                else torch.tensor(lens, dtype=torch.int32, device=x.device)
            )
            if lens_t.numel() < batch_size:
                lens_t = torch.cat(
                    [
                        lens_t,
                        torch.ones(
                            batch_size - lens_t.numel(),
                            dtype=torch.int32,
                            device=x.device,
                        ),
                    ]
                )

        # Chunked prefill (MIXED) shares the extend row layout.  TARGET_VERIFY
        # also reports ``is_extend()`` but has its own graph/eager handling, so
        # exclude it here.
        return _EagerBatch(
            rp_t=rp_t,
            seq_lens_t=seq_lens_t,
            batch_size=batch_size,
            reqs=reqs,
            seq_lens=seq_lens,
            lens=lens,
            lens_t=lens_t,
            is_decode=mode.is_decode(),
            is_prefill=mode.is_extend() and not mode.is_target_verify(),
        )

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

    def _eager_compress(self, layer, x, pool, req_to_token, batch) -> None:
        """One fused compressor call for the whole batch (TH layout).

        It writes the fp32 state rows that the raw window and the next
        forward's prefix reuse read back.
        """
        # Prefill: reuse the ghost-cleaned inputs / cycle table / row->slot
        # grid that ``update_prefill`` built once per forward.
        meta = self._prefill_metadata
        if (
            meta is not None
            and meta.is_prefill
            and meta.bs == batch.batch_size
            and meta.T == x.shape[0]
        ):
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
            return

        cu_seqlens = torch.zeros(
            batch.batch_size + 1, dtype=torch.int32, device=x.device
        )
        cu_seqlens[1:] = batch.lens_t.cumsum(0)
        start_pos = batch.seq_lens_t - batch.lens_t
        # ``ceil(length / ratio)`` is a safe upper bound for the number of
        # blocks a request can complete; it only needs the host-side ``lens``
        # list, so no device sync is required.  ``_row_to_slot`` masks the
        # extra columns out.
        max_new = max(
            (
                (length + layer.compress_ratio - 1) // layer.compress_ratio
                for length in batch.lens
            ),
            default=0,
        )
        self.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            batch.rp_t,
            cu_seqlens,
            batch.lens_t,
            start_pos,
            max_new,
        )

    def _eager_index_meta(self, layer, pool, req_to_token, batch) -> _EagerIndexMeta:
        """Per-request compressed-block metadata for the attention loop.

        Also decides which fused indexer can serve the batch: the page tables
        are only built for ``lightning_indexer`` (``csa_indexer.o`` fuses from
        raw hidden states and never reads them).
        """
        # The indexer key view is needed by BOTH fused scorers: the bf16
        # ``lightning_indexer`` and the MXFP8 132B-row ``mxfp8_mqa`` path.
        # ``use_npu_indexer`` only reflects the former, so also take it whenever
        # the pool stores the MXFP8 layout -- otherwise a 132B-row run whose
        # ``use_npu_indexer`` is False would leave ``key_view=None`` and hand a
        # missing/bf16 buffer to ``score_paged`` (shape mismatch).
        key_view = (
            pool.indexer_key_view(layer.layer_id)
            if (layer.indexer.use_npu_indexer() or pool.csa_indexer_p128)
            else None
        )
        batched = (
            batch.is_prefill
            and key_view is not None
            and not layer.indexer.use_indexer_opentile()
        )
        batched_opentile = batch.is_prefill and layer.indexer.use_indexer_opentile()

        # Prefill reuses the per-request gathers ``update_prefill`` already did
        # (same req_to_token / reqs / seq_lens inputs, so the results match).
        glm_meta = self._prefill_metadata
        use_meta = (
            glm_meta is not None
            and glm_meta.is_prefill
            and glm_meta.bs == batch.batch_size
            and glm_meta.T == sum(batch.lens)
        )

        device = req_to_token.device
        comp_slots = [None] * batch.batch_size
        block_ids = [None] * batch.batch_size
        pages = [None] * batch.batch_size
        nblk = [0] * batch.batch_size
        req_offsets = [0] * batch.batch_size
        real_reqs = []
        offset = 0
        for req_i, (rp, total_len, length) in enumerate(
            zip(batch.reqs, batch.seq_lens, batch.lens)
        ):
            # DP attention pads every rank to the same batch shape, so padded
            # rows arrive as ghost requests: seq_len == 0 but a decode token
            # count of 1.  They carry no cache and must be skipped.
            if length == 0 or total_len == 0:
                continue
            req_offsets[req_i] = offset
            offset += length
            real_reqs.append(req_i)

            if use_meta:
                nblk[req_i] = glm_meta.req_nblk[req_i]
                comp_slots[req_i] = glm_meta.req_comp_slots[req_i]
                block_ids[req_i] = glm_meta.req_block_ids[req_i]
                # ``update_prefill`` always builds the page table; the upstream
                # contract only keeps it for the batched lightning_indexer path.
                pages[req_i] = (
                    glm_meta.req_pages[req_i]
                    if batched or glm_meta.req_nblk[req_i] == 0
                    else None
                )
                continue

            n = total_len // layer.compress_ratio
            nblk[req_i] = n
            if n > 0:
                b = torch.arange(n, device=device)
                block_end = ((b + 1) * layer.compress_ratio - 1).long()
                # 1-D gather instead of ``req_to_token[rp, block_end]``: the
                # scalar rp broadcast against [nblk] forces aclnn Index onto
                # its AI CPU kernel.
                ctx = req_to_token.shape[1]
                lin = int(rp) * ctx + block_end
                slots = req_to_token.view(-1).gather(0, lin).to(torch.long)
                comp_slots[req_i] = slots
                block_ids[req_i] = (slots // layer.compress_ratio).to(torch.int32)
                # The page table is needed by the batched indexer, and by the
                # DCP decode path which ranks the full history through the
                # fused indexer directly (``meta.pages``).
                pages[req_i] = (
                    pool.indexer_page_table(
                        slots,
                        check_align=True,
                        block_ids=block_ids[req_i],
                    )
                    if (batched or key_view is not None)
                    else None
                )
            else:
                comp_slots[req_i] = torch.empty(0, dtype=torch.long, device=device)
                block_ids[req_i] = torch.empty(0, dtype=torch.int32, device=device)
                pages[req_i] = torch.empty(0, dtype=torch.int32, device=device)

        # Request-level page table + per-row request index for the MXFP8 MQA
        # operator.  Padded page columns / the ghost-dropped request order come
        # from the per-forward metadata when available.
        block_table_real = None
        row_request = None
        if key_view is not None and use_meta and glm_meta.block_table_real is not None:
            block_table_real = glm_meta.block_table_real
            row_request = glm_meta.row_request[: offset]

        return _EagerIndexMeta(
            comp_slots=comp_slots,
            block_ids=block_ids,
            pages=pages,
            nblk=nblk,
            real_reqs=real_reqs,
            req_offsets=req_offsets,
            total_real=offset,
            key_view=key_view,
            batched=batched,
            batched_opentile=batched_opentile,
            indexer_buckets=(
                glm_meta.indexer_buckets if use_meta else None
            ),
            block_table_real=block_table_real,
            row_request=row_request,
        )

    def _eager_batched_indexer(self, layer, x, q_lora, positions, batch, meta):
        """Rank the compressed history in as few fused calls as possible.

        ``lightning_indexer`` scores pre-compressed blocks from the pool and
        covers every real request; ``csa_indexer.o`` fuses from raw hidden
        states and covers only initial-prefill requests (``prefix_len == 0``).
        Both return request-local block ids, so the attention loop must not
        undo a raw-window offset on them.  Requests neither path covers keep
        the per-request call in the loop.

        Returns ``(comp_idx_all, idx_is_local)``; ``comp_idx_all`` is ``None``
        when no batched path applies.
        """
        comp_idx_all = None
        idx_is_local = [False] * batch.batch_size

        if meta.batched:
            # MXFP8 path: score all real prefill rows in one ``score_paged`` call.
            # The request-level table + per-row request id let one launch cover
            # every request; columns are request-relative block ids, so the rows
            # are ``idx_is_local`` (the attention loop must not add a raw offset).
            if (
                indexer_p128_enabled()
                and meta.block_table_real is not None
                and meta.row_request is not None
            ):
                ratio = layer.compress_ratio
                total = meta.total_real
                visible = ((positions[:total] + 1) // ratio).to(torch.int32)
                # Trim the request-level table to the pages actually reachable
                # (ceil(max visible / 128)).  ``score_paged`` sizes its logits
                # buffer and per-request base from the table's page span, so a
                # table widened by one long request would make every short row
                # scan the full width; trimming keeps a long prefill's logits
                # to the real history instead of ``max(P_i)*128``.  A request
                # with ``L`` tokens has comp blocks ``0..L//ratio``, so its max
                # ``visible = L // ratio`` -- computed from the host ``seq_lens``
                # list (``_EagerBatch`` already keeps it on CPU) to avoid a
                # device ``.item()`` sync every forward.
                max_visible = max(
                    (
                        int(total_len) // ratio
                        for total_len, length in zip(batch.seq_lens, batch.lens)
                        if length > 0 and total_len > 0
                    ),
                    default=0,
                )
                page_width = max(1, (max_visible + 127) // 128)
                block_table = meta.block_table_real[:, :page_width]
                workspace, logits_out = self._mxfp8_scratch(
                    self._prefill_metadata,
                    block_table,
                    total,
                )
                comp_idx_all = layer.indexer.forward_npu_mxfp8(
                    x=x[:total],
                    qr=q_lora[:total],
                    positions=positions[:total],
                    fused_cache=meta.key_view,
                    block_table=block_table,
                    row_request=meta.row_request[:total],
                    ratio=ratio,
                    visible=visible,
                    workspace=workspace,
                    logits_out=logits_out,
                    mode="prefill",
                ).to(torch.int32)
                for req_i in meta.real_reqs:
                    idx_is_local[req_i] = True
                return comp_idx_all, idx_is_local
            real_pages = [meta.pages[i] for i in meta.real_reqs]
            real_counts = [meta.nblk[i] for i in meta.real_reqs]
            real_lens = [batch.lens[i] for i in meta.real_reqs]
            # Build the bucket plan on the first layer that needs it; later
            # layers reuse the cached copy on the shared metadata.
            buckets = meta.indexer_buckets
            if buckets is None:
                glm_meta = self._prefill_metadata
                if (
                    glm_meta is not None
                    and glm_meta.is_prefill
                    and glm_meta.bs == batch.batch_size
                    and glm_meta.T == sum(batch.lens)
                ):
                    buckets = glm_meta._build_indexer_buckets(
                        glm_meta.req_pages,
                        glm_meta.req_nblk,
                        glm_meta.lens_list,
                        glm_meta.seq_lens_list,
                        positions,
                        x.device,
                    )
                    glm_meta.indexer_buckets = buckets
            idx_q_all, idx_w_all = layer.indexer._projections(
                x[: meta.total_real], q_lora[: meta.total_real], fused=True
            )
            comp_idx_all = layer.indexer.forward_npu_batched(
                q=idx_q_all,
                weights=idx_w_all,
                positions=positions[: meta.total_real],
                key_view=meta.key_view,
                block_tables=real_pages,
                block_counts=real_counts,
                lens=real_lens,
                ratio=layer.compress_ratio,
                bucket_size=_INDEXER_BUCKET_SIZE,
                buckets=buckets,
            )
            for req_i in meta.real_reqs:
                idx_is_local[req_i] = True
        elif meta.batched_opentile:
            # Only requests whose full sequence is in this chunk can be fused
            # from raw hidden states; chunked-prefill rows fall back below.
            sel_reqs = [
                i
                for i in meta.real_reqs
                if batch.seq_lens[i] - batch.lens[i] == 0
            ]
            if sel_reqs:
                if sel_reqs == meta.real_reqs:
                    sel_x = x[: meta.total_real]
                    sel_qr = q_lora[: meta.total_real]
                else:
                    sel_x = torch.cat(
                        [
                            x[meta.req_offsets[i] : meta.req_offsets[i] + batch.lens[i]]
                            for i in sel_reqs
                        ],
                        dim=0,
                    )
                    sel_qr = torch.cat(
                        [
                            q_lora[
                                meta.req_offsets[i] : meta.req_offsets[i] + batch.lens[i]
                            ]
                            for i in sel_reqs
                        ],
                        dim=0,
                    )
                sel_lens = torch.tensor(
                    [batch.lens[i] for i in sel_reqs],
                    dtype=torch.int32,
                    device=x.device,
                )
                idx_opentile = layer.indexer.forward_indexer_opentile_batched(
                    sel_x, sel_qr, sel_lens, layer.compress_ratio
                )
                comp_idx_all = torch.full(
                    (meta.total_real, layer.indexer.index_topk),
                    -1,
                    dtype=torch.long,
                    device=x.device,
                )
                sel_off = 0
                for i in sel_reqs:
                    length = batch.lens[i]
                    start = meta.req_offsets[i]
                    comp_idx_all[start : start + length] = idx_opentile[
                        sel_off : sel_off + length
                    ]
                    sel_off += length
                    idx_is_local[i] = True

        return comp_idx_all, idx_is_local

    def _eager_attention(
        self,
        layer,
        q,
        x,
        q_lora,
        positions,
        pool,
        batch,
        meta,
        comp_idx_all,
        idx_is_local,
        raw_chunk,
        ring_raw,
        use_sfa,
        has_ghost,
        dcp_decode,
    ):
        """Run the per-request attention (SFA or eager ``attend``) and return.

        Ghost rows are skipped; when SFA is used its output is written back
        into the pre-sliced buffer so a DP-padded batch keeps its full row
        count.
        """
        dcp_enabled = get_parallel().dcp_enabled
        indexer_key_view = meta.key_view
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

        # Prefill under DCP runs replicated compute over the whole compressed
        # history, but the SFA comp cache holds only this rank's shard.  Gather
        # the full comp rows once for the batch (one all-reduce) and split them
        # back per request.  The indexer key cache is full in phase 1, so it
        # needs no gather.
        gathered_comp = [None] * batch.batch_size
        if dcp_enabled and batch.is_prefill:
            parallel = get_parallel()
            nonempty = [
                (req_i, s)
                for req_i, s in enumerate(meta.comp_slots)
                if s is not None and s.numel()
            ]
            if nonempty:
                all_slots = torch.cat([s for _, s in nonempty])
                full_comp = pool.gather_csa_comp(
                    layer.layer_id, all_slots, parallel.dcp_group
                )
                off = 0
                for req_i, s in nonempty:
                    gathered_comp[req_i] = full_comp[off : off + s.numel()]
                    off += s.numel()

        # Prefill raw-window indices come from the shared per-forward metadata;
        # decode/verify build them inline in ``raw_window_by_query``.
        glm_meta = self._prefill_metadata
        raw_index = None
        if (
            glm_meta is not None
            and glm_meta.is_prefill
            and glm_meta.bs == batch.batch_size
            and glm_meta.T == q.shape[0]
        ):
            raw_index = glm_meta.raw_prefill

        # ``out`` is consumed by this layer's wo_a/wo_b and never held across
        # layers, so prefill reuses one per-forward scratch buffer.  Ghost rows
        # are never written; a zeros buffer keeps them inert.
        if glm_meta is not None and raw_index is not None:
            out = glm_meta.attn_out
            if (
                out is None
                or out.shape != q.shape
                or out.dtype != q.dtype
                or glm_meta.attn_out_has_ghost != has_ghost
            ):
                out = torch.zeros_like(q) if has_ghost else torch.empty_like(q)
                glm_meta.attn_out = out
                glm_meta.attn_out_has_ghost = has_ghost
        else:
            out = torch.zeros_like(q) if has_ghost else torch.empty_like(q)

        # SFA input lists: the layer-independent parts (lens / block ids /
        # raw-window indices) come from the metadata; only this layer's raw_kv
        # and comp_idx are appended in the loop.
        sfa_raw_windows = []
        sfa_comp_indices = []
        if use_sfa:
            real_reqs = meta.real_reqs
            sfa_lens = [batch.lens[i] for i in real_reqs]
            sfa_block_tables = [meta.block_ids[i] for i in real_reqs]
            sfa_raw_indices = (
                [raw_index[i].raw_idx for i in real_reqs]
                if raw_index is not None
                else [None] * len(real_reqs)
            )
        else:
            sfa_lens = []
            sfa_block_tables = []
            sfa_raw_indices = []
        sfa_k = 0

        for req_i, (rp, total_len, length) in enumerate(
            zip(batch.reqs, batch.seq_lens, batch.lens)
        ):
            if length == 0 or total_len == 0:
                continue
            # ``req_offsets`` is the layer-independent row offset that
            # ``_eager_index_meta`` already computed; no per-layer accumulation.
            offset = meta.req_offsets[req_i]
            end = offset + length
            prefix_len = total_len - length
            pos_i = positions[offset:end]
            q_i = q[offset:end]
            comp_slots = meta.comp_slots[req_i]
            nblk = meta.nblk[req_i]

            # The eager ``attend`` path needs the gathered compressed rows;
            # SFA reads them straight from the pool via ``block_ids``.
            if use_sfa or nblk == 0:
                comp = None
                idx_comp = None
            elif gathered_comp[req_i] is not None:
                # Prefill under DCP: full comp history for replicated compute.
                # The indexer key cache is full, so read its rows directly
                # (the comp rows come from the cross-rank gather).
                comp = gathered_comp[req_i]
                idx_comp = pool.get_csa_comp(layer.layer_id, comp_slots)[1]
            else:
                comp, idx_comp = pool.get_csa_comp(layer.layer_id, comp_slots)

            # Raw window: ``raw_idx`` is a local offset into the gather, so the
            # run it indexes is sized by the window, not by the chunk length.
            # Prefill reads this chunk's projection (the ring is too small for
            # a long chunk); decode/verify read the ring.
            if batch.is_prefill:
                raw_kv, raw_idx = self.raw_window_by_query_prefill(
                    layer,
                    pos_i,
                    prefix_len,
                    offset,
                    raw_chunk,
                    ring_raw[req_i],
                    index=None if raw_index is None else raw_index[req_i],
                )
                if pool.csa_kv_mxfp8:
                    # Pack the per-query window so the packed-MX SFA kernel can
                    # read it.  ``raw_chunk`` is the bf16 projection, and the
                    # kernel wants ``uint8 [.., D + D/32]`` rows, so quantize
                    # here.  The eager ``attend`` fallback dequantizes again
                    # below, keeping that path on the same bf16 rows as before.
                    raw_kv = mx_quant_rows(raw_kv, pool.csa_mx_block)
            else:
                raw_kv_full, raw_idx = self.raw_window_by_query(
                    layer, pool, rp, pos_i
                )
                raw_kv = layer.compressor.raw_window(raw_kv_full)
                if batch.is_decode and pool.csa_kv_mxfp8:
                    # Pack the per-query window for the decode SFA operator
                    # (scheme A: post-compress packing).  The prefill SFA op
                    # takes bf16 rows, and the eager ``attend`` path stays bf16.
                    raw_kv = mx_quant_rows(raw_kv, pool.csa_mx_block)

            if idx_is_local[req_i]:
                # Already relative to this request's block table.
                comp_idx = comp_idx_all[offset:end]
                comp_idx_has_raw_offset = False
            elif dcp_decode and indexer_key_view is not None and nblk > 0:
                comp_idx_has_raw_offset = False
                # The indexer key cache is full, so rank the whole history and
                # keep global block ids.  Call the fused op directly:
                # ``layer.indexer`` early-returns when the eager comp rows are
                # absent (the SFA path does not gather them).
                comp_idx = layer.indexer.forward_npu(
                    x=x[offset:end],
                    qr=q_lora[offset:end],
                    positions=pos_i,
                    key_view=indexer_key_view,
                    block_table=meta.pages[req_i].view(1, -1),
                    num_blocks=nblk,
                    ratio=layer.compress_ratio,
                )
            else:
                if pool.csa_indexer_p128 and meta.key_view is not None and nblk > 0:
                    # MXFP8 per-request fallback: score this request's whole
                    # compressed history with ``mxfp8_mqa``.  ``meta.pages[req_i]``
                    # is already the request-level 132B-row page table ([1, P]), so
                    # one row_request=0 indexes it.  ``score_paged`` returns
                    # request-relative block ids (no raw-window offset), unlike the
                    # bf16 eager path, so ``comp_idx_has_raw_offset`` is False.
                    ratio_i = layer.compress_ratio
                    vis_i = ((pos_i + 1) // ratio_i).to(torch.int32)
                    row_req = torch.zeros(
                        pos_i.shape[0], dtype=torch.int32, device=x.device
                    )
                    block_table_i = meta.pages[req_i].view(1, -1)
                    comp_idx = layer.indexer.forward_npu_mxfp8(
                        x=x[offset:end],
                        qr=q_lora[offset:end],
                        positions=pos_i,
                        fused_cache=meta.key_view,
                        block_table=block_table_i,
                        row_request=row_req,
                        ratio=ratio_i,
                        visible=vis_i,
                        mode="prefill",
                    )
                    comp_idx_has_raw_offset = False
                    # Block ids are already request-relative, so the attention
                    # loop must treat them as local (no raw-window offset).
                    idx_is_local[req_i] = True
                else:
                    block_table_i = (
                        None
                        if indexer_key_view is None
                        else pool.indexer_block_table(comp_slots, check_align=True)
                    )
                    comp_idx = layer.indexer(
                        x[offset:end],
                        q_lora[offset:end],
                        idx_comp,
                        pos_i,
                        layer.compress_ratio,
                        offset=raw_kv.shape[0],
                        key_view=meta.key_view,
                        block_table=(
                            None
                            if meta.key_view is None
                            else (
                                meta.pages[req_i].view(1, -1)
                                if meta.pages[req_i] is not None
                                else pool.indexer_block_table(
                                    comp_slots, check_align=True
                                )
                            )
                        ),
                        prefix_len=prefix_len,
                    )
                    comp_idx_has_raw_offset = True

            if dcp_decode:
                raw_len = raw_kv.shape[0]
                # The comp cache holds only this rank's page-interleaved shard,
                # so the SFA block table must be the compacted *local* block
                # ids, and ``comp_idx`` must index that table.
                block_table_i = (
                    pool.csa_block_table(comp_slots)
                    if nblk > 0
                    else torch.empty(0, dtype=torch.int32, device=x.device)
                )
                if comp_idx_has_raw_offset:
                    comp_idx_local = torch.where(
                        comp_idx >= 0, comp_idx - raw_len, comp_idx
                    )
                else:
                    comp_idx_local = comp_idx
                if nblk > 0 and comp_idx_local.numel() > 0:
                    comp_blocks = (comp_slots // layer.compress_ratio).to(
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
                if not sfa_dcp_ready():
                    require_sfa_dcp("decode eager path")
                out_i, lse_i = sfa_partial_op(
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
            elif use_sfa:
                sfa_raw_windows.append(raw_kv)
                # ``sfa_lens`` / ``sfa_block_tables`` are prebuilt from the
                # metadata; only the layer-dependent pieces are appended here.
                sfa_raw_indices[sfa_k] = raw_idx
                sfa_k += 1
                if idx_is_local[req_i]:
                    # Local block ids already; no raw-window offset to undo.
                    sfa_comp_indices.append(comp_idx)
                else:
                    # ``layer.indexer`` offsets by the raw-window length.
                    # Prefill's window row count is layer-independent and lives
                    # in the metadata; decode still reads it off ``raw_kv``.
                    raw_off = (
                        raw_index[req_i].num_b * layer.raw_width
                        if raw_index is not None
                        else raw_kv.shape[0]
                    )
                    sfa_comp_indices.append(
                        torch.where(comp_idx >= 0, comp_idx - raw_off, comp_idx)
                    )
            else:
                # Eager ``attend`` is the bf16 reference path; dequantize the
                # packed raw window so it sees the same bf16 rows as ``comp``
                # (``get_csa_comp`` already returns bf16).  The loop path only
                # packs when ``use_sfa``, so this is a safety net.
                if raw_kv.dtype == torch.uint8:
                    from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
                        mx_dequant_rows,
                    )

                    raw_kv = mx_dequant_rows(
                        raw_kv, layer.head_dim, pool.csa_mx_block
                    )
                if idx_is_local[req_i]:
                    comp_idx = torch.where(
                        comp_idx >= 0, comp_idx + raw_kv.shape[0], comp_idx
                    )
                topk = torch.cat([raw_idx, comp_idx], dim=1)
                kv_for_attn = (
                    raw_kv if comp is None else torch.cat([raw_kv, comp], dim=0)
                )
                out[offset:end] = self.attend(
                    layer, q_i, kv_for_attn, topk
                )

        if dcp_decode:
            # The a2a merge returns this rank's h_local heads, so no head
            # slicing is needed after the merge.
            merged = dcp_merge_sfa(
                out_r[:offset], lse_r[:offset], sink_group, dcp_group
            )
            out = torch.zeros_like(q)
            out[:offset] = merged
            return out

        if use_sfa:
            # ``total_real`` is the layer-independent row count the metadata
            # already tracks, so no per-layer offset accumulation is needed.
            # The sequence tensors and scratch buffers are prebuilt once per
            # forward; pass them so ``run_sfa`` does not rebuild them per layer.
            sfa_meta = (
                glm_meta
                if (
                    glm_meta is not None
                    and glm_meta.is_prefill
                    and glm_meta.sfa_lens_t is not None
                    and len(glm_meta.sfa_lens_t) == len(sfa_lens)
                )
                else None
            )
            sfa_out = run_sfa(
                q=q[: meta.total_real],
                raw_windows=sfa_raw_windows,
                comp_cache=layer._comp_cache_view(pool),
                block_tables=sfa_block_tables,
                raw_indices=sfa_raw_indices,
                comp_indices=sfa_comp_indices,
                lens=sfa_lens,
                softmax_scale=layer.softmax_scale,
                attn_sink=_local_attn_sink(layer),
                decode=batch.is_decode,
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
                    None if sfa_meta is None else sfa_meta.sfa_block_table
                ),
                raw_idx_global=bool(
                    pool.csa_kv_mxfp8 and sfa_meta is not None
                ),
                bufs=None if sfa_meta is None else sfa_meta.sfa_bufs,
            )
            if has_ghost:
                out[: meta.total_real] = sfa_out
            else:
                out = sfa_out
        return out

    # ------------------------------------------------------------------
    # dispatch
    # ------------------------------------------------------------------
    def forward_csa(
        self,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        *,
        layer: GlmCsaAttention,
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Dispatch to the graph-safe or eager path.

        Returns ``[T, n_local_heads, head_dim]`` (the model layer runs the
        output projection on the result).
        """
        pool = get_token_to_kv_pool()
        assert isinstance(pool, GlmCsaTokenToKVPool), (
            f"GLM-CSA requires the GlmCsaTokenToKVPool; got {type(pool).__name__}"
        )
        dcp_decode = _dcp_decode_enabled(forward_batch)
        # DCP decode only runs on the fused SFA op (it needs the sink-free
        # partial + LSE), so its gate is ``sfa_dcp_ready()`` — the same
        # predicate ``prepare_graph_metadata`` uses, keeping the metadata ready
        # whenever a DCP graph path is taken.
        if dcp_decode and not sfa_dcp_ready():
            require_sfa_dcp("decode")

        mode = forward_batch.forward_mode
        # Graph-safe fast paths: when the runner captured a decode/verify
        # graph, take the pure-device route so the whole forward is replayable.
        # The eager path (host sync + per-request python loop) is graph-breaking
        # and must not run inside capture/replay.
        if (
            getattr(forward_batch, "can_run_decode_cuda_graph", False)
            # Every graph path needs the fused SFA op: the non-DCP one for its
            # decode op, and the DCP one via ``sfa_dcp_ready()``, which the
            # ``require_sfa_dcp`` above has already enforced (it is a subset of
            # ``sfa_available()``).
            and (sfa_available() or dcp_decode)
            # The eager compressor walks the batch on the host, which is not
            # replayable inside a captured graph.
            and _compressor_impl() == "compressor_v2"
            and (mode.is_decode() or mode.is_target_verify())
        ):
            return self.forward_graph(
                layer,
                q,
                x,
                q_lora,
                positions,
                forward_batch,
                pool,
                dcp_decode=dcp_decode,
            )
        return self.forward_eager(
            layer, q, x, q_lora, positions, forward_batch, pool, dcp_decode=dcp_decode
        )


# Before the instance-based refactor:
# CSA layers call the static compute methods directly on the class:
#   GlmCsaAttnBackend.forward(layer, q, x, q_lora, positions, forward_batch, pool)
# The framework creates a wrapper instance via attn_backend_wrapper for the
# metadata lifecycle; no module-level singleton is needed.
