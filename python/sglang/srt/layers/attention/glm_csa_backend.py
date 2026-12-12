"""Attention compute backend for GLM-CSA (g123) on NPU.

This module is the "attention compute" half of the CSA full-attention layer,
used by ``DeepseekV4AscendAttnBackend``. The model layer owns the learnable projections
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

* ``_forward_glm_csa_graph`` -- a pure-device decode / target-verify path that captures
  into a CUDA / NPU graph. Layer-independent metadata is built once per forward
  by ``_prepare_glm_csa_graph_metadata`` and read by every CSA layer.
* ``_forward_glm_csa_eager`` -- the host-side per-request reference path for prefill /
  EXTEND / MIXED, and as a fallback when the graph path is disabled.
"""

from __future__ import annotations

import functools
import os
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
from sglang.srt.layers.attention.csa_state import (
    commit_csa_verify_state,
    csa_state_slots,
    track_csa_state,
)
from sglang.srt.layers.attention.dsv4.metadata import (
    gather_request_token_slots,
    low_ratio_compression_rows,
    stable_compact_1d,
)
from sglang.srt.model_executor.forward_context import get_req_to_token_pool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import ForwardMetadata
    from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
    from sglang.srt.models.glm_csa_attention import GlmCsaAttention

# Bucket width shared by ``_build_indexer_buckets`` (metadata) and the
# ``forward_npu_batched`` fallback, so the two cannot drift apart.
_INDEXER_BUCKET_SIZE = 8

@functools.cache
def _get_compressor_v2():
    """Load the GLM overlap operator only for indexed C2 attention."""
    try:
        from cann_ops_transformer_glmcsa import compressor_v2
    except ImportError:
        try:
            from cann_ops_transformer import compressor_v2
        except ImportError:
            return None
    return compressor_v2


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


def _dcp_decode_enabled(forward_batch, pool: GlmCsaTokenToKVPool) -> bool:
    """Whether this batch should use the DCP attention path.

    Target verify uses the same per-query-row partial + cross-rank merge as
    decode: the graph metadata is already unified over ``dn`` rows, and the
    sharded comp/indexer caches must be merged across the DCP group in both
    modes.
    """
    return (
        pool.csa_dcp_size > 1
        and get_parallel().dcp_enabled
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
    )


def _local_attn_sink(layer, sink: torch.Tensor) -> torch.Tensor:
    """This TP rank's sink slice (the full vector is kept when DCP is on)."""
    if sink.numel() == layer.n_heads:
        parallel = get_parallel()
        local = layer.n_local_heads
        rank = parallel.attn_tp_rank
        return sink[rank * local : (rank + 1) * local]
    return sink


def _dcp_sink_group(layer, dcp_group, sink: torch.Tensor) -> torch.Tensor:
    """Full head-group attention sink for the DCP merge.

    With DCP the sink is replicated (``numel == n_heads``), so no collective
    is needed; fall back to gathering a TP shard for older checkpoints.
    """
    sink = sink.float().reshape(-1)
    if sink.numel() == layer.n_heads:
        return sink
    return dcp_group.all_gather(sink.reshape(1, -1), dim=1).reshape(-1)


# ---------------------------------------------------------------------------
# per-forward metadata (shared by every CSA layer)
# ---------------------------------------------------------------------------
def _raw_window_slots(req_to_token, reqs, positions, live, lanes, ratio):
    """Map GLM's overlap-aware raw window to full token slots."""
    starts = ((positions + 1) // ratio - 1).clamp_min(0) * ratio
    absolute = starts[:, None] + lanes
    valid = (
        live[:, None]
        & (absolute <= positions[:, None])
        & (absolute < req_to_token.shape[1])
    )
    slots = gather_request_token_slots(
        req_to_token, reqs, absolute.clamp(0, req_to_token.shape[1] - 1)
    )
    return torch.where(valid, slots, 0), valid & (slots > 0)


def _raw_write_slots(forward_batch, req_to_token, reqs, positions, live):
    """Use the live write bindings for decode, verify and chunked extend."""
    slots = getattr(forward_batch, "out_cache_loc", None)
    if slots is None:
        slots = gather_request_token_slots(
            req_to_token, reqs, positions.clamp(0, req_to_token.shape[1] - 1)
        )
    else:
        slots = slots[: positions.numel()]
        if slots.numel() < positions.numel():
            slots = torch.nn.functional.pad(slots, (0, positions.numel() - slots.numel()))
    return torch.where(live, slots, 0)


def _accepted_query_lengths(forward_batch, query_lengths):
    if not forward_batch.forward_mode.is_draft_extend_v2():
        return query_lengths
    # The draft worker keeps a rectangular TND layout. Only the accepted
    # prefix of each row is persistent, while the query offsets stay fixed.
    accepted = forward_batch.spec_info.num_accept_tokens
    accepted = accepted[: query_lengths.numel()].to(query_lengths.dtype)
    if accepted.numel() < query_lengths.numel():
        accepted = torch.nn.functional.pad(
            accepted, (0, query_lengths.numel() - accepted.numel())
        )
    return query_lengths.minimum(accepted)


def _new_glm_csa_metadata(
    bs: int,
    dn: int,
    max_nblk: int,
    raw_width: int,
    ratio: int,
    device,
    *,
    T: Optional[int] = None,
    index_topk: Optional[int] = None,
    is_prefill: bool = False,
) -> ForwardMetadata:
    """Allocate the Ascend C2 metadata, including GLM kernel inputs."""
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        ForwardMetadata,
    )

    metadata = ForwardMetadata()
    metadata.bs = bs
    metadata.dn = dn
    metadata.T = bs * dn if T is None else T
    metadata.max_nblk = max_nblk
    metadata.raw_width = raw_width
    metadata.ratio = ratio
    metadata.is_prefill = is_prefill
    # compressor metadata
    metadata.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
    metadata.reqs = torch.empty(bs, dtype=torch.int64, device=device)
    metadata.lens = torch.full((bs,), dn, dtype=torch.int32, device=device)
    # cu_seqlens = [0, dn, 2*dn, ..., B*dn] for the fixed-dn graph path;
    # Prefill replaces these offsets with the request-length cumsum.
    metadata.actual_seq_lengths_q_pa = torch.arange(
        0, (bs + 1) * dn, dn, dtype=torch.int32, device=device
    )
    metadata.actual_seq_lengths_q = metadata.actual_seq_lengths_q_pa[1:]
    metadata.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
    # k index over the compressor's per-request block slots.
    metadata.max_new = (dn + ratio - 1) // ratio
    # query-row expansion of per-request tensors (T = B * dn)
    metadata.reqs_q = torch.empty(metadata.T, dtype=torch.int64, device=device)
    # raw window (per query row, fixed raw_width)
    metadata.raw_valid = torch.empty(
        metadata.T, raw_width, dtype=torch.bool, device=device
    )
    metadata.raw_idx = torch.empty(
        metadata.T, raw_width, dtype=torch.int32, device=device
    )
    # compressed blocks (per request, fixed max_nblk).  Prefill uses the
    # per-request lists instead, so skip the potentially large allocation.
    metadata.comp_slots = (
        None
        if is_prefill
        else torch.empty(bs, max_nblk, dtype=torch.int64, device=device)
    )
    metadata.c2_index_page_table = None  # set in update (indexer key page table)
    metadata.block_table_q = None  # set in update (expand to T)
    # Prefill's ghost-dropped requests packed to a dense ``[B_real, P]``
    # request-level page table, the form the MXFP8 MQA operator takes.  Set
    # on first prefill update (the page width is data dependent).
    metadata.block_table_real = None
    # MXFP8 MQA decode-graph scratch: the tilelang scorer needs a fixed
    # ``PagedWorkspace`` and ``[T, pitch]`` fp32 logits buffer that survive
    # graph replay, so they are cached on the metadata and (re)allocated in
    # graph preparation when the batch/page width changes.  ``None`` until the
    # MXFP8 indexer path is active.
    metadata.mxfp8_workspace = None
    metadata.mxfp8_logits = None
    metadata.mxfp8_scratch_key = None
    # SFA's compressed block table: physical block ids (DCP: local shard).
    metadata.csa_block_table = None
    metadata.csa_block_table_q = None
    if index_topk is not None:
        metadata.c2_topk_indices = torch.empty(
            (metadata.T, index_topk), dtype=torch.int32, device=device
        )
    # SFA constants (fixed, set once)
    metadata.cu_seqlens_q = torch.arange(
        0, metadata.T + 1, dtype=torch.int32, device=device
    )
    metadata.req_indices = torch.arange(metadata.T, dtype=torch.int32, device=device)
    # Request index of each query row, i.e. the ``request`` argument of the
    # MXFP8 MQA operator.  It is a running index over the *ghost-dropped*
    # requests (0..B_real-1), not the pool index ``reqs``: the operator
    # indexes the request-level block table with it.  Both updates fill it
    # in place from ``lens``; a prefill batch can grow ``T``, so
    # the prefill metadata refresh reallocates when the query row count changes.
    metadata.row_request = torch.empty(metadata.T, dtype=torch.int32, device=device)
    # ghost mask (per query row)
    metadata.ghost = torch.empty(metadata.T, 1, dtype=torch.bool, device=device)
    # fixed index buffers (constants, set once)
    metadata.j_raw = torch.arange(raw_width, dtype=torch.int32, device=device)
    metadata.b_idx = torch.arange(max_nblk, dtype=torch.int64, device=device)
    metadata.block_end = ((metadata.b_idx + 1) * ratio - 1).long()
    metadata.raw_slots = torch.empty(
        (metadata.T, raw_width), dtype=torch.int64, device=device
    )
    metadata.raw_write_slots = torch.empty(metadata.T, dtype=torch.int64, device=device)

    # ---- hoisted, layer-independent per-forward buffers -----------------
    # The compressor's ``cache_mode=2`` ring bank ids: one bank per
    # request. All CSA layers use the same per-forward bank mapping.
    metadata.cycle_table = torch.empty(bs, dtype=torch.int32, device=device)
    # Ghost-cleaned compressor inputs (DP-padded requests arrive as
    # seq_len==0 with start_pos==-1; zero their window/start so the
    # operator and the row->slot mapping skip them). Per-request, layer
    # independent. ``start_pos`` keeps the raw value above; these two hold
    # the cleaned values the compressor and scatter read.
    metadata.seqused_q = torch.empty(bs, dtype=torch.int32, device=device)
    metadata.start_pos_clean = torch.empty(bs, dtype=torch.int32, device=device)
    # Indexer operator inputs from forward_npu, all layer independent:
    # a constant TND cumulative query-length array (one token per batch
    # entry) and the per-query causal key length in compressed blocks.
    metadata.indexer_cu_seqlens_q = metadata.cu_seqlens_q[1:]
    metadata.indexer_key_lens = torch.empty(metadata.T, dtype=torch.int32, device=device)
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
    metadata.num_comp_rows = min(metadata.T, metadata.T // ratio + bs)
    metadata.c2_loc = torch.full(
        (metadata.num_comp_rows,), -1, dtype=torch.int64, device=device
    )
    metadata.comp_valid = torch.empty(
        metadata.num_comp_rows, dtype=torch.bool, device=device
    )
    metadata.comp_block_kv = torch.empty(
        metadata.num_comp_rows, dtype=torch.int64, device=device
    )
    metadata.comp_block_idx = torch.empty(
        metadata.num_comp_rows, dtype=torch.int64, device=device
    )

    # ---- prefill-only per-request lists (None on the graph path) --------
    metadata.reqs_list = None
    metadata.seq_lens_list = None
    metadata.lens_list = None
    metadata.has_ghost = False
    metadata.req_comp_slots = None
    metadata.req_block_ids = None
    metadata.req_pages = None
    metadata.req_nblk = None
    metadata.real_pages = None
    metadata.real_counts = None
    metadata.real_lens = None
    metadata.total_real = 0
    # Batched-indexer bucket plan (page table / key lens / row gather) and
    # SFA sequence tensors + scratch buffers.  All layer independent, so
    # the prefill metadata refresh builds them once per forward.
    metadata.indexer_buckets = None
    metadata.sfa_lens_t = None
    metadata.sfa_cu_seqlens = None
    metadata.sfa_req_indices = None
    metadata.sfa_block_table = None
    metadata.sfa_bufs = {}
    # Attention output scratch, reused by every CSA layer of this forward
    # (the layer consumes it immediately and never holds it across layers).
    metadata.attn_out = None
    metadata.attn_out_has_ghost = None
    return metadata


def _refresh_c2_compressed_slots(metadata: ForwardMetadata, pool, positions, live):
    keep, _, slots = low_ratio_compression_rows(
        positions, metadata.raw_write_slots, metadata.ratio, pool.csa_page_size, live
    )
    stable_compact_1d(metadata.c2_loc, slots, keep, fill=-1)
    metadata.comp_valid.copy_(metadata.c2_loc >= 0)
    blocks = metadata.c2_loc
    dummy_kv = pool.csa_comp_kv[0].shape[0] - 1
    dummy_idx = pool.csa_idx_comp_kv[0].shape[0] - 1
    metadata.comp_block_idx.copy_(torch.where(metadata.comp_valid, blocks, dummy_idx))
    owned = metadata.comp_valid & pool.csa_block_is_local(blocks)
    local_kv = pool.csa_block_to_local(blocks)
    metadata.comp_block_kv.copy_(torch.where(owned, local_kv, dummy_kv))


def _refresh_glm_csa_graph_metadata(
    metadata: ForwardMetadata,
    forward_batch,
    req_to_token: torch.Tensor,
    positions: torch.Tensor,
    pool: GlmCsaTokenToKVPool,
    ratio: int,
    is_verify: bool,
    state_slots: torch.Tensor,
) -> None:
    """In-place refresh from the live forward_batch (all device ops)."""
    bs = metadata.bs
    dn = metadata.dn
    T = metadata.T
    device = metadata.seq_lens.device
    # compressor metadata
    metadata.seq_lens.copy_(forward_batch.seq_lens.to(torch.int32))
    metadata.reqs.copy_(forward_batch.req_pool_indices.to(torch.int64))
    # start_pos: decode = seq_lens - 1, verify = seq_lens; ghost -> -1
    if is_verify:
        base_start = metadata.seq_lens.clone()
    else:
        base_start = metadata.seq_lens - 1
    metadata.start_pos.copy_(
        torch.where(
            metadata.seq_lens == 0,
            torch.full_like(base_start, -1),
            base_start,
        )
    )
    # query-row expansion of per-request ids
    metadata.reqs_q.copy_(
        metadata.reqs[:, None].expand(bs, dn).reshape(T)
    )
    # MXFP8 MQA request index: fixed-dn layout, one entry per query row, a
    # running request id over the ghost-dropped requests.  Uses the
    # ghost-cleaned token count computed just below (a ghost contributes
    # zero rows), so real rows stay densely indexed.  Filled after
    # ``seqused_clean`` (see the ``row_request`` block below).
    live = metadata.seq_lens.ne(0).repeat_interleave(dn)
    slots, valid = _raw_window_slots(
        req_to_token, metadata.reqs_q, positions, live, metadata.j_raw, ratio
    )
    metadata.raw_slots.copy_(slots)
    metadata.raw_write_slots.copy_(
        _raw_write_slots(forward_batch, req_to_token, metadata.reqs_q, positions, live)
    )
    metadata.raw_valid.copy_(valid)
    metadata.raw_idx.copy_(
        torch.where(
            metadata.raw_valid,
            metadata.j_raw[None, :].expand(T, metadata.raw_width),
            torch.full(
                (T, metadata.raw_width), -1, dtype=torch.int32, device=device
            ),
        )
    )
    # compressed blocks: batched paged gather [B, max_nblk]
    if metadata.comp_slots is None:
        metadata.comp_slots = torch.empty(
            bs, metadata.max_nblk, dtype=torch.int64, device=device
        )
    block_end = metadata.block_end.clamp(max=req_to_token.shape[1] - 1)
    metadata.comp_slots.copy_(gather_request_token_slots(
        req_to_token, metadata.reqs, block_end.expand(bs, metadata.max_nblk)
    ))
    pages = pool.indexer_page_table(metadata.comp_slots)
    blocks = pool.csa_block_table(metadata.comp_slots)
    if metadata.c2_index_page_table is None:
        metadata.c2_index_page_table = torch.empty_like(pages)
        metadata.block_table_q = pages.new_empty((T, pages.shape[1]))
        metadata.csa_block_table = torch.empty_like(blocks)
        metadata.csa_block_table_q = blocks.new_empty((T, blocks.shape[1]))
    metadata.c2_index_page_table.copy_(pages)
    metadata.block_table_q.view(bs, dn, -1).copy_(pages[:, None])
    metadata.csa_block_table.copy_(blocks)
    metadata.csa_block_table_q.view(bs, dn, -1).copy_(blocks[:, None])
    # ghost mask (per query row)
    metadata.ghost.copy_(
        (metadata.seq_lens == 0)[:, None].expand(bs, dn).reshape(T, 1)
    )

    # ---- hoisted, layer-independent scratch (graph-safe) ----------------
    # Ghost-cleaned compressor inputs: same zeroing the fused operator and
    # the row->slot map need, done once per forward for every CSA layer.
    # ``ghost`` == (start_pos < 0); reuse the existing start_pos value.
    ghost = metadata.start_pos < 0
    metadata.seqused_q.copy_(
        torch.where(ghost, torch.zeros_like(metadata.lens), metadata.lens)
    )
    metadata.start_pos_clean.copy_(
        torch.where(ghost, torch.zeros_like(metadata.start_pos), metadata.start_pos)
    )
    metadata.cycle_table.copy_(state_slots)
    # Indexer operator per-query causal key length (compressed blocks).
    metadata.indexer_key_lens.copy_(
        ((positions + 1) // ratio)
        .clamp(max=metadata.max_nblk)
        .to(torch.int32)
    )
    # MXFP8 MQA request index: fixed-dn layout, one entry per query row,
    # the request id each row belongs to.  ``metadata.c2_index_page_table`` is
    # ``[bs, P]`` over ALL requests (ghost included, row = request id), so
    # ``row_request`` must repeat each request id ``dn`` times -- the same
    # row order as ``block_table_q = block_table.expand(bs, dn, P)``.  It
    # must NOT be ghost-dropped: a ghost request still owns its ``dn`` rows
    # here and is masked out by ``visible == 0``, but its row must line up
    # with its (dummy) block-table row.  Fixed ``dn`` also keeps this
    # capture-safe (no dependence on per-batch ``lens``).
    metadata.row_request.fill_(0)
    metadata.row_request[:T].copy_(
        torch.repeat_interleave(
            torch.arange(bs, dtype=torch.int32, device=device), dn
        )[:T]
    )
    _refresh_c2_compressed_slots(metadata, pool, positions, live)


def _refresh_glm_csa_prefill_metadata(
    metadata: ForwardMetadata,
    forward_batch,
    req_to_token: torch.Tensor,
    positions: torch.Tensor,
    pool: GlmCsaTokenToKVPool,
    ratio: int,
    state_slots: torch.Tensor,
) -> None:
    """In-place refresh for a prefill / extend batch.

    Reuses every ``[B]`` buffer the graph path already has
    (``seq_lens`` / ``reqs`` / ``lens`` / ``cu_seqlens`` / ``start_pos`` /
    ``cycle_table`` / ``*_clean``) and the same compressor row->slot grid.
    The variable-length per-request gathers are stored as lists on this
    object so each CSA layer only touches its own cache.
    """
    bs = metadata.bs
    device = metadata.seq_lens.device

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

    metadata.reqs_list = reqs
    metadata.seq_lens_list = seq_lens
    metadata.lens_list = lens
    metadata.reqs.copy_(torch.tensor(reqs, dtype=torch.int64, device=device))
    metadata.seq_lens.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=device))
    metadata.lens.copy_(torch.tensor(lens, dtype=torch.int32, device=device))
    metadata.actual_seq_lengths_q_pa[0] = 0
    metadata.actual_seq_lengths_q_pa[1:].copy_(metadata.lens.cumsum(0))
    metadata.start_pos.copy_(metadata.seq_lens - metadata.lens)
    # MXFP8 MQA request index of each query row.  ``block_table_real`` (built
    # below) packs the *ghost-dropped* requests into rows ``0..B_real-1``, so
    # ``row_request`` must be that same dense id, not the raw request index:
    # a ghost (zero-length) request owns no row, and a real request's dense
    # id is its rank among the real requests.  ``metadata.lens`` maps each dense
    # id back to its query rows.  Ghosts contribute zero rows, so their
    # ``-1`` never lands; trailing unused rows default to 0 (never read,
    # ``visible == 0``).
    n_rows = positions.shape[0]
    if metadata.row_request.numel() != n_rows:
        metadata.row_request = torch.empty(
            n_rows, dtype=torch.int32, device=device
        )
    dense = [-1] * bs
    real_id = 0
    for i, (total_len, length) in enumerate(zip(seq_lens, lens)):
        if length > 0 and total_len > 0:
            dense[i] = real_id
            real_id += 1
    row_request = torch.repeat_interleave(
        torch.tensor(dense, dtype=torch.int32, device=device),
        metadata.lens.to(torch.int64),
    )[:n_rows]
    # DP may append token padding with no corresponding request.
    metadata.row_request.zero_()
    metadata.row_request[: row_request.numel()].copy_(row_request)
    max_new = max(
        ((length + ratio - 1) // ratio for length in lens), default=0
    )
    metadata.max_new = max_new
    metadata.has_ghost = any(
        length == 0 or total_len == 0
        for total_len, length in zip(seq_lens, lens)
    ) or sum(lens) != positions.shape[0]

    # Ghost-cleaned compressor inputs (same as the graph update).
    ghost = metadata.start_pos < 0
    accepted = _accepted_query_lengths(forward_batch, metadata.lens)
    metadata.seqused_q.copy_(torch.where(ghost, 0, accepted))
    metadata.start_pos_clean.copy_(
        torch.where(ghost, torch.zeros_like(metadata.start_pos), metadata.start_pos)
    )
    metadata.cycle_table.copy_(state_slots)
    metadata.indexer_key_lens.copy_(
        ((positions + 1) // ratio).clamp(max=metadata.max_nblk).to(torch.int32)
    )

    # Compressor row -> block-end slot grid (identical formula to update()).
    # Prefill's T is variable, so the operator's row count and the derived
    # row->slot buffers are (re)allocated when it changes.
    T = positions.shape[0]
    num_comp_rows = min(T, T // ratio + bs)
    if metadata.num_comp_rows != num_comp_rows:
        metadata.num_comp_rows = num_comp_rows
        metadata.c2_loc = torch.full(
            (num_comp_rows,), -1, dtype=torch.int64, device=device
        )
        metadata.comp_valid = torch.empty(
            num_comp_rows, dtype=torch.bool, device=device
        )
        metadata.comp_block_kv = torch.empty(
            num_comp_rows, dtype=torch.int64, device=device
        )
        metadata.comp_block_idx = torch.empty(
            num_comp_rows, dtype=torch.int64, device=device
        )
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
    metadata.req_comp_slots = req_comp_slots
    metadata.req_block_ids = req_block_ids
    metadata.req_pages = req_pages
    metadata.req_nblk = req_nblk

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
    metadata.real_pages = real_pages
    metadata.real_counts = real_counts
    metadata.real_lens = real_lens
    metadata.total_real = sum(real_lens)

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
        metadata.block_table_real = torch.nn.utils.rnn.pad_sequence(
            real_pages, batch_first=True, padding_value=0
        ).to(torch.int32)
    else:
        metadata.block_table_real = torch.zeros(
            (0, 0), dtype=torch.int32, device=device
        )

    # All layers share the token-slot lookup for the chunk's raw windows.
    rows = torch.arange(positions.numel(), device=device, dtype=torch.int32)
    req_rows = torch.searchsorted(metadata.actual_seq_lengths_q_pa[1:], rows, right=True)
    bounded_rows = req_rows.clamp(max=bs - 1)
    live = (req_rows < bs) & metadata.seq_lens[bounded_rows].ne(0)
    query_offset = rows - metadata.actual_seq_lengths_q_pa[bounded_rows]
    live = live & (query_offset < metadata.seqused_q[bounded_rows])
    query_reqs = metadata.reqs[bounded_rows]
    slots, valid = _raw_window_slots(
        req_to_token, query_reqs, positions, live, metadata.j_raw, ratio
    )
    metadata.raw_slots.copy_(slots)
    metadata.raw_valid.copy_(valid)
    metadata.raw_write_slots.copy_(
        _raw_write_slots(forward_batch, req_to_token, query_reqs, positions, live)
    )

    _refresh_c2_compressed_slots(metadata, pool, positions, live)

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
        real_mask = (metadata.lens > 0) & (metadata.seq_lens > 0)
        metadata.sfa_lens_t = metadata.lens[real_mask].to(torch.int32)
        metadata.sfa_cu_seqlens = torch.zeros(
            nreal + 1, dtype=torch.int32, device=device
        )
        metadata.sfa_cu_seqlens[1:] = metadata.sfa_lens_t.cumsum(0)
        # ``repeat_interleave`` reduces ``lens`` and reads the total back
        # to the host to size its output (``aten::sum`` + ``aten::item``
        # D2H); ``searchsorted`` maps every row to its request on device
        # with the total already known from the host list.
        total_real = sum(real_lens)
        metadata.sfa_req_indices = (
            torch.searchsorted(
                metadata.sfa_cu_seqlens,
                torch.arange(total_real, dtype=torch.int32, device=device),
                right=True,
            ) - 1
        ).to(torch.int32)
    else:
        metadata.sfa_lens_t = torch.empty(0, dtype=torch.int32, device=device)
        metadata.sfa_cu_seqlens = torch.zeros(1, dtype=torch.int32, device=device)
        metadata.sfa_req_indices = torch.empty(
            0, dtype=torch.int32, device=device
        )

    if nreal:
        max_blocks = max((req_nblk[i] for i in real_idx), default=0)
        max_blocks = max(max_blocks, 1)
        blk = torch.zeros(
            (nreal, max_blocks), dtype=torch.int32, device=device
        )
        for req_pos, req_i in enumerate(real_idx):
            ids = req_block_ids[req_i]
            if ids.numel():
                blk[req_pos, : ids.numel()] = ids
        metadata.sfa_block_table = blk
    else:
        metadata.sfa_block_table = torch.empty(
            (0, 1), dtype=torch.int32, device=device
        )
    metadata.sfa_bufs = {}
    # Built lazily by ``_eager_batched_indexer`` on the first layer that
    # needs it, so an eager/opentile indexer never pays for it.
    metadata.indexer_buckets = None


def _build_indexer_buckets(
    metadata: ForwardMetadata,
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
                ((pos_i + 1) // metadata.ratio)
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
    prefill_metadata: ForwardMetadata | None = None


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
@dataclass(frozen=True, slots=True)
class CsaLayerInputs:
    layer: GlmCsaAttention
    hidden_states: torch.Tensor
    q_lora: torch.Tensor
    positions: torch.Tensor


class GlmCsaAttentionMixin:
    """GLM's overlap compressor and explicit top-k C2 kernels on Ascend."""

    def _init_glm_csa(self, runner, speculative_step_id):
        from sglang.srt.mem_cache.glm_csa_memory_pool import (
            GlmCsaTokenToKVPool,
        )

        self.token_to_kv_pool = runner.token_to_kv_pool
        self.req_to_token_pool = runner.req_to_token_pool
        self.kv_cache_dtype = runner.kv_cache_dtype
        self.speculative_step_id = speculative_step_id
        self._verify_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._verify_width = runner.decode_num_tokens_per_req()
        self._verify_batch_capacity = self.req_to_token_pool.size
        if not isinstance(self.token_to_kv_pool, GlmCsaTokenToKVPool):
            raise TypeError("GLM-CSA requires a GLM-CSA KV pool")
        self._has_csa_layers = bool(self.token_to_kv_pool.swa_layer_ids)
        config = runner.model_config.hf_text_config
        self._csa_ratio = int(config.compress_ratio)
        self._csa_index_topk = int(config.index_topk)
        self._csa_raw_width = 2 * self._csa_ratio - 1
        self._csa_max_nblk_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
        )
        self._prefill_metadata: Optional[ForwardMetadata] = None
        self._prefill_batch = None

    def _init_glm_csa_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        self._verify_batch_capacity = max(self._verify_batch_capacity, max_bs)

    def _init_glm_csa_metadata(self, forward_batch) -> None:
        if self._has_csa_layers:
            self._prepare_csa_metadata(forward_batch)

    def _init_glm_csa_metadata_out_graph(self, forward_batch, in_capture=False):
        mode = forward_batch.forward_mode
        if self._has_csa_layers and in_capture and (mode.is_decode() or mode.is_target_verify()):
            self._check_graph_operators(
                _dcp_decode_enabled(forward_batch, self.token_to_kv_pool)
            )
            self._prepare_glm_csa_graph_metadata(forward_batch, forward_batch.positions)

    def _init_glm_csa_metadata_in_graph(self, forward_batch) -> None:
        if self._has_csa_layers:
            self._prepare_glm_csa_graph_metadata(
                forward_batch, forward_batch.positions, initialize=False
            )

    def _compressor_states(self, pool, layer_id, state_slots, is_verify):
        states = (
            pool.get_csa_state_view(layer_id),
            pool.get_csa_idx_state_view(layer_id),
        )
        if not is_verify:
            return states
        staged = self._verify_states.get(layer_id)
        if staged is None:
            # Verify uses one staging bank per batch row. Prefix checkpoints
            # can outnumber active requests, so sizing by committed banks
            # would allocate a second copy of the entire prefix state cache.
            staged = tuple(
                state.new_empty((self._verify_batch_capacity, *state.shape[1:]))
                for state in states
            )
            self._verify_states[layer_id] = staged
        for staging, committed in zip(staged, states):
            staging[: state_slots.numel()].copy_(
                committed.index_select(0, state_slots.long())
            )
        return staged

    def _commit_glm_csa_verify_state(
        self,
        *,
        req_pool_indices,
        last_correct_step_indices,
        accept_lens,
        seq_lens,
        state_slots=None,
        steps_to_track=None,
    ) -> None:
        if not self._verify_states:
            return
        pool = self.token_to_kv_pool
        working_slots = req_pool_indices
        track_slots = None
        if pool.csa_state_is_mamba_slotted:
            if state_slots is None:
                working_slots = self.req_to_token_pool.get_mamba_indices(
                    req_pool_indices.long()
                )
            else:
                working_slots = state_slots.working[: req_pool_indices.numel()]
                track_slots = state_slots.track
                if track_slots is not None:
                    track_slots = track_slots[: req_pool_indices.numel()]
        for layer_id, staged in self._verify_states.items():
            committed = (
                pool.get_csa_state_view(layer_id),
                pool.get_csa_idx_state_view(layer_id),
            )
            for state, candidate in zip(committed, staged):
                commit_csa_verify_state(
                    state,
                    candidate,
                    working_slots=working_slots,
                    track_slots=track_slots,
                    seq_lens=seq_lens,
                    accept_lens=accept_lens,
                    steps_to_track=steps_to_track,
                    verify_width=self._verify_width,
                )

    def _prepare_csa_metadata(self, forward_batch) -> None:
        """Build/refresh CSA graph metadata from ``forward_batch``.

        Uses ``forward_batch.positions`` (1D ``[T]``).  CSA's raw-window
        indexing is per-token (the three mrope dimensions share the same
        token position via ``expand``), so the 1D positions are correct even
        for mrope models — using ``mrope_positions`` (2D ``[3, T]``) would
        break the ``[T]``-shaped metadata buffers.

        Builds the prefill metadata for extend batches and the graph metadata
        for decode / target-verify; :meth:`_prepare_glm_csa_graph_metadata` decides
        which.
        """
        positions = forward_batch.positions
        # Defensive: some code paths hand a 2D (mrope) positions tensor; CSA
        # only needs the 1D token positions.
        if positions.dim() > 1:
            positions = positions.reshape(-1)
        mode = forward_batch.forward_mode
        if (
            mode.is_extend(include_draft_extend_v2=True)
            and not mode.is_target_verify()
            and forward_batch.batch_size
        ):
            self._prepare_prefill_metadata(forward_batch, positions)
            return
        self._prepare_glm_csa_graph_metadata(forward_batch, positions)

    def _prepare_glm_csa_graph_metadata(
        self, forward_batch, positions, *, initialize=True
    ) -> None:
        """Bind a graph shape outside capture and refresh its buffers on device."""
        mode = forward_batch.forward_mode
        if not getattr(forward_batch, "can_run_decode_cuda_graph", False):
            return
        if not (mode.is_decode() or mode.is_target_verify()):
            return
        pool = self.token_to_kv_pool
        dcp_decode = _dcp_decode_enabled(forward_batch, pool)
        if not self._graph_operators_ready(dcp_decode):
            return
        device = forward_batch.seq_lens.device
        ratio = self._csa_ratio
        raw_width = self._csa_raw_width
        req_to_token = self.req_to_token_pool.req_to_token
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
        meta = self.graph_metadata.get(key)
        if (
            meta is None
            or meta.max_nblk != max_nblk
            or meta.raw_width != raw_width
            or meta.seq_lens.device != device
        ):
            if not initialize:
                raise RuntimeError(
                    "GLM-CSA graph metadata requires out-of-graph initialization"
                )
            meta = _new_glm_csa_metadata(
                bs, dn, max_nblk, raw_width, ratio, device,
                index_topk=self._csa_index_topk,
            )
            self.graph_metadata[key] = meta
        state_slots = csa_state_slots(
            forward_batch.req_pool_indices,
            token_to_kv_pool=pool,
            req_to_token_pool=self.req_to_token_pool,
        )
        _refresh_glm_csa_graph_metadata(
            meta, forward_batch, req_to_token, positions, pool, ratio, is_verify, state_slots
        )
        if initialize and pool.csa_indexer_p128:
            self._mxfp8_scratch(meta, meta.c2_index_page_table, meta.T)
        self.forward_metadata = meta

    def _prepare_prefill_metadata(self, forward_batch, positions) -> None:
        """Build/refresh the variable-length prefill metadata.

        Runs once per forward from the eager ``init_forward_metadata`` entry
        (prefill does not use the decode graph capture path), so the host-side
        reads in ``_refresh_glm_csa_prefill_metadata`` are safe.
        """
        device = forward_batch.seq_lens.device
        ratio = self._csa_ratio
        raw_width = self._csa_raw_width
        req_to_token = self.req_to_token_pool.req_to_token
        max_nblk = req_to_token.shape[1] // ratio
        pool = self.token_to_kv_pool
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
            or meta.seq_lens.device != device
        ):
            meta = _new_glm_csa_metadata(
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
        slots = csa_state_slots(
            forward_batch.req_pool_indices,
            token_to_kv_pool=pool,
            req_to_token_pool=self.req_to_token_pool,
        )
        _refresh_glm_csa_prefill_metadata(
            meta, forward_batch, req_to_token, positions, pool, ratio, slots
        )
        self.forward_metadata = meta
        self._prefill_batch = weakref.ref(forward_batch)

    # ------------------------------------------------------------------
    # raw-window store
    # ------------------------------------------------------------------
    @staticmethod
    def _project_raw_window(layer, x):
        wkv, _ = layer.compressor.op_weights()
        weights = wkv[layer.head_dim : 2 * layer.head_dim]
        return layer.compressor.norm(
            torch.nn.functional.linear(x.to(weights.dtype), weights).to(torch.bfloat16)
        )

    # ------------------------------------------------------------------
    # torch sparse attention (eager + non-SFA path)
    # ------------------------------------------------------------------
    @staticmethod
    def attend(
        layer,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk: torch.Tensor,
        attn_sink: torch.Tensor,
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

        sink = _local_attn_sink(layer, attn_sink).float().view(1, -1, 1)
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
    def compress_and_scatter(
        self,
        layer,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
        max_new_blocks: int,
        *,
        forward_batch,
        cycle_table: torch.Tensor = None,
        seqused_clean: torch.Tensor = None,
        start_pos_clean: torch.Tensor = None,
        comp_meta: ForwardMetadata = None,
        is_verify: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the fused compressor for main + indexer and scatter the rows.

        The operator writes pending projections into compressor state rings.
        Decode also uses the newest raw projection to populate the window pool.

        The ``*_clean`` / ``cycle_table`` arguments are the layer-independent
        per-forward tensors built during metadata preparation. When omitted
        in eager mode, they are derived from this batch.
        ``comp_meta`` supplies the pre-resolved row map / block indices; without
        it the map is derived inline from the operator's output row count.
        """
        state_slots = (
            csa_state_slots(rp) if cycle_table is None else cycle_table
        )
        attn_state, index_state = self._compressor_states(
            pool, layer.layer_id, state_slots, is_verify
        )
        cycle_table = (
            torch.arange(rp.numel(), device=x.device, dtype=torch.int32)
            if is_verify
            else state_slots.to(torch.int32).contiguous()
        )
        mode = forward_batch.forward_mode
        track = (
            pool.csa_state_is_mamba_slotted
            and not is_verify
            and forward_batch.mamba_track_indices is not None
        )
        if track and not mode.is_decode():
            for compressor, state in (
                (layer.compressor, attn_state),
                (layer.indexer.compressor, index_state),
            ):
                kv, gate = compressor.project(x)
                track_csa_state(
                    forward_batch,
                    state=state,
                    state_slots=state_slots,
                    query_lengths=seqused,
                    sequence_lengths=start_pos + seqused,
                    projected=torch.cat((kv, gate), dim=-1),
                )
        # DP attention pads every rank to the same batch shape, so padded rows
        # arrive as ghost requests: seq_len == 0 but one decode token, hence
        # ``start_pos == -1``.  They own no cache; zero their window so the
        # operator and the row->slot mapping skip them instead of writing at a
        # negative position.
        if start_pos_clean is None or seqused_clean is None:
            ghost = start_pos < 0
            seqused_clean = torch.where(
                ghost, 0, _accepted_query_lengths(forward_batch, seqused)
            )
            start_pos_clean = torch.where(
                ghost, torch.zeros_like(start_pos), start_pos
            )
        if _compressor_impl() == "eager":
            self._compress_and_scatter_eager(
                layer, x, pool, req_to_token, rp, cu_seqlens, seqused_clean,
                start_pos_clean, cycle_table, attn_state, index_state,
            )
            if track and mode.is_decode():
                for state in (attn_state, index_state):
                    track_csa_state(
                        forward_batch,
                        state=state,
                        state_slots=state_slots,
                        query_lengths=seqused,
                        sequence_lengths=start_pos + seqused,
                    )
            return attn_state, cycle_table
        compressor_v2 = _get_compressor_v2()
        if compressor_v2 is None:
            raise RuntimeError(
                "GLM-CSA needs the ops-transformer compressor_v2 operator; "
                "build/install cann_ops_transformer_glmcsa first"
            )
        ratio = layer.compress_ratio
        wkv, wgate = layer.compressor.op_weights()
        comp = compressor_v2(
            x,
            wkv,
            wgate,
            attn_state,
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
        idx_comp = compressor_v2(
            x,
            iwkv,
            iwgate,
            index_state,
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
        if track and mode.is_decode():
            for state in (attn_state, index_state):
                track_csa_state(
                    forward_batch,
                    state=state,
                    state_slots=state_slots,
                    query_lengths=seqused,
                    sequence_lengths=start_pos + seqused,
                )

        if comp_meta is not None:
            # Graph path: block indices are layer independent and already
            # resolved in the metadata (invalid rows -> dummy row).
            comp_block_kv = comp_meta.comp_block_kv
            comp_block_idx = comp_meta.comp_block_idx
        else:
            # Eager path: resolve block indices inline from the row map.
            row_to_slot = self._row_to_slot(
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
        self._scatter_comp(
            layer, pool, comp, idx_comp, comp_block_kv, comp_block_idx
        )
        return attn_state, cycle_table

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
        cycle_table: torch.Tensor,
        attn_state: torch.Tensor,
        index_state: torch.Tensor,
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
        offsets = cu_seqlens.tolist()
        for i, (n, sp, offset) in enumerate(zip(seqused_l, start_pos_l, offsets)):
            if n <= 0:
                continue

            rpi = rp[i]
            state_bank = cycle_table[i]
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
                    torch.full_like(prev_positions, state_bank), prev_positions
                )
                prev_rows = attn_state.flatten(0, 1)[prev_loc]
                prev_kv = prev_rows[:, : 2 * head_dim]
                prev_sc = prev_rows[:, 2 * head_dim :]
                iprev_rows = index_state.flatten(0, 1)[prev_loc]
                iprev_kv = iprev_rows[:, : 2 * indexer_head_dim]
                iprev_sc = iprev_rows[:, 2 * indexer_head_dim :]
            else:
                prev_kv = prev_sc = iprev_kv = iprev_sc = None

            # Each physical ring column keeps the last token that wrote
            # it. Avoid duplicate indexed writes when a chunk wraps.
            retained = max(0, n - pool.csa_ring_size)
            positions = torch.arange(sp + retained, sp + n, device=x.device)
            state_loc = pool.csa_state_loc(
                torch.full_like(positions, state_bank), positions
            )
            tail = slice(offset + retained, offset + n)
            attn_state.flatten(0, 1)[state_loc] = torch.cat((kv[tail], sc[tail]), dim=-1)
            index_state.flatten(0, 1)[state_loc] = torch.cat(
                (ikv[tail], isc[tail]), dim=-1
            )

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
        in ``_refresh_glm_csa_graph_metadata``, where ``num_rows`` is a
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
        ``_refresh_glm_csa_graph_metadata``).  Eager path: resolved inline in
        :meth:`compress_and_scatter` from ``_row_to_slot``'s output.
        """
        from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
            mx_quant_rows,
        )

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
    def _forward_glm_csa_graph(
        self,
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: GlmCsaTokenToKVPool,
        *,
        attn_sink: torch.Tensor,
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
        once per forward by :meth:`_prepare_glm_csa_graph_metadata` and read from
        ``self.forward_metadata``; this layer only does the layer-dependent
        cache gathers (raw KV, indexer keys, comp cache), the compressor write,
        the indexer call, the SFA attention.

        No ``.tolist()``, no per-request python loop, no host sync.  Shapes are
        fixed by capture-time constants (``dn``, ``B``, ``raw_width``,
        ``max_nblk``, ``index_topk``).

        Returns ``[T, n_local_heads, head_dim]`` (before the output projection,
        which the model layer runs).
        """
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            sfa_decode_op,
        )

        B = forward_batch.batch_size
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

        meta = self.forward_metadata
        if meta is None or meta.is_prefill or (meta.bs, meta.dn) != (B, dn):
            raise RuntimeError("GLM-CSA graph forward requires initialized metadata")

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
        attn_state, state_banks = self.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            meta.reqs,
            meta.actual_seq_lengths_q_pa,
            meta.lens,
            meta.start_pos,
            meta.max_new,
            forward_batch=forward_batch,
            cycle_table=meta.cycle_table,
            seqused_clean=meta.seqused_q,
            start_pos_clean=meta.start_pos_clean,
            comp_meta=meta,
            is_verify=is_verify,
        )

        # ------------------------------------------------------------------
        # 2. Publish the raw half of the new projections and gather the
        #    visible token slots from the window pool.
        # ------------------------------------------------------------------
        # The fused compressor has written this step's projected raw half to
        # its state bank. Publish it to the token window before gathering.
        half = layer.compressor.head_dim
        ring = pool.csa_ring_size
        loc = state_banks.long().repeat_interleave(dn) * ring
        loc = loc + positions.long().clamp_min(0) % ring
        live = meta.raw_write_slots > 0
        loc = torch.where(live, loc, 0)
        values = attn_state.flatten(0, 1)[:, half : 2 * half].index_select(0, loc)
        raw = layer.compressor.norm_window(values)
        pool.write_csa_raw_window(layer.layer_id, meta.raw_write_slots, raw, live)
        raw_kv = pool.get_csa_raw_window(layer.layer_id, meta.raw_slots, meta.raw_valid)

        # ------------------------------------------------------------------
        # 3. Indexer (layer-dependent: reads this layer's key_view). The
        #    block table (page-indexed, expanded to T) is shared.  The indexer
        #    key cache is full under DCP (only the SFA comp cache is sharded),
        #    so every path ranks the whole compressed history and returns
        #    global block ids.
        # ------------------------------------------------------------------
        if pool.csa_indexer_p128:
            # MXFP8 path: score the packed 132B-row cache with ``mxfp8_mqa``.  The
            # request-level page table (``meta.c2_index_page_table`` is already [B, P])
            # and per-row request ids are refreshed in place. The workspace
            # and logits were allocated when this graph shape was prepared.
            comp_idx = layer.indexer.forward_npu_mxfp8(
                x=x,
                qr=q_lora,
                positions=positions,
                fused_cache=pool.indexer_key_view(layer.layer_id),
                block_table=meta.c2_index_page_table,
                row_request=meta.row_request,
                ratio=ratio,
                visible=meta.indexer_key_lens,
                workspace=meta.mxfp8_workspace,
                logits_out=meta.mxfp8_logits,
                mode="decode",
            )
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
            )

        meta.c2_topk_indices.copy_(comp_idx)
        comp_idx = meta.c2_topk_indices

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
                attn_sink=attn_sink,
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
                _local_attn_sink(layer, attn_sink).to(torch.float32).reshape(-1).contiguous(),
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
        *,
        attn_sink: torch.Tensor,
        q_group_pre=None,
        q_group_evt=None,
    ) -> torch.Tensor:
        """Graph-safe DCP decode attention.

        Reuses the batched compressor/raw/indexer metadata from
        :meth:`_forward_glm_csa_graph`, then: gather q/sink across the DCP group, keep
        only this rank's compressed blocks, run a batched sink-free partial,
        and merge with one all-to-all (or AG+RS).  No host sync and every
        shape is fixed by capture-time constants.

        The indexer key cache is full under DCP, so ``comp_idx`` holds global
        block ids and the owner filter below maps them to this rank's local
        relative block ids.
        """
        from sglang.kernels.ops.attention.csa.glm_csa_dcp_remap import (
            mask_empty_partial,
            remap_comp_indices_graph,
        )
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            dcp_merge_sfa,
            require_sfa_dcp,
            sfa_dcp_ready,
            sfa_partial_op,
        )

        parallel = get_parallel()
        dcp_size = parallel.dcp_size
        dcp_rank = parallel.dcp_rank
        dcp_group = parallel.dcp_group

        # Each rank computes every head of its DCP group on its own block
        # slice, so q/sink are gathered across the group first.  The q gather
        # was issued on the side comm stream at the top of ``_forward_glm_csa_graph``;
        # wait for it here, right before the SFA partial consumes it.
        if q_group_pre is not None:
            from sglang.srt.layers.dcp.comm import all_gather_dcp_async_wait

            all_gather_dcp_async_wait(q_group_evt)
            q_group = q_group_pre                          # [T, H_group, D]
        else:
            q_group = dcp_group.all_gather(
                q.contiguous(), dim=1
            )                                              # [T, H_group, D]
        sink_group = _dcp_sink_group(layer, dcp_group, attn_sink)      # [H_group]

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
    def _forward_glm_csa_eager(
        self,
        layer,
        q: torch.Tensor,           # [T, H, D]
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: GlmCsaTokenToKVPool,
        *,
        attn_sink: torch.Tensor,
        dcp_decode: bool = False,
    ) -> torch.Tensor:
        """Host-side per-request reference path.

        Used for prefill / EXTEND / MIXED and as a fallback when the graph
        path is disabled (no SFA, eager compressor, or non-decode/verify
        mode). Walks the batch on the host, so it is graph-breaking and must
        not run inside capture/replay.

        The work is split into phases, each in its own ``_eager_*`` helper:

        1. :meth:`_eager_batch_layout` -- per-request row layout + host mirrors.
        2. :meth:`_eager_compress` -- compress the chunk and save pending state.
        3. Publish the chunk's raw KV and gather it together with prefix KV.
        4. :meth:`_eager_index_meta` -- per-request compressed-block metadata.
        5. :meth:`_eager_batched_indexer` -- the fewest fused indexer calls.
        6. :meth:`_eager_attention` -- per-request SFA / eager attention.

        Returns ``[T, n_local_heads, head_dim]`` (before the output
        projection, which the model layer runs).
        """
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            sfa_available,
            sfa_prefill_available,
            sfa_prefill_mxfp8_available,
        )

        req_to_token = get_req_to_token_pool().req_to_token
        batch = self._eager_batch_layout(forward_batch, x)

        # Publish the chunk's projection by token slot. Its prefix windows
        # come from the same pool, including across radix and chunk boundaries.
        prefill = batch.prefill_metadata
        if prefill is not None and prefill.bs == batch.batch_size and prefill.T == x.shape[0]:
            slots = prefill.raw_slots
            raw_valid = prefill.raw_valid
            write_slots = prefill.raw_write_slots
        else:
            num_queries = sum(batch.lens)
            pos = positions[:num_queries]
            reqs = batch.rp_t.repeat_interleave(batch.lens_t, output_size=num_queries)
            live = batch.seq_lens_t.ne(0).repeat_interleave(
                batch.lens_t, output_size=num_queries
            )
            if forward_batch.forward_mode.is_draft_extend_v2():
                accepted = _accepted_query_lengths(forward_batch, batch.lens_t)
                ends = (batch.lens_t.cumsum(0) - batch.lens_t) + accepted
                row_ends = ends.repeat_interleave(
                    batch.lens_t, output_size=num_queries
                )
                live = live & (torch.arange(num_queries, device=x.device) < row_ends)
            lanes = torch.arange(layer.raw_width, device=x.device)
            slots, raw_valid = _raw_window_slots(
                req_to_token, reqs, pos, live, lanes, layer.compress_ratio
            )
            write_slots = _raw_write_slots(forward_batch, req_to_token, reqs, pos, live)

        self._eager_compress(
            layer, x, pool, req_to_token, batch, forward_batch,
            is_verify=forward_batch.forward_mode.is_target_verify(),
        )
        raw = self._project_raw_window(layer, x[: write_slots.numel()])
        pool.write_csa_raw_window(layer.layer_id, write_slots, raw)
        raw_windows = pool.get_csa_raw_window(layer.layer_id, slots, raw_valid)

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
        # Prefill reuses the value the prefill metadata refresh already computed.
        glm_meta = batch.prefill_metadata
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

        meta = self._eager_index_meta(
            layer, pool, req_to_token, batch
        )
        comp_idx_all, idx_is_local = self._eager_batched_indexer(
            layer, x, q_lora, positions, batch, meta
        )
        out = self._eager_attention(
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
            raw_windows,
            raw_valid,
            use_sfa,
            has_ghost,
            dcp_decode,
            attn_sink,
        )
        if forward_batch.forward_mode.is_draft_extend_v2():
            out[: write_slots.numel()].masked_fill_(write_slots[:, None, None] == 0, 0)
        return out

    # ------------------------------------------------------------------
    # eager path phases (called by _forward_glm_csa_eager)
    # ------------------------------------------------------------------
    def _eager_batch_layout(self, forward_batch, x) -> _EagerBatch:
        """Resolve the per-request row layout of an eager batch.

        Builds the device-side compressor inputs (``rp_t`` / ``seq_lens_t`` /
        ``lens_t``) and the host mirrors the per-request loop needs, so the
        rest of the eager path never re-derives them.
        """
        # Prefill reuses the per-forward metadata built once by
        # ``_prepare_glm_csa_graph_metadata``; only fall through to the inline build
        # when it is absent (decode/verify eager, or standalone tests).
        meta = (
            self._prefill_metadata
            if self._prefill_batch is not None and self._prefill_batch() is forward_batch
            else None
        )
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
                prefill_metadata=meta,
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
            if self.is_draft_worker:
                draft_lens = (forward_batch.positions[:batch_size] + 1).to(torch.int32)
                seq_lens_t = torch.where(seq_lens_t > 0, draft_lens, 0)
                seq_lens = seq_lens_t.tolist()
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
            seq_lens = [int(v) + draft_n if v > 0 else 0 for v in seq_lens]
            seq_lens_t = torch.where(seq_lens_t > 0, seq_lens_t + draft_n, 0)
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
            is_prefill=mode.is_extend(include_draft_extend_v2=True)
            and not mode.is_target_verify(),
        )

    def _eager_compress(
        self, layer, x, pool, req_to_token, batch, forward_batch, *, is_verify
    ) -> None:
        """One fused compressor call for the whole batch (TH layout).

        It writes the fp32 state rows that the raw window and the next
        forward's prefix reuse read back.
        """
        # Prefill: reuse the ghost-cleaned inputs / cycle table / row->slot
        # grid that the prefill metadata refresh built once per forward.
        meta = batch.prefill_metadata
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
                meta.actual_seq_lengths_q_pa,
                meta.lens,
                meta.start_pos,
                meta.max_new,
                forward_batch=forward_batch,
                cycle_table=meta.cycle_table,
                seqused_clean=meta.seqused_q,
                start_pos_clean=meta.start_pos_clean,
                comp_meta=meta,
                is_verify=is_verify,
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
            forward_batch=forward_batch,
            is_verify=is_verify,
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

        # Prefill reuses the per-request gathers the prefill metadata refresh already did
        # (same req_to_token / reqs / seq_lens inputs, so the results match).
        glm_meta = batch.prefill_metadata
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
                # the prefill metadata refresh always builds the page table; the upstream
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
        from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
            indexer_p128_enabled,
        )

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
                    batch.prefill_metadata,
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
                glm_meta = batch.prefill_metadata
                if (
                    glm_meta is not None
                    and glm_meta.is_prefill
                    and glm_meta.bs == batch.batch_size
                    and glm_meta.T == sum(batch.lens)
                ):
                    buckets = _build_indexer_buckets(
                        glm_meta,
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
        raw_windows,
        raw_valid,
        use_sfa,
        has_ghost,
        dcp_decode,
        attn_sink,
    ):
        """Run the per-request attention (SFA or eager ``attend``) and return.

        Ghost rows are skipped; when SFA is used its output is written back
        into the pre-sliced buffer so a DP-padded batch keeps its full row
        count.
        """
        from sglang.kernels.ops.attention.csa.glm_csa_dcp_remap import (
            mask_empty_partial,
        )
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            dcp_merge_sfa,
            localize_dcp_comp_indices,
            require_sfa_dcp,
            run_sfa,
            sfa_dcp_ready,
            sfa_partial_op,
        )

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
            sink_group = _dcp_sink_group(layer, dcp_group, attn_sink)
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

        glm_meta = batch.prefill_metadata
        if glm_meta is not None and (
            glm_meta.bs != batch.batch_size or glm_meta.T != q.shape[0]
        ):
            glm_meta = None
        if glm_meta is not None:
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
            sfa_raw_indices = [None] * len(real_reqs)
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

            width = layer.raw_width
            raw_kv = raw_windows[offset:end].flatten(0, 1)
            lanes = torch.arange(length * width, device=q.device).view(length, width)
            raw_idx = torch.where(raw_valid[offset:end], lanes, -1)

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
                    raw_off = raw_kv.shape[0]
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
                    layer, q_i, kv_for_attn, topk, attn_sink
                )

        if dcp_decode:
            # The a2a merge returns this rank's h_local heads, so no head
            # slicing is needed after the merge.
            merged = dcp_merge_sfa(
                out_r[: meta.total_real], lse_r[: meta.total_real], sink_group, dcp_group
            )
            out = torch.zeros_like(q)
            out[: meta.total_real] = merged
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
                attn_sink=_local_attn_sink(layer, attn_sink),
                decode=batch.is_decode,
                lens_t=None if sfa_meta is None else sfa_meta.sfa_lens_t,
                cu_seqlens=(
                    None if sfa_meta is None else sfa_meta.sfa_cu_seqlens
                ),
                req_indices=(
                    None if sfa_meta is None else sfa_meta.sfa_req_indices
                ),
                blk_table_t=(
                    None if sfa_meta is None else sfa_meta.sfa_block_table
                ),
                bufs=None if sfa_meta is None else sfa_meta.sfa_bufs,
            )
            if has_ghost:
                out[: meta.total_real] = sfa_out
            else:
                out = sfa_out
        return out

    # ------------------------------------------------------------------
    # graph operator requirements
    # ------------------------------------------------------------------
    @staticmethod
    def _graph_operators_ready(dcp_decode: bool) -> bool:
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            sfa_available,
            sfa_dcp_ready,
        )

        return (
            _compressor_impl() == "compressor_v2"
            and _get_compressor_v2() is not None
            and (sfa_dcp_ready() if dcp_decode else sfa_available())
        )

    @staticmethod
    def _check_graph_operators(dcp_decode: bool) -> None:
        from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
            require_sfa_dcp,
            sfa_available,
        )

        if _compressor_impl() != "compressor_v2" or _get_compressor_v2() is None:
            raise RuntimeError("GLM-CSA graph capture requires compressor_v2")
        if dcp_decode:
            require_sfa_dcp("decode graph")
        elif not sfa_available():
            raise RuntimeError("GLM-CSA graph capture requires a fused decode SFA operator")
