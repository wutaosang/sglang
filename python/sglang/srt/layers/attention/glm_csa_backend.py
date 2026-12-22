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
* ``sfa_decode_op`` (TileLang ``sfa_decode_tilelang``) -- the fused
  sparse-flash-attention decode operator; decode + target-verify graph paths
  go through it.

Two forward routes:

* ``forward_graph`` -- a pure-device decode / target-verify path that captures
  into a CUDA / NPU graph. Layer-independent metadata is built once per forward
  by ``prepare_graph_metadata`` and read by every CSA layer.
* ``forward_eager`` -- the host-side per-request reference path for prefill /
  EXTEND / MIXED, and as a fallback when the graph path is disabled.
"""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

from sglang.kernels.ops.attention.csa import glm_csa_graph_ops as _graph_ops
from sglang.srt.kda_layout import KdaCheck
from sglang.srt.mem_cache.glm_csa_memory_pool import (
    GlmCsaTokenToKVPool,
    LayerSplitGlmCsaTokenToKVPool,
)
from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
    indexer_p128_enabled,
    mx_quant_rows,
)
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.kernels.ops.attention.csa.glm_csa_dcp_remap import (
    mask_empty_partial,
    remap_comp_indices_graph,
)
from sglang.kernels.ops.attention.csa.glm_csa_sfa import (
    dcp_merge_sfa,
    graph_decode_available,
    localize_dcp_comp_indices,
    require_sfa_dcp,
    run_sfa,
    sfa_available,
    sfa_dcp_ready,
    sfa_decode_op,
    sfa_partial_op,
    sfa_prefill_available,
)
from sglang.kernels.ops.attention.csa import glm_csa_compressor_tilelang as _tilelang_compressor
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
    get_is_capture_mode,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

try:
    from sglang.kernels.ops.attention.page_table import (
        div_stride_to_int32 as _div_stride_to_int32,
        gather_rows_at as _gather_rows_at,
        try_decode_tables as _try_decode_tables,
    )
except Exception:  # pragma: no cover - non-Triton platforms fall back
    _div_stride_to_int32 = None
    _gather_rows_at = _try_decode_tables = None
from types import SimpleNamespace
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import (
    create_device_stream,
    create_device_event,
    current_device_stream,
    device_stream_context,
)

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
# is the plain PyTorch reference (no graph capture); ``tilelang`` uses the
# delivered TileLang / DeepGEMM compressor kernels
# (``sglang.kernels.ops.attention.csa.glm_csa_compressor_tilelang``).
_COMPRESSOR_IMPLS = ("compressor_v2", "eager", "tilelang")


def _prefill_meta_impl() -> str:
    """``SGLANG_GLM_CSA_PREFILL_META_IMPL``: ``fused`` (default, one launch) or
    ``eager`` (the reference op-by-op builder, :meth:`GlmCsaMetadata.update_prefill_eager`)."""
    impl = os.environ.get("SGLANG_GLM_CSA_PREFILL_META_IMPL", "fused")
    impl = impl.strip().lower() or "fused"
    if impl not in ("fused", "eager"):
        raise ValueError(f"unknown SGLANG_GLM_CSA_PREFILL_META_IMPL={impl!r}")
    return impl


def _is_power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _is_npu_stream_capturing() -> bool:
    """Whether the current NPU stream is being captured into a graph.

    Used to keep host-side, synchronising reads (``Tensor.tolist()`` -> D2H)
    out of a graph capture, where ACL forbids them (``aclrtMemcpy`` 107030 /
    "operation not permitted when a stream is capturing").  ``torch_npu``
    exposes this as ``torch.npu.is_current_stream_capturing()``; the eager /
    non-NPU case simply returns ``False``.
    """
    try:
        import torch

        npu = getattr(torch, "npu", None)
        check = getattr(npu, "is_current_stream_capturing", None)
        if check is None:
            return False
        return bool(check())
    except Exception:  # noqa: BLE001 - never let a probe decide correctness
        return False


def _compressor_is_graph_safe() -> bool:
    """Whether the selected compressor can run inside a captured decode graph.

    ``compressor_v2`` is the fused operator; ``tilelang`` now has a graph-safe
    path too (``forward_graph`` -> ``_compress_and_scatter_tilelang``, which
    avoids every host read on ``comp_meta``).  ``eager`` walks the batch on the
    host (``seqused.tolist()`` / per-request python loops) and is never
    replayable, so it keeps falling back to the eager forward.
    """
    return _compressor_impl() in ("compressor_v2", "tilelang")


def _compressor_impl() -> str:
    """Selected compressor implementation from ``SGLANG_GLM_CSA_COMPRESSOR_IMPL``.

    * ``compressor_v2`` (default) -- the fused ops-transformer operator; required
      for the decode / verify graph paths.
    * ``eager`` -- the PyTorch reference, for numerical alignment and for
      environments without the operator.  It uses host-side per-request loops,
      so the graph fast paths are disabled.
    * ``tilelang`` -- the delivered TileLang + DeepGEMM compressor kernels.  The
      stack is probed once (``tilelang`` / ``torch_npu`` / ``deep_gemm``); when
      it cannot be imported this falls back to ``compressor_v2`` (or ``eager``
      when that is unavailable too) so the ring writer stays consistent.
    """
    impl = os.environ.get(_COMPRESSOR_IMPL_ENV, "").strip().lower() or "compressor_v2"
    if impl not in _COMPRESSOR_IMPLS:
        print_info_once(
            f"GLM-CSA: unknown {_COMPRESSOR_IMPL_ENV}={impl!r}; expected one of "
            f"{_COMPRESSOR_IMPLS}, falling back to 'compressor_v2'"
        )
        return "compressor_v2"
    if impl == "tilelang" and not _tilelang_compressor.available():
        fallback = "compressor_v2" if _compressor_v2 is not None else "eager"
        print_info_once(
            "GLM-CSA: tilelang compressor requested but the delivered kernels "
            f"are unavailable ({_tilelang_compressor.unavailable_reason()}); "
            f"falling back to {fallback!r}"
        )
        return fallback
    return impl


def _csa_state_slots(req_rows: torch.Tensor, table=None) -> torch.Tensor:
    """The state-pool slot each request row's CSA ring lives in.

    The ring is a sibling of the state pool (see ``CsaRingPool``), so it is
    addressed by the state slot the request holds rather than by the request
    row.  That is what lets the prefix tree keep a ring, hand it back on a hit,
    and move it with a copy-on-write.

    ``table`` is the request-to-token pool; it is resolved from the forward
    context when not given, which a caller preparing a graph replay (no forward
    context yet) must not do.

    Falls back to the row itself when the request table carries no state slots,
    which is the only addressing a model without a state sub-pool has.

    A padded request reads the reserved slot 0. The compressor skips its
    empty segment and the acceptance step excludes it from the commit.
    """
    if table is None:
        table = get_req_to_token_pool()
    if isinstance(table, torch.Tensor):
        raise TypeError("CSA requires the request pool, not the token address tensor")
    rows = req_rows.to(torch.int64)
    if not getattr(table, "holds_state_slots", False):
        return rows
    return table.get_mamba_indices(req_rows).to(torch.int64)


def _padding_blocks(pool):
    # The allocator hands out pages 1..N, including the entire last page.
    # Page zero is reserved in the replicated index and on DCP rank zero.
    # Other DCP ranks own local page zero and have a spare trailing page.
    kv = pool.csa_comp_kv[0].shape[0] - 1 if getattr(pool, "csa_dcp_rank", 0) else 0
    return kv, 0


def _has_real_tokens(forward_batch) -> bool:
    """Whether ``forward_batch`` carries at least one real request row.

    DP attention pads every rank to the same batch shape, so a rank with no
    real work arrives with an empty (``numel == 0``) ``seq_lens``.  Inner
    attention backends reduce ``seq_lens`` (``.max()`` / sum) and raise on an
    empty tensor, so metadata planning must be skipped for such a batch.
    """
    seq_lens = getattr(forward_batch, "seq_lens", None)
    return seq_lens is not None and seq_lens.numel() > 0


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
    ):
        self.bs = bs
        self.dn = dn
        self.T = bs * dn if T is None else T
        self.max_nblk = max_nblk
        self.raw_width = raw_width
        self.ratio = ratio
        self.is_prefill = is_prefill
        self._fused_metadata = (
            not is_prefill
            and self.T == bs * dn > 0
            and torch.device(device).type == "npu"
            and os.getenv("SGLANG_GLM_CSA_FUSED_METADATA", "1") == "1"
            and _compressor_impl() == "tilelang"
        )
        self._fuse_step = False
        self.is_extend = False
        # compressor metadata
        self.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.reqs = torch.empty(bs, dtype=torch.int64, device=device)
        # The state-pool slot each request's CSA ring lives in (the ring is a
        # slot sibling of the state pool). ``reqs`` stays the request row for
        # everything addressed per request (block tables, ``raw_kv_ring``); only
        # the fp32 compressor ring is slot-addressed.
        self.state_slots = torch.empty(bs, dtype=torch.int32, device=device)
        self.lens = torch.full((bs,), dn, dtype=torch.int32, device=device)
        # cu_seqlens = [0, dn, 2*dn, ..., B*dn] for the fixed-dn graph path;
        # update_prefill overwrites it with the variable-length cumsum.
        self.cu_seqlens = torch.arange(
            0, (bs + 1) * dn, dn, dtype=torch.int32, device=device
        )
        self.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
        # k index over the compressor's per-request block slots.
        self.max_new = (dn + ratio - 1) // ratio
        self.i_new = torch.arange(
            self.max_new, dtype=torch.int64, device=device
        )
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
        # Shared-page decode only needs slot scratch on the gather fallback.
        self.comp_slots = None
        self.comp_page_slots = None
        self.block_table = None  # set in update (indexer key page table)
        self.layer_split_page_ids = None
        self.block_table_q = None  # set in update (expand to T)
        # Prefill's ghost-dropped requests packed to a dense ``[B_real, P]``
        # request-level page table, the form the MXFP8 MQA operator takes.  Set
        # on first prefill update (the page width is data dependent).
        self.block_table_real = None
        # MXFP8 MQA decode-graph scratch: the v4 tilelang scorer needs no
        # workspace, only a fixed ``[T, pitch]`` fp32 logits buffer that survives
        # graph replay, so it is cached on the metadata and (re)allocated when
        # the batch/page width changes.  ``None`` until the MXFP8 path is active.
        self.mxfp8_logits = None
        self.mxfp8_scratch_key = None
        # SFA shares the indexer's page ids or uses physical block ids (DCP: local).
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
        self.b_idx = torch.arange(max_nblk, dtype=torch.int64, device=device)
        self.block_end = ((self.b_idx + 1) * ratio - 1).long()
        # Raw-window ring addresses, fully resolved once per forward.
        #   ``ring_row = req_pool_idx * ring_size + pos % ring_size``
        # All of it is layer independent (it depends only on the batch and the
        # positions), so every CSA layer indexes its own ``raw_kv_ring`` with
        # this buffer directly.  ``raw_idx`` (the SFA index) is the ring row,
        # with invalid lanes redirected to the ring's trailing zero row.
        self.reqs_q_full = None  # [T, raw_width], set on first update
        self.raw_loc = None      # [T, raw_width], set on first update

        # ---- hoisted, layer-independent per-forward buffers -----------------
        # cu_seqlens has B segments even for a T-wide verify window.
        self.cycle_table = torch.empty(bs, dtype=torch.int32, device=device)
        self.kernel_slots = torch.empty_like(self.state_slots)
        self.valid = torch.empty(bs, dtype=torch.bool, device=device)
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
        self.indexer_safe_end = (
            torch.empty_like(self.indexer_key_lens)
            if self._fused_metadata and _graph_ops.enabled("FUSE_INDEX_BOUNDS")
            else None
        )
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
        # Invalid rows are redirected to the pool's dummy row and left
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
        self.comp_closed_g = torch.empty(
            bs, self.max_new, dtype=torch.bool, device=device
        )
        self.comp_block_end = torch.empty(
            bs, self.max_new, dtype=torch.int64, device=device
        )
        self.comp_slots_new = torch.empty(
            bs, self.max_new, dtype=torch.int64, device=device
        )
        # Compressor launch constants derived from the row grid above.  They are
        # layer independent, so they are resolved once per forward here instead
        # of being recomputed inside every CSA layer's compressor call (the old
        # code ran ``slots // ratio`` + ``valid.sum(1)`` ~40 times per forward).
        # ``comp_block_ids`` is the closed-block id grid the kernels write to
        # (``slot // ratio``); ``comp_offsets_i32`` is the int32 per-request
        # closed-block count the kernels read.
        self.comp_block_ids = torch.empty(
            bs, self.max_new, dtype=torch.int32, device=device
        )
        self.comp_offsets_i32 = torch.empty(bs, dtype=torch.int32, device=device)
        # Per-forward compressor query width (longest request).  Prefill derives
        # it from the host ``lens_list`` once here so the eager compressor does
        # not have to sync on ``cu_seqlens`` per layer.
        self.compress_max_q = 1
        # ---- compressor launch geometry (host mirrors, resolved once) --------
        # The tilelang compressor's ``_Geometry`` needs the per-request scalars
        # on the *host* (its work buffers and JIT key are sized from plain
        # ints), so every layer used to run ``start_pos.tolist()`` /
        # ``seqused.tolist()`` / ``cu_seqlens.tolist()`` -- three synchronising
        # D2H per layer, ~120 per forward.  They are layer independent, so they
        # are materialised here once and handed to the compressor as plain
        # lists.  ``compress_starts`` already has ghosts (``start_pos < 0``)
        # zeroed, exactly what ``_Geometry`` would do.
        self.compress_starts = None
        self.compress_lengths = None
        # Ghost-cleaned device copy of ``start_pos`` the kernels consume, kept
        # so the per-layer call does not rebuild it with ``torch.where``.
        self.compress_start_pos_t = None
        # Fused-prefill scratch: ghost-cleaned start positions written by the
        # metadata kernel.  Kept separate from ``start_pos_clean`` so the fused
        # path can size it to the live prefill batch (``bs`` can grow).
        self.clean_start_t = torch.empty(bs, dtype=torch.int32, device=device)
        # Number of real (non TP/DP-pad) token rows in ``x``.  Prefill-only:
        # the graph path never pads and must stay free of host reads.
        self.compress_real_tokens = None
        self.comp_row_flat = torch.empty(
            bs * self.max_new, dtype=torch.int64, device=device
        )
        self.comp_slot_flat = torch.empty(
            bs * self.max_new, dtype=torch.int64, device=device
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
        # Batch size the row grid above was allocated for.  Prefill metadata is
        # a singleton that outlives a batch, so ``bs`` can grow between
        # forwards and ``_ensure_comp_grid`` must reallocate on that too.
        self._grid_bs = bs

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
        # Per-forward track-ring publish geometry, resolved once in
        # ``update_prefill`` (see ``track_csa_ring_for_layer_id``).
        self.track_forward_batch = None
        self.track_src_rows = None
        self.track_dst_rows = None
        self.sfa_bufs = {}
        # Attention output scratch, reused by every CSA layer of this forward
        # (the layer consumes it immediately and never holds it across layers).
        self.attn_out = None
        self.attn_out_has_ghost = None

    def _ensure_prefill_request_buffers(self, bs: int, device) -> None:
        """(Re)build the ``[B]`` / ``[B + 1]`` per-request staging tensors the
        fused kernel writes.

        Prefill metadata is a class-level singleton, but ``bs`` varies between
        forwards while the eager reference rebuilds these tensors every call
        (``update_prefill_eager``).  Mirror that here so the fused kernel can
        never index past a buffer sized for an earlier, smaller batch.
        """
        if getattr(self, "_prefill_bs", None) == bs and self.seq_lens.shape[0] == bs:
            return
        self._prefill_bs = bs
        self.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
        self.seqused_clean = torch.empty(bs, dtype=torch.int32, device=device)
        self.start_pos_clean = torch.empty(bs, dtype=torch.int32, device=device)
        self.clean_start_t = torch.empty(bs, dtype=torch.int32, device=device)
        self.cu_seqlens = torch.empty(bs + 1, dtype=torch.int32, device=device)

    def _ensure_comp_grid(self, max_new: int) -> None:
        """(Re)allocate the row->slot grid when ``max_new`` changes.

        The graph path fixes ``max_new`` from ``dn``; prefill derives it from
        the batch's extend lengths, so the buffers are reallocated only when a
        longer chunk arrives.
        """
        if (
            self.comp_offsets is not None
            and self.max_new == max_new
            and getattr(self, "_grid_bs", None) == self.bs
        ):
            return
        self.max_new = max_new
        bs = self.bs
        self._grid_bs = bs
        device = self.seq_lens.device
        # ``i_new`` only ever changes length with ``max_new``; keep a capacity
        # arange and hand out a slice so a length change costs no kernel launch.
        i_new_cap = getattr(self, "_i_new_cap", None)
        if i_new_cap is None or i_new_cap.numel() < max_new:
            new_cap = max(max_new, 2 * (i_new_cap.numel() if i_new_cap is not None else 0), 1024)
            i_new_cap = torch.arange(new_cap, dtype=torch.int64, device=device)
            self._i_new_cap = i_new_cap
        self.i_new = i_new_cap[:max_new]
        self.comp_b_start = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_nblk = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_offsets = torch.empty(bs, dtype=torch.int64, device=device)
        self.comp_row_idx = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )
        self.comp_valid_g = torch.empty(
            bs, max_new, dtype=torch.bool, device=device
        )
        # "Fully closed" mask: valid blocks whose end token is inside the
        # accepted prefix.  The tail half-block is valid for the kernel's
        # ``comp_offsets`` count but carries ``slot = -1`` and must not be
        # scattered by the fused path.
        self.comp_closed_g = torch.empty(
            bs, max_new, dtype=torch.bool, device=device
        )
        self.comp_block_end = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )
        self.comp_slots_new = torch.empty(
            bs, max_new, dtype=torch.int64, device=device
        )
        # Rebuilt with the grid: see the ``__init__`` comment.
        self.comp_block_ids = torch.empty(
            bs, max_new, dtype=torch.int32, device=device
        )
        self.comp_offsets_i32 = torch.empty(bs, dtype=torch.int32, device=device)
        self.comp_row_flat = torch.empty(
            bs * max_new, dtype=torch.int64, device=device
        )
        self.comp_slot_flat = torch.empty(
            bs * max_new, dtype=torch.int64, device=device
        )

    def update(
        self,
        forward_batch,
        req_to_token: torch.Tensor,
        positions: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
        ratio: int,
        is_verify: bool,
        is_extend: bool = False,
        *,
        req_pool=None,
        page_tables_ready: bool = False,
    ) -> None:
        """In-place refresh from the live forward_batch (all device ops).

        Split into a request/page-table half (identical across the speculative
        draft steps) and a position-dependent half (refreshed every step).
        """
        self.update_static(
            forward_batch,
            req_to_token,
            pool,
            ratio,
            is_verify,
            is_extend,
            req_pool=req_pool,
            page_tables_ready=page_tables_ready,
        )
        self.update_dynamic(positions, pool, ratio)

    def update_static(
        self,
        forward_batch,
        req_to_token: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
        ratio: int,
        is_verify: bool,
        is_extend: bool = False,
        *,
        req_pool=None,
        page_tables_ready: bool = False,
    ) -> None:
        """Request / page-table half of :meth:`update` (step-invariant)."""
        bs = self.bs
        dn = self.dn
        T = self.T
        device = self.seq_lens.device
        self.is_extend = is_extend
        self._ring_size = pool.csa_ring_size
        self._token_table = req_to_token
        # Verify also has fixed-width rows. Keep the request/slot check
        # in the graph even when its page tables were staged on a side stream.
        self._fuse_step = (
            self._fused_metadata
            and self.raw_width <= 7
            and _graph_ops.enabled("FUSE_DRAFT_META")
        )
        if self._fuse_step:
            from .glm_csa_metadata_kernels import prepare_request_slots

            if prepare_request_slots(self, forward_batch, pool, req_pool):
                if not page_tables_ready:
                    self.update_page_tables(self.reqs, req_to_token, pool)
                return
        self.seq_lens.copy_(forward_batch.seq_lens[:bs])
        self.reqs.copy_(forward_batch.req_pool_indices[:bs])
        # Row 0 is reserved, including during capture. A real request at
        # prefix zero must still consume its root and produce its first pair.
        self.valid.copy_(self.reqs > 0)
        failures = getattr(getattr(pool, "mamba_pool", None), "kda_failures", None)
        if failures is not None:
            # A failed window must issue neither real page nor ring writes
            # while its status is travelling with the previous result.
            self.valid.logical_and_(~failures.any())
            self.reqs.masked_fill_(~self.valid, 0)
        # Standalone metadata builders can also use a stateless token table.
        slots = (
            _csa_state_slots(self.reqs, req_pool)
            if req_pool is not None or getattr(pool, "csa_ring_pool", None) is not None
            else self.reqs
        )
        self.state_slots.copy_(slots)
        self.state_slots.masked_fill_(~self.valid, 0)
        self.kernel_slots.copy_(self.state_slots)
        self.kernel_slots.masked_fill_(~self.valid, -1)
        if not self._fused_metadata:
            self.cycle_table.copy_(self.state_slots)
            self.seqused_clean.copy_(self.lens)
            self.seqused_clean.masked_fill_(~self.valid, 0)
            self.reqs_q.copy_(self.reqs[:, None].expand(bs, dn).reshape(T))
            if self.reqs_q_full is None:
                self.reqs_q_full = torch.empty(
                    T, self.raw_width, dtype=torch.int64, device=device
                )
                self.raw_loc = torch.empty_like(self.reqs_q_full)
            self.reqs_q_full.copy_(
                self.state_slots[:, None, None]
                .expand(bs, dn, self.raw_width)
                .reshape(T, self.raw_width)
            )
        if not page_tables_ready:
            self.update_page_tables(self.reqs, req_to_token, pool)
        if self._fused_metadata:
            return
        self.ghost.copy_((~self.valid)[:, None].expand(bs, dn).reshape(T, 1))
        self.row_request.copy_(
            torch.arange(bs, dtype=torch.int32, device=device)
            .view(bs, 1)
            .expand(bs, dn)
            .reshape(T)
        )

    def update_page_tables(self, reqs, req_to_token, pool):
        """Read request pages only. No dependency on draft outputs or ring slots."""
        bs = self.bs
        device = self.seq_lens.device
        page_size = pool.sfa_block_size() if hasattr(pool, "sfa_block_size") else 1
        shared_pages = page_size > 1 and page_size == pool.indexer_block_size()
        # The fused kernel computes its own columns. Use the staged request
        # rows on the side stream and skip the fallback's clamp and gather.
        if (
            (page_size == 1 or shared_pages)
            and self._fused_metadata
            and _try_decode_tables is not None
            and req_to_token.device.type != "cpu"
            and getattr(pool, "csa_dcp_size", None) == 1
            and os.getenv("SGLANG_GLM_CSA_DIRECT_TABLES", "1") == "1"
            and _try_decode_tables(
                self,
                req_to_token,
                pool.csa_ratio,
                pool.indexer_block_size(),
                reqs=reqs,
                shared_pages=shared_pages,
                request_only=(
                    shared_pages
                    and getattr(pool, "csa_indexer_p128", False)
                    and _graph_ops.enabled("COMPACT_TABLES")
                ),
            )
        ):
            return

        # When SFA and the indexer share a page layout, read one block end
        # per page.
        block_end = self.block_end[::page_size] if shared_pages else self.block_end
        block_end = block_end.clamp(min=0, max=req_to_token.shape[1] - 1).contiguous()
        slots = self.comp_page_slots if shared_pages else self.comp_slots
        shape = (bs, block_end.numel())
        if slots is None or slots.shape != shape:
            slots = torch.empty(shape, dtype=torch.int64, device=device)
            if shared_pages:
                self.comp_page_slots = slots
            else:
                self.comp_slots = slots
        if (
            _gather_rows_at is not None
            and req_to_token.device.type != "cpu"
            and req_to_token.stride(1) == 1
        ):
            _gather_rows_at(req_to_token, reqs, block_end, slots)
        else:
            slots.copy_(req_to_token[reqs[:, None], block_end])

        # All tables are captured by address. Refresh their contents in place.
        layer_split = isinstance(pool, LayerSplitGlmCsaTokenToKVPool)
        if shared_pages:
            page_table = self.block_table
            # Physical page IDs are kept separately from the packed read table.
            if layer_split or page_table is None or page_table.shape != shape:
                page_table = torch.empty(shape, dtype=torch.int32, device=device)
            divisor = self.ratio * page_size
            if _div_stride_to_int32 is not None and slots.device.type != "cpu":
                _div_stride_to_int32(slots, page_table, 1, divisor)
            else:
                page_table.copy_(slots // divisor)
        else:
            page_table = pool.indexer_page_table(self.comp_slots)

        csa_block_table = None
        if layer_split:
            page_table, csa_block_table = self._plan_layer_split_graph_pages(
                pool, page_table
            )
        if self.block_table is None or self.block_table.shape != page_table.shape:
            self.block_table = page_table
        elif self.block_table is not page_table:
            self.block_table.copy_(page_table)
        self.block_table_q = self._expand_pages(self.block_table, self.block_table_q)
        if shared_pages:
            self.csa_block_table = self.block_table
            self.csa_block_table_q = self.block_table_q
            return

        # SFA with one block per page reads physical block IDs.
        if csa_block_table is None:
            csa_block_table = pool.csa_block_table(self.comp_slots)
        if (
            self.csa_block_table is None
            or self.csa_block_table.shape != csa_block_table.shape
        ):
            self.csa_block_table = csa_block_table
        else:
            self.csa_block_table.copy_(csa_block_table)
        self.csa_block_table_q = self._expand_pages(
            self.csa_block_table, self.csa_block_table_q
        )

    def _expand_pages(self, table, out):
        # Broadcast straight into the graph's [B*dn, P] storage. Flattening an
        # expanded view first would allocate and copy a second full table.
        if self.dn == 1 and table.is_contiguous():
            return table
        shape = (self.T, table.shape[1])
        if out is None or out.shape != shape:
            out = table.new_empty(shape)
        out.view(self.bs, self.dn, table.shape[1]).copy_(table[:, None, :])
        return out

    def _refresh_writes(self, positions: torch.Tensor, pool, ratio: int) -> None:
        # Positions are absolute. The target and proposal carry an old prefix
        # length and the teacher carries a physical end. Both write from the
        # first position, including on later steps of a captured draft loop.
        bs = self.bs
        req_to_token = self._token_table
        if not self._fuse_step:
            self.start_pos.copy_(positions.reshape(bs, self.dn)[:, 0])
            # Match the fused compressor on every dynamic draft refresh.
            self.start_pos.masked_fill_(self.reqs <= 0, -1)
        if self._fused_metadata:
            from .glm_csa_metadata_kernels import prepare_compressor

            # TileLang consumes block ids/counts directly. Only compressor_v2
            # needs the packed row prefix sum and scatter map below.
            prepare_compressor(
                self, req_to_token, ratio, positions if self._fuse_step else None
            )
            self.compress_start_pos_t = self.start_pos_clean
            self.compress_starts = self.compress_lengths = self.compress_real_tokens = None
            return

        self.start_pos_clean.copy_(self.start_pos.clamp(min=0))
        # Compressor row -> cache slot, resolved end to end (was
        # ``_row_to_slot`` + the index half of ``_scatter_comp``).
        #
        # The ghost-cleaned start_pos/seqused are used so ghost rows close no
        # block (nblk == 0 -> every cell invalid) and never touch the cache.
        # ``num_comp_rows`` is the operator's allocated row count, so the
        # scatter target is a capture-fixed buffer and no per-layer trim is
        # needed.  Rows the operator left uninitialised are marked invalid,
        # moved to the dummy pool row there.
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
        # Only closed blocks own destinations. Leave -1 in all other lanes.
        self.comp_closed_g.copy_(
            self.comp_block_end
            <= (self.start_pos_clean[:, None] + self.seqused_clean[:, None] - 1)
        )
        self.comp_slots_new.masked_fill_(~self.comp_closed_g, -1)
        # Compressor launch constants, resolved once per forward (see
        # ``__init__``): the per-layer compressor call reuses them instead of
        # recomputing ``slot // ratio`` and ``valid.sum(1)`` ~40 times.
        self.comp_block_ids.copy_(
            (self.comp_slots_new // ratio).to(torch.int32)
        )
        self.comp_offsets_i32.copy_(
            self.comp_valid_g.to(torch.int32).sum(dim=1).to(torch.int32)
        )
        # Ghost-cleaned ``start_pos`` the compressor kernels consume.  The graph
        # path runs this same ``where`` per layer today (``_Geometry``'s
        # graph branch rebuilds it), so hoisting it here removes ~40 identical
        # elementwise ops.  No host read: capture forbids it.
        # Kept in place for the same address-stability reason as the block
        # tables above.
        compress_start_pos_t = torch.where(
            self.start_pos < 0, torch.zeros_like(self.start_pos), self.start_pos
        ).to(torch.int32).contiguous()
        if (
            self.compress_start_pos_t is None
            or self.compress_start_pos_t.shape != compress_start_pos_t.shape
        ):
            self.compress_start_pos_t = compress_start_pos_t
        else:
            self.compress_start_pos_t.copy_(compress_start_pos_t)
        # Graph replay keeps the same capture buffer; empty rows need no verdict
        # here either -- they are ghosted to ``seqused = 0`` above and the
        # kernels only count rows with ``n > 0`` as live.
        self.compress_starts = None
        self.compress_lengths = None
        self.compress_real_tokens = None
        # Only the slot of a fully closed cell is needed, so there is no separate
        # mask grid to build: invalid cells, the tail half-block and cells past
        # the operator's row count are dropped by ``flat_row`` below, which
        # sends them to the spare lane.
        self.comp_row_flat.copy_(self.comp_row_idx.reshape(-1))
        self.comp_slot_flat.copy_(self.comp_slots_new.reshape(-1))
        # Scatter the [B, max_new] grid into [num_comp_rows].  Cells that are
        # invalid or past the operator's row count go to the extra +1 lane and
        # are dropped.  ``scatter_scratch`` is reset to -1 (== invalid slot)
        # first and keeps it wherever nothing is written, so the stale-slot
        # reset and the drop lane cost one ``fill_`` plus one scalar where.
        self.scatter_scratch.fill_(-1)
        flat_row = torch.where(
            self.comp_closed_g.reshape(-1) & (self.comp_row_flat < self.num_comp_rows),
            self.comp_row_flat,
            self.num_comp_rows,
        )
        self.scatter_scratch.scatter_(0, flat_row, self.comp_slot_flat)
        self.row_to_slot.copy_(self.scatter_scratch[: self.num_comp_rows])
        # Derived, constant masks / indices.  The dummy slot depends only on the
        # pool row count (identical for every CSA layer), so it is resolved
        # here from layer 0 without needing the layer.
        self.comp_valid.copy_(self.row_to_slot >= 0)
        blk = self.row_to_slot // ratio
        dummy_kv, dummy_idx = _padding_blocks(pool)
        # The indexer key cache is full: write every completed block at its
        # global id.  The SFA comp cache is sharded under DCP, so route each row
        # to its page-interleaved local id and send non-owned rows to the dummy
        # row (``dcp_size == 1`` is the identity, everything owned).
        self.comp_block_idx.copy_(blk)
        self.comp_block_idx.masked_fill_(~self.comp_valid, dummy_idx)
        owned = self.comp_valid & pool.csa_block_is_local(blk)
        local_kv = pool.csa_block_to_local(blk)
        self.comp_block_kv.copy_(local_kv)
        self.comp_block_kv.masked_fill_(~owned, dummy_kv)

    def _plan_layer_split_graph_pages(
        self, pool: LayerSplitGlmCsaTokenToKVPool, page_table: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Resolve the owner broadcast and its request-local tables."""
        page_rows = pool.indexer_block_size()
        pool_pages = pool.csa_idx_comp_kv[0].shape[0] // page_rows
        batch, pages_per_req = page_table.shape
        num_pages = batch * pages_per_req
        if num_pages >= pool_pages:
            self.layer_split_page_ids = None
            return page_table, None

        # Verify metadata may update outside the graph. Refresh these IDs in
        # place so replay's captured gather reads the current request pages.
        page_ids = page_table.flatten().to(torch.long).clamp(0, pool_pages - 1)
        if (
            self.layer_split_page_ids is None
            or self.layer_split_page_ids.shape != page_ids.shape
        ):
            self.layer_split_page_ids = page_ids
        else:
            self.layer_split_page_ids.copy_(page_ids)
        device = page_table.device
        page_table = torch.arange(
            num_pages, dtype=torch.int32, device=device
        ).reshape(batch, pages_per_req)
        if pool.sfa_block_size() > 1:
            return page_table, page_table

        csa_block_table = (
            torch.arange(num_pages * page_rows, dtype=torch.int32, device=device)
            .reshape(batch, pages_per_req * page_rows)[:, : self.max_nblk]
            .contiguous()
        )
        return page_table, csa_block_table

    def update_dynamic(
        self,
        positions: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
        ratio: int,
    ) -> None:
        """Position-dependent half of :meth:`update` (draft steps refresh it)."""
        self._refresh_writes(positions, pool, ratio)
        if self._fuse_step:
            return
        # raw window (per query row)
        if self._fused_metadata:
            from .glm_csa_metadata_kernels import update_raw_window

            update_raw_window(self, positions, ratio)
            return
        b_visible = (positions + 1) // ratio               # [T]
        self.raw_start.copy_((ratio * (b_visible - 1)).to(torch.int32))
        self.raw_start.masked_fill_(b_visible <= 0, 0)
        self.raw_abs.copy_(
            self.raw_start[:, None] + self.j_raw[None, :]
        )
        self.raw_valid.copy_((self.raw_abs <= positions[:, None]) & ~self.ghost)
        # SFA ``raw_idx``: the window lane's position modulo the ring
        # (``pos % ring_size``), ``-1`` past the causal cut.  The SFA's
        # ``raw_window`` is ``[batch, ring_size, D]`` and it indexes
        # ``raw_window[req, raw_idx]``, so a *relative* ring offset is exactly
        # right -- no absolute row.  Built once per forward; every CSA layer
        # reuses it.  ``state_loc`` below still uses the absolute bank address
        # for the fp32 ``csa_state`` (a different buffer).
        raw_mod = self.raw_abs.long().clamp(min=0) % self._ring_size
        self.raw_loc.copy_(
            self.reqs_q_full * self._ring_size + raw_mod
        )
        self.raw_idx.copy_(raw_mod.to(torch.int32))
        self.raw_idx.masked_fill_(~self.raw_valid, -1)
        # Indexer operator per-query causal key length (compressed blocks).
        # ``b_visible`` is exactly ``(positions + 1) // ratio``.
        self.indexer_key_lens.copy_(
            b_visible.clamp(max=self.max_nblk)
            .masked_fill(self.ghost.flatten(), 0)
            .to(torch.int32)
        )

    # ------------------------------------------------------------------
    # Prefill / extend: fused geometry (host staging + ONE kernel launch)
    # ------------------------------------------------------------------
    def _prefill_fusable(self, pool) -> bool:
        """The fused kernel tiles key pages in powers of two; anything else
        (and CPU tensors) keeps the reference path."""
        if self.seq_lens.device.type == "cpu":
            return False
        page_k = pool.indexer_block_size() if hasattr(pool, "indexer_block_size") else None
        return page_k is not None and _is_power_of_two(page_k)

    def _pf_buf(self, name: str, numel: int, dtype: torch.dtype) -> torch.Tensor:
        """Capacity-cached flat scratch for the fused prefill path; returns a
        ``[:numel]`` view (length 0 allowed)."""
        bufs = self.__dict__.setdefault("_pf_bufs", {})
        buf = bufs.get(name)
        if buf is None or buf.numel() < numel:
            cap = max(numel, 2 * buf.numel() if buf is not None else 0, 1024)
            buf = torch.empty(cap, dtype=dtype, device=self.seq_lens.device)
            bufs[name] = buf
        return buf[:numel]

    def _pf_shape(self, name: str, shape, dtype: torch.dtype) -> torch.Tensor:
        """Exact-shape scratch (consumers slice rows / columns of it).  Zero-sized
        dims are backed by a one-element allocation so the kernel always gets a
        valid pointer."""
        bufs = self.__dict__.setdefault("_pf_bufs", {})
        key = f"{name}{tuple(shape)}{dtype}"
        buf = bufs.get(key)
        if buf is None:
            alloc = tuple(max(s, 1) for s in shape)
            buf = torch.empty(alloc, dtype=dtype, device=self.seq_lens.device)
            buf = buf[tuple(slice(0, s) for s in shape)]
            bufs[key] = buf
        return buf

    def update_prefill(
        self,
        forward_batch,
        positions: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
        ratio: int,
    ) -> None:
        """In-place refresh for a prefill / extend batch -- fused geometry.

        Produces exactly the tensors :meth:`update_prefill_eager` produces, but
        in one device dispatch:

        * every scalar the old path read back from the device
          (``start_pos.tolist()``, ``cu_seqlens.tolist()``, the
          ``indexer_page_table`` alignment probe) is derived on the host from
          ``seq_lens_cpu`` / ``extend_seq_lens_cpu``;
        * the per-request Python loops (key pages, raw windows) and the ~60
          small tensor ops are folded into ONE Triton launch
          (``glm_csa_metadata_kernels.build_prefill_metadata``) that reads a
          single pinned ``[13, B + 1]`` int64 staging buffer plus
          ``req_to_token``;
        * the only remaining device ops are ``torch.tensor(reqs)`` and the
          ``_csa_state_slots`` lookup (the kernel needs the state slots as an
          input), i.e. 2 H2D copies, 1 lookup and 1 launch per forward.

        ``SGLANG_GLM_CSA_PREFILL_META_IMPL=eager`` selects the reference path;
        it is also used on CPU and when the key page width is not a power of
        two the kernel can tile.
        """
        if _prefill_meta_impl() == "eager" or not self._prefill_fusable(pool):
            return self.update_prefill_eager(forward_batch, positions, pool, ratio)

        from .glm_csa_metadata_kernels import (
            GEO_REALIDX_ROW,
            GEO_ROWS,
            build_prefill_metadata,
        )

        bs = forward_batch.batch_size
        self.bs = bs
        n_rows = positions.shape[0]
        device = self.seq_lens.device
        width = self.raw_width
        self._ensure_prefill_request_buffers(bs, device)

        # ---- host geometry (pure Python; no device work) ------------------
        req_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
        seq_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        ext_cpu = forward_batch.extend_seq_lens_cpu
        if req_cpu is not None:
            reqs = [int(v) for v in req_cpu.tolist()[:bs]]
        else:
            reqs = [int(v) for v in forward_batch.req_pool_indices.tolist()[:bs]]
        if seq_cpu is not None:
            seqs = [int(v) for v in seq_cpu.tolist()[:bs]]
        else:
            seqs = [int(v) for v in forward_batch.seq_lens.tolist()[:bs]]
        if ext_cpu is not None:
            lens = [int(v) for v in (ext_cpu.tolist() if hasattr(ext_cpu, "tolist") else ext_cpu)]
        else:
            lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
        if len(lens) < bs:
            lens += [1] * (bs - len(lens))
        lens = lens[:bs]

        starts = [s - l for s, l in zip(seqs, lens)]
        dense = [-1] * bs
        d = 0
        for i in range(bs):
            if lens[i] > 0 and seqs[i] > 0:
                dense[i] = d
                d += 1
        has_ghost = any(l == 0 or s == 0 for l, s in zip(lens, seqs)) or sum(lens) != n_rows

        from sglang.srt.layers.cp.utils import is_cp_active

        cp_local = is_cp_active(forward_batch)
        cp_size = cp_rank = None
        if cp_local:
            from sglang.srt.layers.cp.base import ContextParallelStrategyKind, get_cp_strategy
            from sglang.srt.runtime_context import get_parallel

            assert get_cp_strategy().kind == ContextParallelStrategyKind.INTERLEAVE, (
                "GLM-CSA prefill CP row layout assumes the interleave strategy"
            )
            parallel = get_parallel()
            cp_size, cp_rank = parallel.attn_cp_size, parallel.attn_cp_rank
            from sglang.srt.layers.cp.interleave import interleave_rows_per_request

            sfa_lens_host = list(interleave_rows_per_request(lens, cp_rank, cp_size))
        else:
            sfa_lens_host = list(lens)

        real_idx = [i for i in range(bs) if sfa_lens_host[i] != 0 and seqs[i] != 0]
        nreal = len(real_idx)
        real_pos = [-1] * bs
        for k, i in enumerate(real_idx):
            real_pos[i] = k
        sfa_cu = [0]
        for n in sfa_lens_host:
            sfa_cu.append(sfa_cu[-1] + n)
        total_real = sfa_cu[-1]

        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)

        nblk_hist = [s // ratio for s in seqs]
        nblk_off = [0]
        for n in nblk_hist:
            nblk_off.append(nblk_off[-1] + n)

        page_k = pool.indexer_block_size()
        page_cnt = [(n + page_k - 1) // page_k for n in nblk_hist]
        page_off = [0]
        for n in page_cnt:
            page_off.append(page_off[-1] + n)
        nblk_max = max(nblk_hist, default=0)

        start_c = [max(s, 0) for s in starts]
        ln_c = [0 if s < 0 else l for s, l in zip(starts, lens)]
        first = [s // ratio for s in start_c]
        comp_nblk = [(s + l) // ratio - f for s, l, f in zip(start_c, ln_c, first)]
        comp_offsets = [0]
        for n in comp_nblk:
            comp_offsets.append(comp_offsets[-1] + n)

        max_new = max(((l + ratio - 1) // ratio for l in lens), default=0)
        self._ensure_comp_grid(max_new)
        num_comp_rows = min(n_rows, n_rows // ratio + bs)
        if self.num_comp_rows != num_comp_rows:
            self.num_comp_rows = num_comp_rows
            # ``build_prefill_metadata``'s row partition stores every entry
            # [0, num_comp_rows) unconditionally, so no -1 prefill is needed.
            self.row_to_slot = torch.empty(num_comp_rows, dtype=torch.int64, device=device)
            self.scatter_scratch = torch.empty(num_comp_rows + 1, dtype=torch.int64, device=device)
            self.comp_valid = torch.empty(num_comp_rows, dtype=torch.bool, device=device)
            self.comp_block_kv = torch.empty(num_comp_rows, dtype=torch.int64, device=device)
            self.comp_block_idx = torch.empty(num_comp_rows, dtype=torch.int64, device=device)
        if self.comp_slots_new.dtype != torch.int64 or not self.comp_slots_new.is_contiguous():
            self.comp_slots_new = torch.empty(bs, max_new, dtype=torch.int64, device=device)

        # ---- one pinned staging buffer -> one H2D ------------------------
        def _row(vals, fill=0):
            return list(vals) + [fill] * (bs + 1 - len(vals))

        host = torch.tensor(
            [
                _row(reqs),
                _row(seqs),
                _row(lens),
                _row(dense),
                _row(real_pos),
                cu,
                comp_offsets,
                nblk_off,
                page_off,
                sfa_cu,
                _row(sfa_lens_host),
                _row(nblk_hist),
                _row(real_idx, fill=-1),
            ],
            dtype=torch.int64,
        )
        pf = self.__dict__.setdefault("_pf_geo", {})
        geo = pf.get("dev")
        if geo is None or geo.shape[1] != bs + 1:
            pf["pin"] = torch.empty((GEO_ROWS, bs + 1), dtype=torch.int64, pin_memory=True)
            geo = pf["dev"] = torch.empty((GEO_ROWS, bs + 1), dtype=torch.int64, device=device)
        pf["pin"].copy_(host)
        geo.copy_(pf["pin"], non_blocking=True)

        # ---- scratch + the two inputs the kernel cannot derive ------------
        self.reqs = torch.tensor(reqs, dtype=torch.int64, device=device)
        state_slots = _csa_state_slots(self.reqs)
        dummy_kv, dummy_idx = _padding_blocks(pool)

        page_w = max((page_cnt[i] for i in real_idx), default=0)
        sfa_m = max((nblk_hist[i] for i in real_idx), default=0)
        shared = (
            hasattr(pool, "sfa_block_size")
            and pool.sfa_block_size() > 1
            and pool.sfa_block_size() == page_k
        )
        if nreal == 0:
            block_table_real = torch.zeros((0, 0), dtype=torch.int32, device=device)
        else:
            # Exact width (may be 0) matches the eager ``pad_sequence`` result;
            # ``_pf_shape`` backs a zero-width view with a real allocation so
            # the Triton pointer stays valid.
            block_table_real = self._pf_shape("bt_real", (nreal, page_w), torch.int32)
        if shared and block_table_real.shape[1] > 0:
            sfa_block_table = block_table_real
        elif shared:
            sfa_block_table = self._pf_shape("sfa_bt", (nreal, 1), torch.int32)
            # No page exists, so the kernel skips this table; eager publishes
            # zeros here, so match it instead of leaking scratch contents.
            sfa_block_table.zero_()
        elif nreal == 0:
            sfa_block_table = self._pf_shape("sfa_bt", (0, 1), torch.int32)
        else:
            sfa_block_table = self._pf_shape("sfa_bt", (nreal, max(sfa_m, 1)), torch.int32)

        self.kernel_slots = self._pf_buf("ks", bs, state_slots.dtype)
        self.cycle_table = self._pf_buf("ct", bs, torch.int32)
        # ``compress_start_pos_t`` is exactly the ghost-cleaned start position
        # the kernel writes into ``start_pos_clean``; alias it instead of
        # leaving a separate scratch buffer uninitialised.
        self.compress_start_pos_t = self.start_pos_clean
        local_lens_t = self._pf_buf("llt", bs, torch.int32)
        self._pf_local_lens_t = local_lens_t
        if self.row_request.numel() != n_rows:
            self.row_request = torch.empty(n_rows, dtype=torch.int32, device=device)
        if self.indexer_key_lens.numel() != n_rows:
            self.indexer_key_lens = self._pf_buf("ikl", n_rows, torch.int32)
        raw_idx_rows = self._pf_buf("raw_rows", n_rows * width, torch.int32).view(n_rows, width)
        total_cap = max(total_real, 1)
        sfa_local = self._pf_buf("sfa_local", total_cap * width, torch.int32).view(total_cap, width)
        sfa_flat = self._pf_buf("sfa_flat", total_cap * width, torch.int32).view(total_cap, width)
        sfa_req = self._pf_buf("sfa_req", total_cap, torch.int32)
        self.sfa_raw_idx_local = sfa_local[:total_real]
        self.sfa_raw_idx_flat = sfa_flat[:total_real]
        self.sfa_req_indices = sfa_req[:total_real]
        self.sfa_lens_t = self._pf_buf("sfa_lens", max(nreal, 1), torch.int32)[:nreal]
        self.sfa_cu_seqlens = self._pf_buf("sfa_cu", nreal + 1, torch.int32)
        if nreal == 0:
            self.sfa_cu_seqlens.zero_()
        self.req_comp_slots_flat = self._pf_buf("rcs", nblk_off[-1], torch.int64)
        self.req_block_ids_flat = self._pf_buf("rbi", nblk_off[-1], torch.int32)
        self.req_pages_flat = self._pf_buf("rpg", page_off[-1], torch.int32)
        self.raw_idx_rows = raw_idx_rows
        raw_rows_max = max(
            max((min(seqs[i] - lens[i], 2) + lens[i] for i in real_idx), default=0), 1
        )
        # ``build_prefill_metadata`` reads these two tables off ``meta``; publish
        # them before the launch (they are only refreshed below in the host
        # attribute block).  Without this the kernel receives the stale
        # ``None`` from ``__init__``.
        self.block_table_real = block_table_real
        self.sfa_block_table = sfa_block_table
        # ``build_prefill_metadata`` sizes the lane grid from ``meta.T`` and
        # passes it to the kernel, so publish the live token count first.
        self.T = n_rows

        build_prefill_metadata(
            self,
            geo,
            get_req_to_token_pool().req_to_token,
            positions,
            state_slots,
            ratio,
            cp_size if cp_size else 1,
            cp_rank if cp_rank is not None else 0,
            nblk_max,
            page_k,
            block_table_real.shape[1],
            sfa_block_table.shape[1],
            shared,
            raw_rows_max,
            dummy_kv,
            dummy_idx,
            block_table_real=block_table_real,
            sfa_block_table=sfa_block_table,
        )

        # ---- host attributes + zero-copy per-request views ----------------
        self.state_slots = state_slots
        self.seq_lens_list = seqs
        self.lens_list = lens
        self.reqs_list = reqs
        self.dense = dense
        self.has_ghost = has_ghost
        self.compress_max_q = max(lens) if lens else 1
        self.compress_starts = start_c
        self.compress_lengths = [cu[i + 1] - cu[i] for i in range(bs)]
        self.compress_real_tokens = sum(lens) if lens else -1
        self.real_pages = [
            self.req_pages_flat[page_off[i] : page_off[i] + page_cnt[i]] for i in real_idx
        ]
        self.real_counts = [nblk_hist[i] for i in real_idx]
        self.real_lens = [sfa_lens_host[i] for i in real_idx]
        self.total_real = self.sfa_total_real = total_real
        self.sfa_slab_request_rows = (
            None if nreal == bs else geo[GEO_REALIDX_ROW, :nreal]
        )
        self.sfa_slab_rows = raw_rows_max
        self.cp_local_lens = sfa_lens_host if cp_local else None
        self.cp_local_lens_t = local_lens_t[:bs] if cp_local else None
        self.req_nblk = nblk_hist
        # Ghost requests stay ``None`` exactly like ``update_prefill_eager``;
        # downstream skips them, but the shared metadata is compared field by
        # field with the reference.
        def _ghost(i):
            return lens[i] == 0 or seqs[i] == 0

        self.req_comp_slots = [
            None
            if _ghost(i)
            else self.req_comp_slots_flat[nblk_off[i] : nblk_off[i] + nblk_hist[i]]
            for i in range(bs)
        ]
        self.req_block_ids = [
            None
            if _ghost(i)
            else self.req_block_ids_flat[nblk_off[i] : nblk_off[i] + nblk_hist[i]]
            for i in range(bs)
        ]
        self.req_pages = [
            None
            if _ghost(i)
            else self.req_pages_flat[page_off[i] : page_off[i] + page_cnt[i]]
            for i in range(bs)
        ]
        self._prepare_layer_split_prefill(forward_batch, pool, seqs, lens, ratio)
        raw_prefill = [None] * bs
        for i in range(bs):
            if lens[i] == 0 or seqs[i] == 0:
                continue
            off = sfa_cu[i]
            raw_prefill[i] = _RawWindowIndex(
                raw_idx=sfa_local[off : off + sfa_lens_host[i]]
            )
        self.raw_prefill = raw_prefill
        self.block_table_real = block_table_real
        self.sfa_block_table = sfa_block_table
        self.indexer_buckets = None
        self.sfa_bufs = {}

        # ``indexer_page_table(..., check_align=True)`` runs a one-shot page
        # alignment guard on the first table build.  The fused kernel derives
        # the same pages without that host check, so replay it once here (the
        # eager builder does exactly this on the first real request).
        if (
            getattr(pool, "_indexer_align_checked", True) is False
            and hasattr(pool, "indexer_page_table")
        ):
            for i in real_idx:
                slots = self.req_comp_slots[i]
                if slots is not None and slots.numel():
                    pool.indexer_page_table(
                        slots,
                        check_align=True,
                        block_ids=self.req_block_ids[i],
                    )
                    break

        self.track_forward_batch = forward_batch
        self.track_src_rows = None
        self.track_dst_rows = None
        track = getattr(forward_batch, "mamba_track_indices", None)
        mask = getattr(forward_batch, "mamba_track_mask", None)
        if (
            track is not None
            and mask is not None
            and track.numel() > 0
            and mask.numel() > 0
        ):
            rows = forward_batch.req_pool_indices
            n = min(
                int(rows.shape[0]), int(track.shape[0]), int(mask.shape[0])
            )
            if n:
                m = mask[:n].to(torch.bool)
                dst_raw = track[:n].to(torch.int64)
                valid = m & (dst_raw > 0)
                src = _csa_state_slots(rows[:n]).to(torch.int64)
                dst = torch.where(valid, dst_raw, src)
                ring = pool.csa_ring_size
                off = torch.arange(ring, device=device)
                self.track_src_rows = (
                    src.reshape(-1, 1) * ring + off[None, :]
                ).reshape(-1)
                self.track_dst_rows = (
                    dst.reshape(-1, 1) * ring + off[None, :]
                ).reshape(-1)
        forward_batch._csa_track_rows = (
            pool, self.track_src_rows, self.track_dst_rows
        )

    def _prepare_layer_split_prefill(self, forward_batch, pool, seq_lens, lens, ratio):
        self.csa_broadcast_rows = pool.compressed_broadcast_rows(self.req_block_ids)
        # None means no CP prefix plan. Empty means the current chunk writes
        # all visible blocks locally.
        forward_batch._csa_prefix_prefetch_pages = None
        if not self.csa_broadcast_rows:
            return

        from sglang.srt.layers.cp.utils import is_cp_active
        from sglang.srt.layers.moe.utils import is_tbo_enabled

        # TBO can interleave batches on the same remote scratch.
        if not is_cp_active(forward_batch) or is_tbo_enabled():
            return

        prefix_blocks = [
            ids[: (total_len - length) // ratio]
            for ids, total_len, length in zip(self.req_block_ids, seq_lens, lens)
            if ids is not None and total_len - length >= ratio
        ]
        forward_batch._csa_prefix_prefetch_pages = pool.compressed_prefetch_pages(
            prefix_blocks
        )

    def update_prefill_eager(
        self,
        forward_batch,
        positions: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
        ratio: int,
    ) -> None:
        """Reference op-by-op prefill refresh (the oracle for
        ``test/manual/test_glm_csa_prefill_meta.py``; selected with
        ``SGLANG_GLM_CSA_PREFILL_META_IMPL=eager``).

        Reuses every ``[B]`` buffer the graph path already has
        (``seq_lens`` / ``reqs`` / ``lens`` / ``cu_seqlens`` / ``start_pos`` /
        ``cycle_table`` / ``*_clean``) and the same compressor row->slot grid.
        The variable-length per-request gathers are stored as lists on this
        object so each CSA layer only touches its own cache.
        """
        self.bs = forward_batch.batch_size
        self.T = positions.shape[0]
        bs = self.bs
        device = self.seq_lens.device
        req_to_token = get_req_to_token_pool().req_to_token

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
        self.reqs = (torch.tensor(reqs, dtype=torch.int64, device=device))
        # The ring's slot ids, resolved the same way as the graph path.
        self.state_slots = _csa_state_slots(torch.tensor(reqs, dtype=torch.int64, device=device))
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        self.lens = torch.tensor(lens, dtype=torch.int32, device=device)

        self.cu_seqlens = torch.zeros(self.bs + 1, dtype=torch.int32, device=device)
        self.cu_seqlens[1:] = self.lens.cumsum(0)
        self.start_pos = self.seq_lens - self.lens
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
        real_rows = sum(lens)
        self.row_request[:real_rows] = torch.repeat_interleave(
            torch.tensor(dense, dtype=torch.int32, device=device),
            self.lens.to(torch.int64),
            output_size=real_rows,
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
        self.seqused_clean = torch.where(ghost, torch.zeros_like(self.lens), self.lens)
        self.start_pos_clean = torch.where(
            ghost, torch.zeros_like(self.start_pos), self.start_pos
        )
        # Same value the fused kernel writes; kept so both builders expose the
        # identical attribute set.
        self.clean_start_t = self.start_pos_clean
        # Prefill rebuilds ``cu_seqlens`` from the per-request ``lens``, so the
        # compressor's ``batchSize`` is the request count: one bank id per
        # request. The buffer is sized for the fixed-dn graph path, so only the
        # first ``bs`` entries are read here. The bank is the state slot, as on
        # the graph path.
        self.cycle_table = self.state_slots.to(torch.int32)
        self.kernel_slots = self.state_slots.masked_fill(ghost, -1)
        self.indexer_key_lens = ((positions + 1) // ratio).clamp(max=self.max_nblk).to(torch.int32)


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
        self.comp_b_start = self.start_pos_clean // ratio
        self.comp_nblk = (self.start_pos_clean + self.seqused_clean) // ratio - self.comp_b_start


        self.comp_offsets = torch.cumsum(self.comp_nblk, dim=0) - self.comp_nblk
        self.comp_row_idx = self.comp_offsets[:, None] + self.i_new[None, :]

        self.comp_valid_g = self.i_new[None, :] < self.comp_nblk[:, None]
        self.comp_block_end = (self.comp_b_start[:, None] + self.i_new[None, :] + 1) * ratio - 1

        self.comp_slots_new = req_to_token[
                self.reqs[:, None].expand(bs, self.max_new),
                self.comp_block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]

        # ``comp_nblk`` already counts the tail half-closed block (it is the
        # kernel's ``comp_offsets``).  That tail block has no committed token,
        # so its slot must read ``-1``: the kernel skips the store but keeps the
        # count.  ``comp_valid_g`` still marks it valid (the kernel reads
        # ``slot[b, :comp_offsets[b]]``), while the fused scatter keeps using
        # only fully closed blocks -- hence a separate closed mask.  Mask in
        # place into the pre-allocated ``comp_closed_g`` buffer (matched to the
        # graph path), so ``_ensure_comp_grid``'s reallocation contract holds.
        self.comp_closed_g = self.comp_block_end <= (self.start_pos_clean[:, None] + self.seqused_clean[:, None] - 1)

        self.comp_slots_new.masked_fill_(~self.comp_closed_g, -1)
        # Compressor launch constants, resolved once per forward (see
        # ``__init__``): the per-layer compressor call reuses them instead of
        # recomputing ``slot // ratio`` and ``valid.sum(1)`` for every CSA layer.
        self.comp_block_ids = (self.comp_slots_new // ratio).to(torch.int32)
        self.comp_offsets_i32 = self.comp_valid_g.to(torch.int32).sum(dim=1).to(torch.int32)

        self.compress_max_q = (
            max(int(v) for v in self.lens_list) if self.lens_list else 1
        )
        # ---- compressor geometry (host mirrors, resolved once) --------------
        # ``_Geometry`` reads these three tensors to the host on every layer;
        # they are layer independent, so build the plain lists here (host reads
        # are legal on the eager prefill path) and let the compressor reuse
        # them.  ``compress_starts`` zeroes ghosts exactly like ``_Geometry``.
        starts = self.start_pos.tolist()
        self.compress_starts = [0 if s < 0 else s for s in starts]
        bounds = self.cu_seqlens.tolist()
        self.compress_lengths = [b - a for a, b in zip(bounds, bounds[1:])]
        self.compress_start_pos_t = torch.where(
            self.start_pos < 0, torch.zeros_like(self.start_pos), self.start_pos
        ).to(torch.int32).contiguous()
        # DP/TP padding rows: ``x`` may hold more rows than the packed geometry.
        self.compress_real_tokens = (
            sum(int(v) for v in self.lens_list) if self.lens_list else -1
        )
        self.comp_row_flat = self.comp_row_idx.reshape(-1).to(torch.int64)
        self.comp_slot_flat = self.comp_slots_new.reshape(-1).to(torch.int64)
        # Scatter the [B, max_new] grid into [num_comp_rows]; invalid cells,
        # the tail half-block (slot ``-1``) and cells past the operator's row
        # count go to the spare lane.
        self.scatter_scratch.fill_(-1)
        flat_row = torch.where(
            self.comp_closed_g.reshape(-1) & (self.comp_row_flat < self.num_comp_rows),
            self.comp_row_flat,
            self.num_comp_rows,
        )
        self.scatter_scratch.scatter_(0, flat_row, self.comp_slot_flat)
        self.scatter_scratch = self.scatter_scratch.to(torch.int64)
        self.row_to_slot = self.scatter_scratch[: self.num_comp_rows].to(torch.int64)
        self.comp_valid = self.row_to_slot >= 0
        blk = self.row_to_slot // ratio
        dummy_kv, dummy_idx = _padding_blocks(pool)
        self.comp_block_kv = torch.where(self.comp_valid, blk, dummy_kv)
        self.comp_block_idx = torch.where(self.comp_valid, blk, dummy_idx)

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
        self._prepare_layer_split_prefill(forward_batch, pool, seq_lens, lens, ratio)
        self.req_pages = req_pages
        self.req_nblk = req_nblk

        # Prefill / chunked-prefill raw-window indices.
        #
        # The window a query at absolute position ``p`` reads is exactly the one
        # the delivered compressor emits for itself (README §8 / prefill kernel
        # L1183-1187): ``b_vis = (p + 1) // ratio``,
        # ``start = 0 if b_vis == 0 else ratio * (b_vis - 1)``, lanes
        # ``start .. start + raw_width - 1`` clipped at ``p``.  (At a cross-block
        # odd position this is 2 lanes, not 3 -- the block's first half is
        # covered by the compressed block, not repeated in the raw window.)
        #
        # Each request gets its own slab, built per layer by
        # ``_prefill_raw_slab``:
        #
        #   [ history: raw_kv_ring rows for a in [s-h, s), h = min(s, 2)
        #     ; this chunk's projection, token s+k at row h+k ]
        #
        # Row ``r`` therefore holds absolute ``base + r`` with ``base = s - h``,
        # i.e. the localisation ``raw_cache_start = max(0, past_seen - 2)`` of
        # COMPRESSOR_SPEC §8/§14.  The history rows come from **this request's**
        # batch-indexed ``raw_kv_ring`` slot (what the previous chunks'
        # compressors wrote), so a chunked, multi-request batch resolves each
        # query against its own history and never a shared slab.
        #
        # ``raw_idx`` is that slab row (``-1`` past the causal cut).  Decode
        # hands the SFA the ring alone and reuses ``pos % ring_size``
        # (``_decode_raw_idx``).
        width = self.raw_width
        j = torch.arange(width, device=device)
        raw_prefill = [None] * bs
        # Under prefill CP the per-query raw window must describe this rank's
        # local rows only: the slab is still indexed by absolute token row (the
        # gathered chunk sits in token order), but only the queries whose
        # concatenated index belongs to this rank contribute a row.  The
        # compressor buffers stay global; only ``raw_prefill`` is local.
        from sglang.srt.layers.cp.utils import is_cp_active

        cp_local = is_cp_active(forward_batch)
        cp_size = cp_rank = None
        if cp_local:
            from sglang.srt.layers.cp.base import (
                ContextParallelStrategyKind,
                get_cp_strategy,
            )
            from sglang.srt.runtime_context import get_parallel

            # The local row selection below (global index % cp_size) is the
            # interleave layout; another strategy would silently build the
            # wrong raw windows.
            assert (
                get_cp_strategy().kind
                == ContextParallelStrategyKind.INTERLEAVE
            ), "GLM-CSA prefill CP row layout assumes the interleave strategy"

            parallel = get_parallel()
            cp_size, cp_rank = parallel.attn_cp_size, parallel.attn_cp_rank
        req_start = 0
        for req_i, (total_len, length) in enumerate(zip(seq_lens, lens)):
            req_end = req_start + length
            if length == 0 or total_len == 0:
                req_start = req_end
                continue
            prefix_len = total_len - length
            h = min(prefix_len, 2)
            chunk_base = h - prefix_len
            # ``length`` (not the local count) spans every block a local query
            # can hit, so the lane table stays valid for the strided positions.
            lane_abs, b_min = _prefill_raw_lane_rows(prefix_len, length, j, ratio)
            if cp_local:
                first = req_start + (cp_rank - req_start) % cp_size
                pos_i = positions[first:req_end:cp_size]
                num_q = pos_i.numel()
            else:
                pos_i = positions[req_start:req_end]
                num_q = length
            if num_q == 0:
                raw_prefill[req_i] = _RawWindowIndex(
                    raw_idx=torch.empty(
                        (0, width), dtype=torch.int32, device=device
                    )
                )
                req_start = req_end
                continue
            # A query at ``p`` reads block ``(p + 1) // ratio`` (kernel key).
            blk_end = (pos_i + 1) // ratio
            raw_abs = lane_abs[blk_end - b_min]                   # [L, W]
            visible = raw_abs <= pos_i[:, None]
            # Slab row of each lane: row ``r`` holds absolute ``base + r``
            # (``base = s - h``), so ``r = a + chunk_base``.
            local = raw_abs + chunk_base
            raw_idx = torch.where(
                visible, local, torch.full_like(local, -1)
            ).to(torch.int32)
            raw_prefill[req_i] = _RawWindowIndex(raw_idx=raw_idx)
            req_start = req_end
        self.raw_prefill = raw_prefill

        # ---- SFA / batched-indexer per-forward inputs (layer independent) --
        # These depend only on the batch, so build them once here instead of
        # once per CSA layer (``run_sfa`` / ``forward_npu_batched``).
        if cp_local:
            from sglang.srt.layers.cp.interleave import interleave_rows_per_request

            sfa_lens_host = interleave_rows_per_request(lens, cp_rank, cp_size)
            # The eager layout runs once per CSA layer; keep this rank's local
            # lens (host list + device mirror) here instead of rebuilding them.
            self.cp_local_lens = sfa_lens_host
            self.cp_local_lens_t = torch.tensor(
                sfa_lens_host, dtype=torch.int32, device=device
            )
        else:
            sfa_lens_host = lens
            self.cp_local_lens = None
            self.cp_local_lens_t = None
        real_idx = [
            i
            for i, (total_len, length) in enumerate(zip(seq_lens, sfa_lens_host))
            if length != 0 and total_len != 0
        ]
        # The indexer and SFA must pack exactly the same requests. Under CP
        # a real request can contribute no queries to this rank.
        real_pages = [req_pages[i] for i in real_idx]
        self.real_pages = real_pages
        self.real_counts = [req_nblk[i] for i in real_idx]
        self.real_lens = [sfa_lens_host[i] for i in real_idx]
        self.total_real = self.sfa_total_real = sum(self.real_lens)
        # Keep the original request rows for the raw slab gather. The SFA
        # and indexer use compact IDs for requests with local queries.
        self.sfa_slab_request_rows = (
            torch.tensor(real_idx, dtype=torch.int64, device=device)
            if len(real_idx) != bs
            else None
        )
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

        nreal = len(real_idx)
        if nreal:
            if cp_local:
                self.sfa_lens_t = torch.tensor(
                    [sfa_lens_host[i] for i in real_idx],
                    dtype=torch.int32,
                    device=device,
                )
            else:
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
            total_real = self.sfa_total_real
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
        #
        # Every slab is ``[history(h) ; chunk view(num_q)]`` with
        # ``h = min(prefix_len, 2)``, so its width is ``h + num_q``; the flat
        # (packed-MX) shift of a request must clear the whole slab.
        raw_rows_max = max(
            (
                min(seq_lens[i] - lens[i], 2) + lens[i]
                for i in real_idx
            ),
            default=0,
        )
        self.sfa_slab_rows = raw_rows_max = max(raw_rows_max, 1)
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
            sfa_block_size = (
                pool.sfa_block_size()
                if hasattr(pool, "sfa_block_size")
                else 1
            )
            idx_block_size = (
                pool.indexer_block_size()
                if hasattr(pool, "indexer_block_size")
                else None
            )
            if sfa_block_size > 1 and idx_block_size == sfa_block_size:
                if self.block_table_real.shape[1] > 0:
                    self.sfa_block_table = self.block_table_real
                else:
                    self.sfa_block_table = torch.zeros(
                        (nreal, 1), dtype=torch.int32, device=device
                    )
            else:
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

        # ---- track-ring publish rows (layer independent) -------------------
        # ``track_csa_ring_for_layer_id`` used to run the slot select / mask
        # gather / index arithmetic for every CSA layer, and the boolean masks
        # made ``torch`` read their dynamic shape back to the host (one sync
        # per layer, the bulk of the gap between ``sfa_h128`` and
        # ``wv_fused_kernel``).  Request rows and checkpoint slots are batch
        # geometry, so resolve the flat source/destination rows once here.
        # An untracked request maps to its own slot, which turns its copy into
        # a no-op without needing a mask-shaped gather.
        self.track_forward_batch = forward_batch
        self.track_src_rows = None
        self.track_dst_rows = None
        track = getattr(forward_batch, "mamba_track_indices", None)
        mask = getattr(forward_batch, "mamba_track_mask", None)
        if (
            track is not None
            and mask is not None
            and track.numel() > 0
            and mask.numel() > 0
        ):
            rows = forward_batch.req_pool_indices
            n = min(
                int(rows.shape[0]), int(track.shape[0]), int(mask.shape[0])
            )
            if n:
                m = mask[:n].to(torch.bool)
                dst_raw = track[:n].to(torch.int64)
                valid = m & (dst_raw > 0)
                # No ``any()`` guard and no ``item()``: an untracked request
                # maps to its own slot, so the publish is a no-op copy for it.
                # This keeps the whole resolution free of D2H (and therefore
                # free of a stream sync inside ``init_forward_metadata``).
                src = _csa_state_slots(rows[:n]).to(torch.int64)
                dst = torch.where(valid, dst_raw, src)
                ring = pool.csa_ring_size
                off = torch.arange(ring, device=device)
                self.track_src_rows = (
                    src.reshape(-1, 1) * ring + off[None, :]
                ).reshape(-1)
                self.track_dst_rows = (
                    dst.reshape(-1, 1) * ring + off[None, :]
                ).reshape(-1)
        # Keep the resolved rows on the batch, not only on the metadata
        # singleton: a later forward can refresh the singleton while this
        # batch is still walking its layers.
        forward_batch._csa_track_rows = (
            pool, self.track_src_rows, self.track_dst_rows
        )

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
    """Layer-independent index tensor for one request's prefill raw window.

    ``raw_idx`` is ``[L, W]`` of slab rows (``-1`` past the causal cut).  Row
    ``r`` of the slab holds absolute position ``base + r`` with
    ``base = s - min(s, 2)``; :func:`_prefill_raw_slab` builds that per-layer
    slab ``[history(ring) ; this chunk]``.
    """

    __slots__ = ("raw_idx",)

    def __init__(self, raw_idx):
        self.raw_idx = raw_idx


def _prefill_raw_lane_rows(
    prefix_len: int,
    num_q: int,
    j: torch.Tensor,
    ratio: int,
):
    """Absolute positions of every raw-window lane of one request's chunk.

    Returns ``(lane_rows, b_min)``: ``lane_rows`` is ``[num_b, raw_width]`` int64
    of absolute positions and ``b_min`` is the block id of the first enumerated
    block.  A query at position ``p`` reads row ``b = (p + 1) // ratio`` (block 0
    is ``[0, 1]``), so the enumeration covers every ``b`` such a query can hit:
    ``floor(s / ratio) .. (s + num_q - 1 + 1) // ratio``.  Layer independent and
    host-cheap (the batch geometry only).
    """
    b_min = prefix_len // ratio
    b_max = (prefix_len + num_q - 1 + 1) // ratio
    b_vals = b_min + torch.arange(b_max - b_min + 1, device=j.device)
    raw_start_b = torch.where(
        b_vals <= 0,
        torch.zeros_like(b_vals),
        ratio * (b_vals - 1),
    )
    # First-block clamp: a lane cannot reach before position 0.
    return (raw_start_b[:, None] + j[None, :]).clamp(min=0), b_min


@triton.jit
def _prefill_build_raw_slab_kernel(
    ring_ptr,           # [B, R, D] bf16 — one ring per request
    chunk_ptr,          # [T, D]    bf16 — concatenated chunk projections
    out_ptr,            # [B, M, D] bf16 — padded output slabs
    prefix_len_ptr,     # [B]       int32
    cu_ptr,             # [B + 1] cumulative row offsets into the global chunk
    req_rows_ptr,       # compact slab row -> original request row
    ring_stride_b,      # R * D
    out_stride_b,       # M * D
    R,                  # ring_size (runtime)
    M,                  # max_slab  (runtime)
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    COMPACT_REQUESTS: tl.constexpr,
):
    """Build one ``[history ; chunk]`` slab row per (request, slab_row).

    For request ``req_i`` with prefix length ``s``:
      * ``h = clamp(s, 0, 2)`` history rows come from ``ring[req_i, (s-h+r) % R]``
      * ``num_q`` chunk rows come from ``chunk[cu[req_i] + (r - h)]``
    Rows beyond ``h + num_q`` are skipped (padding stays zero).
    """
    slab_i = tl.program_id(0).to(tl.int64)
    row_i = tl.program_id(1).to(tl.int64)
    if COMPACT_REQUESTS:
        req_i = tl.load(req_rows_ptr + slab_i)
    else:
        req_i = slab_i

    s = tl.load(prefix_len_ptr + req_i).to(tl.int64)
    h = tl.maximum(tl.minimum(s, 2), 0)
    cu_start = tl.load(cu_ptr + req_i)
    nq = tl.load(cu_ptr + req_i + 1) - cu_start
    slab_h = h + nq

    if row_i < slab_h:
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        if row_i < h:
            # History row: ring[req_i, (s - h + row_i) % R, :]
            hist_abs = s - h + row_i
            ring_row = hist_abs % R
            src = ring_ptr + req_i * ring_stride_b + ring_row * D
        else:
            # Chunk row: chunk[cu_start + (row_i - h), :]
            chunk_row = cu_start + (row_i - h)
            src = chunk_ptr + chunk_row * D

        dst = out_ptr + slab_i * out_stride_b + row_i * D
        data = tl.load(src + offs_d, mask=mask_d, other=0.0)
        tl.store(dst + offs_d, data, mask=mask_d)

def _prefill_build_raw_slab(
    ring: torch.Tensor,
    raw_chunk: torch.Tensor,
    prefix_len: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_slab: int,
    request_rows: Optional[torch.Tensor],
) -> torch.Tensor:
    # The snapshot stays in global request order. The output contains one
    # slab per request with queries on this rank, in SFA's compact order.
    batch = ring.shape[0] if request_rows is None else request_rows.numel()
    ring_size = ring.shape[1]
    D = ring.shape[2]

    # Both the ring and the raw window are bf16; the raw projection is never
    # MXFP8-packed (only the compressed *cache* is).
    chunk2d = (
        raw_chunk if raw_chunk.dim() == 2
        else raw_chunk.reshape(-1, raw_chunk.shape[-1])
    ).to(ring.dtype).contiguous()

    out = torch.zeros(
        batch, max_slab, D, dtype=ring.dtype, device=ring.device
    )

    _prefill_build_raw_slab_kernel[(batch, max_slab)](
        ring,
        chunk2d,
        out,
        prefix_len,
        cu_seqlens,
        request_rows if request_rows is not None else cu_seqlens,
        ring.stride(0),
        out.stride(0),
        ring_size,
        max_slab,
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        COMPACT_REQUESTS=request_rows is not None,
    )

    return out

def _prefill_raw_slab(
    ring: torch.Tensor,
    raw_chunk: torch.Tensor,
    prefix_len: int,
) -> torch.Tensor:
    """One request's raw slab for the SFA: ``[history ; chunk view]``.

    Row ``r`` of the slab always holds absolute position ``base + r`` with
    ``base = max(0, s - h)`` and ``h = min(s, 2)`` -- exactly the delivered
    compressor's chunkprefill localisation (``raw_cache_start =
    max(0, past_seen - 2)``, COMPRESSOR_SPEC §8/§14):

      * rows ``[0, h)``      : the request's newest ``h`` pre-chunk positions,
                               read from **its own** ``raw_kv_ring`` batch row at
                               ``a % ring_size`` (what the previous chunks'
                               compressors stored);
      * rows ``[h, h + num_q)``: this chunk's raw projection, token ``s + k``
                               at row ``h + k``.

    Building it per request is what makes a chunked, multi-request batch
    correct: each request reads its own ring history and its own chunk rows,
    and no row is shared across requests.
    """
    h = min(prefix_len, 2)
    chunk2d = (
        raw_chunk if raw_chunk.dim() == 2
        else raw_chunk.reshape(-1, raw_chunk.shape[-1])
    )
    # Both the ring and the raw window are bf16; the raw projection is never
    # MXFP8-packed (only the compressed *cache* is).
    chunk2d = chunk2d.to(ring.dtype)
    if h <= 0:
        return chunk2d
    # History rows in time order (oldest first); the ring stores them at
    # ``a % ring_size``.
    hist_abs = torch.arange(
        prefix_len - h, prefix_len, device=ring.device, dtype=torch.long
    )
    hist = ring[hist_abs % ring.shape[0]]
    return torch.cat([hist, chunk2d], dim=0)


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
    # Every row's *raw* (pre-draft-window) ``seq_lens`` is 0: the pre-capture
    # warmup batch.  Captured before the verify path adds ``draft_token_num``,
    # otherwise a dummy verify batch looks like four live requests.
    raw_empty: bool = False
    # Prefill CP: ``lens`` / ``lens_t`` are this rank's interleaved rows (for
    # the indexer and attention), while ``full_lens`` / ``full_lens_t`` are the
    # full extend lengths (for the compressor, which runs on the gather).
    is_cp: bool = False
    full_lens: Optional[list] = None
    full_lens_t: Optional[torch.Tensor] = None

    @property
    def is_target_verify(self) -> bool:
        """TARGET_VERIFY: an extend-shaped batch of draft tokens.

        It is neither plain prefill nor 1-token decode, but it walks the same
        per-query raw window the prefill slab provides (one ring history row per
        draft token), so the attention loop must not fall through to the
        single-row decode ring.
        """
        return not self.is_prefill and not self.is_decode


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
    csa_broadcast_rows: Optional[int] = None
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

    * **CSA compute library** — the static/class methods (``forward``,
      ``forward_graph``, ``forward_eager``, ``compress_and_scatter`` …) are
      called directly by :class:`GlmCsaAttention` layers.  They take the owning
      layer as their first argument and read its projections, so they need no
      instance state.

    The graph-metadata cache and the config constants are class-level so the
    static compute methods and the framework lifecycle methods share them
    without an instance.
    """
    _prefill_metadata = None

    # Optional side-stream staging refreshes graph-owned buffers in place.
    # With sharded KDA only page tables can be staged before window validation.
    builds_verify_metadata_out_graph = False
    can_stage_verify_metadata_early = False
    _stage_pages_only = False

    # ---- graph-metadata cache (shared by all CSA layers in this process) ----
    _graph_metadata_cache: Dict[Tuple[int, bool, int, int, bool], GlmCsaMetadata] = {}
    _csa_ratio: int = 2
    _csa_raw_width: int = 3
    _csa_max_nblk_cap: int = 4096

    # ------------------------------------------------------------------
    # framework backend wrapper
    # ------------------------------------------------------------------
    def __init__(self, runner=None, inner_backend=None):
        """Create a framework attention backend wrapping ``inner_backend``.

        ``runner`` reads the CSA config constants (compress_ratio, raw_width,
        max_nblk_cap) and publishes them to the class so the static compute
        methods and ``prepare_graph_metadata`` share them.  ``inner_backend``
        is the resolved full-attention backend (e.g. ``AscendAttnBackend``);
        every non-CSA attribute is delegated to it via ``__getattr__``.
        """
        # Use object.__setattr__ to avoid triggering __getattr__ during init.
        object.__setattr__(self, "_runner", runner)
        object.__setattr__(self, "_inner", inner_backend)
        if runner is not None:
            table = getattr(runner, "req_to_token_pool", None)
            if (
                getattr(getattr(table, "mamba_pool", None), "kda_tp_size", 1) > 1
                and not runner.is_draft_worker
            ):
                from sglang.srt.layers.attention.verify_mask import (
                    maybe_create_verify_mask,
                )
                from sglang.srt.runtime_context import get_spec

                # CSA derives causality from positions. The TP8 target only
                # verifies chains, so tree construction needs no prefix cells.
                self.verify_mask = maybe_create_verify_mask(
                    is_draft_runner=False,
                    skip_prefill=False,
                    max_bs=table.size,
                    max_kv_len=table.row_width,
                    num_draft_tokens=get_spec().speculative_num_draft_tokens,
                    device=runner.device,
                    is_read=False,
                )
            config = getattr(runner.model_config, "hf_text_config", None)
            if config is not None:
                ratio = int(getattr(config, "compress_ratio", 2))
                raw_width = 2 * ratio - 1
                max_nblk_cap = int(
                    os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
                )
                type(self).configure(ratio, raw_width, max_nblk_cap)

    def __getattr__(self, name):
        """Delegate unknown attributes to the inner full-attention backend.

        Called only when normal attribute lookup fails (i.e. the attribute is
        not defined on this class).  This lets the framework's generic backend
        queries (``forward_decode``, ``init_cuda_graph_state``, flag
        properties, …) pass through to the wrapped backend unchanged.
        """
        inner = object.__getattribute__(self, "_inner")
        if inner is not None:
            return getattr(inner, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def get_decode_graph_variants(self, capture_forward_mode, captured_req_width):
        inner = getattr(self._inner, "get_decode_graph_variants", None)
        variants = inner(capture_forward_mode, captured_req_width) if inner else None
        if (
            variants is not None
            or not _graph_ops.enabled("SHORT_VERIFY")
            or not capture_forward_mode.is_target_verify()
            or self._runner is None
            or self._runner.is_draft_worker
            or not getattr(self._runner.token_to_kv_pool, "csa_indexer_p128", False)
            or get_parallel().dcp_size != 1
        ):
            return variants
        cfg = self._runner.model_config.hf_text_config
        k = int(getattr(cfg, "index_topk", 0))
        if k <= 0:
            return None
        logger.info("CSA short verify graph enabled (ratio=%d K=%d)", self._csa_ratio, k)
        return _graph_ops.CsaVerifyVariants(self._csa_ratio, k, captured_req_width)

    def get_cuda_graph_seq_len_fill_value(self):
        """Use zero padding. Validity comes from req_pool_indices, so a
        request with a real slot and an empty prefix still produces output.
        """
        return 0

    def init_forward_metadata(self, forward_batch) -> None:
        """Eager entry point — delegate to inner, then CSA prep (graph-gated)."""
        inner = self._inner
        # DP attention pads every rank to the same batch shape; a rank with no
        # real work arrives as an empty (numel == 0) ``seq_lens`` ghost batch.
        # Inner backends reduce ``seq_lens`` (``.max()`` / sum), which raises on
        # an empty tensor, so skip the inner plan for such a batch -- there is
        # nothing to plan.
        if inner is not None and _has_real_tokens(forward_batch):
            inner.init_forward_metadata(forward_batch)
        if forward_batch.forward_mode.is_target_verify() and not get_is_capture_mode():
            pool = self._runner.token_to_kv_pool
            # An eager miss bypasses load_batch. Never reuse its staged
            # graph inputs for a later verify with the same shape.
            self._discard_staged_verify_metadata()
            # The eager runner can plan twice (before and after DP padding).
            # Only the first plan takes the snapshot, before any layer runs.
            active = pool._verify_snapshot
            if active is None:
                self._snapshot_rings_for_verify_fb(
                    forward_batch, pool, self._runner.req_to_token_pool
                )
            elif active.epoch != getattr(forward_batch.spec_info, "csa_epoch", None):
                raise RuntimeError("CSA target snapshot belongs to a different round")
        self._prepare_csa_metadata(forward_batch)

    @property
    def requires_prefill_metadata_replan(self) -> bool:
        """Whether the eager runner must always call ``init_forward_metadata``.

        CSA's eager prefill path reads per-forward metadata
        (``_prefill_metadata``: raw-window indices, SFA ``cu_seqlens`` /
        ``req_indices`` / block tables) that is only built here, in
        ``init_forward_metadata``.  The generic eager runner skips that call for
        a batch already marked ``forward_metadata_ready`` (e.g. the DP-attn
        pre-plan) — fine for plain backends whose metadata is carried on the
        batch, but fatal for CSA (the SFA prefill then has no raw indices).
        Signal the runner to re-plan every extend.
        """
        return True

    def init_forward_metadata_out_graph(
        self, forward_batch, in_capture: bool = False
    ) -> None:
        """Stage inner metadata and snapshot the live window before replay.

        Verify metadata may also be prepared here, in the same buffers that
        the captured model graph reads.
        """
        inner = self._inner
        if inner is not None:
            inner.init_forward_metadata_out_graph(
                forward_batch, in_capture=in_capture
            )
        if (
            not in_capture
            and forward_batch.forward_mode.is_decode()
            and not getattr(self._runner, "is_draft_worker", False)
        ):
            # Plain decode writes only the current raw lane. Restore the
            # slot's history even at TP1, where requests can also change rows.
            pool = getattr(self._runner, "token_to_kv_pool", None)
            table = getattr(self._runner, "req_to_token_pool", None)
            ring = getattr(pool, "csa_ring_pool", None)
            if (
                not getattr(table, "holds_state_slots", False)
                or getattr(ring, "raw_state", None) is None
                or getattr(pool, "_verify_snapshot", None) is not None
            ):
                return
            n = forward_batch.batch_size - forward_batch.num_padding
            rows = forward_batch.req_pool_indices[:n]
            prefix = forward_batch.seq_lens[:n].long() - 1
            self._check_window(
                pool, table, rows, prefix, 1, forward_batch.positions[:n]
            )
            slots = _csa_state_slots(rows, table)
            valid = (slots > 0) & (slots < pool.csa_num_request_slots)
            KdaCheck.DECODE.require(pool, valid.all())
            slots = slots.masked_fill(~valid, 0)
            pool._decode_raw_slots = slots
            if n:
                pool.csa_raw_batch[:, :n].copy_(ring.raw_state.index_select(1, slots))
        if not in_capture and forward_batch.forward_mode.is_target_verify():
            # The pool comes from the runner, not from the global forward
            # context: this runs while a replay's metadata is prepared, before
            # any forward context exists.
            pool = getattr(self._runner, "token_to_kv_pool", None)
            if pool is not None:
                type(self)._snapshot_rings_for_verify_fb(
                    forward_batch,
                    pool,
                    getattr(self._runner, "req_to_token_pool", None),
                )

        if (
            self.builds_verify_metadata_out_graph
            and forward_batch.forward_mode.is_target_verify()
        ):
            key = (forward_batch.batch_size, int(forward_batch.spec_info.draft_token_num))
            if in_capture:
                self._prepare_csa_metadata(forward_batch, graph_buffers=True)
                self._prepare_stage_graph(forward_batch, key)
            elif not self._take_staged_verify_metadata(forward_batch):
                if self._stage_pages_only:
                    # Skipped draft or stale stage. Refresh the same
                    # graph-owned tables before launch, including padded rows.
                    self._verify_meta_glue[key]["meta"].update_page_tables(
                        forward_batch.req_pool_indices,
                        self._runner.req_to_token_pool.req_to_token,
                        self._runner.token_to_kv_pool,
                    )
                else:
                    self._prepare_csa_metadata(forward_batch, graph_buffers=True)

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        """Graph-recordable metadata prep (inside graph, before model forward).

        This is where CSA's per-forward graph metadata is built: it runs inside
        ``with graph.capture()`` before the model's layer loop, so the
        layer-independent buffers (paged-slot gathers, block tables, raw-window
        indices, SFA cu_seqlens/req_indices, ghost mask) are ready when the
        first CSA layer reads them.  All device ops, no host sync — safe inside
        graph capture.
        """
        inner = self._inner
        if inner is not None:
            inner.init_forward_metadata_in_graph(forward_batch)
        if (
            self.builds_verify_metadata_out_graph
            and forward_batch.forward_mode.is_target_verify()
        ):
            if self._stage_pages_only:
                # The side stream builds only the large page tables. Read the
                # validated slots, positions and failure mask in the target
                # graph, after the snapshot, on every replay.
                req_pool = self._runner.req_to_token_pool
                forward_batch.glm_csa_metadata.update(
                    forward_batch,
                    req_pool.req_to_token,
                    forward_batch.positions,
                    self._runner.token_to_kv_pool,
                    self._csa_ratio,
                    is_verify=True,
                    req_pool=req_pool,
                    page_tables_ready=True,
                )
        else:
            self._prepare_csa_metadata(forward_batch)

        # Record this in the model graph even when the page tables are built
        # on the side stream. Every replay must read this round's key lengths.
        forward_batch.glm_csa_all_ids = None
        if (
            get_capture_attention_variant() == "csa_all"
            and forward_batch.glm_csa_metadata is not None
        ):
            meta = forward_batch.glm_csa_metadata
            k = int(self._runner.model_config.hf_text_config.index_topk)
            forward_batch.glm_csa_all_ids = (
                meta, _graph_ops.all_visible(meta.indexer_key_lens, k)
            )

    def _prepare_csa_metadata(self, forward_batch, *, graph_buffers=False) -> None:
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
        # Empty (DP-padded) batch: nothing to plan, and the per-request
        # builders would choke on an empty ``seq_lens`` / zero-length batch.
        if not _has_real_tokens(forward_batch) or positions.numel() == 0:
            return
        mode = forward_batch.forward_mode
        if mode.is_extend_without_speculative():
            self._prepare_prefill_metadata(forward_batch, positions)
            return
        # Pass the runner's pools explicitly: the out-of-graph replay prep runs
        # without a forward context, where the context getters assert.
        type(self).prepare_graph_metadata(
            forward_batch,
            positions,
            req_pool=getattr(self._runner, "req_to_token_pool", None),
            pool=getattr(self._runner, "token_to_kv_pool", None),
            graph_buffers=graph_buffers,
        )

    @classmethod
    def configure(
        cls,
        ratio: int,
        raw_width: int,
        max_nblk_cap: Optional[int] = None,
    ) -> None:
        """Publish the config-wide CSA constants. Called from
        :meth:`GlmCsaAttention.__init__` (every CSA layer shares the same
        ratio / raw_width, so the last call wins and they all agree)."""
        cls._csa_ratio = ratio
        cls._csa_raw_width = raw_width
        if max_nblk_cap is not None:
            cls._csa_max_nblk_cap = max_nblk_cap

    @classmethod
    def prepare_graph_metadata(
        cls, forward_batch, positions, *, req_pool=None, pool=None, graph_buffers=False
    ) -> None:
        """Build/refresh the per-forward CSA metadata shared by all CSA layers.

        Capture and eager use the same positions for decode, proposal,
        target verify and teacher extension. The prefill entry point uses
        separate variable-length metadata.
        """
        mode = forward_batch.forward_mode
        # A graph miss still runs the same fixed-width tensor kernels. The
        # scheduler's replay decision only controls how they are launched.
        is_extend = mode.is_draft_extend_v2()
        if not (mode.is_decode() or mode.is_target_verify() or is_extend):
            return
        device = forward_batch.seq_lens.device
        ratio = cls._csa_ratio
        raw_width = cls._csa_raw_width
        # The replay-side out-of-graph prep runs before any forward context
        # exists, so the caller passes the runner's pools; the in-graph / eager
        # paths fall back to the context globals.
        if req_pool is None:
            req_pool = get_req_to_token_pool()
        req_to_token = req_pool.req_to_token
        max_nblk = min(
            req_to_token.shape[1] // ratio, cls._csa_max_nblk_cap
        )
        if pool is None:
            pool = get_token_to_kv_pool()

        bs = forward_batch.batch_size
        if mode.is_target_verify():
            spec_info = forward_batch.spec_info
            if spec_info is None:
                return
            dn = int(spec_info.draft_token_num)
            if dn <= 0:
                return
            is_verify = True
        elif is_extend:
            # The draft extend graph processes ``captured_req_width`` rows per
            # request (uniform ``extend_seq_lens``); derive it from the fixed
            # token count.
            dn = positions.numel() // max(bs, 1)
            if dn <= 0:
                return
            is_verify = False
        else:
            dn = 1
            is_verify = False

        # Out-of-graph replay refreshes the captured addresses. An eager
        # miss of the same shape must keep its own scratch buffers.
        key = (id(pool), graph_buffers or get_is_capture_mode(), bs, dn, is_extend)
        meta = cls._graph_metadata_cache.get(key)
        if (
            meta is None
            or meta.max_nblk != max_nblk
            or meta.raw_width != raw_width
        ):
            meta = GlmCsaMetadata(
                bs, dn, max_nblk, raw_width, ratio, device
            )
            cls._graph_metadata_cache[key] = meta
        meta.update(
            forward_batch,
            req_to_token,
            positions,
            pool,
            ratio,
            is_verify,
            is_extend=is_extend,
            req_pool=req_pool,
        )
        forward_batch.glm_csa_metadata = meta

    def enable_verify_metadata_out_graph(self) -> None:
        """Build target-verify metadata outside the captured verify graph.

        Called by the target verify runner; the capture pass allocates the
        buffers and each replay refreshes them in place.
        """
        self.builds_verify_metadata_out_graph = True
        # TP8 cannot resolve write destinations before the window checks.
        state = getattr(self._runner.token_to_kv_pool, "mamba_pool", None)
        self._stage_pages_only = getattr(state, "kda_failures", None) is not None
        device = torch.device(getattr(self._runner, "device", "npu"))
        self._verify_meta_stream = create_device_stream(device)
        self._verify_meta_done = create_device_event(device)
        self._staged_verify_meta = None
        self._staged_verify_temps = None
        # Each captured verify bucket owns a separate set of stable inputs.
        self._verify_meta_glue = {}
        self._verify_meta_glue_disabled = False
        self.can_stage_verify_metadata_early = True
        logger.info("Target verify metadata built outside the verify graph.")

    def stage_verify_metadata_early(
        self, *, seq_lens, req_pool_indices, num_padding, dn, after
    ) -> bool:
        """Prepare this step's verify metadata on a side stream beside the draft.

        Runs after the worker's head event (the last main-stream work before the
        draft launch), so it only depends on the draft-independent scheduler
        outputs. The verify positions are ``seq_lens + column``, exactly what
        ``build_chain_tree`` produces later, so this does not read draft output.

        Reuse the graph prepared at startup. TP8 stages only request page
        tables. The target graph resolves write destinations after validation.
        """
        self._discard_staged_verify_metadata()
        stream = getattr(self, "_verify_meta_stream", None)
        if stream is None or dn <= 0:
            return False
        raw_bs = int(seq_lens.shape[0]) - num_padding
        if raw_bs < 0 or (not raw_bs and not self._stage_pages_only):
            return False
        bs = raw_bs
        if self._stage_pages_only:
            from sglang.srt.distributed.kda_parallel import get_kda_batch_size

            # Idle owners participate in the same graph and collectives.
            bs = get_kda_batch_size() or raw_bs
        st = self._verify_meta_glue.get((bs, int(dn)))
        if st is None or bs < raw_bs:
            return False
        stream.wait_event(after)
        with device_stream_context(stream):
            if raw_bs:
                st["src_req"][:raw_bs].copy_(req_pool_indices[:raw_bs])
            if raw_bs < bs:
                st["src_req"][raw_bs:].zero_()
            if not self._stage_pages_only:
                st["src_seq_lens"].copy_(seq_lens[:raw_bs])
            if st["graph"] is None:
                self._prepare_staged_verify(st)
            else:
                st["graph"].replay()
            self._verify_meta_done.record()
        # The staging copies are async: keep the source tensors alive until the
        # side stream is done, otherwise the caching allocator may hand their
        # memory to the main stream's draft/verify allocations.
        self._staged_verify_temps = (seq_lens, req_pool_indices)
        epoch = self._runner.token_to_kv_pool.next_csa_epoch()
        self._staged_verify_meta = (bs, dn, raw_bs, epoch)
        return True

    def _prepare_stage_graph(self, forward_batch, key):
        """Prepare the side graph before model capture, never during serving."""
        if key in self._verify_meta_glue:
            return
        bs, dn = key
        meta = forward_batch.glm_csa_metadata
        st = {
            "graph": None,
            "meta": meta,
            "src_req": forward_batch.req_pool_indices[:bs].clone(),
        }
        if not self._stage_pages_only:
            dev = forward_batch.seq_lens.device
            st["src_seq_lens"] = forward_batch.seq_lens[:bs].clone()
            st["cols"] = torch.arange(dn, dtype=torch.int64, device=dev)[None, :]
            st["fb"] = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                batch_size=bs,
                seq_lens=st["src_seq_lens"],
                req_pool_indices=st["src_req"],
                num_padding=0,
                positions=torch.empty(bs * dn, dtype=torch.int64, device=dev),
                can_run_decode_cuda_graph=True,
                spec_info=SimpleNamespace(draft_token_num=dn),
            )
        self._verify_meta_glue[key] = st
        if not self._verify_meta_glue_disabled:
            # Initialize lazy device kernels before recording. The capture
            # barrier also orders these constants before the side stream.
            self._prepare_staged_verify(st)
            st["graph"] = self._capture_stage_graph(st, self._verify_meta_stream, bs, dn)

    def _prepare_staged_verify(self, st):
        if self._stage_pages_only:
            st["meta"].update_page_tables(
                st["src_req"],
                self._runner.req_to_token_pool.req_to_token,
                self._runner.token_to_kv_pool,
            )
            return
        # Verify keeps the old prefix P. Both warmup and captured replay
        # derive the write positions P + column from the same input buffer.
        fb = st["fb"]
        torch.add(
            fb.seq_lens.reshape(-1, 1),
            st["cols"],
            out=fb.positions.view(fb.batch_size, -1),
        )
        self._prepare_csa_metadata(fb, graph_buffers=True)

    def _capture_stage_graph(self, st, stream, bs, dn):
        """Capture the verify-metadata device prep into an NPU graph.

        On failure, use eager staging for this bucket and skip further captures.
        """
        dev = st["src_req"].device
        dev_mod = torch.get_device_module(dev)
        graph_cls = getattr(dev_mod, "NPUGraph", None) or getattr(
            dev_mod, "CUDAGraph", None
        )
        if graph_cls is None:
            self._verify_meta_glue_disabled = True
            return None
        dev_mod.synchronize()
        try:
            graph = graph_cls()
            with dev_mod.graph(graph, stream=stream):
                self._prepare_staged_verify(st)
        except Exception:
            logger.warning(
                "GLM-CSA verify metadata glue-graph capture failed for "
                "(bs=%s, dn=%s); falling back to eager metadata prep.",
                bs,
                dn,
                exc_info=True,
            )
            self._verify_meta_glue_disabled = True
            return None
        logger.info(
            "GLM-CSA verify metadata glue graph captured for (bs=%s, dn=%s).",
            bs,
            dn,
        )
        return graph

    def _take_staged_verify_metadata(self, forward_batch) -> bool:
        """True when this replay's batch matches the staged one; the main stream
        always waits on the side stream's done event first."""
        staged = getattr(self, "_staged_verify_meta", None)
        if staged is None:
            return False
        self._staged_verify_meta = None
        current_device_stream(
            torch.device(getattr(self._runner, "device", "npu"))
        ).wait_event(self._verify_meta_done)
        bs, dn, raw_bs, epoch = staged
        spec_info = getattr(forward_batch, "spec_info", None)
        return (
            forward_batch.batch_size == bs
            and bs - getattr(forward_batch, "num_padding", 0) == raw_bs
            and getattr(spec_info, "draft_token_num", None) == dn
            and getattr(spec_info, "csa_epoch", None) == epoch
        )

    def _discard_staged_verify_metadata(self) -> None:
        if getattr(self, "_staged_verify_meta", None) is not None:
            current_device_stream(
                torch.device(getattr(self._runner, "device", "npu"))
            ).wait_event(self._verify_meta_done)
            self._staged_verify_meta = None
            self._staged_verify_temps = None

    @classmethod
    def _snapshot_rings_for_verify_fb(cls, forward_batch, pool, table=None) -> None:
        """Save the ring rows a target-verify forward is about to overwrite.

        A verify batch writes ``dn`` positions per request into the per-request
        state ring and the batch-indexed raw ring, but only ``accept_len`` of
        them go on to exist.  The pre-verify contents are copied here so the
        commit can put back exactly the rejected ones.

        Runs outside the graph (see ``init_forward_metadata_out_graph``): the
        copy must execute once per verify, not be baked into the capture.  That
        is also why the pool is passed in: no forward context is active while a
        replay's metadata is prepared, so a global pool lookup would fail.

        A verify batch's ``seq_lens`` excludes the draft tokens, so it is the
        first draft position -- the same origin the compressor writes from.
        """
        bs = forward_batch.batch_size
        if bs == 0:
            pool.clear_verify_snapshot()
            return
        cls._open_ring_window(
            pool,
            table,
            forward_batch.req_pool_indices[:bs],
            forward_batch.seq_lens[:bs],
            int(forward_batch.spec_info.draft_token_num),
            "target",
            forward_batch.positions,
            num_padding=getattr(forward_batch, "num_padding", None),
            expected_epoch=getattr(forward_batch.spec_info, "csa_epoch", None),
        )

    @classmethod
    def _open_ring_window(
        cls, pool, table, rows, prefix, width, role, positions, **kwargs
    ):
        # Keep the same old P for the scheduler, KDA and CSA. These guards
        # run outside capture, including when graph replay is unavailable.
        if rows.device.type == "npu" and get_parallel().kda_tp_size > 1:
            from sglang.srt.hardware_backend.npu.attention.glm_csa_window_start import (
                snapshot_plan,
            )

            plan = snapshot_plan(
                pool,
                table,
                rows,
                prefix,
                width,
                role,
                positions,
                cls._csa_ratio,
                cls._csa_max_nblk_cap,
            )
            if plan is not None:
                return pool.snapshot_verify_rings(
                    rows=rows,
                    slots=None,
                    prefix=prefix,
                    width=width,
                    role=role,
                    fused_snapshot=plan,
                    **kwargs,
                )

        if role == "target":
            rows, prefix = rows.long(), prefix.long()
        if role == "proposal" and positions is not None:
            KdaCheck.PROPOSAL.require(pool, (positions == prefix).all())
            positions = None
        cls._check_window(pool, table, rows, prefix, width, positions)
        return pool.snapshot_verify_rings(
            rows=rows,
            slots=_csa_state_slots(rows, table),
            prefix=prefix,
            width=width,
            role=role,
            **kwargs,
        )

    @classmethod
    def _check_window(cls, pool, table, rows, prefix, width, positions=None):
        """Check owner addresses outside capture, before touching any ring."""
        bs = prefix.numel()
        if not bs:
            return
        token_cap = table.req_to_token.shape[1]
        block_cap = min(token_cap // cls._csa_ratio, cls._csa_max_nblk_cap)
        end = prefix + width
        ok = (prefix >= 0) & (end <= token_cap) & (end // cls._csa_ratio <= block_cap)
        expected = prefix[:, None] + torch.arange(width, device=prefix.device)
        if positions is not None:
            actual = positions[: bs * width].reshape(bs, width)
            ok = ok & (actual == expected).all(dim=1)
        if get_parallel().kda_tp_size > 1:
            # D uses page-aligned, unsharded physical owner pages. Check
            # their full range, including the first cell on a new page.
            locations = table.req_to_token[
                rows.long()[:, None], expected.clamp(0, token_cap - 1).long()
            ]
            blocks = min(pool.csa_comp_kv[0].shape[0], pool.csa_idx_comp_kv[0].shape[0])
            page_size = pool.csa_page_size
            ok = ok & (
                (locations >= page_size)
                & (locations < blocks * cls._csa_ratio)
                & (locations % page_size == expected % page_size)
            ).all(dim=1)
        KdaCheck.WINDOW.require(pool, ((rows == 0) | ok).all())

    @classmethod
    @contextlib.contextmanager
    def draft_ring_window(
        cls, *, pool, table, rows, prefix, width, accept_lens=None, positions=None
    ):
        """Speculate in one owner-local window, then rewind or commit once.

        Proposal steps share the batch raw view and the updated compressor
        history. The teacher starts again at old P, with the target hidden
        states. A failed forward discards all writes in either phase.
        """
        if not width or not rows.numel():
            yield
            return
        role = "proposal" if accept_lens is None else "teacher"
        epoch = cls._open_ring_window(pool, table, rows, prefix, width, role, positions)
        keep = getattr(pool._verify_snapshot, "zero_keep", None)
        if keep is None:
            keep = torch.zeros_like(prefix)
        try:
            yield
            if accept_lens is not None:
                keep = accept_lens
        finally:
            pool.restore_verify_rings(
                rows=rows, accept_lens=keep, role=role, epoch=epoch
            )

    @classmethod
    def get_graph_metadata(
        cls, bs: int, dn: int, is_extend: bool = False
    ) -> Optional[GlmCsaMetadata]:
        return cls._graph_metadata_cache.get(
            (id(get_token_to_kv_pool()), get_is_capture_mode(), bs, dn, is_extend)
        )

    @classmethod
    def refresh_graph_metadata_dynamic(cls, forward_batch, positions) -> bool:
        """Refresh only the position-dependent graph metadata (draft steps).

        The multi-step draft decode advances ``positions`` between steps while
        the request / page tables stay fixed, so the first step builds the
        full metadata and the remaining steps only rerun this slice.
        """
        if positions.dim() > 1:
            positions = positions.reshape(-1)
        mode = forward_batch.forward_mode
        is_extend = mode.is_draft_extend_v2()
        if mode.is_target_verify():
            spec_info = forward_batch.spec_info
            if spec_info is None:
                return False
            dn = int(spec_info.draft_token_num)
        elif is_extend:
            dn = positions.numel() // max(forward_batch.batch_size, 1)
        else:
            dn = 1
        if dn <= 0:
            return False
        meta = cls.get_graph_metadata(forward_batch.batch_size, dn, is_extend)
        if meta is None:
            return False
        meta.update_dynamic(positions, get_token_to_kv_pool(), cls._csa_ratio)
        return True

    def _prepare_prefill_metadata(self, forward_batch, positions) -> None:
        """Build/refresh the variable-length prefill metadata.

        Runs once per forward from the eager ``init_forward_metadata`` entry
        (prefill does not use the decode graph capture path), so the host-side
        reads in :meth:`GlmCsaMetadata.update_prefill` are safe.
        """
        # if getattr(self._runner, "is_draft_worker", False):
        #     meta = GlmCsaAttnBackend._prefill_metadata
        #     forward_batch.glm_csa_metadata = meta
        #     return
        device = forward_batch.seq_lens.device
        ratio = type(self)._csa_ratio
        raw_width = type(self)._csa_raw_width
        req_to_token = get_req_to_token_pool().req_to_token
        max_nblk = req_to_token.shape[1] // ratio
        pool = get_token_to_kv_pool()
        bs = forward_batch.batch_size
        T = positions.shape[0]
        meta = GlmCsaAttnBackend._prefill_metadata
        if (
            meta is None
            # or not meta.is_prefill
            # or meta.bs != bs
            # or meta.T != T
            # or meta.max_nblk != max_nblk
            # or meta.raw_width != raw_width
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
            GlmCsaAttnBackend._prefill_metadata = meta
        # Tag the metadata with the worker's pool: target and MTP draft share
        # this class-level singleton but use different KV pools, so a draft
        # extend with the same bs/T must not reuse the target's row tables.
        meta.pool_id = id(pool)
        meta.update_prefill(forward_batch, positions, pool, ratio)
        forward_batch.glm_csa_metadata = meta

    @classmethod
    def ensure_prefill_metadata(cls, forward_batch, positions) -> None:
        """Guarantee the prefill metadata is live for ``forward_batch``.

        Normally :meth:`init_forward_metadata` builds it once per forward
        before the layer loop.  Some eager paths hand the batch to the
        attention forward with ``forward_metadata_ready`` already set (e.g. a
        speculative/pre-plan mark) so the runner skips
        ``init_forward_metadata`` *and* ``init_forward_metadata_in_graph``;
        the first CSA layer would then read a stale/absent
        ``_prefill_metadata`` and the SFA prefill path raises for the missing
        raw-window indices.  Rebuild from the live batch here (host reads are
        legal: this is the eager path, never inside capture) when the cached
        metadata does not match.  Cheap no-op on the normal path.
        """
        mode = forward_batch.forward_mode
        # is_extend() excludes DRAFT_EXTEND_V2, but the MTP draft's extend
        # batch still needs its own prefill metadata (raw-window indices and
        # row tables); the target's metadata addresses a different KV pool.
        if not (
            (mode.is_extend() and not mode.is_target_verify())
            or mode.is_draft_extend_v2()
        ):
            return
        # A CP extend plans on the global batch before the runner shards the
        # inputs, and ``update_prefill`` derives this rank's local raw windows
        # from those global positions itself.  The ``positions`` argument here
        # is the model's local rows, so refreshing from it would rebuild the
        # metadata on the wrong token axis (local lens, local T).  Use the
        # batch's global positions instead; this is a no-op when the planner
        # already built matching metadata, and it also covers a draft whose
        # wrapped backend does not pre-plan the CSA metadata.
        from sglang.srt.layers.cp.utils import is_cp_active

        if is_cp_active(forward_batch):
            positions = forward_batch.positions
            if positions.dim() > 1:
                positions = positions.reshape(-1)
        meta = cls._prefill_metadata
        # Draft extend runs eagerly (its graph capture is disabled): rebuild
        # every forward, since the cached bs/T/pool key cannot tell a fresh
        # seq_lens/positions apart from the previous step's.
        if (
            meta is not None
            and meta.is_prefill
            and getattr(forward_batch, "glm_csa_metadata", None) is meta
            and not mode.is_draft_extend_v2()
        ):
            # ``bs`` / ``T`` are the cheap staleness keys; ``update_prefill``
            # rewrites the per-forward fields either way.
            try:
                ok = (
                    meta.bs == forward_batch.batch_size
                    and meta.T == positions.reshape(-1).shape[0]
                    and getattr(meta, "pool_id", None)
                    == id(get_token_to_kv_pool())
                )
            except Exception:
                ok = False
            if ok:
                return
        # Build (or refresh) a matching prefill metadata object.  Reuse the
        # same helper ``init_forward_metadata`` uses so the layout contract is
        # identical; ``cls`` is the concrete ``GlmCsaAttnBackend``.  Build
        # through a throwaway instance so the class the static helpers read
        # from is the one the layers consult.
        inst = cls.__new__(cls)
        object.__setattr__(inst, "_runner", None)
        object.__setattr__(inst, "_inner", None)
        inst._prepare_prefill_metadata(forward_batch, positions)
        forward_batch.glm_csa_metadata = GlmCsaAttnBackend._prefill_metadata

    # ------------------------------------------------------------------
    # raw-window gathers (eager path)
    # ------------------------------------------------------------------
    @staticmethod
    def _refresh_raw_kv_ring_from_state(
        layer,
        pool: "GlmCsaTokenToKVPool",
        rp: torch.Tensor,
        start_pos_clean: torch.Tensor,
        seqused_clean: torch.Tensor,
    ) -> None:
        """Mirror each request's newest ``ring_size`` raw rows into ``raw_kv_ring``.

        ``compressor_v2`` / the eager compressor write the fp32 ``csa_state``
        ring but not the SFA's ``raw_kv_ring``.  After they run, derive the raw
        window from the state rows they just wrote (``raw_window`` normalises
        ``wkv[D:2D]``) and store it, so the ring always matches the
        compressor's newest ``ring_size`` tokens -- the same contract the
        tilelang kernel fulfils itself.

        Two addressings are involved and they differ:
          * ``csa_state`` is *slot* indexed (a slot sibling of the state
            pool, so ``state_slot * ring + pos % ring``);
          * ``raw_kv_ring`` is *batch* indexed (``batch_row * ring + pos % ring``),
            where ``batch_row`` is the request's slot in this batch (0..B-1).

        Works for prefill and decode alike: for a request at ``start_pos s``
        with ``seqused u`` the newest window is the last ``ring_size`` of
        ``[s, s+u)``.  All device ops, so it is graph-safe.
        """
        ring = pool.csa_ring_size
        # Enumerate physical lanes once. Clamping negative positions and
        # redirecting them to the last batch row would overwrite live lane 0.
        lane = torch.arange(ring, device=rp.device)
        slots = _csa_state_slots(rp).reshape(-1, 1)
        rows = pool.csa_state[pool.csa_index(layer.layer_id)][slots * ring + lane]
        work = pool.get_csa_raw_kv_ring(layer.layer_id)[: rp.numel()]
        changed = (lane - start_pos_clean[:, None]) % ring < seqused_clean[:, None]
        work.copy_(
            torch.where(changed[..., None], layer.compressor.raw_window(rows), work)
        )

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
    def raw_window_for_sfa(layer, pool, batch_size: int):
        """The *decode* SFA raw window: ``[batch, ring_size, D]`` from the ring.

        Decode only ever reads the newest ``ring_size`` slots, and the
        compressor keeps exactly those in ``raw_kv_ring``, so ``raw_idx =
        pos % ring_size`` indexes the ring alone.  Prefill uses
        :meth:`raw_window_with_chunk` instead.
        """
        ring = pool.get_csa_raw_kv_ring(layer.layer_id)
        return ring[: batch_size]

    @staticmethod
    def raw_window_with_chunk(
        layer, pool, batch_size: int, raw_chunk: torch.Tensor
    ):
        """Per-request prefill slabs ``[history(ring) ; chunk view]`` (legacy helper).

        Superseded by :func:`_prefill_raw_slab`, which builds one slab per
        request inside the attention loop; this function is kept for tests /
        standalone callers.  It returns a Python list, one slab per batch row,
        so each request keeps its own ring history instead of one shared slab.
        """
        chunk2d = (
            raw_chunk if raw_chunk.dim() == 2
            else raw_chunk.reshape(-1, raw_chunk.shape[-1])
        )
        ring = pool.get_csa_raw_kv_ring(layer.layer_id)[:batch_size]
        # The raw window is always bf16 (never MXFP8-packed).
        chunk2d = chunk2d.to(ring.dtype)
        return [torch.cat([ring[i], chunk2d], dim=0) for i in range(ring.shape[0])]

    @staticmethod
    def _decode_raw_idx(layer, pool, positions: torch.Tensor) -> torch.Tensor:
        """Relative ring window indices for one request's decode / verify queries.

        ``raw_idx[q, j] = (window_start_q + j) % ring_size`` (``-1`` past the
        causal cut), matching the compressor's ``aj % W_ring``.  ``positions``
        is per query token, so this covers a whole target-verify span (``dn``
        draft tokens per request), not just the single decode token.  Returns
        ``[L, raw_width]`` int32.
        """
        ratio = layer.compress_ratio
        width = layer.raw_width
        ring = pool.csa_ring_size
        j = torch.arange(width, device=positions.device)
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        abs_idx = raw_start[:, None] + j[None, :]
        visible = abs_idx <= positions[:, None]
        return torch.where(
            visible,
            abs_idx % ring,
            torch.full_like(abs_idx, -1),
        ).to(torch.int32)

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
        comp_meta: "GlmCsaMetadata" = None,
        is_decode: bool = False,
        head_args=None,
    ) -> Optional[torch.Tensor]:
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
        impl = _compressor_impl()
        # The raw window is durable on the state slot (so a prefix hit restores
        # it) but the compressor and the SFA both address it by batch row: pull
        # each request's window in before the kernel touches it, and push the
        # batch back out afterwards.  Without the gather a hit's first forward
        # would read the previous request's window out of that row.
        #
        # The graph runner and speculative windows transfer raw for all
        # layers at once. Only ordinary eager forwards do it per layer.
        capture = get_is_capture_mode()
        speculative = getattr(pool, "_verify_snapshot", None) is not None
        slots = _csa_state_slots(rp) if not capture and not speculative else None
        if slots is not None:
            pool.gather_raw_kv_ring(layer.layer_id, slots)
        if impl == "eager":
            GlmCsaAttnBackend._compress_and_scatter_eager(
                layer, x, pool, req_to_token, rp, cu_seqlens, seqused, start_pos
            )
            if slots is not None:
                pool.scatter_raw_kv_ring(layer.layer_id, slots)
            return
        if impl == "tilelang":
            raw = GlmCsaAttnBackend._compress_and_scatter_tilelang(
                layer,
                x,
                pool,
                req_to_token,
                rp,
                cu_seqlens,
                seqused,
                start_pos,
                seqused_clean,
                start_pos_clean,
                max_new_blocks,
                comp_meta,
                state_slots=(
                    _csa_state_slots(rp) if comp_meta is None else comp_meta.kernel_slots
                ),
                is_decode_hint=is_decode,
                head_args=head_args,
            )
            if slots is not None:
                pool.scatter_raw_kv_ring(layer.layer_id, slots)
            return raw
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
        # cache_mode=2 (RING_BUFFER): ``state_block_table`` names one ring per
        # compressor batch entry, and the operator derives that batch from
        # ``cu_seqlens``, so the table must agree with it. A caller that omits
        # the table gets the per-request mapping, which only fits a
        # per-request ``cu_seqlens``, including fixed-width verification.
        if cycle_table is None:
            assert cu_seqlens.numel() == rp.numel() + 1, (
                "state_block_table must be given when cu_seqlens is not "
                f"per-request (cu_seqlens={cu_seqlens.numel()}, requests={rp.numel()})"
            )
            cycle_table = _csa_state_slots(rp).to(torch.int32).contiguous()
        else:
            assert cycle_table.numel() == cu_seqlens.numel() - 1, (
                "state_block_table must have one ring per compressor batch entry: "
                f"got {cycle_table.numel()} for cu_seqlens={cu_seqlens.numel()}"
            )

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
            valid = row_to_slot >= 0
            blk = row_to_slot // ratio
            dummy_kv, dummy_idx = _padding_blocks(pool)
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
        # Mirror the newest ``ring_size`` normalised raw projection into
        # ``raw_kv_ring`` from the fp32 state the operator just wrote.  The SFA
        # reads the ring; without this the fused branch would leave it stale.
        GlmCsaAttnBackend._refresh_raw_kv_ring_from_state(
            layer, pool, rp, start_pos_clean, seqused_clean
        )
        # ``_refresh`` just rebuilt the batch view from ``csa_state``; hand it to
        # the slots so a checkpoint (and a later hit) carries it.
        if slots is not None:
            pool.scatter_raw_kv_ring(layer.layer_id, slots)

    @staticmethod
    def _compress_and_scatter_tilelang(
        layer,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
        seqused_clean: torch.Tensor,
        start_pos_clean: torch.Tensor,
        max_new_blocks: int,
        comp_meta: "GlmCsaMetadata" = None,
        state_slots: Optional[torch.Tensor] = None,
        is_decode_hint: bool = False,
        head_args=None,
    ) -> Optional[torch.Tensor]:
        """Run the main (BF16 / opt-in MXFP8) and indexer (BF16) compressor.

        The delivered kernels *write* the compressed-KV rows themselves.  Their
        ``scatter`` kernel flattens the compressed cache to ``[rows, stride]``
        and writes ``comp_flat[slot]``, so passing ``slot = block_id`` writes
        ``csa_comp_kv[block_id]`` -- the same row the fused branch's
        ``_scatter_comp`` targets.  The block ids are ``block_end_slot // ratio``
        (stored in ``comp_meta.comp_block_ids`` on the graph path, or gathered
        inline otherwise), which is exactly ``_row_to_slot``'s ``blk``; ghost
        requests close no block so they contribute nothing.

        Precision: the fused branch always projects in BF16 (``op_weights()``
        dequantises once) and re-derives the raw window from the fp32 ring.  The
        delivered kernels are therefore driven with a BF16 input by default and
        share the pool's fp32 ring directly (``get_csa_state_view`` +
        ``req_pool_indices``), so their comp rows and ring history match the
        fused path within its tolerance.  A BF16 ``x`` here makes
        ``IMPL=tilelang`` and ``IMPL=compressor_v2`` comparable; an MXFP8 input
        (``SGLANG_GLM_CSA_COMPRESSOR_TL_MXFP8=1``) is an opt-in, lossy mode.

        ``start_pos_clean`` / ``seqused_clean`` are the ghost-cleaned inputs the
        fused path already uses; when omitted (eager) they are derived here.

        Returns the main instance's normalised raw projection ``[T, D]`` bf16 on
        the prefill path (the kernel emits it), else ``None``.  The delivered
        kernels always refresh the per-request ``raw_kv_ring`` as a side effect.
        """
        if start_pos_clean is None or seqused_clean is None:
            # Eager / standalone callers do not pass the ghost-cleaned pair;
            # derive it exactly like the fused branch so ghost requests close no
            # block and write no cache row.
            ghost = start_pos < 0
            seqused_clean = torch.where(
                ghost, torch.zeros_like(seqused), seqused
            )
            start_pos_clean = torch.where(
                ghost, torch.zeros_like(start_pos), start_pos
            )

        # ---- drop TP / DP padding rows -------------------------------------
        # A DP-attention (or CP) prefill pads ``x`` up to the attention-TP
        # alignment (``ceil_align(num_tokens, attn_tp_size)``), while
        # ``cu_seqlens`` still describes only the real tokens.  The kernels
        # require ``sum(cu_seqlens deltas) == len(x)`` and would otherwise report
        # "invalid packed geometry" (e.g. 5 real rows padded to 8).  The pad
        # rows carry no token, so slicing them off is the exact input the
        # compressor contract describes; the caller only consumes the compressed
        # rows, never the tail.
        #
        # Prefill/eager only: the graph path never pads this way and must stay
        # free of D2H.  ``update_prefill`` already resolved the real row count
        # once per forward, so no host read happens here.
        if comp_meta is not None:
            real_tokens = comp_meta.compress_real_tokens
            if real_tokens is None:
                real_tokens = -1
        elif not _is_npu_stream_capturing():
            # Pure-eager fallback: no host-free constraint (this path already
            # reads ``nblk.max()`` below).
            real_tokens = int(cu_seqlens[-1])
        else:
            real_tokens = -1
        if 0 < real_tokens < x.shape[0]:
            logger.info(
                "GLM-CSA: dropping %d padded prefill rows (x=%d, real=%d)",
                x.shape[0] - real_tokens,
                x.shape[0],
                real_tokens,
            )
            x = x[:real_tokens]


        # Closed-block ids (``slot // ratio``) and the per-request closed-block
        # count, both on device -- no host round trip.  Invalid tail columns keep
        # whatever ``slots_2d`` holds but are never read (``comp_offsets`` caps the
        # kernel's per-request loop), so no masking copy is needed.
        #
        # Both are layer independent and already resolved once per forward in
        # ``GlmCsaMetadata`` (``update`` / ``update_prefill``), so the ~40 CSA
        # layers of a forward reuse one pair instead of rebuilding them each.
        if comp_meta is not None:
            block_ids_2d = comp_meta.comp_block_ids
            comp_offsets_int = comp_meta.comp_offsets_i32
        else:
            # Eager call without matching metadata (e.g. CP / MTP draft whose
            # ``T`` or pool differs from the cached prefill metadata): derive
            # the closed-block grid inline, exactly like ``_row_to_slot``.
            ratio = layer.compress_ratio
            device = x.device
            bs = int(start_pos_clean.numel())
            nblk = (start_pos_clean + seqused_clean) // ratio - start_pos_clean // ratio
            max_new = 0
            if nblk.numel():
                if _is_npu_stream_capturing():
                    max_new = max_new_blocks
                else:
                    max_new = min(int(nblk.max()), max_new_blocks)
            i_new = torch.arange(max_new, device=device)
            b_start = start_pos_clean // ratio
            block_end = (b_start[:, None] + i_new[None, :] + 1) * ratio - 1
            closed = (
                i_new[None, :] < nblk[:, None]
            ) & (block_end <= start_pos_clean[:, None] + seqused_clean[:, None] - 1)
            slots_2d = req_to_token[
                rp[:, None].expand(bs, max_new),
                block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
            ]
            slots_2d = torch.where(
                closed, slots_2d, torch.full_like(slots_2d, -1)
            )
            valid = i_new[None, :] < nblk[:, None]
            block_ids_2d = (slots_2d // ratio).to(torch.int32)
            comp_offsets_int = valid.to(torch.int32).sum(dim=1).to(torch.int32)

        # The decode kernel reserves two history rows. The TileLang wrapper
        # checks the installed kernel's fixed-width limit for both instances.
        #
        # The graph path (decode / verify) takes ``max_q`` from capture-time
        # constants and must never touch the host (a ``Tensor.max()`` -> ``int``
        # is a D2H via ``LocalScalarDenseNpu`` and ACL rejects it mid-capture:
        # 107027 "stream is captured").  A prefill ``comp_meta`` hard-codes
        # ``dn = 1`` as a placeholder, so its budget is derived from
        # ``cu_seqlens`` -- the eager path only, which is never captured.
        if comp_meta is not None and not comp_meta.is_prefill:
            # Graph path: capture-time constants, no D2H.
            max_q = int(comp_meta.dn)
            is_decode = max_q <= pool.csa_ring_size - 2
            graph_n_tokens = x.shape[0]
        else:
            # Eager / prefill: ``update_prefill`` already resolved the longest
            # request from its host ``lens_list`` once per forward, so this
            # branch no longer syncs on ``cu_seqlens`` for every CSA layer.
            if comp_meta is not None:
                max_q = int(comp_meta.compress_max_q)
            elif _is_npu_stream_capturing():
                # The MTP draft's decode graph captures the eager CSA path with
                # no ``comp_meta``; ``lengths.max()`` would be a D2H (107027).
                # The captured batch is uniform, so derive max_q from host shapes.
                _bs = max(int(cu_seqlens.numel()) - 1, 1)
                max_q = max(int(x.shape[0]) // _bs, 1)
            else:
                # Standalone eager call with no metadata: derive it inline.
                lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
                max_q = int(lengths.max()) if lengths.numel() else 1
            # Eager prefill / chunked prefill: the prefill kernel emits
            # ``kv_raw`` for the SFA raw window (``want_main_raw``), which only
            # the prefill launch does.
            #
            # NOTE: eager target-verify never reaches this branch -- it always
            # carries ``comp_meta`` (``_eager_compress`` builds it) and takes the
            # decode kernel below (``dn <= _DECODE_MAX_Q``), exactly like the
            # graph path.  The decode kernel writes the verify raw window
            # straight into ``raw_kv_ring`` instead of emitting ``kv_raw``.
            # A true decode step (exactly one token per request) may take the
            # single-launch decode kernel even on the eager path; multi-token
            # draft / verify windows stay on the prefill kernel because they are
            # geometrically indistinguishable from a short prefill.
            is_decode = bool(is_decode_hint) and max_q == 1
            # Inside a capture the compressor must take its graph path (no host
            # reads). ``x.shape[0]`` is a host-side shape, so it is safe.
            graph_n_tokens = x.shape[0] if _is_npu_stream_capturing() else None
        # The delivered decode kernel's host-side input validation keys off
        # ``is_current_stream_capturing`` (plus the runner's warmup env).  On
        # NPU that predicate is unreliable during a captured forward -- the
        # tilelang launch can land on a non-capture stream -- and the
        # validation then does a synchronous ``tolist``/H2D, which ACL rejects
        # mid-capture (107030).  This branch is the graph path only (capture
        # or its pre-capture warmup), so declare capture explicitly.
        _graph_capture = comp_meta is not None and not comp_meta.is_prefill
        _prev_warm_env = os.environ.get("SGLANG_CSA_GRAPH_WARMUP")
        if _graph_capture:
            os.environ["SGLANG_CSA_GRAPH_WARMUP"] = "1"
        try:
            out = _tilelang_compressor.run(
                head_args=head_args,
                layer=layer,
                x=x,
                pool=pool,
                # The kernel names this argument ``req_pool_indices``, but it
                # uses it only as the ring's bank table -- pass the state slots.
                req_pool_indices=(
                    rp if state_slots is None else state_slots
                ),
                cu_seqlens=cu_seqlens,
                seqused_clean=seqused_clean,
                start_pos_clean=start_pos_clean,
                max_new_blocks=max_new_blocks,
                block_ids=block_ids_2d,
                comp_offsets=comp_offsets_int,
                is_decode=is_decode,
                max_q=max_q,
                graph_n_tokens=graph_n_tokens,
                # Layer-independent geometry prebuilt once per forward by
                # ``GlmCsaMetadata``; spares every layer a D2H.
                starts=None if comp_meta is None else comp_meta.compress_starts,
                lengths=None if comp_meta is None else comp_meta.compress_lengths,
                start_pos_t=(
                    None if comp_meta is None else comp_meta.compress_start_pos_t
                ),
            )
            return out
        except RuntimeError:
            # Kernel/ACL failures carry their own message; the ValueError probe
            # below only augments the geometry-contract rejections.
            raise
        except ValueError as exc:
            msg = str(exc)
            if (
                "invalid persistent slots" not in msg
                and "invalid physical destination" not in msg
                and "invalid compression counts" not in msg
                and "invalid packed geometry" not in msg
            ):
                raise
            # One-shot diagnosis of the kernel's input contracts: distinct
            # ``req_pool_indices`` per request (``< slots``), valid ``slot``
            # destinations, ``comp_offsets`` == the derived block counts, and
            # the packed geometry (``sum(cu_seqlens) == T``, ``used <= len <=
            # ring_size - 2``).
            logger.error(
                "GLM-CSA compressor rejected inputs: %s | "
                "req_pool_indices=%s | state_slots=%s | slots(banks)=%s | "
                "state_view=%s | start_pos=%s | "
                "seqused=%s | comp_offsets=%s | slot=%s | cu_seqlens=%s | "
                "T(x rows)=%s | ring_size=%s | cache_rows=%s | "
                "is_decode=%s max_q=%s graph_T=%s",
                msg,
                rp.tolist(),
                None if state_slots is None else state_slots.tolist(),
                pool.csa_num_request_slots,
                tuple(pool.get_csa_state_view(layer.layer_id).shape),
                start_pos_clean.tolist(),
                seqused_clean.tolist(),
                comp_offsets_int.tolist(),
                block_ids_2d.tolist(),
                cu_seqlens.tolist(),
                int(x.shape[0]),
                int(pool.csa_ring_size),
                int(pool.csa_comp_kv[pool.csa_index(layer.layer_id)].shape[0]),
                is_decode,
                max_q,
                graph_n_tokens,
            )
            raise
        finally:
            if _graph_capture:
                if _prev_warm_env is None:
                    os.environ.pop("SGLANG_CSA_GRAPH_WARMUP", None)
                else:
                    os.environ["SGLANG_CSA_GRAPH_WARMUP"] = _prev_warm_env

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
            # The ring is a slot sibling of the state pool: address it by the
            # request's state slot, not by its request row.
            state_slot = _csa_state_slots(rp[i : i + 1])[0]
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
                    torch.full_like(prev_positions, state_slot), prev_positions
                )
                prev_rows = pool.csa_state[li][prev_loc]
                prev_kv = prev_rows[:, : 2 * head_dim]
                prev_sc = prev_rows[:, 2 * head_dim :]
                iprev_rows = pool.csa_idx_state[li][prev_loc]
                iprev_kv = iprev_rows[:, : 2 * indexer_head_dim]
                iprev_sc = iprev_rows[:, 2 * indexer_head_dim :]
            else:
                prev_kv = prev_sc = iprev_kv = iprev_sc = None

            # An odd chunk boundary leaves one unfinished row in the
            # ring. Fetch it before the chunk can wrap over that row.
            rows = torch.cat([kv[offset : offset + n], sc[offset : offset + n]], dim=-1)
            irows = torch.cat(
                [ikv[offset : offset + n], isc[offset : offset + n]], dim=-1
            )
            if nb:
                main, index = rows, irows
                if pos_start < sp:
                    old = torch.arange(pos_start, sp, device=x.device)
                    old_loc = pool.csa_state_loc(state_slot, old)
                    main = torch.cat([pool.csa_state[li][old_loc], main])
                    index = torch.cat([pool.csa_idx_state[li][old_loc], index])
                shape = (nb, ratio, -1)
                kv_b, sc_b = main[: nb * ratio].reshape(shape).chunk(2, dim=-1)
                idx_kv_b, idx_sc_b = index[: nb * ratio].reshape(shape).chunk(2, dim=-1)

            # Each physical lane has one final writer, even for a long chunk.
            count = min(n, pool.csa_ring_size)
            positions = torch.arange(sp + n - count, sp + n, device=x.device)
            state_loc = pool.csa_state_loc(state_slot, positions)
            pool.csa_state[li][state_loc] = rows[-count:]
            pool.csa_idx_state[li][state_loc] = irows[-count:]

            if nb > 0:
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

        # Publish the newest normalised raw rows into ``raw_kv_ring`` once the
        # whole batch's fp32 state is written (ghost rows stay inert).
        ghost = start_pos < 0
        start_pos_clean = torch.where(
            ghost, torch.zeros_like(start_pos), start_pos
        )
        seqused_clean = torch.where(
            ghost, torch.zeros_like(seqused), seqused
        )
        GlmCsaAttnBackend._refresh_raw_kv_ring_from_state(
            layer, pool, rp, start_pos_clean, seqused_clean
        )
        # The caller (`compress_and_scatter`) hands the batch view back to the
        # slots; it owns the gather/scatter pair for every implementation.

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
            # bf16 key cache: ``lightning_indexer`` takes a bf16 ``key`` (the
            # MXFP8 132B layout is only read by ``mxfp8_mqa``).  ``compressor_v2``
            # dequantises MXFP8 weights to bf16, so its output is already bf16;
            # anything else is cast so the cache dtype always matches the scorer.
            idx_cache.index_put_((comp_block_idx,), idx_comp.to(idx_cache.dtype))

    @staticmethod
    def _mxfp8_logits_out(meta, block_table: torch.Tensor, rows: int):
        """Capture-fixed ``[rows, pitch]`` fp32 logits buffer for the MXFP8 scorer.

        The v4 ``score_paged`` needs **no workspace** (it reads the physical
        pages directly in one fused kernel), so only the preallocated score
        ``out`` is kept here.  It must hold the same address across graph
        capture and replay, so it is cached on the (per-forward) metadata and
        only reallocated when the batch size or page width changes.  A
        continuous pitch lets ``deep_select.topk`` consume it with zero copy.
        """
        from sglang.kernels.ops.attention.csa import mxfp8_logits_pitch

        page_width = int(block_table.shape[1])
        key = (rows, page_width, block_table.device)
        pitch = mxfp8_logits_pitch(page_width * 128)
        if meta is None:
            # No per-forward metadata to cache on (e.g. the pre-capture graph
            # warmup runs before ``_prefill_metadata`` exists).  The buffer is
            # single-use there, so a plain allocation is enough and caching
            # would have nothing to cache *on*.
            return torch.empty(
                (rows, pitch), dtype=torch.float32, device=block_table.device
            )
        buf = meta.mxfp8_logits
        if (
            meta.mxfp8_scratch_key != key
            or buf is None
            or buf.shape != (rows, pitch)
        ):
            buf = torch.empty(
                (rows, pitch), dtype=torch.float32, device=block_table.device
            )
            meta.mxfp8_logits = buf
            meta.mxfp8_scratch_key = key
        return buf

    # ------------------------------------------------------------------
    # graph-safe decode / target-verify path
    # ------------------------------------------------------------------
    @staticmethod
    def forward_graph(
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
        dcp_decode: bool = False,
        *,
        defer_ghost: bool = False,
        projected_q: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
        ratio = layer.compress_ratio
        req_to_token = get_req_to_token_pool().req_to_token

        # Decode's seq_lens includes the new token; target-verify's excludes
        # the draft window.
        is_extend = forward_batch.forward_mode.is_draft_extend_v2()
        if forward_batch.forward_mode.is_target_verify():
            dn = int(forward_batch.spec_info.draft_token_num)
            assert dn > 0, "TARGET_VERIFY graph path needs draft_token_num > 0"
        elif is_extend:
            # Draft extend: ``captured_req_width`` query rows per request
            # (uniform extend length), laid out like a verify window.
            dn = x.shape[0] // B
            assert dn > 0 and dn * B == x.shape[0], (B, x.shape[0])
        else:
            dn = 1
        T = B * dn
        assert T == x.shape[0], (T, x.shape[0])

        # Draft workers can use a plain attention backend. On an eager miss
        # build metadata for this batch once, even when the last batch had
        # exactly the same shape.
        meta = GlmCsaAttnBackend.get_graph_metadata(B, dn, is_extend)
        if meta is None or getattr(forward_batch, "glm_csa_metadata", None) is not meta:
            GlmCsaAttnBackend.prepare_graph_metadata(forward_batch, positions)
            meta = GlmCsaAttnBackend.get_graph_metadata(B, dn, is_extend)
            if meta is None:
                raise RuntimeError("GLM-CSA fixed-width metadata was not prepared")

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
        head_args = None
        if (
            B == 16 and dn == 6
            and (forward_batch.forward_mode.is_target_verify() or is_extend)
            and pool.csa_indexer_p128
            and get_capture_attention_variant() != "csa_all"
            and _graph_ops.enabled("FUSE_D128_WEIGHTS")
            and _compressor_impl() == "tilelang"
        ):
            head_args = _tilelang_compressor.prepare_indexer_heads(layer.indexer, x, pool)
        GlmCsaAttnBackend.compress_and_scatter(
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
            head_args=head_args,
        )

        if isinstance(pool, LayerSplitGlmCsaTokenToKVPool):
            key_view, comp_cache = pool.broadcast_graph_compressed_layer(
                layer.layer_id, meta.layer_split_page_ids
            )
        else:
            key_view = pool.indexer_key_view(layer.layer_id)
            comp_cache = None

        # ------------------------------------------------------------------
        # 2. Raw window (layer-dependent: this layer's ``raw_kv_ring``).  The
        #    compressor already wrote this forward's window into the ring, and
        #    ``meta.raw_idx`` holds the relative ring offsets, so the SFA is
        #    handed ``raw_kv_ring[:batch]`` directly -- zero copy.
        # ------------------------------------------------------------------
        raw_kv = GlmCsaAttnBackend.raw_window_for_sfa(layer, pool, meta.bs)

        # ------------------------------------------------------------------
        # 3. Indexer (layer-dependent: reads this layer's key_view). The
        #    block table (page-indexed, expanded to T) is shared.  The indexer
        #    key cache is full under DCP (only the SFA comp cache is sharded),
        #    so every path ranks the whole compressed history and returns
        #    global block ids.
        # ------------------------------------------------------------------
        short = getattr(forward_batch, "glm_csa_all_ids", None)
        if (
            short is not None
            and get_capture_attention_variant() == "csa_all"
            and short[0] is meta
            and short[1].shape == (T, layer.indexer.index_topk)
        ):
            # Preserve both compressor writes so crossing the threshold on
            # the next replay sees a complete, up-to-date indexer cache.
            print_info_once("CSA verify path csa_all uses shared indices")
            comp_idx = short[1]
        elif pool.csa_indexer_p128:
            # MXFP8 path: score the row-interleaved cache with ``mxfp8_mqa``.  The
            # request-level page table (``meta.block_table`` is already [B, P])
            # and the per-row request id (``meta.row_request``) are built in
            # ``update``.  v4 needs no workspace; the logits ``out`` is
            # capture-fixed, so it is resolved once per (batch, page width) here.
            stream_topk = (
                dn == 6
                and forward_batch.forward_mode.is_target_verify()
                and not dcp_decode
                and _graph_ops.can_score_select(key_view, meta.block_table, layer.indexer)
            )
            logits_out = None if stream_topk else GlmCsaAttnBackend._mxfp8_logits_out(
                meta, meta.block_table, x.shape[0]
            )
            comp_idx = layer.indexer.forward_npu_mxfp8(
                x=x,
                qr=q_lora,
                positions=positions,
                fused_cache=key_view,
                stream_topk=stream_topk,
                block_table=meta.block_table,
                row_request=meta.row_request,
                ratio=ratio,
                visible=meta.indexer_key_lens,
                projected_q=projected_q,
                projected_weights=None if head_args is None else head_args["head_out"],
                fuse_q=(
                    dn == 6 and T == 96 and forward_batch.forward_mode.is_target_verify()
                    and _graph_ops.index_q_impl() != "off"
                ),
                safe_end=(
                    meta.indexer_safe_end
                    if meta.max_nblk <= meta.block_table.shape[1] * 128
                    else None
                ),
                logits_out=logits_out,
                # The v7 decode kernels support 1..8 rows per request.
                mode="auto" if dn <= 8 else "prefill",
            ).to(torch.int32)                                      # [T, K]
        else:
            comp_idx = layer.indexer.forward_npu(
                x=x,
                qr=q_lora,
                positions=positions,
                key_view=key_view,
                block_table=meta.block_table_q,
                num_blocks=meta.max_nblk,
                ratio=ratio,
                key_lens=meta.indexer_key_lens,
                cu_seqlens_q=meta.indexer_cu_seqlens_q,
            ).to(torch.int32)                                      # [T, K]

        # ------------------------------------------------------------------
        # 4. SFA fused operator (layer-dependent: attention compute +
        #    this layer's comp_cache). Each query maps to its request's
        #    raw ring and page table via row_request, including verify.
        # ------------------------------------------------------------------
        if dcp_decode:
            out = GlmCsaAttnBackend._dcp_decode_graph_attention(
                layer,
                q,
                raw_kv,
                meta.raw_idx,
                meta.csa_block_table,
                comp_idx,
                meta.cu_seqlens,
                meta.row_request,
                pool,
                q_group_pre=q_group_pre,
                q_group_evt=q_group_evt,
            )
        else:
            op = sfa_decode_op(int(q.shape[1]))
            if op is None:
                raise RuntimeError(
                    "SFA decode op unavailable on the graph path "
                    "(sfa_available() should have gated entry)"
                )
            if comp_cache is None:
                comp_cache = pool.comp_cache_view(layer.layer_id)
            out = op(
                q.contiguous(),                                    # [T,H,D]
                meta.cu_seqlens,                                   # [B+1]
                meta.row_request,                                  # [T]
                raw_kv.contiguous(),                               # [B,ring,D]
                comp_cache.contiguous(),                           # [num_pages,page_size,1,D]
                meta.csa_block_table,                              # [B,P]
                meta.raw_idx,                                      # [T,W] ring rows
                comp_idx,                                          # [T,K]
                float(layer.softmax_scale),
                _local_attn_sink(layer).to(torch.float32).reshape(-1).contiguous(),
                decode=True,
            )                                                      # [T,H,D]

        # Zero DP-padded ghost requests (req row 0) without host sync.
        # ``masked_fill_`` is a single in-place op; the previous
        # ``torch.where(ghost, zeros_like(out), out)`` cost a ``ZerosLike``
        # plus a ``SelectV2`` per layer for the same effect.  ``out`` is the
        # SFA operator's fresh output (no aliasing), so the in-place fill is
        # safe, and NaN-safe: masked positions are overwritten with 0
        # regardless of what the operator left there.
        if defer_ghost and not dcp_decode and out.shape == (96, 128, 512):
            return out, meta.ghost
        out.masked_fill_(meta.ghost.unsqueeze(-1), 0)
        return out                                                 # [T,H,D]

    @staticmethod
    def _dcp_decode_graph_attention(
        layer,
        q: torch.Tensor,            # [T, h_local, D]
        raw_kv: torch.Tensor,       # [slots*ring, D]
        raw_idx: torch.Tensor,      # [T, W] ring rows
        block_table: torch.Tensor,  # [T, P] compressed block ids
        comp_idx: torch.Tensor,     # [T, K] indices into block_table
        cu_seqlens_q: torch.Tensor, # [T+1] int32
        req_indices: torch.Tensor,  # [T] int32
        pool: "GlmCsaTokenToKVPool",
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
            block_table[req_indices, :1].to(torch.long),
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
    # target-verify commit
    # ------------------------------------------------------------------
    def commit_state_after_mtp_verify(
        self,
        *,
        state_indices: torch.Tensor,
        last_correct_step_indices: torch.Tensor,
        track_indices: Optional[torch.Tensor] = None,
        steps_to_track: Optional[torch.Tensor] = None,
        pool: Optional[GlmCsaTokenToKVPool] = None,
        csa_epoch: Optional[int] = None,
    ) -> None:
        """Accept the root plus the matched drafts in the target pool."""
        if pool is None:
            pool = self._runner.token_to_kv_pool
        if not state_indices.numel() and pool._verify_snapshot is None:
            return
        steps = last_correct_step_indices.reshape(-1)
        # The NPU window validator can count the root without a separate add.
        options = {}
        if state_indices.device.type == "npu" and isinstance(pool, GlmCsaTokenToKVPool):
            options["accept_offset"] = 1
        else:
            steps = steps + 1
        pool.restore_verify_rings(
            rows=state_indices,
            accept_lens=steps,
            role="target",
            epoch=pool._snapshot_epoch if csa_epoch is None else csa_epoch,
            **options,
        )

    @staticmethod
    def prefetch_first_compressed_layer(forward_batch) -> None:
        """Start prefetching the first local CSA layer after leading KDA attention."""
        page_ids = getattr(forward_batch, "_csa_prefix_prefetch_pages", None)
        if page_ids is None or page_ids.numel() == 0:
            return

        from sglang.srt.layers.cp.utils import is_cp_active

        if not is_cp_active(forward_batch):
            return
        pool = get_token_to_kv_pool()
        if isinstance(pool, LayerSplitGlmCsaTokenToKVPool):
            pool.prefetch_first_compressed_layer(page_ids, forward_batch)

    @staticmethod
    def _prefill_forward(
        layer,
        q: torch.Tensor,           # [T, H, D]
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
    ) -> torch.Tensor:
        meta = GlmCsaAttnBackend._prefill_metadata
        total = meta.sfa_total_real
        is_cp = meta.cp_local_lens is not None
        x_compress = x
        if is_cp:
            from sglang.srt.layers.cp.utils import cp_gather_full_sequence_states

            x_compress = cp_gather_full_sequence_states(x, forward_batch)
        elif not total:
            return torch.zeros_like(q)
        history = pool.csa_ring_pool.layer_raw_cache(layer.layer_id).index_select(
            0, meta.state_slots.long()
        )

        # Restore the prefetched prefix before the compressor writes into scratch.
        prefetched = pool.consume_compressed_prefetch(layer.layer_id, forward_batch)

        # ---- 1. compressor ------------------------------------------------
        # Update the fp32 state / compressed cache and refresh the raw ring.
        raw_chunk = GlmCsaAttnBackend.compress_and_scatter(
            layer,
            x_compress,
            pool,
            get_req_to_token_pool().req_to_token,
            meta.reqs,
            meta.cu_seqlens,
            meta.lens,
            meta.start_pos,
            meta.max_new,
            cycle_table=meta.cycle_table[: forward_batch.batch_size],
            seqused_clean=meta.seqused_clean,
            start_pos_clean=meta.start_pos_clean,
            comp_meta=meta,
        )

        prefix_pages = getattr(forward_batch, "_csa_prefix_prefetch_pages", None)
        no_history = prefix_pages is not None and prefix_pages.numel() == 0
        if not (is_cp and (prefetched or no_history)):
            pool.broadcast_compressed_layer(layer.layer_id, meta.csa_broadcast_rows)

        prefetch_next = is_cp and prefix_pages is not None and prefix_pages.numel() > 0
        # An empty query shard must still join the next layer's prefetch.
        if not total:
            if prefetch_next:
                pool.prefetch_next_compressed_layer(
                    layer.layer_id, prefix_pages, forward_batch
                )
            return torch.zeros_like(q)

        # ---- 2. indexer: score the global cache using CP-local queries ----
        ratio = layer.compress_ratio
        visible = ((positions[:total] + 1) // ratio).to(torch.int32)
        page_width = max(1, (max(meta.real_counts) + 127) // 128)
        block_table = meta.block_table_real[:, :page_width]
        logits_out = GlmCsaAttnBackend._mxfp8_logits_out(meta, block_table, total)
        comp_idx = layer.indexer.forward_npu_mxfp8(
            x=x[:total],
            qr=q_lora[:total],
            positions=positions[:total],
            fused_cache=pool.indexer_key_view(layer.layer_id),
            block_table=block_table,
            row_request=meta.sfa_req_indices,
            ratio=ratio,
            visible=visible,
            logits_out=logits_out,
            mode="prefill",
        ).to(torch.int32)

        # ---- 3. raw window: global chunk, compact request slabs ----
        if raw_chunk is None:
            raw_chunk = GlmCsaAttnBackend._eager_project_raw_chunk(
                layer, x_compress[: meta.compress_real_tokens]
            )
        sfa_raw_windows = _prefill_build_raw_slab(
            history,
            raw_chunk,
            meta.start_pos,
            meta.cu_seqlens,
            meta.sfa_slab_rows,
            meta.sfa_slab_request_rows,
        )
        raw_idx = meta.sfa_raw_idx_flat if pool.csa_kv_mxfp8 else meta.sfa_raw_idx_local

        # ---- 4. dispatch run_sfa --------------------------------------------
        sfa_out = run_sfa(
            q=q[:total],
            raw_windows=sfa_raw_windows,
            comp_cache=layer._comp_cache_view(pool),
            block_tables=(),
            raw_indices=raw_idx,
            comp_indices=comp_idx,
            lens=meta.real_lens,
            softmax_scale=layer.softmax_scale,
            attn_sink=_local_attn_sink(layer),
            decode=False,
            lens_t=meta.sfa_lens_t,
            cu_seqlens=meta.sfa_cu_seqlens,
            req_indices=meta.sfa_req_indices,
            raw_idx_t=raw_idx,
            blk_table_t=meta.sfa_block_table,
            raw_idx_global=pool.csa_kv_mxfp8,
            bufs=meta.sfa_bufs,
        )

        if prefetch_next:
            pool.prefetch_next_compressed_layer(
                layer.layer_id, prefix_pages, forward_batch
            )

        # DP attention pads the batch with ghost rows (seq_len == 0) at the
        # tail.  SFA only writes the real rows [0, total), but the ghost rows
        # still flow into wo_b's TP all-reduce and the MoE a2a, where garbage
        # from ``empty_like`` could turn into NaN/Inf and poison the
        # collectives.  Zero-init only when such rows exist; otherwise return
        # the SFA output directly.
        if total != q.shape[0]:
            out = torch.zeros_like(q)
            out[:total] = sfa_out
            return out
        return sfa_out

    @staticmethod
    def forward_eager(
        layer,
        q: torch.Tensor,           # [T, H, D]
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
        dcp_decode: bool = False,
    ) -> torch.Tensor:
        """Host-side per-request reference path.

        Used for prefill / EXTEND / MIXED and as a fallback when the graph
        path is disabled (no SFA, eager compressor, or non-decode/verify
        mode). Walks the batch on the host, so it is graph-breaking and must
        not run inside capture/replay.

        The work is split into phases, each in its own ``_eager_*`` helper:

        1. :meth:`_eager_batch_layout` -- per-request row layout + host mirrors.
        2. :meth:`_eager_compress` -- one fused compressor call for the batch;
           it also yields the prefill chunk raw projection (tilelang emits it
           from the launch, the other implementations project it).
        3. :meth:`_eager_index_meta` -- per-request compressed-block metadata.
        4. :meth:`_eager_batched_indexer` -- the fewest fused indexer calls.
        5. :meth:`_eager_attention` -- per-request SFA / eager attention.

        Returns ``[T, n_local_heads, head_dim]`` (before the output
        projection, which the model layer runs).
        """
        if (
            forward_batch.forward_mode.is_extend_without_speculative()
            and not get_parallel().dcp_enabled
        ):
            GlmCsaAttnBackend.ensure_prefill_metadata(forward_batch, positions)
            return GlmCsaAttnBackend._prefill_forward(
                layer, q, x, q_lora, positions, forward_batch, pool
            )

        mode = forward_batch.forward_mode
        fixed_meta = None
        if mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2():
            fixed_meta = getattr(forward_batch, "glm_csa_metadata", None)
            if fixed_meta is None:
                GlmCsaAttnBackend.prepare_graph_metadata(forward_batch, positions)
                fixed_meta = forward_batch.glm_csa_metadata
        else:
            GlmCsaAttnBackend.ensure_prefill_metadata(forward_batch, positions)
        req_to_token = get_req_to_token_pool().req_to_token
        batch = GlmCsaAttnBackend._eager_batch_layout(forward_batch, x)

        # Under CP the compressor and the raw-window projection need the whole
        # sequence; the indexer and attention keep the local x / q / q_lora.
        if batch.is_cp:
            from sglang.srt.layers.cp.utils import cp_gather_full_sequence_states

            x_compress = cp_gather_full_sequence_states(x, forward_batch)
        else:
            x_compress = x

        # ---- raw window ----------------------------------------------------
        # ``raw_kv_ring`` covers each request's newest ``ring_size`` slots.
        # Prefill queries inside the chunk need their own p-2..p window that the
        # ring does not hold, so the prefill SFA gets ``[raw_chunk ; ring]``; the
        # chunk projection comes from the tilelang launch (``kv_raw``) or is
        # projected here for ``compressor_v2`` / ``eager``.
        prefetched = pool.consume_compressed_prefetch(layer.layer_id, forward_batch)
        is_cp = getattr(batch, "is_cp", False)
        _dbg = os.environ.get("SGLANG_GLM_CSA_DEBUG_FORWARD")
        if _dbg:
            import datetime
            with open("/tmp/csa_forward_trace.log", "a") as _f:
                _f.write(
                    f"{datetime.datetime.now().isoformat()} pid={os.getpid()} "
                    f"mode={forward_batch.forward_mode} bs={batch.batch_size} "
                    f"seq_lens={batch.seq_lens} lens={batch.lens} "
                    f"x={tuple(x.shape)} q={tuple(q.shape)}\n"
                )
        # The gathered chunk can wrap the entire ring. Read each owner's
        # old history before compression, just as in the batched prefill path.
        history = None
        if batch.is_prefill:
            history = pool.csa_ring_pool.layer_raw_cache(layer.layer_id).index_select(
                0, forward_batch.glm_csa_metadata.state_slots.long()
            )
        emitted_raw = GlmCsaAttnBackend._eager_compress(
            layer, x_compress, pool, req_to_token, batch, fixed_meta
        )
        raw_chunk = None
        if batch.is_prefill:
            raw_chunk = (
                emitted_raw
                if emitted_raw is not None
                else GlmCsaAttnBackend._eager_project_raw_chunk(layer, x_compress)
            )
            if raw_chunk is not None:
                # The compressor drops TP/DP padding rows from ``x``; the raw
                # window must describe the same rows so ``raw_idx`` (built from
                # the real, unpadded lengths) indexes it correctly.
                real = sum(batch.full_lens if batch.is_cp else batch.lens)
                if 0 < real < raw_chunk.shape[0]:
                    raw_chunk = raw_chunk[:real]
                # The slabs below are indexed by absolute chunk row, so the
                # projected chunk must cover exactly the full (global) rows --
                # not a shorter local shard, and not extra padding rows.
                assert raw_chunk.shape[0] == real, (
                    "GLM-CSA raw chunk rows do not match the full extend: "
                    f"chunk={raw_chunk.shape[0]}, full={real}, cp={batch.is_cp}"
                )

        # SFA has a separate variable-length prefill operator; use it for
        # extend / chunked-prefill only when explicitly opted in.  Under DCP
        # the SFA comp cache is sharded, so the prefill operator would only see
        # this rank's slice; prefill instead uses the eager path over the
        # gathered full comp history.
        #
        # The SFA prefill operator reads a **bf16** raw window and a packed
        # **uint8** comp cache (``528``-byte MX32 rows), so the packed-MX CCE
        # budget below applies to the same operator regardless of which phase
        # selected it.
        prefill_sfa = sfa_prefill_available() and (
            not pool.csa_kv_mxfp8
            or (
                # Kernel budget: H in {16,64,128}, head_dim 512, MX32 rows,
                # comp_idx width <= 1024 and raw_idx(3) + comp_idx <= 1056.
                pool.csa_mx_block == 32
                and q.shape[2] == 512
                and q.shape[1] in (16, 64, 128)
                and getattr(getattr(layer, "indexer", None), "index_topk", 0)
                <= 1024
                and getattr(getattr(layer, "indexer", None), "index_topk", 0) + 3
                <= 1056
            )
        )
        use_sfa = (sfa_available() and (batch.is_decode or batch.is_target_verify)) or (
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
        glm_meta = GlmCsaAttnBackend._prefill_metadata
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

        meta = GlmCsaAttnBackend._eager_index_meta(
            layer, pool, req_to_token, batch
        )
        prefix_pages = getattr(forward_batch, "_csa_prefix_prefetch_pages", None)
        no_history = prefix_pages is not None and prefix_pages.numel() == 0
        if not (is_cp and (prefetched or no_history)):
            pool.broadcast_compressed_layer(layer.layer_id, meta.csa_broadcast_rows)

        comp_idx_all, idx_is_local = GlmCsaAttnBackend._eager_batched_indexer(
            layer, x, q_lora, positions, batch, meta
        )
        if os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG") and batch.is_target_verify:
            import datetime as _dt
            with open("/tmp/csa_verify_dbg.log", "a") as _f:
                _f.write(
                    f"{_dt.datetime.now().isoformat()} pid={os.getpid()} "
                    f"L{layer.layer_id} verify bs={batch.batch_size} "
                    f"lens={batch.lens} seq_lens={batch.seq_lens} "
                    f"q={tuple(q.shape)} x={tuple(x.shape)} "
                    f"use_sfa={use_sfa} has_ghost={has_ghost} dcp={dcp_decode} "
                    f"total_real={meta.total_real} "
                    f"pos=[{', '.join(str(int(p)) for p in positions[:12])}]\n"
                )
        out = GlmCsaAttnBackend._eager_attention(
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
            history,
            use_sfa,
            has_ghost,
            dcp_decode,
        )
        if is_cp and prefix_pages is not None and prefix_pages.numel():
            # With the full input and replicated compressors, each CP rank can
            # append this chunk to the next layer's prefetched prefix locally.
            pool.prefetch_next_compressed_layer(
                layer.layer_id, prefix_pages, forward_batch
            )
        return out

    # ------------------------------------------------------------------
    # eager path phases (called by forward_eager)
    # ------------------------------------------------------------------
    @staticmethod
    def _eager_batch_layout(forward_batch, x) -> "_EagerBatch":
        """Resolve the per-request row layout of an eager batch.

        Builds the device-side compressor inputs (``rp_t`` / ``seq_lens_t`` /
        ``lens_t``) and the host mirrors the per-request loop needs, so the
        rest of the eager path never re-derives them.
        """
        # Prefill reuses the per-forward metadata built once by
        # ``prepare_graph_metadata``; only fall through to the inline build
        # when it is absent (decode/verify eager, or standalone tests).
        meta = GlmCsaAttnBackend._prefill_metadata
        _mode = forward_batch.forward_mode
        # Only a genuine extend may reuse the prefill row tables. Decode and
        # target-verify can have the same (bs, T) as an earlier prefill but
        # carry different seq_lens/lens semantics (verify excludes the draft
        # window), and the MTP draft uses a different KV pool.
        if (
            meta is not None
            and meta.is_prefill
            and _mode.is_extend_without_speculative()
            and meta.bs == forward_batch.batch_size
            and getattr(meta, "pool_id", None)
            == id(get_token_to_kv_pool())
        ):
            from sglang.srt.layers.cp.utils import is_cp_active

            if is_cp_active(forward_batch):
                # ``meta.T`` / ``meta.lens_list`` are global; this rank owns the
                # interleaved rows.  ``update_prefill`` already computed and
                # cached them, so avoid rebuilding the layout per CSA layer.
                local_lens = getattr(meta, "cp_local_lens", None)
                local_lens_t = getattr(meta, "cp_local_lens_t", None)
                if (
                    local_lens is not None
                    and local_lens_t is not None
                    and getattr(meta, "sfa_total_real", None) == sum(local_lens)
                ):
                    return _EagerBatch(
                        rp_t=meta.reqs,
                        seq_lens_t=meta.seq_lens,
                        batch_size=meta.bs,
                        reqs=meta.reqs_list,
                        seq_lens=meta.seq_lens_list,
                        lens=local_lens,
                        lens_t=local_lens_t,
                        is_decode=False,
                        is_prefill=True,
                        is_cp=True,
                        full_lens=meta.lens_list,
                        full_lens_t=meta.lens,
                    )
            elif meta.T == x.shape[0]:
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
        #
        # The ``req_pool_indices_cpu`` mirror is always present on a real
        # scheduler-built batch, but the decode CUDA-graph runner builds the
        # capture-time ``ForwardBatch`` *without* it (it only carries the device
        # ``req_pool_indices``).  A device ``.tolist()`` there is a synchronising
        # D2H copy, which ACL rejects while a stream is being captured
        # (``aclrtMemcpy`` 107030 / "operation not permitted when a stream is
        # capturing").  The eager path is host-only and must never run inside a
        # captured graph, so guard the fallback: when we are capturing and the
        # mirror is missing, use a host placeholder (the captured graph only
        # records the ops it will replay; replay goes through the graph path,
        # not this host loop) instead of a device round trip.
        rp_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
        if rp_cpu is not None:
            reqs = rp_cpu.tolist()
        elif forward_batch.req_pool_indices.is_cpu:
            reqs = forward_batch.req_pool_indices.tolist()
        elif _is_npu_stream_capturing():
            reqs = list(range(batch_size))
        else:
            reqs = forward_batch.req_pool_indices.tolist()
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is not None:
            seq_lens = seq_lens_cpu.tolist()
        elif forward_batch.seq_lens.is_cpu:
            seq_lens = forward_batch.seq_lens.tolist()
        elif _is_npu_stream_capturing():
            seq_lens = [0] * batch_size
        else:
            seq_lens = forward_batch.seq_lens.tolist()

        raw_empty = not any(reqs)
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2():
            # The proposal position advances each step without changing the
            # scheduler's prefix. Use the actual query rows for all three modes.
            width = x.shape[0] // batch_size
            lens = [width] * batch_size
            lens_t = torch.full(
                (batch_size,), width, dtype=torch.int32, device=x.device
            )
            seq_lens_t = (forward_batch.positions[::width] + width).to(torch.int32)
            seq_lens_t = seq_lens_t.masked_fill(rp_t == 0, 0)
            seq_lens = seq_lens_t.tolist()
        else:
            lens = forward_batch.extend_seq_lens_cpu
            if lens is None:
                ext = forward_batch.extend_seq_lens
                if ext is not None and not ext.is_cpu and _is_npu_stream_capturing():
                    lens = [1] * batch_size
                else:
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

        is_prefill = mode.is_extend_without_speculative()
        is_cp = False
        full_lens = lens
        full_lens_t = lens_t
        if is_prefill:
            from sglang.srt.layers.cp.utils import is_cp_active

            if is_cp_active(forward_batch):
                from sglang.srt.layers.cp.interleave import (
                    interleave_rows_per_request,
                )
                from sglang.srt.runtime_context import get_parallel

                is_cp = True
                full_lens = lens
                full_lens_t = lens_t
                parallel = get_parallel()
                lens = interleave_rows_per_request(
                    lens, parallel.attn_cp_rank, parallel.attn_cp_size
                )
                lens_t = torch.tensor(lens, dtype=torch.int32, device=x.device)
        return _EagerBatch(
            rp_t=rp_t,
            seq_lens_t=seq_lens_t,
            batch_size=batch_size,
            reqs=reqs,
            seq_lens=seq_lens,
            lens=lens,
            lens_t=lens_t,
            is_decode=mode.is_decode(),
            is_prefill=is_prefill,
            raw_empty=raw_empty,
            is_cp=is_cp,
            full_lens=full_lens,
            full_lens_t=full_lens_t,
        )

    @staticmethod
    def _eager_project_raw_chunk(layer, x):
        """This chunk's normalised raw KV projection, ``[T_chunk, D]`` bf16.

        The fallback when the compressor does not emit the projection itself
        (``compressor_v2`` / ``eager``; ``tilelang`` returns it as ``kv_raw``).
        The prefill SFA concatenates it in front of ``raw_kv_ring`` so each of
        the chunk's queries can read its own raw window.
        """
        wkv, _ = layer.compressor.op_weights()
        raw_proj = torch.nn.functional.linear(
            x.to(wkv.dtype), wkv[layer.head_dim : 2 * layer.head_dim]
        )
        return layer.compressor.norm(raw_proj.to(torch.bfloat16))

    @staticmethod
    def _eager_compress(layer, x, pool, req_to_token, batch, fixed_meta=None):
        """One fused compressor call for the whole batch (TH layout).

        Writes the fp32 state rows and refreshes ``raw_kv_ring``.  Returns the
        tilelang launch's normalised chunk projection (``kv_raw``) when present,
        else ``None`` (``compressor_v2`` / ``eager``).
        """
        # Prefill: reuse the ghost-cleaned inputs / cycle table / row->slot
        # grid that ``update_prefill`` built once per forward.
        meta = fixed_meta or GlmCsaAttnBackend._prefill_metadata
        if fixed_meta is not None or (
            batch.is_prefill
            and meta is not None
            and meta.is_prefill
            and meta.bs == batch.batch_size
            and meta.T == x.shape[0]
            and getattr(meta, "pool_id", None) == id(pool)
        ):
            return GlmCsaAttnBackend.compress_and_scatter(
                layer,
                x,
                pool,
                req_to_token,
                meta.reqs,
                meta.cu_seqlens,
                meta.lens,
                meta.start_pos,
                meta.max_new,
                cycle_table=meta.cycle_table[: batch.batch_size],
                seqused_clean=meta.seqused_clean,
                start_pos_clean=meta.start_pos_clean,
                comp_meta=meta,
            )

        full_lens_t = batch.full_lens_t if batch.is_cp else batch.lens_t
        full_lens = batch.full_lens if batch.is_cp else batch.lens
        cu_seqlens = torch.zeros(
            batch.batch_size + 1, dtype=torch.int32, device=x.device
        )
        cu_seqlens[1:] = full_lens_t.cumsum(0)
        start_pos = batch.seq_lens_t - full_lens_t
        # ``ceil(length / ratio)`` is a safe upper bound for the number of
        # blocks a request can complete; it only needs the host-side ``lens``
        # list, so no device sync is required.  ``_row_to_slot`` masks the
        # extra columns out.
        max_new = max(
            (
                (length + layer.compress_ratio - 1) // layer.compress_ratio
                for length in full_lens
            ),
            default=0,
        )
        # ---- pre-capture warmup (all-empty batch) ---------------------------
        # ``_capture_one_stream`` runs the captured body twice *before*
        # ``torch.npu.graph()`` with the capture buffers zeroed, so every row
        # carries ``req_pool_indices == 0`` and no token at all.  The graph
        # metadata is only built inside ``with capture``, so this warmup falls
        # through to the eager path here (``_prefill_metadata`` does not
        # match).  Real requests never take pool row 0, and the compressor
        # kernels only count rows with ``seqused > 0`` as live, so the shared
        # 0 sink is harmless on its own.  The one thing that is *not* harmless
        # is the token count: the packed geometry must agree with ``x``,
        # otherwise the kernel rejects it as "invalid packed geometry".  Give
        # every row an empty span so nothing closes and no cache row is
        # written (all device ops, no host verdict needed).
        if batch.raw_empty and not _is_npu_stream_capturing():
            logger.info(
                "GLM-CSA: pre-capture warmup forward (empty seq_lens, rows=%d)"
                " -> empty spans, no closed blocks",
                x.shape[0],
            )
            zero_start = torch.zeros_like(start_pos)
            zero_used = torch.zeros_like(batch.lens_t)
            return GlmCsaAttnBackend.compress_and_scatter(
                layer,
                x,
                pool,
                req_to_token,
                batch.rp_t,
                cu_seqlens,
                zero_used,
                zero_start,
                max_new,
                seqused_clean=zero_used,
                start_pos_clean=zero_start,
            )
        return GlmCsaAttnBackend.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            batch.rp_t,
            cu_seqlens,
            full_lens_t,
            start_pos,
            max_new,
            is_decode=bool(batch.is_decode),
        )

    @staticmethod
    def _eager_index_meta(layer, pool, req_to_token, batch) -> "_EagerIndexMeta":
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
        # A target-verify batch is an extend-shaped run of draft tokens: it
        # needs the same per-request page tables (its history is the request's
        # pre-verify cache) as a prefill, so treat it as one here.
        extend_like = batch.is_prefill or batch.is_target_verify
        batched = (
            extend_like
            and key_view is not None
            and not layer.indexer.use_indexer_opentile()
        )
        batched_opentile = extend_like and layer.indexer.use_indexer_opentile()

        # Prefill reuses the per-request gathers ``update_prefill`` already did
        # (same req_to_token / reqs / seq_lens inputs, so the results match).
        # TARGET_VERIFY has no such metadata -- it walks the per-request fallback
        # below, which derives every block id from ``seq_lens``.
        glm_meta = GlmCsaAttnBackend._prefill_metadata
        # ``glm_meta.T`` is the global extend length, while ``batch.lens`` is
        # this CP rank's local row count, so match the CP metadata on its local
        # total instead of forcing every layer through the per-request rebuild.
        local_rows = sum(batch.lens)
        use_meta = (
            batch.is_prefill
            and glm_meta is not None
            and glm_meta.is_prefill
            and glm_meta.bs == batch.batch_size
            and (
                glm_meta.T == local_rows
                or (
                    batch.is_cp
                    and getattr(glm_meta, "sfa_total_real", None) == local_rows
                )
            )
            and getattr(glm_meta, "pool_id", None) == id(pool)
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
        #
        # When the metadata is absent or stale (``use_meta`` False -- e.g. a
        # chunked/continued prefill whose ``T`` no longer matches the
        # per-forward ts``bs``/``T``), build them here from the per-request page
        # tables already resolved above.  Returning ``None`` would drop the
        # MXFP8 branch and hand the uint8 132B-row cache to the bf16
        # ``lightning_indexer``, which rejects it (aclnnLightningIndexer 161002).
        block_table_real = None
        row_request = None
        if key_view is not None:
            if use_meta and glm_meta.block_table_real is not None:
                block_table_real = glm_meta.block_table_real
                row_request = (
                    glm_meta.sfa_req_indices
                    if batch.is_cp
                    else glm_meta.row_request[:offset]
                )
            elif indexer_p128_enabled() and real_reqs:
                # Ghost-dropped request order, right-padded with page 0 (a valid
                # page no ``visible`` ever reaches), matching the metadata path.
                real_pages_list = [pages[i] for i in real_reqs]
                block_table_real = torch.nn.utils.rnn.pad_sequence(
                    real_pages_list, batch_first=True, padding_value=0
                ).to(torch.int32)
                # Target-verify reaches this branch too (it is extend-shaped),
                # and it runs inside the captured verify graph.  Every entry then
                # carries the same ``dn`` rows, so build the row->request map
                # from constants only:
                #   * a ``torch.tensor([batch.lens[i] ...])`` would be a
                #     host->device copy (``aclrtMemcpy`` 107030 / "operation not
                #     permitted when a stream is capturing");
                #   * a tensor ``repeats`` would make ``repeat_interleave`` size
                #     its output from a device value, which torch_npu reads back
                #     with ``LocalScalarDenseNpu`` -- also a synchronising sync
                #     ACL rejects mid-capture (107027 "stream is captured").
                # The scalar ``repeats`` form (``update`` uses it) has a
                # host-computable output shape and stays capture-safe.
                real_lens = [batch.lens[i] for i in real_reqs]
                width = int(real_lens[0]) if real_lens else 1
                if len(set(real_lens)) <= 1:
                    row_request = torch.repeat_interleave(
                        torch.arange(
                            len(real_reqs), dtype=torch.int32, device=device
                        ),
                        width,
                    )[: offset]
                else:
                    row_request = torch.repeat_interleave(
                        torch.arange(
                            len(real_reqs), dtype=torch.int32, device=device
                        ),
                        torch.tensor(
                            real_lens, dtype=torch.int64, device=device
                        ),
                    )[: offset]

        if getattr(batch, "is_cp", False):
            # Use the global batch's bound even if the local query shard omits
            # an active request; the CP peers must issue identical broadcasts.
            assert glm_meta is not None and glm_meta.pool_id == id(pool)
            broadcast_rows = glm_meta.csa_broadcast_rows
        else:
            broadcast_rows = (
                glm_meta.csa_broadcast_rows
                if use_meta
                else pool.compressed_broadcast_rows(block_ids)
            )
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
            csa_broadcast_rows=broadcast_rows,
            indexer_buckets=(
                glm_meta.indexer_buckets if use_meta else None
            ),
            block_table_real=block_table_real,
            row_request=row_request,
        )

    @staticmethod
    def _eager_batched_indexer(layer, x, q_lora, positions, batch, meta):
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
            #
            # The dispatch must follow the *cache layout*, not just the env
            # switch: ``SGLANG_GLM_CSA_INDEXER_P128`` decides how the key cache
            # is stored, and with ``--kv-cache-dtype mxfp8`` it stays on (uint8
            # 132B rows) even when the env asks for the bf16 layout.  Selecting
            # ``mxfp8_mqa`` only by the env flag would hand a uint8 cache to the
            # bf16 ``lightning_indexer`` (aclnnLightningIndexer 161002: key
            # DT_UINT8 vs the required DT_BFLOAT16).  Gate on the cache dtype
            # too and fall through to ``forward_npu_batched`` when it is bf16.
            mx_key_cache = (
                meta.key_view is not None
                and meta.key_view.dtype == torch.uint8
            )
            if (
                indexer_p128_enabled()
                and mx_key_cache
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
                # A row-sliced view: v4 ``score_paged`` accepts a strided
                # ``block_table`` (``stride(1) == 1``, ``stride(0) >= cols``), so
                # the trim stays a zero-copy view -- no ``.contiguous()``.
                block_table = meta.block_table_real[:, :page_width]
                # The logits scratch rides on the per-forward metadata when one
                # exists.  A draft-extend batch builds no prefill metadata, so
                # fall back to the operator's own allocation instead of
                # dereferencing a stale object.
                indexer_meta = GlmCsaAttnBackend._prefill_metadata
                logits_out = (
                    GlmCsaAttnBackend._mxfp8_logits_out(
                        indexer_meta, block_table, total
                    )
                    if indexer_meta is not None
                    else None
                )
                # v7 routes a *uniform* q_per_req in [1, 8] to a decode kernel
                # (membound for Q<=2, computebound for Q>=3).  Draft extend is
                # exactly Q = draft_token_num (6), and used to be pinned to the
                # 8-query prefill kernel, which left all but one core idle at
                # bs=1.  Non-uniform batches keep the prefill kernel.
                real_count = len(meta.real_reqs)
                q_per_req = total // real_count if real_count else 0
                uniform_q = q_per_req > 0 and all(
                    batch.lens[i] == q_per_req for i in meta.real_reqs
                )
                # ``auto`` re-checks the full decode contract (storage size,
                # width) and degrades to prefill instead of raising.
                indexer_mode = (
                    "auto" if uniform_q and 1 <= q_per_req <= 8 else "prefill"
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
                    logits_out=logits_out,
                    mode=indexer_mode,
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
                glm_meta = GlmCsaAttnBackend._prefill_metadata
                if (
                    glm_meta is not None
                    and glm_meta.is_prefill
                    and glm_meta.bs == batch.batch_size
                    and glm_meta.T == sum(batch.lens)
                    and getattr(glm_meta, "pool_id", None) == id(get_token_to_kv_pool())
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

    @staticmethod
    def _eager_attention(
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
        history,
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
        # decode/verify build them inline in ``_decode_raw_idx``.
        glm_meta = GlmCsaAttnBackend._prefill_metadata if batch.is_prefill else None
        raw_index = None
        if (
            glm_meta is not None
            and glm_meta.is_prefill
            and glm_meta.bs == batch.batch_size
            and (
                glm_meta.T == q.shape[0]
                or (
                    batch.is_cp
                    and getattr(glm_meta, "sfa_total_real", None)
                    == sum(batch.lens)
                )
            )
            and getattr(glm_meta, "pool_id", None) == id(pool)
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
        #
        # Prefill reads ``raw_prefill`` from the per-forward ``_prefill_metadata``
        # (built by ``prepare_graph_metadata`` / ``_prepare_prefill_metadata``).
        # Decode does NOT: its raw window is the per-request ring, and each
        # query's dependency is computed inline by ``_decode_raw_idx`` inside the
        # loop below.  Requiring ``raw_prefill`` for decode made the eager path
        # depend on a *previous* prefill having populated the class-level
        # ``_prefill_metadata`` singleton; a decode that arrives without a
        # matching prior prefill (e.g. the eager decode of the first request, or
        # a batch whose ``bs`` / ``T`` differ) then raised here.  Keep the
        # prefill requirement, drop it for decode.
        #
        # TARGET_VERIFY reads its raw window from the per-request ring right
        # below (``raw_window_for_sfa``), exactly like decode, and derives its
        # window indices from ``tilelang_raw_idx``; it must not fall through to
        # the single-row decode ring.
        sfa_raw_windows = []
        sfa_comp_indices = []
        # TARGET_VERIFY runs ``dn`` draft tokens per request.  The SFA operator
        # is built around "one query row per batch entry": ``cu_seqlens`` gives
        # each entry's query count, ``raw_window`` is ``[num_entries, ring,
        # row]`` and ``raw_idx`` is indexed per query row.  Handing it a
        # request with ``dn`` rows while passing one ring slab per *request*
        # left the operator reading a single slab for all ``dn`` rows and it
        # produced zeros.  Splitting a verify request into ``dn`` one-row
        # entries keeps every slab/index pair aligned (each draft token reads
        # the same ring with its own ``(window_start + j) % ring`` lanes), so
        # verify takes the fused SFA path exactly like decode.
        use_paged_sfa = pool.sfa_block_size() > 1
        verify_rows = use_sfa and batch.is_target_verify
        if use_sfa:
            real_reqs = meta.real_reqs

            def _req_sfa_table(req_i: int) -> torch.Tensor:
                if not use_paged_sfa:
                    return meta.block_ids[req_i]
                pages_i = meta.pages[req_i]
                if pages_i is not None:
                    return pages_i
                return pool.csa_block_table(
                    meta.comp_slots[req_i],
                    check_align=True,
                    block_ids=meta.block_ids[req_i],
                )

            if verify_rows:
                sfa_lens = []
                sfa_block_tables = []
                for req_i in real_reqs:
                    req_table = _req_sfa_table(req_i)
                    for _ in range(int(batch.lens[req_i])):
                        sfa_lens.append(1)
                        sfa_block_tables.append(req_table)
            else:
                sfa_lens = [batch.lens[i] for i in real_reqs]
                sfa_block_tables = [_req_sfa_table(i) for i in real_reqs]
            if batch.is_prefill:
                if raw_index is None:
                    raise RuntimeError(
                        "GLM-CSA prefill SFA needs the per-request raw-window "
                        "indices; prepare_graph_metadata must have built them "
                        "(raw_prefill)."
                    )
                sfa_raw_indices = [raw_index[i].raw_idx for i in real_reqs]
            elif verify_rows:
                # Filled per query row in the loop below.
                sfa_raw_indices = [None] * sum(sfa_lens)
            else:
                # Decode / TARGET_VERIFY: filled in the loop below.
                sfa_raw_indices = [None] * len(real_reqs)
        else:
            sfa_lens = []
            sfa_block_tables = []
            sfa_raw_indices = []
        sfa_k = 0

        # CP ranks may have no local queries for a request. Its full chunk
        # still advances the offset in the gathered projection.
        chunk_start = 0
        for req_i, (rp, total_len, length) in enumerate(
            zip(batch.reqs, batch.seq_lens, batch.lens)
        ):
            chunk_len = batch.full_lens[req_i] if batch.is_cp else length
            req_chunk_start = chunk_start
            chunk_start += chunk_len
            if length == 0 or total_len == 0:
                continue
            # ``req_offsets`` is the layer-independent row offset that
            # ``_eager_index_meta`` already computed; no per-layer accumulation.
            offset = meta.req_offsets[req_i]
            end = offset + length
            prefix_len = total_len - (
                batch.full_lens[req_i] if batch.is_cp else length
            )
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

            # Raw window.  Chunked prefill hands this request its own
            # ``[history(ring) ; chunk view]`` slab so a query inside the chunk
            # can read both the pre-chunk history (kept in the request's ring
            # slot) and its own p-2..p window from the chunk; decode reads the
            # ring alone.  ``raw_idx`` is slab-local (``-1`` past the causal cut).
            if batch.is_prefill:
                raw_kv = _prefill_raw_slab(
                    history[req_i],
                    raw_chunk[req_chunk_start : req_chunk_start + chunk_len],
                    prefix_len,
                )
                raw_idx = None if raw_index is None else raw_index[req_i].raw_idx
            else:
                # Decode AND target-verify read the raw window from the
                # per-request ``raw_kv_ring``: the compressor (tilelang decode
                # kernel / compressor_v2's ``_refresh_raw_kv_ring_from_state``)
                # has just written this batch's newest ``ring_size`` rows there,
                # and both backends address them the same way.  Verify runs
                # ``dn`` draft tokens per request, so the indices are computed
                # from the whole ``pos_i`` span -- every draft token gets its
                # own ``(window_start + j) % ring_size`` window.
                raw_kv = GlmCsaAttnBackend.raw_window_for_sfa(
                    layer, pool, batch.batch_size
                )[req_i]
                raw_idx = GlmCsaAttnBackend._decode_raw_idx(layer, pool, pos_i)
                if (
                    os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG")
                    and batch.is_target_verify
                    and layer.layer_id == 3
                ):
                    import datetime as _dt
                    rk = raw_kv
                    # uint8 packed rows: sum over each ring row tells zero vs live.
                    row_sum = rk.reshape(rk.shape[0], -1).sum(dim=1).tolist()
                    nonzero = [
                        int((rk[i] != 0).any()) for i in range(rk.shape[0])
                    ]
                    with open("/tmp/csa_ring.log", "a") as _f:
                        _f.write(
                            f"{_dt.datetime.now().isoformat()} "
                            f"impl={_compressor_impl()} L{layer.layer_id} "
                            f"ring={rk.shape[0]} pos={pos_i.tolist()} "
                            f"raw_idx={raw_idx.tolist()} "
                            f"row_nonzero={nonzero} "
                            f"row_sum={row_sum}\n"
                        )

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
                        # v7: Q=1/2 -> decode_membound, Q=3..8 ->
                        # decode_computebound, otherwise prefill.  This
                        # per-request fallback serves eager decode (Q=1) and
                        # draft-extend / verify (Q=dn) as well as prefill.
                        mode="auto",
                    )
                    comp_idx_has_raw_offset = False
                    # Block ids are already request-relative, so the attention
                    # loop must treat them as local (no raw-window offset).
                    idx_is_local[req_i] = True
                elif (
                    idx_comp is None
                    and meta.key_view is not None
                    and meta.key_view.dtype != torch.uint8
                    and nblk > 0
                    and meta.pages[req_i] is not None
                ):
                    # Decode on the SFA path does not gather the eager comp rows
                    # (``idx_comp is None``), so ``layer.indexer`` would hit its
                    # ``kv_compressed is None`` early-return and hand attention an
                    # all ``-1`` index -- silently dropping the whole compressed
                    # history from a decode forward, while target-verify (which
                    # ranks through ``forward_npu_batched``) still uses it.  Rank
                    # this request's compressed blocks straight from the key
                    # cache with the fused bf16 ``lightning_indexer``, exactly
                    # like the DCP branch above; its ids are request-relative, so
                    # no raw-window offset is applied.
                    comp_idx = layer.indexer.forward_npu(
                        x=x[offset:end],
                        qr=q_lora[offset:end],
                        positions=pos_i,
                        key_view=meta.key_view,
                        block_table=meta.pages[req_i].view(1, -1),
                        num_blocks=nblk,
                        ratio=layer.compress_ratio,
                    )
                    comp_idx_has_raw_offset = False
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

            if os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG") and batch.is_target_verify:
                import datetime as _dt
                with open("/tmp/csa_verify_raw.log", "a") as _f:
                    _f.write(
                        f"{_dt.datetime.now().isoformat()} L{layer.layer_id} "
                        f"req={req_i} ring={pool.csa_ring_size} nblk={nblk} "
                        f"raw_kv={tuple(raw_kv.shape)} {raw_kv.dtype} "
                        f"pos={pos_i.tolist()} raw_idx={raw_idx.tolist()} "
                        f"raw_off={comp_idx_has_raw_offset} "
                        f"comp={tuple(comp_idx.shape) if comp_idx is not None else None} "
                        f"c0={comp_idx[0].tolist() if comp_idx is not None and comp_idx.numel() else None} "
                        f"idx_local={idx_is_local[req_i]}\n"
                    )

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
                if verify_rows:
                    # One SFA entry per draft token: the same ring slab and the
                    # same block table, with that token's own ``raw_idx`` row.
                    # ``comp_idx`` rows are per query token already, so slice
                    # the matching row instead of duplicating the whole tensor.
                    comp_i_local = (
                        comp_idx
                        if idx_is_local[req_i]
                        else torch.where(
                            comp_idx >= 0,
                            comp_idx - raw_kv.shape[0],
                            comp_idx,
                        )
                    )
                    for r in range(length):
                        sfa_raw_windows.append(raw_kv)
                        sfa_raw_indices[sfa_k] = raw_idx[r : r + 1]
                        sfa_comp_indices.append(comp_i_local[r : r + 1])
                        sfa_k += 1
                    continue
                sfa_raw_windows.append(raw_kv)
                # ``sfa_lens`` / ``sfa_block_tables`` are prebuilt from the
                # metadata; only the layer-dependent pieces are appended here.
                sfa_raw_indices[sfa_k] = raw_idx
                sfa_k += 1
                if idx_is_local[req_i]:
                    # Local block ids already; no raw-window offset to undo.
                    sfa_comp_indices.append(comp_idx)
                else:
                    # ``layer.indexer`` offsets its compressed ids by this
                    # request's slab row count, so undo exactly that offset.
                    raw_off = raw_kv.shape[0]
                    sfa_comp_indices.append(
                        torch.where(comp_idx >= 0, comp_idx - raw_off, comp_idx)
                    )
            else:
                # Eager ``attend`` is the bf16 reference path.  ``raw_kv`` is
                # bf16 here (the raw ring is never packed) and ``get_csa_comp``
                # already returns bf16, so both sides match with no conversion.
                if idx_is_local[req_i]:
                    comp_idx = torch.where(
                        comp_idx >= 0, comp_idx + raw_kv.shape[0], comp_idx
                    )
                topk = torch.cat([raw_idx, comp_idx], dim=1)
                kv_for_attn = (
                    raw_kv if comp is None else torch.cat([raw_kv, comp], dim=0)
                )
                out[offset:end] = GlmCsaAttnBackend.attend(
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
                    # Metadata SFA tensors describe the local rows.  Under CP
                    # the full-sequence version must not serve a local q.
                    and sum(sfa_lens)
                    == getattr(glm_meta, "sfa_total_real", sum(sfa_lens))
                )
                else None
            )
            sfa_raw_idx_t = None
            if sfa_meta is not None:
                sfa_raw_idx_t = (
                    sfa_meta.sfa_raw_idx_flat
                    if pool.csa_kv_mxfp8
                    else sfa_meta.sfa_raw_idx_local
                )
                if (
                    sfa_raw_idx_t is None
                    or sfa_raw_idx_t.shape[0] != sum(sfa_lens)
                ):
                    sfa_raw_idx_t = None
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
                decode=batch.is_decode or batch.is_target_verify,
                lens_t=None if sfa_meta is None else sfa_meta.sfa_lens_t,
                cu_seqlens=(
                    None if sfa_meta is None else sfa_meta.sfa_cu_seqlens
                ),
                req_indices=(
                    None if sfa_meta is None else sfa_meta.sfa_req_indices
                ),
                # Layer-independent index tensors built once in
                # ``update_prefill``: the packed-MX prefill path uses the global
                # flat raw_idx (the operator takes a flat 2-D window), the bf16
                # path the request-local one.  The raw window is bf16 in both.
                raw_idx_t=sfa_raw_idx_t,
                blk_table_t=(
                    None if sfa_meta is None else sfa_meta.sfa_block_table
                ),
                raw_idx_global=bool(
                    pool.csa_kv_mxfp8 and sfa_raw_idx_t is not None
                ),
                bufs=None if sfa_meta is None else sfa_meta.sfa_bufs,
            )
            if os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG") and batch.is_target_verify:
                import datetime as _dt

                with open("/tmp/csa_sfaout.log", "a") as _f:
                    try:
                        _o = sfa_out.float()
                        _abs = _o.abs()
                        _f.write(
                            f"{_dt.datetime.now().isoformat()} pid={os.getpid()} "
                            f"L{layer.layer_id} impl={_compressor_impl()} "
                            f"out={tuple(sfa_out.shape)} "
                            f"absmax={float(_abs.max()):.6g} "
                            f"absmean={float(_abs.mean()):.6g} "
                            f"nz={int((_o != 0).sum())}/{_o.numel()} "
                            f"lens={sfa_lens} "
                            f"raw_windows={len(sfa_raw_windows)} "
                            f"raw_idx0={None if sfa_raw_indices[0] is None else sfa_raw_indices[0].tolist()} "
                            f"comp_idx0={None if not sfa_comp_indices else sfa_comp_indices[0].tolist()}\n"
                        )
                    except Exception as _e:  # noqa: BLE001
                        _f.write(f"ERR {_e}\n")
            if has_ghost:
                out[: meta.total_real] = sfa_out
            else:
                out = sfa_out
        return out

    # ------------------------------------------------------------------
    # dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def track_csa_rings_after_replay(forward_batch, pool: "GlmCsaTokenToKVPool") -> None:
        """Publish every CSA layer's ring for a forward that ran as a graph replay.

        A decode runs inside a captured graph, so ``track_csa_ring_for_layer_id``
        cannot run
        per layer there -- the copy has dynamic shapes and host reads.  The
        runner calls this once, after the replay, while the rings hold the
        forward's final content.
        """
        if not hasattr(pool, "csa_ring_size"):
            return
        slots = getattr(pool, "_decode_raw_slots", None)
        if slots is not None:
            n = slots.numel()
            if n:
                pool.csa_ring_pool.raw_state.index_copy_(
                    1, slots, pool.csa_raw_batch[:, :n]
                )
            pool._decode_raw_slots = None
        track = getattr(forward_batch, "mamba_track_indices", None)
        mask = getattr(forward_batch, "mamba_track_mask", None)
        if track is None or mask is None or track.numel() == 0:
            return
        if not bool(mask.to(torch.bool).any()):
            return
        for layer_id in pool.csa_layer_ids():
            GlmCsaAttnBackend.track_csa_ring_for_layer_id(
                layer_id, forward_batch, pool
            )

    @staticmethod
    def track_csa_ring_for_layer_id(
        layer_id: int, forward_batch, pool: "GlmCsaTokenToKVPool"
    ) -> None:
        """Publish one CSA layer's ring into each tracked request's checkpoint slot.

        The state checkpoint machinery snapshots a KDA layer's conv/SSM state at
        a chunk boundary; a CSA layer's ring is state too, but it lives beside
        the state pool as a slot sibling, which those kernels do not write. This
        copies the whole ring window -- all the ring ever holds -- from the
        request's slot into the ping-pong slot the tree keeps for that depth, so
        a later prefix hit restores it with everything else.

        ``mamba_track_indices`` and the ring's slots come out of the same state
        allocator, so the two are directly comparable and need no translation.
        """
        track = getattr(forward_batch, "mamba_track_indices", None)
        mask = getattr(forward_batch, "mamba_track_mask", None)
        if track is None or mask is None or track.numel() == 0:
            return
        cached = getattr(forward_batch, "_csa_track_rows", None)
        if cached is not None:
            # Resolved once per forward by ``update_prefill``.  Reusing it
            # keeps the per-layer publish free of the mask gathers and the
            # dynamic-shape host reads (``bool(...any())``) that stalled the
            # stream between SFA and the output projection.
            src_rows = cached[1]
            if src_rows is None or src_rows.numel() == 0:
                return
            dst_rows = cached[2]
        else:
            # Some extend batches skip ``init_forward_metadata``, so resolve
            # the rows here once and cache them on the batch -- a mask-shaped
            # gather would read its output shape back to the host per layer.
            rows = forward_batch.req_pool_indices
            n = min(
                int(rows.shape[0]), int(track.shape[0]), int(mask.shape[0])
            )
            if n == 0:
                return
            m = mask[:n].to(torch.bool)
            dst_raw = track[:n].to(torch.int64)
            valid = m & (dst_raw > 0)
            src = _csa_state_slots(rows[:n]).to(torch.int64)
            # Slot 0 is the request table's reserved row and the ping-pong
            # mapping's "no slot" value, so a zero destination is replaced by
            # the request's own slot (a no-op copy).
            dst = torch.where(valid, dst_raw, src)
            ring = pool.csa_ring_size
            off = torch.arange(ring, device=src.device)
            src_rows = (src.reshape(-1, 1) * ring + off[None, :]).reshape(-1)
            dst_rows = (dst.reshape(-1, 1) * ring + off[None, :]).reshape(-1)
            try:
                forward_batch._csa_track_rows = (pool, src_rows, dst_rows)
            except Exception:  # noqa: BLE001 - batch may forbid attributes
                pass
        i = pool.csa_index(layer_id)
        ring_pool = pool.csa_ring_pool
        raw = None
        if ring_pool is not None and ring_pool.raw_state is not None:
            raw = ring_pool.raw_state[ring_pool.layer_map[layer_id]].reshape(
                -1, ring_pool.raw_width
            )
        pool.csa_state[i][dst_rows] = pool.csa_state[i][src_rows]
        pool.csa_idx_state[i][dst_rows] = pool.csa_idx_state[i][src_rows]
        # The raw window rides on the same slot, so it is checkpointed here too;
        # a depth that restored only the two fp32 halves would come back with
        # the SFA window still holding an earlier occupant's tokens.
        if raw is not None:
            raw[dst_rows] = raw[src_rows]

    @staticmethod
    def forward(
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
        *,
        defer_ghost: bool = False,
        projected_q: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Dispatch to the graph-safe or eager path.

        Returns ``[T, n_local_heads, head_dim]`` (the model layer runs the
        output projection on the result).
        """
        try:
            return GlmCsaAttnBackend._forward_impl(
                layer, q, x, q_lora, positions, forward_batch, pool,
                defer_ghost=defer_ghost, projected_q=projected_q,
            )
        except BaseException:
            import os as _os
            if _os.environ.get("SGLANG_GLM_CSA_DEBUG_FORWARD"):
                import datetime, traceback
                with open("/tmp/csa_forward_exc.log", "a") as _f:
                    _f.write(
                        f"{datetime.datetime.now().isoformat()} pid={_os.getpid()} "
                        f"mode={forward_batch.forward_mode} bs={forward_batch.batch_size}\n"
                        + traceback.format_exc() + "\n"
                    )
            raise

    @staticmethod
    def _forward_impl(
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
        *,
        defer_ghost: bool = False,
        projected_q: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dcp_decode = _dcp_decode_enabled(forward_batch)
        # DCP decode only runs on the fused SFA op (it needs the sink-free
        # partial + LSE), so its gate is ``sfa_dcp_ready()`` — the same
        # predicate ``prepare_graph_metadata`` uses, keeping the metadata ready
        # whenever a DCP graph path is taken.
        if dcp_decode and not sfa_dcp_ready():
            require_sfa_dcp("decode")
        if os.environ.get("SGLANG_GLM_CSA_DEBUG_FORWARD"):
            try:
                _cap = torch.npu.is_current_stream_capturing()
            except Exception:
                _cap = None
            logger.warning(
                "GLM-CSA route: mode=%s bs=%s can_graph=%s sfa=%s dcp=%s "
                "impl=%s capturing=%s",
                forward_batch.forward_mode,
                getattr(forward_batch, "batch_size", None),
                getattr(forward_batch, "can_run_decode_cuda_graph", False),
                sfa_available(), dcp_decode, _compressor_impl(), _cap,
            )
        # Fixed-width tensor kernels also serve the first eager verify and
        # eager teacher/proposal steps. Capture still requires a fused writer.
        if (graph_decode_available(int(q.shape[1])) or dcp_decode) and (
            _compressor_is_graph_safe() or not get_is_capture_mode()
        ):
            if (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            ):
                out = GlmCsaAttnBackend.forward_graph(
                    layer, q, x, q_lora, positions, forward_batch, pool,
                    defer_ghost=defer_ghost, projected_q=projected_q,
                    dcp_decode=dcp_decode,
                )
            elif (
                forward_batch.forward_mode.is_draft_extend_v2()
                and not get_parallel().dcp_enabled
            ):
                # MTP draft extend reuses the device-only graph path.
                out = GlmCsaAttnBackend.forward_graph(
                    layer, q, x, q_lora, positions, forward_batch, pool,
                    dcp_decode=False, projected_q=projected_q,
                )
            else:
                out = GlmCsaAttnBackend.forward_eager(
                    layer, q, x, q_lora, positions, forward_batch, pool,
                    dcp_decode=dcp_decode,
                )
        else:
            out = GlmCsaAttnBackend.forward_eager(
                layer, q, x, q_lora, positions, forward_batch, pool,
                dcp_decode=dcp_decode,
            )
        # The ring is a slot sibling of the state pool, which the checkpoint
        # kernels do not snapshot.  The publish is issued by the model layer
        # *after* the output projection (``GlmCsaAttention._publish_csa_ring``)
        # so its copies overlap ``wv_fused_kernel`` instead of sitting between
        # SFA and the projection.  Decode runs inside a captured graph and is
        # published by ``track_csa_rings_after_replay`` instead.
        return out


# CSA layers call the static compute methods directly on the class:
#   GlmCsaAttnBackend.forward(layer, q, x, q_lora, positions, forward_batch, pool)
# The framework creates a wrapper instance via attn_backend_wrapper for the
# metadata lifecycle; no module-level singleton is needed.
