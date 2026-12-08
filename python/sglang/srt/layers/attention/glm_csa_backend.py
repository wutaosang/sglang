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
from typing import Dict, Optional, Tuple

import torch

from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.models.glm_csa_dcp_remap import mask_empty_partial
from sglang.srt.models.glm_csa_sfa import (
    dcp_merge_sfa,
    localize_dcp_comp_indices,
    require_sfa_dcp,
    run_sfa,
    sfa_available,
    sfa_dcp_ready,
    sfa_decode_op,
    sfa_partial_op,
    sfa_prefill_available,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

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


# ---------------------------------------------------------------------------
# per-forward graph metadata (shared by every CSA layer)
# ---------------------------------------------------------------------------
class GlmCsaGraphMetadata:
    """Per-(B, dn) static buffers shared by every CSA layer's graph path.

    Pre-allocated once (lazy, per (B, dn)) and updated in place each forward
    by :meth:`GlmCsaAttnBackend.prepare_graph_metadata`. Because the buffers are
    fixed-address and updated with ``copy_``, graph-captured tensor pointers
    stay valid across replays, and the layer-independent gathers (paged slot
    lookups, block-table builds, raw-window indices) run once per forward
    instead of once per CSA layer.

    Unified for decode (``dn = 1``) and target-verify (``dn = draft_n``): the
    graph path treats every query row as its own SFA "request", so all buffers
    are batched over ``T = B * dn`` and the only per-mode difference is the
    compressor's ``start_pos`` / ``max_new`` (also precomputed here).

    All buffers are batched and fixed-shape, so the whole update is
    graph-safe (no host sync, no dynamic shape).
    """

    def __init__(
        self,
        bs: int,
        dn: int,
        max_nblk: int,
        raw_width: int,
        ratio: int,
        device,
    ):
        self.bs = bs
        self.dn = dn
        self.T = bs * dn
        self.max_nblk = max_nblk
        self.raw_width = raw_width
        self.ratio = ratio
        # compressor metadata
        self.seq_lens = torch.empty(bs, dtype=torch.int32, device=device)
        self.reqs = torch.empty(bs, dtype=torch.int64, device=device)
        self.lens = torch.full((bs,), dn, dtype=torch.int32, device=device)
        # cu_seqlens = [0, dn, 2*dn, ..., B*dn] — constant for fixed dn
        self.cu_seqlens = torch.arange(
            0, (bs + 1) * dn, dn, dtype=torch.int32, device=device
        )
        self.start_pos = torch.empty(bs, dtype=torch.int32, device=device)
        self.max_new = (dn + ratio - 1) // ratio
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
        # compressed blocks (per request, fixed max_nblk)
        self.comp_slots = torch.empty(
            bs, max_nblk, dtype=torch.int64, device=device
        )
        self.block_table = None  # set in update (indexer key page table)
        self.block_table_q = None  # set in update (expand to T)
        # SFA's compressed block table: physical block ids (DCP: local shard).
        self.csa_block_table = None
        self.csa_block_table_q = None
        # SFA constants (fixed, set once)
        self.cu_seqlens_q = torch.arange(
            0, self.T + 1, dtype=torch.int32, device=device
        )
        self.req_indices = torch.arange(self.T, dtype=torch.int32, device=device)
        # ghost mask (per query row)
        self.ghost = torch.empty(self.T, 1, dtype=torch.bool, device=device)
        # fixed index buffers (constants, set once)
        self.j_raw = torch.arange(raw_width, dtype=torch.int32, device=device)
        self.b_idx = torch.arange(max_nblk, dtype=torch.int64, device=device)
        self.block_end = ((self.b_idx + 1) * ratio - 1).long()

    def update(
        self,
        forward_batch,
        req_to_token: torch.Tensor,
        positions: torch.Tensor,
        pool: "GlmCsaTokenToKVPool",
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
        # block_table: pool maps comp_slots to page indices [B, P].
        # Always assign: the tensor's memory is managed by the graph pool, so
        # the graph-recorded ops write to the same address during replay. A
        # ``copy_`` into a stale buffer would be a use-after-free after a graph
        # rebuild, so we never reuse the old tensor.
        self.block_table = pool.indexer_page_table(self.comp_slots)
        # expand to [T, P] (each request's pages repeated for its dn query rows)
        num_pages = self.block_table.shape[1]
        self.block_table_q = (
            self.block_table[:, None, :]
            .expand(bs, dn, num_pages)
            .reshape(T, num_pages)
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

    # ---- graph-metadata cache (shared by all CSA layers in this process) ----
    _graph_metadata_cache: Dict[Tuple[int, int], GlmCsaGraphMetadata] = {}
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

    def init_forward_metadata(self, forward_batch) -> None:
        """Eager entry point — delegate to inner, then CSA prep (graph-gated)."""
        inner = self._inner
        if inner is not None:
            inner.init_forward_metadata(forward_batch)
        self._prepare_csa_metadata(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch, in_capture: bool = False
    ) -> None:
        """Per-iter metadata prep (outside graph) — delegate to inner only.

        CSA's graph metadata is built inside the graph by
        :meth:`init_forward_metadata_in_graph` (it is graph-recordable device
        ops), so nothing CSA-specific runs here.  The inner backend's own
        out-graph metadata (e.g. ascend's host-side seq-len staging) still
        needs to run, so we delegate.
        """
        inner = self._inner
        if inner is not None:
            inner.init_forward_metadata_out_graph(
                forward_batch, in_capture=in_capture
            )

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
        self._prepare_csa_metadata(forward_batch)

    def _prepare_csa_metadata(self, forward_batch) -> None:
        """Build/refresh CSA graph metadata from ``forward_batch``.

        Uses ``forward_batch.positions`` (1D ``[T]``).  CSA's raw-window
        indexing is per-token (the three mrope dimensions share the same
        token position via ``expand``), so the 1D positions are correct even
        for mrope models — using ``mrope_positions`` (2D ``[3, T]``) would
        break the ``[T]``-shaped metadata buffers.

        No-op unless the graph path is taken (gated inside
        :meth:`prepare_graph_metadata`).
        """
        positions = forward_batch.positions
        # Defensive: some code paths hand a 2D (mrope) positions tensor; CSA
        # only needs the 1D token positions.
        if positions.dim() > 1:
            positions = positions.reshape(-1)
        type(self).prepare_graph_metadata(forward_batch, positions)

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
    def prepare_graph_metadata(cls, forward_batch, positions) -> None:
        """Build/refresh the per-forward CSA metadata shared by all CSA layers.

        Called from :meth:`init_forward_metadata_in_graph` (the framework's
        standard graph-recordable metadata prep, which runs inside
        ``with graph.capture()`` before the model's layer loop) and from
        :meth:`init_forward_metadata` (the eager entry point).  No-op unless
        the graph path will be taken. All device ops, no host sync — safe
        inside graph capture.

        ``positions`` is the same tensor the layers receive (already remapped
        for mrope if applicable), so the raw-window indices match the eager
        path.
        """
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
            get_parallel().dcp_enabled
            and forward_batch.forward_mode.is_decode()
        )
        if not (
            getattr(forward_batch, "can_run_decode_cuda_graph", False)
            and (sfa_available() or (dcp_decode and sfa_dcp_ready()))
            and _compressor_impl() == "compressor_v2"
        ):
            return
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return
        device = forward_batch.seq_lens.device
        ratio = cls._csa_ratio
        raw_width = cls._csa_raw_width
        req_to_token = get_req_to_token_pool().req_to_token
        max_nblk = min(
            req_to_token.shape[1] // ratio, cls._csa_max_nblk_cap
        )
        pool = get_token_to_kv_pool()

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
        meta = cls._graph_metadata_cache.get(key)
        if (
            meta is None
            or meta.max_nblk != max_nblk
            or meta.raw_width != raw_width
        ):
            meta = GlmCsaGraphMetadata(
                bs, dn, max_nblk, raw_width, ratio, device
            )
            cls._graph_metadata_cache[key] = meta
        meta.update(
            forward_batch, req_to_token, positions, pool, ratio, is_verify
        )

    @classmethod
    def get_graph_metadata(
        cls, bs: int, dn: int
    ) -> Optional[GlmCsaGraphMetadata]:
        return cls._graph_metadata_cache.get((bs, dn))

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
    ) -> None:
        """Run the fused compressor for main + indexer and scatter the rows.

        ``state_cache`` is the per-request ring buffer (``cache_mode=2``): the
        operator writes per-token projections into each request's ring, where
        the raw window reads them back within the ring's recent window.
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
        ghost = start_pos < 0
        seqused = torch.where(ghost, torch.zeros_like(seqused), seqused)
        start_pos = torch.where(ghost, torch.zeros_like(start_pos), start_pos)
        # cache_mode=2 (RING_BUFFER): the cycle table is simply the request
        # pool indices — one bank id per request.  The in-bank offset comes
        # from ``start_pos % ring_size`` inside the operator.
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
            seqused=seqused,
            start_pos=start_pos,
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
            seqused=seqused,
            start_pos=start_pos,
            coff=layer.indexer.compressor.coff,
            cache_mode=2,
        )
        idx_comp = layer.indexer.compressor.norm(idx_comp)

        row_to_slot = GlmCsaAttnBackend._row_to_slot(
            layer,
            req_to_token,
            rp,
            start_pos,
            seqused,
            max_new_blocks,
            comp.shape[0],
        )
        GlmCsaAttnBackend._scatter_comp(layer, pool, comp, idx_comp, row_to_slot)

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

        offset = 0
        for i in range(len(seqused)):
            n = int(seqused[i])
            sp = int(start_pos[i])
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
        row_to_slot: torch.Tensor,
    ) -> None:
        ratio = layer.compress_ratio
        i = pool.csa_index(layer.layer_id)
        valid = row_to_slot >= 0
        block = row_to_slot // ratio
        # Under DCP each rank stores only its page-interleaved share; non-owned
        # rows are routed to the dummy row so they never overwrite a live block.
        owned = valid & pool.csa_block_is_local(block)
        dummy = pool.csa_comp_kv[i].shape[0] - 1
        local = torch.where(
            owned, pool.csa_block_to_local(block), torch.full_like(block, dummy)
        )
        # The operator leaves non-completed / padding rows uninitialised, so
        # mask them explicitly instead of multiplying: ``NaN * 0`` is still NaN.
        pool.csa_comp_kv[i].index_put_(
            (local,), torch.where(owned[:, None], comp, torch.zeros_like(comp))
        )
        # The indexer key cache is full; write every completed block at its
        # global id.
        dummy_g = pool.csa_idx_comp_kv[i].shape[0] - 1
        global_i = torch.where(
            valid, block, torch.full_like(block, dummy_g)
        )
        pool.csa_idx_comp_kv[i].index_put_(
            (global_i,),
            torch.where(valid[:, None], idx_comp, torch.zeros_like(idx_comp)),
        )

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
        meta = GlmCsaAttnBackend.get_graph_metadata(B, dn)
        if meta is None:
            max_nblk_cap = int(
                os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
            )
            meta = GlmCsaGraphMetadata(
                B,
                dn,
                min(req_to_token.shape[1] // ratio, max_nblk_cap),
                layer.raw_width,
                ratio,
                device,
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
        #    Metadata (cu_seqlens / lens / start_pos / reqs / max_new) shared.
        # ------------------------------------------------------------------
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
        )

        # ------------------------------------------------------------------
        # 2. Raw window gather (layer-dependent: reads this layer's raw
        #    cache). The slot ids / validity / local indices are shared.
        # ------------------------------------------------------------------
        raw_width = meta.raw_width
        raw_kv_full = pool.get_csa_raw_by_pos(
            layer.layer_id,
            meta.reqs_q[:, None].expand(T, raw_width),
            meta.raw_abs,
            meta.raw_valid,
        )                                                          # [T, W, 2*coff*D]
        raw_kv = layer.compressor.raw_window(raw_kv_full)          # [T, W, D]

        # ------------------------------------------------------------------
        # 3. Indexer (layer-dependent: reads this layer's key_view). The
        #    block table (page-indexed, expanded to T) is shared.  The indexer
        #    key cache is full under DCP (only the SFA comp cache is sharded),
        #    so every path ranks the whole compressed history and returns
        #    global block ids.
        # ------------------------------------------------------------------
        comp_idx = layer.indexer.forward_npu(
            x=x,
            qr=q_lora,
            positions=positions,
            key_view=pool.indexer_key_view(layer.layer_id),
            block_table=meta.block_table_q,
            num_blocks=meta.max_nblk,
            ratio=ratio,
        ).to(torch.int32)                                          # [T, K]

        # ------------------------------------------------------------------
        # 4. SFA fused operator (layer-dependent: attention compute +
        #    this layer's comp_cache). Shared: cu_seqlens_q / req_indices /
        #    block_table_q / raw_idx.
        # ------------------------------------------------------------------
        if dcp_decode:
            out = GlmCsaAttnBackend._dcp_decode_graph_attention(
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
            )                                                      # [T,H,D]

        # Zero DP-padded ghost requests (seq_len == 0) without host sync.
        out = torch.where(meta.ghost.unsqueeze(-1), torch.zeros_like(out), out)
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
        # into ``block_table`` (the compacted local shard).
        bpp = pool.csa_page_size // layer.compress_ratio
        ci = comp_idx.to(torch.long)
        keep = (ci >= 0) & ((ci // bpp) % dcp_size == dcp_rank)
        first_local = block_table[:, :1].to(torch.long)
        local_phys = pool.csa_block_to_local(ci.clamp(min=0))
        comp_idx_local = torch.where(
            keep,
            local_phys - first_local,
            torch.full_like(ci, -1),
        ).to(torch.int32)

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

        Returns ``[T, n_local_heads, head_dim]`` (before the output
        projection, which the model layer runs).
        """
        req_to_token = get_req_to_token_pool().req_to_token
        # Build the compressor metadata on device from the tensors the batch
        # already carries.  This path runs once per layer, so doing the
        # ``cumsum`` / ``start_pos`` arithmetic on device avoids a per-layer
        # host-side python loop plus an H2D copy of the result.
        rp_t = forward_batch.req_pool_indices.to(torch.int64)
        seq_lens_t = forward_batch.seq_lens.to(torch.int32)
        batch_size = rp_t.shape[0]

        # Host mirrors for the per-request loop below.  Prefer the CPU copies
        # the scheduler maintains so this is a plain host read (no D2H); only
        # fall back to ``.tolist()`` when a mirror is absent.
        rp_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
        reqs = (
            rp_cpu.tolist()
            if rp_cpu is not None
            else forward_batch.req_pool_indices.tolist()
        )
        seq_lens_cpu = forward_batch.seq_lens_cpu
        seq_lens = (
            [int(v) for v in seq_lens_cpu]
            if seq_lens_cpu is not None
            else forward_batch.seq_lens.tolist()
        )

        if forward_batch.forward_mode.is_decode():
            lens = [1] * batch_size
            lens_t = torch.ones(batch_size, dtype=torch.int32, device=x.device)
        elif forward_batch.forward_mode.is_target_verify():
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

        forward_mode = forward_batch.forward_mode
        is_decode = forward_mode.is_decode()
        # Chunked prefill (MIXED) shares the extend row layout.  TARGET_VERIFY
        # also reports ``is_extend()`` but has its own graph/eager handling, so
        # exclude it here.
        is_prefill = forward_mode.is_extend() and not forward_mode.is_target_verify()
        dcp_enabled = get_parallel().dcp_enabled

        # Prefill raw window is built from this chunk's own ``wkv`` projection:
        # the per-request ring keeps only ``ring_size`` rows, so a chunk longer
        # than the ring would overwrite the rows earlier queries still read.
        # Snapshot the ring first for the prefix tail the first queries need.
        raw_chunk = None
        ring_raw = None
        if is_prefill:
            wkv, _ = layer.compressor.op_weights()
            raw_proj = torch.nn.functional.linear(
                x.to(wkv.dtype), wkv[layer.head_dim : 2 * layer.head_dim]
            )
            raw_chunk = layer.compressor.norm(raw_proj.to(torch.bfloat16))
            ring_state = pool.get_csa_state_view(layer.layer_id)
            ring_raw = layer.compressor.raw_window(ring_state[rp_t])

        # One fused compressor call for the whole batch (TH layout).  It writes
        # the fp32 state rows that the raw window below and the next forward's
        # prefix reuse read back.
        cu_seqlens = torch.zeros(
            batch_size + 1, dtype=torch.int32, device=x.device
        )
        cu_seqlens[1:] = lens_t.cumsum(0)
        seqused = lens_t
        start_pos = seq_lens_t - lens_t
        # ``ceil(length / ratio)`` is a safe upper bound for the number of
        # blocks a request can complete; it only needs the host-side ``lens``
        # list, so no device sync is required.  ``_row_to_slot`` masks the
        # extra columns out.
        max_new = max(
            (
                (length + layer.compress_ratio - 1) // layer.compress_ratio
                for length in lens
            ),
            default=0,
        )
        GlmCsaAttnBackend.compress_and_scatter(
            layer,
            x,
            pool,
            req_to_token,
            rp_t,
            cu_seqlens,
            seqused,
            start_pos,
            max_new,
        )

        # SFA has a separate variable-length prefill operator; use it for
        # extend / chunked-prefill only when explicitly opted in.  Under DCP
        # the SFA comp cache is sharded, so the prefill operator would only see
        # this rank's slice; prefill instead uses the eager path over the
        # gathered full comp history.
        use_sfa = (sfa_available() and is_decode) or (
            sfa_prefill_available() and is_prefill and not dcp_enabled
        )
        sfa_raw_windows = []
        sfa_block_tables = []
        sfa_raw_indices = []
        sfa_comp_indices = []
        sfa_lens = []
        # Zero-init only when DP attention padded the batch with ghost rows
        # (seq_len == 0) that the per-request loop below never writes.  Those
        # rows flow into wo_b's attn_tp all-reduce and the MoE a2a, where a
        # NaN/Inf would escape the row boundary and could poison collective
        # communication.  Zeros keep them inert; without ghosts ``empty_like``
        # avoids a full-buffer memset that the loop would overwrite anyway.
        has_ghost = any(
            length == 0 or total_len == 0
            for total_len, length in zip(seq_lens, lens)
        ) or sum(lens) != q.shape[0]
        out = torch.zeros_like(q) if has_ghost else torch.empty_like(q)
        offset = 0
        # The operator's ``PA_BSND`` view of this layer's compressed indexer
        # keys; a pure reshape of the pool buffer, shared by every request.
        indexer_key_view = (
            pool.indexer_key_view(layer.layer_id)
            if layer.indexer.use_npu_indexer()
            else None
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
        # Per-request compressed block ids, indexed directly at each block's
        # last token (``(b+1)*ratio-1``) instead of gathering the whole
        # ``req_to_token`` row.  ``comp_slots`` are the physical block-end
        # slots; ``block_ids`` is the SFA compressed block id (slot // ratio)
        # and ``pages`` the indexer operator's key page table.
        req_comp_slots = [None] * batch_size
        req_block_ids = [None] * batch_size
        req_pages = [None] * batch_size
        req_nblk = [0] * batch_size
        for req_i, (rp, total_len, length) in enumerate(zip(reqs, seq_lens, lens)):
            if length == 0 or total_len == 0:
                continue
            nblk = total_len // layer.compress_ratio
            req_nblk[req_i] = nblk
            if nblk > 0:
                b = torch.arange(nblk, device=x.device)
                block_end = ((b + 1) * layer.compress_ratio - 1).long()
                # 1-D gather instead of ``req_to_token[rp, block_end]``: the
                # scalar rp broadcast against [nblk] forces aclnn Index onto
                # its AI CPU kernel.
                ctx = req_to_token.shape[1]
                lin = int(rp) * ctx + block_end
                comp_slots = req_to_token.view(-1).gather(0, lin).to(torch.long)
                req_comp_slots[req_i] = comp_slots
                req_block_ids[req_i] = (comp_slots // layer.compress_ratio).to(
                    torch.int32
                )
                req_pages[req_i] = pool.indexer_page_table(
                    comp_slots, check_align=True
                )
            else:
                req_comp_slots[req_i] = torch.empty(
                    0, dtype=torch.long, device=x.device
                )
                req_block_ids[req_i] = torch.empty(
                    0, dtype=torch.int32, device=x.device
                )
                req_pages[req_i] = torch.empty(
                    0, dtype=torch.int32, device=x.device
                )

        # Prefill under DCP runs replicated compute over the whole compressed
        # history, but the SFA comp cache holds only this rank's shard.  Gather
        # the full comp rows once for the batch (one all-reduce) and split them
        # back per request.  The indexer key cache is full in phase 1, so it
        # needs no gather.
        gathered_comp = [None] * batch_size
        if dcp_enabled and is_prefill:
            parallel = get_parallel()
            nonempty = [
                (req_i, s)
                for req_i, s in enumerate(req_comp_slots)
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

        # Prefill: project the indexer query/weights once for the whole batch
        # and rank every request's compressed history in a single fused call.
        # Decode/verify and the eager/opentile indexers keep the per-request
        # call below.
        batched_indexer = (
            is_prefill
            and indexer_key_view is not None
            and not layer.indexer.use_indexer_o()
        )
        comp_idx_all = None
        if batched_indexer:
            real_pages = []
            real_counts = []
            real_lens = []
            for req_i, (total_len, length) in enumerate(zip(seq_lens, lens)):
                if length == 0 or total_len == 0:
                    continue
                real_pages.append(req_pages[req_i])
                real_counts.append(req_nblk[req_i])
                real_lens.append(length)
            total_real = sum(real_lens)
            idx_q_all, idx_w_all = layer.indexer._projections(
                x[:total_real], q_lora[:total_real], fused=True
            )
            comp_idx_all = layer.indexer.forward_npu_batched(
                q=idx_q_all,
                weights=idx_w_all,
                positions=positions[:total_real],
                key_view=indexer_key_view,
                block_tables=real_pages,
                block_counts=real_counts,
                lens=real_lens,
                ratio=layer.compress_ratio,
            )

        for req_i, (rp, total_len, length) in enumerate(zip(reqs, seq_lens, lens)):
            # DP attention pads every rank to the same batch shape, so padded
            # rows arrive here as ghost requests: seq_len == 0 but a decode
            # token count of 1.  They carry no cache and must be skipped.
            if length == 0 or total_len == 0:
                continue
            end = offset + length
            prefix_len = total_len - length
            pos_i = positions[offset:end]
            q_i = q[offset:end]
            comp_slots = req_comp_slots[req_i]
            nblk = req_nblk[req_i]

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
            # run it indexes is sized by the window (L * raw_width), not by the
            # chunk length.  Prefill reads this chunk's projection (the ring is
            # too small for a long chunk); decode/verify read the ring.
            if is_prefill:
                raw_kv, raw_idx = GlmCsaAttnBackend.raw_window_by_query_prefill(
                    layer, pos_i, prefix_len, offset, raw_chunk, ring_raw[req_i]
                )
            else:
                raw_kv_full, raw_idx = GlmCsaAttnBackend.raw_window_by_query(
                    layer, pool, rp, pos_i
                )
                raw_kv = layer.compressor.raw_window(raw_kv_full)

            # ``comp_idx`` holds global block ids (the indexer key cache is
            # full under DCP).  ``comp_idx_has_raw_offset`` tracks whether the
            # eager indexer prepended the raw-window length.
            if comp_idx_all is not None:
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
                    block_table=req_pages[req_i].view(1, -1),
                    num_blocks=nblk,
                    ratio=layer.compress_ratio,
                )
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
                    key_view=indexer_key_view,
                    block_table=block_table_i,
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
                sfa_block_tables.append(req_block_ids[req_i])
                sfa_raw_indices.append(raw_idx)
                if comp_idx_all is not None:
                    # Local block ids already; no raw-window offset to undo.
                    sfa_comp_indices.append(comp_idx)
                else:
                    # ``layer.indexer`` offsets by the raw-window length.
                    sfa_comp_indices.append(
                        torch.where(
                            comp_idx >= 0, comp_idx - raw_kv.shape[0], comp_idx
                        )
                    )
                sfa_lens.append(length)
            else:
                if comp_idx_all is not None:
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
            offset = end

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
            sfa_out = run_sfa(
                q=q[:offset],
                raw_windows=sfa_raw_windows,
                comp_cache=pool.comp_cache_view(layer.layer_id),
                block_tables=sfa_block_tables,
                raw_indices=sfa_raw_indices,
                comp_indices=sfa_comp_indices,
                lens=sfa_lens,
                softmax_scale=layer.softmax_scale,
                attn_sink=_local_attn_sink(layer),
                decode=is_decode,
            )
            if has_ghost:
                out[:offset] = sfa_out
            else:
                out = sfa_out
        return out                                                 # [T,H,D]

    # ------------------------------------------------------------------
    # dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def forward(
        layer,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
    ) -> torch.Tensor:
        """Dispatch to the graph-safe or eager path.

        Returns ``[T, n_local_heads, head_dim]`` (the model layer runs the
        output projection on the result).
        """
        dcp_decode = _dcp_decode_enabled(forward_batch)
        # DCP decode only runs on the fused SFA op (it needs the sink-free
        # partial + LSE), so its gate is ``sfa_dcp_ready()`` — the same
        # predicate ``prepare_graph_metadata`` uses, keeping the metadata ready
        # whenever a DCP graph path is taken.
        if dcp_decode and not sfa_dcp_ready():
            require_sfa_dcp("decode")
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
        ):
            if forward_batch.forward_mode.is_decode():
                return GlmCsaAttnBackend.forward_graph(
                    layer, q, x, q_lora, positions, forward_batch, pool,
                    dcp_decode=dcp_decode,
                )
            if forward_batch.forward_mode.is_target_verify():
                return GlmCsaAttnBackend.forward_graph(
                    layer, q, x, q_lora, positions, forward_batch, pool,
                    dcp_decode=dcp_decode,
                )
        return GlmCsaAttnBackend.forward_eager(
            layer, q, x, q_lora, positions, forward_batch, pool,
            dcp_decode=dcp_decode,
        )


# CSA layers call the static compute methods directly on the class:
#   GlmCsaAttnBackend.forward(layer, q, x, q_lora, positions, forward_batch, pool)
# The framework creates a wrapper instance via attn_backend_wrapper for the
# metadata lifecycle; no module-level singleton is needed.
