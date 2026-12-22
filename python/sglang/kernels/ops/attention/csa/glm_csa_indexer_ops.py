"""NPU ``lightning_indexer`` binding for the GLM-CSA sparse stage.

GLM-CSA scores a *compressed* history: block ``b`` is one ``head_dim`` row
produced by the ratio-``ratio`` overlap compressor.  The Ascend
``lightning_indexer`` operator scores paged keys against a block table, and
``sparse_mode=3`` applies the causal mask as block ``b`` visible to query ``t``
iff ``b < (pos_t + 1) // ratio`` -- precisely GLM-CSA's visibility rule.  One
call therefore scores the whole compressed history and reduces it to the
cross-block top-k; no per-block loop and no post-hoc rescoring.

One batch entry per query token.  The operator ties one key length to one query
span, and GLM-CSA's causal cut differs per token, so ``cu_seqlens_q`` carries
one token per entry and ``key_lens`` one count per token.  That puts the
per-token mask on the operator instead of applying it afterwards.

Layout constraints, all forced by the operator contract:

* ``layout_key="PA_BSND"``: the key is ``[num_pages, block_size, 1, head_dim]``
  and ``block_size`` must be a multiple of 16 in ``(0, 1024]``.  The pool pages
  the indexer key at ``page_size // ratio`` rows -- one token page's worth of
  compressed blocks -- which satisfies both for ``page_size >= 32``.
* ``block_table`` entries are **key page indices**, one per ``block_size``
  compressed blocks.  The operator reads ``key[block_table[b, i]]`` as
  ``block_size`` consecutive rows and truncates to ``actual_seq_lengths_key``;
  it does not split an entry into ``(page, row)``.  Passing a compressed block
  id here overruns ``key`` by ``block_size``x (MTE invalid GM address).
* ``head_dim`` must be 128 (bf16/fp16).  GLM-CSA's ``index_head_dim`` is 128, so
  the gate is exact rather than approximate.
* ``query``/``key``/``weights`` must share one dtype, and their order is
  positional in the op schema.
* The indexer applies no RoPE (``use_rope=false``), so ``query``/``key`` are
  passed as-is; there is no rope split to reorder.

The answer is a *set*: lanes come back in block order, not score order.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.utils import is_npu

# The operator's query/key width is fixed by its kernel, not by the model.
LIGHTNING_INDEXER_HEAD_DIM = 128


@lru_cache(maxsize=1)
def _lightning_indexer_op():
    """The Ascend ``lightning_indexer`` callable, or ``None`` when unavailable."""
    if not is_npu():
        return None
    try:
        from sgl_kernel_npu.operators.indexer import lightning_indexer
    except ImportError:
        return None
    return lightning_indexer


def lightning_indexer_unavailable_reason(
    *, index_head_dim: int, dtype: torch.dtype
) -> Optional[str]:
    """Why the operator cannot serve this layer, or ``None`` if it can."""
    if _lightning_indexer_op() is None:
        return (
            "sgl_kernel_npu.operators.indexer.lightning_indexer is unavailable "
            "(needs an NPU build of sgl-kernel-npu)"
        )
    if index_head_dim != LIGHTNING_INDEXER_HEAD_DIM:
        return (
            f"lightning_indexer needs index_head_dim={LIGHTNING_INDEXER_HEAD_DIM}, "
            f"got {index_head_dim}"
        )
    if dtype not in (torch.bfloat16, torch.float16):
        return f"lightning_indexer needs a bf16/fp16 query, got {dtype}"
    return None


def compressed_block_topk(
    *,
    query: torch.Tensor,
    key_view: torch.Tensor,
    weights: torch.Tensor,
    flat_block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    key_lens_per_query: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Global top-k over the compressed history, as compressed block ids.

    ``query``:            ``[T, index_n_heads, head_dim]`` bf16, one row per
                          extend (or decode) token.
    ``key_view``:         ``[num_pages, block_size, 1, head_dim]`` -- the pool's
                          indexer key, one row per compressed block.
    ``weights``:          ``[T, index_n_heads]`` in the query's dtype.
    ``flat_block_table``: ``[B, num_pages]`` int32 of **key page indices**.
                          One entry covers ``block_size`` compressed blocks;
                          the operator reads whole pages and truncates to
                          ``key_lens_per_query``.
    ``cu_seqlens_q``:     TND cumulative query lengths **without** a leading
                          zero; its length is the operator's batch count B.
    ``key_lens_per_query``: ``[B]`` compressed blocks visible to each batch
                          entry.  GLM-CSA passes one entry per query token, so
                          the per-token causal cut lands on the operator's own
                          mask instead of being applied afterwards.
    ``topk``:             lanes in the answer.

    Returns ``[T, topk]`` int32, block ids **relative to the block table**
    (i.e. ``0..num_blocks-1``), ``-1`` for lanes the query has nothing to fill.
    """
    op = _lightning_indexer_op()
    if op is None:
        # ``use_npu_indexer`` probes availability before this path is reached.
        raise RuntimeError(
            "lightning_indexer is unavailable; the caller must take the eager "
            "top-k path (see lightning_indexer_unavailable_reason)"
        )

    num_tokens = query.shape[0]
    if num_tokens == 0 or topk <= 0:
        return torch.full(
            (num_tokens, topk), -1, dtype=torch.int32, device=query.device
        )

    # ``query``/``key``/``weights`` are positional in the op schema (the SDK
    # marks everything before ``*`` as required and ordered).  ``key`` must be
    # contiguous: it is a plain reshape of the pool buffer, so it is, and
    # copying it here would duplicate the whole cache.
    if not key_view.is_contiguous():
        raise ValueError(
            "lightning_indexer needs a contiguous PA_BSND key; pass the pool's "
            "indexer_key_view rather than a transposed/expanded view"
        )
    # ``block_size`` is the key's second axis and must be a multiple of 16, so
    # a page holds several compressed blocks.  The table must therefore be
    # page-indexed: the operator reads ``key[block_table[b, i]]`` as a whole
    # page.  Its answer is the position along the concatenated key rows, hence
    # already the compressed block id the caller needs.
    indices, _ = op(
        query.contiguous(),
        key_view,
        weights.contiguous(),
        actual_seq_lengths_query=cu_seqlens_q.to(torch.int32),
        actual_seq_lengths_key=key_lens_per_query.to(torch.int32),
        block_table=flat_block_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
    )
    if indices.dim() == 3:
        indices = indices.squeeze(1)
    return indices.to(torch.int32).contiguous()


# ---------------------------------------------------------------------------
# MXFP8 MQA path (``mxfp8_mqa``)
# ---------------------------------------------------------------------------
# The indexer K cache in this path is stored as row-interleaved 132B rows (see
# ``glm_csa_mxfp8.mx_quant_rows``); v4 ``score_paged`` reads the physical pages
# directly (MTE2 strided ND/NZ, no workspace) and scores in one fused kernel.
# The cross-block top-k runs on ``deep_select.topk`` (one Ascend kernel that
# applies the per-row causal cut via ``end`` and pads lanes with ``-1``).

_MXF8_MQA_HEAD_DIM = 128        # q/key inner dim the kernel is fixed to
_MXF8_MQA_Q_HEADS = 64          # q heads (index_n_heads) the kernel is fixed to

# Last import failure, surfaced in ``mxfp8_mqa_unavailable_reason`` so a
# misconfigured path or missing dependency reads as its real error instead of a
# generic "unavailable".
_MXF8_IMPORT_ERROR: Optional[str] = None


@lru_cache(maxsize=1)
def _mxfp8_mqa_ops():
    """The ``(score_paged, select_schedule)`` callables, or ``None`` when the
    package is unavailable.

    ``mxfp8_mqa`` is vendored under this package, so the import is direct.  Its
    top-level ``api`` only pulls in ``torch`` (the TileLang device modules load
    lazily on the first ``score_paged``), so importing it on a non-NPU build
    does not fail; ``is_npu`` still gates the kernel path, and a genuine import
    error is captured for the availability probe to report.
    """
    global _MXF8_IMPORT_ERROR

    if not is_npu():
        return None
    try:
        from .mxfp8_mqa import (
            score_paged,
            select_schedule,
        )
    except (ImportError, AttributeError, RuntimeError) as exc:
        _MXF8_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
        return None
    return score_paged, select_schedule


@lru_cache(maxsize=1)
def _deep_select_topk():
    """The Ascend-native ``deep_select.topk`` callable.

    ``deep_select`` is a hard dependency of this path (installed in the real
    environment); it is imported once and cached.  A missing package is a
    configuration error surfaced by :func:`mxfp8_mqa_unavailable_reason`, not a
    silent fallback -- the batch mask + sort here would otherwise reproduce the
    many elementwise ops ``deep_select`` fuses into one kernel.
    """
    from deep_select import topk

    return topk


def mxfp8_logits_pitch(width: int) -> int:
    """Logits row pitch: ``width`` rounded up to a multiple of 128.

    ``mxfp8_mqa`` writes a 512B-aligned (128-column) pitch so the output can be
    handed to a native top-k without a copy; the visible columns are
    ``[:width]``.  Exposed so the caller can preallocate a capture-fixed buffer.
    """
    if width < 0:
        raise ValueError("width must be non-negative")
    return (width + 127) // 128 * 128


def mxfp8_mqa_unavailable_reason(
    *, index_head_dim: int, index_n_heads: int
) -> Optional[str]:
    """Why the MXFP8 MQA path cannot serve this layer, or ``None`` if it can.

    The scorer is fixed to ``head_dim=128`` and ``num_q_heads=64`` (the
    kernel's cube tile is hard-wired), so both are checked here; probing them
    up front turns a per-token ``ValueError`` at the first ``score_paged`` into
    a clean one-time decision at init.
    """
    if index_head_dim != _MXF8_MQA_HEAD_DIM:
        return (
            f"mxfp8_mqa needs index_head_dim={_MXF8_MQA_HEAD_DIM}, "
            f"got {index_head_dim}"
        )
    if index_n_heads != _MXF8_MQA_Q_HEADS:
        return (
            f"mxfp8_mqa needs num_q_heads={_MXF8_MQA_Q_HEADS}, "
            f"got {index_n_heads}"
        )
    if _mxfp8_mqa_ops() is None:
        detail = f": {_MXF8_IMPORT_ERROR}" if _MXF8_IMPORT_ERROR else ""
        return (
            "mxfp8_mqa.score_paged is unavailable (vendored package failed to "
            f"load, or this is not an NPU build){detail}"
        )
    try:
        _deep_select_topk()
    except ImportError as exc:
        return f"deep_select.topk is unavailable (required for this path): {exc}"
    return None


def compressed_block_topk_mxfp8(
    *,
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    fused_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_request: torch.Tensor,
    visible: torch.Tensor,
    topk: int,
    safe_end: Optional[torch.Tensor] = None,
    weight_scale: Optional[float] = None,
    logits_out: Optional[torch.Tensor] = None,
    mode: str = "auto",
) -> torch.Tensor:
    """Cross-block top-k over the compressed history via MXFP8 scoring.

    The MXFP8 analogue of :func:`compressed_block_topk`: it scores the packed
    indexer cache with the v4 ``mxfp8_mqa.score_paged`` (one fused 3-core
    kernel, zero workspace) then selects the top-k over each row's ``visible``
    columns with ``deep_select.topk``.

    Args:
        q: ``[T, 64, 128]`` fp8_e4m3 query (already scaled by the indexer's
            ``d^-0.5 * H^-0.5`` factor; do not rescale here).
        q_scale: row-major ``[T, 64]`` uint8 (``[..., 4]``) or ``uint16/int16``
            (``[..., 2]``) MX scales, zero-copy read by MTE2.  The legacy
            planar ``[2, T*64]`` layout is still accepted by ``score_paged``.
        weights: ``[T, 64]`` per-head weights.  Pass BF16 weights together with
            a host ``weight_scale`` (the v4 decode kernel requires this), or
            effective FP32 weights with ``weight_scale=None``.
        weight_scale: optional host FP32 factor applied to the weights
            in-kernel (``float(w) * weight_scale``); required for BF16 weights.
        fused_cache: ``[pages, 128, 1, 132]`` (or ``144``) uint8 **row-interleaved**
            indexer cache: each row is ``[128B e4m3 | 4B E8M0]`` (+ 12B pad for
            144B).  Passed straight from the pool, no repack.
        block_table: ``[B, tw]`` int32 **request-level** page table (a request's
            row ``lp`` covers its compressed blocks ``lp*128 .. lp*128+127``).
            A strided (row-sliced) view is accepted; no ``.contiguous()`` copy.
        row_request: ``[T]`` int32 request index of each query row.
        visible: ``[T]`` int32 compressed blocks visible to each query row
            (``(pos + 1) // ratio``), clamped to the table's block span.
        topk: lanes in the answer.
        logits_out: optional preallocated ``[T, pitch]`` fp32 score buffer,
            ``pitch >= width`` (``mxfp8_logits_pitch(width)``).
        mode: ``"prefill"`` / ``"decode"`` / ``"auto"``.  v7 routes a uniform
            ``q_per_req`` in ``[1, 8]`` to ``decode_membound`` (Q<=2) or
            ``decode_computebound`` (Q>=3); wider or non-uniform batches use
            ``prefill``.  Pass the stage explicitly to pin it.

    Returns:
        ``[T, topk]`` int32 block ids relative to each request's history
        (``0..visible-1``), ``-1`` for lanes a query cannot fill.
    """
    ops = _mxfp8_mqa_ops()
    if ops is None:
        raise RuntimeError(
            "mxfp8_mqa is unavailable; the caller must probe "
            "mxfp8_mqa_unavailable_reason before this path"
        )
    score_paged, _select_schedule = ops

    rows = q.shape[0]
    if rows == 0 or topk <= 0:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=q.device)

    # ``score_paged`` uses ``width`` as the per-request page span: the unpack
    # kernel indexes request ``r``'s pages at ``r * (width * 128)`` and lays a
    # row's columns at ``[0, visible)``.  So ``width`` must equal the block
    # table's page span times 128 -- narrowing it (to shrink the logits
    # buffer) is done by the caller trimming ``block_table`` columns, not here,
    # or requests would unpack out of alignment.
    width = int(block_table.shape[1]) * 128

    if logits_out is not None and logits_out.shape[1] < width:
        raise ValueError(
            f"logits_out pitch {logits_out.shape[1]} < score width {width}; "
            "allocate it with mxfp8_logits_pitch(block_table.shape[1] * 128)"
        )

    logits = score_paged(
        q,
        q_scale,
        fused_cache,
        weights,
        block_table,
        row_request,
        visible,
        width=width,
        weight_scale=weight_scale,
        out=logits_out,
        # ``check_metadata=False`` (also the v4 default): the checked path runs
        # ``_validate_pages`` which calls ``.tolist()`` (device->host sync).  The
        # decode path runs inside an aclgraph capture, so the sync must be
        # suppressed; bounds are validated once at allocation instead
        # (``indexer_page_table``).
        check_metadata=False,
        mode=mode,
    )  # [rows, width] fp32

    # ``deep_select.topk`` takes the per-row causal cut as ``end`` so columns
    # past ``visible`` are dropped, and fills empty lanes with ``-1`` -- the
    # one Ascend kernel that replaces the batch-mask + sort.  It consumes the
    # fp32 scores directly (deep_select >= 1.1.0 has a native Ascend fp32 top-k,
    # so this stays lossless and copy-free).
    # The scorer leaves rows with zero visible blocks unwritten. Initialize
    # the dummy column that the clamped TopK end exposes on those rows.
    logits[:, 0].masked_fill_(visible < 1, 0.0)

    import os
    if int(os.getenv("AVOID_NAN", "0")) == 1:
        logits = torch.where(torch.isnan(logits), 0, logits)
    _, idx = _deep_select_topk()(
        logits,
        topk,
        # Ascend deep_select cannot capture an all-zero end vector. Its
        # single dummy column is hidden again below, before SFA reads ids.
        end=visible.clamp_min(1) if safe_end is None else safe_end,
        indices_type=torch.int32,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    if safe_end is not None:
        from .glm_csa_graph_ops import clean_topk_

        return clean_topk_(idx, visible)
    return idx.masked_fill_(idx >= visible[:, None], -1).contiguous()

