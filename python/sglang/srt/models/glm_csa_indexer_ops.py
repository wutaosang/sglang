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

