"""Ascend ``csa_indexer.o`` binding for the GLM-CSA sparse stage (Plan A).

Plan A binding: ``ascend_o_runtime`` is a pip dependency, and the
``csa_indexer.o`` object file plus its Python wrapper (``csa_indexer_o.py``)
are distributed alongside the SGLang codebase.

Unlike ``lightning_indexer`` (which scores *pre-compressed* blocks read from
the paged pool), ``csa_indexer.o`` is **self-contained**: it takes the raw
hidden states ``x`` and the LoRA query ``qr``, and fuses projection +
compression + scoring + top-k into one on-device call using its *own* internal
compressor weights (``w_wkv`` / ``w_wgate`` / ``ape`` / ``norm_w``).  It
therefore replaces the entire :class:`GlmCsaIndexer` pipeline —
:meth:`_projections`, :meth:`GlmCsaCompressor.project`,
:meth:`GlmCsaCompressor.compress_blocks`, and the eager top-k — in one pass.

Because the operator compresses from raw ``x`` internally, it needs the **full
sequence's** hidden states, not just the current decode token.  It is therefore
used on the initial-prefill path (``prefix_len == 0``) where the whole sequence
is available in one batch; decode and chunked-prefill fall back to the existing
``lightning_indexer`` / eager path that reads pre-compressed blocks from the
pool.

Fast-path constraints (a general 3-phase fallback inside the same ``.o`` handles
the rest, but the fast path is the performance-critical one):

* ``hidden >= 16`` and ``hidden % 16 == 0``
* ``q_lora_rank >= 16`` and ``q_lora_rank % 16 == 0``
* ``head_dim`` in ``[16, 512]`` and ``head_dim % 16 == 0``
* ``ratio * 2 * head_dim <= 2048``
* ``n_heads`` in ``[1, 64]``
* ``index_topk`` in ``[1, 2048]``

The answer is a *set*: lanes come back in block order, not score order — the
same contract as ``lightning_indexer``, and every downstream consumer
(:meth:`GlmCsaAttention._attend`) treats the top-k as a set.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch

from sglang.srt.utils import is_npu


# ---------------------------------------------------------------------------
# Operator resolution (Plan A: pip-installed ascend_o_runtime + bundled .o)
# ---------------------------------------------------------------------------

def _load_indexer_native_from_dir(dir_path: str) -> Optional[callable]:
    """Load ``indexer_native`` from a directory that contains ``csa_indexer_o.py``.

    Used for the development path where the OpenTileAgent source tree is
    available but not yet bundled into ``sglang``.  The module's own
    ``sys.path`` manipulation finds ``ascend_o_runtime`` relative to itself.
    """
    module_file = Path(dir_path).resolve() / "csa_indexer_o.py"
    if not module_file.is_file():
        return None
    module_dir = str(module_file.parent)
    # ``csa_indexer_o.py`` resolves ``ascend_o_runtime`` and the ``.o`` file
    # relative to its own ``__file__``, so it must be importable as a
    # top-level module from its directory.
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    try:
        mod = importlib.import_module("csa_indexer_o")
        return getattr(mod, "indexer_native", None)
    except Exception:
        # Remove the path we added so a later retry with a different dir is
        # not polluted by a half-imported module.
        try:
            sys.path.remove(module_dir)
        except ValueError:
            pass
        return None


@lru_cache(maxsize=1)
def _indexer_opentile_op():
    """The ``csa_indexer.o`` ``indexer_native`` callable, or ``None``.

    Resolution order:

    1. **Plan A production** — a bundled ``sglang.srt.models.csa_indexer_o``
       module with ``ascend_o_runtime`` installed as a pip dependency.
    2. **Development** — ``CSA_INDEXER_O_DIR`` pointing at the directory that
       holds ``csa_indexer_o.py`` and ``csa_indexer.o`` (typically the
       OpenTileAgent ``indexer_topk/`` checkout).
    """
    if not is_npu():
        return None

    # 1. Plan A production: bundled within sglang.
    try:
        from sglang.srt.models.csa_indexer_o import indexer_native

        return indexer_native
    except Exception:
        pass

    # 2. Development: load from a configured directory.
    dev_dir = os.environ.get("CSA_INDEXER_O_DIR", "").strip()
    if dev_dir:
        native = _load_indexer_native_from_dir(dev_dir)
        if native is not None:
            return native

    return None


def indexer_opentile_unavailable_reason(
    *,
    hidden_size: int,
    q_lora_rank: int,
    index_head_dim: int,
    index_n_heads: int,
    index_topk: int,
    ratio: int,
    dtype: torch.dtype,
) -> Optional[str]:
    """Why ``csa_indexer.o`` cannot serve this layer, or ``None`` if it can."""
    if _indexer_opentile_op() is None:
        return (
            "csa_indexer.o is unavailable (needs an NPU with ascend_o_runtime "
            "and the csa_indexer.o object file; set CSA_INDEXER_O_DIR to the "
            "directory containing csa_indexer_o.py for the development path)"
        )

    two_id = 2 * index_head_dim
    if not (hidden_size >= 16 and hidden_size % 16 == 0):
        return (
            f"csa_indexer.o needs hidden_size >= 16 and divisible by 16, "
            f"got {hidden_size}"
        )
    if not (q_lora_rank >= 16 and q_lora_rank % 16 == 0):
        return (
            f"csa_indexer.o needs q_lora_rank >= 16 and divisible by 16, "
            f"got {q_lora_rank}"
        )
    if not (16 <= index_head_dim <= 512 and index_head_dim % 16 == 0):
        return (
            f"csa_indexer.o needs index_head_dim in [16, 512] and divisible by "
            f"16, got {index_head_dim}"
        )
    if ratio * two_id > 2048:
        return (
            f"csa_indexer.o needs ratio*2*index_head_dim <= 2048, "
            f"got {ratio * two_id}"
        )
    if not (1 <= index_n_heads <= 64):
        return f"csa_indexer.o needs index_n_heads in [1, 64], got {index_n_heads}"
    if not (1 <= index_topk <= 2048):
        return f"csa_indexer.o needs index_topk in [1, 2048], got {index_topk}"
    if dtype not in (torch.bfloat16, torch.float16):
        return f"csa_indexer.o needs a bf16/fp16 input, got {dtype}"
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compressed_block_topk_indexer_opentile(
    *,
    x: torch.Tensor,
    qr: torch.Tensor,
    cu_seqlens: torch.Tensor,
    w_qb: torch.Tensor,
    w_proj: torch.Tensor,
    w_wkv: torch.Tensor,
    w_wgate: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    n_heads: int,
    head_dim: int,
    ratio: int,
    index_topk: int,
    base_offsets: torch.Tensor,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Global top-k over the compressed history via the fused ``csa_indexer.o``.

    Unlike :func:`compressed_block_topk` (which scores pre-compressed blocks
    from the pool), this entry point feeds the **raw** hidden states and lets
    the operator project + compress + score + top-k internally.

    Weight mapping (all from :class:`GlmCsaIndexer`):

    * ``w_qb``   ``[IH*ID, q_lora]``  — ``indexer.wq_b.weight``
    * ``w_proj`` ``[IH, hidden]``     — ``indexer.weights_proj.weight``
    * ``w_wkv``  ``[2*ID, hidden]``   — ``indexer.compressor.wkv.weight``
    * ``w_wgate````[2*ID, hidden]``   — ``indexer.compressor.wgate.weight``
    * ``ape``    ``[R, 2*ID]``        — ``indexer.compressor.ape``
    * ``norm_w`` ``[ID]``             — ``indexer.compressor.norm.weight``

    Args:
        x:            ``[T, hidden]`` raw hidden states for the full sequence
                      (bf16 on NPU).
        qr:           ``[T, q_lora_rank]`` LoRA query for the full sequence.
        cu_seqlens:   ``[B+1]`` int32 cumulative sequence lengths.
        w_qb / w_proj / w_wkv / w_wgate / ape / norm_w: see weight mapping above.
        n_heads:      ``IH`` — ``index_n_heads``.
        head_dim:     ``ID`` — ``index_head_dim``.
        ratio:        compression ratio (``R = 2`` for GLM-CSA).
        index_topk:   lanes in the answer.
        base_offsets: ``[B]`` int64 — compressed-block base offset per sequence
                      in the packed pool (``[0]`` for a single fresh sequence).
        norm_eps:     RMSNorm epsilon from the indexer compressor.

    Returns:
        ``[T, index_topk]`` int64, block ids **relative to the block table**
        (``0..num_blocks-1``), ``-1`` for lanes the query has nothing to fill.
        The caller adds the raw-window offset to produce unified-KV indices.
    """
    op = _indexer_opentile_op()
    if op is None:
        # ``use_indexer_opentile`` probes availability before this path is reached.
        raise RuntimeError(
            "csa_indexer.o is unavailable; the caller must take the eager or "
            "lightning_indexer path (see indexer_opentile_unavailable_reason)"
        )

    T = x.shape[0]
    if T == 0 or index_topk <= 0:
        return torch.full(
            (T, index_topk), -1, dtype=torch.long, device=x.device
        )

    # ``indexer_native`` is positional in the exact 15-arg signature declared
    # in ``csa_indexer_o.py``.  It handles device placement, dtype coercion to
    # bf16, contiguity, fast-path vs. general-fallback selection, and workspace
    # allocation internally.
    return op(
        x,
        qr,
        cu_seqlens,
        w_qb,
        w_proj,
        w_wkv,
        w_wgate,
        ape,
        norm_w,
        n_heads,
        head_dim,
        ratio,
        index_topk,
        base_offsets,
        norm_eps,
    )


def preload_indexer_opentile_kernels(
    device: int | torch.device | None = None
) -> int:
    """Pre-resolve all ``csa_indexer.o`` handles (e.g. before NPUGraph capture)."""
    # ``_load_indexer_native_from_dir`` imports ``csa_indexer_o`` from
    # ``CSA_INDEXER_O_DIR`` as a top-level module, so a successfully resolved
    # op always has its module registered in ``sys.modules``.  There is no
    # bundled ``csa_indexer_o.py`` in the tree to fall back to.
    op_module = sys.modules.get("csa_indexer_o")
    if op_module is None:
        raise RuntimeError(
            "csa_indexer.o module is not loaded; the operator is unavailable"
        )
    preload = getattr(op_module, "preload_indexer_kernels", None)
    if preload is None:
        raise RuntimeError("csa_indexer_o module has no preload_indexer_kernels")
    return preload(device)
