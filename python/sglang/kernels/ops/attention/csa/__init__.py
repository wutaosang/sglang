"""GLM-CSA (compressed sparse attention) operator bindings.

This package is the single home for every NPU operator that the GLM-CSA
attention layer dispatches to, so the model / backend / memory-pool code only
depends on ``sglang.kernels.ops.attention.csa`` instead of reaching into
``sglang.srt.models`` and ``sglang.srt.mem_cache``:

* ``glm_csa_indexer_ops`` 鈥?``lightning_indexer`` binding: ranks the
  *pre-compressed* blocks read out of the paged pool (decode / chunked prefill).
* ``glm_csa_indexer_opentile_ops`` 鈥?``csa_indexer.o`` binding: self-contained
  projection + compression + scoring + top-k from raw hidden states (fused
  prefill).
* ``glm_csa_sfa`` — sparse-flash-attention (SFA) prefill / decode / DCP
  partial bindings; decode defaults to pure-TileLang (``sfa_decode_tilelang``).
* ``glm_csa_sfa_mxfp8`` — the framework-owned packed-MX32 (``sfa_mx.o``)
  prefill SFA runtime the ``glm_csa_sfa`` adapter drives.
* ``glm_csa_mxfp8`` 鈥?MXFP8 row pack / unpack used by the compressed-KV cache
  and the raw-window cache.
* ``glm_csa_dcp_remap`` 鈥?DCP decode helpers (empty-rank masking, LSE merge,
  compressed-index remap).
* ``glm_csa_compressor_tilelang`` 鈥?the experimental TileLang / DeepGEMM
  compressor integration (``SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang``); it wraps
  the full-in-kernel ``compress_prefill/csa_dim.py`` (``csa_compress``) for the
  prefill / verify path and ``compressor-decode-q6-mxfp8`` for decode.

``compressor_tilelang_d512_quant_prefill`` is a tilelang prefill compressor
kernel kept alongside for the prefill fast path; it is not imported here
because it requires a tilelang / NPU build, so import it directly.
"""

from .glm_csa_indexer_ops import (
    compressed_block_topk,
    compressed_block_topk_mxfp8,
    lightning_indexer_unavailable_reason,
    mxfp8_logits_pitch,
    mxfp8_mqa_unavailable_reason,
)
from .glm_csa_indexer_opentile_ops import (
    compressed_block_topk_indexer_opentile,
    indexer_opentile_unavailable_reason,
    preload_indexer_opentile_kernels,
)
from .glm_csa_mxfp8 import (
    DEFAULT_MX_BLOCK,
    mx_dequant_rows,
    mx_quant_rows,
    mx_row_width,
)
from .glm_csa_sfa import (
    preload_sfa_decode_kernels,
    run_sfa,
    sfa_available,
    sfa_decode_op,
    sfa_dcp_ready,
    sfa_partial_op,
    sfa_prefill_available,
)

__all__ = [
    # indexer (lightning_indexer)
    "compressed_block_topk",
    "lightning_indexer_unavailable_reason",
    # indexer (mxfp8_mqa + deep_select.topk)
    "compressed_block_topk_mxfp8",
    "mxfp8_logits_pitch",
    "mxfp8_mqa_unavailable_reason",
    # indexer (csa_indexer.o)
    "compressed_block_topk_indexer_opentile",
    "indexer_opentile_unavailable_reason",
    "preload_indexer_opentile_kernels",
    # SFA
    "run_sfa",
    "sfa_available",
    "sfa_decode_op",
    "preload_sfa_decode_kernels",
    "sfa_dcp_ready",
    "sfa_partial_op",
    "sfa_prefill_available",
    # MXFP8 row pack / unpack
    "DEFAULT_MX_BLOCK",
    "mx_quant_rows",
    "mx_dequant_rows",
    "mx_row_width",
]
