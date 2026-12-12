"""Startup defaults and compatibility checks for GLM CSA."""

import logging

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    record_of,
    resolving_view,
)


logger = logging.getLogger(__name__)


@_register_for("GlmCsaForConditionalGeneration", "GlmCsaForConditionalGenerationNextN")
def _glm_csa_overrides(server_args, hf_config):
    cfg = resolving_view(server_args)
    text_config = hf_config.get_text_config()
    if cfg.device != "npu":
        raise ValueError("GLM CSA requires an NPU.")
    if text_config.compress_ratio != 2 or getattr(text_config, "use_rope", False):
        raise ValueError("GLM CSA requires compress_ratio=2 and use_rope=false.")
    if getattr(text_config, "stage", "sparse") != "sparse":
        raise ValueError("GLM CSA requires stage=sparse.")
    if getattr(text_config, "fp32_residual_connection", False):
        raise ValueError("GLM CSA does not support an FP32 residual connection.")
    if getattr(text_config, "linear_allow_neg_eigval", False):
        raise ValueError("GLM CSA does not support negative KDA eigenvalues.")
    if getattr(
        text_config, "swiglu_limit", None
    ) is not None and cfg.moe_runner_backend not in ("auto", "ascend"):
        raise ValueError("GLM CSA requires the Ascend MoE runner for clamped SwiGLU.")
    if cfg.disaggregation_mode != "null" or cfg.enable_hierarchical_cache:
        raise ValueError("GLM CSA cache transfer does not yet support PD or HiCache.")
    if cfg.enable_two_batch_overlap:
        raise ValueError("GLM CSA does not support two-batch overlap.")
    if cfg.enable_prefill_cp or cfg.attn_cp_size > 1:
        raise ValueError("GLM CSA does not support prefill context parallelism.")
    if cfg.disable_hybrid_swa_memory:
        raise ValueError("GLM CSA requires the hybrid sliding-window KV pool.")
    if cfg.dcp_size > 1 and str(cfg.kv_cache_dtype).lower() == "mxfp8":
        raise ValueError("GLM CSA does not support decode CP with MXFP8 KV cache.")

    if cfg.speculative_algorithm is not None:
        if cfg.pp_size != 1:
            raise ValueError("GLM CSA verify state commit requires pp_size=1.")
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        if cfg.speculative_algorithm.upper() not in ("NEXTN", "EAGLE"):
            raise ValueError("GLM CSA supports NEXTN/EAGLE speculative decoding.")
        if cfg.enable_multi_layer_eagle:
            raise ValueError("GLM CSA supports a single NextN layer.")
        if (
            cfg.speculative_eagle_topk not in (None, 1)
            or read_ragged_verify_mode() != RaggedVerifyMode.STATIC
        ):
            raise ValueError(
                "GLM CSA speculative decoding requires topk=1 and static verify."
            )

    # The generic NPU defaults force "ascend". Check explicit operator choices
    # from the startup record before replacing those defaults.
    raw_args = record_of(cfg)
    backend_fields = (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
        "speculative_draft_attention_backend",
    )
    if any(getattr(raw_args, field) not in (None, "dsv4") for field in backend_fields):
        raise ValueError("GLM CSA requires the dsv4 attention backend.")

    from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import indexer_p128_enabled
    from sglang.srt.mem_cache.glm_csa_memory_pool import (
        INDEXER_MXFP8_BLOCKS_PER_PAGE,
        indexer_block_size,
    )

    page_size = raw_args.page_size if raw_args.page_size is not None else 256
    if page_size % text_config.compress_ratio:
        raise ValueError("GLM CSA page size must be divisible by compress_ratio.")
    blocks_per_page = indexer_block_size(page_size, text_config.compress_ratio)
    if indexer_p128_enabled():
        if blocks_per_page != INDEXER_MXFP8_BLOCKS_PER_PAGE:
            raise ValueError("GLM CSA with the MXFP8 indexer requires --page-size 256.")
        if cfg.dcp_size > 1:
            raise ValueError(
                "GLM CSA decode CP requires the BF16 indexer. "
                "Set SGLANG_GLM_CSA_INDEXER_P128=0."
            )

    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

    overrides = {field: "dsv4" for field in backend_fields[:3]}
    overrides["page_size"] = page_size
    if cfg.speculative_algorithm is not None and not cfg.disable_radix_cache:
        # The NextN draft needs the successor token as well as its compressor
        # state at a prefix boundary. Hybrid radix checkpoints only key the prefix.
        logger.warning(
            "Disabling radix cache for GLM CSA NextN because draft compressor "
            "state cannot yet be reused on prefix hits."
        )
        overrides["disable_radix_cache"] = True
    if cfg.cuda_graph_config.prefill.backend != Backend.DISABLED:
        overrides["cuda_graph_config"] = with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        )
    if cfg.mamba_full_memory_ratio is None:
        overrides["mamba_full_memory_ratio"] = 0.25
    return overrides
