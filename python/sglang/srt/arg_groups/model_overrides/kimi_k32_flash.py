"""Config-time override declarations for Kimi-K3.2-Flash."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_MOBA_BLOCK_SIZE = 4
_EP_A2A_BACKENDS = frozenset(
    {
        "deepep",
        "mooncake",
        "mori",
        "ascend_ops",
        "ascend_fuseep",
        "megamoe",
        "flashinfer_megamoe",
    }
)


def _moba_window(hf_config: Any) -> tuple[int, int]:
    """(tokens a query reads once selection saturates, tokens it could see)."""
    text_config = getattr(hf_config, "text_config", hf_config)
    moba_config = getattr(text_config, "moba_config", None) or {}
    block_size = int(moba_config.get("block_size", 0) or 0)
    topk = int(moba_config.get("topk", 0) or 0)
    return block_size * topk, int(
        getattr(text_config, "max_position_embeddings", 0) or 0
    )


def _sparse_mode() -> str:
    mode = (
        envs.SGLANG_KIMI_K32_FLASH_MOBA_SPARSE.get() or "auto"
    ).strip().lower()
    if mode not in ("auto", "dense", "sparse"):
        raise ValueError(
            "SGLANG_KIMI_K32_FLASH_MOBA_SPARSE must be one of auto, dense or "
            f"sparse; got {mode!r}."
        )
    return mode


@_register_for(
    "KimiK32FlashForConditionalGeneration",
    "KimiK32FlashForCausalLM",
)
def _kimi_k32_flash_overrides(server_args: Any, hf_config: Any) -> dict:
    """Kimi-K3.2-Flash serves MoBA block selection above ``topk * block_size``.

    The selection gathers KV rows with data-dependent indices, so a captured
    prefill graph could replay whichever branch was traced at capture time.
    Below the window the dense path *is* the selection (every earlier block is
    read).  Decode graphs therefore capture that dense branch together with the
    graph-safe routing update and reject replay per batch once any request
    crosses the window; prefill graphs stay disabled.  An explicit
    ``SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=sparse`` request drops both graph
    phases even inside the window, since the runtime must honor the requested
    sparse path instead of capturing the dense fallback.
    """
    overrides: dict[str, Any] = {}
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend not in (None, "none"):
        # An EP A2A backend gives each rank a token shard and its combine
        # returns the complete routed latent, so the model disables the
        # experts' TP reduction and replicates the shared experts. The K3.2
        # model supports only that contract: EP must be active (ep_size > 1
        # when TP > 1) and shared experts must not be split separately.
        if cfg.moe_a2a_backend not in _EP_A2A_BACKENDS:
            raise ValueError(
                "Kimi-K3.2-Flash supports only expert-parallel all-to-all "
                f"backends ({', '.join(sorted(_EP_A2A_BACKENDS))}); got "
                f"--moe-a2a-backend {cfg.moe_a2a_backend}."
            )
        if cfg.shared_experts_tp_size not in (None, 1):
            raise ValueError(
                "Kimi-K3.2-Flash supports MoE all-to-all only with replicated "
                "shared experts; leave --shared-experts-tp-size unset or 1."
            )
        if (cfg.ep_size or 1) <= 1 and cfg.tp_size > 1:
            raise ValueError(
                "Kimi-K3.2-Flash MoE all-to-all requires --ep-size > 1 when "
                "TP > 1; ep_size=1 would skip the experts' TP reduction."
            )
    if cfg.attn_cp_size > 1 or cfg.dcp_size > 1 or cfg.enable_prefill_cp:
        # The KDA/MoBA layers and their attention-residual stream are written for
        # token-local forwards; no token sharding across context-parallel ranks
        # is implemented for this architecture.
        raise ValueError(
            "Kimi-K3.2-Flash does not support context parallelism "
            "(--enable-prefill-cp, --attn-cp-size > 1 or --dcp-size > 1)."
        )
    if getattr(cfg, "enable_layernorm_sp", False):
        raise ValueError(
            "Kimi-K3.2-Flash does not support --enable-layernorm-sp; its "
            "attention-residual stream is not wired into the K3 SP layer "
            "boundaries."
        )
    if getattr(cfg, "enable_shared_experts_attn_tp", False):
        raise ValueError(
            "Kimi-K3.2-Flash does not support --enable-shared-experts-attn-tp; "
            "shared experts are either TP-sharded (no A2A) or replicated "
            "(EP A2A)."
        )
    if getattr(cfg, "enable_dense_mlp_attn_tp", False):
        raise ValueError(
            "Kimi-K3.2-Flash does not support --enable-dense-mlp-attn-tp; it has "
            "no dense first MoE layer and its attention projections are not wired "
            "to gather attention-DP rows."
        )
    if getattr(cfg, "shared_experts_dwdp_size", None) or getattr(
        cfg, "dense_dwdp_size", None
    ):
        raise ValueError(
            "Kimi-K3.2-Flash does not implement the Kimi-K3 DWDP weight-gather "
            "path (--shared-experts-dwdp-size / --dense-dwdp-size)."
        )
    spec_algo = (getattr(cfg, "speculative_algorithm", None) or "").upper()
    if spec_algo == "NONE":
        spec_algo = ""
    if spec_algo in {"EAGLE", "EAGLE3", "NEXTN", "DSPARK", "DFLASH", "DSPINE"}:
        raise ValueError(
            "Kimi-K3.2-Flash draft/speculative algorithms are not implemented "
            f"for this port (--speculative-algorithm={spec_algo}). EAGLE3 "
            "requires draft weights for one lightweight layer (layer 45, either "
            "combined in the same checkpoint or in a separate draft checkpoint), "
            "MTP/MoBA proposal state, and target aux-hidden capture; the "
            "target-only checkpoint has none of these."
        )
    # Same as Kimi-K3.1: the KDA recurrent state is rebuilt from the cached
    # prefix, so a PD decode radix tree can keep full KV only.
    overrides["decode_state_free_radix_default"] = True
    mode = _sparse_mode()
    if mode == "dense":
        return overrides

    window, max_context = _moba_window(hf_config)
    if window <= 0:
        return overrides

    context_length = cfg.context_length or max_context
    sparse_can_run = mode == "sparse" or (
        context_length and context_length > window
    )
    if sparse_can_run and spec_algo:
        # Multi-token verification rows belong to one request and can cross
        # the MoBA window; the sparse path intentionally rejects target_verify.
        raise ValueError(
            "Kimi-K3.2-Flash MoBA sparse attention does not support "
            f"speculative target verification (--speculative-algorithm={spec_algo}). "
            "Disable speculative decoding or force dense MoBA mode."
        )
    if sparse_can_run:
        # The routing cache is indexed by token-slot // block_size, while the
        # CANN generic block-sparse attention paged-KV layout always uses
        # 128-token physical pages (and a larger SGLang page is a contiguous
        # group of them). A page size that is a multiple of 128 keeps both
        # the 4-token MoBA blocks and the kernel pages page-local, so the
        # routing cache and block table follow radix-cache page sharing.
        page_size = getattr(cfg, "page_size", None)
        if page_size in (None, 0, 1):
            overrides["page_size"] = 128
            page_size = 128
        if page_size % 128 != 0:
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention requires --page-size "
                f"to be a multiple of the 128-token CANN paged-KV page; got "
                f"{page_size}."
            )
        kv_cache_dtype = getattr(cfg, "kv_cache_dtype", None)
        if kv_cache_dtype not in (
            None,
            "auto",
            "bf16",
            "bfloat16",
            "fp16",
            "float16",
        ):
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention currently requires an "
                "unquantized KV cache (--kv-cache-dtype auto/bf16/fp16); got "
                f"{kv_cache_dtype}."
            )
        if getattr(cfg, "enable_hierarchical_cache", False):
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention cannot use the "
                "hierarchical KV cache: its block-mean routing cache is built "
                "only on token writes and is not restored with KV pages. "
                "Disable hierarchical cache or force dense MoBA mode."
            )
        if getattr(cfg, "disaggregation_mode", None) not in (None, "null"):
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention cannot use prefill/"
                "decode disaggregation: its block-mean routing cache is not "
                "part of the KV transfer, so a decode rank cannot reconstruct "
                "the prefill prefix routing keys. Disable disaggregation or "
                "force dense MoBA mode."
            )
        if getattr(cfg, "enable_unified_memory", False):
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention is not wired to the "
                "unified-memory KV layout: the routing cache is indexed by "
                "the full-attention token slot, while unified write ids live "
                "in a different namespace. Disable --enable-unified-memory or "
                "force dense MoBA mode."
            )
        if envs.SGLANG_USE_HND_KVCACHE.get():
            raise ValueError(
                "Kimi-K3.2-Flash MoBA sparse attention requires the token-major "
                "NHD KV layout; SGLANG_USE_HND_KVCACHE=1 is not wired to the "
                "routing cache or the CANN paged-KV view. Unset it or force "
                "dense MoBA mode."
            )
    if context_length and context_length <= window and mode != "sparse":
        return overrides

    # Prefill graphs (and both phases in forced sparse mode) are disabled by
    # apply_kimi_k32_moba_cuda_graph_default in cuda_graph_hook.py before
    # CUDA-graph resolution.  disable_cuda_graph is a no_cli/non-resolvable
    # legacy field, so declaring it here would be rejected by
    # validate_declarations after graph resolution had already happened.
    return overrides
