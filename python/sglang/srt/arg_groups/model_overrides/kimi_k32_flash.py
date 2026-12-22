"""Config-time override declarations for Kimi-K3.2-Flash."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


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
    return (envs.SGLANG_KIMI_K32_FLASH_MOBA_SPARSE.get() or "auto").strip().lower()


@_register_for(
    "KimiK32FlashForConditionalGeneration",
    "KimiK32FlashForCausalLM",
)
def _kimi_k32_flash_overrides(server_args: Any, hf_config: Any) -> dict:
    """Kimi-K3.2-Flash serves MoBA block selection above ``topk * block_size``.

    The selection gathers KV rows with data-dependent indices, so a captured
    CUDA/NPU graph would replay whichever branch was traced at capture time.
    Below the window the dense path *is* the selection (every earlier block is
    read), so graphs stay on when the served context cannot exceed it; above
    it the runner drops graphs and keeps the attention faithful.
    """
    overrides: dict[str, Any] = {}
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend not in (None, "none"):
        # An A2A backend token-shards rows and returns already-combined expert
        # output, while the latent MoE must all-reduce TP partials *before*
        # routed_expert_norm and the shared experts reduce over the TP group.
        raise ValueError(
            "Kimi-K3.2-Flash does not support MoE all-to-all backends "
            f"(--moe-a2a-backend {cfg.moe_a2a_backend}): the routed latent is "
            "reduced before its norm and the shared experts assume every TP "
            "rank holds the same token rows. Leave --moe-a2a-backend none."
        )
    if cfg.attn_cp_size > 1 or cfg.dcp_size > 1 or cfg.enable_prefill_cp:
        # The KDA/MoBA layers and their attention-residual stream are written for
        # token-local forwards; no token sharding across context-parallel ranks
        # is implemented for this architecture.
        raise ValueError(
            "Kimi-K3.2-Flash does not support context parallelism "
            "(--enable-prefill-cp, --attn-cp-size > 1 or --dcp-size > 1)."
        )
    # Same as Kimi-K3.1: the KDA recurrent state is rebuilt from the cached
    # prefix, so a PD decode radix tree can keep full KV only.
    overrides["decode_state_free_radix_default"] = True
    if _sparse_mode() == "dense":
        return overrides

    window, max_context = _moba_window(hf_config)
    if window <= 0:
        return overrides

    context_length = cfg.context_length or max_context
    if context_length and context_length <= window:
        return overrides

    logger.warning(
        "Kimi-K3.2-Flash MoBA block-sparse attention cannot be captured in a "
        "CUDA/NPU graph: disabling graph capture (lower --context-length to at "
        "most %d, or set SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=dense, to keep it).",
        window,
    )
    overrides["disable_cuda_graph"] = True
    return overrides
