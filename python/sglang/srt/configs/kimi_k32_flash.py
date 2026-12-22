# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.2-Flash configuration.

Kimi-K3.2-Flash keeps the Kimi-K3 hybrid stack (KDA linear attention on the
non-full layers, attention-residual blocks, latent MoE) but replaces the MLA
full-attention layers with a NoPE multi-query attention layer whose KV is
selected block-sparsely (MoBA).

Two configs are needed:

* ``KimiK32FlashTextConfig`` - the text backbone. It extends the shared
  ``KimiLinearConfig`` (the same class Kimi-Linear / Kimi-K3 use) so every
  hybrid-cache / KDA helper keeps working, and adds the ``moba_config`` block
  selection parameters.
* ``KimiK32FlashConfig`` - the multimodal wrapper (MoonViT3d tower + text
  backbone), reusing ``KimiK3VisionConfig`` verbatim since the vision tower
  shape is unchanged from Kimi-K3.
"""

from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.kimi_k3 import KimiK3VisionConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig

# Defaults of the full-attention (Kimi-K3.2-Flash MoBA) layers. They are class
# attributes in the reference implementation rather than checkpoint keys.
_K32FULL_ATTN_HEAD_DIM = 256
_K32FULL_ATTN_NUM_KV_HEADS = 1


class KimiK32FlashTextConfig(KimiLinearConfig):
    """Text backbone config for Kimi-K3.2-Flash."""

    model_type = "kimi_k32_flash_text"
    head_dim = _K32FULL_ATTN_HEAD_DIM
    num_key_value_heads = _K32FULL_ATTN_NUM_KV_HEADS

    def __init__(
        self,
        moba_config: dict | None = None,
        head_dim: int | None = None,
        num_key_value_heads: int | None = None,
        hidden_act: str = "silu",
        use_grouped_topk: bool = False,
        latent_moe_use_norm: bool = True,
        **kwargs,
    ):
        # The checkpoint's nested text_config repeats ``model_type``; the class
        # fixes it, so accept and drop the copy instead of forwarding it twice.
        kwargs.pop("model_type", None)
        super().__init__(
            model_type="kimi_k32_flash_text",
            head_dim=_K32FULL_ATTN_HEAD_DIM if head_dim is None else head_dim,
            num_key_value_heads=(
                _K32FULL_ATTN_NUM_KV_HEADS
                if num_key_value_heads is None
                else num_key_value_heads
            ),
            hidden_act=hidden_act,
            # Kimi-K3.2-Flash routes with a sigmoid over all experts plus the
            # correction bias; there are no expert groups.
            use_grouped_topk=use_grouped_topk,
            # The routed experts read a normalized latent.
            latent_moe_use_norm=latent_moe_use_norm,
            **kwargs,
        )

        # MoBA block selection on the full-attention layers: every query attends
        # to ``topk`` KV blocks of ``block_size`` tokens. The block holding the
        # query itself (the last, partially filled one) is always attended
        # densely, so ``topk - 1`` historical blocks are selected.
        self.moba_config = dict(moba_config or {})

        full_attn_layers = (
            () if self.linear_attn_config is None else self.full_attention_layer_ids
        )
        if full_attn_layers and (self.moba_block_size <= 0 or self.moba_topk <= 0):
            raise ValueError(
                "Kimi-K3.2-Flash has full-attention layers but no usable MoBA "
                f"config; got moba_config={self.moba_config}."
            )

    @property
    def moba_block_size(self) -> int:
        """Tokens per KV block for MoBA routing (0 disables MoBA)."""
        return int(self.moba_config.get("block_size", 0) or 0)

    @property
    def moba_topk(self) -> int:
        """KV blocks a query attends to, including its own partial block."""
        return int(self.moba_config.get("topk", 0) or 0)

    @property
    def moba_history_blocks(self) -> int:
        """Selectable historical blocks per query."""
        return max(self.moba_topk - 1, 0)

    @property
    def moba_window_tokens(self) -> int:
        """Context a query reads once the selection saturates."""
        return self.moba_block_size * self.moba_topk


class KimiK32FlashConfig(PretrainedConfig):
    """Multimodal config: MoonViT3d tower + Kimi-K3.2-Flash text backbone."""

    model_type = "kimi_k32_flash"

    def __init__(
        self,
        text_config: dict | KimiK32FlashTextConfig | None = None,
        vision_config: dict | KimiK3VisionConfig | None = None,
        ignore_index: int = -100,
        media_placeholder_token_id: int = 163605,
        pad_token_id: int = 0,
        image_placeholder: str = "<|kimi_image_placeholder|>",
        language_only: bool = False,
        encoder_only: bool = False,
        **kwargs,
    ):
        if text_config is None:
            self.text_config = KimiK32FlashTextConfig()
        elif isinstance(text_config, dict):
            self.text_config = KimiK32FlashTextConfig(**text_config)
        else:
            self.text_config = text_config

        if vision_config is None:
            self.vision_config = KimiK3VisionConfig()
        elif isinstance(vision_config, dict):
            self.vision_config = KimiK3VisionConfig(**vision_config)
        else:
            self.vision_config = vision_config

        # The projector maps merged patches straight into the text width.
        if self.vision_config.text_hidden_size != self.text_config.hidden_size:
            self.vision_config.text_hidden_size = self.text_config.hidden_size

        self.ignore_index = ignore_index
        self.media_placeholder_token_id = media_placeholder_token_id
        self.image_placeholder = image_placeholder
        # Splitting the tower and the text stack over separate servers (PD
        # disaggregation / encoder-only deployments) is driven by these flags.
        self.language_only = language_only
        self.encoder_only = encoder_only

        if getattr(self.text_config, "quantization_config", None) is not None:
            self.quantization_config = self.text_config.quantization_config

        super().__init__(pad_token_id=pad_token_id, **kwargs)

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size
