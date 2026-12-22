from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.kimi_k3 import KimiK3VisionConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.runtime_context import linear_attn_tp_size


class KimiK32FlashTextConfig(KimiLinearConfig):
    model_type = "kimi_k32_flash_text"

    def __init__(
        self,
        head_dim: int = 256,
        num_key_value_heads: int = 1,
        hidden_act: str = "silu",
        model_type: str = "kimi_k32_flash_text",
        **kwargs,
    ):
        super().__init__(
            model_type=model_type,
            head_dim=head_dim,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            **kwargs,
        )

    @property
    def mamba2_cache_params(self) -> KimiLinearCacheParams:
        kda = self.linear_attn_config
        shape = KimiLinearStateShape.create(
            tp_world_size=linear_attn_tp_size(),
            num_heads=kda["num_heads"],
            head_dim=kda["head_v_dim"],
            head_k_dim=kda["head_dim"],
            conv_kernel_size=kda["short_conv_kernel_size"],
        )
        return KimiLinearCacheParams(shape=shape, layers=self.linear_layer_ids)


class KimiK32FlashConfig(PretrainedConfig):
    """Checkpoint metadata for Kimi K3.2 Flash."""

    model_type = "kimi_k32_flash"
    sub_configs = {
        "text_config": KimiK32FlashTextConfig,
        "vision_config": KimiK3VisionConfig,
    }

    def __init__(
        self,
        text_config: dict | KimiK32FlashTextConfig | None = None,
        vision_config: dict | KimiK3VisionConfig | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.text_config = (
            text_config
            if isinstance(text_config, KimiK32FlashTextConfig)
            else KimiK32FlashTextConfig(**(text_config or {}))
        )
        self.vision_config = (
            vision_config
            if isinstance(vision_config, KimiK3VisionConfig)
            else KimiK3VisionConfig(**(vision_config or {}))
        )
        if hasattr(self.text_config, "hidden_size"):
            self.vision_config.text_hidden_size = self.text_config.hidden_size
