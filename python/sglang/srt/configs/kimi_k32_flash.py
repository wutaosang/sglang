from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.kimi_k3 import KimiK3VisionConfig


class KimiK32FlashTextConfig(PretrainedConfig):
    model_type = "kimi_k32_flash_text"

    def __init__(
        self,
        head_dim: int = 256,
        num_key_value_heads: int = 1,
        hidden_act: str = "silu",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act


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
