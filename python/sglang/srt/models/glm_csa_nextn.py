"""The single GLM-CSA NextN layer for speculative decoding."""

from __future__ import annotations

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
from sglang.srt.models.glm5_next import (
    Glm5NextDecoderLayer,
    Glm5NextForConditionalGeneration,
)
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN


class GlmCsaModelNextN(DeepseekModelNextN):
    """NextN input and output heads around a single CSA decoder layer."""

    @staticmethod
    def _layer_prefix(config, prefix):
        # The decoder's logical layer id is zero. Quantization entries retain
        # the full checkpoint's layer prefix.
        return add_prefix(f"layers.{config.num_hidden_layers}", prefix)

    def _make_eh_proj(self, config, quant_config, prefix):
        return ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", self._layer_prefix(config, prefix)),
        )

    def _make_decoder(self, config, quant_config, moe_quant_config_override, prefix):
        return Glm5NextDecoderLayer(
            config,
            layer_id=0,
            quant_config=quant_config,
            moe_quant_config_override=moe_quant_config_override,
            is_nextn=True,
            prefix=self._layer_prefix(config, prefix),
            alt_stream=self.alt_stream,
        )


class GlmCsaForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    nextn_model_cls = GlmCsaModelNextN
    packed_modules_mapping = Glm5NextForConditionalGeneration.packed_modules_mapping

    @classmethod
    def get_hf_to_sglang_mapper(cls, config):
        # Preserve checkpoint layer ids when the loader maps quantization keys.
        # The inherited load_weights maps the layer to model.decoder.
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        return Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @property
    def routed_experts_weights_of_layer(self):
        return {0: self.model.decoder.mlp.get_moe_weights()}

    def supports_forward_kv_only(self, *, kv_cache_dtype: torch.dtype) -> bool:
        return False

    def post_load_weights(self, is_nextn=True, weight_names=None):
        """The CSA decoder's weights are ready to use after loading."""


EntryClass = [GlmCsaForConditionalGenerationNextN]
