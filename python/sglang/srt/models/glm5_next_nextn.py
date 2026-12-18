# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import copy
import glob
import json
import logging
import os
import struct

from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.utils import WeightsMapper


# Truncated deployments keep only a few target layers but the checkpoint still
# stores the MTP block at its physical layer index (e.g. 78). The draft-local
# runtime index stays 0; the physical id only names weights/quant descriptions.
_MTP_LAYER_ID_CACHE: dict[str, int] = {}


def _probe_mtp_layer_id(model_path: str | None) -> int | None:
    if not model_path or not os.path.isdir(model_path):
        return None
    if model_path in _MTP_LAYER_ID_CACHE:
        return _MTP_LAYER_ID_CACHE[model_path]
    found = None
    for path in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        try:
            with open(path, "rb") as fh:
                header_len = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(header_len))
        except (OSError, ValueError, struct.error):
            continue
        for key in header:
            if key.endswith(".enorm.weight") and ".layers." in key:
                try:
                    found = int(key.split(".layers.")[-1].split(".")[0])
                except ValueError:
                    found = None
                break
        if found is not None:
            break
    _MTP_LAYER_ID_CACHE[model_path] = found
    return found


def _resolve_mtp_layer_id(config) -> int:
    text_config = getattr(config, "text_config", config)
    explicit = getattr(text_config, "mtp_layer_id", None)
    if explicit is None:
        explicit = getattr(config, "mtp_layer_id", None)
    if explicit is not None:
        return int(explicit)

    model_path = getattr(config, "_name_or_path", None) or getattr(
        text_config, "_name_or_path", None
    )
    if not model_path:
        try:
            from sglang.srt.runtime_context import get_model

            model_path = get_model().model_path
        except Exception:
            model_path = None
    probed = _probe_mtp_layer_id(model_path)
    if probed is not None:
        return probed
    return int(text_config.num_hidden_layers)


def _build_glm_csa_mtp_decoder(config, layer_id, **kwargs):
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer

    return Glm5NextDecoderLayer(config, layer_id, **kwargs)


logger = logging.getLogger(__name__)


class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCausalLMNextN):
    def prepare_cp_inputs(self, forward_batch, **kwargs):
        # The worker has rotated the target's multimodal embeddings per request.
        # Fill each appended token while indices still address full sequences,
        # then let the runner shard embeddings and target states together.
        input_embeds = self.model.embed_input_ids(
            forward_batch.input_ids, forward_batch
        )
        return input_embeds, forward_batch.positions, {}

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
        n = _resolve_mtp_layer_id(config)
        # lookups arrive as checkpoint and normalized names, so every rule has both forms
        draft_rules: dict[str, str] = {}
        for ckpt_prefix in (f"model.language_model.layers.{n}", f"model.layers.{n}"):
            # eh_proj/enorm/hnorm sit beside the block under `model`, not in `decoder`
            draft_rules[f"{ckpt_prefix}.eh_proj"] = "model.eh_proj"
            draft_rules[f"{ckpt_prefix}.enorm"] = "model.enorm"
            draft_rules[f"{ckpt_prefix}.hnorm"] = "model.hnorm"
            # Match the component boundary: a relocated MTP at layer 5
            # must not claim descriptions for target layers 50 through 59.
            draft_rules[f"{ckpt_prefix}."] = "model.decoder."
        # target rules still normalize the non-draft layers and vision tower in `exclude`
        return Glm5NextForConditionalGeneration.hf_to_sglang_mapper | WeightsMapper(
            orig_to_new_substr=draft_rules,
            orig_to_new_suffix={
                f"model.layers.{n}": "model.decoder",
                f"model.layers.{n}*": "model.decoder*",
            },
        )

    def _resolve_nextn_quant_config(self, config, quant_config):
        """Mixed checkpoints list the BF16 NextN block in ``quantization_config.ignore``;
        inheriting global FP8 quantization would corrupt its QKV weights."""
        raw_quant_config = getattr(config, "quantization_config", None) or {}
        if hasattr(raw_quant_config, "to_dict"):
            raw_quant_config = raw_quant_config.to_dict()
        ignored = (
            raw_quant_config.get("ignore") or ()
            if isinstance(raw_quant_config, dict)
            else ()
        )
        nextn_layer_id = getattr(config, "mtp_layer_id", None)
        if nextn_layer_id is None:
            nextn_layer_id = _resolve_mtp_layer_id(config)
        for prefix in ("model.layers", "model.language_model.layers"):
            nextn_layer_pattern = f"{prefix}.{nextn_layer_id}.*"
            if nextn_layer_pattern in ignored:
                logger.warning(
                    "GLM5 NextN layer %s is checkpoint-declared unquantized; "
                    "using BF16 draft modules",
                    nextn_layer_pattern,
                )
                return None
        return super()._resolve_nextn_quant_config(config, quant_config)

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        text_config = getattr(config, "text_config", config)
        mtp_layer_id = _resolve_mtp_layer_id(config)
        # The draft is a standalone copy: give it its physical MTP layer id for
        # weight/quant names and swap in the checkpoint-matching CSA decoder.
        # The checkpoint MTP block has no hc_* tensors, so it uses a plain
        # residual instead of the target's multi-stream mHC.
        draft_config = copy.copy(text_config)
        draft_config.mtp_layer_id = mtp_layer_id
        draft_config.nextn_decoder_factory = _build_glm_csa_mtp_decoder
        draft_config.mhc = False
        if hasattr(draft_config, "is_csa"):
            draft_config.is_csa = True
        super().__init__(
            draft_config,
            quant_config=quant_config,
            prefix=prefix,
        )

    @property
    def uses_csa_draft_metadata(self) -> bool:
        # The MTP decoder can differ from the target's attention layers.
        decoder = self.model.decoder
        return decoder.is_csa and not decoder.is_linear_attn

    def precompile_kernels_after_loading(self) -> None:
        # Reuse the target-side MegaMoE shared-expert fusion for the draft so
        # its MTP layer also feeds shared experts into the in-kernel path.
        Glm5NextForConditionalGeneration.precompile_kernels_after_loading(self)

    def load_weights(self, weights):
        if not hasattr(self, "fuse_qkv_a_proj"):
            self.fuse_qkv_a_proj = getattr(self.config, "q_lora_rank", None) is not None
        layer_id = getattr(
            self.config, "mtp_layer_id", self.config.num_hidden_layers
        )
        layer_prefixes = (
            f"model.layers.{layer_id}.",
            f"model.language_model.layers.{layer_id}.",
        )
        nextn_weights = (
            (name, weight)
            for name, weight in weights
            if name.startswith(layer_prefixes)
        )
        return Glm5NextForConditionalGeneration.load_weights(
            self, nextn_weights, is_nextn=True
        )


EntryClass = [Glm5NextForConditionalGenerationNextN]
