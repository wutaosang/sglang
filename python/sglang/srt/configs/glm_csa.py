"""Config classes for GLM-CSA (g123).

The checkpoint is a hybrid KDA + CSA model.  Most of the text config is the
same as GLM-5.3-Flash, but the full-attention layers use CSA instead of MLA and
the field names differ (``n_heads`` / ``rope_head_dim`` / ``compress_ratio``).
This module normalizes those names into the fields the runtime already reads.
"""

from typing import Any, Dict, Optional

from sglang.srt.configs.glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)


def _normalize_text_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    kw = dict(kwargs)

    n_heads = kw.pop("n_heads", None)
    if n_heads is not None:
        kw.setdefault("num_attention_heads", n_heads)

    head_dim = kw.get("head_dim")
    rope_head_dim = kw.pop("rope_head_dim", kw.get("qk_rope_head_dim", 0))
    # g123 sets use_rope=false: the reference drops the RoPE tail entirely.
    if not kw.get("use_rope", True):
        rope_head_dim = 0
    if head_dim is not None:
        kw.setdefault("qk_rope_head_dim", rope_head_dim)
        kw.setdefault("qk_nope_head_dim", head_dim - rope_head_dim)
        kw.setdefault("v_head_dim", head_dim)
    kw.setdefault("num_key_value_heads", 1)

    if "norm_eps" in kw:
        kw.setdefault("rms_norm_eps", kw.pop("norm_eps"))
    if "swiglu_clamp_limit" in kw:
        kw.setdefault("swiglu_limit", kw.pop("swiglu_clamp_limit"))
    if kw.get("swiglu_soft_clamp"):
        kw.setdefault("swiglu_limit", 10.0)

    linear_attn_config = kw.get("linear_attn_config")
    if isinstance(linear_attn_config, dict):
        linear_attn_config = dict(linear_attn_config)
        if "gate_lower_bound" not in linear_attn_config:
            if linear_attn_config.get("safe_gate"):
                linear_attn_config["gate_lower_bound"] = linear_attn_config.get(
                    "safe_gate_lower_bound"
                )
            elif kw.get("linear_safe_gate"):
                linear_attn_config["gate_lower_bound"] = kw.get(
                    "linear_safe_gate_lower_bound"
                )
        kw["linear_attn_config"] = linear_attn_config

    num_layers = kw.get("num_hidden_layers")
    if num_layers is not None and isinstance(linear_attn_config, dict):
        full_layers = list(linear_attn_config.get("full_attn_layers") or [])
        full_set = set(full_layers)
        compress_ratios = [
            2 if layer_id in full_set else 0 for layer_id in range(num_layers)
        ]
        if kw.get("num_nextn_predict_layers", 0):
            compress_ratios.append(2)
        kw.setdefault("compress_ratios", compress_ratios)
        kw.setdefault("kv_source_layer_ids", full_layers)
        kw.setdefault("index_source_layer_ids", full_layers)

    # Raw CSA KV uses the hybrid token window.
    kw["sliding_window"] = 2 * int(kw.get("compress_ratio", 2)) - 1
    kw.setdefault("rope_scaling", None)
    kw.setdefault("is_csa", True)
    return kw


class GlmCsaTextConfig(Glm5NextTextConfig):
    model_type = "glm_csa_text"

    def __init__(self, **kwargs):
        super().__init__(**_normalize_text_kwargs(kwargs))


class GlmCsaVisionConfig(Glm5NextVisionConfig):
    model_type = "glm5next_vision"

    def __init__(self, swiglu_limit: Optional[float] = 10.0, **kwargs):
        super().__init__(swiglu_limit=swiglu_limit, **kwargs)


class GlmCsaConfig(Glm5NextConfig):
    model_type = "glm_csa"
    sub_configs = {
        "vision_config": GlmCsaVisionConfig,
        "text_config": GlmCsaTextConfig,
    }
