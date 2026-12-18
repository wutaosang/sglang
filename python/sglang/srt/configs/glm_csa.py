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

    # Transformers validates these tables before the runtime builds layers.
    num_layers = kw.get("num_hidden_layers")
    if num_layers is not None:
        for name in ("layer_types", "mlp_layer_types"):
            if kw.get(name) is not None:
                kw[name] = kw[name][:num_layers]

    # g123 has no sliding-window branch; keep the field present for the generic
    # model-config code but do not advertise hybrid SWA.
    kw.setdefault("sliding_window", 0)
    kw.setdefault("rope_scaling", None)
    kw.setdefault("is_csa", True)
    return kw


class GlmCsaTextConfig(Glm5NextTextConfig):
    model_type = "glm_csa_text"

    def __init__(self, **kwargs):
        kw = _normalize_text_kwargs(kwargs)
        # Let GLM5 derive its default split from layer_types when the checkpoint
        # only specifies KDA geometry. Explicit layer IDs take precedence.
        linear = kw.get("linear_attn_config") or {}
        kda = linear.get("kda_layers")
        full = linear.get("full_attn_layers")
        infer_split = kda is None and full is None
        if infer_split:
            kw.pop("linear_attn_config", None)
        super().__init__(**kw)
        target = set(range(self.num_hidden_layers))
        if infer_split:
            self.linear_attn_config.update(linear)
            kda = self.linear_attn_config["kda_layers"]
        if kda is None:
            kda = target.difference(full)
        if full is None:
            full = target.difference(kda)
        full = sorted(target.intersection(full))
        self.linear_attn_config["kda_layers"] = sorted(target.intersection(kda))
        self.linear_attn_config["full_attn_layers"] = full

        for name in ("kv_source_layer_ids", "index_source_layer_ids"):
            sources = kw.get(name)
            setattr(
                self,
                name,
                full if sources is None else [i for i in sources if i in target],
            )

        # The next layer in an untrimmed table can be KDA. The logical MTP
        # immediately after the retained target layers always uses CSA.
        full_set = set(full)
        ratios = list((kw.get("compress_ratios") or ())[: self.num_hidden_layers])
        ratios.extend(
            2 if i in full_set else 0
            for i in range(len(ratios), self.num_hidden_layers)
        )
        if self.num_nextn_predict_layers:
            ratios.append(2)
        self.compress_ratios = ratios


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

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        # Keep GLM5's config construction on Transformers versions that
        # generate a new dataclass initializer for subclasses. Flat GLM-CSA
        # checkpoints also carry CSA-specific fields outside the GLM5 list.
        if text_config is None:
            text_config = GlmCsaTextConfig(
                **{k: v for k, v in kwargs.items() if k != "model_type"}
            )
            for name in (
                "layer_types",
                "mlp_layer_types",
                "kv_source_layer_ids",
                "index_source_layer_ids",
                "compress_ratios",
            ):
                if name in kwargs:
                    kwargs[name] = getattr(text_config, name)
        super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)
