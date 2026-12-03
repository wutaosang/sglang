"""Opt-in BF16 LM-head weight layout prepared before graph capture."""

import logging

import torch
import torch_npu

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def prepare_lm_head_layout(model: torch.nn.Module, *, is_draft: bool) -> None:
    enabled = envs.SGLANG_NPU_LM_HEAD_NZ.get()
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] != "lm_head":
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.device.type != "npu":
            continue
        before = torch_npu.get_npu_format(weight)
        if enabled:
            config = getattr(model, "config", None)
            text_config = getattr(config, "text_config", config)
            if getattr(text_config, "tie_word_embeddings", False):
                raise ValueError("LM-head NZ experiment requires untied embeddings")
            if weight.ndim != 2 or weight.dtype != torch.bfloat16:
                raise ValueError("LM-head NZ experiment requires a BF16 2D weight")
            if weight.shape[0] % 16 or weight.shape[1] % 16:
                raise ValueError("LM-head NZ experiment requires aligned dimensions")
            if before != 29:
                with torch.no_grad():
                    weight.data = torch_npu.npu_format_cast(weight.data, 29)
            assert torch_npu.get_npu_format(weight) == 29
        logger.info(
            "LM_HEAD_LAYOUT draft=%s module=%s enabled=%s format=%s->%s shape=%s",
            is_draft,
            name,
            enabled,
            before,
            torch_npu.get_npu_format(weight),
            tuple(weight.shape),
        )
