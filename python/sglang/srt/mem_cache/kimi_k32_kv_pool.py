"""Eligibility for the K3.2 shared-K/V KV pool.

K3.2 full-attention layers are single-head MQA with K == V.  The regular NPU
MHA pool allocates separate K and V tensors, doubling the long-context cache.
The shared pool stores one BF16/FP16 tensor and exposes it for both reads and
writes.  Quantized KV, HiCache, PD, HND, ModelSlim and speculative paths keep
their existing pools until they have their own validation.
"""

from __future__ import annotations

import torch

from sglang.srt.configs.model_config import is_kimi_k32_flash
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_memory, get_spec
from sglang.srt.utils import is_npu


def kimi_k32_shared_kv_bytes_per_token(
    *,
    num_kv_heads: int,
    head_dim: int,
    num_layers: int,
    element_size: int,
) -> int:
    """Bytes reserved per token by the single-copy K=V NPU pool.

    K3.2 full-attention layers have identical K and V tensors, so the cell
    size must count one ``head_dim`` slice per layer rather than K + V.
    """
    if min(num_kv_heads, head_dim, num_layers, element_size) <= 0:
        raise ValueError(
            "Kimi-K3.2-Flash shared KV capacity requires positive head, "
            "layer, and element sizes."
        )
    return int(num_kv_heads * head_dim * num_layers * element_size)


def use_kimi_k32_shared_kv_pool(
    *,
    model_config,
    kv_cache_dtype: torch.dtype,
    is_draft_worker: bool,
    modelslim_cache_layout,
    kv_shard_rank,
) -> bool:
    if not is_npu() or not is_kimi_k32_flash(model_config.hf_config):
        return False
    # The shared layout is valid only for the single-KV-head K=V MoBA layers.
    if getattr(model_config, "num_key_value_heads", None) != 1:
        return False
    if kv_cache_dtype not in (torch.bfloat16, torch.float16):
        return False
    if is_draft_worker:
        return False
    if modelslim_cache_layout is not None or kv_shard_rank is not None:
        return False
    if envs.SGLANG_USE_HND_KVCACHE.get():
        return False
    if get_memory().enable_hierarchical_cache:
        return False
    if get_disagg().disaggregation_mode != "null":
        return False
    spec_algorithm = get_spec().speculative_algorithm
    if spec_algorithm is not None and str(spec_algorithm).upper() not in ("", "NONE"):
        return False
    return True
