"""DeepGEMM-Ascend ``fp8_fp4_mega_moe`` integration for ``ascend_ops`` decode.

The kernel fuses EP dispatch, both expert GEMMs, SwiGLU + FP8 requantisation and
the combine into one 32-core kernel. It consumes MXFP4 routed-expert weights and
FP8 (E4M3 + 1x32 UE8M0) activations, so it is only wired for the ``deepgemm``
decode mode on Ascend 950 (arch35).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

logger = logging.getLogger(__name__)

# SymmBuffer handles cannot cross a torch.compile graph, so the custom op takes
# an integer id and resolves the process-group-owned buffer here.
_SYMM_BUFFERS: dict[int, object] = {}
_SYMM_BUFFER_IDS: dict[tuple, int] = {}
_NEXT_BUFFER_ID = 0
_LOGGED_FIRST_CALL = False


def deep_gemm_decode_enabled() -> bool:
    """Whether the active ``ascend_ops`` config selects the DeepGEMM decode path."""
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )

    return (
        get_moe_a2a_backend().is_ascend_ops()
        and get_moe_ascend_ops_config().uses_deep_gemm
    )


def _e8m0_scale_to_int16(scale: torch.Tensor) -> torch.Tensor:
    """Return the packed two-UE8M0-per-int16 scale layout the kernel expects."""
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _decode_fp32_mxfp_scale,
    )

    if scale.dtype == torch.float32:
        scale = _decode_fp32_mxfp_scale(scale)
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    return scale.contiguous().view(torch.int16)


def _transform_weight(weight: torch.Tensor, scale: torch.Tensor):
    """Transform one checkpoint-layout (packed FP4, E8M0) expert group."""
    import deep_gemm

    weight = weight.contiguous()
    if weight.dtype == torch.uint8:
        weight = weight.view(torch.int8)
    sf = _e8m0_scale_to_int16(scale)
    # ``transform_weights_for_mega_moe`` transforms an (l1, l2) pair; pass the
    # same group twice and keep only the slot we need. This avoids holding the
    # raw pre-CANN copy of both expert groups alive at the same time.
    (l1_w, l1_sf), (l2_w, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
        (weight, sf), (weight, sf)
    )
    return (l1_w, l1_sf), (l2_w, l2_sf)


def build_deep_gemm_mega_moe_weights(
    layer: torch.nn.Module,
    weight_prefix: str,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    """Build the DeepGEMM layout copy for one expert group (w13 or w2).

    Called before the CANN grouped-matmul transform rewrites the checkpoint
    tensors, so ``weight``/``scale`` are still packed FP4 + E8M0 bytes.
    """
    if not deep_gemm_decode_enabled():
        return
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return

    (l1_w, l1_sf), (l2_w, l2_sf) = _transform_weight(weight, scale)
    if weight_prefix == "w13":
        out_w, out_sf = l1_w, l1_sf
        layer.dg_mega_l1_weights = (out_w, out_sf)
    else:
        out_w, out_sf = l2_w, l2_sf
        layer.dg_mega_l2_weights = (out_w, out_sf)
    layer.register_parameter(
        f"dg_mega_{weight_prefix}_weight",
        torch.nn.Parameter(out_w, requires_grad=False),
    )
    layer.register_parameter(
        f"dg_mega_{weight_prefix}_weight_sf",
        torch.nn.Parameter(out_sf, requires_grad=False),
    )
    dispatcher = getattr(layer, "dispatcher", None)
    if (
        dispatcher is not None
        and getattr(layer, "dg_mega_l1_weights", None) is not None
        and getattr(layer, "dg_mega_l2_weights", None) is not None
    ):
        dispatcher._deep_gemm_ready = True


def _symm_buffer_key(group, capacity, config, num_shared_experts):
    return (
        id(group),
        capacity,
        config.num_experts,
        config.top_k,
        config.hidden_size,
        config.intermediate_size_per_partition,
        num_shared_experts,
    )


def _get_symm_buffer(group, capacity, config, num_shared_experts):
    key = _symm_buffer_key(group, capacity, config, num_shared_experts)
    buf_id = _SYMM_BUFFER_IDS.get(key)
    if buf_id is not None:
        return _SYMM_BUFFERS[buf_id], buf_id

    import deep_gemm

    backend = group._get_backend(torch.device("npu"))
    rank = torch.distributed.get_rank(group)
    # DeepGEMM looks up an already-initialised HCCL communicator.
    if hasattr(backend, "get_hccl_comm_name"):
        try:
            backend.get_hccl_comm_name(rank, init_comm=True)
        except TypeError:
            backend.get_hccl_comm_name(rank)

    buffer = deep_gemm.SymmBuffer(
        group,
        num_experts=config.num_experts,
        num_max_tokens_per_rank=capacity,
        num_topk=config.top_k,
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        num_shared_experts=num_shared_experts,
        mma_type="fp8xfp4",
        activation="swiglu",
    )
    global _NEXT_BUFFER_ID
    buf_id = _NEXT_BUFFER_ID
    _NEXT_BUFFER_ID += 1
    _SYMM_BUFFERS[buf_id] = buffer
    _SYMM_BUFFER_IDS[key] = buf_id
    logger.info(
        "Created DeepGEMM MegaMoE SymmBuffer: %.2f MiB (experts=%d, cap=%d, "
        "topk=%d, hidden=%d, intermediate=%d)",
        buffer.num_bytes / (1 << 20),
        config.num_experts,
        capacity,
        config.top_k,
        config.hidden_size,
        config.intermediate_size_per_partition,
    )
    return buffer, buf_id


@torch.library.custom_op("sglang::npu_deep_gemm_mega_moe", mutates_args=("y",))
def _deep_gemm_mega_moe_op(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_w: torch.Tensor,
    l1_sf: torch.Tensor,
    l2_w: torch.Tensor,
    l2_sf: torch.Tensor,
    y: torch.Tensor,
    buf_id: int,
    activation_clamp: float,
    low_latency: bool,
) -> None:
    import deep_gemm

    buffer = _SYMM_BUFFERS[buf_id]
    num_tokens = x.shape[0]
    if num_tokens > 0:
        import torch_npu

        x_fp8, x_sf8 = torch_npu.npu_dynamic_mx_quant(
            x, dst_type=torch.float8_e4m3fn
        )
        buffer.x[:num_tokens].copy_(x_fp8)
        # mxscale is [T, H/64, 2] uint8; packing the trailing pair as int16
        # yields [T, H/64, 1], so flatten it back to the buffer's [T, H/64].
        buffer.x_sf[:num_tokens].copy_(
            x_sf8.view(torch.int16).reshape(num_tokens, -1)
        )
        buffer.topk_idx[:num_tokens].copy_(topk_ids)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)
    else:
        # An empty rank must still enter the collective. Feed one ignored route
        # so the kernel's single dummy row contributes nothing.
        buffer.topk_idx[0].fill_(-1)
        buffer.topk_weights[0].zero_()

    deep_gemm.fp8_fp4_mega_moe(
        y,
        (l1_w, l1_sf),
        (l2_w, l2_sf),
        buffer,
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
        low_latency=low_latency,
    )


@_deep_gemm_mega_moe_op.register_fake
def _deep_gemm_mega_moe_op_fake(
    x,
    topk_ids,
    topk_weights,
    l1_w,
    l1_sf,
    l2_w,
    l2_sf,
    y,
    buf_id,
    activation_clamp,
    low_latency,
):
    return None


def run_deep_gemm_mega_moe(
    x: torch.Tensor, config: "MoeRunnerConfig", state
) -> torch.Tensor:
    """Run the fused kernel and return the already-combined rows."""
    layer = config.layer
    l1_weights = getattr(layer, "dg_mega_l1_weights", None)
    l2_weights = getattr(layer, "dg_mega_l2_weights", None)
    if l1_weights is None or l2_weights is None:
        raise RuntimeError(
            "decode=deepgemm requires DeepGEMM-layout expert weights; the "
            "checkpoint must be W4A8 MXFP4 (packed E2M1 + E8M0 1x32)."
        )

    # ``allocate_deep_gemm_mega_moe_buffers`` resolves this before graph
    # capture. The fallback keeps eager calls working but must not run inside a
    # captured graph (it creates a process-group buffer).
    buf_id = getattr(layer, "_dg_mega_buf_id", None)
    if buf_id is None:
        _, buf_id = _get_symm_buffer(
            state.group,
            state.buffer_capacity,
            config,
            state.num_shared_experts,
        )
        layer._dg_mega_buf_id = buf_id

    num_tokens = x.shape[0]
    if num_tokens > 0:
        topk_ids = state.topk_ids.to(torch.int64).contiguous()
        topk_weights = state.topk_weights.to(torch.float32).contiguous()
    else:
        topk_ids = torch.full(
            (1, config.top_k), -1, dtype=torch.int64, device=x.device
        )
        topk_weights = torch.zeros(
            (1, config.top_k), dtype=torch.float32, device=x.device
        )

    # DeepGEMM requires a non-null output pointer even for an empty rank.
    y = torch.empty(
        (max(num_tokens, 1), config.hidden_size),
        dtype=torch.bfloat16,
        device=x.device,
    )

    clamp = config.swiglu_limit
    if clamp is None:
        clamp = config.gemm1_clamp_limit
    activation_clamp = float(clamp) if clamp is not None else float("inf")

    global _LOGGED_FIRST_CALL
    if not _LOGGED_FIRST_CALL:
        _LOGGED_FIRST_CALL = True
        logger.info(
            "DeepGEMM MegaMoE decode: tokens=%d, buf_id=%d, clamp=%s, "
            "l1=%s l2=%s",
            num_tokens,
            buf_id,
            activation_clamp,
            tuple(l1_weights[0].shape),
            tuple(l2_weights[0].shape),
        )

    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    _deep_gemm_mega_moe_op(
        x,
        topk_ids,
        topk_weights,
        l1_w,
        l1_sf,
        l2_w,
        l2_sf,
        y,
        buf_id,
        activation_clamp,
        True,
    )
    return y[:num_tokens]


def allocate_deep_gemm_mega_moe_buffers(model: torch.nn.Module) -> None:
    """Allocate the symmetric EP buffers before the KV cache is sized."""
    if not deep_gemm_decode_enabled():
        return
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    if not is_npu_arch35():
        return

    capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
    total_bytes = 0
    seen = set()
    for module in model.modules():
        if not isinstance(module, DeepseekV2MoE):
            continue
        experts = module.experts
        if getattr(experts, "dg_mega_l1_weights", None) is None:
            continue
        config = getattr(experts, "moe_runner_config", None)
        dispatcher = getattr(experts, "dispatcher", None)
        if config is None or dispatcher is None:
            continue
        buffer, buf_id = _get_symm_buffer(
            dispatcher.ep_group, capacity, config, 0
        )
        experts._dg_mega_buf_id = buf_id
        if buf_id not in seen:
            seen.add(buf_id)
            total_bytes += buffer.num_bytes
    if seen:
        logger.info(
            "DeepGEMM MegaMoE symmetric buffers resident before KV cache "
            "sizing: %d, %.2f MiB",
            len(seen),
            total_bytes / (1 << 20),
        )


def destroy_deep_gemm_mega_moe_buffers() -> None:
    if not _SYMM_BUFFERS:
        return
    if is_npu():
        torch.npu.synchronize()
    for buffer in _SYMM_BUFFERS.values():
        buffer.destroy()
    _SYMM_BUFFERS.clear()
    _SYMM_BUFFER_IDS.clear()
