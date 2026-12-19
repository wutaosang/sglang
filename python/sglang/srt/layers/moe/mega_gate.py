from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.moe.topk import (
    TopKConfig,
    _post_process_topk_ids,
    apply_routing_simulation,
    routing_simulation_enabled,
)
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import is_npu

_is_npu = is_npu()

# Per-forward cache of the gate's row masks, installed by mega_gate_forward_scope.
_ROW_MASKS_ATTR = "_mega_gate_row_masks"
# Sampled once per forward scope: stream-capture mode changes per layer under
# nested scopes, and torch.cuda does not see NPU capture.
_ROW_MASKS_CAPTURING_ATTR = "_mega_gate_row_masks_capturing"

# Expert-count ceilings of the two DeepGEMM builds (layout::kNumMaxExperts on Ascend).
_NUM_MAX_EXPERTS_NPU = 1024
_NUM_MAX_EXPERTS_CUDA = 512

# Ascend: DeepGEMM-Ascend's gate implements the two scoring functions of the NPU router's
# biased noaux_tc path, sqrt(softplus) and sigmoid, for GLM-5.5's model types (glm5_next_text;
# the GLM-CSA checkpoints route with sigmoid).
_NPU_MODEL_TYPES = ("glm5_next_text", "glm_csa_text")
_NPU_SCORING_FUNCS = ("sqrtsoftplus", "sigmoid")


class MegaGateRouting(NamedTuple):
    topk_weights: Optional[torch.Tensor]
    topk_ids: Optional[torch.Tensor]
    routed_scaling_factor: float
    in_buffer: bool


def mega_gate_supported(moe) -> bool:
    if (
        moe.topk.enable_waterfill
        or moe.num_fused_shared_experts
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return False
    if _is_npu:
        # Ascend: DeepGEMM-Ascend's gate serves the noaux_tc routers of GLM-5.5's model types.
        if moe.config.model_type not in _NPU_MODEL_TYPES or moe.is_hash:
            return False
    elif _device_sm // 10 != 10 or moe.config.model_type != "deepseek_v41":
        return False
    weight = moe.gate.weight
    num_experts, hidden = weight.shape
    top_k = moe.config.num_experts_per_tok
    num_max_experts = _NUM_MAX_EXPERTS_NPU if _is_npu else _NUM_MAX_EXPERTS_CUDA
    if (
        weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or hidden % 256 != 0
        or not 0 < num_experts <= num_max_experts
        or num_experts % 4 != 0
        or not 0 < top_k <= min(32, num_experts)
    ):
        return False
    bias_vl = None if moe.is_hash else moe.gate.e_score_correction_bias_vl
    for bias in (moe.gate.e_score_correction_bias, bias_vl):
        if bias is not None and (
            bias.dtype != torch.float32
            or not bias.is_contiguous()
            or bias.shape != (num_experts,)
        ):
            return False
    if moe.is_hash:
        return (
            moe.topk.score_func == "sqrtsoftplus"
            and moe.topk.num_shared_topk_slots == 0
            and moe.topk.topk == top_k
        )
    config = moe.topk.topk_config
    if _is_npu:
        # GLM routes through grouped noaux_tc; a single group is a plain biased top-k, which
        # is what the kernel computes: the pick ranks score + fp32 bias, the weights are the
        # unbiased scores renormalized (score = sqrt(softplus(x)) or sigmoid(x)).
        return (
            config.scoring_func in _NPU_SCORING_FUNCS
            and config.renormalize
            and config.num_shared_topk_slots == 0
            and config.top_k == top_k
            and (not config.use_grouped_topk or config.num_expert_group == 1)
            and config.topk_group in (None, 1)
            and bias_vl is None
            and config.custom_routing_function is None
            and not config.torch_native
        )
    return (
        config.scoring_func == "sqrtsoftplus"
        and config.sqrtsoftplus_log1p
        and config.renormalize
        and config.num_shared_topk_slots == 0
        and config.top_k == top_k
        and not (top_k == 1 and bias_vl is not None)
        and not config.use_grouped_topk
        and config.custom_routing_function is None
        and not config.torch_native
    )


@functools.cache
def _check_npu_deep_gemm() -> None:
    """Ascend, the switch on: fail at the first use, not inside the first kernel, when no
    DeepGEMM build imports."""
    try:
        import deep_gemm  # noqa: F401
    except (ImportError, OSError) as e:
        raise ImportError(
            "SGLANG_NPU_ENABLE_MEGA_GATE is on, but deep_gemm does not import "
            f"({e}); SGLANG_DEEPGEMM_PATH names the directory of a DeepGEMM build"
        ) from e


def should_use_mega_gate(moe, hidden_states: torch.Tensor, forward_batch) -> bool:
    if forward_batch is None:
        return False
    if _is_npu:
        # NEXTN teacher batches use a separate mode, excluded by is_extend()
        # unless requested explicitly. They use the same BF16 gate as decode.
        if not envs.SGLANG_NPU_ENABLE_MEGA_GATE.get():
            return False
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_extend(include_draft_extend_v2=True)):
            return False
        if not moe.mega_gate_supported:
            # A separate draft checkpoint can use a different router from the
            # target. Preserve its previous fallback for unsupported gates.
            if mode.is_draft_extend_v2():
                return False
            raise RuntimeError(
                "SGLANG_NPU_ENABLE_MEGA_GATE is on, but the fused gate does not serve this "
                "MoE (mega_gate_supported); unset it to run the regular router"
            )
        _check_npu_deep_gemm()
        return (
            0 < hidden_states.shape[0]
            and not get_forward().sp_active
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
        )
    if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():
        return False
    # Prefill, decode and verify; draft extend keeps the regular router.
    mode = forward_batch.forward_mode
    # The routing and the Mega-mHC input go to MegaMoE's buffer, sized to its token cap.
    max_rows = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return (
        (mode.is_decode() or mode.is_extend())
        and moe.mega_gate_supported
        and 0 < hidden_states.shape[0] <= max_rows
        and not get_forward().sp_active
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )


def _captures_routed_experts(moe) -> bool:
    return (
        not moe.is_hash
        and moe.topk.topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    )


@functools.lru_cache
def _ones(num_experts: int, device: torch.device) -> torch.Tensor:
    return torch.ones(num_experts, dtype=torch.int32, device=device)


def _physical_dispatch_maps(info) -> tuple[torch.Tensor, torch.Tensor]:
    if info.mega_gate_maps is not None:
        return info.mega_gate_maps
    if info.ep_dispatch_algorithm == "static":
        rank_map = info.partial_logical_to_rank_dispatch_physical_map
        return rank_map.to(torch.int32)[:, None], _ones(len(rank_map), rank_map.device)
    return (
        info.partial_logical_to_all_physical_map.to(torch.int32),
        info.partial_logical_to_all_physical_map_num_valid.to(torch.int32),
    )


def _mega_gate_scope_enabled() -> bool:
    """The fused gate's NPU/CUDA switches differ; the scope must follow the one
    that actually serves this forward."""
    if _is_npu:
        return envs.SGLANG_NPU_ENABLE_MEGA_GATE.get()
    return envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()


@contextmanager
def mega_gate_forward_scope(forward_batch):
    """One model forward: the gate's row masks are built once and shared by its
    MoE layers. Each forward (eager, warmup or graph capture) builds its own."""
    if forward_batch is None or not _mega_gate_scope_enabled():
        yield
        return
    sentinel = object()
    prev_masks = getattr(forward_batch, _ROW_MASKS_ATTR, sentinel)
    prev_capturing = getattr(forward_batch, _ROW_MASKS_CAPTURING_ATTR, sentinel)
    try:
        setattr(forward_batch, _ROW_MASKS_ATTR, {})
        # One driver query per scope instead of one per MoE layer; nested scopes
        # (e.g. decoder replay tail warmup vs capture) sample their own mode.
        setattr(forward_batch, _ROW_MASKS_CAPTURING_ATTR, _stream_is_capturing())
    except (AttributeError, TypeError):
        yield
        return
    try:
        yield
    finally:
        for attr, prev in (
            (_ROW_MASKS_ATTR, prev_masks),
            (_ROW_MASKS_CAPTURING_ATTR, prev_capturing),
        ):
            try:
                if prev is sentinel:
                    delattr(forward_batch, attr)
                else:
                    setattr(forward_batch, attr, prev)
            except AttributeError:
                pass


def _stream_is_capturing() -> bool:
    """Stream-capture query that also works on NPU (torch.cuda does not see it)."""
    if _is_npu:
        try:
            return bool(torch.npu.is_current_stream_capturing())
        except Exception:
            return False
    return bool(torch.cuda.is_current_stream_capturing())


def _gate_row_masks(moe, num_tokens, bound, image_input_ids, device, forward_batch):
    """(valid-row mask, image-token mask) for the gate, built once per forward."""
    cache = getattr(forward_batch, _ROW_MASKS_ATTR, None)
    key = (
        num_tokens,
        id(bound) if bound is not None else None,
        id(image_input_ids) if image_input_ids is not None else None,
        # A graph captured inside a forward (decoder replay tail) builds its own
        # masks; ones from its eager warm-up runs would not be rebuilt on replay.
        isinstance(cache, dict)
        and getattr(forward_batch, _ROW_MASKS_CAPTURING_ATTR, None),
    )
    if isinstance(cache, dict):
        hit = cache.get(key)
        # The cached inputs are held, so their ids cannot be reused this forward.
        if hit is not None and hit[0] is bound and hit[1] is image_input_ids:
            return hit[2], hit[3]
    valid = None
    draft = getattr(forward_batch, "_draft_gate_rows", None)
    owner_rows = getattr(forward_batch, "kda_valid_rows", None)
    if owner_rows is not None:
        valid = owner_rows
    elif draft is not None and draft[0] is bound and draft[1].numel() == num_tokens:
        valid = draft[1]
    elif (
        _is_npu
        and forward_batch is not None
        and forward_batch.forward_mode.is_draft_extend_v2()
        and forward_batch.batch_size > 0
        and forward_batch.input_ids is not None
        and num_tokens == forward_batch.input_ids.numel()
        and num_tokens % forward_batch.batch_size == 0
        and getattr(forward_batch.spec_info, "num_accept_tokens", None) is not None
    ):
        # The prefix bound alone cannot express holes between accepted chains.
        # Only use the owner mask when this MoE still has the local row layout.
        from sglang.srt.model_executor.kda_batch import kda_valid_rows

        if device.type == "npu":
            from sglang.kernels.ops.attention.csa import glm_csa_graph_ops

            if glm_csa_graph_ops.enabled("FUSE_DRAFT_META"):
                from sglang.srt.hardware_backend.npu.glm_draft_ops import teacher_rows

                valid = teacher_rows(forward_batch, num_tokens, bound)
        if valid is None:
            valid = kda_valid_rows(forward_batch, num_tokens)
            if bound is not None:
                valid = valid & (
                    torch.arange(num_tokens, device=device, dtype=torch.int32)
                    < bound.reshape(-1)[:1]
                )
    elif bound is not None:
        valid = (
            torch.arange(num_tokens, device=device, dtype=torch.int32)
            < bound.reshape(-1)[:1]
        )
    image = None
    if image_input_ids is not None:
        image = (image_input_ids[:num_tokens] == moe.config.image_token_id).contiguous()
    if isinstance(cache, dict):
        cache[key] = (bound, image_input_ids, valid, image)
    return valid, image


def run_mega_gate(
    moe, hidden_states, input_ids, buf=None, forward_batch=None
) -> Optional[MegaGateRouting]:
    bound, dispatch_info = moe.topk.routing_inputs()
    if dispatch_info is not None and dispatch_info.ep_dispatch_algorithm in (
        "lp",
        "fake",
    ):
        return None
    if moe.is_hash and input_ids is None:
        return None
    num_tokens = hidden_states.shape[0]
    use_image = (
        not moe.is_hash
        and moe.gate.e_score_correction_bias_vl is not None
        and input_ids is not None
    )
    # Mask graph-padding rows so the gate writes -1 / 0 for them.  The MegaMoE
    # metadata builder scans [0, num_tokens * topk) and skips -1, so padded rows
    # cost no dispatch/GEMM work and the buffer tail never needs clearing.
    valid, image = _gate_row_masks(
        moe,
        num_tokens,
        bound,
        input_ids if use_image else None,
        hidden_states.device,
        forward_batch,
    )
    hash_ids = None
    if moe.is_hash:
        token_ids = input_ids[:num_tokens]
        if valid is not None:
            token_ids = torch.where(valid, token_ids, 0)
        hash_ids = moe.topk.tid2eid[token_ids].to(torch.int64)

    routed_scaling_factor = float(moe.routed_scaling_factor)
    fused_in_topk = moe.routed_scaling_factor_fused_in_topk
    in_buffer = buf is not None and not _captures_routed_experts(moe)
    if in_buffer and getattr(buf, "defer_routed_scale", False):
        routed_scaling_factor = 1.0
    to_physical_map = logical_count = None
    if in_buffer and dispatch_info is not None:
        # NOTE(kpham-sgl): MegaMoE reads physical expert slots from this buffer, so
        # under EPLB the gate must map logical ids in-kernel to stay on this path.
        to_physical_map, logical_count = _physical_dispatch_maps(dispatch_info)
    weights, ids = bf16_mega_gate(
        hidden_states,
        moe.gate.weight,
        moe.config.num_experts_per_tok,
        routed_scaling_factor=(
            routed_scaling_factor if in_buffer or fused_in_topk else 1.0
        ),
        ep_rank=get_parallel().moe_ep_rank,
        scoring_func=(
            moe.topk.score_func if moe.is_hash else moe.topk.topk_config.scoring_func
        ),
        bias=moe.gate.e_score_correction_bias,
        image_bias=moe.gate.e_score_correction_bias_vl if image is not None else None,
        image_token_mask=image,
        valid_token_mask=valid,
        hash_topk_ids=hash_ids,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        out=(
            (buf.topk_idx[:num_tokens], buf.topk_weights[:num_tokens])
            if in_buffer
            else None
        ),
        # Ascend's MatMulV3 gate materializes bf16 logits; MC2 dispatch takes int32 ids.
        # Writing straight into the MegaMoE SymmBuffer needs its int64 topk_idx layout.
        ids_dtype=(
            torch.int64
            if in_buffer
            else (torch.int32 if _is_npu else torch.int64)
        ),
        round_logits_to_bf16=_is_npu,
        num_token_non_padded=bound if _is_npu else None,
    )
    if not moe.is_hash and routing_simulation_enabled():
        top_k = ids.shape[1]
        apply_routing_simulation(
            ids,
            weights,
            moe.gate.weight.shape[0],
            num_routed_topk=top_k,
            top_k=top_k,
            layer_id=moe.layer_id,
            num_token_non_padded=bound,
            weight_scale=(
                routed_scaling_factor if in_buffer and not fused_in_topk else 1.0
            ),
            to_physical_map=to_physical_map,
            logical_count=logical_count,
        )
    if in_buffer:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=buf.topk_idx[:num_tokens]
        )
        return MegaGateRouting(None, None, 1.0, True)

    if moe.is_hash:
        config = TopKConfig(
            top_k=moe.topk.topk,
            routed_scaling_factor=moe.topk.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=moe.topk.apply_routed_scaling_factor_on_output,
            allow_routed_experts_capture=False,
        )
    else:
        config = moe.topk.topk_config
    ids, weights, recorder_ids = _post_process_topk_ids(
        ids,
        weights,
        config,
        hidden_states.new_empty((0, moe.gate.weight.shape[0])),
        moe.layer_id,
        num_token_non_padded=None if _is_npu else bound,
        expert_location_dispatch_info=dispatch_info,
        padded_rows_masked=True,
    )
    if recorder_ids is not None:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=recorder_ids
        )
    return MegaGateRouting(
        weights, ids, 1.0 if fused_in_topk else routed_scaling_factor, False
    )
