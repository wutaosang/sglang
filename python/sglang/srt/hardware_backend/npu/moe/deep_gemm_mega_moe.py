"""DeepGEMM-Ascend ``fp8_fp4_mega_moe`` integration for ``ascend_ops``.

The kernel fuses EP dispatch, both expert GEMMs, SwiGLU + FP8 requantisation and
the combine into one 32-core kernel. It consumes MXFP4 routed-expert weights and
FP8 (E4M3 + 1x32 UE8M0) activations, so it is only wired on Ascend 950
(arch35). Prefill runs the kernel in normal mode (``low_latency=False``) and
decode / verify in low-latency mode over the same SymmBuffer and weights.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from inspect import signature
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import DecodePodRoute
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

logger = logging.getLogger(__name__)

# Shared with mega_moe.py: one registry of process-group-owned EP buffers.
_BUFFER_NAME = "ascend_ops_mega_moe"

# SymmBuffer handles cannot cross a torch.compile graph, so the custom op takes
# an integer id and resolves the process-group-owned buffer here.
_SYMM_BUFFERS: dict[int, object] = {}
_FAKE_TOPK: dict[int, torch.Tensor] = {}
_SYMM_BUFFER_IDS: dict[tuple, int] = {}
# One buffer per EP group; later geometries (a DSPARK draft) are views on it.
_SYMM_BUFFER_BASE: dict[int, int] = {}
# POD workspaces are allocated by handle, so the graph-safe id is looked up here.
_SYMM_BUFFERS_BY_HANDLE: dict[int, int] = {}
# NEXTN runs between target forwards on the same EP group. Only the target
# registers the workspace in _SYMM_BUFFERS and owns its lifetime.
_STAGE4_ROUTES: dict[torch.distributed.ProcessGroup, DecodePodRoute] = {}
_NEXT_BUFFER_ID = 0
# Target-owned POD plans, indexed by EP group, geometry and row budgets.
# NEXTN reuses the handles and registered ids, never the layer weights.
_POD_WORKSPACES: dict[tuple, tuple[object, dict[int, DecodePodRoute]]] = {}


class _BufferRegistration(NamedTuple):
    handle: Any
    geometry: dict
    capacity: int
    provider: str = "cann"
    urma_hosts: tuple[int, ...] | None = None
    union_ports: tuple[int, ...] | None = None


def deepgemm_capabilities(provider) -> dict[str, bool]:
    """Probe the optional provider surface the MegaMoE paths depend on.

    Run on the same module object the runtime uses, so a mismatch between the
    build on ``PYTHONPATH`` and the one ``SGLANG_DEEPGEMM_PATH`` selects shows
    up here rather than as a later AttributeError.
    """
    launch = getattr(provider, "fp8_fp4_mega_moe", None)
    symm_buffer = getattr(provider, "SymmBuffer", None)
    native = getattr(getattr(provider, "_C", None), "fp8_fp4_mega_moe", None)
    return {
        "urma_prepare": callable(getattr(symm_buffer, "prepare_combine_urma", None)),
        "urma_combine": "combine_urma" in signature(launch).parameters
        if callable(launch)
        else False,
        "union_sync": "union_sync"
        in signature(symm_buffer.__init__).parameters
        if callable(symm_buffer)
        else False,
        "cpp_urma_combine": "combine_urma" in (getattr(native, "__doc__", None) or ""),
        "mega_gate": callable(getattr(provider, "bf16_mega_gate", None)),
    }


@lru_cache(maxsize=1)
def get_deepgemm_ascend():
    """Resolve the optional provider once and check the MegaMoE API."""
    import deep_gemm
    from deep_gemm.mega import inference

    symm_buffer = getattr(deep_gemm, "SymmBuffer", None)
    if (
        not callable(symm_buffer)
        or symm_buffer is not getattr(inference, "SymmBuffer", None)
        or not callable(getattr(deep_gemm, "transform_weights_for_mega_moe", None))
        or not callable(getattr(deep_gemm, "fp8_fp4_mega_moe", None))
    ):
        raise RuntimeError("The installed DeepGEMM lacks the Ascend MegaMoE API")

    caps = deepgemm_capabilities(deep_gemm)
    try:
        aic = deep_gemm.get_num_sms()
    except Exception:  # device not initialised yet; reported again on use
        aic = "unavailable"
    logger.info(
        "DeepGEMM provider: %s (urma_prepare=%s urma_combine=%s union_sync=%s "
        "cpp_urma_combine=%s mega_gate=%s aic=%s)",
        getattr(deep_gemm, "__file__", "?"),
        *caps.values(),
        aic,
    )
    return deep_gemm


@lru_cache(maxsize=1)
def get_deepgemm_mte_num_ai_cores() -> int | None:
    """Resolve the launch override once per worker during setup/capture."""
    requested = envs.SGLANG_NPU_DEEPGEMM_MEGA_MOE_NUM_AI_CORES.get()
    if requested == 0:
        return None

    provider = get_deepgemm_ascend()
    available = min(32, provider.get_num_sms())
    if not 0 < requested <= available or requested % 2:
        raise ValueError(
            "SGLANG_NPU_DEEPGEMM_MEGA_MOE_NUM_AI_CORES must be zero or a "
            f"positive even integer up to {available}, got {requested}"
        )
    native_launch = provider._C.fp8_fp4_mega_moe
    if (
        "num_ai_cores" not in signature(provider.fp8_fp4_mega_moe).parameters
        or "num_ai_cores" not in (native_launch.__doc__ or "")
    ):
        raise RuntimeError(
            "DeepGEMM MegaMoE core override requires a provider built with num_ai_cores"
        )
    return requested


def _register_fake_topk(buf_id, buffer, capacity, num_experts, num_topk, group):
    if not int(os.getenv("ASCEND_FAKE_TOPK", "0")):
        return
    # Build the probe once, before capture. Target and draft can have
    # different expert counts, top-k widths and workspace capacities.
    ids = torch.arange(num_experts, device="cpu")
    order = torch.cat((ids[::2], ids[1::2]))
    start = group.rank() * num_experts // group.size()
    index = (torch.arange(capacity * num_topk, device="cpu") + start) % num_experts
    _FAKE_TOPK[buf_id] = order[index].view(capacity, num_topk).to(buffer.topk_idx)


def _register_buffer(buffer, capacity, geometry, group) -> int:
    global _NEXT_BUFFER_ID
    buf_id = _NEXT_BUFFER_ID
    _NEXT_BUFFER_ID += 1
    _SYMM_BUFFERS[buf_id] = buffer
    _SYMM_BUFFER_IDS[
        _symm_buffer_key(
            group,
            capacity,
            geometry["num_experts"],
            geometry["num_topk"],
            geometry["hidden"],
            geometry["intermediate_hidden"],
            geometry["num_shared_experts"],
        )
    ] = buf_id
    _register_fake_topk(
        buf_id,
        buffer,
        capacity,
        geometry["num_experts"],
        geometry["num_topk"],
        group,
    )
    _SYMM_BUFFERS_BY_HANDLE[id(buffer)] = buf_id
    if _SYMM_BUFFER_BASE.get(id(group)) is None:
        _SYMM_BUFFER_BASE[id(group)] = buf_id
    return buf_id


def buf_id_for_handle(handle) -> int | None:
    """The graph-safe id of a workspace allocated outside this module's cache."""
    return _SYMM_BUFFERS_BY_HANDLE.get(id(handle))


def prepare_deepgemm_pod_workspace(
    group, device, config, capacity, backends, rank_hosts, union_port_ids
):
    from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import DecodePodRoute

    provider = get_deepgemm_ascend()
    caps = deepgemm_capabilities(provider)
    if not caps["urma_prepare"]:
        raise RuntimeError(
            "DeepGEMM POD Decode requires a build with URMA Combine; the loaded "
            f"provider is {getattr(provider, '__file__', '?')} "
            f"(urma_prepare={caps['urma_prepare']}, "
            f"urma_combine={caps['urma_combine']}, "
            f"union_sync={caps['union_sync']}, "
            f"cpp_urma_combine={caps['cpp_urma_combine']}). Check that "
            "SGLANG_DEEPGEMM_PATH points at the build that was probed."
        )

    rank = group.rank()
    hosts = tuple(rank_hosts)
    buffers = get_buffer(_BUFFER_NAME, dict)
    geometry = dict(
        num_experts=config.num_experts,
        num_topk=config.top_k,
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        num_shared_experts=1,
    )
    communicator_initialized = False
    routes = {}
    normal = None
    for backend in ("v0", "v5"):
        rows = [size for size, selected in backends.items() if selected == backend]
        is_v5 = backend == "v5"
        if is_v5 and not rows:
            continue
        base_capacity = max(rows) if is_v5 else capacity
        ports = tuple(union_port_ids) if is_v5 else None
        key = (group, "deepgemm_target_pod", backend)
        registered = buffers.get(key)
        if registered is None:
            if not communicator_initialized:
                hccl = group._get_backend(torch.device(device))
                if not hccl.get_hccl_comm_name(rank, init_comm=True):
                    raise RuntimeError(
                        "Failed to initialize the DeepGEMM POD EP communicator"
                    )
                communicator_initialized = True
            options = dict(union_sync="v5", union_port_ids=ports) if is_v5 else {}
            base = provider.SymmBuffer(
                group,
                num_max_tokens_per_rank=base_capacity,
                mma_type="fp8xfp4",
                activation="swiglu",
                **geometry,
                **options,
            )
            registered = _BufferRegistration(
                base, geometry, base_capacity, "deepgemm", union_ports=ports
            )
        elif (
            registered.geometry != geometry
            or registered.capacity != base_capacity
            or registered.union_ports != ports
        ):
            raise ValueError(
                "Conflicting DeepGEMM POD Decode workspace geometry or Union ports"
            )
        if rows and registered.urma_hosts is None:
            registered.handle.prepare_combine_urma(rank_hosts)
            registered = registered._replace(urma_hosts=hosts)
        elif rows and registered.urma_hosts != hosts:
            raise ValueError("Conflicting DeepGEMM POD Decode URMA host mapping")

        buffers[key] = registered
        buf_id = _SYMM_BUFFERS_BY_HANDLE.get(id(registered.handle))
        if buf_id is None:
            buf_id = _register_buffer(
                registered.handle, base_capacity, geometry, group
            )
        if not is_v5:
            normal = registered.handle
        for size in rows:
            routes[size] = DecodePodRoute(
                registered.handle, buf_id, backend, rank == 0
            )
    return normal, routes


def deep_gemm_decode_enabled() -> bool:
    """Whether the active ``ascend_ops`` config selects the DeepGEMM path.

    The name is historical: the same kernel serves prefill (normal mode) and
    decode / verify (low-latency mode).
    """
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )

    return (
        get_moe_a2a_backend().is_ascend_ops()
        and get_moe_ascend_ops_config().uses_deep_gemm
    )


def deep_gemm_unified_enabled() -> bool:
    """Both phases use the mega kernel, so only the DeepGEMM weight copy exists.

    Decode-only ``deepgemm`` (plan A) keeps the CANN copy for prefill; the
    model-layer hook and the V4 fused method are unified-only.
    """
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )

    config = get_moe_ascend_ops_config()
    return (
        get_moe_a2a_backend().is_ascend_ops()
        and config.prefill == "deepgemm"
        and config.decode == "deepgemm"
    )


def deep_gemm_moe_tcap() -> int:
    """Rows per rank the one SymmBuffer must cover (prefill and decode).

    ``max_prefill_buffer_tokens`` is already divided by ``attn_dp_size`` under
    DP attention; TP attention scatters the chunk by ``attn_tp_size``.
    """
    from sglang.srt.runtime_context import get_parallel, max_prefill_buffer_tokens

    tokens = max_prefill_buffer_tokens()
    if tokens <= 0:
        raise ValueError(
            "ascend_ops deepgemm requires a positive prefill token budget; set "
            "--chunked-prefill-size to a positive value."
        )
    attn_tp_size = max(get_parallel().attn_tp_size, 1)
    return -(-tokens // attn_tp_size)


def _buffer_capacity() -> int:
    if deep_gemm_unified_enabled():
        return deep_gemm_moe_tcap()
    # Decode-only (plan A): the runner path is capped by the decode dispatch
    # budget, not the prefill chunk.
    from sglang.srt.environ import envs

    return envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()


def is_deep_gemm_mega_moe_experts_ready(experts) -> bool:
    return (
        getattr(experts, "dg_mega_l1_weights", None) is not None
        and getattr(experts, "dg_mega_l2_weights", None) is not None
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
    else:
        out_w, out_sf = l2_w, l2_sf

    # ``update_weights_from_disk/_tensor`` re-runs the post-load hook on the
    # same layer; overwrite the registered storage instead of reallocating so
    # the EPLB / buffer registries keep pointing at live memory.
    param_w = getattr(layer, f"dg_mega_{weight_prefix}_weight", None)
    param_sf = getattr(layer, f"dg_mega_{weight_prefix}_weight_sf", None)
    if (
        param_w is not None
        and param_sf is not None
        and tuple(param_w.shape) == tuple(out_w.shape)
        and tuple(param_sf.shape) == tuple(out_sf.shape)
    ):
        param_w.data.copy_(out_w)
        param_sf.data.copy_(out_sf)
        out_w, out_sf = param_w.data, param_sf.data
    else:
        param_w = torch.nn.Parameter(out_w, requires_grad=False)
        param_sf = torch.nn.Parameter(out_sf, requires_grad=False)
        layer.register_parameter(
            f"dg_mega_{weight_prefix}_weight", param_w
        )
        layer.register_parameter(
            f"dg_mega_{weight_prefix}_weight_sf", param_sf
        )

    if weight_prefix == "w13":
        layer.dg_mega_l1_weights = (param_w.data, param_sf.data)
    else:
        layer.dg_mega_l2_weights = (param_w.data, param_sf.data)
    dispatcher = getattr(layer, "dispatcher", None)
    if (
        dispatcher is not None
        and getattr(layer, "dg_mega_l1_weights", None) is not None
        and getattr(layer, "dg_mega_l2_weights", None) is not None
    ):
        dispatcher._deep_gemm_ready = True


def build_deep_gemm_mega_moe_weights_from_layer(layer: torch.nn.Module) -> None:
    """Build both expert groups from the checkpoint-layout ``w13`` / ``w2``."""
    if not deep_gemm_unified_enabled():
        return
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return
    build_deep_gemm_mega_moe_weights(
        layer, "w13", layer.w13_weight.data, layer.w13_weight_scale_inv.data
    )
    build_deep_gemm_mega_moe_weights(
        layer, "w2", layer.w2_weight.data, layer.w2_weight_scale_inv.data
    )


def _shared_expert_pair(linear: torch.nn.Module):
    """Checkpoint-layout (E4M3 [out, in], packed UE8M0 int16 [out, k/64])."""
    weight = linear.weight.data
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "ascend_ops deepgemm shared experts require FP8 (E4M3) weights; "
            f"got {weight.dtype}."
        )
    scale = getattr(linear, "weight_scale_inv", None)
    if scale is None or scale.data.dtype != torch.uint8:
        raise ValueError(
            "ascend_ops deepgemm shared experts require 1x32 UE8M0 scales "
            "(uint8, packed two per K group)."
        )
    # NPU linear methods keep weight [in, out] and scale [in/64, out, 2] as
    # transpose views; DeepGEMM wants [out, in] and [out, in/64] int16.
    if (
        weight.dim() != 2
        or scale.data.dim() != 3
        or scale.data.shape[2] != 2
        or scale.data.shape[0] * 64 != weight.shape[0]
        or scale.data.shape[1] != weight.shape[1]
    ):
        raise ValueError(
            "ascend_ops deepgemm shared expert weights are not the 1x32 MXFP8 "
            f"layout (weight={tuple(weight.shape)}, "
            f"scale={tuple(scale.data.shape)})."
        )
    out_dim = scale.data.shape[1]
    packed = scale.data.transpose(0, 1).contiguous().view(torch.int16)
    packed = packed.reshape(out_dim, -1)
    return weight.transpose(0, 1).contiguous(), packed


def build_deep_gemm_mega_moe_shared_weights(
    shared_experts: torch.nn.Module,
):
    """Transform the shared FFN into the kernel's in-kernel shared layout."""
    import deep_gemm

    gate_up_proj, down_proj = shared_experts.gate_up_proj, shared_experts.down_proj
    (l1_w, l1_sf), (l2_w, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
        _shared_expert_pair(gate_up_proj),
        _shared_expert_pair(down_proj),
    )
    # Only the kernel copy is read from now on; release the originals.
    gate_up_proj.weight.data = gate_up_proj.weight.data.new_empty(0)
    down_proj.weight.data = down_proj.weight.data.new_empty(0)
    if hasattr(gate_up_proj, "weight_scale_inv"):
        gate_up_proj.weight_scale_inv.data = (
            gate_up_proj.weight_scale_inv.data.new_empty(0)
        )
    if hasattr(down_proj, "weight_scale_inv"):
        down_proj.weight_scale_inv.data = down_proj.weight_scale_inv.data.new_empty(0)
    if is_npu():
        torch.npu.empty_cache()
    return (l1_w, l1_sf), (l2_w, l2_sf)


def _symm_buffer_key(
    group,
    capacity,
    num_experts,
    num_topk,
    hidden,
    intermediate,
    num_shared_experts,
):
    return (
        id(group),
        capacity,
        num_experts,
        num_topk,
        hidden,
        intermediate,
        num_shared_experts,
    )


def _get_symm_buffer_by_geometry(
    group,
    capacity,
    num_experts,
    num_topk,
    hidden,
    intermediate,
    num_shared_experts,
):
    # The kernel packs the whole EP group's routes into one index buffer.
    if (group.size() * capacity * num_topk) >= (1 << 24):
        raise ValueError(
            "ascend_ops deepgemm requires ep_size x tokens_per_rank x topk < "
            f"2^24; got {group.size()} x {capacity} x {num_topk} = "
            f"{group.size() * capacity * num_topk}. Lower "
            "--chunked-prefill-size or --speculative-num-draft-tokens."
        )

    key = _symm_buffer_key(
        group,
        capacity,
        num_experts,
        num_topk,
        hidden,
        intermediate,
        num_shared_experts,
    )
    buf_id = _SYMM_BUFFER_IDS.get(key)
    if buf_id is not None:
        return _SYMM_BUFFERS[buf_id], buf_id

    base_id = _SYMM_BUFFER_BASE.get(id(group))

    import deep_gemm

    backend = group._get_backend(torch.device("npu"))
    rank = torch.distributed.get_rank(group)
    # DeepGEMM looks up an already-initialised HCCL communicator.
    if hasattr(backend, "get_hccl_comm_name"):
        try:
            backend.get_hccl_comm_name(rank, init_comm=True)
        except TypeError:
            backend.get_hccl_comm_name(rank)

    # A second buffer on the same group breaks the peermem base lookup, so a
    # draft geometry becomes a view of the target's buffer.
    base_kwargs = {}
    if base_id is not None:
        base_kwargs["base"] = _SYMM_BUFFERS[base_id]
    geometry = {
        "num_experts": num_experts,
        "num_topk": num_topk,
        "hidden": hidden,
        "intermediate_hidden": intermediate,
        "num_shared_experts": num_shared_experts,
    }
    buffer = deep_gemm.SymmBuffer(
        group,
        num_max_tokens_per_rank=capacity,
        mma_type="fp8xfp4",
        activation="swiglu",
        **geometry,
        **base_kwargs,
    )
    buf_id = _register_buffer(buffer, capacity, geometry, group)
    logger.info(
        "Created DeepGEMM MegaMoE SymmBuffer: %.2f MiB (experts=%d, cap=%d, "
        "topk=%d, hidden=%d, intermediate=%d, shared=%d, base=%s)",
        buffer.num_bytes / (1 << 20),
        num_experts,
        capacity,
        num_topk,
        hidden,
        intermediate,
        num_shared_experts,
        base_id,
    )
    return buffer, buf_id


def _get_symm_buffer(group, capacity, config, num_shared_experts):
    return _get_symm_buffer_by_geometry(
        group,
        capacity,
        config.num_experts,
        config.top_k,
        config.hidden_size,
        config.intermediate_size_per_partition,
        num_shared_experts,
    )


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
    routed_scaling_factor: float,
    shared_l1_w: torch.Tensor,
    shared_l1_sf: torch.Tensor,
    shared_l2_w: torch.Tensor,
    shared_l2_sf: torch.Tensor,
    use_shared: bool,
    combine_urma: bool,
    num_ai_cores: int,
    eplb_row: torch.Tensor,
    topk_in_buffer: bool,
    x_in_buffer: bool,
) -> None:
    import deep_gemm

    buffer = _SYMM_BUFFERS[buf_id]
    num_tokens = x.shape[0]

    if num_tokens > 0:
        if not x_in_buffer:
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
        if not topk_in_buffer:
            buffer.topk_idx[:num_tokens].copy_(topk_ids)
            # NPU top-k output does not fold the routed scaling factor; the normal
            # path applies it after the expert GEMM.
            buffer.topk_weights[:num_tokens].copy_(
                topk_weights
                if routed_scaling_factor == 1.0
                else topk_weights * routed_scaling_factor
            )
        if buf_id in _FAKE_TOPK:
            from sglang.kernels.ops.mega_moe.npu_fake_topk import apply_fake_topk_

            apply_fake_topk_(buffer.topk_idx, _FAKE_TOPK[buf_id], num_tokens)
    else:
        # Empty rank: the launch still exposes one dummy row (y has one row), so
        # invalidate that row.  Rows past num_tokens are never scanned.
        buffer.x[:1].zero_()
        buffer.x_sf[:1].zero_()
        buffer.topk_idx[:1].fill_(-1)
        buffer.topk_weights[:1].zero_()

    # The metadata builder scans [0, num_tokens * topk) and skips -1, so routes
    # left in the buffer beyond num_tokens by a larger previous call are never
    # read; no full-capacity tail clear is needed here.

    if getattr(buffer, "defer_routed_scale", False):
        buffer.run(
            y,
            max(num_tokens, 1),
            activation_clamp,
            eplb_row,
            l1_w,
            l1_sf,
            l2_w,
            l2_sf,
            shared_l1_w,
            shared_l1_sf,
            shared_l2_w,
            shared_l2_sf,
        )
        return

    kwargs = {}
    if use_shared:
        kwargs["shared_l1_weights"] = (shared_l1_w, shared_l1_sf)
        kwargs["shared_l2_weights"] = (shared_l2_w, shared_l2_sf)
    if eplb_row.numel() > 0:
        kwargs["cumulative_local_expert_recv_stats"] = eplb_row
    if combine_urma:
        kwargs["combine_urma"] = True
    elif num_ai_cores:
        kwargs["num_ai_cores"] = num_ai_cores

    deep_gemm.fp8_fp4_mega_moe(
        y,
        (l1_w, l1_sf),
        (l2_w, l2_sf),
        buffer,
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
        low_latency=low_latency,
        **kwargs,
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
    routed_scaling_factor,
    shared_l1_w,
    shared_l1_sf,
    shared_l2_w,
    shared_l2_sf,
    use_shared,
    combine_urma,
    num_ai_cores,
    eplb_row,
    topk_in_buffer,
    x_in_buffer,
):
    return None


def _empty_tensor(device) -> torch.Tensor:
    return torch.empty(0, device=device)


def _launch(
    x: torch.Tensor,
    topk_ids,
    topk_weights,
    l1_weights,
    l2_weights,
    buf_id: int,
    activation_clamp: float,
    low_latency: bool,
    routed_scaling_factor: float,
    shared_l1_weights,
    shared_l2_weights,
    eplb_row,
    top_k: int,
    hidden_size: int,
    combine_urma: bool = False,
    topk_in_buffer: bool = False,
    x_in_buffer: bool = False,
) -> torch.Tensor:
    num_tokens = x.shape[0]

    if num_tokens > 0:
        if not topk_in_buffer:
            topk_ids = topk_ids.to(torch.int64).contiguous()
            topk_weights = topk_weights.to(torch.float32).contiguous()
    else:
        # Empty rank: create a single dummy route so the kernel's collective
        # protocol still sees this rank participating.  The dummy route
        # (topk_idx=-1) is ignored by the kernel.
        topk_ids = torch.full(
            (1, top_k), -1, dtype=torch.int64, device=x.device
        )
        topk_weights = torch.zeros(
            (1, top_k), dtype=torch.float32, device=x.device
        )

    # TileLang declares output[cap, H] even when fewer rows are live.
    handle = _SYMM_BUFFERS[buf_id]
    output_rows = (
        handle.cap
        if getattr(handle, "defer_routed_scale", False)
        else max(num_tokens, 1)
    )
    y = torch.empty(
        (output_rows, hidden_size),
        dtype=torch.bfloat16,
        device=x.device,
    )

    use_shared = shared_l1_weights is not None
    # A POD route owns the Combine; otherwise an explicit MTE core override
    # narrows the launch. Both must be identical on every rank.
    num_ai_cores = (
        0 if combine_urma else (get_deepgemm_mte_num_ai_cores() or 0)
    )
    if use_shared:
        shared_l1_w, shared_l1_sf = shared_l1_weights
        shared_l2_w, shared_l2_sf = shared_l2_weights
    else:
        shared_l1_w = shared_l1_sf = shared_l2_w = shared_l2_sf = _empty_tensor(
            x.device
        )
    if eplb_row is None:
        eplb_row = _empty_tensor(x.device)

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
        low_latency,
        routed_scaling_factor,
        shared_l1_w,
        shared_l1_sf,
        shared_l2_w,
        shared_l2_sf,
        use_shared,
        combine_urma,
        num_ai_cores,
        eplb_row,
        topk_in_buffer,
        x_in_buffer,
    )
    return y[:num_tokens]


def _activation_clamp_of(config) -> float:
    clamp = config.swiglu_limit
    if clamp is None:
        clamp = config.gemm1_clamp_limit
    return float(clamp) if clamp is not None else float("inf")


def _resolve_buf_id(layer, group, config, num_shared_experts) -> int:
    # ``allocate_deep_gemm_mega_moe_buffers`` resolves this before graph
    # capture. The fallback keeps eager calls working but must not run inside a
    # captured graph (it creates a process-group buffer).
    buf_id = getattr(layer, "_dg_mega_buf_id", None)
    if buf_id is None:
        _, buf_id = _get_symm_buffer(
            group,
            _buffer_capacity(),
            config,
            num_shared_experts,
        )
        layer._dg_mega_buf_id = buf_id
    return buf_id


def run_deep_gemm_mega_moe(
    x: torch.Tensor, config: "MoeRunnerConfig", state
) -> torch.Tensor:
    """Runner path (generic FusedMoE): decode-only, shared outside the kernel.

    The model layer applies ``routed_scaling_factor`` to the returned rows, so
    the kernel must not fold it in here.
    """
    layer = config.layer
    l1_weights = getattr(layer, "dg_mega_l1_weights", None)
    l2_weights = getattr(layer, "dg_mega_l2_weights", None)
    if l1_weights is None or l2_weights is None:
        raise RuntimeError(
            "deepgemm requires DeepGEMM-layout expert weights; the checkpoint "
            "must be W4A8 MXFP4 (packed E2M1 + E8M0 1x32)."
        )

    buf_id = _resolve_buf_id(layer, state.group, config, 0)

    return _launch(
        x,
        state.topk_ids,
        state.topk_weights,
        l1_weights,
        l2_weights,
        buf_id,
        _activation_clamp_of(config),
        None,  # low_latency: must be the same across all ranks; let kernel default
        1.0,
        None,
        None,
        None,
        config.top_k,
        config.hidden_size,
    )


def _npu_eplb_load_row(moe):
    if moe.num_fused_shared_experts > 0:
        return None
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    return (
        get_global_expert_distribution_recorder().get_current_pass_local_count_buffer(
            num_experts=moe.experts.num_experts,
            ep_rank=group.rank(),
            ep_size=group.size(),
        )
    )


# The FFN input boundary resolves this step's buffer before the MoE layer runs,
# so the route is staged per layer and replayed instead of being selected twice.
_PENDING_ROUTE_ATTR = "_mega_moe_pending_route"
_UNSET_PENDING_ROUTE = object()


def resolve_mega_moe_buffer(moe, num_tokens: int, forward_batch):
    """Resolve the (POD route, SymmBuffer) this step's MegaMoE will read.

    ``forward_deep_gemm_mega_moe`` picks the route (or the shared MTE buffer)
    from ``num_tokens`` and ``forward_mode``, both fixed for the step.  The FFN
    input boundary runs before the MoE layer and must stage the quantised
    activation into that same buffer, so it resolves the route here and stashes
    it for the launch to replay.
    """
    pod_route = _select_pod_route(moe, num_tokens, forward_batch)
    if pod_route is not None:
        return pod_route, _SYMM_BUFFERS[pod_route.buf_id]
    from sglang.srt.runtime_context import get_parallel

    experts = moe.experts
    if getattr(experts, "_dg_mega_buf_id", None) is None:
        config = experts.moe_runner_config
        group = get_parallel().moe_ep_group.device_group
        _, buf_id = _get_symm_buffer_by_geometry(
            group,
            deep_gemm_moe_tcap(),
            experts.num_experts,
            config.top_k,
            moe.config.hidden_size,
            moe.config.moe_intermediate_size,
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts,
        )
        experts._dg_mega_buf_id = buf_id
    return None, _SYMM_BUFFERS[experts._dg_mega_buf_id]


def forward_deep_gemm_mega_moe(
    moe,
    hidden_states: torch.Tensor,
    forward_batch=None,
    input_ids_global=None,
) -> torch.Tensor:
    """Model-layer MegaMoE hook: prefill (normal) and decode (low-latency).

    Aligned with the GPU ``forward_mega_moe`` so the shared expert can be fused
    inside the kernel.
    """
    from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
    from sglang.srt.runtime_context import get_parallel

    num_tokens = hidden_states.shape[0]

    # All ranks enter the kernel collective regardless of token count: empty
    # ranks participate with ignored (-1) routes so non-empty peers do not
    # time out waiting for their source counts.  ``low_latency`` is left None
    # so every rank reaches the kernel with the same value.
    fused_shared = moe.mega_shared_l1_weights is not None
    shared_output = None if fused_shared else moe._forward_shared_experts(hidden_states)

    # The FFN boundary may have resolved this step's buffer to stage the
    # quantised activation into it.  Replay that route only when the row count
    # matches, so a boundary/launch shape mismatch cannot reuse the wrong one.
    experts = moe.experts
    pending = getattr(experts, _PENDING_ROUTE_ATTR, _UNSET_PENDING_ROUTE)
    setattr(experts, _PENDING_ROUTE_ATTR, _UNSET_PENDING_ROUTE)
    reuse_pending = (
        pending is not _UNSET_PENDING_ROUTE and pending[0] == num_tokens
    )
    # The POD Combine serves only rank-uniform low-latency buckets; every other
    # shape keeps the shared MTE buffer.
    pod_route = (
        pending[1]
        if reuse_pending
        else _select_pod_route(moe, num_tokens, forward_batch)
    )
    if pod_route is not None:
        from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import _log_pod_launch

        if pod_route.log_launch:
            _log_pod_launch(pod_route.backend, num_tokens)

    staged_rows = getattr(experts, "_mega_moe_x_in_buffer", None)
    experts._mega_moe_x_in_buffer = None
    x_in_buffer = reuse_pending and staged_rows == num_tokens
    config = experts.moe_runner_config
    num_shared_experts = 0 if not fused_shared else moe.n_shared_experts
    layer = experts
    if pod_route is None and getattr(layer, "_dg_mega_buf_id", None) is None:
        group = get_parallel().moe_ep_group.device_group
        _, buf_id = _get_symm_buffer_by_geometry(
            group,
            deep_gemm_moe_tcap(),
            experts.num_experts,
            config.top_k,
            moe.config.hidden_size,
            moe.config.moe_intermediate_size,
            num_shared_experts,
        )
        layer._dg_mega_buf_id = buf_id
    buf_id = pod_route.buf_id if pod_route is not None else layer._dg_mega_buf_id
    buffer = _SYMM_BUFFERS[buf_id]

    topk_in_buffer = False
    if num_tokens > 0:
        # Ascend: prefer the fused mega_gate (gate GEMM + scoring + top-k in one
        # kernel) for prefill, decode, target verify and NEXTN draft extend.
        mega_gate_output = moe._mega_gate_topk_output(
            hidden_states, forward_batch, input_ids_global, buffer
        )
        if mega_gate_output is not None:
            topk_ids = mega_gate_output.topk_ids
            topk_weights = mega_gate_output.topk_weights
            if topk_ids is None:
                # The gate wrote ids (int64) and routed-scaled weights into the
                # SymmBuffer, so staging must not copy/scale them again.
                topk_in_buffer = True
                topk_ids = hidden_states.new_empty((0,))
                topk_weights = hidden_states.new_empty((0,))
        else:
            router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
            topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
            if (
                not moe.is_hash
                and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
            ):
                topk_output = vision_topk(moe, router_logits, input_ids_global)
            else:
                topk_output = moe.topk(hidden_states, router_logits, **topk_kwargs)
            topk_ids = topk_output.topk_ids
            topk_weights = topk_output.topk_weights
            valid = getattr(forward_batch, "kda_valid_rows", None)
            if valid is not None:
                from sglang.srt.model_executor.kda_batch import mask_kda_routing

                mask_kda_routing(valid, topk_ids, topk_weights)
    else:
        topk_ids = topk_weights = None

    routed_scaling_factor = (
        1.0
        if topk_in_buffer or moe.routed_scaling_factor_fused_in_topk
        else float(moe.routed_scaling_factor)
    )

    if getattr(buffer, "defer_routed_scale", False):
        # Direct MegaGate writes unscaled weights. Undo any scale already
        # folded by an out-of-buffer topk before Stage4 applies it in Combine.
        routed_scaling_factor = (
            1.0 / float(moe.routed_scaling_factor)
            if not topk_in_buffer and moe.routed_scaling_factor_fused_in_topk
            else 1.0
        )

    y = _launch(
        hidden_states,
        topk_ids,
        topk_weights,
        experts.dg_mega_l1_weights,
        experts.dg_mega_l2_weights,
        buf_id,
        _activation_clamp_of(config),
        True if pod_route is not None else None,
        routed_scaling_factor,
        moe.mega_shared_l1_weights,
        moe.mega_shared_l2_weights,
        _npu_eplb_load_row(moe),
        config.top_k,
        moe.config.hidden_size,
        combine_urma=pod_route is not None,
        topk_in_buffer=topk_in_buffer,
        x_in_buffer=x_in_buffer,
    )
    if shared_output is not None:
        y.add_(shared_output)
    return y


def _select_pod_route(moe, rows: int, forward_batch):
    if forward_batch is None:
        return None
    stage4 = getattr(moe.experts, "_stage4_route", None)
    if stage4 is not None:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        from sglang.srt.layers.moe.mega_gate import _stream_is_capturing

        capturing = get_is_capture_mode() or (
            not torch.compiler.is_compiling() and _stream_is_capturing()
        )
        if stage4.buffer.accepts(
            rows,
            forward_batch,
            get_dp_global_num_tokens(),
            capturing,
            draft=moe.is_nextn,
        ):
            return stage4
    dispatcher = getattr(moe.experts, "dispatcher", None)
    routes = getattr(dispatcher, "_deepgemm_pod_routes", None)
    # A locally idle/decode rank can have the same row count as a peer
    # running prefill. Both must launch the same collective.
    if not routes or getattr(forward_batch, "is_extend_in_batch", False):
        return None
    from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import (
        select_decode_pod_route,
    )

    return select_decode_pod_route(
        routes,
        rows,
        forward_batch.forward_mode,
        dispatcher.ep_size,
        draft=getattr(moe, "is_nextn", False),
    )


def allocate_deep_gemm_mega_moe_buffers(
    model: torch.nn.Module, *, is_draft_worker: bool = False
) -> None:
    """Allocate the symmetric EP buffers before the KV cache is sized."""
    requested = envs.SGLANG_NPU_MEGA_MOE_STAGE4.get()
    if not is_draft_worker and not requested and deep_gemm_decode_enabled():
        logger.info(
            "Stage4 disabled env=%r source=%s",
            os.getenv("SGLANG_NPU_MEGA_MOE_STAGE4"),
            __file__,
        )
    if requested and not is_draft_worker:
        logger.warning(
            "Stage4 requested model=%s cap=%s source=%s",
            type(model).__name__,
            envs.SGLANG_NPU_STAGE4_CAP.get(),
            __file__,
        )
        if not deep_gemm_unified_enabled():
            raise ValueError(
                "Stage4 requires ascend_ops with prefill=deepgemm and decode=deepgemm"
            )
    if not deep_gemm_decode_enabled():
        return
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
    from sglang.srt.runtime_context import get_parallel

    if not is_npu_arch35():
        if requested and not is_draft_worker:
            raise RuntimeError("Stage4 requires Ascend 950 (arch35)")
        return

    if requested:
        from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import DecodePodRoute
        from sglang.srt.hardware_backend.npu.moe.stage4 import (
            Stage4Buffer,
            bind_draft_route,
            stage4_layers,
        )

        modules = stage4_layers(model, DeepseekV2MoE, draft=is_draft_worker)
        ep = get_parallel().moe_ep_group.device_group
        if is_draft_worker:
            route = _STAGE4_ROUTES.get(ep)
            if route is None or not deep_gemm_unified_enabled():
                if modules:
                    logger.warning(
                        "Stage4 draft fallback: no matching target EP route or backend"
                    )
            else:
                bind_draft_route(route, modules, _activation_clamp_of)
        elif modules and getattr(modules[0].experts, "_stage4_route", None) is None:
            if not all(is_deep_gemm_mega_moe_experts_ready(m.experts) for m in modules):
                raise ValueError(
                    "Stage4 requires MXFP4 routed weights on every target layer"
                )
            stage = Stage4Buffer(
                ep,
                modules,
                _activation_clamp_of,
                envs.SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY.get(),
                envs.SGLANG_NPU_STAGE4_CAP.get(),
                envs.SGLANG_NPU_STAGE4_DISPATCH_EXPERTS.get(),
            )
            # Register only an opaque launch id. The regular geometry cache
            # still owns prefill and out-of-cap fallback buffers.
            global _NEXT_BUFFER_ID
            stage_id = _NEXT_BUFFER_ID
            _NEXT_BUFFER_ID += 1
            _SYMM_BUFFERS[stage_id] = stage
            _register_fake_topk(
                stage_id,
                stage,
                stage.cap,
                stage.opts["num_experts"],
                stage.opts["num_topk"],
                ep,
            )
            route = DecodePodRoute(stage, stage_id, "stage4", False)
            _STAGE4_ROUTES[ep] = route
            for module in modules:
                module.experts._stage4_route = route

    # Enter the startup agreement from the common launch configuration, even
    # on a rank with no local target plan. Never repeat it during a forward.
    if (
        is_draft_worker
        and not requested
        and envs.SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY.is_set()
        and deep_gemm_unified_enabled()
    ):
        from sglang.srt.hardware_backend.npu.moe.deepgemm_pod import bind_draft_pod

        parallel = get_parallel()
        if parallel.moe_ep_group is None:
            return
        bind_draft_pod(model, DeepseekV2MoE, parallel, _POD_WORKSPACES)

    # A POD topology owns the buffer: a second SymmBuffer on the same group
    # breaks the provider's peermem base lookup. A topology that fell back to
    # MTE (single host, too few AICs) still needs this allocator.
    if _POD_WORKSPACES:
        return

    capacity = _buffer_capacity()
    unified = deep_gemm_unified_enabled()
    group = get_parallel().moe_ep_group.device_group
    total_bytes = 0
    seen = set()
    for module in model.modules():
        if not isinstance(module, DeepseekV2MoE):
            continue
        experts = module.experts
        if not is_deep_gemm_mega_moe_experts_ready(experts):
            continue
        num_shared_experts = (
            module.n_shared_experts
            if unified and module.mega_shared_l1_weights is not None
            else 0
        )
        buffer, buf_id = _get_symm_buffer_by_geometry(
            group,
            capacity,
            experts.num_experts,
            module.config.num_experts_per_tok + module.num_fused_shared_experts,
            module.config.hidden_size,
            module.config.moe_intermediate_size,
            num_shared_experts,
        )
        experts._dg_mega_buf_id = buf_id
        if buf_id not in seen:
            seen.add(buf_id)
            total_bytes += buffer.num_bytes
    if seen:
        logger.info(
            "DeepGEMM MegaMoE symmetric buffers resident before KV cache "
            "sizing: %d, %.2f MiB (T_cap=%d)",
            len(seen),
            total_bytes / (1 << 20),
            capacity,
        )


def destroy_deep_gemm_mega_moe_buffers() -> None:
    if not _SYMM_BUFFERS:
        return
    if is_npu():
        torch.npu.synchronize()
    for buffer in _SYMM_BUFFERS.values():
        buffer.destroy()
    _STAGE4_ROUTES.clear()
    _POD_WORKSPACES.clear()
    _SYMM_BUFFERS.clear()
    _FAKE_TOPK.clear()
    _SYMM_BUFFER_IDS.clear()
    _SYMM_BUFFER_BASE.clear()
    _SYMM_BUFFERS_BY_HANDLE.clear()
    # POD workspaces live in the shared buffer registry; drop their entries so
    # a rebuilt engine does not double-destroy or reuse a stale handle.
    pod = get_buffer(_BUFFER_NAME, dict)
    for key in [
        key
        for key in pod
        if isinstance(key, tuple) and key[1] == "deepgemm_target_pod"
    ]:
        del pod[key]
