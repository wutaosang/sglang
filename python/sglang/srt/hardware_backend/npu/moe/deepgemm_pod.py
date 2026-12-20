"""Prepare and select the DeepGEMM POD Decode Combine workspaces."""

import logging
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.layers.dp_attention import get_uniform_dp_token_rows

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_mode import ForwardMode

PodBackend = Literal["v0", "v5", "stage4"]
logger = logging.getLogger(__name__)


def _log_pod_launch(backend, rows):
    logger.info("DeepGEMM POD Decode launch backend=%s rows=%d", backend, rows)


class DecodePodRoute(NamedTuple):
    buffer: Any
    buf_id: int
    backend: PodBackend
    log_launch: bool


_HOST_RANKS = 8
_LL_MAX_ROWS = 4096
# DeepGEMM's registered physical expert limit includes redundant slots.
_MAX_PHYSICAL_EXPERTS = 1024

# Decode row buckets the provider's V0 Combine serves without a measured
# per-geometry policy. V5 needs a measured bucket map, so it is opt-in.
_V0_BUCKETS = (8, 16, 32, 48, 64, 96, 128, 256, 512, 1024)


def select_decode_pod_route(
    routes: dict[int, DecodePodRoute],
    rows: int,
    forward_mode: "ForwardMode",
    ep_size: int,
    *,
    draft: bool = False,
    staged_route: DecodePodRoute | None = None,
) -> DecodePodRoute | None:
    route = routes.get(rows)
    if route is None or not (
        forward_mode.is_decode_or_idle()
        or (draft and forward_mode.is_draft_extend_v2())
        or (not draft and forward_mode.is_target_verify())
    ):
        return None
    # A Decode graph publishes the padded bucket on every rank. Eager steps
    # with unequal or unavailable EP-aligned counts all use the MTE buffer.
    if route is staged_route or get_uniform_dp_token_rows(ep_size) == rows:
        return route
    return None


def _parse_routes(routes: object, name: str) -> dict[int, PodBackend]:
    if not isinstance(routes, dict):
        raise ValueError(f"DeepGEMM POD {name} must map row counts to v0 or v5")
    result = {}
    for key, backend in routes.items():
        try:
            rows = int(key)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid DeepGEMM POD {name} row count {key!r}") from exc
        if str(rows) != key or not 1 <= rows <= _LL_MAX_ROWS:
            raise ValueError(f"Invalid DeepGEMM POD {name} row count {key!r}")
        if backend not in ("v0", "v5"):
            raise ValueError(f"Invalid DeepGEMM POD {name} backend for {rows} rows")
        result[rows] = backend
    return result


def _check_topology_mapping(mapping: object, ep_size: int, name: str) -> None:
    num_hosts = ep_size // _HOST_RANKS
    if (
        not isinstance(mapping, list)
        or len(mapping) != ep_size
        or any(type(item) is not int or not 0 <= item < 2**32 for item in mapping)
        or sorted(Counter(mapping).values()) != [_HOST_RANKS] * num_hosts
    ):
        raise ValueError(
            f"DeepGEMM POD {name} requires {num_hosts} groups of {_HOST_RANKS} EP ranks"
        )


def _pod_supported_on_all_ranks(group, device):
    from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
        get_deepgemm_ascend,
        get_deepgemm_mte_num_ai_cores,
    )

    # Every rank must make the same decision before allocating an URMA workspace.
    provider = get_deepgemm_ascend()
    override = get_deepgemm_mte_num_ai_cores()
    local_supported = provider.get_num_sms() >= 32 and override in (None, 32)
    supported = torch.tensor(int(local_supported), device=device, dtype=torch.int32)
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=group)
    return bool(supported.item())


def _pod_layer_key(moe, parallel, ep_size):
    """Match the target's registered layout, including both token budgets."""
    if getattr(moe, "mega_shared_l1_weights", None) is None:
        return None

    from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
        deep_gemm_moe_tcap,
        deep_gemm_unified_enabled,
    )
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher

    experts = moe.experts
    dispatcher = experts.dispatcher
    if (
        not isinstance(dispatcher, AscendOpsDispatcher)
        or dispatcher.moe_ascend_ops_config.decode not in ("deepgemm", "fused_op")
        or not dispatcher._deep_gemm_layer_enabled()
        or parallel.attn_dp_size != ep_size
        or dispatcher.ep_size != ep_size
        or parallel.attn_tp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_dp_rank != dispatcher.ep_rank
    ):
        return None

    config = experts.moe_runner_config
    group = dispatcher.ep_group
    geometry = (
        config.num_experts,
        config.top_k,
        config.hidden_size,
        config.intermediate_size_per_partition,
    )
    decode_capacity = getattr(dispatcher, "_fused_decode_capacity", None) or (
        dispatcher._deep_gemm_decode_capacity
    )
    # Decode-only keeps the Decode budget; the unified path also runs
    # Prefill through this workspace, so it must cover T_cap.
    capacity = max(
        getattr(dispatcher, "_fused_buffer_capacity", None) or 0,
        decode_capacity or 0,
        deep_gemm_moe_tcap() if deep_gemm_unified_enabled() else 0,
    )
    logical_experts = moe.config.n_routed_experts
    return (group, logical_experts, geometry, capacity, decode_capacity)


def _bind_layer(moe, base, routes):
    from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
        buf_id_for_handle,
    )

    experts = moe.experts
    experts.dispatcher._mega_moe_symm_buffer = base
    experts.dispatcher._deepgemm_pod_routes = routes
    # Unlisted buckets and mixed prefill still use the target's MTE base.
    experts._dg_mega_buf_id = buf_id_for_handle(base)


def bind_draft_pod(model, moe_class, parallel, workspaces):
    """Attach compatible target routes once, before either NEXTN graph captures."""
    from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
        is_deep_gemm_mega_moe_experts_ready,
    )

    ep = parallel.moe_ep_group
    if ep is None:
        return

    bindings = []
    plan = []
    for moe in model.modules():
        if not isinstance(moe, moe_class) or not moe.is_nextn:
            continue
        key = _pod_layer_key(moe, parallel, ep.world_size)
        if (
            key is None
            or key[0] is not ep.device_group
            or key not in workspaces
            or moe.n_shared_experts != 1
            or moe.num_fused_shared_experts
            or getattr(moe, "mega_shared_l2_weights", None) is None
            or not is_deep_gemm_mega_moe_experts_ready(moe.experts)
        ):
            plan.clear()
            break
        base, routes = workspaces[key]
        bindings.append((moe, base, routes))
        buckets = tuple(sorted((rows, r.backend) for rows, r in routes.items()))
        plan.append((key[1:], buckets))

    # An EP rank must never choose MTE while a peer enters URMA. Compare
    # portable shapes and policies on the CPU group, outside the hot path.
    peers = ep.all_gather_object(plan)
    if not plan or any(peer != plan for peer in peers):
        if ep.rank_in_group == 0:
            logger.info(
                "DeepGEMM POD NEXTN unavailable or inconsistent across EP ranks"
            )
        return
    for moe, base, routes in bindings:
        _bind_layer(moe, base, routes)
    if ep.rank_in_group == 0:
        logger.info(
            "DeepGEMM POD NEXTN reusing target EP%d workspaces, buckets=%s",
            ep.world_size,
            plan[0][1],
        )


def prepare_decode_pod(model, device, topology) -> bool:
    """Allocate in model order, before graph warmup or the first writer.

    Returns True when a POD workspace owns the buffers; False means the caller
    must still allocate the shared MTE buffer.
    """
    from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
        _POD_WORKSPACES,
        prepare_deepgemm_pod_workspace,
    )
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_size = parallel.moe_ep_group.world_size
    if ep_size not in (8, 16, 32, 64):
        return False
    if not isinstance(topology, dict):
        raise ValueError(
            "DeepGEMM POD topology must contain rank_hosts and union_port_ids"
        )
    route_key = f"ep{ep_size}_routes"
    explicit_routes = (
        _parse_routes(topology[route_key], route_key) if route_key in topology else None
    )
    if explicit_routes == {} or (ep_size == 32 and explicit_routes is None):
        return False

    rank_hosts = topology.get("rank_hosts")
    union_port_ids = topology.get("union_port_ids")
    _check_topology_mapping(rank_hosts, ep_size, "rank_hosts")
    # The provider asserts hosts.size() > 1 when building the URMA channels: a
    # single-host mapping has no peer to Combine with, so fall back to MTE
    # buffers rather than fail the launch.
    if len(set(rank_hosts)) < 2:
        logger.info(
            "DeepGEMM POD Decode needs at least two hosts for URMA Combine; "
            "EP%d spans one host, using MTE",
            ep_size,
        )
        return False
    # Only a V5 route needs the Union-port mapping; the default V0 policy does
    # not touch it.
    if explicit_routes is not None and "v5" in explicit_routes.values():
        _check_topology_mapping(union_port_ids, ep_size, "union_port_ids")
        if any(
            len(set(union_port_ids[i : i + _HOST_RANKS])) != 1
            for i in range(0, ep_size, _HOST_RANKS)
        ):
            raise ValueError(
                "DeepGEMM POD V5 requires contiguous groups of eight Union ranks"
            )

    prepared = {}
    pod_by_group = {}
    for moe in model.modules():
        key = _pod_layer_key(moe, parallel, ep_size)
        if key is None:
            continue
        group, logical_experts, _, capacity, decode_capacity = key
        dispatcher = moe.experts.dispatcher
        config = moe.experts.moe_runner_config
        if key not in prepared:
            policies = _routes_for_layer(
                ep_size,
                logical_experts,
                config,
                explicit_routes,
                min(capacity, decode_capacity or capacity, _LL_MAX_ROWS),
            )
            if policies:
                if group not in pod_by_group:
                    pod_by_group[group] = _pod_supported_on_all_ranks(group, device)
                if not pod_by_group[group]:
                    policies = {}
                    if dispatcher.ep_rank == 0:
                        logger.info(
                            "DeepGEMM Decode EP%d using MTE: POD/URMA requires "
                            "32 active AICs on every rank and no smaller core override",
                            ep_size,
                        )
            prepared[key] = (
                prepare_deepgemm_pod_workspace(
                    group,
                    device,
                    config,
                    capacity,
                    policies,
                    rank_hosts,
                    union_port_ids,
                )
                if policies
                else (None, {})
            )
            if dispatcher.ep_rank == 0:
                logger.info(
                    "DeepGEMM POD Decode EP%d logical_experts=%d physical_experts=%d buckets=%s%s",
                    ep_size,
                    logical_experts,
                    config.num_experts,
                    policies,
                    " (MTE only)" if not policies else "",
                )
        base, routes = prepared[key]
        if routes:
            _bind_layer(moe, base, routes)
            _POD_WORKSPACES[key] = (base, routes)
    return any(routes for _, routes in prepared.values())


def _routes_for_layer(ep_size, logical_experts, config, explicit_routes, max_rows):
    physical_experts = config.num_experts
    # V0 is geometry-agnostic, so gate only on the layout the kernel can serve:
    # every rank gets a whole number of the registered physical slots.
    if (
        not 0 < config.top_k <= 32
        or not logical_experts <= physical_experts <= _MAX_PHYSICAL_EXPERTS
        or physical_experts % ep_size
    ):
        return {}
    if explicit_routes is not None:
        return {
            rows: backend
            for rows, backend in explicit_routes.items()
            if rows <= max_rows
        }
    return (
        {rows: "v0" for rows in _V0_BUCKETS if rows <= max_rows}
        if ep_size in (8, 16, 32, 64)
        else {}
    )
