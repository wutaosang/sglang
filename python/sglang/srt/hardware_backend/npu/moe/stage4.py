"""Ascend 950 GLM decode workspace for TileLang Stage 4 MegaMoE."""

import logging
import math
import socket

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def stage4_layers(model, moe_class, *, draft):
    candidates = [
        m for m in model.modules() if isinstance(m, moe_class) and m.is_nextn == draft
    ]
    layers = [m for m in candidates if getattr(m, "_glm_stage4", False)]
    if draft:
        return layers
    if not candidates:
        logger.warning("Stage4 skipped: no target MoE on this pipeline stage")
        return []
    if not layers:
        raise RuntimeError(
            f"Stage4 requested but no GLM target MoE matched in {type(model).__name__}, "
            f"model_type={getattr(candidates[0].config, 'model_type', None)!r}"
        )
    return layers


def bind_draft_route(route, modules, clamp_of):
    """Reuse only the target workspace. Each launch still passes the layer's weights."""
    stage = route.buffer
    # Decide once before capture. A local fallback on just one rank would
    # leave the other ranks waiting in a different EP collective.
    reason = None
    try:
        if not modules:
            raise ValueError("no GLM NEXTN MoE")
        for moe in modules:
            if (
                getattr(moe.experts, "dg_mega_l1_weights", None) is None
                or getattr(moe.experts, "dg_mega_l2_weights", None) is None
            ):
                raise ValueError("NEXTN routed weights are not MXFP4")
        stage._check_layers(modules, clamp_of)
    except (ValueError, RuntimeError, TypeError) as exc:
        reason = str(exc)
    local = (len(modules), reason)
    statuses = [local]
    if stage.group is not None:
        statuses = [None] * stage.size
        dist.all_gather_object(statuses, local, group=stage.group)
    for rank, (count, error) in enumerate(statuses):
        if error is not None or count != len(modules):
            if stage.rank == 0:
                logger.warning(
                    "Stage4 draft fallback rank=%d reason=%s",
                    rank,
                    error or "inconsistent NEXTN layer count",
                )
            return
    for module in modules:
        module.experts._stage4_route = route
    if stage.rank == 0:
        logger.warning(
            "Stage4 NEXTN reusing target workspace buf_id=%d cap=%d",
            route.buf_id,
            stage.cap,
        )


def build_options(moe, hosts, cap, early):
    size = len(hosts)
    experts = moe.experts.num_experts
    cfg = moe.config
    scale = float(moe.routed_scaling_factor)
    if not (
        size in (1, 8, 16, 32, 64)
        and 0 < cap <= 4096
        and experts % size == 0
        and 0 < cfg.num_experts_per_tok <= experts <= 1024
        and early >= 0
        and math.isfinite(scale)
        and scale > 0
        and cfg.hidden_size % 256 == cfg.moe_intermediate_size % 256 == 0
        and moe.n_shared_experts in (1, 2)
        and not moe.num_fused_shared_experts
        and moe.mega_shared_l1_weights is not None
        and moe.mega_shared_l2_weights is not None
    ):
        raise ValueError(
            "Stage4 needs aligned GLM MXFP4 experts, fused MXFP8 shared weights and cap 1..4096"
        )
    combine = len(set(hosts)) > 1
    if combine:
        widths = {hosts.count(host) for host in hosts}
        width = hosts.count(hosts[0])
        if len(widths) != 1 or width & (width - 1):
            raise ValueError("URMA requires equal power-of-two EP ranks per host")
    # One collective protocol for all layers and all runtime row counts.
    early = min(early, experts // size) if combine and cap >= 32 else 0
    return dict(
        num_ranks=size,
        num_experts=experts,
        num_shared_experts=moe.n_shared_experts,
        num_max_tokens_per_rank=cap,
        num_topk=cfg.num_experts_per_tok,
        hidden=cfg.hidden_size,
        intermediate_hidden=cfg.moe_intermediate_size,
        has_rms_norm=False,
        low_latency=True,
        soft_clamp=True,
        shared_routed_post_scale=scale,
        combine_urma=combine,
        dispatch_urma=early > 0,
        dispatch_urma_experts=early,
        use_sentinel_combine=combine or size > 8,
    )


def weight_views(w1, s1, w2, s2, sh1, ss1, sh2, ss2):
    # DeepGEMM's existing transform is equivalent to transform_weights_stage4.
    # view (never reshape/copy) keeps EPLB updates visible to the kernel.
    def routed(t):
        return t.view(-1, *t.shape[-2:])

    return (
        routed(w1).view(torch.int8),
        routed(s1).view(torch.uint16),
        routed(w2).view(torch.int8),
        routed(s2).view(torch.uint16),
        sh1,
        ss1.view(torch.uint16),
        sh2,
        ss2.view(torch.uint16),
    )


def check_weights(moe, opts):
    e = opts["num_experts"] // opts["num_ranks"]
    h, i = opts["hidden"], opts["intermediate_hidden"]
    si = opts["num_shared_experts"] * i
    weights = weight_views(
        *moe.experts.dg_mega_l1_weights,
        *moe.experts.dg_mega_l2_weights,
        *moe.mega_shared_l1_weights,
        *moe.mega_shared_l2_weights,
    )
    for j, (n, k) in enumerate(((2 * i * e, h), (h * e, i), (2 * si, h), (h, si))):
        w, sf = weights[2 * j : 2 * j + 2]
        if (
            w.shape != (n // 256, 256, k // 2 if j < 2 else k)
            or sf.shape != (n // 256, k // 64, 256)
            or not w.is_contiguous()
            or not sf.is_contiguous()
            or (j >= 2 and w.dtype != torch.float8_e4m3fn)
        ):
            raise ValueError(f"Invalid Stage4 weight {j}: {w.shape}, scale {sf.shape}")


def compile_kernel(opts, group, leader):
    def build():
        from sglang.kernels.ops.mega_moe.tilelang_mega_moe_stage4 import (
            build_mega_moe_stage4,
            ensure_urma_lib,
        )

        if opts["combine_urma"]:
            ensure_urma_lib()
        return build_mega_moe_stage4(**opts)

    if group is None:
        return build()
    result = None
    for first in (True, False):
        error = None
        if leader == first:
            try:
                result = build()
            except Exception as exc:
                error = exc
        # A failed node leader must not leave peers waiting in the next barrier.
        failed = torch.tensor([int(error is not None)], device="npu", dtype=torch.int32)
        dist.all_reduce(failed, group=group)
        if failed.item():
            raise RuntimeError(
                "Stage4 compilation failed on one or more EP ranks"
            ) from error
        dist.barrier(group)
    return result


class Stage4Buffer:
    # The combine kernel applies the model's scale after BF16 rounding.
    defer_routed_scale = True

    def __init__(self, ep, modules, clamp_of, topology, cap, early):
        self.group = self.raw = self.manager = None
        self.rank, self.size = ep.rank(), ep.size()
        self.cap = cap
        self._reported = set()
        try:
            self._prepare(ep, modules, clamp_of, topology, early)
        except Exception:
            self.destroy()
            raise

    def _prepare(self, ep, modules, clamp_of, topology, early):
        hosts = [0]
        if self.size > 1:
            # The prefill provider already owns the EP communicator's peermem
            # base. Isolate Stage4's independent sentinel banks and lifetime.
            ranks = dist.get_process_group_ranks(ep)
            if ranks != sorted(ranks):
                raise ValueError("Stage4 requires ordered EP ranks")
            self.group = dist.new_group(
                ranks=ranks, backend="hccl", use_local_synchronization=True
            )
            dist.all_reduce(
                torch.ones(4, device="npu", dtype=torch.float32), group=self.group
            )
            torch.npu.synchronize()
            names = [None] * self.size
            dist.all_gather_object(names, socket.gethostname(), group=self.group)
            hosts = (
                list(topology["rank_hosts"])
                if topology and "rank_hosts" in topology
                else [names.index(name) for name in names]
            )
            if len(hosts) != self.size:
                raise ValueError("Stage4 rank_hosts must cover the EP group")
        self.hosts = hosts
        self.opts = opts = build_options(modules[0], hosts, self.cap, early)
        self._check_layers(modules, clamp_of)
        if self.group is not None:
            configs = [None] * self.size
            dist.all_gather_object(
                configs, (hosts, opts, len(modules)), group=self.group
            )
            if any(config != configs[0] for config in configs):
                raise ValueError("Stage4 protocol must match across all EP ranks")
        self.kernel, layout = compile_kernel(
            opts, self.group, hosts.index(hosts[self.rank]) == self.rank
        )
        self.num_bytes = layout.num_aligned_bytes
        self.extra = ()
        if self.group is None:
            buf = torch.empty(self.num_bytes, device="npu", dtype=torch.uint8)
            offsets = [0]
        else:
            import deep_gemm

            backend = self.group._get_backend(torch.device("npu"))
            name = backend.get_hccl_comm_name(self.rank)
            self.raw = deep_gemm._C.SymmBuffer(
                self.rank, self.size, name, self.num_bytes
            )
            buf = self.raw.buffer.view(torch.uint8)[: self.num_bytes]
            ptrs = self.raw.buffer_ptrs
            offsets = [p - ptrs[self.rank] for p in ptrs]
            if opts["combine_urma"]:
                from sglang.kernels.ops.mega_moe.tilelang_mega_moe_stage4 import (
                    UrmaChannelManager,
                )

                self.manager = UrmaChannelManager(
                    name, buf, self.rank, self.size, hosts
                )
                self.extra = (self.manager.device_channels_addr, self.manager.urma_rows)
        peer = torch.tensor(offsets, device="npu", dtype=torch.int64)
        layout.init_workspace(buf, use_sentinel=opts["use_sentinel_combine"])
        v = layout.slice_views(buf)
        self.x = v["in_x"]
        self.x_sf = v["in_x_sf"].view(torch.int16)
        self.topk_idx, self.topk_weights = v["topk_idx"], v["topk_weights"]
        self.args = (
            buf,
            peer,
            self.x,
            v["in_x_sf"],
            v["r_l1_x"],
            v["r_l1_sf"],
            v["r_l2_x"],
            v["r_l2_sf"],
            v["r_out"],
            v["sh_l2_x"],
            v["sh_l2_sf"],
            v["sh_out"],
        )
        self.rms = torch.ones(opts["hidden"], device="npu", dtype=torch.bfloat16)
        self.stats = torch.zeros(
            opts["num_experts"] // self.size, device="npu", dtype=torch.int32
        )
        torch.npu.synchronize()
        if self.group is not None:
            dist.barrier(self.group)
        logger.warning(
            "Stage4 MegaMoE ready: %s workspace %.1f MiB",
            opts,
            self.num_bytes / (1 << 20),
        )

    def _check_layers(self, modules, clamp_of):
        early = self.opts["dispatch_urma_experts"]
        for moe in modules:
            clamp = clamp_of(moe.experts.moe_runner_config)
            if not math.isfinite(clamp) or clamp <= 0:
                raise ValueError(
                    "Stage4 soft clamp needs a finite positive swiglu_limit"
                )
            if build_options(moe, self.hosts, self.cap, early) != self.opts:
                raise ValueError(
                    "Stage4 layers must have matching geometry and scaling"
                )
            check_weights(moe, self.opts)

    def accepts(self, rows, batch, counts, capturing, *, draft=False):
        mode = batch.forward_mode
        if mode.is_decode_or_idle():
            if mode.is_idle():
                phase = "draft_idle" if draft else "target_idle"
            else:
                phase = "draft_decode" if draft else "target_decode"
        elif draft and mode.is_draft_extend_v2():
            phase = "draft_extend"
        elif not draft and mode.is_target_verify():
            phase = "target_verify"
        else:
            return False
        reason = None
        if self.size == 1 or capturing:
            if rows > self.cap:
                reason = "bucket exceeds cap"
        elif batch.is_extend_in_batch:
            reason = "mixed prefill"
        elif not counts or len(counts) != self.size:
            reason = "missing or mismatched EP counts"
        elif max(counts) > self.cap:
            reason = "peer exceeds cap"
        elif rows > self.cap:
            raise RuntimeError("Stage4 local rows exceed published EP budget")
        if self.rank == 0 and not torch.compiler.is_compiling():
            key = (phase, capturing, reason, rows if capturing else None)
            if key not in self._reported:
                self._reported.add(key)
                logger.warning(
                    "Stage4 route=%s phase=%s capture=%s rows=%d cap=%d ep=%d counts=%s",
                    "selected" if reason is None else "fallback: " + reason,
                    phase,
                    capturing,
                    rows,
                    self.cap,
                    self.size,
                    None if not counts else (len(counts), max(counts)),
                )
        return reason is None

    def run(self, y, rows, clamp, stats, *weights):
        if not (0 < rows <= self.cap and y.size(0) == self.cap):
            raise ValueError("Invalid Stage4 token count or output capacity")
        if not stats.numel():
            stats = self.stats
        if (
            stats.dtype != torch.int32
            or stats.shape != self.stats.shape
            or not stats.is_contiguous()
        ):
            raise ValueError("Stage4 requires contiguous int32 local expert counts")
        self.kernel(
            *self.args,
            *weight_views(*weights),
            self.rms,
            y,
            stats,
            rows,
            self.rank,
            clamp,
            1e-6,
            *self.extra,
        )
        if self.rank == 0 and "launch" not in self._reported:
            self._reported.add("launch")
            logger.warning("Stage4 kernel submitted rows=%d cap=%d", rows, self.cap)

    def destroy(self):
        if self.manager is not None:
            self.manager.destroy()
            self.manager = None
        if self.raw is not None:
            self.raw.destroy()
            self.raw = None
        if self.group is not None:
            dist.destroy_process_group(self.group)
            self.group = None
