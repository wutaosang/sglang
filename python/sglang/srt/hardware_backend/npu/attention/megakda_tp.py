# SPDX-License-Identifier: Apache-2.0
"""GLM target-only MegaKDA Mode B (rank-major HCCS TP8).

Set SGLANG_NPU_MEGAKDA_TP_FUSION=1 and point SGL_MEGA_KDA_CCE_SO at
libmega_kda_cce.so. SGLang initializes the TP context using its native ops.
The KDA group owns the symmetric arena and device epoch across all layers,
backends and graph captures. Never reset the epoch between replays.
"""

from __future__ import annotations

import logging
import math
import os

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention import mega_kda_cce, megakda_verify
from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
    prepare_kda_tp_weights,
)
from sglang.srt.utils.common import round_up

logger = logging.getLogger(__name__)

_MAX_SEQ_LEN = 16  # mega_kda_params.h MAX_S
_SYM_MAGIC = 0x4B4441545053594D  # MegaKDA-CCE KDA TP symmetric arena
_IPC_KEY_BYTES = 128


def _gather_stage(group, step, *args):
    """Exchange each stage's result or error before peers enter the next one."""
    try:
        value, error = step(*args), None
    except Exception as exc:  # noqa: BLE001 - a rank-local failure must reach all peers
        value, error = None, f"rank {group.rank_in_group}: {exc}"
    reports = group.all_gather_object((value, error))
    errors = [err for _, err in reports if err]
    if errors:
        stage = step.__name__.lstrip("_")
        raise RuntimeError(f"MegaKDA TP {stage} failed: {', '.join(errors)}")
    return [result for result, _ in reports]


class _KdaTpComm:
    """One symmetric arena per rank, shared across all target layers and graphs."""

    hidden_size = 7168

    def __init__(self, group, max_local_tokens):
        self.rank = group.rank_in_group
        self.world_size = group.world_size
        self.max_local_tokens = max_local_tokens
        self._ptr = 0
        self._local_key = None
        self._peer_keys = {}
        self._group = None
        try:
            devices = _gather_stage(group, self._allocate)
            keys = _gather_stage(group, self._export, devices)
            # From this point, even a partial import needs collective teardown.
            self._group = group
            _gather_stage(group, self._map_peers, keys)
        except BaseException:
            self.close()
            raise

    def _allocate(self):
        # The kernel indexes two copies of each region by epoch & 1.
        # The first 512 bytes hold the 16-int64 CCE header and its padding.
        elements = self.max_local_tokens * self.hidden_size
        sizes = (
            elements,  # MXFP8 activations
            elements // 32,  # one E8M0 scale per 32 elements
            self.world_size * elements * 2,  # BF16 partial outputs
            512,  # communication signals
        )
        offset = 512
        header = [_SYM_MAGIC]
        for size in sizes:
            stride = round_up(size, 512)
            header.extend((offset, offset + stride))
            offset += 2 * stride
        header.extend(
            (self.max_local_tokens, self.hidden_size, self.world_size, 0, 0, 0, 0)
        )
        self.total_sym_bytes = offset
        cce = torch.ops.cce
        self._ptr = cce.kda_tp_alloc_sym(offset)
        rc = cce.kda_tp_write_sym_header(
            self._ptr, torch.tensor(header, dtype=torch.int64, device="cpu")
        )
        if rc:
            raise RuntimeError(f"kda_tp_write_sym_header returned {rc}")
        return torch.npu.current_device(), os.getpid()

    def _export(self, devices):
        cce = torch.ops.cce
        local_device = devices[self.rank][0]
        for device, _ in devices:
            if device != local_device:
                # Other communicators may already have enabled this peer.
                cce.kda_tp_enable_peer_access(device)

        # The CCE export op appends an int32 ACL status after the opaque key.
        for flags in (1, 0):
            result = cce.kda_tp_ipc_export_key(self._ptr, self.total_sym_bytes, flags)
            rc = int(result[_IPC_KEY_BYTES : _IPC_KEY_BYTES + 4].view(torch.int32)[0])
            if not rc:
                break
        else:
            raise RuntimeError(f"kda_tp_ipc_export_key returned {rc}")
        self._local_key = result[:_IPC_KEY_BYTES]
        if flags == 0:
            pids = torch.tensor(
                [pid for _, pid in devices], dtype=torch.int32, device="cpu"
            )
            rc = cce.kda_tp_ipc_set_import_pids(self._local_key, pids)
            if rc:
                raise RuntimeError(f"kda_tp_ipc_set_import_pids returned {rc}")
        return bytes(self._local_key.tolist())

    def _map_peers(self, keys):
        cce = torch.ops.cce
        ptrs = [self._ptr] * self.world_size
        for rank, data in enumerate(keys):
            if rank == self.rank:
                continue
            key = torch.tensor(list(data), dtype=torch.uint8, device="cpu")
            for flags in (1, 0):
                rc, ptr = cce.kda_tp_ipc_import_key(key, flags).tolist()
                if not rc:
                    break
            if rc or not ptr:
                raise RuntimeError(
                    f"kda_tp_ipc_import_key for peer {rank} failed, rc={rc}"
                )
            self._peer_keys[rank] = key
            ptrs[rank] = ptr

        device = torch.device("npu", torch.npu.current_device())
        self.peer_sym_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=device)
        self.epoch = torch.zeros(1, dtype=torch.int64, device=device)
        # Publish these tensors only after they are visible to capture and eager streams.
        torch.npu.synchronize()

    def _unmap_peers(self):
        failed = {}
        for rank, key in list(self._peer_keys.items()):
            rc = torch.ops.cce.kda_tp_ipc_close(key)
            if rc:
                failed[rank] = rc
            else:
                del self._peer_keys[rank]
        if failed:
            raise RuntimeError(f"kda_tp_ipc_close failed for peers (rank: rc) {failed}")

    def close(self):
        if self._group is not None:
            # No owner may free its arena while a peer still has a live mapping.
            _gather_stage(self._group, self._unmap_peers)
            self._group = None
        if self._local_key is not None:
            rc = torch.ops.cce.kda_tp_ipc_close(self._local_key)
            if rc:
                raise RuntimeError(
                    f"kda_tp_ipc_close on rank {self.rank} returned {rc}"
                )
            self._local_key = None
        if self._ptr:
            rc = torch.ops.cce.kda_tp_free_sym(self._ptr)
            if rc:
                raise RuntimeError(f"kda_tp_free_sym on rank {self.rank} returned {rc}")
            self._ptr = 0


def _validate_layer(module):
    """Check rank-local weights before peers can enter a device barrier."""
    layer = module.attn
    if not layer._megakda_weights or module.local_num_heads != 12:
        raise ValueError(
            f"MegaKDA Mode B needs GLM H=7168, D=128, 12 local heads and a gate lower_bound "
            f"on layer {module.layer_idx}"
        )
    w = layer._megakda_weights[0]
    if not -5 <= layer.lower_bound <= 0 or not 0 < w.rms_norm_eps < math.inf:
        raise ValueError(
            f"Invalid lower_bound or RMS epsilon on layer {module.layer_idx}"
        )
    nz = megakda_verify._projection_in_nz(w.qkv_weight)
    for weight, scale in (
        (w.qkv_weight, w.qkv_scale),
        (w.decay_a_weight, w.decay_a_scale),
        (w.beta_weight, w.beta_scale),
        (w.output_weight, w.output_scale),
        (w.gate_a, w.gate_a_scale),
    ):
        megakda_verify.validate_kda_scale(scale, *weight.shape)
        if (
            scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or scale.data_ptr() % 32
        ):
            raise ValueError(f"Invalid MXFP8 scale on layer {module.layer_idx}")
        # The low-rank gate matrix has its own ND/NZ selector.
        if weight is not w.gate_a and megakda_verify._projection_in_nz(weight) != nz:
            raise ValueError(f"Mixed ND/NZ projections on layer {module.layer_idx}")


def _preflight(model, group, width):
    from sglang.srt.hardware_backend.npu.utils import is_ascend_950
    from sglang.srt.kda_layout import kda_record_length
    from sglang.srt.runtime_context import (
        get_exec,
        get_lora,
        get_parallel,
        get_schedule,
    )

    if not is_ascend_950() or group.world_size != 8:
        raise ValueError("MegaKDA Mode B needs an Ascend 950 TP8 group")
    # Rank-order AG needs enough AIVs to cover every peer, with two AIVs per AIC.
    if 0 < int(os.getenv("MEGAKDA_NUM_AI_CORES") or 0) < 4:
        raise ValueError("TP8 Mode B requires MEGAKDA_NUM_AI_CORES >= 4 or unset")
    if get_lora().enable_lora or get_lora().lora_paths:
        raise ValueError("MegaKDA Mode B cannot bypass LoRA projections")
    mamba = get_exec().mamba
    if width > 1:
        length = kda_record_length(mamba.linear_replayssm_cache_len, width)
        if length % 8 or length > 64:
            raise ValueError(
                f"MegaKDA needs ReplaySSM ring length divisible by 8 and <= 64, got {length}"
            )
    elif mamba.enable_linear_replayssm:
        raise ValueError(
            "MegaKDA single-token decode updates state directly, disable --enable-linear-replayssm"
        )
    if (
        not megakda_verify._megakda_enabled()
        or mega_kda_cce.megakda_backend() != "cce"
        or not mega_kda_cce.megakda_cce_enabled()
    ):
        raise ValueError("MegaKDA Mode B requires MegaKDA verify and the CCE backend")
    library = mega_kda_cce.load_library()
    logger.info("MegaKDA Mode B library %s", library)
    modules = prepare_kda_tp_weights(model, width, fused=True)
    for module in modules:
        _validate_layer(module)
    layers = tuple(m.layer_idx for m in modules)
    graph = get_exec().graph.cuda_graph_config.decode
    running = get_schedule().max_running_requests // get_parallel().attn_dp_size
    # The kernel computes peer offsets from its own arena header. Capacity
    # must cover physical padding and be identical on every head rank.
    tokens = max(running, graph.max_bs or 0, max(graph.bs or (0,))) * width
    return tokens, (layers, graph.backend, graph.bs)


def initialize_kda_tp(model, group, width):
    """Agree on the route before any rank sets up IPC or captures a graph."""
    enabled = envs.SGLANG_NPU_MEGAKDA_TP_FUSION.get()
    signature = error = None
    tokens = 0
    if enabled and width <= _MAX_SEQ_LEN:
        try:
            tokens, signature = _preflight(model, group, width)
        except Exception as exc:  # noqa: BLE001 - report local errors to every peer
            # All participants must see a local rejection before exchanging
            # any IPC keys. A device-side TP barrier has no timeout.
            error = f"rank {group.rank_in_group}: {exc}"
    # Include disabled peers in this single startup check. No host collective
    # is added to capture, replay, request admission or slot retirement.
    diag = os.getenv("GLM_KDA_DIAG") == "1"
    reports = group.all_gather_object((enabled, width, tokens, diag, signature, error))
    if any(r != reports[0] for r in reports) or error:
        raise RuntimeError(
            f"Inconsistent or unsupported MegaKDA TP configuration: {reports}"
        )
    if not enabled or width > _MAX_SEQ_LEN:
        if enabled:
            logger.warning(
                "MegaKDA Mode B cannot run T=%d, using the original KDA TP path", width
            )
        prepare_kda_tp_weights(model, width)
        return

    group.kda_tp_comm = _KdaTpComm(group, tokens)
    logger.info(
        "MegaKDA Mode B ranks=%s T=%d max_local_tokens=%d arena_bytes=%d",
        group.ranks,
        width,
        group.kda_tp_comm.max_local_tokens,
        group.kda_tp_comm.total_sym_bytes,
    )


def run_megakda_tp(comm, layer, cache, rows, x):
    """Launch once on local BF16 activations. The kernel returns the reduced shard."""
    tokens = rows.bucket * rows.width
    if (
        not 0 < tokens <= comm.max_local_tokens
        or x.shape != (tokens, comm.hidden_size)
        or x.dtype != torch.bfloat16
    ):
        raise ValueError(
            "MegaKDA Mode B needs a nonempty local BF16 [B*T,H] bucket within IPC capacity"
        )
    w = layer._megakda_weights[0]
    rawv, rawk, g, beta = (
        megakda_verify._replayssm_ring(cache) if rows.width > 1 else (None,) * 4
    )
    # No seq_gather_*, query_start_loc or separate projection reduction.
    # Each -1 skips all state writes, including writes to the raw replay ring.
    return torch.ops.cce.mega_recurrent_kda(
        x.contiguous(),
        w.qkv_weight,
        w.decay_a_weight,
        w.decay_b_weight,
        w.beta_weight,
        None,
        w.norm_weight,
        w.output_weight,
        w.conv1d_weight,
        cache.conv[0],
        cache.temporal,
        rows.slots,
        rows.slots,
        rows.history,
        rows.pending,
        w.a_log,
        w.dt_bias,
        layer.head_k_dim**-0.5,
        float(layer.lower_bound),
        w.rms_norm_eps,
        replayssm_rawv=rawv,
        replayssm_rawk=rawk,
        replayssm_g=g,
        replayssm_beta=beta,
        replayssm_ring_indices=rows.slots if rawv is not None else None,
        pad_slot_id=-1,
        output_gate_a_weight=w.gate_a,
        output_gate_b_weight=w.gate_b,
        seq_len=rows.width,
        qkv_projection_weight_scale=w.qkv_scale,
        decay_projection_a_weight_scale=w.decay_a_scale,
        beta_projection_weight_scale=w.beta_scale,
        output_projection_weight_scale=w.output_scale,
        output_gate_a_weight_scale=w.gate_a_scale,
        tp_peer_sym_ptrs=comm.peer_sym_ptrs,
        tp_rank=comm.rank,
        tp_world_size=comm.world_size,
        tp_epoch=comm.epoch,
    )
