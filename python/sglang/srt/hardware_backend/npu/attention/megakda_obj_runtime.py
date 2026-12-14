# Vendored from the megakda_fp8_v8 operator delivery (v5.21 / v6.0 spec).
# Keep in sync with the megakda.o build; the object is loaded through
# MEGAKDA_OBJ_PATH.
"""Ascend 950DT MegaKDA v5 runtime (complete v5.7 superset + v3 backward compat).

Single-launch mixed AIC/AIV CCE kernel (`mega_kda_fused`) plus multi-layer companion
commit operator (`commit_kda_replayssm`), compiled into one `.o` (`megakda.o`) and
loaded via `ascend_o_runtime`.

Features:
- 100% compatible 20 positional arguments with v5.7 / v3 / cannbot ABI
- v5.7 ReplaySSM (4 ring tensors + in-kernel Phase R lazy replay + Phase V Read-Only WY + Radix track)
- Companion `commit_kda_replayssm` (single-launch 64-AIV multi-layer commit, 0.00e+00 bit-exact with Phase R)
- Dual-pool zero-copy (`initial_state_source`, `initial_state_indices`, 4D/5D `recurrent_state`)
- Decoupled `(conv_state, recurrent_state, initial_state_source)` dtypes in `{BF16, FP32}`
- `pad_slot_id` (auto `-1` for ReplaySSM / 5D / dual-pool; auto `0` for Legacy 4D single-pool)
- Arbitrary `N in [1, 96]` (even & odd), `S >= 1` (arbitrary q_seq!), `B >= 1`, `H = 7168`, `D = 128`
- Automatic per-weight ND / FRACTAL_NZ detection, `output_gate_projection_weight=None`
- Native support for all 3 `conv1d_weight` layouts, all 3 `output_gate` shapes, INT32/INT64 indices
- 0.00 MB persistent workspace (transient `torch.empty` via NPUCachingAllocator, NPUGraph-safe)
- Zero `torch.zeros`, zero host-device synchronization (`D2H`), full v3 `replay_ssm` compat
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Optional, Tuple

import torch

# The runtime is NPU-only: torch_npu and ascend_o_runtime are unavailable on
# CPU-only development hosts. Keep the import error and surface it when a
# kernel is actually requested, so importing this module never breaks the tree.
_RUNTIME_IMPORT_ERROR: Optional[str] = None
try:  # pragma: no cover - depends on the deployment image
    import torch_npu  # noqa: F401
    from ascend_o_runtime import Arg, Kernel
except Exception as exc:  # noqa: BLE001 - report the real reason at load time
    Arg = Kernel = None  # type: ignore[assignment]
    _RUNTIME_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

HEAD_DIM = 128
HIDDEN_SIZE = 7168
NUM_BLOCKS = 32
ACL_FORMAT_FRACTAL_NZ = 29
ACL_FORMAT_FRACTAL_NZ_C0_32 = 51

# MXFP8 mx_nz_flags bits (must match csrc/stage1_mxfp8.hpp)
_MX_NZ_WQ       = 1 << 0
_MX_NZ_WK       = 1 << 1
_MX_NZ_WV       = 1 << 2
_MX_NZ_DA       = 1 << 3
_MX_NZ_DB       = 1 << 4
_MX_NZ_BETA     = 1 << 5
_MX_NZ_GA       = 1 << 6
_MX_NZ_GB       = 1 << 7
_MX_NZ_OUT      = 1 << 8
_MX_SNZ_Q       = 1 << 16
_MX_SNZ_K       = 1 << 17
_MX_SNZ_V       = 1 << 18
_MX_SNZ_DA      = 1 << 19
_MX_SNZ_BETA    = 1 << 20
_MX_SNZ_GA      = 1 << 21
_MX_SNZ_OUT     = 1 << 22
_MX_GATE_SHIFT  = 24
_MX_QKV_CAT_NZ  = 1 << 26
_MX_QKV_CAT_ND  = 1 << 27

# Mode flag bits (must match csrc/stage2_v5.hpp)
_FLAG_COMPUTE_GATE = 1 << 0
_FLAG_NZ_SHIFT     = 3
_FLAG_STATE_SHIFT  = 9
_FLAG_CONV_FP32    = 1 << 11
_FLAG_REC_BF16     = 1 << 12
_FLAG_INIT_BF16    = 1 << 13
_FLAG_HAS_INIT_SRC = 1 << 14
_FLAG_REC_5D       = 1 << 15
_FLAG_HAS_TRACK    = 1 << 16
_FLAG_CONV_IDX_I64 = 1 << 17
_FLAG_INIT_IDX_I64 = 1 << 18
_FLAG_SSM_IDX_2D   = 1 << 19
_FLAG_CACHE_W_L2       = 1 << 20
_FLAG_L2_HINT4              = 1 << 21
_FLAG_DIRECT_GATED_NZ        = 1 << 25
_FLAG_SSM_IDX_SAME_AS_INIT   = 1 << 26

# Gated-RMSNorm gamma dtype flag (must match csrc/stage2_v5.hpp)
_V4_ONORM_BF16     = 1 << 7

_STATE_LEGACY_FINAL = 0
_STATE_LEGACY_SNAP  = 1
_STATE_REPLAY_SSM   = 2

_KERNEL_CACHE: dict[str, Tuple[Kernel, Kernel]] = {}
_MXFP8_KERNEL_CACHE: dict[str, Kernel] = {}


def _default_obj_path() -> str:
    env_p = os.environ.get("MEGAKDA_OBJ_PATH", "")
    if env_p:
        return env_p
    return str(Path(__file__).resolve().parent / "megakda.o")


def runtime_available() -> Optional[str]:
    """``None`` when the v5 runtime can load, otherwise the reason it cannot."""
    if Kernel is None:
        return f"ascend_o_runtime/torch_npu unavailable ({_RUNTIME_IMPORT_ERROR})"
    return None


def obj_path() -> str:
    """The ``megakda.o`` path the runtime will load."""
    return _default_obj_path()


def _get_kernels(obj_path: Optional[str] = None) -> Tuple[Kernel, Kernel]:
    reason = runtime_available()
    if reason is not None:
        raise RuntimeError(f"megaKDA v5 runtime unavailable: {reason}")
    path = str(Path(obj_path).resolve()) if obj_path else _default_obj_path()
    pair = _KERNEL_CACHE.get(path)
    if pair is not None:
        return pair
    if not os.path.exists(path):
        raise FileNotFoundError(f"MegaKDA object not found: {path}. Run build.sh first.")

    k_main = Kernel(
        obj=path,
        symbol="mega_kda_fused",
        engine="mix",
        args=[
            Arg.ptr("hidden"),
            Arg.ptr("w_qkv"),
            Arg.ptr("w_decay_a"),
            Arg.ptr("w_decay_b"),
            Arg.ptr("w_beta"),
            Arg.ptr("w_gate"),
            Arg.ptr("output_norm_w"),
            Arg.ptr("w_out"),
            Arg.ptr("conv_w"),
            Arg.ptr("conv_state"),
            Arg.ptr("recurrent_state"),
            Arg.ptr("init_state_src"),
            Arg.ptr("conv_state_indices"),
            Arg.ptr("ssm_state_indices"),
            Arg.ptr("init_state_indices"),
            Arg.ptr("conv_num_accepted"),
            Arg.ptr("num_accepted_tokens"),
            Arg.ptr("a_log"),
            Arg.ptr("dt_bias"),
            Arg.ptr("ext_gate_in"),
            Arg.ptr("ring_rawv"),
            Arg.ptr("ring_rawk"),
            Arg.ptr("ring_g"),
            Arg.ptr("ring_beta"),
            Arg.ptr("ring_indices"),
            Arg.ptr("track_indices"),
            Arg.ptr("steps_to_track"),
            Arg.ptr("ws_raw_qkv_2"),
            Arg.ptr("ws_raw_gate_2"),
            Arg.ptr("ws_decay_a"),
            Arg.ptr("ws_raw_beta"),
            Arg.ptr("ws_raw_decay"),
            Arg.ptr("ws_gated_pair"),
            Arg.ptr("ws_act_nz"),
            Arg.ptr("output"),
            Arg.u32("B"),
            Arg.u32("S"),
            Arg.u32("N"),
            Arg.u32("L_conv"),
            Arg.u32("L_ring"),
            Arg.i32("pad_slot_id"),
            Arg.u32("mode_flags"),
            Arg.u64("wave_spec"),
            Arg.u64("conv_stride_slot"),
            Arg.u64("conv_stride_l"),
            Arg.u64("rec_stride_slot"),
            Arg.u64("rec_stride_t"),
            Arg.u64("rec_stride_n"),
            Arg.u64("init_stride_slot"),
            Arg.u64("init_stride_n"),
            Arg.u64("ring_v_stride_slot"),
            Arg.u64("ring_v_stride_n"),
            Arg.u64("ring_b_stride_slot"),
            Arg.u64("ring_b_stride_n"),
            Arg.f32("scale"),
            Arg.f32("lower_bound"),
            Arg.f32("rms_norm_eps"),
        ],
    )

    k_commit = Kernel(
        obj=path,
        symbol="commit_kda_replayssm",
        engine="mix",
        args=[
            Arg.ptr("checkpoint_state"),
            Arg.ptr("ring_rawv"),
            Arg.ptr("ring_rawk"),
            Arg.ptr("ring_g"),
            Arg.ptr("ring_beta"),
            Arg.ptr("ssm_state_indices"),
            Arg.ptr("accept_lens"),
            Arg.ptr("ring_indices"),
            Arg.ptr("track_indices"),
            Arg.ptr("steps_to_track"),
            Arg.u32("num_layers"),
            Arg.u32("B_flush"),
            Arg.u32("N"),
            Arg.u32("L_ring"),
            Arg.i32("null_block_id"),
            Arg.u32("rec_is_bf16"),
            Arg.u32("has_track"),
            Arg.u64("ckpt_stride_layer"),
            Arg.u64("ckpt_stride_slot"),
            Arg.u64("ckpt_stride_n"),
            Arg.u64("ring_v_stride_layer"),
            Arg.u64("ring_v_stride_slot"),
            Arg.u64("ring_v_stride_n"),
            Arg.u64("ring_b_stride_layer"),
            Arg.u64("ring_b_stride_slot"),
            Arg.u64("ring_b_stride_n"),
        ],
    )

    _KERNEL_CACHE[path] = (k_main, k_commit)
    return k_main, k_commit


def _get_mxfp8_kernel(obj_path: Optional[str] = None) -> Kernel:
    reason = runtime_available()
    if reason is not None:
        raise RuntimeError(f"megaKDA v5 runtime unavailable: {reason}")
    path = str(Path(obj_path).resolve()) if obj_path else _default_obj_path()
    k = _MXFP8_KERNEL_CACHE.get(path)
    if k is not None:
        return k
    if not os.path.exists(path):
        raise FileNotFoundError(f"MegaKDA object not found: {path}. Run build.sh first.")

    k = Kernel(
        obj=path,
        symbol="mega_kda_fused_mxfp8",
        engine="mix",
        args=[
            Arg.ptr("hidden"),
            Arg.ptr("w_q"),
            Arg.ptr("s_q"),
            Arg.ptr("w_k"),
            Arg.ptr("s_k"),
            Arg.ptr("w_v"),
            Arg.ptr("s_v"),
            Arg.ptr("w_decay_a"),
            Arg.ptr("s_decay_a"),
            Arg.ptr("w_decay_b"),
            Arg.ptr("w_beta"),
            Arg.ptr("s_beta"),
            Arg.ptr("w_gate_a"),
            Arg.ptr("s_gate_a"),
            Arg.ptr("w_gate_b"),
            Arg.ptr("output_norm_w"),
            Arg.ptr("w_out"),
            Arg.ptr("s_out"),
            Arg.ptr("conv_w"),
            Arg.ptr("conv_state"),
            Arg.ptr("recurrent_state"),
            Arg.ptr("init_state_src"),
            Arg.ptr("conv_state_indices"),
            Arg.ptr("ssm_state_indices"),
            Arg.ptr("init_state_indices"),
            Arg.ptr("conv_num_accepted"),
            Arg.ptr("num_accepted_tokens"),
            Arg.ptr("a_log"),
            Arg.ptr("dt_bias"),
            Arg.ptr("ext_gate_in"),
            Arg.ptr("ring_rawv"),
            Arg.ptr("ring_rawk"),
            Arg.ptr("ring_g"),
            Arg.ptr("ring_beta"),
            Arg.ptr("ring_indices"),
            Arg.ptr("track_indices"),
            Arg.ptr("steps_to_track"),
            Arg.ptr("ws_raw_qkv"),
            Arg.ptr("ws_raw_gate"),
            Arg.ptr("ws_decay_a"),
            Arg.ptr("ws_raw_beta"),
            Arg.ptr("ws_raw_decay"),
            Arg.ptr("ws_gate_a"),
            Arg.ptr("ws_hidden_mxfp8"),
            Arg.ptr("ws_gated_mxfp8"),
            Arg.ptr("output"),
            Arg.u32("B"),
            Arg.u32("S"),
            Arg.u32("N"),
            Arg.u32("L_conv"),
            Arg.u32("L_ring"),
            Arg.i32("pad_slot_id"),
            Arg.u32("mode_flags"),
            Arg.u32("mx_nz_flags"),
            Arg.u64("wave_spec"),
            Arg.u64("conv_stride_slot"),
            Arg.u64("conv_stride_l"),
            Arg.u64("rec_stride_slot"),
            Arg.u64("rec_stride_t"),
            Arg.u64("rec_stride_n"),
            Arg.u64("init_stride_slot"),
            Arg.u64("init_stride_n"),
            Arg.u64("ring_v_stride_slot"),
            Arg.u64("ring_v_stride_n"),
            Arg.u64("ring_b_stride_slot"),
            Arg.u64("ring_b_stride_n"),
            Arg.f32("scale"),
            Arg.f32("lower_bound"),
            Arg.f32("rms_norm_eps"),
            # MegaRecurrentKDA v6.0 Spec Extensions
            Arg.ptr("conv_bias"),
            Arg.ptr("cu_seqlens"),
            Arg.ptr("intermediate_ssm"),
            Arg.ptr("ws_gated_pair_v4"),
            Arg.u32("T_total"),
            Arg.u32("v4_flags"),
            Arg.u64("inter_ssm_stride_slot"),
            Arg.u64("inter_ssm_stride_l"),
            Arg.u64("inter_ssm_stride_n"),
            Arg.f32("softplus_beta"),
            Arg.f32("softplus_threshold"),
            Arg.f32("qk_l2norm_eps"),
        ],
    )
    _MXFP8_KERNEL_CACHE[path] = k
    return k


def _is_fp8_tensor(tensor: Optional[torch.Tensor]) -> bool:
    if tensor is None:
        return False
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    return (fp8_dt is not None and tensor.dtype == fp8_dt) or (tensor.dtype == torch.uint8)


def _is_fractal_nz_fp8(tensor: Optional[torch.Tensor]) -> bool:
    if tensor is None:
        return False
    if int(torch_npu.get_npu_format(tensor)) in (ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_FRACTAL_NZ_C0_32):
        return True
    return tensor.ndim == 4 and tuple(tensor.shape[-2:]) == (16, 32)


def _normalize_mxfp8_scale(
    scale: Optional[torch.Tensor],
    expected_rows: int,
    expected_k: int,
    name: str,
) -> Tuple[torch.Tensor, bool]:
    if scale is None:
        raise ValueError(f"{name} is required in MXFP8 mode")
    if (expected_k % 64) != 0:
        raise ValueError(f"{name}: K={expected_k} must be a multiple of 64 for dav-3510 MXFP8")
    raw = scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
    raw = raw.contiguous()
    k32 = expected_k // 32
    k64 = expected_k // 64
    r_pad16 = ((expected_rows + 15) // 16) * 16
    if raw.ndim == 4 and tuple(raw.shape[-2:]) == (16, 2):
        if int(raw.shape[0]) != (r_pad16 // 16) or int(raw.shape[1]) != k64:
            raise ValueError(
                f"{name} NZ shape {tuple(raw.shape)} mismatch; expected ({r_pad16 // 16},{k64},16,2)"
            )
        return raw, True
    if raw.ndim == 3 and int(raw.shape[-1]) == 2:
        if int(raw.shape[0]) != expected_rows or int(raw.shape[1]) != k64:
            raise ValueError(
                f"{name} paired ND shape {tuple(raw.shape)} mismatch; expected ({expected_rows},{k64},2)"
            )
        return raw, False
    if raw.ndim == 2:
        if int(raw.shape[0]) != expected_rows or int(raw.shape[1]) != k32:
            raise ValueError(
                f"{name} ND shape {tuple(raw.shape)} mismatch; expected ({expected_rows},{k32})"
            )
        return raw, False
    raise ValueError(f"{name} unsupported MXFP8 scale shape {tuple(raw.shape)}")


@lru_cache(maxsize=4096)
def _choose_waves_mxfp8_analytical(
    N: int,
    B: int,
    S: int,
    is_nz: bool,
    state_mode: int,
    rec_is_bf16: bool,
    gate_mode: int,
) -> Tuple[int, int]:
    """Analytical 3-stage pipeline makespan optimizer calibrated for MXFP8 W8A8 (~1.94x faster S1/S3)."""
    if N <= 12:
        return _pack_waves((N,))
    M = B * S
    m_scale_s1 = (1.0 + 0.0018 * max(0, M - 48)) * (1.20 if M > 128 else 1.0)
    proj_mult = 4.0 if gate_mode == 2 else 3.0
    c_s1_per_proj = (0.74 / 3.0 if is_nz else 0.92 / 3.0) * m_scale_s1
    c_s1 = proj_mult * c_s1_per_proj
    c_p0 = (3.4 if is_nz else 4.2) + (1.2 if gate_mode == 1 else 0.0)
    c_s3 = (0.26 if is_nz else 0.32) * (1.20 if M > 128 else 1.0)
    t_sync = 2.0
    t_wave_ovh = 1.6 + 0.012 * M

    is_snap = (state_mode == _STATE_LEGACY_SNAP)
    dt_mult = 1.0 if rec_is_bf16 else 2.0
    t_hbm_task = dt_mult * ((0.55 * (S + 1)) if is_snap else (0.70 + 0.03 * S))
    t_per_task = 0.90 + 0.85 * S + (0.02 * S if S > 8 else 0.0) + t_hbm_task

    cands = []
    if N == 96:
        cands = [
            (32, 64), (48, 48), (64, 32),
            (32, 32, 32), (32, 48, 16), (48, 32, 16), (32, 40, 24), (24, 40, 32), (16, 32, 48),
            (24, 24, 24, 24), (16, 32, 32, 16), (16, 24, 40, 16), (12, 32, 40, 12),
            (12, 20, 24, 36, 4), (8, 24, 28, 32, 4), (12, 20, 20, 20, 20, 4),
            (8, 16, 20, 24, 24, 4), (8, 16, 20, 24, 20, 8), (12, 16, 20, 24, 20, 4),
        ]
    else:
        step = 4 if (N >= 24 and (N % 4) == 0) else 2
        for r0 in (0.33, 0.50, 0.67):
            w0 = max(step, min(N - step, int(round(N * r0 / float(step))) * step))
            if 0 < w0 < N:
                cands.append((w0, N - w0))
        if N >= 24:
            for r0, r1 in ((0.33, 0.33), (0.25, 0.35), (0.50, 0.33), (0.25, 0.50)):
                w0 = max(step, int(round(N * r0 / float(step))) * step)
                w1 = max(step, int(round(N * r1 / float(step))) * step)
                w2 = N - w0 - w1
                if w2 > 0:
                    cands.append((w0, w1, w2))
        if N >= 32 and (N % 4) == 0:
            w0 = max(4, min(12, int(round(N * 0.125 / 4.0)) * 4))
            w3 = 4
            rem = N - w0 - w3
            w1 = max(4, (rem // 8) * 4)
            w2 = rem - w1
            if w1 > 0 and w2 > 0:
                cands.append((w0, w1, w2, w3))

    seen = set()
    uniq_cands = []
    for ws in cands:
        if ws not in seen:
            seen.add(ws)
            uniq_cands.append(ws)

    def _sim(ws: Tuple[int, ...]) -> float:
        W = len(ws)
        nb = [0]
        for wi in ws:
            nb.append(nb[-1] + wi)
        can_overlap_s3 = (W > 1 and M <= 256)
        s3_w0 = (
            0 if not can_overlap_s3
            else (2 if (W >= 5 and nb[3] <= 64) else (1 if (W >= 4 and nb[2] <= 64) else 0))
        )
        s1_end = [0.0] * W
        s2_end = [0.0] * W
        prev_s1 = 0.0
        prev_s2 = 0.0
        for i, wi in enumerate(ws):
            u_tot = int(proj_mult) * wi * 8 + (8 + (N + 15) // 16 + (8 if gate_mode == 1 else 0) if (i == 0 and M <= 128) else 0)
            rem32 = u_tot % 32
            max_u = (u_tot + 31) // 32
            extra_pnls = max(0, (max_u + 11) // 12 - 1)
            strag = (0.0 if rem32 == 0 else (32 - rem32) / 32.0) * 0.25 + extra_pnls * 0.35
            t1 = wi * c_s1 + (c_p0 if i == 0 else 0.0) + strag + (t_wave_ovh if i > 0 else 0.0)
            prev_s1 = prev_s1 + t1 + (t_sync if i > 0 else 0.0)
            s1_end[i] = prev_s1
            tasks_i = math.ceil(B * wi / 64.0)
            pack_ovh = 2.8 if (i >= s3_w0) else 0.1
            t2 = pack_ovh + tasks_i * t_per_task
            prev_s2 = max(prev_s1, prev_s2) + t2
            s2_end[i] = prev_s2
        if not can_overlap_s3:
            return max(s1_end[-1], s2_end[-1]) + N * c_s3 + t_sync
        prev_s3 = s1_end[-1]
        for i in range(s3_w0, W):
            w_heads = nb[i + 1] if (i == s3_w0) else ws[i]
            prev_s3 = max(prev_s3, s2_end[i]) + w_heads * c_s3 + (0.6 if i > s3_w0 else 0.0)
        return prev_s3

    best_ws = min(uniq_cands, key=_sim)
    return _pack_waves(best_ws)


# Hardware-calibrated Cold-L2 wave schedules for MXFP8 W8A8 v5.17 (N=96, S=6, BF16 state):
# Keys: (B, is_replayssm, is_nz) -> tuple of wave head counts summing to 96.
_WAVE_TABLE_MXFP8: dict[Tuple[int, bool, bool], Tuple[int, ...]] = {
    (2,  True,  True):  (48, 48),
    (2,  True,  False): (48, 48),
    (2,  False, True):  (64, 32),
    (2,  False, False): (64, 32),
    (4,  True,  True):  (48, 48),
    (4,  True,  False): (48, 48),
    (4,  False, True):  (48, 48),
    (4,  False, False): (48, 48),
    (8,  True,  True):  (48, 48),
    (8,  True,  False): (48, 48),
    (8,  False, True):  (32, 48, 16),
    (8,  False, False): (32, 48, 16),
    (16, True,  True):  (48, 48),
    (16, True,  False): (48, 48),
    (16, False, True):  (16, 32, 32, 16),
    (16, False, False): (12, 32, 40, 12),
    (32, True,  True):  (32, 32, 32),
    (32, True,  False): (32, 32, 32),
}

# Hardware-calibrated Cold-L2 wave schedules for MXFP8 W8A8 v5.21 (N=96, S=6, FP32 state, Peer @FP8):
# Keys: (B, is_replayssm, is_nz) -> tuple of wave head counts summing to 96.
_WAVE_TABLE_MXFP8_FP32: dict[Tuple[int, bool, bool], Tuple[int, ...]] = {
    (2,  True,  True):  (48, 48),
    (2,  True,  False): (48, 48),
    (2,  False, True):  (64, 32),
    (2,  False, False): (64, 32),
    (4,  True,  True):  (48, 48),
    (4,  True,  False): (48, 48),
    (4,  False, True):  (48, 48),
    (4,  False, False): (48, 48),
    (8,  True,  True):  (48, 48),
    (8,  True,  False): (48, 48),
    (8,  False, True):  (32, 32, 32),
    (8,  False, False): (32, 32, 32),
    (16, True,  True):  (48, 48),
    (16, True,  False): (48, 48),
    (16, False, True):  (16, 32, 32, 16),
    (16, False, False): (16, 32, 32, 16),
    (32, True,  True):  (24, 24, 24, 24),
    (32, True,  False): (24, 24, 24, 24),
}

def _unpack_waves(wave_spec: int) -> Tuple[int, ...]:
    ws = []
    for i in range(6):
        v = (wave_spec >> (i * 8)) & 0xFF
        if v > 0:
            ws.append(v)
    return tuple(ws)

def _choose_cube_wave_mask(
    N: int,
    B: int,
    S: int,
    state_mode: int,
    rec_is_bf16: bool,
    init_is_bf16: bool,
    waves: Tuple[int, ...],
) -> int:
    if state_mode != _STATE_REPLAY_SSM or S > 8 or B < 8 or N < 32 or (rec_is_bf16 != init_is_bf16):
        return 0
    W = len(waves)
    if W == 0 or any((B * w) > 4096 for w in waves):
        return 0
    env_m = os.environ.get("MEGAKDA_CUBE_MASK", "")
    if env_m != "":
        return int(env_m, 0) & ((1 << W) - 1)
    if B >= 4 and N >= 32 and W == 2 and (B * max(waves)) <= 1536:
        return 0b11
    if B == 16 and W == 3:
        return 0b111
    if B >= 32 and rec_is_bf16 and W >= 3:
        if (B * N * 32768) <= (112 * 1024 * 1024):
            return (1 << W) - 1
        return ((1 << W) - 1) ^ ((1 << (W - 2)) - 1)
    return 0


def _choose_waves_mxfp8(
    N: int,
    B: int,
    S: int,
    is_nz: bool,
    state_mode: int,
    rec_is_bf16: bool,
    gate_mode: int,
) -> Tuple[int, int]:
    env_spec = os.environ.get("MEGAKDA_MXFP8_WAVES", "") or os.environ.get("MEGAKDA_WAVES", "")
    if env_spec:
        ws = tuple(int(x) for x in env_spec.split(",") if x.strip())
        if sum(ws) == N and 1 <= len(ws) <= 6:
            return _pack_waves(ws)
    if N == 96 and S == 6 and gate_mode != 2:
        tbl = _WAVE_TABLE_MXFP8 if rec_is_bf16 else _WAVE_TABLE_MXFP8_FP32
        ws = tbl.get((B, state_mode == _STATE_REPLAY_SSM, is_nz))
        if ws is not None:
            return _pack_waves(ws)
    if state_mode == _STATE_REPLAY_SSM and 2 <= S <= 8 and 4 <= B <= 24 and 32 <= N <= 96 and (N % 2 == 0):
        return _pack_waves((N // 2, N - N // 2))
    return _choose_waves_mxfp8_analytical(N, B, S, is_nz, state_mode, rec_is_bf16, gate_mode)


def _is_fractal_nz(tensor: Optional[torch.Tensor]) -> bool:
    if tensor is None:
        return False
    return int(torch_npu.get_npu_format(tensor)) == ACL_FORMAT_FRACTAL_NZ


def _pack_waves(waves: Tuple[int, ...]) -> Tuple[int, int]:
    spec = 0
    max_nw = 0
    for idx, w in enumerate(waves):
        spec |= (w & 0xFF) << (idx * 8)
        if w > max_nw:
            max_nw = w
    return spec, max_nw


@lru_cache(maxsize=4096)
def _choose_waves_analytical(
    N: int,
    B: int,
    S: int,
    is_nz: bool,
    state_mode: int,
    rec_is_bf16: bool,
    compute_gate: bool,
) -> Tuple[int, int]:
    """Smooth analytical 3-stage (AIC S1 -> AIV S2 -> AIC S3) pipeline makespan optimizer.

    Generalizes across arbitrary (N, B, S, is_nz, state_mode, rec_is_bf16) without brittle
    shape lookup walls, while matching the empirically optimal regimes on N=96 S=6.
    """
    if N <= 12:
        return _pack_waves((N,))

    M = B * S
    # Effective Stage 1 / Stage 2 / Stage 3 cost model calibrated to Ascend 950DT PMU
    m_scale_s1 = (1.0 + 0.0018 * max(0, M - 48)) * (1.35 if M > 128 else 1.0)
    c_s1_per_proj = (1.43 / 3.0 if is_nz else 1.69 / 3.0) * m_scale_s1
    proj_mult = 4.0 if compute_gate else 3.0
    c_s1 = proj_mult * c_s1_per_proj
    c_p0 = (3.8 if is_nz else 4.6) * (1.5 if M > 128 else 1.0)
    c_s3 = (0.48 if is_nz else 0.58) * (1.25 if M > 128 else 1.0)
    t_sync = 2.4 if is_nz else 2.2
    # Extra-wave hidden re-read penalty (larger on NZ where ACT_NZ=0; amortized on ND with ws_hidden_nz)
    t_wave_ovh = (2.8 + 0.045 * M) if is_nz else (1.8 + 0.015 * M)

    is_snap = (state_mode == _STATE_LEGACY_SNAP)
    dt_mult = 1.0 if rec_is_bf16 else 2.0
    t_hbm_task = dt_mult * ((0.55 * (S + 1)) if is_snap else (0.70 + 0.03 * S))
    t_per_task = 0.85 + 0.83 * S + (0.08 * S if S > 8 else 0.0) + t_hbm_task

    # Build smooth even-prefix candidate schedules for arbitrary N in [13, 96]
    cands = []
    if N == 96:
        cands = [
            (32, 64), (48, 48), (64, 32),
            (32, 32, 32), (48, 32, 16), (48, 40, 8), (32, 48, 16), (24, 48, 24), (24, 40, 32),
        ]
        if M > 128:
            cands.extend([(16, 32, 32, 16), (16, 24, 40, 16)])
    else:
        # Smooth proportional 2-wave and 3-wave even-prefix splits for arbitrary N!
        for r0 in (0.33, 0.50, 0.67):
            w0 = max(2, min(N - 2, int(round(N * r0 / 2.0)) * 2))
            if 0 < w0 < N:
                cands.append((w0, N - w0))
        if N >= 24:
            for r0, r1 in ((0.33, 0.33), (0.50, 0.33), (0.33, 0.50), (0.25, 0.50)):
                w0 = max(2, int(round(N * r0 / 2.0)) * 2)
                w1 = max(2, int(round(N * r1 / 2.0)) * 2)
                w2 = N - w0 - w1
                if w2 > 0:
                    cands.append((w0, w1, w2))

    # Deduplicate preserving order
    seen = set()
    uniq_cands = []
    for ws in cands:
        if ws not in seen:
            seen.add(ws)
            uniq_cands.append(ws)

    def _sim(ws: Tuple[int, ...]) -> float:
        W = len(ws)
        s1_end = [0.0] * W
        s2_end = [0.0] * W
        prev_s1 = 0.0
        prev_s2 = 0.0
        for i, wi in enumerate(ws):
            # Straggler penalty when wave units don't divide 32 AICs cleanly
            u_tot = int(proj_mult) * wi * 8 + (8 + N // 16 if (i == 0 and M <= 128) else 0)
            rem32 = u_tot % 32
            strag = (0.0 if rem32 == 0 else (32 - rem32) / 32.0) * (0.38 if is_nz else 0.45)
            t1 = wi * c_s1 + (c_p0 if i == 0 else 0.0) + strag + (t_wave_ovh if i > 0 else 0.0)
            prev_s1 = prev_s1 + t1 + (t_sync if i > 0 else 0.0)
            s1_end[i] = prev_s1
            tasks_i = math.ceil(B * wi / 64.0)
            t2 = 1.8 + tasks_i * t_per_task
            prev_s2 = max(prev_s1, prev_s2) + t2
            s2_end[i] = prev_s2
        # Stage 3 incremental L0C overlap (when M <= 256 & all prefix waves even)
        can_overlap_s3 = (W > 1 and M <= 256 and all((w & 1) == 0 for w in ws[:-1]))
        if not can_overlap_s3:
            return max(s1_end[-1], s2_end[-1]) + N * c_s3 + t_sync
        prev_s3 = s1_end[-1]
        for i, wi in enumerate(ws):
            prev_s3 = max(prev_s3, s2_end[i]) + wi * c_s3 + (0.6 if i > 0 else 0.0)
        return prev_s3

    best_ws = min(uniq_cands, key=_sim)
    # Fine calibration on N=96, M<=128 empirical sweet spots (16-head alignment + HBM burst / AIV overlap):
    if N == 96 and M <= 128 and not compute_gate:
        if is_nz:
            if M <= 18:
                best_ws = (32, 64)
            elif M <= 32:
                best_ws = (32, 64) if is_snap else (64, 32)
            elif M <= 64:
                best_ws = (48, 48) if is_snap else (64, 32)
            elif is_snap:
                best_ws = (48, 48)
            else:
                best_ws = (48, 32, 16)
        else:
            if M <= 18:
                best_ws = (32, 64)
            elif M <= 64 or is_snap:
                best_ws = (48, 48)
            else:
                best_ws = (48, 40, 8)
    return _pack_waves(best_ws)


def _choose_waves(
    N: int,
    B: int,
    S: int,
    is_nz: bool = True,
    state_mode: int = 2,
    rec_is_bf16: bool = True,
    compute_gate: bool = False,
) -> Tuple[int, int]:
    env_spec = os.environ.get("MEGAKDA_WAVES", "") or os.environ.get("MEGAKDA_V5_WAVES", "")
    if env_spec:
        ws = tuple(int(x) for x in env_spec.split(",") if x.strip())
        if sum(ws) == N and 1 <= len(ws) <= 6:
            return _pack_waves(ws)
    return _choose_waves_analytical(N, B, S, is_nz, state_mode, rec_is_bf16, compute_gate)


def _infer_conv_layout(conv1d_weight: torch.Tensor, N: int) -> int:
    P = N * HEAD_DIM
    shape = tuple(conv1d_weight.shape)
    if shape == (3, N, 4, HEAD_DIM):
        return 0
    if shape == (4, 3 * P):
        return 1
    if shape == (3, 4, HEAD_DIM):
        return 2
    if shape == (3 * P, 4):
        return 3
    raise ValueError(
        f"Unsupported conv1d_weight shape {shape}; expected (3,{N},4,128), (4,{3*P}), (3,4,128), or ({3*P},4)"
    )


def _normalize_output_gate(
    output_gate: Optional[torch.Tensor], B: int, S: int, N: int
) -> Optional[torch.Tensor]:
    if output_gate is None:
        return None
    P = N * HEAD_DIM
    shape = tuple(output_gate.shape)
    if shape not in ((B, S, P), (B * S, P), (B, S, N, HEAD_DIM)):
        raise ValueError(f"Unsupported output_gate shape {shape} for B={B}, S={S}, N={N}")
    if output_gate.dtype != torch.bfloat16:
        raise ValueError(f"output_gate must be bfloat16, got {output_gate.dtype}")
    return output_gate.contiguous().view(B * S, P)


def _normalize_1d_or_nd_fp32(t: torch.Tensor, expected_numel: int, name: str) -> torch.Tensor:
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {t.dtype}")
    if t.numel() != expected_numel:
        raise ValueError(f"{name} numel mismatch: got {t.numel()}, expected {expected_numel}")
    return t.contiguous()


def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: Optional[torch.Tensor],
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: Optional[torch.Tensor],
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    replayssm_ring_indices: Optional[torch.Tensor] = None,
    replayssm_track_indices: Optional[torch.Tensor] = None,
    replayssm_steps_to_track: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    *,
    replay_ssm: bool = True,
    obj_path: Optional[str] = None,
    _poison_workspace: bool = False,
    # Primary MXFP8 W8A8 optional keyword-only weights & UE8M0 scales:
    qkv_projection_scale: Optional[torch.Tensor] = None,
    q_proj_weight: Optional[torch.Tensor] = None,
    q_proj_scale: Optional[torch.Tensor] = None,
    k_proj_weight: Optional[torch.Tensor] = None,
    k_proj_scale: Optional[torch.Tensor] = None,
    v_proj_weight: Optional[torch.Tensor] = None,
    v_proj_scale: Optional[torch.Tensor] = None,
    decay_projection_a_scale: Optional[torch.Tensor] = None,
    beta_projection_scale: Optional[torch.Tensor] = None,
    output_gate_a_weight: Optional[torch.Tensor] = None,
    output_gate_a_scale: Optional[torch.Tensor] = None,
    output_gate_b_weight: Optional[torch.Tensor] = None,
    output_gate_projection_scale: Optional[torch.Tensor] = None,
    output_projection_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-launch Ascend 950DT MegaKDA v5 operator (complete v5.7 superset + v3 compat)."""
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be [B,S,7168], got {tuple(hidden_states.shape)}")
    B, S, H = map(int, hidden_states.shape)
    if H != HIDDEN_SIZE:
        raise ValueError(f"hidden_size must be {HIDDEN_SIZE}, got {H}")
    if S < 1:
        raise ValueError(f"S must be >= 1, got {S}")

    # Infer N from recurrent_state (4D [R,N,128,128] or 5D [R,L,N,128,128])
    rec_is_5d = (recurrent_state.ndim == 5)
    if recurrent_state.ndim == 4:
        N = int(recurrent_state.shape[1])
        rec_stride_slot = int(recurrent_state.stride(0))
        rec_stride_t = 0
        rec_stride_n = int(recurrent_state.stride(1))
    elif recurrent_state.ndim == 5:
        N = int(recurrent_state.shape[2])
        rec_stride_slot = int(recurrent_state.stride(0))
        rec_stride_t = int(recurrent_state.stride(1))
        rec_stride_n = int(recurrent_state.stride(2))
    else:
        raise ValueError(f"recurrent_state must be 4D or 5D, got {tuple(recurrent_state.shape)}")
    if N < 1 or N > 96:
        raise ValueError(f"N must be in [1, 96], got {N}")
    if int(recurrent_state.stride(-1)) != 1 or int(recurrent_state.stride(-2)) != HEAD_DIM:
        raise ValueError("recurrent_state last two dims [128, 128] must be contiguous")

    P = N * HEAD_DIM
    M = B * S
    L_conv = int(conv_state.shape[1])
    if conv_state.ndim != 3 or int(conv_state.shape[2]) != 3 * P or int(conv_state.stride(2)) != 1:
        raise ValueError(f"conv_state must be [C,L_conv,{3*P}] with contiguous last dim, got {tuple(conv_state.shape)}")
    if L_conv < S + 2:
        raise ValueError(f"conv_state L_conv={L_conv} must be >= S+2={S+2}")

    # Determine state mode (ReplaySSM takes precedence when 4 ring tensors are given!)
    ring_present = (
        replayssm_rawv is not None,
        replayssm_rawk is not None,
        replayssm_g is not None,
        replayssm_beta is not None,
    )
    if any(ring_present) and not all(ring_present):
        raise ValueError("All 4 replayssm_{rawv,rawk,g,beta} tensors must be provided together")
    is_replayssm = all(ring_present)

    has_init_src = (initial_state_source is not None)
    if has_init_src and initial_state_indices is None:
        raise ValueError("initial_state_indices must be provided when initial_state_source is set")

    if is_replayssm:
        state_mode = _STATE_REPLAY_SSM
    elif replay_ssm or rec_is_5d or has_init_src:
        state_mode = _STATE_LEGACY_SNAP
    else:
        state_mode = _STATE_LEGACY_FINAL

    # Auto pad_slot_id rule (Section 3.2 & 3.3): -1 for new modes, 0 for Legacy 4D single-pool!
    if pad_slot_id is None:
        eff_pad_slot = -1 if (is_replayssm or rec_is_5d or has_init_src) else 0
    else:
        eff_pad_slot = int(pad_slot_id)

    # Validate output_gate / W_gate (detect MXFP8 W8A8 primary mode vs BF16 baseline!)
    is_mxfp8 = (
        (q_proj_weight is not None)
        or (qkv_projection_scale is not None)
        or (output_projection_scale is not None)
        or _is_fp8_tensor(output_projection_weight)
    )
    ext_gate_2d = _normalize_output_gate(output_gate, B, S, N)
    if is_mxfp8:
        if ext_gate_2d is not None:
            mx_gate_mode = 0
            compute_gate = False
        elif output_gate_a_weight is not None:
            if output_gate_b_weight is None:
                raise ValueError("output_gate_b_weight is required when output_gate_a_weight is provided")
            mx_gate_mode = 1
            compute_gate = True
        elif output_gate_projection_weight is not None:
            mx_gate_mode = 2
            compute_gate = True
        else:
            raise ValueError(
                "MXFP8 mode requires output_gate, (output_gate_a_weight + output_gate_b_weight), or output_gate_projection_weight"
            )
    else:
        mx_gate_mode = 0
        compute_gate = (ext_gate_2d is None)
        if qkv_projection_weight is None:
            raise ValueError("qkv_projection_weight cannot be None in BF16 mode")
        if compute_gate and output_gate_projection_weight is None:
            raise ValueError("output_gate_projection_weight cannot be None when output_gate is None")

    # Validate dtypes
    if conv_state.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"conv_state dtype must be bf16 or fp32, got {conv_state.dtype}")
    if recurrent_state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"recurrent_state dtype must be fp32 or bf16, got {recurrent_state.dtype}")
    conv_is_fp32 = (conv_state.dtype == torch.float32)
    rec_is_bf16 = (recurrent_state.dtype == torch.bfloat16)

    if has_init_src:
        assert initial_state_source is not None and initial_state_indices is not None
        if initial_state_source.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"initial_state_source dtype must be fp32 or bf16, got {initial_state_source.dtype}")
        if int(initial_state_source.stride(-1)) != 1 or int(initial_state_source.stride(-2)) != HEAD_DIM:
            raise ValueError("initial_state_source last two dims [128, 128] must be contiguous")
        init_is_bf16 = (initial_state_source.dtype == torch.bfloat16)
        init_stride_slot = int(initial_state_source.stride(0))
        init_stride_n = int(initial_state_source.stride(1))
        init_idx_t = initial_state_indices.contiguous()
        init_idx_i64 = (init_idx_t.dtype == torch.int64)
        init_src_ptr = initial_state_source
    else:
        init_is_bf16 = rec_is_bf16
        init_stride_slot = rec_stride_slot
        init_stride_n = rec_stride_n
        init_idx_t = conv_state_indices
        init_idx_i64 = False
        init_src_ptr = recurrent_state

    # Validate ring tensors & track tensors for ReplaySSM
    if is_replayssm:
        assert (
            replayssm_rawv is not None
            and replayssm_rawk is not None
            and replayssm_g is not None
            and replayssm_beta is not None
        )
        L_ring = int(replayssm_rawv.shape[2])
        if L_ring < S or (L_ring % 8) != 0:
            raise ValueError(f"ReplaySSM L_ring={L_ring} must satisfy L_ring>=S and L_ring%8==0")
        ring_v_stride_slot = int(replayssm_rawv.stride(0))
        ring_v_stride_n = int(replayssm_rawv.stride(1))
        ring_b_stride_slot = int(replayssm_beta.stride(0))
        ring_b_stride_n = int(replayssm_beta.stride(1))
        if (
            int(replayssm_rawk.stride(0)) != ring_v_stride_slot
            or int(replayssm_rawk.stride(1)) != ring_v_stride_n
            or int(replayssm_g.stride(0)) != ring_v_stride_slot
            or int(replayssm_g.stride(1)) != ring_v_stride_n
        ):
            raise ValueError("replayssm_{rawv,rawk,g} must share identical outer strides")
        r_idx_t = (
            replayssm_ring_indices.contiguous()
            if replayssm_ring_indices is not None
            else ssm_state_indices.contiguous()
        )
        has_track = (replayssm_track_indices is not None and replayssm_steps_to_track is not None)
        t_idx_t = replayssm_track_indices.contiguous() if has_track else r_idx_t
        t_step_t = replayssm_steps_to_track.contiguous() if has_track else num_accepted_tokens
        rv_ptr, rk_ptr, rg_ptr, rb_ptr = replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta
    else:
        L_ring = 0
        ring_v_stride_slot = 0
        ring_v_stride_n = 0
        ring_b_stride_slot = 0
        ring_b_stride_n = 0
        has_track = False
        r_idx_t = ssm_state_indices
        t_idx_t = ssm_state_indices
        t_step_t = num_accepted_tokens
        rv_ptr = hidden_states
        rk_ptr = hidden_states
        rg_ptr = None
        rb_ptr = None

    # Validate indices
    conv_idx_t = conv_state_indices.contiguous()
    conv_idx_i64 = (conv_idx_t.dtype == torch.int64)
    ssm_idx_t = ssm_state_indices.contiguous()
    if ssm_idx_t.numel() == B * S and not is_replayssm and not rec_is_5d:
        ssm_idx_2d = True
    elif ssm_idx_t.numel() == B:
        ssm_idx_2d = False
    elif ssm_idx_t.numel() == B * S and S == 1:
        ssm_idx_2d = False
    else:
        raise ValueError(
            f"ssm_state_indices numel={ssm_idx_t.numel()} incompatible with B={B}, S={S}, mode={state_mode}"
        )

    conv_acc_t = conv_num_accepted_tokens.contiguous()
    acc_t = num_accepted_tokens.contiguous()
    a_log_t = _normalize_1d_or_nd_fp32(A_log, N, "A_log")
    dt_bias_t = _normalize_1d_or_nd_fp32(dt_bias, P, "dt_bias")
    if output_norm_weight.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"output_norm_weight must be float32 or bfloat16, got {output_norm_weight.dtype}")
    if output_norm_weight.numel() != HEAD_DIM:
        raise ValueError(f"output_norm_weight numel mismatch: got {output_norm_weight.numel()}, expected {HEAD_DIM}")
    norm_w_t = output_norm_weight.contiguous()
    onorm_is_bf16 = (norm_w_t.dtype == torch.bfloat16)
    if rg_ptr is None:
        rg_ptr = a_log_t
        rb_ptr = a_log_t
    hidden_c = hidden_states.contiguous()
    conv_w_c = conv1d_weight.contiguous()
    conv_w_layout = _infer_conv_layout(conv_w_c, N)

    # =========================================================================
    # Primary Mode Dispatch: Native MXFP8 W8A8 (`mega_kda_fused_mxfp8`)
    # =========================================================================
    if is_mxfp8:
        # Resolve separate (q, k, v) vs concatenated qkv (100% ZERO-COPY for both ND & NZ!)
        if q_proj_weight is not None:
            if k_proj_weight is None or v_proj_weight is None:
                raise ValueError("q_proj_weight, k_proj_weight, v_proj_weight must all be provided together")
            w_q_t, w_k_t, w_v_t = q_proj_weight, k_proj_weight, v_proj_weight
            s_q_t, sq_nz = _normalize_mxfp8_scale(q_proj_scale, P, HIDDEN_SIZE, "q_proj_scale")
            s_k_t, sk_nz = _normalize_mxfp8_scale(k_proj_scale, P, HIDDEN_SIZE, "k_proj_scale")
            s_v_t, sv_nz = _normalize_mxfp8_scale(v_proj_scale, P, HIDDEN_SIZE, "v_proj_scale")
            wq_nz = _is_fractal_nz_fp8(w_q_t)
            wk_nz = _is_fractal_nz_fp8(w_k_t)
            wv_nz = _is_fractal_nz_fp8(w_v_t)
            qkv_cat_flag = 0
        else:
            if qkv_projection_weight is None:
                raise ValueError("Either qkv_projection_weight or (q/k/v)_proj_weight must be provided")
            w_q_t = w_k_t = w_v_t = qkv_projection_weight
            s_qkv_t, sqkv_nz = _normalize_mxfp8_scale(qkv_projection_scale, 3 * P, HIDDEN_SIZE, "qkv_projection_scale")
            s_q_t = s_k_t = s_v_t = s_qkv_t
            sq_nz = sk_nz = sv_nz = sqkv_nz
            wq_nz = wk_nz = wv_nz = _is_fractal_nz_fp8(qkv_projection_weight)
            qkv_cat_flag = _MX_QKV_CAT_NZ if wq_nz else _MX_QKV_CAT_ND

        s_da_t, sda_nz = _normalize_mxfp8_scale(decay_projection_a_scale, HEAD_DIM, HIDDEN_SIZE, "decay_projection_a_scale")
        s_beta_t, sbeta_nz = _normalize_mxfp8_scale(beta_projection_scale, N, HIDDEN_SIZE, "beta_projection_scale")
        s_out_t, sout_nz = _normalize_mxfp8_scale(output_projection_scale, HIDDEN_SIZE, P, "output_projection_scale")

        if mx_gate_mode == 1:
            assert output_gate_a_weight is not None and output_gate_b_weight is not None
            w_ga_t = output_gate_a_weight
            s_ga_t, sga_nz = _normalize_mxfp8_scale(output_gate_a_scale, HEAD_DIM, HIDDEN_SIZE, "output_gate_a_scale")
            w_gb_t = output_gate_b_weight
            wga_nz = _is_fractal_nz_fp8(w_ga_t)
            wgb_nz = _is_fractal_nz(w_gb_t)
        elif mx_gate_mode == 2:
            assert output_gate_projection_weight is not None
            w_ga_t = output_gate_projection_weight
            ga_scale_in = output_gate_projection_scale if output_gate_projection_scale is not None else output_gate_a_scale
            s_ga_t, sga_nz = _normalize_mxfp8_scale(ga_scale_in, P, HIDDEN_SIZE, "output_gate_projection_scale")
            w_gb_t = decay_projection_b_weight
            wga_nz = _is_fractal_nz_fp8(w_ga_t)
            wgb_nz = False
        else:
            w_ga_t = w_q_t
            s_ga_t = s_q_t
            w_gb_t = decay_projection_b_weight
            wga_nz = False
            sga_nz = False
            wgb_nz = False

        wda_nz = _is_fractal_nz_fp8(decay_projection_a_weight)
        wdb_nz = _is_fractal_nz(decay_projection_b_weight)
        wbeta_nz = _is_fractal_nz_fp8(beta_projection_weight)
        wout_nz = _is_fractal_nz_fp8(output_projection_weight)

        mx_nz_flags = (
            (_MX_NZ_WQ if wq_nz else 0)
            | (_MX_NZ_WK if wk_nz else 0)
            | (_MX_NZ_WV if wv_nz else 0)
            | (_MX_NZ_DA if wda_nz else 0)
            | (_MX_NZ_DB if wdb_nz else 0)
            | (_MX_NZ_BETA if wbeta_nz else 0)
            | (_MX_NZ_GA if wga_nz else 0)
            | (_MX_NZ_GB if wgb_nz else 0)
            | (_MX_NZ_OUT if wout_nz else 0)
            | (_MX_SNZ_Q if sq_nz else 0)
            | (_MX_SNZ_K if sk_nz else 0)
            | (_MX_SNZ_V if sv_nz else 0)
            | (_MX_SNZ_DA if sda_nz else 0)
            | (_MX_SNZ_BETA if sbeta_nz else 0)
            | (_MX_SNZ_GA if sga_nz else 0)
            | (_MX_SNZ_OUT if sout_nz else 0)
            | ((mx_gate_mode & 3) << _MX_GATE_SHIFT)
            | qkv_cat_flag
        )

        is_all_mx_nz = wq_nz and wk_nz and wv_nz and wout_nz
        s3_preload = (os.environ.get("MEGAKDA_S3_PRELOAD", "1") != "0")
        cache_w_in_l2 = (N <= 12 and M > 128)
        env_l2_hint = os.environ.get("MEGAKDA_L2_HINT", "") or os.environ.get("MEGAKDA_V5_L2_HINT", "")
        if env_l2_hint:
            l2_hint4 = (env_l2_hint == "4")
        else:
            l2_hint4 = True

        mode_flags = (
            (_FLAG_COMPUTE_GATE if compute_gate else 0)
            | ((conv_w_layout & 3) << 1)
            | ((state_mode & 3) << _FLAG_STATE_SHIFT)
            | (_FLAG_CONV_FP32 if conv_is_fp32 else 0)
            | (_FLAG_REC_BF16 if rec_is_bf16 else 0)
            | (_FLAG_INIT_BF16 if init_is_bf16 else 0)
            | (_FLAG_HAS_INIT_SRC if has_init_src else 0)
            | (_FLAG_REC_5D if rec_is_5d else 0)
            | (_FLAG_HAS_TRACK if has_track else 0)
            | (_FLAG_CONV_IDX_I64 if conv_idx_i64 else 0)
            | (_FLAG_INIT_IDX_I64 if init_idx_i64 else 0)
            | (_FLAG_SSM_IDX_2D if ssm_idx_2d else 0)
            | (_FLAG_CACHE_W_L2 if cache_w_in_l2 else 0)
            | (_FLAG_L2_HINT4 if l2_hint4 else 0)
            | ((1 << 24) if s3_preload else 0)
        )

        wave_spec, _ = _choose_waves_mxfp8(N, B, S, is_all_mx_nz, state_mode, rec_is_bf16, mx_gate_mode)
        waves_tup = _unpack_waves(wave_spec)
        cube_mask = _choose_cube_wave_mask(N, B, S, state_mode, rec_is_bf16, init_is_bf16, waves_tup)
        ep_env = os.environ.get("MEGAKDA_EP_MODE", "")
        if ep_env:
            ep_mode = int(ep_env) & 3
            auto_ep = 0
        else:
            ep_mode = 0
            auto_ep = 1
        s3_merge = int(os.environ.get("MEGAKDA_S3_MERGE", "0")) & 1
        wave_spec |= ((cube_mask & 0x3F) << 48) | (ep_mode << 54) | (s3_merge << 56) | (auto_ep << 57)
        cube_h_cap = sum(B * w for wi, w in enumerate(waves_tup) if (cube_mask >> wi) & 1)
        N_pad = ((N + 15) // 16) * 16
        M_pad16 = ((M + 15) // 16) * 16
        dev = hidden_c.device

        # 0.00 MB persistent HBM: transient per-call workspaces via NPUCachingAllocator (NPUGraph-safe!)
        if cube_h_cap > 0:
            ws_cube_bytes = (
                cube_h_cap * ((4096 if rec_is_bf16 else 8192) + 8192 + 7168)
                + ((cube_h_cap * 8 + 255) & ~255)
            )
            ws_cube = torch.empty((ws_cube_bytes,), dtype=torch.uint8, device=dev)
        else:
            ws_cube = None
        ws_raw_qkv_2 = torch.empty((3, N, M, HEAD_DIM), dtype=torch.float32, device=dev)
        ws_raw_gate_2 = (
            torch.empty((N, M, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            if compute_gate
            else torch.empty((1,), dtype=torch.bfloat16, device=dev)
        )
        ws_decay_a = torch.empty((M, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        ws_raw_beta = torch.empty((M, N_pad), dtype=torch.bfloat16, device=dev)
        ws_raw_decay = torch.empty((M, P), dtype=torch.bfloat16, device=dev)
        ws_gate_a = (
            torch.empty((M, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            if mx_gate_mode == 1
            else torch.empty((1,), dtype=torch.bfloat16, device=dev)
        )
        hid_fp8_bytes = (M_pad16 * HIDDEN_SIZE + 255) & ~255
        hid_e8_bytes = M_pad16 * (HIDDEN_SIZE // 32)
        ws_hidden_mxfp8 = torch.empty((hid_fp8_bytes + hid_e8_bytes,), dtype=torch.uint8, device=dev)

        gated_fp8_bytes = N * 4 * M_pad16 * 32
        gated_e8_tmp_off = (gated_fp8_bytes + 255) & ~255
        s_e8_stride = (S * 4 + 31) & ~31
        gated_e8_zz_off = (gated_e8_tmp_off + N * B * s_e8_stride + 255) & ~255
        gated_e8_zz_bytes = (M_pad16 // 16) * N * 64
        ws_gated_mxfp8 = torch.empty((gated_e8_zz_off + gated_e8_zz_bytes,), dtype=torch.uint8, device=dev)

        output = torch.empty((B, S, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)

        if _poison_workspace:
            for t in (ws_raw_qkv_2, ws_raw_gate_2, ws_decay_a, ws_raw_beta, ws_raw_decay, ws_gate_a, output):
                t.fill_(float("nan"))
            ws_hidden_mxfp8.fill_(0x7F)
            ws_gated_mxfp8.fill_(0x7F)
            if ws_cube is not None:
                ws_cube.fill_(0xA5)

        ext_gate_ptr = ext_gate_2d if ext_gate_2d is not None else ws_raw_gate_2
        k_mxfp8 = _get_mxfp8_kernel(obj_path)
        k_mxfp8(
            NUM_BLOCKS,
            hidden_c,
            w_q_t,
            s_q_t,
            w_k_t,
            s_k_t,
            w_v_t,
            s_v_t,
            decay_projection_a_weight,
            s_da_t,
            decay_projection_b_weight,
            beta_projection_weight,
            s_beta_t,
            w_ga_t,
            s_ga_t,
            w_gb_t,
            norm_w_t,
            output_projection_weight,
            s_out_t,
            conv_w_c,
            conv_state,
            recurrent_state,
            init_src_ptr,
            conv_idx_t,
            ssm_idx_t,
            init_idx_t,
            conv_acc_t,
            acc_t,
            a_log_t,
            dt_bias_t,
            ext_gate_ptr,
            rv_ptr,
            rk_ptr,
            rg_ptr,
            rb_ptr,
            r_idx_t,
            t_idx_t,
            t_step_t,
            ws_raw_qkv_2,
            ws_raw_gate_2,
            ws_decay_a,
            ws_raw_beta,
            ws_raw_decay,
            ws_gate_a,
            ws_hidden_mxfp8,
            ws_gated_mxfp8,
            output,
            B,
            S,
            N,
            L_conv,
            L_ring,
            eff_pad_slot,
            mode_flags,
            mx_nz_flags,
            wave_spec,
            int(conv_state.stride(0)),
            int(conv_state.stride(1)),
            rec_stride_slot,
            rec_stride_t,
            rec_stride_n,
            init_stride_slot,
            init_stride_n,
            ring_v_stride_slot,
            ring_v_stride_n,
            ring_b_stride_slot,
            ring_b_stride_n,
            float(scale),
            float(lower_bound),
            float(rms_norm_eps),
            # v6.0 extensions unused on legacy/ReplaySSM path (v4_flags == 0); ws_gated_pair_v4 carries transient ws_cube!
            conv_w_c,
            conv_idx_t,
            recurrent_state,
            ws_cube if ws_cube is not None else ws_raw_gate_2,
            M,
            _V4_ONORM_BF16 if onorm_is_bf16 else 0,
            0,
            0,
            0,
            1.0,
            20.0,
            1e-6,
        )
        return output

    # Detect per-weight FRACTAL_NZ mask (BF16 v5.14 comparison baseline)
    nz_mask = 0
    if _is_fractal_nz(qkv_projection_weight):
        nz_mask |= 1 << 0
    if _is_fractal_nz(decay_projection_a_weight):
        nz_mask |= 1 << 1
    if _is_fractal_nz(decay_projection_b_weight):
        nz_mask |= 1 << 2
    if _is_fractal_nz(beta_projection_weight):
        nz_mask |= 1 << 3
    if compute_gate and _is_fractal_nz(output_gate_projection_weight):
        nz_mask |= 1 << 4
    if _is_fractal_nz(output_projection_weight):
        nz_mask |= 1 << 5

    is_all_nz = (
        ((nz_mask & 0x0F) == 0x0F)
        and ((not compute_gate) or bool(nz_mask & (1 << 4)))
        and bool(nz_mask & (1 << 5))
    )
    env_act_nz = os.environ.get("MEGAKDA_ACT_NZ", "")
    if env_act_nz:
        act_nz_cfg = int(env_act_nz)
    elif not is_all_nz:
        # ND/mixed weights: AIV broadcast activation ND->NZ for both hidden and gated_pair (up to M<=512!)
        act_nz_cfg = 3
    elif (64 < M <= 128) or (40 <= M <= 64 and state_mode == _STATE_LEGACY_SNAP):
        # Pure-NZ (verified #43/#50: -5.00 us on B=16 Y NZ, -5.08 us on B=16 N NZ, -2.02 us on B=8 N NZ!):
        # hoist hidden ND->NZ once on AIV (bit 0) without adding AIV gated_nz barrier (bit 1 = 0).
        act_nz_cfg = 1
    else:
        act_nz_cfg = 0
    act_min_m = int(os.environ.get("MEGAKDA_ACT_MIN_M", "1"))
    s3_preload = (os.environ.get("MEGAKDA_S3_PRELOAD", "1") != "0")
    use_hidden_nz = bool(act_nz_cfg & 1) and (M <= 512) and (M >= act_min_m)
    use_gated_nz  = bool(act_nz_cfg & 2) and (M <= 512) and (M >= act_min_m)
    env_direct_nz = os.environ.get("MEGAKDA_DIRECT_GATED_NZ", "")
    if env_direct_nz:
        use_direct_gated_nz = use_gated_nz and (M <= 128) and (env_direct_nz != "0")
    else:
        # v5.14 #67: Direct-NZ ws_gated_nz inside Gated RMSNorm kills post-wave flag-9 repack on
        # ReplaySSM & LegacyFinal & B<=2 ND (-1.5..-3.6 us!), while keeping B>=4 LegacySnap ND on 256B repack.
        use_direct_gated_nz = use_gated_nz and (M <= 128) and ((state_mode != _STATE_LEGACY_SNAP) or (B <= 2))

    cache_w_in_l2 = (N <= 12 and M > 128)
    env_l2_hint = os.environ.get("MEGAKDA_L2_HINT", "") or os.environ.get("MEGAKDA_V5_L2_HINT", "")
    if env_l2_hint:
        l2_hint4 = (env_l2_hint == "4")
    elif is_all_nz and N >= 48 and M <= 128:
        # Protect hidden in L2 (Hint 4 NotAlloc) when AICs re-read ND hidden (use_hidden_nz=False) at M > 18;
        # when use_hidden_nz=True (B=8 N, B=16 Y/N) or M <= 18, Hint 5 evicts weights fastest!
        l2_hint4 = (not use_hidden_nz) and (M > 18)
    elif (not is_all_nz) and N >= 48 and (32 < M <= 64) and (state_mode != _STATE_LEGACY_SNAP):
        # ND mid-M ReplaySSM (B=8 Y ND): Hint 4 protects hot L2 intermediates (-2.42 us)
        l2_hint4 = True
    else:
        l2_hint4 = False
    mode_flags = (
        (_FLAG_COMPUTE_GATE if compute_gate else 0)
        | ((conv_w_layout & 3) << 1)
        | ((nz_mask & 0x3F) << _FLAG_NZ_SHIFT)
        | ((state_mode & 3) << _FLAG_STATE_SHIFT)
        | (_FLAG_CONV_FP32 if conv_is_fp32 else 0)
        | (_FLAG_REC_BF16 if rec_is_bf16 else 0)
        | (_FLAG_INIT_BF16 if init_is_bf16 else 0)
        | (_FLAG_HAS_INIT_SRC if has_init_src else 0)
        | (_FLAG_REC_5D if rec_is_5d else 0)
        | (_FLAG_HAS_TRACK if has_track else 0)
        | (_FLAG_CONV_IDX_I64 if conv_idx_i64 else 0)
        | (_FLAG_INIT_IDX_I64 if init_idx_i64 else 0)
        | (_FLAG_SSM_IDX_2D if ssm_idx_2d else 0)
        | (_FLAG_CACHE_W_L2 if cache_w_in_l2 else 0)
        | (_FLAG_L2_HINT4 if l2_hint4 else 0)
        | ((1 << 22) if use_hidden_nz else 0)
        | ((1 << 23) if use_gated_nz else 0)
        | ((1 << 24) if s3_preload else 0)
        | (_FLAG_DIRECT_GATED_NZ if use_direct_gated_nz else 0)
    )

    wave_spec, _ = _choose_waves(N, B, S, bool(nz_mask & 1), state_mode, rec_is_bf16, compute_gate)
    N_pad = ((N + 15) // 16) * 16
    N_pair = (N + 1) // 2
    dev = hidden_c.device

    # 0.00 MB persistent HBM: transient per-call workspaces via NPUCachingAllocator (NPUGraph-safe!)
    # Full-N head-contiguous ws_raw_qkv [3, N, M, 128] FP32 (1.77-14.16 MB at B=2..16 -> 10x inside 144MB L2!)
    ws_raw_qkv_2 = torch.empty((3, N, M, HEAD_DIM), dtype=torch.float32, device=dev)
    ws_raw_gate_2 = (
        torch.empty((N, M, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        if compute_gate
        else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    )
    ws_decay_a = torch.empty((M, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    ws_raw_beta = torch.empty((M, N_pad), dtype=torch.bfloat16, device=dev)
    ws_raw_decay = torch.empty((M, P), dtype=torch.bfloat16, device=dev)
    ws_gated_pair = (
        torch.empty((1,), dtype=torch.bfloat16, device=dev)
        if use_direct_gated_nz
        else torch.empty((N_pair, M, 256), dtype=torch.bfloat16, device=dev)
    )
    M_pad16 = ((M + 15) // 16) * 16
    ws_act_nz = (
        torch.empty((M_pad16 * (HIDDEN_SIZE + N_pair * 256),), dtype=torch.bfloat16, device=dev)
        if (use_hidden_nz or use_gated_nz)
        else torch.empty((1,), dtype=torch.bfloat16, device=dev)
    )
    output = torch.empty((B, S, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)

    if _poison_workspace:
        for t in (ws_raw_qkv_2, ws_raw_gate_2, ws_decay_a, ws_raw_beta, ws_raw_decay, ws_gated_pair, ws_act_nz, output):
            t.fill_(float("nan"))

    w_gate_ptr = output_gate_projection_weight if compute_gate else hidden_c
    ext_gate_ptr = ext_gate_2d if ext_gate_2d is not None else ws_raw_gate_2

    k_main, _ = _get_kernels(obj_path)
    k_main(
        NUM_BLOCKS,
        hidden_c,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        w_gate_ptr,
        norm_w_t.float().contiguous() if onorm_is_bf16 else norm_w_t,
        output_projection_weight,
        conv_w_c,
        conv_state,
        recurrent_state,
        init_src_ptr,
        conv_idx_t,
        ssm_idx_t,
        init_idx_t,
        conv_acc_t,
        acc_t,
        a_log_t,
        dt_bias_t,
        ext_gate_ptr,
        rv_ptr,
        rk_ptr,
        rg_ptr,
        rb_ptr,
        r_idx_t,
        t_idx_t,
        t_step_t,
        ws_raw_qkv_2,
        ws_raw_gate_2,
        ws_decay_a,
        ws_raw_beta,
        ws_raw_decay,
        ws_gated_pair,
        ws_act_nz,
        output,
        B,
        S,
        N,
        L_conv,
        L_ring,
        eff_pad_slot,
        mode_flags,
        wave_spec,
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        rec_stride_slot,
        rec_stride_t,
        rec_stride_n,
        init_stride_slot,
        init_stride_n,
        ring_v_stride_slot,
        ring_v_stride_n,
        ring_b_stride_slot,
        ring_b_stride_n,
        float(scale),
        float(lower_bound),
        float(rms_norm_eps),
    )
    return output


def commit_kda_replayssm(
    checkpoint_state: torch.Tensor,
    replayssm_rawv: torch.Tensor,
    replayssm_rawk: torch.Tensor,
    replayssm_g: torch.Tensor,
    replayssm_beta: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    ring_indices: Optional[torch.Tensor] = None,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
    *,
    obj_path: Optional[str] = None,
) -> None:
    """Single-launch multi-layer (or single-layer) ReplaySSM commit across 64 AIVs.

    Bit-exact (`0.00e+00`) with in-kernel Phase R in `mega_recurrent_kda`.
    """
    if checkpoint_state.ndim == 5:
        num_layers = int(checkpoint_state.shape[0])
        N = int(checkpoint_state.shape[2])
        ckpt_s_layer = int(checkpoint_state.stride(0))
        ckpt_s_slot = int(checkpoint_state.stride(1))
        ckpt_s_n = int(checkpoint_state.stride(2))
        if replayssm_rawv.ndim != 5 or replayssm_beta.ndim != 4:
            raise ValueError("5D checkpoint_state requires 5D rawv/rawk/g and 4D beta")
        L_ring = int(replayssm_rawv.shape[3])
        rv_s_layer = int(replayssm_rawv.stride(0))
        rv_s_slot = int(replayssm_rawv.stride(1))
        rv_s_n = int(replayssm_rawv.stride(2))
        rb_s_layer = int(replayssm_beta.stride(0))
        rb_s_slot = int(replayssm_beta.stride(1))
        rb_s_n = int(replayssm_beta.stride(2))
    elif checkpoint_state.ndim == 4:
        num_layers = 1
        N = int(checkpoint_state.shape[1])
        ckpt_s_layer = 0
        ckpt_s_slot = int(checkpoint_state.stride(0))
        ckpt_s_n = int(checkpoint_state.stride(1))
        if replayssm_rawv.ndim != 4 or replayssm_beta.ndim != 3:
            raise ValueError("4D checkpoint_state requires 4D rawv/rawk/g and 3D beta")
        L_ring = int(replayssm_rawv.shape[2])
        rv_s_layer = 0
        rv_s_slot = int(replayssm_rawv.stride(0))
        rv_s_n = int(replayssm_rawv.stride(1))
        rb_s_layer = 0
        rb_s_slot = int(replayssm_beta.stride(0))
        rb_s_n = int(replayssm_beta.stride(1))
    else:
        raise ValueError(f"checkpoint_state must be 4D or 5D, got {tuple(checkpoint_state.shape)}")

    if int(checkpoint_state.stride(-1)) != 1 or int(checkpoint_state.stride(-2)) != HEAD_DIM:
        raise ValueError("checkpoint_state last two dims [128, 128] must be contiguous")
    if checkpoint_state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"checkpoint_state dtype must be fp32 or bf16, got {checkpoint_state.dtype}")

    ssm_idx_t = ssm_state_indices.contiguous()
    acc_t = accept_lens.contiguous()
    B_flush = int(ssm_idx_t.numel())
    if B_flush == 0:
        return
    r_idx_t = ring_indices.contiguous() if ring_indices is not None else ssm_idx_t
    has_track = (mamba_track_indices is not None and mamba_steps_to_track is not None)
    t_idx_t = mamba_track_indices.contiguous() if has_track else r_idx_t
    t_step_t = mamba_steps_to_track.contiguous() if has_track else acc_t
    rec_is_bf16 = 1 if checkpoint_state.dtype == torch.bfloat16 else 0

    _, k_commit = _get_kernels(obj_path)
    k_commit(
        NUM_BLOCKS,
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ssm_idx_t,
        acc_t,
        r_idx_t,
        t_idx_t,
        t_step_t,
        num_layers,
        B_flush,
        N,
        L_ring,
        int(null_block_id),
        rec_is_bf16,
        1 if has_track else 0,
        ckpt_s_layer,
        ckpt_s_slot,
        ckpt_s_n,
        rv_s_layer,
        rv_s_slot,
        rv_s_n,
        rb_s_layer,
        rb_s_slot,
        rb_s_n,
    )
