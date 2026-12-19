#!/usr/bin/env python3
"""Standalone Ascend 950 (28-AIC / 32-AIC) Benchmark for MegaKDA v6.0 DP96 Matrix (MXFP8 W8A8 & BF16 | NZ vs ND).

Default matrix matches the KDA linear-attention decode/MTP-verify configuration:
  - linear_num_value_heads       = 96
  - linear_num_key_heads         = 96
  - linear_head_dim              = 128
  - linear_conv_kernel_dim       = 4
  - linear_allow_neg_eigval      = false  (beta = sigmoid(b_raw) in (0, 1))
  - linear_safe_gate             = true
  - linear_safe_gate_lower_bound = -5.0
  - hidden_size                  = 7168   (override via --hidden-size)
  - batch_size (b)               in {2, 4, 8, 16}
  - draft_tokens / verify len    = 6      (B*S = 12, 24, 48, 96 tokens)
  - replaySSM                    in {N (Scheme B Zero-Copy Dual-Pool 5D Legacy),
                                     Y (Fused Lazy ReplaySSM, acc in {0, 3, 6})}
  - weight_dtypes                in {mxfp8 (Layer-0 W8A8: FP8 E4M3+E8M0 qkv/o/f_a/g_a/b + BF16 f_b/g_b),
                                     bf16  (W16A16)}
  - gate_mode                    in {fused_lr (default, v6.0+ in-kernel 2-stage low-rank gate),
                                     ext_lr   (external output_gate + optional --with-e2e),
                                     internal (BF16 full W_z)}
  - weight_formats               in {nz (FRACTAL_NZ High-Perf), nd (Full-ND Low-Mem)}
                                 paired back-to-back on identical inputs for drift-free NZ vs ND A/B!

Zero external repo dependency — copy this single file to any 32-AIC / 28-AIC Ascend 950 host
with MegaKDA v6.0 (either installed in sgl_kernel_npu or pointing --so to libmega_kda_cce.so).

Examples:
  # 1) Production Layer-0 MXFP8 W8A8 (fused low-rank gate, NZ vs ND, B=2,4,8,16):
  python3 bench_mega_kda_dp96_matrix.py \\
      --so ./sgl-kernel-npu-mega-kda-v6.0-ascend950/cann9.3.0/libmega_kda_cce.so \\
      --weight-dtypes mxfp8 --weight-formats nz,nd --ssm-dtypes bf16,fp32 \\
      --out-json megakda_32aic_dp96_mxfp8.json \\
      --out-csv  megakda_32aic_dp96_mxfp8.csv

  # 2) Side-by-side BF16 vs MXFP8 comparison (both NZ & ND):
  python3 bench_mega_kda_dp96_matrix.py \\
      --so ./sgl-kernel-npu-mega-kda-v6.0-ascend950/cann9.3.0/libmega_kda_cce.so \\
      --weight-dtypes bf16,mxfp8 --weight-formats nz,nd --ssm-dtypes bf16 \\
      --out-json megakda_32aic_dp96_bf16_vs_mxfp8.json \\
      --out-csv  megakda_32aic_dp96_bf16_vs_mxfp8.csv

  # 3) MXFP8 with pre-quantized FP8 hidden_states input:
  python3 bench_mega_kda_dp96_matrix.py \\
      --so ./cann9.3.0/libmega_kda_cce.so --weight-dtypes mxfp8 --prequant-input

  # 4) msprof profiling mode (single shape, clean kernel window):
  msprof --application="python3 bench_mega_kda_dp96_matrix.py \\
      --so ./cann9.3.0/libmega_kda_cce.so --weight-dtypes mxfp8 --batches 16 \\
      --weight-formats nz,nd --ssm-dtypes bf16 --replay-accs 0 --mode msprof --warmup 3 --iters 10"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None  # Checked at runtime so --help works without NPU


HEAD_DIM = 128
CONV_KERNEL_DIM = 4


# ---------------------------------------------------------------------------
# Operator loading (works with --so, env SGL_MEGA_KDA_CCE_SO, sgl_kernel_npu,
# or local MegaKDA repo checkout)
# ---------------------------------------------------------------------------
def load_mega_kda_ops(so_path: Optional[str]) -> tuple[Callable, Optional[Callable], str]:
    """Return (mega_recurrent_kda_fn, commit_kda_replayssm_fn, source_desc)."""
    candidates: list[Path] = []
    if so_path:
        p = Path(so_path).expanduser().resolve()
        if p.is_dir():
            p = p / "libmega_kda_cce.so"
        if not p.is_file():
            raise FileNotFoundError(f"--so path not found: {p}")
        candidates.append(p)
    else:
        env_so = os.environ.get("SGL_MEGA_KDA_CCE_SO", "").strip()
        if env_so:
            candidates.append(Path(env_so).expanduser().resolve())

        # Check already-installed sgl_kernel_npu first when --so is not forced
        try:
            from sgl_kernel_npu.operators.attention.kda.mega_recurrent_kda import (
                commit_kda_replayssm,
                get_workspace_bytes,
                mega_recurrent_kda,
            )

            # Explicitly trigger lazy libmega_kda_cce.so loading & verify ABI
            _ = get_workspace_bytes(2, 6, 96, True)
            return mega_recurrent_kda, commit_kda_replayssm, "sgl_kernel_npu (installed)"
        except Exception:
            pass

        here = Path(__file__).resolve().parent
        for rel in (
            here / "libmega_kda_cce.so",
            Path.cwd() / "libmega_kda_cce.so",
            Path.cwd() / "cann9.3.0" / "libmega_kda_cce.so",
            Path.cwd() / "cann9.2.0" / "libmega_kda_cce.so",
            here.parent / "sgl_kernel_npu" / "lib" / "libmega_kda_cce.so",
        ):
            if rel.is_file():
                candidates.append(rel.resolve())

    for cand in candidates:
        if cand.is_file():
            torch.ops.load_library(str(cand))
            if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
                commit_fn = getattr(torch.ops.cce, "commit_kda_replayssm", None)
                return torch.ops.cce.mega_recurrent_kda, commit_fn, f"torch.ops.cce ({cand})"

    # Fallback: local MegaKDA repo checkout (python/mega_kda_cce)
    repo_py = Path(__file__).resolve().parent.parent / "python"
    if repo_py.is_dir():
        sys.path.insert(0, str(repo_py))
        import mega_kda_cce  # type: ignore

        return mega_kda_cce.mega_recurrent_kda, getattr(mega_kda_cce, "commit_kda_replayssm", None), (
            f"mega_kda_cce ({repo_py})"
        )

    raise RuntimeError(
        "Could not locate libmega_kda_cce.so or installed sgl_kernel_npu.\n"
        "Pass --so /path/to/libmega_kda_cce.so (e.g. from sgl-kernel-npu-mega-kda-v6.3-RC-ascend950/cann9.2+-torch2.13/)."
    )


# ---------------------------------------------------------------------------
# Device & Hardware Info
# ---------------------------------------------------------------------------
def query_device_info(dev_id: int) -> dict[str, object]:
    info: dict[str, object] = {
        "device_id": dev_id,
        "device_name": torch.npu.get_device_name(dev_id),
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "ascend_home": os.environ.get("ASCEND_HOME_PATH", "unset"),
        "env_megakda_num_ai_cores": os.environ.get("MEGAKDA_NUM_AI_CORES", "auto"),
    }
    try:
        props = torch.npu.get_device_properties(dev_id)
        for attr in ("cube_core_num", "vector_core_num", "ai_core_num", "multi_processor_count", "total_memory"):
            if hasattr(props, attr):
                info[attr] = getattr(props, attr)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "common", "-i", str(dev_id)],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        for ln in out.splitlines():
            if "Aicore Count" in ln or "AI Core" in ln or "Chip Name" in ln:
                k, _, v = ln.partition(":")
                info[k.strip()] = v.strip()
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Format / Timing Helpers
# ---------------------------------------------------------------------------
def to_weight_fmt(t: torch.Tensor, fmt: str) -> torch.Tensor:
    t = t.to("npu").contiguous()
    if fmt == "nz":
        fmt_nz = getattr(getattr(torch_npu, "Format", None), "FRACTAL_NZ", 29)
        return torch_npu.npu_format_cast(t, fmt_nz)
    return t


def quantize_mxfp8_weight(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [Out, In] BF16 weight to OCP MXFP8 (float8_e4m3fn + uint8 E8M0 [Out, In//32])."""
    w_npu = w_bf16.to("npu").contiguous()
    out_c, in_c = w_npu.shape
    wf, ws = torch_npu.npu_dynamic_mx_quant(w_npu, axis=-1, round_mode="rint", dst_type=24)
    ws = ws.reshape(out_c, in_c // 32).contiguous()
    return wf.contiguous(), ws


def quantize_mxfp8_activation(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [B, S, H] BF16 hidden_states to OCP MXFP8 (float8_e4m3fn + uint8 E8M0 [B, S, H//32])."""
    B, S, H = x_bf16.shape
    xf, xs = torch_npu.npu_dynamic_mx_quant(x_bf16.contiguous(), axis=-1, round_mode="rint", dst_type=24)
    xs = xs.reshape(B, S, H // 32).contiguous()
    return xf.contiguous(), xs


def parse_dtype(name: str) -> torch.dtype:
    m = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp32": torch.float32, "float32": torch.float32}
    k = name.strip().lower()
    if k not in m:
        raise ValueError(f"Unsupported dtype '{name}', choose from bf16, fp32")
    return m[k]


def bench_single_round(
    fn: Callable[[], torch.Tensor],
    mode: str,
    warmup: int,
    iters: int,
    check_finite: bool = True,
) -> float:
    """Measure steady-state per-call latency in microseconds."""
    if mode == "graph":
        stream = torch.npu.Stream()
        with torch.npu.stream(stream), torch.no_grad():
            for _ in range(3):
                out = fn()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                out = fn()
            torch.npu.synchronize()
            for _ in range(warmup):
                g.replay()
            torch.npu.synchronize()
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record(stream)
            for _ in range(iters):
                g.replay()
            ev1.record(stream)
            torch.npu.synchronize()
            us = (ev0.elapsed_time(ev1) * 1000.0) / iters
            if check_finite and not bool(torch.isfinite(out).all().item()):
                raise RuntimeError("Non-finite output (NaN/Inf) detected after NPUGraph replay!")
            del g, out
            return us

    # eager / msprof: run on current stream for clean profiler traces
    stream = torch.npu.current_stream()
    with torch.no_grad():
        for _ in range(warmup):
            out = fn()
        torch.npu.synchronize()
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record(stream)
        for _ in range(iters):
            out = fn()
        ev1.record(stream)
        torch.npu.synchronize()
        us = (ev0.elapsed_time(ev1) * 1000.0) / iters
        if check_finite and not bool(torch.isfinite(out).all().item()):
            raise RuntimeError("Non-finite output (NaN/Inf) detected in eager run!")
        del out
        return us


def bench_cooled(
    fn: Callable[[], torch.Tensor],
    mode: str,
    warmup: int,
    iters: int,
    repeats: int,
    cooldown_s: float,
    check_finite: bool = True,
) -> tuple[float, float, list[float]]:
    samples: list[float] = []
    for r in range(repeats):
        if r > 0 and cooldown_s > 0:
            time.sleep(cooldown_s)
        samples.append(bench_single_round(fn, mode=mode, warmup=warmup, iters=iters, check_finite=check_finite))
    return float(statistics.median(samples)), float(min(samples)), samples


def bench_paired_formats(
    fn_by_fmt: dict[str, Callable[[], torch.Tensor]],
    weight_formats: list[str],
    mode: str,
    warmup: int,
    iters: int,
    repeats: int,
    cooldown_s: float,
    check_finite: bool = True,
) -> dict[str, tuple[float, float, list[float]]]:
    """Interleave formats (e.g. NZ then ND, alternating order per round) to eliminate thermal drift."""
    samples_by_fmt: dict[str, list[float]] = {wf: [] for wf in weight_formats}
    for r in range(repeats):
        order = weight_formats if (r % 2 == 0) else list(reversed(weight_formats))
        for idx, wf in enumerate(order):
            if (r > 0 or idx > 0) and cooldown_s > 0:
                time.sleep(cooldown_s)
            us = bench_single_round(fn_by_fmt[wf], mode=mode, warmup=warmup, iters=iters, check_finite=check_finite)
            samples_by_fmt[wf].append(us)
    return {
        wf: (float(statistics.median(xs)), float(min(xs)), xs)
        for wf, xs in samples_by_fmt.items()
    }


def estimate_hbm_bytes(
    B: int,
    S: int,
    N: int,
    H: int,
    ssm_dtype: torch.dtype,
    conv_dtype: torch.dtype,
    weight_dtype: str,
    gate_mode: str,
    replay_ssm: bool,
    replay_acc: int,
    prequant_input: bool = False,
    include_e2e_gate: bool = False,
    gate_rank: int = 128,
) -> int:
    """Analytical minimum HBM bytes moved by one layer call (for effective TB/s reporting)."""
    P = N * HEAD_DIM
    ssm_elem = 2 if ssm_dtype == torch.bfloat16 else 4
    conv_elem = 2 if conv_dtype == torch.bfloat16 else 4

    if weight_dtype == "mxfp8":
        # Production Layer-0 MXFP8 W8A8: qkv/o/f_a/b/g_a in FP8 (1 B) + E8M0 scale (1/32 B); f_b & g_b in BF16 (2 B)
        mx_bytes = lambda rows, cols: rows * cols + rows * (cols // 32)
        w_qkv = mx_bytes(3 * P, H)
        w_o = mx_bytes(H, P)
        w_aux = mx_bytes(HEAD_DIM, H) + P * HEAD_DIM * 2 + mx_bytes(N, H)
        w_gate = (mx_bytes(gate_rank, H) + P * gate_rank * 2) if gate_mode == "fused_lr" else 0
        w_z = 0
    else:
        w_qkv = 3 * P * H * 2
        w_o = H * P * 2
        w_aux = (HEAD_DIM * H + P * HEAD_DIM + N * H) * 2
        w_gate = (gate_rank * H + P * gate_rank) * 2 if gate_mode == "fused_lr" else 0
        w_z = (P * H * 2) if gate_mode == "internal" else 0

    w_conv = CONV_KERNEL_DIM * 3 * P * 2
    w_small = (HEAD_DIM + N + N * HEAD_DIM) * 4
    total = w_qkv + w_o + w_aux + w_gate + w_z + w_conv + w_small

    # Activations: hidden (R) + out (W, always BF16)
    if weight_dtype == "mxfp8" and prequant_input:
        total += B * S * (H + H // 32) + B * S * H * 2
    else:
        total += 2 * B * S * H * 2
    if gate_mode == "ext_lr":
        total += B * S * P * 2  # external output_gate (R)
    if include_e2e_gate and gate_mode == "ext_lr":
        # 2-stage external gate: W_ga + W_gb + hidden(R) + ga(W+R) + gate(W)
        total += (gate_rank * H + P * gate_rank) * 2
        total += B * S * (H + 2 * gate_rank + P) * 2

    # Conv state: read 3 history rows + write (S + 2) rows
    total += B * (3 + S + 2) * (3 * P) * conv_elem

    # Recurrent state / ReplaySSM ring
    one_state = B * N * HEAD_DIM * HEAD_DIM * ssm_elem
    one_ring_step = B * N * (HEAD_DIM * 2 + HEAD_DIM * 2 + HEAD_DIM * 4 + 4)  # rawv+rawk BF16, g+beta FP32
    if not replay_ssm:
        # Scheme B Dual-Pool Legacy: read 1 initial state from temporal + write S snapshots to intermediate_ssm
        total += (1 + S) * one_state
    else:
        # Fused Lazy ReplaySSM: read 1 checkpoint + (if acc>0: read acc ring + write 1 committed) + write S ring
        total += one_state + S * one_ring_step
        if replay_acc > 0:
            total += one_state + replay_acc * one_ring_step
    return total


def build_weight_bundles(
    weight_formats: list[str],
    weight_dtype: str,
    N: int,
    H: int,
    gate_mode: str,
    gate_rank: int,
) -> tuple[dict[str, dict[str, Optional[torch.Tensor]]], dict[str, torch.Tensor]]:
    """Build identical underlying weights for all requested weight formats (NZ & ND)."""
    P = N * HEAD_DIM
    gen_w = torch.Generator().manual_seed(2026)
    rn_w = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen_w) * sc).to(dt)

    base_qkv = rn_w((3 * P, H))
    base_fa = rn_w((HEAD_DIM, H))
    base_fb = rn_w((P, HEAD_DIM))
    base_beta = rn_w((N, H))
    base_z = rn_w((P, H)) if gate_mode == "internal" else None
    base_o = rn_w((H, P))
    base_ga = rn_w((gate_rank, H))
    base_gb = rn_w((P, gate_rank))

    bundles: dict[str, dict[str, Optional[torch.Tensor]]] = {}
    if weight_dtype == "mxfp8":
        qkv_f, qkv_s = quantize_mxfp8_weight(base_qkv)
        fa_f, fa_s = quantize_mxfp8_weight(base_fa)
        beta_f, beta_s = quantize_mxfp8_weight(base_beta)
        o_f, o_s = quantize_mxfp8_weight(base_o)
        ga_f, ga_s = quantize_mxfp8_weight(base_ga) if gate_mode == "fused_lr" else (None, None)
        for wf in weight_formats:
            bundles[wf] = {
                "w_qkv": to_weight_fmt(qkv_f, wf),
                "s_qkv": qkv_s,
                "w_fa": to_weight_fmt(fa_f, wf),
                "s_fa": fa_s,
                "w_fb": to_weight_fmt(base_fb, wf),  # BF16 (ND or FRACTAL_NZ)
                "w_beta": to_weight_fmt(beta_f, wf),
                "s_beta": beta_s,
                "w_z": None,
                "w_o": to_weight_fmt(o_f, wf),
                "s_o": o_s,
                "w_ga": None if ga_f is None else to_weight_fmt(ga_f, wf),
                "s_ga": ga_s,
                "w_gb": to_weight_fmt(base_gb, wf) if gate_mode == "fused_lr" else None,  # BF16
            }
        del qkv_f, fa_f, beta_f, o_f, ga_f
    else:
        for wf in weight_formats:
            bundles[wf] = {
                "w_qkv": to_weight_fmt(base_qkv, wf),
                "s_qkv": None,
                "w_fa": to_weight_fmt(base_fa, wf),
                "s_fa": None,
                "w_fb": to_weight_fmt(base_fb, wf),
                "w_beta": to_weight_fmt(base_beta, wf),
                "s_beta": None,
                "w_z": None if base_z is None else to_weight_fmt(base_z, wf),
                "w_o": to_weight_fmt(base_o, wf),
                "s_o": None,
                "w_ga": to_weight_fmt(base_ga, wf) if gate_mode == "fused_lr" else None,
                "s_ga": None,
                "w_gb": to_weight_fmt(base_gb, wf) if gate_mode == "fused_lr" else None,
            }

    shared = {
        "w_norm": (rn_w((HEAD_DIM,), torch.float32, 0.1) + 1.0).to("npu").contiguous(),
        "conv_w": rn_w((CONV_KERNEL_DIM, 3 * P), torch.bfloat16, 0.05).to("npu").contiguous(),
        "a_log": (rn_w((N,), torch.float32, 0.1) - 1.0).to("npu").contiguous(),
        "dt_bias": rn_w((N, HEAD_DIM), torch.float32, 0.1).to("npu").contiguous(),
        "gate_a": base_ga.to("npu").contiguous(),
        "gate_b": base_gb.to("npu").contiguous(),
    }
    return bundles, shared


def _proj_weight_mib(N: int, H: int, weight_dtype: str, gate_mode: str, gate_rank: int) -> tuple[float, float]:
    """Return (mxfp8_or_bf16_proj_MiB, total_proj_MiB_including_bf16_fb_gb)."""
    P = N * HEAD_DIM
    if weight_dtype == "mxfp8":
        mx = lambda r, c: r * c + r * (c // 32)
        mx_b = mx(3 * P, H) + mx(H, P) + mx(HEAD_DIM, H) + mx(N, H) + (mx(gate_rank, H) if gate_mode == "fused_lr" else 0)
        bf_b = P * HEAD_DIM * 2 + (P * gate_rank * 2 if gate_mode == "fused_lr" else 0)
        return mx_b / 1048576.0, (mx_b + bf_b) / 1048576.0
    tot = (
        3 * P * H + H * P + HEAD_DIM * H + P * HEAD_DIM + N * H
        + (gate_rank * H + P * gate_rank if gate_mode == "fused_lr" else 0)
        + (P * H if gate_mode == "internal" else 0)
    ) * 2
    return tot / 1048576.0, tot / 1048576.0


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_matrix(args: argparse.Namespace) -> None:
    if torch is None or torch_npu is None:
        raise RuntimeError("torch and torch_npu are required to run this Ascend 950 benchmark.")
    if args.head_dim != 128:
        raise ValueError(f"MegaKDA CCE requires linear_head_dim=128, got {args.head_dim}")
    if args.conv_kernel != 4:
        raise ValueError(f"MegaKDA CCE requires linear_conv_kernel_dim=4, got {args.conv_kernel}")
    if args.hidden_size % 128 != 0:
        raise ValueError(f"hidden_size must be a multiple of 128, got {args.hidden_size}")
    if args.mode == "msprof" and args.repeats == 3:
        args.repeats = 1

    torch.npu.set_device(args.device)
    mega_fn, commit_fn, op_source = load_mega_kda_ops(args.so)
    dev_info = query_device_info(args.device)

    N = args.num_heads
    H = args.hidden_size
    S = args.draft_tokens
    P = N * HEAD_DIM
    scale = float(HEAD_DIM) ** -0.5
    lower_bound = float(args.lower_bound)
    rms_norm_eps = float(args.rms_norm_eps)
    conv_dtype = parse_dtype(args.conv_dtype)
    gate_mode = "internal" if args.no_ext_gate else args.gate_mode
    use_ext_gate = (gate_mode == "ext_lr")
    use_fused_lr = (gate_mode == "fused_lr")

    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    weight_formats = [x.strip().lower() for x in args.weight_formats.split(",") if x.strip()]
    for wf in weight_formats:
        if wf not in ("nz", "nd"):
            raise ValueError(f"Unsupported weight format '{wf}', choose from nz, nd")
    has_ab = ("nz" in weight_formats) and ("nd" in weight_formats)

    weight_dtypes = [x.strip().lower() for x in args.weight_dtypes.split(",") if x.strip()]
    for wd in weight_dtypes:
        if wd not in ("mxfp8", "bf16"):
            raise ValueError(f"Unsupported weight dtype '{wd}', choose from mxfp8, bf16")
    if "mxfp8" in weight_dtypes and gate_mode == "internal":
        raise ValueError("MXFP8 does not support --gate-mode internal (--no-ext-gate); use fused_lr or ext_lr.")

    ssm_dtypes = [x.strip().lower() for x in args.ssm_dtypes.split(",") if x.strip()]
    replay_accs = [int(x.strip()) for x in args.replay_accs.split(",") if x.strip()]
    L_ring = max(8, S, max(replay_accs) if replay_accs else 0)
    run_e2e_ext = bool(args.with_e2e and use_ext_gate)

    print("=" * 124)
    print("MegaKDA v6.0 Ascend 950 Operator Benchmark (DP96 Verify Matrix | MXFP8 W8A8 & BF16 | Paired NZ vs ND)")
    print("=" * 124)
    print(f"  Op Source       : {op_source}")
    print(f"  Device          : npu:{args.device} ({dev_info['device_name']})")
    for k in ("cube_core_num", "vector_core_num", "ai_core_num", "Aicore Count", "Chip Name", "env_megakda_num_ai_cores"):
        if k in dev_info:
            print(f"  {k:<16s}: {dev_info[k]}")
    print(f"  PyTorch / NPU   : {dev_info['torch_version']} / {dev_info['torch_npu_version']}")
    print(f"  ASCEND_HOME     : {dev_info['ascend_home']}")
    print(
        f"  Model Config    : N_qkv={N}, D={HEAD_DIM}, H={H}, conv_k={CONV_KERNEL_DIM}, "
        f"allow_neg_eigval=False, safe_gate=True (lower_bound={lower_bound})"
    )
    for wd in weight_dtypes:
        p_mib, tot_mib = _proj_weight_mib(N, H, wd, gate_mode, args.gate_rank)
        if wd == "mxfp8":
            print(
                f"  Weights [MXFP8] : {p_mib:.2f} MiB MXFP8 (qkv/o/f_a/g_a/b + E8M0) + "
                f"{tot_mib - p_mib:.2f} MiB BF16 (f_b/g_b) = {tot_mib:.2f} MiB/layer "
                f"({p_mib * args.num_layers / 1024:.2f} GiB MXFP8 / {args.num_layers}L)"
            )
        else:
            print(
                f"  Weights [BF16]  : {tot_mib:.2f} MiB/layer "
                f"({tot_mib * args.num_layers / 1024:.2f} GiB / {args.num_layers}L)"
            )
    print(
        f"  Sweep           : batches={batches}, draft_tokens(S)={S}, weight_dtypes={weight_dtypes}, "
        f"weight_formats={weight_formats}, ssm_dtypes={ssm_dtypes}, conv_dtype={args.conv_dtype}"
    )
    print(
        f"  Gate & Quant    : gate_mode={gate_mode} (rank={args.gate_rank}), "
        f"prequant_input={args.prequant_input}, mx_scale_alg={args.mx_scale_alg}"
    )
    print(
        f"  Timing          : mode={args.mode}, warmup={args.warmup}, iters={args.iters}, "
        f"repeats={args.repeats} ({'alternating NZ<->ND cooled A/B' if has_ab else 'single-format'}), "
        f"replay_accs={replay_accs}, with_e2e_ext={run_e2e_ext}, layers={args.num_layers}"
    )
    print("=" * 124)

    # One-time NPU runtime warmup (eliminates cold first-kernel bias)
    with torch.no_grad():
        _w = torch.randn((16, 128), dtype=torch.bfloat16, device="npu")
        _ = torch.matmul(_w, _w.t())
        torch.npu.synchronize()
        del _w

    all_rows: list[dict[str, object]] = []

    for wd in weight_dtypes:
        w_bundles, shared = build_weight_bundles(weight_formats, wd, N, H, gate_mode, args.gate_rank)
        w_norm = shared["w_norm"]
        conv_w = shared["conv_w"]
        a_log = shared["a_log"]
        dt_bias = shared["dt_bias"]
        gate_a_bf = shared["gate_a"]
        gate_b_bf = shared["gate_b"]
        is_mx = (wd == "mxfp8")
        pq = bool(is_mx and args.prequant_input)

        def _extra_kwargs(wb: dict[str, Optional[torch.Tensor]], x_sc: Optional[torch.Tensor]) -> dict[str, object]:
            kw: dict[str, object] = {}
            if use_fused_lr:
                kw["output_gate_a_weight"] = wb["w_ga"]
                kw["output_gate_b_weight"] = wb["w_gb"]
            if is_mx:
                kw["qkv_projection_weight_scale"] = wb["s_qkv"]
                kw["decay_projection_a_weight_scale"] = wb["s_fa"]
                kw["beta_projection_weight_scale"] = wb["s_beta"]
                kw["output_projection_weight_scale"] = wb["s_o"]
                if use_fused_lr:
                    kw["output_gate_a_weight_scale"] = wb["s_ga"]
                if x_sc is not None:
                    kw["hidden_states_scale"] = x_sc
                kw["mx_quant_scale_alg"] = int(args.mx_scale_alg)
            return kw

        for ssm_dt_name in ssm_dtypes:
            ssm_dt = parse_dtype(ssm_dt_name)
            in_tag = "FP8-PreQuant" if pq else ("BF16->AIV-DynQuant" if is_mx else "BF16")
            print()
            print(
                f"=== [Weight={wd.upper()} ({in_tag}) | Gate={gate_mode} | SSM={ssm_dt_name.upper()} | "
                f"Conv={args.conv_dtype.upper()} | N={N}, D={HEAD_DIM}, H={H}, S={S}] ==="
            )
            if has_ab:
                e2e_hdr = " | E2E_NZ | E2E_ND" if run_e2e_ext else ""
                hdr = (
                    f"{'B':>3s} | {'S':>2s} | {'Tok':>4s} | {'ReplaySSM':<14s} | "
                    f"{'NZ(us)':>8s} | {'ND(us)':>8s} | {'NZ-ND':>8s} | {'NZ Gain':>8s} | "
                    f"{'HBM(MB)':>7s} | {'NZ TB/s':>7s} | {'ND TB/s':>7s} | {'NZ==ND':>8s}{e2e_hdr}"
                )
            else:
                wf0 = weight_formats[0].upper()
                e2e_hdr = f" | E2E_{wf0}" if run_e2e_ext else ""
                hdr = (
                    f"{'B':>3s} | {'S':>2s} | {'Tok':>4s} | {'ReplaySSM':<14s} | "
                    f"{wf0 + '(us)':>8s} | {'Min(us)':>8s} | {'HBM(MB)':>7s} | {'EffTB/s':>7s}{e2e_hdr}"
                )
            print(hdr)
            print("-" * len(hdr))

            for B in batches:
                gen = torch.Generator().manual_seed(10000 + B)
                rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt)

                hidden_bf = rn((B, S, H)).to("npu").contiguous()
                if pq:
                    hidden_in, hidden_sc = quantize_mxfp8_activation(hidden_bf)
                else:
                    hidden_in, hidden_sc = hidden_bf, None
                ext_gate = rn((B, S, P)).to("npu").contiguous() if use_ext_gate else None

                # Mirror SGLang MambaPool slot layout:
                #   - conv_state & temporal reserve slot 0 as dummy -> active requests use [1..B]
                #   - intermediate_ssm uses [0..B-1]
                R_pool = B + 4
                R_int = B + 2
                conv_base = rn((R_pool, S + 2, 3 * P), conv_dtype, 0.05).to("npu").contiguous()
                temporal_base = rn((R_pool, N, HEAD_DIM, HEAD_DIM), ssm_dt, 0.002).to("npu").contiguous()

                mamba_idx = torch.arange(1, B + 1, dtype=torch.int32, device="npu")
                interm_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
                conv_acc_full = torch.full((B,), S, dtype=torch.int32, device="npu")
                ssm_acc_zero = torch.zeros((B,), dtype=torch.int32, device="npu")

                # --------------------------------------------------------------
                # 1) replaySSM = N: Scheme B Zero-Copy Dual-Pool Legacy
                # --------------------------------------------------------------
                conv_st_map = {wf: conv_base.clone() for wf in weight_formats}
                interm_map = {
                    wf: torch.zeros((R_int, S, N, HEAD_DIM, HEAD_DIM), dtype=ssm_dt, device="npu").contiguous()
                    for wf in weight_formats
                }

                # Same-input NZ vs ND numerical parity check before in-place graph loop
                ab_diff: Optional[float] = None
                if has_ab and not args.no_check_parity:
                    with torch.no_grad():
                        c_nz, i_nz = conv_base.clone(), torch.zeros_like(interm_map["nz"])
                        c_nd, i_nd = conv_base.clone(), torch.zeros_like(interm_map["nd"])
                        o_nz = mega_fn(
                            hidden_in, w_bundles["nz"]["w_qkv"], w_bundles["nz"]["w_fa"], w_bundles["nz"]["w_fb"],
                            w_bundles["nz"]["w_beta"], w_bundles["nz"]["w_z"], w_norm, w_bundles["nz"]["w_o"],
                            conv_w, c_nz, i_nz, mamba_idx, interm_idx, conv_acc_full, ssm_acc_zero,
                            a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                            output_gate=ext_gate, pad_slot_id=-1,
                            initial_state_source=temporal_base, initial_state_indices=mamba_idx,
                            **_extra_kwargs(w_bundles["nz"], hidden_sc),
                        )
                        o_nd = mega_fn(
                            hidden_in, w_bundles["nd"]["w_qkv"], w_bundles["nd"]["w_fa"], w_bundles["nd"]["w_fb"],
                            w_bundles["nd"]["w_beta"], w_bundles["nd"]["w_z"], w_norm, w_bundles["nd"]["w_o"],
                            conv_w, c_nd, i_nd, mamba_idx, interm_idx, conv_acc_full, ssm_acc_zero,
                            a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                            output_gate=ext_gate, pad_slot_id=-1,
                            initial_state_source=temporal_base, initial_state_indices=mamba_idx,
                            **_extra_kwargs(w_bundles["nd"], hidden_sc),
                        )
                        torch.npu.synchronize()
                        ab_diff = float((o_nz.float() - o_nd.float()).abs().max().item())
                        del c_nz, i_nz, c_nd, i_nd, o_nz, o_nd

                fn_leg_kern = {
                    wf: (
                        lambda wb=w_bundles[wf], cs=conv_st_map[wf], im=interm_map[wf],
                        ek=_extra_kwargs(w_bundles[wf], hidden_sc): mega_fn(
                            hidden_in, wb["w_qkv"], wb["w_fa"], wb["w_fb"], wb["w_beta"], wb["w_z"],
                            w_norm, wb["w_o"], conv_w,
                            cs, im, mamba_idx, interm_idx, conv_acc_full, ssm_acc_zero,
                            a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                            output_gate=ext_gate, pad_slot_id=-1,
                            initial_state_source=temporal_base, initial_state_indices=mamba_idx,
                            **ek,
                        )
                    )
                    for wf in weight_formats
                }
                res_kern = bench_paired_formats(
                    fn_leg_kern, weight_formats, args.mode, args.warmup, args.iters, args.repeats, args.cooldown,
                    check_finite=not args.no_check_finite,
                )

                res_e2e: dict[str, tuple[float, float, list[float]]] = {}
                if run_e2e_ext:
                    fn_leg_e2e = {
                        wf: (
                            lambda wb=w_bundles[wf], cs=conv_st_map[wf], im=interm_map[wf],
                            ek=_extra_kwargs(w_bundles[wf], hidden_sc): mega_fn(
                                hidden_in, wb["w_qkv"], wb["w_fa"], wb["w_fb"], wb["w_beta"], None,
                                w_norm, wb["w_o"], conv_w,
                                cs, im, mamba_idx, interm_idx, conv_acc_full, ssm_acc_zero,
                                a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                                output_gate=F.linear(F.linear(hidden_bf, gate_a_bf), gate_b_bf).contiguous(),
                                pad_slot_id=-1,
                                initial_state_source=temporal_base, initial_state_indices=mamba_idx,
                                **ek,
                            )
                        )
                        for wf in weight_formats
                    }
                    res_e2e = bench_paired_formats(
                        fn_leg_e2e, weight_formats, args.mode, args.warmup, args.iters, args.repeats, args.cooldown,
                        check_finite=not args.no_check_finite,
                    )

                hbm_b = estimate_hbm_bytes(
                    B, S, N, H, ssm_dt, conv_dtype, wd, gate_mode, False, 0,
                    prequant_input=pq, gate_rank=args.gate_rank,
                )
                _print_and_record_row(
                    all_rows, weight_formats, has_ab, wd, gate_mode, pq,
                    ssm_dt_name, args.conv_dtype, N, H, B, S,
                    False, None, "N (SchB 0-cpy)", res_kern, res_e2e, hbm_b, ab_diff,
                )

                del conv_st_map, interm_map
                torch.npu.empty_cache()

                # --------------------------------------------------------------
                # 2) replaySSM = Y: Fused Lazy ReplaySSM (acc in replay_accs)
                # --------------------------------------------------------------
                rawv_base = rn((R_pool, N, L_ring, HEAD_DIM), torch.bfloat16, 0.02).to("npu").contiguous()
                rawk_base = F.normalize(rn((R_pool, N, L_ring, HEAD_DIM), torch.float32, 1.0), dim=-1).to(
                    torch.bfloat16
                ).to("npu").contiguous()
                gk_base = (-torch.rand((R_pool, N, L_ring, HEAD_DIM), generator=gen) * 2.0).to("npu").contiguous()
                beta_base = (torch.rand((R_pool, N, L_ring), generator=gen) * 0.5 + 0.1).to("npu").contiguous()

                for acc in replay_accs:
                    acc_t = torch.full((B,), acc, dtype=torch.int32, device="npu")
                    conv_acc_t = torch.full((B,), max(acc, 1), dtype=torch.int32, device="npu")

                    rep_state = {
                        wf: (
                            conv_base.clone(),
                            temporal_base.clone(),
                            rawv_base.clone(),
                            rawk_base.clone(),
                            gk_base.clone(),
                            beta_base.clone(),
                        )
                        for wf in weight_formats
                    }

                    ab_diff = None
                    if has_ab and not args.no_check_parity:
                        with torch.no_grad():
                            outs_ab = {}
                            for wf in ("nz", "nd"):
                                cs, rc, rv, rk, g0, b0 = (
                                    conv_base.clone(), temporal_base.clone(),
                                    rawv_base.clone(), rawk_base.clone(), gk_base.clone(), beta_base.clone(),
                                )
                                wb = w_bundles[wf]
                                outs_ab[wf] = mega_fn(
                                    hidden_in, wb["w_qkv"], wb["w_fa"], wb["w_fb"], wb["w_beta"], wb["w_z"],
                                    w_norm, wb["w_o"], conv_w,
                                    cs, rc, mamba_idx, mamba_idx, conv_acc_t, acc_t,
                                    a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                                    output_gate=ext_gate,
                                    replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=g0, replayssm_beta=b0,
                                    pad_slot_id=-1,
                                    **_extra_kwargs(wb, hidden_sc),
                                )
                                del cs, rc, rv, rk, g0, b0
                            torch.npu.synchronize()
                            ab_diff = float((outs_ab["nz"].float() - outs_ab["nd"].float()).abs().max().item())
                            del outs_ab

                    fn_rep_kern = {
                        wf: (
                            lambda wb=w_bundles[wf], st=rep_state[wf],
                            ek=_extra_kwargs(w_bundles[wf], hidden_sc): mega_fn(
                                hidden_in, wb["w_qkv"], wb["w_fa"], wb["w_fb"], wb["w_beta"], wb["w_z"],
                                w_norm, wb["w_o"], conv_w,
                                st[0], st[1], mamba_idx, mamba_idx, conv_acc_t, acc_t,
                                a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                                output_gate=ext_gate,
                                replayssm_rawv=st[2], replayssm_rawk=st[3],
                                replayssm_g=st[4], replayssm_beta=st[5],
                                pad_slot_id=-1,
                                **ek,
                            )
                        )
                        for wf in weight_formats
                    }
                    res_kern = bench_paired_formats(
                        fn_rep_kern, weight_formats, args.mode, args.warmup, args.iters, args.repeats, args.cooldown,
                        check_finite=not args.no_check_finite,
                    )

                    res_e2e = {}
                    if run_e2e_ext:
                        fn_rep_e2e = {
                            wf: (
                                lambda wb=w_bundles[wf], st=rep_state[wf],
                                ek=_extra_kwargs(w_bundles[wf], hidden_sc): mega_fn(
                                    hidden_in, wb["w_qkv"], wb["w_fa"], wb["w_fb"], wb["w_beta"], None,
                                    w_norm, wb["w_o"], conv_w,
                                    st[0], st[1], mamba_idx, mamba_idx, conv_acc_t, acc_t,
                                    a_log, dt_bias, scale, lower_bound, rms_norm_eps,
                                    output_gate=F.linear(F.linear(hidden_bf, gate_a_bf), gate_b_bf).contiguous(),
                                    replayssm_rawv=st[2], replayssm_rawk=st[3],
                                    replayssm_g=st[4], replayssm_beta=st[5],
                                    pad_slot_id=-1,
                                    **ek,
                                )
                            )
                            for wf in weight_formats
                        }
                        res_e2e = bench_paired_formats(
                            fn_rep_e2e, weight_formats, args.mode, args.warmup, args.iters, args.repeats, args.cooldown,
                            check_finite=not args.no_check_finite,
                        )

                    hbm_b = estimate_hbm_bytes(
                        B, S, N, H, ssm_dt, conv_dtype, wd, gate_mode, True, acc,
                        prequant_input=pq, gate_rank=args.gate_rank,
                    )
                    _print_and_record_row(
                        all_rows, weight_formats, has_ab, wd, gate_mode, pq,
                        ssm_dt_name, args.conv_dtype, N, H, B, S,
                        True, acc, f"Y (acc={acc})", res_kern, res_e2e, hbm_b, ab_diff,
                    )
                    del rep_state

                # Optional standalone commit_kda_replayssm timing (1-layer flush, once per B/ssm_dt)
                if args.bench_commit and commit_fn is not None and wd == weight_dtypes[0]:
                    acc_mid = torch.full((B,), min(3, S), dtype=torch.int32, device="npu")
                    rec_cmt = temporal_base.clone()

                    def run_cmt():
                        commit_fn(rec_cmt, rawv_base, rawk_base, gk_base, beta_base, mamba_idx, acc_mid, null_block_id=-1)
                        return rec_cmt

                    cmt_med, cmt_min, _ = bench_cooled(
                        run_cmt, args.mode, args.warmup, args.iters, args.repeats, args.cooldown,
                        check_finite=False,
                    )
                    print(
                        f"    -> standalone commit_kda_replayssm (1L, acc={min(3, S)}): "
                        f"med={cmt_med:.1f} us (min={cmt_min:.1f} us)"
                    )
                    del rec_cmt

                del hidden_bf, hidden_in, hidden_sc, ext_gate, conv_base, temporal_base, rawv_base, rawk_base, gk_base, beta_base
                torch.npu.empty_cache()

        del w_bundles, shared
        torch.npu.empty_cache()

    _print_markdown_summaries(
        all_rows, batches, S, replay_accs, weight_dtypes, weight_formats, ssm_dtypes, has_ab,
        N, H, gate_mode, run_e2e_ext, args.num_layers,
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": dev_info,
            "op_source": op_source,
            "config": vars(args),
            "results": all_rows,
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\nSaved JSON: {out_p}")

    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "weight_dtype", "gate_mode", "prequant_input", "weight_format",
            "ssm_dtype", "conv_dtype", "N", "D", "H", "B", "S", "tokens",
            "replay_ssm", "replay_acc", "mode_label", "kernel_median_us", "kernel_min_us",
            "hbm_mb", "eff_bw_tbs", "e2e_with_2stage_gate_us", "nz_vs_nd_max_diff",
        ]
        with out_p.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_rows:
                writer.writerow({k: row.get(k) for k in fieldnames})
        print(f"Saved CSV : {out_p}")


def _print_and_record_row(
    all_rows: list[dict[str, object]],
    weight_formats: list[str],
    has_ab: bool,
    weight_dtype: str,
    gate_mode: str,
    prequant_input: bool,
    ssm_dt_name: str,
    conv_dt_name: str,
    N: int,
    H: int,
    B: int,
    S: int,
    replay_ssm: bool,
    replay_acc: Optional[int],
    mode_label: str,
    res_kern: dict[str, tuple[float, float, list[float]]],
    res_e2e: dict[str, tuple[float, float, list[float]]],
    hbm_b: int,
    ab_diff: Optional[float],
) -> None:
    if has_ab:
        nz_med, nz_min, _ = res_kern["nz"]
        nd_med, nd_min, _ = res_kern["nd"]
        delta = nz_med - nd_med
        gain_pct = (nd_med / nz_med - 1.0) * 100.0
        nz_bw = (hbm_b / (nz_med * 1e-6)) / 1e12
        nd_bw = (hbm_b / (nd_med * 1e-6)) / 1e12
        diff_s = f"{ab_diff:8.2e}" if ab_diff is not None else "    skip"
        e2e_s = ""
        if "nz" in res_e2e and "nd" in res_e2e:
            e2e_s = f" | {res_e2e['nz'][0]:6.1f} | {res_e2e['nd'][0]:6.1f}"
        print(
            f"{B:3d} | {S:2d} | {B * S:4d} | {mode_label:<14s} | "
            f"{nz_med:8.1f} | {nd_med:8.1f} | {delta:+8.1f} | {gain_pct:+7.1f}% | "
            f"{hbm_b / 1e6:7.1f} | {nz_bw:7.2f} | {nd_bw:7.2f} | {diff_s}{e2e_s}"
        )
    else:
        wf = weight_formats[0]
        med_us, min_us, _ = res_kern[wf]
        bw = (hbm_b / (med_us * 1e-6)) / 1e12
        e2e_s = f" | {res_e2e[wf][0]:6.1f}" if wf in res_e2e else ""
        print(
            f"{B:3d} | {S:2d} | {B * S:4d} | {mode_label:<14s} | "
            f"{med_us:8.1f} | {min_us:8.1f} | {hbm_b / 1e6:7.1f} | {bw:7.2f}{e2e_s}"
        )

    for wf in weight_formats:
        med_us, min_us, samples = res_kern[wf]
        bw_tbs = (hbm_b / (med_us * 1e-6)) / 1e12
        e2e_med = res_e2e[wf][0] if wf in res_e2e else None
        all_rows.append({
            "weight_dtype": weight_dtype,
            "gate_mode": gate_mode,
            "prequant_input": prequant_input,
            "weight_format": wf,
            "ssm_dtype": ssm_dt_name,
            "conv_dtype": conv_dt_name,
            "N": N,
            "D": HEAD_DIM,
            "H": H,
            "B": B,
            "S": S,
            "tokens": B * S,
            "replay_ssm": replay_ssm,
            "replay_acc": replay_acc,
            "mode_label": mode_label,
            "kernel_median_us": round(med_us, 3),
            "kernel_min_us": round(min_us, 3),
            "kernel_samples_us": [round(x, 3) for x in samples],
            "hbm_mb": round(hbm_b / 1e6, 2),
            "eff_bw_tbs": round(bw_tbs, 3),
            "e2e_with_2stage_gate_us": round(e2e_med, 3) if e2e_med is not None else None,
            "nz_vs_nd_max_diff": ab_diff,
        })


def _print_markdown_summaries(
    all_rows: list[dict[str, object]],
    batches: list[int],
    S: int,
    replay_accs: list[int],
    weight_dtypes: list[str],
    weight_formats: list[str],
    ssm_dtypes: list[str],
    has_ab: bool,
    N: int,
    H: int,
    gate_mode: str,
    has_e2e: bool,
    num_layers: int,
) -> None:
    def _build_lookup(metric: str) -> dict[tuple[str, str, str, int, bool, Optional[int]], float]:
        mp: dict[tuple[str, str, str, int, bool, Optional[int]], float] = {}
        for row in all_rows:
            val = row.get(metric)
            if val is None:
                continue
            key = (
                str(row["weight_dtype"]),
                str(row["weight_format"]),
                str(row["ssm_dtype"]),
                int(row["B"]),
                bool(row["replay_ssm"]),
                None if row["replay_acc"] is None else int(row["replay_acc"]),
            )
            mp[key] = float(val)
        return mp

    rows_spec: list[tuple[int, bool, Optional[int], str]] = [
        (B, False, None, "N (Scheme B 0-copy)") for B in batches
    ] + [
        (B, True, acc, f"Y (acc={acc})") for B in batches for acc in replay_accs
    ]

    def _print_one(title: str, metric: str) -> None:
        lookup = _build_lookup(metric)
        print("\n" + "=" * 124)
        print(title)
        print("=" * 124)
        for wd in weight_dtypes:
            if has_ab:
                for dt in ssm_dtypes:
                    print(
                        f"\n#### Weight = {wd.upper()} | SSM = {dt.upper()} | NZ (FRACTAL_NZ) vs ND (Full-ND) "
                        f"(N={N}, D={HEAD_DIM}, H={H}, S={S}, gate={gate_mode})"
                    )
                    print(
                        f"| B | S | Tokens | ReplaySSM | NZ (us) | ND (us) | NZ - ND (us) | NZ 提速 | "
                        f"{num_layers}层 NZ 省 (ms) |"
                    )
                    print("|---:|---:|---:|:---|---:|---:|---:|---:|---:|")
                    for B, rep, acc, lbl in rows_spec:
                        nz_v = lookup.get((wd, "nz", dt, B, rep, acc))
                        nd_v = lookup.get((wd, "nd", dt, B, rep, acc))
                        if nz_v is None or nd_v is None:
                            continue
                        diff = nz_v - nd_v
                        gain = (nd_v / nz_v - 1.0) * 100.0
                        save_ms = (nd_v - nz_v) * num_layers / 1000.0
                        print(
                            f"| {B} | {S} | {B * S} | {lbl} | {nz_v:.1f} | {nd_v:.1f} | "
                            f"{diff:+.1f} | {gain:+.1f}% | {save_ms:+.2f} ms |"
                        )
            else:
                combos = [(wf, dt) for wf in weight_formats for dt in ssm_dtypes]
                col_hdrs = " | ".join(f"{wf.upper()} {dt.upper()} (us)" for wf, dt in combos)
                print(f"\n#### Weight = {wd.upper()} (N={N}, D={HEAD_DIM}, H={H}, S={S}, gate={gate_mode})")
                print(f"| B | S | Tokens | ReplaySSM | {col_hdrs} |")
                print("|---:|---:|---:|:---|" + "---:|" * len(combos))
                for B, rep, acc, lbl in rows_spec:
                    vals = " | ".join(
                        f"{lookup[(wd, wf, dt, B, rep, acc)]:.1f}" if (wd, wf, dt, B, rep, acc) in lookup else "-"
                        for wf, dt in combos
                    )
                    print(f"| {B} | {S} | {B * S} | {lbl} | {vals} |")

        # Cross-precision BF16 vs MXFP8 summary when both are present
        if "bf16" in weight_dtypes and "mxfp8" in weight_dtypes:
            print("\n" + "=" * 124)
            print(f"Markdown Summary [MXFP8 vs BF16 Speedup] ({title})")
            print("=" * 124)
            for dt in ssm_dtypes:
                for wf in weight_formats:
                    print(
                        f"\n#### SSM = {dt.upper()} | Format = {wf.upper()} | MXFP8 vs BF16 "
                        f"(N={N}, D={HEAD_DIM}, H={H}, S={S}, gate={gate_mode})"
                    )
                    print(
                        f"| B | S | Tokens | ReplaySSM | BF16 (us) | MXFP8 (us) | Δ (us) | MXFP8 加速 | "
                        f"{num_layers}层省 (ms) |"
                    )
                    print("|---:|---:|---:|:---|---:|---:|---:|---:|---:|")
                    for B, rep, acc, lbl in rows_spec:
                        bf_v = lookup.get(("bf16", wf, dt, B, rep, acc))
                        mx_v = lookup.get(("mxfp8", wf, dt, B, rep, acc))
                        if bf_v is None or mx_v is None:
                            continue
                        delta = mx_v - bf_v
                        sp = bf_v / mx_v
                        save_ms = (bf_v - mx_v) * num_layers / 1000.0
                        print(
                            f"| {B} | {S} | {B * S} | {lbl} | {bf_v:.1f} | {mx_v:.1f} | "
                            f"{delta:+.1f} | {sp:.2f}x | {save_ms:+.2f} ms |"
                        )

    lbl_k = (
        "Markdown Summary [1]: Full-Fused Kernel Median Latency (incl. 2-Stage Low-Rank Gate)"
        if gate_mode == "fused_lr"
        else "Markdown Summary [1]: Kernel-Only Median Latency (NZ vs ND)"
    )
    _print_one(lbl_k, "kernel_median_us")
    if has_e2e:
        _print_one(
            "Markdown Summary [2]: E2E Median Latency (External 2-Stage Low-Rank Gate + MegaKDA)",
            "e2e_with_2stage_gate_us",
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="MegaKDA v6.0 Ascend 950 (28/32-AIC) DP96 Verify Benchmark Matrix (MXFP8 W8A8 & BF16 | Paired NZ vs ND)"
    )
    ap.add_argument("--so", type=str, default=None, help="Path to libmega_kda_cce.so (or dir containing it)")
    ap.add_argument("--device", type=int, default=0, help="NPU device id (default: 0)")
    ap.add_argument("--num-heads", type=int, default=96, help="linear_num_value_heads / key_heads (default: 96)")
    ap.add_argument("--head-dim", type=int, default=128, help="linear_head_dim (must be 128)")
    ap.add_argument("--conv-kernel", type=int, default=4, help="linear_conv_kernel_dim (must be 4)")
    ap.add_argument("--hidden-size", type=int, default=7168, help="Model hidden_size H (default: 7168)")
    ap.add_argument("--gate-rank", type=int, default=128, help="Two-stage low-rank output_gate rank (default: 128)")
    ap.add_argument("--num-layers", type=int, default=59, help="KDA layer count for total step delta ms (default: 59)")
    ap.add_argument("--lower-bound", type=float, default=-5.0, help="linear_safe_gate_lower_bound (default: -5.0)")
    ap.add_argument("--rms-norm-eps", type=float, default=1e-5, help="RMSNorm epsilon (default: 1e-5)")
    ap.add_argument("--batches", type=str, default="2,4,8,16", help="Comma-separated batch sizes (default: 2,4,8,16)")
    ap.add_argument("--draft-tokens", type=int, default=6, help="Verify tokens per request S (default: 6; 16*6=96)")
    ap.add_argument(
        "--weight-dtypes", type=str, default="mxfp8",
        help="Comma-separated weight precisions: mxfp8, bf16, or bf16,mxfp8 (default: mxfp8)",
    )
    ap.add_argument("--weight-formats", type=str, default="nz,nd", help="Weight formats: nz,nd (default: nz,nd)")
    ap.add_argument(
        "--gate-mode", choices=["fused_lr", "ext_lr", "internal"], default="fused_lr",
        help="Output gate mode: fused_lr (v6.0 in-kernel 2-stage low-rank, default), ext_lr (external gate), internal (BF16 full W_z)",
    )
    ap.add_argument(
        "--prequant-input", action="store_true",
        help="In mxfp8 mode, pre-quantize hidden_states to F8_E4M3 + E8M0 scale instead of on-chip AIV dynamic quant",
    )
    ap.add_argument(
        "--mx-scale-alg", type=int, choices=[0, 1], default=0,
        help="MXFP8 dynamic quant scale rounding: 0=OCP/PyTorch rint (default), 1=ceil",
    )
    ap.add_argument("--ssm-dtypes", type=str, default="bf16,fp32", help="SSM state dtypes: bf16,fp32 (default: bf16,fp32)")
    ap.add_argument("--conv-dtype", type=str, default="bf16", help="Conv state dtype: bf16 or fp32 (default: bf16)")
    ap.add_argument(
        "--replay-accs", type=str, default="0,3,6",
        help="ReplaySSM prev accepted token counts to test (default: 0,3,6 -> round0 / ~50%% / 100%%)",
    )
    ap.add_argument("--no-ext-gate", action="store_true", help="Alias for --gate-mode internal (BF16 only)")
    ap.add_argument("--with-e2e", action="store_true", default=True, help="In ext_lr mode, also time external 2-stage gate + MegaKDA E2E")
    ap.add_argument("--no-e2e", dest="with_e2e", action="store_false", help="Skip external 2-stage gate E2E timing")
    ap.add_argument("--bench-commit", action="store_true", help="Also time standalone commit_kda_replayssm (1 layer)")
    ap.add_argument("--mode", choices=["graph", "eager", "msprof"], default="graph", help="Timing mode (default: graph)")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations per round (default: 10)")
    ap.add_argument("--iters", type=int, default=30, help="Timed iterations per round (default: 30)")
    ap.add_argument("--repeats", type=int, default=3, help="Cooled repeat rounds for median/min (default: 3)")
    ap.add_argument("--cooldown", type=float, default=0.05, help="Seconds to pause between rounds (default: 0.05)")
    ap.add_argument("--no-check-finite", action="store_true", help="Skip post-run torch.isfinite check")
    ap.add_argument("--no-check-parity", action="store_true", help="Skip same-input NZ vs ND numerical diff check")
    ap.add_argument("--out-json", type=str, default=None, help="Optional JSON output path")
    ap.add_argument("--out-csv", type=str, default=None, help="Optional CSV output path")
    return ap


if __name__ == "__main__":
    run_matrix(build_parser().parse_args())
