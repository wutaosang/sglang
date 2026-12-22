#!/usr/bin/env python3
"""Real-hardware E2E Performance Benchmark: External 2x MatMulV3 + MegaKDA(ext1) vs Fused Low-Rank MegaKDA.

Methodology:
  - Steady-state NPU clock warmup before measurement.
  - Inside-graph batched NPUGraph capture (N_REP calls per graph) timed with NPU Events
    to eliminate host launch overhead and capture-replay jitter.
  - Back-to-back interleaved A/B measurement (External vs Fused) per config for 0% drift.
  - Reports: External E2E (us), External 2xMatMulV3 alone (us), MegaKDA(ext1) alone (us),
    Fused LowRank E2E (us), Delta (us), Speedup (x), and Activation HBM saved (MB).

Usage:
  python3 benchmarks/bench_mega_kda_lowrank_gate.py --so-dir /tmp/megakda_32aic/so_lr_v58 --out-json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def _load_ops(so_dir: str):
    so_path = Path(so_dir) / "libmega_kda_cce.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"libmega_kda_cce.so not found in {so_dir}")
    sys.path.insert(0, str(Path(so_dir)))
    import mega_kda_cce as dropin

    dropin.load_library(str(so_path))
    return dropin.mega_recurrent_kda, dropin.get_workspace_bytes


def _fmt_w(w: torch.Tensor, use_nz: bool) -> torch.Tensor:
    w = w.contiguous()
    return torch_npu.npu_format_cast(w, 29) if use_nz else w


def _clock_warmup(seconds: float = 1.5):
    import time

    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="npu")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="npu")
    t0 = time.perf_counter()
    with torch.no_grad():
        while time.perf_counter() - t0 < seconds:
            _ = a @ b
    torch.npu.synchronize()
    del a, b


def _bench_paired_cooled(
    fns: dict[str, callable],
    n_rep: int = 10,
    rounds: int = 5,
    cooldown_s: float = 0.05,
) -> dict[str, float]:
    """Capture one batched NPUGraph per candidate and interleave alternating rounds at locked boosted clock."""
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    # Pre-allocated small GEMM buffers to lock DVFS at peak boosted clock before each timed burst
    clk_a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="npu")
    clk_b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="npu")
    torch.npu.synchronize()
    keys = list(fns.keys())
    samples: dict[str, list[float]] = {k: [] for k in keys}
    graphs = {}
    outs = {}
    with torch.npu.stream(stream), torch.no_grad():
        for k in keys:
            f = fns[k]
            for _ in range(3):
                out = f()
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                for _ in range(n_rep):
                    out = f()
            torch.npu.synchronize()
            graphs[k] = g
            outs[k] = out

        for rd in range(rounds):
            order = keys if (rd % 2 == 0) else list(reversed(keys))
            for k in order:
                if cooldown_s > 0.0:
                    time.sleep(cooldown_s)
                # Lock NPU DVFS to steady peak boosted clock (~15 ms burst), then warmup + time!
                for _ in range(12):
                    _ = clk_a @ clk_b
                for _ in range(2):
                    graphs[k].replay()
                torch.npu.synchronize()
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev0.record(stream)
                graphs[k].replay()
                ev1.record(stream)
                torch.npu.synchronize()
                samples[k].append((ev0.elapsed_time(ev1) * 1000.0) / n_rep)

        for k, out in outs.items():
            if not bool(torch.isfinite(out).all().item()):
                raise RuntimeError(f"Non-finite output detected in benchmark ({k})!")
    del graphs, outs, clk_a, clk_b
    torch.npu.synchronize()
    return {k: statistics.median(v) for k, v in samples.items()}


def _bench_one(
    fn,
    ws_fn,
    label: str,
    B: int,
    S: int,
    N: int,
    H: int,
    r: int,
    mode: str,
    acc: int,
    main_nz: bool,
    ga_nz: bool,
    gb_nz: bool,
    n_rep: int,
    rounds: int,
    cooldown_s: float = 0.12,
):
    P = N * 128
    torch.manual_seed(42)

    def mk_nd(o, i):
        return (torch.randn(o, i, dtype=torch.bfloat16, device="npu") * (1.0 / (i ** 0.5))).contiguous()

    w_qkv = _fmt_w(mk_nd(3 * P, H), main_nz)
    w_fa = _fmt_w(mk_nd(128, H), main_nz)
    w_fb = _fmt_w(mk_nd(P, 128), main_nz)
    w_b = _fmt_w(mk_nd(N, H), main_nz)
    w_o = _fmt_w(mk_nd(H, P), main_nz)
    w_ga_nd = mk_nd(r, H)
    w_gb_nd = mk_nd(P, r)
    w_ga = _fmt_w(w_ga_nd, ga_nz)
    w_gb = _fmt_w(w_gb_nd, gb_nz)

    norm_w = (torch.randn(128, dtype=torch.float32, device="npu") * 0.2 + 1.0).contiguous()
    conv_w = (torch.randn(3, N, 4, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    a_log = (torch.randn(N, dtype=torch.float32, device="npu") * 0.1 - 1.0).contiguous()
    dt_bias = (torch.randn(N, 128, dtype=torch.float32, device="npu") * 0.1).contiguous()

    x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv_state = (torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")

    extra_kw = {}
    if mode == "schb":
        src_pool = (torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rec_state = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
        ssm_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        init_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
        ssm_acc = torch.zeros((B,), dtype=torch.int32, device="npu")
        extra_kw = dict(initial_state_source=src_pool, initial_state_indices=init_idx)
    elif mode == "replay":
        L_ring = 8
        rec_state = (torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        ssm_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        conv_acc = torch.full((B,), acc, dtype=torch.int32, device="npu")
        ssm_acc = torch.full((B,), acc, dtype=torch.int32, device="npu")
        rv = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        rk = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        rg = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.float32, device="npu") * 0.1 - 0.5).contiguous()
        rb = (torch.rand(B + 2, N, L_ring, dtype=torch.float32, device="npu") * 0.5).contiguous()
        extra_kw = dict(replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Precomputed gate for isolating MegaKDA(ext1) alone
    with torch.no_grad():
        gate_pre = F.linear(F.linear(x, w_ga_nd), w_gb_nd).contiguous()

    def run_ext_2mm():
        ga = F.linear(x, w_ga_nd)
        return F.linear(ga, w_gb_nd)

    def run_ext_kda_only():
        return fn(
            x, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_state, rec_state, conv_idx, ssm_idx, conv_acc, ssm_acc,
            a_log, dt_bias, 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=gate_pre, **extra_kw,
        )

    def run_ext_e2e():
        ga = F.linear(x, w_ga_nd)
        gate = F.linear(ga, w_gb_nd)
        return fn(
            x, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_state, rec_state, conv_idx, ssm_idx, conv_acc, ssm_acc,
            a_log, dt_bias, 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=gate, **extra_kw,
        )

    def run_fused_lr():
        return fn(
            x, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_state, rec_state, conv_idx, ssm_idx, conv_acc, ssm_acc,
            a_log, dt_bias, 128.0 ** -0.5, -5.0, 1e-5,
            output_gate_a_weight=w_ga, output_gate_b_weight=w_gb, **extra_kw,
        )

    # Cooled alternating-order interleaved A/B measurement (zero thermal/clock drift!)
    med = _bench_paired_cooled(
        {
            "ext_2mm": run_ext_2mm,
            "ext_kda": run_ext_kda_only,
            "ext_e2e": run_ext_e2e,
            "fused": run_fused_lr,
        },
        n_rep=n_rep,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )
    ext_mm_us = med["ext_2mm"]
    ext_kda_us = med["ext_kda"]
    ext_e2e_us = med["ext_e2e"]
    fused_us = med["fused"]
    delta_us = fused_us - ext_e2e_us
    speedup = ext_e2e_us / fused_us

    # Memory accounting
    ext_act_bytes = B * S * (r + P) * 2  # ga [B,S,r] + gate [B,S,P] BF16
    ws_ext_bytes = ws_fn(B, S, N, True, 0)
    ws_lr_bytes = ws_fn(B, S, N, False, r)
    # Note: for G==1, ext allocates ext_act_bytes + ws_ext_bytes; fused allocates ws_lr_bytes only (net ~0 or negative!)
    # For G>=2, ext allocates full B*S*(r+P)*2 across ALL groups; fused only allocates group_rows*(r + 2*P)*2!
    ext_peak_bytes = ext_act_bytes + ws_ext_bytes
    fused_peak_bytes = ws_lr_bytes
    mem_saved_mb = (ext_peak_bytes - fused_peak_bytes) / (1024.0 * 1024.0)

    fmt_name = f"{'NZ' if main_nz else 'ND'}+{'NZ' if (ga_nz and gb_nz) else 'ND'}"
    rec = dict(
        label=label, B=B, S=S, N=N, H=H, r=r, mode=mode, acc=acc, fmt=fmt_name,
        ext_2mm_us=round(ext_mm_us, 2),
        ext_kda_us=round(ext_kda_us, 2),
        ext_e2e_us=round(ext_e2e_us, 2),
        fused_us=round(fused_us, 2),
        delta_us=round(delta_us, 2),
        speedup=round(speedup, 4),
        ext_act_mb=round(ext_act_bytes / (1024.0 * 1024.0), 3),
        ws_ext_mb=round(ws_ext_bytes / (1024.0 * 1024.0), 3),
        ws_lr_mb=round(ws_lr_bytes / (1024.0 * 1024.0), 3),
        mem_saved_mb=round(mem_saved_mb, 3),
    )
    print(
        f"  {label:28s} | {fmt_name:5s} | 2xMM={ext_mm_us:6.1f} | KDA(ext1)={ext_kda_us:6.1f} | "
        f"ExtE2E={ext_e2e_us:6.1f} | FusedLR={fused_us:6.1f} | "
        f"Delta={delta_us:+6.1f} us ({speedup:.3f}x) | ActSaved={ext_act_bytes/1048576:.2f}MB (PeakDiff={mem_saved_mb:+.2f}MB)",
        flush=True,
    )
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--so-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--n-rep", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cooldown-s", type=float, default=0.01)
    args = parser.parse_args()

    fn, ws_fn = _load_ops(args.so_dir)
    dev_name = torch.npu.get_device_name(0)
    cores_env = os.environ.get("MEGAKDA_NUM_AI_CORES", "auto")
    print(f"=== MegaKDA Fused Low-Rank Output Gate E2E Benchmark ({dev_name}, cores={cores_env}) ===", flush=True)
    print("Warming up NPU clocks...", flush=True)
    _clock_warmup(1.5)

    results = []

    print("\n--- 1. DP96 (N=96, H=7168, S=6, r=128) — NZ+NZ, NZ+ND (Mixed), ND+ND ---", flush=True)
    for main_nz, ga_nz, gb_nz in [(True, True, True), (True, False, False), (False, False, False)]:
        for B in (2, 4, 8, 16):
            results.append(_bench_one(
                fn, ws_fn, f"DP96_B{B}_S6_SchB", B, 6, 96, 7168, 128, "schb", 0,
                main_nz, ga_nz, gb_nz, args.n_rep, args.rounds, args.cooldown_s,
            ))
            for acc in (0, 3, 6):
                results.append(_bench_one(
                    fn, ws_fn, f"DP96_B{B}_S6_Rep{acc}", B, 6, 96, 7168, 128, "replay", acc,
                    main_nz, ga_nz, gb_nz, args.n_rep, args.rounds, args.cooldown_s,
                ))

    print("\n--- 2. TP16 / TP8 / TP4 / TP2 (H=7168, S=6, r=128, SchB 5D) — NZ+NZ & NZ+ND ---", flush=True)
    tp_cases = [
        ("TP16_G1_B8_S6",   8, 6,  6),
        ("TP16_G2_B128_S6",128,6,  6),
        ("TP8_G1_B8_S6",    8, 6, 12),
        ("TP8_G2_B64_S6",  64, 6, 12),
        ("TP4_G1_B8_S6",    8, 6, 24),
        ("TP4_G2_B48_S6",  48, 6, 24),
        ("TP2_G1_B8_S6",    8, 6, 48),
        ("TP2_G2_B48_S6",  48, 6, 48),
    ]
    for main_nz, ga_nz, gb_nz in [(True, True, True), (True, False, False)]:
        for label, B, S, N in tp_cases:
            results.append(_bench_one(
                fn, ws_fn, label, B, S, N, 7168, 128, "schb", 0,
                main_nz, ga_nz, gb_nz, args.n_rep, args.rounds, args.cooldown_s,
            ))

    print("\n--- 3. Rank Sweep DP96 B=16 S=6 SchB (r in {64, 128, 256}) ---", flush=True)
    for r in (64, 128, 256):
        for main_nz, ga_nz, gb_nz in [(True, True, True), (True, False, False)]:
            results.append(_bench_one(
                fn, ws_fn, f"DP96_B16_S6_r{r}", 16, 6, 96, 7168, r, "schb", 0,
                main_nz, ga_nz, gb_nz, args.n_rep, args.rounds, args.cooldown_s,
            ))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump({"device": dev_name, "cores_env": cores_env, "results": results}, f, indent=2)
        print(f"\nSaved benchmark results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
