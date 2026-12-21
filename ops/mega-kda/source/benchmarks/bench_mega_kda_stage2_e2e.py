#!/usr/bin/env python3
"""Inside-NPUGraph E2E A/B Benchmark for Stage 1 (Low-Rank Gate) + Stage 2 (Index Prep + Native int64 + 2D) Fusion.

Compares exact SGLang per-layer pre-KDA + KDA pipelines inside NPUGraph:
  [A] Baseline (v5.8 Zero-Copy):
      1. Index prep small ops: Sub + Greater + ClipByValueV2 x2 + SelectV2 + Cast x4 + Fill + ZerosLike x2
      2. External 2-stage low-rank gate: MatMulV3 x2 (hidden @ gate_a^T, ga @ gate_b^T)
      3. mega_recurrent_kda(padded_3d, ..., output_gate=gate)
  [B] Fused 3D (Stage 1 + Stage 2 Index/int64, hidden already [B, S, H]):
      1. ONE kernel: mega_recurrent_kda(hidden_3d, ..., raw_slots_i64, raw_scratch_i64, None, None,
                                        output_gate_a_weight=ga, output_gate_b_weight=gb,
                                        query_start_loc=starts_i64)
  [C] Fused 2D Ragged (Stage 1 + Stage 2 Index/int64 + 2D [T, H] pack/unpack, ZERO ZerosLike/scatter):
      1. ONE kernel: mega_recurrent_kda(hidden_2d, ..., raw_slots_i64, raw_scratch_i64, None, None,
                                        output_gate_a_weight=ga, output_gate_b_weight=gb,
                                        query_start_loc=starts_i64, seq_len=S)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def _time_graph(fn, warmup: int = 15, iters: int = 15, repeats: int = 5) -> float:
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        _ = fn()
    torch.npu.synchronize()
    # Continuous warmup locks AICore DVFS at peak 1650 MHz before timing
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    samples = []
    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    for _ in range(repeats):
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.npu.synchronize()
        samples.append((ev0.elapsed_time(ev1) * 1000.0) / iters)
    samples.sort()
    return samples[1]  # 2nd-fastest of 5 windows (immune to 1-off host preempt & DVFS drift)


def run_case(mk, B: int, S: int, N: int, H: int, r: int, use_nz: bool, mode: str, acc: int = 0):
    P = N * 128
    torch.manual_seed(42)

    def mk_w(o, i):
        w = (torch.randn(o, i, dtype=torch.bfloat16, device="npu") * (1.0 / (i ** 0.5))).contiguous()
        return _to_nz(w) if use_nz else w

    w_qkv = mk_w(3 * P, H)
    w_fa = mk_w(128, H)
    w_fb = mk_w(P, 128)
    w_b = mk_w(N, H)
    w_ga = mk_w(r, H)
    w_gb = mk_w(P, r)
    w_o = mk_w(H, P)
    conv_raw = (torch.randn(3 * P, 1, 4, dtype=torch.bfloat16, device="npu") * 0.25).contiguous()
    conv_w = conv_raw.view(3, N, 128, 4).transpose(2, 3)  # zero-copy strided
    norm_w = torch.ones(128, dtype=torch.bfloat16, device="npu")
    a_log = (torch.randn(N, dtype=torch.bfloat16, device="npu") * 0.2).contiguous()
    dt_bias = (torch.randn(N, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()

    C_pool = B + 4
    T = B * S
    hidden_2d = (torch.randn(T, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    hidden_3d = hidden_2d.view(B, S, H)
    conv_st = (torch.randn(C_pool, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    starts_i64 = torch.arange(0, (B + 1) * S, S, dtype=torch.int64, device="npu")
    raw_slots_i64 = torch.arange(B, dtype=torch.int64, device="npu")
    raw_scratch_i64 = torch.arange(B, dtype=torch.int64, device="npu")

    if mode == "schb":
        src_st = (torch.randn(C_pool, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rec_st = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
        rv = rk = rg = rb = None
        acc_i64 = None
    else:
        src_st = None
        L = 8
        rec_st = (torch.randn(C_pool, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rv = (torch.randn(C_pool, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rk = (torch.randn(C_pool, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rg = (-torch.rand(C_pool, N, L, 128, dtype=torch.float32, device="npu")).contiguous()
        rb = (torch.rand(C_pool, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous()
        acc_i64 = torch.full((B,), acc, dtype=torch.int64, device="npu")

    # External gate weights in ND for F.linear
    w_ga_nd = torch_npu.npu_format_cast(w_ga, 2) if use_nz else w_ga
    w_gb_nd = torch_npu.npu_format_cast(w_gb, 2) if use_nz else w_gb

    def baseline_e2e():
        # Exact pre-KDA small-op sequence profiled on SGLang:
        lengths = starts_i64[1:] - starts_i64[:-1]
        valid = lengths > 0
        safe_slots = raw_slots_i64.clamp(0, C_pool - 1)
        safe_scratch = raw_scratch_i64.clamp(0, B + 1)
        eff_slots = torch.where(valid, safe_slots, torch.full_like(safe_slots, -1))
        c_idx = eff_slots.to(torch.int32)
        s_idx = safe_scratch.to(torch.int32)
        c_acc = torch.ones_like(c_idx)
        s_acc = acc_i64.to(torch.int32) if acc_i64 is not None else torch.ones_like(c_idx)
        padded_h = torch.zeros_like(hidden_3d)
        padded_h.copy_(hidden_3d)
        ga = F.linear(padded_h.view(T, H), w_ga_nd)
        gate = F.linear(ga, w_gb_nd).view(B, S, P)
        return mk.mega_recurrent_kda(
            padded_h, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_st, rec_st, c_idx, s_idx, c_acc, s_acc, a_log, dt_bias,
            128.0 ** -0.5, -5.0, 1e-5,
            output_gate=gate,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            initial_state_source=src_st, initial_state_indices=c_idx if src_st is not None else None,
        )

    def fused_3d():
        return mk.mega_recurrent_kda(
            hidden_3d, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_st, rec_st, raw_slots_i64, raw_scratch_i64, None, acc_i64, a_log, dt_bias,
            128.0 ** -0.5, -5.0, 1e-5,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            initial_state_source=src_st, initial_state_indices=raw_slots_i64 if src_st is not None else None,
            output_gate_a_weight=w_ga, output_gate_b_weight=w_gb,
            query_start_loc=starts_i64,
        )

    def fused_2d_ragged():
        return mk.mega_recurrent_kda(
            hidden_2d, w_qkv, w_fa, w_fb, w_b, None, norm_w, w_o, conv_w,
            conv_st, rec_st, raw_slots_i64, raw_scratch_i64, None, acc_i64, a_log, dt_bias,
            128.0 ** -0.5, -5.0, 1e-5,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            initial_state_source=src_st, initial_state_indices=raw_slots_i64 if src_st is not None else None,
            output_gate_a_weight=w_ga, output_gate_b_weight=w_gb,
            query_start_loc=starts_i64, seq_len=S,
        )

    t_base = _time_graph(baseline_e2e)
    t_f3d = _time_graph(fused_3d)
    t_f2d = _time_graph(fused_2d_ragged)
    return {
        "B": B, "S": S, "N": N, "fmt": "NZ" if use_nz else "ND", "mode": mode, "acc": acc,
        "base_e2e_us": round(t_base, 2),
        "fused_3d_us": round(t_f3d, 2),
        "fused_2d_us": round(t_f2d, 2),
        "delta_3d_us": round(t_f3d - t_base, 2),
        "delta_2d_us": round(t_f2d - t_base, 2),
        "speedup_3d": round(t_base / t_f3d, 4),
        "speedup_2d": round(t_base / t_f2d, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-dir", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.so_dir)))
    import mega_kda_cce as mk

    mk.load_library(str(Path(args.so_dir) / "libmega_kda_cce.so"))
    print(f"=== MegaKDA Stage 1+2+ZeroCopy E2E NPUGraph Benchmark ({torch.npu.get_device_name(0)}) ===", flush=True)
    print(f"{'Case':24s} | {'Base E2E':>9s} | {'Fused 3D':>9s} | {'Delta 3D':>9s} | {'Fused 2D':>9s} | {'Delta 2D':>9s}", flush=True)
    print("-" * 86, flush=True)
    results = []
    for use_nz in (True, False):
        for B in (2, 4, 8, 16):
            for mode, acc in [("schb", 0), ("replay", 0), ("replay", 3), ("replay", 6)]:
                r = run_case(mk, B=B, S=6, N=96, H=7168, r=128, use_nz=use_nz, mode=mode, acc=acc)
                tag = f"DP96_B{B:02d}_{'NZ' if use_nz else 'ND'}_{mode}{'' if mode == 'schb' else acc}"
                r["label"] = tag
                results.append(r)
                print(
                    f"{tag:24s} | {r['base_e2e_us']:7.1f}us | {r['fused_3d_us']:7.1f}us | {r['delta_3d_us']:+7.1f}us | "
                    f"{r['fused_2d_us']:7.1f}us | {r['delta_2d_us']:+7.1f}us",
                    flush=True,
                )
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"device": torch.npu.get_device_name(0), "results": results}, f, indent=2)
        print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
