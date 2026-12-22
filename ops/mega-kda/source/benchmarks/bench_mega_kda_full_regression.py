#!/usr/bin/env python3
"""Comprehensive Real-Hardware Performance & Bit-Exactness Regression Suite for MegaKDA-CCE.

Covers all parallelism modes, decode/MTP lengths, weight formats (NZ & ND), gate modes (ext=0/1),
state dtypes (BF16/FP32), Dual-Pool Scheme B, Legacy Snapshot-All, ReplaySSM, and 32-AIC / 28-AIC.

Suites:
  - tp18  : Classic 18-shape TP16/TP8/TP4 (S=8, mb=1,2,4,8,16,32) x {NZ, ND} x {Ext0, Ext1, Rep4}
  - edge  : TP2 (N=48), DP96 Decode S=1 (B=1..96), DP96 MTP S=4/8, G=2 (B=32 S=6), DP96 ext_gate=0
  - aic28 : 28-AIC regression matrix (run with MEGAKDA_NUM_AI_CORES=28) across DP96 + TP2/4/8/16

Usage:
  # Run a suite for one .so and save results + reference checksums:
  python3 bench_mega_kda_full_regression.py --so /path/base.so --suite tp18 \\
      --out-json tp18_base.json --save-ref tp18_ref.pt

  # Run candidate .so and verify bit-exactness against base:
  python3 bench_mega_kda_full_regression.py --so /path/cand.so --suite tp18 \\
      --out-json tp18_cand.json --check-ref tp18_ref.pt

  # Compare two JSONs (or multi-round averaged JSONs) and output summary table + CSV:
  python3 bench_mega_kda_full_regression.py --compare tp18_base.json tp18_cand.json \\
      --out-csv tp18_compare.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch_npu


HEAD_DIM = 128
H_DIM = 7168
SCALE = 128.0 ** -0.5
LOWER_BOUND = -5.0
RMS_EPS = 1e-5
L_RING = 8


@dataclass(frozen=True)
class CaseSpec:
    name: str
    group: str
    N: int
    B: int
    S: int
    fmt: str          # "nz" or "nd"
    mode: str         # "legacy_ext0", "legacy_ext1", "schb_ext1", "schb_ext0", "rep0", "rep4"
    ssm_dtype: str = "bf16"


def load_op(so_path: str):
    p = Path(so_path).expanduser().resolve()
    if p.is_dir():
        p = p / "libmega_kda_cce.so"
    if not p.is_file():
        raise FileNotFoundError(f"SO not found: {p}")
    torch.ops.load_library(str(p))
    return torch.ops.cce.mega_recurrent_kda


def to_weight_fmt(t: torch.Tensor, fmt: str) -> torch.Tensor:
    t = t.to("npu").contiguous()
    if fmt == "nz":
        fmt_nz = getattr(getattr(torch_npu, "Format", None), "FRACTAL_NZ", 29)
        return torch_npu.npu_format_cast(t, fmt_nz)
    return t


def clock_warmup(seconds: float = 1.2) -> None:
    """Stabilize NPU AIC/AIV clock frequency before timing the first shape."""
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device="npu")
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device="npu")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        c = torch.matmul(a, b)
    torch.npu.synchronize()
    del a, b, c
    torch.npu.empty_cache()


def time_graph_median(fn: Callable[[], torch.Tensor], warmup: int, iters: int, rounds: int) -> tuple[float, float, torch.Tensor]:
    """Capture `iters` back-to-back calls INSIDE one NPUGraph for pure-device timing with zero host gap."""
    stream = torch.npu.Stream()
    times: list[float] = []
    out_snap = None
    with torch.npu.stream(stream), torch.no_grad():
        for i_w in range(3):
            out = fn()
            if i_w == 0:
                torch.npu.synchronize()
                out_snap = out.detach().cpu()
        torch.npu.synchronize()
        if not bool(torch.isfinite(out).all().item()):
            raise RuntimeError("Non-finite output detected!")

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            for _ in range(iters):
                out_g = fn()
        torch.npu.synchronize()

        for _ in range(max(2, warmup // 2)):
            g.replay()
        torch.npu.synchronize()

        for _ in range(rounds):
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record(stream)
            g.replay()
            ev1.record(stream)
            torch.npu.synchronize()
            times.append((ev0.elapsed_time(ev1) * 1000.0) / iters)

        if not bool(torch.isfinite(out_g).all().item()):
            raise RuntimeError("Non-finite output after NPUGraph replay!")
        del g, out_g, out
    times.sort()
    # Trimmed low-3 median filters out rare ~8-10% transient DVFS/firmware spikes without under-reporting
    k_low = min(len(times), 3)
    clean_med = statistics.median(times[:k_low])
    return clean_med, times[0], out_snap


def build_tp18_cases() -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for fmt in ("nz", "nd"):
        for tp, N, b_unit in ((16, 6, 16), (8, 12, 8), (4, 24, 4)):
            for mb in (1, 2, 4, 8, 16, 32):
                B = b_unit * mb
                grp = f"TP{tp}_{fmt.upper()}"
                cases.append(CaseSpec(f"TP{tp}_mb{mb:02d}_B{B}_S8_{fmt}_ext0", grp, N, B, 8, fmt, "legacy_ext0", "fp32"))
                cases.append(CaseSpec(f"TP{tp}_mb{mb:02d}_B{B}_S8_{fmt}_ext1", grp, N, B, 8, fmt, "legacy_ext1", "fp32"))
                cases.append(CaseSpec(f"TP{tp}_mb{mb:02d}_B{B}_S8_{fmt}_rep4", grp, N, B, 8, fmt, "rep4", "fp32"))
    return cases


def build_edge_cases() -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for fmt in ("nz", "nd"):
        # TP2 (N=48)
        for B, S in ((4, 6), (8, 6), (16, 6), (16, 8), (32, 6), (16, 1), (32, 1)):
            cases.append(CaseSpec(f"TP2_N48_B{B}_S{S}_{fmt}_schb", f"TP2_{fmt.upper()}", 48, B, S, fmt, "schb_ext1", "bf16"))
            cases.append(CaseSpec(f"TP2_N48_B{B}_S{S}_{fmt}_rep0", f"TP2_{fmt.upper()}", 48, B, S, fmt, "rep0", "bf16"))
        # DP96 Decode S=1 (B=1..96)
        for B in (1, 2, 4, 8, 16, 32, 64, 96):
            cases.append(CaseSpec(f"DP96_B{B:02d}_S1_{fmt}_schb", f"DP96_S1_{fmt.upper()}", 96, B, 1, fmt, "schb_ext1", "bf16"))
            cases.append(CaseSpec(f"DP96_B{B:02d}_S1_{fmt}_rep0", f"DP96_S1_{fmt.upper()}", 96, B, 1, fmt, "rep0", "bf16"))
        # DP96 MTP S=4, S=8, Multi-G (B=32 S=6 -> G=2), and Internal Gate (ext_gate=0)
        for B, S in ((16, 4), (16, 8), (32, 6)):
            cases.append(CaseSpec(f"DP96_B{B}_S{S}_{fmt}_schb", f"DP96_MTP_{fmt.upper()}", 96, B, S, fmt, "schb_ext1", "bf16"))
            cases.append(CaseSpec(f"DP96_B{B}_S{S}_{fmt}_rep0", f"DP96_MTP_{fmt.upper()}", 96, B, S, fmt, "rep0", "bf16"))
        for B in (8, 16):
            cases.append(CaseSpec(f"DP96_B{B}_S6_{fmt}_ext0", f"DP96_EXT0_{fmt.upper()}", 96, B, 6, fmt, "schb_ext0", "bf16"))
    return cases


def build_aic28_cases() -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for fmt in ("nz", "nd"):
        # DP96 S=6 + S=1 + G=2
        for B in (2, 4, 8, 16):
            cases.append(CaseSpec(f"A28_DP96_B{B:02d}_S6_{fmt}_schb", f"A28_DP96_{fmt.upper()}", 96, B, 6, fmt, "schb_ext1", "bf16"))
            cases.append(CaseSpec(f"A28_DP96_B{B:02d}_S6_{fmt}_rep0", f"A28_DP96_{fmt.upper()}", 96, B, 6, fmt, "rep0", "bf16"))
        cases.append(CaseSpec(f"A28_DP96_B96_S1_{fmt}_schb", f"A28_DP96_{fmt.upper()}", 96, 96, 1, fmt, "schb_ext1", "bf16"))
        cases.append(CaseSpec(f"A28_DP96_B32_S6_{fmt}_schb", f"A28_DP96_{fmt.upper()}", 96, 32, 6, fmt, "schb_ext1", "bf16"))
        # TP2 / TP4 / TP8 / TP16
        cases.append(CaseSpec(f"A28_TP2_B16_S6_{fmt}_schb", f"A28_TP_{fmt.upper()}", 48, 16, 6, fmt, "schb_ext1", "bf16"))
        for tp, N, bs in ((4, 24, (4, 16, 32, 64)), (8, 12, (8, 32, 64)), (16, 6, (16, 64, 128))):
            for B in bs:
                cases.append(CaseSpec(f"A28_TP{tp}_B{B}_S8_{fmt}_ext1", f"A28_TP_{fmt.upper()}", N, B, 8, fmt, "legacy_ext1", "fp32"))
                cases.append(CaseSpec(f"A28_TP{tp}_B{B}_S8_{fmt}_rep4", f"A28_TP_{fmt.upper()}", N, B, 8, fmt, "rep4", "fp32"))
    return cases


def run_suite(
    so_path: str,
    suite_name: str,
    out_json: str,
    save_ref: Optional[str],
    check_ref: Optional[str],
    rounds: int,
    warmup: int,
    cooldown: float,
) -> None:
    op = load_op(so_path)
    builders = {
        "tp18": build_tp18_cases,
        "edge": build_edge_cases,
        "aic28": build_aic28_cases,
    }
    cases = builders[suite_name]()
    ref_map: dict[str, torch.Tensor] = torch.load(check_ref, map_location="cpu") if check_ref else {}
    saved_refs: dict[str, torch.Tensor] = {}

    print(
        f"=== MegaKDA Full Regression [{suite_name}] | SO={Path(so_path).parent.name}/{Path(so_path).name} "
        f"| Device={torch.npu.get_device_name(0)} | MEGAKDA_NUM_AI_CORES={os.environ.get('MEGAKDA_NUM_AI_CORES', 'auto')} "
        f"| Cases={len(cases)} ===",
        flush=True,
    )
    clock_warmup(1.2)

    # Cache weights by (N, fmt) to keep setup fast and deterministic
    weight_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}

    def get_weights(N: int, fmt: str) -> dict[str, torch.Tensor]:
        key = (N, fmt)
        if key not in weight_cache:
            # Clear old weights if switching (N, fmt) to save HBM
            weight_cache.clear()
            torch.npu.empty_cache()
            P = N * HEAD_DIM
            g = torch.Generator().manual_seed(2026 + N * 17 + (0 if fmt == "nz" else 1))
            rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=g) * sc).to(dt)
            weight_cache[key] = {
                "w_qkv": to_weight_fmt(rn((3 * P, H_DIM)), fmt),
                "w_fa": to_weight_fmt(rn((HEAD_DIM, H_DIM)), fmt),
                "w_fb": to_weight_fmt(rn((P, HEAD_DIM)), fmt),
                "w_beta": to_weight_fmt(rn((N, H_DIM)), fmt),
                "w_z": to_weight_fmt(rn((P, H_DIM)), fmt),
                "w_o": to_weight_fmt(rn((H_DIM, P)), fmt),
                "w_norm": rn((HEAD_DIM,), torch.float32, 0.2).to("npu").contiguous(),
                "conv_w": rn((4, 3 * P)).to("npu").contiguous(),
                "a_log": rn((N,), torch.float32, 0.1).to("npu").contiguous(),
                "dt_bias": rn((N, HEAD_DIM), torch.float32, 0.1).to("npu").contiguous(),
            }
        return weight_cache[key]

    results = []
    max_diff_all = 0.0

    for idx_c, c in enumerate(cases, 1):
        w = get_weights(c.N, c.fmt)
        P = c.N * HEAD_DIM
        rows = c.B * c.S
        ssm_dt = torch.bfloat16 if c.ssm_dtype == "bf16" else torch.float32

        g = torch.Generator().manual_seed(9000 + c.N * 131 + c.B * 19 + c.S * 7)
        rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=g) * sc).to(dt)

        hidden = rn((c.B, c.S, H_DIM)).to("npu").contiguous()
        ext_gate = rn((c.B, c.S, P)).to("npu").contiguous() if c.mode not in ("legacy_ext0", "schb_ext0") else None
        conv_st = rn((c.B + 2, c.S + 3, 3 * P)).to("npu").contiguous()
        conv_idx = (torch.arange(c.B, dtype=torch.int32) + 1).to("npu")

        iters = 20 if rows <= 128 else (16 if rows <= 256 else (10 if rows <= 512 else 6))

        if c.mode in ("legacy_ext0", "legacy_ext1"):
            rec_st = rn((rows + 1, c.N, HEAD_DIM, HEAD_DIM), ssm_dt, 0.002).to("npu").contiguous()
            ssm_idx = (torch.arange(rows, dtype=torch.int32) + 1).to("npu")
            acc = torch.ones((c.B,), dtype=torch.int32, device="npu")

            def call_fn():
                return op(
                    hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], w["w_z"],
                    w["w_norm"], w["w_o"], w["conv_w"], conv_st, rec_st,
                    conv_idx, ssm_idx, acc, acc, w["a_log"], w["dt_bias"],
                    SCALE, LOWER_BOUND, RMS_EPS,
                    output_gate=ext_gate,
                )

            extra = [rec_st, ssm_idx, acc]
        elif c.mode in ("schb_ext1", "schb_ext0"):
            temporal = rn((c.B + 2, c.N, HEAD_DIM, HEAD_DIM), ssm_dt, 0.002).to("npu").contiguous()
            interm = torch.zeros((c.B + 2, c.S, c.N, HEAD_DIM, HEAD_DIM), dtype=ssm_dt, device="npu")
            slot_idx = (torch.arange(c.B, dtype=torch.int32) + 1).to("npu")
            acc = torch.ones((c.B,), dtype=torch.int32, device="npu")

            def call_fn():
                return op(
                    hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], w["w_z"],
                    w["w_norm"], w["w_o"], w["conv_w"], conv_st, interm,
                    slot_idx, slot_idx, acc, acc, w["a_log"], w["dt_bias"],
                    SCALE, LOWER_BOUND, RMS_EPS,
                    output_gate=ext_gate, pad_slot_id=-1,
                    initial_state_source=temporal,
                    initial_state_indices=slot_idx,
                )

            extra = [temporal, interm, slot_idx, acc]
        else:
            # rep0 or rep4
            acc_val = 0 if c.mode == "rep0" else 4
            rec_st = rn((c.B + 2, c.N, HEAD_DIM, HEAD_DIM), ssm_dt, 0.002).to("npu").contiguous()
            rawv = rn((c.B + 2, c.N, L_RING, HEAD_DIM)).to("npu").contiguous()
            rawk = rn((c.B + 2, c.N, L_RING, HEAD_DIM)).to("npu").contiguous()
            gk = (-torch.rand((c.B + 2, c.N, L_RING, HEAD_DIM), generator=g)).to("npu").contiguous()
            beta = torch.rand((c.B + 2, c.N, L_RING), generator=g).to("npu").contiguous()
            slot_idx = torch.arange(0, c.B, dtype=torch.int32, device="npu")
            acc = torch.full((c.B,), acc_val, dtype=torch.int32, device="npu")

            def call_fn():
                return op(
                    hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                    w["w_norm"], w["w_o"], w["conv_w"], conv_st, rec_st,
                    slot_idx, slot_idx, acc, acc, w["a_log"], w["dt_bias"],
                    SCALE, LOWER_BOUND, RMS_EPS,
                    output_gate=ext_gate,
                    replayssm_rawv=rawv, replayssm_rawk=rawk,
                    replayssm_g=gk, replayssm_beta=beta, pad_slot_id=-1,
                )

            extra = [rec_st, rawv, rawk, gk, beta, slot_idx, acc]

        med_us, min_us, out_snap = time_graph_median(call_fn, warmup=warmup, iters=iters, rounds=rounds)
        diff = 0.0
        if save_ref:
            saved_refs[c.name] = out_snap
        if check_ref and c.name in ref_map:
            diff = float((out_snap.float() - ref_map[c.name].float()).abs().max().item())
            if diff > max_diff_all:
                max_diff_all = diff

        results.append({
            "name": c.name,
            "group": c.group,
            "N": c.N,
            "B": c.B,
            "S": c.S,
            "rows": rows,
            "fmt": c.fmt,
            "mode": c.mode,
            "ssm_dtype": c.ssm_dtype,
            "med_us": round(med_us, 3),
            "min_us": round(min_us, 3),
            "max_diff_vs_ref": diff,
        })
        print(
            f"[{idx_c:03d}/{len(cases):03d}] {c.name:<30s} | med={med_us:7.2f} us | min={min_us:7.2f} us | diff={diff:.2e}",
            flush=True,
        )

        del hidden, ext_gate, conv_st, conv_idx, extra, out_snap
        torch.npu.empty_cache()
        if cooldown > 0:
            time.sleep(cooldown)

    if save_ref:
        torch.save(saved_refs, save_ref)

    payload = {
        "suite": suite_name,
        "so": str(Path(so_path).resolve()),
        "device": torch.npu.get_device_name(0),
        "megakda_num_ai_cores": os.environ.get("MEGAKDA_NUM_AI_CORES", "auto"),
        "max_diff_all": max_diff_all,
        "results": results,
    }
    Path(out_json).write_text(json.dumps(payload, indent=2))
    print(f"Saved: {out_json} (max_diff_all={max_diff_all:.2e})", flush=True)


def compare_jsons(base_paths: list[str], cand_paths: list[str], out_csv: Optional[str]) -> None:
    def load_avg(paths: list[str]) -> tuple[list[dict], dict[str, float], dict[str, float]]:
        all_runs = [json.loads(Path(p).read_text())["results"] for p in paths]
        meta = all_runs[0]
        med_map: dict[str, float] = {}
        diff_map: dict[str, float] = {}
        for row in meta:
            k = row["name"]
            vals = []
            diffs = []
            for run in all_runs:
                for r in run:
                    if r["name"] == k:
                        vals.append(r["med_us"])
                        diffs.append(r.get("max_diff_vs_ref", 0.0))
                        break
            med_map[k] = statistics.median(vals)
            diff_map[k] = max(diffs)
        return meta, med_map, diff_map

    meta, b_map, _ = load_avg(base_paths)
    _, c_map, d_map = load_avg(cand_paths)

    rows_out = []
    ratios = []
    improved = 0
    regressed_gt1pct = []
    worst_pct = (-1e9, "")
    best_pct = (1e9, "")
    max_diff = 0.0

    print(f"{'Case':<30s} | {'Base(us)':>8s} | {'Cand(us)':>8s} | {'Δ(us)':>7s} | {'Δ(%)':>7s} | {'Diff':>8s}")
    print("-" * 82)
    for r in meta:
        k = r["name"]
        b = b_map[k]
        c = c_map[k]
        du = c - b
        dp = (c - b) / b * 100.0
        df = d_map.get(k, 0.0)
        if df > max_diff:
            max_diff = df
        ratios.append(b / c)
        if du < 0:
            improved += 1
        if dp > 1.0:
            regressed_gt1pct.append((k, b, c, du, dp))
        if dp > worst_pct[0]:
            worst_pct = (dp, k)
        if dp < best_pct[0]:
            best_pct = (dp, k)
        print(f"{k:<30s} | {b:8.2f} | {c:8.2f} | {du:+7.2f} | {dp:+6.2f}% | {df:8.2e}")
        rows_out.append({
            "name": k,
            "group": r["group"],
            "N": r["N"],
            "B": r["B"],
            "S": r["S"],
            "fmt": r["fmt"],
            "mode": r["mode"],
            "base_us": round(b, 3),
            "cand_us": round(c, 3),
            "delta_us": round(du, 3),
            "delta_pct": round(dp, 3),
            "max_diff": df,
        })

    gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    print("-" * 82)
    print(
        f"SUMMARY ({len(meta)} cases): geomean_speedup={gm:.4f}x | faster={improved}/{len(meta)} | "
        f"best={best_pct[0]:+.2f}% ({best_pct[1]}) | worst={worst_pct[0]:+.2f}% ({worst_pct[1]}) | "
        f"regressed(>1%)={len(regressed_gt1pct)} | max_diff={max_diff:.2e}"
    )
    if regressed_gt1pct:
        print("Cases regressed > +1.0%:")
        for k, b, c, du, dp in regressed_gt1pct:
            print(f"  - {k}: {b:.2f} -> {c:.2f} ({du:+.2f} us, {dp:+.2f}%)")

    # Group breakdown
    groups = []
    for r in rows_out:
        if r["group"] not in groups:
            groups.append(r["group"])
    print("\nGROUP SUMMARY:")
    for grp in groups:
        sub = [r for r in rows_out if r["group"] == grp]
        g_gm = math.exp(sum(math.log(r["base_us"] / r["cand_us"]) for r in sub) / len(sub))
        g_worst = max(sub, key=lambda x: x["delta_pct"])
        g_best = min(sub, key=lambda x: x["delta_pct"])
        print(
            f"  {grp:<18s} ({len(sub):2d} cases): geomean={g_gm:.4f}x | "
            f"best={g_best['delta_pct']:+6.2f}% ({g_best['delta_us']:+6.2f}us) | "
            f"worst={g_worst['delta_pct']:+6.2f}% ({g_worst['delta_us']:+6.2f}us, {g_worst['name']})"
        )

    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f"Saved CSV: {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=str, default=None)
    ap.add_argument("--suite", choices=["tp18", "edge", "aic28"], default="tp18")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--save-ref", type=str, default=None)
    ap.add_argument("--check-ref", type=str, default=None)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--cooldown", type=float, default=0.04)
    ap.add_argument("--compare-base", nargs="+", default=None)
    ap.add_argument("--compare-cand", nargs="+", default=None)
    ap.add_argument("--out-csv", type=str, default=None)
    args = ap.parse_args()

    if args.compare_base and args.compare_cand:
        compare_jsons(args.compare_base, args.compare_cand, args.out_csv)
        return

    if not args.so or not args.out_json:
        ap.error("--so and --out-json are required unless --compare-base/--compare-cand are used.")
    run_suite(
        args.so, args.suite, args.out_json, args.save_ref, args.check_ref,
        rounds=args.rounds, warmup=args.warmup, cooldown=args.cooldown,
    )


if __name__ == "__main__":
    main()
