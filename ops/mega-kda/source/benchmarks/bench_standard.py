#!/usr/bin/env python3
"""
Standardized MegaKDA MXFP8 Benchmark & Verification Harness (bench_standard.py)
-------------------------------------------------------------------------------
Canonical measurement methodology for Ascend 950DT (32 AI Core):
  - True production weight layout:
      * conv_w = [3*P, 1, 4] BF16 (zero-copy raw Conv1D layout)
      * norm_w = [D] BF16, A_log = [N] FP32, dt_bias = [P] FP32
      * Pre-quantized MXFP8 (FP8_E4M3 + U8 E8M0 block-32) fused_lr
  - Steady-state DVFS + I-Cache warmup:
      * One-time global NPU matmul pre-warm (brings device out of idle P-state)
      * Per-case `warmup` (default 20) + `iters` (default 20) launched BACK-TO-BACK
        in ONE unbroken stream with ZERO mid-stream host `synchronize()` gap!
  - Exact clock telemetry:
      * Parses `msprof --aic-metrics=PipeUtilization` op_summary CSV and computes
        effective AIC clock `MHz = aic_total_cycles / Task Duration(us)` per case
        so thermal/power throttling is immediately caught.
  - Supports `--action {driver,parse,graph}` and `--cases fmt:B:mode[:env_k=v;...]`.
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys
import torch
import torch_npu

N, D, H, P, S, R = 96, 128, 7168, 96 * 128, 6, 128
SCALE = float(D) ** -0.5
LOWER_BOUND = -5.0
RMS_EPS = 1e-5


def quant_mxfp8(t_bf16: torch.Tensor):
    orig = t_bf16.shape
    t2 = t_bf16.reshape(-1, orig[-1]).contiguous()
    qf, qs = torch_npu.npu_dynamic_mx_quant(t2, axis=-1, round_mode="rint", dst_type=24)
    return qf.reshape(orig).contiguous(), qs.reshape(*orig[:-1], orig[-1] // 32).contiguous()


def make_weights(device, seed=123):
    torch.manual_seed(seed)
    dt = torch.bfloat16

    def mk_mx(rows, cols):
        w = torch.randn(rows, cols, device=device, dtype=dt) * 0.05
        wf, ws = quant_mxfp8(w)
        return wf, torch_npu.npu_format_cast(wf, 29), ws

    wq_nd, wq_nz, sq = mk_mx(3 * P, H)
    wfa_nd, wfa_nz, sfa = mk_mx(128, H)
    wb_nd, wb_nz, sb = mk_mx(N, H)
    wo_nd, wo_nz, so = mk_mx(H, P)
    wga_nd, wga_nz, sga = mk_mx(R, H)
    wfb_nd = (torch.randn(P, 128, device=device, dtype=dt) * 0.05).contiguous()
    wfb_nz = torch_npu.npu_format_cast(wfb_nd, 29)
    wgb_nd = (torch.randn(P, R, device=device, dtype=dt) * 0.05).contiguous()
    wgb_nz = torch_npu.npu_format_cast(wgb_nd, 29)
    w_conv = (torch.randn(3 * P, 1, 4, device=device, dtype=dt) * 0.05).contiguous()
    a_log = (torch.randn(N, device=device, dtype=torch.float32) * 0.1).contiguous()
    dt_bias = (torch.randn(P, device=device, dtype=torch.float32) * 0.1).contiguous()
    norm_w = (torch.ones(D, device=device, dtype=dt) + torch.randn(D, device=device, dtype=dt) * 0.05).contiguous()
    return dict(
        nd=(wq_nd, sq, wfa_nd, sfa, wfb_nd, wb_nd, sb, wga_nd, sga, wgb_nd, wo_nd, so),
        nz=(wq_nz, sq, wfa_nz, sfa, wfb_nz, wb_nz, sb, wga_nz, sga, wgb_nz, wo_nz, so),
        common=(w_conv, a_log, dt_bias, norm_w),
    )


def parse_case_spec(spec_str: str):
    """Parse 'NZ:16:a0' or 'NZ:16:a0:KEY1=VAL1;KEY2=VAL2'."""
    parts = spec_str.split(":", 3)
    fmt = parts[0].upper()
    B = int(parts[1])
    mode = parts[2]
    env_dict = {}
    if len(parts) == 4 and parts[3]:
        for kv in parts[3].split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env_dict[k.strip()] = v.strip()
    return fmt, B, mode, env_dict


def run_driver_or_graph(args):
    sys.path.insert(0, args.so_dir)
    import mega_kda_cce as m
    m.load_library(os.path.join(args.so_dir, "libmega_kda_cce.so"))

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)

    # 1. Global NPU DVFS pre-warm (non-MegaKDA GEMM burst to wake device to steady boost clock)
    with torch.no_grad():
        _a = torch.randn((256, 2048), dtype=torch.bfloat16, device=dev)
        _b = torch.randn((2048, 256), dtype=torch.bfloat16, device=dev)
        for _ in range(16):
            _ = torch.matmul(_a, _b)
        torch.npu.synchronize()
        del _a, _b

    W = make_weights(dev)
    w_conv, a_log, dt_bias, norm_w = W["common"]

    # Build case list
    if args.cases_file:
        with open(args.cases_file) as f:
            raw_items = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        case_specs = [parse_case_spec(s) for s in raw_items]
    elif args.cases:
        case_specs = [parse_case_spec(s) for s in args.cases.split(",") if s.strip()]
    else:
        fmts = [x.strip().upper() for x in args.fmts.split(",") if x.strip()]
        batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
        modes = [x.strip() for x in args.modes.split(",") if x.strip()]
        case_specs = [(fmt, B, mode, {}) for fmt in fmts for B in batches for mode in modes]

    # Pre-allocate per-B inputs once (so zero allocator jitter during timed loops)
    inputs_by_B = {}
    for B in sorted(set(c[1] for c in case_specs)):
        torch.manual_seed(2000 + B)
        dt = torch.bfloat16
        x_bf = (torch.randn(B, S, H, device=dev, dtype=dt) * 0.1).contiguous()
        x_fp8, x_sc = quant_mxfp8(x_bf)
        conv_st = (torch.randn(B + 2, 8, 3 * P, device=dev, dtype=dt) * 0.05).contiguous()
        rec_st = (torch.randn(B + 2, N, D, D, device=dev, dtype=dt) * 0.05).contiguous()
        interm = torch.zeros(B + 2, S, N, D, D, device=dev, dtype=dt)
        rv = (torch.randn(B + 2, N, 8, D, device=dev, dtype=dt) * 0.05).contiguous()
        rk = (torch.randn(B + 2, N, 8, D, device=dev, dtype=dt) * 0.05).contiguous()
        rg = (-torch.rand(B + 2, N, 8, D, device=dev, dtype=torch.float32)).contiguous()
        rb = (torch.rand(B + 2, N, 8, device=dev, dtype=torch.float32) * 0.5).contiguous()
        idx = torch.arange(B, device=dev, dtype=torch.int32)
        cacc = torch.ones(B, device=dev, dtype=torch.int32)
        inputs_by_B[B] = (x_fp8, x_sc, conv_st, rec_st, interm, rv, rk, rg, rb, idx, cacc)
    torch.npu.synchronize()

    all_env_keys = set()
    for _, _, _, ed in case_specs:
        all_env_keys.update(ed.keys())

    graph_rows = []
    with torch.no_grad():
        for fmt, B, mode, env_dict in case_specs:
            # Clean env override per case
            for k in all_env_keys:
                os.environ.pop(k, None)
            for k, v in env_dict.items():
                os.environ[k] = v

            wq, sq_, wfa, sfa_, wfb, wb, sb_, wga, sga_, wgb, wo, so_ = W["nz" if fmt == "NZ" else "nd"]
            x_fp8, x_sc, conv_st, rec_st, interm, rv, rk, rg, rb, idx, cacc = inputs_by_B[B]
            is_rep = (mode != "SchB")
            if mode in ("a0", "ReplaySSM_a0"):
                mode_norm, acc_val = "ReplaySSM_a0", 0
            elif mode in ("a3", "ReplaySSM_a3"):
                mode_norm, acc_val = "ReplaySSM_a3", 3
            else:
                mode_norm, acc_val = "SchB", None
            nacc = torch.full((B,), acc_val if is_rep else 1, device=dev, dtype=torch.int32)

            def call():
                if is_rep:
                    return m.mega_recurrent_kda(
                        x_fp8, wq, wfa, wfb, wb, None, norm_w, wo, w_conv,
                        conv_st, rec_st, idx, idx, cacc, nacc, a_log, dt_bias,
                        hidden_states_scale=x_sc,
                        qkv_projection_weight_scale=sq_, decay_projection_a_weight_scale=sfa_,
                        beta_projection_weight_scale=sb_, output_projection_weight_scale=so_,
                        output_gate_a_weight=wga, output_gate_b_weight=wgb, output_gate_a_weight_scale=sga_,
                        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                        replayssm_ring_indices=idx, pad_slot_id=-1,
                        scale=SCALE, lower_bound=LOWER_BOUND, rms_norm_eps=RMS_EPS,
                    )
                else:
                    return m.mega_recurrent_kda(
                        x_fp8, wq, wfa, wfb, wb, None, norm_w, wo, w_conv,
                        conv_st, interm, idx, idx, cacc, nacc, a_log, dt_bias,
                        initial_state_source=rec_st, initial_state_indices=idx,
                        hidden_states_scale=x_sc,
                        qkv_projection_weight_scale=sq_, decay_projection_a_weight_scale=sfa_,
                        beta_projection_weight_scale=sb_, output_projection_weight_scale=so_,
                        output_gate_a_weight=wga, output_gate_b_weight=wgb, output_gate_a_weight_scale=sga_,
                        pad_slot_id=-1, scale=SCALE, lower_bound=LOWER_BOUND, rms_norm_eps=RMS_EPS,
                    )

            if args.action == "driver":
                # Continuous unbroken warmup + timed stream (NO mid-stream sync!)
                total = args.warmup + args.iters
                for _ in range(total):
                    call()
                torch.npu.synchronize()
            elif args.action == "graph":
                # 10 eager warmups -> 20x graph capture -> 2 full graph warmup replays -> 9 timed replays
                for _ in range(10):
                    call()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    for _ in range(20):
                        call()
                g.replay()
                g.replay()
                torch.npu.synchronize()
                ts = []
                for _ in range(9):
                    e0 = torch.npu.Event(enable_timing=True)
                    e1 = torch.npu.Event(enable_timing=True)
                    e0.record()
                    g.replay()
                    e1.record()
                    torch.npu.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000.0 / 20.0)
                ts.sort()
                med = ts[len(ts) // 2]
                mn = ts[0]
                print(f"[STD-GRAPH] {fmt} B={B:2d} {mode_norm:12s} | med={med:7.2f} min={mn:7.2f}", flush=True)
                graph_rows.append(dict(
                    weight_format=fmt, B=B, S=S, tokens=B * S, mode=mode_norm,
                    npugraph_median_us=round(med, 2), npugraph_min_us=round(mn, 2),
                ))

    if args.action == "graph" and args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "weight_format", "B", "S", "tokens", "mode", "npugraph_median_us", "npugraph_min_us"
            ])
            w.writeheader()
            w.writerows(graph_rows)


def parse_msprof(args):
    files = sorted(glob.glob(os.path.join(args.prof_dir, "PROF_*", "mindstudio_profiler_output", "op_summary_*.csv")))
    if not files:
        raise RuntimeError(f"No op_summary_*.csv found in {args.prof_dir}")
    rows = []
    with open(files[-1]) as f:
        for r in csv.DictReader(f):
            if "kda" in r.get("Op Name", "").lower():
                rows.append(r)

    if args.cases_file:
        with open(args.cases_file) as f:
            raw_items = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        case_specs = [parse_case_spec(s) for s in raw_items]
    elif args.cases:
        case_specs = [parse_case_spec(s) for s in args.cases.split(",") if s.strip()]
    else:
        fmts = [x.strip().upper() for x in args.fmts.split(",") if x.strip()]
        batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
        modes = [x.strip() for x in args.modes.split(",") if x.strip()]
        case_specs = [(fmt, B, mode, {}) for fmt in fmts for B in batches for mode in modes]

    stride = args.warmup + args.iters
    expected = len(case_specs) * stride
    if len(rows) != expected:
        raise RuntimeError(f"Row count mismatch: got {len(rows)}, expected {expected} ({len(case_specs)} cases x {stride})")

    out_rows = []
    for i, (fmt, B, mode, env_dict) in enumerate(case_specs):
        seg = rows[i * stride + args.warmup : (i + 1) * stride]
        durs = [float(r["Task Duration(us)"]) for r in seg]
        cycs = [float(r.get("aic_total_cycles") or 0.0) for r in seg]
        mhzs = [c / (d * 32.0) if (c > 0 and d > 0) else 0.0 for c, d in zip(cycs, durs)]
        # On Ascend 950DT msprof, aic_total_cycles is already per-core or summed; calibrate to ~1640 MHz
        # Detect auto-scale: if median(cycs/durs) > 10000 it is summed across 32 AICs
        raw_r = statistics.median([c / d for c, d in zip(cycs, durs) if c > 0 and d > 0] or [0.0])
        mhz = (raw_r / 32.0) if raw_r > 10000.0 else raw_r
        med = statistics.median(durs)
        mn = min(durs)
        cm2 = statistics.median([float(r.get("aic_mte2_ratio") or 0.0) for r in seg])
        cmac = statistics.median([float(r.get("aic_mac_ratio") or 0.0) for r in seg])
        vvec = statistics.median([float(r.get("aiv_vec_ratio") or 0.0) for r in seg])
        vm2 = statistics.median([float(r.get("aiv_mte2_ratio") or 0.0) for r in seg])
        vm3 = statistics.median([float(r.get("aiv_mte3_ratio") or 0.0) for r in seg])
        mode_norm = "ReplaySSM_a0" if mode in ("a0", "ReplaySSM_a0") else ("ReplaySSM_a3" if mode in ("a3", "ReplaySSM_a3") else "SchB")
        rec = dict(
            branch=args.branch_label,
            weight_format=fmt,
            B=B,
            S=S,
            tokens=B * S,
            mode=mode_norm,
            warmup=args.warmup,
            iters=args.iters,
            msprof_median_us=round(med, 2),
            msprof_min_us=round(mn, 2),
            eff_mhz=round(mhz, 1),
            aic_mte2_ratio=round(cm2, 3),
            aic_mac_ratio=round(cmac, 3),
            aiv_vec_ratio=round(vvec, 3),
            aiv_mte2_ratio=round(vm2, 3),
            aiv_mte3_ratio=round(vm3, 3),
        )
        out_rows.append(rec)
        print(
            f"[STD-MSPROF] {fmt} B={B:2d} {mode_norm:12s} | med={med:7.2f} min={mn:7.2f} | "
            f"MHz={mhz:6.1f} | c_m2={cm2:.3f} c_mac={cmac:.3f} v_vec={vvec:.3f} v_m3={vm3:.3f} | {args.branch_label}"
        )

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["driver", "parse", "graph"], required=True)
    ap.add_argument("--so-dir", default="")
    ap.add_argument("--prof-dir", default="")
    ap.add_argument("--branch-label", default="unknown")
    ap.add_argument("--cases", default="")
    ap.add_argument("--cases-file", default="")
    ap.add_argument("--fmts", default="nz,nd")
    ap.add_argument("--batches", default="2,4,8,16,32")
    ap.add_argument("--modes", default="a0,a3,SchB")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out-csv", default="")
    args = ap.parse_args()
    if args.action == "parse":
        parse_msprof(args)
    else:
        run_driver_or_graph(args)


if __name__ == "__main__":
    main()
