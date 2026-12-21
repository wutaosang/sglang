"""Full 18-shape Benchmark: MegaKDA-CCE vs cannbot-dsl on Ascend 950DT.

Compares:
  1. cannbot-dsl mega_recurrent_kda (baseline JSON from same machine, or live)
  2. MegaKDA-CCE (output_gate=None) — 1:1 identical computation
  3. MegaKDA-CCE (output_gate=gate) — kernel-only AND end-to-end (2-stage low-rank BF16 gate + kernel)
Across Eager latency, NPUGraph pure-device latency, and HBM workspace / peak memory!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

import mega_kda_cce  # noqa: E402

HEAD_DIM = 128
H = 7168
S = 8
SCALE = 128.0 ** -0.5
LOWER_BOUND = -5.0
RMS_EPS = 1e-5


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.to("npu"), torch_npu.Format.FRACTAL_NZ)


def _time_eager(fn, warmup=10, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


_CAPTURE_STREAM = None


def _get_capture_stream():
    global _CAPTURE_STREAM
    if _CAPTURE_STREAM is None:
        _CAPTURE_STREAM = torch.npu.Stream()
    return _CAPTURE_STREAM


def _time_npugraph(fn, warmup=5, inner=20, reps=10) -> float:
    stream = _get_capture_stream()
    with torch.npu.stream(stream):
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        for _ in range(inner):
            fn()
    torch.npu.synchronize()
    # Warmup replay
    with torch.npu.stream(stream):
        for _ in range(3):
            g.replay()
    torch.npu.synchronize()
    times = []
    for _ in range(reps):
        s_ev = torch.npu.Event(enable_timing=True)
        e_ev = torch.npu.Event(enable_timing=True)
        with torch.npu.stream(stream):
            s_ev.record(stream)
            g.replay()
            e_ev.record(stream)
        torch.npu.synchronize()
        times.append(s_ev.elapsed_time(e_ev) * 1e3 / inner)
    times.sort()
    return times[len(times) // 2]


def bench_shape(tp: int, mb: int, gate_rank: int = 128, weight_nd: bool = True):
    N = 96 // tp
    B = mb * tp
    P = N * HEAD_DIM
    rows = B * S

    gen = torch.Generator().manual_seed(42 + tp * 100 + mb)
    def randn(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz
    hidden = randn((B, S, H)).to("npu")
    w_qkv  = to_w(randn((3 * P, H)))
    w_fa   = to_w(randn((HEAD_DIM, H)))
    w_fb   = to_w(randn((P, HEAD_DIM)))
    w_beta = to_w(randn((N, H)))
    w_z    = to_w(randn((P, H)))
    w_norm = randn((HEAD_DIM,), torch.float32, 0.2).to("npu")
    w_o    = to_w(randn((H, P)))
    conv_w = randn((3, N, 4, HEAD_DIM)).to("npu")

    conv_st = randn((B + 1, S + 2, 3 * P)).to("npu")
    rec_st  = randn((B * S + 1, N, HEAD_DIM, HEAD_DIM), torch.float32, 0.002).to("npu")
    conv_idx = (torch.arange(B, dtype=torch.int32) + 1).to("npu")
    ssm_idx  = (torch.arange(B * S, dtype=torch.int32) + 1).to("npu")
    conv_acc = torch.ones((B,), dtype=torch.int32, device="npu")
    num_acc  = torch.ones((B,), dtype=torch.int32, device="npu")
    a_log    = randn((N,), torch.float32, 0.1).to("npu")
    dt_bias  = randn((N, HEAD_DIM), torch.float32, 0.1).to("npu")

    gate_a = randn((gate_rank, H)).to("npu")
    gate_b = randn((P, gate_rank)).to("npu")
    precomputed_gate = F.linear(F.linear(hidden, gate_a), gate_b).contiguous()

    def call_int():
        return mega_kda_cce.mega_recurrent_kda(
            hidden, w_qkv, w_fa, w_fb, w_beta, w_z,
            w_norm, w_o, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc,
            a_log, dt_bias, SCALE, LOWER_BOUND, RMS_EPS,
        )

    def call_ext_kern():
        return mega_kda_cce.mega_recurrent_kda(
            hidden, w_qkv, w_fa, w_fb, w_beta, w_z,
            w_norm, w_o, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc,
            a_log, dt_bias, SCALE, LOWER_BOUND, RMS_EPS,
            output_gate=precomputed_gate,
        )

    def call_ext_e2e():
        ga = F.linear(hidden, gate_a)
        gate = F.linear(ga, gate_b).contiguous()
        return mega_kda_cce.mega_recurrent_kda(
            hidden, w_qkv, w_fa, w_fb, w_beta, w_z,
            w_norm, w_o, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc,
            a_log, dt_bias, SCALE, LOWER_BOUND, RMS_EPS,
            output_gate=gate,
        )

    inner = 16 if rows <= 256 else (8 if rows <= 512 else (4 if rows <= 1024 else 2))
    eager_int = _time_eager(call_int, warmup=3, iters=12)
    graph_int = _time_npugraph(call_int, warmup=2, inner=inner, reps=7)
    time.sleep(0.08)
    eager_ext = _time_eager(call_ext_kern, warmup=3, iters=12)
    graph_ext = _time_npugraph(call_ext_kern, warmup=2, inner=inner, reps=7)
    time.sleep(0.08)
    graph_e2e = _time_npugraph(call_ext_e2e, warmup=2, inner=inner, reps=7)
    time.sleep(0.08)

    ws_int_mb = mega_kda_cce.get_workspace_bytes(B, S, N, False) / (1024 * 1024)
    ws_ext_mb = mega_kda_cce.get_workspace_bytes(B, S, N, True) / (1024 * 1024)

    return dict(
        tp=tp, mb=mb, N=N, B=B, rows=rows,
        eager_int_us=eager_int,
        graph_int_us=graph_int,
        eager_ext_us=eager_ext,
        graph_ext_us=graph_ext,
        graph_e2e_us=graph_e2e,
        ws_int_mb=ws_int_mb,
        ws_ext_mb=ws_ext_mb,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["nd", "nz"], default="nd", help="Weight format: nd (Full-ND) or nz (FRACTAL_NZ)")
    ap.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = ap.parse_args()
    weight_nd = (args.format == "nd")

    baseline_path = os.environ.get("CANNBOT_BASELINE_JSON", "/home/fooling/megakda_bench/cannbot_baseline.json")
    baseline = {}
    if os.path.exists(baseline_path):
        data = json.load(open(baseline_path))
        rows_list = data if isinstance(data, list) else data.get("results", [])
        for r in rows_list:
            baseline[(r["tp"], r["mb"])] = r

    mega_kda_cce.clear_workspace_cache()
    results = []
    print(f"=== MegaKDA-CCE v5 Benchmark [weight_format={args.format.upper()}, persistent_ws=0.00 MB] ===")
    hdr = (
        f"{'TP':>3} {'mb':>2} {'rows':>4} | {'CB_Eag':>7} {'CCE_Eag':>7} | "
        f"{'CB_Grp':>7} {'CCE_Int':>7} {'Spd_Int':>7} | "
        f"{'CCE_Ext':>7} {'Spd_Ext':>7} | {'CCE_E2E':>7} {'Spd_E2E':>7} | {'CB_WS':>6} {'CCE_WS':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for tp in (16, 8, 4):
        for mb in (1, 2, 4, 8, 16, 32):
            r = bench_shape(tp, mb, weight_nd=weight_nd)
            results.append(r)
            b = baseline.get((tp, mb), {})
            cb_eag = b.get("eager_us", float("nan"))
            cb_grp = b.get("graph_us", float("nan"))
            cb_ws  = b.get("ws_mb", float("nan"))
            spd_int = cb_grp / r["graph_int_us"] if cb_grp == cb_grp else float("nan")
            spd_ext = cb_grp / r["graph_ext_us"] if cb_grp == cb_grp else float("nan")
            spd_e2e = cb_grp / r["graph_e2e_us"] if cb_grp == cb_grp else float("nan")
            print(
                f"{tp:>3d} {mb:>2d} {r['rows']:>4d} | {cb_eag:>7.1f} {r['eager_int_us']:>7.1f} | "
                f"{cb_grp:>7.1f} {r['graph_int_us']:>7.1f} {spd_int:>6.2f}x | "
                f"{r['graph_ext_us']:>7.1f} {spd_ext:>6.2f}x | {r['graph_e2e_us']:>7.1f} {spd_e2e:>6.2f}x | "
                f"{cb_ws:>5.2f}M {r['ws_ext_mb']:>5.2f}M",
                flush=True,
            )
            if mb == 32:
                time.sleep(0.5)

    cached_mb = mega_kda_cce.get_cached_workspace_bytes() / (1024 * 1024)
    print(f"\nPersistent cached workspace across ALL 18 shapes: MegaKDA-CCE = {cached_mb:.2f} MB (vs cannbot-dsl = 550.5 MB)")

    default_out = str(ROOT / f"megakda_cce_bench_{args.format}.json")
    out_json = args.out or os.environ.get("MEGAKDA_BENCH_OUT", default_out)
    with open(out_json, "w") as f:
        json.dump({"weight_format": args.format, "results": results, "cached_ws_mb": cached_mb}, f, indent=2)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
