"""Full 18-Shape Ascend 950DT Benchmark: MegaKDA-CCE v5-ReplaySSM vs v5 Snapshot-All vs cannbot-dsl.

Measures real NPUGraph steady-state latency (Full-ND & FRACTAL_NZ, with 2-stage low-rank output_gate):
  1. Fused Lazy ReplaySSM (acc=0, Verify-Only / Round 0)
  2. Fused Lazy ReplaySSM (acc=4, typical ~50% MTP accept rate — 1x 64 KB commit + 4 replay + 8 verify)
  3. Fused Lazy ReplaySSM (acc=8, worst-case 100% accept rate — 1x 64 KB commit + 8 replay + 8 verify)
  4. Fused Lazy ReplaySSM E2E (2-stage BF16 gate + MegaKDA Lazy ReplaySSM acc=4)
  5. Standalone commit_kda_replayssm (per-layer cost when flushing 1 or all 69 KDA layers)
  6. Comparison vs MegaKDA v5 Snapshot-All (ND) and cannbot-dsl (FRACTAL_NZ).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import mega_kda_cce

H_DIM = 7168
S_LEN = 8
L_RING = 8
HEAD_DIM = 128
GATE_RANK = 128


def _bench_graph(fn, warmup: int = 8, iters: int = 30) -> float:
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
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
        elapsed_ms = ev0.elapsed_time(ev1)
    del g, out
    return (elapsed_ms * 1000.0) / iters


def _to_weight(t: torch.Tensor, fmt: str) -> torch.Tensor:
    t = t.to("npu").contiguous()
    if fmt == "nz":
        return torch_npu.npu_format_cast(t, torch_npu.Format.FRACTAL_NZ)
    return t


def run_benchmark(weight_fmt: str = "nd", out_json: str | None = None):
    cb_path = ROOT / "benchmarks" / "cannbot_baseline.json"
    v5_path = ROOT / "benchmarks" / f"megakda_cce_bench_{weight_fmt}.json"
    cb_map = {(r["tp"], r["mb"]): r for r in json.loads(cb_path.read_text())}
    v5_map = {(r["tp"], r["mb"]): r for r in json.loads(v5_path.read_text())["results"]}

    print(f"=== MegaKDA-CCE v5-ReplaySSM 18-Shape Benchmark (weights={weight_fmt.upper()}, S={S_LEN}, L={L_RING}) ===")
    print(f"    Device: {torch.npu.get_device_name(0)}")
    hdr = (
        f"{'Shape':<10s} | {'CB(NZ)':>7s} | {'v5-Snap':>7s} | "
        f"{'Rep(a=0)':>8s} | {'Rep(a=4)':>8s} | {'Rep(a=8)':>8s} | {'RepE2E(4)':>9s} | "
        f"{'vs CB':>6s} | {'vs v5':>6s} | {'Commit1L':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Warm up NPU runtime / ACL once before timing TP16-mb1
    _w = torch.randn((16, 128), dtype=torch.bfloat16, device="npu")
    _ = torch.matmul(_w, _w.t())
    torch.npu.synchronize()
    del _w

    results = []
    for tp, N, b_unit in ((16, 6, 16), (8, 12, 8), (4, 24, 4)):
        P = N * HEAD_DIM
        gen = torch.Generator().manual_seed(1000 + tp)
        rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt)
        w_qkv  = _to_weight(rn((3 * P, H_DIM)), weight_fmt)
        w_fa   = _to_weight(rn((HEAD_DIM, H_DIM)), weight_fmt)
        w_fb   = _to_weight(rn((P, HEAD_DIM)), weight_fmt)
        w_beta = _to_weight(rn((N, H_DIM)), weight_fmt)
        w_o    = _to_weight(rn((H_DIM, P)), weight_fmt)
        w_norm = rn((HEAD_DIM,), torch.float32, 0.2).to("npu").contiguous()
        conv_w = rn((4, 3 * P)).to("npu").contiguous()
        a_log  = rn((N,), torch.float32, 0.1).to("npu").contiguous()
        dt_b   = rn((N, HEAD_DIM), torch.float32, 0.1).to("npu").contiguous()
        gate_a = rn((GATE_RANK, H_DIM)).to("npu").contiguous()
        gate_b = rn((P, GATE_RANK)).to("npu").contiguous()

        for mb in (1, 2, 4, 8, 16, 32):
            B = b_unit * mb
            rows = B * S_LEN
            hidden = rn((B, S_LEN, H_DIM)).to("npu").contiguous()
            ext_gate = rn((B, S_LEN, P)).to("npu").contiguous()
            conv_st = rn((B + 2, S_LEN + 3, 3 * P)).to("npu").contiguous()
            rec_st  = rn((B + 2, N, HEAD_DIM, HEAD_DIM), torch.float32, 0.002).to("npu").contiguous()
            rawv = rn((B + 2, N, L_RING, HEAD_DIM)).to("npu").contiguous()
            rawk = rn((B + 2, N, L_RING, HEAD_DIM)).to("npu").contiguous()
            gk   = (-torch.rand((B + 2, N, L_RING, HEAD_DIM), generator=gen)).to("npu").contiguous()
            beta = torch.rand((B + 2, N, L_RING), generator=gen).to("npu").contiguous()

            idx = torch.arange(0, B, dtype=torch.int32, device="npu")
            acc0 = torch.zeros((B,), dtype=torch.int32, device="npu")
            acc4 = torch.full((B,), 4, dtype=torch.int32, device="npu")
            acc8 = torch.full((B,), 8, dtype=torch.int32, device="npu")

            scale = 128.0 ** -0.5
            iters = 40 if mb <= 8 else 25

            def run_acc(acc_t):
                return mega_kda_cce.mega_recurrent_kda(
                    hidden, w_qkv, w_fa, w_fb, w_beta, None,
                    w_norm, w_o, conv_w, conv_st, rec_st,
                    idx, idx, acc_t, acc_t, a_log, dt_b, scale, -5.0, 1e-5,
                    output_gate=ext_gate,
                    replayssm_rawv=rawv, replayssm_rawk=rawk,
                    replayssm_g=gk, replayssm_beta=beta, pad_slot_id=-1,
                )

            def run_e2e():
                ga = F.linear(hidden, gate_a)
                g = F.linear(ga, gate_b).contiguous()
                return mega_kda_cce.mega_recurrent_kda(
                    hidden, w_qkv, w_fa, w_fb, w_beta, None,
                    w_norm, w_o, conv_w, conv_st, rec_st,
                    idx, idx, acc4, acc4, a_log, dt_b, scale, -5.0, 1e-5,
                    output_gate=g,
                    replayssm_rawv=rawv, replayssm_rawk=rawk,
                    replayssm_g=gk, replayssm_beta=beta, pad_slot_id=-1,
                )

            def run_commit():
                mega_kda_cce.commit_kda_replayssm(
                    rec_st, rawv, rawk, gk, beta, idx, acc4, null_block_id=-1
                )
                return rec_st

            t_a0  = _bench_graph(lambda: run_acc(acc0), iters=iters)
            t_a4  = _bench_graph(lambda: run_acc(acc4), iters=iters)
            t_a8  = _bench_graph(lambda: run_acc(acc8), iters=iters)
            t_e2e = _bench_graph(run_e2e, iters=iters)
            t_cmt = _bench_graph(run_commit, iters=iters)

            cb_us = cb_map[(tp, mb)]["graph_us"]
            v5_us = v5_map[(tp, mb)]["graph_ext_us"]
            spd_cb = cb_us / t_a4
            spd_v5 = v5_us / t_a4
            lbl = f"TP{tp}-mb{mb}"
            print(
                f"{lbl:<10s} | {cb_us:7.1f} | {v5_us:7.1f} | "
                f"{t_a0:8.1f} | {t_a4:8.1f} | {t_a8:8.1f} | {t_e2e:9.1f} | "
                f"{spd_cb:5.2f}x | {spd_v5:5.2f}x | {t_cmt:8.1f}"
            )
            results.append({
                "tp": tp, "mb": mb, "N": N, "B": B, "rows": rows,
                "cb_graph_us": cb_us, "v5_snap_ext_us": v5_us,
                "replay_acc0_us": t_a0, "replay_acc4_us": t_a4,
                "replay_acc8_us": t_a8, "replay_e2e_acc4_us": t_e2e,
                "commit_1layer_acc4_us": t_cmt,
                "spd_vs_cb_acc4": spd_cb, "spd_vs_v5_acc4": spd_v5,
                "spd_vs_cb_e2e": cb_us / t_e2e,
            })

            del hidden, ext_gate, conv_st, rec_st, rawv, rawk, gk, beta
            torch.npu.empty_cache()
            if mb == 32:
                time.sleep(0.5)

    def gm(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs))

    print("-" * len(hdr))
    print(
        f"GEOMEAN (18 shapes, {weight_fmt.upper()}): "
        f"acc=0 vs CB={gm([r['cb_graph_us']/r['replay_acc0_us'] for r in results]):.2f}x, "
        f"acc=4 vs CB={gm([r['spd_vs_cb_acc4'] for r in results]):.2f}x (vs v5={gm([r['spd_vs_v5_acc4'] for r in results]):.2f}x), "
        f"acc=8 vs CB={gm([r['cb_graph_us']/r['replay_acc8_us'] for r in results]):.2f}x, "
        f"E2E(acc=4) vs CB={gm([r['spd_vs_cb_e2e'] for r in results]):.2f}x"
    )
    if out_json:
        Path(out_json).write_text(json.dumps({"weight_format": weight_fmt, "results": results}, indent=2))
        print(f"Saved: {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight-format", choices=["nd", "nz"], default="nd")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()
    run_benchmark(args.weight_format, args.out_json)
