#!/usr/bin/env python3
"""目标机器 Q 路径三种实现独立批次计时（不覆盖原始实验脚本）。"""
import argparse
import csv
import json
import os
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401

parser = argparse.ArgumentParser()
parser.add_argument("--so12", default="/mnt/share/user/glm_csa_q_prolog/libglm_csa_q_prolog_cce.so")
parser.add_argument("--so7", default="/mnt/share/user/pre_compress_unit_norm/libpre_compress_unit_norm_cce.so")
parser.add_argument("--out", required=True)
parser.add_argument("--batch", type=int, default=20)
parser.add_argument("--batches", type=int, default=15)
args = parser.parse_args()

os.environ["SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO"] = args.so7
os.environ["SGLANG_GLM_CSA_Q_PROLOG_SO"] = args.so12
os.environ["SGLANG_GLM_USE_GLM_CSA_Q_PROLOG"] = "1"
sys.path.insert(0, "/root/work")
import glm_csa_q_prolog_ops as ops
import pre_compress_unit_norm as p7

torch.npu.set_device(0)
dev = torch.device("npu:0")
R, K, D, EPS = 1536, 7168, 512, 1e-5
KW = dict(output_dtype=torch.bfloat16, scale_dtype=torch_npu.float8_e8m0fnu,
          pertoken_scale_dtype=torch_npu.float8_e8m0fnu, group_sizes=[1, 1, 32])


def make_w(n, k, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn((n, k), generator=g, dtype=torch.float32) * 0.1).to(
        dtype=torch.bfloat16, device=dev)
    fp8, sf = torch_npu.npu_dynamic_mx_quant(w, dst_type=torch.float8_e4m3fn)
    return fp8.transpose(0, 1), sf.transpose(0, 1)


def first5(x, wa, was, gamma, wb, wbs):
    xf, xs = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    z = torch_npu.npu_quant_matmul(xf, wa, was, pertoken_scale=xs, **KW)
    ql, _ = torch_npu.npu_rms_norm(z, gamma, epsilon=EPS)
    qf, qs = torch_npu.npu_dynamic_mx_quant(ql, dst_type=torch.float8_e4m3fn)
    qr = torch_npu.npu_quant_matmul(qf, wb, wbs, pertoken_scale=qs, **KW)
    return qr, ql


def eager(x, wa, was, gamma, wb, wbs, H):
    qr, ql = first5(x, wa, was, gamma, wb, wbs)
    q = qr.view(-1, H, D).float()
    q = (q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + EPS)).to(torch.bfloat16)
    return q, ql


def small(x, wa, was, gamma, wb, wbs, H):
    qr, ql = first5(x, wa, was, gamma, wb, wbs)
    return p7.pre_compress_unit_norm(qr.view(-1, H, D), EPS), ql


def capture(fn):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    gr = torch.npu.NPUGraph()
    s = torch.npu.Stream()
    with torch.npu.graphs.graph(gr, stream=s):
        fn()
    gr.replay()
    torch.npu.synchronize()
    return gr


def time_graph(gr, stream):
    gr.replay()
    torch.npu.synchronize()
    times = []
    host_times = []
    for _ in range(args.batches):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        host0 = time.perf_counter()
        for _ in range(args.batch):
            gr.replay()
        host_ms = (time.perf_counter() - host0) * 1000 / args.batch
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end) * 1000 / args.batch)
        host_times.append(host_ms)
    return times, host_times


def pct(xs, p):
    return float(torch.tensor(xs, dtype=torch.float64).quantile(p).item())


def row(case, T, H, impl, times, host):
    mean = statistics.mean(times)
    sd = statistics.stdev(times) if len(times) > 1 else 0.0
    return dict(case=case, T=T, H=H, implementation=impl, batch_iterations=args.batch,
                independent_batches=len(times), mean_us=mean, std_us=sd, cv_percent=100 * sd / mean,
                min_us=min(times), p50_us=pct(times, .5), p90_us=pct(times, .9), max_us=max(times),
                host_enqueue_mean_us=statistics.mean(host), samples_us=";".join(f"{x:.4f}" for x in times))


def main():
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print("torch", torch.__version__, "torch_npu", torch_npu.__version__, flush=True)
    print("npu", torch.npu.get_device_name(0), flush=True)
    print("so12", args.so12, "so7", args.so7, flush=True)
    print("small fusion availability:", p7._load_op()[1], flush=True)
    rows = []
    # H=128 only one weight allocation per process; large T tested separately to limit memory.
    cases = [(1, 16), (8, 16), (16, 16), (24, 128), (64, 16), (192, 16), (512, 16), (4096, 16), (6832, 16)]
    for T, H in cases:
        g = torch.Generator(device="cpu").manual_seed(10)
        wa, was = make_w(R, K, 1)
        wb, wbs = make_w(H * D, R, 2)
        gamma = (torch.rand(R, generator=g) * .5 + .75).to(torch.bfloat16).to(dev)
        x = (torch.randn((T, K), generator=g) * .8).to(torch.bfloat16).to(dev)
        funcs = [("eager12", lambda: eager(x, wa, was, gamma, wb, wbs, H)),
                 ("small5plus7", lambda: small(x, wa, was, gamma, wb, wbs, H)),
                 ("fused_v41", lambda: ops._call_q_prolog_kernel(x, wa, was, gamma, wb, wbs, H, D))]
        for name, fn in funcs:
            gr = capture(fn)
            times, host = time_graph(gr, torch.npu.current_stream())
            r = row(f"T{T}_H{H}", T, H, name, times, host)
            rows.append(r)
            print(f"T={T:5d} H={H:3d} {name:12s}: mean={r['mean_us']:8.2f} us p50={r['p50_us']:8.2f} p90={r['p90_us']:8.2f} cv={r['cv_percent']:5.2f}%", flush=True)
            del gr
        del wa, was, wb, wbs, gamma, x
        torch.npu.empty_cache()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
