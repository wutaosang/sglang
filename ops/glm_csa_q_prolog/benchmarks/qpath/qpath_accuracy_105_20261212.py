#!/usr/bin/env python3
"""Q 路径三种实现的真实误差与 NPUGraph 回放验证（目标机器）。"""
import argparse
import csv
import json
import os
import sys

import torch
import torch_npu  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--so12", default="/mnt/share/user/glm_csa_q_prolog/libglm_csa_q_prolog_cce.so")
p.add_argument("--so7", default="/mnt/share/user/pre_compress_unit_norm/libpre_compress_unit_norm_cce.so")
a = p.parse_args()
os.environ["SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO"] = a.so7
os.environ["SGLANG_GLM_CSA_Q_PROLOG_SO"] = a.so12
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
    w = (torch.randn((n, k), generator=g, dtype=torch.float32) * .1).to(device=dev, dtype=torch.bfloat16)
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
    return (q * torch.rsqrt(q.square().mean(-1, keepdim=True) + EPS)).to(torch.bfloat16), ql


def small(x, wa, was, gamma, wb, wbs, H):
    qr, ql = first5(x, wa, was, gamma, wb, wbs)
    return p7.pre_compress_unit_norm(qr.view(-1, H, D), EPS), ql


def metrics(got, ref):
    g, r = got.float().reshape(-1).cpu().double(), ref.float().reshape(-1).cpu().double()
    diff = (g - r).abs()
    relative = diff / r.abs().clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0), dim=1).item()
    return {"max_abs_error": diff.max().item(), "mean_abs_error": diff.mean().item(),
            "max_relative_error": relative.max().item(), "l2_relative_error": (diff.norm() / r.norm().clamp_min(1e-30)).item(),
            "cosine_similarity": cos, "bf16_bit_exact_percent": (got.cpu().view(torch.int16) == ref.cpu().view(torch.int16)).float().mean().item() * 100}


def main():
    rows = []
    cases = [("T1_H16", 1, 16), ("T12_H16", 12, 16), ("T24_H128", 24, 128),
             ("T33_H16", 33, 16), ("T64_H16", 64, 16), ("T512_H16", 512, 16)]
    for i, (name, T, H) in enumerate(cases):
        wa, was = make_w(R, K, 100 + i)
        wb, wbs = make_w(H * D, R, 200 + i)
        g = torch.Generator(device="cpu").manual_seed(300 + i)
        gamma = torch.empty(R, dtype=torch.float32).uniform_(.8, 1.2, generator=g).to(torch.bfloat16).to(dev)
        x = torch.randn(T, K, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
        qe, qle = eager(x, wa, was, gamma, wb, wbs, H)
        outputs = {"small5plus7": small(x, wa, was, gamma, wb, wbs, H),
                   "fused_v41": ops._call_q_prolog_kernel(x, wa, was, gamma, wb, wbs, H, D)}
        for impl, (q, ql) in outputs.items():
            for output, got, ref in (("q", q, qe), ("q_lora", ql, qle)):
                row = {"case": name, "T": T, "H": H, "implementation": impl, "output": output, **metrics(got, ref)}
                rows.append(row)
                print(name, impl, output, "max_abs", f"{row['max_abs_error']:.6e}",
                      "max_rel", f"{row['max_relative_error']:.6e}", "l2rel", f"{row['l2_relative_error']:.6e}",
                      "cos", f"{row['cosine_similarity']:.9f}", "exact%", f"{row['bf16_bit_exact_percent']:.3f}", flush=True)
        del wa, was, wb, wbs, gamma, x, qe, qle, outputs
        torch.npu.empty_cache()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
