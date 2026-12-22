#!/usr/bin/env python3
"""单次 Q 路径三种实现，供 msprof 采集逐算子数据。"""
import argparse
import os
import sys

import torch
import torch_npu  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("--impl", choices=["eager12", "small5plus7", "fused_v41"], required=True)
p.add_argument("--tokens", type=int, default=512)
p.add_argument("--heads", type=int, default=16)
p.add_argument("--iters", type=int, default=10)
a = p.parse_args()
os.environ["SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO"] = "/mnt/share/user/pre_compress_unit_norm/libpre_compress_unit_norm_cce.so"
os.environ["SGLANG_GLM_CSA_Q_PROLOG_SO"] = "/mnt/share/user/glm_csa_q_prolog/libglm_csa_q_prolog_cce.so"
sys.path.insert(0, "/root/work")
import glm_csa_q_prolog_ops as ops
import pre_compress_unit_norm as p7

torch.npu.set_device(0)
dev = torch.device("npu:0")
K, R, D = 7168, 1536, 512
KW = dict(output_dtype=torch.bfloat16, scale_dtype=torch_npu.float8_e8m0fnu,
          pertoken_scale_dtype=torch_npu.float8_e8m0fnu, group_sizes=[1, 1, 32])


def weights(n, k, seed):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=gen) * .1).to(device=dev, dtype=torch.bfloat16)
    fp8, sf = torch_npu.npu_dynamic_mx_quant(w, dst_type=torch.float8_e4m3fn)
    return fp8.transpose(0, 1), sf.transpose(0, 1)


wa, was = weights(R, K, 1)
wb, wbs = weights(a.heads * D, R, 2)
gamma = torch.ones(R, dtype=torch.bfloat16, device=dev)
x = torch.randn(a.tokens, K, dtype=torch.bfloat16, device=dev)


def run():
    if a.impl == "fused_v41":
        return ops._call_q_prolog_kernel(x, wa, was, gamma, wb, wbs, a.heads, D)
    xf, xs = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    z = torch_npu.npu_quant_matmul(xf, wa, was, pertoken_scale=xs, **KW)
    ql, _ = torch_npu.npu_rms_norm(z, gamma, epsilon=1e-5)
    qf, qs = torch_npu.npu_dynamic_mx_quant(ql, dst_type=torch.float8_e4m3fn)
    qr = torch_npu.npu_quant_matmul(qf, wb, wbs, pertoken_scale=qs, **KW)
    if a.impl == "small5plus7":
        return p7.pre_compress_unit_norm(qr.view(-1, a.heads, D), 1e-5), ql
    q = qr.view(-1, a.heads, D).float()
    return (q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16), ql


for _ in range(a.iters):
    run()
torch.npu.synchronize()
print("done", a.impl, a.tokens, a.heads, a.iters)
