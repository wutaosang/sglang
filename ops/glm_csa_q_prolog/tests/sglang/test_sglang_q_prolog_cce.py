#!/usr/bin/env python3
"""On-device verification, NPUGraph capture test, and A/B micro-benchmark for
libglm_csa_q_prolog_cce.so (Interface 3: Row 2-13 full 12-op GLM-CSA Q-path fusion).

Usage inside the sglang NPU container:
  python3 test_sglang_q_prolog_cce.py \
      --so /mnt/share/user/glm_csa_q_prolog/build_so/libglm_csa_q_prolog_cce.so \
      --bench
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Tuple

import torch
import torch_npu  # noqa: F401  # registers PrivateUse1 backend & npu_quant_matmul / npu_dynamic_mx_quant

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import glm_csa_q_prolog_ops as qprolog_ops  # noqa: E402


def _eager_12op_baseline(
    x: torch.Tensor,
    w_qa_t: torch.Tensor,
    w_qa_sf_t: torch.Tensor,
    gamma_q: torch.Tensor,
    w_qb_t: torch.Tensor,
    w_qb_sf_t: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sglang GlmCsaAttention 12-op eager chain on Ascend 950 (linear_method_npu.py)."""
    x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch_npu.float8_e4m3fn)
    z = torch_npu.npu_quant_matmul(
        x_fp8,
        w_qa_t,
        w_qa_sf_t,
        pertoken_scale=x_sf,
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )
    q_lora, _ = torch_npu.npu_rms_norm(z, gamma_q, epsilon=eps)
    ql_fp8, ql_sf = torch_npu.npu_dynamic_mx_quant(q_lora, dst_type=torch_npu.float8_e4m3fn)
    q_raw = torch_npu.npu_quant_matmul(
        ql_fp8,
        w_qb_t,
        w_qb_sf_t,
        pertoken_scale=ql_sf,
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )
    q = q_raw.view(-1, num_heads, head_dim)
    # Exact FP32 UnitRmsNorm matching glm_csa_attention.py::_q_unit_norm
    qf = q.float()
    q_out = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(q.dtype)
    return q_out, q_lora


def _make_mxfp8_weights(out_dim: int, in_dim: int, device: torch.device, seed: int):
    """Create ModelSlim/sglang-exact transposed views over contiguous [N, K] MXFP8 storage."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_bf16 = (torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float32) * 0.1).to(
        dtype=torch.bfloat16, device=device
    )
    w_fp8_nk, w_sf_nk = torch_npu.npu_dynamic_mx_quant(w_bf16, dst_type=torch_npu.float8_e4m3fn)
    # sglang linear_method_npu.py stores .transpose(0, 1) views: [K, N] and [K//64, N, 2]
    return w_fp8_nk.transpose(0, 1), w_sf_nk.transpose(0, 1)


def _metrics(got: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float, float]:
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    max_abs = (g - r).abs().max().item() if g.numel() else 0.0
    rel_l2 = ((g - r).norm() / (r.norm() + 1e-12)).item() if g.numel() else 0.0
    cos = torch.nn.functional.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item() if g.numel() else 1.0
    return cos, rel_l2, max_abs


def run_accuracy_tests(device: torch.device) -> bool:
    print("[1/3] Accuracy vs sglang 12-op Eager Chain (NPU):")
    cases = [
        ("empty_T0", 0, 7168, 1536, 16, 512),
        ("decode_T1_tp8", 1, 7168, 1536, 16, 512),
        ("decode_T12_tp8", 12, 7168, 1536, 16, 512),
        ("tail_T33_tp8", 33, 7168, 1536, 16, 512),
        ("mid_T128_tp8", 128, 7168, 1536, 16, 512),
        ("prefill_T512_tp8", 512, 7168, 1536, 16, 512),
        ("fallback_T37_d256", 37, 1024, 512, 8, 256),
    ]
    all_ok = True
    for idx, (name, t, k_a, r_dim, num_heads, head_dim) in enumerate(cases):
        w_qa_t, w_qa_sf_t = _make_mxfp8_weights(r_dim, k_a, device, 100 + idx)
        w_qb_t, w_qb_sf_t = _make_mxfp8_weights(num_heads * head_dim, r_dim, device, 200 + idx)
        gamma_q = torch.empty((r_dim,), dtype=torch.bfloat16, device=device).uniform_(0.8, 1.2)
        x = torch.randn((t, k_a), dtype=torch.bfloat16, device=device)

        q_cce, ql_cce = qprolog_ops.q_prolog_cce(
            x=x,
            w_qa=w_qa_t,
            w_qa_scale=w_qa_sf_t,
            gamma_q=gamma_q,
            w_qb=w_qb_t,
            w_qb_scale=w_qb_sf_t,
            num_heads=num_heads,
            head_dim=head_dim,
            eps_lora=1e-5,
            eps_q=1e-5,
            weight_transposed=True,
            return_q_lora=True,
        )
        if t == 0:
            ok = tuple(q_cce.shape) == (0, num_heads, head_dim) and tuple(ql_cce.shape) == (0, r_dim)
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<22} empty shape={tuple(q_cce.shape)}, {tuple(ql_cce.shape)}")
            all_ok &= ok
            continue

        q_ref, ql_ref = _eager_12op_baseline(
            x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, num_heads, head_dim, eps=1e-5
        )
        cos_q, rel_q, max_q = _metrics(q_cce, q_ref)
        cos_ql, rel_ql, max_ql = _metrics(ql_cce, ql_ref)
        ok = (cos_q >= 0.999 and rel_q <= 0.02 and cos_ql >= 0.999 and rel_ql <= 0.02)
        all_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:<22} "
            f"q:(cos={cos_q:.6f} rel={rel_q:.3e} max={max_q:.3e}) "
            f"q_lora:(cos={cos_ql:.6f} rel={rel_ql:.3e} max={max_ql:.3e})"
        )
    return all_ok


def run_npugraph_tests(device: torch.device) -> bool:
    print("\n[2/3] NPUGraph (ACLGraph) Capture & Replay Verification:")
    w_qa_t, w_qa_sf_t = _make_mxfp8_weights(1536, 7168, device, 701)
    w_qb_t, w_qb_sf_t = _make_mxfp8_weights(16 * 512, 1536, device, 702)
    gamma_q = torch.ones((1536,), dtype=torch.bfloat16, device=device)

    all_ok = True
    for t in (1, 12):
        static_x = torch.randn((t, 7168), dtype=torch.bfloat16, device=device)
        # Warmup before capture
        for _ in range(3):
            qprolog_ops.q_prolog_cce(
                static_x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, 16, 512
            )
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            static_q, static_ql = qprolog_ops.q_prolog_cce(
                static_x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, 16, 512
            )

        for replay_idx in range(2):
            new_x = torch.randn((t, 7168), dtype=torch.bfloat16, device=device)
            static_x.copy_(new_x)
            g.replay()
            torch.npu.synchronize()
            q_ref, ql_ref = qprolog_ops.q_prolog_cce(
                new_x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, 16, 512
            )
            ok = torch.equal(static_q, q_ref) and torch.equal(static_ql, ql_ref)
            all_ok &= ok
            print(f"  [{'PASS' if ok else 'FAIL'}] NPUGraph_T{t}_replay{replay_idx + 1} (bit-exact={ok})")
    return all_ok


def run_benchmark(device: torch.device) -> None:
    print("\n[3/3] A/B Latency Benchmark (CCE 1-launch vs sglang 12-op Eager Chain):")
    w_qa_t, w_qa_sf_t = _make_mxfp8_weights(1536, 7168, device, 901)
    w_qb_t, w_qb_sf_t = _make_mxfp8_weights(16 * 512, 1536, device, 902)
    gamma_q = torch.ones((1536,), dtype=torch.bfloat16, device=device)

    for label, t, iters in (
        ("decode_T1", 1, 100),
        ("decode_T12", 12, 100),
        ("prefill_T6832", 6832, 20),
        ("prefill_T13648", 13648, 15),
    ):
        x = torch.randn((t, 7168), dtype=torch.bfloat16, device=device)

        def _time(fn):
            for _ in range(5):
                fn()
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.npu.synchronize()
            return (start.elapsed_time(end) * 1000.0) / iters

        eager_us = _time(
            lambda: _eager_12op_baseline(x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, 16, 512)
        )
        cce_us = _time(
            lambda: qprolog_ops.q_prolog_cce(x, w_qa_t, w_qa_sf_t, gamma_q, w_qb_t, w_qb_sf_t, 16, 512)
        )
        print(
            f"  {label:<16} | 12-op Eager = {eager_us:8.2f} us | CCE Fused = {cce_us:8.2f} us | "
            f"Speedup = {eager_us / cce_us:5.2f}x (save {eager_us - cce_us:7.2f} us)"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", required=True, help="Path to libglm_csa_q_prolog_cce.so")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)

    if not qprolog_ops.load_q_prolog_cce_library(args.so):
        print(f"FATAL: failed to load {args.so}")
        return 1

    ok = run_accuracy_tests(device)
    ok &= run_npugraph_tests(device)
    if args.bench:
        run_benchmark(device)

    print(f"\nOverall: {'ALL PASSED' if ok else 'FAILED'} (timestamp={time.strftime('%Y-%m-%d %H:%M:%S')})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
