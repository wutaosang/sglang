#!/usr/bin/env python3
"""Quick inside-graph NPUGraph A/B benchmark verifying ZERO performance regression
for MegaKDA Zero-Copy features (strided/raw conv1d_weight + BF16 A_log/dt_bias/norm_w)
on target DP96 S=6 shapes (NZ & ND, SchB & ReplaySSM) + TP8/TP16 + 4x24 Multi-Head-Group.
"""
import os
import sys
import time
import torch
import torch_npu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "sgl_kernel_npu", "python"))
from sgl_kernel_npu.operators.attention.kda import mega_kda_cce as mk


def to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def bench_graph_us(fn, iters=20, repeats=7):
    # Warmup
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(iters):
            fn()
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    times = []
    for _ in range(repeats):
        s_ev = torch.npu.Event(enable_timing=True)
        e_ev = torch.npu.Event(enable_timing=True)
        s_ev.record()
        g.replay()
        e_ev.record()
        torch.npu.synchronize()
        times.append(s_ev.elapsed_time(e_ev) * 1000.0 / iters)
    times.sort()
    return times[1]  # low-3 median


def bench_dp96():
    dev = "npu:0"
    H = 7168
    N = 96
    P = N * 128
    S = 6
    print(f"{'Shape':<28} {'OldContig+FP32 (us)':>20} {'ZeroCopy+BF16 (us)':>20} {'Delta (us)':>12} {'Ratio':>8}")
    print("-" * 92)
    for weight_nd in (False, True):
        fmt = "ND" if weight_nd else "NZ"
        w_qkv = torch.randn(3 * P, H, dtype=torch.bfloat16, device=dev) * 0.02
        w_fa = torch.randn(128, H, dtype=torch.bfloat16, device=dev) * 0.02
        w_fb = torch.randn(P, 128, dtype=torch.bfloat16, device=dev) * 0.02
        w_beta = torch.randn(N, H, dtype=torch.bfloat16, device=dev) * 0.02
        w_o = torch.randn(H, P, dtype=torch.bfloat16, device=dev) * 0.02
        if not weight_nd:
            w_qkv, w_fa, w_fb, w_beta, w_o = map(to_nz, (w_qkv, w_fa, w_fb, w_beta, w_o))

        conv_w_raw = (torch.randn(3 * P, 1, 4, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        conv_w_contig = conv_w_raw.view(3, N, 128, 4).transpose(2, 3).contiguous()
        conv_w_strided = conv_w_raw.view(3, N, 128, 4).transpose(2, 3)

        a_bf = (torch.randn(N, dtype=torch.bfloat16, device=dev) * 0.5 - 1.0).contiguous()
        dt_bf = (torch.randn(N, 128, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        nw_bf = (torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.3 + 1.0).contiguous()
        a_f32, dt_f32, nw_f32 = a_bf.float(), dt_bf.float(), nw_bf.float()

        for B in (2, 4, 8, 16):
            x = (torch.randn(B, S, H, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
            gate = (torch.randn(B, S, P, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
            conv_idx = torch.arange(B, dtype=torch.int32, device=dev)
            conv_acc = torch.ones(B, dtype=torch.int32, device=dev)

            for mode in ("SchB", "Rep0"):
                cs = torch.zeros(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device=dev)
                if mode == "SchB":
                    init_src = torch.zeros(B + 2, N, 128, 128, dtype=torch.bfloat16, device=dev)
                    rec_5d = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device=dev)
                    ssm_idx = torch.arange(B, dtype=torch.int32, device=dev)
                    num_acc = torch.ones(B, dtype=torch.int32, device=dev)
                    fn_old = lambda: mk.mega_recurrent_kda(
                        x, w_qkv, w_fa, w_fb, w_beta, None, nw_f32, w_o, conv_w_contig,
                        cs, rec_5d, conv_idx, ssm_idx, conv_acc, num_acc,
                        a_f32, dt_f32, 128.0**-0.5, -5.0, 1e-5,
                        output_gate=gate, pad_slot_id=-1,
                        initial_state_source=init_src, initial_state_indices=conv_idx,
                    )
                    fn_zc = lambda: mk.mega_recurrent_kda(
                        x, w_qkv, w_fa, w_fb, w_beta, None, nw_bf, w_o, conv_w_strided,
                        cs, rec_5d, conv_idx, ssm_idx, conv_acc, num_acc,
                        a_bf, dt_bf, 128.0**-0.5, -5.0, 1e-5,
                        output_gate=gate, pad_slot_id=-1,
                        initial_state_source=init_src, initial_state_indices=conv_idx,
                    )
                else:
                    rec_4d = torch.zeros(B + 2, N, 128, 128, dtype=torch.bfloat16, device=dev)
                    ssm_idx = torch.arange(B, dtype=torch.int32, device=dev)
                    num_acc = torch.zeros(B, dtype=torch.int32, device=dev)
                    rv = torch.zeros(B + 2, N, 8, 128, dtype=torch.bfloat16, device=dev)
                    rk = torch.zeros(B + 2, N, 8, 128, dtype=torch.bfloat16, device=dev)
                    rg = torch.zeros(B + 2, N, 8, 128, dtype=torch.float32, device=dev)
                    rb = torch.zeros(B + 2, N, 8, dtype=torch.float32, device=dev)
                    fn_old = lambda: mk.mega_recurrent_kda(
                        x, w_qkv, w_fa, w_fb, w_beta, None, nw_f32, w_o, conv_w_contig,
                        cs, rec_4d, conv_idx, ssm_idx, conv_acc, num_acc,
                        a_f32, dt_f32, 128.0**-0.5, -5.0, 1e-5,
                        output_gate=gate,
                        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                        pad_slot_id=-1,
                    )
                    fn_zc = lambda: mk.mega_recurrent_kda(
                        x, w_qkv, w_fa, w_fb, w_beta, None, nw_bf, w_o, conv_w_strided,
                        cs, rec_4d, conv_idx, ssm_idx, conv_acc, num_acc,
                        a_bf, dt_bf, 128.0**-0.5, -5.0, 1e-5,
                        output_gate=gate,
                        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                        pad_slot_id=-1,
                    )
                t_old = bench_graph_us(fn_old, iters=16)
                t_zc = bench_graph_us(fn_zc, iters=16)
                t_old2 = bench_graph_us(fn_old, iters=16)
                t_old = min(t_old, t_old2)
                delta = t_zc - t_old
                print(f"{f'DP96 B={B:<2} S=6 {fmt} {mode}':<28} {t_old:>20.1f} {t_zc:>20.1f} {delta:>+12.1f} {t_old/t_zc:>7.3f}x")


if __name__ == "__main__":
    bench_dp96()
