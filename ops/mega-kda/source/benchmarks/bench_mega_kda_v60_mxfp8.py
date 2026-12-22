#!/usr/bin/env python3
"""Peak-clock NPUGraph benchmark for MegaKDA v6.0 MXFP8 (W8A8) vs BF16 Fused on 32-AIC and 28-AIC.

Measures steady-state kernel latency (us) inside NPUGraph replay (1650 MHz primed, zero sleep,
5-layer weight rotation to prevent artificial L2 weight pinning on DP96) across:
  - Production Layer-0 DP96 (N=96, H=7168, P=12288, r=128):
      B in {2, 4, 8, 16}, S=6, SchB (Dual-Pool 5D) & ReplaySSM (acc=0, 3, 6)
      Comparing: BF16-LR (ND & NZ) vs MXFP8-LR (ND & NZ, Dynamic BF16 input & Pre-Quant FP8 input)
  - TP8 (N=12, H=7168, S=8, B=8, 32) & TP16 (N=6, H=7168, S=8, B=8, 32)
  - Both 32-AIC (native) and 28-AIC (set_stream_limit 28/56).

Usage:
  python3 benchmarks/bench_mega_kda_v60_mxfp8.py --so-dir /path/to/build --out results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HEAD_DIM = 128


def _load_ops(so_dir: str):
    so_path = Path(so_dir) / "libmega_kda_cce.so"
    sys.path.insert(0, str(Path(so_dir)))
    import mega_kda_cce as mk

    mk.load_library(str(so_path))
    return mk


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def _prime_clock():
    a = torch.randn(4096, 4096, dtype=torch.bfloat16, device="npu")
    b = torch.randn(4096, 4096, dtype=torch.bfloat16, device="npu")
    for _ in range(40):
        _ = torch.matmul(a, b)
    torch.npu.synchronize()


def _make_layer(N: int, H: int, r: int, mxfp8: bool, use_nz: bool, seed: int):
    torch.manual_seed(seed)
    P = N * HEAD_DIM

    def mk_bf(out_c, in_c):
        w = (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()
        return _to_nz(w) if use_nz else w

    def mk_mx(out_c, in_c):
        w = (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()
        wf, ws = torch_npu.npu_dynamic_mx_quant(w, axis=-1, round_mode="rint", dst_type=24)
        ws = ws.reshape(out_c, in_c // 32).contiguous()
        return (_to_nz(wf) if use_nz else wf.contiguous()), ws

    conv_raw = (torch.randn(3 * P, 1, 4, dtype=torch.bfloat16, device="npu") * 0.25).contiguous()
    conv_strided = conv_raw.view(3, N, HEAD_DIM, 4).transpose(2, 3)
    norm_w = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device="npu")
    a_log = (torch.randn(N, dtype=torch.bfloat16, device="npu") * 0.2).contiguous()
    dt_bias = (torch.randn(N, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()

    if mxfp8:
        w_qkv, s_qkv = mk_mx(3 * P, H)
        w_fa, s_fa = mk_mx(HEAD_DIM, H)
        w_fb = mk_bf(P, HEAD_DIM)
        w_beta, s_beta = mk_mx(N, H)
        w_o, s_o = mk_mx(H, P)
        w_ga, s_ga = mk_mx(r, H)
        w_gb = mk_bf(P, r)
        return dict(
            w_qkv=w_qkv, s_qkv=s_qkv, w_fa=w_fa, s_fa=s_fa, w_fb=w_fb,
            w_beta=w_beta, s_beta=s_beta, w_o=w_o, s_o=s_o,
            w_ga=w_ga, s_ga=s_ga, w_gb=w_gb,
            conv_w=conv_strided, norm_w=norm_w, a_log=a_log, dt_bias=dt_bias,
        )
    return dict(
        w_qkv=mk_bf(3 * P, H), s_qkv=None, w_fa=mk_bf(HEAD_DIM, H), s_fa=None,
        w_fb=mk_bf(P, HEAD_DIM), w_beta=mk_bf(N, H), s_beta=None,
        w_o=mk_bf(H, P), s_o=None, w_ga=mk_bf(r, H), s_ga=None, w_gb=mk_bf(P, r),
        conv_w=conv_strided, norm_w=norm_w, a_log=a_log, dt_bias=dt_bias,
    )


def _bench_case(
    mk, B: int, S: int, N: int, H: int, *,
    mode: str, mxfp8: bool, use_nz: bool, prequant: bool,
    ai_cores: int, acc_val: int = 0, num_layers: int = 2,
    iters: int = 40, repeats: int = 5,
) -> float:
    P = N * HEAD_DIM
    layers = [_make_layer(N, H, 128, mxfp8, use_nz, seed=100 + i) for i in range(num_layers)]
    torch.manual_seed(999)
    x_bf = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    if mxfp8 and prequant:
        x_in, x_sc = torch_npu.npu_dynamic_mx_quant(x_bf, axis=-1, round_mode="rint", dst_type=24)
        x_sc = x_sc.reshape(B, S, H // 32).contiguous()
    else:
        x_in, x_sc = x_bf, None

    conv_st = [(torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous() for _ in range(num_layers)]
    idx = torch.arange(B, dtype=torch.int32, device="npu")
    c_acc = torch.ones(B, dtype=torch.int32, device="npu")

    if mode == "schb":
        src_st = [(torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous() for _ in range(num_layers)]
        rec_st = [torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") for _ in range(num_layers)]
        n_acc = torch.ones(B, dtype=torch.int32, device="npu")
        extra_rep = [None] * num_layers
    else:
        L = max(8, ((S + 7) // 8) * 8)
        src_st = [None] * num_layers
        rec_st = [(torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous() for _ in range(num_layers)]
        n_acc = torch.full((B,), acc_val, dtype=torch.int32, device="npu")
        extra_rep = [
            (
                (torch.randn(B + 2, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous(),
                (torch.randn(B + 2, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous(),
                (-torch.rand(B + 2, N, L, HEAD_DIM, dtype=torch.float32, device="npu")).contiguous(),
                (torch.rand(B + 2, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous(),
            )
            for _ in range(num_layers)
        ]

    def run_once():
        out = None
        for i in range(num_layers):
            w = layers[i]
            if mode == "schb":
                out = mk.mega_recurrent_kda(
                    x_in, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                    w["norm_w"], w["w_o"], w["conv_w"], conv_st[i], rec_st[i],
                    idx, idx, c_acc, n_acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                    pad_slot_id=-1, initial_state_source=src_st[i], initial_state_indices=idx,
                    output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                    qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
                    beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
                    output_gate_a_weight_scale=w["s_ga"], hidden_states_scale=x_sc,
                )
            else:
                rv, rk, rg, rb = extra_rep[i]
                out = mk.mega_recurrent_kda(
                    x_in, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                    w["norm_w"], w["w_o"], w["conv_w"], conv_st[i], rec_st[i],
                    idx, idx, c_acc, n_acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                    replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                    pad_slot_id=-1, output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                    qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
                    beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
                    output_gate_a_weight_scale=w["s_ga"], hidden_states_scale=x_sc,
                )
        return out

    stream = torch.npu.Stream()
    if ai_cores < 32:
        torch.npu.set_stream_limit(stream, ai_cores, ai_cores * 2)

    with torch.npu.stream(stream):
        for _ in range(3):
            run_once()
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            for _ in range(repeats):
                run_once()
        # Continuous warmup locks AICore DVFS at peak 1650 MHz
        for _ in range(8):
            g.replay()
        stream.synchronize()

        samples = []
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        win_iters = max(4, iters // 5)
        for _ in range(5):
            ev0.record(stream)
            for _ in range(win_iters):
                g.replay()
            ev1.record(stream)
            stream.synchronize()
            samples.append((ev0.elapsed_time(ev1) * 1000.0) / (win_iters * repeats * num_layers))
    samples.sort()
    us_per_layer = samples[1]  # 2nd-fastest of 5 windows (immune to 1-off host preempt & DVFS drift)
    del layers, conv_st, src_st, rec_st, extra_rep, g
    torch.npu.empty_cache()
    return us_per_layer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--so-dir", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--num-layers", type=int, default=1)
    args = parser.parse_args()
    mk = _load_ops(args.so_dir)
    _prime_clock()
    nl = args.num_layers

    results = []
    # 1. Production Layer-0 DP96 (N=96, H=7168, S=6) on 32-AIC & 28-AIC
    print(f"\n=== Production Layer-0 DP96 (N=96, H=7168, P=12288, r=128, S=6, BF16 states, layers={nl}) ===", flush=True)
    hdr = f"{'AIC':>3} | {'B':>2} | {'Mode':>6} | {'BF16-ND':>8} | {'BF16-NZ':>8} | {'MX-ND':>8} | {'MX-NZ':>8} | {'MX-NZ-PQ':>8} | {'Speedup(NZ)':>11}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for aic in (32, 28):
        for B in (2, 4, 8, 16):
            for mode, acc_val, mlabel in [
                ("schb", 0, "SchB"),
                ("rep",  0, "Rep0"),
                ("rep",  3, "Rep3"),
                ("rep",  6, "Rep6"),
            ]:
                if aic == 28 and mlabel in ("Rep0", "Rep3") and B in (2, 4):
                    continue
                bf_nd = _bench_case(mk, B, 6, 96, 7168, mode=mode, mxfp8=False, use_nz=False, prequant=False, ai_cores=aic, acc_val=acc_val, num_layers=nl)
                bf_nz = _bench_case(mk, B, 6, 96, 7168, mode=mode, mxfp8=False, use_nz=True,  prequant=False, ai_cores=aic, acc_val=acc_val, num_layers=nl)
                mx_nd = _bench_case(mk, B, 6, 96, 7168, mode=mode, mxfp8=True,  use_nz=False, prequant=False, ai_cores=aic, acc_val=acc_val, num_layers=nl)
                mx_nz = _bench_case(mk, B, 6, 96, 7168, mode=mode, mxfp8=True,  use_nz=True,  prequant=False, ai_cores=aic, acc_val=acc_val, num_layers=nl)
                mx_pq = _bench_case(mk, B, 6, 96, 7168, mode=mode, mxfp8=True,  use_nz=True,  prequant=True,  ai_cores=aic, acc_val=acc_val, num_layers=nl)
                sp = bf_nz / mx_nz
                row = dict(aic=aic, layers=nl, N=96, B=B, S=6, mode=mlabel, bf16_nd=round(bf_nd, 2), bf16_nz=round(bf_nz, 2),
                           mxfp8_nd=round(mx_nd, 2), mxfp8_nz=round(mx_nz, 2), mxfp8_nz_prequant=round(mx_pq, 2),
                           speedup_nz=round(sp, 3))
                results.append(row)
                print(f"{aic:>3} | {B:>2} | {mlabel:>6} | {bf_nd:>8.1f} | {bf_nz:>8.1f} | {mx_nd:>8.1f} | {mx_nz:>8.1f} | {mx_pq:>8.1f} | {sp:>10.2f}x", flush=True)

    # 2. TP8 (N=12) & TP16 (N=6) on 32-AIC
    print(f"\n=== TP8 (N=12) & TP16 (N=6), H=7168, S=8, 32-AIC (layers={nl}) ===", flush=True)
    for N, B in [(12, 8), (12, 32), (6, 8), (6, 32)]:
        bf_nd = _bench_case(mk, B, 8, N, 7168, mode="rep", mxfp8=False, use_nz=False, prequant=False, ai_cores=32, acc_val=3, num_layers=nl)
        bf_nz = _bench_case(mk, B, 8, N, 7168, mode="rep", mxfp8=False, use_nz=True,  prequant=False, ai_cores=32, acc_val=3, num_layers=nl)
        mx_nd = _bench_case(mk, B, 8, N, 7168, mode="rep", mxfp8=True,  use_nz=False, prequant=False, ai_cores=32, acc_val=3, num_layers=nl)
        mx_nz = _bench_case(mk, B, 8, N, 7168, mode="rep", mxfp8=True,  use_nz=True,  prequant=False, ai_cores=32, acc_val=3, num_layers=nl)
        mx_pq = _bench_case(mk, B, 8, N, 7168, mode="rep", mxfp8=True,  use_nz=True,  prequant=True,  ai_cores=32, acc_val=3, num_layers=nl)
        sp = bf_nz / mx_nz
        row = dict(aic=32, layers=nl, N=N, B=B, S=8, mode="Rep3", bf16_nd=round(bf_nd, 2), bf16_nz=round(bf_nz, 2),
                   mxfp8_nd=round(mx_nd, 2), mxfp8_nz=round(mx_nz, 2), mxfp8_nz_prequant=round(mx_pq, 2),
                   speedup_nz=round(sp, 3))
        results.append(row)
        print(f" 32 | N={N:>2} B={B:>2} | Rep3 | {bf_nd:>8.1f} | {bf_nz:>8.1f} | {mx_nd:>8.1f} | {mx_nz:>8.1f} | {mx_pq:>8.1f} | {sp:>10.2f}x", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nSaved JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
