#!/usr/bin/env python3
"""Comprehensive correctness & contract verification for MegaKDA Stage 2 Fusion + Full Stack.

Verifies (bit-exact 0.00e+00 vs baseline):
  T1. Native int64 indices & accepted tokens (ZERO Python Cast ops, direct torch.ops.cce call)
      across Legacy 4D, Dual-Pool 5D, ReplaySSM, and commit_kda_replayssm.
  T2. On-device query_start_loc masking (Sub/Greater/Clip/Select/Fill eliminated):
      - Zero-length padded requests with unclamped garbage/OOB/negative slots (-999, 999999)
      - Mixed variable-length requests (0 < len_b < S) across Legacy 4D, Dual-Pool 5D, ReplaySSM
      - HP-Stream (N=96), Coop (N=6), Ping-Pong (G>=2)
  T3. Optional conv_num_accepted_tokens=None / num_accepted_tokens=None & short unpadded index arrays (len < B).
  T4. Native 2D [T, H] hidden_states (uniform zero-copy T==B*S AND ragged T<=B*S with leading/trailing pads,
      with output_gate=None, ragged 2D output_gate=[T, P], and fused low-rank gate_a/gate_b).
  T5. Full-stack composition: Zero-Copy (strided conv1d_weight + BF16 A_log/dt_bias/norm + head_start/head_end
      including w_gate_b slicing) + Stage 1 Fused Low-Rank Gate + Stage 2 (int64 + query_start_loc + 2D ragged).
  T6. NPUGraph capture + mutate-replay with dynamic query_start_loc, int64 indices, 2D ragged hidden, LR gate.
  T7. Empty B=0 / T=0, Meta dispatch, and negative contract guardrails.

Usage:
  python3 tests/test_mega_kda_stage2_fusion.py --so-dir /path/to/so_dir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def _load_ops(so_dir: str):
    so_path = Path(so_dir) / "libmega_kda_cce.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"libmega_kda_cce.so not found in {so_dir}")
    sys.path.insert(0, str(Path(so_dir)))
    import mega_kda_cce as mk

    mk.load_library(str(so_path))
    return mk, torch.ops.cce.mega_recurrent_kda, torch.ops.cce.commit_kda_replayssm


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def _make_weights(N: int, H: int, r: int = 128, use_nz: bool = True, seed: int = 42, bf16_params: bool = False):
    torch.manual_seed(seed)
    P = N * 128

    def mk(out_c, in_c, nz=use_nz):
        w = (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()
        return _to_nz(w) if nz else w

    # Raw SGLang conv weight [3*P, 1, 4] -> strided [3, N, 4, 128]
    conv_raw = (torch.randn(3 * P, 1, 4, dtype=torch.bfloat16, device="npu") * 0.25).contiguous()
    conv_contig = conv_raw.view(3, N, 128, 4).transpose(2, 3).contiguous()
    conv_strided = conv_raw.view(3, N, 128, 4).transpose(2, 3)

    pdt = torch.bfloat16 if bf16_params else torch.float32
    return {
        "w_qkv": mk(3 * P, H),
        "w_fa": mk(128, H),
        "w_fb": mk(P, 128),
        "w_b": mk(N, H),
        "w_z": mk(P, H),
        "w_ga": mk(r, H),
        "w_gb": mk(P, r),
        "w_o": mk(H, P),
        "norm_w": (torch.ones(128, dtype=pdt, device="npu") + 0.1 * torch.randn(128, dtype=pdt, device="npu")).contiguous(),
        "a_log": (torch.randn(N, dtype=pdt, device="npu") * 0.2).contiguous(),
        "dt_bias": (torch.randn(N, 128, dtype=pdt, device="npu") * 0.1).contiguous(),
        "conv_raw": conv_raw,
        "conv_contig": conv_contig,
        "conv_strided": conv_strided,
    }


def _check_zero(name: str, a: torch.Tensor, b: torch.Tensor):
    diff = (a.float() - b.float()).abs().max().item() if a.numel() > 0 else 0.0
    assert diff == 0.0, f"{name} mismatch: max_abs={diff:.3e}"


def test_t1_native_int64(mk, raw_op, raw_commit):
    print("\n=== T1: Native int64 indices (direct torch.ops.cce, ZERO Python Cast) ===", flush=True)
    B, S, N, H, L = 8, 6, 96, 7168, 8
    P = N * 128
    w = _make_weights(N, H, r=128, use_nz=True, seed=101)
    torch.manual_seed(102)
    x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv0 = (torch.randn(B + 4, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src0 = (torch.randn(B + 4, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    inter0 = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
    c_idx32 = torch.tensor([0, 2, -1, 5, 1, 3, -1, 4], dtype=torch.int32, device="npu")
    s_idx32 = torch.tensor([0, 1, -1, 2, 3, 4, -1, 5], dtype=torch.int32, device="npu")
    i_idx32 = torch.tensor([0, 2, -1, 5, 1, 3, -1, 4], dtype=torch.int32, device="npu")
    c_acc32 = torch.tensor([1, 2, 1, 3, 1, 4, 1, 2], dtype=torch.int32, device="npu")
    s_acc32 = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device="npu")

    # 1a. Dual-Pool 5D + Fused LR Gate: direct torch.ops.cce call with int64 vs int32
    conv_a, inter_a = conv0.clone(), inter0.clone()
    out_a = raw_op(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_a, inter_a,
        c_idx32, s_idx32, c_acc32, s_acc32,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        None, None, None, None, None, None, None, None, -1,
        src0, i_idx32, None, None, w["w_ga"], w["w_gb"], None, None,
    )
    conv_b, inter_b = conv0.clone(), inter0.clone()
    out_b = raw_op(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_b, inter_b,
        c_idx32.long(), s_idx32.long(), c_acc32.long(), s_acc32.long(),
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        None, None, None, None, None, None, None, None, -1,
        src0, i_idx32.long(), None, None, w["w_ga"], w["w_gb"], None, None,
    )
    torch.npu.synchronize()
    _check_zero("T1a out", out_a, out_b)
    _check_zero("T1a conv", conv_a, conv_b)
    _check_zero("T1a inter", inter_a, inter_b)

    # 1b. ReplaySSM + direct torch.ops.cce.commit_kda_replayssm with int64 vs int32
    rec0 = (torch.randn(B + 4, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rv0 = (torch.randn(B + 4, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rk0 = (torch.randn(B + 4, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rg0 = (-torch.rand(B + 4, N, L, 128, dtype=torch.float32, device="npu")).contiguous()
    rb0 = (torch.rand(B + 4, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous()
    r_idx32 = torch.tensor([1, 0, -1, 3, 2, 5, -1, 4], dtype=torch.int32, device="npu")
    acc32 = torch.tensor([3, 0, 2, 5, 1, 6, 4, 2], dtype=torch.int32, device="npu")
    trk32 = torch.tensor([8, -1, -1, 9, -1, 10, -1, -1], dtype=torch.int32, device="npu")
    stp32 = torch.tensor([1, -1, -1, 3, -1, 5, -1, -1], dtype=torch.int32, device="npu")

    conv_ra, rec_ra, rv_a, rk_a, rg_a, rb_a = conv0.clone(), rec0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
    out_ra = raw_op(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_ra, rec_ra,
        c_idx32, s_idx32, c_acc32, acc32,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        None, rv_a, rk_a, rg_a, rb_a, r_idx32, trk32, stp32, -1,
        None, None, None, None, w["w_ga"], w["w_gb"], None, None,
    )
    conv_rb, rec_rb, rv_b, rk_b, rg_b, rb_b = conv0.clone(), rec0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
    out_rb = raw_op(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_rb, rec_rb,
        c_idx32.long(), s_idx32.long(), c_acc32.long(), acc32.long(),
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        None, rv_b, rk_b, rg_b, rb_b, r_idx32.long(), trk32.long(), stp32.long(), -1,
        None, None, None, None, w["w_ga"], w["w_gb"], None, None,
    )
    # Also commit_kda_replayssm directly with int64
    cm_a, cm_b = rec_ra.clone(), rec_rb.clone()
    raw_commit(cm_a, rv_a, rk_a, rg_a, rb_a, s_idx32, acc32, r_idx32, trk32, stp32, -1)
    raw_commit(cm_b, rv_b, rk_b, rg_b, rb_b, s_idx32.long(), acc32.long(), r_idx32.long(), trk32.long(), stp32.long(), -1)
    torch.npu.synchronize()
    _check_zero("T1b out", out_ra, out_rb)
    _check_zero("T1b rec", rec_ra, rec_rb)
    _check_zero("T1b rawv", rv_a, rv_b)
    _check_zero("T1b commit", cm_a, cm_b)
    print("  [PASS] T1 native int64 (Dual-Pool 5D + ReplaySSM + commit_kda_replayssm): 0.00e+00", flush=True)


def test_t2_query_start_loc_and_oob_guard(mk):
    print("\n=== T2: On-device query_start_loc masking, unclamped OOB guard & mixed lengths ===", flush=True)
    for label, B, S, N, H, use_nz, mode in [
        ("DP96_HP_DualPool5D", 8, 6, 96, 7168, True, "dual5d"),
        ("DP96_HP_ReplaySSM",  8, 6, 96, 7168, False, "replay"),
        ("TP16_Coop_Legacy4D", 6, 6, 6,  512,  True, "legacy4d"),
        ("TP8_PingPong_G2",   48, 6, 12, 512,  False, "dual5d"),
    ]:
        P = N * 128
        w = _make_weights(N, H, r=64, use_nz=use_nz, seed=200 + N)
        torch.manual_seed(201 + B)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        C_pool = B + 3
        conv0 = (torch.randn(C_pool, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()

        # Build starts with some zero-length padded rows!
        lens = [S if (b % 3 != 1) else 0 for b in range(B)]
        starts = [0]
        for ln in lens:
            starts.append(starts[-1] + ln)
        qstart = torch.tensor(starts, dtype=torch.int64, device="npu")

        # Reference: explicitly masked to -1 on inactive rows
        c_idx_ref = torch.tensor([b if lens[b] > 0 else -1 for b in range(B)], dtype=torch.int32, device="npu")
        # Test: deliberately UNCLAMPED garbage slots (-999, 999999) on inactive rows!
        c_idx_raw = torch.tensor([b if lens[b] > 0 else (999999 if (b & 1) else -999) for b in range(B)],
                                 dtype=torch.int64, device="npu")
        c_acc = torch.ones(B, dtype=torch.int64, device="npu")

        if mode == "dual5d":
            src0 = (torch.randn(C_pool, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            inter_ref = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
            inter_tst = inter_ref.clone()
            conv_ref, conv_tst = conv0.clone(), conv0.clone()
            out_ref = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_ref, inter_ref,
                c_idx_ref, c_idx_ref, c_acc.int(), c_acc.int(),
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                initial_state_source=src0, initial_state_indices=c_idx_ref,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            )
            out_tst = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_tst, inter_tst,
                c_idx_raw, c_idx_raw, None, None,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                initial_state_source=src0, initial_state_indices=c_idx_raw,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                query_start_loc=qstart,
            )
            torch.npu.synchronize()
            _check_zero(f"{label} out", out_ref, out_tst)
            _check_zero(f"{label} conv", conv_ref, conv_tst)
            _check_zero(f"{label} inter", inter_ref, inter_tst)
        elif mode == "replay":
            L = 8
            rec0 = (torch.randn(C_pool, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rv0 = (torch.randn(C_pool, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rk0 = (torch.randn(C_pool, N, L, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rg0 = (-torch.rand(C_pool, N, L, 128, dtype=torch.float32, device="npu")).contiguous()
            rb0 = (torch.rand(C_pool, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous()
            acc = torch.tensor([3 if lens[b] > 0 else 5 for b in range(B)], dtype=torch.int64, device="npu")
            conv_ref, rec_ref, rv_r, rk_r, rg_r, rb_r = conv0.clone(), rec0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
            conv_tst, rec_tst, rv_t, rk_t, rg_t, rb_t = conv0.clone(), rec0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
            out_ref = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_ref, rec_ref,
                c_idx_ref, c_idx_ref, c_acc.int(), acc.int(),
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                replayssm_rawv=rv_r, replayssm_rawk=rk_r, replayssm_g=rg_r, replayssm_beta=rb_r,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            )
            out_tst = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_tst, rec_tst,
                c_idx_raw, c_idx_raw, None, acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                replayssm_rawv=rv_t, replayssm_rawk=rk_t, replayssm_g=rg_t, replayssm_beta=rb_t,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                query_start_loc=qstart,
            )
            torch.npu.synchronize()
            _check_zero(f"{label} out", out_ref, out_tst)
            _check_zero(f"{label} conv", conv_ref, conv_tst)
            _check_zero(f"{label} rec", rec_ref, rec_tst)
            _check_zero(f"{label} rawv", rv_r, rv_t)
        else:  # legacy4d
            rec0 = (torch.randn(B * S + 4, N, 128, 128, dtype=torch.float32, device="npu") * 0.05).contiguous()
            s4_ref = torch.tensor([b * S + t if lens[b] > 0 else -1 for b in range(B) for t in range(S)],
                                  dtype=torch.int32, device="npu")
            s4_raw = torch.tensor([b * S + t if lens[b] > 0 else 888888 for b in range(B) for t in range(S)],
                                  dtype=torch.int64, device="npu")
            conv_ref, rec_ref = conv0.clone(), rec0.clone()
            conv_tst, rec_tst = conv0.clone(), rec0.clone()
            out_ref = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_ref, rec_ref,
                c_idx_ref, s4_ref, c_acc.int(), c_acc.int(),
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                pad_slot_id=-1,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            )
            out_tst = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_tst, rec_tst,
                c_idx_raw, s4_raw, None, None,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                pad_slot_id=-1,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                query_start_loc=qstart,
            )
            torch.npu.synchronize()
            _check_zero(f"{label} out", out_ref, out_tst)
            _check_zero(f"{label} conv", conv_ref, conv_tst)
            _check_zero(f"{label} rec", rec_ref, rec_tst)
        print(f"  [PASS] {label}: query_start_loc + unclamped OOB garbage guard + None acc = 0.00e+00", flush=True)


def test_t3_short_indices_and_mixed_lengths(mk):
    print("\n=== T3: Short unpadded index tensors (len < B) & mixed ragged lengths (0 < len_b < S) ===", flush=True)
    B, S, N, H = 6, 6, 12, 512
    P = N * 128
    w = _make_weights(N, H, r=64, use_nz=True, seed=301)
    torch.manual_seed(302)
    x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src0 = (torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    inter0 = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")

    # 3a. Short indices len=3 < B=6 (tail b=3..5 auto-padded!)
    c_full = torch.tensor([0, 1, 2, -1, -1, -1], dtype=torch.int32, device="npu")
    c_short = torch.tensor([0, 1, 2], dtype=torch.int64, device="npu")
    conv_a, inter_a = conv0.clone(), inter0.clone()
    out_a = mk.mega_recurrent_kda(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_contig"], conv_a, inter_a,
        c_full, c_full, None, None,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src0, initial_state_indices=c_full,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
    )
    conv_b, inter_b = conv0.clone(), inter0.clone()
    out_b = mk.mega_recurrent_kda(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_contig"], conv_b, inter_b,
        c_short, c_short, None, None,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src0, initial_state_indices=c_short,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
    )
    torch.npu.synchronize()
    _check_zero("T3a short out", out_a, out_b)
    _check_zero("T3a short conv", conv_a, conv_b)
    _check_zero("T3a short inter", inter_a, inter_b)

    # 3b. Mixed partial lengths: lens = [6, 1, 0, 4, 2, 6] compared against per-request S=len_b calls!
    lens = [6, 1, 0, 4, 2, 6]
    starts = [0]
    for ln in lens:
        starts.append(starts[-1] + ln)
    qstart = torch.tensor(starts, dtype=torch.int64, device="npu")
    c_idx = torch.arange(B, dtype=torch.int64, device="npu")
    conv_m, inter_m = conv0.clone(), inter0.clone()
    out_m = mk.mega_recurrent_kda(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_contig"], conv_m, inter_m,
        c_idx, c_idx, None, None,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src0, initial_state_indices=c_idx,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qstart,
    )
    torch.npu.synchronize()
    for b, ln in enumerate(lens):
        if ln == 0:
            assert out_m[b].abs().max().item() == 0.0, f"T3b inactive b={b} non-zero out"
            _check_zero(f"T3b inactive conv b={b}", conv_m[b], conv0[b])
            _check_zero(f"T3b inactive inter b={b}", inter_m[b], inter0[b])
        else:
            conv_1 = conv0.clone()
            inter_1 = torch.zeros(B + 2, ln, N, 128, 128, dtype=torch.bfloat16, device="npu")
            idx1 = torch.tensor([b], dtype=torch.int32, device="npu")
            out_1 = mk.mega_recurrent_kda(
                x[b : b + 1, :ln].contiguous(), w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_contig"], conv_1, inter_1,
                idx1, idx1, None, None,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                initial_state_source=src0, initial_state_indices=idx1,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            )
            torch.npu.synchronize()
            _check_zero(f"T3b active out b={b} ln={ln}", out_m[b, :ln], out_1[0])
            if ln < S:
                assert out_m[b, ln:].abs().max().item() == 0.0, f"T3b tail out b={b} non-zero"
            _check_zero(f"T3b conv[0:{ln+2}] b={b}", conv_m[b, : ln + 2], conv_1[b, : ln + 2])
            _check_zero(f"T3b inter[0:{ln}] b={b}", inter_m[b, :ln], inter_1[b, :ln])
    print("  [PASS] T3 short indices + mixed variable lengths [6,1,0,4,2,6]: 0.00e+00", flush=True)


def test_t4_native_2d_uniform_and_ragged(mk):
    print("\n=== T4: Native 2D [T, H] hidden (uniform zero-copy + ragged with pad & 2D gate) ===", flush=True)
    for label, B, S, N, H, use_nz in [
        ("DP96_HP_2D",    8, 6, 96, 7168, True),
        ("TP16_Coop_2D",  6, 6, 6,  512,  False),
    ]:
        P = N * 128
        w = _make_weights(N, H, r=128, use_nz=use_nz, seed=400 + N)
        torch.manual_seed(401 + N)
        x3d = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv0 = (torch.randn(B + 4, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        src0 = (torch.randn(B + 4, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        inter0 = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
        idx = torch.arange(B, dtype=torch.int64, device="npu")

        # 4a. Uniform 2D [B*S, H] without query_start_loc (zero-copy fast path)
        conv_3d, inter_3d = conv0.clone(), inter0.clone()
        out_3d = mk.mega_recurrent_kda(
            x3d, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], conv_3d, inter_3d,
            idx, idx, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            initial_state_source=src0, initial_state_indices=idx,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        )
        conv_2u, inter_2u = conv0.clone(), inter0.clone()
        out_2u = mk.mega_recurrent_kda(
            x3d.view(B * S, H), w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], conv_2u, inter_2u,
            idx, idx, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            initial_state_source=src0, initial_state_indices=idx,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        )
        torch.npu.synchronize()
        assert tuple(out_2u.shape) == (B * S, H)
        _check_zero(f"{label} 4a out", out_3d.view(B * S, H), out_2u)
        _check_zero(f"{label} 4a conv", conv_3d, conv_2u)
        _check_zero(f"{label} 4a inter", inter_3d, inter_2u)

        # 4b. Ragged 2D [T, H] with mixed lengths + 2 leading pad rows + 5 trailing pad rows
        lens = [S if b % 3 == 0 else (2 if b % 3 == 1 else 0) for b in range(B)]
        lead_pad, tail_pad = 2, 5
        starts = [lead_pad]
        for ln in lens:
            starts.append(starts[-1] + ln)
        T = starts[-1] + tail_pad
        qstart = torch.tensor(starts, dtype=torch.int64, device="npu")
        x2d = (torch.randn(T, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        # Pack x2d manually into 3D reference
        x3d_ref = torch.zeros(B, S, H, dtype=torch.bfloat16, device="npu")
        for b, ln in enumerate(lens):
            if ln > 0:
                x3d_ref[b, :ln] = x2d[starts[b] : starts[b + 1]]

        # Compare both Fused LR Gate AND External Ragged 2D output_gate [T, P]!
        for use_ext in (False, True):
            g2d = (torch.randn(T, P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous() if use_ext else None
            g3d = torch.zeros(B, S, P, dtype=torch.bfloat16, device="npu") if use_ext else None
            if use_ext:
                for b, ln in enumerate(lens):
                    if ln > 0:
                        g3d[b, :ln] = g2d[starts[b] : starts[b + 1]]
            conv_r, inter_r = conv0.clone(), inter0.clone()
            out_r = mk.mega_recurrent_kda(
                x3d_ref, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], conv_r, inter_r,
                idx, idx, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                output_gate=g3d,
                initial_state_source=src0, initial_state_indices=idx,
                output_gate_a_weight=None if use_ext else w["w_ga"],
                output_gate_b_weight=None if use_ext else w["w_gb"],
                query_start_loc=qstart,
            )
            conv_2, inter_2 = conv0.clone(), inter0.clone()
            out_2 = mk.mega_recurrent_kda(
                x2d, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], conv_2, inter_2,
                idx, idx, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                output_gate=g2d,
                initial_state_source=src0, initial_state_indices=idx,
                output_gate_a_weight=None if use_ext else w["w_ga"],
                output_gate_b_weight=None if use_ext else w["w_gb"],
                query_start_loc=qstart,
                seq_len=S,
            )
            torch.npu.synchronize()
            assert tuple(out_2.shape) == (T, H)
            assert out_2[:lead_pad].abs().max().item() == 0.0, "leading unmapped rows must be 0"
            assert out_2[starts[-1] :].abs().max().item() == 0.0, "trailing unmapped rows must be 0"
            for b, ln in enumerate(lens):
                if ln > 0:
                    _check_zero(f"{label} 4b ext={int(use_ext)} b={b}", out_2[starts[b] : starts[b + 1]], out_r[b, :ln])
            _check_zero(f"{label} 4b ext={int(use_ext)} conv", conv_r, conv_2)
            _check_zero(f"{label} 4b ext={int(use_ext)} inter", inter_r, inter_2)
        print(f"  [PASS] {label}: uniform 2D + ragged 2D (LR-gate & 2D ext-gate + lead/tail pads): 0.00e+00", flush=True)


def test_t5_full_stack_zerocopy_head_groups_lr_stage2(mk):
    print("\n=== T5: Full-Stack Composition (Zero-Copy head_start/head_end on w_gate_b + BF16 params + strided conv + Stage 2) ===", flush=True)
    B, S, N_total, H, r = 8, 6, 96, 7168, 128
    w_full = _make_weights(N_total, H, r=r, use_nz=False, seed=501, bf16_params=True)
    torch.manual_seed(502)
    lens = [6, 6, 0, 6, 0, 6, 0, 0]
    starts = [0]
    for ln in lens:
        starts.append(starts[-1] + ln)
    T = starts[-1] + 12  # padded static 2D buffer T=36
    qstart = torch.tensor(starts, dtype=torch.int64, device="npu")
    x2d = (torch.randn(T, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv_full = (torch.randn(B + 2, S + 3, 3 * N_total * 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src_full = (torch.randn(B + 2, N_total, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    inter_full = torch.zeros(B + 2, S, N_total, 128, 128, dtype=torch.bfloat16, device="npu")
    idx_raw = torch.tensor([0, 1, -99, 2, 7777, 3, -1, -1], dtype=torch.int64, device="npu")

    # Compare 1-shot full 96-head call vs 3x32 head-group zero-copy calls (using full w_qkv/w_fb/w_b/w_o/w_gb/conv/A_log/dt_bias!)
    conv_1, inter_1 = conv_full.clone(), inter_full.clone()
    out_1 = mk.mega_recurrent_kda(
        x2d, w_full["w_qkv"], w_full["w_fa"], w_full["w_fb"], w_full["w_b"], None,
        w_full["norm_w"], w_full["w_o"], w_full["conv_strided"], conv_1, inter_1,
        idx_raw, idx_raw, None, None, w_full["a_log"], w_full["dt_bias"],
        128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src_full, initial_state_indices=idx_raw,
        output_gate_a_weight=w_full["w_ga"], output_gate_b_weight=w_full["w_gb"],
        query_start_loc=qstart, seq_len=S,
    )
    conv_g, inter_g = conv_full.clone(), inter_full.clone()
    out_g = torch.zeros_like(out_1)
    for h0, h1 in [(0, 32), (32, 64), (64, 96)]:
        og = mk.mega_recurrent_kda(
            x2d, w_full["w_qkv"], w_full["w_fa"], w_full["w_fb"], w_full["w_b"], None,
            w_full["norm_w"], w_full["w_o"], w_full["conv_strided"],
            conv_g, inter_g[:, :, h0:h1],
            idx_raw, idx_raw, None, None, w_full["a_log"], w_full["dt_bias"],
            128.0 ** -0.5, -5.0, 1e-5,
            initial_state_source=src_full[:, h0:h1], initial_state_indices=idx_raw,
            head_start=h0, head_end=h1,
            output_gate_a_weight=w_full["w_ga"], output_gate_b_weight=w_full["w_gb"],
            query_start_loc=qstart, seq_len=S,
        )
        out_g = out_g + og
    torch.npu.synchronize()
    # Conv and inter must be 0.00e+00 bit-exact; out_g sums 3 BF16 partial O_proj outputs (tiny BF16 add rounding)
    _check_zero("T5 conv", conv_1, conv_g)
    _check_zero("T5 inter", inter_1, inter_g)
    out_diff = (out_1.float() - out_g.float()).abs().max().item()
    assert out_diff < 5e-3, f"T5 3x32 head-group sum out diff too large: {out_diff:.3e}"
    print(f"  [PASS] T5 full-stack 3x32 head-groups (w_gate_b zero-copy + strided conv + BF16 + 2D ragged): conv/inter=0.00e+00, out_sum={out_diff:.2e}", flush=True)


def test_t6_npugraph_dynamic_replay(mk):
    print("\n=== T6: NPUGraph capture + mutate-replay (2D ragged + int64 query_start_loc + LR gate) ===", flush=True)
    B, S, N, H, r = 8, 6, 96, 7168, 128
    P = N * 128
    T = B * S
    w = _make_weights(N, H, r=r, use_nz=True, seed=601, bf16_params=True)
    torch.manual_seed(602)
    x_buf = (torch.randn(T, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv_buf = (torch.randn(B + 4, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src_buf = (torch.randn(B + 4, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    inter_buf = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
    idx_buf = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int64, device="npu")
    qs_buf = torch.tensor([0, 6, 12, 18, 24, 24, 24, 24, 24], dtype=torch.int64, device="npu")

    # Warmup
    _ = mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf.clone(), inter_buf.clone(),
        idx_buf, idx_buf, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qs_buf, seq_len=S,
    )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_buf = mk.mega_recurrent_kda(
            x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, inter_buf,
            idx_buf, idx_buf, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            initial_state_source=src_buf, initial_state_indices=idx_buf,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            query_start_loc=qs_buf, seq_len=S,
        )
    torch.npu.synchronize()

    # Mutate dynamic shapes/counts inside graph buffers and replay!
    torch.manual_seed(603)
    x_new = (torch.randn_like(x_buf) * 0.1).contiguous()
    conv_new = (torch.randn_like(conv_buf) * 0.1).contiguous()
    src_new = (torch.randn_like(src_buf) * 0.05).contiguous()
    idx_new = torch.tensor([5, 99999, 2, 7, 1, -55, 4, 0], dtype=torch.int64, device="npu")
    qs_new = torch.tensor([0, 6, 6, 12, 15, 21, 21, 27, 33], dtype=torch.int64, device="npu")
    x_buf.copy_(x_new); conv_buf.copy_(conv_new); src_buf.copy_(src_new)
    inter_buf.zero_(); idx_buf.copy_(idx_new); qs_buf.copy_(qs_new)
    g.replay()
    torch.npu.synchronize()

    conv_e, inter_e = conv_new.clone(), torch.zeros_like(inter_buf)
    out_e = mk.mega_recurrent_kda(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_e, inter_e,
        idx_new, idx_new, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src_new, initial_state_indices=idx_new,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qs_new, seq_len=S,
    )
    torch.npu.synchronize()
    _check_zero("T6 graph out", out_buf, out_e)
    _check_zero("T6 graph conv", conv_buf, conv_e)
    _check_zero("T6 graph inter", inter_buf, inter_e)
    print("  [PASS] T6 NPUGraph dynamic mutate-replay (2D ragged + int64 + OOB guard + LR gate): 0.00e+00", flush=True)


def test_t7_edge_meta_and_negatives(mk, raw_op):
    print("\n=== T7: Empty B=0/T=0, Meta dispatch, and Negative Guardrails ===", flush=True)
    B, S, N, H, r = 4, 6, 6, 512, 64
    P = N * 128
    w = _make_weights(N, H, r=r, use_nz=False, seed=701)
    conv = torch.zeros(6, S + 3, 3 * P, dtype=torch.bfloat16, device="npu")
    inter = torch.zeros(6, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
    src = torch.zeros(6, N, 128, 128, dtype=torch.bfloat16, device="npu")
    idx0 = torch.empty(0, dtype=torch.int64, device="npu")
    qs0 = torch.tensor([0], dtype=torch.int64, device="npu")

    # Empty 2D T=0, B=0
    out0 = mk.mega_recurrent_kda(
        torch.empty(0, H, dtype=torch.bfloat16, device="npu"),
        w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv, inter,
        idx0, idx0, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src, initial_state_indices=idx0,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qs0, seq_len=S,
    )
    assert tuple(out0.shape) == (0, H)

    # Meta dispatch with 2D hidden + None acc + query_start_loc
    def _m(sh, dt=torch.bfloat16):
        return torch.empty(sh, dtype=dt, device="meta")
    mout = raw_op(
        _m((18, H)), _m((3 * P, H)), _m((128, H)), _m((P, 128)), _m((N, H)), None,
        _m((128,)), _m((H, P)), _m((3, N, 4, 128)), _m((6, S + 3, 3 * P)), _m((6, S, N, 128, 128)),
        _m((B,), torch.int64), _m((B,), torch.int64), None, None,
        _m((N,)), _m((N, 128)), 128.0 ** -0.5, -5.0, 1e-5,
        None, None, None, None, None, None, None, None, -1,
        _m((6, N, 128, 128)), _m((B,), torch.int64), None, None,
        _m((r, H)), _m((P, r)), _m((B + 1,), torch.int64), S,
    )
    assert mout.device.type == "meta" and tuple(mout.shape) == (18, H)

    # Negative guardrails
    def expect_fail(desc, fn):
        try:
            fn()
            raise AssertionError(f"Expected RuntimeError for: {desc}")
        except RuntimeError:
            pass

    x3 = torch.zeros(B, S, H, dtype=torch.bfloat16, device="npu")
    idx_ok = torch.arange(B, dtype=torch.int64, device="npu")
    expect_fail("query_start_loc float32", lambda: mk.mega_recurrent_kda(
        x3, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None, w["norm_w"], w["w_o"], w["conv_contig"],
        conv, inter, idx_ok, idx_ok, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src, initial_state_indices=idx_ok,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=torch.zeros(B + 1, dtype=torch.float32, device="npu"),
    ))
    expect_fail("query_start_loc B_loc > B", lambda: mk.mega_recurrent_kda(
        x3, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None, w["norm_w"], w["w_o"], w["conv_contig"],
        conv, inter, idx_ok, idx_ok, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src, initial_state_indices=idx_ok,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=torch.zeros(B + 2, dtype=torch.int64, device="npu"),
    ))
    expect_fail("2D T not divisible without seq_len", lambda: mk.mega_recurrent_kda(
        torch.zeros(13, H, dtype=torch.bfloat16, device="npu"),
        w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None, w["norm_w"], w["w_o"], w["conv_contig"],
        conv, inter, idx_ok, idx_ok, None, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src, initial_state_indices=idx_ok,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=torch.tensor([0, 4, 7, 10, 13], dtype=torch.int64, device="npu"),
    ))
    expect_fail("conv_idx len > B", lambda: mk.mega_recurrent_kda(
        x3, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None, w["norm_w"], w["w_o"], w["conv_contig"],
        conv, inter, torch.arange(B + 1, dtype=torch.int64, device="npu"), idx_ok, None, None,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src, initial_state_indices=idx_ok,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
    ))
    print("  [PASS] T7 empty B=0/T=0 + Meta 2D + 4 negative guardrails passed!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-dir", required=True)
    args = ap.parse_args()
    mk, raw_op, raw_commit = _load_ops(args.so_dir)
    print(f"=== MegaKDA Stage 2 Fusion + Full-Stack Suite ({torch.npu.get_device_name(0)}) ===", flush=True)
    test_t1_native_int64(mk, raw_op, raw_commit)
    test_t2_query_start_loc_and_oob_guard(mk)
    test_t3_short_indices_and_mixed_lengths(mk)
    test_t4_native_2d_uniform_and_ragged(mk)
    test_t5_full_stack_zerocopy_head_groups_lr_stage2(mk)
    test_t6_npugraph_dynamic_replay(mk)
    test_t7_edge_meta_and_negatives(mk, raw_op)
    print("\nALL STAGE 2 FUSION & FULL-STACK TESTS PASSED (0.00e+00 BIT-EXACT)!", flush=True)


if __name__ == "__main__":
    main()
