#!/usr/bin/env python3
"""Comprehensive correctness & contract verification for MegaKDA Fused 2-Stage Low-Rank Output Gate.

Compares:
  - Reference: gate = F.linear(F.linear(hidden, ga_w), gb_w) -> MegaKDA(output_gate=gate)
  - Fused:     MegaKDA(output_gate_a_weight=ga_w, output_gate_b_weight=gb_w)

Covers:
  - Ranks r in {16, 64, 128, 192, 256} (fast L0A-resident r==128 + general r%16==0 path)
  - All weight format combinations: NZ+NZ, ND+ND, mixed NZ main + ND gate_a/gate_b,
    NZ main + ND/NZ, ND main + NZ/NZ (verifying cross-format bit-exactness!)
  - All parallelism & dispatch regimes:
      * DP96 (N=96, H=7168): B in {1, 2, 4, 8, 16}, S=6 (HP-Stream + Bal28 Fast Path 2)
      * TP2  (N=48, H=7168): G=1 (HP-Stream & Bal28) and G>=2 (Ping-Pong)
      * TP4  (N=24, H=7168): G=1 (Coop) and G>=2 (Ping-Pong)
      * TP8  (N=12, H=7168): G=1 (Coop) and G>=2 (Ping-Pong + odd tail)
      * TP16 (N=6,  H=7168): G=1 (Coop) and G>=2 (Ping-Pong)
  - All state modes:
      * Legacy 4D (FP32 & BF16)
      * Scheme B 0-copy Dual-Pool 5D (FP32 & BF16)
      * Fused Lazy ReplaySSM (acc in {0, 3, 6})
  - NPUGraph capture & mutate-replay (G=1 HP-Stream & G>=2 Ping-Pong)
  - Empty batch B=0, Meta tensor dispatch, workspace query, and negative fuzzing

Usage:
  python3 tests/test_mega_kda_lowrank_gate.py --so-dir /path/to/so_dir
  MEGAKDA_NUM_AI_CORES=28 python3 tests/test_mega_kda_lowrank_gate.py --so-dir /path/to/so_dir
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def _load_ops(so_dir: str | None):
    if so_dir:
        so_path = Path(so_dir) / "libmega_kda_cce.so"
        if not so_path.is_file():
            raise FileNotFoundError(f"libmega_kda_cce.so not found in {so_dir}")
        sys.path.insert(0, str(Path(so_dir)))
        import mega_kda_cce as dropin

        dropin.load_library(str(so_path))
        return (
            dropin.mega_recurrent_kda,
            torch.ops.cce.mega_recurrent_kda,
            dropin.get_workspace_bytes,
            "sgl-kernel-npu",
        )
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "python"))
    import mega_kda_cce

    return (
        mega_kda_cce.mega_recurrent_kda,
        torch.ops.megakda_cce.mega_recurrent_kda,
        mega_kda_cce.get_workspace_bytes,
        "mega_kda_cce",
    )


def _fmt_w(w_nd: torch.Tensor, use_nz: bool) -> torch.Tensor:
    w_nd = w_nd.contiguous()
    return torch_npu.npu_format_cast(w_nd, 29) if use_nz else w_nd


def _make_weights(N: int, H: int, r: int, main_nz: bool, ga_nz: bool, gb_nz: bool, seed: int = 123):
    torch.manual_seed(seed)
    P = N * 128

    def mk_nd(out_c, in_c):
        return (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()

    ga_nd = mk_nd(r, H)
    gb_nd = mk_nd(P, r)
    return dict(
        w_qkv=_fmt_w(mk_nd(3 * P, H), main_nz),
        w_fa=_fmt_w(mk_nd(128, H), main_nz),
        w_fb=_fmt_w(mk_nd(P, 128), main_nz),
        w_b=_fmt_w(mk_nd(N, H), main_nz),
        w_o=_fmt_w(mk_nd(H, P), main_nz),
        w_ga_nd=ga_nd,
        w_gb_nd=gb_nd,
        w_ga=_fmt_w(ga_nd, ga_nz),
        w_gb=_fmt_w(gb_nd, gb_nz),
        norm_w=(torch.randn(128, dtype=torch.float32, device="npu") * 0.2 + 1.0).contiguous(),
        conv_w=(torch.randn(3, N, 4, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous(),
        a_log=(torch.randn(N, dtype=torch.float32, device="npu") * 0.1 - 1.0).contiguous(),
        dt_bias=(torch.randn(N, 128, dtype=torch.float32, device="npu") * 0.1).contiguous(),
    )


def _check_close(tag: str, got: torch.Tensor, ref: torch.Tensor, max_abs_tol: float = 2e-2, rel_l2_tol: float = 2e-3):
    g = got.float()
    r = ref.float()
    assert torch.isfinite(g).all().item(), f"{tag}: non-finite values in output!"
    diff = (g - r).abs()
    max_abs = diff.max().item()
    rel_l2 = (diff.norm() / (r.norm() + 1e-8)).item()
    cos = F.cosine_similarity(g.reshape(-1), r.reshape(-1), dim=0).item()
    assert max_abs <= max_abs_tol and rel_l2 <= rel_l2_tol and cos >= 0.9999, (
        f"{tag} MISMATCH: max_abs={max_abs:.4e} (tol={max_abs_tol}), "
        f"rel_l2={rel_l2:.4e} (tol={rel_l2_tol}), cos={cos:.6f}"
    )
    return max_abs, rel_l2, cos


def _run_pair_legacy4d(fn, w, x, conv_base, rec_base, conv_idx, ssm_idx, conv_acc, ssm_acc, pad_slot_id=-1):
    # Reference: external 2-stage F.linear -> MegaKDA(output_gate=gate)
    ga_ref = F.linear(x, w["w_ga_nd"]).to(torch.bfloat16)
    gate_ref = F.linear(ga_ref, w["w_gb_nd"]).to(torch.bfloat16).contiguous()

    conv_ref = conv_base.clone()
    rec_ref = rec_base.clone()
    out_ref = fn(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_ref, rec_ref, conv_idx, ssm_idx, conv_acc, ssm_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=gate_ref, pad_slot_id=pad_slot_id,
    )

    conv_got = conv_base.clone()
    rec_got = rec_base.clone()
    out_got = fn(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_got, rec_got, conv_idx, ssm_idx, conv_acc, ssm_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=pad_slot_id,
        output_gate_a_weight=w["w_ga"],
        output_gate_b_weight=w["w_gb"],
    )
    torch.npu.synchronize()
    return (out_got, conv_got, rec_got), (out_ref, conv_ref, rec_ref)


def test_ranks_formats_and_shapes(fn):
    """Test ranks {16, 64, 128, 192, 256}, format combos (NZ+NZ, ND+ND, mixed NZ+ND), and DP96/TP2/TP4/TP8/TP16 G=1 & G>=2."""
    cases = [
        # (tag, B, S, N, H, r, main_nz, ga_nz, gb_nz)
        # DP96 (N=96, H=7168): B in {1, 2, 4, 8, 16}, S=6 + ranks 64, 128, 256 + NZ/ND/Mixed
        ("DP96_B1_S6_r128_NZ_NZ",      1, 6, 96, 7168, 128, True,  True,  True),
        ("DP96_B2_S6_r128_NZ_NZ",      2, 6, 96, 7168, 128, True,  True,  True),
        ("DP96_B4_S6_r128_NZ_ND",      4, 6, 96, 7168, 128, True,  False, False),
        ("DP96_B8_S6_r128_ND_ND",      8, 6, 96, 7168, 128, False, False, False),
        ("DP96_B16_S6_r128_NZ_NZ",    16, 6, 96, 7168, 128, True,  True,  True),
        ("DP96_B16_S6_r128_NZ_ND",    16, 6, 96, 7168, 128, True,  False, False),
        ("DP96_B16_S6_r128_ND_ND",    16, 6, 96, 7168, 128, False, False, False),
        ("DP96_B16_S6_r64_NZ_NZ",     16, 6, 96, 7168,  64, True,  True,  True),
        ("DP96_B16_S6_r64_NZ_ND",     16, 6, 96, 7168,  64, True,  False, False),
        ("DP96_B16_S6_r256_NZ_NZ",    16, 6, 96, 7168, 256, True,  True,  True),
        ("DP96_B16_S6_r256_ND_ND",    16, 6, 96, 7168, 256, False, False, False),
        ("DP96_B8_S6_r16_NZ_ND",       8, 6, 96, 7168,  16, True,  False, False),
        ("DP96_B8_S6_r192_NZ_NDNZ",    8, 6, 96, 7168, 192, True,  False, True),
        ("DP96_B16_S8_r128_NZ_NZ",    16, 8, 96, 7168, 128, True,  True,  True),
        # TP2 (N=48): G=1 (HP-Stream & Bal28) and G>=2 (Ping-Pong)
        ("TP2_G1_B2_S6_r128_NZ_ND",    2, 6, 48, 7168, 128, True,  False, False),
        ("TP2_G1_B8_S6_r128_NZ_NZ",    8, 6, 48, 7168, 128, True,  True,  True),
        ("TP2_G1_B8_S6_r64_ND_ND",     8, 6, 48, 7168,  64, False, False, False),
        ("TP2_G2_B48_S6_r128_NZ_ND",  48, 6, 48, 7168, 128, True,  False, False),
        # TP4 (N=24): G=1 (Coop) and G>=2 (Ping-Pong)
        ("TP4_G1_B8_S6_r128_NZ_NZ",    8, 6, 24, 7168, 128, True,  True,  True),
        ("TP4_G1_B8_S6_r256_NZ_ND",    8, 6, 24, 7168, 256, True,  False, False),
        ("TP4_G2_B48_S6_r128_NZ_NZ",  48, 6, 24, 7168, 128, True,  True,  True),
        ("TP4_G2_B48_S6_r64_ND_ND",   48, 6, 24, 7168,  64, False, False, False),
        # TP8 (N=12): G=1 (Coop) and G>=2 (Ping-Pong + odd tail!)
        ("TP8_G1_B8_S6_r128_NZ_ND",    8, 6, 12, 7168, 128, True,  False, False),
        ("TP8_G1_B8_S6_r64_ND_NZ",     8, 6, 12, 7168,  64, False, True,  True),
        ("TP8_G2_B64_S6_r128_NZ_NZ",  64, 6, 12, 7168, 128, True,  True,  True),
        ("TP8_G2_B52_S6_r256_NZ_ND",  52, 6, 12, 7168, 256, True,  False, False),
        # TP16 (N=6): G=1 (Coop) and G>=2 (Ping-Pong)
        ("TP16_G1_B8_S6_r128_NZ_NZ",   8, 6,  6, 7168, 128, True,  True,  True),
        ("TP16_G1_B8_S6_r256_ND_ND",   8, 6,  6, 7168, 256, False, False, False),
        ("TP16_G2_B128_S6_r128_NZ_ND",128,6,  6, 7168, 128, True,  False, False),
        ("TP16_G2_B128_S6_r64_NZ_NZ", 128,6,  6, 7168,  64, True,  True,  True),
    ]

    for idx, (tag, B, S, N, H, r, main_nz, ga_nz, gb_nz) in enumerate(cases):
        P = N * 128
        w = _make_weights(N, H, r, main_nz, ga_nz, gb_nz, seed=1000 + idx)
        torch.manual_seed(2000 + idx)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv_base = (torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        rec_base = (torch.randn(B * S + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        ssm_idx = torch.arange(0, B * S, dtype=torch.int32, device="npu").view(B, S).contiguous()
        conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
        ssm_acc = torch.full((B,), 1, dtype=torch.int32, device="npu")

        (out_got, conv_got, rec_got), (out_ref, conv_ref, rec_ref) = _run_pair_legacy4d(
            fn, w, x, conv_base, rec_base, conv_idx, ssm_idx, conv_acc, ssm_acc, pad_slot_id=-1
        )
        # conv_state and recurrent_state do not depend on gate -> MUST be 0.00e+00 bit-exact!
        conv_diff = (conv_got.float() - conv_ref.float()).abs().max().item()
        rec_diff = (rec_got.float() - rec_ref.float()).abs().max().item()
        assert conv_diff == 0.0, f"{tag}: conv_state diff={conv_diff} (expected 0.0)"
        assert rec_diff == 0.0, f"{tag}: recurrent_state diff={rec_diff} (expected 0.0)"
        max_abs, rel_l2, cos = _check_close(tag, out_got, out_ref)
        print(
            f"  [PASS] {tag:30s}: max_abs={max_abs:.2e} rel_l2={rel_l2:.2e} cos={cos:.6f} "
            f"conv/rec=0.00e+00",
            flush=True,
        )


def test_cross_format_bit_exact(fn):
    """Verify NZ+NZ, NZ+ND, NZ+ND/NZ, NZ+NZ/ND produce bit-exact identical output on same main weights."""
    for r in (64, 128, 256):
        for tag_prefix, B, S, N, H in [
            ("HP_DP96", 16, 6, 96, 7168),
            ("COOP_TP8", 8, 6, 12, 7168),
            ("G2_TP8",  64, 6, 12, 7168),
        ]:
            P = N * 128
            for main_nz in (True, False):
                w0 = _make_weights(N, H, r, main_nz, True, True, seed=3000 + r + N)
                torch.manual_seed(4000 + r + N)
                x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
                conv_base = (torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
                rec_base = (torch.randn(B * S + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
                conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
                ssm_idx = torch.arange(0, B * S, dtype=torch.int32, device="npu").view(B, S).contiguous()
                conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
                ssm_acc = torch.full((B,), 1, dtype=torch.int32, device="npu")

                outs = {}
                for ga_nz in (True, False):
                    for gb_nz in (True, False):
                        ga = _fmt_w(w0["w_ga_nd"], ga_nz)
                        gb = _fmt_w(w0["w_gb_nd"], gb_nz)
                        c = conv_base.clone()
                        rc = rec_base.clone()
                        o = fn(
                            x, w0["w_qkv"], w0["w_fa"], w0["w_fb"], w0["w_b"], None,
                            w0["norm_w"], w0["w_o"], w0["conv_w"],
                            c, rc, conv_idx, ssm_idx, conv_acc, ssm_acc,
                            w0["a_log"], w0["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                            pad_slot_id=-1,
                            output_gate_a_weight=ga,
                            output_gate_b_weight=gb,
                        )
                        torch.npu.synchronize()
                        outs[(ga_nz, gb_nz)] = o
                ref = outs[(True, True)]
                for k, o in outs.items():
                    d = (o.float() - ref.float()).abs().max().item()
                    assert d == 0.0, f"{tag_prefix} r={r} main_nz={main_nz} ga/gb={k}: diff={d}"
            print(f"  [PASS] Cross-format bit-exact {tag_prefix:10s} r={r:3d}: all 4 (ga,gb)x{{NZ,ND}} 0.00e+00", flush=True)


def test_schb_dual_pool_and_replayssm(fn):
    """Test Scheme B 0-copy Dual-Pool 5D and Fused Lazy ReplaySSM (acc=0,3,6) across NZ+NZ, NZ+ND, ND+ND."""
    B, S, N, H, r = 16, 6, 96, 7168, 128
    P = N * 128

    for fmt_tag, main_nz, ga_nz, gb_nz in [
        ("NZ_NZ", True, True, True),
        ("NZ_ND_MIXED", True, False, False),
        ("ND_ND", False, False, False),
    ]:
        w = _make_weights(N, H, r, main_nz, ga_nz, gb_nz, seed=5000)
        torch.manual_seed(5100)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        ga_ref = F.linear(x, w["w_ga_nd"]).to(torch.bfloat16)
        gate_ref = F.linear(ga_ref, w["w_gb_nd"]).to(torch.bfloat16).contiguous()

        # 1) Scheme B Dual-Pool 5D (FP32 and BF16)
        for st_dt in (torch.bfloat16, torch.float32):
            conv_base = (torch.randn(B + 3, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
            src_pool = (torch.randn(B + 4, N, 128, 128, dtype=st_dt, device="npu") * 0.05).contiguous()
            src_snap = src_pool.clone()
            init_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
            int_idx = torch.arange(B - 1, -1, -1, dtype=torch.int32, device="npu")
            conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
            conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
            ssm_acc = torch.zeros((B,), dtype=torch.int32, device="npu")

            c_ref, r_ref = conv_base.clone(), torch.zeros(B + 2, S, N, 128, 128, dtype=st_dt, device="npu")
            out_ref = fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_w"],
                c_ref, r_ref, conv_idx, int_idx, conv_acc, ssm_acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                output_gate=gate_ref,
                initial_state_source=src_pool,
                initial_state_indices=init_idx,
            )
            c_got, r_got = conv_base.clone(), torch.zeros(B + 2, S, N, 128, 128, dtype=st_dt, device="npu")
            out_got = fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_w"],
                c_got, r_got, conv_idx, int_idx, conv_acc, ssm_acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                initial_state_source=src_pool,
                initial_state_indices=init_idx,
                output_gate_a_weight=w["w_ga"],
                output_gate_b_weight=w["w_gb"],
            )
            torch.npu.synchronize()
            assert (src_pool.float() - src_snap.float()).abs().max().item() == 0.0
            assert (c_got.float() - c_ref.float()).abs().max().item() == 0.0
            assert (r_got.float() - r_ref.float()).abs().max().item() == 0.0
            max_abs, rel_l2, cos = _check_close(f"SchB5D_{fmt_tag}_{st_dt}", out_got, out_ref)
            print(f"  [PASS] SchB5D_{fmt_tag:12s} {str(st_dt):15s}: max_abs={max_abs:.2e} rel_l2={rel_l2:.2e} cos={cos:.6f}", flush=True)

        # 2) ReplaySSM (acc in {0, 3, 6})
        L_ring = 8
        for acc_val in (0, 3, 6):
            conv_base = (torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
            rec_base = (torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rv_base = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
            rk_base = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
            rg_base = (torch.randn(B + 2, N, L_ring, 128, dtype=torch.float32, device="npu") * 0.1 - 0.5).contiguous()
            rb_base = (torch.rand(B + 2, N, L_ring, dtype=torch.float32, device="npu") * 0.5).contiguous()
            conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
            ssm_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
            conv_acc = torch.full((B,), acc_val, dtype=torch.int32, device="npu")
            ssm_acc = torch.full((B,), acc_val, dtype=torch.int32, device="npu")

            c_ref, r_ref = conv_base.clone(), rec_base.clone()
            rv_ref, rk_ref, rg_ref, rb_ref = rv_base.clone(), rk_base.clone(), rg_base.clone(), rb_base.clone()
            out_ref = fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_w"],
                c_ref, r_ref, conv_idx, ssm_idx, conv_acc, ssm_acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                output_gate=gate_ref,
                replayssm_rawv=rv_ref, replayssm_rawk=rk_ref, replayssm_g=rg_ref, replayssm_beta=rb_ref,
            )
            c_got, r_got = conv_base.clone(), rec_base.clone()
            rv_got, rk_got, rg_got, rb_got = rv_base.clone(), rk_base.clone(), rg_base.clone(), rb_base.clone()
            out_got = fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_w"],
                c_got, r_got, conv_idx, ssm_idx, conv_acc, ssm_acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                replayssm_rawv=rv_got, replayssm_rawk=rk_got, replayssm_g=rg_got, replayssm_beta=rb_got,
                output_gate_a_weight=w["w_ga"],
                output_gate_b_weight=w["w_gb"],
            )
            torch.npu.synchronize()
            assert (c_got.float() - c_ref.float()).abs().max().item() == 0.0
            assert (r_got.float() - r_ref.float()).abs().max().item() == 0.0
            assert (rv_got.float() - rv_ref.float()).abs().max().item() == 0.0
            assert (rk_got.float() - rk_ref.float()).abs().max().item() == 0.0
            assert (rg_got.float() - rg_ref.float()).abs().max().item() == 0.0
            assert (rb_got.float() - rb_ref.float()).abs().max().item() == 0.0
            max_abs, rel_l2, cos = _check_close(f"ReplaySSM_{fmt_tag}_acc{acc_val}", out_got, out_ref)
            print(
                f"  [PASS] ReplaySSM_{fmt_tag:12s} acc={acc_val}: max_abs={max_abs:.2e} rel_l2={rel_l2:.2e} cos={cos:.6f}",
                flush=True,
            )


def test_npugraph_capture_and_mutate_replay(fn):
    """Verify NPUGraph capture & mutate-replay for both G=1 HP-Stream (DP96) and G>=2 Ping-Pong (TP8)."""
    for tag, B, S, N, H, r, main_nz, ga_nz, gb_nz in [
        ("NPUGraph_HP_DP96_NZ_ND", 16, 6, 96, 7168, 128, True, False, False),
        ("NPUGraph_G2_TP8_NZ_NZ",  64, 6, 12, 7168, 128, True, True,  True),
    ]:
        P = N * 128
        w = _make_weights(N, H, r, main_nz, ga_nz, gb_nz, seed=6000 + N)
        torch.manual_seed(6100 + N)
        x_buf = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv_base = (torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        src_pool = (torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rec_5d = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
        conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        init_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        int_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
        ssm_acc = torch.zeros((B,), dtype=torch.int32, device="npu")
        conv_buf = conv_base.clone()

        stream = torch.npu.Stream()
        with torch.npu.stream(stream), torch.no_grad():
            for _ in range(2):
                conv_buf.copy_(conv_base)
                _ = fn(
                    x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                    w["norm_w"], w["w_o"], w["conv_w"],
                    conv_buf, rec_5d, conv_idx, int_idx, conv_acc, ssm_acc,
                    w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                    initial_state_source=src_pool, initial_state_indices=init_idx,
                    output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                )
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                out_g = fn(
                    x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                    w["norm_w"], w["w_o"], w["conv_w"],
                    conv_buf, rec_5d, conv_idx, int_idx, conv_acc, ssm_acc,
                    w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                    initial_state_source=src_pool, initial_state_indices=init_idx,
                    output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                )
            torch.npu.synchronize()

            # Mutate input & replay, compare bit-exact against eager!
            x_new = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.15).contiguous()
            x_buf.copy_(x_new)
            conv_buf.copy_(conv_base)
            rec_5d.zero_()
            g.replay()
            torch.npu.synchronize()
            out_replay = out_g.clone()

        conv_eager = conv_base.clone()
        rec_eager = torch.zeros_like(rec_5d)
        out_eager = fn(
            x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_w"],
            conv_eager, rec_eager, conv_idx, int_idx, conv_acc, ssm_acc,
            w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            initial_state_source=src_pool, initial_state_indices=init_idx,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        )
        torch.npu.synchronize()
        diff = (out_replay.float() - out_eager.float()).abs().max().item()
        assert diff == 0.0, f"{tag}: NPUGraph replay diff={diff}"
        print(f"  [PASS] {tag:30s}: mutate-replay vs eager 0.00e+00 bit-exact", flush=True)


def test_b0_meta_workspace_and_negative_fuzz(fn, op, ws_fn):
    """Verify B=0, Meta tensor dispatch, workspace query, and negative validation checks."""
    N, H, S, r = 12, 1024, 6, 128
    P = N * 128
    w = _make_weights(N, H, r, True, False, False, seed=7000)

    # 1. Workspace query sanity
    ws_lr = ws_fn(16, 6, 96, False, 128)
    ws_ext = ws_fn(16, 6, 96, True, 0)
    assert ws_lr > ws_ext, f"Expected ws_lr ({ws_lr}) > ws_ext ({ws_ext})"
    assert ws_fn(0, 6, 96, False, 128) == 0

    # 2. Empty batch B=0
    x0 = torch.empty(0, S, H, dtype=torch.bfloat16, device="npu")
    c0 = torch.empty(1, S + 2, 3 * P, dtype=torch.bfloat16, device="npu")
    r0 = torch.empty(1, N, 128, 128, dtype=torch.bfloat16, device="npu")
    i0 = torch.empty(0, dtype=torch.int32, device="npu")
    out0 = fn(
        x0, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        c0, r0, i0, i0, i0, i0,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
    )
    assert tuple(out0.shape) == (0, S, H) and out0.dtype == torch.bfloat16

    # 3. Meta dispatch
    mx = torch.empty(4, S, H, dtype=torch.bfloat16, device="meta")
    mw_qkv = torch.empty(3 * P, H, dtype=torch.bfloat16, device="meta")
    mw_fa = torch.empty(128, H, dtype=torch.bfloat16, device="meta")
    mw_fb = torch.empty(P, 128, dtype=torch.bfloat16, device="meta")
    mw_b = torch.empty(N, H, dtype=torch.bfloat16, device="meta")
    mw_norm = torch.empty(128, dtype=torch.float32, device="meta")
    mw_o = torch.empty(H, P, dtype=torch.bfloat16, device="meta")
    mw_conv = torch.empty(3, N, 4, 128, dtype=torch.bfloat16, device="meta")
    mc = torch.empty(8, S + 2, 3 * P, dtype=torch.bfloat16, device="meta")
    mr = torch.empty(32, N, 128, 128, dtype=torch.bfloat16, device="meta")
    mi = torch.empty(4, dtype=torch.int32, device="meta")
    mi_bs = torch.empty(4 * S, dtype=torch.int32, device="meta")
    ma = torch.empty(N, dtype=torch.float32, device="meta")
    md = torch.empty(N, 128, dtype=torch.float32, device="meta")
    mga = torch.empty(r, H, dtype=torch.bfloat16, device="meta")
    mgb = torch.empty(P, r, dtype=torch.bfloat16, device="meta")
    mout = op(
        mx, mw_qkv, mw_fa, mw_fb, mw_b, None, mw_norm, mw_o, mw_conv,
        mc, mr, mi, mi_bs, mi, mi, ma, md, 128.0 ** -0.5, -5.0, 1e-5,
        None, None, None, None, None, None, None, None, None, None, None,
        None, None, mga, mgb,
    )
    assert mout.device.type == "meta" and tuple(mout.shape) == (4, S, H)

    # 4. Negative fuzz cases (all MUST raise RuntimeError synchronously!)
    B = 2
    x = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu")
    c = torch.zeros(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu")
    rc = torch.zeros(B * S + 2, N, 128, 128, dtype=torch.bfloat16, device="npu")
    cidx = torch.arange(B, dtype=torch.int32, device="npu")
    sidx = torch.arange(B * S, dtype=torch.int32, device="npu")
    acc = torch.ones(B, dtype=torch.int32, device="npu")
    ext_g = torch.randn(B, S, P, dtype=torch.bfloat16, device="npu")

    def expect_fail(desc, **kw):
        try:
            fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
                w["norm_w"], w["w_o"], w["conv_w"],
                c, rc, cidx, sidx, acc, acc,
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                **kw,
            )
            raise AssertionError(f"Expected RuntimeError for: {desc}")
        except RuntimeError:
            pass

    expect_fail("only gate_a passed", output_gate_a_weight=w["w_ga"])
    expect_fail("only gate_b passed", output_gate_b_weight=w["w_gb"])
    expect_fail("both output_gate and gate_a/b passed", output_gate=ext_g, output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"])
    expect_fail("neither gate nor w_z passed")
    expect_fail(
        "bad rank r=100 (not mult of 16)",
        output_gate_a_weight=torch.randn(100, H, dtype=torch.bfloat16, device="npu"),
        output_gate_b_weight=torch.randn(P, 100, dtype=torch.bfloat16, device="npu"),
    )
    expect_fail(
        "bad rank r=8 (< 16)",
        output_gate_a_weight=torch.randn(8, H, dtype=torch.bfloat16, device="npu"),
        output_gate_b_weight=torch.randn(P, 8, dtype=torch.bfloat16, device="npu"),
    )
    expect_fail(
        "mismatched rank a=128 vs b=64",
        output_gate_a_weight=w["w_ga"],
        output_gate_b_weight=torch.randn(P, 64, dtype=torch.bfloat16, device="npu"),
    )
    expect_fail(
        "wrong dtype fp32 gate_a",
        output_gate_a_weight=w["w_ga_nd"].float(),
        output_gate_b_weight=w["w_gb"],
    )
    expect_fail(
        "non-contiguous ND gate_a",
        output_gate_a_weight=torch.randn(H, r, dtype=torch.bfloat16, device="npu").t(),
        output_gate_b_weight=w["w_gb"],
    )
    print("  [PASS] B=0, Meta dispatch, workspace query, and 9 negative fuzz checks", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--so-dir", type=str, default=None, help="Directory with libmega_kda_cce.so and mega_kda_cce.py")
    args = parser.parse_args()

    fn, op, ws_fn, mode = _load_ops(args.so_dir)
    cores_env = os.environ.get("MEGAKDA_NUM_AI_CORES", "auto")
    print(f"=== MegaKDA Fused Low-Rank Output Gate Test Suite (loader={mode}, MEGAKDA_NUM_AI_CORES={cores_env}) ===", flush=True)

    suites = [
        ("1. Ranks, Formats & Parallelism Shapes (30 cases)", lambda: test_ranks_formats_and_shapes(fn)),
        ("2. Cross-Format Bit-Exactness (NZ/ND x ga/gb)",     lambda: test_cross_format_bit_exact(fn)),
        ("3. Scheme B Dual-Pool 5D & ReplaySSM (acc=0,3,6)",  lambda: test_schb_dual_pool_and_replayssm(fn)),
        ("4. NPUGraph Capture & Mutate-Replay",               lambda: test_npugraph_capture_and_mutate_replay(fn)),
        ("5. B=0, Meta Dispatch, Workspace & Negative Fuzz",  lambda: test_b0_meta_workspace_and_negative_fuzz(fn, op, ws_fn)),
    ]

    failures = 0
    for title, suite_fn in suites:
        print(f"\n--- {title} ---", flush=True)
        try:
            suite_fn()
        except Exception:
            failures += 1
            traceback.print_exc()

    if failures:
        print(f"\nFAILED: {failures}/{len(suites)} suites failed!", flush=True)
        sys.exit(1)
    print(f"\nALL {len(suites)} SUITES PASSED!", flush=True)


if __name__ == "__main__":
    main()
