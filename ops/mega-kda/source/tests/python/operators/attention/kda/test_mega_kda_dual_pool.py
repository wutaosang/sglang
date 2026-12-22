#!/usr/bin/env python3
"""Comprehensive bit-exact & contract verification for MegaKDA v5.7:
  - Scheme B Zero-Copy Dual-Pool Legacy (`initial_state_source` + `initial_state_indices`)
  - Native 5D `intermediate_ssm` (`[R_int, L>=S, N, 128, 128]` with `[B]` `ssm_state_indices`)
  - All 4 `(init_dtype, rec_dtype) in {FP32, BF16}^2` combinations (including cross-dtype!)
  - All 3 kernel dispatch regimes (G==1 HP-Stream, G==1 Small-N Coop, G>=2 Ping-Pong)
  - Zero-copy strided head-group views & `conv_state[:, -(S+2):, :]`
  - Padded slots (`-1`), active slot `0`, `B=0`, `int64` indices, Meta/FakeTensor, NPUGraph, negative fuzzing

Usage:
  python3 tests/test_mega_kda_dual_pool.py
  python3 tests/test_mega_kda_dual_pool.py --so-dir /path/to/libmega_kda_cce_dir
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def _load_op(so_dir: str | None):
    if so_dir:
        so_path = Path(so_dir) / "libmega_kda_cce.so"
        if not so_path.is_file():
            raise FileNotFoundError(f"libmega_kda_cce.so not found in {so_dir}")
        sys.path.insert(0, str(Path(so_dir)))
        import mega_kda_cce as dropin

        dropin.load_library(str(so_path))
        return dropin.mega_recurrent_kda, torch.ops.cce.mega_recurrent_kda, "sgl-kernel-npu"
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "python"))
    import mega_kda_cce

    return mega_kda_cce.mega_recurrent_kda, torch.ops.megakda_cce.mega_recurrent_kda, "mega_kda_cce"


def _make_weights(N: int, H: int, use_nz: bool, seed: int = 123):
    torch.manual_seed(seed)
    P = N * 128

    def mk_w(out_c, in_c):
        w = torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))
        w = w.contiguous()
        return torch_npu.npu_format_cast(w, 29) if use_nz else w

    return dict(
        w_qkv=mk_w(3 * P, H),
        w_fa=mk_w(128, H),
        w_fb=mk_w(P, 128),
        w_b=mk_w(N, H),
        w_z=mk_w(P, H),
        w_o=mk_w(H, P),
        norm_w=torch.randn(128, dtype=torch.float32, device="npu") * 0.2 + 1.0,
        conv_w=torch.randn(3, N, 4, 128, dtype=torch.bfloat16, device="npu") * 0.1,
        a_log=torch.randn(N, dtype=torch.float32, device="npu") * 0.1 - 1.0,
        dt_bias=torch.randn(N, 128, dtype=torch.float32, device="npu") * 0.1,
    )


def _call_legacy_4d_ref(fn, w, x, conv_st, rec_st, conv_idx, ssm_idx_bs, conv_acc, ssm_acc, ext_gate, pad_slot_id=0):
    return fn(
        x,
        w["w_qkv"],
        w["w_fa"],
        w["w_fb"],
        w["w_b"],
        w["w_z"] if ext_gate is None else None,
        w["norm_w"],
        w["w_o"],
        w["conv_w"],
        conv_st,
        rec_st,
        conv_idx,
        ssm_idx_bs,
        conv_acc,
        ssm_acc,
        w["a_log"],
        w["dt_bias"],
        128.0 ** -0.5,
        -5.0,
        1e-5,
        output_gate=ext_gate,
        pad_slot_id=pad_slot_id,
    )


def test_4_dtype_combos_and_shapes(fn):
    """Bit-exactness across all 4 (init_dtype, rec_dtype) x {4D, 5D} x {NZ, ND} x {ext0, ext1} x {S=1,6,8} x {G=1,G>=2}."""
    configs = [
        # (tag, B, S, N, H, use_nz, use_ext, L_int, conv_dtype)
        ("HP_NZ_ext1_S6",     16, 6, 96, 7168, True,  True,  6, torch.bfloat16),
        ("HP_ND_ext1_S6",     16, 6, 96, 7168, False, True,  8, torch.bfloat16),
        ("HP_NZ_ext1_S8",     16, 8, 96, 7168, True,  True,  8, torch.float32),
        ("HP_ND_ext0_S6",     16, 6, 48, 2048, False, False, 6, torch.bfloat16),
        ("COOP_NZ_ext1_S1",    8, 1, 12, 1024, True,  True,  2, torch.bfloat16),
        ("COOP_ND_ext0_S6",    4, 6,  6,  512, False, False, 6, torch.float32),
        ("PINGPONG_NZ_S8",    48, 8, 24, 1024, True,  True,  8, torch.bfloat16),
        ("PINGPONG_ND_S6",    48, 6, 24, 1024, False, True,  6, torch.bfloat16),
    ]
    dtype_combos = [
        (torch.float32,  torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32,  torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ]

    for ci, (tag, B, S, N, H, use_nz, use_ext, L_int, conv_dt) in enumerate(configs):
        P = N * 128
        w = _make_weights(N, H, use_nz, seed=100 + ci)
        torch.manual_seed(200 + ci)
        x = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1
        ext_gate = (torch.randn(B, S, P, dtype=torch.bfloat16, device="npu") * 0.1) if use_ext else None
        L_conv = S + 2
        conv_base = torch.randn(B + 3, L_conv, 3 * P, dtype=conv_dt, device="npu") * 0.1
        # Include active slot 0!
        conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
        ssm_acc_ref = torch.full((B,), 1, dtype=torch.int32, device="npu")

        # Build both FP32 and BF16 single-pool 4D references (slot 0 active, pad_slot_id=-1)
        R_src = B + 4
        init_f32_pool = torch.randn(R_src, N, 128, 128, dtype=torch.float32, device="npu") * 0.05
        init_bf16_pool = init_f32_pool.to(torch.bfloat16).contiguous()
        init_idx = torch.tensor([(b * 3 + 1) % R_src for b in range(B)], dtype=torch.int32, device="npu")
        # Ensure slot 0 is actively exercised by request 0!
        init_idx[0] = 0

        refs = {}
        for ref_dt, src_pool in [(torch.float32, init_f32_pool), (torch.bfloat16, init_bf16_pool)]:
            # 4D ref pool has B*S slots; pre-populate slot b*S+0 with src_pool[init_idx[b]]
            ref_rec = torch.zeros(B * S, N, 128, 128, dtype=ref_dt, device="npu")
            for b in range(B):
                ref_rec[b * S].copy_(src_pool[init_idx[b]])
            ref_ssm_idx = torch.arange(0, B * S, dtype=torch.int32, device="npu").view(B, S).contiguous()
            ref_conv = conv_base.clone()
            ref_out = _call_legacy_4d_ref(
                fn, w, x, ref_conv, ref_rec, conv_idx, ref_ssm_idx, conv_acc, ssm_acc_ref, ext_gate, pad_slot_id=-1
            )
            torch.npu.synchronize()
            refs[ref_dt] = (ref_out, ref_conv, ref_rec.view(B, S, N, 128, 128))

        for init_dt, rec_dt in dtype_combos:
            src_pool = (init_f32_pool if init_dt == torch.float32 else init_bf16_pool).clone()
            src_snap = src_pool.clone()
            # Permuted 5D intermediate_ssm indices (including slot 0!)
            R_int = B + 3
            int_idx = torch.tensor([(B - 1 - b) for b in range(B)], dtype=torch.int32, device="npu")
            rec_5d = torch.full((R_int, L_int, N, 128, 128), 7.25, dtype=rec_dt, device="npu")
            conv_5d = conv_base.clone()

            # Test 5D Dual-Pool (default pad_slot_id -> -1!)
            out_5d = fn(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"],
                w["w_z"] if ext_gate is None else None,
                w["norm_w"], w["w_o"], w["conv_w"],
                conv_5d, rec_5d, conv_idx, int_idx, conv_acc,
                torch.zeros((B,), dtype=torch.int32, device="npu"),  # ignored in dual-pool!
                w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                output_gate=ext_gate,
                initial_state_source=src_pool,
                initial_state_indices=init_idx,
            )
            torch.npu.synchronize()

            # 1) initial_state_source MUST be 100% unmutated
            src_diff = (src_pool.float() - src_snap.float()).abs().max().item()
            assert src_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}): initial_state_source mutated by {src_diff}"

            # 2) Output & conv_state MUST match ref[init_dt] bit-for-bit (0.00e+00)!
            ref_out, ref_conv, ref_steps = refs[init_dt]
            out_diff = (out_5d.float() - ref_out.float()).abs().max().item()
            conv_diff = (conv_5d.float() - ref_conv.float()).abs().max().item()
            assert out_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}) 5D: out_diff={out_diff}"
            assert conv_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}) 5D: conv_diff={conv_diff}"

            # 3) Every step t=0..S-1 MUST match ref_steps (cast to rec_dt if FP32->BF16; or bf16-cast match if BF16->FP32)!
            got_steps = rec_5d[int_idx.long(), :S]  # [B, S, N, 128, 128]
            if init_dt == rec_dt:
                st_diff = (got_steps.float() - ref_steps.float()).abs().max().item()
                assert st_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}) 5D: state_diff={st_diff}"
            elif init_dt == torch.float32 and rec_dt == torch.bfloat16:
                expected_bf16 = ref_steps.to(torch.bfloat16)
                st_diff = (got_steps.float() - expected_bf16.float()).abs().max().item()
                assert st_diff == 0.0, f"{tag} (FP32->BF16) 5D: state_diff={st_diff}"
            else:
                # BF16 -> FP32: casting got FP32 snapshots to BF16 MUST match BF16->BF16 snapshots bit-for-bit!
                st_diff = (got_steps.to(torch.bfloat16).float() - ref_steps.float()).abs().max().item()
                assert st_diff == 0.0, f"{tag} (BF16->FP32) 5D: state_diff={st_diff}"

            # 4) Extra tail steps [S:L_int] and unused slots [B:R_int] MUST remain untouched (7.25)
            if L_int > S:
                tail_diff = (rec_5d[:, S:].float() - 7.25).abs().max().item()
                assert tail_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}): tail steps overwritten ({tail_diff})"
            unused_diff = (rec_5d[B:].float() - 7.25).abs().max().item()
            assert unused_diff == 0.0, f"{tag} ({init_dt}->{rec_dt}): unused slots overwritten ({unused_diff})"

            # 5) Also test 4D Dual-Pool on first config to verify 4D + initial_state_source!
            if ci in (0, 4, 6):
                rec_4d = torch.full((B * S + 2, N, 128, 128), -3.5, dtype=rec_dt, device="npu")
                ssm_idx_4d = torch.arange(0, B * S, dtype=torch.int32, device="npu").view(B, S).contiguous()
                conv_4d = conv_base.clone()
                out_4d = fn(
                    x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"],
                    w["w_z"] if ext_gate is None else None,
                    w["norm_w"], w["w_o"], w["conv_w"],
                    conv_4d, rec_4d, conv_idx, ssm_idx_4d, conv_acc,
                    torch.zeros((B,), dtype=torch.int32, device="npu"),
                    w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                    output_gate=ext_gate,
                    initial_state_source=src_pool,
                    initial_state_indices=init_idx,
                )
                torch.npu.synchronize()
                assert (out_4d.float() - out_5d.float()).abs().max().item() == 0.0
                assert (rec_4d[: B * S].view(B, S, N, 128, 128).float() - got_steps.float()).abs().max().item() == 0.0
                assert (rec_4d[B * S :].float() - (-3.5)).abs().max().item() == 0.0

        print(f"  [PASS] {tag:18s}: all 4 (init_dt->rec_dt) x 5D/4D 0.00e+00 bit-exact", flush=True)


def test_single_pool_5d_and_padding_and_views(fn):
    """Test single-pool 5D (varying num_accepted_tokens), padding (-1), conv slice [:, -(S+2):, :], head-group views, int64, B=0."""
    B, S, N_full, H = 8, 6, 48, 2048
    N = 24
    P_full = N_full * 128
    P = N * 128
    w = _make_weights(N, H, use_nz=True, seed=777)
    torch.manual_seed(778)
    x = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1
    ext_gate = torch.randn(B, S, P, dtype=torch.bfloat16, device="npu") * 0.1

    # 1. Single-pool 5D with varying num_accepted_tokens in [1..S] and L=S+2
    for dt in (torch.float32, torch.bfloat16):
        L_int = S + 2
        conv_base = torch.randn(B + 2, S + 4, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1
        # Zero-copy right-aligned conv view [:, -(S+2):, :]!
        conv_5d_full = conv_base.clone()
        conv_4d_full = conv_base.clone()
        conv_view_5d = conv_5d_full[:, -(S + 2) :, :]
        conv_view_4d = conv_4d_full[:, -(S + 2) :, :]
        conv_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
        conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
        ssm_acc = torch.tensor([1, 2, 3, 4, 5, 6, 2, 6], dtype=torch.int32, device="npu")

        rec_5d = torch.randn(B + 1, L_int, N, 128, 128, dtype=dt, device="npu") * 0.05
        # Build matching 4D pool
        rec_4d = rec_5d[:B, :S].reshape(B * S, N, 128, 128).clone()
        ssm_idx_4d = torch.arange(0, B * S, dtype=torch.int32, device="npu").view(B, S).contiguous()
        ssm_idx_5d = torch.arange(0, B, dtype=torch.int64, device="npu")  # also tests int64 auto-cast!

        out_4d = _call_legacy_4d_ref(
            fn, w, x, conv_view_4d, rec_4d, conv_idx, ssm_idx_4d, conv_acc, ssm_acc, ext_gate, pad_slot_id=-1
        )
        out_5d = fn(
            x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_w"],
            conv_view_5d, rec_5d, conv_idx.long(), ssm_idx_5d, conv_acc.long(), ssm_acc.long(),
            w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=ext_gate,
        )
        torch.npu.synchronize()
        assert (out_5d.float() - out_4d.float()).abs().max().item() == 0.0
        assert (conv_5d_full.float() - conv_4d_full.float()).abs().max().item() == 0.0
        # Verify prefix rows [0:2] of conv_5d_full untouched!
        assert (conv_5d_full[:, :2, :].float() - conv_base[:, :2, :].float()).abs().max().item() == 0.0
        assert (rec_5d[:B, :S].float() - rec_4d.view(B, S, N, 128, 128).float()).abs().max().item() == 0.0
    print("  [PASS] single-pool 5D + right-aligned conv view [:, -(S+2):, :] + int64 indices: 0.00e+00", flush=True)

    # 2. Padded slots (-1) in Dual-Pool + Strided head-group views (t[:, 12:36] & t[:, :, 12:36])
    R_src, R_int = B + 2, B + 2
    temporal_full = torch.randn(R_src, N_full, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05
    interm_full = torch.full((R_int, S, N_full, 128, 128), 5.5, dtype=torch.bfloat16, device="npu")
    temporal_snap = temporal_full.clone()
    conv_st = torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1
    conv_idx = torch.tensor([0, 1, -1, 3, 4, 5, 6, 7], dtype=torch.int32, device="npu")
    # Row 2: init=-1, out=-1 (full pad); Row 6: conv=6 & init=2 (valid!), out=-1 (skip state write only!)
    init_idx = torch.tensor([0, 1, -1, 3, 4, 5, 2, 7], dtype=torch.int32, device="npu")
    out_idx = torch.tensor([0, 1, -1, 3, 4, 5, -1, 7], dtype=torch.int32, device="npu")
    conv_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
    ssm_acc = torch.zeros((B,), dtype=torch.int32, device="npu")

    # Strided non-contiguous views along head dim [12:36]!
    temporal_view = temporal_full[:, 12:36, :, :]
    interm_view = interm_full[:, :, 12:36, :, :]
    assert not temporal_view.is_contiguous()
    assert not interm_view.is_contiguous()

    out_view = fn(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_st.clone(), interm_view, conv_idx, out_idx, conv_acc, ssm_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=ext_gate,
        initial_state_source=temporal_view,
        initial_state_indices=init_idx,
    )
    # Contiguous clone reference
    interm_contig = torch.full((R_int, S, N, 128, 128), 5.5, dtype=torch.bfloat16, device="npu")
    out_contig = fn(
        x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_st.clone(), interm_contig, conv_idx, out_idx, conv_acc, ssm_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=ext_gate,
        initial_state_source=temporal_view.contiguous(),
        initial_state_indices=init_idx,
    )
    torch.npu.synchronize()

    assert (out_view.float() - out_contig.float()).abs().max().item() == 0.0
    assert (interm_view.float() - interm_contig.float()).abs().max().item() == 0.0
    # Neighboring heads [:12] and [36:] MUST be untouched (5.5)!
    assert (interm_full[:, :, :12].float() - 5.5).abs().max().item() == 0.0
    assert (interm_full[:, :, 36:].float() - 5.5).abs().max().item() == 0.0
    # temporal_full MUST be 100% untouched!
    assert (temporal_full.float() - temporal_snap.float()).abs().max().item() == 0.0
    # Row 2 (init_idx == -1): output MUST be exact 0.0!
    assert out_view[2].abs().max().item() == 0.0
    # Row 6 (valid init_idx=2, out_idx=-1): output non-zero AND unused slots [2, 6, 8, 9] in interm untouched!
    assert out_view[6].abs().max().item() > 0.0
    for untouched_slot in (2, 6, 8, 9):
        assert (interm_full[untouched_slot].float() - 5.5).abs().max().item() == 0.0
    print("  [PASS] padded slots (-1) + strided head-group views (temporal[:,12:36] / interm[:,:,12:36]): 0.00e+00", flush=True)

    # 3. B = 0 graceful empty batch
    out_b0 = fn(
        torch.empty(0, S, H, dtype=torch.bfloat16, device="npu"),
        w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        torch.empty(0, S + 2, 3 * P, dtype=torch.bfloat16, device="npu"),
        torch.empty(0, S, N, 128, 128, dtype=torch.bfloat16, device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=torch.empty(0, S, P, dtype=torch.bfloat16, device="npu"),
        initial_state_source=torch.empty(0, N, 128, 128, dtype=torch.float32, device="npu"),
        initial_state_indices=torch.empty(0, dtype=torch.int32, device="npu"),
    )
    assert out_b0.shape == (0, S, H) and out_b0.dtype == torch.bfloat16
    print("  [PASS] B=0 graceful empty batch with 5D + Dual-Pool", flush=True)


def test_meta_and_npugraph_and_negative(fn, torch_op):
    B, S, N, H = 16, 6, 96, 7168
    P = N * 128

    # 1. Meta / FakeTensor dispatch
    def mk_meta(shape, dt):
        return torch.empty(shape, dtype=dt, device="meta")

    m_out = torch_op(
        mk_meta((B, S, H), torch.bfloat16),
        mk_meta((3 * P, H), torch.bfloat16),
        mk_meta((128, H), torch.bfloat16),
        mk_meta((P, 128), torch.bfloat16),
        mk_meta((N, H), torch.bfloat16),
        None,
        mk_meta((128,), torch.float32),
        mk_meta((H, P), torch.bfloat16),
        mk_meta((3, N, 4, 128), torch.bfloat16),
        mk_meta((B + 1, S + 2, 3 * P), torch.bfloat16),
        mk_meta((B + 1, S, N, 128, 128), torch.bfloat16),
        mk_meta((B,), torch.int32),
        mk_meta((B,), torch.int32),
        mk_meta((B,), torch.int32),
        mk_meta((B,), torch.int32),
        mk_meta((N,), torch.float32),
        mk_meta((N, 128), torch.float32),
        128.0 ** -0.5, -5.0, 1e-5,
        mk_meta((B, S, P), torch.bfloat16),
        None, None, None, None, None, None, None, None,
        mk_meta((B + 1, N, 128, 128), torch.float32),
        mk_meta((B,), torch.int32),
    )
    assert m_out.device.type == "meta" and m_out.shape == (B, S, H) and m_out.dtype == torch.bfloat16
    print("  [PASS] Meta/FakeTensor dispatch (5D + Dual-Pool FP32->BF16)", flush=True)

    # 2. NPUGraph capture & mutate-replay bit-exactness (B=16, S=6, N=96, H=7168)
    w = _make_weights(N, H, use_nz=True, seed=900)
    torch.manual_seed(901)
    x_buf = torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1
    g_buf = torch.randn(B, S, P, dtype=torch.bfloat16, device="npu") * 0.1
    conv_buf = torch.randn(B + 2, S + 2, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1
    src_buf = torch.randn(B + 2, N, 128, 128, dtype=torch.bfloat16, device="npu") * 0.05
    int_buf = torch.zeros(B + 2, S, N, 128, 128, dtype=torch.bfloat16, device="npu")
    c_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    s_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    i_idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    c_acc = torch.full((B,), S, dtype=torch.int32, device="npu")
    s_acc = torch.zeros((B,), dtype=torch.int32, device="npu")

    # Warmup
    for _ in range(3):
        fn(
            x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_w"],
            conv_buf, int_buf, c_idx, s_idx, c_acc, s_acc,
            w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=g_buf, initial_state_source=src_buf, initial_state_indices=i_idx,
        )
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out_buf = fn(
            x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
            w["norm_w"], w["w_o"], w["conv_w"],
            conv_buf, int_buf, c_idx, s_idx, c_acc, s_acc,
            w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=g_buf, initial_state_source=src_buf, initial_state_indices=i_idx,
        )
    torch.npu.synchronize()

    # Mutate ALL dynamic buffers + indices & replay
    torch.manual_seed(999)
    x_new = torch.randn_like(x_buf) * 0.1
    g_new = torch.randn_like(g_buf) * 0.1
    conv_new = torch.randn_like(conv_buf) * 0.1
    src_new = torch.randn_like(src_buf) * 0.05
    i_idx_new = torch.tensor([(b + 2) % (B + 2) for b in range(B)], dtype=torch.int32, device="npu")
    s_idx_new = torch.tensor([(B - 1 - b) for b in range(B)], dtype=torch.int32, device="npu")

    x_buf.copy_(x_new)
    g_buf.copy_(g_new)
    conv_buf.copy_(conv_new)
    src_buf.copy_(src_new)
    int_buf.zero_()
    i_idx.copy_(i_idx_new)
    s_idx.copy_(s_idx_new)
    graph.replay()
    torch.npu.synchronize()

    conv_eager = conv_new.clone()
    int_eager = torch.zeros_like(int_buf)
    out_eager = fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new, initial_state_source=src_new, initial_state_indices=i_idx_new,
    )
    torch.npu.synchronize()
    assert (out_buf.float() - out_eager.float()).abs().max().item() == 0.0
    assert (int_buf.float() - int_eager.float()).abs().max().item() == 0.0
    assert (conv_buf.float() - conv_eager.float()).abs().max().item() == 0.0
    print("  [PASS] NPUGraph capture + mutate-replay (B=16, S=6, N=96, H=7168 Dual-Pool 5D): 0.00e+00", flush=True)

    # 3. Negative contract fuzzing
    def expect_fail(desc, call):
        try:
            call()
            raise AssertionError(f"Expected RuntimeError for: {desc}")
        except RuntimeError:
            pass

    # (a) initial_state_source without initial_state_indices
    expect_fail("init_src without init_idx", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new, initial_state_source=src_new, initial_state_indices=None,
    ))
    # (b) initial_state_indices without initial_state_source
    expect_fail("init_idx without init_src", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new, initial_state_source=None, initial_state_indices=i_idx_new,
    ))
    # (c) 5D recurrent_state with L < S
    expect_fail("5D L < S", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, torch.zeros(B + 1, S - 1, N, 128, 128, dtype=torch.bfloat16, device="npu"),
        c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new, initial_state_source=src_new, initial_state_indices=i_idx_new,
    ))
    # (d) 5D recurrent_state with [B*S] ssm_state_indices
    expect_fail("5D with B*S indices", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, torch.arange(B * S, dtype=torch.int32, device="npu"), c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new, initial_state_source=src_new, initial_state_indices=i_idx_new,
    ))
    # (e) initial_state_source with FP16 dtype
    expect_fail("init_src FP16", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new,
        initial_state_source=torch.zeros(B + 1, N, 128, 128, dtype=torch.float16, device="npu"),
        initial_state_indices=i_idx_new,
    ))
    # (f) initial_state_source combined with ReplaySSM
    rv = torch.zeros(B + 1, N, 8, 128, dtype=torch.bfloat16, device="npu")
    rk = torch.zeros(B + 1, N, 8, 128, dtype=torch.bfloat16, device="npu")
    rg = torch.zeros(B + 1, N, 8, 128, dtype=torch.float32, device="npu")
    rb = torch.zeros(B + 1, N, 8, dtype=torch.float32, device="npu")
    expect_fail("init_src + ReplaySSM", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, src_new.clone(), c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new,
        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
        initial_state_source=src_new, initial_state_indices=i_idx_new,
    ))
    # (g) 5D recurrent_state combined with ReplaySSM
    expect_fail("5D + ReplaySSM", lambda: fn(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_b"], None,
        w["norm_w"], w["w_o"], w["conv_w"],
        conv_eager, int_eager, c_idx, s_idx_new, c_acc, s_acc,
        w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        output_gate=g_new,
        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
    ))
    print("  [PASS] 7/7 negative contract fuzz cases rejected synchronously on host", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-dir", default=None, help="Directory with libmega_kda_cce.so + mega_kda_cce.py")
    args = ap.parse_args()
    fn, torch_op, mode = _load_op(args.so_dir)
    print(f"=== MegaKDA v5.7 Dual-Pool & 5D intermediate_ssm Test Suite ({mode}) ===", flush=True)
    test_4_dtype_combos_and_shapes(fn)
    test_single_pool_5d_and_padding_and_views(fn)
    test_meta_and_npugraph_and_negative(fn, torch_op)
    print("ALL DUAL-POOL & 5D TESTS PASSED (0.00e+00 BIT-EXACT)!", flush=True)


if __name__ == "__main__":
    main()
