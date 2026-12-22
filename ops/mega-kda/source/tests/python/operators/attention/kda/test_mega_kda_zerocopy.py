#!/usr/bin/env python3
"""Comprehensive bit-exact (0.00e+00) verification for MegaKDA Zero-Copy features:
1. conv1d_weight zero-copy: [3,N,4,128] strided (4*P,512,1,4), raw [3*P,1,4], [3*P,4],
   [3,N,128,4], [4,3*P] strided (1,4), and sliced multi-head-group views across Coop,
   Multi-Group, and HP-Stream paths (with padded slot at si==0, BF16 & FP32 conv_state).
2. Decoupled BF16 A_log, dt_bias, and output_norm_weight vs .float() (0.00e+00 bit-exact).
3. Multi-head-group zero-copy [head_start, head_end) with full uncopied qkv_projection_weight
   [3*P_total, H] (504 MB), output_projection_weight [H, P_total] (ND/NZ & strided ND),
   decay_projection_b_weight, output_gate_projection_weight, beta_projection_weight,
   conv1d_weight, conv_state, output_gate, A_log, dt_bias across ALL AIC QKV paths
   (Coop, Dual-M G>=2, Bal28, HP-Stream) in both Full-ND and FRACTAL_NZ.
"""
import os
import sys
import torch
import torch_npu

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "sgl_kernel_npu", "python"))
from sgl_kernel_npu.operators.attention.kda import mega_kda_cce as mk


def to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def make_full_case(B: int, S: int, N: int, H: int = 7168, seed: int = 42,
                   weight_nd: bool = True, conv_f32: bool = False, rec_bf16: bool = True,
                   replay: bool = False, pad_first: bool = False):
    torch.manual_seed(seed)
    dev = "npu:0"
    P = N * 128
    L_conv = S + 2
    C_pool = B + 4
    R_pool = B * S + 4 if not replay else B + 4

    x = (torch.randn(B, S, H, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    w_qkv = (torch.randn(3 * P, H, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    w_fa = (torch.randn(128, H, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    w_fb = (torch.randn(P, 128, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    w_beta = (torch.randn(N, H, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    w_z = (torch.randn(P, H, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    w_o = (torch.randn(H, P, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    ext_gate = (torch.randn(B, S, P, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()

    if not weight_nd:
        w_qkv = to_nz(w_qkv)
        w_fa = to_nz(w_fa)
        w_fb = to_nz(w_fb)
        w_beta = to_nz(w_beta)
        w_z = to_nz(w_z)
        w_o = to_nz(w_o)

    # Raw PyTorch nn.Conv1d weight [3*P, 1, 4] BF16
    conv_w_raw = (torch.randn(3 * P, 1, 4, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
    # Contiguous [3, N, 4, 128] reference
    conv_w_ref = conv_w_raw.view(3, N, 128, 4).transpose(2, 3).contiguous()

    a_log_bf16 = (torch.randn(N, dtype=torch.bfloat16, device=dev) * 0.5 - 1.0).contiguous()
    dt_bias_bf16 = (torch.randn(N, 128, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
    norm_w_bf16 = (torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.3 + 1.0).contiguous()

    conv_dtype = torch.float32 if conv_f32 else torch.bfloat16
    rec_dtype = torch.bfloat16 if rec_bf16 else torch.float32
    conv_state = (torch.randn(C_pool, L_conv, 3 * P, dtype=conv_dtype, device=dev) * 0.1).contiguous()
    rec_state = (torch.randn(R_pool, N, 128, 128, dtype=rec_dtype, device=dev) * 0.05).contiguous()

    conv_idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    if pad_first:
        conv_idx[0] = -1 if replay else 0
    conv_acc = torch.full((B,), 1, dtype=torch.int32, device=dev)
    if replay:
        ssm_idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        if pad_first:
            ssm_idx[0] = -1
        num_acc = torch.full((B,), 3, dtype=torch.int32, device=dev)
        L_ring = 8
        rawv = (torch.randn(C_pool, N, L_ring, 128, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        rawk = (torch.randn(C_pool, N, L_ring, 128, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        rg = (torch.randn(C_pool, N, L_ring, 128, dtype=torch.float32, device=dev) * -0.1).contiguous()
        rb = (torch.rand(C_pool, N, L_ring, dtype=torch.float32, device=dev) * 0.5).contiguous()
    else:
        ssm_idx = torch.arange(1, B * S + 1, dtype=torch.int32, device=dev)
        if pad_first:
            ssm_idx[:S] = 0
        num_acc = torch.full((B,), 1, dtype=torch.int32, device=dev)
        rawv = rawk = rg = rb = None

    return dict(
        B=B, S=S, N=N, H=H, P=P, x=x,
        w_qkv=w_qkv, w_fa=w_fa, w_fb=w_fb, w_beta=w_beta, w_z=w_z, w_o=w_o,
        ext_gate=ext_gate, conv_w_raw=conv_w_raw, conv_w_ref=conv_w_ref,
        a_log_bf16=a_log_bf16, dt_bias_bf16=dt_bias_bf16, norm_w_bf16=norm_w_bf16,
        conv_state=conv_state, rec_state=rec_state,
        conv_idx=conv_idx, ssm_idx=ssm_idx, conv_acc=conv_acc, num_acc=num_acc,
        rawv=rawv, rawk=rawk, rg=rg, rb=rb,
        scale=128.0 ** -0.5, lower_bound=-5.0, eps=1e-5,
        pad_slot_id=(-1 if replay else 0),
    )


def run_op(c, conv_w, a_log, dt_bias, norm_w, use_ext_gate=True,
           w_qkv=None, w_fb=None, w_beta=None, w_z=None, w_o=None,
           ext_gate=None, conv_state=None, rec_state=None,
           rawv=None, rawk=None, rg=None, rb=None,
           head_start=None, head_end=None):
    cs = (c["conv_state"] if conv_state is None else conv_state).clone()
    rs = (c["rec_state"] if rec_state is None else rec_state).clone()
    rv = None if c["rawv"] is None else (c["rawv"] if rawv is None else rawv).clone()
    rk = None if c["rawk"] is None else (c["rawk"] if rawk is None else rawk).clone()
    g_r = None if c["rg"] is None else (c["rg"] if rg is None else rg).clone()
    b_r = None if c["rb"] is None else (c["rb"] if rb is None else rb).clone()
    out = mk.mega_recurrent_kda(
        c["x"],
        c["w_qkv"] if w_qkv is None else w_qkv,
        c["w_fa"],
        c["w_fb"] if w_fb is None else w_fb,
        c["w_beta"] if w_beta is None else w_beta,
        None if use_ext_gate else (c["w_z"] if w_z is None else w_z),
        norm_w,
        c["w_o"] if w_o is None else w_o,
        conv_w,
        cs, rs,
        c["conv_idx"], c["ssm_idx"], c["conv_acc"], c["num_acc"],
        a_log, dt_bias, c["scale"], c["lower_bound"], c["eps"],
        output_gate=(c["ext_gate"] if ext_gate is None else ext_gate) if use_ext_gate else None,
        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=g_r, replayssm_beta=b_r,
        pad_slot_id=c["pad_slot_id"],
        head_start=head_start, head_end=head_end,
    )
    torch.npu.synchronize()
    return out, cs, rs, g_r


def assert_bit_exact(a: torch.Tensor, b: torch.Tensor, name: str):
    diff = (a.float() - b.float()).abs().max().item()
    assert diff == 0.0, f"{name} mismatch: max_abs={diff}"


def test_conv1d_weight_zerocopy():
    print("\n=== [1] conv1d_weight Zero-Copy Layouts (0.00e+00 bit-exact) ===")
    configs = [
        ("Coop-ND-BF16cs-Pad0",    4,  6, 12, 7168, True,  False, True,  False, True),
        ("Coop-NZ-FP32cs",         4,  6, 12, 7168, False, True,  False, False, False),
        ("MultiGrp-ND-G2-Pad0",   32,  8, 12, 7168, True,  False, True,  False, True),
        ("HPStream-ND-N96-Pad0",  16,  6, 96, 7168, True,  False, True,  False, True),
        ("HPStream-NZ-N96-FP32",   8,  6, 96, 7168, False, True,  True,  True,  False),
    ]
    for label, B, S, N, H, nd, cf32, rbf16, rep, pad0 in configs:
        c = make_full_case(B, S, N, H, seed=101 + B + N, weight_nd=nd,
                           conv_f32=cf32, rec_bf16=rbf16, replay=rep, pad_first=pad0)
        a_f32 = c["a_log_bf16"].float()
        dt_f32 = c["dt_bias_bf16"].float()
        nw_f32 = c["norm_w_bf16"].float()

        ref_out, ref_cs, ref_rs, ref_g = run_op(c, c["conv_w_ref"], a_f32, dt_f32, nw_f32)
        w_raw = c["conv_w_raw"]
        variants = {
            "strided_[3,N,4,128]": w_raw.view(3, N, 128, 4).transpose(2, 3),
            "raw_[3*P,1,4]":       w_raw,
            "raw_[3*P,4]":         w_raw.squeeze(1),
            "raw_[3,N,128,4]":     w_raw.view(3, N, 128, 4),
            "strided_[4,3*P]":     w_raw.squeeze(1).t(),
        }
        assert variants["strided_[3,N,4,128]"].stride() == (4 * N * 128, 512, 1, 4)
        for vname, vw in variants.items():
            assert vw.data_ptr() == w_raw.data_ptr(), f"{vname} unexpectedly copied!"
            out, cs, rs, g_r = run_op(c, vw, a_f32, dt_f32, nw_f32)
            assert_bit_exact(out, ref_out, f"{label}/{vname}/out")
            assert_bit_exact(cs, ref_cs, f"{label}/{vname}/conv_state")
            assert_bit_exact(rs, ref_rs, f"{label}/{vname}/rec_state")
            if ref_g is not None:
                assert_bit_exact(g_r, ref_g, f"{label}/{vname}/replay_g")
        print(f"  PASS {label:24s} (all 5 zero-copy views == 0.00e+00)")


def test_bf16_params():
    print("\n=== [2] Decoupled BF16 A_log / dt_bias / output_norm_weight (0.00e+00) ===")
    configs = [
        ("HPStream-N96-Legacy-ND",  8, 6, 96, True,  False),
        ("HPStream-N96-Replay-NZ",  8, 6, 96, False, True),
        ("Standard-N12-Legacy-ND",  4, 6, 12, True,  False),
        ("MultiGrp-N12-Replay-NZ", 32, 8, 12, False, True),
    ]
    for label, B, S, N, nd, rep in configs:
        c = make_full_case(B, S, N, 7168, seed=202 + N + int(rep), weight_nd=nd, replay=rep)
        a_f, dt_f, nw_f = c["a_log_bf16"].float(), c["dt_bias_bf16"].float(), c["norm_w_bf16"].float()
        a_b, dt_b, nw_b = c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"]
        ref_out, ref_cs, ref_rs, ref_g = run_op(c, c["conv_w_ref"], a_f, dt_f, nw_f)
        combos = [
            ("A=bf16",      a_b, dt_f, nw_f),
            ("dt=bf16",     a_f, dt_b, nw_f),
            ("norm=bf16",   a_f, dt_f, nw_b),
            ("ALL=bf16",    a_b, dt_b, nw_b),
        ]
        for cname, a_t, dt_t, nw_t in combos:
            out, cs, rs, g_r = run_op(c, c["conv_w_raw"], a_t, dt_t, nw_t)
            assert_bit_exact(out, ref_out, f"{label}/{cname}/out")
            assert_bit_exact(cs, ref_cs, f"{label}/{cname}/conv_state")
            assert_bit_exact(rs, ref_rs, f"{label}/{cname}/rec_state")
            if ref_g is not None:
                assert_bit_exact(g_r, ref_g, f"{label}/{cname}/replay_g")
        print(f"  PASS {label:24s} (all 4 BF16 combos + raw conv_w == 0.00e+00)")


def test_multi_head_group_zerocopy():
    print("\n=== [3] Multi-Head-Group Zero-Copy [head_start, head_end) (504 MB -> 0 MB) ===")
    scenarios = [
        # (label, B, S, N_total, groups, weight_nd, use_ext_gate, replay)
        ("ND-Ext1-4x24-Coop",     4, 6, 96, [(0, 24), (24, 48), (48, 72), (72, 96)], True,  True,  False),
        ("ND-Ext0-4x24-Coop",     4, 6, 96, [(0, 24), (24, 48), (48, 72), (72, 96)], True,  False, False),
        ("ND-Ext1-4x24-DualMG2", 32, 8, 96, [(0, 24), (24, 48), (48, 72), (72, 96)], True,  True,  False),
        ("ND-Ext1-Uneven-HP",     8, 6, 96, [(0, 16), (16, 48), (48, 96)],           True,  True,  True),
        ("NZ-Ext1-4x24-Coop",     4, 6, 96, [(0, 24), (24, 48), (48, 72), (72, 96)], False, True,  False),
        ("NZ-Ext0-3x32-Replay",   8, 6, 96, [(0, 32), (32, 64), (64, 96)],           False, False, True),
        ("NZ-Ext1-2x48-HP",      16, 6, 96, [(0, 48), (48, 96)],                     False, True,  False),
    ]
    for label, B, S, N_tot, groups, nd, ext_gate, rep in scenarios:
        # Build ND master weights first so we can build exact sliced reference for both ND & NZ
        c_nd = make_full_case(B, S, N_tot, 7168, seed=303 + B + len(groups),
                              weight_nd=True, rec_bf16=True, replay=rep)
        H = c_nd["H"]
        P_tot = N_tot * 128

        w_qkv_full = c_nd["w_qkv"] if nd else to_nz(c_nd["w_qkv"])
        w_fa_full  = c_nd["w_fa"]  if nd else to_nz(c_nd["w_fa"])
        w_fb_full  = c_nd["w_fb"]  if nd else to_nz(c_nd["w_fb"])
        w_beta_full = c_nd["w_beta"] if nd else to_nz(c_nd["w_beta"])
        w_z_full   = c_nd["w_z"]   if nd else to_nz(c_nd["w_z"])
        w_o_full   = c_nd["w_o"]   if nd else to_nz(c_nd["w_o"])

        cs_full = c_nd["conv_state"].clone()
        rs_full = c_nd["rec_state"].clone()
        rv_full = None if not rep else c_nd["rawv"].clone()
        rk_full = None if not rep else c_nd["rawk"].clone()
        rg_full = None if not rep else c_nd["rg"].clone()
        rb_full = None if not rep else c_nd["rb"].clone()

        sum_out = torch.zeros_like(c_nd["x"], dtype=torch.float32)

        for gi, (h0, h1) in enumerate(groups):
            ng = h1 - h0
            pg = ng * 128

            # Reference: explicitly sliced & copied weights (simulating old index_select + contiguous)
            w_qkv_sl = torch.cat([
                c_nd["w_qkv"][h0*128:h1*128],
                c_nd["w_qkv"][P_tot + h0*128:P_tot + h1*128],
                c_nd["w_qkv"][2*P_tot + h0*128:2*P_tot + h1*128],
            ], dim=0).contiguous()
            w_fb_sl = c_nd["w_fb"][h0*128:h1*128].contiguous()
            w_beta_sl = c_nd["w_beta"][h0:h1].contiguous()
            w_z_sl = c_nd["w_z"][h0*128:h1*128].contiguous()
            w_o_sl = c_nd["w_o"][:, h0*128:h1*128].contiguous()
            if not nd:
                w_qkv_sl = to_nz(w_qkv_sl)
                w_fb_sl = to_nz(w_fb_sl)
                w_beta_sl = to_nz(w_beta_sl)
                w_z_sl = to_nz(w_z_sl)
                w_o_sl = to_nz(w_o_sl)

            conv_w_sl = c_nd["conv_w_ref"][:, h0:h1, :, :].contiguous()
            cs_sl_in = torch.cat([
                c_nd["conv_state"][:, :, h0*128:h1*128],
                c_nd["conv_state"][:, :, P_tot + h0*128:P_tot + h1*128],
                c_nd["conv_state"][:, :, 2*P_tot + h0*128:2*P_tot + h1*128],
            ], dim=2).contiguous()
            rs_sl_in = c_nd["rec_state"][:, h0:h1].contiguous()
            rv_sl_in = None if not rep else c_nd["rawv"][:, h0:h1].contiguous()
            rk_sl_in = None if not rep else c_nd["rawk"][:, h0:h1].contiguous()
            rg_sl_in = None if not rep else c_nd["rg"][:, h0:h1].contiguous()
            rb_sl_in = None if not rep else c_nd["rb"][:, h0:h1].contiguous()
            eg_sl = c_nd["ext_gate"][:, :, h0*128:h1*128].contiguous() if ext_gate else None

            ref_out = mk.mega_recurrent_kda(
                c_nd["x"], w_qkv_sl, w_fa_full, w_fb_sl, w_beta_sl,
                None if ext_gate else w_z_sl,
                c_nd["norm_w_bf16"].float(), w_o_sl, conv_w_sl,
                cs_sl_in, rs_sl_in,
                c_nd["conv_idx"], c_nd["ssm_idx"], c_nd["conv_acc"], c_nd["num_acc"],
                c_nd["a_log_bf16"][h0:h1].float(), c_nd["dt_bias_bf16"][h0:h1].float(),
                c_nd["scale"], c_nd["lower_bound"], c_nd["eps"],
                output_gate=eg_sl,
                replayssm_rawv=rv_sl_in, replayssm_rawk=rk_sl_in,
                replayssm_g=rg_sl_in, replayssm_beta=rb_sl_in,
                pad_slot_id=c_nd["pad_slot_id"],
            )

            # Zero-Copy call: pass FULL uncopied tensors + head_start/head_end!
            # For FRACTAL_NZ with h0 % 16 != 0, w_beta uses pre-sliced NZ; otherwise FULL w_beta!
            w_beta_arg = w_beta_full if (nd or (h0 % 16 == 0)) else w_beta_sl
            # Alternate between raw [3*P_tot,1,4], strided full [3,N_tot,4,128], and strided sliced [3,ng,4,128]!
            if gi % 3 == 0:
                cw_arg = c_nd["conv_w_raw"]
            elif gi % 3 == 1:
                cw_arg = c_nd["conv_w_raw"].view(3, N_tot, 128, 4).transpose(2, 3)
            else:
                cw_arg = c_nd["conv_w_raw"].view(3, N_tot, 128, 4).transpose(2, 3)[:, h0:h1]
            # On ND, also test strided view w_o[:, h0*128:h1*128] on odd groups!
            wo_arg = (w_o_full[:, h0*128:h1*128] if (nd and gi % 2 == 1) else w_o_full)
            rs_view = rs_full[:, h0:h1]
            rv_view = None if not rep else rv_full[:, h0:h1]
            rk_view = None if not rep else rk_full[:, h0:h1]
            rg_view = None if not rep else rg_full[:, h0:h1]
            rb_view = None if not rep else rb_full[:, h0:h1]

            zc_out = mk.mega_recurrent_kda(
                c_nd["x"], w_qkv_full, w_fa_full, w_fb_full, w_beta_arg,
                None if ext_gate else w_z_full,
                c_nd["norm_w_bf16"], wo_arg, cw_arg,
                cs_full, rs_view,
                c_nd["conv_idx"], c_nd["ssm_idx"], c_nd["conv_acc"], c_nd["num_acc"],
                c_nd["a_log_bf16"], c_nd["dt_bias_bf16"],
                c_nd["scale"], c_nd["lower_bound"], c_nd["eps"],
                output_gate=c_nd["ext_gate"] if ext_gate else None,
                replayssm_rawv=rv_view, replayssm_rawk=rk_view,
                replayssm_g=rg_view, replayssm_beta=rb_view,
                pad_slot_id=c_nd["pad_slot_id"],
                head_start=h0, head_end=h1,
            )
            torch.npu.synchronize()

            assert_bit_exact(zc_out, ref_out, f"{label}/g{gi}[{h0}:{h1}]/out")
            assert_bit_exact(rs_view, rs_sl_in, f"{label}/g{gi}[{h0}:{h1}]/rec_state")
            cs_zc_sl = torch.cat([
                cs_full[:, :, h0*128:h1*128],
                cs_full[:, :, P_tot + h0*128:P_tot + h1*128],
                cs_full[:, :, 2*P_tot + h0*128:2*P_tot + h1*128],
            ], dim=2)
            assert_bit_exact(cs_zc_sl, cs_sl_in, f"{label}/g{gi}[{h0}:{h1}]/conv_state")
            sum_out += zc_out.float()

        # Verify sum of all groups matches single 96-head call!
        cs_single = c_nd["conv_state"].clone()
        rs_single = c_nd["rec_state"].clone()
        rv_s = None if not rep else c_nd["rawv"].clone()
        rk_s = None if not rep else c_nd["rawk"].clone()
        rg_s = None if not rep else c_nd["rg"].clone()
        rb_s = None if not rep else c_nd["rb"].clone()
        single_out = mk.mega_recurrent_kda(
            c_nd["x"], w_qkv_full, w_fa_full, w_fb_full, w_beta_full,
            None if ext_gate else w_z_full,
            c_nd["norm_w_bf16"], w_o_full, c_nd["conv_w_raw"],
            cs_single, rs_single,
            c_nd["conv_idx"], c_nd["ssm_idx"], c_nd["conv_acc"], c_nd["num_acc"],
            c_nd["a_log_bf16"], c_nd["dt_bias_bf16"],
            c_nd["scale"], c_nd["lower_bound"], c_nd["eps"],
            output_gate=c_nd["ext_gate"] if ext_gate else None,
            replayssm_rawv=rv_s, replayssm_rawk=rk_s,
            replayssm_g=rg_s, replayssm_beta=rb_s,
            pad_slot_id=c_nd["pad_slot_id"],
        )
        torch.npu.synchronize()
        assert_bit_exact(cs_full, cs_single, f"{label}/full_conv_state_vs_single96")
        assert_bit_exact(rs_full, rs_single, f"{label}/full_rec_state_vs_single96")
        out_diff = (sum_out - single_out.float()).abs().max().item()
        assert out_diff < 5e-2, f"{label} sum(groups) vs single-96 max_diff={out_diff}"
        print(f"  PASS {label:24s} (every group == 0.00e+00 vs sliced ref; states == 0.00e+00 vs single96; sum_out diff={out_diff:.4e})")


def test_error_checks():
    print("\n=== [4] Synchronous Validation Guardrails ===")
    c = make_full_case(2, 6, 24, 7168, seed=404, weight_nd=True)
    # 1. Only head_start without head_end
    try:
        run_op(c, c["conv_w_raw"], c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"], head_start=0)
        raise AssertionError("Expected RuntimeError for head_start without head_end")
    except RuntimeError as e:
        assert "head_start and head_end" in str(e)
    # 2. Bad strided conv1d_weight
    bad_cw = c["conv_w_ref"].transpose(0, 1).transpose(0, 1)[..., ::2]
    try:
        run_op(c, bad_cw, c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        raise AssertionError("Expected RuntimeError for bad conv1d_weight")
    except RuntimeError:
        pass
    # 3. FRACTAL_NZ full beta_projection_weight with non-16 head_start
    c_nz = make_full_case(2, 6, 96, 7168, seed=405, weight_nd=False)
    try:
        mk.mega_recurrent_kda(
            c_nz["x"], c_nz["w_qkv"], c_nz["w_fa"], c_nz["w_fb"], c_nz["w_beta"],
            None, c_nz["norm_w_bf16"], c_nz["w_o"], c_nz["conv_w_raw"],
            c_nz["conv_state"].clone(), c_nz["rec_state"][:, 24:48].clone(),
            c_nz["conv_idx"], c_nz["ssm_idx"], c_nz["conv_acc"], c_nz["num_acc"],
            c_nz["a_log_bf16"], c_nz["dt_bias_bf16"], c_nz["scale"], c_nz["lower_bound"], c_nz["eps"],
            output_gate=c_nz["ext_gate"], head_start=24, head_end=48,
        )
        raise AssertionError("Expected RuntimeError for NZ full beta with head_start=24")
    except RuntimeError as e:
        assert "head_start % 16 == 0" in str(e)
    # 4. FP16 conv1d_weight must be rejected synchronously
    try:
        run_op(c, c["conv_w_raw"].to(torch.float16), c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        raise AssertionError("Expected RuntimeError for float16 conv1d_weight")
    except RuntimeError as e:
        assert "conv1d_weight" in str(e) and "BFloat16 or Float" in str(e)
    print("  PASS all synchronous error guardrails!")


def test_conv1d_weight_fp32():
    print("\n=== [5] FP32 conv1d_weight (All 7 Layouts x 3 Conv Paths x BF16/FP32 conv_state + Head-Group) ===")
    configs = [
        ("Coop-ND-convBF16",   4, 6, 12, True,  False, False, True),
        ("Coop-NZ-convFP32",   4, 6, 12, False, True,  False, False),
        ("MultiGrp-G2-ND",    64, 6, 12, True,  False, True,  True),
        ("HPStream-DP96-ND",   8, 6, 96, True,  False, False, True),
        ("HPStream-DP96-NZ",   8, 6, 96, False, True,  True,  False),
    ]
    for label, B, S, N, nd, cf32, rep, pad_first in configs:
        c = make_full_case(B, S, N, 7168, seed=581 + B + N, weight_nd=nd,
                           conv_f32=cf32, rec_bf16=True, replay=rep, pad_first=pad_first)
        P = c["P"]
        # 5a. BF16-representable FP32 conv1d_weight must be 0.00e+00 bit-exact vs BF16 reference!
        a_log_f32 = c["a_log_bf16"].float().contiguous()
        dt_bias_f32 = c["dt_bias_bf16"].float().contiguous()
        norm_w_f32 = c["norm_w_bf16"].float().contiguous()
        ref_out, ref_cs, ref_rs, ref_g = run_op(c, c["conv_w_ref"], a_log_f32, dt_bias_f32, norm_w_f32)
        raw_f32_exact = c["conv_w_raw"].float().contiguous()
        f32_views = {
            "f32_[3,N,4,128]_contig":  c["conv_w_ref"].float().contiguous(),
            "f32_[3,N,4,128]_strided": raw_f32_exact.view(3, N, 128, 4).transpose(2, 3),
            "f32_[3*P,1,4]_raw":       raw_f32_exact,
            "f32_[3*P,4]":             raw_f32_exact.squeeze(1),
            "f32_[3,N,128,4]":         raw_f32_exact.view(3, N, 128, 4),
            "f32_[4,3*P]_contig":      c["conv_w_ref"].float().permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous(),
            "f32_[4,3*P]_strided":     raw_f32_exact.squeeze(1).t(),
        }
        for vname, cw in f32_views.items():
            out, cs, rs, g_r = run_op(c, cw, a_log_f32, dt_bias_f32, norm_w_f32)
            assert_bit_exact(out, ref_out, f"{label}/{vname}/out")
            assert_bit_exact(cs, ref_cs, f"{label}/{vname}/conv_state")
            assert_bit_exact(rs, ref_rs, f"{label}/{vname}/rec_state")
            if ref_g is not None:
                assert_bit_exact(g_r, ref_g, f"{label}/{vname}/replay_g")

        # 5b. True high-precision FP32 conv1d_weight (non-BF16-representable mantissa bits!):
        #     All FP32 layouts must match each other 0.00e+00 bit-exact, AND preserve full FP32 precision!
        torch.manual_seed(9581 + N)
        raw_hp = (torch.randn(3 * P, 1, 4, dtype=torch.float32, device="npu") * 0.35 + 0.00137).contiguous()
        hp_contig = raw_hp.view(3, N, 128, 4).transpose(2, 3).contiguous()
        hp_strided = raw_hp.view(3, N, 128, 4).transpose(2, 3)
        hp_4_3p = hp_contig.permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
        o_c, cs_c, rs_c, _ = run_op(c, hp_contig, c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        o_s, cs_s, rs_s, _ = run_op(c, hp_strided, c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        o_r, cs_r, rs_r, _ = run_op(c, raw_hp, c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        o_4, cs_4, rs_4, _ = run_op(c, hp_4_3p, c["a_log_bf16"], c["dt_bias_bf16"], c["norm_w_bf16"])
        assert_bit_exact(o_s, o_c, f"{label}/hp_strided/out")
        assert_bit_exact(o_r, o_c, f"{label}/hp_raw/out")
        assert_bit_exact(o_4, o_c, f"{label}/hp_4_3p/out")
        assert_bit_exact(rs_s, rs_c, f"{label}/hp_strided/rec")
        assert_bit_exact(rs_r, rs_c, f"{label}/hp_raw/rec")
        assert_bit_exact(rs_4, rs_c, f"{label}/hp_4_3p/rec")

        # 5c. Shared [3, 4, 128] FP32 layout vs BF16
        cw_sh_bf = (torch.randn(3, 4, 128, dtype=torch.bfloat16, device="npu") * 0.25).contiguous()
        o_sh_bf, _, rs_sh_bf, _ = run_op(c, cw_sh_bf, a_log_f32, dt_bias_f32, norm_w_f32)
        o_sh_f32, _, rs_sh_f32, _ = run_op(c, cw_sh_bf.float().contiguous(), a_log_f32, dt_bias_f32, norm_w_f32)
        assert_bit_exact(o_sh_f32, o_sh_bf, f"{label}/f32_[3,4,128]/out")
        assert_bit_exact(rs_sh_f32, rs_sh_bf, f"{label}/f32_[3,4,128]/rec")

        print(f"  PASS {label:20s} (all 8 FP32 conv_w layouts + high-prec FP32 == 0.00e+00)")

    # 5d. Multi-head-group zero-copy head_start/head_end with FP32 conv1d_weight
    c96 = make_full_case(4, 6, 96, 7168, seed=589, weight_nd=True, rec_bf16=True)
    raw_f32_96 = (torch.randn(3 * 96 * 128, 1, 4, dtype=torch.float32, device="npu") * 0.25).contiguous()
    strided_f32_96 = raw_f32_96.view(3, 96, 128, 4).transpose(2, 3)
    for h0, h1 in [(0, 32), (32, 64), (64, 96)]:
        cw_sl = strided_f32_96[:, h0:h1].contiguous()
        P_tot = 96 * 128
        w_qkv_sl = torch.cat([
            c96["w_qkv"][h0*128:h1*128],
            c96["w_qkv"][P_tot + h0*128:P_tot + h1*128],
            c96["w_qkv"][2*P_tot + h0*128:2*P_tot + h1*128],
        ], dim=0).contiguous()
        cs_sl = torch.cat([
            c96["conv_state"][:, :, h0*128:h1*128],
            c96["conv_state"][:, :, P_tot + h0*128:P_tot + h1*128],
            c96["conv_state"][:, :, 2*P_tot + h0*128:2*P_tot + h1*128],
        ], dim=2).contiguous()
        rs_sl = c96["rec_state"][:, h0:h1].contiguous()
        ref_o = mk.mega_recurrent_kda(
            c96["x"], w_qkv_sl, c96["w_fa"], c96["w_fb"][h0*128:h1*128].contiguous(),
            c96["w_beta"][h0:h1].contiguous(), None, c96["norm_w_bf16"],
            c96["w_o"][:, h0*128:h1*128].contiguous(), cw_sl, cs_sl, rs_sl,
            c96["conv_idx"], c96["ssm_idx"], c96["conv_acc"], c96["num_acc"],
            c96["a_log_bf16"][h0:h1].contiguous(), c96["dt_bias_bf16"][h0:h1].contiguous(),
            c96["scale"], c96["lower_bound"], c96["eps"],
            output_gate=c96["ext_gate"][:, :, h0*128:h1*128].contiguous(),
            pad_slot_id=c96["pad_slot_id"],
        )
        cs_full = c96["conv_state"].clone()
        rs_full = c96["rec_state"].clone()
        zc_o = mk.mega_recurrent_kda(
            c96["x"], c96["w_qkv"], c96["w_fa"], c96["w_fb"], c96["w_beta"], None,
            c96["norm_w_bf16"], c96["w_o"], raw_f32_96, cs_full, rs_full[:, h0:h1],
            c96["conv_idx"], c96["ssm_idx"], c96["conv_acc"], c96["num_acc"],
            c96["a_log_bf16"], c96["dt_bias_bf16"],
            c96["scale"], c96["lower_bound"], c96["eps"],
            output_gate=c96["ext_gate"], pad_slot_id=c96["pad_slot_id"],
            head_start=h0, head_end=h1,
        )
        torch.npu.synchronize()
        assert_bit_exact(zc_o, ref_o, f"head_group_f32[{h0}:{h1}]/out")
        assert_bit_exact(rs_full[:, h0:h1], rs_sl, f"head_group_f32[{h0}:{h1}]/rec")
    print("  PASS Multi-head-group FP32 conv1d_weight [0:32, 32:64, 64:96] == 0.00e+00")


if __name__ == "__main__":
    test_conv1d_weight_zerocopy()
    test_bf16_params()
    test_multi_head_group_zerocopy()
    test_error_checks()
    test_conv1d_weight_fp32()
    print("\nALL ZERO-COPY + FP32 CONV_WEIGHT TESTS PASSED (0.00e+00 BIT-EXACT)!")
