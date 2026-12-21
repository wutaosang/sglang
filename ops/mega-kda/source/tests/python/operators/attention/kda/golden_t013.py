#!/usr/bin/env python3
"""Gate-2 Independent FP32 Golden, 725-Slot Scattered Indices, NZ==ND==2D==3D, DET-50x & NPUGraph Suite for T013."""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path

import torch
import torch_npu

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fast7 as f
if not hasattr(f, "ones"):
    f.ones = {}

A2_MIXED = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 0, 1]


def make_mode_acc(B: int, mode: str, S: int, dev: str) -> torch.Tensor:
    if mode == "SchB":
        return torch.ones(B, device=dev, dtype=torch.int32)
    if mode == "a2_mixed":
        return torch.tensor([min(S, A2_MIXED[i % len(A2_MIXED)]) for i in range(B)], device=dev, dtype=torch.int32)
    return torch.full((B,), min(S, int(mode[1:])), device=dev, dtype=torch.int32)


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def run_case(
    mod,
    W_pair,
    N: int,
    B: int,
    S: int,
    mode: str,
    rec_dt: torch.dtype,
    conv_dt: torch.dtype,
    pool_slots: int = 725,
    with_pad: bool = False,
    with_track: bool = False,
    check_2d_3d: bool = True,
    is_mxfp8: bool = True,
    prequant: bool = False,
    seed: int = 2026,
) -> None:
    dev = "npu:0"
    torch.manual_seed(seed)
    P = N * f.D
    L = 8
    f.ones[B] = torch.ones(B, device=dev, dtype=torch.int32)

    gen = torch.Generator(device="cpu").manual_seed(seed + 99)
    perm = torch.randperm(pool_slots, generator=gen, dtype=torch.int32)
    ssm_idx = perm[:B].to(dev).contiguous()
    conv_idx = perm[B : 2 * B].to(dev).contiguous() if pool_slots >= 2 * B else ssm_idx.clone()
    ring_idx = perm[2 * B : 3 * B].to(dev).contiguous() if pool_slots >= 3 * B else ssm_idx.clone()
    trk_idx = None
    trk_step = None
    if with_track:
        trk_idx = perm[3 * B : 4 * B].to(dev).contiguous()
        trk_step = torch.tensor([i % 3 for i in range(B)], device=dev, dtype=torch.int32)
    if with_pad and B >= 4:
        mask = (torch.arange(B, device=dev) % 5 == 0)
        ssm_idx = torch.where(mask, torch.full_like(ssm_idx, -1), ssm_idx)
        conv_idx = torch.where(mask, torch.full_like(conv_idx, -1), conv_idx)
        ring_idx = torch.where(mask, torch.full_like(ring_idx, -1), ring_idx)
        if trk_idx is not None:
            trk_idx = torch.where(mask, torch.full_like(trk_idx, -1), trk_idx)

    num_acc = make_mode_acc(B, mode, S, dev)
    x_3d_bf16 = (torch.randn(B, S, f.H, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    if is_mxfp8 and prequant:
        x_3d, sc_3d = f.quant_mxfp8(x_3d_bf16)
    else:
        x_3d, sc_3d = x_3d_bf16, None
        # For fp32_golden_ref when MXFP8 on-chip quant is used, quantize once via official CANN dynamic_mx_quant
    x_ref_in, sc_ref_in = (f.quant_mxfp8(x_3d_bf16) if (is_mxfp8 and not prequant) else (x_3d, sc_3d))

    conv_st0 = (torch.randn(pool_slots, S + 2, 3 * P, device=dev, dtype=conv_dt) * 0.1).contiguous()
    rec_st0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=rec_dt) * 0.04).contiguous()
    init_st0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=rec_dt) * 0.04).contiguous() if mode == "SchB" else None
    rv0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rk0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rg0 = (-torch.rand(pool_slots, N, L, f.D, device=dev, dtype=torch.float32) * 0.5).contiguous()
    rb0 = (torch.rand(pool_slots, N, L, device=dev, dtype=torch.float32) * 0.5).contiguous()

    interm_idx = torch.arange(B, device=dev, dtype=torch.int32).contiguous()
    op_ssm_idx = interm_idx if mode == "SchB" else ssm_idx
    g_out, g_rec, g_int, g_conv = f.fp32_golden_ref(
        x_ref_in, sc_ref_in, W_pair["ND"], conv_st0, rec_st0, rv0, rk0, rg0, rb0,
        conv_idx, op_ssm_idx, ring_idx, num_acc, mode, N, B, S, None,
        is_mxfp8=is_mxfp8, gate_mode="lr",
        init_st0=init_st0, init_idx=ssm_idx if mode == "SchB" else None,
        trk_idx=trk_idx, trk_step=trk_step, pad_slot_id=-1,
    )

    outputs = {}
    kinds = ["3D", "2D_unif"] if check_2d_3d else ["2D_unif"]
    qsl_unif = torch.arange(0, (B + 1) * S, S, device=dev, dtype=torch.int32)
    for layout in ("ND", "NZ"):
        for kind in kinds:
            conv_cur = conv_st0.clone()
            rec_cur = rec_st0.clone()
            rv_cur, rk_cur, rg_cur, rb_cur = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
            interm_cur = torch.zeros(B, S, N, f.D, f.D, device=dev, dtype=rec_dt) if mode == "SchB" else None
            if kind == "3D":
                xi, xsc, qsl = x_3d, sc_3d, None
            else:
                xi = x_3d.reshape(B * S, f.H).contiguous()
                xsc = sc_3d.reshape(B * S, f.H // 32).contiguous() if sc_3d is not None else None
                qsl = qsl_unif
            out_y, interm_y = f.run_op(
                mod, W_pair[layout], xi, xsc, conv_cur, rec_cur, rv_cur, rk_cur, rg_cur, rb_cur,
                conv_idx, op_ssm_idx, ring_idx, num_acc, mode, N, B, S, qsl,
                is_mxfp8=is_mxfp8, gate_mode="lr",
                init_st=init_st0, init_idx=ssm_idx if mode == "SchB" else None,
                trk_idx=trk_idx, trk_step=trk_step, pad_slot_id=-1, interm=interm_cur,
            )
            out_3d = out_y.reshape(B, S, f.H)
            st_chk = interm_y if mode == "SchB" else rec_cur[ssm_idx.clamp_min(0)]
            gst_chk = g_int if mode == "SchB" else g_rec[ssm_idx.clamp_min(0)]
            err_out = f.rel_err(out_3d, g_out)
            err_st = f.rel_err(st_chk, gst_chk)
            valid_c = conv_idx[conv_idx >= 0]
            err_conv = max_abs_diff(conv_cur[valid_c, :S + 2], g_conv[valid_c, :S + 2]) if valid_c.numel() > 0 else 0.0
            tol = 2.0e-3 if rec_dt != torch.float16 else 2.5e-3
            conv_tol = 0.0 if conv_dt != torch.float32 else 1.0e-5
            assert err_out < tol and err_st < tol and err_conv <= conv_tol, (
                f"FAIL Golden N={N} B={B} S={S} {mode} {layout} {kind} dt={rec_dt}: "
                f"out={err_out:.4e} st={err_st:.4e} conv={err_conv:.4e}"
            )
            outputs[(layout, kind)] = (out_3d.clone(), conv_cur.clone(), (interm_y.clone() if mode == "SchB" else rec_cur.clone()))

    ref_o, ref_c, ref_s = outputs[("ND", kinds[0])]
    max_parity = 0.0
    for k, (oo, cc, ss) in outputs.items():
        d = max(max_abs_diff(oo, ref_o), max_abs_diff(cc, ref_c), max_abs_diff(ss, ref_s))
        max_parity = max(max_parity, d)
        assert d == 0.0, f"Parity mismatch on {k} vs ('ND', {kinds[0]}): {d:.3e}"

    print(
        f"[PASS] N={N:2d} B={B:3d} S={S} mode={mode:<8s} rec={str(rec_dt).split('.')[-1]:<8s} "
        f"conv={str(conv_dt).split('.')[-1]:<8s} slots={pool_slots:3d} pad={int(with_pad)} trk={int(with_track)} pq={int(prequant)} | "
        f"out={err_out:.3e} st={err_st:.3e} conv={err_conv:.1e} | NZ==ND==2D==3D={max_parity:.3e}",
        flush=True,
    )


def run_ragged_case(mod, W_pair, N: int, B: int, S: int, mode: str, pool_slots: int = 725) -> None:
    dev = "npu:0"
    torch.manual_seed(4099)
    P = N * f.D
    L = 8
    f.ones[B] = torch.ones(B, device=dev, dtype=torch.int32)
    qsl, T = f.make_qsl(B, S, "2D_rag", dev)
    gen = torch.Generator(device="cpu").manual_seed(5199)
    perm = torch.randperm(pool_slots, generator=gen, dtype=torch.int32)
    ssm_idx = perm[:B].to(dev).contiguous()
    num_acc = make_mode_acc(B, mode, S, dev)

    x_bf16 = (torch.randn(T, f.H, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    x_q, x_sc = f.quant_mxfp8(x_bf16)
    conv_st0 = (torch.randn(pool_slots, S + 2, 3 * P, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rec_st0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    rv0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rk0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rg0 = (-torch.rand(pool_slots, N, L, f.D, device=dev, dtype=torch.float32) * 0.5).contiguous()
    rb0 = (torch.rand(pool_slots, N, L, device=dev, dtype=torch.float32) * 0.5).contiguous()

    g_out, g_rec, _, g_conv = f.fp32_golden_ref(
        x_q, x_sc, W_pair["ND"], conv_st0, rec_st0, rv0, rk0, rg0, rb0,
        ssm_idx, ssm_idx, ssm_idx, num_acc, mode, N, B, S, qsl,
        is_mxfp8=True, gate_mode="lr", pad_slot_id=-1,
    )
    res_map = {}
    for layout in ("ND", "NZ"):
        c_cur, r_cur = conv_st0.clone(), rec_st0.clone()
        rv_c, rk_c, rg_c, rb_c = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
        out_y, _ = f.run_op(
            mod, W_pair[layout], x_bf16, None, c_cur, r_cur, rv_c, rk_c, rg_c, rb_c,
            ssm_idx, ssm_idx, ssm_idx, num_acc, mode, N, B, S, qsl,
            is_mxfp8=True, gate_mode="lr", pad_slot_id=-1,
        )
        eo = f.rel_err(out_y, g_out)
        es = f.rel_err(r_cur[ssm_idx], g_rec[ssm_idx])
        assert eo < 2.0e-3 and es < 2.0e-3, f"Ragged 2D fail: out={eo} st={es}"
        res_map[layout] = (out_y.clone(), c_cur.clone(), r_cur.clone())
    d_nz_nd = max(max_abs_diff(res_map["ND"][i], res_map["NZ"][i]) for i in range(3))
    assert d_nz_nd == 0.0
    print(f"[PASS] RAGGED_2D N={N} B={B} S={S} mode={mode:<8s} | out={eo:.3e} st={es:.3e} | NZ==ND={d_nz_nd:.3e}", flush=True)



def run_cold_flag_parity(mod, W_pair, N: int = 96, B: int = 16, S: int = 6, pool_slots: int = 725) -> None:
    dev = "npu:0"
    assert getattr(mod, "MKDA_FLAG_COLD_L2_E2E", None) == 0x40, "MKDA_FLAG_COLD_L2_E2E != 0x40"
    P = N * f.D
    L = 8
    f.ones[B] = torch.ones(B, device=dev, dtype=torch.int32)
    qsl_unif = torch.arange(0, (B + 1) * S, S, device=dev, dtype=torch.int32)
    for idx_m, mode in enumerate(("a0", "a2_mixed", "a3", "a5", "a6", "SchB")):
        torch.manual_seed(3300 + idx_m)
        gen = torch.Generator(device="cpu").manual_seed(3400 + idx_m)
        perm = torch.randperm(pool_slots, generator=gen, dtype=torch.int32)
        ssm_idx = perm[:B].to(dev).contiguous()
        conv_idx = perm[B : 2 * B].to(dev).contiguous()
        ring_idx = perm[2 * B : 3 * B].to(dev).contiguous()
        num_acc = make_mode_acc(B, mode, S, dev)
        x_2d = (torch.randn(B * S, f.H, device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        conv_st0 = (torch.randn(pool_slots, S + 2, 3 * P, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        rec_st0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
        init_st0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=torch.bfloat16) * 0.04).contiguous() if mode == "SchB" else None
        rv0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        rk0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        rg0 = (-torch.rand(pool_slots, N, L, f.D, device=dev, dtype=torch.float32) * 0.5).contiguous()
        rb0 = (torch.rand(pool_slots, N, L, device=dev, dtype=torch.float32) * 0.5).contiguous()
        interm_idx = torch.arange(B, device=dev, dtype=torch.int32).contiguous()
        op_ssm_idx = interm_idx if mode == "SchB" else ssm_idx

        res_by_flag = {}
        for layout in ("ND", "NZ"):
            for rflag in (0, mod.MKDA_FLAG_COLD_L2_E2E):
                c_cur, r_cur = conv_st0.clone(), rec_st0.clone()
                rv_c, rk_c, rg_c, rb_c = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
                is_schb = (mode == "SchB")
                interm = torch.zeros(B, S, N, f.D, f.D, device=dev, dtype=torch.bfloat16) if is_schb else None
                W = W_pair[layout]
                kw = dict(
                    qkv_projection_weight=W["wqkv"],
                    decay_projection_a_weight=W["wfa"],
                    decay_projection_b_weight=W["wfb"],
                    beta_projection_weight=W["wb"],
                    output_gate_projection_weight=None,
                    output_norm_weight=W["norm_w"],
                    output_projection_weight=W["wo"],
                    conv1d_weight=W["w_conv"],
                    conv_state=c_cur,
                    recurrent_state=interm if is_schb else r_cur,
                    conv_state_indices=conv_idx,
                    ssm_state_indices=op_ssm_idx,
                    conv_num_accepted_tokens=f.ones[B],
                    num_accepted_tokens=num_acc,
                    A_log=W["a_log"],
                    dt_bias=W["dt_bias"],
                    scale=1.0 / math.sqrt(f.D),
                    lower_bound=-5.0,
                    rms_norm_eps=1e-5,
                    pad_slot_id=-1,
                    query_start_loc=qsl_unif,
                    seq_len=S,
                    output_gate_a_weight=W["wga"],
                    output_gate_b_weight=W["wgb"],
                    qkv_projection_weight_scale=W["swqkv"],
                    decay_projection_a_weight_scale=W["swfa"],
                    beta_projection_weight_scale=W["swb"],
                    output_projection_weight_scale=W["swo"],
                    output_gate_a_weight_scale=W["swga"],
                    hidden_states_scale=None,
                    runtime_flags=rflag,
                )
                if is_schb:
                    kw["initial_state_source"] = init_st0
                    kw["initial_state_indices"] = ssm_idx
                else:
                    kw["replayssm_rawv"] = rv_c
                    kw["replayssm_rawk"] = rk_c
                    kw["replayssm_g"] = rg_c
                    kw["replayssm_beta"] = rb_c
                    kw["replayssm_ring_indices"] = ring_idx
                out_y = mod.mega_recurrent_kda(x_2d, **kw)
                res_by_flag[(layout, rflag)] = (out_y.clone(), c_cur.clone(), (interm.clone() if is_schb else r_cur.clone()))

        ref0 = res_by_flag[("ND", 0)]
        max_d = 0.0
        for key, tup in res_by_flag.items():
            d = max(max_abs_diff(tup[i], ref0[i]) for i in range(3))
            max_d = max(max_d, d)
            assert d == 0.0, f"MKDA_FLAG_COLD_L2_E2E parity mismatch on {mode} {key}: {d}"
        print(f"[PASS] MKDA_FLAG_COLD_L2_E2E (0x0 == 0x40, ND==NZ) B=16 S=6 mode={mode:<8s} max_diff={max_d:.3e}", flush=True)


def run_det50_and_npugraph(mod, W_pair) -> None:
    dev = "npu:0"
    N, B, S, pool_slots, L = 96, 16, 6, 725, 8
    P = N * f.D
    f.ones[B] = torch.ones(B, device=dev, dtype=torch.int32)
    torch.manual_seed(8813)

    gen = torch.Generator(device="cpu").manual_seed(8814)
    perm0 = torch.randperm(pool_slots, generator=gen, dtype=torch.int32)[:B].to(dev).contiguous()
    perm1 = torch.randperm(pool_slots, generator=gen, dtype=torch.int32)[:B].to(dev).contiguous()

    x_2d = (torch.randn(B * S, f.H, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    qsl = torch.arange(0, (B + 1) * S, S, device=dev, dtype=torch.int32).contiguous()
    conv0 = (torch.randn(pool_slots, S + 2, 3 * P, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rec0 = (torch.randn(pool_slots, N, f.D, f.D, device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    rv0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rk0 = (torch.randn(pool_slots, N, L, f.D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rg0 = (-torch.rand(pool_slots, N, L, f.D, device=dev, dtype=torch.float32) * 0.5).contiguous()
    rb0 = (torch.rand(pool_slots, N, L, device=dev, dtype=torch.float32) * 0.5).contiguous()

    # 1. DET-50x across ND & NZ on a2_mixed and a6
    for layout in ("ND", "NZ"):
        for mode in ("a2_mixed", "a6"):
            acc = make_mode_acc(B, mode, S, dev)
            ref_tuple = None
            max_det = 0.0
            for _ in range(50):
                c_cur, r_cur = conv0.clone(), rec0.clone()
                rv_c, rk_c, rg_c, rb_c = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
                y, _ = f.run_op(
                    mod, W_pair[layout], x_2d, None, c_cur, r_cur, rv_c, rk_c, rg_c, rb_c,
                    perm0, perm0, perm0, acc, mode, N, B, S, qsl,
                    is_mxfp8=True, gate_mode="lr", pad_slot_id=-1,
                )
                if ref_tuple is None:
                    ref_tuple = (y.clone(), c_cur[perm0].clone(), r_cur[perm0].clone())
                else:
                    d = max(
                        max_abs_diff(y, ref_tuple[0]),
                        max_abs_diff(c_cur[perm0], ref_tuple[1]),
                        max_abs_diff(r_cur[perm0], ref_tuple[2]),
                    )
                    max_det = max(max_det, d)
                    assert d == 0.0, f"DET-50x non-zero diff on {layout} {mode}: {d}"
            print(f"[PASS] DET-50x {layout} B=16 S=6 {mode:<8s} max_diff={max_det:.3e}", flush=True)

    # 2. Dynamic NPUGraph Hot-Switch: a0 <-> a2_mixed <-> a6 <-> a3 + scattered slot mutation + 0.0000 MB leak
    for layout in ("ND", "NZ"):
        ssm_buf = perm0.clone()
        acc_buf = make_mode_acc(B, "a0", S, dev)
        qsl_buf = qsl.clone()
        c_g, r_g = conv0.clone(), rec0.clone()
        rv_g, rk_g, rg_g, rb_g = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()

        def capture_and_verify():
            ssm_buf.copy_(perm0)
            acc_buf.copy_(make_mode_acc(B, "a0", S, dev))
            qsl_buf.copy_(qsl)
            c_g.copy_(conv0); r_g.copy_(rec0)
            rv_g.copy_(rv0); rk_g.copy_(rk0); rg_g.copy_(rg0); rb_g.copy_(rb0)
            torch.npu.synchronize()

            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                y_graph, _ = f.run_op(
                    mod, W_pair[layout], x_2d, None, c_g, r_g, rv_g, rk_g, rg_g, rb_g,
                    ssm_buf, ssm_buf, ssm_buf, acc_buf, "a2_mixed", N, B, S, qsl_buf,
                    is_mxfp8=True, gate_mode="lr", pad_slot_id=-1,
                )
            torch.npu.synchronize()

            for sw_mode, sw_idx in [("a0", perm0), ("a2_mixed", perm1), ("a6", perm0), ("a3", perm1), ("a0", perm0)]:
                new_acc = make_mode_acc(B, sw_mode, S, dev)
                # Eager reference
                c_e, r_e = conv0.clone(), rec0.clone()
                rv_e, rk_e, rg_e, rb_e = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
                y_e, _ = f.run_op(
                    mod, W_pair[layout], x_2d, None, c_e, r_e, rv_e, rk_e, rg_e, rb_e,
                    sw_idx, sw_idx, sw_idx, new_acc, sw_mode, N, B, S, qsl,
                    is_mxfp8=True, gate_mode="lr", pad_slot_id=-1,
                )
                # Mutate graph inputs in-place and replay
                ssm_buf.copy_(sw_idx)
                acc_buf.copy_(new_acc)
                c_g.copy_(conv0); r_g.copy_(rec0)
                rv_g.copy_(rv0); rk_g.copy_(rk0); rg_g.copy_(rg0); rb_g.copy_(rb0)
                g.replay()
                torch.npu.synchronize()
                d_y = max_abs_diff(y_graph, y_e)
                d_c = max_abs_diff(c_g[sw_idx], c_e[sw_idx])
                d_r = max_abs_diff(r_g[sw_idx], r_e[sw_idx])
                assert d_y == 0.0 and d_c == 0.0 and d_r == 0.0, (
                    f"NPUGraph mismatch on {layout} {sw_mode}: y={d_y} c={d_c} r={d_r}"
                )
            del g

        capture_and_verify()
        gc.collect()
        torch.npu.synchronize()
        mem_before = torch.npu.memory_allocated()
        for _ in range(3):
            capture_and_verify()
        gc.collect()
        torch.npu.synchronize()
        leak_mb = (torch.npu.memory_allocated() - mem_before) / (1024.0 * 1024.0)
        print(f"[PASS] NPUGraph Dynamic Hot-Switch (a0<->a2_mixed<->a6<->a3) {layout} | Eager==Graph=0.000e+00 | leak={leak_mb:.4f} MB", flush=True)
        assert leak_mb <= 0.0, f"NPUGraph memory leak detected: {leak_mb:.4f} MB"


def main() -> None:
    default_dir = Path(__file__).resolve().parent.parent / "cann9.2+-torch2.13"
    so_dir = str(Path(sys.argv[1]).resolve()) if len(sys.argv) >= 2 else str(default_dir.resolve())
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(0)
    torch.set_num_threads(4)

    mod = f.load_mod(so_dir)
    print(f"ABI LOAD: OK ({so_dir})", flush=True)

    with torch.no_grad():
        W96 = f.make_weights_mxfp8(96, "npu:0", seed=77)
        # 1. Core N=96, B=16, S=6 across all modes + 725-slot scattered pool + {BF16, FP16, FP32} state dtypes
        for mode in ("a0", "a2_mixed", "a3", "a5", "a6", "SchB"):
            run_case(mod, W96, 96, 16, 6, mode, torch.bfloat16, torch.bfloat16, pool_slots=725, seed=1100 + hash(mode) % 100)
        for mode in ("a0", "a2_mixed", "a3", "a6", "SchB"):
            run_case(mod, W96, 96, 16, 6, mode, torch.float16, torch.float16, pool_slots=725, seed=1300 + hash(mode) % 100)
            run_case(mod, W96, 96, 16, 6, mode, torch.float32, torch.bfloat16, pool_slots=64, seed=1500 + hash(mode) % 100)

        # 2. Prequant FP8 input, pad_slot_id=-1, track_indices, and Ragged 2D on B=16 S=6
        run_case(mod, W96, 96, 16, 6, "a2_mixed", torch.bfloat16, torch.bfloat16, pool_slots=725, prequant=True, seed=1701)
        run_case(mod, W96, 96, 16, 6, "a2_mixed", torch.bfloat16, torch.bfloat16, pool_slots=725, with_pad=True, with_track=True, check_2d_3d=False, seed=1702)
        run_ragged_case(mod, W96, 96, 16, 6, "a0", pool_slots=725)
        run_ragged_case(mod, W96, 96, 16, 6, "a2_mixed", pool_slots=725)
        run_ragged_case(mod, W96, 96, 16, 6, "a6", pool_slots=725)

        # 3. S=1..5 & B in {12, 16, 20} (full m8v44_b16 range) + B in {2, 8, 32} guardrails
        for S in (1, 2, 3, 4, 5):
            run_case(mod, W96, 96, 16, S, "a2_mixed", torch.bfloat16, torch.bfloat16, pool_slots=128, seed=1800 + S)
            run_case(mod, W96, 96, 16, S, "a5", torch.bfloat16, torch.bfloat16, pool_slots=128, seed=1850 + S)
        for B in (12, 20, 2, 8, 32):
            run_case(mod, W96, 96, B, 6, "a2_mixed", torch.bfloat16, torch.bfloat16, pool_slots=128, seed=1900 + B)

        # 4. MKDA_FLAG_COLD_L2_E2E (0x0 == 0x40) Bit-Exact Parity + DET-50x + Dynamic NPUGraph Hot-Switch
        run_det50_and_npugraph(mod, W96)
        del W96
        gc.collect()
        torch.npu.empty_cache()

        # 5. TP8 N=12 B=128 S=6 & BF16 weights smoke
        W12 = f.make_weights_mxfp8(12, "npu:0", seed=79)
        for mode in ("a0", "a3", "a5", "a6"):
            run_case(mod, W12, 12, 128, 6, mode, torch.bfloat16, torch.bfloat16, pool_slots=512, seed=2100 + hash(mode) % 100)
        del W12
        gc.collect()
        torch.npu.empty_cache()

        Wbf = f.make_weights_bf16(96, "npu:0", seed=88)
        run_case(mod, Wbf, 96, 16, 6, "a2_mixed", torch.bfloat16, torch.bfloat16, pool_slots=128, is_mxfp8=False, seed=2301)
        del Wbf
        gc.collect()
        torch.npu.empty_cache()

    print("\n[ALL GATE-2 GOLDEN + PARITY + DET-50x + NPUGRAPH CHECKS PASSED]", flush=True)


if __name__ == "__main__":
    main()
