"""End-to-end NPU precision & ABI drop-in verification for sgl-kernel-npu CCE MegaKDA v5 (incl. ReplaySSM).

Usage:
  # Standalone directory mode (e.g. cann9.2.0 / cann9.3.0 / cann9.3.0-torch2.10 / custom_build):
  python3 tests/verify_dropin.py --dir ./cann9.3.0

  # Installed sgl_kernel_npu mode (after running install_into_sglang.sh):
  python3 tests/verify_dropin.py --installed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu

HEAD_DIM = 128
QK_EPS = 1e-6


def _linear_cpu(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return torch.matmul(x.float(), w.float().transpose(-1, -2)).to(out_dtype)


def _conv1d_silu_cpu(raw_qkv, conv_w_4_3p, conv_state, conv_idx, conv_acc):
    B, S, _ = raw_qkv.shape
    is_f32_state = (conv_state.dtype == torch.float32)
    out = torch.zeros_like(raw_qkv, dtype=torch.bfloat16)
    orig = conv_state.clone()
    w_f32 = conv_w_4_3p.float()
    for b in range(B):
        idx = int(conv_idx[b])
        if idx == 0:
            continue
        off = max(int(conv_acc[b]) - 1, 0)
        hist = orig[idx, off : off + 3].float().clone()
        for t in range(S):
            cur = raw_qkv[b, t].float()
            win = torch.cat((hist, cur.unsqueeze(0)), dim=0)
            prod = win * w_f32
            conv = (prod[0] + prod[1]) + (prod[2] + prod[3])
            out[b, t] = F.silu(conv).to(torch.bfloat16)
            next_h = cur if is_f32_state else cur.to(torch.bfloat16).float()
            hist = torch.cat((hist[1:], next_h.unsqueeze(0)), dim=0)
        conv_state[idx, :2].copy_(orig[idx, off + 1 : off + 3])
        conv_state[idx, 2 : 2 + S].copy_(raw_qkv[b].float() if is_f32_state else raw_qkv[b].to(torch.bfloat16))
    return out


def _golden_cpu(
    hidden, w_qkv, w_fa, w_fb, w_beta, w_z, w_norm, w_o, conv_w_4_3p,
    conv_state, rec_state, conv_idx, ssm_idx, conv_acc, num_acc,
    a_log, dt_bias, scale, lower_bound, rms_norm_eps, ext_gate_cpu=None,
):
    B, S, H = hidden.shape
    N = int(a_log.shape[0])
    P = N * HEAD_DIM

    raw_qkv = _linear_cpu(hidden, w_qkv, torch.float32)
    conv_flat = _conv1d_silu_cpu(raw_qkv, conv_w_4_3p, conv_state, conv_idx, conv_acc)
    conv_qkv = conv_flat.view(B, S, 3, N, HEAD_DIM)

    fa = _linear_cpu(hidden, w_fa, torch.bfloat16)
    raw_decay = _linear_cpu(fa, w_fb, torch.bfloat16).view(B, S, N, HEAD_DIM)
    raw_beta = _linear_cpu(hidden, w_beta, torch.bfloat16).view(B, S, N)
    raw_gate = (
        ext_gate_cpu.view(B, S, N, HEAD_DIM)
        if ext_gate_cpu is not None
        else _linear_cpu(hidden, w_z, torch.bfloat16).view(B, S, N, HEAD_DIM)
    )

    q = conv_qkv[:, :, 0].float()
    k = conv_qkv[:, :, 1].float()
    v = conv_qkv[:, :, 2].float()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + QK_EPS)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + QK_EPS)
    decay = float(lower_bound) * torch.sigmoid(
        torch.exp(a_log.float()).view(1, 1, N, 1) * (raw_decay.float() + dt_bias.float().view(1, 1, N, HEAD_DIM))
    )
    beta = torch.sigmoid(raw_beta.float())

    rec_out = torch.empty((B, S, N, HEAD_DIM), dtype=torch.float32)
    s_idx = ssm_idx.view(B, S)
    for b in range(B):
        acc = int(num_acc[b])
        init_t = acc - 1 if acc > 0 else 0
        st = rec_state[int(s_idx[b, init_t])].float().clone()
        for t in range(S):
            st = st * torch.exp(decay[b, t]).unsqueeze(-2)
            kv = (st * k[b, t].unsqueeze(-2)).sum(dim=-1)
            delta = (v[b, t] - kv) * beta[b, t].unsqueeze(-1)
            st = st + delta.unsqueeze(-1) * k[b, t].unsqueeze(-2)
            rec_out[b, t] = (st * q[b, t].unsqueeze(-2)).sum(dim=-1) * float(scale)
            rec_state[int(s_idx[b, t])].copy_(st)

    inv_rms = torch.rsqrt(rec_out.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
    normed = rec_out * inv_rms * w_norm.float()
    gated = (normed * torch.sigmoid(raw_gate.float())).to(torch.bfloat16)
    out = _linear_cpu(gated.view(B, S, P), w_o, torch.bfloat16).view(B, S, H)
    return out, conv_state, rec_state


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.to("npu"), torch_npu.Format.FRACTAL_NZ)


def verify_case(
    fn, ws_fn, label, B, S, N, seed, conv_layout, use_ext_gate,
    wz_mode="nan", use_graph=False, weight_nd=False,
    conv_dtype=torch.bfloat16, rec_dtype=torch.float32,
):
    H = 7168
    P = N * HEAD_DIM
    scale = 128.0 ** -0.5
    lower_bound = -5.0
    rms_norm_eps = 1e-5
    gen = torch.Generator().manual_seed(seed)
    randn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt)

    hidden = randn((B, S, H))
    w_qkv = randn((3 * P, H))
    w_fa = randn((HEAD_DIM, H))
    w_fb = randn((P, HEAD_DIM))
    w_beta = randn((N, H))
    w_z = randn((P, H))
    w_norm = randn((HEAD_DIM,), torch.float32, 0.2)
    w_o = randn((H, P))

    if conv_layout == "3_4_D":
        conv_w_in = randn((3, 4, HEAD_DIM))
        conv_w_4_3p = conv_w_in.unsqueeze(1).expand(3, N, 4, HEAD_DIM).permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
    elif conv_layout == "3_N_4_D":
        conv_w_in = randn((3, N, 4, HEAD_DIM))
        conv_w_4_3p = conv_w_in.permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
    else:
        conv_w_4_3p = randn((4, 3 * P))
        conv_w_in = conv_w_4_3p

    conv_state = randn((B + 2, S + 3, 3 * P), conv_dtype)
    rec_state = randn((B * S + 2, N, HEAD_DIM, HEAD_DIM), rec_dtype, 0.002)
    conv_idx = torch.randperm(B, generator=gen).int() + 1
    if B >= 4:
        conv_idx[::7] = 0
    ssm_idx = torch.randperm(B * S, generator=gen).int() + 1
    conv_acc = (torch.arange(B, dtype=torch.int32) % (S + 1)).contiguous()
    num_acc = (S - conv_acc).contiguous()
    a_log = randn((N,), torch.float32, 0.1)
    dt_bias = randn((N, HEAD_DIM), torch.float32, 0.1)

    hidden_npu = hidden.to("npu")
    ext_gate_npu: Optional[torch.Tensor] = None
    ext_gate_cpu: Optional[torch.Tensor] = None
    if use_ext_gate:
        gate_a = randn((128, H)).to("npu")
        gate_b = randn((P, 128)).to("npu")
        ga = F.linear(hidden_npu, gate_a)
        ext_gate_npu = F.linear(ga, gate_b).contiguous()
        ext_gate_cpu = ext_gate_npu.cpu().view(B, S, P)

    exp_out, exp_conv, exp_rec = _golden_cpu(
        hidden, w_qkv, w_fa, w_fb, w_beta, w_z, w_norm, w_o, conv_w_4_3p,
        conv_state.clone(), rec_state.clone(), conv_idx, ssm_idx, conv_acc, num_acc,
        a_log, dt_bias, scale, lower_bound, rms_norm_eps, ext_gate_cpu=ext_gate_cpu,
    )

    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz
    if use_ext_gate:
        w_z_npu = None if wz_mode == "none" else torch.full((P, H), float("nan"), dtype=torch.bfloat16, device="npu")
    else:
        w_z_npu = to_w(w_z)

    args = (
        hidden_npu, to_w(w_qkv), to_w(w_fa), to_w(w_fb), to_w(w_beta), w_z_npu,
        w_norm.to("npu"), to_w(w_o), conv_w_in.to("npu"),
        conv_state.to("npu"), rec_state.to("npu"),
        conv_idx.to("npu"), ssm_idx.to("npu"), conv_acc.to("npu"), num_acc.to("npu"),
        a_log.to("npu"), dt_bias.to("npu"), scale, lower_bound, rms_norm_eps,
    )
    conv_st_npu, rec_st_npu = args[9], args[10]

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        if use_graph:
            _ = fn(*args, output_gate=ext_gate_npu)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                out_npu = fn(*args, output_gate=ext_gate_npu)
            conv_st_npu.copy_(conv_state)
            rec_st_npu.copy_(rec_state)
            torch.npu.synchronize()
            g.replay()
        else:
            out_npu = fn(*args, output_gate=ext_gate_npu)
    torch.npu.synchronize()

    err_out = (out_npu.cpu().float() - exp_out.float()).abs().max().item()
    err_conv = (conv_st_npu.cpu().float() - exp_conv.float()).abs().max().item()
    err_rec = (rec_st_npu.cpu().float() - exp_rec.float()).abs().max().item()
    torch.testing.assert_close(conv_st_npu[0].cpu(), conv_state[0], atol=0, rtol=0)
    torch.testing.assert_close(rec_st_npu[0].cpu(), rec_state[0], atol=0, rtol=0)
    tol = 8e-3 if rec_dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out_npu.cpu().float(), exp_out.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(conv_st_npu.cpu().float(), exp_conv.float(), atol=tol, rtol=tol)
    torch.testing.assert_close(rec_st_npu.cpu().float(), exp_rec.float(), atol=tol, rtol=tol)
    ws_mb = ws_fn(B, S, N, use_ext_gate) / (1024 * 1024)
    fmt = "ND" if weight_nd else "NZ"
    print(f"[PASS] {label:<30s} | {fmt} B={B:<3d} N={N:<2d} ext={int(use_ext_gate)} | out={err_out:.2e} conv={err_conv:.2e} rec={err_rec:.2e} | ws={ws_mb:.2f} MB")


def verify_replayssm_case(
    fn, commit_fn, label, B, S, N, L, seed, weight_nd, use_ext_gate,
    conv_dtype=torch.bfloat16, rec_dtype=torch.float32, sweep_all_acc=False,
):
    H = 7168
    P = N * HEAD_DIM
    scale = 128.0 ** -0.5
    gen = torch.Generator().manual_seed(seed)
    randn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt)
    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz

    w_qkv = to_w(randn((3 * P, H)))
    w_fa = to_w(randn((HEAD_DIM, H)))
    w_fb = to_w(randn((P, HEAD_DIM)))
    w_beta = to_w(randn((N, H)))
    w_z = None if use_ext_gate else to_w(randn((P, H)))
    w_norm = randn((HEAD_DIM,), torch.float32, 0.2).to("npu").contiguous()
    w_o = to_w(randn((H, P)))
    conv_w = randn((4, 3 * P)).to("npu").contiguous()
    a_log = randn((N,), torch.float32, 0.1).to("npu").contiguous()
    dt_bias = randn((N, HEAD_DIM), torch.float32, 0.1).to("npu").contiguous()

    active = torch.ones((B,), dtype=torch.bool)
    if B >= 8 and not sweep_all_acc:
        active[::7] = False
    init_conv = randn((B, S + 3, 3 * P), conv_dtype).to("npu")
    init_rec = randn((B, N, HEAD_DIM, HEAD_DIM), rec_dtype, 0.002).to("npu")

    conv_leg = torch.zeros((B + 2, S + 3, 3 * P), dtype=conv_dtype, device="npu")
    conv_leg[1 : B + 1].copy_(init_conv)
    rec_leg = torch.zeros((B * S + 2, N, HEAD_DIM, HEAD_DIM), dtype=rec_dtype, device="npu")
    for b in range(B):
        rec_leg[b * S + 1].copy_(init_rec[b])

    conv_rep = torch.zeros((B + 2, S + 3, 3 * P), dtype=conv_dtype, device="npu")
    conv_rep[0:B].copy_(init_conv)
    rec_rep = torch.zeros((2 * B + 2, N, HEAD_DIM, HEAD_DIM), dtype=rec_dtype, device="npu")
    rec_rep[0:B].copy_(init_rec)

    rawv = torch.zeros((B + 2, N, L, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    rawk = torch.zeros((B + 2, N, L, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    gk = torch.zeros((B + 2, N, L, HEAD_DIM), dtype=torch.float32, device="npu")
    beta = torch.zeros((B + 2, N, L), dtype=torch.float32, device="npu")

    conv_idx_leg = torch.where(active, torch.arange(1, B + 1, dtype=torch.int32), torch.zeros((B,), dtype=torch.int32)).to("npu")
    ssm_idx_leg = (torch.arange(B * S, dtype=torch.int32) + 1).to("npu")
    idx_rep = torch.where(active, torch.arange(0, B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)).to("npu")

    prev_acc = torch.zeros((B,), dtype=torch.int32, device="npu")
    leg_prev = None
    for rnd in range(2):
        hidden = randn((B, S, H)).to("npu").contiguous()
        ext_gate = randn((B, S, P)).to("npu").contiguous() if use_ext_gate else None
        trk_idx = torch.where(active, torch.arange(B, 2 * B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)).to("npu") if rnd > 0 else None
        trk_step = torch.where(active & (prev_acc.cpu() > 0), (prev_acc.cpu() // 2).clamp_min(0), torch.full((B,), -1, dtype=torch.int32)).to("npu") if rnd > 0 else None

        leg_acc_arg = prev_acc.clamp_min(1) if (rnd > 0 and sweep_all_acc) else prev_acc
        out_leg = fn(
            hidden, w_qkv, w_fa, w_fb, w_beta, w_z, w_norm, w_o, conv_w,
            conv_leg, rec_leg, conv_idx_leg, ssm_idx_leg, prev_acc, leg_acc_arg,
            a_log, dt_bias, scale, -5.0, 1e-5, output_gate=ext_gate,
        )
        out_rep = fn(
            hidden, w_qkv, w_fa, w_fb, w_beta, w_z, w_norm, w_o, conv_w,
            conv_rep, rec_rep, idx_rep, idx_rep, prev_acc, prev_acc,
            a_log, dt_bias, scale, -5.0, 1e-5, output_gate=ext_gate,
            replayssm_rawv=rawv, replayssm_rawk=rawk, replayssm_g=gk, replayssm_beta=beta,
            replayssm_track_indices=trk_idx, replayssm_steps_to_track=trk_step, pad_slot_id=-1,
        )
        torch.npu.synchronize()
        cmp_mask = active & (prev_acc.cpu() > 0) if (rnd > 0 and sweep_all_acc) else active
        assert (out_rep.cpu().float()[cmp_mask] - out_leg.cpu().float()[cmp_mask]).abs().max().item() == 0.0
        if (~active).any():
            assert out_rep.cpu().float()[~active].abs().max().item() == 0.0
        if rnd > 0:
            pa = prev_acc.cpu()
            for b in range(B):
                if active[b]:
                    if int(pa[b]) == 0:
                        assert (rec_rep[b] - init_rec[b]).abs().max().item() == 0.0
                    else:
                        assert (rec_rep[b] - leg_prev[b * S + int(pa[b]) - 1]).abs().max().item() == 0.0
                        assert (rec_rep[B + b] - leg_prev[b * S + int(trk_step[b])]).abs().max().item() == 0.0
        leg_prev = rec_leg[1 : B * S + 1].clone()
        if sweep_all_acc:
            prev_acc = torch.tensor([b % (S + 1) for b in range(B)], dtype=torch.int32, device="npu")
        else:
            prev_acc = torch.randint(1, S + 1, (B,), generator=gen, dtype=torch.int32).to("npu")

    # Multi-layer 5D commit_kda_replayssm flush check
    rec_5d = rec_rep.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous()
    commit_acc = prev_acc.clamp_min(1) if sweep_all_acc else prev_acc
    commit_fn(
        rec_5d, rawv.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous(),
        rawk.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous(),
        gk.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous(),
        beta.unsqueeze(0).repeat(2, 1, 1, 1).contiguous(),
        idx_rep, commit_acc, null_block_id=-1,
    )
    torch.npu.synchronize()
    pa = commit_acc.cpu()
    for b in range(B):
        if active[b] and (not sweep_all_acc or int(b % (S + 1)) > 0):
            exp = leg_prev[b * S + int(pa[b]) - 1]
            assert (rec_5d[0, b] - exp).abs().max().item() == 0.0
            assert (rec_5d[1, b] - exp).abs().max().item() == 0.0
    fmt = "ND" if weight_nd else "NZ"
    dt_tag = f"c={str(conv_dtype).split('.')[-1][:4]}/r={str(rec_dtype).split('.')[-1][:4]}"
    print(f"[PASS] {label:<30s} | {fmt} B={B:<3d} N={N:<2d} {dt_tag} | 2-rnd+5D-commit bit-exact=0.00e+00")


def verify_audit_regression_gates(fn, commit_fn):
    """5 production anti-regression gates (MKDA-1..8, modeled on FlashKDA v19.2 audit)."""
    # Gate A (MKDA-1 & v5.4 N=96): High-amplitude N=48, N=64, N=96 (ND & NZ) L1 W_beta non-overflow vs CPU golden
    for N, wnd in [(48, True), (64, False), (96, True)]:
        B, S, H = 4 if N == 96 else 8, 8, 1024 if N == 96 else 2048
        P = N * HEAD_DIM
        gen = torch.Generator().manual_seed(5100 + N)
        rn = lambda sh, dt=torch.bfloat16, sc=0.15: (torch.randn(sh, generator=gen) * sc).to(dt)
        hidden = rn((B, S, H))
        w_qkv = rn((3 * P, H), sc=0.05); w_fa = rn((128, H)); w_fb = rn((P, 128))
        w_beta = rn((N, H), sc=0.30); w_norm = rn((128,), torch.float32, 0.5)
        w_o = rn((H, P), sc=0.05); cw = rn((4, 3 * P), sc=0.2)
        cs = rn((B + 2, S + 3, 3 * P), sc=0.1)
        rs = rn((B * S + 2, N, 128, 128), torch.float32, 0.05)
        cidx = torch.arange(1, B + 1, dtype=torch.int32)
        sidx = torch.arange(1, B * S + 1, dtype=torch.int32)
        acc = torch.ones((B,), dtype=torch.int32)
        al = rn((N,), torch.float32, 0.2); dt = rn((N, 128), torch.float32, 0.2)
        gate = rn((B, S, P), sc=0.3)
        exp_o, _, exp_r = _golden_cpu(
            hidden, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, cw,
            cs.clone(), rs.clone(), cidx, sidx, acc, acc, al, dt,
            128.0**-0.5, -5.0, 1e-5, ext_gate_cpu=gate,
        )
        to_w = (lambda t: t.to("npu").contiguous()) if wnd else _to_nz
        rs_n = rs.to("npu").contiguous()
        out = fn(
            hidden.to("npu"), to_w(w_qkv), to_w(w_fa), to_w(w_fb), to_w(w_beta), None,
            w_norm.to("npu"), to_w(w_o), cw.to("npu"), cs.to("npu").contiguous(), rs_n,
            cidx.to("npu"), sidx.to("npu"), acc.to("npu"), acc.to("npu"),
            al.to("npu"), dt.to("npu"), 128.0**-0.5, -5.0, 1e-5, output_gate=gate.to("npu"),
        )
        torch.npu.synchronize()
        eo = (out.cpu().float() - exp_o.float()).abs().max().item()
        er = (rs_n.cpu().float() - exp_r.float()).abs().max().item()
        assert max(eo, er) < 1.5e-2, f"MKDA-1 regression N={N} ND={wnd}: out={eo:.3e} rec={er:.3e}"
    print(f"[PASS] {'Gate_MKDA1_N48_N64_N96_Amp':<30s} | ND+NZ N=48,64,96 high-amp W_beta L1 OK")

    # Gate B (MKDA-3): Legacy pad_slot_id=0 & -1 immutability + canary HBM underflow guard
    B, S, N, H = 8, 8, 6, 256; P = N * HEAD_DIM
    gen = torch.Generator().manual_seed(5200)
    rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    h = rn((B, S, H)); g = rn((B, S, P))
    wq = rn((3 * P, H)); wfa = rn((128, H)); wfb = rn((P, 128)); wb = rn((N, H))
    wn = rn((128,), torch.float32, 0.2); wo = rn((H, P)); cw = rn((4, 3 * P))
    al = rn((N,), torch.float32, 0.1); dt = rn((N, 128), torch.float32, 0.1)
    big_rs = torch.full((B * S + 16, N, 128, 128), 3.25, dtype=torch.float32, device="npu")
    rs_view = big_rs[8:]
    cs_pad = torch.full((B + 2, S + 3, 3 * P), 1.5, dtype=torch.bfloat16, device="npu")
    cidx_m1 = torch.tensor([-1, 0, -1, 1, 2, 3, -1, 4], dtype=torch.int32, device="npu")
    sidx_m1 = torch.arange(B * S, dtype=torch.int32, device="npu").view(B, S)
    sidx_m1[0] = -1; sidx_m1[2] = -1; sidx_m1[6] = -1
    acc_m1 = torch.full((B,), 4, dtype=torch.int32, device="npu")
    out_m1 = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view, cidx_m1, sidx_m1.reshape(-1).contiguous(),
                acc_m1, acc_m1, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g, pad_slot_id=-1)
    torch.npu.synchronize()
    assert (big_rs[:8] - 3.25).abs().max().item() == 0.0
    assert out_m1[0].float().abs().max().item() == 0.0 and out_m1[2].float().abs().max().item() == 0.0
    print(f"[PASS] {'Gate_MKDA3_Legacy_PadGuard':<30s} | pad=-1 canary=0.00e+00 padded_out=0.00e+00")

    # Gate C (MKDA-5 & MKDA-8): SGLang 4D A_log [1,1,N,1] + 1D dt_bias [N*128] + int64 indices
    al4 = al.view(1, 1, N, 1).contiguous()
    dt1 = dt.view(N * HEAD_DIM).contiguous()
    i64 = torch.tensor([0, 1, 2, -1, 4, 5, 6, 7], dtype=torch.int64, device="npu")
    a64 = torch.full((B,), 2, dtype=torch.int64, device="npu")
    rv = rn((B + 2, N, 8, 128)); rk = rn((B + 2, N, 8, 128))
    rg = (-torch.rand((B + 2, N, 8, 128), generator=gen)).to("npu").contiguous()
    rb = torch.rand((B + 2, N, 8), generator=gen).to("npu").contiguous()
    out_sg = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad.clone(), rs_view.clone(),
                i64, i64, a64, a64, al4, dt1, 128.0**-0.5, -5.0, 1e-5, output_gate=g,
                replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb)
    commit_fn(rs_view.clone(), rv, rk, rg, rb, i64, a64)
    torch.npu.synchronize()
    assert torch.isfinite(out_sg).all() and out_sg[3].float().abs().max().item() == 0.0
    print(f"[PASS] {'Gate_MKDA5_SGLang_4D_i64':<30s} | 4D A_log + 1D dt_bias + int64 idx OK")

    # Gate F (v5.4): Zero-copy strided head-group views t[:, 24:48] bit-exact vs contiguous
    rs_full = torch.randn((B + 2, 96, 128, 128), generator=gen).mul(0.03).to(torch.bfloat16).to("npu").contiguous()
    rv_full = rn((B + 2, 96, 8, 128)); rk_full = rn((B + 2, 96, 8, 128))
    rg_full = (-torch.rand((B + 2, 96, 8, 128), generator=gen)).to("npu").contiguous()
    rb_full = torch.rand((B + 2, 96, 8), generator=gen).to("npu").contiguous()
    g_full = rn((B, S, 96 * HEAD_DIM))
    rs_v, rv_v, rk_v, rg_v, rb_v = rs_full[:, 24 : 24 + N], rv_full[:, 24 : 24 + N], rk_full[:, 24 : 24 + N], rg_full[:, 24 : 24 + N], rb_full[:, 24 : 24 + N]
    g_v = g_full[:, :, 24 * HEAD_DIM : (24 + N) * HEAD_DIM]
    assert not rs_v.is_contiguous() and not rv_v.is_contiguous() and not g_v.is_contiguous()
    rs_c, rv_c, rk_c, rg_c, rb_c, g_c = rs_v.contiguous(), rv_v.contiguous(), rk_v.contiguous(), rg_v.contiguous(), rb_v.contiguous(), g_v.contiguous()
    o_v = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad.clone(), rs_v,
             i64, i64, a64, a64, al4, dt1, 128.0**-0.5, -5.0, 1e-5, output_gate=g_v,
             replayssm_rawv=rv_v, replayssm_rawk=rk_v, replayssm_g=rg_v, replayssm_beta=rb_v)
    o_c = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad.clone(), rs_c,
             i64, i64, a64, a64, al4, dt1, 128.0**-0.5, -5.0, 1e-5, output_gate=g_c,
             replayssm_rawv=rv_c, replayssm_rawk=rk_c, replayssm_g=rg_c, replayssm_beta=rb_c)
    torch.npu.synchronize()
    assert (o_v - o_c).abs().max().item() == 0.0 and (rs_v - rs_c).abs().max().item() == 0.0
    assert (rv_v - rv_c).abs().max().item() == 0.0 and (rb_v - rb_c).abs().max().item() == 0.0
    print(f"[PASS] {'Gate_v54_Strided_Views':<30s} | t[:,24:30] zero-copy view bit-exact=0.00e+00")

    # Gate D (MKDA-4 & MKDA-6): B=0 empty + CPU/non-contig rejection + Meta/FakeTensor
    out0 = fn(torch.zeros((0, S, H), dtype=torch.bfloat16, device="npu"), wq, wfa, wfb, wb, None, wn, wo, cw,
              cs_pad, rs_view, torch.zeros((0,), dtype=torch.int32, device="npu"),
              torch.zeros((0,), dtype=torch.int32, device="npu"),
              torch.zeros((0,), dtype=torch.int32, device="npu"),
              torch.zeros((0,), dtype=torch.int32, device="npu"),
              al4, dt1, 128.0**-0.5, -5.0, 1e-5, output_gate=torch.zeros((0, S, P), dtype=torch.bfloat16, device="npu"))
    assert tuple(out0.shape) == (0, S, H)
    for bad_fn in (
        lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view,
                   i64.int(), i64.int(), a64.int(), a64.int(), al.cpu(), dt, 0.1, -5.0, 1e-5, output_gate=g,
                   replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb),
        lambda: fn(_to_nz(h.cpu()), wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view,
                   i64.int(), i64.int(), a64.int(), a64.int(), al, dt, 0.1, -5.0, 1e-5, output_gate=g,
                   replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb),
        lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view,
                   i64.int(), i64.int(), a64.int(), a64.int(), al, dt, 0.1, -5.0, 1e-5,
                   output_gate=torch.zeros((P, B * S), dtype=torch.bfloat16, device="npu"),
                   replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb),
        lambda: commit_fn(rs_view, rv.transpose(1, 2).contiguous().transpose(1, 2), rk, rg, rb, i64.int(), a64.int()),
        lambda: commit_fn(rs_view[:1].expand(4, N, 128, 128), rv, rk, rg, rb, i64.int(), a64.int()),
        lambda: commit_fn(rs_view, rv, rk[:2], rg, rb, i64.int(), a64.int()),
        # MKDA-15 & MKDA-17: 32B unaligned slice & requires_grad=True weight outside torch.no_grad()
        lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view,
                   i64.int(), i64.int(), a64.int(), a64.int(), al,
                   torch.zeros((N * 128 + 1,), dtype=torch.float32, device="npu")[1:].view(N, 128),
                   0.1, -5.0, 1e-5, output_gate=g,
                   replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb),
        lambda: fn(h, wq.clone().requires_grad_(True), wfa, wfb, wb, None, wn, wo, cw, cs_pad, rs_view,
                   i64.int(), i64.int(), a64.int(), a64.int(), al, dt, 0.1, -5.0, 1e-5, output_gate=g,
                   replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb),
    ):
        caught = False
        try:
            bad_fn()
        except RuntimeError:
            caught = True
        assert caught, "Expected RuntimeError for invalid device/format/stride input"
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        om = fn(torch.empty((2, S, H), dtype=torch.bfloat16, device="meta"),
                torch.empty((3 * P, H), dtype=torch.bfloat16, device="meta"),
                torch.empty((128, H), dtype=torch.bfloat16, device="meta"),
                torch.empty((P, 128), dtype=torch.bfloat16, device="meta"),
                torch.empty((N, H), dtype=torch.bfloat16, device="meta"), None,
                torch.empty((128,), dtype=torch.float32, device="meta"),
                torch.empty((H, P), dtype=torch.bfloat16, device="meta"),
                torch.empty((4, 3 * P), dtype=torch.bfloat16, device="meta"),
                torch.empty((4, S + 3, 3 * P), dtype=torch.bfloat16, device="meta"),
                torch.empty((4, N, 128, 128), dtype=torch.float32, device="meta"),
                torch.empty((2,), dtype=torch.int32, device="meta"),
                torch.empty((2 * S,), dtype=torch.int32, device="meta"),
                torch.empty((2,), dtype=torch.int32, device="meta"),
                torch.empty((2,), dtype=torch.int32, device="meta"),
                torch.empty((1, 1, N, 1), dtype=torch.float32, device="meta"),
                torch.empty((N * 128,), dtype=torch.float32, device="meta"), 0.1, -5.0, 1e-5)
        assert tuple(om.shape) == (2, S, H)
    print(f"[PASS] {'Gate_MKDA4_6_B0_Fuzz_Meta':<30s} | B=0 + CPU/non-contig reject + FakeTensor OK")

    # Gate E (MKDA-7): Sticky ACL error resilience + NPUGraph in-place mutate D-Cache coherence
    try:
        _ = torch_npu.npu_format_cast(torch.zeros((1, 256), dtype=torch.bfloat16, device="npu"), torch_npu.Format.FRACTAL_NZ)
    except RuntimeError:
        pass
    s = torch.npu.Stream()
    cs_g, rs_g = cs_pad.clone(), rs_view.clone()
    rv_g, rk_g, rg_g, rb_g = rv.clone(), rk.clone(), rg.clone(), rb.clone()
    i_g = torch.arange(0, B, dtype=torch.int32, device="npu")
    a_g = torch.full((B,), 3, dtype=torch.int32, device="npu")
    gr = torch.npu.NPUGraph()
    with torch.npu.stream(s):
        with torch.npu.graph(gr, stream=s):
            og = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_g, rs_g, i_g, i_g, a_g, a_g, al, dt,
                    128.0**-0.5, -5.0, 1e-5, output_gate=g,
                    replayssm_rawv=rv_g, replayssm_rawk=rk_g, replayssm_g=rg_g, replayssm_beta=rb_g)
    s.synchronize()
    i_new = torch.arange(B - 1, -1, -1, dtype=torch.int32, device="npu"); i_new[0] = -1
    a_new = torch.full((B,), 5, dtype=torch.int32, device="npu")
    i_g.copy_(i_new); a_g.copy_(a_new); cs_g.copy_(cs_pad); rs_g.copy_(rs_view)
    rv_g.copy_(rv); rk_g.copy_(rk); rg_g.copy_(rg); rb_g.copy_(rb); og.zero_()
    s.synchronize(); gr.replay(); s.synchronize()
    cs_ref, rs_ref = cs_pad.clone(), rs_view.clone()
    oref = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs_ref, rs_ref, i_new, i_new, a_new, a_new, al, dt,
              128.0**-0.5, -5.0, 1e-5, output_gate=g,
              replayssm_rawv=rv.clone(), replayssm_rawk=rk.clone(), replayssm_g=rg.clone(), replayssm_beta=rb.clone())
    torch.npu.synchronize()
    assert (og - oref).abs().max().item() == 0.0 and (rs_g - rs_ref).abs().max().item() == 0.0
    print(f"[PASS] {'Gate_MKDA7_StickyACL_Graph':<30s} | sticky-ACL + NPUGraph mutate=0.00e+00")

    # Gate F (v5.7 Scheme B): Zero-Copy Dual-Pool Legacy (initial_state_source) + 5D intermediate_ssm + real slot 0 / pad -1
    B_dp, S_dp, N_dp, H_dp = 8, 6, 12, 1024
    P_dp = N_dp * 128
    torch.manual_seed(5701)
    h_dp = torch.randn((B_dp, S_dp, H_dp), dtype=torch.bfloat16, device="npu") * 0.1
    wq_dp = torch.randn((3 * P_dp, H_dp), dtype=torch.bfloat16, device="npu") * (H_dp ** -0.5)
    wfa_dp = torch.randn((128, H_dp), dtype=torch.bfloat16, device="npu") * (H_dp ** -0.5)
    wfb_dp = torch.randn((P_dp, 128), dtype=torch.bfloat16, device="npu") * (128 ** -0.5)
    wb_dp = torch.randn((N_dp, H_dp), dtype=torch.bfloat16, device="npu") * (H_dp ** -0.5)
    wn_dp = torch.ones((128,), dtype=torch.float32, device="npu")
    wo_dp = torch.randn((H_dp, P_dp), dtype=torch.bfloat16, device="npu") * (P_dp ** -0.5)
    cw_dp = torch.randn((3, N_dp, 4, 128), dtype=torch.bfloat16, device="npu") * 0.1
    al_dp = torch.randn((N_dp,), dtype=torch.float32, device="npu") * 0.1 - 1.0
    dt_dp = torch.randn((N_dp, 128), dtype=torch.float32, device="npu") * 0.1
    g_dp = torch.randn((B_dp, S_dp, P_dp), dtype=torch.bfloat16, device="npu") * 0.1
    # Conv pool with L_conv = S_dp + 4 > S_dp + 2, exercised via zero-copy slice [:, -(S+2):, :]
    conv_dp_full = torch.randn((B_dp + 2, S_dp + 4, 3 * P_dp), dtype=torch.bfloat16, device="npu") * 0.1
    # Real SGLang slot indices including slot 0 active and slot -1 padded (row 2)!
    c_idx_dp = torch.tensor([0, 3, -1, 5, 1, 7, 2, 4], dtype=torch.int32, device="npu")
    init_idx_dp = torch.tensor([0, 4, -1, 2, 6, 1, 5, 3], dtype=torch.int32, device="npu")
    int_idx_dp = torch.tensor([0, 5, -1, 1, 4, 2, 7, 3], dtype=torch.int32, device="npu")
    c_acc_dp = torch.full((B_dp,), S_dp, dtype=torch.int32, device="npu")
    s_acc_dp = torch.zeros((B_dp,), dtype=torch.int32, device="npu")
    temporal_f32 = torch.randn((B_dp + 2, N_dp, 128, 128), dtype=torch.float32, device="npu") * 0.05
    temporal_f32_snap = temporal_f32.clone()
    # Reference 4D single-pool (FP32) with explicit pad_slot_id=-1
    rec_4d_ref = torch.zeros((B_dp * S_dp, N_dp, 128, 128), dtype=torch.float32, device="npu")
    ssm_4d_idx = torch.full((B_dp, S_dp), -1, dtype=torch.int32, device="npu")
    for b in range(B_dp):
        if init_idx_dp[b].item() >= 0:
            rec_4d_ref[b * S_dp].copy_(temporal_f32[init_idx_dp[b].item()])
            for t in range(S_dp):
                ssm_4d_idx[b, t] = b * S_dp + t
    conv_4d_full = conv_dp_full.clone()
    out_4d_ref = fn(h_dp, wq_dp, wfa_dp, wfb_dp, wb_dp, None, wn_dp, wo_dp, cw_dp,
                    conv_4d_full[:, -(S_dp + 2):, :], rec_4d_ref, c_idx_dp, ssm_4d_idx,
                    c_acc_dp, torch.ones((B_dp,), dtype=torch.int32, device="npu"), al_dp, dt_dp,
                    128.0**-0.5, -5.0, 1e-5, output_gate=g_dp, pad_slot_id=-1)
    # Scheme B 5D Dual-Pool cross-dtype (FP32 temporal -> BF16 intermediate_ssm, default pad_slot_id=-1!)
    interm_5d_bf16 = torch.full((B_dp + 2, S_dp, N_dp, 128, 128), 3.25, dtype=torch.bfloat16, device="npu")
    conv_5d_full = conv_dp_full.clone()
    out_5d_dp = fn(h_dp, wq_dp, wfa_dp, wfb_dp, wb_dp, None, wn_dp, wo_dp, cw_dp,
                   conv_5d_full[:, -(S_dp + 2):, :], interm_5d_bf16, c_idx_dp, int_idx_dp,
                   c_acc_dp, s_acc_dp, al_dp, dt_dp,
                   128.0**-0.5, -5.0, 1e-5, output_gate=g_dp,
                   initial_state_source=temporal_f32, initial_state_indices=init_idx_dp)
    torch.npu.synchronize()
    assert (temporal_f32 - temporal_f32_snap).abs().max().item() == 0.0
    assert (out_5d_dp - out_4d_ref).abs().max().item() == 0.0
    assert (conv_5d_full - conv_4d_full).abs().max().item() == 0.0
    assert out_5d_dp[2].abs().max().item() == 0.0
    for b in range(B_dp):
        if int_idx_dp[b].item() >= 0:
            got_b = interm_5d_bf16[int_idx_dp[b].item()]
            exp_b = rec_4d_ref[b * S_dp:(b + 1) * S_dp].to(torch.bfloat16)
            assert (got_b.float() - exp_b.float()).abs().max().item() == 0.0
    assert (interm_5d_bf16[6].float() - 3.25).abs().max().item() == 0.0
    print(f"[PASS] {'Gate_v57_DualPool_5D_ZeroCopy':<30s} | slot0+pad(-1)+5D+FP32->BF16+convSlice=0.00e+00")

    # 8. v5.9 Stage 1 (Fused Low-Rank Output Gate) + Stage 2 (Native int64 + query_start_loc + OOB + 2D Ragged)
    B_f, S_f, N_f, H_f, r_f = 4, 6, 12, 1024, 64
    P_f = N_f * 128
    torch.manual_seed(5901)
    h3_f = torch.randn((B_f, S_f, H_f), dtype=torch.bfloat16, device="npu") * 0.1
    wq_f = torch.randn((3 * P_f, H_f), dtype=torch.bfloat16, device="npu") * (H_f ** -0.5)
    wfa_f = torch.randn((128, H_f), dtype=torch.bfloat16, device="npu") * (H_f ** -0.5)
    wfb_f = torch.randn((P_f, 128), dtype=torch.bfloat16, device="npu") * (128 ** -0.5)
    wb_f = torch.randn((N_f, H_f), dtype=torch.bfloat16, device="npu") * (H_f ** -0.5)
    wga_f = torch.randn((r_f, H_f), dtype=torch.bfloat16, device="npu") * (H_f ** -0.5)
    wgb_f = torch.randn((P_f, r_f), dtype=torch.bfloat16, device="npu") * (r_f ** -0.5)
    wn_f = torch.ones((128,), dtype=torch.bfloat16, device="npu")
    wo_f = torch.randn((H_f, P_f), dtype=torch.bfloat16, device="npu") * (P_f ** -0.5)
    cw_raw_f = torch.randn((3 * P_f, 1, 4), dtype=torch.float32, device="npu") * 0.1  # FP32 conv1d_weight
    cw_f = cw_raw_f.view(3, N_f, 128, 4).transpose(2, 3)  # zero-copy strided FP32
    al_f = torch.randn((N_f,), dtype=torch.bfloat16, device="npu") * 0.1 - 1.0
    dt_f = torch.randn((N_f, 128), dtype=torch.bfloat16, device="npu") * 0.1
    # Mixed lengths [6, 0, 4, 6] -> T = 16 ragged tokens + unclamped OOB garbage slot 99999 on empty row 1
    starts_f = torch.tensor([0, 6, 6, 10, 16], dtype=torch.int64, device="npu")
    h2_f = torch.cat([h3_f[0, :6], h3_f[2, :4], h3_f[3, :6]], dim=0).contiguous()
    h3_pad_f = h3_f.clone()
    h3_pad_f[1].zero_()
    h3_pad_f[2, 4:].zero_()
    c_idx_f = torch.tensor([0, 99999, 2, 1], dtype=torch.int64, device="npu")
    s_idx_f = torch.tensor([0, 88888, 2, 1], dtype=torch.int64, device="npu")
    conv_f_a = torch.randn((B_f + 2, S_f + 2, 3 * P_f), dtype=torch.bfloat16, device="npu") * 0.1
    conv_f_b = conv_f_a.clone()
    src_f = torch.randn((B_f + 2, N_f, 128, 128), dtype=torch.bfloat16, device="npu") * 0.05
    rec_f_a = torch.zeros((B_f + 2, S_f, N_f, 128, 128), dtype=torch.bfloat16, device="npu")
    rec_f_b = torch.zeros_like(rec_f_a)
    out_3d_f = fn(
        h3_pad_f, wq_f, wfa_f, wfb_f, wb_f, None, wn_f, wo_f, cw_f,
        conv_f_a, rec_f_a, c_idx_f, s_idx_f, None, None, al_f, dt_f,
        128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src_f, initial_state_indices=c_idx_f,
        output_gate_a_weight=wga_f, output_gate_b_weight=wgb_f,
        query_start_loc=starts_f,
    )
    out_2d_f = fn(
        h2_f, wq_f, wfa_f, wfb_f, wb_f, None, wn_f, wo_f, cw_f,
        conv_f_b, rec_f_b, c_idx_f, s_idx_f, None, None, al_f, dt_f,
        128.0 ** -0.5, -5.0, 1e-5,
        initial_state_source=src_f, initial_state_indices=c_idx_f,
        output_gate_a_weight=wga_f, output_gate_b_weight=wgb_f,
        query_start_loc=starts_f, seq_len=S_f,
    )
    torch.npu.synchronize()
    exp_2d_f = torch.cat([out_3d_f[0, :6], out_3d_f[2, :4], out_3d_f[3, :6]], dim=0)
    assert (out_2d_f - exp_2d_f).abs().max().item() == 0.0
    assert (conv_f_b - conv_f_a).abs().max().item() == 0.0
    assert (rec_f_b - rec_f_a).abs().max().item() == 0.0
    assert out_3d_f[1].abs().max().item() == 0.0 and out_3d_f[2, 4:].abs().max().item() == 0.0
    print(f"[PASS] {'Gate_v59_Stage12_Fusion':<30s} | LR-Gate+int64+QStart+OOB+2DRagged+BF16+StridedConv=0.00e+00")

    # 9. v6.0 MXFP8 W8A8 (ND & FRACTAL_NZ + Mixed BF16 f_b/g_b + On-Chip AIV Quant == CANN npu_dynamic_mx_quant)
    B_m, S_m, N_m, H_m, r_m = 4, 6, 12, 1024, 128
    P_m = N_m * 128
    torch.manual_seed(6001)
    def _q_mx(t):
        qf, qs = torch_npu.npu_dynamic_mx_quant(t.contiguous(), axis=-1, round_mode="rint", dst_type=24)
        return qf.contiguous(), qs.reshape(*t.shape[:-1], t.shape[-1] // 32).contiguous()
    def _dq_cpu(qf, qs):
        sc = qs.cpu().view(torch.uint8).to(torch.int32)
        return qf.cpu().float() * torch.ldexp(torch.ones_like(sc, dtype=torch.float32), sc - 127).repeat_interleave(32, dim=-1)

    h_m = (torch.randn((B_m, S_m, H_m), dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    h_m_fp8, h_m_sc = _q_mx(h_m)
    wq_m, sq_m = _q_mx(torch.randn((3 * P_m, H_m), dtype=torch.bfloat16, device="npu") * (H_m ** -0.5))
    wfa_m, sfa_m = _q_mx(torch.randn((128, H_m), dtype=torch.bfloat16, device="npu") * (H_m ** -0.5))
    wfb_m = (torch.randn((P_m, 128), dtype=torch.bfloat16, device="npu") * (128 ** -0.5)).contiguous()
    wb_m, sb_m = _q_mx(torch.randn((N_m, H_m), dtype=torch.bfloat16, device="npu") * (H_m ** -0.5))
    wga_m, sga_m = _q_mx(torch.randn((r_m, H_m), dtype=torch.bfloat16, device="npu") * (H_m ** -0.5))
    wgb_m = (torch.randn((P_m, r_m), dtype=torch.bfloat16, device="npu") * (r_m ** -0.5)).contiguous()
    wo_m, so_m = _q_mx(torch.randn((H_m, P_m), dtype=torch.bfloat16, device="npu") * (P_m ** -0.5))
    wn_m = torch.ones((128,), dtype=torch.float32, device="npu")
    cw_m_43p = (torch.randn((4, 3 * P_m), dtype=torch.float32, device="npu") * 0.1).contiguous()
    al_m = (torch.randn((N_m,), dtype=torch.float32, device="npu") * 0.1 - 1.0).contiguous()
    dt_m = (torch.randn((N_m, 128), dtype=torch.float32, device="npu") * 0.1).contiguous()
    conv_m0 = (torch.randn((B_m + 2, S_m + 2, 3 * P_m), dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    rec_m0 = (torch.randn((B_m * S_m + 2, N_m, 128, 128), dtype=torch.float32, device="npu") * 0.05).contiguous()
    c_idx_m = torch.arange(1, B_m + 1, dtype=torch.int32, device="npu")
    s_idx_m = torch.arange(1, B_m * S_m + 1, dtype=torch.int32, device="npu").view(B_m, S_m)
    acc_m = torch.ones((B_m,), dtype=torch.int32, device="npu")

    # Dynamic BF16 ND vs Pre-Quant FP8 NZ (mixed ND BF16 f_b/g_b)
    cm_nd, rm_nd = conv_m0.clone(), rec_m0.clone()
    out_mx_nd = fn(
        h_m, wq_m, wfa_m, wfb_m, wb_m, None, wn_m, wo_m, cw_m_43p,
        cm_nd, rm_nd, c_idx_m, s_idx_m, acc_m, acc_m, al_m, dt_m,
        128.0 ** -0.5, -5.0, 1e-5,
        output_gate_a_weight=wga_m, output_gate_b_weight=wgb_m,
        qkv_projection_weight_scale=sq_m, decay_projection_a_weight_scale=sfa_m,
        beta_projection_weight_scale=sb_m, output_projection_weight_scale=so_m,
        output_gate_a_weight_scale=sga_m,
    )
    cm_nz, rm_nz = conv_m0.clone(), rec_m0.clone()
    out_mx_nz_pq = fn(
        h_m_fp8, _to_nz(wq_m), _to_nz(wfa_m), wfb_m, _to_nz(wb_m), None, wn_m, _to_nz(wo_m), cw_m_43p,
        cm_nz, rm_nz, c_idx_m, s_idx_m, acc_m, acc_m, al_m, dt_m,
        128.0 ** -0.5, -5.0, 1e-5,
        output_gate_a_weight=_to_nz(wga_m), output_gate_b_weight=wgb_m,
        qkv_projection_weight_scale=sq_m, decay_projection_a_weight_scale=sfa_m,
        beta_projection_weight_scale=sb_m, output_projection_weight_scale=so_m,
        output_gate_a_weight_scale=sga_m, hidden_states_scale=h_m_sc,
    )
    torch.npu.synchronize()
    assert (out_mx_nd.float() - out_mx_nz_pq.float()).abs().max().item() == 0.0
    # Independent cannbot FP32 + OCP MXFP8 golden
    xh_dq = _dq_cpu(h_m_fp8, h_m_sc)
    raw_qkv_g = torch.matmul(xh_dq, _dq_cpu(wq_m, sq_m).T)
    conv_g_st = conv_m0.cpu().clone()
    conv_g = _conv1d_silu_cpu(raw_qkv_g, cw_m_43p.cpu(), conv_g_st, c_idx_m.cpu(), acc_m.cpu()).view(B_m, S_m, 3, N_m, 128)
    fa_g = torch.matmul(xh_dq, _dq_cpu(wfa_m, sfa_m).T).to(torch.bfloat16)
    dec_g = _linear_cpu(fa_g, wfb_m.cpu(), torch.bfloat16).view(B_m, S_m, N_m, 128)
    beta_g = torch.matmul(xh_dq, _dq_cpu(wb_m, sb_m).T).to(torch.bfloat16).view(B_m, S_m, N_m)
    ga_g = torch.matmul(xh_dq, _dq_cpu(wga_m, sga_m).T).to(torch.bfloat16)
    gate_g = _linear_cpu(ga_g, wgb_m.cpu(), torch.bfloat16).view(B_m, S_m, N_m, 128)
    qg = conv_g[:, :, 0].float(); kg = conv_g[:, :, 1].float(); vg = conv_g[:, :, 2].float()
    qg = qg * torch.rsqrt(qg.square().sum(dim=-1, keepdim=True) + QK_EPS)
    kg = kg * torch.rsqrt(kg.square().sum(dim=-1, keepdim=True) + QK_EPS)
    gk_g = -5.0 * torch.sigmoid(torch.exp(al_m.cpu().float()).view(1, 1, N_m, 1) * (dec_g.float() + dt_m.cpu().float().view(1, 1, N_m, 128)))
    bt_g = torch.sigmoid(beta_g.float())
    rec_g_st = rec_m0.cpu().clone()
    rec_o_g = torch.empty((B_m, S_m, N_m, 128), dtype=torch.float32)
    si_c = s_idx_m.cpu()
    for b in range(B_m):
        st = rec_g_st[int(si_c[b, 0])].float().clone()
        for t in range(S_m):
            st = st * torch.exp(gk_g[b, t]).unsqueeze(-2)
            kv = (st * kg[b, t].unsqueeze(-2)).sum(dim=-1)
            st = st + ((vg[b, t] - kv) * bt_g[b, t].unsqueeze(-1)).unsqueeze(-1) * kg[b, t].unsqueeze(-2)
            rec_o_g[b, t] = (st * qg[b, t].unsqueeze(-2)).sum(dim=-1) * (128.0 ** -0.5)
            rec_g_st[int(si_c[b, t])].copy_(st)
    yg_g = (rec_o_g * torch.rsqrt(rec_o_g.square().mean(dim=-1, keepdim=True) + 1e-5) * wn_m.cpu().float() * torch.sigmoid(gate_g.float())).to(torch.bfloat16)
    yg_fp8, yg_sc = _q_mx(yg_g.view(B_m, S_m, P_m).to("npu"))
    exp_mx_out = torch.matmul(_dq_cpu(yg_fp8, yg_sc), _dq_cpu(wo_m, so_m).T).to(torch.bfloat16)
    rel_mx = ((out_mx_nd.cpu().float() - exp_mx_out.float()).norm() / exp_mx_out.float().norm().clamp(min=1e-12)).item()
    assert rel_mx < 5e-3, f"Gate_v60_MXFP8_W8A8 rel={rel_mx:.3e}"
    print(f"[PASS] {'Gate_v60_MXFP8_W8A8':<30s} | ND==NZ==PreQuant=0.00e+00, vs_cannbot_golden rel={rel_mx:.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=None, help="Directory containing libmega_kda_cce.so & mega_kda_cce.py")
    ap.add_argument("--installed", action="store_true", help="Verify installed sgl_kernel_npu.operators.attention.kda.mega_recurrent_kda")
    args = ap.parse_args()

    if args.installed:
        from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm, mega_recurrent_kda
        from sgl_kernel_npu.operators.attention.kda.mega_recurrent_kda import get_workspace_bytes
        fn = mega_recurrent_kda
        commit_fn = commit_kda_replayssm
        ws_fn = get_workspace_bytes
        mode = "installed sgl_kernel_npu"
    else:
        target = Path(args.dir or ".").resolve()
        sys.path.insert(0, str(target))
        import mega_kda_cce
        loaded = mega_kda_cce.load_library(str(target / "libmega_kda_cce.so"))
        fn = mega_kda_cce.mega_recurrent_kda
        commit_fn = mega_kda_cce.commit_kda_replayssm
        ws_fn = mega_kda_cce.get_workspace_bytes
        mode = f"standalone ({loaded})"

    print(f"=== Verify sgl-kernel-npu CCE MegaKDA v6.0 (MXFP8 W8A8 + Fused Low-Rank Gate + Native int64/2D Ragged/QStart + Zero-Copy Weights + Dual-Pool 5D + 28/32-AIC Head-Panel Stream) [{mode}] ===")
    print(f"    PyTorch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}")

    cases = [
        ("NZ_TP16_mb1_internal",          16, 8,  6, 201, "4_3P",    False, "nan",  False, False, torch.bfloat16, torch.float32),
        ("NZ_TP16_mb1_ext_2stage_wzNaN",  16, 8,  6, 202, "3_N_4_D", True,  "nan",  False, False, torch.bfloat16, torch.float32),
        ("NZ_TP8_mb8_G2_NPUGraph_int",    64, 8, 12, 206, "4_3P",    False, "nan",  True,  False, torch.bfloat16, torch.float32),
        ("ND_TP16_mb1_internal",          16, 8,  6, 301, "4_3P",    False, "nan",  False, True,  torch.bfloat16, torch.float32),
        ("ND_TP16_mb1_ext_2stage_wzNaN",  16, 8,  6, 302, "3_N_4_D", True,  "nan",  False, True,  torch.bfloat16, torch.float32),
        ("ND_TP8_mb2_ext_2stage_wzNone",  16, 8, 12, 303, "3_4_D",   True,  "none", False, True,  torch.bfloat16, torch.float32),
        ("ND_TP4_mb2_internal_L0C_sync",   8, 8, 24, 304, "4_3P",    False, "nan",  False, True,  torch.bfloat16, torch.float32),
        ("ND_TP16_mb16_G2_pingpong_ext", 256, 8,  6, 305, "4_3P",    True,  "nan",  False, True,  torch.bfloat16, torch.float32),
        ("ND_TP8_mb8_G2_NPUGraph_int",    64, 8, 12, 306, "4_3P",    False, "nan",  True,  True,  torch.bfloat16, torch.float32),
        ("ND_TP4_mb8_G2_NPUGraph_ext",    32, 8, 24, 307, "4_3P",    True,  "nan",  True,  True,  torch.bfloat16, torch.float32),
        ("ND_TP8_mb8_FP32conv_BF16rec",   64, 8, 12, 308, "4_3P",    True,  "none", False, True,  torch.float32,  torch.bfloat16),
    ]
    for c in cases:
        verify_case(fn, ws_fn, *c)
    replay_cases = [
        ("ReplaySSM_ND_TP16_mb1_G1_ext",     16, 8,  6, 8, 401, True,  True,  torch.bfloat16, torch.float32, False),
        ("ReplaySSM_ND_TP8_mb8_G2_ext",      64, 8, 12, 8, 402, True,  True,  torch.bfloat16, torch.float32, False),
        ("ReplaySSM_NZ_TP4_mb4_G1_int",      16, 8, 24, 8, 403, False, False, torch.bfloat16, torch.float32, False),
        ("ReplaySSM_BF16rec_FP32conv_acc08", 18, 8,  6, 8, 404, True,  True,  torch.float32,  torch.bfloat16, True),
        ("ReplaySSM_ND_DP_N96_B8_BF16",       8, 8, 96, 8, 405, True,  True,  torch.bfloat16, torch.bfloat16, False),
    ]
    for rc in replay_cases:
        verify_replayssm_case(fn, commit_fn, *rc)
    verify_audit_regression_gates(fn, commit_fn)
    print(f"\nALL {len(cases) + len(replay_cases) + 9} DROP-IN + REPLAYSSM + AUDIT + DUAL-POOL + STAGE12 FUSION + MXFP8 GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
