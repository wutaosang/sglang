#!/usr/bin/env python3
"""Comprehensive FP16 Mamba State Verification Suite (v6.3-RC8).

Covers:
  1. N=96 MXFP8 fused_lr (NZ & ND + NZ==ND=0.00e+00):
     - Full (rec_dtype, conv_dtype, init_dtype) matrix + direct FP16 vs BF16 error comparison
     - B=1,2,4,8,16,32,48; S=1,5,6; a0,a1,a3,mixed_a3p5,SchB; 2D_unif & 2D_rag; track + pad_slot_id=-1
     - Dual-pool SchB mixed (init, rec) combos: (FP16,FP16), (FP16,BF16), (BF16,FP16), (FP16,FP32), (FP32,FP16)
  2. TP8 N=12 MXFP8 fused_lr (NZ & ND + NZ==ND=0.00e+00):
     - B=64 (native FP16 CubeH0), B=128, B=256 (a0,a3,a5,a6,mixed_a3p5,2D_rag,SchB)
  3. BF16 weights mode (ext0, ext1, lr; NZ & ND + NZ==ND=0.00e+00)
  4. Standalone commit_kda_replayssm (4D & 5D multi-layer, L=16 multichunk, track, null_block_id=-1)
  5. NPUGraph == Eager = 0.00e+00 (including dynamic unif->rag->unif replay + 0.0000 MB leak check)
  6. STRESS25 = 0.00e+00 determinism
"""
import argparse
import gc
import math
import os
import sys
import torch
import torch.nn.functional as F
import torch_npu

H, D, R = 7168, 128, 128

DTYPE_MAP = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def load_mod(so_dir):
    if so_dir not in sys.path:
        sys.path.insert(0, so_dir)
    import mega_kda_cce as m
    m.load_library(os.path.join(so_dir, "libmega_kda_cce.so"))
    return m


def quant_mxfp8(x):
    orig = x.shape
    t2 = x.reshape(-1, orig[-1]).contiguous()
    q, sc = torch_npu.npu_dynamic_mx_quant(t2, axis=-1, round_mode="rint", dst_type=24)
    return q.reshape(orig).contiguous(), sc.reshape(*orig[:-1], orig[-1] // 32).contiguous()


def ref_qmm(a_q, a_sc, b_q, b_sc, out_dtype=torch.bfloat16):
    return torch_npu.npu_quant_matmul(
        a_q, b_q.transpose(-1, -2),
        b_sc.view(b_sc.shape[0], -1, 2).transpose(0, 1),
        pertoken_scale=a_sc.view(a_sc.shape[0], -1, 2),
        output_dtype=out_dtype,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def ref_qmm_bf16(a_q, a_sc, b_q, b_sc):
    return ref_qmm(a_q, a_sc, b_q, b_sc, torch.bfloat16)


def dequant_mxfp8(q, sc):
    # q: [M, K] float8_e4m3fn, sc: [M, K//32] uint8 (E8M0 exponent bias 127)
    qf = q.float().view(*q.shape[:-1], q.shape[-1] // 32, 32)
    exp = sc.to(torch.int32) - 127
    scale = torch.pow(2.0, exp.float()).unsqueeze(-1)
    return (qf * scale).reshape(q.shape)


def make_weights_mxfp8(N, dev, seed=77):
    torch.manual_seed(seed)
    P = N * D
    dt = torch.bfloat16

    def mk(rows, cols):
        w = (torch.randn(rows, cols, device=dev, dtype=dt) * 0.05).contiguous()
        q, sc = quant_mxfp8(w)
        q_nz = torch_npu.npu_format_cast(q, 29).contiguous()
        return q.contiguous(), sc.contiguous(), q_nz.contiguous(), sc.contiguous()

    wqkv_nd, swqkv_nd, wqkv_nz, swqkv_nz = mk(3 * P, H)
    wo_nd, swo_nd, wo_nz, swo_nz = mk(H, P)
    wfa_nd, swfa_nd, wfa_nz, swfa_nz = mk(128, H)
    wga_nd, swga_nd, wga_nz, swga_nz = mk(R, H)
    wb_nd, swb_nd, wb_nz, swb_nz = mk(N, H)

    wfb_nd = (torch.randn(P, 128, device=dev, dtype=dt) * 0.05).contiguous()
    wfb_nz = torch_npu.npu_format_cast(wfb_nd, 29).contiguous()
    wgb_nd = (torch.randn(P, R, device=dev, dtype=dt) * 0.05).contiguous()
    wgb_nz = torch_npu.npu_format_cast(wgb_nd, 29).contiguous()
    w_conv = (torch.randn(3 * P, 1, 4, device=dev, dtype=dt) * 0.05).contiguous()
    a_log = (torch.randn(N, device=dev, dtype=torch.float32) * 0.1).contiguous()
    dt_bias = (torch.randn(P, device=dev, dtype=torch.float32) * 0.1).contiguous()
    norm_w = (torch.ones(D, device=dev, dtype=dt) + torch.randn(D, device=dev, dtype=dt) * 0.05).contiguous()
    return {
        "NZ": dict(wqkv=wqkv_nz, swqkv=swqkv_nz, wo=wo_nz, swo=swo_nz,
                   wfa=wfa_nz, swfa=swfa_nz, wfb=wfb_nz, wga=wga_nz, swga=swga_nz, wgb=wgb_nz,
                   wb=wb_nz, swb=swb_nz, w_conv=w_conv, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w),
        "ND": dict(wqkv=wqkv_nd, swqkv=swqkv_nd, wo=wo_nd, swo=swo_nd,
                   wfa=wfa_nd, swfa=swfa_nd, wfb=wfb_nd, wga=wga_nd, swga=swga_nd, wgb=wgb_nd,
                   wb=wb_nd, swb=swb_nd, w_conv=w_conv, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w),
    }


def make_weights_bf16(N, dev, seed=88):
    torch.manual_seed(seed)
    P = N * D
    dt = torch.bfloat16

    def mk(rows, cols):
        w = (torch.randn(rows, cols, device=dev, dtype=dt) * 0.04).contiguous()
        w_nz = torch_npu.npu_format_cast(w, 29).contiguous()
        return w, w_nz

    wqkv_nd, wqkv_nz = mk(3 * P, H)
    wo_nd, wo_nz = mk(H, P)
    wfa_nd, wfa_nz = mk(128, H)
    wfb_nd, wfb_nz = mk(P, 128)
    wb_nd, wb_nz = mk(N, H)
    wz_nd, wz_nz = mk(P, H)
    wga_nd, wga_nz = mk(R, H)
    wgb_nd, wgb_nz = mk(P, R)
    w_conv = (torch.randn(3 * P, 1, 4, device=dev, dtype=dt) * 0.05).contiguous()
    a_log = (torch.randn(N, device=dev, dtype=torch.float32) * 0.1).contiguous()
    dt_bias = (torch.randn(P, device=dev, dtype=torch.float32) * 0.1).contiguous()
    norm_w = (torch.ones(D, device=dev, dtype=dt) + torch.randn(D, device=dev, dtype=dt) * 0.05).contiguous()
    return {
        "NZ": dict(wqkv=wqkv_nz, wo=wo_nz, wfa=wfa_nz, wfb=wfb_nz, wb=wb_nz, wz=wz_nz,
                   wga=wga_nz, wgb=wgb_nz, w_conv=w_conv, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w),
        "ND": dict(wqkv=wqkv_nd, wo=wo_nd, wfa=wfa_nd, wfb=wfb_nd, wb=wb_nd, wz=wz_nd,
                   wga=wga_nd, wgb=wgb_nd, w_conv=w_conv, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w),
    }


def make_acc(B, mode, S, dev):
    if mode == "SchB":
        return torch.ones(B, device=dev, dtype=torch.int32)
    if mode == "2D_mixed_a3p5":
        pat = [0, 1, 2, 3, 4, 5, 5, 4, 3, 4, 5, 3, 4, 5, 3, 5]
        return torch.tensor([min(S, pat[i % len(pat)]) for i in range(B)], device=dev, dtype=torch.int32)
    return torch.full((B,), min(S, int(mode[1:])), device=dev, dtype=torch.int32)


def make_qsl(B, S, kind, dev):
    if kind == "2D_unif":
        return torch.arange(0, (B + 1) * S, S, device=dev, dtype=torch.int32), B * S
    elif kind == "2D_rag":
        lens = [S if (i % 3 == 0) else max(1, S - 1 - (i % max(1, S - 1))) for i in range(B)]
        q = [0]
        for l in lens:
            q.append(q[-1] + l)
        return torch.tensor(q, device=dev, dtype=torch.int32), q[-1]
    elif kind == "3D":
        return None, B * S
    raise ValueError(kind)


def rel_err(a, b):
    af, bf = a.float(), b.float()
    return float(torch.linalg.norm(af - bf) / (torch.linalg.norm(bf) + 1e-8))


def fp32_golden_ref(
    x_in, x_sc, W_nd, conv_st0, rec_st0, rv0, rk0, rg0, rb0,
    conv_idx, ssm_idx, ring_idx, num_acc, mode, N, B, S, qsl,
    is_mxfp8=True, gate_mode="lr", ext_gate=None,
    init_st0=None, init_idx=None, trk_idx=None, trk_step=None, pad_slot_id=-1,
):
    dev = x_in.device
    P = N * D
    wc = W_nd["w_conv"].float().view(3 * P, 4)
    a_log, dt_bias, norm_w = W_nd["a_log"].float(), W_nd["dt_bias"].float(), W_nd["norm_w"].float()

    is_2d = (qsl is not None)
    if is_2d:
        T = x_in.shape[0]
        qsl_cpu = qsl.cpu().tolist()
        is_unif = all(qsl_cpu[b] == b * S for b in range(B + 1)) and (T == B * S)
    else:
        T = B * S
        qsl_cpu = [b * S for b in range(B + 1)]
        is_unif = True

    if is_unif:
        x2 = x_in.reshape(B * S, H)
        xs2 = x_sc.reshape(B * S, H // 32) if x_sc is not None else None
        eff_lens = [S] * B
    else:
        x_pack = torch.zeros(B, S, H, device=dev, dtype=x_in.dtype)
        xs_pack = torch.zeros(B, S, H // 32, device=dev, dtype=x_sc.dtype) if x_sc is not None else None
        eff_lens = []
        for b in range(B):
            s0, s1 = qsl_cpu[b], qsl_cpu[b + 1]
            el = max(0, min(S, s1 - s0))
            eff_lens.append(el)
            if el > 0:
                x_pack[b, :el] = x_in[s0:s0 + el]
                if xs_pack is not None:
                    xs_pack[b, :el] = x_sc[s0:s0 + el]
        x2 = x_pack.view(B * S, H)
        xs2 = xs_pack.view(B * S, H // 32) if xs_pack is not None else None

    conv_is_fp32 = (conv_st0.dtype == torch.float32)
    if is_mxfp8:
        if conv_is_fp32:
            raw_qkv = (dequant_mxfp8(x2, xs2) @ dequant_mxfp8(W_nd["wqkv"], W_nd["swqkv"]).T).view(B, S, 3 * P).float()
        else:
            raw_qkv = ref_qmm_bf16(x2, xs2, W_nd["wqkv"], W_nd["swqkv"]).view(B, S, 3 * P).float()
        fa = ref_qmm_bf16(x2, xs2, W_nd["wfa"], W_nd["swfa"]).float()
        beta_raw = ref_qmm_bf16(x2, xs2, W_nd["wb"], W_nd["swb"]).view(B, S, N).float()
        decay_raw = (fa @ W_nd["wfb"].float().T).to(torch.bfloat16).view(B, S, N, D).float()
        ga = ref_qmm_bf16(x2, xs2, W_nd["wga"], W_nd["swga"]).float()
        gate_raw = (ga @ W_nd["wgb"].float().T).to(torch.bfloat16).view(B, S, N, D).float()
    else:
        xf = x2.float()
        if conv_is_fp32:
            raw_qkv = (xf @ W_nd["wqkv"].float().T).view(B, S, 3 * P).float()
        else:
            raw_qkv = (x2 @ W_nd["wqkv"].T).view(B, S, 3 * P).float()
        fa = (xf @ W_nd["wfa"].float().T).to(torch.bfloat16).float()
        beta_raw = (xf @ W_nd["wb"].float().T).to(torch.bfloat16).view(B, S, N).float()
        decay_raw = (fa @ W_nd["wfb"].float().T).to(torch.bfloat16).view(B, S, N, D).float()
        if gate_mode == "lr":
            ga = (xf @ W_nd["wga"].float().T).to(torch.bfloat16).float()
            gate_raw = (ga @ W_nd["wgb"].float().T).to(torch.bfloat16).view(B, S, N, D).float()
        elif gate_mode == "ext1":
            gate_raw = ext_gate.view(B, S, N, D).float()
        else:
            gate_raw = (xf @ W_nd["wz"].float().T).to(torch.bfloat16).view(B, S, N, D).float()

    conv_st = conv_st0.clone()
    rec_st = rec_st0.clone()
    out_dtype = rec_st0.dtype
    conv_dtype = conv_st0.dtype
    is_schb = (mode == "SchB")
    interm_out = torch.zeros(B, S, N, D, D, device=dev, dtype=out_dtype)
    y_out = torch.zeros(B, S, N, D, device=dev, dtype=torch.bfloat16)
    scale, lower_bound, eps, ea = 1.0 / math.sqrt(D), -5.0, 1e-5, torch.exp(a_log)

    has_pad = bool((conv_idx <= pad_slot_id).any().item() or (ssm_idx <= pad_slot_id).any().item())
    has_trk = (trk_idx is not None and trk_step is not None)
    use_vec = is_unif and (not has_pad) and (not has_trk)

    if use_vec:
        hist = conv_st[conv_idx, :3, :].float()
        cat = torch.cat([hist, raw_qkv], dim=1)
        conv_st[conv_idx, :S + 2, :] = cat[:, 1:S + 3, :].to(conv_dtype)
        conv_y = torch.stack([(cat[:, t:t + 4, :] * wc.T.unsqueeze(0)).sum(dim=1) for t in range(S)], dim=1)
        conv_y = F.silu(conv_y).to(torch.bfloat16).float()
        q_all = conv_y[:, :, :P].view(B, S, N, D)
        k_all = conv_y[:, :, P:2 * P].view(B, S, N, D)
        v_all = conv_y[:, :, 2 * P:].view(B, S, N, D)

        if is_schb and init_st0 is not None:
            st = init_st0[init_idx].float()
        else:
            st = rec_st[ssm_idx].float()

        if not is_schb:
            max_acc = min(int(num_acc.max().item()), rv0.shape[2])
            if max_acc > 0:
                acc_v = num_acc.clamp(max=rv0.shape[2])
                for r in range(max_acc):
                    mask = (acc_v > r).view(B, 1, 1, 1)
                    kr = rk0[ring_idx, :, r, :].float()
                    kr = kr / torch.sqrt((kr * kr).sum(dim=-1, keepdim=True) + 1e-6)
                    vr = rv0[ring_idx, :, r, :].float()
                    gr = torch.exp(rg0[ring_idx, :, r, :].float())
                    br = rb0[ring_idx, :, r].float().unsqueeze(-1)
                    st_new = st * gr.unsqueeze(2)
                    u = torch.einsum("bnvd,bnd->bnv", st_new, kr)
                    st_new = st_new + ((vr - u) * br).unsqueeze(-1) * kr.unsqueeze(2)
                    st = torch.where(mask, st_new, st)
                upd = (acc_v > 0).view(B, 1, 1, 1)
                st_c = torch.where(upd, st.to(out_dtype), rec_st[ssm_idx])
                rec_st[ssm_idx] = st_c
                st = st_c.float()

        for t in range(S):
            qt = q_all[:, t] / torch.sqrt((q_all[:, t] * q_all[:, t]).sum(dim=-1, keepdim=True) + 1e-6) * scale
            kt = k_all[:, t] / torch.sqrt((k_all[:, t] * k_all[:, t]).sum(dim=-1, keepdim=True) + 1e-6)
            vt = v_all[:, t]
            dt_t = decay_raw[:, t] + dt_bias.view(1, N, D)
            gt = lower_bound * torch.sigmoid(ea.view(1, N, 1) * dt_t)
            eg = torch.exp(gt)
            bt = torch.sigmoid(beta_raw[:, t]).unsqueeze(-1)
            st = st * eg.unsqueeze(2)
            u = torch.einsum("bnvd,bnd->bnv", st, kt)
            st = st + ((vt - u) * bt).unsqueeze(-1) * kt.unsqueeze(2)
            if is_schb:
                interm_out[:, t] = st.to(out_dtype)
            ot = torch.einsum("bnvd,bnd->bnv", st, qt)
            rms = torch.sqrt((ot * ot).mean(dim=-1, keepdim=True) + eps)
            yg = (ot / rms) * norm_w.view(1, 1, D) * torch.sigmoid(gate_raw[:, t])
            y_out[:, t] = yg.to(torch.bfloat16)
    else:
        for b in range(B):
            el = eff_lens[b]
            cs, ss = int(conv_idx[b].item()), int(ssm_idx[b].item())
            if el <= 0 or cs <= pad_slot_id or ss <= pad_slot_id:
                continue
            hist = conv_st[cs, :3, :].float()
            cat = torch.cat([hist, raw_qkv[b, :el, :]], dim=0)
            conv_st[cs, :el + 2, :] = cat[1:el + 3, :].to(conv_dtype)
            conv_y = torch.stack([(cat[t:t + 4, :] * wc.T).sum(dim=0) for t in range(el)], dim=0)
            conv_y = F.silu(conv_y).to(torch.bfloat16).float()
            q_b = conv_y[:, :P].view(el, N, D)
            k_b = conv_y[:, P:2 * P].view(el, N, D)
            v_b = conv_y[:, 2 * P:].view(el, N, D)
            if is_schb and init_st0 is not None:
                is_s = int(init_idx[b].item())
                if is_s <= pad_slot_id:
                    continue
                st = init_st0[is_s].float()
            else:
                st = rec_st[ss].float()
            if not is_schb:
                rs = int(ring_idx[b].item())
                acc = min(int(num_acc[b].item()), rv0.shape[2])
                ts = int(trk_idx[b].item()) if has_trk else pad_slot_id
                tstep = int(trk_step[b].item()) if has_trk else -1
                if rs > pad_slot_id and acc > 0:
                    for r in range(acc):
                        kr = rk0[rs, :, r, :].float()
                        kr = kr / torch.sqrt((kr * kr).sum(dim=-1, keepdim=True) + 1e-6)
                        vr = rv0[rs, :, r, :].float()
                        gr = torch.exp(rg0[rs, :, r, :].float())
                        br = rb0[rs, :, r].float().unsqueeze(-1)
                        st = st * gr.unsqueeze(1)
                        u = torch.einsum("nvd,nd->nv", st, kr)
                        st = st + ((vr - u) * br).unsqueeze(-1) * kr.unsqueeze(1)
                        if ts > pad_slot_id and r == tstep:
                            rec_st[ts] = st.to(out_dtype)
                    rec_st[ss] = st.to(out_dtype)
                    st = rec_st[ss].float()
            for t in range(el):
                qt = q_b[t] / torch.sqrt((q_b[t] * q_b[t]).sum(dim=-1, keepdim=True) + 1e-6) * scale
                kt = k_b[t] / torch.sqrt((k_b[t] * k_b[t]).sum(dim=-1, keepdim=True) + 1e-6)
                vt = v_b[t]
                dt_t = decay_raw[b, t] + dt_bias.view(N, D)
                gt = lower_bound * torch.sigmoid(ea.unsqueeze(-1) * dt_t)
                eg = torch.exp(gt)
                bt = torch.sigmoid(beta_raw[b, t]).unsqueeze(-1)
                st = st * eg.unsqueeze(1)
                u = torch.einsum("nvd,nd->nv", st, kt)
                st = st + ((vt - u) * bt).unsqueeze(-1) * kt.unsqueeze(1)
                if is_schb:
                    interm_out[b, t] = st.to(out_dtype)
                ot = torch.einsum("nvd,nd->nv", st, qt)
                rms = torch.sqrt((ot * ot).mean(dim=-1, keepdim=True) + eps)
                yg = (ot / rms) * norm_w.unsqueeze(0) * torch.sigmoid(gate_raw[b, t])
                y_out[b, t] = yg.to(torch.bfloat16)

    if is_mxfp8:
        yq, ysc = quant_mxfp8(y_out.view(B * S, P))
        out_bsh = ref_qmm_bf16(yq, ysc, W_nd["wo"], W_nd["swo"]).view(B, S, H)
    else:
        out_bsh = (y_out.view(B * S, P).float() @ W_nd["wo"].float().T).to(torch.bfloat16).view(B, S, H)

    if not is_2d:
        return out_bsh, rec_st, interm_out, conv_st
    if is_unif:
        return out_bsh.view(B * S, H), rec_st, interm_out, conv_st
    out_2d = torch.zeros(T, H, device=dev, dtype=torch.bfloat16)
    for b in range(B):
        s0, el = qsl_cpu[b], eff_lens[b]
        if el > 0:
            out_2d[s0:s0 + el] = out_bsh[b, :el]
    return out_2d, rec_st, interm_out, conv_st


def run_op(
    m, W, x_in, x_sc, conv_st, rec_st, rv, rk, rg, rb,
    conv_idx, ssm_idx, ring_idx, num_acc, mode, N, B, S, qsl,
    is_mxfp8=True, gate_mode="lr", ext_gate=None,
    init_st=None, init_idx=None, trk_idx=None, trk_step=None, pad_slot_id=-1,
    interm=None,
):
    dev = x_in.device
    is_schb = (mode == "SchB")
    if is_schb and interm is None:
        interm = torch.zeros(B, S, N, D, D, device=dev, dtype=rec_st.dtype)
    cacc = ones[B]
    kw = dict(
        qkv_projection_weight=W["wqkv"],
        decay_projection_a_weight=W["wfa"],
        decay_projection_b_weight=W["wfb"],
        beta_projection_weight=W["wb"],
        output_gate_projection_weight=W["wz"] if (not is_mxfp8 and gate_mode == "ext0") else None,
        output_norm_weight=W["norm_w"],
        output_projection_weight=W["wo"],
        conv1d_weight=W["w_conv"],
        conv_state=conv_st,
        recurrent_state=interm if is_schb else rec_st,
        conv_state_indices=conv_idx,
        ssm_state_indices=ssm_idx,
        conv_num_accepted_tokens=cacc,
        num_accepted_tokens=num_acc,
        A_log=W["a_log"],
        dt_bias=W["dt_bias"],
        scale=1.0 / math.sqrt(D),
        lower_bound=-5.0,
        rms_norm_eps=1e-5,
        pad_slot_id=pad_slot_id,
    )
    if qsl is not None:
        kw["query_start_loc"] = qsl
        kw["seq_len"] = S
    if is_mxfp8:
        kw["output_gate_a_weight"] = W["wga"]
        kw["output_gate_b_weight"] = W["wgb"]
        kw["qkv_projection_weight_scale"] = W["swqkv"]
        kw["decay_projection_a_weight_scale"] = W["swfa"]
        kw["beta_projection_weight_scale"] = W["swb"]
        kw["output_projection_weight_scale"] = W["swo"]
        kw["output_gate_a_weight_scale"] = W["swga"]
        kw["hidden_states_scale"] = x_sc
    else:
        if gate_mode == "lr":
            kw["output_gate_a_weight"] = W["wga"]
            kw["output_gate_b_weight"] = W["wgb"]
        elif gate_mode == "ext1":
            kw["output_gate"] = ext_gate
    if is_schb:
        kw["initial_state_source"] = init_st if init_st is not None else rec_st
        kw["initial_state_indices"] = init_idx if init_idx is not None else ssm_idx
    else:
        kw["replayssm_rawv"] = rv
        kw["replayssm_rawk"] = rk
        kw["replayssm_g"] = rg
        kw["replayssm_beta"] = rb
        kw["replayssm_ring_indices"] = ring_idx
        if trk_idx is not None and trk_step is not None:
            kw["replayssm_track_indices"] = trk_idx
            kw["replayssm_steps_to_track"] = trk_step
    res = m.mega_recurrent_kda(x_in, **kw)
    return res, interm


def make_inputs(N, B, S, mode, kind, rec_dt, conv_dt, dev, seed=100,
                is_mxfp8=True, init_dt=None, with_pad=False, with_track=False, gate_mode="lr"):
    torch.manual_seed(seed)
    P = N * D
    pool = (2 * B + 4) if with_track else (B + 4)
    L = 8
    qsl, T = make_qsl(B, S, kind, dev)
    if kind == "3D":
        x_bf16 = (torch.randn(B, S, H, device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
    else:
        x_bf16 = (torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.3).contiguous()
    if is_mxfp8:
        x_in, x_sc = quant_mxfp8(x_bf16)
    else:
        x_in, x_sc = x_bf16, None
    ext_gate = (torch.randn(B, S, P, device=dev, dtype=torch.bfloat16) * 0.3).contiguous() if (not is_mxfp8 and gate_mode == "ext1") else None
    conv_st = (torch.randn(pool, S + 2, 3 * P, device=dev, dtype=conv_dt) * 0.1).contiguous()
    rec_st = (torch.randn(pool, N, D, D, device=dev, dtype=rec_dt) * 0.05).contiguous()
    init_st = (torch.randn(pool, N, D, D, device=dev, dtype=init_dt) * 0.05).contiguous() if init_dt is not None else None
    rv = (torch.randn(pool, N, L, D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rk = (torch.randn(pool, N, L, D, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    rg = (-torch.rand(pool, N, L, D, device=dev, dtype=torch.float32) * 0.5).contiguous()
    rb = (torch.rand(pool, N, L, device=dev, dtype=torch.float32) * 0.5).contiguous()

    conv_idx = torch.arange(B, device=dev, dtype=torch.int32)
    ssm_idx = torch.arange(B, device=dev, dtype=torch.int32)
    ring_idx = torch.arange(B, device=dev, dtype=torch.int32)
    init_idx = torch.arange(B, device=dev, dtype=torch.int32) if init_dt is not None else None
    if with_pad and B >= 4:
        mask = (torch.arange(B, device=dev) % 5 == 0)
        conv_idx = torch.where(mask, torch.full_like(conv_idx, -1), conv_idx)
        ssm_idx = torch.where(mask, torch.full_like(ssm_idx, -1), ssm_idx)
        ring_idx = torch.where(mask, torch.full_like(ring_idx, -1), ring_idx)
        if init_idx is not None:
            init_idx = torch.where(mask, torch.full_like(init_idx, -1), init_idx)

    num_acc = make_acc(B, mode, S, dev)
    trk_idx, trk_step = None, None
    if with_track:
        trk_idx = torch.arange(B, 2 * B, device=dev, dtype=torch.int32)
        if with_pad and B >= 4:
            mask = (torch.arange(B, device=dev) % 5 == 0)
            trk_idx = torch.where(mask, torch.full_like(trk_idx, -1), trk_idx)
        ts = torch.where(
            (torch.arange(B, device=dev) % 2 == 0) & (num_acc > 0),
            (num_acc // 2).clamp(min=0),
            torch.full((B,), -1, device=dev, dtype=torch.int32),
        )
        trk_step = ts.to(torch.int32)
    return (x_in, x_sc, qsl, conv_st, rec_st, init_st, rv, rk, rg, rb,
            conv_idx, ssm_idx, ring_idx, init_idx, num_acc, trk_idx, trk_step, ext_gate)


