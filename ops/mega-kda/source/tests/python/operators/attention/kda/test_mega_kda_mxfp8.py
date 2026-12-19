#!/usr/bin/env python3
"""Comprehensive independent-golden accuracy & contract test suite for MegaKDA v6.0 MXFP8 (W8A8).

ACCURACY BASELINE POLICY:
  All tests validate DIRECTLY against an independent cannbot-dsl FP32 golden KDA reference
  combined with official CANN `torch_npu.npu_dynamic_mx_quant` & exact OCP MXFP8 E8M0
  dequantization (plus direct cross-check against `torch_npu.npu_quant_matmul`).
  We NEVER chain previous MegaKDA versions as ground truth.

Coverage:
  M1. Exact Production Layer-0 Spec (N=96, H=7168, P=12288, r=128):
      - QKV/O/f_a/g_a/b MXFP8 (F8_E4M3 + U8/E8M0) + f_b/g_b BF16 + conv1d_weight FP32/BF16
      - ND vs FRACTAL_NZ (0.00e+00 identical) + Mixed (NZ MXFP8 + ND BF16 f_b/g_b)
      - Both Dual-Pool 5D (SchB) and ReplaySSM (acc=0, 3, 6) + Legacy 4D
      - Both uint8 & float8_e8m0fnu scales, 2D [Rows, K/32] & 3D [Rows, K/64, 2]
  M2. External Gate (mxfp8_ext1_{nd,nz}) & Fused Low-Rank Gate (mxfp8_lr_{nd,nz}, r=64/128/192)
  M3. On-Chip AIV Dynamic MXFP8 Quant vs Pre-Quantized FP8 Input (0.00e+00 bit-exact vs
      torch_npu.npu_dynamic_mx_quant) + mx_quant_scale_alg=0 & 1
  M4. All Topologies & Dispatch Paths (TP16 N=6 Coop & G=2 Ping-Pong, TP8 N=12, TP4 N=24,
      TP2 N=48, DP96 N=96, S=1/6/8/16, H=384/4224/7168)
  M5. Zero-Copy Multi-Head-Group (head_start/head_end on ND & NZ) + Stage 2 Fusion
      (2D ragged BF16 & Pre-Quant FP8, int64 indices, query_start_loc, OOB garbage slots)
  M6. NPUGraph Dynamic Mutate-Replay, 28-AIC Stream Quota, Empty B=0/T=0, Meta Device,
      Workspace Bytes, and Negative Contract Guardrails.

Usage:
  python3 tests/test_mega_kda_mxfp8.py --so-dir /path/to/build
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

HEAD_DIM = 128
QK_EPS = 1e-6


def _load_ops(so_dir: str):
    so_path = Path(so_dir) / "libmega_kda_cce.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"libmega_kda_cce.so not found in {so_dir}")
    sys.path.insert(0, str(Path(so_dir)))
    import mega_kda_cce as mk

    mk.load_library(str(so_path))
    return mk


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.clone().contiguous(), 29)


def _mx_quant_cann(x_bf16: torch.Tensor, scale_alg: int = 0):
    """Official CANN dynamic MXFP8 quantizer (alg=0) or exact OCP ceil-mantissa ref (alg=1)."""
    if scale_alg == 0:
        x_fp8, x_sc = torch_npu.npu_dynamic_mx_quant(
            x_bf16.contiguous(), axis=-1, round_mode="rint", dst_type=24
        )
        # x_sc has shape [..., K//64, 2] uint8; return contiguous 2D-compatible [..., K//32] uint8
        sc_2d = x_sc.reshape(*x_bf16.shape[:-1], x_bf16.shape[-1] // 32).contiguous()
        return x_fp8.contiguous(), sc_2d
    # Independent CPU/FP32 exact reference for scale_alg == 1 (mantissa > 0x60 ceil exponent)
    x_cpu = x_bf16.cpu().contiguous()
    orig_shape = x_cpu.shape
    K = orig_shape[-1]
    u16 = x_cpu.view(torch.uint16).reshape(-1, K // 32, 32).to(torch.int32)
    abs_u16 = u16 & 0x7FFF
    blk_max = abs_u16.max(dim=-1).values
    e_raw = (blk_max >> 7) & 0xFF
    mant = blk_max & 0x7F
    do_inc = (mant > 0x60) & (e_raw < 254)
    exp = torch.where(do_inc, e_raw + 1, e_raw)
    is_inf = exp == 255
    exp_cl = torch.clamp(exp, min=8)
    sc = torch.where(is_inf, torch.full_like(exp_cl, 255), exp_cl - 8).to(torch.uint8)
    rec_exp = 262 - exp_cl
    rec_u16 = torch.where((exp_cl == 8) | is_inf, torch.zeros_like(rec_exp), rec_exp << 7).to(torch.uint16)
    rec_bf16 = rec_u16.view(torch.bfloat16).unsqueeze(-1)
    scaled = (x_cpu.reshape(-1, K // 32, 32) * rec_bf16).float()
    fp8 = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(orig_shape).to(x_bf16.device)
    sc_out = sc.reshape(*orig_shape[:-1], K // 32).to(x_bf16.device).contiguous()
    return fp8.contiguous(), sc_out


def _dequant_mxfp8_cpu(x_fp8: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
    """Independent exact OCP MXFP8 E8M0 dequantization to FP32 on CPU."""
    xf = x_fp8.cpu().to(torch.float32)
    sc_u8 = x_sc.cpu().view(torch.uint8).reshape(*xf.shape[:-1], xf.shape[-1] // 32).to(torch.int32)
    # E8M0: scale = 2^(u8 - 127)
    scale_f32 = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8 - 127)
    return xf * scale_f32.repeat_interleave(32, dim=-1)


def _mx_linear_golden(
    x_fp8: torch.Tensor, x_sc: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Independent FP32 dequantized MXFP8 GEMM golden (verified 1e-7 vs CANN npu_quant_matmul)."""
    x_f32 = _dequant_mxfp8_cpu(x_fp8, x_sc)
    w_f32 = _dequant_mxfp8_cpu(w_fp8, w_sc)
    return torch.matmul(x_f32, w_f32.transpose(-1, -2)).to(out_dtype)


def _bf16_linear_golden(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Exact cannbot-dsl _linear reference."""
    return torch.matmul(x.cpu().float(), w.cpu().float().transpose(-1, -2)).to(out_dtype)


def _conv1d_silu_cannbot_golden(
    raw_qkv: torch.Tensor,
    conv_w_4_3p: torch.Tensor,
    conv_state: torch.Tensor,
    conv_idx: torch.Tensor,
    conv_acc: Optional[torch.Tensor],
    pad_slot_id: int,
    eff_lens: Optional[list[int]] = None,
) -> torch.Tensor:
    """Independent cannbot-dsl K=4 causal Conv1D+SiLU reference (supports BF16/FP32 conv_state & weight)."""
    B, S, C = raw_qkv.shape
    is_f32_state = conv_state.dtype == torch.float32
    C_pool = int(conv_state.shape[0])
    out = torch.zeros((B, S, C), dtype=torch.bfloat16)
    orig = conv_state.clone()
    w_f32 = conv_w_4_3p.cpu().float()
    for b in range(B):
        eff_s = S if eff_lens is None else min(eff_lens[b], S)
        if eff_s <= 0:
            continue
        if b >= conv_idx.numel():
            continue
        idx = int(conv_idx[b])
        if idx == pad_slot_id or idx < 0 or idx >= C_pool:
            continue
        acc = int(conv_acc[b]) if (conv_acc is not None and b < conv_acc.numel()) else 1
        off = max(acc - 1, 0)
        hist = orig[idx, off : off + 3].float().clone()
        for t in range(eff_s):
            cur = raw_qkv[b, t].float()
            win = torch.cat((hist, cur.unsqueeze(0)), dim=0)
            prod = win * w_f32
            conv = (prod[0] + prod[1]) + (prod[2] + prod[3])
            out[b, t] = F.silu(conv).to(torch.bfloat16)
            next_h = cur if is_f32_state else cur.to(torch.bfloat16).float()
            hist = torch.cat((hist[1:], next_h.unsqueeze(0)), dim=0)
        conv_state[idx, :2].copy_(orig[idx, off + 1 : off + 3])
        conv_state[idx, 2 : 2 + eff_s].copy_(
            raw_qkv[b, :eff_s].float() if is_f32_state else raw_qkv[b, :eff_s].to(torch.bfloat16)
        )
    return out


def _kda_golden_mxfp8_cannbot(
    hidden_bf16: Optional[torch.Tensor],
    hidden_fp8_in: Optional[torch.Tensor],
    hidden_sc_in: Optional[torch.Tensor],
    w_qkv_fp8: torch.Tensor, w_qkv_sc: torch.Tensor,
    w_fa_fp8: torch.Tensor, w_fa_sc: torch.Tensor,
    w_fb_bf16: torch.Tensor,
    w_beta_fp8: torch.Tensor, w_beta_sc: torch.Tensor,
    w_norm: torch.Tensor,
    w_o_fp8: torch.Tensor, w_o_sc: torch.Tensor,
    conv_w_4_3p: torch.Tensor,
    conv_state_cpu: torch.Tensor,
    rec_state_cpu: torch.Tensor,
    conv_idx_cpu: torch.Tensor,
    ssm_idx_cpu: torch.Tensor,
    conv_acc_cpu: Optional[torch.Tensor],
    num_acc_cpu: Optional[torch.Tensor],
    a_log_cpu: torch.Tensor,
    dt_bias_cpu: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float,
    *,
    ext_gate_cpu: Optional[torch.Tensor] = None,
    w_ga_fp8: Optional[torch.Tensor] = None,
    w_ga_sc: Optional[torch.Tensor] = None,
    w_gb_bf16: Optional[torch.Tensor] = None,
    init_src_cpu: Optional[torch.Tensor] = None,
    init_idx_cpu: Optional[torch.Tensor] = None,
    replay_rv_cpu: Optional[torch.Tensor] = None,
    replay_rk_cpu: Optional[torch.Tensor] = None,
    replay_rg_cpu: Optional[torch.Tensor] = None,
    replay_rb_cpu: Optional[torch.Tensor] = None,
    ring_idx_cpu: Optional[torch.Tensor] = None,
    track_idx_cpu: Optional[torch.Tensor] = None,
    track_step_cpu: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    eff_lens: Optional[list[int]] = None,
    scale_alg: int = 0,
):
    """Independent cannbot-dsl + CANN MXFP8 golden reference."""
    if hidden_fp8_in is not None:
        x_fp8, x_sc = hidden_fp8_in, hidden_sc_in
        B, S, H = x_fp8.shape
    else:
        assert hidden_bf16 is not None
        B, S, H = hidden_bf16.shape
        x_fp8, x_sc = _mx_quant_cann(hidden_bf16, scale_alg=scale_alg)

    N = int(a_log_cpu.numel())
    P = N * HEAD_DIM

    # 1. MXFP8 QKV, Fa, Beta, Gate_A (+ BF16 Fb, Gate_B)
    raw_qkv = _mx_linear_golden(x_fp8, x_sc, w_qkv_fp8, w_qkv_sc, torch.float32)
    conv_flat = _conv1d_silu_cannbot_golden(
        raw_qkv, conv_w_4_3p, conv_state_cpu, conv_idx_cpu, conv_acc_cpu, pad_slot_id, eff_lens
    )
    conv_qkv = conv_flat.view(B, S, 3, N, HEAD_DIM)

    fa = _mx_linear_golden(x_fp8, x_sc, w_fa_fp8, w_fa_sc, torch.bfloat16)
    raw_decay = _bf16_linear_golden(fa, w_fb_bf16, torch.bfloat16).view(B, S, N, HEAD_DIM)
    raw_beta = _mx_linear_golden(x_fp8, x_sc, w_beta_fp8, w_beta_sc, torch.bfloat16).view(B, S, N)
    if ext_gate_cpu is not None:
        raw_gate = ext_gate_cpu.view(B, S, N, HEAD_DIM)
    else:
        assert w_ga_fp8 is not None and w_ga_sc is not None and w_gb_bf16 is not None
        ga = _mx_linear_golden(x_fp8, x_sc, w_ga_fp8, w_ga_sc, torch.bfloat16)
        raw_gate = _bf16_linear_golden(ga, w_gb_bf16, torch.bfloat16).view(B, S, N, HEAD_DIM)

    # 2. Exact cannbot-dsl KDA Recurrence
    q = conv_qkv[:, :, 0].float()
    k = conv_qkv[:, :, 1].float()
    v = conv_qkv[:, :, 2].float()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + QK_EPS)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + QK_EPS)
    a_log_f = a_log_cpu.float().view(1, 1, N, 1)
    dt_f = dt_bias_cpu.float().view(1, 1, N, HEAD_DIM)
    gk = float(lower_bound) * torch.sigmoid(torch.exp(a_log_f) * (raw_decay.float() + dt_f))
    beta = torch.sigmoid(raw_beta.float())

    y_gated_bf16 = torch.zeros((B, S, N, HEAD_DIM), dtype=torch.bfloat16)
    has_replay = replay_rv_cpu is not None
    rec_is_5d = rec_state_cpu.ndim == 5
    rec_is_bf16 = rec_state_cpu.dtype == torch.bfloat16
    R_rec = int(rec_state_cpu.shape[0])

    for b in range(B):
        eff_s = S if eff_lens is None else min(eff_lens[b], S)
        if eff_s <= 0:
            continue
        if has_replay:
            if b >= ssm_idx_cpu.numel():
                continue
            s_slot = int(ssm_idx_cpu[b])
            if s_slot == pad_slot_id or s_slot < 0 or s_slot >= R_rec:
                continue
            r_slot = s_slot if ring_idx_cpu is None else (int(ring_idx_cpu[b]) if b < ring_idx_cpu.numel() else pad_slot_id)
            valid_ring = (r_slot != pad_slot_id) and (0 <= r_slot < int(replay_rv_cpu.shape[0]))
            st = rec_state_cpu[s_slot].float().clone()
            prev_acc = int(num_acc_cpu[b]) if (num_acc_cpu is not None and b < num_acc_cpu.numel()) else 0
            L = int(replay_rv_cpu.shape[2])
            if valid_ring and prev_acc > 0:
                prev_acc = min(prev_acc, L)
                trk_slot = int(track_idx_cpu[b]) if (track_idx_cpu is not None and b < track_idx_cpu.numel()) else pad_slot_id
                trk_step = int(track_step_cpu[b]) if (track_step_cpu is not None and b < track_step_cpu.numel()) else -1
                do_trk = (track_idx_cpu is not None) and (trk_slot != pad_slot_id) and (0 <= trk_slot < R_rec) and (trk_step >= 0)
                for r in range(prev_acc):
                    rk_r = replay_rk_cpu[r_slot, :, r].float()
                    rk_r = rk_r * torch.rsqrt(rk_r.square().sum(dim=-1, keepdim=True) + QK_EPS)
                    rv_r = replay_rv_cpu[r_slot, :, r].float()
                    rg_r = torch.exp(replay_rg_cpu[r_slot, :, r].float())
                    rb_r = replay_rb_cpu[r_slot, :, r].float()
                    st = st * rg_r.unsqueeze(-2)
                    kv = (st * rk_r.unsqueeze(-2)).sum(dim=-1)
                    delta = (rv_r - kv) * rb_r.unsqueeze(-1)
                    st = st + delta.unsqueeze(-1) * rk_r.unsqueeze(-2)
                    if do_trk and r == trk_step:
                        rec_state_cpu[trk_slot].copy_(st.to(rec_state_cpu.dtype))
                if rec_is_bf16:
                    st_bf = st.to(torch.bfloat16)
                    rec_state_cpu[s_slot].copy_(st_bf)
                    st = st_bf.float()
                else:
                    rec_state_cpu[s_slot].copy_(st)
            # Phase V
            rec_out_b = torch.zeros((eff_s, N, HEAD_DIM), dtype=torch.float32)
            for t in range(eff_s):
                st = st * torch.exp(gk[b, t]).unsqueeze(-2)
                kv = (st * k[b, t].unsqueeze(-2)).sum(dim=-1)
                delta = (v[b, t] - kv) * beta[b, t].unsqueeze(-1)
                st = st + delta.unsqueeze(-1) * k[b, t].unsqueeze(-2)
                rec_out_b[t] = (st * q[b, t].unsqueeze(-2)).sum(dim=-1) * float(scale)
            inv_rms = torch.rsqrt(rec_out_b.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
            normed = rec_out_b * inv_rms * w_norm.cpu().float()
            y_gated_bf16[b, :eff_s] = (normed * torch.sigmoid(raw_gate[b, :eff_s].float())).to(torch.bfloat16)
            if valid_ring:
                replay_rv_cpu[r_slot, :, :eff_s].copy_(conv_qkv[b, :eff_s, 2].permute(1, 0, 2))
                replay_rk_cpu[r_slot, :, :eff_s].copy_(conv_qkv[b, :eff_s, 1].permute(1, 0, 2))
                replay_rg_cpu[r_slot, :, :eff_s].copy_(gk[b, :eff_s].permute(1, 0, 2))
                replay_rb_cpu[r_slot, :, :eff_s].copy_(beta[b, :eff_s].permute(1, 0))
        else:
            # Legacy 4D / Dual-Pool 5D
            if init_src_cpu is not None:
                assert init_idx_cpu is not None
                if b >= init_idx_cpu.numel():
                    continue
                i_slot = int(init_idx_cpu[b])
                if i_slot == pad_slot_id or i_slot < 0 or i_slot >= int(init_src_cpu.shape[0]):
                    continue
                st = init_src_cpu[i_slot].float().clone()
            else:
                acc = int(num_acc_cpu[b]) if (num_acc_cpu is not None and b < num_acc_cpu.numel()) else 1
                init_t = min(max(acc - 1, 0), S - 1)
                if rec_is_5d:
                    if b >= ssm_idx_cpu.numel():
                        continue
                    s_slot = int(ssm_idx_cpu[b])
                    if s_slot == pad_slot_id or s_slot < 0 or s_slot >= R_rec:
                        continue
                    st = rec_state_cpu[s_slot, init_t].float().clone()
                else:
                    s_flat = ssm_idx_cpu.reshape(-1)
                    if b * S + init_t >= s_flat.numel():
                        continue
                    s_slot = int(s_flat[b * S + init_t])
                    if s_slot == pad_slot_id or s_slot < 0 or s_slot >= R_rec:
                        continue
                    st = rec_state_cpu[s_slot].float().clone()
            rec_out_b = torch.zeros((eff_s, N, HEAD_DIM), dtype=torch.float32)
            for t in range(eff_s):
                st = st * torch.exp(gk[b, t]).unsqueeze(-2)
                kv = (st * k[b, t].unsqueeze(-2)).sum(dim=-1)
                delta = (v[b, t] - kv) * beta[b, t].unsqueeze(-1)
                st = st + delta.unsqueeze(-1) * k[b, t].unsqueeze(-2)
                rec_out_b[t] = (st * q[b, t].unsqueeze(-2)).sum(dim=-1) * float(scale)
                if rec_is_5d:
                    if b < ssm_idx_cpu.numel():
                        oslot = int(ssm_idx_cpu[b])
                        if oslot != pad_slot_id and 0 <= oslot < R_rec:
                            rec_state_cpu[oslot, t].copy_(st.to(rec_state_cpu.dtype))
                else:
                    s_flat = ssm_idx_cpu.reshape(-1)
                    if b * S + t < s_flat.numel():
                        oslot = int(s_flat[b * S + t])
                        if oslot != pad_slot_id and 0 <= oslot < R_rec:
                            rec_state_cpu[oslot].copy_(st.to(rec_state_cpu.dtype))
            inv_rms = torch.rsqrt(rec_out_b.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
            normed = rec_out_b * inv_rms * w_norm.cpu().float()
            y_gated_bf16[b, :eff_s] = (normed * torch.sigmoid(raw_gate[b, :eff_s].float())).to(torch.bfloat16)

    # 3. MXFP8 O_proj: quantize y_gated BF16 -> (FP8, E8M0) via CANN quantizer, then MXFP8 GEMM
    yg_npu = y_gated_bf16.view(B, S, P).to("npu")
    yg_fp8, yg_sc = _mx_quant_cann(yg_npu, scale_alg=scale_alg)
    out = _mx_linear_golden(yg_fp8, yg_sc, w_o_fp8, w_o_sc, torch.bfloat16).view(B, S, H)
    return out, conv_state_cpu, rec_state_cpu


def _make_mxfp8_weights(
    N: int,
    H: int,
    r: int = 128,
    *,
    main_nz: bool = False,
    fb_nz: bool = False,
    ga_nz: bool = False,
    gb_nz: bool = False,
    conv_fp32: bool = False,
    bf16_params: bool = False,
    scale_e8m0: bool = False,
    scale_3d: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    P = N * HEAD_DIM

    def mk_mx(out_c: int, in_c: int, use_nz: bool):
        w_bf = (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()
        w_fp8, w_sc = _mx_quant_cann(w_bf, scale_alg=0)
        w_nd = w_fp8.clone()
        w_used = _to_nz(w_fp8) if use_nz else w_fp8
        sc_used = w_sc
        if scale_3d:
            sc_used = sc_used.reshape(out_c, in_c // 64, 2).contiguous()
        if scale_e8m0:
            sc_used = sc_used.view(torch.float8_e8m0fnu)
        return w_used, sc_used, w_nd, w_sc

    def mk_bf(out_c: int, in_c: int, use_nz: bool):
        w = (torch.randn(out_c, in_c, dtype=torch.bfloat16, device="npu") * (1.0 / (in_c ** 0.5))).contiguous()
        return (_to_nz(w) if use_nz else w), w

    w_qkv, s_qkv, w_qkv_nd, s_qkv_nd = mk_mx(3 * P, H, main_nz)
    w_fa, s_fa, w_fa_nd, s_fa_nd = mk_mx(HEAD_DIM, H, main_nz)
    w_fb, w_fb_nd = mk_bf(P, HEAD_DIM, fb_nz)
    w_beta, s_beta, w_beta_nd, s_beta_nd = mk_mx(N, H, main_nz)
    w_o, s_o, w_o_nd, s_o_nd = mk_mx(H, P, main_nz)
    w_ga, s_ga, w_ga_nd, s_ga_nd = mk_mx(r, H, ga_nz)
    w_gb, w_gb_nd = mk_bf(P, r, gb_nz)

    conv_dt = torch.float32 if conv_fp32 else torch.bfloat16
    conv_raw = (torch.randn(3 * P, 1, 4, dtype=conv_dt, device="npu") * 0.25).contiguous()
    conv_strided = conv_raw.view(3, N, HEAD_DIM, 4).transpose(2, 3)
    conv_4_3p = conv_raw.squeeze(1).transpose(0, 1).contiguous()

    pdt = torch.bfloat16 if bf16_params else torch.float32
    norm_w = (torch.ones(HEAD_DIM, dtype=pdt, device="npu") + 0.1 * torch.randn(HEAD_DIM, dtype=pdt, device="npu")).contiguous()
    a_log = (torch.randn(N, dtype=pdt, device="npu") * 0.2).contiguous()
    dt_bias = (torch.randn(N, HEAD_DIM, dtype=pdt, device="npu") * 0.1).contiguous()
    return {
        "w_qkv": w_qkv, "s_qkv": s_qkv, "w_qkv_nd": w_qkv_nd, "s_qkv_nd": s_qkv_nd,
        "w_fa": w_fa, "s_fa": s_fa, "w_fa_nd": w_fa_nd, "s_fa_nd": s_fa_nd,
        "w_fb": w_fb, "w_fb_nd": w_fb_nd,
        "w_beta": w_beta, "s_beta": s_beta, "w_beta_nd": w_beta_nd, "s_beta_nd": s_beta_nd,
        "w_o": w_o, "s_o": s_o, "w_o_nd": w_o_nd, "s_o_nd": s_o_nd,
        "w_ga": w_ga, "s_ga": s_ga, "w_ga_nd": w_ga_nd, "s_ga_nd": s_ga_nd,
        "w_gb": w_gb, "w_gb_nd": w_gb_nd,
        "conv_raw": conv_raw, "conv_strided": conv_strided, "conv_4_3p": conv_4_3p,
        "norm_w": norm_w, "a_log": a_log, "dt_bias": dt_bias,
    }


def _check_close(name: str, got: torch.Tensor, ref: torch.Tensor, max_abs_tol: float, rel_tol: float):
    g = got.cpu().float()
    r = ref.cpu().float()
    assert torch.isfinite(g).all(), f"{name}: non-finite values in output!"
    diff = (g - r).abs()
    max_abs = diff.max().item() if g.numel() > 0 else 0.0
    rel = (diff.norm() / r.norm().clamp(min=1e-12)).item() if g.numel() > 0 else 0.0
    assert max_abs <= max_abs_tol and rel <= rel_tol, (
        f"{name} FAILED: max_abs={max_abs:.4e} (tol={max_abs_tol:.1e}), rel={rel:.4e} (tol={rel_tol:.1e})"
    )
    return max_abs, rel


def test_m1_layer0_production_spec(mk):
    print("\n=== M1: Production Layer-0 Spec (N=96, H=7168, P=12288, r=128) vs Independent Cannbot+MXFP8 Golden ===", flush=True)
    N, H, r = 96, 7168, 128
    P = N * HEAD_DIM

    # 1a. ND vs FRACTAL_NZ + Mixed (NZ MXFP8 + ND BF16 f_b/g_b) + float8_e8m0fnu + 3D scales + FP32 conv_w
    for label, B, S, mode, main_nz, fb_nz, ga_nz, gb_nz, conv_fp32, scale_e8m0, scale_3d, state_bf16 in [
        ("L0_B8S6_SchB_ND_u8",        8, 6, "dual5d", False, False, False, False, True,  False, False, True),
        ("L0_B8S6_SchB_NZ_u8",        8, 6, "dual5d", True,  True,  True,  True,  True,  False, False, True),
        ("L0_B8S6_SchB_MixNZ_NDfb",   8, 6, "dual5d", True,  False, True,  False, False, True,  True,  False),
        ("L0_B16S6_Rep_NZ_e8m0",     16, 6, "replay", True,  False, False, True,  True,  True,  False, True),
        ("L0_B4S6_Rep_ND_FP32st",     4, 6, "replay", False, True,  True,  False, False, False, True,  False),
        ("L0_B2S6_Leg4D_NZ",          2, 6, "leg4d",  True,  True,  True,  True,  False, False, False, False),
    ]:
        w = _make_mxfp8_weights(
            N, H, r, main_nz=main_nz, fb_nz=fb_nz, ga_nz=ga_nz, gb_nz=gb_nz,
            conv_fp32=conv_fp32, bf16_params=True, scale_e8m0=scale_e8m0, scale_3d=scale_3d,
            seed=100 + B + (1 if main_nz else 0),
        )
        torch.manual_seed(200 + B)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        st_dt = torch.bfloat16 if state_bf16 else torch.float32
        conv0 = (torch.randn(B + 3, S + 3, 3 * P, dtype=st_dt, device="npu") * 0.1).contiguous()
        c_idx = torch.arange(B, dtype=torch.int32, device="npu")
        if B >= 4:
            c_idx[2] = -1
        c_acc = torch.tensor([(i % 4) + 1 for i in range(B)], dtype=torch.int32, device="npu")

        if mode == "dual5d":
            src0 = (torch.randn(B + 3, N, HEAD_DIM, HEAD_DIM, dtype=st_dt, device="npu") * 0.05).contiguous()
            rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=st_dt, device="npu")
            s_idx = torch.arange(B, dtype=torch.int32, device="npu")
            if B >= 4:
                s_idx[2] = -1
            i_idx = c_idx.clone()
            n_acc = torch.ones(B, dtype=torch.int32, device="npu")
            conv_npu, rec_npu = conv0.clone(), rec0.clone()
            out_npu = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], conv_npu, rec_npu,
                c_idx, s_idx, c_acc, n_acc, w["a_log"], w["dt_bias"],
                128.0 ** -0.5, -5.0, 1e-5,
                pad_slot_id=-1, initial_state_source=src0, initial_state_indices=i_idx,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"],
                decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"],
                output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            torch.npu.synchronize()
            exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
                x, None, None,
                w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
                w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
                w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
                c_idx.cpu(), s_idx.cpu(), c_acc.cpu(), n_acc.cpu(),
                w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
                w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
                init_src_cpu=src0.cpu(), init_idx_cpu=i_idx.cpu(), pad_slot_id=-1,
            )
        elif mode == "replay":
            L = 8
            rec0 = (torch.randn(B + 4, N, HEAD_DIM, HEAD_DIM, dtype=st_dt, device="npu") * 0.05).contiguous()
            rv0 = (torch.randn(B + 4, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rk0 = (torch.randn(B + 4, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rg0 = (-torch.rand(B + 4, N, L, HEAD_DIM, dtype=torch.float32, device="npu")).contiguous()
            rb0 = (torch.rand(B + 4, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous()
            s_idx = torch.arange(B, dtype=torch.int32, device="npu")
            r_idx = torch.arange(B, dtype=torch.int32, device="npu")
            if B >= 4:
                s_idx[2] = -1
                r_idx[2] = -1
            n_acc = torch.tensor([(i * 3) % (S + 1) for i in range(B)], dtype=torch.int32, device="npu")
            conv_npu, rec_npu = conv0.clone(), rec0.clone()
            rv_n, rk_n, rg_n, rb_n = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
            out_npu = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], conv_npu, rec_npu,
                c_idx, s_idx, c_acc, n_acc, w["a_log"], w["dt_bias"],
                128.0 ** -0.5, -5.0, 1e-5,
                replayssm_rawv=rv_n, replayssm_rawk=rk_n, replayssm_g=rg_n, replayssm_beta=rb_n,
                replayssm_ring_indices=r_idx, pad_slot_id=-1,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"],
                decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"],
                output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            torch.npu.synchronize()
            rv_c, rk_c, rg_c, rb_c = rv0.cpu().clone(), rk0.cpu().clone(), rg0.cpu().clone(), rb0.cpu().clone()
            exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
                x, None, None,
                w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
                w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
                w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
                c_idx.cpu(), s_idx.cpu(), c_acc.cpu(), n_acc.cpu(),
                w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
                w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
                replay_rv_cpu=rv_c, replay_rk_cpu=rk_c, replay_rg_cpu=rg_c, replay_rb_cpu=rb_c,
                ring_idx_cpu=r_idx.cpu(), pad_slot_id=-1,
            )
            _check_close(f"{label} rawv", rv_n, rv_c, 3e-2, 2e-2)
            _check_close(f"{label} rawk", rk_n, rk_c, 3e-2, 2e-2)
        else:
            rec0 = (torch.randn(B * S + 2, N, HEAD_DIM, HEAD_DIM, dtype=st_dt, device="npu") * 0.05).contiguous()
            c_idx = torch.arange(1, B + 1, dtype=torch.int32, device="npu")
            s_idx = torch.arange(1, B * S + 1, dtype=torch.int32, device="npu").view(B, S)
            n_acc = torch.ones(B, dtype=torch.int32, device="npu")
            conv_npu, rec_npu = conv0.clone(), rec0.clone()
            out_npu = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], conv_npu, rec_npu,
                c_idx, s_idx, c_acc, n_acc, w["a_log"], w["dt_bias"],
                128.0 ** -0.5, -5.0, 1e-5,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"],
                decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"],
                output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            torch.npu.synchronize()
            exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
                x, None, None,
                w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
                w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
                w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
                c_idx.cpu(), s_idx.cpu(), c_acc.cpu(), n_acc.cpu(),
                w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
                w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
                pad_slot_id=0,
            )

        ma_o, rl_o = _check_close(f"{label} out", out_npu, exp_out, 4e-2, 1.5e-2)
        ma_c, rl_c = _check_close(f"{label} conv", conv_npu, exp_conv, 2e-2, 1e-2)
        ma_r, rl_r = _check_close(f"{label} rec", rec_npu, exp_rec, 2e-2, 1e-2)
        print(f"  [PASS] {label:26s}: out(max={ma_o:.3e}, rel={rl_o:.3e}) conv(rel={rl_c:.3e}) rec(rel={rl_r:.3e})", flush=True)

    # 1b. Exact ND vs FRACTAL_NZ bit-equality check on Layer-0 (B=8, S=6, N=96)
    w_nd = _make_mxfp8_weights(N, H, r, main_nz=False, fb_nz=False, ga_nz=False, gb_nz=False, seed=777)
    x = (torch.randn(8, 6, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv0 = (torch.randn(10, 9, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src0 = (torch.randn(10, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rec0 = torch.zeros(10, 6, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    idx = torch.arange(8, dtype=torch.int32, device="npu")
    acc = torch.ones(8, dtype=torch.int32, device="npu")
    c_nd, r_nd = conv0.clone(), rec0.clone()
    out_nd = mk.mega_recurrent_kda(
        x, w_nd["w_qkv"], w_nd["w_fa"], w_nd["w_fb"], w_nd["w_beta"], None,
        w_nd["norm_w"], w_nd["w_o"], w_nd["conv_strided"], c_nd, r_nd,
        idx, idx, acc, acc, w_nd["a_log"], w_nd["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
        output_gate_a_weight=w_nd["w_ga"], output_gate_b_weight=w_nd["w_gb"],
        qkv_projection_weight_scale=w_nd["s_qkv"], decay_projection_a_weight_scale=w_nd["s_fa"],
        beta_projection_weight_scale=w_nd["s_beta"], output_projection_weight_scale=w_nd["s_o"],
        output_gate_a_weight_scale=w_nd["s_ga"],
    )
    c_nz, r_nz = conv0.clone(), rec0.clone()
    out_nz = mk.mega_recurrent_kda(
        x, _to_nz(w_nd["w_qkv"]), _to_nz(w_nd["w_fa"]), _to_nz(w_nd["w_fb"]), _to_nz(w_nd["w_beta"]), None,
        w_nd["norm_w"], _to_nz(w_nd["w_o"]), w_nd["conv_strided"], c_nz, r_nz,
        idx, idx, acc, acc, w_nd["a_log"], w_nd["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
        output_gate_a_weight=_to_nz(w_nd["w_ga"]), output_gate_b_weight=_to_nz(w_nd["w_gb"]),
        qkv_projection_weight_scale=w_nd["s_qkv"], decay_projection_a_weight_scale=w_nd["s_fa"],
        beta_projection_weight_scale=w_nd["s_beta"], output_projection_weight_scale=w_nd["s_o"],
        output_gate_a_weight_scale=w_nd["s_ga"],
    )
    torch.npu.synchronize()
    diff_nd_nz = (out_nd.float() - out_nz.float()).abs().max().item()
    assert diff_nd_nz == 0.0, f"ND vs NZ mismatch: {diff_nd_nz:.3e}"
    print(f"  [PASS] Layer-0 ND vs FRACTAL_NZ bit-exact: max_abs={diff_nd_nz:.3e}", flush=True)


def test_m2_ext_gate_and_general_ranks(mk):
    print("\n=== M2: External Gate (mxfp8_ext1_{nd,nz}) & General LR Ranks (r=64, 192) ===", flush=True)
    B, S, N, H = 8, 6, 48, 2048
    P = N * HEAD_DIM
    for label, use_ext, use_nz, r in [
        ("ExtGate_ND",     True,  False, 128),
        ("ExtGate_NZ",     True,  True,  128),
        ("LR_r64_ND",      False, False, 64),
        ("LR_r192_NZ",     False, True,  192),
    ]:
        w = _make_mxfp8_weights(N, H, r=r, main_nz=use_nz, fb_nz=use_nz, ga_nz=use_nz, gb_nz=use_nz, seed=300 + r)
        torch.manual_seed(301 + r)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        src0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="npu") * 0.05).contiguous()
        rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="npu")
        idx = torch.arange(B, dtype=torch.int32, device="npu")
        acc = torch.ones(B, dtype=torch.int32, device="npu")
        ext_g = (torch.randn(B, S, P, dtype=torch.bfloat16, device="npu") * 0.2).contiguous() if use_ext else None
        conv_n, rec_n = conv0.clone(), rec0.clone()
        out_n = mk.mega_recurrent_kda(
            x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], conv_n, rec_n,
            idx, idx, acc, acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            output_gate=ext_g, pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
            output_gate_a_weight=None if use_ext else w["w_ga"],
            output_gate_b_weight=None if use_ext else w["w_gb"],
            qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
            beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
            output_gate_a_weight_scale=None if use_ext else w["s_ga"],
        )
        torch.npu.synchronize()
        exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
            x, None, None,
            w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
            w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
            w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
            idx.cpu(), idx.cpu(), acc.cpu(), acc.cpu(),
            w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
            ext_gate_cpu=None if ext_g is None else ext_g.cpu(),
            w_ga_fp8=None if use_ext else w["w_ga_nd"],
            w_ga_sc=None if use_ext else w["s_ga_nd"],
            w_gb_bf16=None if use_ext else w["w_gb_nd"],
            init_src_cpu=src0.cpu(), init_idx_cpu=idx.cpu(), pad_slot_id=-1,
        )
        ma, rl = _check_close(label, out_n, exp_out, 4e-2, 1.5e-2)
        _check_close(f"{label} rec", rec_n, exp_rec, 2e-2, 1e-2)
        print(f"  [PASS] {label:16s}: out(max={ma:.3e}, rel={rl:.3e})", flush=True)


def test_m3_prequant_bit_exact_and_scale_alg(mk):
    print("\n=== M3: On-Chip AIV Dynamic Quant vs Pre-Quantized FP8 Input (0.00e+00) & scale_alg=1 ===", flush=True)
    B, S, N, H = 8, 6, 96, 7168
    P = N * HEAD_DIM
    w = _make_mxfp8_weights(N, H, r=128, main_nz=True, fb_nz=False, ga_nz=True, gb_nz=False, seed=401)
    torch.manual_seed(402)
    x_bf = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.15).contiguous()
    # Inject extreme values (0.0, tiny subnormal-scale, large) into row 0
    x_bf[0, 0, :32] = 0.0
    x_bf[0, 0, 32:64] = 1e-36
    x_bf[0, 0, 64:96] = 448.0
    x_fp8, x_sc = _mx_quant_cann(x_bf, scale_alg=0)

    conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    idx = torch.arange(B, dtype=torch.int32, device="npu")
    acc = torch.ones(B, dtype=torch.int32, device="npu")

    c_a, r_a = conv0.clone(), rec0.clone()
    out_dyn = mk.mega_recurrent_kda(
        x_bf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], c_a, r_a,
        idx, idx, acc, acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"], mx_quant_scale_alg=0,
    )
    c_b, r_b = conv0.clone(), rec0.clone()
    out_pre = mk.mega_recurrent_kda(
        x_fp8, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], c_b, r_b,
        idx, idx, acc, acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"], hidden_states_scale=x_sc, mx_quant_scale_alg=0,
    )
    torch.npu.synchronize()
    diff = (out_dyn.float() - out_pre.float()).abs().max().item()
    assert diff == 0.0, f"Dynamic AIV quant vs Pre-Quant CANN npu_dynamic_mx_quant mismatch: {diff:.3e}"
    print(f"  [PASS] On-chip AIV quant == Pre-Quant CANN npu_dynamic_mx_quant: max_abs={diff:.3e}", flush=True)

    # Also test mx_quant_scale_alg=1 against independent alg=1 golden (use moderate x so no saturation)
    x_alg1 = (torch.randn(4, 6, 1024, dtype=torch.bfloat16, device="npu") * 0.2).contiguous()
    w1 = _make_mxfp8_weights(12, 1024, r=128, main_nz=False, seed=409)
    P1 = 12 * HEAD_DIM
    c1 = (torch.randn(6, 9, 3 * P1, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    s1 = (torch.randn(6, 12, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="npu") * 0.05).contiguous()
    r1 = torch.zeros(6, 6, 12, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device="npu")
    i1 = torch.arange(4, dtype=torch.int32, device="npu")
    a1 = torch.ones(4, dtype=torch.int32, device="npu")
    c1_n, r1_n = c1.clone(), r1.clone()
    out_alg1 = mk.mega_recurrent_kda(
        x_alg1, w1["w_qkv"], w1["w_fa"], w1["w_fb"], w1["w_beta"], None,
        w1["norm_w"], w1["w_o"], w1["conv_strided"], c1_n, r1_n,
        i1, i1, a1, a1, w1["a_log"], w1["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=s1, initial_state_indices=i1,
        output_gate_a_weight=w1["w_ga"], output_gate_b_weight=w1["w_gb"],
        qkv_projection_weight_scale=w1["s_qkv"], decay_projection_a_weight_scale=w1["s_fa"],
        beta_projection_weight_scale=w1["s_beta"], output_projection_weight_scale=w1["s_o"],
        output_gate_a_weight_scale=w1["s_ga"], mx_quant_scale_alg=1,
    )
    torch.npu.synchronize()
    exp1, _, _ = _kda_golden_mxfp8_cannbot(
        x_alg1, None, None,
        w1["w_qkv_nd"], w1["s_qkv_nd"], w1["w_fa_nd"], w1["s_fa_nd"], w1["w_fb_nd"],
        w1["w_beta_nd"], w1["s_beta_nd"], w1["norm_w"], w1["w_o_nd"], w1["s_o_nd"],
        w1["conv_4_3p"], c1.cpu().clone(), r1.cpu().clone(),
        i1.cpu(), i1.cpu(), a1.cpu(), a1.cpu(),
        w1["a_log"].cpu(), w1["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
        w_ga_fp8=w1["w_ga_nd"], w_ga_sc=w1["s_ga_nd"], w_gb_bf16=w1["w_gb_nd"],
        init_src_cpu=s1.cpu(), init_idx_cpu=i1.cpu(), pad_slot_id=-1, scale_alg=1,
    )
    ma1, rl1 = _check_close("alg=1", out_alg1, exp1, 4e-2, 1.5e-2)
    print(f"  [PASS] mx_quant_scale_alg=1 vs independent golden: max_abs={ma1:.3e}, rel={rl1:.3e}", flush=True)


def test_m4_topologies_and_dispatch_paths(mk):
    print("\n=== M4: Topologies & Dispatch Paths (Coop, Bal28, Ping-Pong G>=2, HP-Stream, S=1/6/8/16, H=384/4224) ===", flush=True)
    cases = [
        # (label, B, S, N, H, main_nz, mode)
        ("TP16_Coop_G1_H384",     4,  6,  6,  384,  False, "dual5d"),  # p_scale=24, H=384 (not div by 256!)
        ("TP16_PingPong_G2",     64,  8,  6,  512,  True,  "dual5d"),  # G=2 Dual-M QKV + StepA/B O_proj
        ("TP8_PingPong_G2_Rep",  48,  6, 12,  512,  False, "replay"),  # p_scale=48, G=2 ReplaySSM
        ("TP4_G1_S16_H4224",      2, 16, 24, 4224,  True,  "dual5d"),  # S=16 max_S (tests 2x8 E2B_B32 scatter!) & H>4096 non-256 tail
        ("TP2_Bal28_S1",         16,  1, 48, 1024,  False, "dual5d"),  # S=1 odd padding in quant
        ("DP96_HP_S8",            8,  8, 96, 1024,  True,  "replay"),  # HP-Stream S=8
    ]
    for label, B, S, N, H, nz, mode in cases:
        P = N * HEAD_DIM
        w = _make_mxfp8_weights(N, H, r=128, main_nz=nz, fb_nz=nz, ga_nz=nz, gb_nz=nz, seed=500 + B + N)
        torch.manual_seed(501 + B + N)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        idx = torch.arange(B, dtype=torch.int32, device="npu")
        c_acc = torch.ones(B, dtype=torch.int32, device="npu")
        if mode == "dual5d":
            src0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
            c_n, r_n = conv0.clone(), rec0.clone()
            out_n = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], c_n, r_n,
                idx, idx, c_acc, c_acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                pad_slot_id=-1, initial_state_source=src0, initial_state_indices=idx,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            torch.npu.synchronize()
            exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
                x, None, None,
                w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
                w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
                w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
                idx.cpu(), idx.cpu(), c_acc.cpu(), c_acc.cpu(),
                w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
                w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
                init_src_cpu=src0.cpu(), init_idx_cpu=idx.cpu(), pad_slot_id=-1,
            )
        else:
            L = max(8, ((S + 7) // 8) * 8)
            rec0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rv0 = (torch.randn(B + 2, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rk0 = (torch.randn(B + 2, N, L, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
            rg0 = (-torch.rand(B + 2, N, L, HEAD_DIM, dtype=torch.float32, device="npu")).contiguous()
            rb0 = (torch.rand(B + 2, N, L, dtype=torch.float32, device="npu") * 0.5).contiguous()
            n_acc = torch.tensor([(i * 2) % (S + 1) for i in range(B)], dtype=torch.int32, device="npu")
            c_n, r_n = conv0.clone(), rec0.clone()
            rv_n, rk_n, rg_n, rb_n = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
            out_n = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], c_n, r_n,
                idx, idx, c_acc, n_acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                replayssm_rawv=rv_n, replayssm_rawk=rk_n, replayssm_g=rg_n, replayssm_beta=rb_n,
                pad_slot_id=-1, output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            torch.npu.synchronize()
            exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
                x, None, None,
                w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
                w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
                w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
                idx.cpu(), idx.cpu(), c_acc.cpu(), n_acc.cpu(),
                w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
                w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
                replay_rv_cpu=rv0.cpu().clone(), replay_rk_cpu=rk0.cpu().clone(),
                replay_rg_cpu=rg0.cpu().clone(), replay_rb_cpu=rb0.cpu().clone(), pad_slot_id=-1,
            )
        ma, rl = _check_close(label, out_n, exp_out, 5e-2, 2e-2)
        _check_close(f"{label} rec", r_n, exp_rec, 2.5e-2, 1.5e-2)
        print(f"  [PASS] {label:22s}: out(max={ma:.3e}, rel={rl:.3e})", flush=True)


def test_m5_head_groups_and_stage2_ragged(mk):
    print("\n=== M5: Multi-Head-Group Zero-Copy (ND & NZ) + 2D Ragged (BF16 & Pre-Quant FP8) + int64 ===", flush=True)
    # 5a. Multi-head-group 96 heads split into 3x32 (head_start % 16 == 0 -> works for BOTH ND and NZ!)
    B, S, N, H = 4, 6, 96, 1024
    P = N * HEAD_DIM
    for use_nz in (False, True):
        w = _make_mxfp8_weights(N, H, r=128, main_nz=use_nz, fb_nz=use_nz, ga_nz=use_nz, gb_nz=use_nz, seed=601)
        torch.manual_seed(602)
        x = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
        src0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
        rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
        idx = torch.arange(B, dtype=torch.int64, device="npu")
        acc = torch.ones(B, dtype=torch.int64, device="npu")

        c_sum, r_sum = conv0.clone(), rec0.clone()
        out_sum = torch.zeros_like(x, dtype=torch.float32)
        for h0, h1 in [(0, 32), (32, 64), (64, 96)]:
            o_g = mk.mega_recurrent_kda(
                x, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["norm_w"], w["w_o"], w["conv_strided"], c_sum, r_sum[:, :, h0:h1],
                idx, idx, acc, acc, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
                pad_slot_id=-1, initial_state_source=src0[:, h0:h1], initial_state_indices=idx,
                head_start=h0, head_end=h1,
                output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
                qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
                beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
                output_gate_a_weight_scale=w["s_ga"],
            )
            out_sum += o_g.float()
        torch.npu.synchronize()
        exp_out, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
            x, None, None,
            w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
            w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
            w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
            idx.cpu(), idx.cpu(), acc.cpu(), acc.cpu(),
            w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
            w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
            init_src_cpu=src0.cpu(), init_idx_cpu=idx.cpu(), pad_slot_id=-1,
        )
        ma, rl = _check_close(f"HeadGroup_3x32_{'NZ' if use_nz else 'ND'}", out_sum, exp_out, 5e-2, 2e-2)
        _check_close(f"HeadGroup_conv_{'NZ' if use_nz else 'ND'}", c_sum, exp_conv, 2e-2, 1e-2)
        _check_close(f"HeadGroup_rec_{'NZ' if use_nz else 'ND'}", r_sum, exp_rec, 2e-2, 1e-2)
        print(f"  [PASS] Multi-Head-Group 3x32 ({'NZ' if use_nz else 'ND'}): out(max={ma:.3e}, rel={rl:.3e})", flush=True)

    # 5b. 2D Ragged [T, H] with query_start_loc, int64, OOB garbage slots on zero-len reqs, BF16 & Pre-Quant FP8!
    B, S, N, H = 6, 6, 96, 1024
    P = N * HEAD_DIM
    lens = [6, 0, 4, 2, 0, 5]
    qsl = [0]
    for l in lens:
        qsl.append(qsl[-1] + l)
    T = qsl[-1]
    qsl_t = torch.tensor(qsl, dtype=torch.int64, device="npu")
    w = _make_mxfp8_weights(N, H, r=128, main_nz=True, fb_nz=False, ga_nz=True, gb_nz=False, seed=611)
    torch.manual_seed(612)
    x_2d_bf = (torch.randn(T, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    x_2d_fp8, x_2d_sc = _mx_quant_cann(x_2d_bf, scale_alg=0)
    # Build equivalent padded 3D for independent golden
    x_3d_bf = torch.zeros(B, S, H, dtype=torch.bfloat16, device="npu")
    for b in range(B):
        if lens[b] > 0:
            x_3d_bf[b, :lens[b]] = x_2d_bf[qsl[b] : qsl[b + 1]]
    conv0 = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src0 = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rec0 = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    # Put wild unclamped OOB garbage slots on zero-length requests 1 & 4!
    c_idx = torch.tensor([0, 99999, 1, 2, -999, 3], dtype=torch.int64, device="npu")
    s_idx = torch.tensor([0, -777, 1, 2, 88888, 3], dtype=torch.int64, device="npu")
    i_idx = torch.tensor([0, 55555, 1, 2, -444, 3], dtype=torch.int64, device="npu")
    c_acc = torch.tensor([1, 99, 2, 1, -5, 3], dtype=torch.int64, device="npu")

    c_bf, r_bf = conv0.clone(), rec0.clone()
    out_2d_bf = mk.mega_recurrent_kda(
        x_2d_bf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], c_bf, r_bf,
        c_idx, s_idx, c_acc, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=i_idx,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qsl_t, seq_len=S,
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
    )
    c_pq, r_pq = conv0.clone(), rec0.clone()
    out_2d_pq = mk.mega_recurrent_kda(
        x_2d_fp8, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], c_pq, r_pq,
        c_idx, s_idx, c_acc, None, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src0, initial_state_indices=i_idx,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        query_start_loc=qsl_t, seq_len=S,
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"], hidden_states_scale=x_2d_sc,
    )
    torch.npu.synchronize()
    diff_pq = (out_2d_bf.float() - out_2d_pq.float()).abs().max().item()
    assert diff_pq == 0.0, f"2D Ragged BF16 vs Pre-Quant FP8 mismatch: {diff_pq:.3e}"
    exp_3d, exp_conv, exp_rec = _kda_golden_mxfp8_cannbot(
        x_3d_bf, None, None,
        w["w_qkv_nd"], w["s_qkv_nd"], w["w_fa_nd"], w["s_fa_nd"], w["w_fb_nd"],
        w["w_beta_nd"], w["s_beta_nd"], w["norm_w"], w["w_o_nd"], w["s_o_nd"],
        w["conv_4_3p"], conv0.cpu().clone(), rec0.cpu().clone(),
        c_idx.cpu(), s_idx.cpu(), c_acc.cpu(), None,
        w["a_log"].cpu(), w["dt_bias"].cpu(), 128.0 ** -0.5, -5.0, 1e-5,
        w_ga_fp8=w["w_ga_nd"], w_ga_sc=w["s_ga_nd"], w_gb_bf16=w["w_gb_nd"],
        init_src_cpu=src0.cpu(), init_idx_cpu=i_idx.cpu(), pad_slot_id=-1, eff_lens=lens,
    )
    exp_2d = torch.cat([exp_3d[b, :lens[b]] for b in range(B) if lens[b] > 0], dim=0)
    ma, rl = _check_close("2D_Ragged_OOB", out_2d_bf, exp_2d, 5e-2, 2e-2)
    _check_close("2D_Ragged_conv", c_bf, exp_conv, 2e-2, 1e-2)
    _check_close("2D_Ragged_rec", r_bf, exp_rec, 2e-2, 1e-2)
    print(f"  [PASS] 2D Ragged + int64 + OOB Guard + Pre-Quant==BF16 (diff={diff_pq:.3e}): out(rel={rl:.3e})", flush=True)


def test_m6_graph_28aic_meta_empty_guardrails(mk):
    print("\n=== M6: NPUGraph Mutate-Replay, 28-AIC Quota, Empty B=0/T=0, Meta, Workspace & Guardrails ===", flush=True)
    B, S, N, H = 8, 6, 96, 7168
    P = N * HEAD_DIM
    w = _make_mxfp8_weights(N, H, r=128, main_nz=True, fb_nz=False, ga_nz=True, gb_nz=False, seed=701)

    # 6a. NPUGraph dynamic mutate-replay
    torch.manual_seed(702)
    x_buf = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    conv_buf = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    src_buf = (torch.randn(B + 2, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu") * 0.05).contiguous()
    rec_buf = torch.zeros(B + 2, S, N, HEAD_DIM, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    idx_buf = torch.arange(B, dtype=torch.int32, device="npu")
    acc_buf = torch.ones(B, dtype=torch.int32, device="npu")

    # Warmup
    _ = mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf.clone(), rec_buf.clone(),
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
    )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_g = mk.mega_recurrent_kda(
            x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
            idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
            beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
            output_gate_a_weight_scale=w["s_ga"],
        )
    # Mutate inputs & replay
    x_new = (torch.randn(B, S, H, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    c_init = (torch.randn(B + 2, S + 3, 3 * P, dtype=torch.bfloat16, device="npu") * 0.1).contiguous()
    x_buf.copy_(x_new)
    conv_buf.copy_(c_init)
    rec_buf.zero_()
    g.replay()
    torch.npu.synchronize()

    c_eager, r_eager = c_init.clone(), torch.zeros_like(rec_buf)
    out_eager = mk.mega_recurrent_kda(
        x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], c_eager, r_eager,
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
    )
    torch.npu.synchronize()
    assert (out_g.float() - out_eager.float()).abs().max().item() == 0.0
    print("  [PASS] NPUGraph dynamic mutate-replay: 0.00e+00", flush=True)

    # 6b. 28-AIC Stream Quota check (simulates 28-AIC target on 32-AIC hardware!)
    s28 = torch.npu.Stream()
    torch.npu.set_stream_limit(s28, 28, 56)
    with torch.npu.stream(s28):
        c_28, r_28 = c_init.clone(), torch.zeros_like(rec_buf)
        out_28 = mk.mega_recurrent_kda(
            x_new, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
            w["norm_w"], w["w_o"], w["conv_strided"], c_28, r_28,
            idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
            pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
            output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
            qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
            beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
            output_gate_a_weight_scale=w["s_ga"],
        )
    s28.synchronize()
    assert (out_28.float() - out_eager.float()).abs().max().item() == 0.0
    print("  [PASS] 28-AIC stream quota (set_stream_limit 28/56): 0.00e+00 vs 32-AIC", flush=True)

    # 6c. Empty batch B=0 & Meta device & Workspace bytes
    x0 = torch.empty(0, S, H, dtype=torch.bfloat16, device="npu")
    i0 = torch.empty(0, dtype=torch.int32, device="npu")
    o0 = mk.mega_recurrent_kda(
        x0, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
        i0, i0, i0, i0, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=i0,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
    )
    assert o0.shape == (0, S, H) and o0.dtype == torch.bfloat16

    # Meta device (both BF16 input & Pre-Quant FP8 input -> output is ALWAYS BF16!)
    xm_fp8 = torch.empty(4, 6, H, dtype=torch.float8_e4m3fn, device="meta")
    xm_sc = torch.empty(4, 6, H // 32, dtype=torch.uint8, device="meta")
    om = torch.ops.cce.mega_recurrent_kda(
        xm_fp8,
        torch.empty(3 * P, H, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty(128, H, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty(P, 128, dtype=torch.bfloat16, device="meta"),
        torch.empty(N, H, dtype=torch.float8_e4m3fn, device="meta"),
        None,
        torch.empty(128, dtype=torch.float32, device="meta"),
        torch.empty(H, P, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty(3, N, 4, 128, dtype=torch.bfloat16, device="meta"),
        torch.empty(6, 9, 3 * P, dtype=torch.bfloat16, device="meta"),
        torch.empty(6, 6, N, 128, 128, dtype=torch.bfloat16, device="meta"),
        torch.empty(4, dtype=torch.int32, device="meta"),
        torch.empty(4, dtype=torch.int32, device="meta"),
        None, None,
        torch.empty(N, dtype=torch.float32, device="meta"),
        torch.empty(N, 128, dtype=torch.float32, device="meta"),
        128.0 ** -0.5, -5.0, 1e-5,
        None, None, None, None, None, None, None, None, -1,
        torch.empty(6, N, 128, 128, dtype=torch.bfloat16, device="meta"),
        torch.empty(4, dtype=torch.int32, device="meta"),
        None, None,
        torch.empty(128, H, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty(P, 128, dtype=torch.bfloat16, device="meta"),
        None, None,
        torch.empty(3 * P, H // 32, dtype=torch.uint8, device="meta"),
        torch.empty(128, H // 32, dtype=torch.uint8, device="meta"),
        torch.empty(N, H // 32, dtype=torch.uint8, device="meta"),
        torch.empty(H, P // 32, dtype=torch.uint8, device="meta"),
        torch.empty(128, H // 32, dtype=torch.uint8, device="meta"),
        xm_sc, 0,
    )
    assert om.shape == (4, 6, H) and om.dtype == torch.bfloat16 and om.device.type == "meta"
    ws_bf = mk.get_workspace_bytes(16, 6, 96, False, 128, False, 0)
    ws_mx = mk.get_workspace_bytes(16, 6, 96, False, 128, True, 7168)
    assert ws_mx > ws_bf and ws_bf > 0
    print(f"  [PASS] Empty B=0, Meta (FP8->BF16), Workspace (BF16={ws_bf/1e6:.2f}MB, MXFP8={ws_mx/1e6:.2f}MB)", flush=True)

    # 6d. Negative contract guardrails
    def expect_fail(desc, fn):
        try:
            fn()
        except Exception:
            return
        raise AssertionError(f"Expected failure for {desc}, but call succeeded!")

    expect_fail("missing scale in MXFP8", lambda: mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"],
    ))
    expect_fail("bad mx_quant_scale_alg=2", lambda: mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"], mx_quant_scale_alg=2,
    ))
    expect_fail("BF16 hidden with hidden_states_scale", lambda: mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"], decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
        hidden_states_scale=torch.zeros(B, S, H // 32, dtype=torch.uint8, device="npu"),
    ))
    expect_fail("wrong scale shape", lambda: mk.mega_recurrent_kda(
        x_buf, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["norm_w"], w["w_o"], w["conv_strided"], conv_buf, rec_buf,
        idx_buf, idx_buf, acc_buf, acc_buf, w["a_log"], w["dt_bias"], 128.0 ** -0.5, -5.0, 1e-5,
        pad_slot_id=-1, initial_state_source=src_buf, initial_state_indices=idx_buf,
        output_gate_a_weight=w["w_ga"], output_gate_b_weight=w["w_gb"],
        qkv_projection_weight_scale=w["s_qkv"][:, :-2].contiguous(),
        decay_projection_a_weight_scale=w["s_fa"],
        beta_projection_weight_scale=w["s_beta"], output_projection_weight_scale=w["s_o"],
        output_gate_a_weight_scale=w["s_ga"],
    ))
    print("  [PASS] All 4 negative contract guardrails caught cleanly", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--so-dir", required=True)
    args = parser.parse_args()
    mk = _load_ops(args.so_dir)
    test_m1_layer0_production_spec(mk)
    test_m2_ext_gate_and_general_ranks(mk)
    test_m3_prequant_bit_exact_and_scale_alg(mk)
    test_m4_topologies_and_dispatch_paths(mk)
    test_m5_head_groups_and_stage2_ragged(mk)
    test_m6_graph_28aic_meta_empty_guardrails(mk)
    print("\nALL MXFP8 v6.0 INDEPENDENT-GOLDEN TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
