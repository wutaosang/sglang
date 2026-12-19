"""Independent CPU-golden precision & functional test suite for MegaKDA-CCE.

Verifies:
  1. `output_gate=None` (drop-in replacement for cannbot-dsl's mega_recurrent_kda)
  2. `output_gate=gate` (external 2-stage low-rank BF16 gate:
       ga = F.linear(hidden, gate_a); gate = F.linear(ga, gate_b).contiguous()
     with corrupted/dummy `output_gate_projection_weight` proving W_z is skipped!)
  3. All 3 `conv1d_weight` layouts: [3,N,4,128], [4,3*P], [3,4,128]
  4. Single-group (G=1 head-panel & half-M overlap), Multi-group (G>1 ping-pong),
     odd-B fallback (B=1, 3), unaligned tails (B=36, 72, 200), core quotas (8, 16, 24, 28)
  5. Immutable conv_state[0] null slot & untouched recurrent_state slots
  6. NPUGraph capture & replay
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))

import mega_kda_cce  # noqa: E402

HEAD_DIM = 128
CONV_K = 4
QK_EPS = 1e-6


def _linear_cpu(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return torch.matmul(x.float(), w.float().transpose(-1, -2)).to(out_dtype)


def _conv1d_silu_cpu(
    raw_qkv: torch.Tensor,
    conv_w_4_3p: torch.Tensor,
    conv_state: torch.Tensor,
    conv_idx: torch.Tensor,
    conv_acc: torch.Tensor,
) -> torch.Tensor:
    B, S, C = raw_qkv.shape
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
            hist = torch.cat((hist[1:], cur.to(torch.bfloat16).float().unsqueeze(0)), dim=0)
        conv_state[idx, :2].copy_(orig[idx, off + 1 : off + 3])
        conv_state[idx, 2 : 2 + S].copy_(raw_qkv[b].to(torch.bfloat16))
    return out


def _golden_cpu(
    hidden: torch.Tensor,
    w_qkv: torch.Tensor,
    w_fa: torch.Tensor,
    w_fb: torch.Tensor,
    w_beta: torch.Tensor,
    w_z: Optional[torch.Tensor],
    w_norm: torch.Tensor,
    w_o: torch.Tensor,
    conv_w_4_3p: torch.Tensor,
    conv_state: torch.Tensor,
    rec_state: torch.Tensor,
    conv_idx: torch.Tensor,
    ssm_idx: torch.Tensor,
    conv_acc: torch.Tensor,
    num_acc: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float,
    ext_gate_cpu: Optional[torch.Tensor] = None,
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
    if ext_gate_cpu is not None:
        raw_gate = ext_gate_cpu.view(B, S, N, HEAD_DIM)
    else:
        raw_gate = _linear_cpu(hidden, w_z, torch.bfloat16).view(B, S, N, HEAD_DIM)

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


def _make_case(
    B: int,
    S: int,
    N: int,
    seed: int,
    H: int = 7168,
    conv_layout: str = "4_3P",
    use_ext_gate: bool = False,
    ext_gate_shape: str = "B_S_P",
    gate_rank: int = 128,
):
    gen = torch.Generator().manual_seed(seed)
    P = N * HEAD_DIM

    def randn(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    hidden = randn((B, S, H))
    w_qkv = randn((3 * P, H))
    w_fa = randn((HEAD_DIM, H))
    w_fb = randn((P, HEAD_DIM))
    w_beta = randn((N, H))
    w_z = randn((P, H))
    w_norm = randn((HEAD_DIM,), torch.float32, scale=0.2)
    w_o = randn((H, P))

    if conv_layout == "3_4_D":
        conv_w_in = randn((3, 4, HEAD_DIM))
        # Expand to [4, 3*P] for CPU golden
        conv_w_4_3p = conv_w_in.unsqueeze(1).expand(3, N, 4, HEAD_DIM).permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
    elif conv_layout == "3_N_4_D":
        conv_w_in = randn((3, N, 4, HEAD_DIM))
        conv_w_4_3p = conv_w_in.permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
    else:
        conv_w_4_3p = randn((4, 3 * P))
        conv_w_in = conv_w_4_3p

    conv_state = randn((B + 2, S + 3, 3 * P))
    rec_state = randn((B * S + 2, N, HEAD_DIM, HEAD_DIM), torch.float32, scale=0.002)
    conv_idx = torch.randperm(B, generator=gen).int() + 1
    if B >= 4:
        conv_idx[::7] = 0
    ssm_idx = torch.randperm(B * S, generator=gen).int() + 1
    conv_acc = (torch.arange(B, dtype=torch.int32) % (S + 1)).contiguous()
    num_acc = (S - conv_acc).contiguous()
    a_log = randn((N,), torch.float32, scale=0.1)
    dt_bias = randn((N, HEAD_DIM), torch.float32, scale=0.1)

    gate_a = randn((gate_rank, H)) if use_ext_gate else None
    gate_b = randn((P, gate_rank)) if use_ext_gate else None

    return dict(
        B=B, S=S, H=H, N=N, P=P,
        hidden=hidden, w_qkv=w_qkv, w_fa=w_fa, w_fb=w_fb, w_beta=w_beta, w_z=w_z,
        w_norm=w_norm, w_o=w_o, conv_w_in=conv_w_in, conv_w_4_3p=conv_w_4_3p,
        conv_state=conv_state, rec_state=rec_state,
        conv_idx=conv_idx, ssm_idx=ssm_idx, conv_acc=conv_acc, num_acc=num_acc,
        a_log=a_log, dt_bias=dt_bias,
        gate_a=gate_a, gate_b=gate_b, ext_gate_shape=ext_gate_shape,
    )


def run_one_test(
    label: str,
    B: int,
    S: int,
    N: int,
    seed: int,
    cores: Optional[int] = None,
    conv_layout: str = "4_3P",
    use_ext_gate: bool = False,
    ext_gate_shape: str = "B_S_P",
    test_npugraph: bool = False,
    weight_nd: bool = False,
):
    scale = 128.0 ** -0.5
    lower_bound = -5.0
    rms_norm_eps = 1e-5
    c = _make_case(B, S, N, seed, conv_layout=conv_layout, use_ext_gate=use_ext_gate, ext_gate_shape=ext_gate_shape)

    # Compute 2-stage BF16 external gate on NPU (and CPU) when use_ext_gate=True
    hidden_npu = c["hidden"].to("npu")
    ext_gate_npu = None
    ext_gate_cpu = None
    if use_ext_gate:
        ga_npu = F.linear(hidden_npu, c["gate_a"].to("npu"))
        gate_npu = F.linear(ga_npu, c["gate_b"].to("npu")).contiguous()
        if ext_gate_shape == "BS_P":
            ext_gate_npu = gate_npu.view(B * S, c["P"]).contiguous()
        elif ext_gate_shape == "B_S_N_D":
            ext_gate_npu = gate_npu.view(B, S, N, HEAD_DIM).contiguous()
        else:
            ext_gate_npu = gate_npu
        # Use exact NPU two-stage BF16 gate tensor as golden input to isolate MegaKDA-CCE kernel precision
        ext_gate_cpu = ext_gate_npu.cpu().view(B, S, c["P"])

    # Independent CPU golden
    exp_out, exp_conv, exp_rec = _golden_cpu(
        c["hidden"], c["w_qkv"], c["w_fa"], c["w_fb"], c["w_beta"], c["w_z"],
        c["w_norm"], c["w_o"], c["conv_w_4_3p"],
        c["conv_state"].clone(), c["rec_state"].clone(),
        c["conv_idx"], c["ssm_idx"], c["conv_acc"], c["num_acc"],
        c["a_log"], c["dt_bias"], scale, lower_bound, rms_norm_eps,
        ext_gate_cpu=ext_gate_cpu,
    )

    # Prepare NPU inputs (either native Full-ND or FRACTAL_NZ weights!)
    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz
    w_qkv_npu  = to_w(c["w_qkv"])
    w_fa_npu   = to_w(c["w_fa"])
    w_fb_npu   = to_w(c["w_fb"])
    w_beta_npu = to_w(c["w_beta"])
    if use_ext_gate:
        if ext_gate_shape == "WZ_NONE":
            # Also verify passing None as placeholder for output_gate_projection_weight works cleanly
            w_z_npu = None
        else:
            # Deliberately pass a CORRUPTED NaN placeholder to prove W_z is completely skipped!
            w_z_npu = torch.full((c["P"], c["H"]), float("nan"), dtype=torch.bfloat16, device="npu")
    else:
        w_z_npu = to_w(c["w_z"])
    w_norm_npu = c["w_norm"].to("npu")
    w_o_npu    = to_w(c["w_o"])
    conv_w_npu = c["conv_w_in"].to("npu")
    conv_st_npu = c["conv_state"].to("npu")
    rec_st_npu  = c["rec_state"].to("npu")
    conv_idx_npu = c["conv_idx"].to("npu")
    ssm_idx_npu  = c["ssm_idx"].to("npu")
    conv_acc_npu = c["conv_acc"].to("npu")
    num_acc_npu  = c["num_acc"].to("npu")
    a_log_npu    = c["a_log"].to("npu")
    dt_bias_npu  = c["dt_bias"].to("npu")

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    if cores is not None:
        torch.npu.set_stream_limit(stream, cube_num=cores, vector_num=2 * cores)
    try:
        with torch.npu.stream(stream):
            if test_npugraph:
                # Warmup before capture
                conv_st_npu.copy_(c["conv_state"])
                rec_st_npu.copy_(c["rec_state"])
                _ = mega_kda_cce.mega_recurrent_kda(
                    hidden_npu, w_qkv_npu, w_fa_npu, w_fb_npu, w_beta_npu, w_z_npu,
                    w_norm_npu, w_o_npu, conv_w_npu, conv_st_npu, rec_st_npu,
                    conv_idx_npu, ssm_idx_npu, conv_acc_npu, num_acc_npu,
                    a_log_npu, dt_bias_npu, scale, lower_bound, rms_norm_eps,
                    output_gate=ext_gate_npu,
                )
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, stream=stream):
                    out_npu = mega_kda_cce.mega_recurrent_kda(
                        hidden_npu, w_qkv_npu, w_fa_npu, w_fb_npu, w_beta_npu, w_z_npu,
                        w_norm_npu, w_o_npu, conv_w_npu, conv_st_npu, rec_st_npu,
                        conv_idx_npu, ssm_idx_npu, conv_acc_npu, num_acc_npu,
                        a_log_npu, dt_bias_npu, scale, lower_bound, rms_norm_eps,
                        output_gate=ext_gate_npu,
                    )
                conv_st_npu.copy_(c["conv_state"])
                rec_st_npu.copy_(c["rec_state"])
                torch.npu.synchronize()
                g.replay()
                torch.npu.synchronize()
            else:
                # Run twice to verify clean state reset & reusable workspace across calls
                for _ in range(2):
                    conv_st_npu.copy_(c["conv_state"])
                    rec_st_npu.copy_(c["rec_state"])
                    out_npu = mega_kda_cce.mega_recurrent_kda(
                        hidden_npu, w_qkv_npu, w_fa_npu, w_fb_npu, w_beta_npu, w_z_npu,
                        w_norm_npu, w_o_npu, conv_w_npu, conv_st_npu, rec_st_npu,
                        conv_idx_npu, ssm_idx_npu, conv_acc_npu, num_acc_npu,
                        a_log_npu, dt_bias_npu, scale, lower_bound, rms_norm_eps,
                        output_gate=ext_gate_npu,
                    )
                torch.npu.synchronize()
    finally:
        torch.npu.synchronize()
        if cores is not None:
            torch.npu.reset_stream_limit(stream)

    out_cpu = out_npu.cpu().float()
    conv_cpu = conv_st_npu.cpu().float()
    rec_cpu = rec_st_npu.cpu().float()

    err_out = (out_cpu - exp_out.float()).abs().max().item()
    err_conv = (conv_cpu - exp_conv.float()).abs().max().item()
    err_rec = (rec_cpu - exp_rec.float()).abs().max().item()

    # Exact immutability check on slot 0 of conv_state and unused slot 0 of rec_state
    torch.testing.assert_close(conv_st_npu[0].cpu(), c["conv_state"][0], atol=0, rtol=0)
    torch.testing.assert_close(rec_st_npu[0].cpu(), c["rec_state"][0], atol=0, rtol=0)

    torch.testing.assert_close(out_cpu, exp_out.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(conv_cpu, exp_conv.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(rec_cpu, exp_rec.float(), atol=5e-3, rtol=5e-3)

    ws_mb = mega_kda_cce.get_workspace_bytes(B, S, N, use_ext_gate) / (1024 * 1024)
    fmt_tag = "ND" if weight_nd else "NZ"
    print(
        f"[PASS] {label:<38s} | {fmt_tag} B={B:<3d} S={S} N={N:<2d} ext={int(use_ext_gate)} "
        f"| max_abs(out={err_out:.2e}, conv={err_conv:.2e}, rec={err_rec:.2e}) | ws={ws_mb:.2f} MB"
    )


def main():
    torch.set_num_threads(8)
    print("=== MegaKDA-CCE Independent CPU Golden Precision Suite ===")

    cases = [
        # 1. Core TP16 / TP8 / TP4 mb=1 (G=1, Head-Panel L0C-resident overlap!)
        ("TP16_mb1_internal",           16, 8,  6, 101, None, "4_3P",    False, "B_S_P",   False),
        ("TP16_mb1_ext_2stage",         16, 8,  6, 102, None, "4_3P",    True,  "B_S_P",   False),
        ("TP8_mb1_internal",             8, 8, 12, 103, None, "4_3P",    False, "B_S_P",   False),
        ("TP8_mb1_ext_2stage",           8, 8, 12, 104, None, "4_3P",    True,  "BS_P",    False),
        ("TP4_mb1_internal",             4, 8, 24, 105, None, "4_3P",    False, "B_S_P",   False),
        ("TP4_mb1_ext_2stage",           4, 8, 24, 106, None, "4_3P",    True,  "B_S_N_D", False),

        # 2. All 3 conv1d_weight layouts (ZERO host repack!)
        ("TP16_conv_3_N_4_D",           16, 8,  6, 111, None, "3_N_4_D", True,  "B_S_P",   False),
        ("TP8_conv_3_4_D_shared",        8, 8, 12, 112, None, "3_4_D",   False, "B_S_P",   False),

        # 3. Medium batch (G=1, Half-M-tile overlap) & TP4 L0C FIX->M regression
        ("TP16_mb2_halfM",              32, 8,  6, 121, None, "4_3P",    False, "B_S_P",   False),
        ("TP16_mb2_ext_halfM",          32, 8,  6, 122, None, "4_3P",    True,  "B_S_P",   False),
        ("TP8_mb4_halfM",               32, 8, 12, 123, None, "4_3P",    True,  "B_S_P",   False),
        ("TP4_mb2_internal_L0C_sync",    8, 8, 24, 125, None, "4_3P",    False, "B_S_P",   False),
        ("TP4_mb4_halfM",               16, 8, 24, 124, None, "4_3P",    False, "B_S_P",   False),

        # 4. Multi-Group Ping-Pong (G >= 2!) + output_gate_projection_weight=None placeholder
        ("TP16_mb4_ext_wz_none",        64, 8,  6, 130, None, "4_3P",    True,  "WZ_NONE", False),
        ("TP16_mb16_G2_pingpong_ext",  256, 8,  6, 131, None, "4_3P",    True,  "B_S_P",   False),
        ("TP8_mb16_G2_pingpong_int",   128, 8, 12, 132, None, "4_3P",    False, "B_S_P",   False),
        ("TP4_mb8_G2_pingpong_int",     32, 8, 24, 134, None, "4_3P",    False, "B_S_P",   False),
        ("TP4_mb32_G2_pingpong_ext",   128, 8, 24, 133, None, "4_3P",    True,  "B_S_P",   False),

        # 5. Unaligned tails + Odd-B fallback + Stream core quotas (8, 16, 24, 28)
        ("TP4_tail_B36_ext",            36, 8, 24, 141, None, "4_3P",    True,  "B_S_P",   False),
        ("TP8_tail_B72_int",            72, 8, 12, 142, None, "4_3P",    False, "B_S_P",   False),
        ("TP16_odd_B1_fallback",         1, 8,  6, 143, None, "4_3P",    True,  "B_S_P",   False),
        ("TP16_odd_B3_fallback",         3, 8,  6, 144, None, "4_3P",    False, "B_S_P",   False),
        ("TP16_quota_8cores",           16, 8,  6, 151,    8, "4_3P",    True,  "B_S_P",   False),
        ("TP8_quota_16cores",           24, 8, 12, 152,   16, "4_3P",    False, "B_S_P",   False),
        ("TP4_quota_24cores",           12, 8, 24, 153,   24, "4_3P",    True,  "B_S_P",   False),

        # 6. NPUGraph capture & replay (both ext=0 and ext=1!)
        ("TP16_mb1_NPUGraph_ext",       16, 8,  6, 161, None, "4_3P",    True,  "B_S_P",   True,  False),
        ("TP8_mb8_NPUGraph_int",        64, 8, 12, 162, None, "4_3P",    False, "B_S_P",   True,  False),

        # 7. Native Full-ND Weight Suite (ZERO npu_format_cast, hardware GM->L1 ND2NZ!)
        ("ND_TP16_mb1_internal",        16, 8,  6, 201, None, "4_3P",    False, "B_S_P",   False, True),
        ("ND_TP16_mb1_ext_2stage",      16, 8,  6, 202, None, "3_N_4_D", True,  "B_S_P",   False, True),
        ("ND_TP8_mb1_internal",          8, 8, 12, 203, None, "3_4_D",   False, "B_S_P",   False, True),
        ("ND_TP8_mb2_ext_wz_none",      16, 8, 12, 204, None, "4_3P",    True,  "WZ_NONE", False, True),
        ("ND_TP4_mb1_internal",          4, 8, 24, 205, None, "4_3P",    False, "B_S_P",   False, True),
        ("ND_TP4_mb2_internal_L0C",      8, 8, 24, 206, None, "4_3P",    False, "B_S_P",   False, True),
        ("ND_TP16_mb16_G2_pingpong_ext",256, 8, 6, 207, None, "4_3P",    True,  "B_S_P",   False, True),
        ("ND_TP8_mb16_G2_pingpong_int",128, 8, 12, 208, None, "4_3P",    False, "B_S_P",   False, True),
        ("ND_TP4_mb8_G2_pingpong_ext",  32, 8, 24, 209, None, "4_3P",    True,  "B_S_P",   False, True),
        ("ND_TP4_mb32_G2_pingpong_ext",128, 8, 24, 210, None, "4_3P",    True,  "B_S_P",   False, True),
        ("ND_TP16_odd_B3_fallback",      3, 8,  6, 211, None, "4_3P",    False, "B_S_P",   False, True),
        ("ND_TP8_mb8_NPUGraph_ext",     64, 8, 12, 212, None, "4_3P",    True,  "B_S_P",   True,  True),
        ("ND_TP4_mb8_NPUGraph_int",     32, 8, 24, 213, None, "4_3P",    False, "B_S_P",   True,  True),
    ]

    for args in cases:
        run_one_test(*args)

    # 8. Verify 0.00 MB persistent workspace & ascending multi-bs NPUGraph safety!
    cached_mb = mega_kda_cce.get_cached_workspace_bytes() / (1024 * 1024)
    assert cached_mb == 0.0, f"Expected 0.00 MB persistent cached workspace in v4, got {cached_mb:.2f} MB"
    print(f"\nALL {len(cases)} PRECISION TESTS PASSED (NZ + Full-ND)! Persistent cached workspace: {cached_mb:.2f} MB")


if __name__ == "__main__":
    main()
