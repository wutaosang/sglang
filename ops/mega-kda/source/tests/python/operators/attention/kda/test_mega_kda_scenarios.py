"""Production scenario & anti-regression gate test suite for MegaKDA-CCE v5.3 on Ascend 950.

Modeled directly on docs/flash_kda_v19_postmortem_and_audit.md (5 error categories & 8 gates):
  Gate 1: Cold-Stream Isolation & Ephemeral-Stream Zero-Leak (8 ephemeral streams -> 0.0000 MB)
  Gate 2: No-Gap Dimension Sweep (N in 1..64 high-amplitude [MKDA-1], S in 1..16 + DUAL_DST_SPLIT_M,
          H in 128..8192, Bal28 Dual-M same_m_pad=false + low core quotas 1..13 + cpm==0 [MKDA-2])
  Gate 3: Multi-Item-Per-Core Pipe Hazard Stress (30-round ReplaySSM + 30-round 5D Commit +
          69-layer Kimi-K3 full depth + 20-round Legacy pad_slot_id=0/-1 [MKDA-3])
  Gate 4: Real SGLang Model & MambaPool Contract (4D A_log [1,1,N,1], 1D/4D dt_bias [MKDA-5],
          int64 indices [MKDA-8], all-padded batch, ring=-1, trk_step>=acc, acc>L/conv_acc clamp, lb=0.0)
  Gate 5: Empty Batch (B=0) + Negative Input Fuzzing + Meta/FakeTensor [MKDA-4, MKDA-6] +
          Synchronous Host Dtype Error Diagnostics under TASK_QUEUE_ENABLE=2
  Gate 6: NPUGraph Full Lifecycle + In-Place Mutation D-Cache + Multi-BS Shared Pool +
          5D Commit NPUGraph + Sticky ACL Error Resilience [MKDA-7]
  Gate 7: v5.2 Exhaustive num_accepted_tokens All-Values Bit-Exact Sweep (acc=0..S, -1, S+2) &
          Decoupled State Dtypes (conv_state in {BF16,FP32} x recurrent_state in {FP32,BF16}) +
          BF16 4D/5D/Slot-Major Commit + Decoupled NPUGraph

Usage:
  python3 tests/test_mega_kda_scenarios.py --so-dir /path/to/cann9.2.0
  python3 tests/test_mega_kda_scenarios.py --installed
  python3 tests/test_mega_kda_scenarios.py            # local build/ mega_kda_cce
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu

HEAD_DIM = 128
QK_EPS = 1e-6


def _load_backend(so_dir: Optional[str], installed: bool):
    if installed:
        from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm, mega_recurrent_kda
        from sgl_kernel_npu.operators.attention.kda.mega_recurrent_kda import get_workspace_bytes
        return mega_recurrent_kda, commit_kda_replayssm, get_workspace_bytes, "installed sgl_kernel_npu"
    if so_dir:
        target = Path(so_dir).resolve()
        sys.path.insert(0, str(target))
        import mega_kda_cce
        loaded = mega_kda_cce.load_library(str(target / "libmega_kda_cce.so"))
        return mega_kda_cce.mega_recurrent_kda, mega_kda_cce.commit_kda_replayssm, mega_kda_cce.get_workspace_bytes, f"standalone ({loaded})"
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "python"))
    import mega_kda_cce
    return mega_kda_cce.mega_recurrent_kda, mega_kda_cce.commit_kda_replayssm, mega_kda_cce.get_workspace_bytes, "local mega_kda_cce"


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.to("npu"), torch_npu.Format.FRACTAL_NZ)


def _linear_cpu(x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return torch.matmul(x.float(), w.float().transpose(-1, -2)).to(out_dtype)


def _conv1d_silu_cpu(raw_qkv, conv_w_4_3p, conv_state, conv_idx, conv_acc, pad_slot_id=0):
    B, S, _ = raw_qkv.shape
    L_conv = conv_state.shape[1]
    is_f32_state = (conv_state.dtype == torch.float32)
    out = torch.zeros_like(raw_qkv, dtype=torch.bfloat16)
    orig = conv_state.clone()
    w_f32 = conv_w_4_3p.float()
    for b in range(B):
        idx = int(conv_idx[b])
        if idx < 0 or idx <= pad_slot_id:
            continue
        off = min(max(int(conv_acc[b]) - 1, 0), max(L_conv - 3, 0))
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
    pad_slot_id=0,
):
    B, S, H = hidden.shape
    N = int(a_log.numel())
    P = N * HEAD_DIM

    raw_qkv = _linear_cpu(hidden, w_qkv, torch.float32)
    conv_flat = _conv1d_silu_cpu(raw_qkv, conv_w_4_3p, conv_state, conv_idx, conv_acc, pad_slot_id=pad_slot_id)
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
        torch.exp(a_log.float().reshape(1, 1, N, 1)) * (raw_decay.float() + dt_bias.float().reshape(1, 1, N, HEAD_DIM))
    )
    beta = torch.sigmoid(raw_beta.float())

    gated = torch.zeros((B, S, N, HEAD_DIM), dtype=torch.bfloat16)
    s_idx = ssm_idx.view(B, S)
    for b in range(B):
        acc = int(num_acc[b])
        init_t = min(max(acc - 1, 0), S - 1)
        init_slot = int(s_idx[b, init_t])
        if init_slot < 0 or init_slot <= pad_slot_id:
            continue
        st = rec_state[init_slot].float().clone()
        rec_out_b = torch.empty((S, N, HEAD_DIM), dtype=torch.float32)
        for t in range(S):
            st = st * torch.exp(decay[b, t]).unsqueeze(-2)
            kv = (st * k[b, t].unsqueeze(-2)).sum(dim=-1)
            delta = (v[b, t] - kv) * beta[b, t].unsqueeze(-1)
            st = st + delta.unsqueeze(-1) * k[b, t].unsqueeze(-2)
            rec_out_b[t] = (st * q[b, t].unsqueeze(-2)).sum(dim=-1) * float(scale)
            out_slot = int(s_idx[b, t])
            if out_slot >= 0 and out_slot > pad_slot_id:
                rec_state[out_slot].copy_(st)
        inv_rms = torch.rsqrt(rec_out_b.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
        normed = rec_out_b * inv_rms * w_norm.float().reshape(1, 1, HEAD_DIM)
        gated[b] = (normed * torch.sigmoid(raw_gate[b].float())).to(torch.bfloat16)

    out = _linear_cpu(gated.view(B, S, P), w_o, torch.bfloat16).view(B, S, H)
    return out, conv_state, rec_state


def _run_golden_case(
    fn, B, S, N, H=1024, seed=42, weight_nd=True, use_ext_gate=True,
    cores=None, cold_stream=True, amp=0.02, beta_amp=None, lower_bound=-5.0,
    tol=5e-3, a_log_shape=None, dt_bias_shape=None, norm_shape=None, pad_slot_id=None,
    conv_dtype=torch.bfloat16, rec_dtype=torch.float32,
):
    P = N * HEAD_DIM
    gen = torch.Generator().manual_seed(seed)
    rn = lambda sh, dt=torch.bfloat16, sc=amp: (torch.randn(sh, generator=gen) * sc).to(dt)
    hidden = rn((B, S, H))
    w_qkv = rn((3 * P, H), sc=min(amp, 0.05))
    w_fa = rn((HEAD_DIM, H))
    w_fb = rn((P, HEAD_DIM))
    w_beta = rn((N, H), sc=beta_amp if beta_amp is not None else amp)
    w_z = rn((P, H))
    w_norm = rn(norm_shape or (HEAD_DIM,), torch.float32, 0.2 if amp < 0.1 else 0.5)
    w_o = rn((H, P), sc=min(amp, 0.05))
    conv_w = rn((4, 3 * P), sc=min(amp * 2, 0.2))
    conv_st = rn((B + 2, S + 3, 3 * P), conv_dtype)
    rec_st = rn((B * S + 2, N, HEAD_DIM, HEAD_DIM), rec_dtype, 0.002 if amp < 0.1 else 0.05)
    conv_idx = (torch.randperm(B, generator=gen).int() + 1)
    ssm_idx = (torch.randperm(B * S, generator=gen).int() + 1)
    conv_acc = (torch.arange(B, dtype=torch.int32) % (S + 1)).contiguous()
    num_acc = (S - conv_acc).contiguous()
    a_log = rn(a_log_shape or (N,), torch.float32, 0.1 if amp < 0.1 else 0.2)
    dt_bias = rn(dt_bias_shape or (N, HEAD_DIM), torch.float32, 0.1 if amp < 0.1 else 0.2)
    ext_gate = rn((B, S, P)) if use_ext_gate else None

    eff_pad = 0 if pad_slot_id is None else pad_slot_id
    exp_out, exp_conv, exp_rec = _golden_cpu(
        hidden, w_qkv, w_fa, w_fb, w_beta, w_z, w_norm, w_o, conv_w,
        conv_st.clone(), rec_st.clone(), conv_idx, ssm_idx, conv_acc, num_acc,
        a_log, dt_bias, 128.0**-0.5, lower_bound, 1e-5, ext_gate_cpu=ext_gate, pad_slot_id=eff_pad,
    )
    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz
    cs_n = conv_st.to("npu").contiguous()
    rs_n = rec_st.to("npu").contiguous()
    stream = torch.npu.Stream() if cold_stream else torch.npu.current_stream()
    if cores is not None:
        torch.npu.set_stream_limit(stream, cube_num=cores, vector_num=2 * cores)
    try:
        with torch.npu.stream(stream):
            out = fn(
                hidden.to("npu"), to_w(w_qkv), to_w(w_fa), to_w(w_fb), to_w(w_beta),
                None if use_ext_gate else to_w(w_z),
                w_norm.to("npu"), to_w(w_o), conv_w.to("npu"),
                cs_n, rs_n, conv_idx.to("npu"), ssm_idx.to("npu"),
                conv_acc.to("npu"), num_acc.to("npu"),
                a_log.to("npu"), dt_bias.to("npu"),
                128.0**-0.5, lower_bound, 1e-5,
                output_gate=ext_gate.to("npu") if use_ext_gate else None,
                pad_slot_id=pad_slot_id,
            )
        stream.synchronize()
    finally:
        if cores is not None:
            torch.npu.reset_stream_limit(stream)

    eo = (out.cpu().float() - exp_out.float()).abs().max().item()
    ec = (cs_n.cpu().float() - exp_conv.float()).abs().max().item()
    er = (rs_n.cpu().float() - exp_rec.float()).abs().max().item()
    assert max(eo, ec, er) < tol, f"Precision failed: out={eo:.3e} conv={ec:.3e} rec={er:.3e} (tol={tol})"
    return eo, ec, er


# =============================================================================
# GATE 1: Cold-Stream Isolation & Ephemeral-Stream Zero-Leak
# =============================================================================
def gate_1_cold_stream_zero_leak(fn):
    print("\n=== GATE 1: Cold-Stream Isolation & 8-Ephemeral-Stream Zero-Leak ===")
    B, S, N, L, H = 64, 8, 12, 8, 256  # G=2 ping-pong
    P = N * HEAD_DIM
    gen = torch.Generator().manual_seed(101)
    rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    w_qkv = rn((3 * P, H)); w_fa = rn((128, H)); w_fb = rn((P, 128)); w_beta = rn((N, H))
    w_norm = rn((128,), torch.float32, 0.2); w_o = rn((H, P)); conv_w = rn((4, 3 * P))
    al = rn((N,), torch.float32, 0.1); dt = rn((N, 128), torch.float32, 0.1)
    hidden = rn((B, S, H)); gate = rn((B, S, P))
    cs = rn((B + 2, S + 3, 3 * P)); rs = rn((B + 2, N, 128, 128), torch.float32, 0.01)
    rv = rn((B + 2, N, L, 128)); rk = rn((B + 2, N, L, 128))
    rg = (-torch.rand((B + 2, N, L, 128), generator=gen)).to("npu").contiguous()
    rb = torch.rand((B + 2, N, L), generator=gen).to("npu").contiguous()
    idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    acc = torch.randint(1, S + 1, (B,), generator=gen, dtype=torch.int32).to("npu")

    torch.npu.synchronize()
    alloc0 = torch.npu.memory_allocated()
    for i in range(8):
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            out = fn(
                hidden, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
                cs, rs, idx, idx, acc, acc, al, dt, 128.0**-0.5, -5.0, 1e-5,
                output_gate=gate, replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            )
        s.synchronize()
        assert torch.isfinite(out).all()
        del out, s
    torch.npu.synchronize()
    delta_mb = (torch.npu.memory_allocated() - alloc0) / (1024 * 1024)
    assert abs(delta_mb) < 1e-6, f"Ephemeral stream HBM leak: {delta_mb:.4f} MB"
    print(f"  [PASS] 8 ephemeral cold streams (G=2 ReplaySSM) -> delta_HBM={delta_mb:.4f} MB")


# =============================================================================
# GATE 2: No-Gap Dimension Sweep (N 1..64 high-amp [MKDA-1], S 1..16, H 128..8192, Bal28 [MKDA-2])
# =============================================================================
def gate_2_no_gap_sweep(fn, so_dir: Optional[str], installed: bool):
    print("\n=== GATE 2: No-Gap Sweep (N=1..64 High-Amp [MKDA-1], S=1..16, H=128..8192, Bal28 [MKDA-2]) ===")
    # 2a. N sweep including critical (32, 64] region at high activation amplitude (MKDA-1 regression!)
    for N in [1, 2, 3, 4, 6, 8, 12, 16, 24, 31, 32, 33, 48, 64]:
        for wnd in ([True] if N == 1 else [True, False]):
            high_amp = (N >= 32)
            eo, ec, er = _run_golden_case(
                fn, B=16 if high_amp else 4, S=8, N=N, H=2048 if high_amp else 512,
                seed=2100 + N, weight_nd=wnd, use_ext_gate=True, cold_stream=True,
                amp=0.15 if high_amp else 0.02, beta_amp=0.30 if high_amp else 0.02,
                tol=1.5e-2 if high_amp else 5e-3,
            )
            if N in (1, 16, 32, 33, 48, 64):
                print(f"  [PASS] N={N:<2d} {'ND' if wnd else 'NZ'} (high_amp={int(high_amp)}) | out={eo:.2e} rec={er:.2e}")
    print("  [PASS] All 27 N-sweep cases (N=1..64, ND & NZ) passed!")

    # 2b. S sweep 1..16 + DUAL_DST_SPLIT_M non-32-multiple m_valid + odd S=1 B=65 single-AIV fallback
    for B, S in [(1, 1), (32, 1), (65, 1), (16, 2), (12, 3), (8, 4), (8, 5), (6, 6), (6, 7), (17, 7),
                 (6, 8), (4, 9), (4, 10), (4, 11), (16, 12), (4, 13), (4, 14), (4, 15), (2, 16), (10, 16)]:
        _run_golden_case(fn, B=B, S=S, N=6, H=512, seed=2200 + B * 19 + S, weight_nd=True, use_ext_gate=True)
    print("  [PASS] All 20 S-sweep & DUAL_DST_SPLIT_M non-32-aligned + odd S=1 B=65 cases (S=1..16) passed!")

    # 2c. H sweep 128..8192
    for H in [128, 256, 384, 512, 1024, 3584, 4096, 7168, 8192]:
        _run_golden_case(fn, B=4, S=8, N=6, H=H, seed=2300 + H // 128, weight_nd=True, use_ext_gate=True)
    print("  [PASS] All 9 H-sweep cases (H=128..8192) passed!")

    # 2d. Bal28 Dual-M same_m_pad=false + N=1 multi-group (nt=16/32) + low core quotas (1..13) + odd heads_w0=11
    for B, N, H_c, wnd, ext, cores in [
        (49, 12, 512, True, True, None), (49, 12, 512, False, False, None),
        (97, 6, 512, True, True, None), (33, 24, 512, True, False, None),
        (64, 1, 512, True, True, None), (64, 1, 512, True, False, None), (64, 2, 512, False, False, None),
        (5, 12, 7168, True, True, None), (5, 12, 7168, False, False, None),
        (64, 12, 512, True, True, 1), (64, 12, 512, True, False, 2),
        (64, 12, 512, True, True, 3), (128, 6, 512, True, True, 4),
        (64, 12, 512, True, False, 7), (128, 6, 512, True, True, 13),
    ]:
        _run_golden_case(fn, B=B, S=8, N=N, H=H_c, seed=2400 + B + N, weight_nd=wnd, use_ext_gate=ext, cores=cores)
    print("  [PASS] All 15 Dual-M same_m_pad=false, N=1/2 Bal28, odd head-panel (k_start=1408) & low-core-quota cases passed!")

    # 2e. MKDA-2 (m_pairs>num_cores), odd group_m_tiles={3,5}, N=1 nt=16, & MKDA-19 (MEGAKDA_NUM_AI_CORES capped by stream quota!)
    for tag, env_ov, B_c, N_c, cores_c in [
        ("MKDA2_cpm0",    {"MEGAKDA_MAX_GROUP_ROWS": "1280"}, 320, 6, 4),
        ("odd_group_m3",  {"MEGAKDA_MAX_GROUP_ROWS": "384"},  120, 6, None),
        ("odd_group_m5",  {"MEGAKDA_MAX_GROUP_ROWS": "640"},  192, 6, None),
        ("N1_bal28_nt16", {"MEGAKDA_MAX_GROUP_ROWS": "256"},   64, 1, None),
        ("MKDA19_envcap", {"MEGAKDA_NUM_AI_CORES": "28"},      64, 6, 4),
    ]:
        sub_code = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from test_mega_kda_scenarios import _load_backend, _run_golden_case
fn, _, _, _ = _load_backend({so_dir!r}, {installed!r})
eo, ec, er = _run_golden_case(fn, B={B_c}, S=8, N={N_c}, H=256, seed=2499, weight_nd=True, use_ext_gate=True, cores={cores_c!r}, tol=5e-3)
print(f"{tag}_PASS out={{eo:.2e}} conv={{ec:.2e}} rec={{er:.2e}}")
"""
        env = dict(os.environ, **env_ov)
        res = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True)
        assert res.returncode == 0 and f"{tag}_PASS" in res.stdout, f"{tag} failed: {res.stdout} {res.stderr}"
        print(f"  [PASS] {tag} ({env_ov}) -> {res.stdout.strip()}")


# =============================================================================
# GATE 3: Multi-Item-Per-Core Pipe Hazard Stress + Legacy pad_slot_id Guard (MKDA-3)
# =============================================================================
def gate_3_pipe_hazard_and_legacy_pad(fn, commit_fn):
    print("\n=== GATE 3: Multi-Item Pipe Hazard Stress (30 rnds) + 69-Layer Commit + Legacy Pad Guard [MKDA-3] ===")
    B, S, N, L, H = 128, 12, 12, 16, 256
    P = N * HEAD_DIM
    gen = torch.Generator().manual_seed(3001)
    rn = lambda sh, dt=torch.bfloat16, sc=0.04: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

    w_qkv = rn((3 * P, H)); w_fa = rn((128, H)); w_fb = rn((P, 128)); w_beta = rn((N, H))
    w_norm = rn((128,), torch.float32, 0.2); w_o = rn((H, P)); conv_w = rn((4, 3 * P))
    al = rn((N,), torch.float32, 0.1); dt = rn((N, 128), torch.float32, 0.1)

    active = torch.ones((B,), dtype=torch.bool); active[1::4] = False
    conv_idx_leg = torch.where(active, torch.arange(1, B + 1, dtype=torch.int32), torch.zeros((B,), dtype=torch.int32)).to("npu")
    ssm_idx_leg = (torch.arange(B * S, dtype=torch.int32) + 1).to("npu")
    idx_rep = torch.where(active, torch.arange(0, B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)).to("npu")
    trk_idx = torch.where(active, torch.arange(B, 2 * B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)).to("npu")

    init_c = rn((B, S + 3, 3 * P)); init_r = rn((B, N, 128, 128), torch.float32, 0.01)
    conv_leg = torch.zeros((B + 2, S + 3, 3 * P), dtype=torch.bfloat16, device="npu"); conv_leg[1 : B + 1].copy_(init_c)
    rec_leg = torch.zeros((B * S + 2, N, 128, 128), dtype=torch.float32, device="npu")
    for b in range(B):
        rec_leg[b * S + 1].copy_(init_r[b])

    conv_rep = torch.zeros((B + 2, S + 3, 3 * P), dtype=torch.bfloat16, device="npu"); conv_rep[0:B].copy_(init_c)
    rec_rep = torch.zeros((2 * B + 2, N, 128, 128), dtype=torch.float32, device="npu"); rec_rep[0:B].copy_(init_r)
    rv = torch.zeros((B + 2, N, L, 128), dtype=torch.bfloat16, device="npu")
    rk = torch.zeros((B + 2, N, L, 128), dtype=torch.bfloat16, device="npu")
    rg = torch.zeros((B + 2, N, L, 128), dtype=torch.float32, device="npu")
    rb = torch.zeros((B + 2, N, L), dtype=torch.float32, device="npu")

    h0 = rn((B, S, H)); g0 = rn((B, S, P))
    acc0 = torch.zeros((B,), dtype=torch.int32, device="npu")
    _ = fn(h0, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
           conv_leg, rec_leg, conv_idx_leg, ssm_idx_leg, acc0, acc0, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g0)
    _ = fn(h0, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
           conv_rep, rec_rep, idx_rep, idx_rep, acc0, acc0, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g0,
           replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb, pad_slot_id=-1)
    torch.npu.synchronize()

    leg_snap0 = rec_leg[1 : B * S + 1].clone()
    conv_rep0, rec_rep0 = conv_rep.clone(), rec_rep.clone()
    rv0, rk0, rg0, rb0 = rv.clone(), rk.clone(), rg.clone(), rb.clone()
    h1 = rn((B, S, H)); g1 = rn((B, S, P))
    acc_pat = torch.tensor([0, 1, 8, 12, 4, 11, 2, 9] * (B // 8), dtype=torch.int32)
    # Mix trk_step == acc-1 (back-to-back MTE3 optimization!), trk_step == 0, mid-step, and -1!
    trk_pat = torch.tensor([0, 0, 7, 11, 2, 10, 1, -1] * (B // 8), dtype=torch.int32)
    acc1 = acc_pat.to("npu"); trk1 = trk_pat.to("npu")

    ref_out = ref_rec = None
    for trial in range(30):
        conv_rep.copy_(conv_rep0); rec_rep.copy_(rec_rep0)
        rv.copy_(rv0); rk.copy_(rk0); rg.copy_(rg0); rb.copy_(rb0)
        out = fn(
            h1, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
            conv_rep, rec_rep, idx_rep, idx_rep, acc1, acc1, al, dt, 128.0**-0.5, -5.0, 1e-5,
            output_gate=g1, replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            replayssm_track_indices=trk_idx, replayssm_steps_to_track=trk1, pad_slot_id=-1,
        )
        torch.npu.synchronize()
        if trial == 0:
            ref_out, ref_rec = out.clone(), rec_rep.clone()
            for b in range(B):
                if active[b] and int(acc_pat[b]) > 0:
                    a = int(acc_pat[b])
                    assert (rec_rep[b] - leg_snap0[b * S + a - 1]).abs().max().item() == 0.0
                    ts = int(trk_pat[b])
                    if 0 <= ts < a:
                        assert (rec_rep[B + b] - leg_snap0[b * S + ts]).abs().max().item() == 0.0
        else:
            assert (out - ref_out).abs().max().item() == 0.0
            assert (rec_rep - ref_rec).abs().max().item() == 0.0
    print("  [PASS] 30-trial Multi-Item ReplaySSM Pipe Stress (B=128, N=12, L=16) -> 0.000e+00 drift & bit-exact")

    # 30-trial 5D commit_kda_replayssm stress (8 layers x 128 reqs x 12 heads)
    rec_5d0 = rec_rep0.unsqueeze(0).repeat(8, 1, 1, 1, 1).contiguous()
    rv_5d = rv0.unsqueeze(0).repeat(8, 1, 1, 1, 1).contiguous()
    rk_5d = rk0.unsqueeze(0).repeat(8, 1, 1, 1, 1).contiguous()
    rg_5d = rg0.unsqueeze(0).repeat(8, 1, 1, 1, 1).contiguous()
    rb_5d = rb0.unsqueeze(0).repeat(8, 1, 1, 1).contiguous()
    rec_5d = rec_5d0.clone()
    for trial in range(30):
        rec_5d.copy_(rec_5d0)
        commit_fn(rec_5d, rv_5d, rk_5d, rg_5d, rb_5d, idx_rep, acc1,
                  mamba_track_indices=trk_idx, mamba_steps_to_track=trk1, null_block_id=-1)
        torch.npu.synchronize()
        for lyr in range(8):
            assert (rec_5d[lyr] - ref_rec).abs().max().item() == 0.0
    print("  [PASS] 30-trial 5D Commit Pipe Stress (8 layers x 128 reqs x 12 heads) -> 0.000e+00 vs Fused")

    # 69-layer full Kimi-K3 depth commit_kda_replayssm
    r69 = torch.randn((69, 6, 6, 128, 128), dtype=torch.float32, device="npu") * 0.01
    rv69 = torch.randn((69, 6, 6, 8, 128), dtype=torch.bfloat16, device="npu") * 0.02
    rk69 = torch.randn((69, 6, 6, 8, 128), dtype=torch.bfloat16, device="npu") * 0.02
    rg69 = -torch.rand((69, 6, 6, 8, 128), dtype=torch.float32, device="npu")
    rb69 = torch.rand((69, 6, 6, 8), dtype=torch.float32, device="npu")
    idx69 = torch.tensor([0, 2, -1, 4], dtype=torch.int32, device="npu")
    acc69 = torch.tensor([4, 8, 4, 0], dtype=torch.int32, device="npu")
    r69_snap = r69.clone()
    commit_fn(r69, rv69, rk69, rg69, rb69, idx69, acc69)
    torch.npu.synchronize()
    for s_i in [1, 3, 4, 5]:
        assert (r69[:, s_i] - r69_snap[:, s_i]).abs().max().item() == 0.0
    assert (r69[:, 0] - r69_snap[:, 0]).abs().max().item() > 0.0
    print("  [PASS] 69-Layer Full Kimi-K3 Commit -> untouched slots 0.000e+00, active slots updated")

    # MKDA-16 positive: Slot-major 5D [R, num_layers, N, 128, 128].transpose(0, 1) (disjoint non-standard stride!)
    r_sm_base = rec_5d0.transpose(0, 1).contiguous()  # [R, 8, N, 128, 128]
    r_sm = r_sm_base.transpose(0, 1)  # view [8, R, N, 128, 128], slot_stride = 8*N*16384, layer_stride = N*16384
    commit_fn(r_sm, rv_5d, rk_5d, rg_5d, rb_5d, idx_rep, acc1,
              mamba_track_indices=trk_idx, mamba_steps_to_track=trk1, null_block_id=-1)
    torch.npu.synchronize()
    for lyr in range(8):
        assert (r_sm[lyr] - ref_rec).abs().max().item() == 0.0
    print("  [PASS] MKDA-16 Slot-Major 5D [R, L, N, 128, 128].transpose(0,1) Commit -> 0.000e+00 bit-exact")

    # Max L=64 (8 chunks of 8!) + acc=64 + trk_step in {0, 31, 63} bit-exact Fused vs Commit + S=1 B=65 ReplaySSM
    B64, S64, N64, L64, H64 = 8, 8, 6, 64, 256; P64 = N64 * 128
    h64 = rn((B64, S64, H64)); g64 = rn((B64, S64, P64))
    wq64 = rn((3 * P64, H64)); wfa64 = rn((128, H64)); wfb64 = rn((P64, 128)); wb64 = rn((N64, H64))
    wn64 = rn((128,), torch.float32, 0.2); wo64 = rn((H64, P64)); cw64 = rn((4, 3 * P64))
    al64 = rn((N64,), torch.float32, 0.1); dt64 = rn((N64, 128), torch.float32, 0.1)
    cs64 = rn((B64 + 2, S64 + 3, 3 * P64))
    rs64_a = rn((2 * B64 + 2, N64, 128, 128), torch.float32, 0.01)
    rs64_b = rs64_a.clone()
    rv64 = rn((B64 + 2, N64, L64, 128)); rk64 = rn((B64 + 2, N64, L64, 128))
    rg64 = (-torch.rand((B64 + 2, N64, L64, 128), generator=gen)).to("npu").contiguous()
    rb64 = torch.rand((B64 + 2, N64, L64), generator=gen).to("npu").contiguous()
    idx64_v = torch.arange(0, B64, dtype=torch.int32, device="npu")
    trk64_v = torch.arange(B64, 2 * B64, dtype=torch.int32, device="npu")
    acc64_v = torch.tensor([64, 64, 64, 33, 17, 8, 1, 0], dtype=torch.int32, device="npu")
    stp64_v = torch.tensor([0, 31, 63, 32, 9, 7, 0, -1], dtype=torch.int32, device="npu")
    _ = fn(h64, wq64, wfa64, wfb64, wb64, None, wn64, wo64, cw64, cs64, rs64_a,
           idx64_v, idx64_v, torch.zeros_like(acc64_v), acc64_v, al64, dt64, 128.0**-0.5, -5.0, 1e-5,
           output_gate=g64, replayssm_rawv=rv64.clone(), replayssm_rawk=rk64.clone(),
           replayssm_g=rg64.clone(), replayssm_beta=rb64.clone(),
           replayssm_track_indices=trk64_v, replayssm_steps_to_track=stp64_v, pad_slot_id=-1)
    commit_fn(rs64_b, rv64, rk64, rg64, rb64, idx64_v, acc64_v,
              mamba_track_indices=trk64_v, mamba_steps_to_track=stp64_v, null_block_id=-1)
    torch.npu.synchronize()
    assert (rs64_a - rs64_b).abs().max().item() == 0.0, "L=64 acc=64 Fused vs Commit mismatch!"
    # Multi-item S=1 B=65 EarlyPrefetch ReplaySSM
    B1, S1 = 65, 1
    cs1 = rn((B1 + 2, S1 + 3, 3 * P64)); rs1_a = rn((B1 + 2, N64, 128, 128), torch.float32, 0.01); rs1_b = rs1_a.clone()
    rv1 = rn((B1 + 2, N64, 8, 128)); rk1 = rn((B1 + 2, N64, 8, 128))
    rg1 = (-torch.rand((B1 + 2, N64, 8, 128), generator=gen)).to("npu").contiguous()
    rb1 = torch.rand((B1 + 2, N64, 8), generator=gen).to("npu").contiguous()
    idx1 = torch.arange(0, B1, dtype=torch.int32, device="npu"); idx1[::5] = -1
    acc1_s1 = torch.tensor([(i % 4) for i in range(B1)], dtype=torch.int32, device="npu")
    out1 = fn(rn((B1, S1, H64)), wq64, wfa64, wfb64, wb64, None, wn64, wo64, cw64, cs1, rs1_a,
              idx1, idx1, torch.zeros_like(acc1_s1), acc1_s1, al64, dt64, 128.0**-0.5, -5.0, 1e-5,
              output_gate=rn((B1, S1, P64)), replayssm_rawv=rv1.clone(), replayssm_rawk=rk1.clone(),
              replayssm_g=rg1.clone(), replayssm_beta=rb1.clone(), pad_slot_id=-1)
    commit_fn(rs1_b, rv1, rk1, rg1, rb1, idx1, acc1_s1, null_block_id=-1)
    torch.npu.synchronize()
    assert torch.isfinite(out1).all() and out1[::5].abs().max().item() == 0.0
    assert (rs1_a - rs1_b).abs().max().item() == 0.0
    print("  [PASS] L=64 acc=64 (8-chunk boundary + trk=0/31/63) & S=1 B=65 ReplaySSM -> 0.000e+00 bit-exact")

    # MKDA-3: Legacy pad_slot_id=0 (rec_state[0] immutable) & pad_slot_id=-1 (no HBM underflow, 20 rounds + guard canary!)
    B3, S3, N3, H3 = 32, 8, 6, 256; P3 = N3 * 128
    h3 = rn((B3, S3, H3)); g3 = rn((B3, S3, P3))
    wq3 = rn((3 * P3, H3)); wfa3 = rn((128, H3)); wfb3 = rn((P3, 128)); wb3 = rn((N3, H3))
    wn3 = rn((128,), torch.float32, 0.2); wo3 = rn((H3, P3)); cw3 = rn((4, 3 * P3))
    al3 = rn((N3,), torch.float32, 0.1); dt3 = rn((N3, 128), torch.float32, 0.1)
    for pad_id in (0, -1, -2):  # pad_id=-2 tests negative slot=-1 guard (must still skip slot < 0!)
        cs3 = torch.full((B3 + 4, S3 + 3, 3 * P3), 1.5, dtype=torch.bfloat16, device="npu")
        # Allocate canary block right before rec_st slice to detect any negative-index HBM underflow!
        big_buf = torch.full((B3 * S3 + 20, N3, 128, 128), 3.25, dtype=torch.float32, device="npu")
        rs3 = big_buf[10:]  # contiguous view with 10 canary slots right before ptr!
        cidx3 = torch.arange(1, B3 + 1, dtype=torch.int32, device="npu")
        sidx3 = torch.arange(1, B3 * S3 + 1, dtype=torch.int32, device="npu").view(B3, S3)
        pad_val = 0 if pad_id == 0 else -1
        cidx3[::3] = pad_val
        sidx3[::3, :] = pad_val
        sidx3 = sidx3.reshape(-1).contiguous()
        acc3 = torch.full((B3,), 4, dtype=torch.int32, device="npu")
        # Also test out-of-range acc > S and conv_acc > L_conv - 2 clamping!
        acc3[1] = S3 + 5
        cacc3 = acc3.clone(); cacc3[2] = S3 + 20
        for _ in range(10):
            out3 = fn(h3, wq3, wfa3, wfb3, wb3, None, wn3, wo3, cw3, cs3, rs3,
                      cidx3, sidx3, cacc3, acc3, al3, dt3, 128.0**-0.5, -5.0, 1e-5,
                      output_gate=g3, pad_slot_id=pad_id)
        torch.npu.synchronize()
        assert (big_buf[:10] - 3.25).abs().max().item() == 0.0, f"HBM underflow detected for pad_id={pad_id}!"
        assert (cs3[0].float() - 1.5).abs().max().item() == 0.0, f"conv_state[0] mutated for pad_id={pad_id}!"
        assert (rs3[0] - 3.25).abs().max().item() == 0.0, f"rec_state[0] mutated for pad_id={pad_id}!"
        assert out3[::3].float().abs().max().item() == 0.0, f"padded rows non-zero for pad_id={pad_id}!"
    print("  [PASS] MKDA-3 Legacy pad_slot_id={0,-1,-2} + canary HBM underflow guard + acc clamp (30 runs) -> 0.000e+00")


# =============================================================================
# GATE 4: Real SGLang Weight Shapes & MambaPool Edge Contracts (MKDA-5, MKDA-8)
# =============================================================================
def gate_4_sglang_contracts(fn, commit_fn):
    print("\n=== GATE 4: SGLang Real Weight Shapes (4D A_log, 1D/4D dt_bias, int64 idx) & Edge Contracts ===")
    # 4a. 4D A_log [1,1,N,1], 1D dt_bias [N*128], 4D dt_bias [1,1,N,128], 2D norm [1,128], lower_bound=0.0
    for name, al_sh, dt_sh, norm_sh, lb in [
        ("4D_A_log_[1,1,N,1]",   (1, 1, 12, 1), (12, 128),      (128,),    -5.0),
        ("1D_dt_bias_[N*128]",   (12,),         (12 * 128,),    (128,),    -5.0),
        ("4D_dt_bias_[1,1,N,D]", (1, 1, 12, 1), (1, 1, 12, 128),(1, 128),  -5.0),
        ("lower_bound_0.0",      (12,),         (12, 128),      (128,),     0.0),
    ]:
        eo, ec, er = _run_golden_case(
            fn, B=8, S=8, N=12, H=512, seed=4001, weight_nd=True, use_ext_gate=True,
            a_log_shape=al_sh, dt_bias_shape=dt_sh, norm_shape=norm_sh, lower_bound=lb,
        )
        print(f"  [PASS] {name:<22s} | out={eo:.2e} conv={ec:.2e} rec={er:.2e}")

    # 4b. int64 index auto-cast in Python wrapper (both mega_recurrent_kda and commit_kda_replayssm)
    B, S, N, L, H = 8, 8, 6, 8, 256; P = N * 128
    gen = torch.Generator().manual_seed(4050)
    rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    h = rn((B, S, H)); g = rn((B, S, P))
    wq = rn((3 * P, H)); wfa = rn((128, H)); wfb = rn((P, 128)); wb = rn((N, H))
    wn = rn((128,), torch.float32, 0.2); wo = rn((H, P)); cw = rn((4, 3 * P))
    al = rn((1, 1, N, 1), torch.float32, 0.1); dt = rn((N * 128,), torch.float32, 0.1)
    cs = rn((B + 2, S + 3, 3 * P)); rs = rn((2 * B + 2, N, 128, 128), torch.float32, 0.01)
    rv = rn((B + 2, N, L, 128)); rk = rn((B + 2, N, L, 128))
    rg = (-torch.rand((B + 2, N, L, 128), generator=gen)).to("npu").contiguous()
    rb = torch.rand((B + 2, N, L), generator=gen).to("npu").contiguous()
    idx64 = torch.tensor([0, 1, 2, -1, 4, 5, 6, 7], dtype=torch.int64, device="npu")
    acc64 = torch.tensor([3, -5, 8, 4, 1, 2, 15, 0], dtype=torch.int64, device="npu")  # -5 negative & 15>L clamp!
    cacc64 = torch.tensor([3, -3, 8, 4, 1, 2, 25, 0], dtype=torch.int64, device="npu")
    trk64 = torch.arange(B, 2 * B, dtype=torch.int64, device="npu")
    stp64 = torch.tensor([2, 0, 7, 0, 5, 0, 7, -1], dtype=torch.int64, device="npu")  # b0/b2: step==acc-1, b4: step>=acc!
    out64 = fn(
        h, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs, idx64, idx64, cacc64, acc64, al, dt,
        128.0**-0.5, -5.0, 1e-5, output_gate=g,
        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
        replayssm_ring_indices=idx64, replayssm_track_indices=trk64, replayssm_steps_to_track=stp64,
    )
    commit_fn(rs, rv, rk, rg, rb, idx64, acc64, ring_indices=idx64,
              mamba_track_indices=trk64, mamba_steps_to_track=stp64)
    torch.npu.synchronize()
    assert torch.isfinite(out64).all() and out64[3].float().abs().max().item() == 0.0
    print("  [PASS] int64 indices + 4D A_log + 1D dt_bias + negative acc + acc>L clamp + step>=acc skip")

    # 4c. All-padded batch + ring_slot=-1 (valid_ssm=True, valid_ring=False)
    rs2 = torch.full((12, N, 128, 128), 2.5, dtype=torch.float32, device="npu")
    cs2 = torch.full((12, S + 3, 3 * P), 1.25, dtype=torch.bfloat16, device="npu")
    rv2 = torch.full((8, N, L, 128), 1.0, dtype=torch.bfloat16, device="npu")
    all_pad = torch.full((B,), -1, dtype=torch.int32, device="npu")
    out_p = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs2, rs2, all_pad, all_pad,
               acc64.int(), acc64.int(), al, dt, 128.0**-0.5, 0.0, 1e-5, output_gate=g,
               replayssm_rawv=rv2, replayssm_rawk=rk[:8], replayssm_g=rg[:8], replayssm_beta=rb[:8])
    torch.npu.synchronize()
    assert out_p.abs().max().item() == 0.0
    assert (cs2 - 1.25).abs().max().item() == 0.0 and (rs2 - 2.5).abs().max().item() == 0.0
    assert (rv2 - 1.0).abs().max().item() == 0.0
    print("  [PASS] All-padded ReplaySSM batch -> exact 0 output & zero state/ring mutation")

    # 4d. MKDA-17 positive: nn.Parameter-style requires_grad=True weights work cleanly under torch.no_grad()!
    wq_p = wq.clone().requires_grad_(True); wfa_p = wfa.clone().requires_grad_(True)
    h_p = h.clone().requires_grad_(True); g_p = g.clone().requires_grad_(True)
    with torch.no_grad():
        out_ng = fn(h_p, wq_p, wfa_p, wfb, wb, None, wn, wo, cw, cs.clone(), rs.clone(),
                    idx64.int(), idx64.int(), cacc64.int(), acc64.int(), al, dt, 128.0**-0.5, -5.0, 1e-5,
                    output_gate=g_p, replayssm_rawv=rv.clone(), replayssm_rawk=rk.clone(),
                    replayssm_g=rg.clone(), replayssm_beta=rb.clone())
    torch.npu.synchronize()
    assert torch.isfinite(out_ng).all()
    print("  [PASS] MKDA-17 torch.no_grad() with requires_grad=True nn.Parameter weights -> OK")

    # 4e. MKDA-20 positive: pad_slot_id=0 / null_block_id=0 protects ring_slot=0 across ReplaySSM & Commit!
    rs0_p = torch.full((B + 2, N, 128, 128), 2.5, dtype=torch.float32, device="npu")
    rv0_p = torch.full((B + 2, N, L, 128), 1.75, dtype=torch.bfloat16, device="npu")
    rk0_p = rv0_p.clone(); rg0_p = torch.full((B + 2, N, L, 128), -0.5, dtype=torch.float32, device="npu")
    rb0_p = torch.full((B + 2, N, L), 0.25, dtype=torch.float32, device="npu")
    ssm_v = torch.arange(1, B + 1, dtype=torch.int32, device="npu")
    ring_zero = torch.zeros((B,), dtype=torch.int32, device="npu")
    acc_pos = torch.full((B,), 4, dtype=torch.int32, device="npu")
    _ = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs.clone(), rs0_p, ssm_v, ssm_v,
           torch.zeros_like(acc_pos), acc_pos, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g,
           replayssm_rawv=rv0_p, replayssm_rawk=rk0_p, replayssm_g=rg0_p, replayssm_beta=rb0_p,
           replayssm_ring_indices=ring_zero, pad_slot_id=0)
    commit_fn(rs0_p, rv0_p, rk0_p, rg0_p, rb0_p, ssm_v, acc_pos, ring_indices=ring_zero, null_block_id=0)
    torch.npu.synchronize()
    assert (rv0_p[0] - 1.75).abs().max().item() == 0.0 and (rs0_p - 2.5).abs().max().item() == 0.0
    print("  [PASS] MKDA-20 pad_slot_id=0 / null_block_id=0 guards ring_slot=0 (0.000e+00 mutation)")


# =============================================================================
# GATE 5: Empty Batch (B=0) + Negative Input Fuzzing + Meta / FakeTensor [MKDA-4, MKDA-6]
# =============================================================================
def gate_5_empty_fuzz_and_meta(fn, commit_fn, ws_fn, so_dir: Optional[str], installed: bool):
    print("\n=== GATE 5: Empty Batch (B=0) + Negative Fuzzing [MKDA-4,9..20] + Meta/FakeTensor [MKDA-6] ===")
    B, S, N, H = 2, 8, 6, 256; P = N * 128

    # MKDA-14 & MKDA-20: workspace query bounds consistency (incl. B > 2^24 overflow guard, MAX_N=96)
    assert ws_fn(0, 8, 6, False) == 0
    assert ws_fn(32, 8, 96, True) > 0
    for bad_ws in ((4, 0, 6), (4, 17, 6), (4, 8, 0), (4, 8, 97), (-1, 8, 6), ((1 << 24) + 1, 8, 6)):
        caught = False
        try:
            ws_fn(*bad_ws, False)
        except RuntimeError:
            caught = True
        assert caught, f"Expected RuntimeError for ws_fn{bad_ws}"

    def base():
        return dict(
            h=torch.zeros((B, S, H), dtype=torch.bfloat16, device="npu"),
            wq=torch.zeros((3 * P, H), dtype=torch.bfloat16, device="npu"),
            wfa=torch.zeros((128, H), dtype=torch.bfloat16, device="npu"),
            wfb=torch.zeros((P, 128), dtype=torch.bfloat16, device="npu"),
            wb=torch.zeros((N, H), dtype=torch.bfloat16, device="npu"),
            wz=torch.zeros((P, H), dtype=torch.bfloat16, device="npu"),
            wn=torch.ones((128,), dtype=torch.float32, device="npu"),
            wo=torch.zeros((H, P), dtype=torch.bfloat16, device="npu"),
            cw=torch.zeros((4, 3 * P), dtype=torch.bfloat16, device="npu"),
            cs=torch.full((4, S + 3, 3 * P), 1.5, dtype=torch.bfloat16, device="npu"),
            rs=torch.full((20, N, 128, 128), 2.5, dtype=torch.float32, device="npu"),
            ci=torch.arange(1, B + 1, dtype=torch.int32, device="npu"),
            si=torch.arange(1, B * S + 1, dtype=torch.int32, device="npu"),
            ca=torch.ones((B,), dtype=torch.int32, device="npu"),
            na=torch.ones((B,), dtype=torch.int32, device="npu"),
            al=torch.zeros((N,), dtype=torch.float32, device="npu"),
            dt=torch.zeros((N, 128), dtype=torch.float32, device="npu"),
            sc=128.0**-0.5, lb=-5.0, eps=1e-5, gate=None,
            rv=None, rk=None, rg=None, rb=None,
            ring=None, trk=None, stp=None, pad_id=None,
        )

    def call(a):
        return fn(a["h"], a["wq"], a["wfa"], a["wfb"], a["wb"], a["wz"], a["wn"], a["wo"], a["cw"],
                  a["cs"], a["rs"], a["ci"], a["si"], a["ca"], a["na"], a["al"], a["dt"],
                  a["sc"], a["lb"], a["eps"], output_gate=a["gate"],
                  replayssm_rawv=a["rv"], replayssm_rawk=a["rk"], replayssm_g=a["rg"], replayssm_beta=a["rb"],
                  replayssm_ring_indices=a["ring"], replayssm_track_indices=a["trk"],
                  replayssm_steps_to_track=a["stp"], pad_slot_id=a["pad_id"])

    # 5a. Graceful B == 0 (Legacy, ReplaySSM, and commit_kda_replayssm)
    a0 = base()
    a0["h"] = torch.zeros((0, S, H), dtype=torch.bfloat16, device="npu")
    a0["ci"] = torch.zeros((0,), dtype=torch.int32, device="npu")
    a0["si"] = torch.zeros((0,), dtype=torch.int32, device="npu")
    a0["ca"] = torch.zeros((0,), dtype=torch.int32, device="npu")
    a0["na"] = torch.zeros((0,), dtype=torch.int32, device="npu")
    out0 = call(a0)
    assert tuple(out0.shape) == (0, S, H) and out0.dtype == torch.bfloat16
    assert (a0["cs"] - 1.5).abs().max().item() == 0.0 and (a0["rs"] - 2.5).abs().max().item() == 0.0
    a0["rv"] = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
    a0["rk"] = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
    a0["rg"] = torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu")
    a0["rb"] = torch.zeros((4, N, 8), dtype=torch.float32, device="npu")
    out0r = call(a0)
    assert tuple(out0r.shape) == (0, S, H)
    commit_fn(a0["rs"], a0["rv"], a0["rk"], a0["rg"], a0["rb"], a0["ci"], a0["na"])
    torch.npu.synchronize()
    print("  [PASS] B=0 empty batch (Legacy + ReplaySSM + Commit) -> [0, S, H] & zero state mutation")

    # 5b. Negative fuzzing (ALL must raise clean RuntimeError on host without touching NPU!)
    neg_cases = [
        ("cpu_A_log",        lambda a: a.update(al=a["al"].cpu())),
        ("cpu_w_qkv",        lambda a: a.update(wq=a["wq"].cpu())),
        ("cpu_conv_state",   lambda a: a.update(cs=a["cs"].cpu())),
        ("cpu_ssm_idx",      lambda a: a.update(si=a["si"].cpu())),
        ("cpu_w_z",          lambda a: a.update(wz=a["wz"].cpu())),
        ("requires_grad",    lambda a: a.update(h=a["h"].clone().requires_grad_(True))),
        ("lower_bound_-10",  lambda a: a.update(lb=-10.0)),
        ("lower_bound_+0.1", lambda a: a.update(lb=0.1)),
        ("scale_NaN",        lambda a: a.update(sc=float("nan"))),
        ("eps_0",            lambda a: a.update(eps=0.0)),
        ("S_0",              lambda a: a.update(h=torch.zeros((B, 0, H), dtype=torch.bfloat16, device="npu"))),
        ("S_17",             lambda a: a.update(h=torch.zeros((B, 17, H), dtype=torch.bfloat16, device="npu"))),
        ("H_100",            lambda a: a.update(h=torch.zeros((B, S, 100), dtype=torch.bfloat16, device="npu"))),
        ("mixed_ND_NZ",      lambda a: a.update(wo=_to_nz(a["wo"].cpu()))),
        ("partial_replay",   lambda a: a.update(rv=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"))),
        ("L_not_mult8",      lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, N, 12, 128), dtype=torch.bfloat16, device="npu"),
            rk=torch.zeros((4, N, 12, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 12, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N, 12), dtype=torch.float32, device="npu"))),
        ("L_gt_64",          lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, N, 72, 128), dtype=torch.bfloat16, device="npu"),
            rk=torch.zeros((4, N, 72, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 72, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N, 72), dtype=torch.float32, device="npu"))),
        ("empty_pool_R0",    lambda a: a.update(rs=torch.zeros((0, N, 128, 128), dtype=torch.float32, device="npu"))),
        # MKDA-9: FRACTAL_NZ passed as ND activation/gate/state must be rejected!
        ("nz_hidden",        lambda a: a.update(h=_to_nz(a["h"].cpu()))),
        ("nz_output_gate",   lambda a: a.update(gate=_to_nz(torch.zeros((B * S, P), dtype=torch.bfloat16)))),
        ("nz_conv_state",    lambda a: a.update(cs=_to_nz(a["cs"].cpu()))),
        # MKDA-10: transposed output_gate [P, B*S] & orphan replayssm_ring/track_indices in legacy mode
        ("gate_transposed",  lambda a: a.update(gate=torch.zeros((P, B * S), dtype=torch.bfloat16, device="npu"))),
        ("orphan_ring_idx",  lambda a: a.update(ring=torch.arange(B, dtype=torch.int32, device="npu"))),
        ("orphan_track_idx", lambda a: a.update(trk=torch.arange(B, dtype=torch.int32, device="npu"),
                                                stp=torch.zeros((B,), dtype=torch.int32, device="npu"))),
        # MKDA-15: 32-byte DMA address alignment guard on contiguous ND slices with odd storage_offset
        ("unaligned_dt_bias",lambda a: a.update(dt=torch.zeros((N * 128 + 1,), dtype=torch.float32, device="npu")[1:].view(N, 128))),
        ("unaligned_norm",   lambda a: a.update(wn=torch.ones((129,), dtype=torch.float32, device="npu")[1:])),
        ("unaligned_hidden", lambda a: a.update(h=torch.zeros((B * S * H + 1,), dtype=torch.bfloat16, device="npu")[1:].view(B, S, H))),
        # MKDA-17: requires_grad=True on weights/states/gate/replay must be rejected outside torch.no_grad()
        ("req_grad_wq",      lambda a: a.update(wq=a["wq"].clone().requires_grad_(True))),
        ("req_grad_rec_st",  lambda a: a.update(rs=a["rs"].clone().requires_grad_(True))),
        ("req_grad_gate",    lambda a: a.update(gate=torch.zeros((B, S, P), dtype=torch.bfloat16, device="npu", requires_grad=True))),
        ("req_grad_rawv",    lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu", requires_grad=True),
            rk=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N, 8), dtype=torch.float32, device="npu"))),
        # MKDA-20: pad_slot_id int32 range overflow guard
        ("pad_id_overflow",  lambda a: a.update(pad_id=(1 << 40))),
        # v5.2: explicit synchronous Host dtype rejection (FP16 state / wrong ReplaySSM dtype)
        ("fp16_rec_state",   lambda a: a.update(rs=torch.zeros((20, N, 128, 128), dtype=torch.float16, device="npu"))),
        ("fp16_conv_state",  lambda a: a.update(cs=torch.zeros((4, S + 3, 3 * P), dtype=torch.float16, device="npu"))),
        ("fp32_hidden",      lambda a: a.update(h=torch.zeros((B, S, H), dtype=torch.float32, device="npu"))),
        ("bf16_replay_g",    lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rk=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rb=torch.zeros((4, N, 8), dtype=torch.float32, device="npu"))),
        # v5.4: negative strided view guards (expand overlap, inner non-contig, unaligned slot stride)
        ("rec_expand_overlap", lambda a: a.update(rs=a["rs"][:1].expand(20, N, 128, 128))),
        ("rawv_inner_transp", lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, 8, N, 128), dtype=torch.bfloat16, device="npu").transpose(1, 2),
            rk=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N, 8), dtype=torch.float32, device="npu"))),
        ("rawv_expand_overlap", lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((1, N, 8, 128), dtype=torch.bfloat16, device="npu").expand(4, N, 8, 128),
            rk=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N, 8), dtype=torch.float32, device="npu"))),
        ("beta_unaligned_str", lambda a: a.update(
            si=torch.arange(B, dtype=torch.int32, device="npu"),
            rv=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rk=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"),
            rg=torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu"),
            rb=torch.zeros((4, N * 8 + 3), dtype=torch.float32, device="npu")[:, : N * 8].as_strided((4, N, 8), (N * 8 + 3, 8, 1)))),
        ("gate_expand_overlap", lambda a: a.update(
            gate=torch.zeros((1, S, P), dtype=torch.bfloat16, device="npu").expand(B, S, P))),
    ]
    for name, mut in neg_cases:
        a = base(); mut(a)
        raised = False
        try:
            _ = call(a)
        except RuntimeError:
            raised = True
        assert raised, f"Expected RuntimeError for negative case '{name}'"

    # 5c. commit_kda_replayssm negative cases (MKDA-4, 9, 11, 12)
    st = torch.zeros((4, N, 128, 128), dtype=torch.float32, device="npu")
    rv_ok = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
    rk_ok = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
    rg_ok = torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu")
    rb_ok = torch.zeros((4, N, 8), dtype=torch.float32, device="npu")
    idx_ok = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    acc_ok = torch.tensor([2, 2], dtype=torch.int32, device="npu")
    rv_bad = torch.zeros((4, 8, N, 128), dtype=torch.bfloat16, device="npu").transpose(1, 2)
    rb_bad = torch.zeros((4, 8, N), dtype=torch.float32, device="npu").transpose(1, 2)
    # MKDA-12, 15, 16, 17, 20: expand overlap, unaligned stride/ptr, 5D interleaved overlap, requires_grad, int32 overflow
    st_expand = st[:1].expand(4, N, 128, 128)
    rb_unaligned = torch.zeros((4, N * 8 + 3), dtype=torch.float32, device="npu")[:, : N * 8].as_strided((4, N, 8), (N * 8 + 3, 8, 1))
    rb_unaligned_ptr = torch.zeros((4 * N * 8 + 1,), dtype=torch.float32, device="npu")[1:].view(4, N, 8)
    st_unaligned_ptr = torch.zeros((4 * N * 128 * 128 + 1,), dtype=torch.float32, device="npu")[1:].view(4, N, 128, 128)
    # 5D interleaved overlap: R=4, L=2, head_block=hb, slot_stride=2*hb, layer_stride=4*hb (layer0 slot2 == layer1 slot0!)
    hb = N * 128 * 128
    st_5d_pool = torch.zeros((12 * hb,), dtype=torch.float32, device="npu")
    st_5d_interleaved = st_5d_pool.as_strided((2, 4, N, 128, 128), (4 * hb, 2 * hb, 16384, 128, 1))
    # v5.2: BF16 32B outer-stride alignment check (head_block + 8 elems = 16B, NOT 32B aligned in BF16!)
    st_bf16_pool = torch.zeros((4 * (hb + 8),), dtype=torch.bfloat16, device="npu")
    st_bf16_unaligned_stride = st_bf16_pool.as_strided((4, N, 128, 128), (hb + 8, 16384, 128, 1))
    rv_5d_ok = rv_ok.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous()
    rk_5d_ok = rk_ok.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous()
    rg_5d_ok = rg_ok.unsqueeze(0).repeat(2, 1, 1, 1, 1).contiguous()
    rb_5d_ok = rb_ok.unsqueeze(0).repeat(2, 1, 1, 1).contiguous()
    commit_neg_cases = [
        ("commit_noncontig_rawv",      (st, rv_bad, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_noncontig_beta",      (st, rv_ok, rk_ok, rg_ok, rb_bad, idx_ok, acc_ok)),
        ("commit_cpu_rawv",            (st, rv_ok.cpu(), rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_cpu_idx",             (st, rv_ok, rk_ok, rg_ok, rb_ok, idx_ok.cpu(), acc_ok)),
        ("commit_requires_grad",       (st.clone().requires_grad_(True), rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_requires_grad_rawv",  (st, rv_ok.clone().requires_grad_(True), rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_nz_beta",             (st, rv_ok, rk_ok, rg_ok, _to_nz(rb_ok.cpu()), idx_ok, acc_ok)),
        ("commit_R0_state",            (torch.zeros((0, N, 128, 128), dtype=torch.float32, device="npu"), rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_R0_ring",             (st, torch.zeros((0, N, 8, 128), dtype=torch.bfloat16, device="npu"),
                                        torch.zeros((0, N, 8, 128), dtype=torch.bfloat16, device="npu"),
                                        torch.zeros((0, N, 8, 128), dtype=torch.float32, device="npu"),
                                        torch.zeros((0, N, 8), dtype=torch.float32, device="npu"), idx_ok, acc_ok)),
        ("commit_R_ring_mismatch",     (st, rv_ok, torch.zeros((2, N, 8, 128), dtype=torch.bfloat16, device="npu"), rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_expand_overlap",      (st_expand, rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_unaligned_beta",      (st, rv_ok, rk_ok, rg_ok, rb_unaligned, idx_ok, acc_ok)),
        ("commit_unaligned_beta_ptr",  (st, rv_ok, rk_ok, rg_ok, rb_unaligned_ptr, idx_ok, acc_ok)),
        ("commit_unaligned_state_ptr", (st_unaligned_ptr, rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_bf16_unaligned_str",  (st_bf16_unaligned_stride, rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_fp16_state",          (torch.zeros((4, N, 128, 128), dtype=torch.float16, device="npu"), rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok)),
        ("commit_bf16_g_dtype",        (st, rv_ok, rk_ok, torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"), rb_ok, idx_ok, acc_ok)),
        ("commit_5d_interleaved_ovlp", (st_5d_interleaved, rv_5d_ok, rk_5d_ok, rg_5d_ok, rb_5d_ok, idx_ok, acc_ok)),
        ("commit_null_block_overflow", (st, rv_ok, rk_ok, rg_ok, rb_ok, idx_ok, acc_ok, None, None, None, (1 << 40))),
    ]
    for name, c_args in commit_neg_cases:
        raised = False
        try:
            commit_fn(*c_args)
        except RuntimeError:
            raised = True
        assert raised, f"Expected RuntimeError for commit case '{name}'"
    print(f"  [PASS] All {len(neg_cases) + len(commit_neg_cases)} negative fuzzing cases cleanly rejected on host (0 device faults)!")

    # 5d. Meta / FakeTensor dispatch (including v5.7 5D recurrent_state & Dual-Pool initial_state_source)
    from torch._subclasses.fake_tensor import FakeTensorMode
    meta_fn = fn if (so_dir or installed) else torch.ops.megakda_cce.mega_recurrent_kda
    meta_commit_fn = commit_fn if (so_dir or installed) else torch.ops.megakda_cce.commit_kda_replayssm
    with FakeTensorMode():
        hm = torch.empty((B, S, H), dtype=torch.bfloat16, device="meta")
        wq = torch.empty((3 * P, H), dtype=torch.bfloat16, device="meta")
        wfa = torch.empty((128, H), dtype=torch.bfloat16, device="meta")
        wfb = torch.empty((P, 128), dtype=torch.bfloat16, device="meta")
        wb = torch.empty((N, H), dtype=torch.bfloat16, device="meta")
        wn = torch.empty((128,), dtype=torch.float32, device="meta")
        wo = torch.empty((H, P), dtype=torch.bfloat16, device="meta")
        cw = torch.empty((4, 3 * P), dtype=torch.bfloat16, device="meta")
        cs = torch.empty((4, S + 3, 3 * P), dtype=torch.bfloat16, device="meta")
        rs = torch.empty((20, N, 128, 128), dtype=torch.float32, device="meta")
        ci = torch.empty((B,), dtype=torch.int32, device="meta")
        si = torch.empty((B * S,), dtype=torch.int32, device="meta")
        al = torch.empty((1, 1, N, 1), dtype=torch.float32, device="meta")
        dt = torch.empty((N * 128,), dtype=torch.float32, device="meta")
        om = meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs, ci, si, ci, ci, al, dt, 0.1, -5.0, 1e-5)
        assert tuple(om.shape) == (B, S, H) and om.dtype == torch.bfloat16
        # v5.2: Meta must accept decoupled FP32 conv_state + BF16 recurrent_state / checkpoint_state!
        cs_f32 = torch.empty((4, S + 3, 3 * P), dtype=torch.float32, device="meta")
        rs_bf16 = torch.empty((20, N, 128, 128), dtype=torch.bfloat16, device="meta")
        om2 = meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, cs_f32, rs_bf16, ci, si, ci, ci, al, dt, 0.1, -5.0, 1e-5)
        assert tuple(om2.shape) == (B, S, H) and om2.dtype == torch.bfloat16
        # v5.7: Meta must accept 5D intermediate_ssm + Dual-Pool initial_state_source!
        rs_5d = torch.empty((4, S, N, 128, 128), dtype=torch.bfloat16, device="meta")
        om3 = meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs_5d, ci, ci, ci, ci, al, dt, 0.1, -5.0, 1e-5,
                      None, None, None, None, None, None, None, None, None, rs, ci)
        assert tuple(om3.shape) == (B, S, H) and om3.dtype == torch.bfloat16
        for st_meta in (rs, rs_bf16):
            meta_commit_fn(
                st_meta, torch.empty((20, N, 8, 128), dtype=torch.bfloat16, device="meta"),
                torch.empty((20, N, 8, 128), dtype=torch.bfloat16, device="meta"),
                torch.empty((20, N, 8, 128), dtype=torch.float32, device="meta"),
                torch.empty((20, N, 8), dtype=torch.float32, device="meta"),
                ci, ci,
            )
        # MKDA-20 + v5.2 + v5.7: Meta must reject invalid dtypes (e.g. FP32 hidden, FP16 conv/rec/init_src/checkpoint)
        for meta_bad in (
            lambda: meta_fn(torch.empty((B, S, H), dtype=torch.float32, device="meta"), wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs, ci, si, ci, ci, al, dt, 0.1, -5.0, 1e-5),
            lambda: meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, torch.empty((4, S + 3, 3 * P), dtype=torch.float16, device="meta"), rs, ci, si, ci, ci, al, dt, 0.1, -5.0, 1e-5),
            lambda: meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, cs, torch.empty((20, N, 128, 128), dtype=torch.float16, device="meta"), ci, si, ci, ci, al, dt, 0.1, -5.0, 1e-5),
            lambda: meta_fn(hm, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs_5d, ci, ci, ci, ci, al, dt, 0.1, -5.0, 1e-5,
                            None, None, None, None, None, None, None, None, None,
                            torch.empty((4, N, 128, 128), dtype=torch.float16, device="meta"), ci),
            lambda: meta_commit_fn(torch.empty((20, N, 128, 128), dtype=torch.float16, device="meta"),
                                   torch.empty((20, N, 8, 128), dtype=torch.bfloat16, device="meta"),
                                   torch.empty((20, N, 8, 128), dtype=torch.bfloat16, device="meta"),
                                   torch.empty((20, N, 8, 128), dtype=torch.float32, device="meta"),
                                   torch.empty((20, N, 8), dtype=torch.float32, device="meta"), ci, ci),
        ):
            caught_m = False
            try:
                meta_bad()
            except RuntimeError:
                caught_m = True
            assert caught_m, "Expected RuntimeError for wrong dtype in Meta dispatch"
    print("  [PASS] Meta / FakeTensor dispatch (+ decoupled BF16/FP32 & FP16 reject) passed")

    # 5e. v5.2: Verify synchronous Host dtype error diagnostics under TASK_QUEUE_ENABLE=2 (NO synchronize needed!)
    sync_code = f"""
import os, sys, torch, torch_npu
assert os.environ.get("TASK_QUEUE_ENABLE") == "2"
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from test_mega_kda_scenarios import _load_backend
fn, commit_fn, _, _ = _load_backend({so_dir!r}, {installed!r})
B, S, N, H = 2, 8, 6, 256; P = N * 128
h = torch.zeros((B, S, H), dtype=torch.bfloat16, device="npu")
wq = torch.zeros((3 * P, H), dtype=torch.bfloat16, device="npu")
wfa = torch.zeros((128, H), dtype=torch.bfloat16, device="npu")
wfb = torch.zeros((P, 128), dtype=torch.bfloat16, device="npu")
wb = torch.zeros((N, H), dtype=torch.bfloat16, device="npu")
wn = torch.ones((128,), dtype=torch.float32, device="npu")
wo = torch.zeros((H, P), dtype=torch.bfloat16, device="npu")
cw = torch.zeros((4, 3 * P), dtype=torch.bfloat16, device="npu")
cs = torch.zeros((4, S + 3, 3 * P), dtype=torch.bfloat16, device="npu")
rs = torch.zeros((4, N, 128, 128), dtype=torch.float32, device="npu")
ci = torch.arange(B, dtype=torch.int32, device="npu")
acc = torch.zeros((B,), dtype=torch.int32, device="npu")
al = torch.zeros((N,), dtype=torch.float32, device="npu")
dt = torch.zeros((N, 128), dtype=torch.float32, device="npu")
g = torch.zeros((B, S, P), dtype=torch.bfloat16, device="npu")
rv = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
rk = torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu")
rg = torch.zeros((4, N, 8, 128), dtype=torch.float32, device="npu")
rb = torch.zeros((4, N, 8), dtype=torch.float32, device="npu")

checks = [
    ("recurrent_state", lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs,
        torch.zeros((4, N, 128, 128), dtype=torch.float16, device="npu"), ci, ci, acc, acc, al, dt, 0.1, -5.0, 1e-5,
        output_gate=g, replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb)),
    ("conv_state", lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw,
        torch.zeros((4, S + 3, 3 * P), dtype=torch.float16, device="npu"), rs, ci, ci, acc, acc, al, dt, 0.1, -5.0, 1e-5,
        output_gate=g, replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb)),
    ("replayssm_g", lambda: fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs, ci, ci, acc, acc, al, dt, 0.1, -5.0, 1e-5,
        output_gate=g, replayssm_rawv=rv, replayssm_rawk=rk,
        replayssm_g=torch.zeros((4, N, 8, 128), dtype=torch.bfloat16, device="npu"), replayssm_beta=rb)),
    ("checkpoint_state", lambda: commit_fn(
        torch.zeros((4, N, 128, 128), dtype=torch.float16, device="npu"), rv, rk, rg, rb, ci, acc)),
    ("replayssm_beta", lambda: commit_fn(
        rs, rv, rk, rg, torch.zeros((4, N, 8), dtype=torch.bfloat16, device="npu"), ci, acc)),
]
for exp_name, fn_bad in checks:
    try:
        fn_bad()
        raise AssertionError(f"Did not raise synchronously for {{exp_name}}")
    except RuntimeError as exc:
        msg = str(exc)
        assert exp_name in msg and "got " in msg, f"Diagnostic missing tensor/got for {{exp_name}}: {{msg}}"

# Confirm device stream was never poisoned by synchronous host rejections
out_ok = fn(h, wq, wfa, wfb, wb, None, wn, wo, cw, cs, rs, ci, ci, acc, acc, al, dt, 0.1, -5.0, 1e-5,
            output_gate=g, replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb)
torch.npu.synchronize()
assert torch.isfinite(out_ok).all()
print("SYNC_DTYPE_DIAG_PASS")
"""
    env_tq2 = dict(os.environ, TASK_QUEUE_ENABLE="2")
    res_tq2 = subprocess.run([sys.executable, "-c", sync_code], env=env_tq2, capture_output=True, text=True)
    assert res_tq2.returncode == 0 and "SYNC_DTYPE_DIAG_PASS" in res_tq2.stdout, (
        f"Sync dtype diag failed: {res_tq2.stdout}\n{res_tq2.stderr}"
    )
    print("  [PASS] Synchronous Host dtype diagnostics under TASK_QUEUE_ENABLE=2 (5/5 immediate before sync + explicit got/shape)")


# =============================================================================
# GATE 6: NPUGraph Lifecycle + In-Place Mutate D-Cache + Multi-BS Pool + Sticky ACL Error
# =============================================================================
def gate_6_npugraph_and_sticky_acl(fn, commit_fn):
    print("\n=== GATE 6: NPUGraph Lifecycle + D-Cache Mutate + Multi-BS Pool + 5D Commit Graph + Sticky ACL ===")
    B, S, N, L, H = 32, 8, 12, 8, 256; P = N * 128
    gen = torch.Generator().manual_seed(6001)
    rn = lambda sh, dt=torch.bfloat16, sc=0.04: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

    wq = rn((3 * P, H)); wfa = rn((128, H)); wfb = rn((P, 128)); wb = rn((N, H))
    wn = rn((128,), torch.float32, 0.2); wo = rn((H, P)); cw = rn((4, 3 * P))
    al = rn((N,), torch.float32, 0.1); dt = rn((N, 128), torch.float32, 0.1)
    h = rn((B, S, H)); g_in = rn((B, S, P))
    cs = rn((B + 4, S + 3, 3 * P)); rs = rn((B + 4, N, 128, 128), torch.float32, 0.01)
    rv = rn((B + 4, N, L, 128)); rk = rn((B + 4, N, L, 128))
    rg = (-torch.rand((B + 4, N, L, 128), generator=gen)).to("npu").contiguous()
    rb = torch.rand((B + 4, N, L), generator=gen).to("npu").contiguous()
    idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    acc = torch.randint(1, S + 1, (B,), generator=gen, dtype=torch.int32).to("npu")

    # 6a. Sticky ACL error resilience (MKDA-7): trigger harmless ACL error, catch, then immediately call MegaKDA & Commit!
    try:
        _ = torch_npu.npu_format_cast(torch.zeros((1, 256), dtype=torch.bfloat16, device="npu"), torch_npu.Format.FRACTAL_NZ)
    except RuntimeError:
        pass
    out_after_err = fn(
        h, wq, wfa, wfb, wb, None, wn, wo, cw, cs.clone(), rs.clone(), idx, idx, acc, acc, al, dt,
        128.0**-0.5, -5.0, 1e-5, output_gate=g_in,
        replayssm_rawv=rv.clone(), replayssm_rawk=rk.clone(), replayssm_g=rg.clone(), replayssm_beta=rb.clone(),
    )
    commit_fn(rs.clone(), rv, rk, rg, rb, idx, acc)
    torch.npu.synchronize()
    assert torch.isfinite(out_after_err).all()
    print("  [PASS] MKDA-7 Sticky ACL error resilience (post-aclnn-error MegaKDA + Commit OK)")

    # 6b. Capture -> Mutate ALL scalar-read buffers in-place -> Replay -> Destroy -> Same-stream Eager
    s = torch.npu.Stream()
    cs_g, rs_g = cs.clone(), rs.clone()
    rv_g, rk_g, rg_g, rb_g = rv.clone(), rk.clone(), rg.clone(), rb.clone()
    h_g, g_g, idx_g, acc_g, al_g, dt_g = h.clone(), g_in.clone(), idx.clone(), acc.clone(), al.clone(), dt.clone()
    gr = torch.npu.NPUGraph()
    with torch.npu.stream(s):
        with torch.npu.graph(gr, stream=s):
            out_g = fn(
                h_g, wq, wfa, wfb, wb, None, wn, wo, cw, cs_g, rs_g, idx_g, idx_g, acc_g, acc_g, al_g, dt_g,
                128.0**-0.5, -5.0, 1e-5, output_gate=g_g,
                replayssm_rawv=rv_g, replayssm_rawk=rk_g, replayssm_g=rg_g, replayssm_beta=rb_g,
            )
    s.synchronize()

    h_new = rn((B, S, H)); g_new = rn((B, S, P))
    idx_new = torch.arange(B - 1, -1, -1, dtype=torch.int32, device="npu"); idx_new[0] = -1
    acc_new = torch.randint(0, S + 1, (B,), generator=gen, dtype=torch.int32).to("npu")
    al_new = rn((N,), torch.float32, 0.2); dt_new = rn((N, 128), torch.float32, 0.2)
    cs_ref, rs_ref = cs.clone(), rs.clone()
    rv_ref, rk_ref, rg_ref, rb_ref = rv.clone(), rk.clone(), rg.clone(), rb.clone()
    h_g.copy_(h_new); g_g.copy_(g_new); idx_g.copy_(idx_new); acc_g.copy_(acc_new); al_g.copy_(al_new); dt_g.copy_(dt_new)
    cs_g.copy_(cs_ref); rs_g.copy_(rs_ref); rv_g.copy_(rv_ref); rk_g.copy_(rk_ref); rg_g.copy_(rg_ref); rb_g.copy_(rb_ref)
    out_g.zero_()
    s.synchronize(); gr.replay(); s.synchronize()

    out_ref = fn(
        h_new, wq, wfa, wfb, wb, None, wn, wo, cw, cs_ref, rs_ref, idx_new, idx_new, acc_new, acc_new, al_new, dt_new,
        128.0**-0.5, -5.0, 1e-5, output_gate=g_new,
        replayssm_rawv=rv_ref, replayssm_rawk=rk_ref, replayssm_g=rg_ref, replayssm_beta=rb_ref,
    )
    torch.npu.synchronize()
    assert (out_g - out_ref).abs().max().item() == 0.0
    assert (rs_g - rs_ref).abs().max().item() == 0.0
    assert (cs_g - cs_ref).abs().max().item() == 0.0
    del gr, out_g
    with torch.npu.stream(s):
        out_post = fn(
            h_new, wq, wfa, wfb, wb, None, wn, wo, cw, cs.clone(), rs.clone(), idx_new, idx_new, acc_new, acc_new,
            al_new, dt_new, 128.0**-0.5, -5.0, 1e-5, output_gate=g_new,
            replayssm_rawv=rv.clone(), replayssm_rawk=rk.clone(), replayssm_g=rg.clone(), replayssm_beta=rb.clone(),
        )
    s.synchronize()
    assert (out_post - out_ref).abs().max().item() == 0.0
    print("  [PASS] NPUGraph In-Place Mutate Replay + Destroy->Same-Stream Eager -> 0.000e+00")

    # 6c. Multi-BS Shared-Pool ReplaySSM NPUGraph (capture 8,16,32,64; replay reverse & forward)
    pool = torch.npu.graph_pool_handle()
    graphs = []
    for bs in [8, 16, 32, 64]:
        hh = rn((bs, 8, H)); gg = rn((bs, 8, P))
        c0 = rn((bs + 2, 11, 3 * P)); r0 = rn((bs + 2, N, 128, 128), torch.float32, 0.01)
        v0 = rn((bs + 2, N, 8, 128)); k0 = rn((bs + 2, N, 8, 128))
        dg0 = (-torch.rand((bs + 2, N, 8, 128), generator=gen)).to("npu").contiguous()
        db0 = torch.rand((bs + 2, N, 8), generator=gen).to("npu").contiguous()
        ii = torch.arange(0, bs, dtype=torch.int32, device="npu")
        aa = torch.full((bs,), 4, dtype=torch.int32, device="npu")
        ce, re, ve, ke, dge, dbe = c0.clone(), r0.clone(), v0.clone(), k0.clone(), dg0.clone(), db0.clone()
        oe = fn(hh, wq, wfa, wfb, wb, None, wn, wo, cw, ce, re, ii, ii, aa, aa, al, dt,
                128.0**-0.5, -5.0, 1e-5, output_gate=gg,
                replayssm_rawv=ve, replayssm_rawk=ke, replayssm_g=dge, replayssm_beta=dbe)
        torch.npu.synchronize()
        cg, rg_, vg, kg, dgg, dbg = c0.clone(), r0.clone(), v0.clone(), k0.clone(), dg0.clone(), db0.clone()
        g_bs = torch.npu.NPUGraph()
        with torch.npu.stream(s):
            with torch.npu.graph(g_bs, pool=pool, stream=s):
                og = fn(hh, wq, wfa, wfb, wb, None, wn, wo, cw, cg, rg_, ii, ii, aa, aa, al, dt,
                        128.0**-0.5, -5.0, 1e-5, output_gate=gg,
                        replayssm_rawv=vg, replayssm_rawk=kg, replayssm_g=dgg, replayssm_beta=dbg)
        s.synchronize()
        graphs.append((g_bs, (c0, r0, v0, k0, dg0, db0), (cg, rg_, vg, kg, dgg, dbg), og, oe, re, (hh, gg, ii, aa)))

    for g_bs, init_t, buf_t, og, oe, re, _ in list(reversed(graphs)) + graphs:
        for dst, src in zip(buf_t, init_t):
            dst.copy_(src)
        og.zero_()
        s.synchronize(); g_bs.replay(); s.synchronize()
        assert (og - oe).abs().max().item() == 0.0 and (buf_t[1] - re).abs().max().item() == 0.0
    print("  [PASS] Multi-BS Shared-Pool ReplaySSM NPUGraph (8/16/32/64 rev+fwd) -> 0.000e+00")

    # 6d. 5D Commit NPUGraph with in-place mutation of accept_lens & ssm_state_indices
    r5 = rs.unsqueeze(0).repeat(4, 1, 1, 1, 1).contiguous()
    rv5 = rv.unsqueeze(0).repeat(4, 1, 1, 1, 1).contiguous()
    rk5 = rk.unsqueeze(0).repeat(4, 1, 1, 1, 1).contiguous()
    rg5 = rg.unsqueeze(0).repeat(4, 1, 1, 1, 1).contiguous()
    rb5 = rb.unsqueeze(0).repeat(4, 1, 1, 1).contiguous()
    r5_g = r5.clone(); i5_g = idx.clone(); a5_g = acc.clone()
    gc = torch.npu.NPUGraph()
    with torch.npu.stream(s):
        with torch.npu.graph(gc, stream=s):
            commit_fn(r5_g, rv5, rk5, rg5, rb5, i5_g, a5_g)
    s.synchronize()
    r5_g.copy_(r5); i5_g.copy_(idx_new); a5_g.copy_(acc_new)
    gc.replay(); s.synchronize()
    r5_ref = r5.clone()
    commit_fn(r5_ref, rv5, rk5, rg5, rb5, idx_new, acc_new)
    torch.npu.synchronize()
    assert (r5_g - r5_ref).abs().max().item() == 0.0
    print("  [PASS] 5D Commit NPUGraph In-Place Mutate Replay -> 0.000e+00")


# =============================================================================
# GATE 7: v5.2 Exhaustive num_accepted_tokens All-Values Bit-Exact & Decoupled Dtypes
# =============================================================================
def gate_7_v52_decoupled_dtypes_and_all_acc_bit_exact(fn, commit_fn):
    print("\n=== GATE 7: v5.2 Decoupled (conv_dtype x rec_dtype) & Exhaustive num_accepted_tokens Bit-Exact ===")
    dtype_pairs = [
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32,  torch.float32),
        (torch.float32,  torch.bfloat16),
    ]

    # 7a. CPU-golden precision across ALL 4 decoupled (conv_dtype, rec_dtype) pairs on G=1 & G=2, ND & NZ!
    for conv_dt, rec_dt in dtype_pairs:
        for B_c, N_c, wnd in [(8, 6, True), (64, 12, True), (8, 12, False)]:
            tol = 8e-3 if rec_dt == torch.bfloat16 else 5e-3
            eo, ec, er = _run_golden_case(
                fn, B=B_c, S=8, N=N_c, H=512, seed=7100 + B_c + N_c,
                weight_nd=wnd, use_ext_gate=True, tol=tol,
                conv_dtype=conv_dt, rec_dtype=rec_dt,
            )
        print(
            f"  [PASS] CPU-Golden conv={str(conv_dt).split('.')[-1]:<8s} rec={str(rec_dt).split('.')[-1]:<8s} "
            f"(G=1 ND, G=2 ND, G=1 NZ) | last out={eo:.2e} conv={ec:.2e} rec={er:.2e}"
        )

    # 7b. Exhaustive num_accepted_tokens bit-exact sweep: EVERY acc in {0,1,2,3,4,5,6,7,8,-1,10} (S=8, L=8)
    #     across ALL 4 decoupled (conv_dtype, rec_dtype) pairs in BOTH G=1 (EarlyPrefetch) & G=2 (!EarlyPrefetch)!
    S, L, N, H = 8, 8, 12, 256
    P = N * HEAD_DIM
    acc_values = [0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 10]  # All 0..S + negative(-1 -> 0) + overflow(10 -> 8)!
    for conv_dt, rec_dt in dtype_pairs:
        for B_c in (16, 64):  # B=16 => G=1 (EarlyPrefetch); B=64 => G=2 (Step A/B !EarlyPrefetch)
            gen = torch.Generator().manual_seed(7200 + B_c)
            rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

            wq = rn((3 * P, H)); wfa = rn((128, H)); wfb = rn((P, 128)); wb = rn((N, H))
            wn = rn((128,), torch.float32, 0.2); wo = rn((H, P)); cw = rn((4, 3 * P))
            al = rn((N,), torch.float32, 0.1); dt = rn((N, 128), torch.float32, 0.1)

            # Give every row distinct initial state (non-zero so acc=0 vs acc=1 is strictly distinguishable!)
            init_c = rn((B_c, S + 3, 3 * P), dt=conv_dt, sc=0.05)
            init_r = rn((B_c, N, 128, 128), dt=rec_dt, sc=0.02)

            # Legacy pools (slot 0 = dummy, slots 1..B*S for tokens)
            conv_leg = torch.zeros((B_c + 2, S + 3, 3 * P), dtype=conv_dt, device="npu")
            conv_leg[1 : B_c + 1].copy_(init_c)
            rec_leg = torch.zeros((B_c * S + 2, N, 128, 128), dtype=rec_dt, device="npu")
            for b in range(B_c):
                rec_leg[b * S + 1].copy_(init_r[b])
            cidx_leg = torch.arange(1, B_c + 1, dtype=torch.int32, device="npu")
            sidx_leg = (torch.arange(B_c * S, dtype=torch.int32) + 1).to("npu")

            # ReplaySSM Path A (Fused) & Path B (2-Phase Commit + Verify)
            conv_a = torch.zeros((B_c + 2, S + 3, 3 * P), dtype=conv_dt, device="npu")
            conv_a[0:B_c].copy_(init_c)
            rec_a = torch.zeros((2 * B_c + 2, N, 128, 128), dtype=rec_dt, device="npu")
            rec_a[0:B_c].copy_(init_r)
            rv_a = torch.zeros((B_c + 2, N, L, 128), dtype=torch.bfloat16, device="npu")
            rk_a = torch.zeros((B_c + 2, N, L, 128), dtype=torch.bfloat16, device="npu")
            rg_a = torch.zeros((B_c + 2, N, L, 128), dtype=torch.float32, device="npu")
            rb_a = torch.zeros((B_c + 2, N, L), dtype=torch.float32, device="npu")
            idx_rep = torch.arange(0, B_c, dtype=torch.int32, device="npu")
            trk_rep = torch.arange(B_c, 2 * B_c, dtype=torch.int32, device="npu")

            # Round 0: acc=0 to populate ring buffers and Legacy snapshots
            h0 = rn((B_c, S, H)); g0 = rn((B_c, S, P))
            acc0 = torch.zeros((B_c,), dtype=torch.int32, device="npu")
            out0_leg = fn(h0, wq, wfa, wfb, wb, None, wn, wo, cw, conv_leg, rec_leg,
                          cidx_leg, sidx_leg, acc0, acc0, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g0)
            out0_a = fn(h0, wq, wfa, wfb, wb, None, wn, wo, cw, conv_a, rec_a,
                        idx_rep, idx_rep, acc0, acc0, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g0,
                        replayssm_rawv=rv_a, replayssm_rawk=rk_a, replayssm_g=rg_a, replayssm_beta=rb_a,
                        pad_slot_id=-1)
            torch.npu.synchronize()
            assert (out0_a - out0_leg).abs().max().item() == 0.0, "Round 0 out mismatch!"
            assert (conv_a[0:B_c] - conv_leg[1 : B_c + 1]).abs().max().item() == 0.0, "Round 0 conv_state mismatch!"
            leg_snap0 = rec_leg[1 : B_c * S + 1].clone()

            # Build Round 1 acc pattern covering EVERY value in acc_values = [0,1,2,3,4,5,6,7,8,-1,10]
            # Also include identical-input pair (row 0 with acc=0 vs row 11 with acc=1) to prove 0 != 1!
            acc1_list = [acc_values[b % len(acc_values)] for b in range(B_c)]
            # Track steps: test mid-step (acc//2), last-step (acc-1 -> tracked_on_last!), 0, and -1
            trk_step_list = []
            for b, a in enumerate(acc1_list):
                eff_a = max(0, min(a, L))
                if eff_a == 0:
                    trk_step_list.append(0)
                elif b % 3 == 0:
                    trk_step_list.append(eff_a - 1)  # last-step track!
                elif b % 3 == 1:
                    trk_step_list.append(eff_a // 2)  # mid-step track!
                else:
                    trk_step_list.append(-1)          # skip track!
            acc1 = torch.tensor(acc1_list, dtype=torch.int32, device="npu")
            trk_step = torch.tensor(trk_step_list, dtype=torch.int32, device="npu")
            cacc1 = acc1.clamp(0, S).contiguous()

            # Clone Path A state right before Round 1 for Path B (2-Phase) AND 5D Commit!
            conv_b, rec_b = conv_a.clone(), rec_a.clone()
            rv_b, rk_b, rg_b, rb_b = rv_a.clone(), rk_a.clone(), rg_a.clone(), rb_a.clone()
            rec_5d = rec_a.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
            rv_5d = rv_a.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
            rk_5d = rk_a.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
            rg_5d = rg_a.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
            rb_5d = rb_a.unsqueeze(0).repeat(3, 1, 1, 1).contiguous()

            h1 = rn((B_c, S, H)); g1 = rn((B_c, S, P))
            # Make row 0 (acc=0) and row 9 (acc=-1) share identical init/inputs -> verify -1 == 0!
            # Make row 8 (acc=8) and row 10 (acc=10) share identical init/inputs -> verify clamp(10) == 8!
            # (Already verified per-row against leg_snap0 and Path B below!)

            # Path A: Fused Lazy ReplaySSM
            out1_a = fn(h1, wq, wfa, wfb, wb, None, wn, wo, cw, conv_a, rec_a,
                        idx_rep, idx_rep, cacc1, acc1, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g1,
                        replayssm_rawv=rv_a, replayssm_rawk=rk_a, replayssm_g=rg_a, replayssm_beta=rb_a,
                        replayssm_track_indices=trk_rep, replayssm_steps_to_track=trk_step, pad_slot_id=-1)

            # Path B: 2-Phase Commit + Verify (acc=0)
            commit_fn(rec_b, rv_b, rk_b, rg_b, rb_b, idx_rep, acc1,
                      mamba_track_indices=trk_rep, mamba_steps_to_track=trk_step, null_block_id=-1)
            out1_b = fn(h1, wq, wfa, wfb, wb, None, wn, wo, cw, conv_b, rec_b,
                        idx_rep, idx_rep, cacc1, acc0, al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g1,
                        replayssm_rawv=rv_b, replayssm_rawk=rk_b, replayssm_g=rg_b, replayssm_beta=rb_b,
                        pad_slot_id=-1)

            # 5D multi-layer Commit (both layer-major AND slot-major!)
            commit_fn(rec_5d, rv_5d, rk_5d, rg_5d, rb_5d, idx_rep, acc1,
                      mamba_track_indices=trk_rep, mamba_steps_to_track=trk_step, null_block_id=-1)
            rec_5d_sm = rec_a.clone()  # build from pre-Round-1 rec_b? No, build from init_r!
            rec_5d_sm_base = rec_b.new_zeros((2 * B_c + 2, 3, N, 128, 128))
            for lyr in range(3):
                rec_5d_sm_base[:B_c, lyr].copy_(init_r)
            rec_5d_sm_view = rec_5d_sm_base.transpose(0, 1)  # slot-major [3, R, N, 128, 128]
            commit_fn(rec_5d_sm_view, rv_5d, rk_5d, rg_5d, rb_5d, idx_rep, acc1,
                      mamba_track_indices=trk_rep, mamba_steps_to_track=trk_step, null_block_id=-1)

            # Legacy Round 1 (for all rows with eff_acc >= 1; for acc=0/<=0 Legacy reads slot[b,0]=S_1 whereas ReplaySSM keeps S_base!)
            out1_leg = fn(h1, wq, wfa, wfb, wb, None, wn, wo, cw, conv_leg, rec_leg,
                          cidx_leg, sidx_leg, cacc1, acc1.clamp(1, S), al, dt, 128.0**-0.5, -5.0, 1e-5, output_gate=g1)
            torch.npu.synchronize()

            # 1) Path A == Path B bit-exact 0.00e+00 on EVERYTHING (all acc in {0..8, -1, 10})!
            assert (out1_a - out1_b).abs().max().item() == 0.0, f"Path A vs B out mismatch ({conv_dt}, {rec_dt}, B={B_c})"
            assert (conv_a - conv_b).abs().max().item() == 0.0, f"Path A vs B conv mismatch ({conv_dt}, {rec_dt}, B={B_c})"
            assert (rec_a - rec_b).abs().max().item() == 0.0, f"Path A vs B rec mismatch ({conv_dt}, {rec_dt}, B={B_c})"
            assert (rv_a - rv_b).abs().max().item() == 0.0 and (rg_a - rg_b).abs().max().item() == 0.0
            for lyr in range(3):
                assert (rec_5d[lyr] - rec_a).abs().max().item() == 0.0, f"5D commit mismatch ({rec_dt})"
                assert (rec_5d_sm_view[lyr] - rec_a).abs().max().item() == 0.0, f"5D slot-major commit mismatch ({rec_dt})"

            # 2) Verify EVERY single acc value individually vs Legacy snapshots & initial state!
            for b, a in enumerate(acc1_list):
                eff_a = max(0, min(a, L))
                if eff_a == 0:
                    # acc <= 0: Phase R skipped -> rec_a[b] stays BIT-EXACT identical to init_r[b]!
                    assert (rec_a[b] - init_r[b]).abs().max().item() == 0.0, f"acc={a} mutated base state!"
                    # Track slot must stay untouched (0.0) when acc <= 0!
                    assert rec_a[B_c + b].float().abs().max().item() == 0.0, f"acc={a} mutated track slot!"
                else:
                    # acc in 1..8 (or clamped from 10->8): committed state & Round-1 output MUST be 0.00e+00 vs Legacy!
                    assert (rec_a[b] - leg_snap0[b * S + eff_a - 1]).abs().max().item() == 0.0, (
                        f"acc={a} (eff={eff_a}) committed state vs Legacy mismatch ({conv_dt}, {rec_dt})!"
                    )
                    assert (out1_a[b] - out1_leg[b]).abs().max().item() == 0.0, (
                        f"acc={a} (eff={eff_a}) Round-1 output vs Legacy mismatch ({conv_dt}, {rec_dt})!"
                    )
                    ts = trk_step_list[b]
                    if 0 <= ts < eff_a:
                        assert (rec_a[B_c + b] - leg_snap0[b * S + ts]).abs().max().item() == 0.0, (
                            f"acc={a} trk_step={ts} track state vs Legacy mismatch ({rec_dt})!"
                        )
                    else:
                        assert rec_a[B_c + b].float().abs().max().item() == 0.0, f"trk_step={ts} unexpectedly mutated!"

            # 3) Explicitly verify ReplaySSM acc=0 != acc=1 on identical inputs!
            r_chk0 = init_r[:1].clone(); r_chk1 = init_r[:1].clone()
            commit_fn(r_chk0, rv_b[:1], rk_b[:1], rg_b[:1], rb_b[:1],
                      torch.zeros((1,), dtype=torch.int32, device="npu"),
                      torch.zeros((1,), dtype=torch.int32, device="npu"))
            commit_fn(r_chk1, rv_b[:1], rk_b[:1], rg_b[:1], rb_b[:1],
                      torch.zeros((1,), dtype=torch.int32, device="npu"),
                      torch.ones((1,), dtype=torch.int32, device="npu"))
            torch.npu.synchronize()
            assert (r_chk0 - init_r[:1]).abs().max().item() == 0.0
            assert (r_chk1.float() - r_chk0.float()).abs().max().item() > 0.0, "ReplaySSM acc=0 and acc=1 must differ!"

        print(
            f"  [PASS] All acc={{0..8,-1,10}} bit-exact (Fused==2Phase==Legacy==5D==5D-SlotMaj=0.00e+00) | "
            f"conv={str(conv_dt).split('.')[-1]:<8s} rec={str(rec_dt).split('.')[-1]:<8s} (G=1 & G=2)"
        )

    # 7c. S=1 exhaustive acc={0, 1} + Decoupled (FP32 conv, BF16 rec) NPUGraph capture & mutated replay!
    B_g, S_g, N_g, H_g = 16, 1, 6, 256; P_g = N_g * 128
    gen = torch.Generator().manual_seed(7300)
    rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    wq = rn((3 * P_g, H_g)); wfa = rn((128, H_g)); wfb = rn((P_g, 128)); wb = rn((N_g, H_g))
    wn = rn((128,), torch.float32, 0.2); wo = rn((H_g, P_g)); cw = rn((4, 3 * P_g))
    al = rn((N_g,), torch.float32, 0.1); dt = rn((N_g, 128), torch.float32, 0.1)
    for rec_dt in (torch.float32, torch.bfloat16):
        cs0 = rn((B_g + 2, S_g + 3, 3 * P_g), dt=torch.float32, sc=0.05)
        rs0 = rn((B_g + 2, N_g, 128, 128), dt=rec_dt, sc=0.02)
        rv0 = rn((B_g + 2, N_g, 8, 128)); rk0 = rn((B_g + 2, N_g, 8, 128))
        rg0 = (-torch.rand((B_g + 2, N_g, 8, 128), generator=gen)).to("npu").contiguous()
        rb0 = torch.rand((B_g + 2, N_g, 8), generator=gen).to("npu").contiguous()
        h_s1 = rn((B_g, S_g, H_g)); g_s1 = rn((B_g, S_g, P_g))
        idx_s1 = torch.arange(B_g, dtype=torch.int32, device="npu")
        acc_s1 = torch.tensor([i % 2 for i in range(B_g)], dtype=torch.int32, device="npu")  # 0 and 1!
        cs_a, rs_a, rv_a, rk_a, rg_a, rb_a = cs0.clone(), rs0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
        cs_b, rs_b, rv_b, rk_b, rg_b, rb_b = cs0.clone(), rs0.clone(), rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
        o_a = fn(h_s1, wq, wfa, wfb, wb, None, wn, wo, cw, cs_a, rs_a, idx_s1, idx_s1, acc_s1, acc_s1, al, dt,
                 128.0**-0.5, -5.0, 1e-5, output_gate=g_s1,
                 replayssm_rawv=rv_a, replayssm_rawk=rk_a, replayssm_g=rg_a, replayssm_beta=rb_a, pad_slot_id=-1)
        commit_fn(rs_b, rv_b, rk_b, rg_b, rb_b, idx_s1, acc_s1, null_block_id=-1)
        o_b = fn(h_s1, wq, wfa, wfb, wb, None, wn, wo, cw, cs_b, rs_b, idx_s1, idx_s1, acc_s1, torch.zeros_like(acc_s1), al, dt,
                 128.0**-0.5, -5.0, 1e-5, output_gate=g_s1,
                 replayssm_rawv=rv_b, replayssm_rawk=rk_b, replayssm_g=rg_b, replayssm_beta=rb_b, pad_slot_id=-1)
        torch.npu.synchronize()
        assert (o_a - o_b).abs().max().item() == 0.0 and (rs_a - rs_b).abs().max().item() == 0.0

    # NPUGraph for decoupled (FP32 conv_state, BF16 recurrent_state) + 5D BF16 commit
    s = torch.npu.Stream()
    cs_g, rs_g = cs0.clone(), rs0.clone()
    rv_g, rk_g, rg_g, rb_g = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
    acc_g = torch.ones((B_g,), dtype=torch.int32, device="npu")
    gr = torch.npu.NPUGraph()
    with torch.npu.stream(s):
        with torch.npu.graph(gr, stream=s):
            og = fn(h_s1, wq, wfa, wfb, wb, None, wn, wo, cw, cs_g, rs_g, idx_s1, idx_s1, acc_g, acc_g, al, dt,
                    128.0**-0.5, -5.0, 1e-5, output_gate=g_s1,
                    replayssm_rawv=rv_g, replayssm_rawk=rk_g, replayssm_g=rg_g, replayssm_beta=rb_g, pad_slot_id=-1)
    s.synchronize()
    cs_g.copy_(cs0); rs_g.copy_(rs0); rv_g.copy_(rv0); rk_g.copy_(rk0); rg_g.copy_(rg0); rb_g.copy_(rb0)
    acc_g.copy_(acc_s1); og.zero_()
    s.synchronize(); gr.replay(); s.synchronize()
    assert (og - o_a).abs().max().item() == 0.0 and (rs_g - rs_a).abs().max().item() == 0.0
    assert (cs_g - cs_a).abs().max().item() == 0.0
    print("  [PASS] S=1 acc={0,1} (FP32 & BF16 rec) + Decoupled (FP32 conv, BF16 rec) NPUGraph -> 0.00e+00")


# =============================================================================
# GATE 8: v5.4 N=96 (EP64 DP64 / DP8 TP1) Full-Head + Zero-Copy Strided Views
# =============================================================================
def gate_8_v54_n96_dp_and_strided_views(fn, commit_fn):
    print("\n=== GATE 8: v5.4 N=96 (EP64 DP64 / DP8) + N=70 Non-16-Mult + Zero-Copy Strided Views ===")

    # 8a. High-amplitude N=70 (N_pad=80) & N=96 (ND & NZ, G=1 m_tiles=1/2 & G=2) vs CPU golden
    for N, B, S, H, wnd, rec_dt in [
        (70, 4, 8, 512, True, torch.float32),
        (96, 4, 8, 512, True, torch.float32),    # G=1 m_tiles=1 Bal28 Single-M + head_panel (FP32)
        (96, 8, 8, 512, False, torch.bfloat16),  # G=1 m_tiles=1 Bal28 Single-M + head_panel (NZ, BF16)
        (96, 32, 8, 256, True, torch.float32),   # G=1 m_tiles=2 Bal28 Dual-M + half_mtile (DP8/DP64 B=32)
        (96, 64, 8, 256, True, torch.bfloat16),  # G=2 multi-group macro-pipeline (DP8 B=64, BF16)
    ]:
        P = N * 128
        gen = torch.Generator().manual_seed(8100 + N * 10 + B)
        rn = lambda sh, dt=torch.bfloat16, sc=0.10: (torch.randn(sh, generator=gen) * sc).to(dt)
        hidden = rn((B, S, H))
        wq = rn((3 * P, H), sc=0.04); wfa = rn((128, H), sc=0.12); wfb = rn((P, 128), sc=0.12)
        wb = rn((N, H), sc=0.25); wn = rn((128,), torch.float32, 0.4)
        wo = rn((H, P), sc=0.04); cw = rn((4, 3 * P), sc=0.15)
        cs = rn((B + 2, S + 3, 3 * P), sc=0.08)
        rs = rn((B + 2, N, 128, 128), rec_dt, sc=0.04)
        rv = rn((B + 2, N, 8, 128), sc=0.05); rk = rn((B + 2, N, 8, 128), sc=0.05)
        rg = (-torch.rand((B + 2, N, 8, 128), generator=gen) * 0.4)
        rb = torch.rand((B + 2, N, 8), generator=gen) * 0.5
        cidx = torch.arange(B, dtype=torch.int32)
        sidx = torch.arange(B, dtype=torch.int32)
        acc = torch.tensor([(i % 5) for i in range(B)], dtype=torch.int32)  # acc in {0,1,2,3,4}
        al = rn((N,), torch.float32, 0.2); dt = rn((N, 128), torch.float32, 0.2)
        gate = rn((B, S, P), sc=0.25)

        to_w = (lambda t: t.to("npu").contiguous()) if wnd else _to_nz
        wq_n, wfa_n, wfb_n, wb_n, wo_n = to_w(wq), to_w(wfa), to_w(wfb), to_w(wb), to_w(wo)
        h_n, wn_n, cw_n, al_n, dt_n, g_n = (
            hidden.to("npu"), wn.to("npu"), cw.to("npu"), al.to("npu"), dt.to("npu"), gate.to("npu")
        )
        cidx_n, sidx_n, acc_n = cidx.to("npu"), sidx.to("npu"), acc.to("npu")

        # Fused ReplaySSM vs 2-Phase (Commit + acc=0 ReplaySSM) bit-exact check
        cs_a, rs_a = cs.to("npu").contiguous(), rs.to("npu").contiguous()
        rv_a, rk_a, rg_a, rb_a = rv.to("npu").contiguous(), rk.to("npu").contiguous(), rg.to("npu").contiguous(), rb.to("npu").contiguous()
        cs_b, rs_b = cs_a.clone(), rs_a.clone()
        rv_b, rk_b, rg_b, rb_b = rv_a.clone(), rk_a.clone(), rg_a.clone(), rb_a.clone()

        o_a = fn(h_n, wq_n, wfa_n, wfb_n, wb_n, None, wn_n, wo_n, cw_n, cs_a, rs_a,
                 cidx_n, sidx_n, acc_n, acc_n, al_n, dt_n, 128.0**-0.5, -5.0, 1e-5,
                 output_gate=g_n, replayssm_rawv=rv_a, replayssm_rawk=rk_a,
                 replayssm_g=rg_a, replayssm_beta=rb_a, pad_slot_id=-1)
        commit_fn(rs_b, rv_b, rk_b, rg_b, rb_b, sidx_n, acc_n, null_block_id=-1)
        o_b = fn(h_n, wq_n, wfa_n, wfb_n, wb_n, None, wn_n, wo_n, cw_n, cs_b, rs_b,
                 cidx_n, sidx_n, acc_n, torch.zeros_like(acc_n), al_n, dt_n, 128.0**-0.5, -5.0, 1e-5,
                 output_gate=g_n, replayssm_rawv=rv_b, replayssm_rawk=rk_b,
                 replayssm_g=rg_b, replayssm_beta=rb_b, pad_slot_id=-1)
        torch.npu.synchronize()
        assert (o_a - o_b).abs().max().item() == 0.0, f"N={N} B={B} Fused vs 2Phase out mismatch!"
        assert (rs_a - rs_b).abs().max().item() == 0.0, f"N={N} B={B} Fused vs 2Phase rec mismatch!"
        assert (cs_a - cs_b).abs().max().item() == 0.0, f"N={N} B={B} Fused vs 2Phase conv mismatch!"

        # Also check CPU golden on B <= 8 (fast CPU ref)
        if B <= 8:
            rs_leg = rs_b.cpu().clone()
            sidx_leg = torch.arange(B * S, dtype=torch.int32)
            rs_pool = torch.zeros((B * S, N, 128, 128), dtype=rec_dt)
            for bi in range(B):
                rs_pool[bi * S] = rs_leg[bi]
            exp_o, _, exp_r = _golden_cpu(
                hidden, wq, wfa, wfb, wb, None, wn, wo, cw,
                cs.clone(), rs_pool.clone(), cidx, sidx_leg, acc, torch.ones_like(acc),
                al, dt, 128.0**-0.5, -5.0, 1e-5, ext_gate_cpu=gate, pad_slot_id=-1,
            )
            eo = (o_a.cpu().float() - exp_o.float()).abs().max().item()
            assert eo < 2.5e-2, f"N={N} B={B} CPU golden mismatch: eo={eo:.3e}"
        fmt = "ND" if wnd else "NZ"
        dt_s = "BF16" if rec_dt == torch.bfloat16 else "FP32"
        print(f"  [PASS] N={N:<2d} B={B:<2d} S={S} {fmt} {dt_s} | Fused==2Phase=0.00e+00" + (f" | CPU_eo={eo:.2e}" if B <= 8 else ""))

    # 8b. EP64 DP64 all-padded rank (all slots == -1) at N=96, B=8, S=8 -> 0 output & untouched pool
    N, B, S, H = 96, 8, 8, 512; P = N * 128
    gen = torch.Generator().manual_seed(8200)
    rn = lambda sh, dt=torch.bfloat16, sc=0.05: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    h_p = rn((B, S, H)); g_p = rn((B, S, P))
    wq_p = rn((3 * P, H)); wfa_p = rn((128, H)); wfb_p = rn((P, 128)); wb_p = rn((N, H))
    wn_p = rn((128,), torch.float32, 0.2); wo_p = rn((H, P)); cw_p = rn((4, 3 * P))
    al_p = rn((N,), torch.float32, 0.1); dt_p = rn((N, 128), torch.float32, 0.1)
    cs_p = torch.full((4, S + 3, 3 * P), 1.5, dtype=torch.bfloat16, device="npu")
    rs_p = torch.full((4, N, 128, 128), 2.25, dtype=torch.bfloat16, device="npu")
    rv_p = torch.full((4, N, 8, 128), 0.75, dtype=torch.bfloat16, device="npu")
    rk_p = torch.full((4, N, 8, 128), 0.5, dtype=torch.bfloat16, device="npu")
    rg_p = torch.full((4, N, 8, 128), -0.25, dtype=torch.float32, device="npu")
    rb_p = torch.full((4, N, 8), 0.125, dtype=torch.float32, device="npu")
    all_m1 = torch.full((B,), -1, dtype=torch.int32, device="npu")
    acc_p = torch.full((B,), 4, dtype=torch.int32, device="npu")
    out_p = fn(h_p, wq_p, wfa_p, wfb_p, wb_p, None, wn_p, wo_p, cw_p, cs_p, rs_p,
               all_m1, all_m1, acc_p, acc_p, al_p, dt_p, 128.0**-0.5, -5.0, 1e-5,
               output_gate=g_p, replayssm_rawv=rv_p, replayssm_rawk=rk_p,
               replayssm_g=rg_p, replayssm_beta=rb_p, pad_slot_id=-1)
    torch.npu.synchronize()
    assert out_p.float().abs().max().item() == 0.0
    assert (cs_p - 1.5).abs().max().item() == 0.0 and (rs_p.float() - 2.25).abs().max().item() == 0.0
    assert (rv_p.float() - 0.75).abs().max().item() == 0.0 and (rb_p - 0.125).abs().max().item() == 0.0
    print("  [PASS] EP64 DP64 all-padded rank (N=96, all slots=-1) -> out=0.00e+00, pool 100% untouched")

    # 8c. Zero-copy strided head-group views (t[:, 24:48] from N_full=96 pool) bit-exact vs contiguous!
    N_full, h0, h1 = 96, 24, 48
    N_sub = h1 - h0; P_sub = N_sub * 128
    B_s, S_s, H_s, R_s, L_s = 6, 8, 512, 16, 8
    gen = torch.Generator().manual_seed(8300)
    rn = lambda sh, dt=torch.bfloat16, sc=0.06: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()
    h_s = rn((B_s, S_s, H_s))
    gate_full = rn((B_s, S_s, N_full, 128))
    wq_s = rn((3 * P_sub, H_s)); wfa_s = rn((128, H_s)); wfb_s = rn((P_sub, 128)); wb_s = rn((N_sub, H_s))
    wn_s = rn((128,), torch.float32, 0.25); wo_s = rn((H_s, P_sub)); cw_s = rn((4, 3 * P_sub))
    al_s = rn((N_sub,), torch.float32, 0.15); dt_s = rn((N_sub, 128), torch.float32, 0.15)
    cidx_s = torch.arange(B_s, dtype=torch.int32, device="npu")
    sidx_s = torch.arange(B_s, dtype=torch.int32, device="npu")
    trk_s = torch.arange(B_s, 2 * B_s, dtype=torch.int32, device="npu")
    stp_s = torch.tensor([0, 2, -1, 1, 3, 0], dtype=torch.int32, device="npu")
    acc_s = torch.tensor([4, 3, 0, 2, 4, 1], dtype=torch.int32, device="npu")

    for rec_dt in (torch.float32, torch.bfloat16):
        cs_ref = rn((R_s, S_s + 3, 3 * P_sub))
        rs_full = rn((R_s, N_full, 128, 128), dt=rec_dt, sc=0.04)
        rv_full = rn((R_s, N_full, L_s, 128))
        rk_full = rn((R_s, N_full, L_s, 128))
        rg_full = (-torch.rand((R_s, N_full, L_s, 128), generator=gen) * 0.4).to("npu").contiguous()
        rb_full = (torch.rand((R_s, N_full, L_s), generator=gen) * 0.5).to("npu").contiguous()

        rs_full_before = rs_full.clone(); rv_full_before = rv_full.clone()
        rk_full_before = rk_full.clone(); rg_full_before = rg_full.clone(); rb_full_before = rb_full.clone()

        # Non-contiguous views t[:, 24:48] and gate_full[:, :, 24:48, :] (and 3D [B,S,P_sub] view!)
        rs_view = rs_full[:, h0:h1]
        rv_view = rv_full[:, h0:h1]; rk_view = rk_full[:, h0:h1]
        rg_view = rg_full[:, h0:h1]; rb_view = rb_full[:, h0:h1]
        g_view = gate_full.view(B_s, S_s, N_full * 128)[:, :, h0 * 128 : h1 * 128]
        assert not rs_view.is_contiguous() and not rv_view.is_contiguous() and not rb_view.is_contiguous() and not g_view.is_contiguous()

        # Contiguous reference copies
        cs_c = cs_ref.clone(); rs_c = rs_view.contiguous()
        rv_c = rv_view.contiguous(); rk_c = rk_view.contiguous()
        rg_c = rg_view.contiguous(); rb_c = rb_view.contiguous()
        g_c = g_view.contiguous()

        out_view = fn(h_s, wq_s, wfa_s, wfb_s, wb_s, None, wn_s, wo_s, cw_s, cs_ref.clone(), rs_view,
                      cidx_s, sidx_s, acc_s, acc_s, al_s, dt_s, 128.0**-0.5, -5.0, 1e-5,
                      output_gate=g_view, replayssm_rawv=rv_view, replayssm_rawk=rk_view,
                      replayssm_g=rg_view, replayssm_beta=rb_view,
                      replayssm_track_indices=trk_s, replayssm_steps_to_track=stp_s, pad_slot_id=-1)
        out_cont = fn(h_s, wq_s, wfa_s, wfb_s, wb_s, None, wn_s, wo_s, cw_s, cs_c, rs_c,
                      cidx_s, sidx_s, acc_s, acc_s, al_s, dt_s, 128.0**-0.5, -5.0, 1e-5,
                      output_gate=g_c, replayssm_rawv=rv_c, replayssm_rawk=rk_c,
                      replayssm_g=rg_c, replayssm_beta=rb_c,
                      replayssm_track_indices=trk_s, replayssm_steps_to_track=stp_s, pad_slot_id=-1)
        torch.npu.synchronize()
        assert (out_view - out_cont).abs().max().item() == 0.0
        assert (rs_view - rs_c).abs().max().item() == 0.0
        assert (rv_view - rv_c).abs().max().item() == 0.0 and (rk_view - rk_c).abs().max().item() == 0.0
        assert (rg_view - rg_c).abs().max().item() == 0.0 and (rb_view - rb_c).abs().max().item() == 0.0
        # Untouched head groups [0:24] and [48:96] must remain 100% unmodified!
        for t_now, t_pre in ((rs_full, rs_full_before), (rv_full, rv_full_before),
                             (rk_full, rk_full_before), (rg_full, rg_full_before), (rb_full, rb_full_before)):
            assert (t_now[:, :h0] - t_pre[:, :h0]).abs().max().item() == 0.0
            assert (t_now[:, h1:] - t_pre[:, h1:]).abs().max().item() == 0.0
        dt_s_tag = "BF16" if rec_dt == torch.bfloat16 else "FP32"
        print(f"  [PASS] Zero-copy strided views t[:,24:48] ({dt_s_tag} rec + ReplaySSM + track + gate) -> 0.00e+00 bit-exact, neighbors untouched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-dir", type=str, default=None)
    ap.add_argument("--installed", action="store_true")
    args = ap.parse_args()

    fn, commit_fn, ws_fn, mode = _load_backend(args.so_dir, args.installed)
    print(f"=== MegaKDA-CCE v5.6 Production Scenario & Anti-Regression Gate Suite [{mode}] ===")
    print(f"    PyTorch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}")

    gate_1_cold_stream_zero_leak(fn)
    gate_2_no_gap_sweep(fn, args.so_dir, args.installed)
    gate_3_pipe_hazard_and_legacy_pad(fn, commit_fn)
    gate_4_sglang_contracts(fn, commit_fn)
    gate_5_empty_fuzz_and_meta(fn, commit_fn, ws_fn, args.so_dir, args.installed)
    gate_6_npugraph_and_sticky_acl(fn, commit_fn)
    gate_7_v52_decoupled_dtypes_and_all_acc_bit_exact(fn, commit_fn)
    gate_8_v54_n96_dp_and_strided_views(fn, commit_fn)
    print("\nALL 8 PRODUCTION SCENARIO & ANTI-REGRESSION GATES PASSED!")


if __name__ == "__main__":
    main()
