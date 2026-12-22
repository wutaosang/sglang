"""Standalone runnable example: MegaKDA-CCE v5.3 ReplaySSM with ZERO intermediate_ssm.

Demonstrates how SGLang (or any custom inference engine) calls ``mega_recurrent_kda``
and ``commit_kda_replayssm`` without allocating any ``intermediate_ssm`` buffer
(saving 87.5% KDA state pool HBM in FP32 and 93.75% in BF16!):

  1. Path A (Fused Lazy ReplaySSM, recommended for SGLang MTP decode):
     - Round 0 (post-prefill): ``num_accepted_tokens = 0`` -> skips Phase R, runs
       Phase V verify and records compact ``(rawv, rawk, g, beta)`` ring buffers.
     - Round 1 (steady-state MTP verify): ``num_accepted_tokens = prev_acc``
       (covering ``0, 1, ..., S`` + padded slot ``-1`` + optional Radix track
       snapshot) -> fuses Phase R replay + 1x async checkpoint commit + Phase V
       verify in ONE kernel launch!
     - Request Finish / Preemption Flush: 1 call to ``commit_kda_replayssm`` over
       all KDA layers (5D tensor ``[num_layers, R, N, 128, 128]``).
  2. Path B (2-Phase Explicit Commit + Verify):
     - Calls ``commit_kda_replayssm`` first, then ``mega_recurrent_kda(num_accepted_tokens=0)``.
     - Verified ``0.00e+00`` bit-exact against Path A!
  3. Decoupled state dtypes (independent ``--mamba-conv-dtype`` x ``--mamba-ssm-dtype``):
     - Runs all 4 combinations: ``conv_state in {bf16, fp32}`` x ``recurrent_state in {fp32, bf16}``.

Usage:
  python3 examples/example_replayssm_no_intermediate.py --so-dir ./cann9.3.0
  python3 examples/example_replayssm_no_intermediate.py --installed
  python3 examples/example_replayssm_no_intermediate.py          # local MegaKDA/python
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


def _load_ops(so_dir: Optional[str], installed: bool):
    if installed:
        from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm, mega_recurrent_kda
        return mega_recurrent_kda, commit_kda_replayssm, "installed sgl_kernel_npu"
    if so_dir:
        target = Path(so_dir).resolve()
        sys.path.insert(0, str(target))
        import mega_kda_cce
        loaded = mega_kda_cce.load_library(str(target / "libmega_kda_cce.so"))
        return mega_kda_cce.mega_recurrent_kda, mega_kda_cce.commit_kda_replayssm, f"standalone ({loaded})"
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "python"))
    import mega_kda_cce
    return mega_kda_cce.mega_recurrent_kda, mega_kda_cce.commit_kda_replayssm, "local mega_kda_cce"


@torch.no_grad()
def run_no_intermediate_demo(
    mega_kda_fn,
    commit_fn,
    conv_dtype: torch.dtype,
    rec_dtype: torch.dtype,
    B: int = 10,
    S: int = 8,
    N: int = 6,
    H: int = 1024,
    L_ring: int = 8,
    num_layers_flush: int = 4,
) -> None:
    """Run a full 2-round MTP decode + multi-layer flush WITHOUT intermediate_ssm."""
    P = N * HEAD_DIM
    scale = HEAD_DIM ** -0.5
    lower_bound = -5.0
    rms_norm_eps = 1e-5

    gen = torch.Generator().manual_seed(2026)
    rn = lambda sh, dt=torch.bfloat16, sc=0.03: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

    # 1. Layer weights (native Full-ND BF16, zero FRACTAL_NZ conversion required!)
    w_qkv = rn((3 * P, H))
    w_fa = rn((128, H))
    w_fb = rn((P, 128))
    w_beta = rn((N, H))
    w_norm = rn((128,), torch.float32, 0.2)
    w_o = rn((H, P))
    conv_w = rn((4, 3 * P))
    # SGLang native shapes: 4D A_log [1, 1, N, 1] and 1D dt_bias [N*128]
    a_log = rn((1, 1, N, 1), torch.float32, 0.1)
    dt_bias = rn((N * HEAD_DIM,), torch.float32, 0.1)

    # External two-stage low-rank BF16 output gate weights (skip internal W_z GEMM)
    gate_a = rn((128, H))
    gate_b = rn((P, 128))

    # 2. MambaPool allocations: NO intermediate_ssm!
    #    - Only 1 checkpoint state slot per request (plus extra_buffer slots for Radix track)
    #    - conv_state and recurrent_state dtypes are 100% independently decoupled!
    R_pool = 2 * B + 2  # [0..B-1]: active checkpoint slots; [B..2*B-1]: Radix extra_buffer track slots
    conv_state_a = rn((B + 2, S + 3, 3 * P), dt=conv_dtype, sc=0.02)
    rec_state_a = rn((R_pool, N, HEAD_DIM, HEAD_DIM), dt=rec_dtype, sc=0.005)
    rawv_a = torch.zeros((B + 2, N, L_ring, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    rawk_a = torch.zeros((B + 2, N, L_ring, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    gk_a = torch.zeros((B + 2, N, L_ring, HEAD_DIM), dtype=torch.float32, device="npu")
    beta_a = torch.zeros((B + 2, N, L_ring), dtype=torch.float32, device="npu")

    # Clone identical initial pool for Path B (2-phase commit + verify) parity check
    conv_state_b = conv_state_a.clone()
    rec_state_b = rec_state_a.clone()
    rawv_b, rawk_b, gk_b, beta_b = rawv_a.clone(), rawk_a.clone(), gk_a.clone(), beta_a.clone()

    # SGLang PAD_SLOT_ID = -1: slots 0..B-2 are active, last row is padded (-1)
    req_slots = torch.arange(0, B, dtype=torch.int32, device="npu")
    req_slots[-1] = -1
    track_slots = torch.arange(B, 2 * B, dtype=torch.int32, device="npu")
    track_slots[-1] = -1

    # -------------------------------------------------------------------------
    # Round 0 (Post-Prefill): num_accepted_tokens = 0 (skip Phase R, run Phase V)
    # -------------------------------------------------------------------------
    h0 = rn((B, S, H))
    # Two-stage low-rank BF16 output gate outside kernel
    gate0 = F.linear(F.linear(h0, gate_a), gate_b).contiguous()
    acc0 = torch.zeros((B,), dtype=torch.int32, device="npu")

    out0_a = mega_kda_fn(
        h0, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
        conv_state_a, rec_state_a,
        req_slots, req_slots,  # 1D [B] ssm_state_indices (NO B*S intermediate_ssm!)
        acc0, acc0,
        a_log, dt_bias, scale, lower_bound, rms_norm_eps,
        output_gate=gate0,
        replayssm_rawv=rawv_a,
        replayssm_rawk=rawk_a,
        replayssm_g=gk_a,
        replayssm_beta=beta_a,
        pad_slot_id=-1,
    )
    out0_b = mega_kda_fn(
        h0, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
        conv_state_b, rec_state_b,
        req_slots, req_slots,
        acc0, acc0,
        a_log, dt_bias, scale, lower_bound, rms_norm_eps,
        output_gate=gate0,
        replayssm_rawv=rawv_b,
        replayssm_rawk=rawk_b,
        replayssm_g=gk_b,
        replayssm_beta=beta_b,
        pad_slot_id=-1,
    )

    # -------------------------------------------------------------------------
    # Round 1 (Steady-State MTP Verify): mixed prev_acc covering ALL 0..S!
    #   req 0..8 get prev_acc = [0, 1, 2, 3, 4, 5, 6, 7, 8], req 9 is padded (-1)
    # -------------------------------------------------------------------------
    h1 = rn((B, S, H))
    gate1 = F.linear(F.linear(h1, gate_a), gate_b).contiguous()
    prev_acc = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 4][:B], dtype=torch.int32, device="npu")
    # Optional Radix prefix-cache extra_buffer track snapshot (0-based step in [0..acc-1]; -1 skip)
    steps_to_track = torch.tensor([-1, 0, 0, 1, 2, 2, 5, 3, 7, -1][:B], dtype=torch.int32, device="npu")

    # Path A (1 launch!): Fused Phase R replay + async commit + track + Phase V verify
    out1_a = mega_kda_fn(
        h1, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
        conv_state_a, rec_state_a,
        req_slots, req_slots,
        prev_acc, prev_acc,
        a_log, dt_bias, scale, lower_bound, rms_norm_eps,
        output_gate=gate1,
        replayssm_rawv=rawv_a,
        replayssm_rawk=rawk_a,
        replayssm_g=gk_a,
        replayssm_beta=beta_a,
        replayssm_track_indices=track_slots,
        replayssm_steps_to_track=steps_to_track,
        pad_slot_id=-1,
    )

    # Path B (2 launches): explicit commit_kda_replayssm + mega_recurrent_kda(num_accepted_tokens=0)
    commit_fn(
        rec_state_b, rawv_b, rawk_b, gk_b, beta_b,
        req_slots, prev_acc,
        mamba_track_indices=track_slots,
        mamba_steps_to_track=steps_to_track,
        null_block_id=-1,
    )
    out1_b = mega_kda_fn(
        h1, w_qkv, w_fa, w_fb, w_beta, None, w_norm, w_o, conv_w,
        conv_state_b, rec_state_b,
        req_slots, req_slots,
        prev_acc, acc0,  # conv still shifts by prev_acc; SSM already committed so num_accepted_tokens=0!
        a_log, dt_bias, scale, lower_bound, rms_norm_eps,
        output_gate=gate1,
        replayssm_rawv=rawv_b,
        replayssm_rawk=rawk_b,
        replayssm_g=gk_b,
        replayssm_beta=beta_b,
        pad_slot_id=-1,
    )

    # -------------------------------------------------------------------------
    # Request Finish / Preemption Flush: 1 multi-layer 5D commit across all KDA layers
    # -------------------------------------------------------------------------
    final_acc = torch.tensor([1, 2, 4, 8, 3, 5, 6, 7, 8, 2][:B], dtype=torch.int32, device="npu")
    rec_5d = rec_state_a.unsqueeze(0).repeat(num_layers_flush, 1, 1, 1, 1).contiguous()
    rv_5d = rawv_a.unsqueeze(0).repeat(num_layers_flush, 1, 1, 1, 1).contiguous()
    rk_5d = rawk_a.unsqueeze(0).repeat(num_layers_flush, 1, 1, 1, 1).contiguous()
    rg_5d = gk_a.unsqueeze(0).repeat(num_layers_flush, 1, 1, 1, 1).contiguous()
    rb_5d = beta_a.unsqueeze(0).repeat(num_layers_flush, 1, 1, 1).contiguous()
    commit_fn(rec_5d, rv_5d, rk_5d, rg_5d, rb_5d, req_slots, final_acc, null_block_id=-1)
    torch.npu.synchronize()

    # Verify 0.00e+00 bit-exact parity between Path A (Fused) and Path B (2-Phase)!
    err_out0 = (out0_a - out0_b).abs().max().item()
    err_out1 = (out1_a - out1_b).abs().max().item()
    err_rec = (rec_state_a.float() - rec_state_b.float()).abs().max().item()
    err_conv = (conv_state_a.float() - conv_state_b.float()).abs().max().item()
    pad_out = out1_a[-1].float().abs().max().item()
    assert err_out0 == 0.0 and err_out1 == 0.0 and err_rec == 0.0 and err_conv == 0.0 and pad_out == 0.0
    assert torch.isfinite(out1_a).all() and torch.isfinite(rec_5d.float()).all()
    for lyr in range(1, num_layers_flush):
        assert (rec_5d[lyr] - rec_5d[0]).abs().max().item() == 0.0

    # HBM footprint comparison (per request per layer, N=6 heads, S=8 MTP)
    legacy_kb = S * N * HEAD_DIM * HEAD_DIM * 4 / 1024
    replay_state_kb = N * HEAD_DIM * HEAD_DIM * rec_state_a.element_size() / 1024
    replay_ring_kb = (2 * 2 + 4) * N * L_ring * HEAD_DIM / 1024 + 4 * N * L_ring / 1024
    saving_pct = (1.0 - (replay_state_kb + replay_ring_kb) / legacy_kb) * 100.0
    print(
        f"[PASS] conv={str(conv_dtype).split('.')[-1]:<8s} rec={str(rec_dtype).split('.')[-1]:<8s} | "
        f"PathA==PathB bit-exact=0.00e+00 | pad_out=0.0 | "
        f"SSM HBM/req/layer: {replay_state_kb + replay_ring_kb:.1f} KB vs {legacy_kb:.0f} KB legacy (-{saving_pct:.1f}%)"
    )


def main():
    ap = argparse.ArgumentParser(description="MegaKDA-CCE v5.6 ReplaySSM example (no intermediate_ssm)")
    ap.add_argument("--so-dir", type=str, default=None, help="Directory with libmega_kda_cce.so & mega_kda_cce.py")
    ap.add_argument("--installed", action="store_true", help="Use installed sgl_kernel_npu operator")
    args = ap.parse_args()

    mega_kda_fn, commit_fn, mode = _load_ops(args.so_dir, args.installed)
    print(f"=== MegaKDA-CCE v5.6 ReplaySSM Example (ZERO intermediate_ssm) [{mode}] ===")
    print(f"    Device: {torch.npu.get_device_name(0)}")
    for conv_dt in (torch.bfloat16, torch.float32):
        for rec_dt in (torch.float32, torch.bfloat16):
            run_no_intermediate_demo(mega_kda_fn, commit_fn, conv_dt, rec_dt)
    print("ALL 4 DECOUPLED DTYPE COMBINATIONS PASSED WITH ZERO intermediate_ssm!")


if __name__ == "__main__":
    main()
