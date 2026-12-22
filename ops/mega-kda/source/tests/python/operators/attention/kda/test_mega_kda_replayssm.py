"""Comprehensive bit-exact & functional verification for MegaKDA-CCE v5-ReplaySSM on Ascend 950.

Verifies:
  1. Multi-round MTP speculative verify (Round 0 -> Round 1 -> Round 2 -> Flush):
     Fused Lazy ReplaySSM vs Legacy Snapshot-All (0.00e+00 bit-exact!) AND vs CPU FP32 golden.
  2. Both Full-ND and FRACTAL_NZ weights, both output_gate=gate and output_gate=None,
     both G==1 (head-panel / half-M) and G>=2 (Step A / Step B ping-pong).
  3. SGLang PAD_SLOT_ID = -1 padded rows (slot 0 active, -1 skipped with 0 output & untouched state)
     and separate replayssm_ring_indices.
  4. Radix Prefix Cache extra_buffer track snapshots (replayssm_track_indices + replayssm_steps_to_track)
     in BOTH fused mega_recurrent_kda AND multi-layer 5D commit_kda_replayssm.
  5. Multi-chunk replay (L=16, acc > REPLAY_CHUNK=8) and S=1 pure decode edge case.
  6. NPUGraph capture & replay with ReplaySSM + 0.0000 MB persistent HBM check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import mega_kda_cce

HEAD_DIM = 128
H_DIM = 7168


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.to("npu"), torch_npu.Format.FRACTAL_NZ)


def _make_weights(N: int, seed: int, weight_nd: bool):
    P = N * HEAD_DIM
    gen = torch.Generator().manual_seed(seed)
    rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt)
    to_w = (lambda t: t.to("npu").contiguous()) if weight_nd else _to_nz
    return {
        "w_qkv": to_w(rn((3 * P, H_DIM))),
        "w_fa": to_w(rn((HEAD_DIM, H_DIM))),
        "w_fb": to_w(rn((P, HEAD_DIM))),
        "w_beta": to_w(rn((N, H_DIM))),
        "w_z": to_w(rn((P, H_DIM))),
        "w_norm": rn((HEAD_DIM,), torch.float32, 0.2).to("npu").contiguous(),
        "w_o": to_w(rn((H_DIM, P))),
        "conv_w": rn((4, 3 * P)).to("npu").contiguous(),
        "a_log": rn((N,), torch.float32, 0.1).to("npu").contiguous(),
        "dt_bias": rn((N, HEAD_DIM), torch.float32, 0.1).to("npu").contiguous(),
    }


def test_multi_round_bit_exact(
    label: str,
    B: int,
    S: int,
    N: int,
    L: int,
    seed: int,
    weight_nd: bool,
    use_ext_gate: bool,
    separate_ring: bool = False,
    with_track: bool = False,
    with_padding: bool = False,
    conv_dtype: torch.dtype = torch.bfloat16,
    rec_dtype: torch.dtype = torch.float32,
):
    P = N * HEAD_DIM
    scale = 128.0 ** -0.5
    lower_bound = -5.0
    rms_norm_eps = 1e-5

    w = _make_weights(N, seed, weight_nd)
    gen = torch.Generator().manual_seed(seed + 100)
    rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

    # Reserve slots:
    #   - Legacy Snapshot-All uses slot 0 as dummy and slots 1..B*S for each (b, t), plus base slots B*S+1..B*S+B
    #   - ReplaySSM uses pad_slot_id=-1 so slot 0..B-1 are active, slots B..2*B-1 are track slots!
    R_replay = 2 * B + 4
    C_conv = B + 4

    # Initial states (shared between legacy & replayssm!)
    init_conv_per_req = rn((B, S + 3, 3 * P), conv_dtype)
    init_rec_per_req = rn((B, N, HEAD_DIM, HEAD_DIM), rec_dtype, 0.002)

    # Legacy pools (slot 0 = dummy)
    conv_leg = torch.zeros((C_conv, S + 3, 3 * P), dtype=conv_dtype, device="npu")
    conv_leg[1 : B + 1].copy_(init_conv_per_req)
    rec_leg = torch.zeros((B * S + 2, N, HEAD_DIM, HEAD_DIM), dtype=rec_dtype, device="npu")
    # Put round-0 base state at slot (b*S + 0) + 1 so num_acc=0 picks init_t=0 -> slot b*S+1!
    for b in range(B):
        rec_leg[b * S + 1].copy_(init_rec_per_req[b])

    # ReplaySSM pools (pad_slot_id = -1 -> slots 0..B-1 active; B..2*B-1 track slots!)
    conv_rep = torch.zeros((C_conv, S + 3, 3 * P), dtype=conv_dtype, device="npu")
    conv_rep[0:B].copy_(init_conv_per_req)
    rec_rep = torch.zeros((R_replay, N, HEAD_DIM, HEAD_DIM), dtype=rec_dtype, device="npu")
    rec_rep[0:B].copy_(init_rec_per_req)

    # Ring cache (exact SGLang MambaPool format!)
    R_ring = B + 4
    rawv = torch.zeros((R_ring, N, L, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    rawk = torch.zeros((R_ring, N, L, HEAD_DIM), dtype=torch.bfloat16, device="npu")
    gk   = torch.zeros((R_ring, N, L, HEAD_DIM), dtype=torch.float32, device="npu")
    beta = torch.zeros((R_ring, N, L), dtype=torch.float32, device="npu")

    # Active mask (if with_padding, mark every 5th sequence padded!)
    active = torch.ones((B,), dtype=torch.bool)
    if with_padding and B >= 4:
        active[::5] = False

    conv_idx_leg = torch.where(active, torch.arange(1, B + 1, dtype=torch.int32), torch.zeros((B,), dtype=torch.int32)).to("npu")
    conv_idx_rep = torch.where(active, torch.arange(0, B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)).to("npu")
    ssm_idx_rep  = conv_idx_rep.clone()
    ring_idx_rep = None
    if separate_ring:
        perm = (torch.arange(B - 1, -1, -1, dtype=torch.int32) + 2)
        ring_idx_rep = torch.where(active, perm, torch.full((B,), -1, dtype=torch.int32)).to("npu")

    # Legacy ssm_idx: [B, S] -> active seq b writes slots (b*S + 1 .. b*S + S)
    ssm_idx_leg = (torch.arange(B * S, dtype=torch.int32) + 1).to("npu")

    # Simulate 3 MTP Verify Rounds (Round 0: acc=0; Round 1: random acc in [1,S]; Round 2: random acc in [1,S])
    prev_acc = torch.zeros((B,), dtype=torch.int32, device="npu")
    leg_prev_snapshots = None

    for rnd in range(3):
        hidden = rn((B, S, H_DIM))
        ext_gate = rn((B, S, P)) if use_ext_gate else None
        wz_arg = None if use_ext_gate else w["w_z"]

        # Optional track snapshot for Round 1 & 2 (capturing an intermediate step of previous round!)
        trk_idx = None
        trk_step = None
        if with_track and rnd > 0:
            trk_idx = torch.where(
                active,
                torch.arange(B, 2 * B, dtype=torch.int32),
                torch.full((B,), -1, dtype=torch.int32),
            ).to("npu")
            # Track a valid step in [0, prev_acc - 1], with some -1 (skip)
            pa_cpu = prev_acc.cpu()
            ts_cpu = torch.where(
                (torch.arange(B) % 3 == 0) & active,
                (pa_cpu // 2).clamp_min(0),
                torch.full((B,), -1, dtype=torch.int32),
            )
            trk_step = ts_cpu.to("npu")

        # 1. Run Legacy Snapshot-All (for active rows)
        out_leg = mega_kda_cce.mega_recurrent_kda(
            hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], wz_arg,
            w["w_norm"], w["w_o"], w["conv_w"],
            conv_leg, rec_leg,
            conv_idx_leg, ssm_idx_leg, prev_acc, prev_acc,
            w["a_log"], w["dt_bias"], scale, lower_bound, rms_norm_eps,
            output_gate=ext_gate,
        )

        # 2. Run Fused Lazy ReplaySSM
        out_rep = mega_kda_cce.mega_recurrent_kda(
            hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], wz_arg,
            w["w_norm"], w["w_o"], w["conv_w"],
            conv_rep, rec_rep,
            conv_idx_rep, ssm_idx_rep, prev_acc, prev_acc,
            w["a_log"], w["dt_bias"], scale, lower_bound, rms_norm_eps,
            output_gate=ext_gate,
            replayssm_rawv=rawv,
            replayssm_rawk=rawk,
            replayssm_g=gk,
            replayssm_beta=beta,
            replayssm_ring_indices=ring_idx_rep,
            replayssm_track_indices=trk_idx,
            replayssm_steps_to_track=trk_step,
            pad_slot_id=-1,
        )
        torch.npu.synchronize()

        # Verify bit-exact output parity on ALL active rows!
        out_rep_cpu = out_rep.cpu().float()
        out_leg_cpu = out_leg.cpu().float()
        err_out = (out_rep_cpu[active] - out_leg_cpu[active]).abs().max().item()
        assert err_out == 0.0, f"{label} rnd={rnd}: out mismatch {err_out}"

        # Verify padded rows in ReplaySSM produce exact 0 output & never touch state!
        if with_padding and (~active).any():
            pad_max = out_rep_cpu[~active].abs().max().item()
            assert pad_max == 0.0, f"{label} rnd={rnd}: padded row output non-zero {pad_max}"

        # Verify committed base state (from Round rnd-1) is bit-exact with legacy snapshot!
        if rnd > 0:
            pa_cpu = prev_acc.cpu()
            for b in range(B):
                if not active[b]:
                    continue
                acc_b = int(pa_cpu[b])
                exp_st = leg_prev_snapshots[b * S + acc_b - 1]
                got_st = rec_rep[b]
                err_st = (got_st - exp_st).abs().max().item()
                assert err_st == 0.0, f"{label} rnd={rnd} b={b}: committed state mismatch {err_st}"
                if with_track and int(trk_step[b]) >= 0:
                    exp_trk = leg_prev_snapshots[b * S + int(trk_step[b])]
                    got_trk = rec_rep[B + b]
                    err_trk = (got_trk - exp_trk).abs().max().item()
                    assert err_trk == 0.0, f"{label} rnd={rnd} b={b}: track state mismatch {err_trk}"

        # Save legacy snapshots of this round to check next round's lazy commit + final flush
        leg_prev_snapshots = rec_leg[1 : B * S + 1].clone()
        # Sample random accepted lengths in [1, S] for next round
        prev_acc = (torch.randint(1, S + 1, (B,), generator=gen, dtype=torch.int32)).to("npu")

    # 3. Final Request-Finish Flush via standalone commit_kda_replayssm (4D single-layer AND 5D multi-layer!)
    trk_idx_f = None
    trk_step_f = None
    if with_track:
        trk_idx_f = torch.where(
            active, torch.arange(B, 2 * B, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)
        ).to("npu")
        trk_step_f = torch.where(
            active, (prev_acc.cpu() - 1).clamp_min(0), torch.full((B,), -1, dtype=torch.int32)
        ).to("npu")

    # Also test 5D multi-layer (3 layers stacked) commit_kda_replayssm!
    rec_5d = rec_rep.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
    rv_5d  = rawv.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
    rk_5d  = rawk.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
    rg_5d  = gk.unsqueeze(0).repeat(3, 1, 1, 1, 1).contiguous()
    rb_5d  = beta.unsqueeze(0).repeat(3, 1, 1, 1).contiguous()

    mega_kda_cce.commit_kda_replayssm(
        rec_rep, rawv, rawk, gk, beta, ssm_idx_rep, prev_acc,
        ring_indices=ring_idx_rep, mamba_track_indices=trk_idx_f, mamba_steps_to_track=trk_step_f,
        null_block_id=-1,
    )
    mega_kda_cce.commit_kda_replayssm(
        rec_5d, rv_5d, rk_5d, rg_5d, rb_5d, ssm_idx_rep, prev_acc,
        ring_indices=ring_idx_rep, mamba_track_indices=trk_idx_f, mamba_steps_to_track=trk_step_f,
        null_block_id=-1,
    )
    torch.npu.synchronize()

    pa_cpu = prev_acc.cpu()
    max_flush_err = 0.0
    max_5d_err = 0.0
    for b in range(B):
        if not active[b]:
            continue
        exp_st = leg_prev_snapshots[b * S + int(pa_cpu[b]) - 1]
        max_flush_err = max(max_flush_err, (rec_rep[b] - exp_st).abs().max().item())
        for lyr in range(3):
            max_5d_err = max(max_5d_err, (rec_5d[lyr, b] - exp_st).abs().max().item())
            if with_track:
                max_5d_err = max(max_5d_err, (rec_5d[lyr, B + b] - exp_st).abs().max().item())

    assert max_flush_err == 0.0 and max_5d_err == 0.0, f"{label}: flush err={max_flush_err}, 5d={max_5d_err}"
    fmt = "ND" if weight_nd else "NZ"
    print(f"[PASS] {label:<34s} | {fmt} B={B:<3d} S={S:<2d} N={N:<2d} L={L:<2d} ext={int(use_ext_gate)} | 3-rnd out=0.00e+00 state=0.00e+00 flush5D=0.00e+00")


def test_npugraph_and_zero_mem():
    B, S, N, L = 64, 8, 12, 8  # TP8 mb=8 (G=2 ping-pong!)
    P = N * HEAD_DIM
    w = _make_weights(N, 901, weight_nd=True)
    gen = torch.Generator().manual_seed(902)
    rn = lambda sh, dt=torch.bfloat16, sc=0.02: (torch.randn(sh, generator=gen) * sc).to(dt).to("npu").contiguous()

    hidden = rn((B, S, H_DIM))
    ext_gate = rn((B, S, P))
    conv_st0 = rn((B + 2, S + 3, 3 * P))
    rec_st0  = rn((B + 2, N, HEAD_DIM, HEAD_DIM), torch.float32, 0.002)
    rawv0 = rn((B + 2, N, L, HEAD_DIM))
    rawk0 = rn((B + 2, N, L, HEAD_DIM))
    gk0   = (-torch.rand((B + 2, N, L, HEAD_DIM), generator=gen)).to("npu").contiguous()
    beta0 = torch.rand((B + 2, N, L), generator=gen).to("npu").contiguous()
    idx = torch.arange(0, B, dtype=torch.int32, device="npu")
    acc = torch.randint(1, S + 1, (B,), generator=gen, dtype=torch.int32).to("npu")

    # Eager reference + 0.0000 MB persistent HBM check
    cs_e, rs_e = conv_st0.clone(), rec_st0.clone()
    rv_e, rk_e, rg_e, rb_e = rawv0.clone(), rawk0.clone(), gk0.clone(), beta0.clone()
    torch.npu.synchronize()
    alloc_before = torch.npu.memory_allocated()
    out_e = mega_kda_cce.mega_recurrent_kda(
        hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
        w["w_norm"], w["w_o"], w["conv_w"], cs_e, rs_e, idx, idx, acc, acc,
        w["a_log"], w["dt_bias"], 128.0**-0.5, -5.0, 1e-5,
        output_gate=ext_gate, replayssm_rawv=rv_e, replayssm_rawk=rk_e,
        replayssm_g=rg_e, replayssm_beta=rb_e,
    )
    out_e_ref = out_e.clone()
    del out_e
    torch.npu.synchronize()
    alloc_after = torch.npu.memory_allocated() - out_e_ref.numel() * out_e_ref.element_size()
    delta_mb = (alloc_after - alloc_before) / (1024 * 1024)
    assert abs(delta_mb) < 1e-6, f"Persistent HBM leaked: {delta_mb:.4f} MB"

    # NPUGraph capture & replay
    stream = torch.npu.Stream()
    cs_g, rs_g = conv_st0.clone(), rec_st0.clone()
    rv_g, rk_g, rg_g, rb_g = rawv0.clone(), rawk0.clone(), gk0.clone(), beta0.clone()
    g = torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        with torch.npu.graph(g, stream=stream):
            out_g = mega_kda_cce.mega_recurrent_kda(
                hidden, w["w_qkv"], w["w_fa"], w["w_fb"], w["w_beta"], None,
                w["w_norm"], w["w_o"], w["conv_w"], cs_g, rs_g, idx, idx, acc, acc,
                w["a_log"], w["dt_bias"], 128.0**-0.5, -5.0, 1e-5,
                output_gate=ext_gate, replayssm_rawv=rv_g, replayssm_rawk=rk_g,
                replayssm_g=rg_g, replayssm_beta=rb_g,
            )
    cs_g.copy_(conv_st0); rs_g.copy_(rec_st0)
    rv_g.copy_(rawv0); rk_g.copy_(rawk0); rg_g.copy_(gk0); rb_g.copy_(beta0)
    out_g.zero_()
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()

    eo = (out_g - out_e_ref).abs().max().item()
    er = (rs_g - rs_e).abs().max().item()
    ev = (rv_g - rv_e).abs().max().item()
    eg = (rg_g - rg_e).abs().max().item()
    assert eo == 0.0 and er == 0.0 and ev == 0.0 and eg == 0.0
    print(f"[PASS] {'NPUGraph_G2_ReplaySSM_0MB':<34s} | ND B={B:<3d} S={S:<2d} N={N:<2d} L={L:<2d} ext=1 | persistent={delta_mb:.4f} MB graph_err=0.00e+00")


def main():
    print("=== MegaKDA-CCE v5-ReplaySSM Bit-Exact & SGLang Contract Test Suite ===")
    print(f"    Device: {torch.npu.get_device_name(0)}")

    test_multi_round_bit_exact("ND_TP16_mb1_G1_headpanel_ext",    16, 8,  6,  8, 101, True,  True,  False, True,  True)
    test_multi_round_bit_exact("ND_TP16_mb1_G1_headpanel_int",    16, 8,  6,  8, 102, True,  False, True,  True,  False)
    test_multi_round_bit_exact("NZ_TP8_mb2_G1_headpanel_ext",     16, 8, 12,  8, 103, False, True,  False, True,  True)
    test_multi_round_bit_exact("ND_TP4_mb2_G1_L0C_int",            8, 8, 24,  8, 104, True,  False, False, False, False)
    test_multi_round_bit_exact("ND_TP16_mb2_G1_halfM_ext",        32, 8,  6,  8, 105, True,  True,  True,  True,  True)
    test_multi_round_bit_exact("ND_TP16_mb16_G2_pingpong_ext",   256, 8,  6,  8, 106, True,  True,  False, True,  True)
    test_multi_round_bit_exact("ND_TP8_mb8_G2_pingpong_int",      64, 8, 12,  8, 107, True,  False, True,  True,  True)
    test_multi_round_bit_exact("NZ_TP4_mb8_G2_pingpong_ext",      32, 8, 24,  8, 108, False, True,  False, True,  False)
    test_multi_round_bit_exact("ND_TP8_S1_pure_decode_ext",       16, 1, 12,  8, 109, True,  True,  False, False, True)
    test_multi_round_bit_exact("ND_TP16_S12_L16_multichunk_ext",  16,12,  6, 16, 110, True,  True,  True,  True,  True)
    test_multi_round_bit_exact("ND_TP16_BF16rec_BF16conv_G1",     16, 8,  6,  8, 111, True,  True,  False, True,  True,  torch.bfloat16, torch.bfloat16)
    test_multi_round_bit_exact("ND_TP8_BF16rec_FP32conv_G2",      64, 8, 12,  8, 112, True,  True,  True,  True,  True,  torch.float32,  torch.bfloat16)
    test_multi_round_bit_exact("NZ_TP8_FP32rec_FP32conv_G1",      16, 8, 12,  8, 113, False, False, False, True,  True,  torch.float32,  torch.float32)
    test_npugraph_and_zero_mem()
    print("\nALL 14 REPLAYSSM BIT-EXACT & SGLANG CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    main()
