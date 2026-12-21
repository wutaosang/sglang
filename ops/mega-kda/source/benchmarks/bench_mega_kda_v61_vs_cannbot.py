#!/usr/bin/env python3
"""Live Head-to-Head Full-Shape Benchmark: MegaKDA v6.1 vs cannbot-dsl 0.8.0 on Ascend 950DT (32-AIC).

Evaluates ALL 18 cannbot-dsl TP shapes (TP16/TP8/TP4 x mb=1,2,4,8,16,32, S=8, H=7168, D=128, FP32 state)
across BOTH:
  - Suite A (Legacy Snapshot-All): live cannbot mega_recurrent_kda vs MegaKDA v6.1
    {BF16-NZ ext0 (1:1 exact + live accuracy check), BF16-ND ext0, BF16-NZ fused_lr, MXFP8-NZ fused_lr, MXFP8-ND fused_lr}
  - Suite B (ReplaySSM Verify): live cannbot mega_recurrent_kda_replayssm vs MegaKDA v6.1
    {BF16-NZ ext0 a=0 (1:1 exact), BF16-ND ext0 a=0, BF16-NZ ext0 a=4 (fused commit), MXFP8-NZ fused_lr a=0, MXFP8-ND fused_lr a=0}

All kernels are timed on the SAME physical NPU inside NPUGraph using identical torch.npu.Event measurement.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch_npu

HEAD_DIM = 128
H = 7168
S = 8
L_RING = 8
SCALE = 128.0 ** -0.5
LOWER_BOUND = -5.0
RMS_EPS = 1e-5
GATE_RANK = 128


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    fmt_nz = getattr(getattr(torch_npu, "Format", None), "FRACTAL_NZ", 29)
    return torch_npu.npu_format_cast(t.contiguous(), fmt_nz)


def _mk_mxfp8(t_bf16: torch.Tensor, fmt: str) -> tuple[torch.Tensor, torch.Tensor]:
    w_fp8, w_sc = torch_npu.npu_dynamic_mx_quant(
        t_bf16.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    if fmt == "nz":
        w_fp8 = _to_nz(w_fp8)
    return w_fp8, w_sc


def _clock_warmup(seconds: float = 1.2) -> None:
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device="npu")
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device="npu")
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        c = torch.matmul(a, b)
    torch.npu.synchronize()
    del a, b, c
    torch.npu.empty_cache()


def _time_graph(fn: Callable[[], torch.Tensor], inner: int, rounds: int = 5) -> float:
    stream = torch.npu.Stream()
    times: list[float] = []
    with torch.npu.stream(stream), torch.no_grad():
        for _ in range(3):
            out = fn()
        torch.npu.synchronize()
        if not bool(torch.isfinite(out).all().item()):
            raise RuntimeError("Non-finite output before NPUGraph capture!")

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            for _ in range(inner):
                out_g = fn()
        torch.npu.synchronize()

        for _ in range(3):
            g.replay()
        torch.npu.synchronize()

        for _ in range(rounds):
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record(stream)
            g.replay()
            ev1.record(stream)
            torch.npu.synchronize()
            times.append((ev0.elapsed_time(ev1) * 1000.0) / inner)
        if not bool(torch.isfinite(out_g).all().item()):
            raise RuntimeError("Non-finite output after NPUGraph replay!")
        del g, out_g, out
    times.sort()
    return statistics.median(times[: min(3, len(times))])


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = float(bf.norm().item())
    if denom == 0.0:
        return float((af - bf).abs().max().item())
    return float((af - bf).norm().item()) / denom


def bench_legacy_shape(
    cannbot_fn,
    mega_fn,
    tp: int,
    mb: int,
    rounds: int = 5,
    skip_mxfp8: bool = False,
) -> dict:
    N = 96 // tp
    B = mb * tp
    P = N * HEAD_DIM
    rows = B * S
    inner = 16 if rows <= 256 else (8 if rows <= 512 else (4 if rows <= 1024 else 2))

    gen = torch.Generator(device="cpu").manual_seed(1000 + tp * 100 + mb)

    def rcpu(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    hidden = rcpu((B, S, H)).to("npu")
    w_qkv_nd = rcpu((3 * P, H)).to("npu")
    w_fa_nd = rcpu((HEAD_DIM, H)).to("npu")
    w_fb_nd = rcpu((P, HEAD_DIM)).to("npu")
    w_beta_nd = rcpu((N, H)).to("npu")
    w_z_nd = rcpu((P, H)).to("npu")
    w_o_nd = rcpu((H, P)).to("npu")
    w_ga_nd = rcpu((GATE_RANK, H)).to("npu")
    w_gb_nd = rcpu((P, GATE_RANK)).to("npu")
    w_norm = rcpu((HEAD_DIM,), torch.float32, 0.2).to("npu")
    conv_w = rcpu((3, N, 4, HEAD_DIM)).to("npu")
    a_log = rcpu((N,), torch.float32, 0.1).to("npu")
    dt_bias = rcpu((N, HEAD_DIM), torch.float32, 0.1).to("npu")

    w_qkv_nz = _to_nz(w_qkv_nd)
    w_fa_nz = _to_nz(w_fa_nd)
    w_fb_nz = _to_nz(w_fb_nd)
    w_beta_nz = _to_nz(w_beta_nd)
    w_z_nz = _to_nz(w_z_nd)
    w_o_nz = _to_nz(w_o_nd)
    w_ga_nz = _to_nz(w_ga_nd)
    w_gb_nz = _to_nz(w_gb_nd)

    conv_st_init = rcpu((B + 1, S + 2, 3 * P)).to("npu")
    rec_st_init = rcpu((B * S + 1, N, HEAD_DIM, HEAD_DIM), torch.float32, 0.002).to("npu")
    conv_idx = (torch.arange(B, dtype=torch.int32) + 1).to("npu")
    ssm_idx = (torch.arange(B * S, dtype=torch.int32) + 1).to("npu")
    conv_acc = torch.ones((B,), dtype=torch.int32, device="npu")
    num_acc = torch.ones((B,), dtype=torch.int32, device="npu")

    # 1. Accuracy check: live cannbot-dsl vs MegaKDA v6.1 BF16-NZ ext0 (exact same inputs!)
    c_conv = conv_st_init.clone()
    c_rec = rec_st_init.clone()
    out_cb = cannbot_fn(
        hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
        w_norm, w_o_nz, conv_w, c_conv, c_rec,
        conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
        SCALE, LOWER_BOUND, RMS_EPS,
    )
    torch.npu.synchronize()

    m_conv = conv_st_init.clone()
    m_rec = rec_st_init.clone()
    out_mk = mega_fn(
        hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
        w_norm, w_o_nz, conv_w, m_conv, m_rec,
        conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
        SCALE, LOWER_BOUND, RMS_EPS,
    )
    torch.npu.synchronize()

    out_max_abs = float((out_mk.float() - out_cb.float()).abs().max().item())
    out_rel = _rel_l2(out_mk, out_cb)
    conv_rel = _rel_l2(m_conv, c_conv)
    rec_rel = _rel_l2(m_rec, c_rec)
    del out_cb, out_mk, c_conv, c_rec, m_conv, m_rec

    # 2. Timing (same NPUGraph harness, shared state buffers reset once before each mode)
    conv_st = conv_st_init.clone()
    rec_st = rec_st_init.clone()

    cb_us = _time_graph(
        lambda: cannbot_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
            w_norm, w_o_nz, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nz_ext0_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
            w_norm, w_o_nz, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nd_ext0_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nd, w_fa_nd, w_fb_nd, w_beta_nd, w_z_nd,
            w_norm, w_o_nd, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nz_lr_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, None,
            w_norm, w_o_nz, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
            output_gate_a_weight=w_ga_nz, output_gate_b_weight=w_gb_nz,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    mxfp8_nz_lr_us = math.nan
    mxfp8_nd_lr_us = math.nan
    if not skip_mxfp8:
        mx_qkv_nz, s_qkv = _mk_mxfp8(w_qkv_nd, "nz")
        mx_fa_nz, s_fa = _mk_mxfp8(w_fa_nd, "nz")
        mx_b_nz, s_b = _mk_mxfp8(w_beta_nd, "nz")
        mx_o_nz, s_o = _mk_mxfp8(w_o_nd, "nz")
        mx_ga_nz, s_ga = _mk_mxfp8(w_ga_nd, "nz")
        conv_st.copy_(conv_st_init)
        rec_st.copy_(rec_st_init)
        mxfp8_nz_lr_us = _time_graph(
            lambda: mega_fn(
                hidden, mx_qkv_nz, mx_fa_nz, w_fb_nz, mx_b_nz, None,
                w_norm, mx_o_nz, conv_w, conv_st, rec_st,
                conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
                SCALE, LOWER_BOUND, RMS_EPS,
                output_gate_a_weight=mx_ga_nz, output_gate_b_weight=w_gb_nz,
                qkv_projection_weight_scale=s_qkv,
                decay_projection_a_weight_scale=s_fa,
                beta_projection_weight_scale=s_b,
                output_projection_weight_scale=s_o,
                output_gate_a_weight_scale=s_ga,
            ),
            inner=inner, rounds=rounds,
        )
        del mx_qkv_nz, mx_fa_nz, mx_b_nz, mx_o_nz, mx_ga_nz
        time.sleep(0.05)

        mx_qkv_nd, s_qkv = _mk_mxfp8(w_qkv_nd, "nd")
        mx_fa_nd, s_fa = _mk_mxfp8(w_fa_nd, "nd")
        mx_b_nd, s_b = _mk_mxfp8(w_beta_nd, "nd")
        mx_o_nd, s_o = _mk_mxfp8(w_o_nd, "nd")
        mx_ga_nd, s_ga = _mk_mxfp8(w_ga_nd, "nd")
        conv_st.copy_(conv_st_init)
        rec_st.copy_(rec_st_init)
        mxfp8_nd_lr_us = _time_graph(
            lambda: mega_fn(
                hidden, mx_qkv_nd, mx_fa_nd, w_fb_nd, mx_b_nd, None,
                w_norm, mx_o_nd, conv_w, conv_st, rec_st,
                conv_idx, ssm_idx, conv_acc, num_acc, a_log, dt_bias,
                SCALE, LOWER_BOUND, RMS_EPS,
                output_gate_a_weight=mx_ga_nd, output_gate_b_weight=w_gb_nd,
                qkv_projection_weight_scale=s_qkv,
                decay_projection_a_weight_scale=s_fa,
                beta_projection_weight_scale=s_b,
                output_projection_weight_scale=s_o,
                output_gate_a_weight_scale=s_ga,
            ),
            inner=inner, rounds=rounds,
        )
        del mx_qkv_nd, mx_fa_nd, mx_b_nd, mx_o_nd, mx_ga_nd, s_qkv, s_fa, s_b, s_o, s_ga

    del hidden, w_qkv_nd, w_fa_nd, w_fb_nd, w_beta_nd, w_z_nd, w_o_nd, w_ga_nd, w_gb_nd
    del w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz, w_o_nz, w_ga_nz, w_gb_nz
    del conv_st_init, rec_st_init, conv_st, rec_st, w_norm, conv_w, a_log, dt_bias
    gc.collect()
    torch.npu.empty_cache()

    return dict(
        suite="legacy",
        tp=tp, mb=mb, N=N, B=B, S=S, rows=rows,
        cannbot_nz_us=cb_us,
        v61_bf16_nz_ext0_us=bf16_nz_ext0_us,
        v61_bf16_nd_ext0_us=bf16_nd_ext0_us,
        v61_bf16_nz_lr_us=bf16_nz_lr_us,
        v61_mxfp8_nz_lr_us=mxfp8_nz_lr_us,
        v61_mxfp8_nd_lr_us=mxfp8_nd_lr_us,
        speedup_bf16_nz_1to1=cb_us / bf16_nz_ext0_us,
        speedup_bf16_nd_1to1=cb_us / bf16_nd_ext0_us,
        speedup_bf16_nz_lr=cb_us / bf16_nz_lr_us,
        speedup_mxfp8_nz_lr=(cb_us / mxfp8_nz_lr_us) if not math.isnan(mxfp8_nz_lr_us) else math.nan,
        acc_out_max_abs=out_max_abs,
        acc_out_rel_l2=out_rel,
        acc_conv_rel_l2=conv_rel,
        acc_rec_rel_l2=rec_rel,
    )


def bench_replay_shape(
    cannbot_rep_fn,
    mega_fn,
    tp: int,
    mb: int,
    rounds: int = 5,
    skip_mxfp8: bool = False,
) -> dict:
    N = 96 // tp
    B = mb * tp
    P = N * HEAD_DIM
    rows = B * S
    inner = 16 if rows <= 256 else (8 if rows <= 512 else (4 if rows <= 1024 else 2))

    gen = torch.Generator(device="cpu").manual_seed(2000 + tp * 100 + mb)

    def rcpu(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    hidden = rcpu((B, S, H)).to("npu")
    w_qkv_nd = rcpu((3 * P, H)).to("npu")
    w_fa_nd = rcpu((HEAD_DIM, H)).to("npu")
    w_fb_nd = rcpu((P, HEAD_DIM)).to("npu")
    w_beta_nd = rcpu((N, H)).to("npu")
    w_z_nd = rcpu((P, H)).to("npu")
    w_o_nd = rcpu((H, P)).to("npu")
    w_ga_nd = rcpu((GATE_RANK, H)).to("npu")
    w_gb_nd = rcpu((P, GATE_RANK)).to("npu")
    w_norm = rcpu((HEAD_DIM,), torch.float32, 0.2).to("npu")
    conv_w = rcpu((3, N, 4, HEAD_DIM)).to("npu")
    a_log = rcpu((N,), torch.float32, 0.1).to("npu")
    dt_bias = rcpu((N, HEAD_DIM), torch.float32, 0.1).to("npu")

    w_qkv_nz = _to_nz(w_qkv_nd)
    w_fa_nz = _to_nz(w_fa_nd)
    w_fb_nz = _to_nz(w_fb_nd)
    w_beta_nz = _to_nz(w_beta_nd)
    w_z_nz = _to_nz(w_z_nd)
    w_o_nz = _to_nz(w_o_nd)
    w_ga_nz = _to_nz(w_ga_nd)
    w_gb_nz = _to_nz(w_gb_nd)

    conv_st_init = rcpu((B + 1, S + 2, 3 * P)).to("npu")
    rec_st_init = rcpu((B, N, HEAD_DIM, HEAD_DIM), torch.float32, 0.002).to("npu")
    conv_idx = (torch.arange(B, dtype=torch.int32) + 1).to("npu")
    ssm_idx = torch.arange(B, dtype=torch.int32, device="npu")
    conv_acc = torch.ones((B,), dtype=torch.int32, device="npu")
    num_acc0 = torch.zeros((B,), dtype=torch.int32, device="npu")
    num_acc4 = torch.full((B,), 4, dtype=torch.int32, device="npu")

    # cannbot replay buffers
    cb_u = torch.empty((B, S, N, HEAD_DIM), dtype=torch.float16, device="npu")
    cb_k = torch.empty((B, S, N, HEAD_DIM), dtype=torch.float16, device="npu")
    cb_decay = torch.empty((B, S, N, HEAD_DIM), dtype=torch.float32, device="npu")

    # MegaKDA SGLang ReplaySSM buffers
    rv = rcpu((B, N, L_RING, HEAD_DIM), torch.bfloat16, 0.01).to("npu")
    rk = rcpu((B, N, L_RING, HEAD_DIM), torch.bfloat16, 0.01).to("npu")
    rg = rcpu((B, N, L_RING, HEAD_DIM), torch.float32, 0.05).to("npu").clamp(-3.0, -0.01)
    rb = torch.full((B, N, L_RING), 0.25, dtype=torch.float32, device="npu")
    ring_idx = torch.arange(B, dtype=torch.int32, device="npu")

    # 1. Live accuracy check (verify-only a=0 vs cannbot_replayssm)
    c_conv = conv_st_init.clone()
    c_rec = rec_st_init.clone()
    out_cb = cannbot_rep_fn(
        hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
        w_norm, w_o_nz, conv_w, c_conv, c_rec, cb_u, cb_k, cb_decay,
        conv_idx, conv_acc, a_log, dt_bias, SCALE, LOWER_BOUND, RMS_EPS,
    )
    torch.npu.synchronize()

    m_conv = conv_st_init.clone()
    m_rec = rec_st_init.clone()
    out_mk = mega_fn(
        hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
        w_norm, w_o_nz, conv_w, m_conv, m_rec,
        conv_idx, ssm_idx, conv_acc, num_acc0, a_log, dt_bias,
        SCALE, LOWER_BOUND, RMS_EPS,
        replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
        replayssm_ring_indices=ring_idx,
    )
    torch.npu.synchronize()
    out_max_abs = float((out_mk.float() - out_cb.float()).abs().max().item())
    out_rel = _rel_l2(out_mk, out_cb)
    conv_rel = _rel_l2(m_conv, c_conv)
    del out_cb, out_mk, c_conv, c_rec, m_conv, m_rec

    # 2. Timing
    conv_st = conv_st_init.clone()
    rec_st = rec_st_init.clone()
    cb_us = _time_graph(
        lambda: cannbot_rep_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
            w_norm, w_o_nz, conv_w, conv_st, rec_st, cb_u, cb_k, cb_decay,
            conv_idx, conv_acc, a_log, dt_bias, SCALE, LOWER_BOUND, RMS_EPS,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nz_a0_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
            w_norm, w_o_nz, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc0, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            replayssm_ring_indices=ring_idx,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nd_a0_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nd, w_fa_nd, w_fb_nd, w_beta_nd, w_z_nd,
            w_norm, w_o_nd, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc0, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            replayssm_ring_indices=ring_idx,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    conv_st.copy_(conv_st_init)
    rec_st.copy_(rec_st_init)
    bf16_nz_a4_us = _time_graph(
        lambda: mega_fn(
            hidden, w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz,
            w_norm, w_o_nz, conv_w, conv_st, rec_st,
            conv_idx, ssm_idx, conv_acc, num_acc4, a_log, dt_bias,
            SCALE, LOWER_BOUND, RMS_EPS,
            replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
            replayssm_ring_indices=ring_idx,
        ),
        inner=inner, rounds=rounds,
    )
    time.sleep(0.05)

    mxfp8_nz_a0_us = math.nan
    mxfp8_nd_a0_us = math.nan
    if not skip_mxfp8:
        mx_qkv_nz, s_qkv = _mk_mxfp8(w_qkv_nd, "nz")
        mx_fa_nz, s_fa = _mk_mxfp8(w_fa_nd, "nz")
        mx_b_nz, s_b = _mk_mxfp8(w_beta_nd, "nz")
        mx_o_nz, s_o = _mk_mxfp8(w_o_nd, "nz")
        mx_ga_nz, s_ga = _mk_mxfp8(w_ga_nd, "nz")
        conv_st.copy_(conv_st_init)
        rec_st.copy_(rec_st_init)
        mxfp8_nz_a0_us = _time_graph(
            lambda: mega_fn(
                hidden, mx_qkv_nz, mx_fa_nz, w_fb_nz, mx_b_nz, None,
                w_norm, mx_o_nz, conv_w, conv_st, rec_st,
                conv_idx, ssm_idx, conv_acc, num_acc0, a_log, dt_bias,
                SCALE, LOWER_BOUND, RMS_EPS,
                replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                replayssm_ring_indices=ring_idx,
                output_gate_a_weight=mx_ga_nz, output_gate_b_weight=w_gb_nz,
                qkv_projection_weight_scale=s_qkv,
                decay_projection_a_weight_scale=s_fa,
                beta_projection_weight_scale=s_b,
                output_projection_weight_scale=s_o,
                output_gate_a_weight_scale=s_ga,
            ),
            inner=inner, rounds=rounds,
        )
        del mx_qkv_nz, mx_fa_nz, mx_b_nz, mx_o_nz, mx_ga_nz
        time.sleep(0.05)

        mx_qkv_nd, s_qkv = _mk_mxfp8(w_qkv_nd, "nd")
        mx_fa_nd, s_fa = _mk_mxfp8(w_fa_nd, "nd")
        mx_b_nd, s_b = _mk_mxfp8(w_beta_nd, "nd")
        mx_o_nd, s_o = _mk_mxfp8(w_o_nd, "nd")
        mx_ga_nd, s_ga = _mk_mxfp8(w_ga_nd, "nd")
        conv_st.copy_(conv_st_init)
        rec_st.copy_(rec_st_init)
        mxfp8_nd_a0_us = _time_graph(
            lambda: mega_fn(
                hidden, mx_qkv_nd, mx_fa_nd, w_fb_nd, mx_b_nd, None,
                w_norm, mx_o_nd, conv_w, conv_st, rec_st,
                conv_idx, ssm_idx, conv_acc, num_acc0, a_log, dt_bias,
                SCALE, LOWER_BOUND, RMS_EPS,
                replayssm_rawv=rv, replayssm_rawk=rk, replayssm_g=rg, replayssm_beta=rb,
                replayssm_ring_indices=ring_idx,
                output_gate_a_weight=mx_ga_nd, output_gate_b_weight=w_gb_nd,
                qkv_projection_weight_scale=s_qkv,
                decay_projection_a_weight_scale=s_fa,
                beta_projection_weight_scale=s_b,
                output_projection_weight_scale=s_o,
                output_gate_a_weight_scale=s_ga,
            ),
            inner=inner, rounds=rounds,
        )
        del mx_qkv_nd, mx_fa_nd, mx_b_nd, mx_o_nd, mx_ga_nd, s_qkv, s_fa, s_b, s_o, s_ga

    del hidden, w_qkv_nd, w_fa_nd, w_fb_nd, w_beta_nd, w_z_nd, w_o_nd, w_ga_nd, w_gb_nd
    del w_qkv_nz, w_fa_nz, w_fb_nz, w_beta_nz, w_z_nz, w_o_nz, w_ga_nz, w_gb_nz
    del conv_st_init, rec_st_init, conv_st, rec_st, cb_u, cb_k, cb_decay, rv, rk, rg, rb
    gc.collect()
    torch.npu.empty_cache()

    return dict(
        suite="replayssm",
        tp=tp, mb=mb, N=N, B=B, S=S, rows=rows,
        cannbot_nz_us=cb_us,
        v61_bf16_nz_a0_us=bf16_nz_a0_us,
        v61_bf16_nd_a0_us=bf16_nd_a0_us,
        v61_bf16_nz_a4_us=bf16_nz_a4_us,
        v61_mxfp8_nz_a0_us=mxfp8_nz_a0_us,
        v61_mxfp8_nd_a0_us=mxfp8_nd_a0_us,
        speedup_bf16_nz_a0=cb_us / bf16_nz_a0_us,
        speedup_bf16_nd_a0=cb_us / bf16_nd_a0_us,
        speedup_bf16_nz_a4=cb_us / bf16_nz_a4_us,
        speedup_mxfp8_nz_a0=(cb_us / mxfp8_nz_a0_us) if not math.isnan(mxfp8_nz_a0_us) else math.nan,
        acc_out_max_abs=out_max_abs,
        acc_out_rel_l2=out_rel,
        acc_conv_rel_l2=conv_rel,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-dir", required=True, help="Directory with libmega_kda_cce.so and mega_kda_cce.py")
    ap.add_argument("--cannbot-dir", required=True, help="Directory with cannbot080_mega_recurrent_kda*.py")
    ap.add_argument("--suites", default="legacy,replayssm", help="Comma-separated: legacy,replayssm")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--skip-mxfp8", action="store_true")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.so_dir)
    sys.path.insert(0, args.cannbot_dir)
    import mega_kda_cce
    mega_kda_cce.load_library(str(Path(args.so_dir) / "libmega_kda_cce.so"))

    import cannbot080_mega_recurrent_kda as cb_leg
    import cannbot080_mega_recurrent_kda_replayssm as cb_rep

    torch.npu.set_device(0)
    dev_name = torch.npu.get_device_name(0)
    print(f"=== Live MegaKDA v6.1 vs cannbot-dsl 0.8.0 Benchmark on {dev_name} ===")
    _clock_warmup(1.5)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    tps = [16, 8, 4]
    mbs = [1, 2, 4, 8, 16, 32]
    all_rows = []

    if "legacy" in suites:
        print("\n=== Suite A: Legacy Snapshot-All (18 shapes: TP16/TP8/TP4 x mb=1..32, S=8, FP32 state) ===")
        print(
            f"{'Shape':14s} | {'cannbot':>8s} | {'BF16-NZ':>8s} {'Spd':>6s} | "
            f"{'BF16-ND':>8s} {'Spd':>6s} | {'BF16-LR':>8s} | "
            f"{'MX-NZ':>8s} {'Spd':>6s} | {'MX-ND':>8s} | {'out_rel':>8s}"
        )
        leg_rows = []
        for tp in tps:
            for mb in mbs:
                r = bench_legacy_shape(
                    cb_leg.mega_recurrent_kda, mega_kda_cce.mega_recurrent_kda,
                    tp=tp, mb=mb, rounds=args.rounds, skip_mxfp8=args.skip_mxfp8,
                )
                leg_rows.append(r)
                all_rows.append(r)
                tag = f"TP{tp:2d}-mb{mb:<2d}(B{r['B']:<3d})"
                print(
                    f"{tag:14s} | {r['cannbot_nz_us']:8.1f} | "
                    f"{r['v61_bf16_nz_ext0_us']:8.1f} {r['speedup_bf16_nz_1to1']:5.2f}x | "
                    f"{r['v61_bf16_nd_ext0_us']:8.1f} {r['speedup_bf16_nd_1to1']:5.2f}x | "
                    f"{r['v61_bf16_nz_lr_us']:8.1f} | "
                    f"{r['v61_mxfp8_nz_lr_us']:8.1f} {r['speedup_mxfp8_nz_lr']:5.2f}x | "
                    f"{r['v61_mxfp8_nd_lr_us']:8.1f} | {r['acc_out_rel_l2']:8.2e}",
                    flush=True,
                )
        gm_nz = math.exp(sum(math.log(r["speedup_bf16_nz_1to1"]) for r in leg_rows) / len(leg_rows))
        gm_nd = math.exp(sum(math.log(r["speedup_bf16_nd_1to1"]) for r in leg_rows) / len(leg_rows))
        gm_lr = math.exp(sum(math.log(r["speedup_bf16_nz_lr"]) for r in leg_rows) / len(leg_rows))
        gm_mx = math.exp(sum(math.log(r["speedup_mxfp8_nz_lr"]) for r in leg_rows) / len(leg_rows)) if not args.skip_mxfp8 else math.nan
        print(f"GEOMEAN (18 Legacy shapes): BF16-NZ 1:1={gm_nz:.2f}x, BF16-ND 1:1={gm_nd:.2f}x, BF16-LR={gm_lr:.2f}x, MXFP8-NZ-LR={gm_mx:.2f}x")

    if "replayssm" in suites:
        print("\n=== Suite B: ReplaySSM Verify (18 shapes: TP16/TP8/TP4 x mb=1..32, S=8, FP32 state) ===")
        print(
            f"{'Shape':14s} | {'cb-Rep':>8s} | {'BF16-NZ0':>8s} {'Spd':>6s} | "
            f"{'BF16-ND0':>8s} {'Spd':>6s} | {'BF16-a4':>8s} {'Spd':>6s} | "
            f"{'MX-NZ0':>8s} {'Spd':>6s} | {'MX-ND0':>8s} | {'out_rel':>8s}"
        )
        rep_rows = []
        for tp in tps:
            for mb in mbs:
                r = bench_replay_shape(
                    cb_rep.mega_recurrent_kda_replayssm, mega_kda_cce.mega_recurrent_kda,
                    tp=tp, mb=mb, rounds=args.rounds, skip_mxfp8=args.skip_mxfp8,
                )
                rep_rows.append(r)
                all_rows.append(r)
                tag = f"TP{tp:2d}-mb{mb:<2d}(B{r['B']:<3d})"
                print(
                    f"{tag:14s} | {r['cannbot_nz_us']:8.1f} | "
                    f"{r['v61_bf16_nz_a0_us']:8.1f} {r['speedup_bf16_nz_a0']:5.2f}x | "
                    f"{r['v61_bf16_nd_a0_us']:8.1f} {r['speedup_bf16_nd_a0']:5.2f}x | "
                    f"{r['v61_bf16_nz_a4_us']:8.1f} {r['speedup_bf16_nz_a4']:5.2f}x | "
                    f"{r['v61_mxfp8_nz_a0_us']:8.1f} {r['speedup_mxfp8_nz_a0']:5.2f}x | "
                    f"{r['v61_mxfp8_nd_a0_us']:8.1f} | {r['acc_out_rel_l2']:8.2e}",
                    flush=True,
                )
        gm_nz = math.exp(sum(math.log(r["speedup_bf16_nz_a0"]) for r in rep_rows) / len(rep_rows))
        gm_nd = math.exp(sum(math.log(r["speedup_bf16_nd_a0"]) for r in rep_rows) / len(rep_rows))
        gm_a4 = math.exp(sum(math.log(r["speedup_bf16_nz_a4"]) for r in rep_rows) / len(rep_rows))
        gm_mx = math.exp(sum(math.log(r["speedup_mxfp8_nz_a0"]) for r in rep_rows) / len(rep_rows)) if not args.skip_mxfp8 else math.nan
        print(f"GEOMEAN (18 ReplaySSM shapes): BF16-NZ a=0={gm_nz:.2f}x, BF16-ND a=0={gm_nd:.2f}x, BF16-NZ a=4(fused)={gm_a4:.2f}x, MXFP8-NZ-LR a=0={gm_mx:.2f}x")

    with open(args.out_json, "w") as f:
        json.dump({"device": dev_name, "rows": all_rows}, f, indent=2)
    keys = sorted({k for r in all_rows for k in r.keys()})
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved JSON: {args.out_json}")
    print(f"Saved CSV : {args.out_csv}")


if __name__ == "__main__":
    main()
