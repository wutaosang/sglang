#!/usr/bin/env python3
"""Gate 2 verification for KDA-TP fused sequence-level Gather MegaKDA.

Verifies:
  1. Bit-exact (0.000e+00) equivalence between Unfused reference (4+1+2 ops matching kda_tp.py)
     and Fused single-op MegaKDA across:
       - TP8 N=12, H=7168, r=128
       - n in {16, 32, 64, 128, 256} x T in {1, 6} x {ND, NZ}
       - acc in {a0, a3, a6, mixed} (T=6) and {a0, a1} (T=1)
       - occupancy: full (count=n), 75% valid + 25% pad, count=1, count=0 (all pad)
       - sentinel (-1) mode vs explicit seq_pad_mask / seq_out_zero_mask (bool & uint8)
       - int32 vs int64 gather indices
       - out=None vs pre-allocated in-place out (2D & 3D, pre-poisoned!)
       - asymmetric B_in != B != B_out, B_in=0 all-pad, query_start_loc with trailing width==0
       - src-only, dst-only, and BF16 hidden_states fallback
  2. NZ == ND == 0.000e+00 bit-exact cross-format parity.
  3. Static NPUGraph capture-once + in-place GPU hot-switch across
     count = 128 -> 90 -> 17 -> 0 -> 100 (both ND and NZ), asserting
     Graph == Eager == 0.000e+00 and 0.0000 MB VRAM leak.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, Optional, Tuple

import torch
import torch_npu


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(t.contiguous(), 29)


def _bit_diff(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, int]:
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    assert a.dtype == b.dtype, f"dtype mismatch: {a.dtype} vs {b.dtype}"
    if a.numel() == 0:
        return 0.0, 0
    max_abs = float((a.float() - b.float()).abs().max().item())
    if a.dtype == torch.bfloat16:
        nbits = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    elif a.dtype == torch.float32:
        nbits = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    else:
        nbits = int((a != b).sum().item())
    return max_abs, nbits


def _make_mxfp8_weight(
    rows: int, cols: int, dev: torch.device, seed: int, as_nz: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_bf16 = (torch.randn(rows, cols, generator=g, dtype=torch.float32) * (1.0 / math.sqrt(cols))).to(
        torch.bfloat16
    ).to(dev)
    w_fp8, w_sc = torch_npu.npu_dynamic_mx_quant(w_bf16, axis=-1, dst_type=torch_npu.float8_e4m3fn)
    if as_nz:
        w_fp8 = _to_nz(w_fp8)
    return w_fp8.contiguous() if not as_nz else w_fp8, w_sc.contiguous()


def _make_bf16_weight(
    rows: int, cols: int, dev: torch.device, seed: int, as_nz: bool, scale: float = 0.05
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = (torch.randn(rows, cols, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).to(dev)
    return _to_nz(w) if as_nz else w.contiguous()


def build_layer_weights(N: int, H: int, r: int, dev: torch.device, seed: int, as_nz: bool) -> Dict[str, torch.Tensor]:
    P = N * 128
    w_qkv, w_qkv_sc = _make_mxfp8_weight(3 * P, H, dev, seed + 1, as_nz)
    w_fa, w_fa_sc = _make_mxfp8_weight(128, H, dev, seed + 2, as_nz)
    w_fb = _make_bf16_weight(P, 128, dev, seed + 3, as_nz, scale=0.04)
    w_beta, w_beta_sc = _make_mxfp8_weight(N, H, dev, seed + 4, as_nz)
    w_o, w_o_sc = _make_mxfp8_weight(H, P, dev, seed + 5, as_nz)
    w_ga, w_ga_sc = _make_mxfp8_weight(r, H, dev, seed + 6, as_nz)
    w_gb = _make_bf16_weight(P, r, dev, seed + 7, as_nz, scale=0.04)

    g = torch.Generator(device="cpu").manual_seed(seed + 8)
    norm_w = (1.0 + 0.1 * torch.randn(128, generator=g, dtype=torch.float32)).to(dev)
    conv_w = (torch.randn(3, N, 4, 128, generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
    A_log = (torch.randn(N, generator=g, dtype=torch.float32) * 0.2 - 1.5).to(dev)
    dt_bias = (torch.randn(N, 128, generator=g, dtype=torch.float32) * 0.1 - 0.5).to(dev)
    return {
        "w_qkv": w_qkv, "w_qkv_sc": w_qkv_sc,
        "w_fa": w_fa, "w_fa_sc": w_fa_sc,
        "w_fb": w_fb,
        "w_beta": w_beta, "w_beta_sc": w_beta_sc,
        "w_o": w_o, "w_o_sc": w_o_sc,
        "w_ga": w_ga, "w_ga_sc": w_ga_sc,
        "w_gb": w_gb,
        "norm_w": norm_w, "conv_w": conv_w,
        "A_log": A_log, "dt_bias": dt_bias,
    }


def make_pools(
    pool_size: int, N: int, L_conv: int, L_ring: int, dev: torch.device, seed: int
) -> Dict[str, torch.Tensor]:
    P = N * 128
    g = torch.Generator(device="cpu").manual_seed(seed)
    conv_state = (torch.randn(pool_size, L_conv, 3 * P, generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(dev)
    rec_state = (torch.randn(pool_size, N, 128, 128, generator=g, dtype=torch.float32) * 0.15).to(torch.bfloat16).to(dev)
    rawv = (torch.randn(pool_size, N, L_ring, 128, generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(dev)
    rawk = (torch.randn(pool_size, N, L_ring, 128, generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(dev)
    ring_g = (-torch.rand(pool_size, N, L_ring, 128, generator=g, dtype=torch.float32) * 1.5 - 0.05).to(dev)
    ring_beta = (torch.rand(pool_size, N, L_ring, generator=g, dtype=torch.float32) * 0.5 + 0.05).to(dev)
    return {
        "conv_state": conv_state,
        "rec_state": rec_state,
        "rawv": rawv,
        "rawk": rawk,
        "ring_g": ring_g,
        "ring_beta": ring_beta,
    }


def clone_pools(pools: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in pools.items()}


def make_input_mxfp8(B_in: int, S: int, H: int, dev: torch.device, seed: int, as_3d: bool = False):
    if B_in == 0:
        shape_x = (0, S, H) if as_3d else (0, H)
        shape_sc = (0, S, H // 32) if as_3d else (0, H // 32)
        return (
            torch.empty(shape_x, dtype=torch.float8_e4m3fn, device=dev),
            torch.empty(shape_sc, dtype=torch.uint8, device=dev),
            torch.empty(shape_x, dtype=torch.bfloat16, device=dev),
        )
    g = torch.Generator(device="cpu").manual_seed(seed)
    x_bf16 = (torch.randn(B_in * S, H, generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).to(dev)
    x_fp8, x_sc = torch_npu.npu_dynamic_mx_quant(x_bf16, axis=-1, dst_type=torch_npu.float8_e4m3fn)
    if as_3d:
        return x_fp8.view(B_in, S, H).contiguous(), x_sc.view(B_in, S, H // 32).contiguous(), x_bf16.view(B_in, S, H).contiguous()
    return x_fp8.contiguous(), x_sc.contiguous(), x_bf16.contiguous()


def call_mega_kda(
    x: torch.Tensor,
    x_sc: Optional[torch.Tensor],
    w: Dict[str, torch.Tensor],
    pools: Dict[str, torch.Tensor],
    conv_idx: torch.Tensor,
    ssm_idx: torch.Tensor,
    ring_idx: torch.Tensor,
    acc: torch.Tensor,
    S: int,
    qsl: Optional[torch.Tensor] = None,
    seq_gather_src: Optional[torch.Tensor] = None,
    seq_gather_dst: Optional[torch.Tensor] = None,
    seq_pad_mask: Optional[torch.Tensor] = None,
    seq_out_zero_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.cce.mega_recurrent_kda(
        x,
        w["w_qkv"],
        w["w_fa"],
        w["w_fb"],
        w["w_beta"],
        None,
        w["norm_w"],
        w["w_o"],
        w["conv_w"],
        pools["conv_state"],
        pools["rec_state"],
        conv_idx,
        ssm_idx,
        acc,
        acc,
        w["A_log"],
        w["dt_bias"],
        1.0 / math.sqrt(128.0),
        -5.0,
        1e-5,
        None,
        pools["rawv"],
        pools["rawk"],
        pools["ring_g"],
        pools["ring_beta"],
        ring_idx,
        None,
        None,
        -1,
        None,
        None,
        None,
        None,
        w["w_ga"],
        w["w_gb"],
        qsl,
        S,
        w["w_qkv_sc"],
        w["w_fa_sc"],
        w["w_beta_sc"],
        w["w_o_sc"],
        w["w_ga_sc"],
        x_sc,
        0,
        seq_gather_src,
        seq_gather_dst,
        seq_pad_mask,
        seq_out_zero_mask,
        out,
    )


def unfused_kda_tp_ref(
    x_in: torch.Tensor,
    x_sc_in: Optional[torch.Tensor],
    w: Dict[str, torch.Tensor],
    pools: Dict[str, torch.Tensor],
    conv_idx: torch.Tensor,
    ssm_idx: torch.Tensor,
    ring_idx: torch.Tensor,
    acc: torch.Tensor,
    S: int,
    H: int,
    B: int,
    B_in: int,
    B_out: int,
    qsl: Optional[torch.Tensor],
    src: Optional[torch.Tensor],
    dst: Optional[torch.Tensor],
    pad_mask: Optional[torch.Tensor],
    out_zero_mask: Optional[torch.Tensor],
    out_is_3d: bool,
) -> torch.Tensor:
    dev = x_in.device
    is_3d = (x_in.dim() == 3)
    # Step 3: sequence-level input gather + pad zeroing (strictly matching kda_tp.py)
    if src is not None:
        valid_src = (src >= 0) & (src < B_in)
        if pad_mask is not None:
            valid_src = valid_src & (pad_mask == 0)
        if B_in > 0:
            safe_src = src.clamp(0, B_in - 1).to(torch.long)
            if x_sc_in is not None:
                x_3d_u8 = x_in.view(torch.uint8).view(B_in, S, H)
                sc_3d_u8 = x_sc_in.view(torch.uint8).view(B_in, S, H // 32)
                x_pk_u8 = x_3d_u8.index_select(0, safe_src)
                sc_pk_u8 = sc_3d_u8.index_select(0, safe_src)
                if not bool(valid_src.all().item()):
                    m3 = valid_src.view(B, 1, 1)
                    x_pk_u8 = torch.where(m3, x_pk_u8, torch.zeros_like(x_pk_u8))
                    sc_pk_u8 = torch.where(m3, sc_pk_u8, torch.zeros_like(sc_pk_u8))
                x_pk = x_pk_u8.view(x_in.dtype)
                sc_pk = sc_pk_u8.view(x_sc_in.dtype)
                x_mid = x_pk if is_3d else x_pk.reshape(B * S, H)
                sc_mid = sc_pk if is_3d else sc_pk.reshape(B * S, H // 32)
            else:
                x_3d = x_in.view(B_in, S, H)
                x_pk = x_3d.index_select(0, safe_src)
                if not bool(valid_src.all().item()):
                    m3 = valid_src.view(B, 1, 1)
                    x_pk = torch.where(m3, x_pk, torch.zeros_like(x_pk))
                x_mid = x_pk if is_3d else x_pk.reshape(B * S, H)
                sc_mid = None
        else:
            if x_sc_in is not None:
                x_mid = torch.zeros((B, S, H) if is_3d else (B * S, H), dtype=x_in.dtype, device=dev)
                sc_mid = torch.zeros((B, S, H // 32) if is_3d else (B * S, H // 32), dtype=x_sc_in.dtype, device=dev)
            else:
                x_mid = torch.zeros((B, S, H) if is_3d else (B * S, H), dtype=x_in.dtype, device=dev)
                sc_mid = None
    else:
        x_mid = x_in
        sc_mid = x_sc_in

    # Step 4: MegaKDA core.
    #   - When qsl is None (standard KDA-TP static equal-length S), pass 2D [B*S, H] + uniform qsl
    #     matching kda_tp.py production invocation (activates identical uniform_2d / is_b128_s6 / is_b256_s6 paths).
    #   - When qsl is provided (e.g. trailing width==0), pass 3D [B, S, H] + qsl so each seq keeps fixed S-row stride.
    if qsl is None:
        x_kda = x_mid.reshape(B * S, H)
        sc_kda = sc_mid.reshape(B * S, H // 32) if sc_mid is not None else None
        qsl_eff = torch.arange(0, (B + 1) * S, S, dtype=torch.int32, device=dev)
        partial = call_mega_kda(
            x_kda, sc_kda, w, pools, conv_idx, ssm_idx, ring_idx, acc, S, qsl=qsl_eff
        ).view(B, S, H)
    else:
        x_kda = x_mid.view(B, S, H)
        sc_kda = sc_mid.view(B, S, H // 32) if sc_mid is not None else None
        partial = call_mega_kda(
            x_kda, sc_kda, w, pools, conv_idx, ssm_idx, ring_idx, acc, S, qsl=qsl
        )  # [B, S, H]

    # Step 5: sequence-level output gather + width==0 zeroing (strictly matching kda_tp.py)
    if dst is not None:
        valid_dst = (dst >= 0) & (dst < B)
        if out_zero_mask is not None:
            valid_dst = valid_dst & (out_zero_mask == 0)
        if B > 0:
            safe_dst = dst.clamp(0, B - 1).to(torch.long)
            rs = partial.index_select(0, safe_dst)
            if not bool(valid_dst.all().item()):
                m3 = valid_dst.view(B_out, 1, 1)
                rs = torch.where(m3, rs, torch.zeros_like(rs))
        else:
            rs = torch.zeros((B_out, S, H), dtype=torch.bfloat16, device=dev)
    else:
        rs = partial
    return rs if out_is_3d else rs.reshape(B_out * S, H)


def make_case_routing(
    B_in: int,
    B: int,
    B_out: int,
    count: int,
    pool_size: int,
    acc_mode: str,
    S: int,
    idx_dtype: torch.dtype,
    mask_mode: str,
    dev: torch.device,
    seed: int,
    with_qsl: bool = False,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Permuted src mapping for valid [0..count-1]
    if B_in > 0 and count > 0:
        perm_in = torch.randperm(B_in, generator=g)
        valid_src_vals = perm_in[torch.arange(count) % B_in]
    else:
        valid_src_vals = torch.empty(0, dtype=torch.long)

    src_cpu = torch.full((B,), -1, dtype=torch.long)
    if count > 0:
        src_cpu[:count] = valid_src_vals

    pad_mask_cpu = None
    if mask_mode in ("bool", "uint8"):
        # Put valid-looking indices in pad positions too, relying on pad_mask to zero them!
        if B_in > 0:
            src_cpu[count:] = torch.randint(0, B_in, (B - count,), generator=g)
        else:
            src_cpu[count:] = 0
        pad_mask_cpu = torch.zeros((B,), dtype=torch.bool if mask_mode == "bool" else torch.uint8)
        pad_mask_cpu[count:] = True if mask_mode == "bool" else 1

    # Output gather mapping [B_out]: mix valid [0..count-1] (permuted!) and zeroed slots
    dst_cpu = torch.full((B_out,), -1, dtype=torch.long)
    out_zero_cpu = None
    out_valid_n = min(B_out, count) if count > 0 else 0
    if out_valid_n > 0:
        perm_out_pos = torch.randperm(B_out, generator=g)[:out_valid_n]
        perm_src_b = torch.randperm(count, generator=g)
        dst_cpu[perm_out_pos] = perm_src_b[torch.arange(out_valid_n) % count]
        out_is_zero = torch.ones((B_out,), dtype=torch.bool)
        out_is_zero[perm_out_pos] = False
    else:
        out_is_zero = torch.ones((B_out,), dtype=torch.bool)

    if mask_mode in ("bool", "uint8"):
        # Populate valid-looking dst indices in zeroed entries so mask MUST take effect!
        if B > 0:
            dst_cpu[out_is_zero] = torch.randint(0, B, (int(out_is_zero.sum().item()),), generator=g)
        else:
            dst_cpu[out_is_zero] = 0
        out_zero_cpu = out_is_zero if mask_mode == "bool" else out_is_zero.to(torch.uint8)

    # Distinct state pool slots for valid sequences, -1 for pad sequences
    slot_perm = torch.randperm(pool_size, generator=g)
    conv_idx_cpu = torch.full((B,), -1, dtype=torch.long)
    ssm_idx_cpu = torch.full((B,), -1, dtype=torch.long)
    ring_idx_cpu = torch.full((B,), -1, dtype=torch.long)
    if count > 0:
        slots = slot_perm[:count]
        conv_idx_cpu[:count] = slots
        ssm_idx_cpu[:count] = slots
        ring_idx_cpu[:count] = slots

    qsl_cpu = None
    if with_qsl:
        # Build query_start_loc with width=S for [0..count-1] and width=0 for [count..B-1],
        # AND assign non-negative pool slots to pad entries to verify width==0 protects them!
        qsl_cpu = torch.zeros((B + 1,), dtype=torch.long)
        for b in range(B):
            qsl_cpu[b + 1] = qsl_cpu[b] + (S if b < count else 0)
        if count < B and pool_size > count:
            extra_slots = slot_perm[count : min(B, pool_size)]
            n_ex = extra_slots.numel()
            conv_idx_cpu[count : count + n_ex] = extra_slots
            ssm_idx_cpu[count : count + n_ex] = extra_slots
            ring_idx_cpu[count : count + n_ex] = extra_slots

    acc_cpu = torch.zeros((B,), dtype=torch.long)
    if acc_mode == "a0":
        acc_cpu.fill_(0)
    elif acc_mode == "a1":
        acc_cpu[:count].fill_(1)
    elif acc_mode == "a3":
        acc_cpu[:count].fill_(3)
    elif acc_mode == "a6":
        acc_cpu[:count].fill_(6)
    elif acc_mode == "mixed":
        vals = torch.tensor([0, 1, 3, 6] if S >= 6 else [0, 1], dtype=torch.long)
        acc_cpu[:count] = vals[torch.arange(count) % vals.numel()]
    else:
        raise ValueError(f"Unknown acc_mode={acc_mode}")

    return (
        src_cpu.to(dtype=idx_dtype, device=dev),
        dst_cpu.to(dtype=idx_dtype, device=dev),
        None if pad_mask_cpu is None else pad_mask_cpu.to(dev),
        None if out_zero_cpu is None else out_zero_cpu.to(dev),
        conv_idx_cpu.to(dtype=idx_dtype, device=dev),
        ssm_idx_cpu.to(dtype=idx_dtype, device=dev),
        ring_idx_cpu.to(dtype=idx_dtype, device=dev),
        acc_cpu.to(dtype=idx_dtype, device=dev),
        None if qsl_cpu is None else qsl_cpu.to(dtype=idx_dtype, device=dev),
    )


def run_single_case(
    name: str,
    w_nd: Dict[str, torch.Tensor],
    w_nz: Optional[Dict[str, torch.Tensor]],
    pools_base: Dict[str, torch.Tensor],
    B_in: int,
    B: int,
    B_out: int,
    S: int,
    H: int,
    count: int,
    acc_mode: str,
    idx_dtype: torch.dtype,
    mask_mode: str,
    use_out_buf: bool,
    out_3d: bool,
    in_3d: bool,
    dev: torch.device,
    seed: int,
    with_qsl: bool = False,
    bf16_hidden: bool = False,
    src_only: bool = False,
    dst_only: bool = False,
) -> Dict[str, float]:
    pool_size = pools_base["conv_state"].size(0)
    x_fp8, x_sc, x_bf16 = make_input_mxfp8(B_in, S, H, dev, seed + 100, as_3d=in_3d)
    x_in = x_bf16 if bf16_hidden else x_fp8
    sc_in = None if bf16_hidden else x_sc

    src, dst, pad_m, out_z_m, conv_idx, ssm_idx, ring_idx, acc, qsl = make_case_routing(
        B_in, B, B_out, count, pool_size, acc_mode, S, idx_dtype, mask_mode, dev, seed + 200, with_qsl=with_qsl
    )
    if src_only:
        dst = None
        out_z_m = None
        B_out = B
    if dst_only:
        src = None
        pad_m = None
        assert B_in == B

    results = {}
    nd_fused_out = None
    nd_fused_pools = None
    for fmt_name, w in (("ND", w_nd), ("NZ", w_nz)):
        if w is None:
            continue
        p_ref = clone_pools(pools_base)
        p_fus = clone_pools(pools_base)

        out_is_3d_eff = out_3d if use_out_buf else in_3d
        ref_out = unfused_kda_tp_ref(
            x_in, sc_in, w, p_ref, conv_idx, ssm_idx, ring_idx, acc, S, H, B, B_in, B_out,
            qsl, src, dst, pad_m, out_z_m, out_is_3d=out_is_3d_eff
        )

        out_buf = None
        if use_out_buf:
            out_shape = (B_out, S, H) if out_3d else (B_out * S, H)
            out_buf = torch.full(out_shape, 3.5, dtype=torch.bfloat16, device=dev)

        fus_out = call_mega_kda(
            x_in, sc_in, w, p_fus, conv_idx, ssm_idx, ring_idx, acc, S,
            qsl=qsl,
            seq_gather_src=src,
            seq_gather_dst=dst,
            seq_pad_mask=pad_m,
            seq_out_zero_mask=out_z_m,
            out=out_buf,
        )
        if use_out_buf:
            assert fus_out.data_ptr() == out_buf.data_ptr(), f"{name}[{fmt_name}]: out buffer not reused in-place!"

        torch.npu.synchronize()

        checks = [("out", fus_out, ref_out)] + [(k, p_fus[k], p_ref[k]) for k in p_ref]
        max_all = 0.0
        bits_all = 0
        for cname, a, b in checks:
            md, nb = _bit_diff(a, b)
            max_all = max(max_all, md)
            bits_all += nb
            if md != 0.0 or nb != 0:
                raise AssertionError(
                    f"FAIL {name}[{fmt_name}] field={cname}: max_abs={md:.3e} diff_bits={nb}"
                )
        if count == 0:
            # All-pad invariant: output MUST be exact zero and pools MUST equal initial pools_base!
            if fus_out.numel() > 0:
                z_max = float(fus_out.float().abs().max().item())
                assert z_max == 0.0, f"FAIL {name}[{fmt_name}]: count=0 non-zero out {z_max}"
            for k in pools_base:
                md, nb = _bit_diff(p_fus[k], pools_base[k])
                assert md == 0.0 and nb == 0, f"FAIL {name}[{fmt_name}]: count=0 mutated {k}!"

        results[fmt_name] = (max_all, bits_all)
        if fmt_name == "ND":
            nd_fused_out = fus_out
            nd_fused_pools = p_fus
        elif nd_fused_out is not None:
            md, nb = _bit_diff(fus_out, nd_fused_out)
            if md != 0.0 or nb != 0:
                raise AssertionError(f"FAIL {name} NZ-vs-ND out mismatch: max_abs={md:.3e} diff_bits={nb}")
            for k in nd_fused_pools:
                md, nb = _bit_diff(p_fus[k], nd_fused_pools[k])
                if md != 0.0 or nb != 0:
                    raise AssertionError(f"FAIL {name} NZ-vs-ND {k} mismatch: max_abs={md:.3e} diff_bits={nb}")
    return results


def run_npugraph_hot_switch_test(
    w: Dict[str, torch.Tensor], fmt_name: str, N: int, H: int, dev: torch.device
) -> Tuple[float, float]:
    B = 128
    B_in = 128
    B_out = 128
    S = 6
    pool_size = 260
    pools_init = make_pools(pool_size, N, S + 3, 16, dev, seed=7777)

    # Static GPU buffers captured ONCE into NPUGraph
    x_fp8, x_sc, _ = make_input_mxfp8(B_in, S, H, dev, seed=8888, as_3d=False)
    src = torch.zeros((B,), dtype=torch.int32, device=dev)
    dst = torch.zeros((B_out,), dtype=torch.int32, device=dev)
    pad_m = torch.zeros((B,), dtype=torch.bool, device=dev)
    out_z_m = torch.zeros((B_out,), dtype=torch.bool, device=dev)
    conv_idx = torch.full((B,), -1, dtype=torch.int32, device=dev)
    ssm_idx = torch.full((B,), -1, dtype=torch.int32, device=dev)
    ring_idx = torch.full((B,), -1, dtype=torch.int32, device=dev)
    acc = torch.zeros((B,), dtype=torch.int32, device=dev)
    rs_buf = torch.zeros((B_out * S, H), dtype=torch.bfloat16, device=dev)
    pools_g = clone_pools(pools_init)

    # Initial capture values (count=128)
    s0, d0, pm0, oz0, ci0, si0, ri0, a0, _ = make_case_routing(
        B_in, B, B_out, 128, pool_size, "a3", S, torch.int32, "bool", dev, seed=9000
    )
    src.copy_(s0); dst.copy_(d0); pad_m.copy_(pm0); out_z_m.copy_(oz0)
    conv_idx.copy_(ci0); ssm_idx.copy_(si0); ring_idx.copy_(ri0); acc.copy_(a0)

    # Warmup on capture stream (2 runs) before capture
    cap_stream = torch.npu.Stream()
    with torch.npu.stream(cap_stream):
        for _ in range(2):
            pools_tmp = clone_pools(pools_init)
            call_mega_kda(
                x_fp8, x_sc, w, pools_tmp, conv_idx, ssm_idx, ring_idx, acc, S,
                seq_gather_src=src, seq_gather_dst=dst,
                seq_pad_mask=pad_m, seq_out_zero_mask=out_z_m, out=rs_buf,
            )
    cap_stream.synchronize()
    del pools_tmp
    torch.npu.synchronize()

    # Reset pools_g and capture ONCE
    for k in pools_g:
        pools_g[k].copy_(pools_init[k])
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=cap_stream):
        call_mega_kda(
            x_fp8, x_sc, w, pools_g, conv_idx, ssm_idx, ring_idx, acc, S,
            seq_gather_src=src, seq_gather_dst=dst,
            seq_pad_mask=pad_m, seq_out_zero_mask=out_z_m, out=rs_buf,
        )
    torch.npu.synchronize()

    # Hot-switch schedule WITHOUT re-capturing: count = 128 -> 90 -> 17 -> 0 -> 100
    schedule = [
        (128, "a0", "sentinel", 9101),
        (90,  "a3", "bool",     9102),
        (17,  "a6", "bool",     9103),
        (0,   "a3", "bool",     9104),
        (100, "mixed", "bool",  9105),
    ]

    max_diff_all = 0.0
    for step_idx, (cnt, acc_m, mm, sd) in enumerate(schedule):
        # Generate new input & routing and copy IN-PLACE into captured GPU buffers
        xn, scn, _ = make_input_mxfp8(B_in, S, H, dev, seed=sd + 50, as_3d=False)
        sn, dn, pmn, ozn, cin, sin, rin, an, _ = make_case_routing(
            B_in, B, B_out, cnt, pool_size, acc_m, S, torch.int32,
            "bool", dev, seed=sd
        )
        if mm == "sentinel":
            # Also exercise negative sentinel while mask is all-False
            pmn.zero_()
            ozn.zero_()
            if cnt < B:
                sn[cnt:] = -1
        x_fp8.copy_(xn)
        x_sc.copy_(scn)
        src.copy_(sn)
        dst.copy_(dn)
        pad_m.copy_(pmn)
        out_z_m.copy_(ozn)
        conv_idx.copy_(cin)
        ssm_idx.copy_(sin)
        ring_idx.copy_(rin)
        acc.copy_(an)
        rs_buf.fill_(7.25)  # Poison output buffer before replay
        for k in pools_g:
            pools_g[k].copy_(pools_init[k])
        torch.npu.synchronize()

        g.replay()
        torch.npu.synchronize()

        # Compare against fresh Eager fused
        pools_e = clone_pools(pools_init)
        eager_out = torch.full((B_out * S, H), -4.5, dtype=torch.bfloat16, device=dev)
        call_mega_kda(
            x_fp8, x_sc, w, pools_e, conv_idx, ssm_idx, ring_idx, acc, S,
            seq_gather_src=src, seq_gather_dst=dst,
            seq_pad_mask=pad_m, seq_out_zero_mask=out_z_m, out=eager_out,
        )
        torch.npu.synchronize()

        md, nb = _bit_diff(rs_buf, eager_out)
        max_diff_all = max(max_diff_all, md)
        assert md == 0.0 and nb == 0, f"NPUGraph[{fmt_name}] step={step_idx} count={cnt} out diff={md} bits={nb}"
        for k in pools_g:
            md_s, nb_s = _bit_diff(pools_g[k], pools_e[k])
            max_diff_all = max(max_diff_all, md_s)
            assert md_s == 0.0 and nb_s == 0, f"NPUGraph[{fmt_name}] step={step_idx} count={cnt} {k} diff={md_s}"
        if cnt == 0:
            assert float(rs_buf.float().abs().max().item()) == 0.0
            for k in pools_g:
                md_z, nb_z = _bit_diff(pools_g[k], pools_init[k])
                assert md_z == 0.0 and nb_z == 0
        del pools_e, eager_out, xn, scn, sn, dn, pmn, ozn, cin, sin, rin, an

    # Pure 30x replay VRAM leak test (strictly zero allocations inside NPUGraph replay)
    torch.npu.synchronize()
    mem_before = torch.npu.memory_allocated(dev)
    for _ in range(30):
        g.replay()
    torch.npu.synchronize()
    mem_after = torch.npu.memory_allocated(dev)
    leak_mb = (mem_after - mem_before) / (1024.0 * 1024.0)
    assert leak_mb == 0.0, f"NPUGraph[{fmt_name}] VRAM leak detected: {leak_mb:.4f} MB"
    print(f"  [PASS] NPUGraph[{fmt_name}] hot-switch (128->90->17->0->100 + 30x replay): max_diff={max_diff_all:.3e}, leak={leak_mb:.4f} MB", flush=True)
    return max_diff_all, leak_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, help="Path to libmega_kda_cce.so")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    torch.ops.load_library(args.so)
    print(f"[Gate2] Loaded {args.so} on {dev}")

    N, H, r = 12, 7168, 128
    w_nd = build_layer_weights(N, H, r, dev, seed=1000, as_nz=False)
    w_nz = build_layer_weights(N, H, r, dev, seed=1000, as_nz=True)
    pools_big = make_pools(280, N, 10, 16, dev, seed=2000)

    t0 = time.time()
    n_pass = 0

    # 1. Core KDA-TP bucket matrix: n in {16, 32, 64, 128, 256} x T in {1, 6} x {ND, NZ}
    for n in (16, 32, 64, 128, 256):
        for S in (1, 6):
            acc_list = ("a0", "a1") if S == 1 else ("a0", "a3", "a6")
            counts = [n, (3 * n) // 4, 1, 0]
            for acc_m in acc_list:
                for ci, cnt in enumerate(counts):
                    # Cycle mask_mode, idx_dtype, and out_buf across the matrix so every combo is hit!
                    mask_m = ("sentinel", "bool", "uint8", "sentinel")[ci]
                    idtype = torch.int32 if ((ci + S) % 2 == 0) else torch.int64
                    use_out = (ci % 2 == 1)
                    out_3d = (ci == 3)
                    cname = f"n{n}_T{S}_{acc_m}_c{cnt}_{mask_m}_{'i32' if idtype==torch.int32 else 'i64'}_out{int(use_out)}"
                    print(f"  [RUN ] {cname}", flush=True)
                    run_single_case(
                        cname, w_nd, w_nz, pools_big,
                        B_in=n, B=n, B_out=n, S=S, H=H, count=cnt,
                        acc_mode=acc_m, idx_dtype=idtype, mask_mode=mask_m,
                        use_out_buf=use_out, out_3d=out_3d, in_3d=False,
                        dev=dev, seed=3000 + n_pass * 17,
                    )
                    n_pass += 1
            print(f"  [PASS] Bucket n={n:3d} T={S} ({len(acc_list)*len(counts)} cases x ND/NZ, NZ==ND==0.000e+00)")

    # 2. Extra edge & semantic tests
    edge_cases = [
        # (name, B_in, B, B_out, S, count, acc, idtype, mask, use_out, out_3d, in_3d, with_qsl, bf16, src_only, dst_only)
        ("asym_B144_128_160_T6_a3", 144, 128, 160, 6, 96, "a3", torch.int32, "sentinel", True, False, False, False, False, False, False),
        ("asym_B96_128_64_T6_mixed", 96, 128, 64, 6, 72, "mixed", torch.int64, "bool", True, True, False, False, False, False, False),
        ("asym_B_in0_allpad_T6", 0, 128, 128, 6, 0, "a3", torch.int32, "sentinel", True, False, False, False, False, False, False),
        ("qsl_width0_B128_T6_a3", 128, 128, 128, 6, 96, "a3", torch.int32, "sentinel", True, False, False, True, False, False, False),
        ("qsl_width0_B128_T6_a0", 128, 128, 128, 6, 96, "a0", torch.int64, "uint8", False, False, False, True, False, False, False),
        ("qsl_width0_B256_T6_a3", 256, 256, 256, 6, 192, "a3", torch.int32, "bool", True, False, False, True, False, False, False),
        ("qsl_width0_B64_T6_a3", 64, 64, 64, 6, 48, "a3", torch.int32, "sentinel", True, False, False, True, False, False, False),
        ("qsl_width0_B128_T1_a1", 128, 128, 128, 1, 100, "a1", torch.int32, "bool", True, False, False, True, False, False, False),
        ("src_only_B128_T6_a3", 140, 128, 128, 6, 100, "a3", torch.int32, "sentinel", False, False, False, False, False, True, False),
        ("dst_only_B128_T6_a3", 128, 128, 140, 6, 100, "a3", torch.int32, "bool", True, False, False, False, False, False, True),
        ("in3d_out3d_B128_T6_a3", 128, 128, 128, 6, 96, "a3", torch.int32, "uint8", True, True, True, False, False, False, False),
        ("bf16_hidden_B128_T6_a3", 128, 128, 128, 6, 96, "a3", torch.int32, "sentinel", True, False, False, False, True, False, False),
        ("bf16_hidden_B32_T6_a3", 32, 32, 32, 6, 24, "a3", torch.int64, "bool", False, False, False, False, True, False, False),
        ("bf16_hidden_B128_T1_a1", 128, 128, 128, 1, 100, "a1", torch.int32, "uint8", True, False, False, False, True, False, False),
        ("small_B16_T6_mixed_u8", 16, 16, 16, 6, 12, "mixed", torch.int64, "uint8", True, False, False, True, False, False, False),
    ]
    for cfg in edge_cases:
        (cname, b_in, b, b_out, s, cnt, am, idt, mm, uo, o3d, i3d, wq, bf16, so, do) = cfg
        print(f"  [RUN ] Edge {cname}", flush=True)
        run_single_case(
            cname, w_nd, w_nz, pools_big,
            B_in=b_in, B=b, B_out=b_out, S=s, H=H, count=cnt,
            acc_mode=am, idx_dtype=idt, mask_mode=mm,
            use_out_buf=uo, out_3d=o3d, in_3d=i3d,
            dev=dev, seed=5000 + n_pass * 19,
            with_qsl=wq, bf16_hidden=bf16, src_only=so, dst_only=do,
        )
        n_pass += 1
        print(f"  [PASS] Edge {cname} (ND/NZ bit-exact 0.000e+00, NZ==ND)")

    # 3. Static NPUGraph hot-switch test (ND & NZ)
    run_npugraph_hot_switch_test(w_nd, "ND", N, H, dev)
    run_npugraph_hot_switch_test(w_nz, "NZ", N, H, dev)

    elapsed = time.time() - t0
    print(f"\n[Gate2 ALL PASS] {n_pass} matrix+edge cases (x ND/NZ = {n_pass*2} runs) + 2 NPUGraph hot-switch tests PASS (0.000e+00) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
