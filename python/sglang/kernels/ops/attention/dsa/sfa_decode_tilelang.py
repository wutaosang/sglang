# coding=utf-8
"""Compact Pure-TileLang SFA Decode (Raw-BF16 / Comp-MXFP8, H=128) for Ascend 950DT."""
from __future__ import annotations
import os
import threading
from functools import lru_cache
import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout, make_ascend_l0c_layout
import torch
import torch_npu  # noqa: F401
_DEFAULT_MIX_CORES, _MX_ROW_WIDTH = 32, 528
_INVALID_IDX_U32, _MAX_MX_STRIDE, _NEG_INF_F32 = 2147483648, 4067200, -3.4028234663852886e38
_PB_CAP, _BT_CAP_HYBRID, _BT_CAP_M128, _BT_CAP_T1, _BT_CAP_M64_WAVE, _MAX_SK_SLOTS = 1024, 2048, 2112, 3072, 8192, 64
_PASS_CONFIGS = {"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True}
_COMPILE_FLAGS_SK = ["-Ofast", "-DNO_OVERLAP_IN_MULTI_REPEAT", "-mllvm", "-enable-hiipu-vf-loop-unroll", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables"]
_COMPILE_FLAGS = _COMPILE_FLAGS_SK[:4] + ["-mllvm", "-cce-aicore-hwloops-enhanced", "-mllvm", "-cce-dyn-kernel-stack-size=true"] + _COMPILE_FLAGS_SK[4:]

# --- Section 1: Shared Sync & Flag Helpers (RewriteFlagToBuf Safe) ---
@T.macro
def _sync_pair_wait(pipe: str, flag):
    T.ascend_cross_core_wait_flag(4, pipe, flag)
    T.ascend_cross_core_wait_flag(4, pipe, flag + 16)
@T.macro
def _sync_pair_set(pipe: str, flag):
    T.ascend_cross_core_set_flag(4, pipe, flag)
    T.ascend_cross_core_set_flag(4, pipe, flag + 16)
@T.macro
def _manual_sync(event: str, ev_id: int):
    T.ascend_set_flag(event, ev_id)
    T.ascend_wait_flag(event, ev_id)
@T.macro
def _set_flag_b2(event: str, base: int, bit):
    if bit == 0:
        T.ascend_set_flag(event, base)
    else:
        T.ascend_set_flag(event, base + 1)
@T.macro
def _wait_flag_b2(event: str, base: int, bit):
    if bit == 0:
        T.ascend_wait_flag(event, base)
    else:
        T.ascend_wait_flag(event, base + 1)
@T.macro
def _flag_b4(is_set: bool, pipe: str, slot4):
    if slot4 == 0:
        T.ascend_set_flag(pipe, 0) if is_set else T.ascend_wait_flag(pipe, 0)
    elif slot4 == 1:
        T.ascend_set_flag(pipe, 1) if is_set else T.ascend_wait_flag(pipe, 1)
    elif slot4 == 2:
        T.ascend_set_flag(pipe, 2) if is_set else T.ascend_wait_flag(pipe, 2)
    else:
        T.ascend_set_flag(pipe, 7) if is_set else T.ascend_wait_flag(pipe, 7)
def _mod2(x):
    return T.min(T.max(x & 1, 0), 1)
@T.macro
def vf_init_ov(ov_ub):
    with T.SimdVF():
        m1 = T.simd.pset(32, "PAT_VL1")
        T.simd.vsts(ov_ub[0], T.simd.vdup(T.uint32(0), "uint32", m1), m1, extent=1)

# --- Section 2: Shared AIV Page-Prep, SmallPS 3-Stage GM Prep & MXFP8 Gather ---
@T.macro
def _vf_pack_pairs_tflag(v_out, tok_ring, tf_ub, s_out, col_off, half_mode: bool):
    m_all = T.simd.pset(32, "PAT_VL32") if half_mode else T.simd.pset(32)
    m_pair = T.simd.pset(32, "PAT_VL16") if half_mode else T.simd.pset(32, "PAT_VL32")
    m1 = T.simd.pset(32, "PAT_VL1")
    d0, d1 = T.simd.vdintlv(v_out, v_out)
    lo, hi = T.simd.vmin(d0, d1, m_pair), T.simd.vmax(d0, d1, m_pair)
    packed, _u = T.simd.vintlv(lo, hi)
    if half_mode:
        T.simd.vsts(tok_ring[s_out, col_off], packed, m_all, extent=32)
    else:
        T.simd.vsts(tok_ring[s_out, 0], packed, m_all)
    inv_b = T.simd.vshls(T.simd.vshrs(hi, T.uint32(31), m_pair), T.uint32(30), m_pair)
    big_s = T.simd.vsel(T.simd.vdup(T.uint32(1), "uint32", m_pair), T.simd.vdup(T.uint32(0), "uint32", m_pair), T.simd.vcmps(T.simd.vsub(hi, lo, m_pair), T.uint32(_MAX_MX_STRIDE), m_pair, op="gt"))
    fl = T.simd.vcmax(T.simd.vor(inv_b, big_s, m_pair), m_pair)
    if half_mode:
        T.simd.vsts(tf_ub[s_out, 0], fl, m1, "ONEPT_B32")
    else:
        T.simd.vsts(tf_ub[s_out, 0], fl, m1, extent=1)
@T.macro
def _vf_nonpow2_bid(safe_c, ps_v, one_u, inv_ps, mask):
    bid = T.reinterpret("uint32x64", T.simd.vcvt(T.simd.vmuls(T.simd.vcvt(T.reinterpret("int32x64", safe_c), "float32", mask, round="ROUND_R"), inv_ps, mask), "int32", mask, round="ROUND_Z", sat=False))
    prod = T.simd.vmul(bid, ps_v, mask)
    gt_m = T.simd.vcmp(prod, safe_c, mask, op="gt")
    bid, prod = T.simd.vsel(T.simd.vsub(bid, one_u, mask), bid, gt_m), T.simd.vsel(T.simd.vsub(prod, ps_v, mask), prod, gt_m)
    return T.simd.vsel(T.simd.vadd(bid, one_u, mask), bid, T.simd.vcmp(T.simd.vsub(safe_c, prod, mask), ps_v, mask, op="ge"))
@T.macro
def vf_ring_prep(ps_mode: str, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, first_tile, slot, ntiles: int, ring_mask: int = 7):
    with T.SimdVF():
        m64 = T.simd.pset(32)
        inv_v, zero_u = T.simd.vdup(T.uint32(_INVALID_IDX_U32), "uint32", m64), T.simd.vdup(T.uint32(0), "uint32", m64)
        if ps_mode == "nonpow2":
            one_u64, ps_v = T.simd.vdup(T.uint32(1), "uint32", m64), T.simd.vdup(ps_u, "uint32", m64)
        else:
            pmask_v = T.simd.vdup(T.uint32(127) if ps_mode == "ps128" else page_mask, "uint32", m64)
        for t in T.serial(ntiles):
            v_out = T.alloc_var("uint32x64", init=inv_v)
            if has_bt != 0:
                c_u32 = T.reinterpret("uint32x64", T.simd.vld(ci_ub[(first_tile + t) * 64]))
                ok_c = T.simd.vcmps(c_u32, max_comp_u32, m64, op="lt")
                if ps_mode == "nonpow2":
                    safe_c = T.simd.vsel(c_u32, zero_u, ok_c)
                    bid = _vf_nonpow2_bid(safe_c, ps_v, one_u64, inv_ps, m64)
                    pb_u32 = T.reinterpret("uint32x64", T.simd.vgather2(bt_ub[0], bid, m64))
                    phys = T.simd.vadd(T.simd.vmul(pb_u32, ps_v, m64), T.simd.vsub(safe_c, T.simd.vmul(bid, ps_v, m64), m64), m64)
                else:
                    sh = T.uint32(7) if ps_mode == "ps128" else p_shift_u
                    pb_u32 = T.reinterpret("uint32x64", T.simd.vgather2(bt_ub[0], T.simd.vsel(T.simd.vshrs(c_u32, sh, m64), zero_u, ok_c), m64))
                    phys = T.simd.vor(T.simd.vshls(pb_u32, sh, m64), T.simd.vand(c_u32, pmask_v, m64), m64)
                v_out = T.simd.vsel(T.simd.vsel(phys, inv_v, ok_c), inv_v, T.simd.vcmps(pb_u32, num_blocks_u32, m64, op="lt"))
            _vf_pack_pairs_tflag(v_out, tok_ring, tf_ub, ((slot + t) & ring_mask) if ring_mask > 0 else 0, 0, False)
@T.macro
def vf_gm_s1_half(is_pow2: bool, ci_ub, tok_ring, bid_ub, max_comp_u32, ps_u, page_shift, inv_ps, ci_tile, p_slot, s_out, sid_off32):
    with T.SimdVF():
        m32, m16, m1 = T.simd.pset(32, "PAT_VL32"), T.simd.pset(32, "PAT_VL16"), T.simd.pset(32, "PAT_VL1")
        c_u32 = T.reinterpret("uint32x64", T.simd.vld(ci_ub[ci_tile * 64 + sid_off32]))
        c_key = T.simd.vsel(c_u32, T.simd.vdup(T.uint32(0xFFFFFFFF), "uint32", m32), T.simd.vcmps(c_u32, max_comp_u32, m32, op="lt"))
        dc0, dc1 = T.simd.vdintlv(c_key, c_key)
        c_sorted, _u = T.simd.vintlv(T.simd.vmin(dc0, dc1, m16), T.simd.vmax(dc0, dc1, m16))
        T.simd.vsts(tok_ring[s_out, sid_off32], c_sorted, m32, extent=32)
        safe_c = T.simd.vsel(c_sorted, T.simd.vdup(T.uint32(0), "uint32", m32), T.simd.vcmps(c_sorted, max_comp_u32, m32, op="lt"))
        if is_pow2:
            bid_u = T.simd.vshrs(safe_c, T.Cast("uint32", page_shift), m32)
        else:
            bid_u = _vf_nonpow2_bid(safe_c, T.simd.vdup(ps_u, "uint32", m32), T.simd.vdup(T.uint32(1), "uint32", m32), inv_ps, m32)
        db0, db1 = T.simd.vdintlv(bid_u, bid_u)
        b_hi = T.simd.vmax(db0, db1, m16)
        b_pack, _u2 = T.simd.vintlv(db0, b_hi)
        T.simd.vsts(bid_ub[p_slot, 0], b_pack, m32, extent=32)
        T.simd.vsts(bid_ub[p_slot, 32], T.simd.vcmin(db0, m16), m1, "ONEPT_B32")
        T.simd.vsts(bid_ub[p_slot, 40], T.simd.vcmax(b_hi, m16), m1, "ONEPT_B32")
@T.macro
def gm_stage_b_half(BlkTable, pb_ub, pb_pair_dst, bid_ub, bid_ub64, bt_row, has_bt, max_bpr_i64, p_slot, pb_slot, ri_ub, ri_ub_u32):
    if has_bt == 0:
        ri_ub[24 + p_slot], ri_ub_u32[28 + p_slot] = 0, T.uint32(0)
    else:
        min_bid = T.alloc_var("uint32", init=bid_ub[p_slot, 32])
        span, ri_ub_u32[28 + p_slot] = bid_ub[p_slot, 40] - min_bid, min_bid
        if span < T.uint32(_PB_CAP):
            ri_ub[24 + p_slot], cnt = 1, T.Cast("int32", span + T.uint32(1))
            T.copy(BlkTable[bt_row, T.Cast("int32", min_bid) : T.Cast("int32", min_bid) + cnt], pb_ub[pb_slot, :cnt], l2_cache_ctrl="normal_lv")
        else:
            ri_ub[24 + p_slot], row_off = 0, T.Cast("int64", bt_row) * max_bpr_i64
            for i in T.unroll(16, unroll_factor=4):
                p64 = T.alloc_var("uint64", init=bid_ub64[p_slot, i])
                lo, hi = T.Cast("uint32", p64), T.Cast("uint32", p64 >> T.uint64(32))
                T.copy(T.StridedTensor((T.int64(1) << 40, 2, 1), (1, T.Cast("int64", hi - lo), 1), "int32", data=BlkTable.data)[row_off + T.Cast("int64", lo), :2, 0:1], pb_pair_dst[pb_slot, i, :2, 0:1], l2_cache_ctrl="normal_lv")
@T.macro
def vf_gm_s2_half(is_pow2: bool, pb_ub, bid_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, ps_u, page_shift, has_bt, use_contig, min_bid, p_slot, pb_slot, s_out, sid_off32):
    with T.SimdVF():
        m32 = T.simd.pset(32, "PAT_VL32")
        inv_v = T.simd.vdup(T.uint32(_INVALID_IDX_U32), "uint32", m32)
        v_out = T.alloc_var("uint32x64", init=inv_v)
        if has_bt != 0:
            c_sorted = T.simd.vld(tok_ring[s_out, sid_off32])
            ok_s = T.simd.vcmps(c_sorted, max_comp_u32, m32, op="lt")
            safe_c, b_pack = T.simd.vsel(c_sorted, T.simd.vdup(T.uint32(0), "uint32", m32), ok_s), T.simd.vld(bid_ub[p_slot, 0])
            pb_idx = T.alloc_var("uint32x64", init=T.simd.vshls(T.reinterpret("uint32x64", T.simd.vci(0, "int32")), T.uint32(3), m32))
            if use_contig != 0:
                pb_idx = T.simd.vsub(b_pack, T.simd.vdup(min_bid, "uint32", m32), m32)
            pb_u32 = T.reinterpret("uint32x64", T.simd.vgather2(pb_ub[pb_slot, 0], pb_idx, m32))
            if is_pow2:
                sh_u = T.Cast("uint32", page_shift)
                phys = T.simd.vor(T.simd.vshls(pb_u32, sh_u, m32), T.simd.vand(safe_c, T.simd.vdup((T.uint32(1) << sh_u) - T.uint32(1), "uint32", m32), m32), m32)
            else:
                ps_v = T.simd.vdup(ps_u, "uint32", m32)
                phys = T.simd.vadd(T.simd.vmul(pb_u32, ps_v, m32), T.simd.vsub(safe_c, T.simd.vmul(b_pack, ps_v, m32), m32), m32)
            v_out = T.simd.vsel(T.simd.vsel(phys, inv_v, ok_s), inv_v, T.simd.vcmps(pb_u32, num_blocks_u32, m32, op="lt"))
        _vf_pack_pairs_tflag(v_out, tok_ring, tf_ub, s_out, sid_off32, True)
@T.macro
def s4_fill_other_vm(tok_ring, score_slot, other_off32, other_vm_u32):
    for kk in T.serial(32):
        tok_ring[score_slot, other_off32 + kk] = T.if_then_else(((other_vm_u32 >> T.Cast("uint32", kk)) & T.uint32(1)) != T.uint32(0), T.uint32(0), T.uint32(_INVALID_IDX_U32))
    _manual_sync("S_V", 0)
@T.macro
def _copy_mx_pair(CompKV, comp_num_rows, lo, hi, raw8, slot, row_dst, kv_l2_ctrl: str, guarded: bool, raw8_max_slot: int = -1):
    s_dst = T.min(T.max(slot, 0), raw8_max_slot) if raw8_max_slot >= 0 else slot
    if (not guarded) or ((hi - lo) <= T.uint32(_MAX_MX_STRIDE)):
        T.copy(T.StridedTensor((comp_num_rows, 2, 528), (528, T.Cast("int64", hi - lo) * 528, 1), "uint8", data=CompKV.data)[T.Cast("int64", lo), :2, :], raw8[s_dst, row_dst : row_dst + 2, :528], l2_cache_ctrl=kv_l2_ctrl)
    else:
        comp_rows = T.StridedTensor((comp_num_rows, 528), (528, 1), "uint8", data=CompKV.data)
        T.copy(comp_rows[T.Cast("int64", lo), :], raw8[s_dst, row_dst, :528], l2_cache_ctrl=kv_l2_ctrl)
        T.copy(comp_rows[T.Cast("int64", hi), :], raw8[s_dst, row_dst + 1, :528], l2_cache_ctrl=kv_l2_ctrl)
@T.macro
def ring_gather_mx(sid, slot, ring_slot, CompKV, comp_num_rows, tok_ring64, tf_ub, raw8, out_tk, kv_l2_ctrl: str, n_pairs: int = 16, pair_off: int = 0, write_tk: bool = True, raw8_max_slot: int = -1, full_unroll: bool = False):
    inv_u32, tflag, base16 = T.uint32(_INVALID_IDX_U32), T.alloc_var("uint32", init=tf_ub[ring_slot, 0]), sid * 16 + pair_off
    if tflag == T.uint32(0):
        for i in (T.unroll(n_pairs) if full_unroll else T.unroll(n_pairs, unroll_factor=4)):
            p64 = T.alloc_var("uint64", init=tok_ring64[ring_slot, base16 + i])
            _copy_mx_pair(CompKV, T.int64(1) << 40, T.Cast("uint32", p64), T.Cast("uint32", p64 >> T.uint64(32)), raw8, slot, (pair_off + i) * 2, kv_l2_ctrl, False, raw8_max_slot)
        if write_tk:
            out_tk[slot] = 0
    elif tflag < T.uint32(0x40000000):
        for i in T.serial(n_pairs):
            p64 = T.alloc_var("uint64", init=tok_ring64[ring_slot, base16 + i])
            _copy_mx_pair(CompKV, comp_num_rows, T.Cast("uint32", p64), T.Cast("uint32", p64 >> T.uint64(32)), raw8, slot, (pair_off + i) * 2, kv_l2_ctrl, True, raw8_max_slot)
        if write_tk:
            out_tk[slot] = 0
    else:
        any_v, comp_rows = T.alloc_var("int32", init=0), T.StridedTensor((comp_num_rows, 528), (528, 1), "uint8", data=CompKV.data)
        s_dst = T.min(T.max(slot, 0), raw8_max_slot) if raw8_max_slot >= 0 else slot
        for i in T.serial(n_pairs):
            p64 = T.alloc_var("uint64", init=tok_ring64[ring_slot, base16 + i])
            lo, hi = T.Cast("uint32", p64), T.Cast("uint32", p64 >> T.uint64(32))
            if lo < inv_u32:
                any_v = 1
                if hi < inv_u32:
                    _copy_mx_pair(CompKV, comp_num_rows, lo, hi, raw8, slot, (pair_off + i) * 2, kv_l2_ctrl, True, raw8_max_slot)
                else:
                    T.copy(comp_rows[T.Cast("int64", lo), :], raw8[s_dst, (pair_off + i) * 2, :528], l2_cache_ctrl=kv_l2_ctrl)
        if write_tk:
            out_tk[slot] = T.if_then_else(any_v != 0, 1, 2)

# --- Section 3: Shared AIV MXFP8 Unpack, N2 Step & Pure-NZ Softmax ---
@T.macro
def vf_unpack_mx_to_nz(masked: bool, slot, ring_slot, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, rows: int = 32, row_base: int = 0):
    with T.SimdVF():
        m8, m16, m32 = T.simd.pset(8), T.simd.pset(16), T.simd.pset(32)
        if masked:
            m32_vl = T.simd.pset(32, "PAT_VL32")
            T.simd.vsts(rm_ub[0], T.simd.vsel(T.simd.vdup(T.uint32(0xFFFF), "uint32", m32), T.simd.vdup(T.uint32(0), "uint32", m32), T.simd.vcmps(T.simd.vld(tok_ring[ring_slot, sid * 32]), T.uint32(_INVALID_IDX_U32), m32, op="lt")), m32_vl, extent=32)
        seq_u16 = T.reinterpret("uint16x128", T.simd.vci(0, "int16"))
        keep_low = T.simd.vcmps(T.simd.vand(seq_u16, T.simd.vdup(T.uint16(1), "uint16", m16), m16), T.uint16(0), m16, op="eq")
        scale_idx = T.simd.vadd(seq_u16, T.simd.vmuls(T.simd.vshrs(seq_u16, T.uint16(4), m16), T.uint16(528), m16), m16)
        v_one, v_nan = T.simd.vdup(T.uint16(1), "uint16", m16), T.simd.vdup(T.uint16(0x7FC0), "uint16", m16)
        for g_off in T.unroll(rows // 8):
            g = (row_base // 8) + g_off
            exp_u16 = T.simd.vgather2(raw8[slot, g * 8, 512], scale_idx, m16)
            bits = T.simd.vsel(v_nan, T.simd.vshls(T.simd.vmax(exp_u16, v_one, m16), T.uint16(7), m16), T.simd.vcmps(exp_u16, T.uint16(255), m16, op="eq"))
            s_lo, s_hi = T.simd.vintlv(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", bits))
            T.simd.vsts(sc_bf[g * 256], s_lo, m16)
            T.simd.vsts(sc_bf[g * 256 + 128], s_hi, m16)
        T.simd.mem_bar("VST_VLD")
        for r_off in T.serial(rows):
            row = row_base + r_off
            if masked:
                row_mask = T.simd.vld(rm_ub16[row * 2], "BRC_B16")
            for chunk in T.unroll(4):
                fp8 = T.reinterpret("float8_e4m3fnx256", T.simd.vld(raw8[slot, row, chunk * 128], "UNPK_B8"))
                joined = T.simd.vsel(T.reinterpret("uint16x128", T.simd.vshrs(T.reinterpret("uint32x64", T.simd.vcvt(fp8, "float32", m8, part=0)), T.uint32(16), m32)), T.reinterpret("uint16x128", T.simd.vcvt(fp8, "float32", m8, part=2)), keep_low)
                val = T.simd.vmul(T.reinterpret("bfloat16x128", joined), T.simd.vld(sc_bf[row * 32 + chunk * 8], "E2B_B16"), m16)
                if masked:
                    val = T.reinterpret("bfloat16x128", T.simd.vand(T.reinterpret("uint16x128", val), row_mask, m16))
                T.simd.vsstb(val, nz[row, chunk * 128], 33 << 16, m16)
@T.macro
def vf_zero_nz(nz, rows: int = 32):
    with T.SimdVF():
        m16 = T.simd.pset(16)
        z = T.simd.vdup(T.bfloat16(0.0), "bfloat16", m16)
        for row in T.serial(rows):
            for c in T.unroll(4):
                T.simd.vsstb(z, nz[row, c * 128], 33 << 16, m16)
@T.macro
def aiv_n2_step(slot2, ring_slot, l1_slot_expr, l1_flag, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, kv_l1, tile_kind, use_b4: bool = False, l1_max_slot: int = 2):
    if use_b4:
        _flag_b4(False, "MTE2_V", slot2)
    else:
        _wait_flag_b2("MTE2_V", 0, slot2)
    T.ascend_wait_flag("MTE3_V", 2)
    tk = tile_kind[slot2]
    if tk == 0:
        vf_unpack_mx_to_nz(False, slot2, ring_slot, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz)
    elif tk == 2:
        vf_zero_nz(nz)
    else:
        vf_unpack_mx_to_nz(True, slot2, ring_slot, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz)
    if use_b4:
        _flag_b4(True, "V_MTE2", slot2)
    else:
        _set_flag_b2("V_MTE2", 0, slot2)
    T.ascend_set_flag("V_MTE3", 2)
    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", l1_flag)
    T.ascend_wait_flag("V_MTE3", 2)
    T.dual_copy(nz[:32, :], kv_l1[T.min(T.max(l1_slot_expr, 0), l1_max_slot), :, :])
    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", l1_flag)
    T.ascend_set_flag("MTE3_V", 2)
@T.macro
def vf_softmax_nz(is_first: bool, all_valid: bool, M_half: int, lg_slot, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst_flat, has_raw3: bool = False, raw_vm=None, sraw_flat=None, praw_flat=None, is_p1=None):
    inv_u32 = T.uint32(_INVALID_IDX_U32)
    cs = T.if_then_else(is_p1, 1024, 512) if M_half == 0 else (M_half * 16)
    with T.SimdVF():
        full, m16_32, m8, m16 = T.simd.pset(32), T.simd.pset(32, "PAT_VL16"), T.simd.pset(32, "PAT_VL8"), T.simd.pset(16)
        z64, neg_inf = T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(_NEG_INF_F32), "float32", full)
        if has_raw3:
            mod16 = T.simd.vand(T.reinterpret("uint32x64", T.simd.vci(0, "int32")), T.simd.vdup(T.uint32(15), "uint32", full), full)
            raw_ok = T.simd.vcmps(T.simd.vand(T.simd.vshl(T.simd.vdup(T.uint32(1), "uint32", full), T.reinterpret("int32x64", mod16), full), T.simd.vdup(raw_vm, "uint32", full), full), T.uint32(0), full, op="ne")
        if not all_valid:
            for col in T.unroll(4):
                q16 = T.simd.vld(T.access_ptr(tok_ring[score_slot, col * 16], "r", extent=16))
                for rep in T.unroll(4):
                    T.simd.vsts(mask_tmp[col * 64 + rep * 16], q16, m16_32, extent=16)
            T.simd.mem_bar("VST_VLD")
            mk0, mk1 = T.simd.vcmps(T.simd.vld(mask_tmp[0]), inv_u32, full, op="lt"), T.simd.vcmps(T.simd.vld(mask_tmp[64]), inv_u32, full, op="lt")
            mk2, mk3 = T.simd.vcmps(T.simd.vld(mask_tmp[128]), inv_u32, full, op="lt"), T.simd.vcmps(T.simd.vld(mask_tmp[192]), inv_u32, full, op="lt")
        if is_first:
            for r in (T.serial(T.if_then_else(is_p1, 16, 8)) if M_half == 0 else T.unroll(M_half // 4, unroll_factor=2)):
                x0, x1 = T.simd.vld(lg_flat[lg_slot, r * 64]), T.simd.vld(lg_flat[lg_slot, cs + r * 64])
                x2, x3 = T.simd.vld(lg_flat[lg_slot, 2 * cs + r * 64]), T.simd.vld(lg_flat[lg_slot, 3 * cs + r * 64])
                if not all_valid:
                    x0, x1, x2, x3 = T.simd.vsel(x0, neg_inf, mk0), T.simd.vsel(x1, neg_inf, mk1), T.simd.vsel(x2, neg_inf, mk2), T.simd.vsel(x3, neg_inf, mk3)
                rm_v = T.simd.vmax(T.simd.vmax(x0, x1, full), T.simd.vmax(x2, x3, full), full)
                if has_raw3:
                    rm_v = T.simd.vmax(rm_v, T.simd.vsel(T.simd.vld(sraw_flat[r * 64]), neg_inf, raw_ok), full)
                T.simd.vsts(rmax_ub[r * 8], T.simd.vcgmax(rm_v, full), m8, extent=8)
            T.simd.mem_bar("VST_VLD")
            for half in (T.serial(T.if_then_else(is_p1, 2, 1)) if M_half == 0 else T.unroll(M_half // 32)):
                d0, d1 = T.simd.vdintlv(T.simd.vld(rmax_ub[half * 64]), T.simd.vld(rmax_ub[half * 64]))
                new_m, _u = T.simd.vintlv(T.simd.vmax(d0, d1, full), T.simd.vmax(d0, d1, full))
                if all_valid and (not has_raw3):
                    T.simd.vsts(scmax_ub[half * 64], T.simd.vmuls(new_m, scale, full), full)
                else:
                    T.simd.vsts(scmax_ub[half * 64], T.simd.vsel(neg_inf, T.simd.vmuls(new_m, scale, full), T.simd.vcmps(new_m, T.float32(-1.0e38), full, op="le")), full)
            T.simd.mem_bar("VST_VLD")
        for r in T.serial(T.if_then_else(is_p1, 8, 4) if M_half == 0 else (M_half // 8)):
            rm0, rm1 = T.simd.vld(scmax_ub[r * 16], "E2B_B32"), T.simd.vld(scmax_ub[r * 16 + 8], "E2B_B32")
            p00, p01 = T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, r * 128]), scale, full), rm0, full), T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, r * 128 + 64]), scale, full), rm1, full)
            p10, p11 = T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, cs + r * 128]), scale, full), rm0, full), T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, cs + r * 128 + 64]), scale, full), rm1, full)
            if not all_valid:
                p00, p01, p10, p11 = T.simd.vsel(p00, z64, mk0), T.simd.vsel(p01, z64, mk0), T.simd.vsel(p10, z64, mk1), T.simd.vsel(p11, z64, mk1)
            for cb, pa, pb in ((0, p00, p01), (1, p10, p11)):
                _lo, bf = T.simd.vdintlv(T.reinterpret("bfloat16x128", pa), T.reinterpret("bfloat16x128", pb))
                T.simd.vsts(s_dst_flat[cb * cs + r * 128], bf, m16)
            s0_lo, s1_lo = T.simd.vadd(p00, p10, full), T.simd.vadd(p01, p11, full)
            p20, p21 = T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, 2 * cs + r * 128]), scale, full), rm0, full), T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, 2 * cs + r * 128 + 64]), scale, full), rm1, full)
            p30, p31 = T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, 3 * cs + r * 128]), scale, full), rm0, full), T.simd.vexpdif(T.simd.vmuls(T.simd.vld(lg_flat[lg_slot, 3 * cs + r * 128 + 64]), scale, full), rm1, full)
            if not all_valid:
                p20, p21, p30, p31 = T.simd.vsel(p20, z64, mk2), T.simd.vsel(p21, z64, mk2), T.simd.vsel(p30, z64, mk3), T.simd.vsel(p31, z64, mk3)
            for cb, pa, pb in ((2, p20, p21), (3, p30, p31)):
                _lo, bf = T.simd.vdintlv(T.reinterpret("bfloat16x128", pa), T.reinterpret("bfloat16x128", pb))
                T.simd.vsts(s_dst_flat[cb * cs + r * 128], bf, m16)
            a0, a1 = T.simd.vadd(s0_lo, T.simd.vadd(p20, p30, full), full), T.simd.vadd(s1_lo, T.simd.vadd(p21, p31, full), full)
            if has_raw3:
                pr0, pr1 = T.simd.vsel(T.simd.vexpdif(T.simd.vmuls(T.simd.vld(sraw_flat[r * 128]), scale, full), rm0, full), z64, raw_ok), T.simd.vsel(T.simd.vexpdif(T.simd.vmuls(T.simd.vld(sraw_flat[r * 128 + 64]), scale, full), rm1, full), z64, raw_ok)
                _lr, bfr = T.simd.vdintlv(T.reinterpret("bfloat16x128", pr0), T.reinterpret("bfloat16x128", pr1))
                T.simd.vsts(praw_flat[r * 128], bfr, m16)
                a0, a1 = T.simd.vadd(a0, pr0, full), T.simd.vadd(a1, pr1, full)
            for off, sv in ((0, T.simd.vcgadd(a0, full)), (8, T.simd.vcgadd(a1, full))):
                if is_first:
                    T.simd.vsts(rsum_ub[r * 16 + off], sv, m8, extent=8)
                else:
                    T.simd.vsts(rsum_ub[r * 16 + off], T.simd.vadd(T.simd.vld(T.access_ptr(rsum_ub[r * 16 + off], "r", extent=8)), sv, m8), m8, extent=8)
@T.macro
def aiv_s4_step(is_first, all_valid, M_half: int, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1, has_raw3: bool = False, raw_vm=None, sraw_flat=None, praw=None, praw_flat=None, praw_l1=None, is_smallps: bool = False, other_off32=0, other_vm=None, is_p1=None, s_dst_m64=None, s_l1_64=None):
    T.ascend_wait_flag("MTE3_V", 1)
    T.ascend_cross_core_wait_flag(4, "PIPE_V", T.if_then_else(s2 != 0, 13, 15))
    if is_smallps and (not all_valid):
        s4_fill_other_vm(tok_ring, score_slot, other_off32, other_vm)
    if all_valid:
        if has_raw3 or is_first:
            vf_softmax_nz(True, True, M_half, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst_flat, has_raw3, raw_vm, sraw_flat, praw_flat, is_p1=is_p1)
        else:
            vf_softmax_nz(False, True, M_half, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst_flat, is_p1=is_p1)
    else:
        if has_raw3 or is_first:
            vf_softmax_nz(True, False, M_half, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst_flat, has_raw3, raw_vm, sraw_flat, praw_flat, is_p1=is_p1)
        else:
            vf_softmax_nz(False, False, M_half, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst_flat, is_p1=is_p1)
    T.ascend_set_flag("V_MTE3", 1)
    T.ascend_cross_core_set_flag(4, "PIPE_V", T.if_then_else(s2 != 0, 10, 9))
    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 + s2)
    T.ascend_wait_flag("V_MTE3", 1)
    if M_half == 0:
        if is_p1:
            T.dual_copy(s_dst, s_l1[_mod2(s2), :, :])
        else:
            T.dual_copy(s_dst_m64[0, :, :], s_l1_64[_mod2(s2), :, :])
    else:
        T.dual_copy(s_dst, s_l1[s2, :, :])
    if has_raw3:
        T.dual_copy(praw, praw_l1)
    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6 + s2)
    T.ascend_set_flag("MTE3_V", 1)

# --- Section 4: Shared AIV Raw3, d3b, Output Epilogue & Exact FP32 Fallback ---
@T.macro
def vf_unpack_raw3(raw_slot2, valid_mask, vraw, sraw):
    with T.SimdVF():
        if valid_mask != T.uint32(7):
            m16, m32 = T.simd.pset(16), T.simd.pset(32)
            z16, ninf = T.simd.vdup(T.bfloat16(0.0), "bfloat16", m16), T.simd.vdup(T.float32(_NEG_INF_F32), "float32", m32)
            for r in T.unroll(3):
                if (valid_mask & T.uint32(1 << r)) == T.uint32(0):
                    for c in T.unroll(4):
                        T.simd.vsts(vraw[raw_slot2, r, c * 128], z16, m16)
                    T.simd.vsts(sraw[r, 0], ninf, m32)
@T.macro
def vf_dot_raw3_half4(phase_half: int, raw_slot2, blk8, valid_mask, scale, qchunk_u32, vraw_u32, raw_sc_tmp, sraw):
    with T.SimdVF():
        m32, m8, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL8"), T.simd.pset(32, "PAT_VL1")
        hi_mask, acc = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", m32), T.simd.alloc_local((1,), "float32")
        base_tmp = phase_half * 32
        for r in T.serial(3):
            if (valid_mask & (T.uint32(1) << T.Cast("uint32", r))) != T.uint32(0):
                v0, v1, v2, v3 = T.simd.vld(vraw_u32[raw_slot2, r, 0]), T.simd.vld(vraw_u32[raw_slot2, r, 64]), T.simd.vld(vraw_u32[raw_slot2, r, 128]), T.simd.vld(vraw_u32[raw_slot2, r, 192])
                ve0, vo0 = T.reinterpret("float32x64", T.simd.vshls(v0, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(v0, hi_mask, m32))
                ve1, vo1 = T.reinterpret("float32x64", T.simd.vshls(v1, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(v1, hi_mask, m32))
                ve2, vo2 = T.reinterpret("float32x64", T.simd.vshls(v2, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(v2, hi_mask, m32))
                ve3, vo3 = T.reinterpret("float32x64", T.simd.vshls(v3, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(v3, hi_mask, m32))
                for h in T.unroll(4):
                    q0, q1, q2, q3 = T.simd.vld(qchunk_u32[h, 0]), T.simd.vld(qchunk_u32[h, 64]), T.simd.vld(qchunk_u32[h, 128]), T.simd.vld(qchunk_u32[h, 192])
                    acc[0] = T.simd.vmul(T.reinterpret("float32x64", T.simd.vshls(q0, T.uint32(16), m32)), ve0, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vand(q0, hi_mask, m32)), vo0, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vshls(q1, T.uint32(16), m32)), ve1, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vand(q1, hi_mask, m32)), vo1, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vshls(q2, T.uint32(16), m32)), ve2, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vand(q2, hi_mask, m32)), vo2, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vshls(q3, T.uint32(16), m32)), ve3, m32)
                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vand(q3, hi_mask, m32)), vo3, m32)
                    T.simd.vsts(raw_sc_tmp[r * 64 + base_tmp + h * 8], T.simd.vcadd(acc[0], m32), m1, "ONEPT_B32")
        if phase_half == 1:
            T.simd.mem_bar("VST_VLD")
            for r in T.unroll(3):
                if (valid_mask & (T.uint32(1) << T.Cast("uint32", r))) != T.uint32(0):
                    t = T.simd.vld(raw_sc_tmp[r * 64])
                    p1, _u1 = T.simd.vdintlv(t, t)
                    p2, _u2 = T.simd.vdintlv(p1, p1)
                    p3, _u3 = T.simd.vdintlv(p2, p2)
                    T.simd.vsts(sraw[r, blk8 * 8], T.simd.vmuls(p3, scale, m8), m8, extent=8)
@T.macro
def aiv_raw3_load_rows(only_sid0: bool, sid, cur_tok, cur_rb, vraw_slot, raw_num_rows, window_size, RawKV, RawIdx, vraw, out_vm, out_idx, l2_ctrl: str = "normal_fv"):
    vm, raw_rows = T.alloc_var("uint32", init=T.uint32(0)), T.StridedTensor((raw_num_rows, 512), (512, 1), "bfloat16", data=RawKV.data)
    for r in T.unroll(3):
        ridx = T.alloc_var("int32", init=RawIdx[cur_tok, r])
        if cur_rb >= 0 and ridx >= 0 and ridx < window_size:
            vm = vm | T.uint32(1 << r)
            if (not only_sid0) or (sid == 0):
                T.copy(raw_rows[T.Cast("int64", cur_rb + ridx), :], vraw[vraw_slot, r, :], l2_cache_ctrl=l2_ctrl)
    out_vm[out_idx] = vm
@T.macro
def aiv_fetch_raw3(from_gm_idx: bool, cur_tok, cur_rb, g1_rslot, raw_num_rows, window_size, RawKV, RawIdx, ri_ub, vraw, raw_vmask):
    T.ascend_wait_flag("V_MTE2", 3)
    aiv_raw3_load_rows(False, 0, cur_tok, cur_rb, g1_rslot, raw_num_rows, window_size, RawKV, RawIdx, vraw, raw_vmask, g1_rslot, "normal_fv")
    T.ascend_set_flag("MTE2_V", 3)
@T.macro
def aiv_unpack_kraw_l1(wait_mte2_ev: int, cc_set_flag: int, raw_vm, vraw_slot, vraw, nz, dst_l1, dst_slot=None):
    if wait_mte2_ev >= 0:
        T.ascend_wait_flag("MTE2_V", wait_mte2_ev)
    T.ascend_wait_flag("MTE3_V", 2)
    vf_unpack_raw3_nz16(raw_vm, vraw_slot, vraw, nz)
    _manual_sync("V_MTE3", 2)
    if dst_slot is not None:
        T.copy(nz[:16, :], dst_l1[dst_slot, :, :])
    else:
        T.copy(nz[:16, :], dst_l1)
    if cc_set_flag >= 0:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", cc_set_flag)
    T.ascend_set_flag("MTE3_V", 2)
@T.macro
def aiv_raw3_dot_phase0(raw_do_blk8, raw_do_unpack, raw_tok, raw_rslot, raw_vm, scale, h_off, Q, qchunk_bf16, qchunk_u32, vraw, vraw_u32, raw_sc_tmp, sraw):
    if raw_do_blk8 >= 0:
        T.ascend_wait_flag("MTE2_V", 3)
        vf_dot_raw3_half4(0, raw_rslot, raw_do_blk8, raw_vm, scale, qchunk_u32, vraw_u32, raw_sc_tmp, sraw)
        _manual_sync("V_MTE2", 3)
        T.copy(Q[raw_tok, h_off + raw_do_blk8 * 8 + 4 : h_off + raw_do_blk8 * 8 + 8, :], qchunk_bf16[:4, :], l2_cache_ctrl="normal_fv")
        T.ascend_set_flag("MTE2_V", 3)
    elif raw_do_unpack != 0:
        T.ascend_wait_flag("MTE2_V", 3)
        vf_unpack_raw3(raw_rslot, raw_vm, vraw, sraw)
        T.ascend_wait_flag("MTE3_V", 4)
        T.ascend_set_flag("MTE3_V", 4)
        T.ascend_set_flag("V_MTE2", 3)
        if raw_vm != T.uint32(0):
            T.ascend_wait_flag("V_MTE2", 3)
            T.copy(Q[raw_tok, h_off : h_off + 4, :], qchunk_bf16[:4, :], l2_cache_ctrl="normal_fv")
            T.ascend_set_flag("MTE2_V", 3)
@T.macro
def aiv_raw3_dot_phase1(n_blk8: int, raw_do_blk8, raw_tok, raw_rslot, raw_vm, scale, h_off, Q, qchunk_bf16, qchunk_u32, vraw_u32, raw_sc_tmp, sraw):
    if raw_do_blk8 >= 0:
        T.ascend_wait_flag("MTE2_V", 3)
        vf_dot_raw3_half4(1, raw_rslot, raw_do_blk8, raw_vm, scale, qchunk_u32, vraw_u32, raw_sc_tmp, sraw)
        T.ascend_set_flag("V_MTE2", 3)
        if raw_do_blk8 < n_blk8 - 1:
            T.ascend_wait_flag("V_MTE2", 3)
            T.copy(Q[raw_tok, h_off + (raw_do_blk8 + 1) * 8 : h_off + (raw_do_blk8 + 1) * 8 + 4, :], qchunk_bf16[:4, :], l2_cache_ctrl="normal_fv")
            T.ascend_set_flag("MTE2_V", 3)
@T.macro
def vf_compute_denorm_raw3(M_half: int, write_lse: bool, den_slot2, scmax_ub, rsum_ub, sraw, sink_ub, ov_ub, den_ub, wraw, write_wraw: bool = True):
    with T.SimdVF():
        m_h = T.simd.pset(32) if M_half == 64 else T.simd.pset(32, "PAT_VL32")
        one, z_v, nt, hi_off = T.simd.pset(32, "PAT_VL1"), T.simd.vdup(T.float32(0.0), "float32", m_h), T.float32(-1.0e38), (64 if M_half == 64 else 0)
        acc_sn, acc_den = T.simd.alloc_local((1,), "float32"), T.simd.alloc_local((1,), "float32")
        m_comp, _um = T.simd.vdintlv(T.simd.vld(scmax_ub[0]), T.simd.vld(scmax_ub[hi_off]))
        rs_lo, rs_hi = T.simd.vdintlv(T.simd.vld(rsum_ub[0]), T.simd.vld(rsum_ub[hi_off]))
        sum_comp, s0, s1, s2 = T.simd.vadd(rs_lo, rs_hi, m_h), T.simd.vld(sraw[0, 0]), T.simd.vld(sraw[1, 0]), T.simd.vld(sraw[2, 0])
        m_nosink = T.simd.vmax(m_comp, T.simd.vmax(s0, T.simd.vmax(s1, s2, m_h), m_h), m_h)
        bad_u = T.simd.vsel(T.simd.vsel(T.simd.vdup(T.uint32(0), "uint32", m_h), T.simd.vdup(T.uint32(1), "uint32", m_h), T.simd.vcmps(sum_comp, T.float32(4.0e15), m_h, op="le")), T.simd.vdup(T.uint32(1), "uint32", m_h), T.simd.vcmps(m_nosink, nt, m_h, op="gt"))
        T.simd.vsts(ov_ub[0], T.simd.vor(T.simd.vld(ov_ub[0]), T.simd.vcmax(bad_u, m_h), one), one, extent=1)
        T.simd.mem_bar("VST_VLD")
        alpha_c = T.simd.vexpdif(m_comp, m_nosink, m_h)
        e0, e1, e2 = T.simd.vsel(z_v, T.simd.vexpdif(s0, m_nosink, m_h), T.simd.vcmps(s0, nt, m_h, op="le")), T.simd.vsel(z_v, T.simd.vexpdif(s1, m_nosink, m_h), T.simd.vcmps(s1, nt, m_h, op="le")), T.simd.vsel(z_v, T.simd.vexpdif(s2, m_nosink, m_h), T.simd.vcmps(s2, nt, m_h, op="le"))
        acc_sn[0] = T.simd.vadd(e0, T.simd.vadd(e1, e2, m_h), m_h)
        T.simd.vmula(acc_sn[0], alpha_c, sum_comp, m_h)
        sink_v = T.simd.vld(sink_ub[0])
        m_all = T.simd.vmax(m_nosink, sink_v, m_h)
        beta, acc_den[0] = T.simd.vexpdif(m_nosink, m_all, m_h), T.simd.vexpdif(sink_v, m_all, m_h)
        T.simd.vmula(acc_den[0], beta, acc_sn[0], m_h)
        inv_den = T.simd.vdiv(beta, acc_den[0], m_h, precision="exact")
        T.simd.vsts(den_ub[den_slot2, 0, 0], T.simd.vmul(alpha_c, inv_den, m_h), m_h, extent=M_half)
        if write_wraw:
            for r_i, ev in ((0, e0), (1, e1), (2, e2)):
                T.simd.vsts(wraw[den_slot2, r_i, 0], T.simd.vmul(ev, inv_den, m_h), m_h, extent=M_half)
        if write_lse:
            T.simd.vsts(den_ub[den_slot2, 1, 0], T.simd.vadd(m_nosink, T.simd.vln(acc_sn[0], m_h, precision="ftz_false"), m_h), m_h, extent=M_half)
@T.macro
def vf_d3b_acc(is_first: bool, d3b_in_flat, d3b_acc_flat):
    with T.SimdVF():
        full = T.simd.pset(32)
        for i in T.unroll(64, unroll_factor=4):
            v = T.simd.vld(d3b_in_flat[i * 64])
            if is_first:
                T.simd.vsts(d3b_acc_flat[i * 64], v, full)
            else:
                T.simd.vsts(d3b_acc_flat[i * 64], T.simd.vadd(T.simd.vld(d3b_acc_flat[i * 64]), v, full), full)
@T.macro
def vf_final_out_raw3(cols: int, M_half: int, d_col_idx, den_slot2, src_f32, dst_bf16, vraw_u32, den_ub, wraw, is_hi64: bool = False, slot_o=None, vraw_slot=None):
    with T.SimdVF():
        m16, m32 = T.simd.pset(16), T.simd.pset(32)
        hi_mask, e0, e1 = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", m32), T.simd.alloc_local((1,), "float32"), T.simd.alloc_local((1,), "float32")
        vsl = den_slot2 if vraw_slot is None else vraw_slot
        p0, p1, p2 = T.simd.vld(vraw_u32[vsl, 0, d_col_idx * 64]), T.simd.vld(vraw_u32[vsl, 1, d_col_idx * 64]), T.simd.vld(vraw_u32[vsl, 2, d_col_idx * 64])
        v0_0, v0_1 = T.simd.vintlv(T.reinterpret("float32x64", T.simd.vshls(p0, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(p0, hi_mask, m32)))
        v1_0, v1_1 = T.simd.vintlv(T.reinterpret("float32x64", T.simd.vshls(p1, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(p1, hi_mask, m32)))
        v2_0, v2_1 = T.simd.vintlv(T.reinterpret("float32x64", T.simd.vshls(p2, T.uint32(16), m32)), T.reinterpret("float32x64", T.simd.vand(p2, hi_mask, m32)))
        if cols == 128:
            for r in T.serial(M_half):
                wc = T.simd.vld(den_ub[den_slot2, 0, r], "BRC_B32")
                e0[0] = T.simd.vmul(T.simd.vld(src_f32[slot_o, r, 0] if slot_o is not None else src_f32[r, 0]), wc, m32)
                e1[0] = T.simd.vmul(T.simd.vld(src_f32[slot_o, r, 64] if slot_o is not None else src_f32[r, 64]), wc, m32)
                for ri, va, vb in ((0, v0_0, v0_1), (1, v1_0, v1_1), (2, v2_0, v2_1)):
                    wv = T.simd.vld(wraw[den_slot2, ri, r], "BRC_B32")
                    T.simd.vmula(e0[0], va, wv, m32)
                    T.simd.vmula(e1[0], vb, wv, m32)
                out0, _u = T.simd.vdintlv(T.simd.vcvt(e0[0], "bfloat16", m32, round="ROUND_R", sat=True, part=0), T.simd.vcvt(e1[0], "bfloat16", m32, round="ROUND_R", sat=True, part=0))
                T.simd.vsts(dst_bf16[slot_o, r, 0] if slot_o is not None else dst_bf16[r, 0], out0, m16)
        else:
            vr0, vr1, vr2 = (v0_1 if is_hi64 else v0_0), (v1_1 if is_hi64 else v1_0), (v2_1 if is_hi64 else v2_0)
            for h in T.serial(M_half // 2):
                e0[0], e1[0] = T.simd.vmul(T.simd.vld(src_f32[2 * h, 0]), T.simd.vld(den_ub[den_slot2, 0, 2 * h], "BRC_B32"), m32), T.simd.vmul(T.simd.vld(src_f32[2 * h + 1, 0]), T.simd.vld(den_ub[den_slot2, 0, 2 * h + 1], "BRC_B32"), m32)
                for ri, vr in ((0, vr0), (1, vr1), (2, vr2)):
                    T.simd.vmula(e0[0], vr, T.simd.vld(wraw[den_slot2, ri, 2 * h], "BRC_B32"), m32)
                    T.simd.vmula(e1[0], vr, T.simd.vld(wraw[den_slot2, ri, 2 * h + 1], "BRC_B32"), m32)
                out0, _u = T.simd.vdintlv(T.simd.vcvt(e0[0], "bfloat16", m32, round="ROUND_R", sat=True, part=0), T.simd.vcvt(e1[0], "bfloat16", m32, round="ROUND_R", sat=True, part=0))
                T.simd.vsts(dst_bf16[2 * h, 0], out0, m16)
@T.macro
def aiv_emit_o_tile(cols: int, d_col_idx, ev_mte3: int, cc_rel: int, col_start, tok, den_slot, sid, src_f32, dst_bf16, vraw_u32, den_ub, wraw, O, is_hi64: bool = False, vraw_slot=None):
    T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
    T.ascend_wait_flag("MTE3_V", ev_mte3)
    vf_final_out_raw3(cols, 64, d_col_idx, den_slot, src_f32, dst_bf16, vraw_u32, den_ub, wraw, is_hi64, vraw_slot=vraw_slot)
    _manual_sync("V_MTE3", ev_mte3)
    T.copy(dst_bf16[:64, :], O[tok, sid * 64 : sid * 64 + 64, col_start : col_start + cols], l2_cache_ctrl="notalloc_ci")
    if cc_rel >= 0:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", cc_rel)
    T.ascend_set_flag("MTE3_V", ev_mte3)
@T.macro
def aiv_emit_o128_pair(ev0: int, ev1: int, o5_col, o5_d, o5_t, sid, ostg, ostg_bf16, vraw_u32, den_ub, wraw, O, vraw_slot=None):
    sl_o = o5_col & 1
    T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
    if sl_o == 0:
        T.ascend_wait_flag("MTE3_V", ev0)
    else:
        T.ascend_wait_flag("MTE3_V", ev1)
    vf_final_out_raw3(128, 64, o5_col, o5_d, ostg, ostg_bf16, vraw_u32, den_ub, wraw, False, slot_o=sl_o, vraw_slot=vraw_slot)
    if sl_o == 0:
        _manual_sync("V_MTE3", ev0)
    else:
        _manual_sync("V_MTE3", ev1)
    T.copy(ostg_bf16[sl_o, :64, :], O[o5_t, sid * 64 : sid * 64 + 64, o5_col * 128 : o5_col * 128 + 128], l2_cache_ctrl="notalloc_ci")
    if sl_o == 0:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
        T.ascend_set_flag("MTE3_V", ev0)
    else:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
        T.ascend_set_flag("MTE3_V", ev1)
@T.macro
def aiv_emit_d3b_lse(write_lse: bool, tok, den_slot, sid, d3b_acc, d3b_fin_bf16, vraw_u32, den_ub, wraw, O, LseOut, vraw_slot=None):
    T.ascend_wait_flag("MTE3_V", 5)
    vf_final_out_raw3(64, 64, 3, den_slot, d3b_acc, d3b_fin_bf16, vraw_u32, den_ub, wraw, True, vraw_slot=vraw_slot)
    _manual_sync("V_MTE3", 5)
    T.copy(d3b_fin_bf16[:64, :], O[tok, sid * 64 : sid * 64 + 64, 448:512], l2_cache_ctrl="notalloc_ci")
    if write_lse:
        T.copy(den_ub[den_slot, 1, :], LseOut[tok, sid * 64 : sid * 64 + 64], l2_cache_ctrl="notalloc_ci")
    T.ascend_set_flag("MTE3_V", 5)
@T.macro
def vf_unpack_raw3_nz16(raw_vm, raw_slot, vraw, nz):
    with T.SimdVF():
        m16 = T.simd.pset(16)
        z_bf = T.simd.vdup(T.bfloat16(0.0), "bfloat16", m16)
        for row in T.unroll(3):
            if (raw_vm & T.uint32(1 << row)) != T.uint32(0):
                for c in T.unroll(4):
                    T.simd.vsstb(T.simd.vld(vraw[raw_slot, row, c * 128]), nz[row, c * 128], 33 << 16, m16)
            else:
                for c in T.unroll(4):
                    T.simd.vsstb(z_bf, nz[row, c * 128], 33 << 16, m16)
        for row in T.serial(13):
            for c in T.unroll(4):
                T.simd.vsstb(z_bf, nz[3 + row, c * 128], 33 << 16, m16)
@T.macro
def vf_raw_cube_weights(sraw_flat, scmax_ub, ov_ub, dst_bf16):
    with T.SimdVF():
        m, lo, b = T.simd.pset(32), T.simd.pset(32, "PAT_VL1"), T.simd.pset(16)
        seq = T.reinterpret("uint32x64", T.simd.vci(0, "int32"))
        head = T.simd.vshrs(seq, T.uint32(4), m)
        col = T.simd.vand(seq, T.simd.vdup(T.uint32(15), "uint32", m), m)
        key = T.simd.vcmps(col, T.uint32(3), m, op="lt")
        ix = T.simd.vadd(T.simd.vshls(col, T.uint32(6), m), head, m)
        mxix = T.simd.vshls(head, T.uint32(1), m)
        zero, v36 = T.simd.vdup(T.float32(0.0), "float32", m), T.simd.vdup(T.float32(36.0), "float32", m)
        worst = T.alloc_var("float32x64", init=zero)
        for blk in T.serial(8):
            h0, h1 = blk * 8, blk * 8 + 4
            s0 = T.simd.vgather2(sraw_flat[h0], ix, key)
            d0 = T.simd.vsub(s0, T.simd.vgather2(scmax_ub[h0 * 2], mxix, m), m)
            v0 = T.simd.vcmps(s0, T.float32(-1.0e38), key, op="gt")
            worst = T.simd.vmax(worst, T.simd.vsel(d0, zero, v0), m)
            q0 = T.simd.vcvt(T.simd.vsel(T.simd.vexpdif(T.simd.vmin(d0, v36, m), zero, m), zero, v0), "bfloat16", m, round="ROUND_R", sat=True, part=0)
            s1 = T.simd.vgather2(sraw_flat[h1], ix, key)
            d1 = T.simd.vsub(s1, T.simd.vgather2(scmax_ub[h1 * 2], mxix, m), m)
            v1 = T.simd.vcmps(s1, T.float32(-1.0e38), key, op="gt")
            worst = T.simd.vmax(worst, T.simd.vsel(d1, zero, v1), m)
            q1 = T.simd.vcvt(T.simd.vsel(T.simd.vexpdif(T.simd.vmin(d1, v36, m), zero, m), zero, v1), "bfloat16", m, round="ROUND_R", sat=True, part=0)
            out_r, _u = T.simd.vdintlv(q0, q1)
            T.simd.vsts(dst_bf16[blk * 128], out_r, b)
        bad = T.simd.vsel(T.simd.vdup(T.uint32(1), "uint32", lo), T.simd.vdup(T.uint32(0), "uint32", lo), T.simd.vcmps(T.simd.vcmax(worst, m), T.float32(36.0), lo, op="gt"))
        T.simd.vsts(ov_ub[0], T.simd.vor(T.simd.vld(ov_ub[0]), bad, lo), lo, extent=1)
        T.simd.mem_bar("VST_VLD")
@T.macro
def vf_final_o128_noraw(den_slot2, src_f32, dst_bf16, den_ub, slot_o=None, M_half: int = 64, dst_sl=None, col_off=0):
    with T.SimdVF():
        m16, m32 = T.simd.pset(16), T.simd.pset(32)
        for r in T.serial(M_half):
            wc = T.simd.vld(den_ub[den_slot2, 0, r], "BRC_B32")
            v0 = T.simd.vld(src_f32[slot_o, r, 0] if slot_o is not None else src_f32[r, 0])
            v1 = T.simd.vld(src_f32[slot_o, r, 64] if slot_o is not None else src_f32[r, 64])
            out0, _u = T.simd.vdintlv(T.simd.vcvt(T.simd.vmul(v0, wc, m32), "bfloat16", m32, round="ROUND_R", sat=True, part=0), T.simd.vcvt(T.simd.vmul(v1, wc, m32), "bfloat16", m32, round="ROUND_R", sat=True, part=0))
            T.simd.vsts(dst_bf16[dst_sl, r, col_off] if dst_sl is not None else (dst_bf16[slot_o, r, 0] if slot_o is not None else dst_bf16[r, 0]), out0, m16)
@T.macro
def vf_final_o64_noraw(is_d3b: bool, den_slot2, src_a, src_b, den_ub, dst_bf16):
    with T.SimdVF():
        m16, m32 = T.simd.pset(16), T.simd.pset(32)
        for h in T.serial(32):
            w0, w1 = T.simd.vld(den_ub[den_slot2, 0, 2 * h], "BRC_B32"), T.simd.vld(den_ub[den_slot2, 0, 2 * h + 1], "BRC_B32")
            a0 = T.simd.vadd(T.simd.vld(src_a[2 * h, 0]), T.simd.vld(src_b[2 * h, 0]), m32) if is_d3b else T.simd.vld(src_a[2 * h, 0])
            a1 = T.simd.vadd(T.simd.vld(src_a[2 * h + 1, 0]), T.simd.vld(src_b[2 * h + 1, 0]), m32) if is_d3b else T.simd.vld(src_a[2 * h + 1, 0])
            out0, _u = T.simd.vdintlv(T.simd.vcvt(T.simd.vmul(a0, w0, m32), "bfloat16", m32, round="ROUND_R", sat=True, part=0), T.simd.vcvt(T.simd.vmul(a1, w1, m32), "bfloat16", m32, round="ROUND_R", sat=True, part=0))
            T.simd.vsts(dst_bf16[2 * h, 0], out0, m16)

@T.macro
def aiv_emit_o128_noraw(ev_mte3: int, cc_rel: int, col_start: int, tok, den_slot, sid, src_f32, dst_bf16, den_ub, O, rel_lg: bool = False, slot_o=None):
    T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
    T.ascend_wait_flag("MTE3_V", ev_mte3)
    vf_final_o128_noraw(den_slot, src_f32, dst_bf16, den_ub, slot_o=slot_o)
    _manual_sync("V_MTE3", ev_mte3)
    T.copy(dst_bf16[slot_o, :64, :] if slot_o is not None else dst_bf16[:64, :], O[tok, sid * 64 : sid * 64 + 64, col_start : col_start + 128], l2_cache_ctrl="notalloc_ci")
    if rel_lg:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 9)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 10)
    elif cc_rel >= 0:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", cc_rel)
    T.ascend_set_flag("MTE3_V", ev_mte3)
@T.macro
def _vf_bf16_row_to_f32(src_u32, src_row, dst_f32, dst_row):
    full = T.simd.pset(32)
    hi_mask = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", full)
    for c in T.serial(4):
        p = T.simd.vld(src_u32[src_row, c * 64])
        ev, od = T.simd.vintlv(T.reinterpret("float32x64", T.simd.vshls(p, T.uint32(16), full)), T.reinterpret("float32x64", T.simd.vand(p, hi_mask, full)))
        T.simd.vsts(dst_f32[dst_row, c * 128], ev, full)
        T.simd.vsts(dst_f32[dst_row, c * 128 + 64], od, full)
@T.macro
def _fb_update_4h(o_acc, state_f, scale):
    with T.SimdVF():
        full, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL1")
        z, one_v, dot = T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(1.0), "float32", full), T.simd.alloc_local((1,), "float32")
        for h in T.serial(4):
            dot[0] = z
            for c in T.serial(8):
                T.simd.vmula(dot[0], T.simd.vld(o_acc[4 + h, c * 64]), T.simd.vld(o_acc[8, c * 64]), full)
            T.simd.vsts(state_f[2, h * 8], T.simd.vmuls(T.simd.vcadd(dot[0], full), scale, m1), m1, "ONEPT_B32")
        T.simd.mem_bar("VST_VLD")
        for h in T.serial(4):
            sc, m_old, l_old = T.simd.vld(state_f[2, h * 8], "BRC_B32"), T.simd.vld(state_f[0, h * 8], "BRC_B32"), T.simd.vld(state_f[1, h * 8], "BRC_B32")
            is_fk = T.simd.vcmps(T.simd.vld(state_f[4, h * 8], "BRC_B32"), T.float32(0.5), full, op="lt")
            m_new = T.simd.vsel(sc, T.simd.vmax(m_old, sc, full), is_fk)
            alpha, p = T.simd.vsel(z, T.simd.vexpdif(m_old, m_new, full), is_fk), T.simd.vexpdif(sc, m_new, full)
            for si, sv in ((0, m_new), (1, T.simd.vadd(T.simd.vmul(l_old, alpha, full), p, full)), (4, one_v)):
                T.simd.vsts(state_f[si, h * 8], sv, m1, extent=1)
            for c in T.serial(8):
                T.simd.vsts(o_acc[h, c * 64], T.simd.vadd(T.simd.vmul(T.simd.vld(o_acc[h, c * 64]), alpha, full), T.simd.vmul(p, T.simd.vld(o_acc[8, c * 64]), full), full), full)
@T.macro
def aiv_exact_fallback_heads(tok, h0, nh, write_lse: bool, Q, RawKV, CompKV, BlkTable, ReqIndices, RawIdx, CompIdx, Sink, O, LseOut, raw_num_rows, comp_num_rows, window_size, num_reqs, num_blocks, page_size, scale, ostg0, ostg3a, raw8, sc_bf, ci_ub, ri_ub, sink_ub):
    q_buf, q_buf_u32, o_acc, state_f = T.view(ostg3a, shape=(16, 512), dtype="bfloat16"), T.view(ostg3a, shape=(16, 256), dtype="uint32"), T.view(ostg0, shape=(16, 512), dtype="float32"), T.view(sc_bf, shape=(8, 64), dtype="float32")
    k_raw_bf, k_raw_u32, k_mx_u8 = T.view(raw8, shape=(int(raw8.shape[0]) * 17, 512), dtype="bfloat16"), T.view(raw8, shape=(int(raw8.shape[0]) * 17, 256), dtype="uint32"), T.view(raw8, shape=(int(raw8.shape[0]) * 32, 544), dtype="uint8")
    raw_rows, comp_rows, req_i = T.StridedTensor((raw_num_rows, 512), (512, 1), "bfloat16", data=RawKV.data), T.StridedTensor((comp_num_rows, 528), (528, 1), "uint8", data=CompKV.data), T.alloc_var("int32", init=ReqIndices[tok])
    rb, n_grp, grp_h = T.if_then_else((req_i >= 0) and (req_i < num_reqs), req_i * window_size, -1), T.if_then_else(nh >= 4, nh >> 2, 1), T.if_then_else(nh >= 4, 4, nh)
    _manual_sync("V_MTE2", 2)
    T.copy(CompIdx[tok, :1024], ci_ub[:1024], l2_cache_ctrl="normal_fv")
    T.copy(RawIdx[tok, :3], ri_ub[:3], l2_cache_ctrl="normal_fv")
    T.copy(Sink[h0 : h0 + nh], sink_ub[:nh], l2_cache_ctrl="normal_fv")
    _manual_sync("MTE2_S", 2)
    # A padded row can trip the core-wide overflow guard. Only skip its
    # exact scan when *every* index is masked, regardless of the scores.
    n_exact = T.alloc_var("int32", init=n_grp)
    if ri_ub[0] < 0 and ri_ub[1] < 0 and ri_ub[2] < 0:
        ri_u32 = T.view(ri_ub, shape=(int(ri_ub.shape[0]),), dtype="uint32")
        _manual_sync("MTE2_V", 2)
        with T.SimdVF():
            full, one = T.simd.pset(32), T.simd.pset(32, "PAT_VL1")
            # Unsigned minimum has its sign bit set iff all 1024 indices
            # are negative. Use the spare aligned word after the raw IDs.
            lo = T.alloc_var("uint32x64", init=T.reinterpret("uint32x64", T.simd.vld(ci_ub[0])))
            for tile in T.serial(15):
                lo = T.simd.vmin(lo, T.reinterpret("uint32x64", T.simd.vld(ci_ub[(tile + 1) * 64])), full)
            T.simd.vsts(ri_u32[8], T.simd.vcmin(lo, full), one, "ONEPT_B32")
        _manual_sync("V_S", 2)
        if ri_ub[8] < 0:
            n_exact = 0
            with T.SimdVF():
                m16 = T.simd.pset(16)
                zero = T.simd.vdup(T.bfloat16(0.0), "bfloat16", m16)
                for h in T.serial(4):
                    for c in T.serial(4):
                        T.simd.vsts(q_buf[h, c * 128], zero, m16)
                if write_lse:
                    m32 = T.simd.pset(32)
                    T.simd.vsts(state_f[3, 0], T.simd.vdup(T.float32(float("-inf")), "float32", m32), m32)
            _manual_sync("V_MTE3", 0)
            for g in T.serial(n_grp):
                T.copy(q_buf[:grp_h, :], O[tok, h0 + g * 4 : h0 + g * 4 + grp_h, :], l2_cache_ctrl="notalloc_ci")
            _manual_sync("MTE3_V", 0)
    for hg4 in T.serial(n_exact):
        T.copy(Q[tok, h0 + hg4 * 4 : h0 + hg4 * 4 + grp_h, :], q_buf[:grp_h, :], l2_cache_ctrl="normal_fv")
        _manual_sync("MTE2_V", 2)
        with T.SimdVF():
            full, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL1")
            z, ninf = T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(_NEG_INF_F32), "float32", full)
            for h in T.serial(4):
                for si, sv in ((0, ninf), (1, z), (4, z)):
                    T.simd.vsts(state_f[si, h * 8], sv, m1, "ONEPT_B32")
                for c in T.serial(8):
                    T.simd.vsts(o_acc[h, c * 64], z, full)
                _vf_bf16_row_to_f32(q_buf_u32, h, o_acc, 4 + h)
        _manual_sync("V_MTE2", 2)
        for r in T.serial(3):
            ridx = T.alloc_var("int32", init=ri_ub[r])
            if rb >= 0 and ridx >= 0 and ridx < window_size:
                T.copy(raw_rows[T.Cast("int64", rb + ridx), :], k_raw_bf[0, :], l2_cache_ctrl="normal_fv")
                _manual_sync("MTE2_V", 2)
                with T.SimdVF():
                    _vf_bf16_row_to_f32(k_raw_u32, 0, o_acc, 8)
                _fb_update_4h(o_acc, state_f, scale)
                _manual_sync("V_MTE2", 2)
        for kk in T.serial(1024):
            ci = T.alloc_var("int32", init=ci_ub[kk])
            if ci >= 0 and req_i >= 0 and req_i < BlkTable.shape[0]:
                bid = T.truncdiv(ci, page_size)
                if bid < BlkTable.shape[1]:
                    pb = T.alloc_var("int32", init=BlkTable[req_i, bid])
                    if pb >= 0 and pb < num_blocks:
                        T.copy(comp_rows[T.Cast("int64", pb) * T.Cast("int64", page_size) + T.Cast("int64", ci - bid * page_size), :], k_mx_u8[0, :528], l2_cache_ctrl="normal_fv")
                        _manual_sync("MTE2_V", 2)
                        with T.SimdVF():
                            m8, m16, full = T.simd.pset(8), T.simd.pset(16), T.simd.pset(32)
                            seq_u16 = T.reinterpret("uint16x128", T.simd.vci(0, "int16"))
                            keep_low = T.simd.vcmps(T.simd.vand(seq_u16, T.simd.vdup(T.uint16(1), "uint16", m16), m16), T.uint16(0), m16, op="eq")
                            exp_u16 = T.simd.vgather2(k_mx_u8[0, 512], T.simd.vand(seq_u16, T.simd.vdup(T.uint16(15), "uint16", m16), m16), m16)
                            bits = T.simd.vsel(T.simd.vdup(T.uint16(0x7FC0), "uint16", m16), T.simd.vshls(T.simd.vmax(exp_u16, T.simd.vdup(T.uint16(1), "uint16", m16), m16), T.uint16(7), m16), T.simd.vcmps(exp_u16, T.uint16(255), m16, op="eq"))
                            s_lo, _sh = T.simd.vintlv(T.reinterpret("bfloat16x128", bits), T.reinterpret("bfloat16x128", bits))
                            T.simd.vsts(k_raw_bf[4, 0], s_lo, m16)
                            T.simd.mem_bar("VST_VLD")
                            for c in T.serial(4):
                                fp8 = T.reinterpret("float8_e4m3fnx256", T.simd.vld(k_mx_u8[0, c * 128], "UNPK_B8"))
                                joined = T.simd.vsel(T.reinterpret("uint16x128", T.simd.vshrs(T.reinterpret("uint32x64", T.simd.vcvt(fp8, "float32", m8, part=0)), T.uint32(16), full)), T.reinterpret("uint16x128", T.simd.vcvt(fp8, "float32", m8, part=2)), keep_low)
                                T.simd.vsts(k_raw_bf[2, c * 128], T.simd.vmul(T.reinterpret("bfloat16x128", joined), T.simd.vld(k_raw_bf[4, c * 8], "E2B_B16"), m16), m16)
                            T.simd.mem_bar("VST_VLD")
                            _vf_bf16_row_to_f32(k_raw_u32, 2, o_acc, 8)
                        _fb_update_4h(o_acc, state_f, scale)
                        _manual_sync("V_MTE2", 2)
        with T.SimdVF():
            full, m16, m1 = T.simd.pset(32), T.simd.pset(16), T.simd.pset(32, "PAT_VL1")
            z, ninf = T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(float("-inf")), "float32", full)
            for h in T.serial(4):
                m_v, l_v, sk_v = T.simd.vld(state_f[0, h * 8], "BRC_B32"), T.simd.vld(state_f[1, h * 8], "BRC_B32"), T.simd.vld(sink_ub[hg4 * 4 + h], "BRC_B32")
                has_k, m_all = T.simd.vcmps(T.simd.vld(state_f[4, h * 8], "BRC_B32"), T.float32(0.5), full, op="gt"), T.simd.vmax(m_v, sk_v, full)
                beta = T.simd.vexpdif(m_v, m_all, full)
                inv_d = T.simd.vsel(T.simd.vdiv(beta, T.simd.vadd(T.simd.vmul(beta, l_v, full), T.simd.vexpdif(sk_v, m_all, full), full), full, precision="exact"), z, has_k)
                T.simd.vsts(state_f[3, hg4 * 4 + h], T.simd.vsel(T.simd.vadd(m_v, T.simd.vln(l_v, full, precision="ftz_false"), full), ninf, has_k), m1, "ONEPT_B32")
                for c in T.serial(4):
                    out0, _u = T.simd.vdintlv(T.simd.vcvt(T.simd.vmul(T.simd.vld(o_acc[h, c * 128]), inv_d, full), "bfloat16", full, round="ROUND_R", sat=True, part=0), T.simd.vcvt(T.simd.vmul(T.simd.vld(o_acc[h, c * 128 + 64]), inv_d, full), "bfloat16", full, round="ROUND_R", sat=True, part=0))
                    T.simd.vsts(q_buf[4 + h, c * 128], out0, m16)
        _manual_sync("V_MTE3", 0)
        T.copy(q_buf[4 : 4 + grp_h, :], O[tok, h0 + hg4 * 4 : h0 + hg4 * 4 + grp_h, :], l2_cache_ctrl="notalloc_ci")
        _manual_sync("MTE3_V", 0)
    if write_lse:
        _manual_sync("V_MTE3", 1)
        T.copy(state_f[3, :nh], LseOut[tok, h0 : h0 + nh], l2_cache_ctrl="notalloc_ci")
        _manual_sync("MTE3_V", 1)
    _manual_sync("V_MTE2", 2)

# --- Section 5: Shared AIC 4-Slot L0B Cube Pipeline Macros (Zero Bubbles!) ---
@T.macro
def _copy_rev_slice(rev_d, buf3d, slot, dst, c_fwd: int, c_rev: int, width: int = 128, max_slot: int = -1):
    s = T.min(T.max(slot, 0), max_slot) if max_slot >= 0 else slot
    if rev_d:
        T.copy(buf3d[s, :, c_rev : c_rev + width], dst)
    else:
        T.copy(buf3d[s, :, c_fwd : c_fwd + width], dst)
@T.macro
def _l1_to_l0b(ev_id: int, buf3d, slot, c0: int, width: int, dst, max_slot: int = -1):
    s = T.min(T.max(slot, 0), max_slot) if max_slot >= 0 else slot
    T.ascend_wait_flag("M_MTE1", ev_id)
    T.copy(buf3d[s, :, c0 : c0 + width], dst)
    T.ascend_set_flag("MTE1_M", ev_id)
@T.macro
def _l1_to_l0b_rev(ev_id: int, rev_d, buf3d, slot, dst, c_fwd: int, c_rev: int, width: int = 128, max_slot: int = -1):
    T.ascend_wait_flag("M_MTE1", ev_id)
    _copy_rev_slice(rev_d, buf3d, slot, dst, c_fwd, c_rev, width, max_slot)
    T.ascend_set_flag("MTE1_M", ev_id)
@T.macro
def _l1_to_aq_rev(aq_bit, rev_d, q_l1, q_slot, dst, c_fwd: int, c_rev: int, width: int = 128, max_slot: int = -1):
    _wait_flag_b2("M_MTE1", 4, aq_bit)
    _copy_rev_slice(rev_d, q_l1, q_slot, dst, c_fwd, c_rev, width, max_slot)
    _set_flag_b2("MTE1_M", 4, aq_bit)
@T.macro
def _l1_to_l0b_pv64(kv_l1, kv_pv_idx, l0b_pv64, max_slot: int = -1):
    s = T.min(T.max(kv_pv_idx, 0), max_slot) if max_slot >= 0 else kv_pv_idx
    T.ascend_wait_flag("M_MTE1", 1)
    T.copy(kv_l1[s, :, 448:512], l0b_pv64[2, :, :])
    T.copy(kv_l1[s, :, 384:448], l0b_pv64[3, :, :])
    T.ascend_set_flag("MTE1_M", 1)
@T.macro
def _pv_fixpipe_drain(cc_wait: int, l0c, dst, cc_set: int = 11):
    _sync_pair_wait("PIPE_FIX", cc_wait)
    T.dual_copy(l0c, dst, unit_flag_ctrl=3)
    _sync_pair_set("PIPE_FIX", cc_set)
@T.macro
def _pv_drain_tile(is_sk: bool, is_tail_pv, l0c, OPart, pv_p_slot, c0: int, width: int, cc_wait: int, ostg):
    if is_sk and is_tail_pv:
        T.copy(l0c, OPart[pv_p_slot, :, c0 : c0 + width], l2_cache_ctrl="normal_lv", unit_flag_ctrl=3)
    else:
        _pv_fixpipe_drain(cc_wait, l0c, ostg)
@T.macro
def _aic_load_q0_split(Q_src, tok_idx, q_l1):
    T.copy(Q_src[tok_idx, :, :128], q_l1[0, :, :128], l2_cache_ctrl="normal_lv")
    T.ascend_set_flag("MTE2_MTE1", 0)
    T.copy(Q_src[tok_idx, :, 128:512], q_l1[0, :, 128:512], l2_cache_ctrl="normal_lv")
    T.ascend_set_flag("MTE2_MTE1", 2)
@T.macro
def _pv_gemm(aq_s, bv_s, dst_c, clear_c, pv_last, wait_prev_fix):
    T.gemm(aq_s, bv_s, dst_c, clear_accum=clear_c, unit_flag_ctrl=T.if_then_else(pv_last, 3, T.if_then_else(wait_prev_fix, 2, 0)))
@T.macro
def _aic_qk_d_m128(d: int, step, rev_d, cur_aq, nxt_aq, q_slot, kv_s_idx, kv_pv_idx, rel_q_l1, reuse_q, keep_aq1, do_pv_pre, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, wait_l0c_d0, wait_q_tail_d0, is_tail_only: bool, kv_max_slot: int, q_max_slot: int, v3_nogap: bool = False, s_l1=None, aq_3s=None, total_k=None):
    if d == 0 and (not is_tail_only):
        if (step == 0) if v3_nogap else (step < 3):
            _l1_to_l0b_rev(0, rev_d, kv_l1, kv_s_idx, l0b_qk[0, :, :], 0, 384, 128, kv_max_slot)
    if d < 3:
        _l1_to_l0b_rev(d + 1, rev_d, kv_l1, kv_s_idx, l0b_qk[d + 1, :, :], (d + 1) * 128, (2 - d) * 128, 128, kv_max_slot)
    if d == 0:
        if is_tail_only or (step > 0):
            if reuse_q:
                _l1_to_aq_rev(nxt_aq, rev_d, q_l1, q_slot, aq[nxt_aq, :, 0:64], 128, 256, 64, q_max_slot)
            else:
                _l1_to_aq_rev(nxt_aq, rev_d, q_l1, q_slot, aq[nxt_aq, :, :], 128, 256, 128, q_max_slot)
    elif 0 < d < 3:
        _wait_flag_b2("M_MTE1", 4, nxt_aq)
        _copy_rev_slice(rev_d, q_l1, q_slot, aq[nxt_aq, :, :], (d + 1) * 128, (2 - d) * 128, 128, q_max_slot)
        if d == 2 and rel_q_l1:
            _set_flag_b2("MTE1_MTE2", 0, q_slot)
        _set_flag_b2("MTE1_M", 4, nxt_aq)
    if d == 2:
        if v3_nogap and is_tail_only:
            _l1_to_l0b(0, kv_l1, kv_pv_idx, 0, 128, l0b_pv[0, :, :], kv_max_slot)
            _l1_to_l0b(1, kv_l1, kv_pv_idx, 448, 64, l0b_pv64[2, :, :], kv_max_slot)
        elif (not is_tail_only) and do_pv_pre:
            _l1_to_l0b(0, kv_l1, kv_pv_idx, 0, 128, l0b_pv[0, :, :], kv_max_slot)
        elif v3_nogap and (not is_tail_only):
            if True if total_k is None else (step + 1 < total_k):
                _sync_pair_wait("PIPE_MTE1", kv_pv_idx)
                _l1_to_l0b_rev(0, ((step + 1) & 1) != 0, kv_l1, kv_pv_idx, l0b_qk[0, :, :], 0, 384, 128, kv_max_slot)
    if d == 3 and (not is_tail_only) and do_pv_pre:
        _l1_to_l0b_pv64(kv_l1, kv_pv_idx, l0b_pv64, kv_max_slot)
    T.ascend_wait_flag("MTE1_M", d)
    if d == 0:
        if not reuse_q:
            _wait_flag_b2("MTE1_M", 4, cur_aq)
        if (True if is_tail_only else ((step > 0) if wait_l0c_d0 is None else wait_l0c_d0)):
            T.gemm(aq[cur_aq, :, :], l0b_qk[0, :, :], shared_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
        else:
            T.gemm(aq[cur_aq, :, :], l0b_qk[0, :, :], shared_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=0)
    elif d < 3:
        _wait_flag_b2("MTE1_M", 4, cur_aq)
        T.gemm(aq[cur_aq, :, :], l0b_qk[d, :, :], shared_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=0)
    else:
        _wait_flag_b2("MTE1_M", 4, cur_aq)
        T.gemm(aq[cur_aq, :, :], l0b_qk[3, :, :], shared_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
    T.ascend_set_flag("M_MTE1", d)
    if d < 3:
        _set_flag_b2("M_MTE1", 4, cur_aq)
    elif not keep_aq1:
        _set_flag_b2("M_MTE1", 4, cur_aq)
    if d == 2 and v3_nogap and is_tail_only:
        T.ascend_wait_flag("M_MTE1", 5)
        _sync_pair_wait("PIPE_MTE1", 7)
        T.copy(s_l1[1, :, :], aq_3s[2, :, :])
        _sync_pair_set("PIPE_MTE1", 7)
        T.ascend_set_flag("MTE1_M", 5)
    if d == 0 and (not is_tail_only) and step == 0:
        if wait_q_tail_d0 is None or wait_q_tail_d0:
            T.ascend_wait_flag("MTE2_MTE1", 2)
        _l1_to_l0b(5, q_l1, q_slot, 128, 128, aq[1, :, :], q_max_slot)
@T.macro
def aic_qk_step_m128(step, q_slot, kv_s_idx, kv_pv_idx, rel_q_l1, reuse_q, keep_aq1, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, lg, wait_l0c_d0=None, wait_q_tail_d0=None, preload_pv=None, is_tail_only: bool = False, const_parity: int = -1, kv_max_slot: int = -1, q_max_slot: int = -1, v3_nogap: bool = False, s_l1=None, aq_3s=None, total_k=None):
    rev_d = (const_parity != 0) if const_parity >= 0 else ((step & 1) != 0)
    aq0 = const_parity if const_parity >= 0 else (step & 1)
    aq1 = (const_parity ^ 1) if const_parity >= 0 else ((step + 1) & 1)
    do_pv_pre = (False if is_tail_only else ((step >= 2) if preload_pv is None else preload_pv))
    if not reuse_q:
        _l1_to_aq_rev(aq0, rev_d, q_l1, q_slot, aq[aq0, :, :], 0, 384, 128, q_max_slot)
    if (not is_tail_only) and ((step == 0) if v3_nogap else (step < 3)):
        _sync_pair_wait("PIPE_MTE1", kv_s_idx)
    for d in (0, 1, 2, 3):
        _aic_qk_d_m128(d, step, rev_d, aq0 if (d & 1) == 0 else aq1, aq1 if (d & 1) == 0 else aq0, q_slot, kv_s_idx, kv_pv_idx, rel_q_l1, reuse_q, keep_aq1, do_pv_pre, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, wait_l0c_d0, wait_q_tail_d0, is_tail_only, kv_max_slot, q_max_slot, v3_nogap, s_l1, aq_3s, total_k)
    if const_parity >= 0:
        _pv_fixpipe_drain(10 if const_parity != 0 else 9, shared_l0c, lg[const_parity, :, :], 13 if const_parity != 0 else 15)
    else:
        lg_s2 = step & 1
        _pv_fixpipe_drain(T.if_then_else(lg_s2 != 0, 10, 9), shared_l0c, lg[lg_s2, :, :], T.if_then_else(lg_s2 != 0, 13, 15))
@T.macro
def aic_pv_step_m128(step, total_k, kv_pv_idx, s2, pv_first, pv_last, drain_prev_tail, s_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c, d3b_in, ostg0, ostg1, ostg3a, lg_o2_f32, is_sk: bool = False, pv_has_raw=False, is_tail_pv=False, pv_single=False, OPart=None, pv_p_slot=0, nxt_kv_idx=None, allow_tail_reload: bool = True, always_has_next: bool = False, kv_max_slot: int = -1, defer_o2_o3a: bool = False, p_step=0, drain_prev_o2=False):
    sp = step & 1
    if not is_sk:
        _sync_pair_wait("PIPE_MTE1", 6 + s2)
    _wait_flag_b2("M_MTE1", 4, sp)
    T.copy(s_l1[s2, :, :], aq[sp, :, :64])
    _set_flag_b2("MTE1_M", 4, sp)
    _sync_pair_set("PIPE_MTE1", 6 + s2)
    if (not is_sk) and allow_tail_reload and step >= total_k:
        _l1_to_l0b(0, kv_l1, kv_pv_idx, 0, 128, l0b_pv[0, :, :], kv_max_slot)
        _l1_to_l0b_pv64(kv_l1, kv_pv_idx, l0b_pv64, kv_max_slot)
    _wait_flag_b2("MTE1_M", 4, sp)
    comp_clr, comp_wfix = (pv_first and (not pv_has_raw), drain_prev_tail and (not pv_has_raw)) if is_sk else (pv_first, drain_prev_tail)
    need_drain_now = (drain_prev_o2 and (not pv_has_raw)) if defer_o2_o3a else False
    T.ascend_wait_flag("MTE1_M", 1)
    T.gemm(aq[sp, :, :64], l0b_pv64[2, :, :], shared_l0c, clear_accum=(not pv_has_raw) if is_sk else True, unit_flag_ctrl=3)
    if is_sk and pv_single:
        T.copy(shared_l0c, OPart[pv_p_slot, :, 448:512], l2_cache_ctrl="normal_lv", unit_flag_ctrl=3)
    else:
        _pv_fixpipe_drain(8, shared_l0c, d3b_in, 5)
    _l1_to_l0b(2, kv_l1, kv_pv_idx, 128, 128, l0b_pv[2, :, :], kv_max_slot)
    T.ascend_wait_flag("MTE1_M", 0)
    _pv_gemm(aq[sp, :, :64], l0b_pv[0, :, :], o0_l0c, comp_clr, pv_last, comp_wfix)
    T.ascend_set_flag("M_MTE1", 0)
    if pv_last:
        _pv_drain_tile(is_sk, is_tail_pv, o0_l0c, OPart, pv_p_slot, 0, 128, 4, ostg0)
    T.ascend_wait_flag("M_MTE1", 3)
    T.copy(kv_l1[T.min(T.max(kv_pv_idx, 0), kv_max_slot) if kv_max_slot >= 0 else kv_pv_idx, :, 256:384], l0b_pv[3, :, :])
    _sync_pair_set("PIPE_MTE1", kv_pv_idx)
    T.ascend_set_flag("MTE1_M", 3)
    T.ascend_wait_flag("MTE1_M", 2)
    _pv_gemm(aq[sp, :, :64], l0b_pv[2, :, :], o1_l0c, comp_clr, pv_last, comp_wfix)
    T.ascend_set_flag("M_MTE1", 2)
    if pv_last:
        _pv_drain_tile(is_sk, is_tail_pv, o1_l0c, OPart, pv_p_slot, 128, 128, 3, ostg1)
    elif (not is_sk) and drain_prev_tail:
        _pv_fixpipe_drain(4, o2_l0c, ostg0)
    if defer_o2_o3a and need_drain_now:
        _pv_fixpipe_drain(4, o2_l0c, ostg0)
    if always_has_next or (step + 1 < total_k):
        nxt_kv_i = T.floormod(step + 1, 3) if nxt_kv_idx is None else nxt_kv_idx
        _sync_pair_wait("PIPE_MTE1", nxt_kv_i)
        _l1_to_l0b_rev(0, ((step + 1) & 1) != 0, kv_l1, nxt_kv_i, l0b_qk[0, :, :], 0, 384, 128, kv_max_slot)
    T.ascend_wait_flag("MTE1_M", 3)
    _pv_gemm(aq[sp, :, :64], l0b_pv[3, :, :], o2_l0c, comp_clr, pv_last, comp_wfix)
    T.ascend_set_flag("M_MTE1", 3)
    if defer_o2_o3a:
        if need_drain_now:
            _pv_fixpipe_drain(12, o3a_l0c, ostg3a)
        if is_tail_pv and pv_last:
            T.copy(o2_l0c, OPart[pv_p_slot, :, 256:384], l2_cache_ctrl="normal_lv", unit_flag_ctrl=3)
        elif (not is_tail_pv) and (p_step == total_k - 1):
            _pv_fixpipe_drain(4, o2_l0c, ostg0)
    elif is_sk and pv_last:
        _pv_drain_tile(True, is_tail_pv, o2_l0c, OPart, pv_p_slot, 256, 128, 4, ostg0)
    elif (not is_sk) and drain_prev_tail:
        _pv_fixpipe_drain(12, o3a_l0c, ostg3a)
    _pv_gemm(aq[sp, :, :64], l0b_pv64[3, :, :], o3a_l0c, comp_clr, pv_last, comp_wfix)
    T.ascend_set_flag("M_MTE1", 1)
    if defer_o2_o3a:
        if is_tail_pv and pv_last:
            T.copy(o3a_l0c, OPart[pv_p_slot, :, 384:448], l2_cache_ctrl="normal_lv", unit_flag_ctrl=3)
        elif (not is_tail_pv) and (p_step == total_k - 1):
            _pv_fixpipe_drain(12, o3a_l0c, ostg3a)
    elif is_sk and pv_last:
        _pv_drain_tile(True, is_tail_pv, o3a_l0c, OPart, pv_p_slot, 384, 64, 12, ostg3a)
    _set_flag_b2("M_MTE1", 4, sp)
@T.macro
def _t3_pv_one(ev: int, wait_ev: bool, kv_idx, c0: int, width: int, l0b_k, aq_s, dst_c, clear_c: bool, uf: int, kv_l1, raw_v_l1=None, l0b_r=None, aq_r=None, rel_kv: bool = False):
    if wait_ev:
        T.ascend_wait_flag("M_MTE1", ev)
    T.copy(kv_l1[T.min(T.max(kv_idx, 0), 2), :, c0 : c0 + width], l0b_k)
    if raw_v_l1 is not None:
        T.copy(raw_v_l1[:, c0 : c0 + width], l0b_r)
    if rel_kv:
        _sync_pair_set("PIPE_MTE1", kv_idx)
    _manual_sync("MTE1_M", ev)
    T.gemm(aq_s, l0b_k, dst_c, clear_accum=clear_c, unit_flag_ctrl=uf)
    if raw_v_l1 is not None:
        T.gemm(aq_r, l0b_r, dst_c, clear_accum=False, unit_flag_ctrl=0)
    T.ascend_set_flag("M_MTE1", ev)
@T.macro
def aic_pv_terminal_3tile_m128(kv0, kv1, kv2, s_l1, kv_l1, raw_v_l1, raw_p_l1, aq_3s, aq_raw, l0b_pv, l0b_pv64, l0b_raw128, l0b_raw64, o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c, d3b_in, ostg0, ostg1, ostg3a, lg_o2_f32):
    T.ascend_wait_flag("MTE1_M", 5)
    T.ascend_wait_flag("MTE1_M", 0)
    T.gemm(aq_3s[2, :, :], l0b_pv[0, :, :], o0_l0c, clear_accum=False, unit_flag_ctrl=0)
    T.ascend_set_flag("M_MTE1", 0)
    T.ascend_wait_flag("MTE1_M", 1)
    T.gemm(aq_3s[2, :, :], l0b_pv64[2, :, :], shared_l0c, clear_accum=True, unit_flag_ctrl=2)
    T.ascend_set_flag("M_MTE1", 1)
    _t3_pv_one(0, True, kv0, 128, 128, l0b_pv[0, :, :], aq_3s[2, :, :], o1_l0c, False, 0, kv_l1)
    for e in (2, 3, 4):
        T.ascend_wait_flag("M_MTE1", e)
    _sync_pair_wait("PIPE_MTE1", 6)
    T.copy(s_l1[0, :, :], aq_3s[0, :, :])
    _sync_pair_set("PIPE_MTE1", 6)
    _sync_pair_wait("PIPE_MTE1", 14)
    T.copy(raw_p_l1, aq_raw[12, :, :])
    _t3_pv_one(1, True, kv1, 0, 128, l0b_pv[1, :, :], aq_3s[0, :, :], o0_l0c, False, 0, kv_l1, raw_v_l1, l0b_raw128[12, :, :], aq_raw[12, :, :])
    _t3_pv_one(0, True, kv1, 448, 64, l0b_pv64[0, :, :], aq_3s[0, :, :], shared_l0c, False, 0, kv_l1, raw_v_l1, l0b_raw64[16, :, :], aq_raw[12, :, :])
    _t3_pv_one(1, True, kv1, 128, 128, l0b_pv[1, :, :], aq_3s[0, :, :], o1_l0c, False, 0, kv_l1, raw_v_l1, l0b_raw128[12, :, :], aq_raw[12, :, :])
    _sync_pair_wait("PIPE_MTE1", 7)
    T.copy(s_l1[1, :, :], aq_3s[1, :, :])
    _sync_pair_set("PIPE_MTE1", 7)
    _t3_pv_one(0, True, kv2, 0, 128, l0b_pv[0, :, :], aq_3s[1, :, :], o0_l0c, False, 3, kv_l1)
    _pv_fixpipe_drain(4, o0_l0c, ostg0, 11)
    _t3_pv_one(1, True, kv2, 448, 64, l0b_pv64[2, :, :], aq_3s[1, :, :], shared_l0c, False, 3, kv_l1)
    _pv_fixpipe_drain(8, shared_l0c, d3b_in, 5)
    _t3_pv_one(0, True, kv2, 128, 128, l0b_pv[0, :, :], aq_3s[1, :, :], o1_l0c, False, 3, kv_l1)
    _pv_fixpipe_drain(3, o1_l0c, ostg1, 11)
    _t3_pv_one(1, True, kv0, 256, 128, l0b_pv[1, :, :], aq_3s[2, :, :], o2_l0c, False, 0, kv_l1)
    _t3_pv_one(0, True, kv1, 256, 128, l0b_pv[0, :, :], aq_3s[0, :, :], o2_l0c, False, 0, kv_l1, raw_v_l1, l0b_raw128[8, :, :], aq_raw[12, :, :])
    _t3_pv_one(1, True, kv2, 256, 128, l0b_pv[1, :, :], aq_3s[1, :, :], o2_l0c, False, 3, kv_l1)
    _sync_pair_wait("PIPE_FIX", 9)
    _pv_fixpipe_drain(10, o2_l0c, lg_o2_f32, 11)
    _t3_pv_one(0, True, kv0, 384, 64, l0b_pv64[0, :, :], aq_3s[2, :, :], o3a_l0c, False, 0, kv_l1, rel_kv=True)
    _t3_pv_one(1, True, kv1, 384, 64, l0b_pv64[2, :, :], aq_3s[0, :, :], o3a_l0c, False, 0, kv_l1, raw_v_l1, l0b_raw64[24, :, :], aq_raw[12, :, :], rel_kv=True)
    _t3_pv_one(0, True, kv2, 384, 64, l0b_pv64[0, :, :], aq_3s[1, :, :], o3a_l0c, False, 3, kv_l1, rel_kv=True)
    _pv_fixpipe_drain(12, o3a_l0c, ostg3a, 11)
    T.ascend_wait_flag("M_MTE1", 0)
    T.ascend_wait_flag("M_MTE1", 1)
    for e in T.unroll(6):
        T.ascend_set_flag("M_MTE1", e)

# --- Section 5B: Shared M=64 Wave & Dual-Wave AIC/AIV Helpers ---
@T.macro
def _m64v2_pv_comp(d: int, o_l0c, aq, sp, l0b_pv, pv_first, t_pv):
    T.ascend_wait_flag("MTE1_M", d)
    if pv_first:
        T.gemm(aq[sp, :, :64], l0b_pv[d, :, :], o_l0c, clear_accum=True, unit_flag_ctrl=T.if_then_else(t_pv > 0, 2, 0))
    else:
        T.gemm(aq[sp, :, :64], l0b_pv[d, :, :], o_l0c, clear_accum=False, unit_flag_ctrl=0)
    T.ascend_set_flag("M_MTE1", d)
@T.macro
def _m64_lookahead_qk0(step, total_k, k_in, kv_l1, l0b_qk):
    if (step + 1 < total_k) and (k_in > 0) and (k_in < 16):
        nxt_kv4 = (step + 1) & 3
        _sync_pair_wait("PIPE_MTE1", nxt_kv4)
        _l1_to_l0b_rev(0, (k_in & 1) != 0, kv_l1, nxt_kv4, l0b_qk[0, :, :], 0, 384, 128, 3)
@T.macro
def _m64_dual_qk_seam(rev_d: bool, tail_q_sl2, kv_s3, kv_pv3, q_l1_64, kv_l1, aq_64, l0b_qk, l0b_pv, l0b_pv64, s_64, lg_m64):
    q_s = T.min(T.max(tail_q_sl2, 0), 3)
    _l1_to_l0b(4, q_l1_64, q_s, 384 if rev_d else 0, 128, aq_64[0, :, :], 3)
    for d in (0, 1, 2, 3):
        if d < 3:
            _l1_to_l0b(d + 1, kv_l1, kv_s3, 0 if (d == 2 and rev_d) else ((d + 1) * 128), 128, l0b_qk[d + 1, :, :], 2)
            _l1_to_l0b(5 if (d != 1) else 4, q_l1_64, q_s, (128, 256, 0 if rev_d else 384)[d], 128, aq_64[2 if (d != 1) else 0, :, :], 3)
        if d == 2:
            _l1_to_l0b(0, kv_l1, kv_pv3, 0, 128, l0b_pv[0, :, :], 2)
        elif d == 3:
            _l1_to_l0b_pv64(kv_l1, kv_pv3, l0b_pv64, 2)
        ev_a, aq_i = (4, 0) if (d & 1) == 0 else (5, 2)
        T.ascend_wait_flag("MTE1_M", d)
        T.ascend_wait_flag("MTE1_M", ev_a)
        T.gemm(aq_64[aq_i, :, :], l0b_qk[d, :, :], s_64[0, :, :], transpose_B=True, clear_accum=(d == 0), unit_flag_ctrl=2 if d == 0 else (3 if d == 3 else 0))
        T.ascend_set_flag("M_MTE1", d)
        T.ascend_set_flag("M_MTE1", ev_a)
    _pv_fixpipe_drain(10 if rev_d else 9, s_64[0, :, :], lg_m64[2 if rev_d else 0, :, :], 13 if rev_d else 15)
@T.macro
def aic_m64_qk_step(is_dual: bool, is_t16: bool, step, k_in, t_cur, n_tasks, q_sl, q_sl_m64, kv_s, kv_pv, kv_max: int, q_max: int, q_l1, kv_l1, raw_l1, aq, aq_d1, aq_d2, l0b_qk, l0b_pv, l0b_raw_qk, s_l0c, lg, k_pv=0, t_pv=0, l0b_raw_pv=None):
    aq0, aq1, lg1_i = step & 1, (step + 1) & 1, (2 if is_dual else 1)
    q_idx = 0 if is_t16 else (T.min(T.max(q_sl_m64, 0), q_max) if is_dual else _mod2(t_cur))
    if is_dual and k_in == 2:
        T.ascend_wait_flag("M_MTE1", 5)
        T.copy(q_l1[q_idx, :, 128:256], aq[2, :, :])
        T.copy(q_l1[q_idx, :, 256:384], aq[3, :, :])
        _manual_sync("MTE1_M", 5)
        T.ascend_set_flag("M_MTE1", 5)
        _l1_to_l0b(4, q_l1, q_sl_m64, 0, 128, aq[0, :, :], q_max)
    if k_in < 16:
        rev_d = (k_in & 1) != 0
        if (not is_dual) and k_in == 0:
            _wait_flag_b2("M_MTE1", 4, aq0)
            T.copy(q_l1[q_idx, :, 0:128], aq[_mod2(aq0), :, :])
            _set_flag_b2("MTE1_M", 4, aq0)
        if (not is_dual) and (step < 3 or k_in == 0):
            _sync_pair_wait("PIPE_MTE1", kv_s)
            _l1_to_l0b_rev(0, rev_d, kv_l1, kv_s, l0b_qk[0, :, :], 0, 384, 128, kv_max)
        for d in (0, 1, 2, 3):
            if d < 3:
                _l1_to_l0b_rev(d + 1, (d == 2) and rev_d, kv_l1, kv_s, l0b_qk[d + 1, :, :], (d + 1) * 128, 0, 128, kv_max)
            if d == 1:
                _wait_flag_b2("M_MTE1", 4, aq1)
                if k_in == (2 if is_dual else 0):
                    _copy_rev_slice(False if is_dual else rev_d, q_l1, q_sl_m64, aq[_mod2(aq1), :, :], 384, 0, 128, q_max)
                else:
                    _copy_rev_slice(rev_d, q_l1, q_sl_m64, aq[_mod2(aq1), :, 0:64], 384, 0, 64, q_max)
                _set_flag_b2("MTE1_M", 4, aq1)
            elif d == 2 and (True if is_dual else (step >= 2)):
                if is_dual or is_t16 or (k_pv < 16):
                    _l1_to_l0b(0, kv_l1, kv_pv, 0, 128, l0b_pv[0, :, :], kv_max)
                else:
                    _l1_to_l0b(0, raw_l1, t_pv & 1, 0, 128, l0b_raw_pv[0, :, :], 1)
            T.ascend_wait_flag("MTE1_M", d)
            if d == 0:
                if k_in == (2 if is_dual else 0):
                    if is_dual:
                        T.ascend_wait_flag("MTE1_M", 4)
                    else:
                        _wait_flag_b2("MTE1_M", 4, aq0)
                T.gemm(aq[_mod2(aq0), :, :], l0b_qk[0, :, :], s_l0c[0, :, :] if is_dual else s_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=2 if is_dual else T.if_then_else(step == 0, 0, 2))
                _set_flag_b2("M_MTE1", 4, aq0)
                if (not is_dual) and step == 0:
                    T.ascend_wait_flag("MTE2_MTE1", 2)
                    if not is_t16:
                        T.ascend_wait_flag("M_MTE1", 6)
                    T.copy(q_l1[0, :, 128:256], aq_d1)
                    T.copy(q_l1[0, :, 256:384], aq_d2)
                    _manual_sync("MTE1_M", 6)
            elif d == 1:
                T.gemm(aq[2, :, :] if is_dual else aq_d1, l0b_qk[1, :, :], s_l0c[0, :, :] if is_dual else s_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=0)
            elif d == 2:
                T.gemm(aq[3, :, :] if is_dual else aq_d2, l0b_qk[2, :, :], s_l0c[0, :, :] if is_dual else s_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=0)
            else:
                _wait_flag_b2("MTE1_M", 4, aq1)
                T.gemm(aq[_mod2(aq1), :, :], l0b_qk[3, :, :], s_l0c[0, :, :] if is_dual else s_l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
            T.ascend_set_flag("M_MTE1", d)
        if aq0 == 0:
            _pv_fixpipe_drain(9, s_l0c[0, :, :] if is_dual else s_l0c, lg[0, :, :], 15)
        else:
            _pv_fixpipe_drain(10, s_l0c[0, :, :] if is_dual else s_l0c, lg[lg1_i, :, :], 13)
    else:
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 14 if is_dual else (5 if is_t16 else T.if_then_else((t_cur & 1) != 0, 8, 5)))
        for d in (0, 1, 2, 3):
            if is_dual:
                T.ascend_wait_flag("M_MTE1", d)
                T.copy(raw_l1[:, d * 128 : (d + 1) * 128], l0b_raw_qk[d * 4, :, :])
                T.ascend_set_flag("MTE1_M", d)
            else:
                _l1_to_l0b(d, raw_l1, 0 if is_t16 else (t_cur & 1), d * 128, 128, l0b_raw_qk[d * 4, :, :], 0 if is_t16 else 1)
            if d == 1:
                _wait_flag_b2("M_MTE1", 4, 1 if is_dual else aq1)
                T.copy(q_l1[q_idx, :, 384:512], aq[1 if is_dual else _mod2(aq1), :, :])
                if is_dual or (not is_t16):
                    _set_flag_b2("MTE1_MTE2", 0, q_sl)
                _set_flag_b2("MTE1_M", 4, 1 if is_dual else aq1)
            elif d == 2:
                _l1_to_l0b(0, kv_l1, kv_pv, 0, 128, l0b_pv[0, :, :], kv_max)
            T.ascend_wait_flag("MTE1_M", d)
            if d == 0:
                T.gemm(aq[0 if is_dual else _mod2(aq0), :, :], l0b_raw_qk[0, :, :], s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
                _set_flag_b2("M_MTE1", 4, 0 if is_dual else aq0)
            elif d == 1:
                T.gemm(aq[2, :, :] if is_dual else aq_d1, l0b_raw_qk[4, :, :], s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], transpose_B=True, clear_accum=False, unit_flag_ctrl=0)
            elif d == 2:
                T.gemm(aq[3, :, :] if is_dual else aq_d2, l0b_raw_qk[8, :, :], s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], transpose_B=True, clear_accum=False, unit_flag_ctrl=0)
                if (not is_dual) and (not is_t16):
                    T.ascend_set_flag("M_MTE1", 6)
                    if (t_cur + 1) < n_tasks:
                        _wait_flag_b2("MTE2_MTE1", 0, _mod2(t_cur + 1))
                        T.ascend_wait_flag("M_MTE1", 6)
                        T.copy(q_l1[_mod2(t_cur + 1), :, 128:256], aq_d1)
                        T.copy(q_l1[_mod2(t_cur + 1), :, 256:384], aq_d2)
                        T.ascend_set_flag("MTE1_M", 6)
            else:
                _wait_flag_b2("MTE1_M", 4, 1 if is_dual else aq1)
                T.gemm(aq[1 if is_dual else _mod2(aq1), :, :], l0b_raw_qk[12, :, :], s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                _set_flag_b2("M_MTE1", 4, 1 if is_dual else aq1)
            T.ascend_set_flag("M_MTE1", d)
        if is_dual or (aq0 == 0):
            _pv_fixpipe_drain(9, s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], lg[0, :, :16], 15)
        else:
            _pv_fixpipe_drain(10, s_l0c[0, :, :16] if is_dual else s_l0c[:, :16], lg[lg1_i, :, :16], 13)
@T.macro
def aic_m64_pv_comp_step(is_dual: bool, step, total_k, k2, t_pv, k_next, kv_pv, kv_max: int, s2, sp, pv_first, s_l1, kv_l1, aq, l0b_qk, l0b_pv, o0, o1, o2, o3, o2_p1=None, o3a_p1=None, ostg=None, ostg3a=None):
    if is_dual:
        _sync_pair_wait("PIPE_MTE1", 6 + s2)
        _wait_flag_b2("M_MTE1", 4, sp)
        T.copy(s_l1[_mod2(s2), :, :], aq[_mod2(sp), :, :64])
        _set_flag_b2("MTE1_M", 4, sp)
        _sync_pair_set("PIPE_MTE1", 6 + s2)
        _wait_flag_b2("MTE1_M", 4, sp)
    _l1_to_l0b(1, kv_l1, kv_pv, 128, 128, l0b_pv[1, :, :], kv_max)
    _m64v2_pv_comp(0, o0, aq, _mod2(sp), l0b_pv, pv_first, 1 if is_dual else t_pv)
    _l1_to_l0b(2, kv_l1, kv_pv, 256, 128, l0b_pv[2, :, :], kv_max)
    _m64v2_pv_comp(1, o1, aq, _mod2(sp), l0b_pv, pv_first, 0 if is_dual else t_pv)
    if is_dual and pv_first:
        _pv_fixpipe_drain(4, o2_p1, ostg[0, :, :])
    T.ascend_wait_flag("M_MTE1", 3)
    T.copy(kv_l1[T.min(T.max(kv_pv, 0), kv_max), :, 384:512], l0b_pv[3, :, :])
    _sync_pair_set("PIPE_MTE1", kv_pv)
    T.ascend_set_flag("MTE1_M", 3)
    _m64v2_pv_comp(2, o2, aq, _mod2(sp), l0b_pv, pv_first, 1 if is_dual else t_pv)
    if is_dual:
        if pv_first:
            _pv_fixpipe_drain(12, o3a_p1, ostg3a)
        if k2 < 15:
            _sync_pair_wait("PIPE_MTE1", kv_pv)
            _l1_to_l0b_rev(0, ((step + 1) & 1) != 0, kv_l1, kv_pv, l0b_qk[0, :, :], 0, 384, 128, 2)
    else:
        _m64_lookahead_qk0(step, total_k, k_next, kv_l1, l0b_qk)
    _m64v2_pv_comp(3, o3, aq, _mod2(sp), l0b_pv, pv_first, 0 if is_dual else t_pv)
    if is_dual:
        _set_flag_b2("M_MTE1", 4, sp)
@T.macro
def _m64_term_tile(is_dual: bool, is_t16: bool, di: int, kv_max: int, kv_t2, raw_sl, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, oc, ob, osl: int, flg: int):
    ek, er, lr = (di & 1) * 2, (di & 1) * 2 + 1, 4 + (di & 1) * 8
    nek, ner, nlr = 2 - ek, 3 - ek, 12 - (di & 1) * 8
    if di < 3:
        nc0 = (di + 1) * 128
        T.ascend_wait_flag("M_MTE1", nek)
        T.copy(kv_l1[T.min(T.max(kv_t2, 0), kv_max), :, nc0 : nc0 + 128], l0b_pv[nek, :, :])
        if di == 2:
            _sync_pair_set("PIPE_MTE1", kv_t2)
        T.ascend_set_flag("MTE1_M", nek)
        if is_dual:
            T.ascend_wait_flag("M_MTE1", ner)
            T.copy(raw_l1[:, nc0 : nc0 + 128], l0b_raw_pv[nlr, :, :])
            T.ascend_set_flag("MTE1_M", ner)
        else:
            _l1_to_l0b(ner, raw_l1, raw_sl, nc0, 128, l0b_raw_pv[nlr, :, :], 0 if is_t16 else 1)
    T.ascend_wait_flag("MTE1_M", ek)
    T.gemm(aq[0, :, :64], l0b_pv[ek, :, :], oc, clear_accum=False, unit_flag_ctrl=0)
    T.ascend_set_flag("M_MTE1", ek)
    T.ascend_wait_flag("MTE1_M", er)
    T.gemm(aq[1, :, :16], l0b_raw_pv[lr, :, :], oc, clear_accum=False, unit_flag_ctrl=3)
    T.ascend_set_flag("M_MTE1", er)
    T.dual_copy(oc, ob[osl, :, :], unit_flag_ctrl=3)
    _sync_pair_set("PIPE_FIX", flg)
@T.macro
def aic_m64_terminal_pv(is_dual: bool, is_t16: bool, kv_t2, s_t2, s_t1, raw_sl, s_l1, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o0, o1, o2, o3, ostg01, ostg23, ostg_m64):
    kv_max = 2 if is_dual else 3
    for ev_a, s_cc, s_idx, a_i, w_c in ((4, s_t2, 1 if is_dual else _mod2(s_t2), 0, 64), (5, s_t1, 0 if is_dual else _mod2(s_t1), 1, 16)):
        _sync_pair_wait("PIPE_MTE1", 6 + s_cc)
        T.ascend_wait_flag("M_MTE1", ev_a)
        T.copy(s_l1[s_idx, :, :w_c], aq[a_i, :, :w_c])
        T.ascend_set_flag("MTE1_M", ev_a)
        _sync_pair_set("PIPE_MTE1", 6 + s_cc)
    _sync_pair_wait("PIPE_FIX", 4)
    if is_dual:
        _sync_pair_wait("PIPE_FIX", 3)
    _l1_to_l0b(0, kv_l1, kv_t2, 0, 128, l0b_pv[0, :, :], kv_max)
    if is_dual:
        T.ascend_wait_flag("M_MTE1", 1)
        T.copy(raw_l1[:, 0:128], l0b_raw_pv[4, :, :])
        T.ascend_set_flag("MTE1_M", 1)
    else:
        _l1_to_l0b(1, raw_l1, raw_sl, 0, 128, l0b_raw_pv[4, :, :], 0 if is_t16 else 1)
    T.ascend_wait_flag("MTE1_M", 4)
    T.ascend_wait_flag("MTE1_M", 5)
    _m64_term_tile(is_dual, is_t16, 0, kv_max, kv_t2, raw_sl, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o0, ostg_m64 if is_dual else ostg01, 0, 11 if is_dual else 5)
    _m64_term_tile(is_dual, is_t16, 1, kv_max, kv_t2, raw_sl, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o1, ostg_m64 if is_dual else ostg01, 1, 11 if is_dual else 8)
    _m64_term_tile(is_dual, is_t16, 2, kv_max, kv_t2, raw_sl, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o2, ostg_m64 if is_dual else ostg23, 2 if is_dual else 0, 11)
    _m64_term_tile(is_dual, is_t16, 3, kv_max, kv_t2, raw_sl, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o3, ostg_m64 if is_dual else ostg23, 3 if is_dual else 1, 11 if is_dual else 4)
    T.ascend_set_flag("M_MTE1", 4)
    T.ascend_set_flag("M_MTE1", 5)

@T.macro
def _dual_aiv_p2_raw_sink(sid, bx, tail_tok, cur_raw_base, raw_num_rows, window_size, RawKV, RawIdx, Sink, sink_ub, vraw, out_vm):
    T.copy(Sink[(bx & 1) * 64 + sid * 32 : (bx & 1) * 64 + sid * 32 + 32], sink_ub[:32], l2_cache_ctrl="normal_fv")
    T.ascend_set_flag("MTE2_V", 4)
    _manual_sync("V_MTE2", 6)
    aiv_raw3_load_rows(True, sid, tail_tok, cur_raw_base, 0, raw_num_rows, window_size, RawKV, RawIdx, vraw, out_vm, 0, "normal_fv")
    if sid == 0:
        T.ascend_set_flag("MTE2_V", 6)
@T.macro
def aiv_m64_softmax_raw_send(is_dual: bool, s2, raw_vm, scale, lg_flat, scmax_ub, rsum_ub, ov_ub, s_dst, s_dst_flat, s_l1):
    T.ascend_wait_flag("MTE3_V", 1)
    T.ascend_cross_core_wait_flag(4, "PIPE_V", 15 if is_dual else T.if_then_else(s2 != 0, 13, 15))
    vf_softmax_raw_last_m64(0 if is_dual else s2, raw_vm, scale, lg_flat, scmax_ub, rsum_ub, ov_ub, s_dst_flat)
    T.ascend_set_flag("V_MTE3", 1)
    T.ascend_cross_core_set_flag(4, "PIPE_V", 9 if is_dual else T.if_then_else(s2 != 0, 10, 9))
    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 6 if is_dual else (6 + s2))
    T.ascend_wait_flag("V_MTE3", 1)
    T.dual_copy(s_dst[0, :, :16] if is_dual else s_dst[:, :16], s_l1[0 if is_dual else _mod2(s2), :, :16])
    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6 if is_dual else (6 + s2))
    T.ascend_set_flag("MTE3_V", 1)
@T.macro
def aiv_emit_m64_o5_4tile(is_dual: bool, write_lse: bool, o5_it, o5_s, sid, ostg01, ostg23, ostg_m64, fin_bf_p2, den_ub, O_hg, Lse_hg):
    for dc, ob, osl, flg_d, b2, ev_m in (
        (0, ostg_m64 if is_dual else ostg01, 0, 11 if is_dual else 5, 0, 0),
        (1, ostg_m64 if is_dual else ostg01, 1, 11 if is_dual else 8, 1, 3),
        (2, ostg_m64 if is_dual else ostg23, 2 if is_dual else 0, 11, 0, 0),
        (3, ostg_m64 if is_dual else ostg23, 3 if is_dual else 1, 11 if is_dual else 4, 1, 3),
    ):
        T.ascend_cross_core_wait_flag(4, "PIPE_V", flg_d)
        T.ascend_wait_flag("MTE3_V", ev_m)
        vf_final_o128_noraw(o5_s, ob, fin_bf_p2, den_ub, slot_o=osl, M_half=32, dst_sl=b2, col_off=0)
        if (not is_dual) and dc == 3:
            T.ascend_cross_core_set_flag(4, "PIPE_V", 4)
        _manual_sync("V_MTE3", ev_m)
        T.copy(fin_bf_p2[b2, :32, :], O_hg[o5_it, sid * 32 : sid * 32 + 32, dc * 128 : (dc + 1) * 128], l2_cache_ctrl="notalloc_ci")
        if dc == 3 and write_lse:
            T.copy(den_ub[o5_s, 1, :32], Lse_hg[o5_it, sid * 32 : sid * 32 + 32], l2_cache_ctrl="notalloc_ci")
        T.ascend_set_flag("MTE3_V", ev_m)

# --- Section 6: Builder 1 鈥?Unified M=128 & M=128+M=64 Dual Engine ---
def build_m128_steady_primfunc(*, mode: str = "steady", write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "notalloc_clean"):
    const_waves = {"t32": 1, "t1w": 1, "t64": 2, "t96": 3, "dual80": 2, "dual112": 3}.get(mode, 0)
    is_1w, is_t1w, is_m32, is_smallps = mode in ("t32", "t1w"), (mode == "t1w"), (mode == "steady_m32"), mode in ("smallps", "smallps_gen")
    is_dual, is_dual_exact = mode in ("dual80", "dual112", "dual"), mode in ("dual80", "dual112")
    const_grid32, is_pow2 = mode not in ("steady_gen", "smallps_gen"), (ps_mode != "nonpow2")
    q_l1_slots, v_mte2_evs = (1 if is_1w else 2), ((0, 1, 3, 6, 7) if is_smallps else (0, 1, 3))
    T_len = {"t32": 32, "t64": 64, "t96": 96, "dual80": 80, "dual112": 112}.get(mode, T.dynamic("T_len"))
    bt_rows, max_bpr, raw_bytes_len, comp_bytes_len = T.dynamic("bt_rows"), T.dynamic("max_bpr"), T.dynamic("raw_bytes_len", "int64"), T.dynamic("comp_bytes_len", "int64")
    @T.prim_func
    def sfa_decode_m128(
        Q: T.Tensor((T_len, 128, 512), "bfloat16"), RawKV: T.Tensor((raw_bytes_len,), "uint8"), CompKV: T.Tensor((comp_bytes_len,), "uint8"), BlkTable: T.Tensor((bt_rows, max_bpr), "int32"),
        ReqIndices: T.Tensor((T_len,), "int32"), RawIdx: T.Tensor((T_len, 3), "int32"), CompIdx: T.Tensor((T_len, 1024), "int32"), Sink: T.Tensor((128,), "float32"),
        O: T.Tensor((T_len, 128, 512), "bfloat16"), LseOut: T.Tensor((T_len, 128), "float32"), num_reqs: T.int32, window_size: T.int32, num_blocks: T.int32, page_size: T.int32, page_shift: T.int32, inv_ps: T.float32, scale: T.float32, grid_blocks: T.int32,
    ):
        with T.Kernel(32 if const_grid32 else grid_blocks) as bx:
            kv_l1, q_l1, s_l1, raw_v_l1 = T.alloc_l1((3, 64, 512), "bfloat16"), T.alloc_l1((q_l1_slots, 128, 512), "bfloat16"), T.alloc_l1((2, 128, 64), "bfloat16"), T.alloc_l1((16, 512), "bfloat16")
            if not is_dual:
                raw_p_l1 = T.alloc_l1((128, 16), "bfloat16")
            aq, l0b_qk = T.alloc_l0a((2, 128, 128), "bfloat16"), T.alloc_l0b((4, 64, 128), "bfloat16")
            aq_3s, aq_raw = T.view(aq, shape=(4, 128, 64), dtype="bfloat16"), T.view(aq, shape=(16, 128, 16), dtype="bfloat16")
            l0b_pv, l0b_pv64, l0b_raw128, l0b_raw64 = T.view(l0b_qk, shape=(4, 64, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(8, 64, 64), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(32, 16, 64), dtype="bfloat16")
            o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c = T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 64), "float32"), T.alloc_l0c((128, 64), "float32")
            d3b_in, d3b_acc, lg = T.alloc_shared((64, 64), "float32"), T.alloc_shared((64, 64), "float32"), T.alloc_shared((2, 64, 64), "float32")
            d3b_in_flat, d3b_acc_flat, d3b_fin_bf16, lg_flat, lg_o2_f32, lg_o2_bf16 = T.view(d3b_in, shape=(4096,), dtype="float32"), T.view(d3b_acc, shape=(4096,), dtype="float32"), T.view(d3b_acc, shape=(128, 64), dtype="bfloat16"), T.view(lg, shape=(2, 4096), dtype="float32"), T.view(lg, shape=(64, 128), dtype="float32"), T.view(lg, shape=(128, 128), dtype="bfloat16")
            ostg, ostg3a = T.alloc_shared((2, 64, 128), "float32"), T.alloc_shared((64, 64), "float32")
            ostg_bf16, ostg3a_bf16, qchunk_bf16, qchunk_u32 = T.view(ostg, shape=(2, 128, 128), dtype="bfloat16"), T.view(ostg3a, shape=(128, 64), dtype="bfloat16"), T.view(ostg3a, shape=(16, 512), dtype="bfloat16"), T.view(ostg3a, shape=(16, 256), dtype="uint32")
            raw8, nz, s_dst, sc_bf, vraw = T.alloc_shared((2, 32, 544), "uint8"), T.alloc_shared((33, 512), "bfloat16"), T.alloc_shared((64, 64), "bfloat16"), T.alloc_shared((1024,), "bfloat16"), T.alloc_shared((2, 3, 512), "bfloat16")
            nz_raw_p, s_dst_flat, raw_sc_tmp, mask_tmp, vraw_u32 = T.view(sc_bf, shape=(64, 16), dtype="bfloat16"), T.view(s_dst, shape=(4096,), dtype="bfloat16"), T.view(sc_bf, shape=(512,), dtype="float32"), T.view(sc_bf, shape=(512,), dtype="uint32"), T.view(vraw, shape=(2, 3, 256), dtype="uint32")
            sraw, wraw, den_ub, ci_ub, ri_ub, ov_ub = T.alloc_shared((3, 64), "float32"), T.alloc_shared((2, 3, 64), "float32"), T.alloc_shared((2, 2, 64), "float32"), T.alloc_shared((1024,), "int32"), T.alloc_shared((64,), "int32"), T.alloc_shared((64,), "uint32")
            sraw_flat = T.view(sraw, shape=(192,), dtype="float32")
            rm_ub, tf_ub, tok_ring, sink_ub, rmax_ub, scmax_ub, rsum_ub = T.alloc_shared((64,), "uint32"), T.alloc_shared((8, 8), "uint32"), T.alloc_shared((8, 64), "uint32"), T.alloc_shared((64,), "float32"), T.alloc_shared((128,), "float32"), T.alloc_shared((128,), "float32"), T.alloc_shared((128,), "float32")
            rm_ub16, tok_ring64 = T.view(rm_ub, shape=(128,), dtype="uint16"), T.view(tok_ring, shape=(8, 32), dtype="uint64")
            if is_smallps:
                ri_ub_u32, pb_ub, bid_ub = T.view(ri_ub, shape=(64,), dtype="uint32"), T.alloc_shared((2, _PB_CAP), "int32"), T.alloc_shared((4, 64), "uint32")
                pb_pair_dst, bid_ub64, ss_vm = T.view(pb_ub, shape=(2, _PB_CAP // 16, 2, 8), dtype="int32"), T.view(bid_ub, shape=(4, 32), dtype="uint64"), T.alloc_ss((8, 2), "uint32")
            else:
                bt_ub = T.alloc_shared((2176,), "int32")
            if is_dual:
                q_l1_64, s_l1_64, aq_64, l0b_raw_qk = T.view(q_l1, shape=(4, 64, 512), dtype="bfloat16"), T.view(s_l1, shape=(4, 64, 64), dtype="bfloat16"), T.view(aq, shape=(4, 64, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16")
                o0_64, o1_64, s_64, lg_m64 = T.view(o0_l0c, shape=(2, 64, 128), dtype="float32"), T.view(o1_l0c, shape=(2, 64, 128), dtype="float32"), T.view(shared_l0c, shape=(2, 64, 64), dtype="float32"), T.view(lg, shape=(4, 32, 64), dtype="float32")
                ostg_m64, fin_bf_p2, s_dst_m64 = T.view(ostg, shape=(4, 32, 128), dtype="float32"), T.view(ostg3a, shape=(2, 32, 128), dtype="bfloat16"), T.view(s_dst, shape=(2, 32, 64), dtype="bfloat16")
                Q_hg, O_hg, Lse_hg = T.StridedTensor((T_len * 2, 64, 512), (32768, 512, 1), "bfloat16", data=Q.data), T.StridedTensor((T_len * 2, 64, 512), (32768, 512, 1), "bfloat16", data=O.data), T.StridedTensor((T_len * 2, 64), (64, 1), "float32", data=LseOut.data)
                T.annotate_layout({lg: make_ascend_l0c_layout(lg), lg_m64: make_ascend_l0c_layout(lg_m64), nz: make_ascend_compact_nz_layout(nz), s_dst: make_ascend_compact_nz_layout(s_dst), s_dst_m64: make_ascend_compact_nz_layout(s_dst_m64), o0_64: make_ascend_l0c_layout(o0_64), o1_64: make_ascend_l0c_layout(o1_64), s_64: make_ascend_l0c_layout(s_64)})
            else:
                T.annotate_layout({lg: make_ascend_l0c_layout(lg), nz: make_ascend_compact_nz_layout(nz), nz_raw_p: make_ascend_compact_nz_layout(nz_raw_p), s_dst: make_ascend_compact_nz_layout(s_dst)})
            if const_waves > 0:
                n_tasks_e, start_tok_e = const_waves, bx * const_waves
            elif is_m32 or is_dual:
                n_tasks_e = T_len >> 5
                start_tok_e = bx * n_tasks_e
            elif const_grid32:
                qp_e, qr_e = T_len >> 5, T_len & 31
                n_tasks_e, start_tok_e = qp_e + T.if_then_else(bx < qr_e, 1, 0), bx * qp_e + T.if_then_else(bx < qr_e, bx, qr_e)
            else:
                active = T.if_then_else(T_len < grid_blocks, T_len, grid_blocks)
                qp_e = T.if_then_else(active > 0, T.truncdiv(T_len, active), 0)
                qr_e = T_len - qp_e * active
                n_tasks_e, start_tok_e = T.if_then_else(bx < active, qp_e + T.if_then_else(bx < qr_e, 1, 0), 0), bx * qp_e + T.if_then_else(bx < qr_e, bx, qr_e)
            total_k_e, tail_item_e = (const_waves * 16 if const_waves > 0 else (n_tasks_e << 4)), ((const_waves * 64 + bx) if is_dual_exact else (((T_len >> 5) << 6) + bx))
            with T.Cube():
                bind_dyn = (const_waves == 0) and (not is_m32)
                n_tasks, start_tok = (T.alloc_var("int32", init=n_tasks_e) if bind_dyn else n_tasks_e), (T.alloc_var("int32", init=start_tok_e) if bind_dyn else start_tok_e)
                total_k = T.alloc_var("int32", init=n_tasks << 4) if bind_dyn else total_k_e
                if is_dual:
                    tail_item, has_tail_i = (tail_item_e if is_dual_exact else T.alloc_var("int32", init=tail_item_e)), (1 if is_dual_exact else T.alloc_var("int32", init=T.if_then_else(bx < ((T_len & 31) << 1), 1, 0)))
                    has_tail, tail_q_sl = (True if is_dual_exact else (has_tail_i != 0)), ((const_waves & 1) if is_dual_exact else (n_tasks & 1))
                    tail_q_sl2 = (tail_q_sl << 1) if is_dual_exact else (T.min(T.max(tail_q_sl, 0), 1) * 2)
                if True if (const_grid32 and (not is_t1w)) else ((bx < T_len) if is_t1w else (n_tasks > 0)):
                    _aic_load_q0_split(Q, start_tok, q_l1)
                    T.set_mmad_direction("n")
                    for e in T.unroll(6):
                        T.ascend_set_flag("M_MTE1", e)
                    for f in (0, 1, 2, 6, 7):
                        _sync_pair_set("PIPE_MTE1", f)
                    if not is_1w:
                        T.ascend_set_flag("MTE1_MTE2", 1)
                    T.ascend_wait_flag("MTE2_MTE1", 0)
                    kv_s3, kv_pv3 = T.alloc_var("int32", init=0), T.alloc_var("int32", init=1)
                    aic_n = ((const_waves * 16 + 17) if is_dual_exact else (total_k + T.if_then_else(has_tail_i != 0, 17, 2))) if is_dual else ((const_waves * 16 - 1) if const_waves > 0 else (total_k - 1))
                    for step in T.serial(aic_n):
                        if (not is_dual) or (step < total_k):
                            k_in, t_cur = (step if is_1w else (step & 15)), (0 if is_1w else (step >> 4))
                            q_slot, qk_last, reuse_q = (0 if is_1w else (t_cur & 1)), (False if is_1w else (k_in == 15)), ((step >= 1) if is_1w else ((step >= 1) and (k_in != 0)))
                            if not is_1w:
                                nxt_slot = q_slot ^ 1
                                if k_in == (4 + (bx & 7)):
                                    if (t_cur + 1) < n_tasks:
                                        _wait_flag_b2("MTE1_MTE2", 0, nxt_slot)
                                        T.copy(Q[start_tok + t_cur + 1, :, :], q_l1[_mod2(nxt_slot), :, :], l2_cache_ctrl="normal_lv")
                                        _set_flag_b2("MTE2_MTE1", 0, nxt_slot)
                                    elif is_dual and has_tail:
                                        _wait_flag_b2("MTE1_MTE2", 0, nxt_slot)
                                        T.copy(Q_hg[tail_item, :, :], q_l1_64[T.min(T.max(nxt_slot, 0), 1) * 2, :, :], l2_cache_ctrl="normal_lv")
                                        _set_flag_b2("MTE2_MTE1", 0, nxt_slot)
                                if k_in == 0 and t_cur > 0:
                                    _wait_flag_b2("MTE2_MTE1", 0, q_slot)
                            aic_qk_step_m128(step, q_slot, kv_s3, kv_pv3, False if is_1w else qk_last, reuse_q, not qk_last, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, lg, kv_max_slot=2, q_max_slot=0 if is_1w else 1, v3_nogap=True, s_l1=None if is_dual else s_l1, aq_3s=None if is_dual else aq_3s)
                        elif step == total_k:
                            if has_tail:
                                _wait_flag_b2("MTE2_MTE1", 0, tail_q_sl)
                                _m64_dual_qk_seam(False, tail_q_sl2, kv_s3, kv_pv3, q_l1_64, kv_l1, aq_64, l0b_qk, l0b_pv, l0b_pv64, s_64, lg_m64)
                        elif step == total_k + 1:
                            if has_tail:
                                _m64_dual_qk_seam(True, tail_q_sl2, kv_s3, kv_pv3, q_l1_64, kv_l1, aq_64, l0b_qk, l0b_pv, l0b_pv64, s_64, lg_m64)
                        else:
                            aic_m64_qk_step(True, False, step, step - total_k, 0, 1, tail_q_sl, tail_q_sl2, kv_s3, kv_pv3, 2, 3, q_l1_64, kv_l1, raw_v_l1, aq_64, None, None, l0b_qk, l0b_pv, l0b_raw_qk, s_64, lg_m64)
                        if step >= 2 and ((not is_dual) or (step < total_k + 2)):
                            p_st = step - 2
                            k_pv, t_pv = (p_st if is_1w else (p_st & 15)), (0 if is_1w else (p_st >> 4))
                            pv_first, pv_last = ((step == 2) if is_1w else (k_pv == 0)), (False if is_1w else (k_pv == 15))
                            pv_tot = (total_k if is_dual_exact else (total_k + T.if_then_else(has_tail_i != 0, 3, 0))) if is_dual else total_k
                            aic_pv_step_m128(step, pv_tot, kv_pv3, step & 1, pv_first, pv_last, False if is_1w else (pv_first and (t_pv > 0)), s_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c, d3b_in, ostg[0, :, :], ostg[1, :, :], ostg3a, lg_o2_f32, nxt_kv_idx=kv_pv3, allow_tail_reload=(is_dual and (not is_dual_exact)), always_has_next=(not is_dual) or is_dual_exact, kv_max_slot=2)
                        elif is_dual and step >= total_k + 2:
                            aic_m64_pv_comp_step(True, step, 0, step - total_k, 0, 0, kv_pv3, 2, (step - 2) & 1, step & 1, (step - total_k) == 2, s_l1_64, kv_l1, aq_64, l0b_qk, l0b_pv, o0_64[0, :, :], o0_64[1, :, :], o1_64[0, :, :], o1_64[1, :, :], o2_l0c, o3a_l0c, ostg, ostg3a)
                        kv_s3 = kv_pv3
                        kv_pv3 = T.if_then_else(kv_pv3 == 2, 0, kv_pv3 + 1)
                    if is_dual:
                        if has_tail:
                            aic_m64_terminal_pv(True, False, kv_pv3, 1, 0, 0, s_l1_64, kv_l1, raw_v_l1, aq_64, l0b_pv, l0b_raw128, o0_64[0, :, :], o0_64[1, :, :], o1_64[0, :, :], o1_64[1, :, :], None, None, ostg_m64)
                        else:
                            _pv_fixpipe_drain(4, o2_l0c, ostg[0, :, :])
                            _pv_fixpipe_drain(12, o3a_l0c, ostg3a)
                    else:
                        aic_qk_step_m128((const_waves * 16 - 1) if const_waves > 0 else (total_k - 1), 0 if is_1w else (((const_waves - 1) & 1) if const_waves >= 2 else ((n_tasks - 1) & 1)), kv_s3, kv_pv3, not is_1w, True, False, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, lg, is_tail_only=True, const_parity=1, kv_max_slot=2, q_max_slot=0 if is_1w else 1, v3_nogap=True, s_l1=s_l1, aq_3s=aq_3s)
                        aic_pv_terminal_3tile_m128(((const_waves * 16) % 3) if const_waves > 0 else kv_pv3, ((const_waves * 16 - 2) % 3) if const_waves > 0 else T.if_then_else(kv_s3 == 0, 2, kv_s3 - 1), ((const_waves * 16 - 1) % 3) if const_waves > 0 else kv_s3, s_l1, kv_l1, raw_v_l1, raw_p_l1, aq_3s, aq_raw, l0b_pv, l0b_pv64, l0b_raw128, l0b_raw64, o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c, d3b_in, ostg[0, :, :], ostg[1, :, :], ostg3a, lg_o2_f32)
                    for e in T.unroll(6):
                        T.ascend_wait_flag("M_MTE1", e)
                    if not is_1w:
                        for e in (0, 1):
                            T.ascend_wait_flag("MTE1_MTE2", e)
                    T.set_mmad_direction("m")
            with T.Vector(2) as sid:
                bind_dyn = (const_waves == 0) and (not is_m32)
                n_tasks, start_tok = (T.alloc_var("int32", init=n_tasks_e) if bind_dyn else n_tasks_e), (T.alloc_var("int32", init=start_tok_e) if bind_dyn else start_tok_e)
                total_k = T.alloc_var("int32", init=n_tasks << 4) if bind_dyn else total_k_e
                if is_dual:
                    tail_item, has_tail_i = (tail_item_e if is_dual_exact else T.alloc_var("int32", init=tail_item_e)), (1 if is_dual_exact else T.alloc_var("int32", init=T.if_then_else(bx < ((T_len & 31) << 1), 1, 0)))
                    has_tail, tail_tok = (True if is_dual_exact else (has_tail_i != 0)), (tail_item >> 1)
                if True if (const_grid32 and (not is_t1w)) else ((bx < T_len) if is_t1w else (n_tasks > 0)):
                    ci_gm, ri_gm = T.StridedTensor((T.int64(1) << 40, 1024), (1024, 1), "int32", data=CompIdx.data), T.StridedTensor((T.int64(1) << 40,), (1,), "int32", data=ReqIndices.data)
                    ri_cnt = const_waves if (const_waves >= 2 and (not is_dual)) else 1
                    T.copy(ri_gm[T.Cast("int64", start_tok) : T.Cast("int64", start_tok) + ri_cnt], ri_ub[:ri_cnt], l2_cache_ctrl="normal_fv")
                    T.ascend_set_flag("MTE2_S", 5)
                    T.copy(ci_gm[T.Cast("int64", start_tok), :64], ci_ub[:64], l2_cache_ctrl="normal_fv")
                    if not is_smallps:
                        T.ascend_wait_flag("MTE2_S", 5)
                        req0_n = T.alloc_var("int32", init=ri_ub[0])
                        cur_raw_base, cur_has_bt, loaded_bt = T.alloc_var("int32", init=T.if_then_else((req0_n >= 0) and (req0_n < num_reqs), req0_n * window_size, -1)), T.alloc_var("int32", init=T.if_then_else((req0_n >= 0) and (req0_n < bt_rows), 1, 0)), T.alloc_var("int32", init=-1)
                        if cur_has_bt != 0:
                            T.copy(BlkTable[req0_n, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                            loaded_bt = req0_n
                    T.ascend_set_flag("MTE2_V", 5)
                    T.copy(ci_gm[T.Cast("int64", start_tok), 64:1024], ci_ub[64:1024], l2_cache_ctrl="normal_fv")
                    T.ascend_set_flag("MTE2_V", 2)
                    ps_eff, max_bpr_i64 = (128 if ps_mode == "ps128" else page_size), T.Cast("int64", max_bpr)
                    raw_num_rows, comp_num_rows = T.alloc_var("int64", init=(raw_bytes_len >> T.int64(10))), T.alloc_var("int64", init=((T.Cast("int64", num_blocks) << T.int64(7)) if ps_mode == "ps128" else (T.Cast("int64", num_blocks) * T.Cast("int64", page_size))) + (comp_bytes_len & T.int64(0)))
                    ps_u, num_blocks_u32, sid_off32, other_sid, other_off32 = T.Cast("uint32", ps_eff), T.Cast("uint32", num_blocks), sid * 32, sid ^ 1, (sid ^ 1) * 32
                    p_shift_u = T.uint32(7) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(page_shift >= 0, page_shift, 0))
                    page_mask, max_comp_u32 = (T.uint32(127) if ps_mode == "ps128" else T.if_then_else(page_shift >= 0, (T.uint32(1) << p_shift_u) - T.uint32(1), T.uint32(0))), T.alloc_var("uint32", init=(T.Cast("uint32", max_bpr) << T.uint32(7)) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(max_bpr_i64 * T.Cast("int64", page_size) > T.int64(0x7FFFFFFF), T.int64(0x7FFFFFFF), max_bpr_i64 * T.Cast("int64", page_size))))
                    if not is_smallps:
                        T.ascend_wait_flag("MTE2_V", 5)
                        vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, cur_has_bt, ps_u, p_shift_u, page_mask, inv_ps, 0, 0, 1)
                        T.ascend_set_flag("V_S", 6)
                    for e in v_mte2_evs:
                        T.ascend_set_flag("V_MTE2", e)
                    for f in (4, 3, 12):
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", f)
                    for f in (8, 9, 10):
                        T.ascend_cross_core_set_flag(4, "PIPE_V", f)
                    for e in T.unroll(6):
                        T.ascend_set_flag("MTE3_V", e)
                    if is_smallps:
                        T.ascend_wait_flag("MTE2_S", 5)
                        req0_s = T.alloc_var("int32", init=ri_ub[0])
                        sa_req, sa_has_bt = T.alloc_var("int32", init=req0_s), T.alloc_var("int32", init=T.if_then_else((req0_s >= 0) and (req0_s < bt_rows), 1, 0))
                    tile_kind, raw_vmask, l1_s = T.alloc_local((2,), "int32"), T.alloc_local((2,), "uint32"), T.alloc_var("int32", init=0)
                    tile_kind[0], tile_kind[1], raw_vmask[0], raw_vmask[1] = 0, 0, T.uint32(0), T.uint32(0)
                    if is_dual:
                        raw_vm_p2 = T.alloc_local((1,), "uint32")
                        raw_vm_p2[0] = T.uint32(0)
                    total_g1 = (((const_waves + 1) * 16) if is_dual_exact else (total_k + T.if_then_else(has_tail_i != 0, 16, 0))) if is_dual else total_k
                    aiv_n = ((const_waves * 16 + 19) if is_dual_exact else (total_k + T.if_then_else(has_tail_i != 0, 19, 8))) if is_dual else ((total_k + 6) if is_smallps else ((const_waves * 16 + 3) if const_waves > 0 else (total_k + 3)))
                    for step_raw in T.serial(aiv_n):
                        step = (step_raw - 3) if is_smallps else step_raw
                        if step >= 1 and step < total_g1 + 1:
                            aiv_n2_step((step - 1) & 1, (step - 1) & 7, l1_s, l1_s, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, kv_l1, tile_kind)
                            l1_s = T.if_then_else(l1_s == 2, 0, l1_s + 1)
                        if (step >= 0 and step < total_k) if is_smallps else (step < total_g1):
                            g1_k, g1_tok, is_p1_g1 = (step, 0, True) if is_1w else (step & 15, step >> 4, (step < total_k) if is_dual else True)
                            if is_smallps or (step == 0):
                                T.ascend_wait_flag("V_S", 6)
                            else:
                                if step == 2:
                                    T.ascend_wait_flag("V_S", 7)
                                elif (g1_k & 1) == 0 or (step == 1):
                                    T.ascend_wait_flag("V_S", 6)
                                do_rp_pre = ((g1_k & 1) == 1) and (g1_k <= 13) and (step != 1)
                                do_rp_nxt = (not is_1w) and is_p1_g1 and (g1_k == 15) and ((step + 1 < total_g1) if is_dual else (g1_tok + 1 < n_tasks))
                                if do_rp_nxt:
                                    T.ascend_wait_flag("MTE2_V", 5)
                                if do_rp_pre or do_rp_nxt:
                                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, cur_has_bt, ps_u, p_shift_u, page_mask, inv_ps, T.if_then_else(do_rp_pre, g1_k + 1, 0), (step + 1) & 7, 2)
                                    T.ascend_set_flag("V_S", 6)
                                if (not is_1w) and is_p1_g1 and g1_k == 13 and ((step + 3 < total_g1) if is_dual else (g1_tok + 1 < n_tasks)):
                                    _manual_sync("V_MTE2", 5)
                                    nxt_tok = T.if_then_else(g1_tok + 1 < n_tasks, start_tok + g1_tok + 1, tail_tok) if is_dual else (start_tok + g1_tok + 1)
                                    T.copy(ci_gm[T.Cast("int64", nxt_tok), :1024], ci_ub[:1024], l2_cache_ctrl="normal_fv")
                                    req_n = T.alloc_var("int32", init=ri_ub[g1_tok + 1] if (const_waves >= 2 and (not is_dual)) else ri_gm[T.Cast("int64", nxt_tok)])
                                    cur_raw_base, cur_has_bt = T.if_then_else((req_n >= 0) and (req_n < num_reqs), req_n * window_size, -1), T.if_then_else((req_n >= 0) and (req_n < bt_rows), 1, 0)
                                    if cur_has_bt != 0 and req_n != loaded_bt:
                                        T.copy(BlkTable[req_n, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                                        loaded_bt = req_n
                                    T.ascend_set_flag("MTE2_V", 5)
                                elif is_dual and (not is_p1_g1) and g1_k == 10:
                                    _dual_aiv_p2_raw_sink(sid, bx, tail_tok, cur_raw_base, raw_num_rows, window_size, RawKV, RawIdx, Sink, sink_ub, vraw, raw_vm_p2)
                            if is_p1_g1 and g1_k == 2:
                                if g1_tok == 0:
                                    vf_init_ov(ov_ub)
                                    T.copy(Sink[sid * 64 : sid * 64 + 64], sink_ub[:64], l2_cache_ctrl="normal_fv")
                                    T.ascend_set_flag("MTE2_V", 4)
                                if is_smallps:
                                    r0 = T.alloc_var("int32", init=T.if_then_else(g1_tok == 0, ri_ub[0], ri_gm[T.Cast("int64", start_tok + g1_tok)]))
                                    cur_rb = T.if_then_else((r0 >= 0) and (r0 < num_reqs), r0 * window_size, -1)
                                else:
                                    cur_rb = cur_raw_base
                                aiv_fetch_raw3(True, start_tok + g1_tok, cur_rb, g1_tok & 1, raw_num_rows, window_size, RawKV, RawIdx, ri_ub, vraw, raw_vmask)
                            g1_s2, ring_slot = step & 1, step & 7
                            if is_smallps:
                                vm32 = T.alloc_var("uint32", init=T.uint32(0xFFFFFFFF))
                                if tf_ub[ring_slot, 0] >= T.uint32(0x40000000):
                                    vm32 = T.uint32(0)
                                    for kk in T.serial(32):
                                        if tok_ring[ring_slot, sid_off32 + kk] < T.uint32(_INVALID_IDX_U32):
                                            vm32 = vm32 | (T.uint32(1) << T.Cast("uint32", kk))
                                ss_vm[ring_slot, sid] = vm32
                            _wait_flag_b2("V_MTE2", 0, g1_s2)
                            ring_gather_mx(sid, g1_s2, ring_slot, CompKV, comp_num_rows, tok_ring64, tf_ub, raw8, tile_kind, kv_l2_ctrl)
                            _set_flag_b2("MTE2_V", 0, g1_s2)
                            if (not is_smallps) and step == 0:
                                T.ascend_wait_flag("MTE2_V", 2)
                                vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, cur_has_bt, ps_u, p_shift_u, page_mask, inv_ps, 1, 1, 1)
                                T.ascend_set_flag("V_S", 6)
                                vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, cur_has_bt, ps_u, p_shift_u, page_mask, inv_ps, 2, 2, 2)
                                T.ascend_set_flag("V_S", 7)
                        if is_dual and has_tail and step == total_k + 11 and sid == 0:
                            aiv_unpack_kraw_l1(6, 14, raw_vm_p2[0], 0, vraw, nz, raw_v_l1)
                        if is_smallps:
                            if step >= -1 and step + 1 < total_k:
                                p1, pb1 = (step_raw - 2) & 3, (step_raw - 2) & 1
                                _wait_flag_b2("MTE2_V", 6, pb1)
                                vf_gm_s2_half(is_pow2, pb_ub, bid_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, ps_u, page_shift, ri_ub[20 + p1], ri_ub[24 + p1], ri_ub_u32[28 + p1], p1, pb1, (step_raw - 2) & 7, sid_off32)
                                _set_flag_b2("V_MTE2", 6, pb1)
                                T.ascend_set_flag("V_S", 6)
                            if step >= -2 and step + 2 < total_k:
                                p2, pb2 = (step_raw - 1) & 3, (step_raw - 1) & 1
                                T.ascend_wait_flag("V_S", 7)
                                _wait_flag_b2("V_MTE2", 6, pb2)
                                gm_stage_b_half(BlkTable, pb_ub, pb_pair_dst, bid_ub, bid_ub64, ri_ub[16 + p2], ri_ub[20 + p2], max_bpr_i64, p2, pb2, ri_ub, ri_ub_u32)
                                _set_flag_b2("MTE2_V", 6, pb2)
                        raw_do_blk8, raw_rslot, raw_tok, raw_vm, raw_do_unpack, raw_rel_flag12 = T.alloc_var("int32", init=-1), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("uint32", init=T.uint32(0)), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                        if step >= 3 and step < total_g1 + 3:
                            s4_st = step - 3
                            s4_k, s4_q, s2, score_slot = (s4_st if is_1w else (s4_st & 15)), (0 if is_1w else (s4_st >> 4)), s4_st & 1, s4_st & 7
                            s4_is_p1 = (s4_st < total_k) if is_dual else True
                            if (not is_dual) and s4_k == 15 and (True if is_1w else (s4_q + 1 == n_tasks)):
                                T.ascend_wait_flag("MTE3_V", 2)
                                T.ascend_set_flag("MTE3_V", 2)
                            if is_smallps:
                                if (step == 3) or (step + 2 >= total_k):
                                    _manual_sync("V_S", 0)
                                other_vm = T.alloc_var("uint32", init=ss_vm[score_slot, other_sid])
                                aiv_s4_step(s4_k == 0, (tf_ub[score_slot, 0] < T.uint32(0x40000000)) and (other_vm == T.uint32(0xFFFFFFFF)), 64, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1, is_smallps=True, other_off32=other_off32, other_vm=other_vm)
                            elif is_dual:
                                aiv_s4_step(s4_k == 0, tf_ub[score_slot, 0] < T.uint32(0x40000000), 0, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1, is_p1=s4_is_p1, s_dst_m64=s_dst_m64, s_l1_64=s_l1_64)
                            else:
                                aiv_s4_step(s4_k == 0, tf_ub[score_slot, 0] < T.uint32(0x40000000), 64, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1)
                            if s4_is_p1:
                                raw_tok, raw_rslot, raw_vm = start_tok + s4_q, s4_q & 1, raw_vmask[s4_q & 1]
                                if s4_k == 5:
                                    raw_do_unpack = 1
                                elif 6 <= s4_k and s4_k <= 13:
                                    raw_do_blk8 = T.if_then_else(raw_vm != T.uint32(0), s4_k - 6, -1)
                                    if (not is_1w) and s4_k == 13 and s4_q > 0:
                                        raw_rel_flag12 = 1
                                elif (not is_dual) and s4_k == 14 and (True if is_1w else (s4_q + 1 == n_tasks)):
                                    T.ascend_wait_flag("MTE3_V", 2)
                                    vf_raw_cube_weights(sraw_flat, scmax_ub, ov_ub, sc_bf)
                                    _manual_sync("V_MTE3", 2)
                                    T.dual_copy(nz_raw_p, raw_p_l1)
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 14)
                                    T.ascend_set_flag("MTE3_V", 2)
                                elif s4_k == 15:
                                    if s4_q == 0:
                                        T.ascend_wait_flag("MTE2_V", 4)
                                    vf_compute_denorm_raw3(64, write_lse, raw_rslot, scmax_ub, rsum_ub, sraw, sink_ub, ov_ub, den_ub, wraw, write_wraw=not is_1w)
                        if (not is_1w) and step >= 19 and step < (total_k + 8 if is_dual else total_k + 3) and (((step - 3) & 15) == 1):
                            q_done = ((step - 3) >> 4) - 1
                            aiv_emit_d3b_lse(write_lse, start_tok + q_done, q_done & 1, sid, d3b_acc, d3b_fin_bf16, vraw_u32, den_ub, wraw, O, LseOut)
                        aiv_raw3_dot_phase0(raw_do_blk8, raw_do_unpack, raw_tok, raw_rslot, raw_vm, scale, sid * 64, Q, qchunk_bf16, qchunk_u32, vraw, vraw_u32, raw_sc_tmp, sraw)
                        if (not is_dual) and raw_do_unpack != 0 and sid == 0 and (True if is_1w else ((((step - 3) >> 4) + 1) == n_tasks)):
                            aiv_unpack_kraw_l1(-1, -1, raw_vm, raw_rslot, vraw, nz, raw_v_l1)
                        if step >= 4 and step < (total_k + 4 if is_dual else total_k + 1):
                            d3_k = (step - 4) if is_1w else ((step - 4) & 15)
                            if d3_k == 0:
                                T.ascend_wait_flag("MTE3_V", 5)
                                T.ascend_set_flag("MTE3_V", 5)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 5)
                            if d3_k == 0:
                                vf_d3b_acc(True, d3b_in_flat, d3b_acc_flat)
                            else:
                                vf_d3b_acc(False, d3b_in_flat, d3b_acc_flat)
                            T.ascend_cross_core_set_flag(4, "PIPE_V", 8)
                        if (not is_1w) and step >= 19 and step < (total_k + 8 if is_dual else total_k + 3):
                            o5_k, q_done = (step - 3) & 15, ((step - 3) >> 4) - 1
                            o5_t, o5_d = start_tok + q_done, q_done & 1
                            if o5_k == 0 or o5_k == 2 or o5_k == 3:
                                aiv_emit_o128_pair(0, 3, T.alloc_var("int32", init=T.if_then_else(o5_k == 0, 0, o5_k - 1)), o5_d, o5_t, sid, ostg, ostg_bf16, vraw_u32, den_ub, wraw, O)
                            elif o5_k == 4:
                                aiv_emit_o_tile(64, 3, 4, -1, 384, o5_t, o5_d, sid, ostg3a, ostg3a_bf16, vraw_u32, den_ub, wraw, O, False)
                        aiv_raw3_dot_phase1(8, raw_do_blk8, raw_tok, raw_rslot, raw_vm, scale, sid * 64, Q, qchunk_bf16, qchunk_u32, vraw_u32, raw_sc_tmp, sraw)
                        if (not is_1w) and raw_rel_flag12 != 0:
                            T.ascend_cross_core_set_flag(4, "PIPE_V", 12)
                        if is_smallps and step + 3 < total_k:
                            sa_k, sa_tok, p3 = step_raw & 15, step_raw >> 4, step_raw & 3
                            if sa_k == 0:
                                T.ascend_wait_flag("MTE2_V", 5)
                            elif step_raw == 1:
                                T.ascend_wait_flag("MTE2_V", 2)
                            ri_ub[16 + p3], ri_ub[20 + p3] = sa_req, sa_has_bt
                            vf_gm_s1_half(is_pow2, ci_ub, tok_ring, bid_ub, max_comp_u32, ps_u, page_shift, inv_ps, sa_k, p3, step_raw & 7, sid_off32)
                            T.ascend_set_flag("V_S", 7)
                            if sa_k == 15 and (sa_tok + 1) < n_tasks:
                                _manual_sync("V_MTE2", 5)
                                nxt_t = start_tok + sa_tok + 1
                                r_n = T.alloc_var("int32", init=ri_gm[T.Cast("int64", nxt_t)])
                                sa_req, sa_has_bt = r_n, T.if_then_else((r_n >= 0) and (r_n < bt_rows), 1, 0)
                                T.copy(ci_gm[T.Cast("int64", nxt_t), :1024], ci_ub[:1024], l2_cache_ctrl="normal_fv")
                                T.ascend_set_flag("MTE2_V", 5)
                    if is_dual:
                        if has_tail:
                            aiv_m64_softmax_raw_send(True, 0, raw_vm_p2[0], scale, lg_flat, scmax_ub, rsum_ub, ov_ub, s_dst_m64, s_dst_flat, s_l1_64)
                            T.ascend_wait_flag("MTE2_V", 4)
                            vf_compute_denorm_noraw_m64(write_lse, 0, scmax_ub, rsum_ub, sink_ub, ov_ub, den_ub)
                            T.ascend_wait_flag("MTE3_V", 4)
                            T.ascend_set_flag("MTE3_V", 4)
                            aiv_emit_m64_o5_4tile(True, write_lse, tail_item, 0, sid, None, None, ostg_m64, fin_bf_p2, den_ub, O_hg, Lse_hg)
                        for e in T.unroll(6):
                            T.ascend_wait_flag("MTE3_V", e)
                        for e in v_mte2_evs:
                            T.ascend_wait_flag("V_MTE2", e)
                        _manual_sync("V_S", 4)
                        if ov_ub[0] != T.uint32(0):
                            for fi in T.serial((const_waves + 1) if is_dual_exact else (n_tasks + has_tail_i)):
                                is_p2_f = (fi == n_tasks)
                                aiv_exact_fallback_heads(T.if_then_else(is_p2_f, tail_tok, start_tok + fi), T.if_then_else(is_p2_f, (tail_item & 1) * 64 + sid * 32, sid * 64), T.if_then_else(is_p2_f, 32, 64), write_lse, Q, RawKV, CompKV, BlkTable, ReqIndices, RawIdx, CompIdx, Sink, O, LseOut, raw_num_rows, comp_num_rows, window_size, num_reqs, num_blocks, page_size, scale, lg, ostg3a, raw8, sc_bf, ci_ub, ri_ub, sink_ub)
                    else:
                        _manual_sync("V_S", 4)
                        ov_flag = T.alloc_var("uint32", init=ov_ub[0])
                        last_tok = start_tok if is_1w else ((start_tok + const_waves - 1) if const_waves >= 2 else (start_tok + n_tasks - 1))
                        last_den = 0 if is_1w else (((const_waves - 1) & 1) if const_waves >= 2 else ((n_tasks - 1) & 1))
                        aiv_emit_o128_noraw(0, 4, 0, last_tok, last_den, sid, ostg, ostg_bf16, den_ub, O, slot_o=0)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 5)
                        T.ascend_wait_flag("MTE3_V", 5)
                        vf_final_o64_noraw(True, last_den, d3b_acc, d3b_in, den_ub, d3b_fin_bf16)
                        T.ascend_cross_core_set_flag(4, "PIPE_V", 8)
                        _manual_sync("V_MTE3", 5)
                        T.copy(d3b_fin_bf16[:64, :], O[last_tok, sid * 64 : sid * 64 + 64, 448:512], l2_cache_ctrl="notalloc_ci")
                        if write_lse:
                            T.copy(den_ub[last_den, 1, :], LseOut[last_tok, sid * 64 : sid * 64 + 64], l2_cache_ctrl="notalloc_ci")
                        T.ascend_set_flag("MTE3_V", 5)
                        aiv_emit_o128_noraw(3, 3, 128, last_tok, last_den, sid, ostg, ostg_bf16, den_ub, O, slot_o=1)
                        aiv_emit_o128_noraw(2, -1, 256, last_tok, last_den, sid, lg_o2_f32, lg_o2_bf16, den_ub, O, rel_lg=True)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
                        T.ascend_wait_flag("MTE3_V", 4)
                        vf_final_o64_noraw(False, last_den, ostg3a, ostg3a, den_ub, ostg3a_bf16)
                        _manual_sync("V_MTE3", 4)
                        T.copy(ostg3a_bf16[:64, :], O[last_tok, sid * 64 : sid * 64 + 64, 384:448], l2_cache_ctrl="notalloc_ci")
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 12)
                        T.ascend_set_flag("MTE3_V", 4)
                        for e in T.unroll(6):
                            T.ascend_wait_flag("MTE3_V", e)
                        for e in v_mte2_evs:
                            T.ascend_wait_flag("V_MTE2", e)
                        if ov_flag != T.uint32(0):
                            for ti in T.serial(n_tasks):
                                aiv_exact_fallback_heads(start_tok + ti, sid * 64, 64, write_lse, Q, RawKV, CompKV, BlkTable, ReqIndices, RawIdx, CompIdx, Sink, O, LseOut, raw_num_rows, comp_num_rows, window_size, num_reqs, num_blocks, page_size, scale, lg, ostg3a, raw8, sc_bf, ci_ub, ri_ub, sink_ub)
    return sfa_decode_m128
@lru_cache(maxsize=64)
def compile_m128_steady(*, mode: str = "steady", write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "notalloc_clean"):
    flags = _COMPILE_FLAGS_SK if mode in ("dual80", "dual112", "dual") else _COMPILE_FLAGS
    return tilelang.compile(build_m128_steady_primfunc(mode=mode, write_lse=write_lse, ps_mode=ps_mode, kv_l2_ctrl=kv_l2_ctrl), target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS, compile_flags=flags)

# --- Section 6B: Builders 2-4 (m64_t1, m64_wave, m128_sk_hybrid) ---
# --- Shared SK / Hybrid Partition, Cube Raw3 & Phase-2 Merge Helpers ---
@T.macro
def _sk_compute_range(cid, T_val, tok_off, out_info):
    if T_val == 0:
        for i in T.unroll(9):
            out_info[i] = 0
    elif T_val == 3 or T_val == 5 or T_val == 7:
        out_info[0], tok_z = 1, T.alloc_var("int32", init=0)
        if T_val == 3:
            tok_z = T.if_then_else(cid < 11, 0, T.if_then_else(cid < 22, 1, 2))
            lc, lim = cid - T.if_then_else(tok_z < 2, tok_z * 11, 22), T.if_then_else(tok_z < 2, 5, 6)
            out_info[2], out_info[3] = lc + T.if_then_else(lc < lim, lc, lim), T.if_then_else(lc < lim, 2, 1)
        elif T_val == 5:
            tok_z = T.if_then_else(cid < 7, 0, T.if_then_else(cid < 14, 1, T.if_then_else(cid < 20, 2, T.if_then_else(cid < 26, 3, 4))))
            lc, lim = cid - T.if_then_else(tok_z < 2, tok_z * 7, 14 + (tok_z - 2) * 6), T.if_then_else(tok_z < 2, 2, 4)
            out_info[2], out_info[3] = lc * 2 + T.if_then_else(lc < lim, lc, lim), T.if_then_else(lc < lim, 3, 2)
        else:
            tok_z = T.if_then_else(cid < 20, (cid * 52) >> 8, 4 + ((cid - 20) >> 2))
            lc = cid - T.if_then_else(tok_z < 4, tok_z * 5, 20 + (tok_z - 4) * 4)
            out_info[2], out_info[3] = T.if_then_else(tok_z < 4, lc * 3 + T.if_then_else(lc < 1, lc, 1), lc * 4), T.if_then_else((tok_z < 4) and (lc >= 1), 3, 4)
        out_info[1], out_info[4], out_info[5], out_info[6], out_info[7], out_info[8] = tok_off + tok_z, 0, 0, 0, cid, 0
    else:
        q_t, r_t = T_val >> 1, (T_val & 1) << 4
        my_t, g_start = q_t + T.if_then_else(cid < r_t, 1, 0), cid * q_t + T.if_then_else(cid < r_t, cid, r_t)
        if my_t == 0:
            for i in T.unroll(9):
                out_info[i] = 0
        else:
            t0, k0 = g_start >> 4, g_start & 15
            rem0 = 16 - k0
            out_info[1], out_info[2], out_info[7] = tok_off + t0, k0, cid + t0
            if my_t <= rem0:
                out_info[0], out_info[3], out_info[4], out_info[5], out_info[6], out_info[8] = 1, my_t, 0, 0, 0, 0
            else:
                out_info[0], out_info[3], out_info[4], out_info[5], out_info[6], out_info[8] = 2, rem0, tok_off + t0 + 1, 0, my_t - rem0, cid + t0 + 1
@T.macro
def _sk_compute_span(rel_tok, T_val, out_slot0, out_ns, idx):
    if T_val == 3:
        out_slot0[idx], out_ns[idx] = T.if_then_else(rel_tok == 0, 0, T.if_then_else(rel_tok == 1, 11, 22)), T.if_then_else(rel_tok < 2, 11, 10)
    elif T_val == 5:
        out_slot0[idx], out_ns[idx] = T.if_then_else(rel_tok < 2, rel_tok * 7, 14 + (rel_tok - 2) * 6), T.if_then_else(rel_tok < 2, 7, 6)
    elif T_val == 7:
        out_slot0[idx], out_ns[idx] = T.if_then_else(rel_tok < 4, rel_tok * 5, 20 + (rel_tok - 4) * 4), T.if_then_else(rel_tok < 4, 5, 4)
    else:
        q_t, r_t = T_val >> 1, (T_val & 1) << 4
        split_g, g0, g1, q_safe = r_t * (q_t + 1), rel_tok * 16, rel_tok * 16 + 15, T.if_then_else(q_t > 0, q_t, 1)
        c_lo = T.if_then_else(g0 < split_g, T.truncdiv(g0, q_t + 1), r_t + T.truncdiv(g0 - split_g, q_safe))
        c_hi = T.if_then_else(g1 < split_g, T.truncdiv(g1, q_t + 1), r_t + T.truncdiv(g1 - split_g, q_safe))
        out_slot0[idx], out_ns[idx] = c_lo + rel_tok, c_hi - c_lo + 1
@T.macro
def vf_pack_lse_send(M_half: int, scmax_ub, rsum_ub, lse_send, row_base=0):
    with T.SimdVF():
        T.simd.mem_bar("VST_VLD")
        m_h, hi = (T.simd.pset(32) if M_half == 64 else T.simd.pset(32, "PAT_VL32")), (64 if M_half == 64 else 0)
        m_all, _u = T.simd.vdintlv(T.simd.vld(scmax_ub[0]), T.simd.vld(scmax_ub[hi]))
        r_lo, r_hi = T.simd.vdintlv(T.simd.vld(rsum_ub[0]), T.simd.vld(rsum_ub[hi]))
        T.simd.vsts(lse_send[row_base, 0], m_all, m_h, extent=M_half)
        T.simd.vsts(lse_send[row_base + 1, 0], T.simd.vadd(r_lo, r_hi, m_h), m_h, extent=M_half)
@T.macro
def vf_d3b_nd_to_bf16(d3b_acc, dst_bf16):
    with T.SimdVF():
        full, m16 = T.simd.pset(32), T.simd.pset(16)
        for h in T.serial(32):
            out0, _u = T.simd.vdintlv(T.simd.vcvt(T.simd.vld(d3b_acc[2 * h, 0]), "bfloat16", full, round="ROUND_R", sat=True, part=0), T.simd.vcvt(T.simd.vld(d3b_acc[2 * h + 1, 0]), "bfloat16", full, round="ROUND_R", sat=True, part=0))
            T.simd.vsts(dst_bf16[2 * h, 0], out0, m16)

@T.macro
def vf_p2_compute_weights_64h(write_lse: bool, ti, ns, h_lo, h_span, p2_lse_2tok, sink_ub, p2_wsp_full, p2_lse_out, p2_ov_ub):
    with T.SimdVF():
        full, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL1")
        vneg, z_f, one_f, ninf_f = T.simd.vdup(T.float32(_NEG_INF_F32), "float32", full), T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(1.0), "float32", full), T.simd.vdup(T.float32(float("-inf")), "float32", full)
        z_u, one_u, in_span = T.simd.vdup(T.uint32(0), "uint32", full), T.simd.vdup(T.uint32(1), "uint32", full), T.simd.vcmps(T.simd.vci(0, "int32"), h_span, full, op="lt")
        m_nosink, ov_vec = T.alloc_var("float32x64", init=vneg), T.alloc_var("uint32x64", init=z_u)
        for s in T.serial(ns):
            ms, ss = T.simd.vld(p2_lse_2tok[ti, s, 0, 0]), T.simd.vsel(T.simd.vld(p2_lse_2tok[ti, s, 1, 0]), z_f, in_span)
            m_nosink = T.simd.vmax(m_nosink, T.simd.vsel(vneg, ms, T.simd.vcmps(ss, T.float32(0.0), full, op="le")), full)
            ov_vec = T.simd.vor(ov_vec, T.simd.vsel(one_u, z_u, T.simd.vcmps(ss, T.float32(4.0e15), full, op="gt")), full)
        empty_all = T.simd.vcmps(m_nosink, T.float32(-1.0e38), full, op="le")
        safe_m, sum_ns = T.simd.vsel(z_f, m_nosink, empty_all), T.simd.alloc_local((1,), "float32")
        sum_ns[0] = z_f
        for s in T.serial(ns):
            ms, ss = T.simd.vld(p2_lse_2tok[ti, s, 0, 0]), T.simd.vsel(T.simd.vld(p2_lse_2tok[ti, s, 1, 0]), z_f, in_span)
            a_s = T.simd.vsel(z_f, T.simd.vexpdif(ms, safe_m, full), T.simd.vcmps(ss, T.float32(0.0), full, op="le"))
            T.simd.vsts(p2_wsp_full[ti, s, 0], a_s, full)
            T.simd.vmula(sum_ns[0], a_s, ss, full)
        T.simd.mem_bar("VST_VLD")
        if write_lse:
            T.simd.vsts(p2_lse_out[ti, 0], T.simd.vsel(ninf_f, T.simd.vadd(safe_m, T.simd.vln(T.simd.vsel(one_f, sum_ns[0], empty_all), full, precision="ftz_false"), full), empty_all), full)
        sink_v = T.simd.vld(sink_ub[h_lo])
        m_all = T.simd.vmax(safe_m, sink_v, full)
        beta = T.simd.vexpdif(safe_m, m_all, full)
        inv_den = T.simd.vsel(z_f, T.simd.vdiv(beta, T.simd.vsel(one_f, T.simd.vadd(T.simd.vmul(beta, sum_ns[0], full), T.simd.vexpdif(sink_v, m_all, full), full), empty_all), full, precision="exact"), empty_all)
        for s in T.serial(ns):
            T.simd.vsts(p2_wsp_full[ti, s, 0], T.simd.vmul(T.simd.vld(p2_wsp_full[ti, s, 0]), inv_den, full), full)
        T.simd.vsts(p2_ov_ub[0], T.simd.vor(T.simd.vld(p2_ov_ub[0]), T.simd.vcmax(ov_vec, full), m1), m1, extent=1)
        T.simd.mem_bar("VST_VLD")
@T.macro
def vf_p2_merge_only(ti, h_rel, chunk_h, ns, p2_wsp_full, p2_opart_u32, cur_s, p2_out_u32):
    with T.SimdVF():
        full = T.simd.pset(32)
        hi_mask, ev, od = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", full), T.simd.alloc_local((4,), "float32"), T.simd.alloc_local((4,), "float32")
        for hl in T.serial(chunk_h):
            hh = h_rel + hl
            w0 = T.simd.vld(p2_wsp_full[ti, 0, hh], "BRC_B32")
            for c in T.unroll(4):
                p = T.simd.vld(p2_opart_u32[cur_s, hl, c * 64])
                ev[c], od[c] = T.simd.vmul(T.reinterpret("float32x64", T.simd.vshls(p, T.uint32(16), full)), w0, full), T.simd.vmul(T.reinterpret("float32x64", T.simd.vand(p, hi_mask, full)), w0, full)
            for s_i in T.serial(ns - 1):
                ws = T.simd.vld(p2_wsp_full[ti, s_i + 1, hh], "BRC_B32")
                for c in T.unroll(4):
                    q = T.simd.vld(p2_opart_u32[cur_s, (s_i + 1) * chunk_h + hl, c * 64])
                    T.simd.vmula(ev[c], T.reinterpret("float32x64", T.simd.vshls(q, T.uint32(16), full)), ws, full)
                    T.simd.vmula(od[c], T.reinterpret("float32x64", T.simd.vand(q, hi_mask, full)), ws, full)
            for c in T.unroll(4):
                pe, po = T.reinterpret("uint32x64", T.simd.vcvt(ev[c], "bfloat16", full, round="ROUND_R", sat=True, part=0)), T.reinterpret("uint32x64", T.simd.vcvt(od[c], "bfloat16", full, round="ROUND_R", sat=True, part=0))
                T.simd.vsts(p2_out_u32[cur_s, hl, c * 64], T.simd.vadd(pe, T.simd.vshls(po, T.uint32(16), full), full), full)
@T.macro
def _p2_load_opart(chunk_h, sl_n, ns_n, hs_n, dst_s, OPart, c2, c4, c8, c16):
    if chunk_h == 2:
        T.copy(T.StridedTensor((_MAX_SK_SLOTS, 64, 1024), (65536, 1024, 1), "bfloat16", data=OPart.data)[sl_n : sl_n + ns_n, hs_n >> 1, :1024], c2[dst_s, :ns_n, :1024], l2_cache_ctrl="normal_fv")
    elif chunk_h == 4:
        T.copy(T.StridedTensor((_MAX_SK_SLOTS, 32, 2048), (65536, 2048, 1), "bfloat16", data=OPart.data)[sl_n : sl_n + ns_n, hs_n >> 2, :2048], c4[dst_s, :ns_n, :2048], l2_cache_ctrl="normal_fv")
    elif chunk_h == 8:
        T.copy(T.StridedTensor((_MAX_SK_SLOTS, 16, 4096), (65536, 4096, 1), "bfloat16", data=OPart.data)[sl_n : sl_n + ns_n, hs_n >> 3, :4096], c8[dst_s, :ns_n, :4096], l2_cache_ctrl="normal_fv")
    else:
        T.copy(T.StridedTensor((_MAX_SK_SLOTS, 8, 8192), (65536, 8192, 1), "bfloat16", data=OPart.data)[sl_n : sl_n + ns_n, hs_n >> 4, :8192], c16[dst_s, :ns_n, :8192], l2_cache_ctrl="normal_fv")
@T.macro
def _hyb_wave_prefetch_v4(g1_t2, n_full, start_tok, p0_tok, p0_k0, p0_nk, n_pieces, p1_tok, p1_nk, has_raw_core, sid, num_reqs, bt_rows, max_bpr, window_size, raw_num_rows, ri_gm, ci_gm, BlkTable, ReqIndices, RawIdx, RawKV, bt_ub, ci_ub, vraw, core_raw_vm_buf, out_req_base, out_has_bt, out_loaded_bt):
    _manual_sync("V_MTE2", 5)
    ntok = T.if_then_else(g1_t2 + 1 < n_full, start_tok + g1_t2 + 1, p0_tok)
    req_n = T.alloc_var("int32", init=ri_gm[T.Cast("int64", ntok)])
    out_req_base[0], out_has_bt[0] = T.if_then_else((req_n >= 0) and (req_n < num_reqs), req_n * window_size, -1), T.if_then_else((req_n >= 0) and (req_n < bt_rows), 1, 0)
    if out_has_bt[0] != 0 and req_n != out_loaded_bt[0]:
        T.copy(BlkTable[req_n, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
        out_loaded_bt[0] = req_n
    if g1_t2 + 1 < n_full:
        T.copy(ci_gm[T.Cast("int64", ntok), :1024], ci_ub[:1024], l2_cache_ctrl="normal_fv")
    else:
        T.copy(ci_gm[T.Cast("int64", p0_tok), p0_k0 * 64 : (p0_k0 + p0_nk) * 64], ci_ub[: p0_nk * 64], l2_cache_ctrl="normal_fv")
        if n_pieces == 2:
            T.copy(ci_gm[T.Cast("int64", p1_tok), : p1_nk * 64], ci_ub[p0_nk * 64 : (p0_nk + p1_nk) * 64], l2_cache_ctrl="normal_fv")
        if has_raw_core:
            _hyb_prefetch_tail_raw(sid, n_full & 1, T.if_then_else(p0_k0 == 0, p0_tok, p1_tok), num_reqs, window_size, raw_num_rows, ReqIndices, RawIdx, RawKV, vraw, core_raw_vm_buf)
    T.ascend_set_flag("MTE2_V", 5)
@T.macro
def _hyb_tail_p0_1_bt_v4(p1_tok, bt_rows, max_bpr, ri_gm, BlkTable, bt_ub, out_loaded_bt, out_next_bt, out_bt_pre):
    req1_t = T.alloc_var("int32", init=ri_gm[T.Cast("int64", p1_tok)])
    out_next_bt[0] = T.if_then_else((req1_t >= 0) and (req1_t < bt_rows), 1, 0)
    if out_next_bt[0] != 0 and req1_t != out_loaded_bt[0]:
        _manual_sync("V_MTE2", 5)
        T.copy(BlkTable[req1_t, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
        out_loaded_bt[0], out_bt_pre[0] = req1_t, 1
        T.ascend_set_flag("MTE2_V", 5)

# --- Builder 2: `build_m64_t1_primfunc` (T == 1, bpr <= 3072) ---
def build_m64_t1_primfunc(*, write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "normal_lv"):
    bt_rows, max_bpr, raw_bytes_len, comp_bytes_len = T.dynamic("bt_rows"), T.dynamic("max_bpr"), T.dynamic("raw_bytes_len", "int64"), T.dynamic("comp_bytes_len", "int64")
    @T.prim_func
    def sfa_decode_m64_sk_t1(
        Q: T.Tensor((1, 128, 512), "bfloat16"), RawKV: T.Tensor((raw_bytes_len,), "uint8"), CompKV: T.Tensor((comp_bytes_len,), "uint8"), BlkTable: T.Tensor((bt_rows, max_bpr), "int32"),
        ReqIndices: T.Tensor((1,), "int32"), RawIdx: T.Tensor((1, 3), "int32"), CompIdx: T.Tensor((1, 1024), "int32"), Sink: T.Tensor((128,), "float32"),
        OPart: T.Tensor((16, 128, 512), "bfloat16"), LsePart: T.Tensor((16, 2, 128), "float32"), O: T.Tensor((1, 128, 512), "bfloat16"), LseOut: T.Tensor((1, 128), "float32"),
        num_reqs: T.int32, window_size: T.int32, num_blocks: T.int32, page_size: T.int32, page_shift: T.int32, inv_ps: T.float32, scale: T.float32,
    ):
        with T.Kernel(32) as bx:
            hg, sp = bx >> 4, bx & 15
            kv_l1, q_l1, p_l1 = T.alloc_l1((1, 64, 512), "bfloat16"), T.alloc_l1((64, 512), "bfloat16"), T.alloc_l1((64, 64), "bfloat16")
            aq, bq, bv, o_l0c, s_l0c = T.alloc_l0a((4, 64, 128), "bfloat16"), T.alloc_l0b((2, 64, 128), "bfloat16"), T.alloc_l0b((2, 64, 128), "bfloat16"), T.alloc_l0c((4, 64, 128), "float32"), T.alloc_l0c((64, 64), "float32")
            lg, raw8, nz, p_dst = T.alloc_shared((1, 32, 64), "float32"), T.alloc_shared((1, 32, 544), "uint8"), T.alloc_shared((33, 512), "bfloat16"), T.alloc_shared((32, 64), "bfloat16")
            lg_flat, p_dst_flat = T.view(lg, shape=(1, 2048), dtype="float32"), T.view(p_dst, shape=(2048,), dtype="bfloat16")
            sc_bf, bt_ub, ci_ub, tok_ring, tf_ub, rm_ub = T.alloc_shared((1024,), "bfloat16"), T.alloc_shared((_BT_CAP_T1,), "int32"), T.alloc_shared((64,), "int32"), T.alloc_shared((1, 64), "uint32"), T.alloc_shared((1, 8), "uint32"), T.alloc_shared((64,), "uint32")
            tok_ring64, rm_ub16, mask_tmp = T.view(tok_ring, shape=(1, 32), dtype="uint64"), T.view(rm_ub, shape=(128,), dtype="uint16"), T.alloc_shared((256,), "uint32")
            rmax_ub, scmax_ub, rsum_ub, lse_send, sink_ub, sraw, lse_out_ub = T.alloc_shared((64,), "float32"), T.alloc_shared((64,), "float32"), T.alloc_shared((64,), "float32"), T.alloc_shared((2, 32), "float32"), T.alloc_shared((8,), "float32"), T.alloc_shared((3, 8), "float32"), T.alloc_shared((8,), "float32")
            vraw, q_raw, lse_recv, opart_ub = T.alloc_shared((3, 512), "bfloat16"), T.alloc_shared((8, 512), "bfloat16"), T.alloc_shared((16, 2, 8), "float32"), T.alloc_shared((16, 2, 512), "bfloat16")
            vraw_u32, q_raw_u32, lse_recv_2d, opart_ub_2d, opart_u32 = T.view(vraw, shape=(3, 256), dtype="uint32"), T.view(q_raw, shape=(8, 256), dtype="uint32"), T.view(lse_recv, shape=(32, 8), dtype="float32"), T.view(opart_ub, shape=(16, 1024), dtype="bfloat16"), T.view(opart_ub, shape=(16, 2, 256), dtype="uint32")
            w_sp_ub, w_raw_ub, out_ub = T.alloc_shared((16, 8), "float32"), T.alloc_shared((3, 8), "float32"), T.alloc_shared((2, 512), "bfloat16")
            out_u32 = T.view(out_ub, shape=(2, 256), dtype="uint32")
            T.annotate_layout({nz: make_ascend_compact_nz_layout(nz), lg: make_ascend_l0c_layout(lg), p_dst: make_ascend_compact_nz_layout(p_dst)})
            with T.Cube():
                T.set_mmad_direction("n")
                T.copy(Q[0, hg * 64 : hg * 64 + 64, :], q_l1, l2_cache_ctrl="normal_lv")
                _manual_sync("MTE2_MTE1", 0)
                for d in T.unroll(4):
                    T.copy(q_l1[:, d * 128 : (d + 1) * 128], aq[d, :, :])
                T.ascend_set_flag("MTE1_M", 4)
                _sync_pair_wait("PIPE_MTE1", 0)
                T.copy(kv_l1[0, :, 0:128], bq[0, :, :])
                T.ascend_set_flag("MTE1_M", 0)
                T.ascend_set_flag("M_MTE1", 1)
                T.ascend_wait_flag("MTE1_M", 4)
                for d in range(4):
                    cur, nxt = d & 1, (d + 1) & 1
                    if d < 3:
                        _l1_to_l0b(nxt, kv_l1, 0, (d + 1) * 128, 128, bq[nxt, :, :])
                    _wait_flag_b2("MTE1_M", 0, cur)
                    T.gemm(aq[d, :, :], bq[cur, :, :], s_l0c, transpose_B=True, clear_accum=(d == 0), unit_flag_ctrl=3 if d == 3 else 0)
                    _set_flag_b2("M_MTE1", 0, cur)
                T.dual_copy(s_l0c, lg[0, :, :], unit_flag_ctrl=3)
                _sync_pair_set("PIPE_FIX", 15)
                T.copy(kv_l1[0, :, 0:128], bv[0, :, :])
                T.ascend_set_flag("MTE1_M", 2)
                T.ascend_set_flag("M_MTE1", 3)
                _sync_pair_wait("PIPE_MTE1", 6)
                T.copy(p_l1, aq[0, :, :64])
                _manual_sync("MTE1_M", 5)
                for d in range(4):
                    cur, nxt = d & 1, (d + 1) & 1
                    if d < 3:
                        _l1_to_l0b(2 + nxt, kv_l1, 0, (d + 1) * 128, 128, bv[nxt, :, :])
                    _wait_flag_b2("MTE1_M", 2, cur)
                    T.gemm(aq[0, :, :64], bv[cur, :, :], o_l0c[d, :, :], clear_accum=True, unit_flag_ctrl=3)
                    _set_flag_b2("M_MTE1", 2, cur)
                    T.copy(o_l0c[d, :, :], OPart[sp, hg * 64 : hg * 64 + 64, d * 128 : (d + 1) * 128], l2_cache_ctrl="normal_lv", unit_flag_ctrl=3)
                _sync_pair_set("PIPE_FIX", 4)
                for e in T.unroll(4):
                    T.ascend_wait_flag("M_MTE1", e)
                T.set_mmad_direction("m")
            with T.Vector(2) as sid:
                vpid = bx * 2 + sid
                h_start, h_off, hlo_a, req = vpid * 2, (vpid * 2) & 7, (vpid * 2) & (~7), T.alloc_var("int32", init=ReqIndices[0])
                raw_num_rows, comp_num_rows = T.alloc_var("int64", init=T.Cast("int64", num_reqs) * T.Cast("int64", window_size)), T.alloc_var("int64", init=T.Cast("int64", num_blocks) * T.Cast("int64", page_size))
                T.assume(raw_bytes_len >= T.int64(0))
                T.assume(comp_bytes_len >= T.int64(0))
                has_bt, max_c, p_shift_u = T.if_then_else((req >= 0) and (req < bt_rows), 1, 0), T.Cast("int64", max_bpr) * T.Cast("int64", page_size), T.Cast("uint32", T.if_then_else(page_shift >= 0, page_shift, 0))
                max_comp_u32, page_mask = T.Cast("uint32", T.if_then_else(max_c > T.int64(0x7FFFFFFF), T.int64(0x7FFFFFFF), max_c)), T.if_then_else(page_shift >= 0, (T.uint32(1) << p_shift_u) - T.uint32(1), T.uint32(0))
                T.copy(CompIdx[0, sp * 64 : sp * 64 + 64], ci_ub[:64], l2_cache_ctrl="normal_fv")
                if has_bt != 0:
                    T.copy(BlkTable[req, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                _manual_sync("MTE2_V", 0)
                vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, T.Cast("uint32", num_blocks), has_bt, T.Cast("uint32", page_size), p_shift_u, page_mask, inv_ps, 0, 0, 1, 0)
                _manual_sync("V_S", 0)
                tk_dummy = T.alloc_local((1,), "int32")
                for h_i in (0, 1):
                    ring_gather_mx(sid, 0, 0, CompKV, comp_num_rows, tok_ring64, tf_ub, raw8, tk_dummy, kv_l2_ctrl, 8, h_i * 8, False)
                    T.ascend_set_flag("MTE2_V", h_i)
                masked_t1 = tf_ub[0, 0] >= T.uint32(0x40000000)
                for h_i in (0, 1):
                    T.ascend_wait_flag("MTE2_V", h_i)
                    if masked_t1:
                        vf_unpack_mx_to_nz(True, 0, 0, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, 16, h_i * 16)
                    else:
                        vf_unpack_mx_to_nz(False, 0, 0, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, 16, h_i * 16)
                _manual_sync("V_MTE3", 0)
                T.dual_copy(nz[:32, :], kv_l1[0, :, :])
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                need_lse_8 = (h_off == 0) and write_lse
                q_lh, q_lb = T.alloc_var("int32", init=T.if_then_else(need_lse_8, 8, 2)), T.alloc_var("int32", init=T.if_then_else(need_lse_8, hlo_a, h_start))
                T.copy(Sink[hlo_a : hlo_a + 8], sink_ub[:8], l2_cache_ctrl="normal_lv")
                T.copy(Q[0, q_lb : q_lb + q_lh, :], q_raw[:q_lh, :], l2_cache_ctrl="normal_lv")
                raw_vm, rbase, raw_rows = T.alloc_var("uint32", init=T.uint32(0)), T.if_then_else((req >= 0) and (req < num_reqs), req * window_size, -1), T.StridedTensor((raw_num_rows, 512), (512, 1), "bfloat16", data=RawKV.data)
                for r in T.unroll(3):
                    ridx = T.alloc_var("int32", init=RawIdx[0, r])
                    if rbase >= 0 and ridx >= 0 and ridx < window_size:
                        raw_vm = raw_vm | T.uint32(1 << r)
                        T.copy(raw_rows[T.Cast("int64", rbase + ridx), :], vraw[r, :], l2_cache_ctrl="normal_lv")
                T.ascend_set_flag("MTE2_V", 2)
                T.ascend_cross_core_wait_flag(4, "PIPE_V", 15)
                if masked_t1:
                    vf_softmax_nz(True, False, 32, 0, 0, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, p_dst_flat)
                else:
                    vf_softmax_nz(True, True, 32, 0, 0, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, p_dst_flat)
                vf_pack_lse_send(32, scmax_ub, rsum_ub, lse_send)
                _manual_sync("V_MTE3", 1)
                T.dual_copy(p_dst, p_l1)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
                T.copy(lse_send, LsePart[sp, :2, hg * 64 + sid * 32 : hg * 64 + sid * 32 + 32], l2_cache_ctrl="normal_lv")
                T.ascend_wait_flag("MTE2_V", 2)
                raw_off = T.if_then_else(need_lse_8, 0, h_off)
                with T.SimdVF():
                    full, m16, m8, m1 = T.simd.pset(32), T.simd.pset(16), T.simd.pset(32, "PAT_VL8"), T.simd.pset(32, "PAT_VL1")
                    hi_mask, z_bf, vneg8, acc = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", full), T.simd.vdup(T.bfloat16(0.0), "bfloat16", m16), T.simd.vdup(T.float32(_NEG_INF_F32), "float32", m8), T.simd.alloc_local((1,), "float32")
                    for r in T.serial(3):
                        T.simd.vsts(sraw[r, 0], vneg8, m8, extent=8)
                        if (raw_vm & (T.uint32(1) << T.Cast("uint32", r))) == T.uint32(0):
                            for c in T.unroll(4):
                                T.simd.vsts(vraw[r, c * 128], z_bf, m16)
                        else:
                            for h in T.serial(q_lh):
                                acc[0] = T.simd.vdup(T.float32(0.0), "float32", full)
                                for c in T.unroll(4):
                                    vp, qp = T.simd.vld(vraw_u32[r, c * 64]), T.simd.vld(q_raw_u32[h, c * 64])
                                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vshls(qp, T.uint32(16), full)), T.reinterpret("float32x64", T.simd.vshls(vp, T.uint32(16), full)), full)
                                    T.simd.vmula(acc[0], T.reinterpret("float32x64", T.simd.vand(qp, hi_mask, full)), T.reinterpret("float32x64", T.simd.vand(vp, hi_mask, full)), full)
                                T.simd.vsts(sraw[r, raw_off + h], T.simd.vmuls(T.simd.vcadd(acc[0], full), scale, m1), m1, "ONEPT_B32")
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 4)
                T.ascend_sync_inter_arrive("PIPE_MTE3", 8)
                T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                T.copy(T.StridedTensor((32, 128), (128, 1), "float32", data=LsePart.data)[:32, hlo_a : hlo_a + 8], lse_recv_2d[:32, :8], l2_cache_ctrl="normal_lv")
                T.copy(T.StridedTensor((16, 64, 1024), (65536, 1024, 1), "bfloat16", data=OPart.data)[:16, vpid, :1024], opart_ub_2d[:16, :1024], l2_cache_ctrl="normal_lv")
                _manual_sync("MTE2_V", 3)
                with T.SimdVF():
                    full, m8 = T.simd.pset(32), T.simd.pset(32, "PAT_VL8")
                    hi_mask, vneg8, z8, one8, ninf8 = T.simd.vdup(T.uint32(0xFFFF0000), "uint32", full), T.simd.vdup(T.float32(_NEG_INF_F32), "float32", m8), T.simd.vdup(T.float32(0.0), "float32", m8), T.simd.vdup(T.float32(1.0), "float32", m8), T.simd.vdup(T.float32(float("-inf")), "float32", m8)
                    m_ns = T.alloc_var("float32x64", init=vneg8)
                    for s in T.serial(16):
                        m_ns = T.simd.vmax(m_ns, T.simd.vsel(vneg8, T.simd.vld(lse_recv[s, 0, 0]), T.simd.vcmps(T.simd.vld(lse_recv[s, 1, 0]), T.float32(0.0), m8, op="le")), m8)
                    for r in T.unroll(3):
                        m_ns = T.simd.vmax(m_ns, T.simd.vld(sraw[r, 0]), m8)
                    empty_all = T.simd.vcmps(m_ns, T.float32(-1.0e38), m8, op="le")
                    safe_m, sum_ns = T.simd.vsel(z8, m_ns, empty_all), T.simd.alloc_local((1,), "float32")
                    sum_ns[0] = z8
                    for s in T.serial(16):
                        ms, ss = T.simd.vld(lse_recv[s, 0, 0]), T.simd.vld(lse_recv[s, 1, 0])
                        a_s = T.simd.vsel(z8, T.simd.vexpdif(ms, safe_m, m8), T.simd.vcmps(ss, T.float32(0.0), m8, op="le"))
                        T.simd.vsts(w_sp_ub[s, 0], a_s, m8, extent=8)
                        T.simd.vmula(sum_ns[0], a_s, ss, m8)
                    for r in T.unroll(3):
                        sr = T.simd.vld(sraw[r, 0])
                        e_r = T.simd.vsel(z8, T.simd.vexpdif(sr, safe_m, m8), T.simd.vcmps(sr, T.float32(-1.0e38), m8, op="le"))
                        T.simd.vsts(w_raw_ub[r, 0], e_r, m8, extent=8)
                        sum_ns[0] = T.simd.vadd(sum_ns[0], e_r, m8)
                    sk = T.simd.vld(sink_ub[0])
                    m_all = T.simd.vmax(safe_m, sk, m8)
                    beta = T.simd.vexpdif(safe_m, m_all, m8)
                    inv_d = T.simd.vsel(z8, T.simd.vdiv(beta, T.simd.vsel(one8, T.simd.vadd(T.simd.vmul(beta, sum_ns[0], m8), T.simd.vexpdif(sk, m_all, m8), m8), empty_all), m8, precision="exact"), empty_all)
                    T.simd.mem_bar("VST_VLD")
                    for s in T.serial(16):
                        T.simd.vsts(w_sp_ub[s, 0], T.simd.vmul(T.simd.vld(w_sp_ub[s, 0]), inv_d, m8), m8, extent=8)
                    for r in T.unroll(3):
                        T.simd.vsts(w_raw_ub[r, 0], T.simd.vmul(T.simd.vld(w_raw_ub[r, 0]), inv_d, m8), m8, extent=8)
                    if write_lse:
                        T.simd.vsts(lse_out_ub[0], T.simd.vsel(ninf8, T.simd.vadd(safe_m, T.simd.vln(T.simd.vsel(one8, sum_ns[0], empty_all), m8, precision="ftz_false"), m8), empty_all), m8, extent=8)
                    T.simd.mem_bar("VST_VLD")
                    ev, od = T.simd.alloc_local((4,), "float32"), T.simd.alloc_local((4,), "float32")
                    for hl in T.serial(2):
                        hw = h_off + hl
                        for rr in T.unroll(3):
                            wr = T.simd.vld(w_raw_ub[rr, hw], "BRC_B32")
                            for c in T.unroll(4):
                                u = T.simd.vld(vraw_u32[rr, c * 64])
                                u_ev, u_od = T.reinterpret("float32x64", T.simd.vshls(u, T.uint32(16), full)), T.reinterpret("float32x64", T.simd.vand(u, hi_mask, full))
                                if rr == 0:
                                    ev[c], od[c] = T.simd.vmul(u_ev, wr, full), T.simd.vmul(u_od, wr, full)
                                else:
                                    T.simd.vmula(ev[c], u_ev, wr, full)
                                    T.simd.vmula(od[c], u_od, wr, full)
                        for s in T.serial(16):
                            ws = T.simd.vld(w_sp_ub[s, hw], "BRC_B32")
                            for c in T.unroll(4):
                                p = T.simd.vld(opart_u32[s, hl, c * 64])
                                T.simd.vmula(ev[c], T.reinterpret("float32x64", T.simd.vshls(p, T.uint32(16), full)), ws, full)
                                T.simd.vmula(od[c], T.reinterpret("float32x64", T.simd.vand(p, hi_mask, full)), ws, full)
                        for c in T.unroll(4):
                            pe, po = T.reinterpret("uint32x64", T.simd.vcvt(ev[c], "bfloat16", full, round="ROUND_R", sat=True, part=0)), T.reinterpret("uint32x64", T.simd.vcvt(od[c], "bfloat16", full, round="ROUND_R", sat=True, part=0))
                            T.simd.vsts(out_u32[hl, c * 64], T.simd.vadd(pe, T.simd.vshls(po, T.uint32(16), full), full), full)
                _manual_sync("V_MTE3", 2)
                T.copy(out_ub, O[0, h_start : h_start + 2, :], l2_cache_ctrl="notalloc_ci")
                if write_lse and (h_off == 0):
                    T.copy(lse_out_ub[:8], LseOut[0, hlo_a : hlo_a + 8], l2_cache_ctrl="notalloc_ci")
    return sfa_decode_m64_sk_t1

# --- Builder 3: `build_m64_wave_primfunc` & Helpers ---
@T.macro
def _hyb_prefetch_tail_raw(sid, rslot_h, raw_tok_h, num_reqs, window_size, raw_num_rows, ReqIndices, RawIdx, RawKV, vraw, core_raw_vm_buf):
    raw_req_h = T.alloc_var("int32", init=ReqIndices[raw_tok_h])
    rb_h = T.if_then_else((raw_req_h >= 0) and (raw_req_h < num_reqs), raw_req_h * window_size, -1)
    aiv_raw3_load_rows(True, sid, raw_tok_h, rb_h, T.min(T.max(rslot_h, 0), 1), raw_num_rows, window_size, RawKV, RawIdx, vraw, core_raw_vm_buf, 0, "normal_lv")
    if sid == 0:
        T.ascend_set_flag("MTE2_V", 7)
@T.macro
def vf_softmax_raw_last_m64(s2, raw_vm, scale, lg_flat, scmax_ub, rsum_ub, ov_ub, s_dst_flat):
    with T.SimdVF():
        full, m8, m16, m1 = T.simd.pset(32), T.simd.pset(32, "PAT_VL8"), T.simd.pset(16), T.simd.pset(32, "PAT_VL1")
        z64, c36, z_u32, one_u32 = T.simd.vdup(T.float32(0.0), "float32", full), T.simd.vdup(T.float32(36.0), "float32", full), T.simd.vdup(T.uint32(0), "uint32", full), T.simd.vdup(T.uint32(1), "uint32", full)
        mod16 = T.simd.vand(T.reinterpret("uint32x64", T.simd.vci(0, "int32", "INC_ORDER")), T.simd.vdup(T.uint32(15), "uint32", full), full)
        raw_ok = T.simd.vcmps(T.simd.vand(T.simd.vshl(one_u32, T.reinterpret("int32x64", mod16), full), T.simd.vdup(raw_vm, "uint32", full), full), T.uint32(0), full, op="ne")
        ov_v = T.alloc_var("uint32x64", init=z_u32)
        for r in T.serial(4):
            rm0, rm1 = T.simd.vld(scmax_ub[r * 16], "E2B_B32"), T.simd.vld(scmax_ub[r * 16 + 8], "E2B_B32")
            x0, x1 = T.simd.vmuls(T.simd.vld(lg_flat[s2, r * 128]), scale, full), T.simd.vmuls(T.simd.vld(lg_flat[s2, r * 128 + 64]), scale, full)
            lim0, lim1 = T.simd.vadd(rm0, c36, full), T.simd.vadd(rm1, c36, full)
            ov0 = T.simd.vsel(T.simd.vsel(one_u32, z_u32, T.simd.vcmp(x0, lim0, full, op="gt")), z_u32, raw_ok)
            ov1 = T.simd.vsel(T.simd.vsel(one_u32, z_u32, T.simd.vcmp(x1, lim1, full, op="gt")), z_u32, raw_ok)
            ov_v = T.simd.vor(ov_v, T.simd.vor(ov0, ov1, full), full)
            p0, p1 = T.simd.vsel(T.simd.vexpdif(T.simd.vmin(x0, lim0, full), rm0, full), z64, raw_ok), T.simd.vsel(T.simd.vexpdif(T.simd.vmin(x1, lim1, full), rm1, full), z64, raw_ok)
            _lo, hi = T.simd.vdintlv(T.reinterpret("bfloat16x128", p0), T.reinterpret("bfloat16x128", p1))
            T.simd.vsts(s_dst_flat[r * 128], hi, m16)
            T.simd.vsts(rsum_ub[r * 16], T.simd.vadd(T.simd.vld(rsum_ub[r * 16]), T.simd.vcgadd(p0, full), m8), m8, extent=8)
            T.simd.vsts(rsum_ub[r * 16 + 8], T.simd.vadd(T.simd.vld(rsum_ub[r * 16 + 8]), T.simd.vcgadd(p1, full), m8), m8, extent=8)
        T.simd.vsts(ov_ub[0], T.simd.vor(T.simd.vld(ov_ub[0]), T.simd.vcmax(ov_v, full), m1), m1, extent=1)
        T.simd.mem_bar("VST_VLD")
@T.macro
def vf_compute_denorm_noraw_m64(write_lse: bool, den_slot2, scmax_ub, rsum_ub, sink_ub, ov_ub, den_ub):
    with T.SimdVF():
        m32, one = T.simd.pset(32, "PAT_VL32"), T.simd.pset(32, "PAT_VL1")
        z32, one32, ninf32 = T.simd.vdup(T.float32(0.0), "float32", m32), T.simd.vdup(T.float32(1.0), "float32", m32), T.simd.vdup(T.float32(float("-inf")), "float32", m32)
        m_c, _u0 = T.simd.vdintlv(T.simd.vld(scmax_ub[0]), T.simd.vld(scmax_ub[0]))
        s_e, s_o = T.simd.vdintlv(T.simd.vld(rsum_ub[0]), T.simd.vld(rsum_ub[0]))
        sum_all, has_k = T.simd.vadd(s_e, s_o, m32), T.simd.vcmps(m_c, T.float32(-1.0e38), m32, op="gt")
        bad_u = T.simd.vsel(T.simd.vdup(T.uint32(0), "uint32", m32), T.simd.vdup(T.uint32(1), "uint32", m32), T.simd.vcmps(sum_all, T.float32(4.0e15), m32, op="le"))
        T.simd.vsts(ov_ub[0], T.simd.vor(T.simd.vld(ov_ub[0]), T.simd.vcmax(bad_u, m32), one), one, extent=1)
        T.simd.mem_bar("VST_VLD")
        safe_m, sink_v = T.simd.vsel(m_c, z32, has_k), T.simd.vld(sink_ub[0])
        m_all = T.simd.vmax(safe_m, sink_v, m32)
        beta = T.simd.vexpdif(safe_m, m_all, m32)
        denom = T.simd.vadd(T.simd.vmul(beta, sum_all, m32), T.simd.vexpdif(sink_v, m_all, m32), m32)
        T.simd.vsts(den_ub[den_slot2, 0, 0], T.simd.vsel(T.simd.vdiv(beta, T.simd.vsel(denom, one32, has_k), m32, precision="exact"), z32, has_k), m32, extent=32)
        if write_lse:
            T.simd.vsts(den_ub[den_slot2, 1, 0], T.simd.vsel(T.simd.vadd(safe_m, T.simd.vln(T.simd.vsel(sum_all, one32, has_k), m32, precision="ftz_false"), m32), ninf32, has_k), m32, extent=32)
@T.macro
def _m64_fetch_raw3_sink(is_t16: bool, sid, bx, g1_t, start_item, req_base, raw_num_rows, window_size, RawKV, RawIdx, Sink, ov_ub, sink_h0, sink_h1, vraw, out_vm):
    if is_t16 or (g1_t == 0):
        vf_init_ov(ov_ub)
        if is_t16:
            T.copy(Sink[(bx & 1) * 64 + sid * 32 : (bx & 1) * 64 + sid * 32 + 32], sink_h0[:32], l2_cache_ctrl="normal_fv")
        else:
            T.copy(Sink[sid * 32 : sid * 32 + 32], sink_h0[:32], l2_cache_ctrl="normal_fv")
            T.copy(Sink[64 + sid * 32 : 64 + sid * 32 + 32], sink_h1[:32], l2_cache_ctrl="normal_fv")
        T.ascend_set_flag("MTE2_V", 4)
    aiv_raw3_load_rows(True, sid, (start_item + g1_t) >> 1, req_base, 0, raw_num_rows, window_size, RawKV, RawIdx, vraw, out_vm, 0 if is_t16 else (g1_t & 1), "normal_fv")
    if sid == 0:
        T.ascend_set_flag("MTE2_V", 6)
def build_m64_wave_primfunc(*, mode: str = "wave", write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "normal_lv"):
    is_t16_exact, is_t16, is_t48 = (mode == "t16_exact"), mode in ("t16", "t16_exact"), (mode == "t48")
    q_l1_slots, raw_l1_slots = (1 if is_t16 else 2), (1 if is_t16 else 2)
    T_len = 16 if is_t16_exact else (48 if is_t48 else T.dynamic("T_len"))
    bt_rows, max_bpr, raw_bytes_len, comp_bytes_len = T.dynamic("bt_rows"), T.dynamic("max_bpr"), T.dynamic("raw_bytes_len", "int64"), T.dynamic("comp_bytes_len", "int64")
    @T.prim_func
    def sfa_decode_m64_wave_v4(
        Q: T.Tensor((T_len, 128, 512), "bfloat16"), RawKV: T.Tensor((raw_bytes_len,), "uint8"), CompKV: T.Tensor((comp_bytes_len,), "uint8"), BlkTable: T.Tensor((bt_rows, max_bpr), "int32"),
        ReqIndices: T.Tensor((T_len,), "int32"), RawIdx: T.Tensor((T_len, 3), "int32"), CompIdx: T.Tensor((T_len, 1024), "int32"), Sink: T.Tensor((128,), "float32"),
        O: T.Tensor((T_len, 128, 512), "bfloat16"), LseOut: T.Tensor((T_len, 128), "float32"), num_reqs: T.int32, window_size: T.int32, num_blocks: T.int32, page_size: T.int32, page_shift: T.int32, inv_ps: T.float32, scale: T.float32, grid_blocks: T.int32,
    ):
        with T.Kernel(32) as bx:
            kv_l1, q_l1, s_l1, raw_l1 = T.alloc_l1((4, 64, 512), "bfloat16"), T.alloc_l1((q_l1_slots, 64, 512), "bfloat16"), T.alloc_l1((2, 64, 64), "bfloat16"), T.alloc_l1((raw_l1_slots, 16, 512), "bfloat16")
            aq, aq_d1, aq_d2, l0b_qk = T.alloc_l0a((2, 64, 128), "bfloat16"), T.alloc_l0a((64, 128), "bfloat16"), T.alloc_l0a((64, 128), "bfloat16"), T.alloc_l0b((4, 64, 128), "bfloat16")
            l0b_pv, l0b_raw_qk, l0b_raw_pv = T.view(l0b_qk, shape=(4, 64, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16")
            o0_l0c, o1_l0c, o2_l0c, o3_l0c, s_l0c = T.alloc_l0c((64, 128), "float32"), T.alloc_l0c((64, 128), "float32"), T.alloc_l0c((64, 128), "float32"), T.alloc_l0c((64, 128), "float32"), T.alloc_l0c((64, 64), "float32")
            ostg01, ostg23, fin_bf = T.alloc_shared((2, 32, 128), "float32"), T.alloc_shared((2, 32, 128), "float32"), T.alloc_shared((32, 256), "bfloat16")
            fin_bf_3d, fin_bf_p2 = T.view(fin_bf, shape=(1, 32, 256), dtype="bfloat16"), T.view(fin_bf, shape=(2, 32, 128), dtype="bfloat16")
            lg, raw8, nz, s_dst = T.alloc_shared((2, 32, 64), "float32"), T.alloc_shared((4, 32, 544), "uint8"), T.alloc_shared((33, 512), "bfloat16"), T.alloc_shared((32, 64), "bfloat16")
            ostg_fb3a, lg_flat, s_dst_flat = T.view(lg, shape=(64, 64), dtype="float32"), T.view(lg, shape=(2, 2048), dtype="float32"), T.view(s_dst, shape=(2048,), dtype="bfloat16")
            sc_bf, vraw = T.alloc_shared((1024,), "bfloat16"), T.alloc_shared((1, 3, 512), "bfloat16")
            mask_tmp, ci_ub, ri_ub, ov_ub = T.view(sc_bf, shape=(512,), dtype="uint32"), T.alloc_shared((1024,), "int32"), T.alloc_shared((16,), "int32"), T.alloc_shared((16,), "uint32")
            rm_ub, tf_ub, tok_ring = T.alloc_shared((64,), "uint32"), T.alloc_shared((8, 8), "uint32"), T.alloc_shared((8, 64), "uint32")
            rm_ub16, tok_ring64 = T.view(rm_ub, shape=(128,), dtype="uint16"), T.view(tok_ring, shape=(8, 32), dtype="uint64")
            sink_h0, sink_h1, rmax_ub, scmax_ub, rsum_ub = T.alloc_shared((32,), "float32"), T.alloc_shared((32,), "float32"), T.alloc_shared((64,), "float32"), T.alloc_shared((64,), "float32"), T.alloc_shared((64,), "float32")
            den_ub, bt_ub = T.alloc_shared((2, 2, 64), "float32"), T.alloc_shared((_BT_CAP_M64_WAVE,), "int32")
            T.annotate_layout({nz: make_ascend_compact_nz_layout(nz), lg: make_ascend_l0c_layout(lg), s_dst: make_ascend_compact_nz_layout(s_dst)})
            Q_hg, O_hg, Lse_hg = T.StridedTensor((T_len * 2, 64, 512), (32768, 512, 1), "bfloat16", data=Q.data), T.StridedTensor((T_len * 2, 64, 512), (32768, 512, 1), "bfloat16", data=O.data), T.StridedTensor((T_len * 2, 64), (64, 1), "float32", data=LseOut.data)
            if is_t16:
                n_tasks_e, start_item_e, total_k_e = 1, bx, 17
            elif is_t48:
                n_tasks_e, start_item_e, total_k_e = 3, bx * 3, 51
            else:
                t2_e = T_len << 1
                qp_e, qr_e = t2_e >> 5, t2_e & 31
                n_tasks_e, start_item_e = qp_e + T.if_then_else(bx < qr_e, 1, 0), bx * qp_e + T.if_then_else(bx < qr_e, bx, qr_e)
                total_k_e = n_tasks_e * 17
            with T.Cube():
                n_tasks, start_item, total_k = (n_tasks_e, start_item_e, total_k_e) if (is_t16 or is_t48) else (T.alloc_var("int32", init=n_tasks_e), T.alloc_var("int32", init=start_item_e), T.alloc_var("int32", init=total_k_e))
                if True if (is_t48 or is_t16_exact) else ((bx < (T_len << 1)) if is_t16 else (total_k > 0)):
                    _aic_load_q0_split(Q_hg, start_item, q_l1)
                    T.set_mmad_direction("n")
                    for e in T.unroll(6 if is_t16 else 7):
                        T.ascend_set_flag("M_MTE1", e)
                    for f in (0, 1, 2, 3, 6, 7):
                        _sync_pair_set("PIPE_MTE1", f)
                    if not is_t16:
                        T.ascend_set_flag("MTE1_MTE2", 1)
                    T.ascend_wait_flag("MTE2_MTE1", 0)
                    k_in_v, t_cur_v, k_pv_v, t_pv_v = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                    for step in T.serial(17 if is_t16 else (51 if is_t48 else total_k)):
                        k_in, t_cur, k_pv, t_pv = (step if is_t16 else k_in_v), (0 if is_t16 else t_cur_v), ((step - 2) if is_t16 else k_pv_v), (0 if is_t16 else t_pv_v)
                        q_sl = 0 if is_t16 else (t_cur & 1)
                        if not is_t16:
                            if k_in == (4 + (bx & 3)) and (t_cur + 1) < n_tasks:
                                _wait_flag_b2("MTE1_MTE2", 0, _mod2(t_cur + 1))
                                T.copy(Q_hg[start_item + t_cur + 1, :, :], q_l1[_mod2(t_cur + 1), :, :], l2_cache_ctrl="normal_lv")
                                _set_flag_b2("MTE2_MTE1", 0, _mod2(t_cur + 1))
                            if k_in == 0 and t_cur > 0:
                                T.ascend_wait_flag("MTE1_M", 6)
                        aic_m64_qk_step(False, is_t16, step, k_in, t_cur, n_tasks, q_sl, q_sl, step & 3, (step - 2) & 3, 3, 0 if is_t16 else 1, q_l1, kv_l1, raw_l1, aq, aq_d1, aq_d2, l0b_qk, l0b_pv, l0b_raw_qk, s_l0c, lg, k_pv=k_pv, t_pv=t_pv, l0b_raw_pv=l0b_raw_pv)
                        if not is_t16:
                            k_in_v, t_cur_v = T.if_then_else(k_in_v == 16, 0, k_in_v + 1), T.if_then_else(k_in_v == 16, t_cur_v + 1, t_cur_v)
                        if step >= 2:
                            p = step - 2
                            kv_pv4, s2_p, sp = p & 3, p & 1, step & 1
                            _sync_pair_wait("PIPE_MTE1", 6 + s2_p)
                            _wait_flag_b2("M_MTE1", 4, sp)
                            if is_t16 or (k_pv < 16):
                                T.copy(s_l1[_mod2(s2_p), :, :], aq[_mod2(sp), :, :64])
                            else:
                                T.copy(s_l1[_mod2(s2_p), :, :16], aq[_mod2(sp), :, :16])
                            _set_flag_b2("MTE1_M", 4, sp)
                            _sync_pair_set("PIPE_MTE1", 6 + s2_p)
                            _wait_flag_b2("MTE1_M", 4, sp)
                            if is_t16 or (k_pv < 16):
                                aic_m64_pv_comp_step(False, step, total_k, k_pv, 0 if is_t16 else t_pv, (step + 1) if is_t16 else k_in_v, kv_pv4, 3, s2_p, sp, (step == 2) if is_t16 else (k_pv == 0), s_l1, kv_l1, aq, l0b_qk, l0b_pv, o0_l0c, o1_l0c, o2_l0c, o3_l0c)
                            else:
                                _sync_pair_wait("PIPE_FIX", 4)
                                for d_r, o_cur, ob, osl in ((0, o0_l0c, ostg01, 0), (1, o1_l0c, ostg01, 1), (2, o2_l0c, ostg23, 0), (3, o3_l0c, ostg23, 1)):
                                    if d_r < 3:
                                        T.ascend_wait_flag("M_MTE1", d_r + 1)
                                        T.copy(raw_l1[_mod2(t_pv), :, (d_r + 1) * 128 : (d_r + 2) * 128], l0b_raw_pv[(d_r + 1) * 4, :, :])
                                        if d_r == 2 and (t_pv + 2) < n_tasks:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE1", T.if_then_else((t_pv & 1) != 0, 14, 12))
                                        T.ascend_set_flag("MTE1_M", d_r + 1)
                                    T.ascend_wait_flag("MTE1_M", d_r)
                                    T.gemm(aq[_mod2(sp), :, :16], l0b_raw_pv[d_r * 4, :, :], o_cur, clear_accum=False, unit_flag_ctrl=3)
                                    T.ascend_set_flag("M_MTE1", d_r)
                                    T.dual_copy(o_cur, ob[osl, :, :], unit_flag_ctrl=3)
                                _sync_pair_set("PIPE_FIX", 4)
                                _m64_lookahead_qk0(step, total_k, k_in_v, kv_l1, l0b_qk)
                            _set_flag_b2("M_MTE1", 4, sp)
                            if not is_t16:
                                k_pv_v, t_pv_v = T.if_then_else(k_pv_v == 16, 0, k_pv_v + 1), T.if_then_else(k_pv_v == 16, t_pv_v + 1, t_pv_v)
                    s_t2, s_t1, kv_t2 = (1 if (is_t16 or is_t48) else ((total_k - 2) & 1)), (0 if (is_t16 or is_t48) else ((total_k - 1) & 1)), (3 if is_t16 else (1 if is_t48 else ((total_k - 2) & 3)))
                    aic_m64_terminal_pv(False, is_t16, kv_t2, s_t2, s_t1, 0 if is_t16 else (t_pv_v & 1), s_l1, kv_l1, raw_l1, aq, l0b_pv, l0b_raw_pv, o0_l0c, o1_l0c, o2_l0c, o3_l0c, ostg01, ostg23, None)
                    for e in T.unroll(6 if is_t16 else 7):
                        T.ascend_wait_flag("M_MTE1", e)
                    if not is_t16:
                        for e in (0, 1):
                            T.ascend_wait_flag("MTE1_MTE2", e)
                    T.set_mmad_direction("m")
            with T.Vector(2) as sid:
                n_tasks, start_item, total_k = (n_tasks_e, start_item_e, total_k_e) if (is_t16 or is_t48) else (T.alloc_var("int32", init=n_tasks_e), T.alloc_var("int32", init=start_item_e), T.alloc_var("int32", init=total_k_e))
                if True if (is_t48 or is_t16_exact) else ((bx < (T_len << 1)) if is_t16 else (total_k > 0)):
                    ci_gm, ri_gm, tok0 = T.StridedTensor((T.int64(1) << 40, 1024), (1024, 1), "int32", data=CompIdx.data), T.StridedTensor((T.int64(1) << 40,), (1,), "int32", data=ReqIndices.data), start_item >> 1
                    ri_cnt = 2 if is_t48 else 1
                    T.copy(ri_gm[T.Cast("int64", tok0) : T.Cast("int64", tok0) + ri_cnt], ri_ub[:ri_cnt], l2_cache_ctrl="normal_fv")
                    T.ascend_set_flag("MTE2_S", 5)
                    T.copy(ci_gm[T.Cast("int64", tok0), :64], ci_ub[:64], l2_cache_ctrl="normal_fv")
                    T.ascend_wait_flag("MTE2_S", 5)
                    req0 = T.alloc_var("int32", init=ri_ub[0])
                    has_bt, req_base = T.alloc_var("int32", init=T.if_then_else((req0 >= 0) and (req0 < bt_rows), 1, 0)), T.alloc_var("int32", init=T.if_then_else((req0 >= 0) and (req0 < num_reqs), req0 * window_size, -1))
                    loaded_tok, loaded_bt = T.alloc_var("int32", init=tok0), T.alloc_var("int32", init=-1)
                    if has_bt != 0:
                        T.copy(BlkTable[req0, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                        loaded_bt = req0
                    T.ascend_set_flag("MTE2_V", 5)
                    T.copy(ci_gm[T.Cast("int64", tok0), 64:1024], ci_ub[64:1024], l2_cache_ctrl="normal_fv")
                    T.ascend_set_flag("MTE2_V", 2)
                    ps_eff, max_bpr_i64 = (128 if ps_mode == "ps128" else page_size), T.Cast("int64", max_bpr)
                    raw_num_rows, comp_num_rows = T.alloc_var("int64", init=(raw_bytes_len >> T.int64(10))), T.alloc_var("int64", init=((T.Cast("int64", num_blocks) << T.int64(7)) if ps_mode == "ps128" else (T.Cast("int64", num_blocks) * T.Cast("int64", page_size))) + (comp_bytes_len & T.int64(0)))
                    ps_u, num_blocks_u32, p_shift_u = T.Cast("uint32", ps_eff), T.Cast("uint32", num_blocks), (T.uint32(7) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(page_shift >= 0, page_shift, 0)))
                    page_mask, max_comp_u32 = (T.uint32(127) if ps_mode == "ps128" else T.if_then_else(page_shift >= 0, (T.uint32(1) << p_shift_u) - T.uint32(1), T.uint32(0))), T.alloc_var("uint32", init=(T.Cast("uint32", max_bpr) << T.uint32(7)) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(max_bpr_i64 * T.Cast("int64", page_size) > T.int64(0x7FFFFFFF), T.int64(0x7FFFFFFF), max_bpr_i64 * T.Cast("int64", page_size))))
                    T.ascend_wait_flag("MTE2_V", 5)
                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, 0, 0, 1)
                    T.ascend_set_flag("V_S", 6)
                    for e in (0, 1, 2, 7):
                        T.ascend_set_flag("V_MTE2", e)
                    for e in (0, 1, 2, 3):
                        T.ascend_set_flag("MTE3_V", e)
                    for f in (4, 9, 10):
                        T.ascend_cross_core_set_flag(4, "PIPE_V", f)
                    tile_kind, raw_vmask = T.alloc_local((4,), "int32"), T.alloc_local((2,), "uint32")
                    for i in T.unroll(4):
                        tile_kind[i] = 0
                    raw_vmask[0], raw_vmask[1] = T.uint32(0), T.uint32(0)
                    sink_waited, g1_k_v, g1_t_v, n2_k_v, s4_k_v, s4_t_v = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                    o5_sl, o5_cur_it, o5_cur_s = T.alloc_var("int32", init=-3), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                    for step in T.serial(20 if is_t16 else (54 if is_t48 else (total_k + 3))):
                        adv_raw_t = T.alloc_var("int32", init=-1)
                        if step < total_k:
                            g1_k, g1_t = (step if is_t16 else g1_k_v), (0 if is_t16 else g1_t_v)
                            if step <= 1:
                                T.ascend_wait_flag("V_S", 6)
                            elif step == 2:
                                T.ascend_wait_flag("V_S", 7)
                            if step >= 3:
                                if (g1_k & 1) == 0 and g1_k <= 14:
                                    T.ascend_wait_flag("V_S", 6)
                                if (g1_k & 1) == 1 and g1_k <= 13:
                                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, g1_k + 1, (step + 1) & 7, 2)
                                    T.ascend_set_flag("V_S", 6)
                                elif g1_k == 14:
                                    _m64_fetch_raw3_sink(is_t16, sid, bx, g1_t, start_item, req_base, raw_num_rows, window_size, RawKV, RawIdx, Sink, ov_ub, sink_h0, sink_h1, vraw, raw_vmask)
                                    if (not is_t16) and (g1_t + 1) < n_tasks:
                                        ntok = (start_item + g1_t + 1) >> 1
                                        if ntok != loaded_tok:
                                            _manual_sync("V_MTE2", 5)
                                            loaded_tok = ntok
                                            req_n = T.alloc_var("int32", init=ri_ub[ntok - tok0] if is_t48 else ri_gm[T.Cast("int64", ntok)])
                                            req_base, has_bt = T.if_then_else((req_n >= 0) and (req_n < num_reqs), req_n * window_size, -1), T.if_then_else((req_n >= 0) and (req_n < bt_rows), 1, 0)
                                            if has_bt != 0 and req_n != loaded_bt:
                                                T.copy(BlkTable[req_n, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                                                loaded_bt = req_n
                                            T.copy(ci_gm[T.Cast("int64", ntok), :1024], ci_ub[:1024], l2_cache_ctrl="normal_fv")
                                        T.ascend_set_flag("MTE2_V", 5)
                                elif g1_k == 15:
                                    adv_raw_t = g1_t
                                elif (not is_t16) and g1_k == 16 and (g1_t + 1) < n_tasks:
                                    T.ascend_wait_flag("MTE2_V", 5)
                                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, 0, (step + 1) & 7, 2)
                                    T.ascend_set_flag("V_S", 6)
                            if g1_k < 16:
                                g1_s4 = step & 3
                                _flag_b4(False, "V_MTE2", g1_s4)
                                ring_gather_mx(sid, g1_s4, step & 7, CompKV, T.int64(1) << 40, tok_ring64, tf_ub, raw8, tile_kind, kv_l2_ctrl, raw8_max_slot=3, full_unroll=True)
                                _flag_b4(True, "MTE2_V", g1_s4)
                            if step == 0:
                                T.ascend_wait_flag("MTE2_V", 2)
                                vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, 1, 1, 1)
                                T.ascend_set_flag("V_S", 6)
                                vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt, ps_u, p_shift_u, page_mask, inv_ps, 2, 2, 2)
                                T.ascend_set_flag("V_S", 7)
                            if not is_t16:
                                g1_k_v, g1_t_v = T.if_then_else(g1_k_v == 16, 0, g1_k_v + 1), T.if_then_else(g1_k_v == 16, g1_t_v + 1, g1_t_v)
                        if step >= 1 and step < total_k + 1:
                            if (step - 1 if is_t16 else n2_k_v) < 16:
                                t_n2 = step - 1
                                aiv_n2_step(t_n2 & 3, t_n2 & 7, t_n2 & 3, t_n2 & 3, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, kv_l1, tile_kind, use_b4=True, l1_max_slot=3)
                            if not is_t16:
                                n2_k_v = T.if_then_else(n2_k_v == 16, 0, n2_k_v + 1)
                        if adv_raw_t >= 0 and sid == 0:
                            T.ascend_wait_flag("MTE2_V", 6)
                            T.ascend_wait_flag("MTE3_V", 2)
                            vf_unpack_raw3_nz16(raw_vmask[0 if is_t16 else (adv_raw_t & 1)], 0, vraw, nz)
                            _manual_sync("V_MTE3", 2)
                            if (not is_t16) and adv_raw_t >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", T.if_then_else((adv_raw_t & 1) != 0, 14, 12))
                            T.copy(nz[:16, :], raw_l1[0 if is_t16 else _mod2(adv_raw_t), :, :])
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5 if is_t16 else T.if_then_else((adv_raw_t & 1) != 0, 8, 5))
                            T.ascend_set_flag("MTE3_V", 2)
                        if (not is_t16) and o5_sl >= -2:
                            if o5_sl < 0:
                                o5_sl = o5_sl + 1
                            else:
                                b2_o = o5_sl & 1
                                if o5_sl == 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 4)
                                if b2_o == 0:
                                    T.ascend_wait_flag("MTE3_V", 0)
                                if o5_sl < 2:
                                    vf_final_o128_noraw(o5_cur_s, ostg01, fin_bf_3d, den_ub, slot_o=b2_o, M_half=32, dst_sl=0, col_off=b2_o * 128)
                                else:
                                    vf_final_o128_noraw(o5_cur_s, ostg23, fin_bf_3d, den_ub, slot_o=b2_o, M_half=32, dst_sl=0, col_off=b2_o * 128)
                                if o5_sl == 3:
                                    T.ascend_cross_core_set_flag(4, "PIPE_V", 4)
                                if b2_o != 0:
                                    _manual_sync("V_MTE3", 0)
                                    T.copy(fin_bf[:32, :256], O_hg[o5_cur_it, sid * 32 : sid * 32 + 32, (o5_sl >> 1) * 256 : (o5_sl >> 1) * 256 + 256], l2_cache_ctrl="notalloc_ci")
                                    if o5_sl == 3 and write_lse:
                                        T.copy(den_ub[o5_cur_s, 1, :32], Lse_hg[o5_cur_it, sid * 32 : sid * 32 + 32], l2_cache_ctrl="notalloc_ci")
                                    T.ascend_set_flag("MTE3_V", 0)
                                o5_sl = T.if_then_else(o5_sl == 3, -3, o5_sl + 1)
                        if step >= 3 and step < total_k + 3:
                            t_s4 = step - 3
                            s2, score_slot, s4_k, s4_t = t_s4 & 1, t_s4 & 7, (t_s4 if is_t16 else s4_k_v), (0 if is_t16 else s4_t_v)
                            if s4_k < 16:
                                aiv_s4_step(s4_k == 0, tf_ub[score_slot, 0] < T.uint32(0x40000000), 32, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1)
                            else:
                                s4_item, s4_rs = start_item + s4_t, 0 if is_t16 else (s4_t & 1)
                                aiv_m64_softmax_raw_send(False, s2, raw_vmask[0 if is_t16 else s4_rs], scale, lg_flat, scmax_ub, rsum_ub, ov_ub, s_dst, s_dst_flat, s_l1)
                                if is_t16 or (sink_waited == 0):
                                    T.ascend_wait_flag("MTE2_V", 4)
                                    if not is_t16:
                                        sink_waited = 1
                                if is_t16 or ((s4_item & 1) == 0):
                                    vf_compute_denorm_noraw_m64(write_lse, 0 if is_t16 else s4_rs, scmax_ub, rsum_ub, sink_h0, ov_ub, den_ub)
                                else:
                                    vf_compute_denorm_noraw_m64(write_lse, s4_rs, scmax_ub, rsum_ub, sink_h1, ov_ub, den_ub)
                                if (not is_t16) and s4_t + 1 < n_tasks:
                                    o5_sl, o5_cur_it, o5_cur_s = -2, s4_item, s4_rs
                            if not is_t16:
                                s4_k_v, s4_t_v = T.if_then_else(s4_k_v == 16, 0, s4_k_v + 1), T.if_then_else(s4_k_v == 16, s4_t_v + 1, s4_t_v)
                    o5_last_it, o5_last_s = (start_item if is_t16 else (start_item + 2 if is_t48 else (start_item + n_tasks - 1))), (0 if (is_t16 or is_t48) else ((n_tasks - 1) & 1))
                    aiv_emit_m64_o5_4tile(False, write_lse, o5_last_it, o5_last_s, sid, ostg01, ostg23, None, fin_bf_p2, den_ub, O_hg, Lse_hg)
                    for e in (0, 1, 2, 7):
                        T.ascend_wait_flag("V_MTE2", e)
                    for e in (0, 1, 2, 3):
                        T.ascend_wait_flag("MTE3_V", e)
                    _manual_sync("V_S", 4)
                    if ov_ub[0] != T.uint32(0):
                        for ti in T.serial(1 if is_t16 else n_tasks):
                            it_f = start_item + ti
                            aiv_exact_fallback_heads(it_f >> 1, (it_f & 1) * 64 + sid * 32, 32, write_lse, Q, RawKV, CompKV, BlkTable, ReqIndices, RawIdx, CompIdx, Sink, O, LseOut, raw_num_rows, comp_num_rows, window_size, num_reqs, num_blocks, page_size, scale, ostg01, ostg_fb3a, raw8, sc_bf, ci_ub, ri_ub, sink_h0)
    return sfa_decode_m64_wave_v4

# --- Builder 4: Unified `build_m128_sk_hybrid_primfunc` (`m128_sk` + `m128_hybrid_v2`) ---
def build_m128_sk_hybrid_primfunc(*, hybrid: bool = False, write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "notalloc_clean"):
    T_len, bt_rows, max_bpr, raw_bytes_len, comp_bytes_len = T.dynamic("T_len"), T.dynamic("bt_rows"), T.dynamic("max_bpr"), T.dynamic("raw_bytes_len", "int64"), T.dynamic("comp_bytes_len", "int64")
    bt_cap, ring_n, use_batch2 = (_BT_CAP_HYBRID if hybrid else _BT_CAP_M128), ((5 if write_lse else 6) if hybrid else 8), (hybrid and (not write_lse))
    @T.prim_func
    def sfa_decode_m128_sk_hybrid(
        Q: T.Tensor((T_len, 128, 512), "bfloat16"), RawKV: T.Tensor((raw_bytes_len,), "uint8"), CompKV: T.Tensor((comp_bytes_len,), "uint8"), BlkTable: T.Tensor((bt_rows, max_bpr), "int32"),
        ReqIndices: T.Tensor((T_len,), "int32"), RawIdx: T.Tensor((T_len, 3), "int32"), CompIdx: T.Tensor((T_len, 1024), "int32"), Sink: T.Tensor((128,), "float32"),
        OPart: T.Tensor((_MAX_SK_SLOTS, 128, 512), "bfloat16"), LsePart: T.Tensor((_MAX_SK_SLOTS, 2, 128), "float32"), O: T.Tensor((T_len, 128, 512), "bfloat16"), LseOut: T.Tensor((T_len, 128), "float32"),
        num_reqs: T.int32, window_size: T.int32, num_blocks: T.int32, page_size: T.int32, page_shift: T.int32, inv_ps: T.float32, scale: T.float32,
    ):
        with T.Kernel(32) as bx:
            kv_l1, q_l1, s_l1, kraw_l1, praw_l1 = T.alloc_l1((3, 64, 512), "bfloat16"), T.alloc_l1((2, 128, 512), "bfloat16"), T.alloc_l1((2, 128, 64), "bfloat16"), T.alloc_l1((16, 512), "bfloat16"), T.alloc_l1((128, 16), "bfloat16")
            aq, l0b_qk = T.alloc_l0a((2, 128, 128), "bfloat16"), T.alloc_l0b((4, 64, 128), "bfloat16")
            l0b_pv, l0b_pv64, l0b_raw_qk, l0b_raw_pv128, l0b_raw_pv64 = T.view(l0b_qk, shape=(4, 64, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(8, 64, 64), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(16, 16, 128), dtype="bfloat16"), T.view(l0b_qk, shape=(32, 16, 64), dtype="bfloat16")
            o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c = T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 128), "float32"), T.alloc_l0c((128, 64), "float32"), T.alloc_l0c((128, 64), "float32")
            ostg, d3b_in, d3b_acc = T.alloc_shared((2, 64, 128), "float32"), T.alloc_shared((64, 64), "float32"), T.alloc_shared((64, 64), "float32")
            ostg3a = T.alloc_shared((64, 64), "float32") if hybrid else T.view(d3b_acc, shape=(64, 64), dtype="float32")
            ostg_bf16, p2_opart_u32 = T.view(ostg, shape=(2, 128, 128), dtype="bfloat16"), T.view(ostg, shape=(2, 32, 256), dtype="uint32")
            p2_opart_c2, p2_opart_c4, p2_opart_c8, p2_opart_c16 = T.view(ostg, shape=(2, 16, 1024), dtype="bfloat16"), T.view(ostg, shape=(2, 8, 2048), dtype="bfloat16"), T.view(ostg, shape=(2, 4, 4096), dtype="bfloat16"), T.view(ostg, shape=(2, 2, 8192), dtype="bfloat16")
            d3b_in_flat, p2_wsp_full, d3b_acc_flat, d3b_fin_bf16, p2_lse_2tok, p2_lse_2tok_2d = T.view(d3b_in, shape=(4096,), dtype="float32"), T.view(d3b_in, shape=(4, 16, 64), dtype="float32"), T.view(d3b_acc, shape=(4096,), dtype="float32"), T.view(d3b_acc, shape=(128, 64), dtype="bfloat16"), T.view(d3b_acc, shape=(2, 16, 2, 64), dtype="float32"), T.view(d3b_acc, shape=(2, 32, 64), dtype="float32")
            ostg3a_bf16, qchunk_bf16, qchunk_u32 = T.view(ostg3a, shape=(128, 64), dtype="bfloat16"), T.view(ostg3a, shape=(16, 512), dtype="bfloat16"), T.view(ostg3a, shape=(16, 256), dtype="uint32")
            lg, raw8, nz, s_dst, sraw_ub, praw_ub, vraw = T.alloc_shared((2, 64, 64), "float32"), T.alloc_shared((2, 32, 544), "uint8"), T.alloc_shared((33, 512), "bfloat16"), T.alloc_shared((64, 64), "bfloat16"), T.alloc_shared((64, 16), "float32"), T.alloc_shared((64, 16), "bfloat16"), T.alloc_shared((2 if hybrid else 1, 3, 512), "bfloat16")
            lg_flat, p2_out, p2_out_u32, sc_bf, mask_tmp = T.view(lg, shape=(2, 4096), dtype="float32"), T.view(lg, shape=(2, 16, 512), dtype="bfloat16"), T.view(lg, shape=(2, 16, 256), dtype="uint32"), T.view(praw_ub, shape=(1024,), dtype="bfloat16"), T.view(praw_ub, shape=(512,), dtype="uint32")
            s_dst_flat, sraw_flat, praw_flat, p2_lse_out, vraw_u32 = T.view(s_dst, shape=(4096,), dtype="bfloat16"), T.view(sraw_ub, shape=(1024,), dtype="float32"), T.view(praw_ub, shape=(1024,), dtype="bfloat16"), T.view(praw_ub, shape=(8, 64), dtype="float32"), T.view(vraw, shape=(2 if hybrid else 1, 3, 256), dtype="uint32")
            sraw, wraw, den_ub = T.alloc_shared((3, 64), "float32"), T.alloc_shared((1, 3, 64), "float32"), T.alloc_shared((1, 2 if write_lse else 1, 64), "float32")
            raw_sc_tmp, rmax_ub, lse_send = T.view(wraw, shape=(192,), dtype="float32"), T.view(sraw, shape=(192,), dtype="float32"), T.view(sraw, shape=(3, 64), dtype="float32")
            ci_ub, bt_ub, ov_ub, rm_ub = T.alloc_shared((1024,), "int32"), T.alloc_shared((bt_cap,), "int32"), T.alloc_shared((8,), "uint32"), T.alloc_shared((64,), "uint32")
            ri_ub, p2_ov_ub, rm_ub16 = T.view(rm_ub, shape=(64,), dtype="int32"), T.view(rm_ub, shape=(64,), dtype="uint32"), T.view(rm_ub, shape=(128,), dtype="uint16")
            tok_ring, tf_ub = T.alloc_shared((ring_n, 64), "uint32"), T.alloc_shared((ring_n, 8), "uint32")
            tok_ring64, scmax_ub, rsum_ub, sink_ub = T.view(tok_ring, shape=(ring_n, 32), dtype="uint64"), T.alloc_shared((128,), "float32"), T.alloc_shared((128,), "float32"), T.alloc_shared((64 if hybrid else 128,), "float32")
            p2_sink_ub = T.view(wraw, shape=(192,), dtype="float32") if hybrid else sink_ub
            T.annotate_layout({lg: make_ascend_l0c_layout(lg), sraw_ub: make_ascend_l0c_layout(sraw_ub), nz: make_ascend_compact_nz_layout(nz), s_dst: make_ascend_compact_nz_layout(s_dst), praw_ub: make_ascend_compact_nz_layout(praw_ub)})
            with T.Cube():
                if hybrid:
                    n_full = T.alloc_var("int32", init=T_len >> 5)
                    T_full, T_tail, full_k, start_tok = T.alloc_var("int32", init=n_full << 5), T.alloc_var("int32", init=T_len - (n_full << 5)), T.alloc_var("int32", init=n_full << 4), T.alloc_var("int32", init=bx * n_full)
                    if n_full > 0:
                        _aic_load_q0_split(Q, start_tok, q_l1)
                else:
                    n_full, T_full, T_tail, full_k, start_tok = 0, 0, T_len, 0, 0
                c_info = T.alloc_local((9,), "int32")
                _sk_compute_range(bx, T_tail, T_full, c_info)
                n_pieces, p0_tok, p0_k0, p0_nk, p1_tok, p1_nk, p0_slot, p1_slot = c_info[0], c_info[1], c_info[2], c_info[3], c_info[4], c_info[6], c_info[7], c_info[8]
                tail_k, total_k, q_p1_step = T.alloc_var("int32", init=p0_nk + p1_nk), T.alloc_var("int32", init=full_k + p0_nk + p1_nk), T.alloc_var("int32", init=T.if_then_else(p0_nk >= 3, p0_nk - 2, 0))
                if total_k > 0:
                    T.set_mmad_direction("n")
                    for e in T.unroll(6):
                        T.ascend_set_flag("M_MTE1", e)
                    for f in (0, 1, 2, 6, 7):
                        _sync_pair_set("PIPE_MTE1", f)
                    T.ascend_set_flag("MTE1_MTE2", 1)
                    if (not hybrid) or (n_full == 0):
                        _aic_load_q0_split(Q, p0_tok, q_l1)
                    T.ascend_wait_flag("MTE2_MTE1", 0)
                    kv_s3, kv_pv3 = T.alloc_var("int32", init=0), T.alloc_var("int32", init=1)
                    for step in T.serial(total_k + 2):
                        if step < total_k:
                            k_in, t_cur = (step & 15), (step >> 4)
                            is_tail, t_st = ((step >= full_k), (step - full_k)) if hybrid else (True, step)
                            is_p0 = t_st < p0_nk
                            q_slot = T.if_then_else(is_tail, (n_full + T.if_then_else(is_p0, 0, 1)) & 1, t_cur & 1) if hybrid else T.if_then_else(is_p0, 0, 1)
                            nxt_slot = q_slot ^ 1
                            qk_first = T.if_then_else(is_tail, (t_st == 0) or (t_st == p0_nk), k_in == 0) if hybrid else ((step == 0) or (step == p0_nk))
                            qk_last = T.if_then_else(is_tail, (t_st == p0_nk - 1) or (t_st == tail_k - 1), k_in == 15) if hybrid else ((step == p0_nk - 1) or (step == tail_k - 1))
                            qk_has_raw = is_tail and (((t_st == 0) and (p0_k0 == 0)) or ((t_st == p0_nk) and (n_pieces == 2)))
                            if hybrid:
                                if not is_tail:
                                    if k_in == (4 + (bx & 7)) and ((t_cur + 1 < n_full) or (tail_k > 0)):
                                        _wait_flag_b2("MTE1_MTE2", 0, nxt_slot)
                                        T.copy(Q[T.if_then_else(t_cur + 1 < n_full, start_tok + t_cur + 1, p0_tok), :, :], q_l1[_mod2(nxt_slot), :, :], l2_cache_ctrl="normal_lv")
                                        _set_flag_b2("MTE2_MTE1", 0, nxt_slot)
                                    if k_in == 0 and t_cur > 0:
                                        _wait_flag_b2("MTE2_MTE1", 0, q_slot)
                                elif qk_first:
                                    if step > 0:
                                        _wait_flag_b2("MTE2_MTE1", 0, q_slot)
                                    if is_p0 and n_pieces == 2:
                                        _wait_flag_b2("MTE1_MTE2", 0, nxt_slot)
                                        T.copy(Q[p1_tok, :, :], q_l1[_mod2(nxt_slot), :, :], l2_cache_ctrl="normal_lv")
                                        _set_flag_b2("MTE2_MTE1", 0, nxt_slot)
                            elif step == p0_nk and n_pieces == 2:
                                T.ascend_wait_flag("MTE2_MTE1", 1)
                            if qk_has_raw:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 14)
                                if step == 0:
                                    T.ascend_wait_flag("MTE2_MTE1", 2)
                                T.ascend_wait_flag("M_MTE1", 1)
                                for dr in range(4):
                                    T.copy(kraw_l1[:, dr * 128 : (dr + 1) * 128], l0b_raw_qk[4 + dr, :, :])
                                _manual_sync("MTE1_M", 1)
                                for dr in range(4):
                                    raq = dr & 1
                                    _wait_flag_b2("M_MTE1", 4, raq)
                                    T.copy(q_l1[_mod2(q_slot), :, dr * 128 : (dr + 1) * 128], aq[raq, :, :])
                                    _set_flag_b2("MTE1_M", 4, raq)
                                    _wait_flag_b2("MTE1_M", 4, raq)
                                    T.gemm(aq[raq, :, :], l0b_raw_qk[4 + dr, :, :], shared_l0c[:, :16], transpose_B=True, clear_accum=(dr == 0), unit_flag_ctrl=T.if_then_else(step > 0, 2, 0) if dr == 0 else (3 if dr == 3 else 0))
                                    _set_flag_b2("M_MTE1", 4, raq)
                                T.ascend_set_flag("M_MTE1", 1)
                                T.dual_copy(shared_l0c[:, :16], sraw_ub, unit_flag_ctrl=3)
                            aic_qk_step_m128(step, q_slot, kv_s3, kv_pv3, hybrid and qk_last, (step >= 1) and (not qk_first), not qk_last, q_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, shared_l0c, lg, wait_l0c_d0=((step > 0) or qk_has_raw), wait_q_tail_d0=(not qk_has_raw), kv_max_slot=2, q_max_slot=1, v3_nogap=True, total_k=total_k)
                            if (not hybrid) and (step == q_p1_step) and (n_pieces == 2):
                                T.ascend_wait_flag("MTE1_MTE2", 1)
                                T.copy(Q[p1_tok, :, :], q_l1[1, :, :], l2_cache_ctrl="normal_lv")
                                T.ascend_set_flag("MTE2_MTE1", 1)
                        if step >= 2:
                            p = step - 2
                            k_pv, s2, sp = (p & 15), (p & 1), (step & 1)
                            is_tail_pv, tp = ((p >= full_k), (p - full_k)) if hybrid else (True, p)
                            pv_first = T.if_then_else(is_tail_pv, (tp == 0) or (tp == p0_nk), k_pv == 0) if hybrid else ((p == 0) or (p == p0_nk))
                            pv_last = T.if_then_else(is_tail_pv, (tp == p0_nk - 1) or (tp == tail_k - 1), k_pv == 15) if hybrid else ((p == p0_nk - 1) or (p == tail_k - 1))
                            drain_prev_tail = ((p > 0) and T.if_then_else(is_tail_pv, p == full_k, pv_first)) if hybrid else False
                            pv_single, wait_fix_first = (is_tail_pv and pv_first and pv_last), (pv_first and (p > 0))
                            pv_has_raw = is_tail_pv and (((tp == 0) and (p0_k0 == 0)) or ((tp == p0_nk) and (n_pieces == 2)))
                            pv_p_slot = T.alloc_var("int32", init=T.if_then_else(tp < p0_nk, p0_slot, p1_slot))
                            if step >= total_k:
                                _l1_to_l0b(0, kv_l1, kv_pv3, 0, 128, l0b_pv[0, :, :], 2)
                                _l1_to_l0b_pv64(kv_l1, kv_pv3, l0b_pv64, 2)
                            _sync_pair_wait("PIPE_MTE1", 6 + s2)
                            if pv_has_raw:
                                _wait_flag_b2("M_MTE1", 4, sp)
                                T.copy(praw_l1, aq[sp, :, :16])
                                _set_flag_b2("MTE1_M", 4, sp)
                                T.ascend_wait_flag("M_MTE1", 2)
                                for dr in range(3):
                                    T.copy(kraw_l1[:, dr * 128 : (dr + 1) * 128], l0b_raw_pv128[8 + dr, :, :])
                                T.copy(kraw_l1[:, 384:448], l0b_raw_pv64[22, :, :])
                                T.copy(kraw_l1[:, 448:512], l0b_raw_pv64[23, :, :])
                                _manual_sync("MTE1_M", 2)
                                _wait_flag_b2("MTE1_M", 4, sp)
                                uf_w = T.if_then_else(wait_fix_first, 2, 0)
                                for o_c, l0b_i, uf_c in ((o0_l0c, 8, uf_w), (shared_l0c, -1, 2), (o1_l0c, 9, uf_w)):
                                    T.gemm(aq[sp, :, :16], l0b_raw_pv64[23, :, :] if l0b_i < 0 else l0b_raw_pv128[l0b_i, :, :], o_c, clear_accum=True, unit_flag_ctrl=uf_c)
                                if hybrid and drain_prev_tail:
                                    _pv_fixpipe_drain(4, o2_l0c, ostg[0, :, :])
                                T.gemm(aq[sp, :, :16], l0b_raw_pv128[10, :, :], o2_l0c, clear_accum=True, unit_flag_ctrl=uf_w)
                                if hybrid and drain_prev_tail:
                                    _pv_fixpipe_drain(12, o3a_l0c, ostg3a)
                                T.gemm(aq[sp, :, :16], l0b_raw_pv64[22, :, :], o3a_l0c, clear_accum=True, unit_flag_ctrl=uf_w)
                                T.ascend_set_flag("M_MTE1", 2)
                                _set_flag_b2("M_MTE1", 4, sp)
                            aic_pv_step_m128(step, total_k, kv_pv3, s2, pv_first, pv_last, wait_fix_first, s_l1, kv_l1, aq, l0b_qk, l0b_pv, l0b_pv64, o0_l0c, o1_l0c, o2_l0c, o3a_l0c, shared_l0c, d3b_in, ostg[0, :, :], ostg[1, :, :], ostg3a, lg, is_sk=True, pv_has_raw=pv_has_raw, is_tail_pv=is_tail_pv, pv_single=pv_single, OPart=OPart, pv_p_slot=pv_p_slot, nxt_kv_idx=kv_pv3, kv_max_slot=2, defer_o2_o3a=hybrid, p_step=p, drain_prev_o2=drain_prev_tail)
                        kv_s3 = kv_pv3
                        kv_pv3 = T.if_then_else(kv_pv3 == 2, 0, kv_pv3 + 1)
                    if tail_k > 0:
                        _sync_pair_set("PIPE_FIX", 14)
                    for e in T.unroll(6):
                        T.ascend_wait_flag("M_MTE1", e)
                    if hybrid:
                        for e in (0, 1):
                            T.ascend_wait_flag("MTE1_MTE2", e)
                    elif n_pieces == 1:
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                    T.set_mmad_direction("m")
            with T.Vector(2) as sid:
                vpid, ci_gm, ri_gm = bx * 2 + sid, T.StridedTensor((T.int64(1) << 40, 1024), (1024, 1), "int32", data=CompIdx.data), T.StridedTensor((T.int64(1) << 40,), (1,), "int32", data=ReqIndices.data)
                n_full, T_full = (T.alloc_var("int32", init=T_len >> 5) if hybrid else 0), (T.alloc_var("int32", init=(T_len >> 5) << 5) if hybrid else 0)
                T_tail, full_k, start_tok = ((T_len - T_full) if hybrid else T_len), ((n_full << 4) if hybrid else 0), ((bx * n_full) if hybrid else 0)
                if hybrid and n_full > 0:
                    T.copy(ri_gm[T.Cast("int64", start_tok) : T.Cast("int64", start_tok) + 1], ri_ub[:1], l2_cache_ctrl="normal_fv")
                    T.ascend_set_flag("MTE2_S", 5)
                    T.copy(ci_gm[T.Cast("int64", start_tok), :64], ci_ub[:64], l2_cache_ctrl="normal_fv")
                v_info = T.alloc_local((9,), "int32")
                _sk_compute_range(bx, T_tail, T_full, v_info)
                n_pieces, p0_tok, p0_k0, p0_nk, p1_tok, p1_nk, p0_slot, p1_slot = v_info[0], v_info[1], v_info[2], v_info[3], v_info[4], v_info[6], v_info[7], v_info[8]
                tail_k, total_k = T.alloc_var("int32", init=p0_nk + p1_nk), T.alloc_var("int32", init=full_k + p0_nk + p1_nk)
                if total_k > 0:
                    if (not hybrid) or (n_full == 0):
                        T.copy(ri_gm[T.Cast("int64", p0_tok) : T.Cast("int64", p0_tok) + 1], ri_ub[:1], l2_cache_ctrl="normal_fv")
                        T.ascend_set_flag("MTE2_S", 5)
                        T.copy(ci_gm[T.Cast("int64", p0_tok), p0_k0 * 64 : (p0_k0 + 1) * 64], ci_ub[:64], l2_cache_ctrl="normal_fv")
                    T.ascend_wait_flag("MTE2_S", 5)
                    req0 = T.alloc_var("int32", init=ri_ub[0])
                    req_base_b, has_bt_b, loaded_bt_b, next_bt_b, bt_pre_b = (T.alloc_local((1,), "int32") for _ in range(5))
                    req_base_b[0], has_bt_b[0], loaded_bt_b[0], next_bt_b[0], bt_pre_b[0] = T.if_then_else((req0 >= 0) and (req0 < num_reqs), req0 * window_size, -1), T.if_then_else((req0 >= 0) and (req0 < bt_rows), 1, 0), -1, 0, 0
                    if has_bt_b[0] != 0:
                        T.copy(BlkTable[req0, :max_bpr], bt_ub[:max_bpr], l2_cache_ctrl="normal_lv")
                        loaded_bt_b[0] = req0
                    T.ascend_set_flag("MTE2_V", 5)
                    raw_num_rows, ps_eff = T.alloc_var("int64", init=(raw_bytes_len >> T.int64(10))), (128 if ps_mode == "ps128" else page_size)
                    ps_u, num_blocks_u32, p_shift_u = T.Cast("uint32", ps_eff), T.Cast("uint32", num_blocks), (T.uint32(7) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(page_shift >= 0, page_shift, 0)))
                    page_mask, max_c = (T.uint32(127) if ps_mode == "ps128" else T.if_then_else(page_shift >= 0, (T.uint32(1) << p_shift_u) - T.uint32(1), T.uint32(0))), T.Cast("int64", max_bpr) * T.Cast("int64", ps_eff)
                    max_comp_u32 = T.alloc_var("uint32", init=(T.Cast("uint32", max_bpr) << T.uint32(7)) if ps_mode == "ps128" else T.Cast("uint32", T.if_then_else(max_c > T.int64(0x7FFFFFFF), T.int64(0x7FFFFFFF), max_c)))
                    has_raw_core, tile_kind, raw_vmask, core_raw_vm_buf = ((tail_k > 0) and ((p0_k0 == 0) or (n_pieces == 2))), T.alloc_local((2,), "int32"), T.alloc_local((2,), "uint32"), T.alloc_local((1,), "uint32")
                    tile_kind[0], tile_kind[1], raw_vmask[0], raw_vmask[1], core_raw_vm_buf[0] = 0, 0, T.uint32(0), T.uint32(0), T.uint32(0)
                    if hybrid and n_full > 0:
                        T.copy(ci_gm[T.Cast("int64", start_tok), 64:1024], ci_ub[64:1024], l2_cache_ctrl="normal_fv")
                        T.ascend_set_flag("MTE2_V", 6)
                    else:
                        if p0_nk > 1:
                            T.copy(ci_gm[T.Cast("int64", p0_tok), (p0_k0 + 1) * 64 : (p0_k0 + p0_nk) * 64], ci_ub[64 : p0_nk * 64], l2_cache_ctrl="normal_fv")
                        if n_pieces == 2:
                            T.copy(ci_gm[T.Cast("int64", p1_tok), : p1_nk * 64], ci_ub[p0_nk * 64 : (p0_nk + p1_nk) * 64], l2_cache_ctrl="normal_fv")
                        if not hybrid:
                            T.copy(Sink[:128], sink_ub[:128], l2_cache_ctrl="normal_fv")
                        T.ascend_set_flag("MTE2_V", 6)
                    T.ascend_wait_flag("MTE2_V", 5)
                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt_b[0], ps_u, p_shift_u, page_mask, inv_ps, 0, 0, 1, 7)
                    T.ascend_set_flag("V_S", 6)
                    if (not hybrid) and has_raw_core:
                        raw_tok = T.if_then_else(p0_k0 == 0, p0_tok, p1_tok)
                        raw_req = T.alloc_var("int32", init=T.if_then_else(p0_k0 == 0, req0, ri_gm[T.Cast("int64", p1_tok)]))
                        rb_t = T.if_then_else((raw_req >= 0) and (raw_req < num_reqs), raw_req * window_size, -1)
                        aiv_raw3_load_rows(True, sid, raw_tok, rb_t, 0, raw_num_rows, window_size, RawKV, RawIdx, vraw, core_raw_vm_buf, 0, "normal_lv")
                        T.ascend_set_flag("MTE2_V", 4)
                    elif (not hybrid) or (n_full == 0):
                        T.ascend_set_flag("MTE2_V", 4)
                    if ((not hybrid) or (n_full == 0)) and (n_pieces == 2) and (p0_nk == 1):
                        _hyb_tail_p0_1_bt_v4(p1_tok, bt_rows, max_bpr, ri_gm, BlkTable, bt_ub, loaded_bt_b, next_bt_b, bt_pre_b)
                    for e in (0, 1, 3):
                        T.ascend_set_flag("V_MTE2", e)
                    for e in (0, 1, 2, 4, 5):
                        T.ascend_set_flag("MTE3_V", e)
                    for f in (3, 4, 8, 9, 10, 12):
                        T.ascend_cross_core_set_flag(4, "PIPE_V", f)
                    n_aiv_it = T.if_then_else((n_full > 0) and (total_k + 4 < full_k + 8), full_k + 8, total_k + 4) if hybrid else T.if_then_else((n_pieces == 1) and (p0_nk == 1), 4, total_k + 4)
                    o5_stage, o5_cur_tok, o5_cur_vsl, l1_s = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                    d3b_pend, d3b_pend_tok, d3b_pend_vsl, rm_lim = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), ring_n - 1
                    g1_sr, rp_sr, n2_sr, s4_sr = T.alloc_var("int32", init=0), T.alloc_var("int32", init=1), T.alloc_var("int32", init=1), T.alloc_var("int32", init=0)
                    for it in T.serial(n_aiv_it):
                        if it < total_k:
                            is_tail_g, tg = ((it >= full_k) if hybrid else True), (it - full_k)
                            if not is_tail_g:
                                g1_k, g1_t = it & 15, it >> 4
                                if (not use_batch2) or (it == 0) or (it == 1) or ((g1_k & 1) == 0):
                                    T.ascend_wait_flag("V_S", 6)
                                if g1_k == 2:
                                    if g1_t == 0:
                                        vf_init_ov(ov_ub)
                                        T.copy(Sink[sid * 64 : sid * 64 + 64], sink_ub[:64], l2_cache_ctrl="normal_fv")
                                        T.ascend_set_flag("MTE2_V", 4)
                                    aiv_fetch_raw3(True, start_tok + g1_t, req_base_b[0], g1_t & 1, raw_num_rows, window_size, RawKV, RawIdx, ri_ub, vraw, raw_vmask)
                            else:
                                T.ascend_wait_flag("V_S", 6)
                                if hybrid and tg == 0 and n_full == 0 and has_raw_core:
                                    _hyb_prefetch_tail_raw(sid, 0, T.if_then_else(p0_k0 == 0, p0_tok, p1_tok), num_reqs, window_size, raw_num_rows, ReqIndices, RawIdx, RawKV, vraw, core_raw_vm_buf)
                            g1_s2, g1_ring = it & 1, (g1_sr if hybrid else (it & 7))
                            _wait_flag_b2("V_MTE2", 0, g1_s2)
                            ring_gather_mx(sid, g1_s2, g1_ring, CompKV, T.int64(1) << 40, tok_ring64, tf_ub, raw8, tile_kind, kv_l2_ctrl, raw8_max_slot=1)
                            _set_flag_b2("MTE2_V", 0, g1_s2)
                            if hybrid:
                                g1_sr = T.if_then_else(g1_sr == rm_lim, 0, g1_sr + 1)
                            if it == 0 and ((not hybrid) or n_full == 0):
                                T.ascend_wait_flag("MTE2_V", 4)
                                if has_raw_core and sid == 0:
                                    aiv_unpack_kraw_l1(7 if hybrid else -1, 14, core_raw_vm_buf[0], 0, vraw, nz, kraw_l1)
                        if it + 1 < total_k:
                            is_tail_p, tgp = ((it >= full_k) if hybrid else True), (it - full_k)
                            rp_tile, rp_n = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                            if not is_tail_p:
                                g1_k2, g1_t2 = it & 15, it >> 4
                                if it == 0:
                                    T.ascend_wait_flag("MTE2_V", 6)
                                if use_batch2:
                                    if it == 0:
                                        rp_tile, rp_n = 1, 1
                                    elif (g1_k2 & 1) == 1:
                                        if g1_k2 <= 13:
                                            rp_tile, rp_n = g1_k2 + 1, 2
                                        elif g1_k2 == 15 and ((g1_t2 + 1 < n_full) or (tail_k > 0)):
                                            T.ascend_wait_flag("MTE2_V", 5)
                                            rp_tile, rp_n = 0, T.if_then_else(g1_t2 + 1 < n_full, 2, 1)
                                else:
                                    if g1_k2 == 15:
                                        T.ascend_wait_flag("MTE2_V", 5)
                                    rp_tile, rp_n = T.if_then_else(g1_k2 <= 14, g1_k2 + 1, 0), 1
                            elif tgp + 1 < tail_k:
                                if it == 0:
                                    T.ascend_wait_flag("MTE2_V", 6)
                                if n_pieces == 2 and tgp == p0_nk - 1:
                                    has_bt_b[0] = next_bt_b[0]
                                    if bt_pre_b[0] != 0:
                                        T.ascend_wait_flag("MTE2_V", 5)
                                        bt_pre_b[0] = 0
                                rp_tile, rp_n = tgp + 1, 1
                            if rp_n > 0:
                                for rpi in T.serial(rp_n):
                                    vf_ring_prep(ps_mode, ci_ub, bt_ub, tok_ring, tf_ub, max_comp_u32, num_blocks_u32, has_bt_b[0], ps_u, p_shift_u, page_mask, inv_ps, rp_tile + rpi, rp_sr if hybrid else ((it + 1 + rpi) & 7), 1, 7)
                                    if hybrid:
                                        rp_sr = T.if_then_else(rp_sr == rm_lim, 0, rp_sr + 1)
                                T.ascend_set_flag("V_S", 6)
                            if not is_tail_p:
                                g1_k2, g1_t2 = it & 15, it >> 4
                                if g1_k2 == (13 if use_batch2 else 14) and ((g1_t2 + 1 < n_full) or (tail_k > 0)):
                                    _hyb_wave_prefetch_v4(g1_t2, n_full, start_tok, p0_tok, p0_k0, p0_nk, n_pieces, p1_tok, p1_nk, has_raw_core, sid, num_reqs, bt_rows, max_bpr, window_size, raw_num_rows, ri_gm, ci_gm, BlkTable, ReqIndices, RawIdx, RawKV, bt_ub, ci_ub, vraw, core_raw_vm_buf, req_base_b, has_bt_b, loaded_bt_b)
                                elif g1_k2 == 15 and g1_t2 + 1 == n_full:
                                    if has_raw_core and sid == 0:
                                        aiv_unpack_kraw_l1(7, 14, core_raw_vm_buf[0], n_full & 1, vraw, nz, kraw_l1)
                                    if n_pieces == 2 and p0_nk == 1:
                                        _hyb_tail_p0_1_bt_v4(p1_tok, bt_rows, max_bpr, ri_gm, BlkTable, bt_ub, loaded_bt_b, next_bt_b, bt_pre_b)
                            elif tgp + 1 < tail_k and n_pieces == 2 and p0_nk >= 2 and (tgp + 1 == p0_nk - 1):
                                _hyb_tail_p0_1_bt_v4(p1_tok, bt_rows, max_bpr, ri_gm, BlkTable, bt_ub, loaded_bt_b, next_bt_b, bt_pre_b)
                        if (it == 0) or (it >= 2 and it <= total_k):
                            t_n2 = T.if_then_else(it == 0, 0, it - 1)
                            aiv_n2_step(t_n2 & 1, T.if_then_else(it == 0, 0, n2_sr) if hybrid else (t_n2 & 7), l1_s, l1_s, sid, raw8, sc_bf, tok_ring, rm_ub, rm_ub16, nz, kv_l1, tile_kind)
                            l1_s = T.if_then_else(l1_s == 2, 0, l1_s + 1)
                            if hybrid and it >= 2:
                                n2_sr = T.if_then_else(n2_sr == rm_lim, 0, n2_sr + 1)
                        run_o0_now = T.alloc_var("int32", init=0)
                        if hybrid and o5_stage == 1:
                            run_o0_now, o5_stage = 1, 0
                        if it >= 3 and it < total_k + 3:
                            t_s4 = it - 3
                            is_tail_s4, ts4, s4_k, s4_t, score_slot = ((t_s4 >= full_k) if hybrid else True), (t_s4 - full_k), (t_s4 & 15), (t_s4 >> 4), (s4_sr if hybrid else (t_s4 & 7))
                            s2, sm_all, raw_b8 = (t_s4 & 1), (tf_ub[score_slot, 0] < T.uint32(0x40000000)), T.alloc_var("int32", init=-1)
                            if hybrid and (not is_tail_s4):
                                s4_rs = s4_t & 1
                                raw_b8 = T.if_then_else((s4_k >= 6) and (s4_k <= 13) and (raw_vmask[s4_rs] != T.uint32(0)), s4_k - 6, -1)
                                aiv_raw3_dot_phase0(raw_b8, T.if_then_else(s4_k == 5, 1, 0), start_tok + s4_t, s4_rs, raw_vmask[s4_rs], scale, sid * 64, Q, qchunk_bf16, qchunk_u32, vraw, vraw_u32, raw_sc_tmp, sraw)
                            sm_first = T.if_then_else(is_tail_s4, (ts4 == 0) or (ts4 == p0_nk), s4_k == 0) if hybrid else ((ts4 == 0) or (ts4 == p0_nk))
                            s4_has_raw = is_tail_s4 and (((ts4 == 0) and (p0_k0 == 0)) or ((ts4 == p0_nk) and (n_pieces == 2)))
                            if is_tail_s4 and sm_first and ts4 > 0:
                                T.ascend_wait_flag("MTE3_V", 4)
                                T.ascend_set_flag("MTE3_V", 4)
                            if s4_has_raw:
                                aiv_s4_step(True, sm_all, 64, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1, True, core_raw_vm_buf[0], sraw_flat, praw_ub, praw_flat, praw_l1)
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_set_flag("MTE3_V", 1)
                            else:
                                aiv_s4_step(sm_first, sm_all, 64, s2, score_slot, scale, lg_flat, tok_ring, mask_tmp, rmax_ub, scmax_ub, rsum_ub, s_dst, s_dst_flat, s_l1)
                            if hybrid:
                                s4_sr = T.if_then_else(s4_sr == rm_lim, 0, s4_sr + 1)
                            if hybrid and (not is_tail_s4):
                                aiv_raw3_dot_phase1(8, raw_b8, start_tok + s4_t, s4_t & 1, raw_vmask[s4_t & 1], scale, sid * 64, Q, qchunk_bf16, qchunk_u32, vraw_u32, raw_sc_tmp, sraw)
                                if s4_k == 15:
                                    if s4_t == 0:
                                        T.ascend_wait_flag("MTE2_V", 4)
                                    vf_compute_denorm_raw3(64, write_lse, 0, scmax_ub, rsum_ub, sraw, sink_ub, ov_ub, den_ub, wraw)
                                    o5_cur_tok, o5_cur_vsl, o5_stage = start_tok + s4_t, s4_t & 1, 1
                            elif (ts4 == p0_nk - 1) or (ts4 == tail_k - 1):
                                T.ascend_wait_flag("MTE3_V", 4)
                                vf_pack_lse_send(64, scmax_ub, rsum_ub, lse_send, 0)
                                _manual_sync("V_MTE3", 4)
                                T.copy(lse_send[:2, :64], LsePart[T.if_then_else(ts4 < p0_nk, p0_slot, p1_slot), :2, sid * 64 : sid * 64 + 64], l2_cache_ctrl="normal_lv")
                                T.ascend_set_flag("MTE3_V", 4)
                        d3b_emitted_now = T.alloc_var("int32", init=0)
                        if hybrid and d3b_pend != 0:
                            aiv_emit_d3b_lse(write_lse, d3b_pend_tok, 0, sid, d3b_acc, d3b_fin_bf16, vraw_u32, den_ub, wraw, O, LseOut, vraw_slot=d3b_pend_vsl)
                            o5_cur_tok, o5_cur_vsl, o5_stage, d3b_pend, d3b_emitted_now = d3b_pend_tok, d3b_pend_vsl, 2, 0, 1
                        if it >= 4 and it < total_k + 4:
                            t_d3 = it - 4
                            is_tail_d3, td3 = ((t_d3 >= full_k) if hybrid else True), (t_d3 - full_k)
                            d3_first = T.if_then_else(is_tail_d3, (td3 == 0) or (td3 == p0_nk), (t_d3 & 15) == 0) if hybrid else ((td3 == 0) or (td3 == p0_nk))
                            d3_last = T.if_then_else(is_tail_d3, (td3 == p0_nk - 1) or (td3 == tail_k - 1), (t_d3 & 15) == 15) if hybrid else ((td3 == p0_nk - 1) or (td3 == tail_k - 1))
                            if not (is_tail_d3 and d3_first and d3_last):
                                if d3_first:
                                    T.ascend_wait_flag("MTE3_V", 5)
                                    T.ascend_set_flag("MTE3_V", 5)
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 5)
                                if d3_first:
                                    vf_d3b_acc(True, d3b_in_flat, d3b_acc_flat)
                                else:
                                    vf_d3b_acc(False, d3b_in_flat, d3b_acc_flat)
                                T.ascend_cross_core_set_flag(4, "PIPE_V", 8)
                                if d3_last:
                                    if hybrid and (not is_tail_d3):
                                        d3b_pend_tok, d3b_pend_vsl, d3b_pend = start_tok + (t_d3 >> 4), (t_d3 >> 4) & 1, 1
                                    else:
                                        T.ascend_wait_flag("MTE3_V", 5)
                                        vf_d3b_nd_to_bf16(d3b_acc, d3b_fin_bf16)
                                        _manual_sync("V_MTE3", 5)
                                        T.copy(d3b_fin_bf16[:64, :], OPart[T.if_then_else(td3 < p0_nk, p0_slot, p1_slot), sid * 64 : sid * 64 + 64, 448:512], l2_cache_ctrl="normal_lv")
                                        T.ascend_set_flag("MTE3_V", 5)
                        if hybrid and (d3b_emitted_now == 0):
                            if run_o0_now != 0 or o5_stage == 2 or o5_stage == 3:
                                o5_d = T.alloc_var("int32", init=T.if_then_else(run_o0_now != 0, 0, T.if_then_else(o5_stage == 2, 1, 2)))
                                aiv_emit_o128_pair(4, 0, o5_d, 0, o5_cur_tok, sid, ostg, ostg_bf16, vraw_u32, den_ub, wraw, O, vraw_slot=o5_cur_vsl)
                                if run_o0_now == 0:
                                    o5_stage = o5_stage + 1
                            elif o5_stage == 4:
                                aiv_emit_o_tile(64, 3, 4, 12, 384, o5_cur_tok, 0, sid, ostg3a, ostg3a_bf16, vraw_u32, den_ub, wraw, O, False, vraw_slot=o5_cur_vsl)
                                o5_stage = 0
                    if ((not hybrid) or (n_full == 0)) and (total_k == 1):
                        T.ascend_wait_flag("MTE2_V", 6)
                my_ch, ch_start, chunk_h, chunk_shift, cpt_shift, cpt_mask = T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=8), T.alloc_var("int32", init=3), T.alloc_var("int32", init=4), T.alloc_var("int32", init=15)
                if T_tail > 0:
                    if tail_k > 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 14)
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 8)
                    if total_k > 0:
                        for e in (0, 1, 3):
                            T.ascend_wait_flag("V_MTE2", e)
                        for e in (0, 1, 2, 4, 5):
                            T.ascend_wait_flag("MTE3_V", e)
                        _manual_sync("V_MTE2", 7)
                    vf_init_ov(p2_ov_ub)
                    if hybrid:
                        T.copy(Sink[:128], p2_sink_ub[:128], l2_cache_ctrl="normal_fv")
                        T.ascend_set_flag("MTE2_V", 7)
                    is_ch16 = (T_tail == 16) or (T_tail == 24)
                    chunk_h, chunk_shift = T.if_then_else(T_tail <= 3, 2, T.if_then_else(T_tail <= 7, 4, T.if_then_else(is_ch16, 16, 8))), T.if_then_else(T_tail <= 3, 1, T.if_then_else(T_tail <= 7, 2, T.if_then_else(is_ch16, 4, 3)))
                    cpt_shift, cpt_mask, total_chunks = 7 - chunk_shift, (1 << (7 - chunk_shift)) - 1, T.alloc_var("int32", init=T_tail << (7 - chunk_shift))
                    q_ch, r_ch = T.alloc_var("int32", init=total_chunks >> 6), T.alloc_var("int32", init=total_chunks & 63)
                    my_ch, ch_start, tok_first, tok_last, n_p2_toks = q_ch + T.if_then_else(vpid < r_ch, 1, 0), vpid * q_ch + T.if_then_else(vpid < r_ch, vpid, r_ch), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0), T.alloc_var("int32", init=0)
                    span_slot0, span_ns, span_hlo, span_hsp = (T.alloc_local((2,), "int32") for _ in range(4))
                    for i in T.unroll(2):
                        span_slot0[i], span_ns[i], span_hlo[i], span_hsp[i] = 0, 0, 0, 8
                    if my_ch > 0:
                        tok_first, tok_last = ch_start >> cpt_shift, (ch_start + my_ch - 1) >> cpt_shift
                        n_p2_toks = T.if_then_else(tok_last == tok_first, 1, 2)
                        for ti in T.serial(n_p2_toks):
                            _sk_compute_span(T.if_then_else(ti == 0, tok_first, tok_last), T_tail, span_slot0, span_ns, ti)
                            c0_t, c1_end, tok0_end = T.if_then_else(ti == 0, ch_start, tok_last << cpt_shift), ch_start + my_ch - 1, ((tok_first + 1) << cpt_shift) - 1
                            c1_t, hl_al = T.if_then_else(ti == 0, T.if_then_else(c1_end < tok0_end, c1_end, tok0_end), c1_end), (((T.if_then_else(ti == 0, ch_start, tok_last << cpt_shift)) & cpt_mask) << chunk_shift) & (~7)
                            span_hlo[ti], span_hsp[ti] = hl_al, (((((c1_t & cpt_mask) + 1) << chunk_shift) + 7) & (~7)) - hl_al
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                    if hybrid:
                        T.ascend_wait_flag("MTE2_V", 7)
                    if my_ch > 0:
                        lse_gm = T.StridedTensor((_MAX_SK_SLOTS * 2, 128), (128, 1), "float32", data=LsePart.data)
                        for ti in T.serial(n_p2_toks):
                            T.copy(lse_gm[span_slot0[ti] * 2 : span_slot0[ti] * 2 + span_ns[ti] * 2, span_hlo[ti] : span_hlo[ti] + span_hsp[ti]], p2_lse_2tok_2d[ti, : span_ns[ti] * 2, : span_hsp[ti]], l2_cache_ctrl="normal_fv")
                        T.ascend_set_flag("MTE2_V", 6)
                        for e in (3, 4):
                            T.ascend_set_flag("V_MTE2", e)
                            T.ascend_set_flag("MTE3_V", e)
                        for pi in T.serial(my_ch + 1):
                            if pi < my_ch:
                                dst_s, ch_n = pi & 1, ch_start + pi
                                tok_n, hs_n = ch_n >> cpt_shift, (ch_n & cpt_mask) << chunk_shift
                                ti_n = T.if_then_else(tok_n == tok_first, 0, 1)
                                _wait_flag_b2("V_MTE2", 3, dst_s)
                                _p2_load_opart(chunk_h, span_slot0[ti_n], span_ns[ti_n], hs_n, dst_s, OPart, p2_opart_c2, p2_opart_c4, p2_opart_c8, p2_opart_c16)
                                _set_flag_b2("MTE2_V", 3, dst_s)
                            if pi == 0:
                                T.ascend_wait_flag("MTE2_V", 6)
                                for ti in T.serial(n_p2_toks):
                                    vf_p2_compute_weights_64h(write_lse, ti, span_ns[ti], span_hlo[ti], span_hsp[ti], p2_lse_2tok, p2_sink_ub, p2_wsp_full, p2_lse_out, p2_ov_ub)
                            if pi >= 1:
                                cur_s, ch_id = (pi - 1) & 1, ch_start + pi - 1
                                rtok, h_start = ch_id >> cpt_shift, (ch_id & cpt_mask) << chunk_shift
                                ti_c = T.if_then_else(rtok == tok_first, 0, 1)
                                h_rel = h_start - span_hlo[ti_c]
                                _wait_flag_b2("MTE2_V", 3, cur_s)
                                _wait_flag_b2("MTE3_V", 3, cur_s)
                                vf_p2_merge_only(ti_c, h_rel, chunk_h, span_ns[ti_c], p2_wsp_full, p2_opart_u32, cur_s, p2_out_u32)
                                _set_flag_b2("V_MTE2", 3, cur_s)
                                _set_flag_b2("V_MTE3", 3, cur_s)
                                _wait_flag_b2("V_MTE3", 3, cur_s)
                                T.copy(p2_out[cur_s, :chunk_h, :], O[T_full + rtok, h_start : h_start + chunk_h, :], l2_cache_ctrl="notalloc_ci")
                                if write_lse and ((h_start & 7) == 0):
                                    T.copy(p2_lse_out[ti_c, h_rel : h_rel + 8], LseOut[T_full + rtok, h_start : h_start + 8], l2_cache_ctrl="notalloc_ci")
                                    if chunk_h == 16:
                                        T.copy(p2_lse_out[ti_c, h_rel + 8 : h_rel + 16], LseOut[T_full + rtok, h_start + 8 : h_start + 16], l2_cache_ctrl="notalloc_ci")
                                _set_flag_b2("MTE3_V", 3, cur_s)
                        for e in (3, 4):
                            T.ascend_wait_flag("V_MTE2", e)
                            T.ascend_wait_flag("MTE3_V", e)
                elif total_k > 0:
                    for e in (0, 1, 3):
                        T.ascend_wait_flag("V_MTE2", e)
                    for e in (0, 1, 2, 4, 5):
                        T.ascend_wait_flag("MTE3_V", e)
                _manual_sync("V_S", 4)
                n_fb0 = T.alloc_var("int32", init=T.if_then_else((n_full > 0) and (ov_ub[0] != T.uint32(0)), n_full, 0) if hybrid else 0)
                n_fb1 = T.alloc_var("int32", init=T.if_then_else((T_tail > 0) and (my_ch > 0) and (p2_ov_ub[0] != T.uint32(0)), my_ch, 0))
                if n_fb0 + n_fb1 > 0:
                    fb_raw_rows, fb_comp_rows = T.alloc_var("int64", init=(raw_bytes_len >> T.int64(10))), T.alloc_var("int64", init=T.Cast("int64", num_blocks) * T.Cast("int64", page_size) + (comp_bytes_len & T.int64(0)))
                    for fi in T.serial(n_fb0 + n_fb1):
                        in_full, ch_f = (fi < n_fb0), (ch_start + (fi - n_fb0))
                        tok_f = T.if_then_else(in_full, start_tok + fi, T_full + (ch_f >> cpt_shift)) if hybrid else (T_full + (ch_f >> cpt_shift))
                        hs_f = T.if_then_else(in_full, sid * 64, (ch_f & cpt_mask) << chunk_shift) if hybrid else ((ch_f & cpt_mask) << chunk_shift)
                        nh_f = T.if_then_else(in_full, 64, chunk_h) if hybrid else chunk_h
                        aiv_exact_fallback_heads(tok_f, hs_f, nh_f, write_lse, Q, RawKV, CompKV, BlkTable, ReqIndices, RawIdx, CompIdx, Sink, O, LseOut, fb_raw_rows, fb_comp_rows, window_size, num_reqs, num_blocks, page_size, scale, lg, ostg3a, raw8, sc_bf, ci_ub, ri_ub, p2_sink_ub)
    return sfa_decode_m128_sk_hybrid
@lru_cache(maxsize=32)
def compile_m64_t1(*, write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "normal_lv"):
    return tilelang.compile(build_m64_t1_primfunc(write_lse=write_lse, ps_mode=ps_mode, kv_l2_ctrl=kv_l2_ctrl), target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS, compile_flags=_COMPILE_FLAGS_SK)
@lru_cache(maxsize=64)
def compile_m64_wave(*, mode: str = "wave", write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "normal_lv"):
    return tilelang.compile(build_m64_wave_primfunc(mode=mode, write_lse=write_lse, ps_mode=ps_mode, kv_l2_ctrl=kv_l2_ctrl), target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS, compile_flags=_COMPILE_FLAGS_SK)
@lru_cache(maxsize=32)
def compile_m128_sk_hybrid(*, hybrid: bool = False, write_lse: bool = False, ps_mode: str = "ps128", kv_l2_ctrl: str = "notalloc_clean"):
    return tilelang.compile(build_m128_sk_hybrid_primfunc(hybrid=hybrid, write_lse=write_lse, ps_mode=ps_mode, kv_l2_ctrl=kv_l2_ctrl), target="ascend", out_idx=None, pass_configs=_PASS_CONFIGS, compile_flags=_COMPILE_FLAGS_SK)
# --- Section 7: Host Dispatcher & Interface-Spec-v2 Entrypoint ---
_WS_LOCK, _NO_SINK_CACHE, _DUMMY_LSE_CACHE, _SK_WS_CACHE = threading.Lock(), {}, {}, {}
def _calc_page_shift(ps: int) -> int:
    return (ps.bit_length() - 1) if (ps > 0 and (ps & (ps - 1)) == 0) else -1
def _select_ps_mode(ps: int, page_shift: int, write_lse: bool) -> str:
    return "ps128" if ((not write_lse) and (ps == 128)) else ("pow2" if page_shift >= 0 else "nonpow2")
def _ensure_tensor(t: torch.Tensor, dev: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    return t if (t.device == dev and (dtype is None or t.dtype is dtype) and t.is_contiguous()) else t.to(device=dev, dtype=dtype or t.dtype).contiguous()
def _cache_get(cache: dict, dev_idx: int, ok_fn, make_fn):
    val = cache.get(dev_idx)
    if val is not None and ok_fn(val):
        return val
    with _WS_LOCK:
        val = cache.get(dev_idx)
        if val is None or not ok_fn(val):
            val = cache[dev_idx] = make_fn()
        return val
def _get_no_sink(dev_idx: int, n: int, dev: torch.device) -> torch.Tensor:
    return _cache_get(_NO_SINK_CACHE, dev_idx, lambda b: b.numel() >= n, lambda: torch.full((max(256, ((n + 63) // 64) * 64),), _NEG_INF_F32, dtype=torch.float32, device=dev))[:n]
def _get_dummy_lse(dev_idx: int, n: int, dev: torch.device) -> torch.Tensor:
    return _cache_get(_DUMMY_LSE_CACHE, dev_idx, lambda b: b.shape[0] >= n, lambda: torch.empty((max(2048, ((n + 255) // 256) * 256), 128), dtype=torch.float32, device=dev))[:n]
def _get_sk_workspaces(dev_idx: int, slots: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    alloc_s = max(96, ((slots + 31) // 32) * 32)
    op, lp = _cache_get(_SK_WS_CACHE, dev_idx, lambda p: p[0].shape[0] >= slots, lambda: (torch.empty((alloc_s, 128, 512), dtype=torch.bfloat16, device=dev), torch.empty((alloc_s, 2, 128), dtype=torch.float32, device=dev)))
    return op[:slots], lp[:slots]
def select_sfa_regime(T_val: int, page_size: int, max_bpr: int, grid_blocks: int = _DEFAULT_MIX_CORES) -> str:
    if grid_blocks != _DEFAULT_MIX_CORES:
        return "m128_smallps" if max_bpr > _BT_CAP_M128 else "m128_steady"
    if T_val == 1:
        return "m64_sk_t1" if max_bpr <= _BT_CAP_T1 else "m128_smallps"
    t_rem, is_pow2 = T_val & 31, (page_size > 0 and (page_size & (page_size - 1)) == 0)
    if 13 <= T_val <= 16:
        return "m64_wave" if max_bpr <= _BT_CAP_M64_WAVE else "m128_smallps"
    if T_val <= 12 or (17 <= T_val <= 26):
        return "m128_sk" if max_bpr <= _BT_CAP_M128 else "m128_smallps"
    if T_val <= 31:
        return "m128_t1w" if max_bpr <= _BT_CAP_M128 else "m128_smallps"
    if T_val in (32, 64, 96):
        return f"m128_t{T_val}" if max_bpr <= _BT_CAP_M128 else "m128_smallps"
    if t_rem == 0:
        return "m128_m32" if max_bpr <= _BT_CAP_M128 else "m128_smallps"
    if 41 <= T_val <= 48 and max_bpr <= _BT_CAP_M64_WAVE:
        return "m128_hybrid" if (T_val <= 44 and max_bpr <= _BT_CAP_HYBRID) else "m64_wave"
    if 73 <= T_val <= 208 and (9 <= t_rem <= 16) and page_size < 64 and max_bpr <= _BT_CAP_M64_WAVE:
        return "m64_wave"
    if T_val >= 64 and (13 <= t_rem <= 16) and max_bpr <= 2176 and is_pow2:
        return "m128_m64_dual"
    if 1 <= t_rem <= 26 and max_bpr <= _BT_CAP_HYBRID:
        return "m128_hybrid"
    return "m128_smallps" if max_bpr > _BT_CAP_M128 else "m128_steady"
def preload_sfa_decode_kernels(device: int | torch.device | None = None, preload_all: bool = False) -> int:
    dev = 0 if device is None else device
    torch.npu.set_device(dev)
    _ = torch.empty(1, device="npu")
    dev_idx = int(dev.index if isinstance(dev, torch.device) and dev.index is not None else (torch.npu.current_device() if isinstance(dev, torch.device) else dev))
    exec_device = torch.device(f"npu:{dev_idx}")
    _get_no_sink(dev_idx, 128, exec_device)
    _get_dummy_lse(dev_idx, 2048, exec_device)
    _get_sk_workspaces(dev_idx, 96, exec_device)
    cnt, st_specs = 0, (("steady", "notalloc_keep"), ("steady", "notalloc_clean"), ("steady_m32", "notalloc_keep"), ("steady_m32", "notalloc_clean"), ("t1w", "notalloc_clean"), ("t32", "notalloc_clean"), ("t64", "notalloc_clean"), ("t96", "notalloc_clean"), ("dual80", "normal_lv"), ("dual112", "normal_lv"), ("dual", "normal_lv"))
    extra_specs = (("steady", "normal_fv"), ("steady_m32", "normal_fv"), ("steady_gen", "notalloc_clean"))
    for wlse in ((False, True) if preload_all else (False,)):
        ps_modes = ("pow2", "nonpow2") if wlse else (("ps128", "pow2", "nonpow2") if preload_all else ("ps128",))
        for psm in ps_modes:
            for m, l2 in (st_specs + extra_specs if preload_all else st_specs):
                if (not m.startswith("dual")) or psm != "nonpow2":
                    compile_m128_steady(mode=m, write_lse=wlse, ps_mode=psm, kv_l2_ctrl=l2)
                    cnt += 1
            compile_m64_t1(write_lse=wlse, ps_mode=psm, kv_l2_ctrl="normal_lv")
            for wm in ("t16_exact", "t16", "t48", "wave"):
                compile_m64_wave(mode=wm, write_lse=wlse, ps_mode=psm, kv_l2_ctrl="normal_lv")
            for hyb in (False, True):
                compile_m128_sk_hybrid(hybrid=hyb, write_lse=wlse, ps_mode=psm, kv_l2_ctrl="notalloc_clean")
            cnt += 7
        for sp_ps in (("pow2", "nonpow2") if preload_all else ("pow2",)):
            compile_m128_steady(mode="smallps", write_lse=wlse, ps_mode=sp_ps, kv_l2_ctrl="notalloc_clean")
            cnt += 1
    return cnt
def sfa(q: torch.Tensor, cu_seqlens: torch.Tensor | None, req_indices: torch.Tensor, raw_window: torch.Tensor, comp_cache: torch.Tensor, blk_table: torch.Tensor, raw_idx: torch.Tensor, comp_idx: torch.Tensor, softmax_scale: float | torch.Tensor, attn_sink: torch.Tensor | None = None, return_lse: bool = False, mx_block: int = 32) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if q.ndim != 3 or q.shape[1] != 128 or q.shape[2] != 512 or mx_block != 32:
        raise ValueError(f"Pure-H128 SFA expects q [T,128,512] and mx_block=32, got {tuple(q.shape)}, mx_block={mx_block}")
    if raw_window.dtype is not torch.bfloat16 or raw_window.shape[-1] != 512 or raw_window.ndim not in (2, 3, 4) or (raw_window.ndim == 4 and raw_window.shape[2] != 1):
        raise ValueError(f"Expected BF16 raw_window [num_reqs, W, (1,) 512], got {tuple(raw_window.shape)} {raw_window.dtype}")
    raw_window = raw_window.unsqueeze(0) if raw_window.ndim == 2 else (raw_window.squeeze(2) if raw_window.ndim == 4 else raw_window)
    if comp_cache.dtype is not torch.uint8 or comp_cache.shape[-1] != _MX_ROW_WIDTH or comp_cache.ndim not in (3, 4) or (comp_cache.ndim == 4 and comp_cache.shape[2] != 1) or blk_table.ndim != 2:
        raise ValueError(f"Expected MXFP8 comp_cache [B,ps,(1,)528] uint8 and 2D blk_table, got {tuple(comp_cache.shape)}, {tuple(blk_table.shape)}")
    raw_idx, comp_idx = (raw_idx.squeeze(1) if (raw_idx.ndim == 3 and raw_idx.shape[1] == 1) else raw_idx), (comp_idx.squeeze(1) if (comp_idx.ndim == 3 and comp_idx.shape[1] == 1) else comp_idx)
    T_val, H, orig_device = int(q.shape[0]), 128, q.device
    if T_val == 0:
        empty_o = torch.empty((0, H, 512), device=orig_device, dtype=torch.bfloat16)
        return (empty_o, torch.empty((0, H), device=orig_device, dtype=torch.float32)) if return_lse else empty_o
    if int(raw_idx.shape[1]) != 3 or int(comp_idx.shape[1]) != 1024:
        raise ValueError(f"Requires raw_topk=3, comp_topk=1024; got {raw_idx.shape[1]}, {comp_idx.shape[1]}")
    num_reqs, window_size, num_blocks, page_size = int(raw_window.shape[0]), int(raw_window.shape[1]), int(comp_cache.shape[0]), int(comp_cache.shape[1])
    blk_table_rows, max_bpr = int(blk_table.shape[0]), int(blk_table.shape[1])
    B = (int(cu_seqlens.numel()) - 1) if cu_seqlens is not None else blk_table_rows
    if not (1 <= page_size <= 256) or max_bpr <= 0 or num_blocks <= 0 or (num_reqs * window_size > 0x7FFFFFFF) or (cu_seqlens is not None and blk_table_rows == B and B < num_reqs):
        raise ValueError(f"Invalid SFA metadata: ps={page_size}, max_bpr={max_bpr}, num_blocks={num_blocks}, bt_rows={blk_table_rows}, num_reqs={num_reqs}")
    if orig_device.type == "npu":
        dev_idx = orig_device.index if orig_device.index is not None else int(torch.npu.current_device())
    elif orig_device.type == "cpu":
        dev_idx = next((int(t.device.index if t.device.index is not None else torch.npu.current_device()) for t in (cu_seqlens, req_indices, raw_window, comp_cache, blk_table, raw_idx, comp_idx, attn_sink) if t is not None and t.device.type == "npu"), int(torch.npu.current_device()))
        torch.npu.set_device(dev_idx)
    else:
        raise ValueError(f"Unsupported device: {orig_device}")
    dev = torch.device(f"npu:{dev_idx}")
    q, raw_window, comp_cache = _ensure_tensor(q, dev, torch.bfloat16), _ensure_tensor(raw_window, dev), _ensure_tensor(comp_cache, dev)
    req_indices, blk_table, raw_idx, comp_idx = _ensure_tensor(req_indices, dev, torch.int32), _ensure_tensor(blk_table, dev, torch.int32), _ensure_tensor(raw_idx, dev, torch.int32), _ensure_tensor(comp_idx, dev, torch.int32)
    attn_sink = _get_no_sink(dev_idx, H, dev) if attn_sink is None else _ensure_tensor(attn_sink, dev, torch.float32)
    grid_blocks = max(1, int(os.environ["SFA_GRID_BLOCKS"])) if os.environ.get("SFA_GRID_BLOCKS") else _DEFAULT_MIX_CORES
    scale_f32 = float(softmax_scale.reshape(-1)[0].item()) if isinstance(softmax_scale, torch.Tensor) else float(softmax_scale)
    out, lse_out = torch.empty((T_val, H, 512), device=dev, dtype=torch.bfloat16), (torch.empty((T_val, H), device=dev, dtype=torch.float32) if return_lse else None)
    lse_arg, page_shift, inv_ps, wlse = (lse_out if return_lse else _get_dummy_lse(dev_idx, T_val, dev)), _calc_page_shift(page_size), 1.0 / float(page_size), bool(return_lse)
    raw_u8, comp_u8 = raw_window.view(torch.uint8).reshape(-1), comp_cache.reshape(-1)
    psm = _select_ps_mode(page_size, page_shift, wlse)
    regime = select_sfa_regime(T_val, page_size, max_bpr, grid_blocks)
    if regime == "m64_sk_t1":
        op, lp = _get_sk_workspaces(dev_idx, 16, dev)
        kernel = compile_m64_t1(write_lse=wlse, ps_mode=psm, kv_l2_ctrl="normal_lv")
        kernel(q, raw_u8, comp_u8, blk_table, req_indices, raw_idx, comp_idx, attn_sink, op, lp, out, lse_arg, num_reqs, window_size, num_blocks, page_size, page_shift, inv_ps, scale_f32)
    elif regime in ("m128_sk", "m128_hybrid"):
        op, lp = _get_sk_workspaces(dev_idx, _MAX_SK_SLOTS, dev)
        kernel = compile_m128_sk_hybrid(hybrid=(regime == "m128_hybrid"), write_lse=wlse, ps_mode=psm, kv_l2_ctrl="notalloc_clean")
        kernel(q, raw_u8, comp_u8, blk_table, req_indices, raw_idx, comp_idx, attn_sink, op, lp, out, lse_arg, num_reqs, window_size, num_blocks, page_size, page_shift, inv_ps, scale_f32)
    else:
        if regime == "m64_wave":
            wmode = "t16_exact" if T_val == 16 else ("t16" if T_val < 16 else ("t48" if T_val == 48 else "wave"))
            kernel = compile_m64_wave(mode=wmode, write_lse=wlse, ps_mode=psm, kv_l2_ctrl="normal_lv")
        elif regime in ("m128_t1w", "m128_t32", "m128_t64", "m128_t96"):
            kernel = compile_m128_steady(mode=regime[5:], write_lse=wlse, ps_mode=psm, kv_l2_ctrl="notalloc_clean")
        elif regime == "m128_m64_dual":
            dmode = "dual80" if T_val == 80 else ("dual112" if T_val == 112 else "dual")
            kernel = compile_m128_steady(mode=dmode, write_lse=wlse, ps_mode=psm, kv_l2_ctrl="normal_lv")
        elif regime == "m128_smallps":
            use_gen = (T_val < _DEFAULT_MIX_CORES) or (grid_blocks != _DEFAULT_MIX_CORES)
            kernel = compile_m128_steady(mode="smallps_gen" if use_gen else "smallps", write_lse=wlse, ps_mode="pow2" if page_shift >= 0 else "nonpow2", kv_l2_ctrl="notalloc_clean")
        else:
            use_gen = (T_val < _DEFAULT_MIX_CORES) or (grid_blocks != _DEFAULT_MIX_CORES)
            kv_l2 = "normal_fv" if int(comp_cache.numel()) <= (8 * 1024 * 1024) else ("notalloc_keep" if T_val >= 256 else "notalloc_clean")
            st_m = "steady_m32" if regime == "m128_m32" else ("steady_gen" if use_gen else "steady")
            kernel = compile_m128_steady(mode=st_m, write_lse=wlse, ps_mode=psm, kv_l2_ctrl=kv_l2)
        kernel(q, raw_u8, comp_u8, blk_table, req_indices, raw_idx, comp_idx, attn_sink, out, lse_arg, num_reqs, window_size, num_blocks, page_size, page_shift, inv_ps, scale_f32, grid_blocks)
    if orig_device != dev:
        out_r = out.to(orig_device)
        return (out_r, lse_out.to(orig_device)) if return_lse else out_r
    return (out, lse_out) if return_lse else out
sfa_mx = sfa
__all__ = ["sfa", "sfa_mx", "preload_sfa_decode_kernels", "select_sfa_regime"]
