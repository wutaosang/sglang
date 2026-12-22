"""wv_o_proj for Ascend 950DT, TileLang 0.1.16 — 100% Pure Native TileLang, Split-K Atomic (5-Binary v2 Release).

Interface: v41f_wv_o_proj(o_attn, wo_a, (wo_b, scale), y)
- 100% pure native TileLang IR: zero inline CCE/C++ strings, zero external source imports or extern calls.
- Maximum-performance edition: uses 2-way bf16 atomic add ONLY for T <= 128 (T >= 129 is 100% atomic-free).
- 1 SINGLE kernel launch for ANY T >= 1 (1..40000+, zero host chunking, O(1) <= 19 MB constant workspace).
- Compiles at most 5 binaries total covering ALL T >= 1 with zero host padding and zero recompilation:
    1. _pure_splitk_96():       M_MAX=96,  dynamic active in [1, 96],    side-outer + mmad_dir='m' + O3 + 2-way bf16 atomic add
    2. _pure_splitk_128():      M_MAX=128, dynamic active in [97, 128],  j-outer + 2-way bf16 atomic add
    3. _pure_four_long():       M_MAX=256, 0-atomic single-kernel multi-tile (zero-bubble tile overlap + m_pad z-pack + split y)
    4. _pure_drain_long(160):   M_MAX=160, T == 160 and 257 <= T <= 320, 0-atomic super-block drain + split y
    5. _pure_drain_long(192):   M_MAX=192, T == 192 and 192-optimal T >= 321 (up to 40000+), 0-atomic zero-bubble super-block drain + split y
- Zero UB bank conflicts via native tilelang.layout.make_ascend_compact_nz_layout (129/113 pitches).
- Cacheline-aligned split L0C->GM store for N=224 via native T.address_of + T.make_tensor_from_addr.
- 100% drop-in compatible with the framework call interface (v41f_wv_o_proj / build / allocate / warmup).
- 100% dirty-L2 safe (non-destructive NOTALLOC_KEEP only; Eager == NPUGraph).
"""
from functools import lru_cache

import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T

__all__ = ['v41f_wv_o_proj', 'build', 'allocate', 'warmup', 'BUCKETS', 'CASES', 'LENGTHS']

BASE_CFLAGS = ['--cce-disable-vf-stack-reserved-ubuf', '-mllvm', '-cce-aicore-dcpreload-args=false', '-mllvm', '-enable-hiipu-vf-loop-unroll']
O3_CFLAGS = ['-O3'] + BASE_CFLAGS
PASS_CFGS = {'tl.enable_auto_schedule': False, 'tl.disable_buffer_init_check': True}


def _compile_op(prim_func, use_o3=False):
    return tilelang.compile(prim_func, target='ascend', pass_configs=PASS_CFGS,
                            compile_flags=O3_CFLAGS if use_o3 else BASE_CFLAGS)


# --- shared pure-TileLang macros ---
@T.macro
def fence(event, idx):
    T.ascend_set_flag(event, idx)
    T.ascend_wait_flag(event, idx)


@T.macro
def both(pipe, idx):
    T.ascend_cross_core_wait_flag(4, pipe, idx)
    T.ascend_cross_core_wait_flag(4, pipe, idx + 16)


@T.macro
def publish(pipe, idx):
    T.ascend_cross_core_set_flag(4, pipe, idx)
    T.ascend_cross_core_set_flag(4, pipe, idx + 16)


@T.macro
def nz_t128_pad(raw_buf, rslot, nz_dst, row_off):
    """Bank-conflict-free 128-row BF16 ND->NZ transpose (pitch=129) matching compact_nz_layout."""
    with T.SimdVF():
        for r in T.serial(128):
            T.simd.vsstb(T.simd.vld(raw_buf[rslot, r, 0]), nz_dst[row_off + r, 0], 129 << 16)


@T.macro
def nz_t112_pad(rawbits_buf, rslot, n8_dst, row_off):
    """Bank-conflict-free 112-row FP8 ND->NZ transpose (pitch=113) matching compact_nz_layout."""
    with T.SimdVF():
        for rr in T.serial(112):
            T.simd.vsstb(T.simd.vld(rawbits_buf[rslot, rr, 0]), n8_dst[row_off + rr, 0], 113 << 16)


@T.macro
def vadd_f16_fast_to_bf16(src_a, src_b, dst, n_vecs):
    """Fast 2-instruction deterministic FP16+FP16 -> BF16 reduction (128 elements per vector)."""
    with T.SimdVF():
        full = T.simd.pset(16)
        for vi in T.serial(n_vecs):
            va = T.simd.vld(src_a[vi * 128])
            vb = T.simd.vld(src_b[vi * 128])
            out = T.simd.vcvt(T.simd.vadd(va, vb, full), 'bfloat16', full)
            T.simd.vsts(dst[vi * 128], out, full, 'NORM_B16')


@T.macro
def quantize_pair_slice(source, output, scales, p0, n_pairs, pitch):
    """MXFP8 quantization (2 rows per vector iteration) with `pitch`-row NZ stride."""
    with T.SimdVF():
        out8 = T.view(output, output.shape, dtype='uint8')
        sf16 = T.view(scales, scales.shape, dtype='uint16')
        full = T.simd.pset(16); first4 = T.simd.pset(16, 'PAT_VL4'); full8 = T.simd.pset(8)
        mask64 = T.simd.pset(16, 'PAT_VL64'); mask128 = T.simd.pset(8, 'PAT_VL128'); full32 = T.simd.pset(32)
        lanes = T.reinterpret(T.simd.vci(0, 'int16'), 'uint16x128')
        lanes_hi = T.simd.vadds(lanes, T.uint16(64), mask64)
        group = T.simd.vshrs(lanes, 4, full)
        lane = T.simd.vand(lanes, T.simd.vdup(T.uint16(1), 'uint16'), full)
        offsets = T.simd.vadd(T.simd.vmuls(lane, T.uint16(16), full), T.simd.vshrs(lanes, 1, full), full)
        sign = T.simd.vdup(T.uint16(32767), 'uint16'); c254 = T.simd.vdup(T.uint16(254), 'uint16')
        for pi in T.serial(n_pairs):
            pair = p0 + pi
            even, odd = T.simd.vld2(source[pair * 2, 0])
            evabs = T.simd.vand(T.reinterpret(even, 'uint16x128'), sign, full)
            odabs = T.simd.vand(T.reinterpret(odd, 'uint16x128'), sign, full)
            mx = T.simd.vcgmax(T.simd.vmax(evabs, odabs, full), full)
            exponent = T.simd.vshrs(T.simd.vadds(T.simd.vmaxs(mx, T.uint16(14433), full), T.uint16(64543), full), 7, full)
            packed = T.reinterpret(T.simd.vpack(exponent), 'uint16x128')
            T.simd.vscatter(packed, sf16[0, 0], T.simd.vadds(offsets, T.uint16(pair * 2 + (pair // 8) * 16), full), first4)
            inv = T.simd.vshls(T.simd.vsub(c254, exponent, full), 7, full)
            factor = T.reinterpret(T.simd.vselr(inv, group), 'bfloat16x128')
            e = T.simd.vmul(even, factor, full); o = T.simd.vmul(odd, factor, full)
            ef0 = T.simd.vcvt(e, 'float32', full, part=0); of0 = T.simd.vcvt(o, 'float32', full, part=0)
            ef1 = T.simd.vcvt(e, 'float32', full, part=1); of1 = T.simd.vcvt(o, 'float32', full, part=1)
            q0 = T.reinterpret(T.simd.vcvt(ef0, 'float8_e4m3fn', full32, part=0), 'uint8x256')
            q1 = T.reinterpret(T.simd.vcvt(of0, 'float8_e4m3fn', full32, part=1), 'uint8x256')
            q2 = T.reinterpret(T.simd.vcvt(ef1, 'float8_e4m3fn', full32, part=2), 'uint8x256')
            q3 = T.reinterpret(T.simd.vcvt(of1, 'float8_e4m3fn', full32, part=3), 'uint8x256')
            bytes256 = T.simd.vor(T.simd.vor(q0, q1, full8), T.simd.vor(q2, q3, full8), full8)
            high = T.simd.vselr(T.reinterpret(bytes256, 'uint16x128'), lanes_hi)
            T.simd.vsstb(bytes256, out8[0, pair * 2, 0], pitch << 16, mask128)
            T.simd.vsstb(T.reinterpret(high, 'uint8x256'), out8[0, pair * 2 + 1, 0], pitch << 16, mask128)


@T.macro
def quantize_add_f16(src_a, a_row_base, src_b, b_row_base, n8_dst, dst_row_base, scales, p_idx, pl_start, n_pairs, pitch, fast_f16_add):
    """Fused Split-K FP16 partial-sum reduction + MXFP8 quantization."""
    with T.SimdVF():
        sf16 = T.view(scales, scales.shape, dtype='uint16')
        full = T.simd.pset(16); first4 = T.simd.pset(16, 'PAT_VL4'); full8 = T.simd.pset(8)
        mask64 = T.simd.pset(16, 'PAT_VL64'); mask128 = T.simd.pset(8, 'PAT_VL128'); full32 = T.simd.pset(32)
        lanes = T.reinterpret(T.simd.vci(0, 'int16'), 'uint16x128')
        lanes_hi = T.simd.vadds(lanes, T.uint16(64), mask64)
        group = T.simd.vshrs(lanes, 4, full)
        lane = T.simd.vand(lanes, T.simd.vdup(T.uint16(1), 'uint16'), full)
        offsets = T.simd.vadd(T.simd.vmuls(lane, T.uint16(16), full), T.simd.vshrs(lanes, 1, full), full)
        sign = T.simd.vdup(T.uint16(32767), 'uint16'); c254 = T.simd.vdup(T.uint16(254), 'uint16')
        for qi in T.serial(n_pairs):
            pl = pl_start + qi
            ev_a, od_a = T.simd.vld2(src_a[a_row_base + pl * 2, 0])
            ev_b, od_b = T.simd.vld2(src_b[b_row_base + pl * 2, 0])
            if fast_f16_add:
                ev = T.simd.vcvt(T.simd.vadd(ev_a, ev_b, full), 'bfloat16', full)
                od = T.simd.vcvt(T.simd.vadd(od_a, od_b, full), 'bfloat16', full)
            else:
                ev_f0 = T.simd.vadd(T.simd.vcvt(ev_a, 'float32', full, part=0), T.simd.vcvt(ev_b, 'float32', full, part=0), full32)
                ev_f1 = T.simd.vadd(T.simd.vcvt(ev_a, 'float32', full, part=1), T.simd.vcvt(ev_b, 'float32', full, part=1), full32)
                od_f0 = T.simd.vadd(T.simd.vcvt(od_a, 'float32', full, part=0), T.simd.vcvt(od_b, 'float32', full, part=0), full32)
                od_f1 = T.simd.vadd(T.simd.vcvt(od_a, 'float32', full, part=1), T.simd.vcvt(od_b, 'float32', full, part=1), full32)
                ev = T.reinterpret(T.simd.vor(T.reinterpret(T.simd.vcvt(ev_f0, 'bfloat16', full32, part=0), 'uint16x128'),
                                              T.reinterpret(T.simd.vcvt(ev_f1, 'bfloat16', full32, part=1), 'uint16x128'), full), 'bfloat16x128')
                od = T.reinterpret(T.simd.vor(T.reinterpret(T.simd.vcvt(od_f0, 'bfloat16', full32, part=0), 'uint16x128'),
                                              T.reinterpret(T.simd.vcvt(od_f1, 'bfloat16', full32, part=1), 'uint16x128'), full), 'bfloat16x128')
            evabs = T.simd.vand(T.reinterpret(ev, 'uint16x128'), sign, full)
            odabs = T.simd.vand(T.reinterpret(od, 'uint16x128'), sign, full)
            mx = T.simd.vcgmax(T.simd.vmax(evabs, odabs, full), full)
            exponent = T.simd.vshrs(T.simd.vadds(T.simd.vmaxs(mx, T.uint16(14433), full), T.uint16(64543), full), 7, full)
            packed = T.reinterpret(T.simd.vpack(exponent), 'uint16x128')
            T.simd.vscatter(packed, sf16[p_idx, 0], T.simd.vadds(offsets, T.uint16(pl * 2 + (pl // 8) * 16), full), first4)
            inv = T.simd.vshls(T.simd.vsub(c254, exponent, full), 7, full)
            factor = T.reinterpret(T.simd.vselr(inv, group), 'bfloat16x128')
            e = T.simd.vmul(ev, factor, full); o = T.simd.vmul(od, factor, full)
            ef0 = T.simd.vcvt(e, 'float32', full, part=0); of0 = T.simd.vcvt(o, 'float32', full, part=0)
            ef1 = T.simd.vcvt(e, 'float32', full, part=1); of1 = T.simd.vcvt(o, 'float32', full, part=1)
            q0 = T.reinterpret(T.simd.vcvt(ef0, 'float8_e4m3fn', full32, part=0), 'uint8x256')
            q1 = T.reinterpret(T.simd.vcvt(of0, 'float8_e4m3fn', full32, part=1), 'uint8x256')
            q2 = T.reinterpret(T.simd.vcvt(ef1, 'float8_e4m3fn', full32, part=2), 'uint8x256')
            q3 = T.reinterpret(T.simd.vcvt(of1, 'float8_e4m3fn', full32, part=3), 'uint8x256')
            bytes256 = T.simd.vor(T.simd.vor(q0, q1, full8), T.simd.vor(q2, q3, full8), full8)
            high = T.simd.vselr(T.reinterpret(bytes256, 'uint16x128'), lanes_hi)
            T.simd.vsstb(bytes256, n8_dst[dst_row_base + pl * 2, 0], pitch << 16, mask128)
            T.simd.vsstb(T.reinterpret(high, 'uint8x256'), n8_dst[dst_row_base + pl * 2 + 1, 0], pitch << 16, mask128)


@T.macro
def add_f16_slice(ub_acc, ub_dst, ub_tmp, r0, rlen, out_dtype):
    """FP16+FP16 -> FP32 add -> FP16 or BF16 store for UB K-chunk accumulation."""
    with T.SimdVF():
        full = T.simd.pset(16); full32 = T.simd.pset(32)
        for ri in T.serial(rlen):
            r = r0 + ri
            va = T.simd.vld(ub_acc[r, 0]); vb = T.simd.vld(ub_tmp[r, 0])
            s0 = T.simd.vadd(T.simd.vcvt(va, 'float32', part=0), T.simd.vcvt(vb, 'float32', part=0), full32)
            s1 = T.simd.vadd(T.simd.vcvt(va, 'float32', part=1), T.simd.vcvt(vb, 'float32', part=1), full32)
            o0 = T.simd.vcvt(s0, out_dtype, part=0); o1 = T.simd.vcvt(s1, out_dtype, part=1)
            out = T.reinterpret(T.simd.vor(T.reinterpret(o0, 'uint16x128'), T.reinterpret(o1, 'uint16x128'), full), out_dtype + 'x128')
            T.simd.vsts(ub_dst[r, 0], out, full, 'NORM_B16')


@T.macro
def fix_mid_route(p, core, h, lc_buf, y_f16, z0_f16, z1_f16, active, l2c0, l2c1):
    """L2-hot Stage-1 w==0 FP16 partial-sum store into z[0] (p==0) or y / z[1] (p==1)."""
    if p == 0:
        T.copy(lc_buf[h, 0:active, :], z0_f16[core * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c0)
    else:
        if core < 28:
            T.copy(lc_buf[2 + h, 0:active, :], y_f16[T.Select(core < 28, core, 0) * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c1)
        else:
            T.copy(lc_buf[2 + h, 0:active, :], z1_f16[T.Select(core >= 28, core - 28, 0) * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c1)


@T.macro
def load_mid_p1_route(out_core, sid, dst_buf, y_f16, z1_f16, active):
    """L2-hot Stage-1 w==0 p==1 FP16 partial-sum load from y (out_core<28) or z[1] (out_core>=28)."""
    if out_core < 28:
        T.copy(y_f16[T.Select(out_core < 28, out_core, 0) * 2 + sid, 0:active, :], dst_buf[0:active, :], l2_cache_ctrl='NORMAL_FV')
    else:
        T.copy(z1_f16[T.Select(out_core >= 28, out_core - 28, 0) * 2 + sid, 0:active, :], dst_buf[0:active, :], l2_cache_ctrl='NORMAL_FV')


@T.macro
def fix_split_y(lc, acc, y, row_off, m_act, m_pad, n, core, M_MAX, l2c):
    """Pure native TileLang cacheline-aligned split L0C->GM store for N=224 (eliminates 448B false sharing)."""
    if core % 2 == 0:
        T.copy(acc[0:m_act, :192], y[row_off:row_off + m_act, n:n + 192], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
        tot192 = 12 * m_pad
        blk192 = tot192 // M_MAX; rem192 = tot192 % M_MAX
        acc_t192 = T.make_tensor_from_addr(T.address_of(lc[blk192 // 8, rem192, (blk192 % 8) * 16]), (m_pad, 32), 'float32', storage_scope=lc.scope())
        T.annotate_layout({acc_t192: tilelang.layout.make_ascend_l0c_layout(acc_t192)})
        T.copy(acc_t192[0:m_act, :32], y[row_off:row_off + m_act, n + 192:n + 224], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
    else:
        T.copy(acc[0:m_act, :32], y[row_off:row_off + m_act, n:n + 32], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
        tot32 = 2 * m_pad
        blk32 = tot32 // M_MAX; rem32 = tot32 % M_MAX
        acc_t32 = T.make_tensor_from_addr(T.address_of(lc[blk32 // 8, rem32, (blk32 % 8) * 16]), (m_pad, 192), 'float32', storage_scope=lc.scope())
        T.annotate_layout({acc_t32: tilelang.layout.make_ascend_l0c_layout(acc_t32)})
        T.copy(acc_t32[0:m_act, :192], y[row_off:row_off + m_act, n + 32:n + 224], unit_flag_ctrl=3, l2_cache_ctrl=l2c)


@T.macro
def fix_split_y_full(lc, acc, y, row_off, m_act, n, core, M_MAX, l2c):
    """Zero-overhead cacheline-aligned split L0C->GM store for full tiles (m_pad == M_MAX)."""
    if core % 2 == 0:
        T.copy(acc[0:m_act, :192], y[row_off:row_off + m_act, n:n + 192], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
        acc_t192 = T.make_tensor_from_addr(T.address_of(lc[1, 0, 64]), (M_MAX, 32), 'float32', storage_scope=lc.scope())
        T.annotate_layout({acc_t192: tilelang.layout.make_ascend_l0c_layout(acc_t192)})
        T.copy(acc_t192[0:m_act, :32], y[row_off:row_off + m_act, n + 192:n + 224], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
    else:
        T.copy(acc[0:m_act, :32], y[row_off:row_off + m_act, n:n + 32], unit_flag_ctrl=3, l2_cache_ctrl=l2c)
        acc_t32 = T.make_tensor_from_addr(T.address_of(lc[0, 0, 32]), (M_MAX, 192), 'float32', storage_scope=lc.scope())
        T.annotate_layout({acc_t32: tilelang.layout.make_ascend_l0c_layout(acc_t32)})
        T.copy(acc_t32[0:m_act, :192], y[row_off:row_off + m_act, n + 32:n + 224], unit_flag_ctrl=3, l2_cache_ctrl=l2c)


def _k2_even_first(k_off, lid, step_i2, walk16):
    return k_off + ((lid + (step_i2 % 16) * walk16) % 16) * 2 + (step_i2 // 16)


# --- Binary 1: Unified Split-K2 Atomic (ALL 1 <= T <= 96, dynamic active + m_pad in {16..96}) ---
@lru_cache(None)
def _pure_splitk_96():
    M_MAX = 96; SF_ROWS = 16; walk16 = 3; k_ahead = 2; fp8 = 'float8_e4m3fn'
    active = T.dynamic('active')

    @T.prim_func
    def wv_fused(x: T.Tensor((active, 65536), 'bfloat16'), a: T.Tensor((16384, 4096), 'bfloat16'),
                 z: T.Tensor((2, 512 * M_MAX, 32), fp8), sf: T.Tensor((64, 2 * SF_ROWS, 16), 'int16'),
                 b: T.Tensor((7168, 16384), fp8), bs: T.Tensor((256, 7168), 'int16'),
                 y: T.Tensor((active, 7168), 'bfloat16')):
        with T.Kernel(32) as block:
            T.assume(active >= 1); T.assume(active <= M_MAX)
            m_pad = ((active + 15) // 16) * 16

            l1_pool = T.alloc_l1((6, 256, 128), 'bfloat16')
            b1 = T.alloc_l1((2, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            raw = T.alloc_shared((4, 128, 128), 'bfloat16'); r8 = T.view(raw, (4, 128, 256), dtype=fp8)
            rawbits = T.view(raw, (4, 128, 256), dtype='uint8'); raw_f16_2d = T.view(raw, (512, 128), dtype='float16')
            nz = T.alloc_shared((2, 8, 129, 16), 'bfloat16'); n8 = T.view(nz, (2064, 32), dtype='uint8')
            nz_a_2d = T.view(nz, (2064, 16), dtype='bfloat16')
            ub = T.alloc_shared((2, M_MAX, 128), 'bfloat16'); ub_f16 = T.view(ub, (2, M_MAX, 128), dtype='float16')
            ub_f16_2d = T.view(ub, (2 * M_MAX, 128), dtype='float16'); ub_f = T.view(ub, (2 * M_MAX * 128,), dtype='bfloat16')
            scale = T.alloc_shared((2, 2 * M_MAX), 'int16')
            lc = T.alloc_l0c((4, M_MAX, 128), 'float32'); acc = T.view(lc, (2, M_MAX, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, M_MAX, 256), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            lhs = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (4, M_MAX, 512), 'bfloat16', storage_scope=l1_pool.scope())
            bs1_view = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (448, 128), 'int16', storage_scope=l1_pool.scope())
            as1_raw = T.make_tensor_from_addr(T.address_of(l1_pool[1, 200, 0]), (2, 2 * SF_ROWS, 16), 'int16', storage_scope=l1_pool.scope())
            as1_00 = T.make_tensor_from_addr(T.address_of(l1_pool[1, 200, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope())
            as1_01 = T.make_tensor_from_addr(T.address_of(l1_pool[1, 202, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope())
            as1_10 = T.make_tensor_from_addr(T.address_of(l1_pool[1, 204, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope())
            as1_11 = T.make_tensor_from_addr(T.address_of(l1_pool[1, 206, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope())
            lhs_b2_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 256), fp8, storage_scope=l1_pool.scope())
            lhs_b3_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (256, 256), fp8, storage_scope=l1_pool.scope())
            lhs_b2_bf = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 128), 'bfloat16', storage_scope=l1_pool.scope())
            lhs_b3_bf = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (256, 128), 'bfloat16', storage_scope=l1_pool.scope())
            lhs_z0_3d = T.make_tensor_from_addr(T.address_of(l1_pool[4, 0, 0]), (8, M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_z1_3d = T.make_tensor_from_addr(T.address_of(l1_pool[4, M_MAX, 0]), (8, M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_z0_2d = T.make_tensor_from_addr(T.address_of(l1_pool[4, 0, 0]), (8 * M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_z1_2d = T.make_tensor_from_addr(T.address_of(l1_pool[4, M_MAX, 0]), (8 * M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_a0_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[4, 0, 0]), (M_MAX, 256), fp8, storage_scope=l1_pool.scope())
            lhs_a1_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[4, M_MAX, 0]), (M_MAX, 256), fp8, storage_scope=l1_pool.scope())
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (2, 256, 128), 'bfloat16', storage_scope=b1.scope())
            nz_a0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_a1 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b1 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            T.annotate_layout({
                lhs: tilelang.layout.make_ascend_nz_layout(lhs),
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a0_f8: tilelang.layout.make_ascend_nz_layout(lhs_a0_f8),
                lhs_a1_f8: tilelang.layout.make_ascend_nz_layout(lhs_a1_f8),
                lhs_b2_f8: tilelang.layout.make_ascend_nz_layout(lhs_b2_f8),
                lhs_b3_f8: tilelang.layout.make_ascend_nz_layout(lhs_b3_f8),
                lhs_b2_bf: tilelang.layout.make_ascend_nz_layout(lhs_b2_bf),
                lhs_b3_bf: tilelang.layout.make_ascend_nz_layout(lhs_b3_bf),
                nz_a0: tilelang.layout.make_ascend_compact_nz_layout(nz_a0),
                nz_a1: tilelang.layout.make_ascend_compact_nz_layout(nz_a1),
                nz_b0: tilelang.layout.make_ascend_compact_nz_layout(nz_b0),
                nz_b1: tilelang.layout.make_ascend_compact_nz_layout(nz_b1),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, M_MAX, 128), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 128, 128), 'bfloat16', storage_scope=b0.scope())
            n8_z0 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (4, M_MAX + 1, 32), fp8, storage_scope=nz.scope())
            n8_z1 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (4, M_MAX + 1, 32), fp8, storage_scope=nz.scope())

            dom = block // 16; lid = block % 16
            core = dom * 16 + (lid % 4) * 4 + lid // 4
            group = core // 2; k_half = core % 2; out_core = group * 2 + (1 ^ k_half)
            n_base = ((lid + dom * 8) % 16) * 448; k_off = dom * 32
            n_pairs = (active + 1) // 2; y_zero_vecs = (active * 112 + 127) // 128

            with T.Cube():
                T.assume(active >= 1); T.assume(active <= M_MAX)
                z0_f16_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, active, 128), 'float16')
                z1_f16_c = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                y_f16_c = T.view(y, (56, active, 128), dtype='float16')
                z_3d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, 8, active, 32), fp8)
                z_2d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, 8 * M_MAX, 32), fp8)

                T.set_mmad_direction('n')
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1)
                for slot in T.Unroll(2, explicit=True): publish('PIPE_MTE1', 4 + slot)
                x_base = group * 4096 + k_half * 2048
                T.copy(x[0:active, x_base:x_base + 512], lhs[0, 0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                T.ascend_set_flag('MTE2_MTE1', 0)

                for i in T.serial(16):
                    cidx = i // 4; sub = i % 4
                    if sub == 0:
                        if cidx + 1 < 4:
                            T.copy(x[0:active, x_base + (cidx + 1) * 512:x_base + (cidx + 2) * 512], lhs[cidx + 1, 0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', cidx + 1)
                        T.ascend_wait_flag('MTE2_MTE1', cidx)
                    for p in T.Unroll(2, explicit=True):
                        bslot = (i * 2 + p) % 2
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', h)
                            if (h == 0) and (p == 0):
                                T.copy(lhs[cidx, 0:m_pad, sub * 128:sub * 128 + 128], a0_bf[i % 2, 0:m_pad, :])
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            T.gemm(a0_bf[i % 2, 0:m_pad, :], b0_bf[h, :, :], lc[p * 2 + h, 0:m_pad, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                fix_mid_route(p, core, h, lc, y_f16_c, z0_f16_c, z1_f16_c, active, 'NORMAL_LV', 'NORMAL_LV')
                                T.ascend_set_flag('FIX_M', p * 2 + h)
                T.ascend_sync_inter_arrive('PIPE_FIX', 1)

                for p in T.Unroll(2, explicit=True):
                    for i in T.serial(16):
                        cidx = i // 4; sub = i % 4
                        if p == 0 and i == 10: T.ascend_sync_inter_wait('PIPE_FIX', 1); publish('PIPE_FIX', 6)
                        if p == 1 and i == 8:
                            T.ascend_wait_flag('MTE1_MTE2', 0); T.ascend_wait_flag('MTE1_MTE2', 1)
                            T.copy(bs[dom * 128:dom * 128 + 128, n_base:n_base + 448], bs1_view[:448, :], transpose=True, l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 7)
                        if p == 1 and i == 12:
                            T.ascend_wait_flag('MTE1_MTE2', 2); kb0 = _k2_even_first(k_off, lid, 0, walk16)
                            T.copy(b[n_base + dom * 224:n_base + dom * 224 + 224, kb0 * 256:kb0 * 256 + 256], lhs_b2_f8[:224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 6); both('PIPE_FIX', 2); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                        bslot = i % 2
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', h)
                            if h == 0:
                                T.copy(lhs[cidx, 0:m_pad, sub * 128:sub * 128 + 128], a0_bf[i % 2, 0:m_pad, :])
                                if p == 1 and (sub == 3): T.ascend_set_flag('MTE1_MTE2', cidx)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            if i == 0: T.ascend_wait_flag('FIX_M', p * 2 + h)
                            T.gemm(a0_bf[i % 2, 0:m_pad, :], b0_bf[h, :, :], lc[p * 2 + h, 0:m_pad, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                T.copy(lc[p * 2 + h, 0:active, :], ub_f16[p, 0:active, :], sub_blockid=h, unit_flag_ctrl=0)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 2 * p + 16 * h)
                                if p == 1: T.ascend_set_flag('FIX_M', 2 + h)

                T.set_mmad_direction('m')
                T.ascend_wait_flag('MTE1_MTE2', 3)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                publish('PIPE_MTE1', 8); publish('PIPE_MTE1', 9)
                T.ascend_sync_inter_wait('PIPE_MTE2', 0); T.ascend_wait_flag('MTE2_MTE1', 7)

                k2_0 = _k2_even_first(k_off, lid, 0, walk16)
                T.ascend_wait_flag('MTE1_MTE2', 0)
                if active == M_MAX: T.copy(z_2d_c[k2_0, :, :], lhs_z0_2d[:, :], l2_cache_ctrl='NORMAL_LV')
                else: T.copy(z_3d_c[k2_0, :, 0:active, :], lhs_z0_3d[:, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                T.copy(sf[k2_0, :, :], as1_raw[0, :, :], l2_cache_ctrl='NORMAL_LV')
                T.ascend_set_flag('MTE2_MTE1', 0)
                T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, k2_0 * 256:k2_0 * 256 + 256], lhs_b3_f8[:224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                T.ascend_set_flag('MTE2_MTE1', 5)

                for i2_o in T.serial(16):
                    for i2_u in T.Unroll(2, explicit=True):
                        i2 = i2_o * 2 + i2_u; k2 = _k2_even_first(k_off, lid, i2, walk16)
                        zslot = i2_u; nslot = 1 - i2_u
                        if i2 == 8: both('PIPE_FIX', 12); T.ascend_sync_inter_arrive('PIPE_FIX', 1)
                        if i2 == 15: T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                        if i2 < 31:
                            k2_n = _k2_even_first(k_off, lid, i2 + 1, walk16)
                            T.ascend_wait_flag('MTE1_MTE2', nslot)
                            if active == M_MAX:
                                if nslot == 0: T.copy(z_2d_c[k2_n, :, :], lhs_z0_2d[:, :], l2_cache_ctrl='NORMAL_LV')
                                else: T.copy(z_2d_c[k2_n, :, :], lhs_z1_2d[:, :], l2_cache_ctrl='NORMAL_LV')
                            else:
                                if nslot == 0: T.copy(z_3d_c[k2_n, :, 0:active, :], lhs_z0_3d[:, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                                else: T.copy(z_3d_c[k2_n, :, 0:active, :], lhs_z1_3d[:, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                            T.copy(sf[k2_n, :, :], as1_raw[nslot, :, :], l2_cache_ctrl='NORMAL_LV')
                            T.ascend_set_flag('MTE2_MTE1', nslot)
                        if i2 == 30:
                            kb_last = _k2_even_first(k_off, lid, 31, walk16)
                            T.ascend_wait_flag('MTE1_MTE2', 5); T.copy(b[n_base + dom * 224:n_base + dom * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[0, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 6)
                            T.ascend_wait_flag('MTE1_MTE2', 4); T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[1, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 4)
                        T.ascend_wait_flag('MTE2_MTE1', zslot)
                        if i2 == 30: both('PIPE_FIX', 7); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                        if i2 == 31: T.ascend_sync_inter_wait('PIPE_FIX', 0); T.set_atomic('add', 'bfloat16')

                        for side in T.Unroll(2, explicit=True):
                            seff = side ^ dom; bslot = (i2_u * 2 + side + 2) % 4
                            if i2 == 0 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                            elif i2 == 0 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 5)
                            elif i2 == 31 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                            elif i2 == 31 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 4)
                            else: both('PIPE_MTE1', 8 + bslot)
                            for j in T.Unroll(2, explicit=True):
                                T.ascend_wait_flag('M_MTE1', j)
                                if side == 0:
                                    if zslot == 0:
                                        T.copy(lhs_a0_f8[0:m_pad, j * 128:j * 128 + 128], a0[j, 0:m_pad, :128])
                                        if j == 0: T.copy(as1_00[0:m_pad, :], as0[0, 0:m_pad, :2])
                                        else: T.copy(as1_01[0:m_pad, :], as0[1, 0:m_pad, :2])
                                    else:
                                        T.copy(lhs_a1_f8[0:m_pad, j * 128:j * 128 + 128], a0[j, 0:m_pad, :128])
                                        if j == 0: T.copy(as1_10[0:m_pad, :], as0[0, 0:m_pad, :2])
                                        else: T.copy(as1_11[0:m_pad, :], as0[1, 0:m_pad, :2])
                                if bslot < 2: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                                elif bslot == 2: T.copy(lhs_b2_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                                else: T.copy(lhs_b3_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                                if seff == 0: T.copy(bs1_view[0:224, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                                else: T.copy(bs1_view[224:448, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                                fence('MTE1_M', j)
                                if i2 == 0 and side == 1 and j == 0: T.ascend_wait_flag('FIX_M', 2); T.ascend_wait_flag('FIX_M', 3)
                                T.gemm_blockscaled(a0[j, 0:m_pad, :128], b0[j, :224, :], acc[side, 0:m_pad, :224], transpose_B=True,
                                                   SFA=as0[j, 0:m_pad, :2], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=0)
                                T.ascend_set_flag('M_MTE1', j)
                            if side == 0: T.ascend_set_flag('MTE1_MTE2', zslot)
                            if i2 == 29 and side == 0: T.ascend_set_flag('MTE1_MTE2', 5)
                            elif i2 == 29 and side == 1: T.ascend_set_flag('MTE1_MTE2', 4)
                            elif i2 >= 30: pass
                            else: publish('PIPE_MTE1', 8 + bslot)
                            if i2 == 31:
                                fence('M_FIX', side)
                                T.copy(acc[side, 0:active, :224], y[0:active, n_base + seff * 224:n_base + seff * 224 + 224], unit_flag_ctrl=0, l2_cache_ctrl='NORMAL_FV')
                        if i2 == 31: fence('FIX_S', 3); T.set_atomic_none()

                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)

            with T.Vector() as sid:
                T.assume(active >= 1); T.assume(active <= M_MAX)
                z0_f16_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, active, 128), 'float16')
                z1_f16_v = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                y_f16_v = T.view(y, (56, active, 128), dtype='float16')
                z_4_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, 4, active, 32), fp8)
                sf_vec = T.make_tensor_from_addr(T.address_of(sf[0, 0, 0]), (128, SF_ROWS * 16), 'int16')
                y_flat = T.view(y, (64, active * 112), dtype='bfloat16')
                wid = block * 2 + sid

                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                for prime in T.Unroll(4, explicit=True):
                    k0 = (prime // 2) + k_half * 16; na = group * 1024 + k_half * 512 + (prime % 2) * 256 + sid * 128
                    T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[prime, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                    T.ascend_set_flag('MTE2_V', prime)

                for it in T.serial(64):
                    nz_s_a = T.Select((it == 50) | (it == 51), 0, it % 2)
                    T.ascend_wait_flag('MTE2_V', it % 4); T.ascend_wait_flag('MTE3_V', nz_s_a + 1)
                    nz_t128_pad(raw, it % 4, nz_a_2d, nz_s_a * 1032)
                    T.ascend_set_flag('V_MTE2', it % 4); T.ascend_set_flag('V_MTE3', it % 2); T.ascend_wait_flag('V_MTE2', it % 4)
                    if it < 60:
                        ix = it + 4; w0 = (ix // 32) ^ k_half
                        k0 = T.Select(ix < 32, ix // 2, (ix - 32) % 16) + k_half * 16
                        p_a = T.Select(ix < 32, ix % 2, (ix - 32) // 16)
                        na = group * 1024 + w0 * 512 + p_a * 256 + sid * 128
                        T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[ix % 4, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_V', ix % 4)
                        if it == 43:
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE2', 6)
                            T.copy(z0_f16_v[out_core * 2 + sid, 0:active, :], ub_f16[1, 0:active, :], l2_cache_ctrl='NORMAL_FV')
                            T.ascend_set_flag('MTE2_V', 5)
                    else:
                        if it == 60:
                            load_mid_p1_route(out_core, sid, raw_f16_2d, y_f16_v, z1_f16_v, active)
                            T.ascend_set_flag('MTE2_V', 0)
                        else:
                            ix = (it - 61) + k_ahead; kb = _k2_even_first(k_off, lid, ix // 2, walk16)
                            nb = n_base + ((ix % 2) ^ dom) * 224 + sid * 112
                            T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[it % 4, :112, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_V', it % 4)
                    if it == 47: T.ascend_wait_flag('MTE2_V', 5)
                    T.ascend_wait_flag('V_MTE3', it % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 2)
                    if nz_s_a == 0: T.copy(nz_a0[:128, :], b1_bf[it % 2, sid * 128:sid * 128 + 128, :])
                    else: T.copy(nz_a1[:128, :], b1_bf[it % 2, sid * 128:sid * 128 + 128, :])
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 2 + sid * 16); T.ascend_set_flag('MTE3_V', nz_s_a + 1)
                    if it == 50:
                        T.ascend_wait_flag('MTE3_V', 2); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1)
                        quantize_add_f16(ub_f16_2d, 0, ub_f16_2d, M_MAX, n8, 1032, scale, 0, 0, n_pairs, M_MAX + 1, True)
                        fence('V_MTE3', 2)
                        T.copy(n8_z0[:, 0:active, :], z_4_v[out_core * 4 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[0, 0:m_pad * 2], sf_vec[out_core * 4 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_LV')
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16); T.ascend_set_flag('MTE3_V', 2)

                T.ascend_wait_flag('MTE3_V', 1)
                for slot in T.Unroll(2, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                T.ascend_wait_flag('MTE2_V', 0); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                quantize_add_f16(ub_f16_2d, M_MAX, raw_f16_2d, 0, n8, 0, scale, 1, 0, n_pairs, M_MAX + 1, True)
                fence('V_MTE2', 0)
                kb3 = _k2_even_first(k_off, lid, (3 + k_ahead) // 2, walk16); nb3 = n_base + (((3 + k_ahead) % 2) ^ dom) * 224 + sid * 112
                T.copy(b[nb3:nb3 + 112, kb3 * 256:kb3 * 256 + 256], r8[0, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', 0)
                fence('V_MTE3', 1)
                T.copy(n8_z1[:, 0:active, :], z_4_v[out_core * 4 + 2 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                T.copy(scale[1, 0:m_pad * 2], sf_vec[out_core * 4 + 2 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_LV')
                T.ascend_set_flag('MTE3_V', 1); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 12 + sid * 16)

                with T.SimdVF():
                    zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                    for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                T.ascend_set_flag('V_MTE3', 3)

                for ii_o in T.serial(15):
                    for ii_u in T.Unroll(4, explicit=True):
                        ii = ii_o * 4 + ii_u; step = ii + k_ahead
                        rslot = (ii_u + 1) % 4; bslot = ii_u; nz_s = (ii_u + 1) % 2; v_ev = ii_u % 2
                        T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', nz_s + 1)
                        nz_t112_pad(rawbits, rslot, n8, nz_s * 1032)
                        T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', v_ev)
                        if ii_o < 14:
                            T.ascend_wait_flag('V_MTE2', rslot); ix = step + 4
                            kb = _k2_even_first(k_off, lid, ix // 2, walk16); nb = n_base + ((ii_u % 2) ^ dom) * 224 + sid * 112
                            T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', rslot)
                        T.ascend_wait_flag('V_MTE3', v_ev); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                        if bslot < 2:
                            if nz_s == 0: T.copy(nz_b0[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                        elif bslot == 2:
                            if nz_s == 0: T.copy(nz_b0[:112, :], lhs_b2_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], lhs_b2_bf[sid * 112:sid * 112 + 112, :])
                        else:
                            if nz_s == 0: T.copy(nz_b0[:112, :], lhs_b3_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], lhs_b3_bf[sid * 112:sid * 112 + 112, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nz_s + 1)

                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)

                T.ascend_wait_flag('V_MTE3', 3)
                T.copy(ub_f[0:active * 112], y_flat[wid, 0:active * 112], l2_cache_ctrl='NORMAL_FV')
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 7 + sid * 16)

    return _compile_op(wv_fused, use_o3=True)


# --- Binary 2: Split-K2 Atomic (ALL 97 <= T <= 128, dynamic active + m_pad in {112, 128}) ---
@lru_cache(None)
def _pure_splitk_128():
    M_MAX = 128; SF_ROWS = 16; walk = 3; k_ahead, z_slots = 2, 3
    fp8, l2_mode = 'float8_e4m3fn', 'NOTALLOC_KEEP'
    active = T.dynamic('active')

    @T.prim_func
    def wv_fused(x: T.Tensor((active, 65536), 'bfloat16'), a: T.Tensor((16384, 4096), 'bfloat16'),
                 z: T.Tensor((2, 512 * M_MAX, 32), fp8), sf: T.Tensor((64, 2 * SF_ROWS, 16), 'int16'),
                 b: T.Tensor((7168, 16384), fp8), bs: T.Tensor((256, 7168), 'int16'),
                 y: T.Tensor((active, 7168), 'bfloat16')):
        with T.Kernel(32) as block:
            T.assume(active >= 97); T.assume(active <= M_MAX)
            m_pad = ((active + 15) // 16) * 16

            l1_pool = T.alloc_l1((6, 256, 128), 'bfloat16')
            b1 = T.alloc_l1((2, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            raw = T.alloc_shared((4, 128, 128), 'bfloat16'); r8 = T.view(raw, (4, 128, 256), dtype=fp8); rawbits = T.view(raw, (4, 128, 256), dtype='uint8')
            nz = T.alloc_shared((2, 8, 113, 16), 'bfloat16'); n8 = T.view(nz, (1808, 32), dtype='uint8')
            nz_a_2d = T.view(nz, (1808, 16), dtype='bfloat16')
            ub = T.alloc_shared((2, M_MAX, 128), 'bfloat16'); ub_f16 = T.view(ub, (2, M_MAX, 128), dtype='float16')
            ub_f16_2d = T.view(ub, (2 * M_MAX, 128), dtype='float16'); ub_f = T.view(ub, (32768,), dtype='bfloat16')
            scale = T.alloc_shared((2, 2 * M_MAX), 'int16')
            lc = T.alloc_l0c((4, M_MAX, 128), 'float32'); acc = T.view(lc, (2, M_MAX, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, M_MAX, 256), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            lhs = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (12, M_MAX, 128), 'bfloat16', storage_scope=l1_pool.scope())
            bs1_view = T.make_tensor_from_addr(T.address_of(l1_pool[4, 0, 0]), (448, 128), 'int16', storage_scope=l1_pool.scope())
            as1_raw = T.make_tensor_from_addr(T.address_of(l1_pool[1, 128, 0]), (3, 2 * SF_ROWS, 16), 'int16', storage_scope=l1_pool.scope())
            as1_j0 = [T.make_tensor_from_addr(T.address_of(l1_pool[1, 128 + s * 4, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope()) for s in range(3)]
            as1_j1 = [T.make_tensor_from_addr(T.address_of(l1_pool[1, 128 + s * 4 + 2, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope()) for s in range(3)]
            lhs_z_3d = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (3, 8, M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_z_2d = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (3, 8 * M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (3, M_MAX, 256), fp8, storage_scope=l1_pool.scope())
            lhs_b2_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 256), fp8, storage_scope=l1_pool.scope())
            lhs_b3_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (256, 256), fp8, storage_scope=l1_pool.scope())
            lhs_b2_bf = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 128), 'bfloat16', storage_scope=l1_pool.scope())
            lhs_b3_bf = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (256, 128), 'bfloat16', storage_scope=l1_pool.scope())
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (2, 256, 128), 'bfloat16', storage_scope=b1.scope())
            nz_a = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b1 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            T.annotate_layout({
                lhs: tilelang.layout.make_ascend_nz_layout(lhs),
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
                lhs_b2_f8: tilelang.layout.make_ascend_nz_layout(lhs_b2_f8),
                lhs_b3_f8: tilelang.layout.make_ascend_nz_layout(lhs_b3_f8),
                lhs_b2_bf: tilelang.layout.make_ascend_nz_layout(lhs_b2_bf),
                lhs_b3_bf: tilelang.layout.make_ascend_nz_layout(lhs_b3_bf),
                nz_a: tilelang.layout.make_ascend_compact_nz_layout(nz_a),
                nz_b0: tilelang.layout.make_ascend_compact_nz_layout(nz_b0),
                nz_b1: tilelang.layout.make_ascend_compact_nz_layout(nz_b1),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, M_MAX, 128), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 128, 128), 'bfloat16', storage_scope=b0.scope())
            n8_z0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (4, 259, 32), fp8, storage_scope=nz.scope())
            n8_z1 = T.make_tensor_from_addr(T.address_of(nz[0, 1, 15, 0]), (4, 259, 32), fp8, storage_scope=nz.scope())

            dom = block // 16; lid = block % 16; core = dom * 16 + (lid % 4) * 4 + lid // 4
            group = core // 2; k_half = core % 2; out_core = group * 2 + (1 ^ k_half)
            n_base = ((lid + dom * 8) % 16) * 448; k_off = dom * 32
            n_pairs = (active + 1) // 2; y_zero_vecs = (active * 112 + 127) // 128

            with T.Cube():
                T.assume(active >= 97); T.assume(active <= M_MAX)
                z0_f16_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, active, 128), 'float16')
                z1_f16_c = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                y_f16_c = T.view(y, (56, active, 128), dtype='float16')
                z_3d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, 8, active, 32), fp8)
                z_2d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, 8 * M_MAX, 32), fp8)

                T.set_mmad_direction('n')
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1)
                for slot in T.Unroll(2, explicit=True): publish('PIPE_MTE1', 4 + slot)
                x_base = group * 4096 + k_half * 2048
                T.copy(x[0:active, x_base:x_base + 128], lhs[0, 0:active, :], l2_cache_ctrl=l2_mode)
                T.ascend_set_flag('MTE2_MTE1', 0)

                for i in T.serial(16):
                    if i < 15:
                        nk = i + 1
                        if nk >= 12: T.ascend_wait_flag('MTE1_MTE2', nk - 12)
                        T.copy(x[0:active, x_base + nk * 128:x_base + nk * 128 + 128], lhs[nk % 12, 0:active, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_MTE1', nk % 4)
                    T.ascend_wait_flag('MTE2_MTE1', i % 4)
                    for p in T.Unroll(2, explicit=True):
                        bslot = (i * 2 + p) % 2
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', h)
                            if (h == 0) and (p == 0):
                                T.copy(lhs[i % 12, 0:m_pad, :], a0_bf[i % 2, 0:m_pad, :])
                                if i < 4: T.ascend_set_flag('MTE1_MTE2', i)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            T.gemm(a0_bf[i % 2, 0:m_pad, :], b0_bf[h, :, :], lc[p * 2 + h, 0:m_pad, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                fix_mid_route(p, core, h, lc, y_f16_c, z0_f16_c, z1_f16_c, active, 'NORMAL_LV', 'NORMAL_LV')
                                T.ascend_set_flag('FIX_M', p * 2 + h)
                T.ascend_sync_inter_arrive('PIPE_FIX', 1)

                for i in T.serial(16):
                    k = 15 - i; bslot = i % 2
                    if i == 8: T.ascend_sync_inter_wait('PIPE_FIX', 1); publish('PIPE_FIX', 6)
                    if i >= 12: T.ascend_wait_flag('MTE2_MTE1', k)
                    for h in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag('M_MTE1', h)
                        if h == 0:
                            T.copy(lhs[k % 12, 0:m_pad, :], a0_bf[i % 2, 0:m_pad, :])
                            if i < 4:
                                pk = 3 - i; fence('MTE1_MTE2', pk)
                                T.copy(x[0:active, x_base + pk * 128:x_base + pk * 128 + 128], lhs[pk, 0:active, :], l2_cache_ctrl=l2_mode)
                                T.ascend_set_flag('MTE2_MTE1', pk)
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        fence('MTE1_M', h)
                        if i == 0: T.ascend_wait_flag('FIX_M', h)
                        T.gemm(a0_bf[i % 2, 0:m_pad, :], b0_bf[h, :, :], lc[h, 0:m_pad, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                        T.ascend_set_flag('M_MTE1', h)
                        if i == 15:
                            fence('M_FIX', h)
                            T.copy(lc[h, 0:active, :], ub_f16[0, 0:active, :], sub_blockid=h, unit_flag_ctrl=0)
                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h); T.ascend_set_flag('FIX_M', h)

                xs0 = dom; xs1 = 1 ^ dom
                for i in T.serial(16):
                    k = i; bslot = i % 2
                    if i == 10: both('PIPE_FIX', 3); T.ascend_sync_inter_arrive('PIPE_FIX', 2)
                    if i == 12:
                        T.ascend_wait_flag('MTE1_MTE2', 4)
                        T.copy(bs[dom * 128:dom * 128 + 128, n_base:n_base + 448], bs1_view[:448, :], transpose=True, l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_MTE1', 7)
                    if i == 13:
                        T.ascend_wait_flag('MTE1_MTE2', 5); kb0 = k_off + (lid % 16) * 2
                        T.copy(b[n_base + xs0 * 224:n_base + xs0 * 224 + 224, kb0 * 256:kb0 * 256 + 256], lhs_b2_f8[:224, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_MTE1', 6)
                    if i == 14:
                        kb1 = k_off + (lid % 16) * 2
                        T.copy(b[n_base + xs1 * 224:n_base + xs1 * 224 + 224, kb1 * 256:kb1 * 256 + 256], lhs_b3_f8[:224, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_MTE1', 5)
                    if i >= 12: T.ascend_wait_flag('MTE2_MTE1', i - 12)
                    for h in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag('M_MTE1', h)
                        if h == 0:
                            T.copy(lhs[k % 12, 0:m_pad, :], a0_bf[i % 2, 0:m_pad, :])
                            if i < 4:
                                pk = 12 + i; fence('MTE1_MTE2', i)
                                T.copy(x[0:active, x_base + pk * 128:x_base + pk * 128 + 128], lhs[i, 0:active, :], l2_cache_ctrl=l2_mode)
                                T.ascend_set_flag('MTE2_MTE1', i)
                            elif i == 7: T.ascend_set_flag('MTE1_MTE2', 5)
                            elif i == 11: T.ascend_set_flag('MTE1_MTE2', 4)
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        fence('MTE1_M', h)
                        if i == 0: T.ascend_wait_flag('FIX_M', 2 + h)
                        T.gemm(a0_bf[i % 2, 0:m_pad, :], b0_bf[h, :, :], lc[2 + h, 0:m_pad, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                        T.ascend_set_flag('M_MTE1', h)
                        if i == 15:
                            fence('M_FIX', 2 + h)
                            T.copy(lc[2 + h, 0:active, :], ub_f16[1, 0:active, :], sub_blockid=h, unit_flag_ctrl=0)
                            T.ascend_set_flag('FIX_M', 2 + h); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 3 + 16 * h)

                T.set_mmad_direction('n')
                for slot in T.Unroll(z_slots, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                T.ascend_set_flag('M_MTE1', 2); T.ascend_set_flag('M_MTE1', 3)
                publish('PIPE_MTE1', 8); publish('PIPE_MTE1', 9)
                T.ascend_sync_inter_wait('PIPE_MTE2', 2)
                for zp in T.Unroll(z_slots - 1, explicit=True):
                    k2_p = k_off + ((lid + zp * walk) % 16) * 2
                    T.ascend_wait_flag('MTE1_MTE2', zp)
                    if active == M_MAX: T.copy(z_2d_c[k2_p, :, :], lhs_z_2d[zp, :, :], l2_cache_ctrl='NORMAL_LV')
                    else: T.copy(z_3d_c[k2_p, :, 0:active, :], lhs_z_3d[zp, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                    T.copy(sf[k2_p, :, :], as1_raw[zp, :, :], l2_cache_ctrl='NORMAL_LV')
                    T.ascend_set_flag('MTE2_MTE1', zp)

                T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1); T.ascend_wait_flag('MTE2_MTE1', 7)
                z_ahead = z_slots - 1
                for i2 in T.serial(32):
                    if i2 == 6: both('PIPE_FIX', 2); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                    if i2 == 13: T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                    k_loc = ((lid + (i2 % 16) * walk) % 16) * 2 + (i2 // 16); zslot = i2 % z_slots
                    if i2 + z_ahead < 32:
                        ni2 = i2 + z_ahead; k2_n = k_off + ((lid + (ni2 % 16) * walk) % 16) * 2 + (ni2 // 16); nslot = ni2 % z_slots
                        T.ascend_wait_flag('MTE1_MTE2', nslot)
                        if active == M_MAX: T.copy(z_2d_c[k2_n, :, :], lhs_z_2d[nslot, :, :], l2_cache_ctrl='NORMAL_LV')
                        else: T.copy(z_3d_c[k2_n, :, 0:active, :], lhs_z_3d[nslot, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(sf[k2_n, :, :], as1_raw[nslot, :, :], l2_cache_ctrl='NORMAL_LV')
                        T.ascend_set_flag('MTE2_MTE1', nslot)
                    if i2 == 30:
                        kb_last = k_off + ((lid + 15 * walk) % 16) * 2 + 1
                        T.ascend_wait_flag('MTE1_MTE2', 5); T.copy(b[n_base + xs0 * 224:n_base + xs0 * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[0, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 6)
                        T.ascend_wait_flag('MTE1_MTE2', 4); T.copy(b[n_base + xs1 * 224:n_base + xs1 * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[1, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 4)
                    T.ascend_wait_flag('MTE2_MTE1', zslot)
                    if i2 == 30: both('PIPE_FIX', 7); T.ascend_sync_inter_arrive('PIPE_FIX', 3)
                    if i2 == 31: T.ascend_sync_inter_wait('PIPE_FIX', 3); T.set_atomic('add', 'bfloat16')

                    for j in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag('M_MTE1', 2 + j)
                        T.copy(lhs_a_f8[zslot, 0:m_pad, j * 128:j * 128 + 128], a0[j, 0:m_pad, :128])
                        if zslot == 0:
                            if j == 0: T.copy(as1_j0[0][0:m_pad, :], as0[0, 0:m_pad, :2])
                            else: T.copy(as1_j1[0][0:m_pad, :], as0[1, 0:m_pad, :2])
                        elif zslot == 1:
                            if j == 0: T.copy(as1_j0[1][0:m_pad, :], as0[0, 0:m_pad, :2])
                            else: T.copy(as1_j1[1][0:m_pad, :], as0[1, 0:m_pad, :2])
                        else:
                            if j == 0: T.copy(as1_j0[2][0:m_pad, :], as0[0, 0:m_pad, :2])
                            else: T.copy(as1_j1[2][0:m_pad, :], as0[1, 0:m_pad, :2])
                        if j == 1: T.ascend_set_flag('MTE1_MTE2', zslot)
                        for side in T.Unroll(2, explicit=True):
                            xside = side ^ dom; step = i2 * 2 + side; bslot = (step + 2) % 4
                            if j == 0:
                                if i2 == 0 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                                elif i2 == 0 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 5)
                                elif i2 == 31 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                                elif i2 == 31 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 4)
                                else: both('PIPE_MTE1', 8 + bslot)
                            T.ascend_wait_flag('M_MTE1', side)
                            if bslot < 2: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[side, :224, :])
                            elif bslot == 2: T.copy(lhs_b2_f8[:224, j * 128:j * 128 + 128], b0[side, :224, :])
                            else: T.copy(lhs_b3_f8[:224, j * 128:j * 128 + 128], b0[side, :224, :])
                            if xside == 0: T.copy(bs1_view[0:224, k_loc * 4 + j * 2:k_loc * 4 + j * 2 + 2], bs0[side, :224, :])
                            else: T.copy(bs1_view[224:448, k_loc * 4 + j * 2:k_loc * 4 + j * 2 + 2], bs0[side, :224, :])
                            if j == 1:
                                if i2 == 29 and side == 0: T.ascend_set_flag('MTE1_MTE2', 5)
                                elif i2 == 29 and side == 1: T.ascend_set_flag('MTE1_MTE2', 4)
                                elif step + 4 < 62: publish('PIPE_MTE1', 8 + bslot)
                            fence('MTE1_M', side)
                            if i2 == 0 and j == 0 and side == 1: T.ascend_wait_flag('FIX_M', 2); T.ascend_wait_flag('FIX_M', 3)
                            T.gemm_blockscaled(a0[j, 0:m_pad, :128], b0[side, :224, :], acc[side, 0:m_pad, :224], transpose_B=True,
                                               SFA=as0[j, 0:m_pad, :2], SFB=bs0[side, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', side)
                            if side == 1: T.ascend_set_flag('M_MTE1', 2 + j)
                            if i2 == 31 and j == 1:
                                fence('M_FIX', side)
                                T.copy(acc[side, 0:active, :224], y[0:active, n_base + xside * 224:n_base + xside * 224 + 224], unit_flag_ctrl=0, l2_cache_ctrl='NORMAL_FV')
                    if i2 == 31: fence('FIX_S', 3); T.set_atomic_none()

                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('M_MTE1', slot)
                for slot in T.Unroll(z_slots, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)

            with T.Vector() as sid:
                T.assume(active >= 97); T.assume(active <= M_MAX)
                z0_f16_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (64, active, 128), 'float16')
                z1_f16_v = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                y_f16_v = T.view(y, (56, active, 128), dtype='float16')
                z_4_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, 4, active, 32), fp8)
                sf_vec = T.make_tensor_from_addr(T.address_of(sf[0, 0, 0]), (128, SF_ROWS * 16), 'int16')
                y_flat = T.view(y, (64, active * 112), dtype='bfloat16')
                wid = block * 2 + sid; T.ascend_set_flag('MTE3_V', 1)
                nb0_top = n_base + dom * 224 + sid * 112; nb1_top = n_base + (1 ^ dom) * 224 + sid * 112
                for prime in T.Unroll(4, explicit=True):
                    k0 = (prime // 2) + k_half * 16; na = group * 1024 + k_half * 512 + (prime % 2) * 256 + sid * 128
                    T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[prime, :, :], l2_cache_ctrl=l2_mode)
                    T.ascend_set_flag('MTE2_V', prime)

                for it in T.serial(64):
                    rslot = it % 4; T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', 1)
                    nz_t128_pad(raw, rslot, nz_a_2d, 0)
                    T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', 0); T.ascend_wait_flag('V_MTE2', rslot)
                    if it < 60:
                        ix = it + 4; is_w0 = ix < 32; is_w1a = (ix >= 32) & (ix < 48)
                        k_loc_ix = T.Select(is_w0, ix // 2, T.Select(is_w1a, 47 - ix, ix - 48))
                        p_ix = T.Select(is_w0, ix % 2, T.Select(is_w1a, 0, 1))
                        w0 = T.Select(is_w0, k_half, 1 ^ k_half); k0 = k_loc_ix + k_half * 16
                        na = group * 1024 + w0 * 512 + p_ix * 256 + sid * 128
                        T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[rslot, :, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_V', rslot)
                    else:
                        bh = it - 60; i2_b = 1 + (bh // 2); kb = k_off + ((lid + i2_b * walk) % 16) * 2
                        nb = T.Select(bh % 2 == 0, nb0_top, nb1_top)
                        T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_V', rslot)
                    if it == 44:
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE2', 6)
                        T.copy(z0_f16_v[out_core * 2 + sid, 0:active, :], ub_f16[1, 0:active, :], l2_cache_ctrl='NORMAL_FV')
                        T.ascend_set_flag('MTE2_V', 6)
                    if it == 48: T.ascend_wait_flag('MTE2_V', 6)
                    if it == 58:
                        T.ascend_wait_flag('V_MTE2', 5)
                        load_mid_p1_route(out_core, sid, ub_f16_2d, y_f16_v, z1_f16_v, active)
                        T.ascend_set_flag('MTE2_V', 5)
                    T.ascend_wait_flag('V_MTE3', 0); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 2)
                    T.copy(nz_a[:128, :], b1_bf[it % 2, sid * 128:sid * 128 + 128, :])
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 2 + sid * 16); T.ascend_set_flag('MTE3_V', 1)
                    if it == 52:
                        T.ascend_wait_flag('MTE3_V', 1); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1)
                        quantize_add_f16(ub_f16_2d, M_MAX, ub_f16_2d, 0, n8, 0, scale, 0, 0, 32, 259, True)
                        quantize_add_f16(ub_f16_2d, M_MAX, ub_f16_2d, 0, n8, 0, scale, 0, 32, n_pairs - 32, 259, True)
                        T.ascend_set_flag('V_MTE2', 5); fence('V_MTE3', 2)
                        T.copy(n8_z0[:, 0:active, :], z_4_v[out_core * 4 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[0, 0:m_pad * 2], sf_vec[out_core * 4 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_LV')
                        fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16); T.ascend_set_flag('MTE3_V', 1)

                T.ascend_wait_flag('MTE3_V', 1)
                for slot in T.Unroll(2, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                T.ascend_wait_flag('MTE2_V', 5); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                quantize_add_f16(ub_f16_2d, M_MAX, ub_f16_2d, 0, n8, 128, scale, 1, 0, 32, 259, True)
                quantize_add_f16(ub_f16_2d, M_MAX, ub_f16_2d, 0, n8, 128, scale, 1, 32, n_pairs - 32, 259, True)
                fence('V_MTE3', 2)
                T.copy(n8_z1[:, 0:active, :], z_4_v[out_core * 4 + 2 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                T.copy(scale[1, 0:m_pad * 2], sf_vec[out_core * 4 + 2 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_LV')
                fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)

                with T.SimdVF():
                    zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                    for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                T.ascend_set_flag('V_MTE3', 3)

                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                for ii_o in T.serial(15):
                    for ii_u in T.Unroll(4, explicit=True):
                        ii = ii_o * 4 + ii_u; step = ii + k_ahead
                        rslot = ii_u; bslot = ii_u; nz_s = ii_u % 2; v_ev = ii_u % 2
                        T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', nz_s + 1)
                        nz_t112_pad(rawbits, rslot, n8, nz_s * 904)
                        T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', v_ev)
                        if ii_o < 14:
                            T.ascend_wait_flag('V_MTE2', rslot); ix = step + 4; i2_x = ix // 2
                            kb = k_off + ((lid + (i2_x % 16) * walk) % 16) * 2 + (i2_x // 16)
                            nb = nb0_top if (ii_u % 2 == 0) else nb1_top
                            T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl=l2_mode)
                            T.ascend_set_flag('MTE2_V', rslot)
                        T.ascend_wait_flag('V_MTE3', v_ev); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                        if bslot < 2:
                            if nz_s == 0: T.copy(nz_b0[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                        elif bslot == 2:
                            if nz_s == 0: T.copy(nz_b0[:112, :], lhs_b2_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], lhs_b2_bf[sid * 112:sid * 112 + 112, :])
                        else:
                            if nz_s == 0: T.copy(nz_b0[:112, :], lhs_b3_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], lhs_b3_bf[sid * 112:sid * 112 + 112, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nz_s + 1)

                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)

                T.ascend_wait_flag('V_MTE3', 3)
                T.copy(ub_f[0:active * 112], y_flat[wid, 0:active * 112], l2_cache_ctrl='NORMAL_FV')
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 7 + sid * 16)

    return _compile_op(wv_fused, use_o3=False)


# --- Binary 3: Zero-Atomic Single-Kernel Multi-Tile 4-Stage Fused (M_MAX=256, O(1) 16MB workspace, 1 launch) ---
@lru_cache(None)
def _pure_four_long():
    M_MAX = 256; SF_ROWS = 32; half = 32; walk = 5; tail_aic = 2; early_bs_i = 24; x_prime = 2
    fp8 = 'float8_e4m3fn'; s2_aiv_steps = 64 - tail_aic
    T_dyn = T.dynamic('T_dyn')

    @T.prim_func
    def wv_fused(x: T.Tensor((T_dyn, 65536), 'bfloat16'), a: T.Tensor((16384, 4096), 'bfloat16'),
                 z: T.Tensor((64, 8, M_MAX, 32), fp8), sf: T.Tensor((64, 2 * SF_ROWS, 16), 'int16'),
                 b: T.Tensor((7168, 16384), fp8), bs: T.Tensor((256, 7168), 'int16'),
                 y: T.Tensor((T_dyn, 7168), 'bfloat16')):
        with T.Kernel(32) as block:
            T.assume(T_dyn >= 129)

            lhs = T.alloc_l1((3, M_MAX, 128), 'bfloat16'); T.annotate_layout({lhs: tilelang.layout.make_ascend_nz_layout(lhs)})
            raw = T.alloc_shared((2, 128, 128), 'bfloat16'); r8 = T.view(raw, (2, 128, 256), dtype=fp8); rawbits = T.view(raw, (2, 128, 256), dtype='uint8')
            nz = T.alloc_shared((2, 8, 129, 16), 'bfloat16'); n8 = T.view(nz, (2064, 32), dtype='uint8')
            nz_a_2d = T.view(nz, (2064, 16), dtype='bfloat16')
            ub = T.alloc_shared((M_MAX, 128), 'bfloat16'); payload = T.alloc_shared((4, M_MAX + 1, 32), fp8)
            scale = T.alloc_shared((2, M_MAX), 'int16'); sfrow = T.view(scale, (1, 2 * M_MAX), dtype='int16')
            b1 = T.alloc_l1((3, 256, 256), fp8); as1_raw = T.alloc_l1((3, 2 * SF_ROWS, 16), 'int16'); bs1 = T.alloc_l1((224, 256), 'int16')
            lc = T.alloc_l0c((2, M_MAX, 128), 'float32'); acc = T.view(lc, (M_MAX, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, M_MAX, 128), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (3, 256, 128), 'bfloat16', storage_scope=b1.scope())
            lhs_z_3d = T.make_tensor_from_addr(T.address_of(lhs[0, 0, 0]), (3, 8, M_MAX, 32), fp8, storage_scope=lhs.scope())
            lhs_z_2d = T.make_tensor_from_addr(T.address_of(lhs[0, 0, 0]), (3, 8 * M_MAX, 32), fp8, storage_scope=lhs.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(lhs[0, 0, 0]), (3, M_MAX, 256), fp8, storage_scope=lhs.scope())
            as1_j0 = [T.make_tensor_from_addr(T.address_of(as1_raw[s, 0, 0]), (M_MAX, 2), 'int16', storage_scope=as1_raw.scope()) for s in range(3)]
            as1_j1 = [T.make_tensor_from_addr(T.address_of(as1_raw[s, SF_ROWS, 0]), (M_MAX, 2), 'int16', storage_scope=as1_raw.scope()) for s in range(3)]
            nz_a0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_a1 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b1 = T.make_tensor_from_addr(T.address_of(nz[1, 0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            T.annotate_layout({
                b1: tilelang.layout.make_ascend_nz_layout(b1),
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
                nz_a0: tilelang.layout.make_ascend_compact_nz_layout(nz_a0),
                nz_a1: tilelang.layout.make_ascend_compact_nz_layout(nz_a1),
                nz_b0: tilelang.layout.make_ascend_compact_nz_layout(nz_b0),
                nz_b1: tilelang.layout.make_ascend_compact_nz_layout(nz_b1),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, M_MAX, 64), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 2, 128, 64), 'bfloat16', storage_scope=b0.scope())
            core = block; group = core // 4; n = core * 224
            n_tiles = (T_dyn + M_MAX - 1) // M_MAX

            with T.Cube():
                T.assume(T_dyn >= 129)
                z_2d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0, 0]), (64, 8 * M_MAX, 32), fp8)
                T.set_mmad_direction('n')
                for slot in T.Unroll(3, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1)
                T.ascend_set_flag('FIX_M', 0); T.ascend_set_flag('FIX_M', 1)

                for tile in T.serial(n_tiles):
                    row0 = tile * M_MAX
                    m_act = T.min(M_MAX, T_dyn - row0); m_pad = ((m_act + 15) // 16) * 16
                    T.assume(m_act >= 1); T.assume(m_act <= M_MAX)
                    z_pk_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0, 0]), (64, 8, m_pad, 32), fp8)

                    for slot in T.Unroll(3, explicit=True): publish('PIPE_MTE1', 4 + slot)
                    for px in T.Unroll(x_prime, explicit=True):
                        T.ascend_wait_flag('MTE1_MTE2', px)
                        T.copy(x[row0:row0 + m_act, group * 4096 + px * 128:group * 4096 + px * 128 + 128], lhs[px, 0:m_act, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_MTE1', px)

                    for wave in T.serial(2):
                        for i in T.serial(32):
                            step = wave * 32 + i; slot3 = step % 3
                            if (tile > 0) and (wave == 0) and (i == 20): T.ascend_sync_inter_wait('PIPE_FIX', 3)
                            if (wave == 1) and (i == 16): both('PIPE_MTE2', 3); T.ascend_sync_inter_arrive('PIPE_MTE2', 1)
                            if step + x_prime < 64:
                                ns = step + x_prime; nw = ns // 32; ni = ns % 32; nslot = ns % 3
                                nstart = (group + nw * 8) * 4096 + ni * 128
                                T.ascend_wait_flag('MTE1_MTE2', nslot)
                                T.copy(x[row0:row0 + m_act, nstart:nstart + 128], lhs[nslot, 0:m_act, :], l2_cache_ctrl='NOTALLOC_KEEP')
                                T.ascend_set_flag('MTE2_MTE1', nslot)
                            if (tile == 0) & (wave == 1) & (i == early_bs_i):
                                T.copy(bs[:, n:n + 224], bs1, transpose=True, l2_cache_ctrl='NOTALLOC_KEEP')
                                T.ascend_set_flag('MTE2_MTE1', 7)
                            T.ascend_wait_flag('MTE2_MTE1', slot3)
                            for h in T.Unroll(2, explicit=True):
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + slot3 + h * 16)
                                for d in T.Unroll(2, explicit=True):
                                    if h == 0:
                                        T.ascend_wait_flag('M_MTE1', d)
                                        T.copy(lhs[slot3, 0:m_pad, d * 64:d * 64 + 64], a0_bf[d, 0:m_pad, :])
                                    T.copy(b1_bf[slot3, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                    fence('MTE1_M', h * 2 + d)
                                    if i == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                    T.gemm(a0_bf[d, 0:m_pad, :], b0_bf[d, h, :, :], lc[h, 0:m_pad, :], transpose_B=True,
                                           clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=T.Select((i == 31) & (d == 1), 3, 2))
                                    if h == 1: T.ascend_set_flag('M_MTE1', d)
                                if h == 0: T.ascend_set_flag('MTE1_MTE2', slot3)
                                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + slot3 + h * 16)
                                if i == 31:
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                    if h == 0: T.copy(lc[0, 0:m_pad, :], ub[0:m_pad, :], sub_blockid=0, unit_flag_ctrl=3)
                                    else: T.copy(lc[1, 0:m_pad, :], ub[0:m_pad, :], sub_blockid=1, unit_flag_ctrl=3)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h)
                                    T.ascend_set_flag('FIX_M', h)

                    for slot in T.Unroll(3, explicit=True): publish('PIPE_MTE1', 8 + slot)
                    if tile == 0: T.ascend_wait_flag('MTE2_MTE1', 7)
                    T.ascend_sync_inter_wait('PIPE_MTE2', 1)

                    for zp in T.Unroll(3, explicit=True):
                        kz = (core + zp * walk) % half
                        T.ascend_wait_flag('MTE1_MTE2', zp)
                        if m_pad == M_MAX: T.copy(z_2d_c[kz, :, :], lhs_z_2d[zp, :, :], l2_cache_ctrl='NORMAL_FV')
                        else: T.copy(z_pk_c[kz, :, 0:m_pad, :], lhs_z_3d[zp, :, 0:m_pad, :], l2_cache_ctrl='NORMAL_FV')
                        T.copy(sf[kz, :, :], as1_raw[zp, :, :], l2_cache_ctrl='NORMAL_FV')
                        T.ascend_set_flag('MTE2_MTE1', zp)

                    for i2 in T.serial(64):
                        if i2 == 18: both('PIPE_MTE2', 2); T.ascend_sync_inter_arrive('PIPE_MTE2', 0)
                        if i2 == 29: T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                        if i2 + 3 < 64:
                            ni2 = i2 + 3
                            pk = (core + (ni2 % half) * walk) % half + (ni2 // half) * half
                            ns3 = ni2 % 3
                            T.ascend_wait_flag('MTE1_MTE2', ns3)
                            if m_pad == M_MAX: T.copy(z_2d_c[pk, :, :], lhs_z_2d[ns3, :, :], l2_cache_ctrl='NORMAL_FV')
                            else: T.copy(z_pk_c[pk, :, 0:m_pad, :], lhs_z_3d[ns3, :, 0:m_pad, :], l2_cache_ctrl='NORMAL_FV')
                            T.copy(sf[pk, :, :], as1_raw[ns3, :, :], l2_cache_ctrl='NORMAL_FV')
                            T.ascend_set_flag('MTE2_MTE1', ns3)
                        if (tile + 1 < n_tiles) and (i2 == 61): T.ascend_sync_inter_arrive('PIPE_MTE2', 3)
                        if (i2 >= s2_aiv_steps - 2) and (i2 <= 61):
                            targ = i2 + 2; bs_t = targ % 3
                            kb_t = (core + (targ % half) * walk) % half + half
                            T.ascend_wait_flag('MTE1_MTE2', 4 + bs_t)
                            if bs_t == 0: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1[0, :224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            elif bs_t == 1: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1[1, :224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            else: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1[2, :224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 4 + bs_t)
                        k2 = (core + (i2 % half) * walk) % half + (i2 // half) * half; s3 = i2 % 3
                        if i2 >= s2_aiv_steps: T.ascend_wait_flag('MTE2_MTE1', 4 + s3)
                        else: both('PIPE_MTE1', 8 + s3)
                        T.ascend_wait_flag('MTE2_MTE1', s3)
                        for j in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', j)
                            T.copy(lhs_a_f8[s3, 0:m_pad, j * 128:j * 128 + 128], a0[j, 0:m_pad, :])
                            T.copy(b1[s3, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                            if s3 == 0:
                                if j == 0: T.copy(as1_j0[0][0:m_pad, :], as0[0, 0:m_pad, :])
                                else: T.copy(as1_j1[0][0:m_pad, :], as0[1, 0:m_pad, :])
                            elif s3 == 1:
                                if j == 0: T.copy(as1_j0[1][0:m_pad, :], as0[0, 0:m_pad, :])
                                else: T.copy(as1_j1[1][0:m_pad, :], as0[1, 0:m_pad, :])
                            else:
                                if j == 0: T.copy(as1_j0[2][0:m_pad, :], as0[0, 0:m_pad, :])
                                else: T.copy(as1_j1[2][0:m_pad, :], as0[1, 0:m_pad, :])
                            T.copy(bs1[:, k2 * 4 + j * 2:k2 * 4 + j * 2 + 2], bs0[j, :224, :])
                            fence('MTE1_M', j)
                            if i2 == 0 and j == 0: T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1)
                            T.gemm_blockscaled(a0[j, 0:m_pad, :], b0[j, :224, :], acc[0:m_pad, :224], transpose_B=True,
                                               SFA=as0[j, 0:m_pad, :], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0),
                                               unit_flag_ctrl=T.Select((i2 == 63) & (j == 1), 3, 2))
                            T.ascend_set_flag('M_MTE1', j)
                        T.ascend_set_flag('MTE1_MTE2', s3)
                        if (i2 + 3 >= s2_aiv_steps) and (i2 + 3 < 64): T.ascend_set_flag('MTE1_MTE2', 4 + s3)
                        elif i2 + 3 < s2_aiv_steps: publish('PIPE_MTE1', 8 + s3)
                    if n_tiles == 1:
                        fix_split_y(lc, acc, y, row0, m_act, m_pad, n, core, M_MAX, 'NORMAL_FV')
                    else:
                        fix_split_y(lc, acc, y, row0, m_act, m_pad, n, core, M_MAX, 'NORMAL_LV')
                    T.ascend_set_flag('FIX_M', 0); T.ascend_set_flag('FIX_M', 1)
                T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1)
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)
                for slot in T.Unroll(3, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)

            with T.Vector() as sid:
                T.assume(T_dyn >= 129)
                sf_vec = T.make_tensor_from_addr(T.address_of(sf[0, 0, 0]), (128, SF_ROWS * 16), 'int16')
                for tile in T.serial(n_tiles):
                    row0 = tile * M_MAX
                    m_act = T.min(M_MAX, T_dyn - row0); m_pad = ((m_act + 15) // 16) * 16
                    T.assume(m_act >= 1); T.assume(m_act <= M_MAX)
                    z_4_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0, 0]), (128, 4, m_pad, 32), fp8)
                    for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    for hd in T.Unroll(2, explicit=True):
                        T.copy(a[core * 256 + sid * 128:core * 256 + sid * 128 + 128, hd * 128:hd * 128 + 128], raw[hd, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_V', hd)
                    for it in T.serial(64):
                        rs = it % 2
                        T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', rs + 1)
                        nz_t128_pad(raw, rs, nz_a_2d, rs * 1032)
                        T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', rs)
                        if it < 62:
                            T.ascend_wait_flag('V_MTE2', rs); nx = it + 2; nk = nx % 32
                            T.copy(a[(core + (nx // 32) * 32) * 256 + sid * 128:(core + (nx // 32) * 32) * 256 + sid * 128 + 128, nk * 128:nk * 128 + 128], raw[rs, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_V', rs)
                        else:
                            T.ascend_wait_flag('V_MTE2', rs); bh = it - 62
                            kk = (core + bh * walk) % half; nn = core * 224 + sid * 112
                            T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_V', rs)
                        T.ascend_wait_flag('V_MTE3', rs); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 3)
                        if rs == 0: T.copy(nz_a0[:128, :], b1_bf[it % 3, sid * 128:sid * 128 + 128, :])
                        else: T.copy(nz_a1[:128, :], b1_bf[it % 3, sid * 128:sid * 128 + 128, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 3 + sid * 16); T.ascend_set_flag('MTE3_V', rs + 1)
                        if it == 38:
                            T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); quantize_pair_slice(ub, payload, scale, 0, m_pad // 2, M_MAX + 1)
                            fence('V_MTE3', 0)
                            T.copy(payload[:, 0:m_pad, :], z_4_v[core * 2 + sid, :, 0:m_pad, :], l2_cache_ctrl='NORMAL_FV')
                            T.copy(sfrow[0, 0:m_pad * 2], sf_vec[core * 2 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_FV')
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16); fence('MTE3_V', 0); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    for slot in T.Unroll(3, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                    for ii in T.serial(s2_aiv_steps):
                        rs = ii % 2
                        T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', rs + 1)
                        nz_t112_pad(rawbits, rs, n8, rs * 1032)
                        T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', rs)
                        if ii < s2_aiv_steps - 2:
                            T.ascend_wait_flag('V_MTE2', rs); nx = ii + 2
                            kk = (core + (nx % half) * walk) % half + (nx // half) * half; nn = core * 224 + sid * 112
                            T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', rs)
                        T.ascend_wait_flag('V_MTE3', rs); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + ii % 3)
                        if rs == 0: T.copy(nz_b0[:112, :], b1_bf[ii % 3, sid * 112:sid * 112 + 112, :])
                        else: T.copy(nz_b1[:112, :], b1_bf[ii % 3, sid * 112:sid * 112 + 112, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + ii % 3 + sid * 16); T.ascend_set_flag('MTE3_V', rs + 1)
                        if ii == 6:
                            T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); quantize_pair_slice(ub, payload, scale, 0, m_pad // 2, M_MAX + 1)
                            fence('V_MTE3', 0)
                            T.copy(payload[:, 0:m_pad, :], z_4_v[(core + 32) * 2 + sid, :, 0:m_pad, :], l2_cache_ctrl='NORMAL_FV')
                            T.copy(sfrow[0, 0:m_pad * 2], sf_vec[(core + 32) * 2 + sid, 0:m_pad * 2], l2_cache_ctrl='NORMAL_FV')
                            fence('MTE3_V', 0); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)
                    for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('V_MTE2', slot); T.ascend_wait_flag('MTE3_V', slot + 1)

    return _compile_op(wv_fused, use_o3=False)


# --- Binaries 4 & 5: Zero-Atomic Single-Kernel Super-Block Drain (M_MAX=160 for {160, 257..320}; M_MAX=192 for {192, 192-opt >=321}) ---
@lru_cache(None)
def _pure_drain_long(M_MAX=192):
    SF_ROWS = 32; s = 1; raw_slots = 2; x_prime = 1
    b1_slots = 2; s2_b_slots = 3; s2_nz_slots = 2; z_ahead = 3; tail_aic = 3
    walk1 = 7 if M_MAX == 192 else 5; walk2 = 5
    fp8, l2_mode = 'float8_e4m3fn', 'NOTALLOC_KEEP'
    min_t = 129 if M_MAX == 160 else 161
    T_dyn = T.dynamic('T_dyn')

    def map_k2(core, ni2, sb_tiles):
        return T.Select(sb_tiles == 2, (core + ni2 * walk2) % 64, ((core + (ni2 % 32) * walk1) % 32) * 2 + (ni2 // 32))

    @T.prim_func
    def wv_fused(x: T.Tensor((T_dyn, 65536), 'bfloat16'), a: T.Tensor((16384, 4096), 'bfloat16'),
                 z: T.Tensor((2, 64, 8, M_MAX, 32), fp8), sf: T.Tensor((2, 64, 2 * SF_ROWS, 16), 'int16'),
                 b: T.Tensor((7168, 16384), fp8), bs: T.Tensor((256, 7168), 'int16'),
                 y: T.Tensor((T_dyn, 7168), 'bfloat16')):
        with T.Kernel(32) as block:
            T.assume(T_dyn >= min_t)

            l1_pool = T.alloc_l1((6, 256, 128), 'bfloat16')
            b1 = T.alloc_l1((b1_slots, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            raw = T.alloc_shared((raw_slots, 128, 128), 'bfloat16'); r8 = T.view(raw, (raw_slots, 128, 256), dtype=fp8); rawbits = T.view(raw, (raw_slots, 128, 256), dtype='uint8')
            nz = T.alloc_shared((8, 129, 16), 'bfloat16'); n8 = T.view(nz, (1032, 32), dtype='uint8'); nz_a_2d = T.view(nz, (1032, 16), dtype='bfloat16')
            ub_acc0 = T.alloc_shared((M_MAX, 128), 'float16'); ub_acc1 = T.alloc_shared((M_MAX, 128), 'float16'); ub_tmp = T.alloc_shared((M_MAX, 128), 'float16')
            ub_acc0_bf = T.view(ub_acc0, (M_MAX, 128), dtype='bfloat16'); ub_acc1_bf = T.view(ub_acc1, (M_MAX, 128), dtype='bfloat16'); ub_tmp_bf = T.view(ub_tmp, (M_MAX, 128), dtype='bfloat16')
            n8_alt = T.view(ub_acc0, (M_MAX * 8, 32), dtype='uint8'); payload_v = T.view(ub_tmp, (1, M_MAX * 8, 32), dtype=fp8)
            scale = T.alloc_shared((2, M_MAX), 'int16'); sfrow = T.view(scale, (1, 2 * M_MAX), dtype='int16')
            lc = T.alloc_l0c((2, M_MAX, 128), 'float32'); acc = T.view(lc, (M_MAX, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, M_MAX, 128), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            lhs = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (8, M_MAX, 128), 'bfloat16', storage_scope=l1_pool.scope())
            bs1 = T.make_tensor_from_addr(T.address_of(l1_pool[0, 0, 0]), (224, 256), 'int16', storage_scope=l1_pool.scope())
            as1_raw = T.make_tensor_from_addr(T.address_of(l1_pool[1, 200, 0]), (3, 2 * SF_ROWS, 16), 'int16', storage_scope=l1_pool.scope())
            as1_j0 = [T.make_tensor_from_addr(T.address_of(l1_pool[1, 200 + sl * 8, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope()) for sl in range(3)]
            as1_j1 = [T.make_tensor_from_addr(T.address_of(l1_pool[1, 200 + sl * 8 + 4, 0]), (M_MAX, 2), 'int16', storage_scope=l1_pool.scope()) for sl in range(3)]
            b1_ex_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 256), fp8, storage_scope=l1_pool.scope())
            b1_ex_bf = T.make_tensor_from_addr(T.address_of(l1_pool[2, 0, 0]), (256, 128), 'bfloat16', storage_scope=l1_pool.scope())
            lhs_z_3d = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (3, 8, M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_z_2d = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (3, 8 * M_MAX, 32), fp8, storage_scope=l1_pool.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(l1_pool[3, 0, 0]), (3, M_MAX, 256), fp8, storage_scope=l1_pool.scope())
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (b1_slots, 256, 128), 'bfloat16', storage_scope=b1.scope())
            nz_a = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0]), (129, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b0 = T.make_tensor_from_addr(T.address_of(nz[0, 0, 0]), (113, 128), 'bfloat16', storage_scope=nz.scope())
            nz_b1 = T.make_tensor_from_addr(T.address_of(ub_acc0[0, 0]), (113, 128), 'bfloat16', storage_scope=ub_acc0.scope())
            T.annotate_layout({
                lhs: tilelang.layout.make_ascend_nz_layout(lhs),
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                b1_ex_f8: tilelang.layout.make_ascend_nz_layout(b1_ex_f8),
                b1_ex_bf: tilelang.layout.make_ascend_nz_layout(b1_ex_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
                nz_a: tilelang.layout.make_ascend_compact_nz_layout(nz_a),
                nz_b0: tilelang.layout.make_ascend_compact_nz_layout(nz_b0),
                nz_b1: tilelang.layout.make_ascend_compact_nz_layout(nz_b1),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, M_MAX, 64), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 2, 128, 64), 'bfloat16', storage_scope=b0.scope())
            pv_z = T.make_tensor_from_addr(T.address_of(ub_tmp[0, 0]), (4, M_MAX + 1, 32), fp8, storage_scope=ub_tmp.scope())

            core = block; group = core // 2; n = core * 224
            kc_off = (core % 2) * 2; kc0_act = kc_off; kc1_act = (1 + kc_off) % 4
            n_tiles_tot = (T_dyn + M_MAX - 1) // M_MAX
            n_super = (n_tiles_tot + 1) // 2
            rem0 = 8 - x_prime - 2 * s

            with T.Cube():
                T.assume(T_dyn >= min_t)
                z_2d_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0, 0, 0]), (2, 64, 8 * M_MAX, 32), fp8)
                T.set_mmad_direction('n')
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1)
                T.ascend_set_flag('FIX_M', 0); T.ascend_set_flag('FIX_M', 1)
                for sb in T.serial(n_super):
                    sb_tiles = T.min(2, n_tiles_tot - sb * 2)
                    row0 = sb * (2 * M_MAX)
                    m_act0 = T.min(M_MAX, T_dyn - row0); m_pad0 = ((m_act0 + 15) // 16) * 16
                    row1 = row0 + M_MAX
                    m_act1 = T.max(1, T.min(M_MAX, T_dyn - row1)); m_pad1 = ((m_act1 + 15) // 16) * 16
                    T.assume(sb_tiles >= 1); T.assume(sb_tiles <= 2)
                    T.assume(m_act0 >= 1); T.assume(m_act0 <= M_MAX)
                    T.assume(m_act1 >= 1); T.assume(m_act1 <= M_MAX)
                    k0 = map_k2(core, 0, sb_tiles)
                    s2_steps = sb_tiles * 64; s2_aiv_steps = s2_steps - tail_aic
                    bar1_step = T.Select(sb_tiles == 2, 88, 60)

                    for slot in T.Unroll(8, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                    for slot in T.Unroll(b1_slots, explicit=True): publish('PIPE_MTE1', 4 + slot)
                    for px in T.Unroll(x_prime, explicit=True):
                        T.ascend_wait_flag('MTE1_MTE2', px); pk0 = kc0_act * 8 + px
                        T.copy(x[row0:row0 + m_act0, group * 4096 + pk0 * 128:group * 4096 + pk0 * 128 + 128], lhs[px, 0:m_act0, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_MTE1', px)

                    for pass_idx in T.Unroll(2, explicit=True):
                        for i in T.serial(s):
                            step = pass_idx * s + i; nk = x_prime + step
                            if nk < 8:
                                T.ascend_wait_flag('MTE1_MTE2', nk); pk_n = kc0_act * 8 + nk
                                T.copy(x[row0:row0 + m_act0, group * 4096 + pk_n * 128:group * 4096 + pk_n * 128 + 128], lhs[nk, 0:m_act0, :], l2_cache_ctrl=l2_mode)
                                T.ascend_set_flag('MTE2_MTE1', nk)
                            if pass_idx == 0: T.ascend_wait_flag('MTE2_MTE1', i)
                            for h in T.Unroll(2, explicit=True):
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                for d in T.Unroll(2, explicit=True):
                                    if h == 0:
                                        T.ascend_wait_flag('M_MTE1', d)
                                        T.copy(lhs[i, 0:m_pad0, d * 64:d * 64 + 64], a0_bf[d, 0:m_pad0, :])
                                    T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                    fence('MTE1_M', h * 2 + d)
                                    if i == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                    T.gemm(a0_bf[d, 0:m_pad0, :], b0_bf[d, h, :, :], lc[h, 0:m_pad0, :], transpose_B=True,
                                           clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=T.Select((i == s - 1) & (d == 1), 3, 2))
                                    if h == 1: T.ascend_set_flag('M_MTE1', d)
                                if pass_idx == 1 and h == 0: T.ascend_set_flag('MTE1_MTE2', i)
                                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                if i == s - 1:
                                    if pass_idx == 0:
                                        if h == 0: T.copy(lc[0, 0:m_pad0, :], ub_acc0[0:m_pad0, :], sub_blockid=0, unit_flag_ctrl=3)
                                        else: T.copy(lc[1, 0:m_pad0, :], ub_acc0[0:m_pad0, :], sub_blockid=1, unit_flag_ctrl=3)
                                    else:
                                        if h == 0: T.copy(lc[0, 0:m_pad0, :], ub_acc1[0:m_pad0, :], sub_blockid=0, unit_flag_ctrl=3)
                                        else: T.copy(lc[1, 0:m_pad0, :], ub_acc1[0:m_pad0, :], sub_blockid=1, unit_flag_ctrl=3)
                                    T.ascend_set_flag('FIX_M', h)

                    for pass_idx in T.Unroll(2, explicit=True):
                        for j in T.serial(8 - s):
                            i = s + j; step = (2 * s if pass_idx == 0 else 8 + s) + j
                            if pass_idx == 0:
                                if j < rem0:
                                    nk = x_prime + 2 * s + j; pk_n = kc0_act * 8 + nk; T.ascend_wait_flag('MTE1_MTE2', nk)
                                    T.copy(x[row0:row0 + m_act0, group * 4096 + pk_n * 128:group * 4096 + pk_n * 128 + 128], lhs[nk, 0:m_act0, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', nk)
                                elif j - rem0 < s:
                                    sl = j - rem0; nk1 = kc1_act * 8 + sl; T.ascend_wait_flag('MTE1_MTE2', sl)
                                    T.copy(x[row0:row0 + m_act0, group * 4096 + nk1 * 128:group * 4096 + nk1 * 128 + 128], lhs[sl, 0:m_act0, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', sl)
                                T.ascend_wait_flag('MTE2_MTE1', i)
                            for h in T.Unroll(2, explicit=True):
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                for d in T.Unroll(2, explicit=True):
                                    if h == 0:
                                        T.ascend_wait_flag('M_MTE1', d)
                                        T.copy(lhs[i, 0:m_pad0, d * 64:d * 64 + 64], a0_bf[d, 0:m_pad0, :])
                                    T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                    fence('MTE1_M', h * 2 + d)
                                    if j == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                    T.gemm(a0_bf[d, 0:m_pad0, :], b0_bf[d, h, :, :], lc[h, 0:m_pad0, :], transpose_B=True,
                                           clear_accum=(j == 0) & (d == 0), unit_flag_ctrl=T.Select((j == 7 - s) & (d == 1), 3, 2))
                                    if h == 1: T.ascend_set_flag('M_MTE1', d)
                                if pass_idx == 1 and h == 0:
                                    fence('MTE1_MTE2', i); nk1 = kc1_act * 8 + i
                                    T.copy(x[row0:row0 + m_act0, group * 4096 + nk1 * 128:group * 4096 + nk1 * 128 + 128], lhs[i, 0:m_act0, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', i)
                                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                if j == 7 - s:
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                    if h == 0: T.copy(lc[0, 0:m_pad0, :], ub_tmp[0:m_pad0, :], sub_blockid=0, unit_flag_ctrl=3)
                                    else: T.copy(lc[1, 0:m_pad0, :], ub_tmp[0:m_pad0, :], sub_blockid=1, unit_flag_ctrl=3)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h); T.ascend_set_flag('FIX_M', h)

                    n_chunks = sb_tiles * 4
                    for ch_off in T.serial(n_chunks - 1):
                        ch = 1 + ch_off; tile = ch // 4; kc = ch % 4
                        for pass_idx in T.Unroll(2, explicit=True):
                            for i in T.serial(8):
                                step = tile * 64 + kc * 16 + pass_idx * 8 + i
                                if (sb > 0) and (step == 32): T.ascend_sync_inter_wait('PIPE_FIX', 3)
                                if pass_idx == 0: T.ascend_wait_flag('MTE2_MTE1', i)
                                elif step == bar1_step: both('PIPE_FIX', 3); T.ascend_sync_inter_arrive('PIPE_FIX', 1)
                                for h in T.Unroll(2, explicit=True):
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                    for d in T.Unroll(2, explicit=True):
                                        if h == 0:
                                            T.ascend_wait_flag('M_MTE1', d)
                                            if tile == 0: T.copy(lhs[i, 0:m_pad0, d * 64:d * 64 + 64], a0_bf[d, 0:m_pad0, :])
                                            else: T.copy(lhs[i, 0:m_pad1, d * 64:d * 64 + 64], a0_bf[d, 0:m_pad1, :])
                                        T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                        fence('MTE1_M', h * 2 + d)
                                        if i == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                        uf1 = T.Select((i == 7) & (d == 1), 3, 2)
                                        if tile == 0: T.gemm(a0_bf[d, 0:m_pad0, :], b0_bf[d, h, :, :], lc[h, 0:m_pad0, :], transpose_B=True, clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=uf1)
                                        else: T.gemm(a0_bf[d, 0:m_pad1, :], b0_bf[d, h, :, :], lc[h, 0:m_pad1, :], transpose_B=True, clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=uf1)
                                        if h == 1: T.ascend_set_flag('M_MTE1', d)
                                    if pass_idx == 1 and h == 0:
                                        if ch < n_chunks - 1:
                                            fence('MTE1_MTE2', i); ntile = (ch + 1) // 4; nk = (((ch + 1) % 4 + kc_off) % 4) * 8 + i
                                            if ntile == 0: T.copy(x[row0:row0 + m_act0, group * 4096 + nk * 128:group * 4096 + nk * 128 + 128], lhs[i, 0:m_act0, :], l2_cache_ctrl=l2_mode)
                                            else: T.copy(x[row1:row1 + m_act1, group * 4096 + nk * 128:group * 4096 + nk * 128 + 128], lhs[i, 0:m_act1, :], l2_cache_ctrl=l2_mode)
                                            T.ascend_set_flag('MTE2_MTE1', i)
                                        else:
                                            T.ascend_set_flag('MTE1_MTE2', i)
                                            if i == 3:
                                                for sl2 in T.Unroll(4, explicit=True): T.ascend_wait_flag('MTE1_MTE2', sl2)
                                                T.copy(bs[:, n:n + 224], bs1, transpose=True, l2_cache_ctrl=l2_mode)
                                                T.ascend_set_flag('MTE2_MTE1', 7)
                                            z0_i = T.Select(sb_tiles == 2, 4, 5)
                                            if i == z0_i:
                                                T.ascend_wait_flag('MTE1_MTE2', 4); T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                                                if m_pad0 == M_MAX: T.copy(z_2d_c[0, k0, :, :], lhs_z_2d[0, :, :], l2_cache_ctrl='NORMAL_LV')
                                                else: T.copy(z[0, k0, :, 0:m_pad0, :], lhs_z_3d[0, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                                T.copy(sf[0, k0, :, :], as1_raw[0, :, :], l2_cache_ctrl='NORMAL_LV')
                                                T.ascend_set_flag('MTE2_MTE1', 4)
                                            if i == z0_i + 1:
                                                k1 = map_k2(core, 1, sb_tiles); T.ascend_wait_flag('MTE1_MTE2', 5)
                                                if m_pad0 == M_MAX: T.copy(z_2d_c[0, k1, :, :], lhs_z_2d[1, :, :], l2_cache_ctrl='NORMAL_LV')
                                                else: T.copy(z[0, k1, :, 0:m_pad0, :], lhs_z_3d[1, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                                T.copy(sf[0, k1, :, :], as1_raw[1, :, :], l2_cache_ctrl='NORMAL_LV')
                                                T.ascend_set_flag('MTE2_MTE1', 5)
                                            if i == z0_i + 2:
                                                k2_2 = map_k2(core, 2, sb_tiles); T.ascend_wait_flag('MTE1_MTE2', 6)
                                                if sb_tiles == 1: T.ascend_wait_flag('MTE1_MTE2', 7)
                                                if m_pad0 == M_MAX: T.copy(z_2d_c[0, k2_2, :, :], lhs_z_2d[2, :, :], l2_cache_ctrl='NORMAL_LV')
                                                else: T.copy(z[0, k2_2, :, 0:m_pad0, :], lhs_z_3d[2, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                                T.copy(sf[0, k2_2, :, :], as1_raw[2, :, :], l2_cache_ctrl='NORMAL_LV')
                                                T.ascend_set_flag('MTE2_MTE1', 6)
                                            if (sb_tiles == 2) & (i == 7): T.ascend_wait_flag('MTE1_MTE2', 7)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                    if i == 7:
                                        if kc == 0:
                                            if pass_idx == 0:
                                                if h == 0: T.copy(lc[0, 0:m_pad1, :], ub_acc0[0:m_pad1, :], sub_blockid=0, unit_flag_ctrl=3)
                                                else: T.copy(lc[1, 0:m_pad1, :], ub_acc0[0:m_pad1, :], sub_blockid=1, unit_flag_ctrl=3)
                                            else:
                                                if h == 0: T.copy(lc[0, 0:m_pad1, :], ub_acc1[0:m_pad1, :], sub_blockid=0, unit_flag_ctrl=3)
                                                else: T.copy(lc[1, 0:m_pad1, :], ub_acc1[0:m_pad1, :], sub_blockid=1, unit_flag_ctrl=3)
                                        else:
                                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                            if tile == 0:
                                                if h == 0: T.copy(lc[0, 0:m_pad0, :], ub_tmp[0:m_pad0, :], sub_blockid=0, unit_flag_ctrl=3)
                                                else: T.copy(lc[1, 0:m_pad0, :], ub_tmp[0:m_pad0, :], sub_blockid=1, unit_flag_ctrl=3)
                                            else:
                                                if h == 0: T.copy(lc[0, 0:m_pad1, :], ub_tmp[0:m_pad1, :], sub_blockid=0, unit_flag_ctrl=3)
                                                else: T.copy(lc[1, 0:m_pad1, :], ub_tmp[0:m_pad1, :], sub_blockid=1, unit_flag_ctrl=3)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h)
                                        T.ascend_set_flag('FIX_M', h)

                    for slot in T.Unroll(s2_b_slots, explicit=True): publish('PIPE_MTE1', 8 + slot)
                    T.ascend_wait_flag('MTE2_MTE1', 7)

                    for tile in T.serial(sb_tiles):
                        for i2 in T.serial(64):
                            s2 = tile * 64 + i2
                            if (tile == 0) & (i2 == 10): both('PIPE_FIX', 2); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                            if (tile == 0) & (i2 == T.Select(sb_tiles == 2, 60, 28)): T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                            if s2 + z_ahead < s2_steps:
                                ns = s2 + z_ahead; nt = ns // 64; pk = map_k2(core, ns % 64, sb_tiles); ns3 = ns % 3
                                T.ascend_wait_flag('MTE1_MTE2', 4 + ns3)
                                if nt == 0:
                                    if m_pad0 == M_MAX: T.copy(z_2d_c[0, pk, :, :], lhs_z_2d[ns3, :, :], l2_cache_ctrl='NORMAL_LV')
                                    else: T.copy(z[0, pk, :, 0:m_pad0, :], lhs_z_3d[ns3, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                else:
                                    if m_pad1 == M_MAX: T.copy(z_2d_c[1, pk, :, :], lhs_z_2d[ns3, :, :], l2_cache_ctrl='NORMAL_LV')
                                    else: T.copy(z[1, pk, :, 0:m_pad1, :], lhs_z_3d[ns3, :, 0:m_pad1, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sf[nt, pk, :, :], as1_raw[ns3, :, :], l2_cache_ctrl='NORMAL_LV')
                                T.ascend_set_flag('MTE2_MTE1', 4 + ns3)
                            if (sb + 1 < n_super) and (s2 == s2_steps - 2): T.ascend_sync_inter_arrive('PIPE_MTE2', 3)
                            if (s2 >= s2_aiv_steps - 2) & (s2 <= s2_steps - 3):
                                targ = s2 + 2; bs_t = targ % 3; kb_t = map_k2(core, targ % 64, sb_tiles)
                                T.ascend_wait_flag('MTE1_MTE2', bs_t)
                                if bs_t == 0: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1[0, :224, :], l2_cache_ctrl=l2_mode)
                                elif bs_t == 1: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1[1, :224, :], l2_cache_ctrl=l2_mode)
                                else: T.copy(b[n:n + 224, kb_t * 256:kb_t * 256 + 256], b1_ex_f8[:224, :], l2_cache_ctrl=l2_mode)
                                T.ascend_set_flag('MTE2_MTE1', bs_t)

                            bslot = s2 % s2_b_slots; s3 = s2 % 3
                            if s2 >= s2_aiv_steps: T.ascend_wait_flag('MTE2_MTE1', bslot)
                            else: both('PIPE_MTE1', 8 + bslot)
                            T.ascend_wait_flag('MTE2_MTE1', 4 + s3)
                            for j in T.Unroll(2, explicit=True):
                                T.ascend_wait_flag('M_MTE1', j)
                                if bslot == 2: T.copy(b1_ex_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                                else: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                                if sb_tiles == 2:
                                    k2_2t = (core + i2 * walk2) % 64
                                    T.copy(bs1[:, k2_2t * 4 + j * 2:k2_2t * 4 + j * 2 + 2], bs0[j, :224, :])
                                else:
                                    k2_1t = ((core + (i2 % 32) * walk1) % 32) * 2 + (i2 // 32)
                                    T.copy(bs1[:, k2_1t * 4 + j * 2:k2_1t * 4 + j * 2 + 2], bs0[j, :224, :])
                                if tile == 0: T.copy(lhs_a_f8[s3, 0:m_pad0, j * 128:j * 128 + 128], a0[j, 0:m_pad0, :])
                                else: T.copy(lhs_a_f8[s3, 0:m_pad1, j * 128:j * 128 + 128], a0[j, 0:m_pad1, :])
                                if s3 == 0:
                                    if j == 0: T.copy(as1_j0[0][:, :], as0[0, :, :])
                                    else: T.copy(as1_j1[0][:, :], as0[1, :, :])
                                elif s3 == 1:
                                    if j == 0: T.copy(as1_j0[1][:, :], as0[0, :, :])
                                    else: T.copy(as1_j1[1][:, :], as0[1, :, :])
                                else:
                                    if j == 0: T.copy(as1_j0[2][:, :], as0[0, :, :])
                                    else: T.copy(as1_j1[2][:, :], as0[1, :, :])
                                fence('MTE1_M', j)
                                if (s2 == 0) and (j == 0): T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1)
                                if (sb_tiles == 2) & (tile == 1) & (i2 == 0) & (j == 0): T.ascend_wait_flag('FIX_M', 2)
                                uf = T.Select((i2 == 63) & (j == 1), 3, 2)
                                if tile == 0:
                                    T.gemm_blockscaled(a0[j, 0:m_pad0, :], b0[j, :224, :], acc[0:m_pad0, :224], transpose_B=True,
                                                       SFA=as0[j, 0:m_pad0, :], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=uf)
                                else:
                                    T.gemm_blockscaled(a0[j, 0:m_pad1, :], b0[j, :224, :], acc[0:m_pad1, :224], transpose_B=True,
                                                       SFA=as0[j, 0:m_pad1, :], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=uf)
                                T.ascend_set_flag('M_MTE1', j)
                            T.ascend_set_flag('MTE1_MTE2', 4 + s3)
                            if (s2 + 3 >= s2_aiv_steps) & (s2 + 3 < s2_steps): T.ascend_set_flag('MTE1_MTE2', bslot)
                            elif s2 + 3 < s2_aiv_steps: publish('PIPE_MTE1', 8 + bslot)
                        if (sb_tiles == 2) & (tile == 0):
                            T.copy(lc[0, 0:M_MAX, :], ub_tmp_bf[0:M_MAX, :], sub_blockid=0, unit_flag_ctrl=3); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 12)
                            T.copy(lc[1, 0:M_MAX, :96], ub_tmp_bf[0:M_MAX, :96], sub_blockid=1, unit_flag_ctrl=3); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 28)
                            T.ascend_set_flag('FIX_M', 2)
                        else:
                            if sb_tiles == 1:
                                if m_pad0 == M_MAX: fix_split_y_full(lc, acc, y, row0, m_act0, n, core, M_MAX, 'NORMAL_FV')
                                else: T.copy(acc[0:m_act0, :224], y[row0:row0 + m_act0, n:n + 224], unit_flag_ctrl=3, l2_cache_ctrl='NORMAL_FV')
                            else:
                                if m_pad1 == M_MAX: fix_split_y_full(lc, acc, y, row1, m_act1, n, core, M_MAX, 'NORMAL_LV')
                                else: T.copy(acc[0:m_act1, :224], y[row1:row1 + m_act1, n:n + 224], unit_flag_ctrl=3, l2_cache_ctrl='NORMAL_LV')
                            T.ascend_set_flag('FIX_M', 0); T.ascend_set_flag('FIX_M', 1)
                    for slot in T.Unroll(3, explicit=True): T.ascend_wait_flag('MTE1_MTE2', 4 + slot)
                T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1)
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)

            with T.Vector() as sid:
                T.assume(T_dyn >= min_t)
                z_4_v = T.make_tensor_from_addr(T.address_of(z[0, 0, 0, 0, 0]), (2, 128, 4, M_MAX, 32), fp8)
                sf_vec = T.make_tensor_from_addr(T.address_of(sf[0, 0, 0, 0]), (2, 128, SF_ROWS * 16), 'int16')
                for sb in T.serial(n_super):
                    sb_tiles = T.min(2, n_tiles_tot - sb * 2)
                    row0 = sb * (2 * M_MAX)
                    m_act0 = T.min(M_MAX, T_dyn - row0); m_pad0 = ((m_act0 + 15) // 16) * 16
                    row1 = row0 + M_MAX
                    m_act1 = T.max(1, T.min(M_MAX, T_dyn - row1)); m_pad1 = ((m_act1 + 15) // 16) * 16
                    T.assume(sb_tiles >= 1); T.assume(sb_tiles <= 2)
                    T.assume(m_act0 >= 1); T.assume(m_act0 <= M_MAX)
                    T.assume(m_act1 >= 1); T.assume(m_act1 <= M_MAX)
                    s1_steps = sb_tiles * 64; s2_steps = sb_tiles * 64; s2_aiv_steps = s2_steps - tail_aic
                    half_m0 = m_pad0 // 2; qtr_m0 = m_pad0 // 4
                    half_m1 = m_pad1 // 2; qtr_m1 = m_pad1 // 4

                    T.ascend_set_flag('MTE3_V', 1)
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    for hd in T.Unroll(raw_slots, explicit=True):
                        pnt = T.Select(hd < s, 0, T.Select(hd < 2 * s, 1, 0)); pk = kc0_act * 8 + T.Select(hd < s, hd, hd - s)
                        na = core * 512 + pnt * 256 + sid * 128
                        T.copy(a[na:na + 128, pk * 128:pk * 128 + 128], raw[hd, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', hd)

                    for it in T.serial(s1_steps):
                        rs = it % raw_slots
                        T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', 1)
                        nz_t128_pad(raw, rs, nz_a_2d, 0)
                        T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', 0); T.ascend_wait_flag('V_MTE2', rs)
                        if it < s1_steps - raw_slots:
                            nx = it + raw_slots; loc = nx % 64; nkc_a = (loc // 16 + kc_off) % 4
                            nnt_0 = T.Select(nx < s, 0, T.Select(nx < 2 * s, 1, T.Select(nx < 8 + s, 0, 1)))
                            nk_0 = kc0_act * 8 + T.Select(nx < s, nx, T.Select(nx < 2 * s, nx - s, T.Select(nx < 8 + s, nx - s, nx - 8)))
                            nnt = T.Select(nx < 16, nnt_0, (loc % 16) // 8); nk = T.Select(nx < 16, nk_0, nkc_a * 8 + (loc % 8))
                            na = core * 512 + nnt * 256 + sid * 128
                            T.copy(a[na:na + 128, nk * 128:nk * 128 + 128], raw[rs, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                        else:
                            bh = it - (s1_steps - raw_slots); kk = map_k2(core, bh, sb_tiles); nn = core * 224 + sid * 112
                            T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                        T.ascend_wait_flag('V_MTE3', 0); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % b1_slots)
                        T.copy(nz_a[:128, :], b1_bf[it % b1_slots, sid * 128:sid * 128 + 128, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % b1_slots + sid * 16); T.ascend_set_flag('MTE3_V', 1)

                        if it == 9 + s: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0, ub_tmp, 0, half_m0, 'float16')
                        if it == 11 + s: add_f16_slice(ub_acc0, ub_acc0, ub_tmp, half_m0, half_m0, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                        if it == 17: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1, ub_tmp, 0, half_m0, 'float16')
                        if it == 19: add_f16_slice(ub_acc1, ub_acc1, ub_tmp, half_m0, half_m0, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)

                        loc_it = it % 64; ti_it = it // 64
                        hm_it = T.Select(ti_it == 0, half_m0, half_m1); qm_it = T.Select(ti_it == 0, qtr_m0, qtr_m1)
                        if (loc_it == 25) or (loc_it == 41): T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0, ub_tmp, 0, hm_it, 'float16')
                        if (loc_it == 27) or (loc_it == 43): add_f16_slice(ub_acc0, ub_acc0, ub_tmp, hm_it, hm_it, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                        if (loc_it == 33) or (loc_it == 49): T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1, ub_tmp, 0, hm_it, 'float16')
                        if (loc_it == 35) or (loc_it == 51): add_f16_slice(ub_acc1, ub_acc1, ub_tmp, hm_it, hm_it, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                        if loc_it == 57: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0_bf, ub_tmp, 0, hm_it, 'bfloat16')
                        if loc_it == 58: add_f16_slice(ub_acc0, ub_acc0_bf, ub_tmp, hm_it, hm_it, 'bfloat16')
                        if loc_it == 59: quantize_pair_slice(ub_acc0_bf, payload_v, scale, 0, qm_it, M_MAX + 1)
                        if loc_it == 60:
                            quantize_pair_slice(ub_acc0_bf, payload_v, scale, qm_it, qm_it, M_MAX + 1); fence('V_MTE3', 2)
                            if ti_it == 0:
                                T.copy(pv_z[:, 0:m_pad0, :], z_4_v[0, core * 4 + sid, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sfrow[0, 0:m_pad0 * 2], sf_vec[0, core * 4 + sid, 0:m_pad0 * 2], l2_cache_ctrl='NORMAL_LV')
                            else:
                                T.copy(pv_z[:, 0:m_pad1, :], z_4_v[1, core * 4 + sid, :, 0:m_pad1, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sfrow[0, 0:m_pad1 * 2], sf_vec[1, core * 4 + sid, 0:m_pad1 * 2], l2_cache_ctrl='NORMAL_LV')
                            fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                            if sb_tiles == 1: T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16)
                        if sb_tiles == 2:
                            if it == 65: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, 0, half_m0, 'bfloat16')
                            if it == 66: add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, half_m0, half_m0, 'bfloat16')
                            if it == 67: quantize_pair_slice(ub_acc1_bf, payload_v, scale, 0, qtr_m0, M_MAX + 1)
                            if it == 68:
                                quantize_pair_slice(ub_acc1_bf, payload_v, scale, qtr_m0, qtr_m0, M_MAX + 1); fence('V_MTE3', 2)
                                T.copy(pv_z[:, 0:m_pad0, :], z_4_v[0, core * 4 + 2 + sid, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sfrow[0, 0:m_pad0 * 2], sf_vec[0, core * 4 + 2 + sid, 0:m_pad0 * 2], l2_cache_ctrl='NORMAL_LV')
                                fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16)

                    T.ascend_wait_flag('MTE3_V', 1)
                    for slot in T.Unroll(b1_slots, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                    for slot in T.Unroll(s2_nz_slots, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)

                    hm_fin = T.Select(sb_tiles == 1, half_m0, half_m1); qm_fin = T.Select(sb_tiles == 1, qtr_m0, qtr_m1)
                    for ii in T.serial(s2_aiv_steps):
                        rs = (s1_steps + ii) % raw_slots; nvs2 = ii % s2_nz_slots; bslot = ii % s2_b_slots
                        T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', nvs2 + 1)
                        if nvs2 == 0: nz_t112_pad(rawbits, rs, n8, 0)
                        else: nz_t112_pad(rawbits, rs, n8_alt, 0)
                        T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', nvs2)
                        if ii < s2_aiv_steps - raw_slots:
                            T.ascend_wait_flag('V_MTE2', rs); nx = ii + raw_slots; kk = map_k2(core, nx % 64, sb_tiles); nn = core * 224 + sid * 112
                            T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                        T.ascend_wait_flag('V_MTE3', nvs2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                        if nvs2 == 0:
                            if bslot == 2: T.copy(nz_b0[:112, :], b1_ex_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b0[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                        else:
                            if bslot == 2: T.copy(nz_b1[:112, :], b1_ex_bf[sid * 112:sid * 112 + 112, :])
                            else: T.copy(nz_b1[:112, :], b1_bf[bslot, sid * 112:sid * 112 + 112, :])
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nvs2 + 1)

                        if (sb_tiles == 2) & (ii == 84):
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 12)
                            if sid == 0: T.copy(ub_tmp_bf[0:M_MAX, :], y[row0:row0 + M_MAX, core * 224:core * 224 + 128], l2_cache_ctrl='NORMAL_LV')
                            else: T.copy(ub_tmp_bf[0:M_MAX, :96], y[row0:row0 + M_MAX, core * 224 + 128:core * 224 + 224], l2_cache_ctrl='NORMAL_LV')
                        if ii == 4: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, 0, hm_fin, 'bfloat16')
                        if ii == 5: add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, hm_fin, hm_fin, 'bfloat16')
                        if ii == 6: quantize_pair_slice(ub_acc1_bf, payload_v, scale, 0, qm_fin, M_MAX + 1)
                        if ii == 7:
                            quantize_pair_slice(ub_acc1_bf, payload_v, scale, qm_fin, qm_fin, M_MAX + 1); fence('V_MTE3', 2)
                            if sb_tiles == 1:
                                T.copy(pv_z[:, 0:m_pad0, :], z_4_v[0, core * 4 + 2 + sid, :, 0:m_pad0, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sfrow[0, 0:m_pad0 * 2], sf_vec[0, core * 4 + 2 + sid, 0:m_pad0 * 2], l2_cache_ctrl='NORMAL_LV')
                            else:
                                T.copy(pv_z[:, 0:m_pad1, :], z_4_v[1, core * 4 + 2 + sid, :, 0:m_pad1, :], l2_cache_ctrl='NORMAL_LV')
                                T.copy(sfrow[0, 0:m_pad1 * 2], sf_vec[1, core * 4 + 2 + sid, 0:m_pad1 * 2], l2_cache_ctrl='NORMAL_LV')
                            fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)

                    for slot in T.Unroll(raw_slots, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                    for slot in T.Unroll(s2_nz_slots, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)

    return _compile_op(wv_fused, use_o3=True)


# --- public API (1 SINGLE kernel launch for ANY T >= 1, <= 5 compiled binaries, 0 CCE, 2-way atomic T<=128) ---
CASES = tuple((bs, q) for bs in (1, 2, 4, 8, 16, 32, 64) for q in range(1, 7))
LENGTHS = sorted(set(b * q for b, q in CASES))
BUCKETS = (96, 128, 256, 320, 384)


def _est_192(t):
    full, rem = divmod(t, 192)
    c = (full // 2) * 227.3 + (full % 2) * 117.8
    if rem:
        c += 68.0 + 0.26 * rem
    return c


def _est_256(t):
    full, rem = divmod(t, 256)
    c = full * 152.0
    if rem:
        c += 68.0 + 0.34 * rem
    return c


def _use_drain160(t):
    return (129 <= t <= 160) or (257 <= t <= 320)


def _use_drain192(t):
    if 161 <= t <= 192:
        return True
    if t >= 321:
        return _est_192(t) <= _est_256(t)
    return False


def _plan_chunks(t):
    """Every T >= 1 runs as 1 single kernel launch (no host-side chunk splitting)."""
    return (t,)


def build(t):
    """Return cached compiled kernel for token length t (at most 5 binaries across all T >= 1)."""
    if tilelang.__version__ != '0.1.16': raise RuntimeError(f'Expected TileLang 0.1.16, found {tilelang.__version__}')
    if t < 1: raise ValueError(f'Expected T >= 1, got T={t}')
    if t <= 96: return _pure_splitk_96()
    if t <= 128: return _pure_splitk_128()
    if _use_drain160(t): return _pure_drain_long(160)
    if _use_drain192(t): return _pure_drain_long(192)
    return _pure_four_long()


def warmup(lengths=BUCKETS):
    """Pre-compile all 5 pure-TileLang binaries (~33s cold, ~2.4s cached) so serving never triggers JIT."""
    for t in lengths:
        build(t)


def allocate(x):
    t = x.shape[0]
    if t <= 96:
        return (torch.empty((2, 512 * 96, 32), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((64, 32, 16), device=x.device, dtype=torch.int16))
    if t <= 128:
        return (torch.empty((2, 512 * 128, 32), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((64, 32, 16), device=x.device, dtype=torch.int16))
    if _use_drain160(t):
        return (torch.empty((2, 64, 8, 160, 32), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((2, 64, 64, 16), device=x.device, dtype=torch.int16))
    if _use_drain192(t):
        # Constant O(1) ~19 MB workspace regardless of T (even at T=40000+!)
        return (torch.empty((2, 64, 8, 192, 32), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((2, 64, 64, 16), device=x.device, dtype=torch.int16))
    # Constant O(1) ~16 MB workspace for _pure_four_long regardless of T!
    return (torch.empty((64, 8, 256, 32), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((64, 64, 16), device=x.device, dtype=torch.int16))


def v41f_wv_o_proj(x, wv_weight, o_weight, y):
    """Write BF16 y in place for ANY T >= 1 in 1 SINGLE kernel launch (<= 5 binaries, 0 CCE)."""
    t = x.shape[0]
    if t < 1: raise ValueError(f'Expected T >= 1, got T={t}')
    b, s = o_weight
    if tuple(x.shape) not in ((t, 16, 4096), (t, 128, 512)) or wv_weight.shape != (16, 1024, 4096) or y.shape != (t, 7168):
        raise ValueError('Expected x[T,128,512] or x[T,16,4096], wo_a[16,1024,4096], y[T,7168]')
    if any(not a.is_contiguous() or a.dtype != torch.bfloat16 for a in (x, wv_weight, y)):
        raise TypeError('x, wo_a, y require contiguous bfloat16')
    if b.shape != (7168, 16384) or b.dtype != torch.float8_e4m3fn or not b.is_contiguous():
        raise ValueError('Expected contiguous wo_b float8_e4m3fn[7168,16384]')
    if s.shape != (7168, 256) or s.dtype != torch.int16 or not s.T.is_contiguous():
        raise ValueError('Expected wo_b scales int16[7168,256] with stride (1,7168)')
    if x.device.type != 'npu' or any(a.device != x.device for a in (wv_weight, b, s, y)):
        raise ValueError('All tensors must reside on the same NPU')
    x2d = x.view(t, 65536); w2d = wv_weight.view(16384, 4096); s_t = s.T
    z, sf = allocate(x2d)
    build(t)(x2d, w2d, z, sf, b, s_t, y)
