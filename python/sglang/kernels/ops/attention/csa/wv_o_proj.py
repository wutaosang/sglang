"""wv_o_proj for Ascend 950DT, TileLang 0.1.16 — Native-TileLang Dynamic-T Release.

Interface: v41f_wv_o_proj(o_attn, wo_a, (wo_b, scale), y)
- Eliminates repeated JIT recompilation when T varies dynamically during serving:
  * Compiles by L1/L0C bucket m only, with active=T passed dynamically via T.dynamic('active').
  * At most 19 compiled binaries cover ALL T >= 1 (1..32768+) with ZERO host padding
    and ZERO recompilation when T changes within a bucket or across arbitrary >256 shapes:
      - 1..64:    _fused_splitk_small(m), m in {16, 32, 48, 64}          (4 binaries)
      - 65..96:   _fused_splitk_mid(m),   m in {80, 96}                  (2 binaries)
      - 97..128:  _fused_splitk_128(),    m = 128                        (1 binary)
      - 129..256: _fused_four(m),         m in {144,160,176,192,208,224,240,256} (8 binaries)
      - exact:    _fused_drain(t),        t in {160, 192, 320, 384}      (4 binaries)
      - >256:     Optimal zero-copy DP chunking over the 19 cached binaries
- Maximally native TileLang 0.1.16 (uses T.address_of + T.make_tensor_from_addr, T.gemm,
  T.gemm_blockscaled, T.copy, T.set_atomic, T.assume; keeps only hardware-irreplaceable externs).
- 100% drop-in compatible with the framework call interface (v41f_wv_o_proj / build / allocate).
- 100% dirty-L2 safe (non-destructive NOTALLOC_KEEP only; verified Eager == NPUGraph).
"""
from functools import lru_cache

import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T
from tvm.script.ir_builder import IRBuilder

__all__ = ['v41f_wv_o_proj', 'build', 'allocate', 'warmup', 'BUCKETS', 'CASES', 'LENGTHS']

# --- launch helpers & minimal hardware-only C++ adapters ---
FIELDS = ('a', 'b', 'bs', 'sf', 'x', 'xa', 'y', 'z')
TYPES = dict(a='bfloat16_t', b='fp8_e4_t', bs='int16_t', sf='int16_t', x='bfloat16_t', y='bfloat16_t', z='fp8_e4_t')
BASE_CFLAGS = ['--cce-disable-vf-stack-reserved-ubuf', '-mllvm', '-cce-aicore-dcpreload-args=false', '-mllvm', '-enable-hiipu-vf-loop-unroll']
O3_CFLAGS = ['-O3'] + BASE_CFLAGS


def host_args(count, x, a, z, sf, b, bs, y):
    """Create aliases in native host TIR. No additional tensor allocations."""
    args = {k: [] for k in TYPES}
    for i in range(count):
        for k, src in zip(FIELDS, (a, b, bs, sf, x, x, y, z)):
            addr = T.address_of(src[(0,) * len(src.shape)])
            buf = T.make_tensor_from_addr(addr, src.shape, src.dtype)
            IRBuilder.name(f'p{i:02}{k}', buf)
            args['x' if k == 'xa' else k].append(buf)
    return args


def load_argument(args, key, shape=None, dtype=None):
    """Make an ordinary global tensor from one loaded pointer."""
    group = args[key]
    origin = group[0]
    mode = {'sf': 'rw', 'z': 'rw', 'y': 'w'}.get(key, 'r')
    ptrs = [T.access_ptr(t[(0,) * len(t.shape)], mode, 1) for t in group]
    return T.make_tensor_from_addr(T.call_extern('handle', 'wv_slot_' + key, *ptrs),
                                   origin.shape if shape is None else shape,
                                   origin.dtype if dtype is None else dtype)


@lru_cache(None)
def slot_loads(count):
    assert count in (8, 16, 32, 64)
    source = ''
    for field, ctype in TYPES.items():
        idx = FIELDS.index(field)
        params = ','.join(f'__gm__ {ctype} *p{i}' for i in range(count * (2 if field == 'x' else 1)))
        source += f"""__aicore__ inline __gm__ {ctype} *wv_slot_{field}({params}) {{
    int worker=asc_get_block_idx();
    if ASC_IS_AIV {{worker=32+2*worker+asc_get_sub_block_id();}}
    const auto addr=reinterpret_cast<const uintptr_t*>(static_cast<uintptr_t>(get_para_base()))[(worker & 7)*{count}+{idx}];
    return reinterpret_cast<__gm__ {ctype}*>(addr);
}}
"""
    return source


def verify_args(op, count, dynamic_t=False):
    sig, = [l for l in op.get_kernel_source().splitlines() if '__global__' in l and 'void wv_fused_kernel(' in l]
    params = [p.strip() for p in sig.split('void wv_fused_kernel(')[1].split(')')[0].split(',')]
    expected = [f'p{i:02}{k}' for i in range(count) for k in FIELDS]
    if dynamic_t:
        ptr_params, tail = params[:-1], params[-1]
        if not tail.startswith('int32_t '):
            raise RuntimeError(f'Unexpected 0.1.16 dynamic-T trailing scalar: {tail}')
    else:
        ptr_params = params
    if not all('__gm__' in p and '*' in p for p in ptr_params) or [p.split('*')[-1].strip() for p in ptr_params] != expected:
        raise RuntimeError('Unexpected 0.1.16 device argument layout')
    return op


def _compile_op(prim_func, count, use_o3=False, dynamic_t=False):
    op = tilelang.compile(prim_func, target='ascend', pass_configs={'tl.enable_auto_schedule': False},
                          compile_flags=O3_CFLAGS if use_o3 else BASE_CFLAGS)
    return verify_args(op, count, dynamic_t=dynamic_t)


# Minimal hardware-only C++ adapters (operations TileLang 0.1.16 IR cannot express directly):
# - wv_load_packed_active: linear 1-burst GM->L1 align (active==m) vs 8-burst scatter (active<m)
# - wv_load_packed_sf:     1-burst GM->L1 align for int16 scale factors (avoids 1D nd2nz 16-row inflation)
# - wv_ub2l1_b_off:        2D UB(bank-conflict-padded)->L1 copy with byte offset & dstGap=144
# - wv_fix_tail:           L0C->GM split store with non-zero column origin (192..224 / 32..224)
# - wv_fp8_b_l1 / wv_load_bs1_keep / wv_load_bs0: _fused_drain non-transposed L1->L0B MX & 131072B slot offset
# - wv_fix_mid_f16 / wv_fix_ub_f16_nouf / wv_fix_bf16_l2: m=128 explicit src_stride=128 when active in [97,112]
COMMON_ADAPTERS = r"""
template<typename Td>
__aicore__ inline void wv_load_packed_active(__cbuf__ Td* dst_base, int slot_bytes, __gm__ fp8_e4_t* src, int active, int m, int l2m) {
    __cbuf__ uint8_t* dst = (__cbuf__ uint8_t*)dst_base + slot_bytes;
    if (active == m) {
        asc_copy_gm2l1_align(dst, (__gm__ uint8_t*)src, 1, m * 256, 0, 0, false, static_cast<asc_load_l2_cache_mode>(l2m), m * 256, m * 256);
    } else {
        asc_set_gm2l1_loop_size(1, 1); asc_set_gm2l1_loop1_stride(0, active * 32); asc_set_gm2l1_loop2_stride(0, 0);
        asc_copy_gm2l1_align(dst, (__gm__ uint8_t*)src, 8, active * 32, 0, 0, false, static_cast<asc_load_l2_cache_mode>(l2m), active * 32, m * 32);
    }
}
__aicore__ inline void wv_load_packed_sf(__cbuf__ int16_t* dst, __gm__ int16_t* src, int bytes, int l2m) {
    asc_copy_gm2l1_align((__cbuf__ uint8_t*)dst, (__gm__ uint8_t*)src, 1, bytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(l2m), bytes, bytes);
}
__aicore__ inline void wv_ub2l1_b_off(__cbuf__ bfloat16_t* base, int byte_off, __ubuf__ uint8_t* src, int sid) {
    asc_copy_ub2l1((__cbuf__ uint8_t*)base + byte_off + sid * 3584, src, 8, 112, 1, 144);
}
__aicore__ inline void wv_fix_tail(__gm__ bfloat16_t* dst, __cc__ float* src, int n0, int m, int active, int l2m) {
    asc_copy_l0c2gm(dst, src + n0 * m, 224 - n0, active, 7168, m, static_cast<asc_store_l2_cache_mode>(l2m),
        static_cast<asc_unit_flag_mode>(3), static_cast<asc_quant_mode>(16), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
__aicore__ inline void wv_fp8_b_l1(__cb__ fp8_e4_t* dst, __cbuf__ bfloat16_t* base, int byte_off, int j) {
    asc_copy_l12l0b(dst, (__cbuf__ fp8_e4_t*)((__cbuf__ uint8_t*)base + byte_off), 0, j * 4, 14, 4, 16, 14);
}
__aicore__ inline void wv_load_bs1_keep(__cbuf__ bfloat16_t* dst, __gm__ int16_t* src) {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(256), 0);
    asc_copy_gm2l1_nd2nz((__cbuf__ int16_t*)dst, src, 14336, asc_load_l2_cache_mode::NOTALLOC_KEEP, 256, 224, 0, 0);
}
__aicore__ inline void wv_load_bs0(__cb__ fp8_e4_t* b0_dst, __cbuf__ bfloat16_t* bs1_src, int k_sf) {
    asc_copy_l12l0b_mx((uint64_t)(uintptr_t)b0_dst / 16, (__cbuf__ fp8_e8m0_t*)bs1_src, 0, k_sf, 14, 2, 256, 2);
}
template<typename Td>
__aicore__ inline void wv_fix_mid_f16(__gm__ Td* base, int slot_idx, __cc__ float* src, int active, int m, int l2m) {
    __gm__ half* dst = (__gm__ half*)base + (uint64_t)slot_idx * active * 128;
    asc_copy_l0c2gm(dst, src, 128, active, 128, m, static_cast<asc_store_l2_cache_mode>(l2m),
        static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(1), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
__aicore__ inline void wv_fix_ub_f16_nouf(__ubuf__ half* dst, __cc__ float* src, int active, int m, int sid) {
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub(dst, src, 128, active, 128, m, sid, static_cast<asc_dual_dst_mode>(0),
        static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(1), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
template<typename Td>
__aicore__ inline void wv_fix_bf16_l2(__gm__ Td* dst, __cc__ float* src, int cols, int rows, int dst_stride, int m, int l2m, int uf) {
    asc_copy_l0c2gm((__gm__ bfloat16_t*)dst, src, cols, rows, dst_stride, m, static_cast<asc_store_l2_cache_mode>(l2m),
        static_cast<asc_unit_flag_mode>(uf), static_cast<asc_quant_mode>(16), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
"""


# --- shared TileLang macros ---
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
def fix_mid_route_native(p, core, h, lc_buf, y_f16, z0_f16, z1_f16, active, l2c0, l2c1):
    """Native TileLang Stage-1 w==0 FP16 partial-sum store into z0 (p==0) or y / z1 (p==1)."""
    if p == 0:
        T.copy(lc_buf[h, 0:active, :], z0_f16[core * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c0)
    else:
        if core < 28:
            T.copy(lc_buf[2 + h, 0:active, :], y_f16[T.Select(core < 28, core, 0) * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c1)
        else:
            T.copy(lc_buf[2 + h, 0:active, :], z1_f16[T.Select(core >= 28, core - 28, 0) * 2 + h, 0:active, :], unit_flag_ctrl=0, l2_cache_ctrl=l2c1)


@T.macro
def fix_mid_route_128(p, core, h, lc_buf, y, z, active, m, l2m0, l2m1):
    """Explicit src_stride=128 Stage-1 w==0 FP16 store for m=128 (active in [97, 128])."""
    if p == 0:
        T.evaluate(T.call_extern('void', 'wv_fix_mid_f16', T.access_ptr(z[0, 0, 0], 'w', 16384 * m),
                                 core * 2 + h, T.access_ptr(lc_buf[h, 0, 0], 'r', m * 128), active, m, l2m0))
    else:
        if core < 28:
            T.evaluate(T.call_extern('void', 'wv_fix_mid_f16', T.access_ptr(y[0, 0], 'w', active * 7168),
                                     T.Select(core < 28, core, 0) * 2 + h, T.access_ptr(lc_buf[2 + h, 0, 0], 'r', m * 128), active, m, l2m1))
        else:
            T.evaluate(T.call_extern('void', 'wv_fix_mid_f16', T.access_ptr(z[1, 0, 0], 'w', 16384 * m),
                                     T.Select(core >= 28, core - 28, 0) * 2 + h, T.access_ptr(lc_buf[2 + h, 0, 0], 'r', m * 128), active, m, l2m1))


@T.macro
def load_mid_p1_route_native(out_core, sid, dst_buf, y_f16, z1_f16, active):
    """Native TileLang Stage-1 w==0 p==1 FP16 partial-sum load from y (out_core<28) or z1 (out_core>=28)."""
    if out_core < 28:
        T.copy(y_f16[T.Select(out_core < 28, out_core, 0) * 2 + sid, 0:active, :], dst_buf[0:active, :], l2_cache_ctrl='NORMAL_FV')
    else:
        T.copy(z1_f16[T.Select(out_core >= 28, out_core - 28, 0) * 2 + sid, 0:active, :], dst_buf[0:active, :], l2_cache_ctrl='NORMAL_FV')


@T.macro
def nz_t128_2d(raw_buf, rslot, nz_dst, row_off):
    with T.SimdVF():
        for r in T.serial(128):
            T.simd.vsstb(T.simd.vld(raw_buf[rslot, r, 0]), nz_dst[row_off + r, 0], 129 << 16)


@T.macro
def nz_t112_2d(rawbits_buf, rslot, n8_dst, row_off):
    with T.SimdVF():
        for rr in T.serial(112):
            T.simd.vsstb(T.simd.vld(rawbits_buf[rslot, rr, 0]), n8_dst[row_off + rr, 0], 113 << 16)


@T.macro
def quantize_pair_slice(source, output, scales, p0, n_pairs, rows):
    """MXFP8 quantization (2 rows per vector iteration) with (rows+1)-row NZ pitch."""
    with T.SimdVF():
        pitch = rows + 1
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
    """Fused Split-K FP16 partial-sum reduction + MXFP8 quantization (FP16 or FP32 add)."""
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


def _k2_even_first(k_off, lid, step_i2, walk16):
    return k_off + ((lid + (step_i2 % 16) * walk16) % 16) * 2 + (step_i2 // 16)


# --- kernel 1: Split-K small (m in {16, 32, 48, 64}, dynamic active=T in (m-16, m]) ---
@lru_cache(None)
def _fused_splitk_small(m):
    assert m in (16, 32, 48, 64)
    active = T.dynamic('active')
    k_ahead, tail_aic_b, q1_ii, walk16 = 2, 6, 4, 5
    tb_R = tail_aic_b // 2; n_iters = 64 - k_ahead - tail_aic_b
    fp8, count = 'float8_e4m3fn', 32
    adapters = slot_loads(count) + COMMON_ADAPTERS

    @T.prim_func
    def wv_fused(in_x: T.Tensor((active, 65536), 'bfloat16'), in_a: T.Tensor((16384, 4096), 'bfloat16'),
                 in_z: T.Tensor((3, 512 * m, 32), fp8), in_sf: T.Tensor((256, m), 'int16'),
                 in_b: T.Tensor((7168, 16384), fp8), in_bs: T.Tensor((256, 7168), 'int16'),
                 in_y: T.Tensor((active, 7168), 'bfloat16')):
        params = host_args(count, in_x, in_a, in_z, in_sf, in_b, in_bs, in_y)
        with T.Kernel(32) as block:
            T.assume(active >= 1); T.assume(active <= m)
            a = load_argument(params, 'a'); b = load_argument(params, 'b'); bs = load_argument(params, 'bs')
            sfstore = load_argument(params, 'sf', (128, 2 * m))
            x = load_argument(params, 'x'); y = load_argument(params, 'y'); z = load_argument(params, 'z')
            T.import_source(adapters)

            pool = T.alloc_l1((6, 256, 256), fp8); T.annotate_layout({pool: tilelang.layout.make_ascend_nz_layout(pool)})
            bs1 = T.alloc_l1((448, 128), 'int16'); as1 = T.alloc_l1((4, m, 2), 'int16')
            raw = T.alloc_shared((4, 128, 128), 'bfloat16'); r8 = T.view(raw, (4, 128, 256), dtype=fp8); rawbits = T.view(raw, (4, 128, 256), dtype='uint8')
            nz = T.alloc_shared((2064, 16), 'bfloat16'); n8 = T.view(nz, (2064, 32), dtype='uint8')
            ub = T.alloc_shared((2, m, 128), 'bfloat16'); ub_f16 = T.view(ub, (2, m, 128), dtype='float16')
            ub_f16_2d = T.view(ub, (2 * m, 128), dtype='float16'); ub_f = T.view(ub, (2 * m * 128,), dtype='bfloat16')
            scale = T.alloc_shared((2, 2 * m), 'int16')
            lc = T.alloc_l0c((4, m, 128), 'float32'); acc = T.view(lc, (2, m, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, m, 256), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            # Native cross-width L1 / L0A / L0B / UB / GM aliases via T.address_of + T.make_tensor_from_addr
            px0 = T.make_tensor_from_addr(T.address_of(pool[0, 0, 0]), (m, 512), 'bfloat16', storage_scope=pool.scope())
            px1 = T.make_tensor_from_addr(T.address_of(pool[1, 0, 0]), (m, 512), 'bfloat16', storage_scope=pool.scope())
            px2 = T.make_tensor_from_addr(T.address_of(pool[2, 0, 0]), (m, 512), 'bfloat16', storage_scope=pool.scope())
            px3 = T.make_tensor_from_addr(T.address_of(pool[3, 0, 0]), (m, 512), 'bfloat16', storage_scope=pool.scope())
            pool_b_bf = T.make_tensor_from_addr(T.address_of(pool[4, 0, 0]), (2, 256, 128), 'bfloat16', storage_scope=pool.scope())
            pa0 = T.make_tensor_from_addr(T.address_of(pool[4, 0, 0]), (m, 256), fp8, storage_scope=pool.scope())
            pa1 = T.make_tensor_from_addr(T.address_of(pool[4, 0, 64]), (m, 256), fp8, storage_scope=pool.scope())
            T.annotate_layout({
                px0: tilelang.layout.make_ascend_nz_layout(px0), px1: tilelang.layout.make_ascend_nz_layout(px1),
                px2: tilelang.layout.make_ascend_nz_layout(px2), px3: tilelang.layout.make_ascend_nz_layout(px3),
                pool_b_bf: tilelang.layout.make_ascend_nz_layout(pool_b_bf),
                pa0: tilelang.layout.make_ascend_nz_layout(pa0), pa1: tilelang.layout.make_ascend_nz_layout(pa1),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, m, 128), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 128, 128), 'bfloat16', storage_scope=b0.scope())
            z_4 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, 4, active, 32), fp8)
            n8_z = T.make_tensor_from_addr(T.address_of(n8[1032, 0]), (4, m + 1, 32), fp8, storage_scope=n8.scope())
            y_flat = load_argument(params, 'y', (64, active * 112), 'bfloat16')

            dom = block // 16; lid = block % 16
            core = dom * 16 + (lid % 4) * 4 + lid // 4
            group = core // 2; k_half = core % 2; out_core = group * 2 + (1 ^ k_half)
            n_base = ((lid + dom * 8) % 16) * 448; k_off = dom * 32
            n_pairs = (active + 1) // 2; y_zero_vecs = (active * 112 + 127) // 128

            with T.Cube():
                T.assume(active >= 1); T.assume(active <= m)
                z0_f16_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, active, 128), 'float16')
                y_f16_c = load_argument(params, 'y', (56, active, 128), 'float16')
                z1_f16_c = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                T.set_mmad_direction('n')
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1)
                for slot in T.Unroll(2, explicit=True): publish('PIPE_MTE1', 4 + slot)
                x_base = group * 4096 + k_half * 2048
                T.copy(x[0:active, x_base:x_base + 512], px0[0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                T.ascend_set_flag('MTE2_MTE1', 0)

                for i in T.serial(16):
                    cidx = i // 4; sub = i % 4
                    if sub == 0:
                        if cidx == 0:
                            T.copy(x[0:active, x_base + 512:x_base + 1024], px1[0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 1)
                        elif cidx == 1:
                            T.copy(x[0:active, x_base + 1024:x_base + 1536], px2[0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 2)
                        elif cidx == 2:
                            T.copy(x[0:active, x_base + 1536:x_base + 2048], px3[0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 3)
                        T.ascend_wait_flag('MTE2_MTE1', cidx)
                    for p in T.Unroll(2, explicit=True):
                        bslot = (i * 2 + p) % 2
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', h)
                            if (h == 0) and (p == 0):
                                if cidx == 0: T.copy(px0[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                elif cidx == 1: T.copy(px1[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                elif cidx == 2: T.copy(px2[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                else: T.copy(px3[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(pool_b_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[p * 2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                fix_mid_route_native(p, core, h, lc, y_f16_c, z0_f16_c, z1_f16_c, active, 'NORMAL_LV', 'NORMAL_LV')
                                T.ascend_set_flag('FIX_M', p * 2 + h)
                T.ascend_sync_inter_arrive('PIPE_FIX', 1)

                for p in T.Unroll(2, explicit=True):
                    for i in T.serial(16):
                        cidx = i // 4; sub = i % 4
                        if p == 0 and i == 10: T.ascend_sync_inter_wait('PIPE_FIX', 1); publish('PIPE_FIX', 6)
                        if p == 1 and i == 4:
                            T.copy(bs[dom * 128:dom * 128 + 128, n_base:n_base + 448], bs1, transpose=True, l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 7)
                        if p == 1 and i == 8:
                            T.ascend_wait_flag('MTE1_MTE2', 0); kb0 = _k2_even_first(k_off, lid, 0, walk16)
                            T.copy(b[n_base + (0 ^ dom) * 224:n_base + (0 ^ dom) * 224 + 224, kb0 * 256:kb0 * 256 + 256], pool[0, :224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 2)
                        if p == 1 and i == 11:
                            T.ascend_wait_flag('MTE1_MTE2', 1); kb1 = _k2_even_first(k_off, lid, 0, walk16)
                            T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, kb1 * 256:kb1 * 256 + 256], pool[1, :224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_MTE1', 3)
                        if p == 1 and i == 12: both('PIPE_FIX', 2); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                        bslot = i % 2
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', h)
                            if h == 0:
                                if cidx == 0: T.copy(px0[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                elif cidx == 1: T.copy(px1[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                elif cidx == 2: T.copy(px2[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                else: T.copy(px3[:, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                if p == 1 and (sub == 3): T.ascend_set_flag('MTE1_MTE2', cidx)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(pool_b_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            if i == 0: T.ascend_wait_flag('FIX_M', p * 2 + h)
                            T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[p * 2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                T.copy(lc[p * 2 + h, 0:active, :], ub_f16[p, 0:active, :], sub_blockid=h, unit_flag_ctrl=0)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 2 * p + 16 * h)

                T.ascend_wait_flag('MTE1_MTE2', 2); T.ascend_wait_flag('MTE1_MTE2', 3)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                publish('PIPE_MTE1', 10); publish('PIPE_MTE1', 11)
                T.ascend_sync_inter_wait('PIPE_MTE2', 0); T.ascend_wait_flag('MTE2_MTE1', 7)

                k2_0 = _k2_even_first(k_off, lid, 0, walk16)
                T.ascend_wait_flag('MTE1_MTE2', 0)
                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(pool[4, 0, 0], 'w', 65536), 0, T.access_ptr(z[0, k2_0 * 8 * active, 0], 'r', active * 256), active, m, 1))
                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[0, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_0 * 2, 0], 'r', m * 4), m * 8, 1))
                T.ascend_set_flag('MTE2_MTE1', 0)

                for i2 in T.serial(32):
                    k2 = _k2_even_first(k_off, lid, i2, walk16); zslot = i2 % 2
                    if i2 == 8: both('PIPE_FIX', 12); T.ascend_sync_inter_arrive('PIPE_FIX', 1)
                    if i2 == 15: T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                    if i2 < 31:
                        k2_n = _k2_even_first(k_off, lid, i2 + 1, walk16); nslot = (i2 + 1) % 2
                        T.ascend_wait_flag('MTE1_MTE2', nslot)
                        T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(pool[4, 0, 0], 'w', 65536), nslot * 16384, T.access_ptr(z[0, k2_n * 8 * active, 0], 'r', active * 256), active, m, 1))
                        T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[nslot * 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_n * 2, 0], 'r', m * 4), m * 8, 1))
                        T.ascend_set_flag('MTE2_MTE1', nslot)
                    if (i2 >= 31 - tb_R) and (i2 <= 30):
                        kb_next = _k2_even_first(k_off, lid, i2 + 1, walk16)
                        if ((i2 + 1) % 2) == 0:
                            T.ascend_wait_flag('MTE1_MTE2', 4); T.copy(b[n_base + (0 ^ dom) * 224:n_base + (0 ^ dom) * 224 + 224, kb_next * 256:kb_next * 256 + 256], pool[0, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 4)
                            T.ascend_wait_flag('MTE1_MTE2', 5); T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, kb_next * 256:kb_next * 256 + 256], pool[1, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 5)
                        else:
                            T.ascend_wait_flag('MTE1_MTE2', 6); T.copy(b[n_base + (0 ^ dom) * 224:n_base + (0 ^ dom) * 224 + 224, kb_next * 256:kb_next * 256 + 256], pool[2, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 6)
                            T.ascend_wait_flag('MTE1_MTE2', 7); T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, kb_next * 256:kb_next * 256 + 256], pool[3, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 7)
                    T.ascend_wait_flag('MTE2_MTE1', zslot)
                    if i2 == 30: both('PIPE_FIX', 7); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                    if i2 == 31: T.ascend_sync_inter_wait('PIPE_FIX', 0); T.set_atomic('add', 'bfloat16')
                    for side in T.Unroll(2, explicit=True):
                        actual_side = side ^ dom; step = i2 * 2 + side; bslot = step % 4
                        if step < k_ahead: T.ascend_wait_flag('MTE2_MTE1', 2 + bslot)
                        elif i2 >= 32 - tb_R: T.ascend_wait_flag('MTE2_MTE1', 4 + bslot)
                        else: both('PIPE_MTE1', 8 + bslot)
                        for j in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', j)
                            if side == 0:
                                if zslot == 0: T.copy(pa0[:, j * 128:j * 128 + 128], a0[j, :, :128])
                                else: T.copy(pa1[:, j * 128:j * 128 + 128], a0[j, :, :128])
                                T.copy(as1[zslot * 2 + j, :, :], as0[j, :, :2])
                            T.copy(pool[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                            if actual_side == 0: T.copy(bs1[0:224, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                            else: T.copy(bs1[224:448, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                            fence('MTE1_M', j)
                            T.gemm_blockscaled(a0[j, :, :128], b0[j, :224, :], acc[side, :, :224], transpose_B=True, SFA=as0[j, :, :2], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', j)
                        if side == 0: T.ascend_set_flag('MTE1_MTE2', zslot)
                        if (i2 >= 30 - tb_R) and (i2 <= 29): T.ascend_set_flag('MTE1_MTE2', 4 + bslot)
                        else: publish('PIPE_MTE1', 8 + bslot)
                        if i2 == 31:
                            fence('M_FIX', side)
                            T.copy(acc[side, 0:active, :224], y[0:active, n_base + actual_side * 224:n_base + actual_side * 224 + 224], unit_flag_ctrl=0, l2_cache_ctrl='NORMAL_FV')
                    if i2 == 31: fence('FIX_S', 3); T.set_atomic_none()
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)

            with T.Vector() as sid:
                T.assume(active >= 1); T.assume(active <= m)
                z0_f16 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, active, 128), 'float16')
                y_f16 = load_argument(params, 'y', (56, active, 128), 'float16')
                z1_f16 = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                wid = block * 2 + sid
                for prime in T.Unroll(4, explicit=True):
                    w0 = (prime // 32) ^ k_half; k0 = (prime % 32) // 2 + k_half * 16
                    na = group * 1024 + w0 * 512 + (prime % 2) * 256 + sid * 128
                    T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[prime % 4, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                    T.ascend_set_flag('MTE2_V', prime % 4)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)

                for it in T.serial(64):
                    nz_s_a = T.Select((it == 50) | (it == 51), 0, it % 2)
                    T.ascend_wait_flag('MTE2_V', it % 4); T.ascend_wait_flag('MTE3_V', nz_s_a + 1)
                    nz_t128_2d(raw, it % 4, nz, nz_s_a * 1032)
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
                            T.copy(z0_f16[out_core * 2 + sid, 0:active, :], ub_f16[1, 0:active, :], l2_cache_ctrl='NORMAL_FV')
                            T.ascend_set_flag('MTE2_V', 5)
                        if it == 51:
                            T.ascend_wait_flag('V_MTE2', 5)
                            load_mid_p1_route_native(out_core, sid, ub_f16_2d, y_f16, z1_f16, active)
                            T.ascend_set_flag('MTE2_V', 5)
                    else:
                        ix = (it - 60) + k_ahead; kb = _k2_even_first(k_off, lid, ix // 2, walk16)
                        nb = n_base + ((ix % 2) ^ dom) * 224 + sid * 112
                        T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[it % 4, :112, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_V', it % 4)
                    if it == 47: T.ascend_wait_flag('MTE2_V', 5)
                    T.ascend_wait_flag('V_MTE3', it % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 2)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(pool[4 + it % 2, sid * 128, 0], 'w', 32), T.access_ptr(nz[nz_s_a * 1032, 0], 'r', 16512), 8, 128, 1, 128))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 2 + sid * 16); T.ascend_set_flag('MTE3_V', nz_s_a + 1)
                    if it == 50:
                        T.ascend_wait_flag('MTE3_V', 2); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1)
                        quantize_add_f16(ub_f16_2d, 0, ub_f16_2d, m, n8, 1032, scale, 0, 0, n_pairs, m + 1, True)
                        T.ascend_set_flag('V_MTE2', 5); fence('V_MTE3', 2)
                        T.copy(n8_z[:, 0:active, :], z_4[out_core * 4 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[0, :], sfstore[out_core * 4 + sid, :], l2_cache_ctrl='NORMAL_LV')
                        T.ascend_set_flag('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)

                for ii in T.serial(n_iters):
                    step = ii + k_ahead; rslot = ii % 4; bslot = step % 4
                    nz_s = T.Select((ii == q1_ii) | (ii == q1_ii + 1), 0, ii % 2)
                    T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', nz_s + 1)
                    nz_t112_2d(rawbits, rslot, n8, nz_s * 904)
                    T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', ii % 2)
                    if ii + 4 < n_iters:
                        T.ascend_wait_flag('V_MTE2', rslot); ix = step + 4
                        kb = _k2_even_first(k_off, lid, ix // 2, walk16); nb = n_base + ((ix % 2) ^ dom) * 224 + sid * 112
                        T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_V', rslot)
                    T.ascend_wait_flag('V_MTE3', ii % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(pool[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), 8, 112, 1, 144))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nz_s + 1)
                    if ii == q1_ii:
                        T.ascend_wait_flag('MTE3_V', 2); T.ascend_wait_flag('MTE2_V', 5); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                        quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 1032, scale, 1, 0, n_pairs, m + 1, True)
                        fence('V_MTE3', 2)
                        T.copy(n8_z[:, 0:active, :], z_4[out_core * 4 + 2 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[1, :], sfstore[out_core * 4 + 2 + sid, :], l2_cache_ctrl='NORMAL_LV')
                        T.ascend_set_flag('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 12 + sid * 16)

                with T.SimdVF():
                    zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                    for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                fence('V_MTE3', 3)
                T.copy(ub_f[0:active * 112], y_flat[wid, 0:active * 112], l2_cache_ctrl='NORMAL_FV')
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 7 + sid * 16)
                for slot in T.Unroll(2, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)
                for slot in T.Unroll(4, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + slot)

    return _compile_op(wv_fused, count, use_o3=False, dynamic_t=True)


# --- kernel 2: Unified Split-K mid (m in {80, 96}, dynamic active=T in (m-16, m]) ---
@lru_cache(None)
def _fused_splitk_mid(m):
    assert m in (80, 96)
    active = T.dynamic('active')
    is_96 = (m == 96)
    walk16 = 3 if is_96 else 5; y_l2 = 'NORMAL_FV' if is_96 else 'NORMAL_LV'; fix_l2 = 'NORMAL_FV' if is_96 else 'NORMAL_LV'
    as_idx = 304 if is_96 else 360; nz_rows = 2123 if is_96 else 2064
    k_ahead, n_iters = 2, 60; fp8, count = 'float8_e4m3fn', 32
    adapters = slot_loads(count) + COMMON_ADAPTERS

    @T.prim_func
    def wv_fused(in_x: T.Tensor((active, 65536), 'bfloat16'), in_a: T.Tensor((16384, 4096), 'bfloat16'),
                 in_z: T.Tensor((3, 512 * m, 32), fp8), in_sf: T.Tensor((256, m), 'int16'),
                 in_b: T.Tensor((7168, 16384), fp8), in_bs: T.Tensor((256, 7168), 'int16'),
                 in_y: T.Tensor((active, 7168), 'bfloat16')):
        params = host_args(count, in_x, in_a, in_z, in_sf, in_b, in_bs, in_y)
        with T.Kernel(32) as block:
            T.assume(active >= 1); T.assume(active <= m)
            a = load_argument(params, 'a'); b = load_argument(params, 'b'); bs = load_argument(params, 'bs')
            sfstore = load_argument(params, 'sf', (128, 2 * m))
            x = load_argument(params, 'x'); y = load_argument(params, 'y'); z = load_argument(params, 'z')
            T.import_source(adapters)

            lhs = T.alloc_l1((4, m, 512), 'bfloat16'); T.annotate_layout({lhs: tilelang.layout.make_ascend_nz_layout(lhs)})
            b1 = T.alloc_l1((2, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            bs1_view = T.view(lhs, (16 * m, 128), dtype='int16'); as1_view = T.view(lhs, (1024, m, 2), dtype='int16')
            raw = T.alloc_shared((4, 128, 128), 'bfloat16'); r8 = T.view(raw, (4, 128, 256), dtype=fp8)
            rawbits = T.view(raw, (4, 128, 256), dtype='uint8'); raw_f16_2d = T.view(raw, (512, 128), dtype='float16')
            nz = T.alloc_shared((nz_rows, 16), 'bfloat16'); n8 = T.view(nz, (nz_rows, 32), dtype='uint8')
            ub = T.alloc_shared((2, m, 128), 'bfloat16'); ub_f16 = T.view(ub, (2, m, 128), dtype='float16')
            ub_f16_2d = T.view(ub, (2 * m, 128), dtype='float16'); ub_f = T.view(ub, (2 * m * 128,), dtype='bfloat16')
            scale = T.alloc_shared((2, 2 * m), 'int16')
            lc = T.alloc_l0c((4, m, 128), 'float32'); acc = T.view(lc, (2, m, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, m, 256), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            # Native cross-width L1 / L0A / L0B / UB / GM aliases via T.address_of + T.make_tensor_from_addr
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (2, 256, 128), 'bfloat16', storage_scope=b1.scope())
            lhs_a0_f8 = T.make_tensor_from_addr(T.address_of(lhs[1, 0, 256]), (m, 256), fp8, storage_scope=lhs.scope())
            lhs_a1_f8 = T.make_tensor_from_addr(T.address_of(lhs[1, 0, 384]), (m, 256), fp8, storage_scope=lhs.scope())
            lhs_b2_f8 = T.make_tensor_from_addr(T.address_of(lhs[2, 0, 0]), (256, 256), fp8, storage_scope=lhs.scope())
            lhs_b3_f8 = T.make_tensor_from_addr(T.address_of(lhs[3, 0, 0]), (256, 256), fp8, storage_scope=lhs.scope())
            T.annotate_layout({
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a0_f8: tilelang.layout.make_ascend_nz_layout(lhs_a0_f8),
                lhs_a1_f8: tilelang.layout.make_ascend_nz_layout(lhs_a1_f8),
                lhs_b2_f8: tilelang.layout.make_ascend_nz_layout(lhs_b2_f8),
                lhs_b3_f8: tilelang.layout.make_ascend_nz_layout(lhs_b3_f8),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, m, 128), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 128, 128), 'bfloat16', storage_scope=b0.scope())
            z_4 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, 4, active, 32), fp8)
            n8_z0 = T.make_tensor_from_addr(T.address_of(n8[1032, 0]), (4, m + 1, 32), fp8, storage_scope=n8.scope())
            n8_z1 = T.make_tensor_from_addr(T.address_of(n8[0, 0]), (4, m + 1, 32), fp8, storage_scope=n8.scope())
            y_flat = load_argument(params, 'y', (64, active * 112), 'bfloat16')

            dom = block // 16; lid = block % 16
            core = dom * 16 + (lid % 4) * 4 + lid // 4
            group = core // 2; k_half = core % 2; out_core = group * 2 + (1 ^ k_half)
            n_base = ((lid + dom * 8) % 16) * 448; k_off = dom * 32
            n_pairs = (active + 1) // 2; y_zero_vecs = (active * 112 + 127) // 128

            with T.Cube():
                T.assume(active >= 1); T.assume(active <= m)
                z0_f16_c = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, active, 128), 'float16')
                y_f16_c = load_argument(params, 'y', (56, active, 128), 'float16')
                z1_f16_c = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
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
                                T.copy(lhs[cidx, :, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[p * 2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                fix_mid_route_native(p, core, h, lc, y_f16_c, z0_f16_c, z1_f16_c, active, 'NORMAL_LV', 'NORMAL_LV')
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
                                T.copy(lhs[cidx, :, sub * 128:sub * 128 + 128], a0_bf[i % 2, :, :])
                                if p == 1 and (sub == 3): T.ascend_set_flag('MTE1_MTE2', cidx)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            if i == 0: T.ascend_wait_flag('FIX_M', p * 2 + h)
                            T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[p * 2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                T.copy(lc[p * 2 + h, 0:active, :], ub_f16[p, 0:active, :], sub_blockid=h, unit_flag_ctrl=0)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 2 * p + 16 * h)
                                if is_96 and p == 1: T.ascend_set_flag('FIX_M', 2 + h)

                if is_96: T.set_mmad_direction('m')
                T.ascend_wait_flag('MTE1_MTE2', 3)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                publish('PIPE_MTE1', 8); publish('PIPE_MTE1', 9)
                T.ascend_sync_inter_wait('PIPE_MTE2', 0); T.ascend_wait_flag('MTE2_MTE1', 7)

                k2_0 = _k2_even_first(k_off, lid, 0, walk16)
                T.ascend_wait_flag('MTE1_MTE2', 0)
                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[1, 0, 256], 'w', m * 128), 0, T.access_ptr(z[0, k2_0 * 8 * active, 0], 'r', active * 256), active, m, 1))
                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1_view[as_idx, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_0 * 2, 0], 'r', m * 4), m * 8, 1))
                T.ascend_set_flag('MTE2_MTE1', 0)
                T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, k2_0 * 256:k2_0 * 256 + 256], lhs_b3_f8[:224, :], l2_cache_ctrl='NOTALLOC_KEEP')
                T.ascend_set_flag('MTE2_MTE1', 5)

                i2_outer, i2_inner = (16, 2) if is_96 else (32, 1)
                for i2_o in T.serial(i2_outer):
                    for i2_u in T.Unroll(i2_inner, explicit=True):
                        i2 = i2_o * i2_inner + i2_u; k2 = _k2_even_first(k_off, lid, i2, walk16)
                        zslot = i2_u if is_96 else (i2 % 2); nslot = (1 - i2_u) if is_96 else ((i2 + 1) % 2)
                        if i2 == 8: both('PIPE_FIX', 12); T.ascend_sync_inter_arrive('PIPE_FIX', 1)
                        if i2 == 15: T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                        if i2 < 31:
                            k2_n = _k2_even_first(k_off, lid, i2 + 1, walk16)
                            T.ascend_wait_flag('MTE1_MTE2', nslot)
                            T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[1, 0, 256 + nslot * 128], 'w', m * 128), 0, T.access_ptr(z[0, k2_n * 8 * active, 0], 'r', active * 256), active, m, 1))
                            T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1_view[as_idx + nslot * 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_n * 2, 0], 'r', m * 4), m * 8, 1))
                            T.ascend_set_flag('MTE2_MTE1', nslot)
                        if i2 == 30:
                            kb_last = _k2_even_first(k_off, lid, 31, walk16)
                            T.ascend_wait_flag('MTE1_MTE2', 5 if is_96 else 4); T.copy(b[n_base + dom * 224:n_base + dom * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[0, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 6 if is_96 else 4)
                            T.ascend_wait_flag('MTE1_MTE2', 4 if is_96 else 5); T.copy(b[n_base + (1 ^ dom) * 224:n_base + (1 ^ dom) * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[1, :224, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_MTE1', 4 if is_96 else 5)
                        T.ascend_wait_flag('MTE2_MTE1', zslot)
                        if i2 == 30: both('PIPE_FIX', 7); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                        if i2 == 31: T.ascend_sync_inter_wait('PIPE_FIX', 0); T.set_atomic('add', 'bfloat16')
                        for side in T.Unroll(2, explicit=True):
                            seff = side ^ dom; bslot = ((i2_u * 2 if is_96 else i2 * 2) + side + 2) % 4
                            if i2 == 0 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                            elif i2 == 0 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 5)
                            elif i2 == 31 and is_96 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                            elif i2 == 31 and is_96 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 4)
                            elif i2 == 31: T.ascend_wait_flag('MTE2_MTE1', 4 + bslot)
                            else: both('PIPE_MTE1', 8 + bslot)
                            for j in T.Unroll(2, explicit=True):
                                T.ascend_wait_flag('M_MTE1', j)
                                if side == 0:
                                    if zslot == 0: T.copy(lhs_a0_f8[:, j * 128:j * 128 + 128], a0[j, :, :128])
                                    else: T.copy(lhs_a1_f8[:, j * 128:j * 128 + 128], a0[j, :, :128])
                                    T.copy(as1_view[as_idx + zslot * 2 + j, :, :], as0[j, :, :2])
                                if bslot < 2: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                                elif bslot == 2: T.copy(lhs_b2_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                                else: T.copy(lhs_b3_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                                if seff == 0: T.copy(bs1_view[0:224, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                                else: T.copy(bs1_view[224:448, (k2 - k_off) * 4 + j * 2:(k2 - k_off) * 4 + j * 2 + 2], bs0[j, :224, :])
                                fence('MTE1_M', j)
                                if is_96 and i2 == 0 and side == 1 and j == 0: T.ascend_wait_flag('FIX_M', 2); T.ascend_wait_flag('FIX_M', 3)
                                T.gemm_blockscaled(a0[j, :, :128], b0[j, :224, :], acc[side, :, :224], transpose_B=True, SFA=as0[j, :, :2], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=0)
                                T.ascend_set_flag('M_MTE1', j)
                            if side == 0: T.ascend_set_flag('MTE1_MTE2', zslot)
                            if i2 == 29 and is_96 and side == 0: T.ascend_set_flag('MTE1_MTE2', 5)
                            elif i2 == 29 and is_96 and side == 1: T.ascend_set_flag('MTE1_MTE2', 4)
                            elif i2 == 29: T.ascend_set_flag('MTE1_MTE2', 4 + bslot)
                            elif is_96 and (i2 >= 30): pass
                            else: publish('PIPE_MTE1', 8 + bslot)
                            if i2 == 31:
                                fence('M_FIX', side)
                                T.copy(acc[side, 0:active, :224], y[0:active, n_base + seff * 224:n_base + seff * 224 + 224], unit_flag_ctrl=0, l2_cache_ctrl=fix_l2)
                        if i2 == 31: fence('FIX_S', 3); T.set_atomic_none()
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)

            with T.Vector() as sid:
                T.assume(active >= 1); T.assume(active <= m)
                z0_f16 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, active, 128), 'float16')
                y_f16 = load_argument(params, 'y', (56, active, 128), 'float16')
                z1_f16 = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
                wid = block * 2 + sid
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                for prime in T.Unroll(4, explicit=True):
                    k0 = (prime // 2) + k_half * 16; na = group * 1024 + k_half * 512 + (prime % 2) * 256 + sid * 128
                    T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[prime % 4, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                    T.ascend_set_flag('MTE2_V', prime % 4)

                for it in T.serial(64):
                    nz_s_a = T.Select((it == 50) | (it == 51), 0, it % 2)
                    T.ascend_wait_flag('MTE2_V', it % 4); T.ascend_wait_flag('MTE3_V', nz_s_a + 1)
                    nz_t128_2d(raw, it % 4, nz, nz_s_a * 1032)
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
                            T.copy(z0_f16[out_core * 2 + sid, 0:active, :], ub_f16[1, 0:active, :], l2_cache_ctrl='NORMAL_FV')
                            T.ascend_set_flag('MTE2_V', 5)
                        if (not is_96) and (it == 51):
                            T.ascend_wait_flag('V_MTE2', 5)
                            load_mid_p1_route_native(out_core, sid, ub_f16_2d, y_f16, z1_f16, active)
                            T.ascend_set_flag('MTE2_V', 5)
                    else:
                        if is_96 and it == 60:
                            load_mid_p1_route_native(out_core, sid, raw_f16_2d, y_f16, z1_f16, active)
                            T.ascend_set_flag('MTE2_V', 0)
                        else:
                            ix = (it - (61 if is_96 else 60)) + k_ahead; kb = _k2_even_first(k_off, lid, ix // 2, walk16)
                            nb = n_base + ((ix % 2) ^ dom) * 224 + sid * 112
                            T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[it % 4, :112, :], l2_cache_ctrl='NOTALLOC_KEEP')
                            T.ascend_set_flag('MTE2_V', it % 4)
                    if it == 47: T.ascend_wait_flag('MTE2_V', 5)
                    T.ascend_wait_flag('V_MTE3', it % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 2)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[it % 2, sid * 128, 0], 'w', 32), T.access_ptr(nz[nz_s_a * 1032, 0], 'r', 16512), 8, 128, 1, 128))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 2 + sid * 16); T.ascend_set_flag('MTE3_V', nz_s_a + 1)
                    if it == 50:
                        T.ascend_wait_flag('MTE3_V', 2); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1)
                        quantize_add_f16(ub_f16_2d, 0, ub_f16_2d, m, n8, 1032, scale, 0, 0, n_pairs, m + 1, not is_96)
                        if not is_96: T.ascend_set_flag('V_MTE2', 5)
                        fence('V_MTE3', 2)
                        T.copy(n8_z0[:, 0:active, :], z_4[out_core * 4 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[0, :], sfstore[out_core * 4 + sid, :], l2_cache_ctrl='NORMAL_LV')
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16); T.ascend_set_flag('MTE3_V', 2)

                T.ascend_wait_flag('MTE3_V', 1)
                for slot in T.Unroll(2, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                T.ascend_wait_flag('MTE2_V', 0 if is_96 else 5); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                if is_96:
                    quantize_add_f16(ub_f16_2d, m, raw_f16_2d, 0, n8, 0, scale, 1, 0, n_pairs, m + 1, False)
                    fence('V_MTE2', 0)
                    kb3 = _k2_even_first(k_off, lid, (3 + k_ahead) // 2, walk16); nb3 = n_base + (((3 + k_ahead) % 2) ^ dom) * 224 + sid * 112
                    T.copy(b[nb3:nb3 + 112, kb3 * 256:kb3 * 256 + 256], r8[0, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', 0)
                else:
                    quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 0, scale, 1, 0, n_pairs, m + 1, True)
                fence('V_MTE3', 1)
                T.copy(n8_z1[:, 0:active, :], z_4[out_core * 4 + 2 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                T.copy(scale[1, :], sfstore[out_core * 4 + 2 + sid, :], l2_cache_ctrl='NORMAL_LV')
                T.ascend_set_flag('MTE3_V', 1); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 12 + sid * 16)

                if is_96:
                    with T.SimdVF():
                        zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                        for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                    T.ascend_set_flag('V_MTE3', 3)

                ii_outer, ii_inner = (15, 4) if is_96 else (n_iters, 1)
                for ii_o in T.serial(ii_outer):
                    for ii_u in T.Unroll(ii_inner, explicit=True):
                        ii = ii_o * ii_inner + ii_u; step = ii + k_ahead
                        rslot = ((ii_u + 1) % 4) if is_96 else (ii % 4); bslot = ii_u if is_96 else ((step + 2) % 4)
                        nz_s = ((ii_u + 1) % 2) if is_96 else ((ii + 1) % 2); v_ev = (ii_u % 2) if is_96 else (ii % 2)
                        T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', nz_s + 1)
                        nz_t112_2d(rawbits, rslot, n8, nz_s * 904)
                        T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', v_ev)
                        if (ii_o < 14) if is_96 else (ii + 4 < n_iters):
                            T.ascend_wait_flag('V_MTE2', rslot); ix = step + 4
                            kb = _k2_even_first(k_off, lid, ix // 2, walk16); nb = n_base + (((ii_u % 2) if is_96 else (ix % 2)) ^ dom) * 224 + sid * 112
                            T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', rslot)
                        T.ascend_wait_flag('V_MTE3', v_ev); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                        if bslot < 2: T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), 8, 112, 1, 144))
                        else: T.evaluate(T.call_extern('void', 'wv_ub2l1_b_off', T.access_ptr(lhs[bslot, 0, 0], 'w', 32), 0, T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), sid))
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nz_s + 1)

                if is_96: T.ascend_wait_flag('V_MTE3', 3)
                else:
                    with T.SimdVF():
                        zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                        for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                    fence('V_MTE3', 3)
                T.copy(ub_f[0:active * 112], y_flat[wid, 0:active * 112], l2_cache_ctrl=y_l2)
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 7 + sid * 16)
                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)
                if not is_96:
                    for slot in T.Unroll(4, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + slot)

    return _compile_op(wv_fused, count, use_o3=is_96, dynamic_t=True)


# --- kernel 3: 12-slot Split-K2 (m=128, dynamic active=T in [97, 128]) ---
@lru_cache(None)
def _fused_splitk_128():
    m, walk = 128, 3; active = T.dynamic('active')
    k_ahead, n_iters, z_slots = 2, 60, 3
    fp8, count, l2_mode = 'float8_e4m3fn', 32, 'NOTALLOC_KEEP'
    adapters = slot_loads(count) + COMMON_ADAPTERS

    @T.prim_func
    def wv_fused(in_x: T.Tensor((active, 65536), 'bfloat16'), in_a: T.Tensor((16384, 4096), 'bfloat16'),
                 in_z: T.Tensor((3, 512 * m, 32), fp8), in_sf: T.Tensor((256, m), 'int16'),
                 in_b: T.Tensor((7168, 16384), fp8), in_bs: T.Tensor((256, 7168), 'int16'),
                 in_y: T.Tensor((active, 7168), 'bfloat16')):
        params = host_args(count, in_x, in_a, in_z, in_sf, in_b, in_bs, in_y)
        with T.Kernel(32) as block:
            T.assume(active >= 97); T.assume(active <= m)
            a = load_argument(params, 'a'); b = load_argument(params, 'b'); bs = load_argument(params, 'bs')
            sfstore = load_argument(params, 'sf', (128, 2 * m))
            x = load_argument(params, 'x'); y = load_argument(params, 'y'); z = load_argument(params, 'z')
            T.import_source(adapters)

            lhs = T.alloc_l1((12, m, 128), 'bfloat16'); T.annotate_layout({lhs: tilelang.layout.make_ascend_nz_layout(lhs)})
            b1 = T.alloc_l1((2, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            bs1_view = T.view(lhs, (1536, 128), dtype='int16'); as1_view = T.view(lhs, (768, m, 2), dtype='int16')
            raw = T.alloc_shared((4, 128, 128), 'bfloat16'); r8 = T.view(raw, (4, 128, 256), dtype=fp8); rawbits = T.view(raw, (4, 128, 256), dtype='uint8')
            nz = T.alloc_shared((1813, 16), 'bfloat16'); n8 = T.view(nz, (1813, 32), dtype='uint8')
            ub = T.alloc_shared((2, m, 128), 'bfloat16'); ub_f16 = T.view(ub, (2, m, 128), dtype='float16')
            ub_f16_2d = T.view(ub, (2 * m, 128), dtype='float16'); ub_f = T.view(ub, (32768,), dtype='bfloat16')
            scale = T.alloc_shared((2, 2 * m), 'int16')
            lc = T.alloc_l0c((4, m, 128), 'float32'); acc = T.view(lc, (2, m, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, m, 256), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            # Native cross-width aliases via T.address_of + T.make_tensor_from_addr
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (2, 256, 128), 'bfloat16', storage_scope=b1.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(lhs[0, 0, 0]), (3, m, 256), fp8, storage_scope=lhs.scope())
            lhs_b2_f8 = T.make_tensor_from_addr(T.address_of(lhs[4, 0, 0]), (256, 256), fp8, storage_scope=lhs.scope())
            lhs_b3_f8 = T.make_tensor_from_addr(T.address_of(lhs[6, 0, 0]), (256, 256), fp8, storage_scope=lhs.scope())
            T.annotate_layout({
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
                lhs_b2_f8: tilelang.layout.make_ascend_nz_layout(lhs_b2_f8),
                lhs_b3_f8: tilelang.layout.make_ascend_nz_layout(lhs_b3_f8),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, m, 128), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 128, 128), 'bfloat16', storage_scope=b0.scope())
            z0_f16 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, active, 128), 'float16')
            y_f16 = load_argument(params, 'y', (56, active, 128), 'float16')
            z1_f16 = T.make_tensor_from_addr(T.address_of(z[1, 0, 0]), (16, active, 128), 'float16')
            z_4 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (128, 4, active, 32), fp8)
            n8_z0 = T.make_tensor_from_addr(T.address_of(n8[0, 0]), (4, 259, 32), fp8, storage_scope=n8.scope())
            n8_z1 = T.make_tensor_from_addr(T.address_of(n8[128, 0]), (4, 259, 32), fp8, storage_scope=n8.scope())
            y_flat = load_argument(params, 'y', (64, active * 112), 'bfloat16')

            dom = block // 16; lid = block % 16; core = dom * 16 + (lid % 4) * 4 + lid // 4
            group = core // 2; k_half = core % 2; out_core = group * 2 + (1 ^ k_half)
            n_base = ((lid + dom * 8) % 16) * 448; k_off = dom * 32
            n_pairs = (active + 1) // 2; y_zero_vecs = (active * 112 + 127) // 128

            with T.Cube():
                T.assume(active >= 97); T.assume(active <= m)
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
                                T.copy(lhs[i % 12, :, :], a0_bf[i % 2, :, :])
                                if i < 4: T.ascend_set_flag('MTE1_MTE2', i)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                            fence('MTE1_M', h)
                            T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[p * 2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', h)
                            if i == 15:
                                fence('M_FIX', p * 2 + h)
                                fix_mid_route_128(p, core, h, lc, y, z, active, m, 0, 1)
                                T.ascend_set_flag('FIX_M', p * 2 + h)
                T.ascend_sync_inter_arrive('PIPE_FIX', 1)

                for i in T.serial(16):
                    k = 15 - i; bslot = i % 2
                    if i == 8: T.ascend_sync_inter_wait('PIPE_FIX', 1); publish('PIPE_FIX', 6)
                    if i >= 12: T.ascend_wait_flag('MTE2_MTE1', k)
                    for h in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag('M_MTE1', h)
                        if h == 0:
                            T.copy(lhs[k % 12, :, :], a0_bf[i % 2, :, :])
                            if i < 4:
                                pk = 3 - i; fence('MTE1_MTE2', pk)
                                T.copy(x[0:active, x_base + pk * 128:x_base + pk * 128 + 128], lhs[pk, 0:active, :], l2_cache_ctrl=l2_mode)
                                T.ascend_set_flag('MTE2_MTE1', pk)
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        T.copy(b1_bf[bslot, h * 128:h * 128 + 128, :], b0_bf[h, :, :], transpose=False)
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + bslot + 16 * h)
                        fence('MTE1_M', h)
                        if i == 0: T.ascend_wait_flag('FIX_M', h)
                        T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                        T.ascend_set_flag('M_MTE1', h)
                        if i == 15:
                            fence('M_FIX', h)
                            T.evaluate(T.call_extern('void', 'wv_fix_ub_f16_nouf', T.access_ptr(ub_f16[0, 0, 0], 'w', m * 128), T.access_ptr(lc[h, 0, 0], 'r', m * 128), active, m, h))
                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h); T.ascend_set_flag('FIX_M', h)

                xs0 = dom; xs1 = 1 ^ dom
                for i in T.serial(16):
                    k = i; bslot = i % 2
                    if i == 10: both('PIPE_FIX', 3); T.ascend_sync_inter_arrive('PIPE_FIX', 2)
                    if i == 12:
                        T.ascend_wait_flag('MTE1_MTE2', 4)
                        T.copy(bs[dom * 128:dom * 128 + 128, n_base:n_base + 448], bs1_view[1024:1472, :], transpose=True, l2_cache_ctrl=l2_mode)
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
                            T.copy(lhs[k % 12, :, :], a0_bf[i % 2, :, :])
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
                        T.gemm(a0_bf[i % 2, :, :], b0_bf[h, :, :], lc[2 + h, :, :], transpose_B=True, clear_accum=(i == 0), unit_flag_ctrl=0)
                        T.ascend_set_flag('M_MTE1', h)
                        if i == 15:
                            fence('M_FIX', 2 + h)
                            T.evaluate(T.call_extern('void', 'wv_fix_ub_f16_nouf', T.access_ptr(ub_f16[1, 0, 0], 'w', m * 128), T.access_ptr(lc[2 + h, 0, 0], 'r', m * 128), active, m, h))
                            T.ascend_set_flag('FIX_M', 2 + h); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 3 + 16 * h)

                for slot in T.Unroll(z_slots, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                publish('PIPE_MTE1', 8); publish('PIPE_MTE1', 9)
                T.ascend_sync_inter_wait('PIPE_MTE2', 2); as_base = 192
                for zp in T.Unroll(z_slots - 1, explicit=True):
                    k2_p = k_off + ((lid + zp * walk) % 16) * 2
                    T.ascend_wait_flag('MTE1_MTE2', zp)
                    T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[zp, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k2_p * 8 * active, 0], 'r', active * 256), active, m, 1))
                    T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1_view[as_base + zp * 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_p * 2, 0], 'r', m * 4), m * 8, 1))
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
                        T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[nslot, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k2_n * 8 * active, 0], 'r', active * 256), active, m, 1))
                        T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1_view[as_base + nslot * 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[k2_n * 2, 0], 'r', m * 4), m * 8, 1))
                        T.ascend_set_flag('MTE2_MTE1', nslot)
                    if i2 == 30:
                        kb_last = k_off + ((lid + 15 * walk) % 16) * 2 + 1
                        T.ascend_wait_flag('MTE1_MTE2', 5); T.copy(b[n_base + xs0 * 224:n_base + xs0 * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[0, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 6)
                        T.ascend_wait_flag('MTE1_MTE2', 4); T.copy(b[n_base + xs1 * 224:n_base + xs1 * 224 + 224, kb_last * 256:kb_last * 256 + 256], b1[1, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 4)
                    T.ascend_wait_flag('MTE2_MTE1', zslot)
                    if i2 == 30: both('PIPE_FIX', 7); T.ascend_sync_inter_arrive('PIPE_FIX', 3)
                    if i2 == 31: T.ascend_sync_inter_wait('PIPE_FIX', 3); T.set_atomic('add', 'bfloat16')

                    for side in T.Unroll(2, explicit=True):
                        xside = side ^ dom; step = i2 * 2 + side; bslot = (step + 2) % 4
                        if i2 == 0 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                        elif i2 == 0 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 5)
                        elif i2 == 31 and side == 0: T.ascend_wait_flag('MTE2_MTE1', 6)
                        elif i2 == 31 and side == 1: T.ascend_wait_flag('MTE2_MTE1', 4)
                        else: both('PIPE_MTE1', 8 + bslot)
                        if i2 == 0 and side == 1: T.ascend_wait_flag('FIX_M', 2); T.ascend_wait_flag('FIX_M', 3)
                        for j in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', j)
                            if side == 0:
                                T.copy(lhs_a_f8[zslot, :, j * 128:j * 128 + 128], a0[j, :, :128])
                                T.copy(as1_view[as_base + zslot * 2 + j, :, :], as0[j, :, :2])
                            if bslot < 2: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                            elif bslot == 2: T.copy(lhs_b2_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                            else: T.copy(lhs_b3_f8[:224, j * 128:j * 128 + 128], b0[j, :224, :])
                            if xside == 0: T.copy(bs1_view[1024:1248, k_loc * 4 + j * 2:k_loc * 4 + j * 2 + 2], bs0[j, :224, :])
                            else: T.copy(bs1_view[1248:1472, k_loc * 4 + j * 2:k_loc * 4 + j * 2 + 2], bs0[j, :224, :])
                            fence('MTE1_M', j)
                            T.gemm_blockscaled(a0[j, :, :128], b0[j, :224, :], acc[side, :, :224], transpose_B=True, SFA=as0[j, :, :2], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=0)
                            T.ascend_set_flag('M_MTE1', j)
                        if side == 0: T.ascend_set_flag('MTE1_MTE2', zslot)
                        if i2 == 29 and side == 0: T.ascend_set_flag('MTE1_MTE2', 5)
                        elif i2 == 29 and side == 1: T.ascend_set_flag('MTE1_MTE2', 4)
                        elif step + 4 < 62: publish('PIPE_MTE1', 8 + bslot)
                        if i2 == 31:
                            fence('M_FIX', side)
                            T.evaluate(T.call_extern('void', 'wv_fix_bf16_l2', T.access_ptr(y[0, n_base + xside * 224], 'rw', active * 224), T.access_ptr(acc[side, 0, 0], 'r', m * 224), 224, active, 7168, m, 1, 0))
                    if i2 == 31: fence('FIX_S', 3); T.set_atomic_none()
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)
                for slot in T.Unroll(z_slots, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)

            with T.Vector() as sid:
                T.assume(active >= 97); T.assume(active <= m)
                wid = block * 2 + sid; T.ascend_set_flag('MTE3_V', 1)
                nb0_top = n_base + dom * 224 + sid * 112; nb1_top = n_base + (1 ^ dom) * 224 + sid * 112
                for prime in T.Unroll(4, explicit=True):
                    k0 = (prime // 2) + k_half * 16; na = group * 1024 + k_half * 512 + (prime % 2) * 256 + sid * 128
                    T.copy(a[na:na + 128, k0 * 128:k0 * 128 + 128], raw[prime, :, :], l2_cache_ctrl=l2_mode)
                    T.ascend_set_flag('MTE2_V', prime)

                for it in T.serial(64):
                    rslot = it % 4; T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', 1)
                    nz_t128_2d(raw, rslot, nz, 0)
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
                        T.copy(z0_f16[out_core * 2 + sid, 0:active, :], ub_f16[1, 0:active, :], l2_cache_ctrl='NORMAL_FV')
                        T.ascend_set_flag('MTE2_V', 6)
                    if it == 48: T.ascend_wait_flag('MTE2_V', 6)
                    if it == 58:
                        T.ascend_wait_flag('V_MTE2', 5)
                        load_mid_p1_route_native(out_core, sid, ub_f16_2d, y_f16, z1_f16, active)
                        T.ascend_set_flag('MTE2_V', 5)
                    T.ascend_wait_flag('V_MTE3', 0); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 2)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[it % 2, sid * 128, 0], 'w', 32), T.access_ptr(nz[0, 0], 'r', 16512), 8, 128, 1, 128))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 2 + sid * 16); T.ascend_set_flag('MTE3_V', 1)
                    if it == 52:
                        T.ascend_wait_flag('MTE3_V', 1); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1)
                        quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 0, scale, 0, 0, 32, 259, False)
                        quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 0, scale, 0, 32, n_pairs - 32, 259, False)
                        T.ascend_set_flag('V_MTE2', 5); fence('V_MTE3', 2)
                        T.copy(n8_z0[:, 0:active, :], z_4[out_core * 4 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(scale[0, :], sfstore[out_core * 4 + sid, :], l2_cache_ctrl='NORMAL_LV')
                        fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16); T.ascend_set_flag('MTE3_V', 1)

                T.ascend_wait_flag('MTE3_V', 1)
                for slot in T.Unroll(2, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                T.ascend_wait_flag('MTE2_V', 5); T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 128, scale, 1, 0, 32, 259, False)
                quantize_add_f16(ub_f16_2d, m, ub_f16_2d, 0, n8, 128, scale, 1, 32, n_pairs - 32, 259, False)
                fence('V_MTE3', 2)
                T.copy(n8_z1[:, 0:active, :], z_4[out_core * 4 + 2 + sid, :, 0:active, :], l2_cache_ctrl='NORMAL_LV')
                T.copy(scale[1, :], sfstore[out_core * 4 + 2 + sid, :], l2_cache_ctrl='NORMAL_LV')
                fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)

                T.ascend_set_flag('MTE3_V', 1); T.ascend_set_flag('MTE3_V', 2)
                for ii in T.serial(n_iters):
                    step = ii + k_ahead; rslot = ii % 4; bslot = (step + 2) % 4; nz_s = ii % 2
                    T.ascend_wait_flag('MTE2_V', rslot); T.ascend_wait_flag('MTE3_V', nz_s + 1)
                    nz_t112_2d(rawbits, rslot, n8, nz_s * 904)
                    T.ascend_set_flag('V_MTE2', rslot); T.ascend_set_flag('V_MTE3', nz_s)
                    if ii + 4 < n_iters:
                        T.ascend_wait_flag('V_MTE2', rslot); ix = step + 4; i2_p = ix // 2
                        kb = k_off + ((lid + (i2_p % 16) * walk) % 16) * 2 + (i2_p // 16)
                        nb = T.Select(ix % 2 == 0, nb0_top, nb1_top)
                        T.copy(b[nb:nb + 112, kb * 256:kb * 256 + 256], r8[rslot, :112, :], l2_cache_ctrl=l2_mode)
                        T.ascend_set_flag('MTE2_V', rslot)
                    T.ascend_wait_flag('V_MTE3', nz_s); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                    if bslot < 2: T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), 8, 112, 1, 144))
                    elif bslot == 2: T.evaluate(T.call_extern('void', 'wv_ub2l1_b_off', T.access_ptr(lhs[4, 0, 0], 'w', 32), 0, T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), sid))
                    else: T.evaluate(T.call_extern('void', 'wv_ub2l1_b_off', T.access_ptr(lhs[6, 0, 0], 'w', 32), 0, T.access_ptr(n8[nz_s * 904, 0], 'r', 28928), sid))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nz_s + 1)

                with T.SimdVF():
                    zv = T.simd.vdup(T.bfloat16(0.0), 'bfloat16')
                    for zi in T.serial(y_zero_vecs): T.simd.vsstb(zv, ub_f[zi * 128], 1 << 16)
                fence('V_MTE3', 3)
                T.copy(ub_f[0:active * 112], y_flat[wid, 0:active * 112], l2_cache_ctrl='NORMAL_LV')
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 7 + sid * 16)
                for slot in T.Unroll(4, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                T.ascend_wait_flag('MTE3_V', 1); T.ascend_wait_flag('MTE3_V', 2)

    return _compile_op(wv_fused, count, use_o3=False, dynamic_t=True)


# --- kernel 4: 4-stage fused (m in {144..256}, dynamic active=T in (m-16, m]) ---
@lru_cache(None)
def _fused_four(m):
    assert m in (144, 160, 176, 192, 208, 224, 240, 256)
    active = T.dynamic('active')
    half, fp8, count = 32, 'float8_e4m3fn', 32
    adapters = slot_loads(count) + COMMON_ADAPTERS

    @T.prim_func
    def wv_fused(in_x: T.Tensor((active, 65536), 'bfloat16'), in_a: T.Tensor((16384, 4096), 'bfloat16'),
                 in_z: T.Tensor((1, 512 * m, 32), fp8), in_sf: T.Tensor((256, m), 'int16'),
                 in_b: T.Tensor((7168, 16384), fp8), in_bs: T.Tensor((256, 7168), 'int16'),
                 in_y: T.Tensor((active, 7168), 'bfloat16')):
        params = host_args(count, in_x, in_a, in_z, in_sf, in_b, in_bs, in_y)
        with T.Kernel(32) as block:
            T.assume(active >= 1); T.assume(active <= m)
            a = load_argument(params, 'a'); b = load_argument(params, 'b'); bs = load_argument(params, 'bs')
            sfstore = load_argument(params, 'sf', (1, 64 * m // 16, 64))
            x = load_argument(params, 'x'); y = load_argument(params, 'y'); z = load_argument(params, 'z')
            T.import_source(adapters)

            lhs = T.alloc_l1((3, m, 128), 'bfloat16'); T.annotate_layout({lhs: tilelang.layout.make_ascend_nz_layout(lhs)})
            raw = T.alloc_shared((2, 128, 128), 'bfloat16'); r8 = T.view(raw, (2, 128, 256), dtype=fp8); rawbits = T.view(raw, (2, 128, 256), dtype='uint8')
            nz = T.alloc_shared((2, 8, 129, 16), 'bfloat16'); n8 = T.view(nz, (2, 8, 129, 32), dtype='uint8')
            ub = T.alloc_shared((m, 128), 'bfloat16'); payload = T.alloc_shared((4, m + 1, 32), fp8)
            p2 = T.view(payload, (4, (m + 1) * 32), dtype=fp8); z2 = T.view(z, (1, 512, m * 32), dtype=fp8)
            scale = T.alloc_shared((2, m), 'int16'); sflocal = T.view(scale, (m // 16, 32), dtype='int16')
            b1 = T.alloc_l1((3, 256, 256), fp8); as1 = T.alloc_l1((3, m, 4), 'int16'); bs1 = T.alloc_l1((224, 256), 'int16')
            lc = T.alloc_l0c((2, m, 128), 'float32'); acc = T.view(lc, (m, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, m, 128), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            # Native cross-width L1 / L0A / L0B aliases via T.address_of + T.make_tensor_from_addr
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (3, 256, 128), 'bfloat16', storage_scope=b1.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(lhs[0, 0, 0]), (3, m, 256), fp8, storage_scope=lhs.scope())
            T.annotate_layout({
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, m, 64), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 2, 128, 64), 'bfloat16', storage_scope=b0.scope())
            core = block; group = core // 4

            with T.Cube():
                T.assume(active >= 1); T.assume(active <= m)
                T.set_mmad_direction('n')
                for slot in T.Unroll(3, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1); T.ascend_set_flag('FIX_M', 0)
                for slot in T.Unroll(3, explicit=True): publish('PIPE_MTE1', 4 + slot)
                for wave in T.serial(2):
                    T.ascend_wait_flag('FIX_M', 0)
                    for i in T.serial(32):
                        if (wave == 1) and (i == 20): both('PIPE_MTE2', 3); T.ascend_sync_inter_arrive('PIPE_MTE2', 1)
                        start = (group + wave * 8) * 4096 + i * 128; slot3 = (wave * 32 + i) % 3
                        T.ascend_wait_flag('MTE1_MTE2', slot3)
                        T.copy(x[0:active, start:start + 128], lhs[slot3, 0:active, :], l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_set_flag('MTE2_MTE1', slot3)
                        if wave == 1 and i == 31: T.copy(bs[:, core * 224:core * 224 + 224], bs1, transpose=True, l2_cache_ctrl='NOTALLOC_KEEP')
                        T.ascend_wait_flag('MTE2_MTE1', slot3)
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + slot3 + h * 16)
                            for d in T.Unroll(2, explicit=True):
                                if h == 0:
                                    T.ascend_wait_flag('M_MTE1', d)
                                    T.copy(lhs[slot3, :, d * 64:d * 64 + 64], a0_bf[d, :, :])
                                T.copy(b1_bf[slot3, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                fence('MTE1_M', h * 2 + d)
                                T.gemm(a0_bf[d, :, :], b0_bf[d, h, :, :], lc[h, :, :], transpose_B=True, clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=T.Select((i == 31) & (d == 1), 3, 2))
                                if h == 1: T.ascend_set_flag('M_MTE1', d)
                            if h == 0: T.ascend_set_flag('MTE1_MTE2', slot3)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + slot3 + h * 16)
                            if i == 31:
                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                if h == 0: T.copy(lc[0, :, :], ub, sub_blockid=0, unit_flag_ctrl=3)
                                else: T.copy(lc[1, :, :], ub, sub_blockid=1, unit_flag_ctrl=3)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h)
                    T.ascend_set_flag('FIX_M', 0)
                T.ascend_wait_flag('FIX_M', 0)
                for slot in T.Unroll(3, explicit=True): publish('PIPE_MTE1', 8 + slot)
                T.ascend_sync_inter_wait('PIPE_MTE2', 1); n = core * 224; k2_0 = core % half
                T.ascend_wait_flag('MTE1_MTE2', 0)
                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[0, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k2_0 * 8 * m, 0], 'r', m * 256), m, m, 0))
                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[0, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k2_0 * (m // 16), 0], 'r', m * 4), m * 8, 0))
                T.ascend_set_flag('MTE2_MTE1', 0)
                for i2 in T.serial(64):
                    if i2 == 21: both('PIPE_MTE2', 2); T.ascend_sync_inter_arrive('PIPE_MTE2', 0)
                    if i2 == 30: T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                    if i2 < 63:
                        pk = (core + (i2 + 1)) % half + ((i2 + 1) // half) * half
                        T.ascend_wait_flag('MTE1_MTE2', (i2 + 1) % 3)
                        T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[(i2 + 1) % 3, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, pk * 8 * m, 0], 'r', m * 256), m, m, 0))
                        T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[(i2 + 1) % 3, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, pk * (m // 16), 0], 'r', m * 4), m * 8, 0))
                        T.ascend_set_flag('MTE2_MTE1', (i2 + 1) % 3)
                    k2 = (core + i2) % half + (i2 // half) * half
                    both('PIPE_MTE1', 8 + i2 % 3); T.ascend_wait_flag('MTE2_MTE1', i2 % 3)
                    for j in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag('M_MTE1', j)
                        T.copy(lhs_a_f8[i2 % 3, :, j * 128:j * 128 + 128], a0[j, :, :])
                        T.copy(b1[i2 % 3, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                        T.copy(as1[i2 % 3, :, j * 2:j * 2 + 2], as0[j, :, :])
                        T.copy(bs1[:, k2 * 4 + j * 2:k2 * 4 + j * 2 + 2], bs0[j, :224, :])
                        fence('MTE1_M', j)
                        T.gemm_blockscaled(a0[j, :, :], b0[j, :224, :], acc[:, :224], transpose_B=True, SFA=as0[j, :, :], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=T.Select((i2 == 63) & (j == 1), 3, 2))
                        T.ascend_set_flag('M_MTE1', j)
                    T.ascend_set_flag('MTE1_MTE2', i2 % 3); publish('PIPE_MTE1', 8 + i2 % 3)
                if core % 2 == 0:
                    T.copy(acc[0:active, :192], y[0:active, n:n + 192], unit_flag_ctrl=3, l2_cache_ctrl='NORMAL_FV')
                    T.evaluate(T.call_extern('void', 'wv_fix_tail', T.access_ptr(y[0, n + 192], 'w', 32), T.access_ptr(acc[0, 0], 'r', m * 224), 192, m, active, 0))
                else:
                    T.copy(acc[0:active, :32], y[0:active, n:n + 32], unit_flag_ctrl=3, l2_cache_ctrl='NORMAL_FV')
                    T.evaluate(T.call_extern('void', 'wv_fix_tail', T.access_ptr(y[0, n + 32], 'w', 192), T.access_ptr(acc[0, 0], 'r', m * 224), 32, m, active, 0))
                fence('FIX_M', 2); T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)
                for slot in T.Unroll(3, explicit=True): T.ascend_wait_flag('MTE1_MTE2', slot)

            with T.Vector() as sid:
                T.assume(active >= 1); T.assume(active <= m)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('V_MTE2', slot); T.ascend_set_flag('MTE3_V', slot + 1)
                T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                for it in T.serial(64):
                    k = it % 32; T.ascend_wait_flag('V_MTE2', it % 2)
                    T.copy(a[(core + (it // 32) * 32) * 256 + sid * 128:(core + (it // 32) * 32) * 256 + sid * 128 + 128, k * 128:k * 128 + 128], raw[it % 2, :, :], l2_cache_ctrl='NOTALLOC_KEEP')
                    fence('MTE2_V', it % 2); T.ascend_wait_flag('MTE3_V', it % 2 + 1)
                    with T.SimdVF():
                        for r in T.serial(128): T.simd.vsstb(T.simd.vld(raw[it % 2, r, 0]), nz[it % 2, 0, r, 0], 129 << 16)
                    T.ascend_set_flag('V_MTE2', it % 2); fence('V_MTE3', it % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % 3)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[it % 3, sid * 128, 0], 'w', 32), T.access_ptr(nz[it % 2, 0, 0, 0], 'r', 16512), 8, 128, 1, 128))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % 3 + sid * 16); T.ascend_set_flag('MTE3_V', it % 2 + 1)
                    if it == 38:
                        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); quantize_pair_slice(ub, payload, scale, 0, m // 2, m)
                        fence('V_MTE3', 0); ofs = core * 8 + sid * 4; sfo = core * (m // 16)
                        T.copy(p2[:, :m * 32], z2[0, ofs:ofs + 4, :], l2_cache_ctrl='NORMAL_FV')
                        T.copy(sflocal, sfstore[0, sfo:sfo + m // 16, sid * 32:sid * 32 + 32], l2_cache_ctrl='NORMAL_FV')
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16); fence('MTE3_V', 0); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('V_MTE2', slot); T.ascend_wait_flag('MTE3_V', slot + 1)
                for slot in T.Unroll(3, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                for head in T.Unroll(2, explicit=True):
                    kk = (core + head) % half + (head // half) * half; nn = core * 224 + sid * 112
                    T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[head % 2, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', head % 2)
                for slot in T.Unroll(2, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                for ii in T.serial(64):
                    T.ascend_wait_flag('MTE2_V', ii % 2); T.ascend_wait_flag('MTE3_V', ii % 2 + 1)
                    with T.SimdVF():
                        for rr in T.serial(112): T.simd.vsstb(T.simd.vld(rawbits[ii % 2, rr, 0]), n8[ii % 2, 0, rr, 0], 129 << 16)
                    T.ascend_set_flag('V_MTE2', ii % 2); T.ascend_set_flag('V_MTE3', ii % 2)
                    if ii < 62:
                        T.ascend_wait_flag('V_MTE2', ii % 2); kk = (core + (ii + 2)) % half + ((ii + 2) // half) * half; nn = core * 224 + sid * 112
                        T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[(ii + 2) % 2, :112, :], l2_cache_ctrl='NOTALLOC_KEEP'); T.ascend_set_flag('MTE2_V', (ii + 2) % 2)
                    T.ascend_wait_flag('V_MTE3', ii % 2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + ii % 3)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[ii % 3, sid * 112, 0], 'w', 32), T.access_ptr(n8[ii % 2, 0, 0, 0], 'r', 33024), 8, 112, 17, 144))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + ii % 3 + sid * 16); T.ascend_set_flag('MTE3_V', ii % 2 + 1)
                    if ii == 6:
                        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); quantize_pair_slice(ub, payload, scale, 0, m // 2, m)
                        fence('V_MTE3', 0); ofs = (core + 32) * 8 + sid * 4; sfo = (core + 32) * (m // 16)
                        T.copy(p2[:, :m * 32], z2[0, ofs:ofs + 4, :], l2_cache_ctrl='NORMAL_FV')
                        T.copy(sflocal, sfstore[0, sfo:sfo + m // 16, sid * 32:sid * 32 + 32], l2_cache_ctrl='NORMAL_FV')
                        fence('MTE3_V', 0); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)
                for slot in T.Unroll(2, explicit=True): T.ascend_wait_flag('V_MTE2', slot); T.ascend_wait_flag('MTE3_V', slot + 1)
                for slot in T.Unroll(3, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + slot)

    return _compile_op(wv_fused, count, use_o3=False, dynamic_t=True)


# --- kernel 5: 4-chunk K-Outer N-Inner drain (exact T in {160, 192, 320, 384}) ---
_DRAIN_CFG = {
    160: dict(s=2, raw_slots=3, x_prime=2, walk=5, stagger=0, early_z=False, z_l2m=0, y_l2='NORMAL_LV', tail_aic=0),
    192: dict(s=1, raw_slots=2, x_prime=1, walk=7, stagger=2, early_z=True,  z_l2m=1, y_l2='NORMAL_FV', tail_aic=0),
    320: dict(s=2, raw_slots=3, x_prime=2, walk=5, stagger=2, early_z=True,  z_l2m=0, y_l2='NORMAL_LV', tail_aic=0),
    384: dict(s=1, raw_slots=2, x_prime=1, walk=5, stagger=2, early_z=True,  z_l2m=1, y_l2='NORMAL_LV', tail_aic=2),
}


@lru_cache(None)
def _fused_drain(t):
    assert t in _DRAIN_CFG
    cfg = _DRAIN_CFG[t]
    s, raw_slots, x_prime = cfg['s'], cfg['raw_slots'], cfg['x_prime']
    walk, stagger, early_z = cfg['walk'], cfg['stagger'], cfg['early_z']
    z_l2m, y_l2, tail_aic = cfg['z_l2m'], cfg['y_l2'], cfg['tail_aic']
    y_l2m = 0 if y_l2 == 'NORMAL_FV' else 1
    tiles = 2 if t in (320, 384) else 1; m = t // tiles; fp8, count = 'float8_e4m3fn', 32
    b1_slots = 3 if m == 160 else 2; s2_b_slots, s2_nz_slots = 3, 2
    nz_slots_s1 = 1 if (m == 192 or raw_slots == 3) else 2
    s1_steps = tiles * 64; s2_steps = tiles * 64; s2_aiv_steps = s2_steps - tail_aic
    bar1_step = 88 if tiles == 2 else 60; rem0 = max(0, 8 - x_prime - 2 * s)
    as_base = (152 if m == 192 else 180) if early_z else 448; z_ahead = 3 if early_z else 2
    l2_mode = 'NOTALLOC_KEEP'; adapters = slot_loads(count) + COMMON_ADAPTERS

    def map_k2(core, ni2):
        return (core + ni2 * walk) % 64 if tiles == 2 else ((core + (ni2 % 32) * walk) % 32) * 2 + (ni2 // 32)

    @T.prim_func
    def wv_fused(in_x: T.Tensor((t, 65536), 'bfloat16'), in_a: T.Tensor((16384, 4096), 'bfloat16'),
                 in_z: T.Tensor((tiles, 512 * m, 32), fp8), in_sf: T.Tensor((256, t), 'int16'),
                 in_b: T.Tensor((7168, 16384), fp8), in_bs: T.Tensor((256, 7168), 'int16'),
                 in_y: T.Tensor((t, 7168), 'bfloat16')):
        params = host_args(count, in_x, in_a, in_z, in_sf, in_b, in_bs, in_y)
        with T.Kernel(32) as block:
            a = load_argument(params, 'a'); b = load_argument(params, 'b'); bs = load_argument(params, 'bs')
            sfstore = load_argument(params, 'sf', (tiles, 128, 2 * m))
            x = load_argument(params, 'x'); y = load_argument(params, 'y'); z = load_argument(params, 'z')
            T.import_source(adapters)

            lhs = T.alloc_l1((8, m, 128), 'bfloat16'); T.annotate_layout({lhs: tilelang.layout.make_ascend_nz_layout(lhs)})
            b1 = T.alloc_l1((b1_slots, 256, 256), fp8); T.annotate_layout({b1: tilelang.layout.make_ascend_nz_layout(b1)})
            as1 = T.view(lhs, (512, m, 2), dtype='int16')
            raw = T.alloc_shared((raw_slots, 128, 128), 'bfloat16'); r8 = T.view(raw, (raw_slots, 128, 256), dtype=fp8); rawbits = T.view(raw, (raw_slots, 128, 256), dtype='uint8')
            nz = T.alloc_shared((nz_slots_s1, 8, 129, 16), 'bfloat16'); n8 = T.view(nz, (nz_slots_s1, 8, 129, 32), dtype='uint8')
            ub_acc0 = T.alloc_shared((m, 128), 'float16'); ub_acc1 = T.alloc_shared((m, 128), 'float16'); ub_tmp = T.alloc_shared((m, 128), 'float16')
            ub_acc0_bf = T.view(ub_acc0, (m, 128), dtype='bfloat16'); ub_acc1_bf = T.view(ub_acc1, (m, 128), dtype='bfloat16'); ub_tmp_bf = T.view(ub_tmp, (m, 128), dtype='bfloat16')
            n8_alt = T.view(ub_acc0, (m * 8, 32), dtype='uint8'); payload_v = T.view(ub_tmp, (1, m * 8, 32), dtype=fp8)
            scale = T.alloc_shared((2, m), 'int16'); sfrow = T.view(scale, (1, 2 * m), dtype='int16')
            lc = T.alloc_l0c((2, m, 128), 'float32'); acc = T.view(lc, (m, 256), dtype='float32')
            T.annotate_layout({acc: tilelang.layout.make_ascend_l0c_layout(acc)})
            a0 = T.alloc_l0a((2, m, 128), fp8); b0 = T.alloc_l0b((2, 256, 128), fp8)
            as0 = T.alloc_l0a_sf(a0, sf_dtype='int16'); bs0 = T.alloc_l0b_sf(b0, sf_dtype='int16')

            # Native cross-width L1 / L0A / L0B / UB / GM aliases via T.address_of + T.make_tensor_from_addr
            b1_bf = T.make_tensor_from_addr(T.address_of(b1[0, 0, 0]), (b1_slots, 256, 128), 'bfloat16', storage_scope=b1.scope())
            lhs_a_f8 = T.make_tensor_from_addr(T.address_of(lhs[4, 0, 0]), (3, m, 256), fp8, storage_scope=lhs.scope())
            T.annotate_layout({
                b1_bf: tilelang.layout.make_ascend_nz_layout(b1_bf),
                lhs_a_f8: tilelang.layout.make_ascend_nz_layout(lhs_a_f8),
            })
            a0_bf = T.make_tensor_from_addr(T.address_of(a0[0, 0, 0]), (2, m, 64), 'bfloat16', storage_scope=a0.scope())
            b0_bf = T.make_tensor_from_addr(T.address_of(b0[0, 0, 0]), (2, 2, 128, 64), 'bfloat16', storage_scope=b0.scope())
            pv_z = T.make_tensor_from_addr(T.address_of(payload_v[0, 0, 0]), (4, m + 1, 32), fp8, storage_scope=payload_v.scope())
            z_4 = T.make_tensor_from_addr(T.address_of(z[0, 0, 0]), (tiles, 128, 4, m, 32), fp8)

            core = block; group = core // 2; n = core * 224; k0 = map_k2(core, 0)
            kc_off = (core % 2) * 2 if stagger == 2 else 0; kc0_act = kc_off; kc1_act = (1 + kc_off) % 4

            with T.Cube():
                T.set_mmad_direction('n')
                for slot in T.Unroll(8, explicit=True): T.ascend_set_flag('MTE1_MTE2', slot)
                T.ascend_set_flag('M_MTE1', 0); T.ascend_set_flag('M_MTE1', 1); T.ascend_set_flag('FIX_M', 0); T.ascend_set_flag('FIX_M', 1)
                for slot in T.Unroll(b1_slots, explicit=True): publish('PIPE_MTE1', 4 + slot)
                for px in T.Unroll(x_prime, explicit=True):
                    T.ascend_wait_flag('MTE1_MTE2', px); pk0 = kc0_act * 8 + px
                    T.copy(x[0:m, group * 4096 + pk0 * 128:group * 4096 + pk0 * 128 + 128], lhs[px, :, :], l2_cache_ctrl=l2_mode)
                    T.ascend_set_flag('MTE2_MTE1', px)

                for pass_idx in T.Unroll(2, explicit=True):
                    for i in T.serial(s):
                        step = pass_idx * s + i; nk = x_prime + step
                        if nk < 8:
                            T.ascend_wait_flag('MTE1_MTE2', nk); pk_n = kc0_act * 8 + nk
                            T.copy(x[0:m, group * 4096 + pk_n * 128:group * 4096 + pk_n * 128 + 128], lhs[nk, :, :], l2_cache_ctrl=l2_mode)
                            T.ascend_set_flag('MTE2_MTE1', nk)
                        if pass_idx == 0: T.ascend_wait_flag('MTE2_MTE1', i)
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                            for d in T.Unroll(2, explicit=True):
                                if h == 0:
                                    T.ascend_wait_flag('M_MTE1', d)
                                    T.copy(lhs[i, :, d * 64:d * 64 + 64], a0_bf[d, :, :])
                                T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                fence('MTE1_M', h * 2 + d)
                                if i == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                T.gemm(a0_bf[d, :, :], b0_bf[d, h, :, :], lc[h, :, :], transpose_B=True, clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=0)
                                if h == 1: T.ascend_set_flag('M_MTE1', d)
                            if pass_idx == 1 and h == 0: T.ascend_set_flag('MTE1_MTE2', i)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                            if i == s - 1:
                                fence('M_FIX', h)
                                if pass_idx == 0:
                                    if h == 0: T.copy(lc[0, :, :], ub_acc0, sub_blockid=0, unit_flag_ctrl=0)
                                    else: T.copy(lc[1, :, :], ub_acc0, sub_blockid=1, unit_flag_ctrl=0)
                                else:
                                    if h == 0: T.copy(lc[0, :, :], ub_acc1, sub_blockid=0, unit_flag_ctrl=0)
                                    else: T.copy(lc[1, :, :], ub_acc1, sub_blockid=1, unit_flag_ctrl=0)
                                T.ascend_set_flag('FIX_M', h)

                for pass_idx in T.Unroll(2, explicit=True):
                    for j in T.serial(8 - s):
                        i = s + j; step = (2 * s if pass_idx == 0 else 8 + s) + j
                        if pass_idx == 0:
                            if j < rem0:
                                nk = x_prime + 2 * s + j; pk_n = kc0_act * 8 + nk; T.ascend_wait_flag('MTE1_MTE2', nk)
                                T.copy(x[0:m, group * 4096 + pk_n * 128:group * 4096 + pk_n * 128 + 128], lhs[nk, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', nk)
                            elif j - rem0 < s:
                                sl = j - rem0; nk1 = kc1_act * 8 + sl; T.ascend_wait_flag('MTE1_MTE2', sl)
                                T.copy(x[0:m, group * 4096 + nk1 * 128:group * 4096 + nk1 * 128 + 128], lhs[sl, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', sl)
                            T.ascend_wait_flag('MTE2_MTE1', i)
                        for h in T.Unroll(2, explicit=True):
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                            for d in T.Unroll(2, explicit=True):
                                if h == 0:
                                    T.ascend_wait_flag('M_MTE1', d)
                                    T.copy(lhs[i, :, d * 64:d * 64 + 64], a0_bf[d, :, :])
                                T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                fence('MTE1_M', h * 2 + d)
                                if j == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                T.gemm(a0_bf[d, :, :], b0_bf[d, h, :, :], lc[h, :, :], transpose_B=True, clear_accum=(j == 0) & (d == 0), unit_flag_ctrl=0)
                                if h == 1: T.ascend_set_flag('M_MTE1', d)
                            if pass_idx == 1 and h == 0:
                                fence('MTE1_MTE2', i); nk1 = kc1_act * 8 + i
                                T.copy(x[0:m, group * 4096 + nk1 * 128:group * 4096 + nk1 * 128 + 128], lhs[i, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', i)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                            if j == 7 - s:
                                fence('M_FIX', h); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                if h == 0: T.copy(lc[0, :, :], ub_tmp, sub_blockid=0, unit_flag_ctrl=0)
                                else: T.copy(lc[1, :, :], ub_tmp, sub_blockid=1, unit_flag_ctrl=0)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h); T.ascend_set_flag('FIX_M', h)

                n_chunks = tiles * 4
                for ch_off in T.serial(n_chunks - 1):
                    ch = 1 + ch_off; tile = ch // 4; kc = ch % 4
                    for pass_idx in T.Unroll(2, explicit=True):
                        for i in T.serial(8):
                            step = tile * 64 + kc * 16 + pass_idx * 8 + i
                            if pass_idx == 0: T.ascend_wait_flag('MTE2_MTE1', i)
                            elif step == bar1_step: both('PIPE_FIX', 3); T.ascend_sync_inter_arrive('PIPE_FIX', 1)
                            for h in T.Unroll(2, explicit=True):
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                for d in T.Unroll(2, explicit=True):
                                    if h == 0:
                                        T.ascend_wait_flag('M_MTE1', d)
                                        T.copy(lhs[i, :, d * 64:d * 64 + 64], a0_bf[d, :, :])
                                    T.copy(b1_bf[step % b1_slots, h * 128:h * 128 + 128, d * 64:d * 64 + 64], b0_bf[d, h, :, :], transpose=False)
                                    fence('MTE1_M', h * 2 + d)
                                    if i == 0 and d == 0: T.ascend_wait_flag('FIX_M', h)
                                    T.gemm(a0_bf[d, :, :], b0_bf[d, h, :, :], lc[h, :, :], transpose_B=True, clear_accum=(i == 0) & (d == 0), unit_flag_ctrl=0)
                                    if h == 1: T.ascend_set_flag('M_MTE1', d)
                                if pass_idx == 1 and h == 0:
                                    if ch < n_chunks - 1:
                                        fence('MTE1_MTE2', i); ntile = (ch + 1) // 4; nk = (((ch + 1) % 4 + kc_off) % 4) * 8 + i
                                        T.copy(x[ntile * m:ntile * m + m, group * 4096 + nk * 128:group * 4096 + nk * 128 + 128], lhs[i, :, :], l2_cache_ctrl=l2_mode)
                                        T.ascend_set_flag('MTE2_MTE1', i)
                                    else:
                                        T.ascend_set_flag('MTE1_MTE2', i)
                                        if i == 3:
                                            for sl2 in T.Unroll(4, explicit=True): T.ascend_wait_flag('MTE1_MTE2', sl2)
                                            T.evaluate(T.call_extern('void', 'wv_load_bs1_keep', T.access_ptr(lhs[0, 0, 0], 'w', 57344), T.access_ptr(bs[0, core * 224], 'r', 57344)))
                                            T.ascend_set_flag('MTE2_MTE1', 7)
                                        if early_z:
                                            z0_i = 4 if tiles == 2 else 5
                                            if i == z0_i:
                                                T.ascend_wait_flag('MTE1_MTE2', 4); T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[4, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k0 * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k0 * 2, 0], 'r', m * 4), m * 8, z_l2m))
                                                T.ascend_set_flag('MTE2_MTE1', 4)
                                            if i == z0_i + 1:
                                                k1 = map_k2(core, 1); T.ascend_wait_flag('MTE1_MTE2', 5)
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[5, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k1 * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base + 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k1 * 2, 0], 'r', m * 4), m * 8, z_l2m))
                                                T.ascend_set_flag('MTE2_MTE1', 5)
                                            if i == z0_i + 2:
                                                k2_2 = map_k2(core, 2); T.ascend_wait_flag('MTE1_MTE2', 6)
                                                if tiles == 1: T.ascend_wait_flag('MTE1_MTE2', 7)
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[6, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k2_2 * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                                                T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base + 4, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k2_2 * 2, 0], 'r', m * 4), m * 8, z_l2m))
                                                T.ascend_set_flag('MTE2_MTE1', 6)
                                            if tiles == 2 and i == 7: T.ascend_wait_flag('MTE1_MTE2', 7)
                                        elif i == 7:
                                            T.ascend_wait_flag('MTE1_MTE2', 4); T.ascend_wait_flag('MTE1_MTE2', 7); T.ascend_sync_inter_wait('PIPE_MTE2', 1)
                                            T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[4, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k0 * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                                            T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k0 * 2, 0], 'r', m * 4), m * 8, z_l2m))
                                            T.ascend_set_flag('MTE2_MTE1', 4)
                                            k1 = map_k2(core, 1); T.ascend_wait_flag('MTE1_MTE2', 5)
                                            T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[5, 0, 0], 'w', m * 128), 0, T.access_ptr(z[0, k1 * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                                            T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base + 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[0, k1 * 2, 0], 'r', m * 4), m * 8, z_l2m))
                                            T.ascend_set_flag('MTE2_MTE1', 5)
                                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 4 + step % b1_slots + h * 16)
                                if i == 7:
                                    fence('M_FIX', h)
                                    if kc == 0:
                                        if pass_idx == 0:
                                            if h == 0: T.copy(lc[0, :, :], ub_acc0, sub_blockid=0, unit_flag_ctrl=0)
                                            else: T.copy(lc[1, :, :], ub_acc0, sub_blockid=1, unit_flag_ctrl=0)
                                        else:
                                            if h == 0: T.copy(lc[0, :, :], ub_acc1, sub_blockid=0, unit_flag_ctrl=0)
                                            else: T.copy(lc[1, :, :], ub_acc1, sub_blockid=1, unit_flag_ctrl=0)
                                    else:
                                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 16 * h)
                                        if h == 0: T.copy(lc[0, :, :], ub_tmp, sub_blockid=0, unit_flag_ctrl=0)
                                        else: T.copy(lc[1, :, :], ub_tmp, sub_blockid=1, unit_flag_ctrl=0)
                                        T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 1 + 16 * h)
                                    T.ascend_set_flag('FIX_M', h)

                for slot in T.Unroll(s2_b_slots, explicit=True): publish('PIPE_MTE1', 8 + slot)
                T.ascend_wait_flag('MTE2_MTE1', 7)

                for tile in T.serial(tiles):
                    base = tile * m
                    for i2 in T.serial(64):
                        s2 = tile * 64 + i2
                        if (tile == 0) & (i2 == 10): both('PIPE_FIX', 2); T.ascend_sync_inter_arrive('PIPE_FIX', 0)
                        if tiles == 2:
                            if (tile == 0) & (i2 == (60 if early_z else 61)): T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                        else:
                            if i2 == (28 if early_z else 29): T.ascend_sync_inter_wait('PIPE_MTE2', 0)
                        if s2 + z_ahead < s2_steps:
                            ns = s2 + z_ahead; nt = ns // 64; pk = map_k2(core, ns % 64)
                            T.ascend_wait_flag('MTE1_MTE2', 4 + (ns % 3))
                            T.evaluate(T.call_extern('void', 'wv_load_packed_active', T.access_ptr(lhs[4 + (ns % 3), 0, 0], 'w', m * 128), 0, T.access_ptr(z[nt, pk * 8 * m, 0], 'r', m * 256), m, m, z_l2m))
                            T.evaluate(T.call_extern('void', 'wv_load_packed_sf', T.access_ptr(as1[as_base + (ns % 3) * 2, 0, 0], 'w', m * 4), T.access_ptr(sfstore[nt, pk * 2, 0], 'r', m * 4), m * 8, z_l2m))
                            T.ascend_set_flag('MTE2_MTE1', 4 + (ns % 3))
                        if tail_aic == 2 and s2 == s2_steps - 3:
                            kb_a = map_k2(core, (s2_steps - 2) % 64); kb_b = map_k2(core, (s2_steps - 1) % 64)
                            bs_a = (s2_steps - 2) % 3; bs_b = (s2_steps - 1) % 3
                            T.ascend_wait_flag('MTE1_MTE2', 0); T.copy(b[n:n + 224, kb_a * 256:kb_a * 256 + 256], b1[bs_a, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 0)
                            T.ascend_wait_flag('MTE1_MTE2', 1); T.copy(b[n:n + 224, kb_b * 256:kb_b * 256 + 256], b1[bs_b, :224, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_MTE1', 1)
                        k2 = map_k2(core, i2); bslot = s2 % s2_b_slots
                        if tail_aic == 2 and s2 == s2_steps - 2: T.ascend_wait_flag('MTE2_MTE1', 0)
                        elif tail_aic == 2 and s2 == s2_steps - 1: T.ascend_wait_flag('MTE2_MTE1', 1)
                        else: both('PIPE_MTE1', 8 + bslot)
                        T.ascend_wait_flag('MTE2_MTE1', 4 + (s2 % 3))
                        for j in T.Unroll(2, explicit=True):
                            T.ascend_wait_flag('M_MTE1', j)
                            T.copy(lhs_a_f8[s2 % 3, :, j * 128:j * 128 + 128], a0[j, :, :])
                            if b1_slots == 2 and bslot == 2: T.evaluate(T.call_extern('void', 'wv_fp8_b_l1', T.access_ptr(b0[j, 0, 0], 'w', 32768), T.access_ptr(lhs[0, 0, 0], 'r', 57344), 131072, j))
                            else: T.copy(b1[bslot, :224, j * 128:j * 128 + 128], b0[j, :224, :])
                            T.copy(as1[as_base + (s2 % 3) * 2 + j, :, :], as0[j, :, :])
                            T.evaluate(T.call_extern('void', 'wv_load_bs0', T.access_ptr(b0[j, 0, 0], 'w', 32768), T.access_ptr(lhs[0, 0, 0], 'r', 57344), k2 * 4 + j * 2))
                            fence('MTE1_M', j)
                            if (s2 == 0) and (j == 0): T.ascend_wait_flag('FIX_M', 0); T.ascend_wait_flag('FIX_M', 1)
                            if (tiles == 2) and (tile == 1) and (i2 == 0) and (j == 0): T.ascend_wait_flag('FIX_M', 2)
                            T.gemm_blockscaled(a0[j, :, :], b0[j, :224, :], acc[:, :224], transpose_B=True, SFA=as0[j, :, :], SFB=bs0[j, :224, :], clear_accum=(i2 == 0) & (j == 0), unit_flag_ctrl=T.Select((i2 == 63) & (j == 1), 3, 0))
                            T.ascend_set_flag('M_MTE1', j)
                        T.ascend_set_flag('MTE1_MTE2', 4 + (s2 % 3))
                        if tail_aic == 2 and s2 == s2_steps - 5: T.ascend_set_flag('MTE1_MTE2', 0)
                        elif tail_aic == 2 and s2 == s2_steps - 4: T.ascend_set_flag('MTE1_MTE2', 1)
                        elif s2 + s2_b_slots < s2_aiv_steps: publish('PIPE_MTE1', 8 + bslot)
                    if (tiles == 2) and (tile == 0):
                        T.copy(lc[0, :, :], ub_tmp_bf, sub_blockid=0, unit_flag_ctrl=3); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 12)
                        T.copy(lc[1, :, :96], ub_tmp_bf[:, :96], sub_blockid=1, unit_flag_ctrl=3); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 28)
                        T.ascend_set_flag('FIX_M', 2)
                    else:
                        if core % 2 == 0:
                            T.copy(acc[:m, :192], y[base:base + m, n:n + 192], unit_flag_ctrl=3, l2_cache_ctrl=y_l2)
                            T.evaluate(T.call_extern('void', 'wv_fix_tail', T.access_ptr(y[base, n + 192], 'w', 32), T.access_ptr(acc[0, 0], 'r', m * 224), 192, m, m, y_l2m))
                        else:
                            T.copy(acc[:m, :32], y[base:base + m, n:n + 32], unit_flag_ctrl=3, l2_cache_ctrl=y_l2)
                            T.evaluate(T.call_extern('void', 'wv_fix_tail', T.access_ptr(y[base, n + 32], 'w', 192), T.access_ptr(acc[0, 0], 'r', m * 224), 32, m, m, y_l2m))
                        fence('FIX_M', 2)
                T.ascend_wait_flag('M_MTE1', 0); T.ascend_wait_flag('M_MTE1', 1)
                for slot in T.Unroll(3, explicit=True): T.ascend_wait_flag('MTE1_MTE2', 4 + slot)

            with T.Vector() as sid:
                for slot in T.Unroll(nz_slots_s1, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)
                T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                for hd in T.Unroll(raw_slots, explicit=True):
                    pnt = T.Select(hd < s, 0, T.Select(hd < 2 * s, 1, 0)); pk = kc0_act * 8 + T.Select(hd < s, hd, hd - s)
                    na = core * 512 + pnt * 256 + sid * 128
                    T.copy(a[na:na + 128, pk * 128:pk * 128 + 128], raw[hd, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', hd)

                for it in T.serial(s1_steps):
                    rs = it % raw_slots; nvs = it % nz_slots_s1
                    T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', nvs + 1)
                    with T.SimdVF():
                        for r in T.serial(128): T.simd.vsstb(T.simd.vld(raw[rs, r, 0]), nz[nvs, 0, r, 0], 129 << 16)
                    T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', nvs); T.ascend_wait_flag('V_MTE2', rs)
                    if it < s1_steps - raw_slots:
                        nx = it + raw_slots; loc = nx % 64; nkc_a = (loc // 16 + kc_off) % 4
                        nnt_0 = T.Select(nx < s, 0, T.Select(nx < 2 * s, 1, T.Select(nx < 8 + s, 0, 1)))
                        nk_0 = kc0_act * 8 + T.Select(nx < s, nx, T.Select(nx < 2 * s, nx - s, T.Select(nx < 8 + s, nx - s, nx - 8)))
                        nnt = T.Select(nx < 16, nnt_0, (loc % 16) // 8); nk = T.Select(nx < 16, nk_0, nkc_a * 8 + (loc % 8))
                        na = core * 512 + nnt * 256 + sid * 128
                        T.copy(a[na:na + 128, nk * 128:nk * 128 + 128], raw[rs, :, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                    else:
                        bh = it - (s1_steps - raw_slots); kk = map_k2(core, bh); nn = core * 224 + sid * 112
                        T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                    T.ascend_wait_flag('V_MTE3', nvs); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + it % b1_slots)
                    T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[it % b1_slots, sid * 128, 0], 'w', 32), T.access_ptr(nz[nvs, 0, 0, 0], 'r', 16512), 8, 128, 1, 128))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4 + it % b1_slots + sid * 16); T.ascend_set_flag('MTE3_V', nvs + 1)

                    if it == 9 + s: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0, ub_tmp, 0, m // 2, 'float16')
                    if it == 11 + s: add_f16_slice(ub_acc0, ub_acc0, ub_tmp, m // 2, m // 2, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    if it == 17: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1, ub_tmp, 0, m // 2, 'float16')
                    if it == 19: add_f16_slice(ub_acc1, ub_acc1, ub_tmp, m // 2, m // 2, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)

                    loc_it = it % 64; ti_it = it // 64
                    if (loc_it == 25) or (loc_it == 41): T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0, ub_tmp, 0, m // 2, 'float16')
                    if (loc_it == 27) or (loc_it == 43): add_f16_slice(ub_acc0, ub_acc0, ub_tmp, m // 2, m // 2, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    if (loc_it == 33) or (loc_it == 49): T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1, ub_tmp, 0, m // 2, 'float16')
                    if (loc_it == 35) or (loc_it == 51): add_f16_slice(ub_acc1, ub_acc1, ub_tmp, m // 2, m // 2, 'float16'); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                    if loc_it == 57: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc0, ub_acc0_bf, ub_tmp, 0, m // 2, 'bfloat16')
                    if loc_it == 58: add_f16_slice(ub_acc0, ub_acc0_bf, ub_tmp, m // 2, m // 2, 'bfloat16')
                    if loc_it == 59: quantize_pair_slice(ub_acc0_bf, payload_v, scale, 0, m // 4, m)
                    if loc_it == 60:
                        quantize_pair_slice(ub_acc0_bf, payload_v, scale, m // 4, m // 4, m); fence('V_MTE3', 2)
                        T.copy(pv_z[:, 0:m, :], z_4[ti_it, core * 4 + sid, :, :, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(sfrow[0, :], sfstore[ti_it, core * 4 + sid, :], l2_cache_ctrl='NORMAL_LV'); fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16)
                        if tiles == 1: T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16)
                    if tiles == 2:
                        if it == 65: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, 0, m // 2, 'bfloat16')
                        if it == 66: add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, m // 2, m // 2, 'bfloat16')
                        if it == 67: quantize_pair_slice(ub_acc1_bf, payload_v, scale, 0, m // 4, m)
                        if it == 68:
                            quantize_pair_slice(ub_acc1_bf, payload_v, scale, m // 4, m // 4, m); fence('V_MTE3', 2)
                            T.copy(pv_z[:, 0:m, :], z_4[0, core * 4 + 2 + sid, :, :, :], l2_cache_ctrl='NORMAL_LV')
                            T.copy(sfrow[0, :], sfstore[0, core * 4 + 2 + sid, :], l2_cache_ctrl='NORMAL_LV'); fence('MTE3_V', 2)
                            T.ascend_cross_core_set_flag(4, 'PIPE_V', sid * 16); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 3 + sid * 16)

                for slot in T.Unroll(nz_slots_s1, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)
                for slot in T.Unroll(b1_slots, explicit=True): T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 4 + slot)
                for slot in T.Unroll(s2_nz_slots, explicit=True): T.ascend_set_flag('MTE3_V', slot + 1)

                for ii in T.serial(s2_aiv_steps):
                    rs = (s1_steps + ii) % raw_slots; nvs2 = ii % s2_nz_slots; bslot = ii % s2_b_slots
                    T.ascend_wait_flag('MTE2_V', rs); T.ascend_wait_flag('MTE3_V', nvs2 + 1)
                    if nz_slots_s1 == 1:
                        if nvs2 == 0:
                            with T.SimdVF():
                                for rr in T.serial(112): T.simd.vsstb(T.simd.vld(rawbits[rs, rr, 0]), n8[0, 0, rr, 0], 113 << 16)
                        else:
                            nz_t112_2d(rawbits, rs, n8_alt, 0)
                    else:
                        with T.SimdVF():
                            for rr in T.serial(112): T.simd.vsstb(T.simd.vld(rawbits[rs, rr, 0]), n8[nvs2, 0, rr, 0], 113 << 16)
                    T.ascend_set_flag('V_MTE2', rs); T.ascend_set_flag('V_MTE3', nvs2)
                    if ii < s2_aiv_steps - raw_slots:
                        T.ascend_wait_flag('V_MTE2', rs); nx = ii + raw_slots; kk = map_k2(core, nx % 64); nn = core * 224 + sid * 112
                        T.copy(b[nn:nn + 112, kk * 256:kk * 256 + 256], r8[rs, :112, :], l2_cache_ctrl=l2_mode); T.ascend_set_flag('MTE2_V', rs)
                    T.ascend_wait_flag('V_MTE3', nvs2); T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + bslot)
                    if nz_slots_s1 == 1:
                        if nvs2 == 0:
                            if b1_slots == 2 and bslot == 2: T.evaluate(T.call_extern('void', 'wv_ub2l1_b_off', T.access_ptr(lhs[0, 0, 0], 'w', 57344), 131072, T.access_ptr(n8[0, 0, 0, 0], 'r', 33024), sid))
                            else: T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8[0, 0, 0, 0], 'r', 33024), 8, 112, 1, 144))
                        else:
                            if b1_slots == 2 and bslot == 2: T.evaluate(T.call_extern('void', 'wv_ub2l1_b_off', T.access_ptr(lhs[0, 0, 0], 'w', 57344), 131072, T.access_ptr(n8_alt[0, 0], 'r', 28928), sid))
                            else: T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8_alt[0, 0], 'r', 28928), 8, 112, 1, 144))
                    else:
                        T.evaluate(T.call_extern('void', 'asc_copy_ub2l1', T.access_ptr(b1[bslot, sid * 112, 0], 'w', 32), T.access_ptr(n8[nvs2, 0, 0, 0], 'r', 33024), 8, 112, 1, 144))
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + bslot + sid * 16); T.ascend_set_flag('MTE3_V', nvs2 + 1)

                    if tiles == 2 and ii == 84:
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 12)
                        if sid == 0: T.copy(ub_tmp_bf, y[:m, core * 224:core * 224 + 128], l2_cache_ctrl=y_l2)
                        else: T.copy(ub_tmp_bf[:, :96], y[:m, core * 224 + 128:core * 224 + 224], l2_cache_ctrl=y_l2)
                    if ii == 4: T.ascend_cross_core_wait_flag(4, 'PIPE_V', 1); add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, 0, m // 2, 'bfloat16')
                    if ii == 5: add_f16_slice(ub_acc1, ub_acc1_bf, ub_tmp, m // 2, m // 2, 'bfloat16')
                    if ii == 6: quantize_pair_slice(ub_acc1_bf, payload_v, scale, 0, m // 4, m)
                    if ii == 7:
                        quantize_pair_slice(ub_acc1_bf, payload_v, scale, m // 4, m // 4, m); fence('V_MTE3', 2)
                        T.copy(pv_z[:, 0:m, :], z_4[tiles - 1, core * 4 + 2 + sid, :, :, :], l2_cache_ctrl='NORMAL_LV')
                        T.copy(sfrow[0, :], sfstore[tiles - 1, core * 4 + 2 + sid, :], l2_cache_ctrl='NORMAL_LV'); fence('MTE3_V', 2); T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 2 + sid * 16)

                for slot in T.Unroll(raw_slots, explicit=True): T.ascend_wait_flag('V_MTE2', slot)
                for slot in T.Unroll(s2_nz_slots, explicit=True): T.ascend_wait_flag('MTE3_V', slot + 1)

    return _compile_op(wv_fused, count, use_o3=True, dynamic_t=False)


# --- public API (supports arbitrary T >= 1 with <= 19 compiled binaries and ZERO host padding) ---
CASES = tuple((bs, q) for bs in (1, 2, 4, 8, 16, 32, 64) for q in range(1, 7))
LENGTHS = sorted(set(b * q for b, q in CASES))
BUCKETS = (16, 32, 48, 64, 80, 96, 128, 144, 159, 160, 176, 191, 192, 208, 224, 240, 256, 320, 384)
_NATIVE_SET = frozenset(range(1, 257)) | frozenset((320, 384))
_PLAN_TILES = (384, 320, 256, 192, 160, 128, 96, 80, 64)


def _native_cost(t):
    if t <= 64: return 66.4 + 0.06 * t
    if t <= 80: return 71.5
    if t <= 96: return 72.6
    if t <= 128: return 84.3
    if t == 160: return 101.5
    if t == 192: return 117.5
    if t == 320: return 196.9
    if t == 384: return 230.1
    return 94.0 + 0.557 * ((t + 15) // 16 * 16 - 144)


@lru_cache(None)
def _plan_chunks(t):
    """Return optimal list of zero-copy native chunk sizes summing to t."""
    if t in _NATIVE_SET: return (t,)
    prefix, rem = (), t
    while rem > 768:
        prefix += (384,); rem -= 384
    dp_cost = [float('inf')] * (rem + 1); dp_prev = [0] * (rem + 1); dp_cost[0] = 0.0
    for s in range(1, rem + 1):
        if s in _NATIVE_SET:
            c = _native_cost(s)
            if c < dp_cost[s]: dp_cost[s] = c; dp_prev[s] = s
        for a in _PLAN_TILES:
            if a < s:
                c = dp_cost[s - a] + _native_cost(a)
                if c < dp_cost[s]: dp_cost[s] = c; dp_prev[s] = a
    chunks, cur = [], rem
    while cur > 0:
        chunks.append(dp_prev[cur]); cur -= dp_prev[cur]
    chunks.reverse()
    return prefix + tuple(chunks)


def build(t):
    """Return cached compiled kernel for token length t (at most 19 binaries across all T >= 1)."""
    if tilelang.__version__ != '0.1.16': raise RuntimeError(f'Expected TileLang 0.1.16, found {tilelang.__version__}')
    if t < 1: raise ValueError(f'Expected T >= 1, got T={t}')
    if t <= 64: return _fused_splitk_small((t + 15) // 16 * 16)
    if t <= 96: return _fused_splitk_mid((t + 15) // 16 * 16)
    if t <= 128: return _fused_splitk_128()
    if t in _DRAIN_CFG: return _fused_drain(t)
    if t <= 256: return _fused_four((t + 15) // 16 * 16)
    raise ValueError(f'No single-tile kernel for T={t}; call v41f_wv_o_proj directly for arbitrary T >= 1')


def warmup(lengths=BUCKETS):
    """Optional startup helper: pre-compile all 19 bucket binaries so serving never triggers JIT."""
    for t in lengths:
        if t in _NATIVE_SET:
            build(t)
        else:
            for c in _plan_chunks(t):
                build(c)


def allocate(x):
    t = x.shape[0]
    rows = 128 if 97 <= t <= 128 else (t + 15) // 16 * 16
    if rows <= 128: shape = (3, 512 * rows, 32)
    else:
        tiles = 1 if rows <= 256 else 2
        shape = (tiles, 512 * (rows // tiles), 32)
    return (torch.empty(shape, device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((256, rows), device=x.device, dtype=torch.int16))


def v41f_wv_o_proj(x, wv_weight, o_weight, y):
    """Write BF16 y in place for ANY T >= 1 with zero host padding and zero per-T recompilation."""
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
    if t in _NATIVE_SET:
        build(t)(x2d, w2d, *allocate(x2d), b, s_t, y)
        return
    off = 0
    for chunk in _plan_chunks(t):
        xc = x2d[off:off + chunk]
        build(chunk)(xc, w2d, *allocate(xc), b, s_t, y[off:off + chunk])
        off += chunk
