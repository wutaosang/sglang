"""BF16 and MXFP8 compressor prefill for Ascend 950DT. Public entry: build_kernel."""

import torch
import torch_npu
import tilelang
from tilelang.layout import make_ascend_l0c_layout, make_ascend_nz_layout
from tilelang.transform import PassConfigKey
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@T.macro
def encode_vector_row(src, data, scales, src_offset, scale_offset, dim, slots):
    # A 256-byte load covers four contiguous groups of 32 BF16 values.
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        lanes = T.reinterpret("uint32x64", S.vci(0, T.int32))
        one = S.pset(32, "PAT_VL1")
        for chunk in T.serial(dim // 128):
            raw = S.vld(src[src_offset + 128 * chunk])
            even = S.vcvt(raw, T.float32, part=0)
            odd = S.vcvt(raw, T.float32, part=1)
            # Positive BF16 bit patterns have the same order as signed int16.
            abs_bits = S.vand(T.reinterpret("int16x128", raw), S.vdup(T.int16(0x7FFF), T.int16))
            peaks = T.reinterpret("bfloat16x128", S.vcgmax(abs_bits))
            maxima = S.vmax(S.vcvt(peaks, T.float32, part=0), S.vcvt(peaks, T.float32, part=1))
            if slots == 2:
                # BF16 fraction > 96 crosses the 448 = 1.75 * 2**8 threshold.
                bits = T.reinterpret("uint32x64", S.vmaxs(maxima, 1e-4))
                delta = S.vdup((8 << 23) - (31 << 16), T.uint32)
                exponent = S.vshrs(S.vsub(bits, delta), T.uint32(23))
            else:
                sf = S.vmuls(S.vmaxs(maxima, 1e-4), 1.0 / 448.0)
                bits = T.reinterpret("uint32x64", sf)
                # Ceiling of log2(sf), biased by 127 for UE8M0.
                exponent = S.vshrs(S.vadds(bits, T.uint32(0x007FFFFF)), T.uint32(23))
            inverse = T.reinterpret("float32x64", S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23))
            inv = S.vselr(inverse, S.vshrs(lanes, 4))
            q0 = S.vcvt(S.vmul(even, inv), T.float8_e4m3fn, part=0)
            q1 = S.vcvt(S.vmul(odd, inv), T.float8_e4m3fn, part=1)
            packed = S.vor(T.reinterpret("uint32x64", q0), T.reinterpret("uint32x64", q1))
            keep = S.vcmps(S.vselr(maxima, S.vshrs(lanes, 4)), 0.0, op="gt")
            packed = S.vsel(packed, S.vdup(0, T.uint32), keep)
            S.vsts(data[src_offset + 128 * chunk], T.reinterpret("uint8x256", packed), full, dist="PK_B32", extent=128)
            # The four low exponent bytes belong to this 128-element vector.
            word = T.reinterpret("uint32x64", S.vpack(S.vpack(exponent)))
            S.vsts(
                T.view(scales, (scales.shape[0] // 4,), "uint32")[scale_offset // 4 + chunk],
                word, one, "ONEPT_B32",
            )


@T.macro
def encode_rows(XBF, X, XS, total, H, origin, rows, lane, workers, source, data, scales):
    # Reload source as soon as Vector consumes it. Only the encoded output
    # buffers depend on completion of the previous MTE3 store.
    for g in T.serial((rows + workers - 1) // workers):
        pos = g * workers + lane
        if pos < rows:
            r = origin + pos
            if g > 0:
                T.ascend_wait_flag("V_MTE2", 6)
            T.copy(XBF[r, :], source)
            T.ascend_set_flag("MTE2_V", 6)
            T.ascend_wait_flag("MTE2_V", 6)
            if g > 0:
                T.ascend_wait_flag("MTE3_V", 6)
            encode_vector_row(source, data, scales, 0, 0, H, 1)
            if pos + workers < rows:
                T.ascend_set_flag("V_MTE2", 6)
            T.ascend_set_flag("V_MTE3", 6)
            T.ascend_wait_flag("V_MTE3", 6)
            T.copy(data, T.view(X, (total, H), "uint8")[r, :])
            T.copy(scales, T.view(XS, (total, H // 32), "uint8")[r, :])
            if pos + workers < rows:
                T.ascend_set_flag("MTE3_V", 6)


@T.macro
def quantize_activation(XBF, X, XS, bx, sid, total, H):
    with T.Vector():
        source = T.alloc_shared((H,), "bfloat16")
        data = T.alloc_shared((H,), "uint8")
        scales = T.alloc_shared((H // 32,), "uint8")
        encode_rows(XBF, X, XS, total, H, 0, total, bx * 2 + sid, 64, source, data, scales)
        T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
        T.ascend_sync_inter_wait("PIPE_MTE3", 6)
        if sid == 0:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
    with T.Cube():
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
        T.ascend_set_flag("MTE1_MTE2", 7)
        T.ascend_wait_flag("MTE1_MTE2", 7)


@T.macro
def store_mxfp8_128_inline(ub_u8, ub_u32, row, lo, hi):
    lo_b = S.vcvt(S.vcvt(lo, T.bfloat16), T.float32)
    hi_b = S.vcvt(S.vcvt(hi, T.bfloat16), T.float32)
    even, odd = S.vdintlv(lo_b, hi_b)
    amax16 = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
    left, right = S.vdintlv(amax16, amax16)
    maxima = S.vmax(left, right)
    amax32 = S.vmaxs(maxima, T.float32(1e-4))

    bits = T.reinterpret(S.vmuls(amax32, T.float32(1.0 / 448.0)), "uint32x64")
    code = S.vmin(S.vshrs(S.vadds(bits, T.uint32(0x007FFFFF)), T.uint32(23)), S.vdup(T.uint32(254), T.uint32))
    inverse = T.reinterpret(S.vshls(S.vsub(S.vdup(T.uint32(254), T.uint32), code), T.uint32(23)), "float32x64")
    lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
    inv = S.vselr(inverse, S.vshrs(lane, T.uint32(4)))

    q0 = S.vcvt(S.vmul(even, inv), T.float8_e4m3fn, part=0)
    q1 = S.vcvt(S.vmul(odd, inv), T.float8_e4m3fn, part=1)
    packed = S.vor(T.reinterpret(q0, "uint32x64"), T.reinterpret(q1, "uint32x64"))
    keep = S.vcmps(S.vselr(maxima, S.vshrs(lane, 4)), 0.0, op="gt")
    packed = S.vsel(packed, S.vdup(0, T.uint32), keep)
    mask32 = S.pset(32)
    S.vsts(ub_u8[row, 0], T.reinterpret(packed, "uint8x256"), mask32, dist="PK_B32", extent=128)

    code_u16 = S.vpack(code)
    code_u8 = S.vpack(code_u16)
    word0 = T.reinterpret(code_u8, "uint32x64")
    mask1 = S.pset(32, "PAT_VL1")
    S.vsts(ub_u32[row, 32], word0, mask1)


@T.macro
def pool_group_128(
    ub_cmp, ub_pool, row,
    k0_0, s0_0, k1_0, s1_0, k2_0, s2_0, k3_0, s3_0,
    k0_1, s0_1, k1_1, s1_1, k2_1, s2_1, k3_1, s3_1,
    nw0, nw1, one_v, mask32, inv_d, eps, weight_dtype,
):
    m0 = S.vmax(S.vmax(s0_0, s1_0, mask32), S.vmax(s2_0, s3_0, mask32), mask32)
    e0_0, e1_0, e2_0, e3_0 = S.vexpdif(s0_0, m0), S.vexpdif(s1_0, m0), S.vexpdif(s2_0, m0), S.vexpdif(s3_0, m0)
    c0_v = S.vdiv(
        S.vadd(S.vadd(S.vmul(e0_0, k0_0, mask32), S.vmul(e1_0, k1_0, mask32), mask32),
               S.vadd(S.vmul(e2_0, k2_0, mask32), S.vmul(e3_0, k3_0, mask32), mask32), mask32),
        S.vadd(S.vadd(e0_0, e1_0, mask32), S.vadd(e2_0, e3_0, mask32), mask32), mask32, precision="ftz_true")
    m1 = S.vmax(S.vmax(s0_1, s1_1, mask32), S.vmax(s2_1, s3_1, mask32), mask32)
    e0_1, e1_1, e2_1, e3_1 = S.vexpdif(s0_1, m1), S.vexpdif(s1_1, m1), S.vexpdif(s2_1, m1), S.vexpdif(s3_1, m1)
    c1_v = S.vdiv(
        S.vadd(S.vadd(S.vmul(e0_1, k0_1, mask32), S.vmul(e1_1, k1_1, mask32), mask32),
               S.vadd(S.vmul(e2_1, k2_1, mask32), S.vmul(e3_1, k3_1, mask32), mask32), mask32),
        S.vadd(S.vadd(e0_1, e1_1, mask32), S.vadd(e2_1, e3_1, mask32), mask32), mask32, precision="ftz_true")
    if weight_dtype == 1:
        S.vsts(ub_pool[row, 0], c0_v, mask32)
        S.vsts(ub_pool[row, 64], c1_v, mask32)
    else:
        ss = S.vcadd(S.vadd(S.vmul(c0_v, c0_v, mask32), S.vmul(c1_v, c1_v, mask32), mask32), mask32)
        sb = S.vdupv(ss, mask32)
        inv = S.vdiv(one_v, S.vsqrt(S.vadds(S.vmuls(sb, T.float32(inv_d), mask32), eps, mask32), mask32), mask32, precision="ftz_true")
        y0 = S.vmul(S.vmul(c0_v, inv, mask32), nw0, mask32)
        y1 = S.vmul(S.vmul(c1_v, inv, mask32), nw1, mask32)
        S.vsts(ub_cmp[row, 0], S.vcvt(y0, T.bfloat16), mask32, dist="PK_B32")
        S.vsts(ub_cmp[row, 64], S.vcvt(y1, T.bfloat16), mask32, dist="PK_B32")


@T.macro
def finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, n_groups, inv_d, eps, weight_dtype, norm_fp32):
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask32 = S.pset(32)
        one_v = S.vdup(T.float32(1.0), T.float32)
        nw0 = S.vld(ub_norm[0]) if norm_fp32 else S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
        nw1 = S.vld(ub_norm[64]) if norm_fp32 else S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
        for g in T.serial(n_groups):
            c0_v = S.vld(ub_pool[g, 0])
            c1_v = S.vld(ub_pool[g, 64])
            ss = S.vcadd(S.vadd(S.vmul(c0_v, c0_v, mask32), S.vmul(c1_v, c1_v, mask32), mask32), mask32)
            sb = S.vdupv(ss, mask32)
            inv = S.vdiv(one_v, S.vsqrt(S.vadds(S.vmuls(sb, T.float32(inv_d), mask32), eps, mask32), mask32), mask32, precision="ftz_true")
            y0 = S.vmul(S.vmul(c0_v, inv, mask32), nw0, mask32)
            y1 = S.vmul(S.vmul(c1_v, inv, mask32), nw1, mask32)
            if weight_dtype == 1:
                store_mxfp8_128_inline(ub_cmp, ub_cmp_u32, g, y0, y1)
            else:
                S.vsts(ub_cmp[g, 0], S.vcvt(y0, T.bfloat16), mask32, dist="PK_B32")
                S.vsts(ub_cmp[g, 64], S.vcvt(y1, T.bfloat16), mask32, dist="PK_B32")


@T.macro
def pool_only_128(
    ub_pool, row,
    k0_0, s0_0, k1_0, s1_0, k2_0, s2_0, k3_0, s3_0,
    k0_1, s0_1, k1_1, s1_1, k2_1, s2_1, k3_1, s3_1,
    mask32,
):
    m0 = S.vmax(S.vmax(s0_0, s1_0, mask32), S.vmax(s2_0, s3_0, mask32), mask32)
    e0_0, e1_0, e2_0, e3_0 = S.vexpdif(s0_0, m0), S.vexpdif(s1_0, m0), S.vexpdif(s2_0, m0), S.vexpdif(s3_0, m0)
    c0_v = S.vdiv(
        S.vadd(S.vadd(S.vmul(e0_0, k0_0, mask32), S.vmul(e1_0, k1_0, mask32), mask32),
               S.vadd(S.vmul(e2_0, k2_0, mask32), S.vmul(e3_0, k3_0, mask32), mask32), mask32),
        S.vadd(S.vadd(e0_0, e1_0, mask32), S.vadd(e2_0, e3_0, mask32), mask32), mask32, precision="ftz_true")
    m1 = S.vmax(S.vmax(s0_1, s1_1, mask32), S.vmax(s2_1, s3_1, mask32), mask32)
    e0_1, e1_1, e2_1, e3_1 = S.vexpdif(s0_1, m1), S.vexpdif(s1_1, m1), S.vexpdif(s2_1, m1), S.vexpdif(s3_1, m1)
    c1_v = S.vdiv(
        S.vadd(S.vadd(S.vmul(e0_1, k0_1, mask32), S.vmul(e1_1, k1_1, mask32), mask32),
               S.vadd(S.vmul(e2_1, k2_1, mask32), S.vmul(e3_1, k3_1, mask32), mask32), mask32),
        S.vadd(S.vadd(e0_1, e1_1, mask32), S.vadd(e2_1, e3_1, mask32), mask32), mask32, precision="ftz_true")
    S.vsts(ub_pool[row, 0], c0_v, mask32)
    S.vsts(ub_pool[row, 64], c1_v, mask32)


@T.macro
def store_state_tail(ub_p2, STATE_CACHE, dest_slot, first_position, first_write, end_write, pool_size, drain=True):
    # Only the last C rows are live. A per-core slice can wrap at most once.
    # Keep the projection in UB until both writes finish.
    T.ascend_set_flag("MTE2_MTE3", 2)
    T.ascend_wait_flag("MTE2_MTE3", 2)
    dst = T.Cast("int32", (first_position + first_write) % pool_size)
    count = end_write - first_write
    first = T.min(count, pool_size - dst)
    split = first_write + first
    T.copy(ub_p2[first_write:first_write + first, :], STATE_CACHE[dest_slot, dst:dst + first, :])
    if split < end_write:
        T.copy(ub_p2[split:end_write, :], STATE_CACHE[dest_slot, 0:end_write - split, :])
    # An early store shares the subsequent output drain before UB reuse.
    if drain:
        T.ascend_set_flag("MTE3_MTE2", 2)
        T.ascend_wait_flag("MTE3_MTE2", 2)


@T.macro
def _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, row, kt, bank, first=False):
    # Match the original per-core order, including the one-tile offset for gate.
    k = ((core + kt) % 56) * 128
    T.copy(X[row:row + 256, k:k + 128], x_l1[bank, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
    for part in T.Unroll(2, explicit=True):
        if core % 2 == 0:
            T.copy(W_kv[part * 128:(part + 1) * 128, k:k + 128], weight[bank, part, :, :])
        else:
            T.copy(W_gate[part * 128:(part + 1) * 128, k:k + 128], weight[bank, part, :, :])
        if first and part == 0:
            T.ascend_set_flag("MTE2_MTE1", 4)
    T.ascend_set_flag("MTE2_MTE1", bank)


@T.macro
def _project_d128_4k(X, W_kv, W_gate, work, x_l1, weight, acc, core, batch):
    # One request per wave. Two cores project KV and gate for the same 256 rows.
    # Keep N=128 throughout so both L0B banks retain the same physical boundaries.
    row = (core // 2) * 256
    # The first 128 columns can start before the second weight load completes.
    T.ascend_wait_flag("MTE2_MTE1", 4)
    T.gemm(x_l1[0, :, :], weight[0, 0, :, :], acc[0, :, :],
           transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
    T.ascend_wait_flag("MTE2_MTE1", 0)
    T.gemm(x_l1[0, :, :], weight[0, 1, :, :], acc[1, :, :],
           transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
    for p in T.serial(1, 4):
        _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, row, p, p)

    T.ascend_set_flag("MTE1_MTE2", 0)
    T.ascend_wait_flag("MTE1_MTE2", 0)
    _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, row, 4, 0)
    # Reuse the existing workspace as [ping-pong, half, KV/gate, row, channel].
    planes = T.view(work, (2, 2, 2, 4096, 128), "float32")
    for w in T.serial(batch):
        xr = w * 4096 + row
        if w > 0:
            # Start the next request's first half while FIXPIPE stores the
            # other half. Each accumulator has its own reuse event.
            for half in T.Unroll(2, explicit=True):
                T.ascend_wait_flag("FIX_M", 5 + half)
                for step in T.serial(2):
                    if half == 0:
                        T.ascend_wait_flag("MTE2_MTE1", step)
                    T.gemm(x_l1[step, :, :], weight[step, half, :, :], acc[half, :, :],
                           transpose_B=True, clear_accum=(step == 0), unit_flag_ctrl=2)
                    if half == 1:
                        T.ascend_set_flag("MTE1_MTE2", step)
                        T.ascend_wait_flag("MTE1_MTE2", step)
                        _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, xr, step + 4, step)

        # The four L1 banks wrap exactly at the end of the 56 K tiles.
        # The first wave consumed K tile 0. Subsequent waves consumed 0 and 1.
        for kt in T.serial(T.if_then_else(w > 0, 2, 1), 54):
            bank = kt % 4
            T.ascend_wait_flag("MTE2_MTE1", bank)
            for half in T.Unroll(2, explicit=True):
                T.gemm(x_l1[bank, :, :], weight[bank, half, :, :], acc[half, :, :],
                       transpose_B=True, clear_accum=False, unit_flag_ctrl=2)
            T.ascend_set_flag("MTE1_MTE2", bank)
            T.ascend_wait_flag("MTE1_MTE2", bank)
            if kt < 52:
                _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, xr, kt + 4, bank)
            elif w + 1 < batch:
                _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, xr + 4096, bank, bank)

        # Both Vector subcores release this workspace slot after their reads.
        if w >= 2:
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
        # Finish one half at a time. The first store overlaps the last two
        # multiplies of the second half. Publish each half as soon as FIXPIPE is done.
        for half in T.Unroll(2, explicit=True):
            for step in T.serial(2):
                bank = 2 + step
                if half == 0:
                    T.ascend_wait_flag("MTE2_MTE1", bank)
                T.gemm(x_l1[bank, :, :], weight[bank, half, :, :], acc[half, :, :],
                       transpose_B=True, clear_accum=False, unit_flag_ctrl=T.Select(step == 1, 3, 2))
                if half == 1 and w + 1 < batch:
                    T.ascend_set_flag("MTE1_MTE2", bank)
                    T.ascend_wait_flag("MTE1_MTE2", bank)
                    _load_d128_4k(X, W_kv, W_gate, x_l1, weight, core, xr + 4096, bank, bank)
            T.copy(acc[half, :, :], planes[w % 2, half, core % 2, row:row + 256, :],
                   unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
            if w + 1 < batch:
                T.ascend_set_flag("FIX_M", 5 + half)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9 * half)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 9 * half)


@T.macro
def _pool_d128_4k_rows(rows, pooled, out, ape, norm, slots, cache, offset, start, end,
                       contiguous, dst, eps, norm_fp32, event):
    T.ascend_wait_flag("MTE2_V", event)
    with T.SimdVF():
        mask = S.pset(32)
        one = S.vdup(T.float32(1.0), T.float32)
        nw0 = S.vld(norm[0]) if norm_fp32 else S.vcvt(S.vld(norm[0], "UNPK_B16"), T.float32)
        nw1 = S.vld(norm[64]) if norm_fp32 else S.vcvt(S.vld(norm[64], "UNPK_B16"), T.float32)
        a00, a01 = S.vld(ape[0, 0]), S.vld(ape[0, 64])
        a10, a11 = S.vld(ape[1, 0]), S.vld(ape[1, 64])
        b00, b01 = S.vld(ape[0, 128]), S.vld(ape[0, 192])
        b10, b11 = S.vld(ape[1, 128]), S.vld(ape[1, 192])
        for g in T.serial(start, end):
            r = offset + 2 * g
            pool_group_128(
                out, pooled, g,
                S.vld(rows[r - 3, 0]), S.vadd(S.vld(rows[r - 3, 256]), a00, mask),
                S.vld(rows[r - 2, 0]), S.vadd(S.vld(rows[r - 2, 256]), a10, mask),
                S.vld(rows[r - 1, 128]), S.vadd(S.vld(rows[r - 1, 384]), b00, mask),
                S.vld(rows[r, 128]), S.vadd(S.vld(rows[r, 384]), b10, mask),
                S.vld(rows[r - 3, 64]), S.vadd(S.vld(rows[r - 3, 320]), a01, mask),
                S.vld(rows[r - 2, 64]), S.vadd(S.vld(rows[r - 2, 320]), a11, mask),
                S.vld(rows[r - 1, 192]), S.vadd(S.vld(rows[r - 1, 448]), b01, mask),
                S.vld(rows[r, 192]), S.vadd(S.vld(rows[r, 448]), b11, mask),
                nw0, nw1, one, mask, 1.0 / 128.0, eps, 0,
            )
    T.ascend_set_flag("V_MTE3", event)
    T.ascend_wait_flag("V_MTE3", event)
    if contiguous != 0:
        T.copy(out[start:end, :], cache[dst + start:dst + end, :], l2_cache_ctrl="NOTALLOC_CI")
    else:
        for g in T.serial(start, end):
            z = slots[g]
            if z >= 0:
                T.copy(out[g:g + 1, :], cache[z:z + 1, :], l2_cache_ctrl="NOTALLOC_CI")


@T.macro
def _finish_d128_4k(work, state, indices, starts, slot, cache, rows, pooled, out, ape,
                    norm, slots, vector, batch, capacity, eps, norm_fp32):
    # 67 rows = three history rows plus 64 new ones, each split into KV and gate.
    # Only the first AIV reads the input ring. The rest read within this wave.
    # Deliver 20 of the 64 rows early so the first 10 windows can start.
    split = 10
    first_rows = 2 * split
    row = vector * 64
    prefix = T.if_then_else(vector == 0, 0, 3)
    planes = T.view(work, (2, 2, 2, 4096, 128), "float32")
    for w in T.serial(batch):
        buf = w % 2
        sr = indices[w]
        pos = T.int64(starts[w]) + row
        offset = T.alloc_var("int32", init=4 - T.Cast("int32", pos % 2))
        T.copy(slot[w, vector * 32:(vector + 1) * 32], slots[:])
        T.ascend_set_flag("MTE2_S", 1)
        T.ascend_wait_flag("MTE2_S", 1)
        dst = T.alloc_var("int32", init=slots[0])
        contiguous = T.alloc_var("int32", init=T.if_then_else(dst >= 0, 1, 0))
        for g in T.serial(1, 32):
            if slots[g] != dst + g:
                contiguous = 0

        if vector == 0:
            for r in T.serial(3):
                p = pos - 3 + r
                if p >= 0:
                    T.copy(state[sr, p % capacity, :], rows[r, :])
                else:
                    with T.SimdVF():
                        mask = S.pset(32)
                        zero = S.vdup(T.float32(0.0), T.float32)
                        neg_inf = T.reinterpret(S.vdup(T.uint32(0xFF800000), T.uint32), "float32x64")
                        for i in T.Unroll(4, explicit=True):
                            S.vsts(rows[r, i * 64], zero, mask)
                            S.vsts(rows[r, 256 + i * 64], neg_inf, mask)
            T.ascend_pipe_barrier("PIPE_V")

        # A pair of Cube cores produces KV and gate. The first rendezvous
        # also protects reads of the old ring before any state is overwritten.
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)
        T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
        T.ascend_sync_inter_wait("PIPE_MTE2", 8)
        # Gather the first half of KV and gate into the canonical state layout.
        for branch in T.Unroll(2, explicit=True):
            col = branch * 256
            T.copy(planes[buf, 0, branch, row - prefix:row + 64, :], rows[3 - prefix:67, col:col + 128])
        # V can receive the second FIXPIPE notification while MTE2 is still
        # loading the first half. MTE2 waits for all producers on event 7.
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
        T.ascend_sync_inter_arrive("PIPE_V", 7)
        T.ascend_sync_inter_wait("PIPE_MTE2", 7)
        for branch in T.Unroll(2, explicit=True):
            col = branch * 256 + 128
            T.copy(planes[buf, 1, branch, row - prefix:row + first_rows, :],
                   rows[3 - prefix:3 + first_rows, col:col + 128])
        # Start pooling the first windows while MTE2 loads the remaining rows.
        T.ascend_set_flag("MTE2_V", 1)
        for branch in T.Unroll(2, explicit=True):
            col = branch * 256 + 128
            T.copy(planes[buf, 1, branch, row + first_rows:row + 64, :],
                   rows[3 + first_rows:67, col:col + 128])
        T.ascend_set_flag("MTE2_V", 2)

        if row + 64 > 4096 - capacity:
            first = T.max(0, 4096 - capacity - row)
            store_state_tail(rows, state, sr, pos - 3, first + 3, 67, capacity, False)
        _pool_d128_4k_rows(rows, pooled, out, ape, norm, slots, cache, offset, 0, split,
                           contiguous, dst, eps, norm_fp32, 1)
        _pool_d128_4k_rows(rows, pooled, out, ape, norm, slots, cache, offset, split, 32,
                           contiguous, dst, eps, norm_fp32, 2)
        # Drain page and ring stores before reusing the same UB.
        T.ascend_set_flag("MTE3_V", 1)
        T.ascend_wait_flag("MTE3_V", 1)
        T.ascend_set_flag("V_MTE2", 1)
        T.ascend_wait_flag("V_MTE2", 1)
        T.ascend_set_flag("S_MTE2", 1)
        T.ascend_wait_flag("S_MTE2", 1)
        if w + 2 < batch:
            T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
            T.ascend_sync_inter_wait("PIPE_MTE2", 8)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 1)


@tilelang.jit(
    target="ascend",
    pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def build_compress_d128(
    weight_dtype: int = 1, num_cores: int = 32, pool_size=8, quant_mode=0, want_raw=0,
    online=False, has_ape=True, tile_m=256, tile_n=256, norm_fp32=False, stream_4k=False,
):
    if stream_4k and (weight_dtype or quant_mode or num_cores != 32 or tile_m != 256 or tile_n != 256):
        raise ValueError("D=128 4K prefill requires 32 BF16 projection cores and 256x256 tiles")
    norm_dtype = "float32" if norm_fp32 else "bfloat16"
    H = 7168
    D_c = 128
    R = 2
    TILE_M, TILE_N = tile_m, tile_n
    BRANCHES = (4 * D_c) // TILE_N
    HALF = BRANCHES // 2
    VECTORS_PER_TILE = 2 * BRANCHES
    ROWS_PER_VECTOR = TILE_M // VECTORS_PER_TILE
    small_bf16 = weight_dtype == 0 and TILE_N == 128
    TILE_K = 256 if weight_dtype == 1 else 128
    K_FULL = H // TILE_K  # 28 (FP8) or 56 (BF16), exact zero tail!
    SF_PAIRS = TILE_K // 64  # 4 int16 pairs per TILE_K=256
    L1_STAGES = 4 if stream_4k else 3
    INV_D = 1.0 / float(D_c)
    P2_ROWS = 64
    WAVE_M_TILES = num_cores // BRANCHES
    WAVE_ROWS = WAVE_M_TILES * TILE_M
    IN_DTYPE = "float8_e4m3fn" if weight_dtype == 1 else "bfloat16"
    OUT_DTYPE = "uint8" if quant_mode == 1 else "bfloat16"
    OUT_COLS = 132 if quant_mode == 1 else D_c
    UB_OUT_COLS = 160 if quant_mode == 1 else D_c  # 32B-aligned UB stride

    T_total = T.dynamic("T_total")
    T_sf = T_total if online else T.dynamic("T_sf")
    N_sf = T.dynamic("N_sf")
    B_dyn = T.dynamic("B_dyn")
    num_state_slots = T.dynamic("num_state_slots")
    comp_total_rows = T.dynamic("comp_total_rows")
    max_comp = T.dynamic("max_comp")


    @T.prim_func
    def compressor_prefill(
        X: T.Tensor((T_total, H), IN_DTYPE),
        XBF: T.Tensor((T_total if online else 1,H), "bfloat16"),
        X_SCALE: T.Tensor((T_sf, H // 64), "int16"),
        W_kv: T.Tensor((2 * D_c, H), IN_DTYPE),
        W_gate: T.Tensor((2 * D_c, H), IN_DTYPE),
        W_kv_SCALE: T.Tensor((N_sf, H // 64), "int16"),
        W_gate_SCALE: T.Tensor((N_sf, H // 64), "int16"),
        CU_SEQLENS: T.Tensor((B_dyn + 1,), "int32"),
        START_POS: T.Tensor((B_dyn,), "int32"),
        SEQUSED: T.Tensor((B_dyn,), "int32"),
        APE: T.Tensor((R, 2 * D_c), "float32"),
        NORM_W: T.Tensor((D_c,), norm_dtype),
        STATE_CACHE: T.Tensor((num_state_slots, pool_size, 4 * D_c), "float32"),
        STATE_INDICES: T.Tensor((B_dyn,), "int32"),
        SLOT: T.Tensor((B_dyn, max_comp), "int32"),
        COMP_CACHE: T.Tensor((comp_total_rows, OUT_COLS), OUT_DTYPE),
        WORK_BUF: T.Tensor((2, WAVE_ROWS, 4 * D_c), "float32"),
        HAS_SEQUSED: T.int32,
        EPS: T.float32,
    ):
        with T.MixedKernel(num_cores, sids=2) as (bx, sid):
            if online:
                quantize_activation(XBF, X, X_SCALE, bx, sid, T_total, H)
            x_l1 = T.alloc_l1((L1_STAGES, TILE_M, TILE_K), IN_DTYPE)
            w_l1 = T.alloc_l1((L1_STAGES, TILE_N, TILE_K), IN_DTYPE)
            if weight_dtype == 1:
                l1_sfa = T.alloc_l1((TILE_M, H // 64), "int16")  # 56KB: full-K scale preloaded ONCE per task!
                l1_sfb = T.alloc_l1((TILE_N, H // 64), "int16")  # 56KB (total L1 = 496KB < 512KB)
                l0a_0 = T.alloc_l0a((TILE_M, 128), "float8_e4m3fn")
                l0a_1 = T.alloc_l0a((TILE_M, 128), "float8_e4m3fn")
                l0b_0 = T.alloc_l0b((TILE_N, 128), "float8_e4m3fn")
                l0b_1 = T.alloc_l0b((TILE_N, 128), "float8_e4m3fn")
                l0_sfa_0 = T.alloc_l0a_sf(l0a_0, sf_dtype="int16")
                l0_sfa_1 = T.alloc_l0a_sf(l0a_1, sf_dtype="int16")
                l0_sfb_0 = T.alloc_l0b_sf(l0b_0, sf_dtype="int16")
                l0_sfb_1 = T.alloc_l0b_sf(l0b_1, sf_dtype="int16")
            elif small_bf16:
                x0 = T.alloc_l0a((2, TILE_M, 128), "bfloat16")
                w0 = T.alloc_l0b((2, TILE_N, 128), "bfloat16")
            l0c = T.alloc_l0c((TILE_M, TILE_N), "float32")

            ub_p2 = T.alloc_shared((P2_ROWS + (3 if stream_4k else 0), 4 * D_c), "float32")
            ub_pool = T.alloc_shared((P2_ROWS // R, D_c), "float32")       # 16KB
            ub_prev = T.alloc_shared((3, 4 * D_c), "float32")              # 6KB
            ub_ape = T.alloc_shared((R, 2 * D_c), "float32")               # 2KB
            ub_norm = T.alloc_shared((D_c,), norm_dtype)
            ub_cmp = T.alloc_shared((P2_ROWS // R, UB_OUT_COLS), OUT_DTYPE)
            ub_cmp_u32 = T.view(ub_cmp, (P2_ROWS // R, UB_OUT_COLS // 4), dtype="uint32") if quant_mode == 1 else None
            ub_slot = T.alloc_shared((32,), "int32")

            if stream_4k:
                # Alias existing L1 and L0C storage, with a separate NZ layout for each half.
                w_parts = T.view(w_l1, (4, 2, 128, TILE_K), IN_DTYPE)
                halves = T.view(l0c, (2, TILE_M, 128), "float32")
                T.annotate_layout({w_parts: make_ascend_nz_layout(w_parts), halves: make_ascend_l0c_layout(halves)})
                with T.Cube():
                    # T == 4096 * B. Prefetch only immutable input/weights during
                    # metadata checks. No state or destination is accessed here.
                    _load_d128_4k(X, W_kv, W_gate, x_l1, w_parts, bx, (bx // 2) * 256, 0, 0, True)

            # The shape only selects the binary. Every replay re-checks lengths and pad IDs.
            full_4k = T.alloc_var("int32", init=1) if stream_4k else 0
            # Count total M-tiles in-kernel (zero host metadata!)
            total_m_tiles = T.alloc_var("int32", init=0)
            for bi in T.serial(B_dyn):
                if STATE_INDICES[bi] >= 0:
                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                    if ui > 0:
                        total_m_tiles = total_m_tiles + (ui + TILE_M - 1) // TILE_M
                    if stream_4k and (qi != 4096 or ui != 4096):
                        full_4k = 0
                elif stream_4k:
                    full_4k = 0
            n_waves = (total_m_tiles + WAVE_M_TILES - 1) // WAVE_M_TILES

            with T.Cube():
                if weight_dtype == 1:
                    # Persistent W_SCALE in L1 (loaded ONCE per kernel, same branch across all waves!)
                    # + Prologue prefetch for wave 0 (l1_sfa + x_l1[0] + w_l1[0])
                    local_m0 = bx // 2
                    branch0 = bx % 2
                    base_k0 = (bx // 2) % K_FULL
                    x_row_cur = T.alloc_var("int32", init=0)
                    valid_m_cur = T.alloc_var("int32", init=0)
                    if local_m0 < total_m_tiles:
                        acc_m0 = T.alloc_var("int32", init=0)
                        found0 = T.alloc_var("int32", init=0)
                        for bi in T.serial(B_dyn):
                            if found0 == 0 and STATE_INDICES[bi] >= 0:
                                qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                if ui > 0:
                                    mt_b = (ui + TILE_M - 1) // TILE_M
                                    if local_m0 < acc_m0 + mt_b:
                                        toff0 = (local_m0 - acc_m0) * TILE_M
                                        x_row_cur = CU_SEQLENS[bi] + toff0
                                        valid_m_cur = T.min(TILE_M, ui - toff0)
                                        found0 = 1
                                    acc_m0 = acc_m0 + mt_b
                        if branch0 == 0:
                            T.copy(W_kv_SCALE[0:TILE_N, 0 : H // 64], l1_sfb[:, :])
                        else:
                            T.copy(W_gate_SCALE[0:TILE_N, 0 : H // 64], l1_sfb[:, :])
                        T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                        k0_col = base_k0 * TILE_K
                        T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                        if branch0 == 0:
                            T.copy(W_kv[0:TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        else:
                            T.copy(W_gate[0:TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        T.ascend_set_flag("MTE2_MTE1", 0)

                    for w in T.serial(n_waves):
                        slot_w = w % 2
                        m_tile_id = w * WAVE_M_TILES + local_m0
                        if m_tile_id < total_m_tiles:
                            # Load remaining L1 ring slots p=1,2 (slot 0 already prefetched!)
                            for p in T.serial(1, L1_STAGES):
                                k_col = ((base_k0 + p) % K_FULL) * TILE_K
                                T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k_col : k_col + TILE_K], x_l1[p, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                if branch0 == 0:
                                    T.copy(W_kv[0:TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                else:
                                    T.copy(W_gate[0:TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                T.ascend_set_flag("MTE2_MTE1", p)

                            for kt in T.serial(K_FULL):
                                s = kt % L1_STAGES
                                sf_c = ((base_k0 + kt) % K_FULL) * SF_PAIRS
                                T.ascend_wait_flag("MTE2_MTE1", s)
                                if w > 0 or kt > 0:
                                    T.ascend_wait_flag("M_MTE1", 0)
                                T.copy(x_l1[s, :, 0:128], l0a_0)
                                T.copy(w_l1[s, :, 0:128], l0b_0)
                                T.copy(l1_sfa[:, sf_c : sf_c + 2], l0_sfa_0)
                                T.copy(l1_sfb[:, sf_c : sf_c + 2], l0_sfb_0)
                                T.ascend_set_flag("MTE1_M", 0)
                                if w > 0 or kt > 0:
                                    T.ascend_wait_flag("M_MTE1", 1)
                                T.copy(x_l1[s, :, 128:256], l0a_1)
                                T.copy(w_l1[s, :, 128:256], l0b_1)
                                T.copy(l1_sfa[:, sf_c + 2 : sf_c + 4], l0_sfa_1)
                                T.copy(l1_sfb[:, sf_c + 2 : sf_c + 4], l0_sfb_1)
                                T.ascend_set_flag("MTE1_M", 1)
                                T.ascend_set_flag("MTE1_MTE2", s)

                                T.ascend_wait_flag("MTE1_M", 0)
                                T.gemm_blockscaled(
                                    l0a_0, l0b_0, l0c, transpose_B=True, clear_accum=(kt == 0),
                                    unit_flag_ctrl=2, SFA=l0_sfa_0, SFB=l0_sfb_0,
                                )
                                T.ascend_set_flag("M_MTE1", 0)
                                T.ascend_wait_flag("MTE1_M", 1)
                                T.gemm_blockscaled(
                                    l0a_1, l0b_1, l0c, transpose_B=True, clear_accum=False,
                                    unit_flag_ctrl=T.Select(kt == K_FULL - 1, 3, 2), SFA=l0_sfa_1, SFB=l0_sfb_1,
                                )
                                T.ascend_set_flag("M_MTE1", 1)
                                T.ascend_wait_flag("MTE1_MTE2", s)
                                nxt = kt + L1_STAGES
                                if nxt < K_FULL:
                                    k_col = ((base_k0 + nxt) % K_FULL) * TILE_K
                                    T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k_col : k_col + TILE_K], x_l1[s, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                    if branch0 == 0:
                                        T.copy(W_kv[0:TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[0:TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", s)

                            if w >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                            if branch0 == 0:
                                T.copy(l0c[0:TILE_M, 0:TILE_N], WORK_BUF[slot_w, local_m0 * TILE_M : (local_m0 + 1) * TILE_M, 0:TILE_N], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
                            else:
                                T.copy(l0c[0:TILE_M, 0:TILE_N], WORK_BUF[slot_w, local_m0 * TILE_M : (local_m0 + 1) * TILE_M, TILE_N : 2 * TILE_N], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)

                            # Cross-wave prefetch for wave w+1 (overlapped with MAD + FixPipe!)
                            nxt_mt = m_tile_id + WAVE_M_TILES
                            if nxt_mt < total_m_tiles:
                                acc_mn = T.alloc_var("int32", init=0)
                                found_n = T.alloc_var("int32", init=0)
                                for bi in T.serial(B_dyn):
                                    if found_n == 0 and STATE_INDICES[bi] >= 0:
                                        qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                        ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                        if ui > 0:
                                            mt_b = (ui + TILE_M - 1) // TILE_M
                                            if nxt_mt < acc_mn + mt_b:
                                                toffn = (nxt_mt - acc_mn) * TILE_M
                                                x_row_cur = CU_SEQLENS[bi] + toffn
                                                valid_m_cur = T.min(TILE_M, ui - toffn)
                                                found_n = 1
                                            acc_mn = acc_mn + mt_b
                                T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                k0_col = base_k0 * TILE_K
                                T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                if branch0 == 0:
                                    T.copy(W_kv[0:TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                else:
                                    T.copy(W_gate[0:TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 0)
                    if local_m0 < total_m_tiles:
                        T.ascend_wait_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 1)
                elif stream_4k and full_4k != 0:
                    _project_d128_4k(X, W_kv, W_gate, WORK_BUF, x_l1, w_parts, halves, bx, B_dyn)
                else:
                    if stream_4k:
                        # Consume the speculative loads before the ragged path reuses L1.
                        T.ascend_wait_flag("MTE2_MTE1", 4)
                        T.ascend_wait_flag("MTE2_MTE1", 0)
                        T.ascend_pipe_barrier("PIPE_MTE2")
                    for w in T.serial(n_waves):
                        slot_w = w % 2
                        m_tile_id = w * WAVE_M_TILES + (bx // BRANCHES)
                        branch = bx % BRANCHES
                        local_m = bx // BRANCHES
                        if m_tile_id < total_m_tiles:
                            acc_m = T.alloc_var("int32", init=0)
                            x_row = T.alloc_var("int32", init=0)
                            valid_m = T.alloc_var("int32", init=0)
                            found = T.alloc_var("int32", init=0)
                            for bi in T.serial(B_dyn):
                                if found == 0 and STATE_INDICES[bi] >= 0:
                                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                    if ui > 0:
                                        mt_b = (ui + TILE_M - 1) // TILE_M
                                        if m_tile_id < acc_m + mt_b:
                                            toff = (m_tile_id - acc_m) * TILE_M
                                            x_row = CU_SEQLENS[bi] + toff
                                            valid_m = T.min(TILE_M, ui - toff)
                                            found = 1
                                        acc_m = acc_m + mt_b
                            # Retain the original 256x256 tile's K rotation, including
                            # the one-tile offset between the KV and gate reductions.
                            base_k = ((local_m // (256 // TILE_M)) * 2 + branch // HALF) % K_FULL
                            for p in T.serial(L1_STAGES):
                                k_col = ((base_k + p) % K_FULL) * TILE_K
                                T.copy(X[x_row : x_row + valid_m, k_col : k_col + TILE_K], x_l1[p, 0:valid_m, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                if branch < HALF:
                                    T.copy(W_kv[branch * TILE_N : (branch + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                else:
                                    T.copy(W_gate[(branch - HALF) * TILE_N : (branch - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                T.ascend_set_flag("MTE2_MTE1", p)
                            for kt in T.serial(K_FULL):
                                s = kt % L1_STAGES
                                T.ascend_wait_flag("MTE2_MTE1", s)
                                if small_bf16:
                                    # Double-buffer L0A/B so MTE1 can feed the next K
                                    # slice while Cube is still consuming this one.
                                    bank = kt % 2
                                    if kt >= 2:
                                        T.ascend_wait_flag("M_MTE1", bank)
                                    T.copy(x_l1[s, :, :], x0[bank, :, :])
                                    T.copy(w_l1[s, :, :], w0[bank, :, :])
                                    T.ascend_set_flag("MTE1_M", bank)
                                    T.ascend_wait_flag("MTE1_M", bank)
                                    if kt == K_FULL - 1:
                                        T.gemm(x0[bank, :, :], w0[bank, :, :], l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                                    else:
                                        T.gemm(x0[bank, :, :], w0[bank, :, :], l0c, transpose_B=True, clear_accum=(kt == 0), unit_flag_ctrl=2)
                                    T.ascend_set_flag("M_MTE1", bank)
                                else:
                                    if kt == K_FULL - 1:
                                        T.gemm(x_l1[s, :, :], w_l1[s, :, :], l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                                    else:
                                        T.gemm(x_l1[s, :, :], w_l1[s, :, :], l0c, transpose_B=True, clear_accum=(kt == 0), unit_flag_ctrl=2)
                                T.ascend_set_flag("MTE1_MTE2", s)
                                T.ascend_wait_flag("MTE1_MTE2", s)
                                nxt = kt + L1_STAGES
                                if nxt < K_FULL:
                                    k_col = ((base_k + nxt) % K_FULL) * TILE_K
                                    T.copy(X[x_row : x_row + valid_m, k_col : k_col + TILE_K], x_l1[s, 0:valid_m, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                    if branch < HALF:
                                        T.copy(W_kv[branch * TILE_N : (branch + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[(branch - HALF) * TILE_N : (branch - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", s)
                            if small_bf16:
                                T.ascend_wait_flag("M_MTE1", 0)
                                T.ascend_wait_flag("M_MTE1", 1)
                            if w >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                            T.copy(
                                l0c[0:TILE_M, 0:TILE_N],
                                WORK_BUF[slot_w, local_m * TILE_M : (local_m + 1) * TILE_M, branch * TILE_N : (branch + 1) * TILE_N],
                                unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV",
                            )
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
            with T.Vector():
                if has_ape:
                    T.copy(APE[0:R, 0 : 2 * D_c], ub_ape[0:R, 0 : 2 * D_c])
                else:
                    T.fill(ub_ape, 0.0)
                T.copy(NORM_W[0:D_c], ub_norm[0:D_c])
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)

                if stream_4k and full_4k != 0:
                    _finish_d128_4k(WORK_BUF, STATE_CACHE, STATE_INDICES, START_POS, SLOT, COMP_CACHE,
                                     ub_p2, ub_pool, ub_cmp, ub_ape, ub_norm, ub_slot,
                                     bx * 2 + sid, B_dyn, pool_size, EPS, norm_fp32)
                generic_waves = T.if_then_else(full_4k != 0, 0, n_waves) if stream_4k else n_waves
                for w in T.serial(generic_waves):
                    slot_w = w % 2
                    m_tile_aic = w * WAVE_M_TILES + (bx // BRANCHES)
                    if m_tile_aic < total_m_tiles:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)

                    # Wave-level SyncAll across all 64 AIVs so WORK_BUF[slot_w] is globally visible
                    T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)

                    aiv_id = bx * 2 + sid
                    local_m = aiv_id // VECTORS_PER_TILE
                    sub_chunk = aiv_id % VECTORS_PER_TILE
                    m_tile_id = w * WAVE_M_TILES + local_m

                    first_write = T.alloc_var("int32", init=0)
                    end_write = T.alloc_var("int32", init=0)
                    dest_slot = T.alloc_var("int32", init=0)
                    first_position = T.alloc_var("int64", init=0)
                    if m_tile_id < total_m_tiles:
                        # Map m_tile_id -> (b, toff, sr, s_pos, u_len, is_last_mt_of_seq) in-kernel
                        acc_m = T.alloc_var("int32", init=0)
                        b = T.alloc_var("int32", init=0)
                        toff = T.alloc_var("int32", init=0)
                        sr = T.alloc_var("int32", init=0)
                        s_pos = T.alloc_var("int64", init=0)
                        u_len = T.alloc_var("int32", init=0)
                        found = T.alloc_var("int32", init=0)
                        for bi in T.serial(B_dyn):
                            if found == 0 and STATE_INDICES[bi] >= 0:
                                qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                if ui > 0:
                                    mt_b = (ui + TILE_M - 1) // TILE_M
                                    if m_tile_id < acc_m + mt_b:
                                        b = bi
                                        toff = (m_tile_id - acc_m) * TILE_M
                                        sr = STATE_INDICES[bi]
                                        s_pos = T.int64(START_POS[bi])
                                        u_len = ui
                                        found = 1
                                    acc_m = acc_m + mt_b

                        lp0 = toff + sub_chunk * ROWS_PER_VECTOR
                        if lp0 < u_len:
                            n_rows = T.min(ROWS_PER_VECTOR, u_len - lp0)
                            pos_start = s_pos + lp0
                            pos_end = pos_start + n_rows
                            n_cmp = pos_end // 2 - pos_start // 2
                            j0 = pos_start // 2 - s_pos // 2
                            if stream_4k:
                                # Bound the size of the index expressions in the ragged fallback.
                                n_rows = T.alloc_var("int32", init=n_rows)
                                n_cmp = T.alloc_var("int32", init=T.Cast("int32", n_cmp))
                                j0 = T.alloc_var("int32", init=T.Cast("int32", j0))
                            p0 = T.if_then_else(pos_start % 2 == 1, pos_start, pos_start + 1)
                            w_row0 = local_m * TILE_M + sub_chunk * ROWS_PER_VECTOR

                            if n_cmp == 0:
                                T.copy(WORK_BUF[slot_w, w_row0, :], ub_p2[0, :])
                            if n_cmp > 0:
                                # 2x16 Pass-2 ping-pong: overlap second-half MTE2 with first-half compute + MTE3!
                                n0 = T.min(n_cmp, 16)
                                r0 = T.min(n_rows, 32)
                                T.copy(WORK_BUF[slot_w, w_row0 : w_row0 + r0, 0 : 4 * D_c], ub_p2[0:r0, 0 : 4 * D_c])
                                for pk in T.serial(3):
                                    ap = p0 - 3 + pk
                                    if ap >= 0 and ap < s_pos:
                                        T.copy(STATE_CACHE[sr, ap % pool_size, 0 : 4 * D_c], ub_prev[pk, 0 : 4 * D_c])
                                    elif ap >= s_pos:
                                        rel = ap - (s_pos + lp0)
                                        rw_idx = w_row0 + rel
                                        if rw_idx >= 0:
                                            T.copy(WORK_BUF[slot_w, rw_idx : rw_idx + 1, 0 : 4 * D_c], ub_prev[pk : pk + 1, 0 : 4 * D_c])
                                        else:
                                            T.copy(WORK_BUF[1 - slot_w, WAVE_ROWS + rw_idx : WAVE_ROWS + rw_idx + 1, 0 : 4 * D_c], ub_prev[pk : pk + 1, 0 : 4 * D_c])
                                T.copy(SLOT[b, j0 : j0 + n_cmp], ub_slot[0:n_cmp])
                                T.ascend_set_flag("MTE2_V", 1)
                                T.ascend_set_flag("MTE2_S", 1)
                                if n_rows > 32:
                                    T.copy(WORK_BUF[slot_w, w_row0 + 32 : w_row0 + n_rows, 0 : 4 * D_c], ub_p2[32:n_rows, 0 : 4 * D_c])
                                    T.ascend_set_flag("MTE2_V", 2)

                                T.ascend_wait_flag("MTE2_V", 1)
                                for pk in T.serial(3):
                                    ap = p0 - 3 + pk
                                    if ap < 0:
                                        with T.SimdVF():
                                            mask32 = S.pset(32)
                                            z_v = S.vdup(T.float32(0.0), T.float32)
                                            ninf_v = T.reinterpret(S.vdup(T.uint32(0xFF800000), T.uint32), "float32x64")
                                            for c in T.Unroll(4, explicit=True):
                                                S.vsts(ub_prev[pk, c * 64], z_v, mask32)
                                                S.vsts(ub_prev[pk, 256 + c * 64], ninf_v, mask32)
                                T.ascend_pipe_barrier("PIPE_V")

                                off_p0 = p0 - pos_start
                                if stream_4k:
                                    off_p0 = T.alloc_var("int32", init=T.Cast("int32", off_p0))
                                # Half 0: g = 0,1 via ub_pool[0:2], g = 2..n0-1 fused in-register (zero ub_pool round-trip!)
                                with T.SimdVF():
                                    mask32 = S.pset(32)
                                    one_v = S.vdup(T.float32(1.0), T.float32)
                                    nw0 = S.vld(ub_norm[0]) if norm_fp32 else S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
                                    nw1 = S.vld(ub_norm[64]) if norm_fp32 else S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
                                    a0f_0, a0f_1 = S.vld(ub_ape[0, 0]), S.vld(ub_ape[0, 64])
                                    a1f_0, a1f_1 = S.vld(ub_ape[1, 0]), S.vld(ub_ape[1, 64])
                                    a0b_0, a0b_1 = S.vld(ub_ape[0, 128]), S.vld(ub_ape[0, 192])
                                    a1b_0, a1b_1 = S.vld(ub_ape[1, 128]), S.vld(ub_ape[1, 192])
                                    pool_only_128(
                                        ub_pool, 0,
                                        S.vld(ub_prev[0, 0]), S.vadd(S.vld(ub_prev[0, 256]), a0f_0, mask32),
                                        S.vld(ub_prev[1, 0]), S.vadd(S.vld(ub_prev[1, 256]), a1f_0, mask32),
                                        S.vld(ub_prev[2, 128]), S.vadd(S.vld(ub_prev[2, 384]), a0b_0, mask32),
                                        S.vld(ub_p2[off_p0, 128]), S.vadd(S.vld(ub_p2[off_p0, 384]), a1b_0, mask32),
                                        S.vld(ub_prev[0, 64]), S.vadd(S.vld(ub_prev[0, 320]), a0f_1, mask32),
                                        S.vld(ub_prev[1, 64]), S.vadd(S.vld(ub_prev[1, 320]), a1f_1, mask32),
                                        S.vld(ub_prev[2, 192]), S.vadd(S.vld(ub_prev[2, 448]), a0b_1, mask32),
                                        S.vld(ub_p2[off_p0, 192]), S.vadd(S.vld(ub_p2[off_p0, 448]), a1b_1, mask32),
                                        mask32,
                                    )
                                    if n0 >= 2:
                                        pool_only_128(
                                            ub_pool, 1,
                                            S.vld(ub_prev[2, 0]), S.vadd(S.vld(ub_prev[2, 256]), a0f_0, mask32),
                                            S.vld(ub_p2[off_p0, 0]), S.vadd(S.vld(ub_p2[off_p0, 256]), a1f_0, mask32),
                                            S.vld(ub_p2[off_p0 + 1, 128]), S.vadd(S.vld(ub_p2[off_p0 + 1, 384]), a0b_0, mask32),
                                            S.vld(ub_p2[off_p0 + 2, 128]), S.vadd(S.vld(ub_p2[off_p0 + 2, 384]), a1b_0, mask32),
                                            S.vld(ub_prev[2, 64]), S.vadd(S.vld(ub_prev[2, 320]), a0f_1, mask32),
                                            S.vld(ub_p2[off_p0, 64]), S.vadd(S.vld(ub_p2[off_p0, 320]), a1f_1, mask32),
                                            S.vld(ub_p2[off_p0 + 1, 192]), S.vadd(S.vld(ub_p2[off_p0 + 1, 448]), a0b_1, mask32),
                                            S.vld(ub_p2[off_p0 + 2, 192]), S.vadd(S.vld(ub_p2[off_p0 + 2, 448]), a1b_1, mask32),
                                            mask32,
                                        )
                                    for g in T.serial(2, n0):
                                        rb = off_p0 + 2 * g
                                        pool_group_128(
                                            ub_cmp, ub_pool, g,
                                            S.vld(ub_p2[rb - 3, 0]), S.vadd(S.vld(ub_p2[rb - 3, 256]), a0f_0, mask32),
                                            S.vld(ub_p2[rb - 2, 0]), S.vadd(S.vld(ub_p2[rb - 2, 256]), a1f_0, mask32),
                                            S.vld(ub_p2[rb - 1, 128]), S.vadd(S.vld(ub_p2[rb - 1, 384]), a0b_0, mask32),
                                            S.vld(ub_p2[rb, 128]), S.vadd(S.vld(ub_p2[rb, 384]), a1b_0, mask32),
                                            S.vld(ub_p2[rb - 3, 64]), S.vadd(S.vld(ub_p2[rb - 3, 320]), a0f_1, mask32),
                                            S.vld(ub_p2[rb - 2, 64]), S.vadd(S.vld(ub_p2[rb - 2, 320]), a1f_1, mask32),
                                            S.vld(ub_p2[rb - 1, 192]), S.vadd(S.vld(ub_p2[rb - 1, 448]), a0b_1, mask32),
                                            S.vld(ub_p2[rb, 192]), S.vadd(S.vld(ub_p2[rb, 448]), a1b_1, mask32),
                                            nw0, nw1, one_v, mask32, INV_D, EPS, quant_mode,
                                        )
                                if quant_mode == 0:
                                    finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, T.min(n0, 2), INV_D, EPS, quant_mode, norm_fp32)

                                # Check SLOT contiguity and fire async Half-0 MTE3 while Half-1 computes!
                                T.ascend_wait_flag("MTE2_S", 1)
                                s0 = ub_slot[0]
                                is_contig = T.alloc_var("int32", init=T.if_then_else(s0 >= 0, 1, 0))
                                for g in T.serial(1, n_cmp):
                                    if ub_slot[g] != s0 + g:
                                        is_contig = 0
                                if quant_mode == 0:
                                    T.ascend_set_flag("V_MTE3", 1)
                                    T.ascend_wait_flag("V_MTE3", 1)
                                    if is_contig == 1:
                                        T.copy(ub_cmp[0:n0, 0:OUT_COLS], COMP_CACHE[s0 : s0 + n0, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                    else:
                                        for g in T.serial(n0):
                                            sl = ub_slot[g]
                                            if sl >= 0:
                                                T.copy(ub_cmp[g : g + 1, 0:OUT_COLS], COMP_CACHE[sl : sl + 1, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                    T.ascend_set_flag("MTE3_V", 1)

                                # Half 1: wait MTE2_V(2) -> fused pool+norm+quant g = 16..n_cmp-1 (overlapped with Half-0 MTE3!)
                                if n_rows > 32:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    if n_cmp > 16:
                                        with T.SimdVF():
                                            mask32 = S.pset(32)
                                            one_v = S.vdup(T.float32(1.0), T.float32)
                                            nw0 = S.vld(ub_norm[0]) if norm_fp32 else S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
                                            nw1 = S.vld(ub_norm[64]) if norm_fp32 else S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
                                            a0f_0, a0f_1 = S.vld(ub_ape[0, 0]), S.vld(ub_ape[0, 64])
                                            a1f_0, a1f_1 = S.vld(ub_ape[1, 0]), S.vld(ub_ape[1, 64])
                                            a0b_0, a0b_1 = S.vld(ub_ape[0, 128]), S.vld(ub_ape[0, 192])
                                            a1b_0, a1b_1 = S.vld(ub_ape[1, 128]), S.vld(ub_ape[1, 192])
                                            for g in T.serial(16, n_cmp):
                                                rb = off_p0 + 2 * g
                                                pool_group_128(
                                                    ub_cmp, ub_pool, g,
                                                    S.vld(ub_p2[rb - 3, 0]), S.vadd(S.vld(ub_p2[rb - 3, 256]), a0f_0, mask32),
                                                    S.vld(ub_p2[rb - 2, 0]), S.vadd(S.vld(ub_p2[rb - 2, 256]), a1f_0, mask32),
                                                    S.vld(ub_p2[rb - 1, 128]), S.vadd(S.vld(ub_p2[rb - 1, 384]), a0b_0, mask32),
                                                    S.vld(ub_p2[rb, 128]), S.vadd(S.vld(ub_p2[rb, 384]), a1b_0, mask32),
                                                    S.vld(ub_p2[rb - 3, 64]), S.vadd(S.vld(ub_p2[rb - 3, 320]), a0f_1, mask32),
                                                    S.vld(ub_p2[rb - 2, 64]), S.vadd(S.vld(ub_p2[rb - 2, 320]), a1f_1, mask32),
                                                    S.vld(ub_p2[rb - 1, 192]), S.vadd(S.vld(ub_p2[rb - 1, 448]), a0b_1, mask32),
                                                    S.vld(ub_p2[rb, 192]), S.vadd(S.vld(ub_p2[rb, 448]), a1b_1, mask32),
                                                    nw0, nw1, one_v, mask32, INV_D, EPS, quant_mode,
                                                )
                                        if quant_mode == 0:
                                            T.ascend_set_flag("V_MTE3", 2)
                                            T.ascend_wait_flag("V_MTE3", 2)
                                            if is_contig == 1:
                                                T.copy(ub_cmp[16:n_cmp, 0:OUT_COLS], COMP_CACHE[s0 + 16 : s0 + n_cmp, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                            else:
                                                for g in T.serial(16, n_cmp):
                                                    sl = ub_slot[g]
                                                    if sl >= 0:
                                                        T.copy(ub_cmp[g : g + 1, 0:OUT_COLS], COMP_CACHE[sl : sl + 1, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                            T.ascend_set_flag("MTE3_V", 2)
                                            T.ascend_wait_flag("MTE3_V", 2)

                                if quant_mode == 1:
                                    # One normalization/quantization loop covers both halves.
                                    finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, n_cmp, INV_D, EPS, quant_mode, norm_fp32)
                                    T.ascend_set_flag("V_MTE3", 1)
                                    T.ascend_wait_flag("V_MTE3", 1)
                                    if is_contig == 1:
                                        T.copy(ub_cmp[0:n_cmp, 0:OUT_COLS], COMP_CACHE[s0 : s0 + n_cmp, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                    else:
                                        for g in T.serial(n_cmp):
                                            sl = ub_slot[g]
                                            if sl >= 0:
                                                T.copy(ub_cmp[g : g + 1, 0:OUT_COLS], COMP_CACHE[sl : sl + 1, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                    T.ascend_set_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.ascend_set_flag("S_MTE2", 1)
                                T.ascend_wait_flag("S_MTE2", 1)

                            first_write = T.max(0, u_len - pool_size - lp0)
                            end_write = n_rows
                            dest_slot = sr
                            first_position = pos_start

                    # Every AIV, including idle ones, must finish old-ring reads
                    # before any AIV can overwrite an aliased slot in this wave.
                    T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                    if first_write < end_write:
                        store_state_tail(ub_p2, STATE_CACHE, dest_slot, first_position, first_write, end_write, pool_size)

                    # Release WORK_BUF[slot_w] back to AIC (for wave w + 2)
                    # The next wave may read this wave's predecessor for its overlap window.
                    T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                    if w >= 1 and m_tile_aic + WAVE_M_TILES < total_m_tiles:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 1)
    return compressor_prefill


@T.macro
def store_mxfp8_128_chunk(ub_u8, ub_u32, row, chunk_idx, lo, hi):
    lo_b = S.vcvt(S.vcvt(lo, T.bfloat16), T.float32)
    hi_b = S.vcvt(S.vcvt(hi, T.bfloat16), T.float32)
    even, odd = S.vdintlv(lo_b, hi_b)
    amax16 = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
    left, right = S.vdintlv(amax16, amax16)
    maxima = S.vmax(left, right)
    amax32 = S.vmaxs(maxima, T.float32(1e-4))

    # Each input was rounded to BF16, so compare its fraction to 96 via carry.
    bits = T.reinterpret(amax32, "uint32x64")
    code = S.vshrs(S.vsub(bits, S.vdup((8 << 23) - (31 << 16), T.uint32)), T.uint32(23))
    inverse = T.reinterpret(S.vshls(S.vsub(S.vdup(T.uint32(254), T.uint32), code), T.uint32(23)), "float32x64")
    lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
    inv = S.vselr(inverse, S.vshrs(lane, T.uint32(4)))

    q0 = S.vcvt(S.vmul(even, inv), T.float8_e4m3fn, part=0)
    q1 = S.vcvt(S.vmul(odd, inv), T.float8_e4m3fn, part=1)
    packed = S.vor(T.reinterpret(q0, "uint32x64"), T.reinterpret(q1, "uint32x64"))
    keep = S.vcmps(S.vselr(maxima, S.vshrs(lane, 4)), 0.0, op="gt")
    packed = S.vsel(packed, S.vdup(0, T.uint32), keep)
    mask32 = S.pset(32)
    S.vsts(ub_u8[row, chunk_idx * 128], T.reinterpret(packed, "uint8x256"), mask32, dist="PK_B32", extent=128)

    code_u16 = S.vpack(code)
    code_u8 = S.vpack(code_u16)
    word0 = T.reinterpret(code_u8, "uint32x64")
    mask1 = S.pset(32, "PAT_VL1")
    S.vsts(ub_u32[row, 128 + chunk_idx], word0, mask1, "ONEPT_B32")


@T.macro
def store_raw_rows(raw_bf, RING_CACHE, KV_RAW, ub_ridx, RAW_IDX, b, t0, u_len, lp0, n_raw, pos_start, W_ring, emit_idx, fast4k):
    T.ascend_wait_flag("V_MTE3", 1)
    T.ascend_set_flag("S_MTE3", 1)
    T.ascend_wait_flag("S_MTE3", 1)
    # Only the last W valid rows seed the rolling raw cache.
    r0 = T.max(0, u_len - W_ring - lp0)
    if r0 < n_raw:
        dst_raw = T.Cast("int32", (pos_start + r0) % W_ring)
        n0 = T.min(n_raw - r0, W_ring - dst_raw)
        T.copy(raw_bf[r0:r0 + n0, :], RING_CACHE[b, dst_raw:dst_raw + n0, :])
        if r0 + n0 < n_raw:
            T.copy(raw_bf[r0 + n0:n_raw, :], RING_CACHE[b, 0:n_raw - (r0 + n0), :])
    T.copy(raw_bf[:n_raw, :], KV_RAW[t0:t0+n_raw, :], l2_cache_ctrl="NOTALLOC_CI" if fast4k else "NORMAL_FV")
    if emit_idx:
        T.copy(ub_ridx[0:n_raw, 0:3], RAW_IDX[t0 : t0 + n_raw, 0:3])
    T.ascend_set_flag("MTE3_V", 1)
    T.ascend_wait_flag("MTE3_V", 1)
    T.ascend_set_flag("MTE3_S", 1)
    T.ascend_wait_flag("MTE3_S", 1)


@T.macro
def _publish_prefix(sid, flag):
    T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
    T.ascend_sync_inter_wait("PIPE_MTE3", 6)
    if sid == 0:
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", flag)
    T.ascend_set_flag("MTE3_MTE2", 6)
    T.ascend_wait_flag("MTE3_MTE2", 6)


@T.macro
def encode_group(XBF, X, XS, total, stride, H, offset, group, origin, rows, lane, workers, source, data, scales, rotate=False):
    # Alternate two UB rows. Each slot is released separately by Vector
    # (source) and MTE3 (payload and scales) only if this lane reuses it.
    for g in T.Unroll(rows // group // workers, explicit=True):
        pos = g * workers + lane
        if pos < rows // group:
            r = origin + pos * group
            slot = g % 2
            if g > 1:
                T.ascend_wait_flag("V_MTE2", 4 + slot)
            if offset == 0 and g < 1:
                T.ascend_wait_flag("MTE2_V", 4 + slot)
            else:
                tile = T.view(source, (2 * group, H), "bfloat16")
                lo = slot * group
                if rotate:
                    # Shift by whole K panels so each Cube sees its original first
                    # panel immediately. Only the last stripe wraps the BF16 source.
                    shift = (r // 256) * 256
                    if offset + H == stride:
                        T.copy(XBF[r:r + group, offset + shift:stride],
                               tile[lo:lo + group, :H - shift], l2_cache_ctrl="NOTALLOC_KEEP")
                        if shift > 0:
                            T.copy(XBF[r:r + group, :shift],
                                   tile[lo:lo + group, H - shift:H], l2_cache_ctrl="NOTALLOC_KEEP")
                    else:
                        T.copy(XBF[r:r + group, offset + shift:offset + shift + H],
                               tile[lo:lo + group, :], l2_cache_ctrl="NOTALLOC_KEEP")
                else:
                    T.copy(XBF[r:r + group, offset:offset + H], tile[lo:lo + group, :])
                T.ascend_set_flag("MTE2_V", 6)
                T.ascend_wait_flag("MTE2_V", 6)
            if g > 1:
                T.ascend_wait_flag("MTE3_V", 4 + slot)
            encode_vector_row(source, data, scales, slot * group * H, slot * group * (H // 32), group * H, 2)
            if pos + 2 * workers < rows // group:
                T.ascend_set_flag("V_MTE2", 4 + slot)
            T.ascend_set_flag("V_MTE3", 6)
            T.ascend_wait_flag("V_MTE3", 6)
            T.copy(T.view(data, (2 * group, H), "uint8")[slot * group:(slot + 1) * group, :],
                   T.view(X, (total, stride), "uint8")[r:r + group, offset:offset + H],
                   l2_cache_ctrl="NORMAL_LV" if rotate else "NORMAL_FV")
            T.copy(T.view(scales, (2 * group, H // 32), "uint8")[slot * group:(slot + 1) * group, :],
                   T.view(XS, (total, stride // 32), "uint8")[r:r + group, offset // 32:(offset + H) // 32])
            if pos + 2 * workers < rows // group:
                T.ascend_set_flag("MTE3_V", 4 + slot)


@T.macro
def encode_part(XBF, X, XS, total, stride, H, offset, origin, rows, lane, workers, source, data, scales):
    # Alternate two UB rows. Each slot is released separately by Vector
    # (source) and MTE3 (payload and scales) only if this lane reuses it.
    for g in T.serial((rows + workers - 1) // workers):
        pos = g * workers + lane
        if pos < rows:
            r = origin + pos
            slot = g % 2
            if g > 1:
                T.ascend_wait_flag("V_MTE2", 4 + slot)
            T.copy(XBF[r, offset:offset+H], source[slot * H : (slot + 1) * H])
            T.ascend_set_flag("MTE2_V", 6)
            T.ascend_wait_flag("MTE2_V", 6)
            if g > 1:
                T.ascend_wait_flag("MTE3_V", 4 + slot)
            encode_vector_row(source, data, scales, slot * H, slot * (H // 32), H, 2)
            if pos + 2 * workers < rows:
                T.ascend_set_flag("V_MTE2", 4 + slot)
            T.ascend_set_flag("V_MTE3", 6)
            T.ascend_wait_flag("V_MTE3", 6)
            T.copy(data[slot * H : (slot + 1) * H], T.view(X, (total, stride), "uint8")[r, offset:offset+H])
            T.copy(scales[slot * (H // 32) : (slot + 1) * (H // 32)], T.view(XS, (total, stride // 32), "uint8")[r, offset//32:(offset+H)//32])
            if pos + 2 * workers < rows:
                T.ascend_set_flag("MTE3_V", 4 + slot)


@T.macro
def encode_prefill_pairs(XBF, X, XS, total, H, origin, rows, lane, workers, source, data, scales, fast4k):
    # Alternate two UB rows. Each slot is released separately by Vector
    # (source) and MTE3 (payload and scales) only if this lane reuses it.
    for g in T.serial((rows + workers - 1) // workers):
        pos = g * workers + lane
        if pos < rows:
            r = origin + pos
            slot = g % 2
            if g > 1:
                T.ascend_wait_flag("V_MTE2", 4 + slot)
            T.copy(XBF[r, :], source[slot * H : (slot + 1) * H], l2_cache_ctrl="NOTALLOC_KEEP" if fast4k else "NORMAL_FV")
            T.ascend_set_flag("MTE2_V", 6)
            T.ascend_wait_flag("MTE2_V", 6)
            if g > 1:
                T.ascend_wait_flag("MTE3_V", 4 + slot)
            encode_vector_row(source, data, scales, slot * H, slot * (H // 32), H, 2)
            if pos + 2 * workers < rows:
                T.ascend_set_flag("V_MTE2", 4 + slot)
            T.ascend_set_flag("V_MTE3", 6)
            T.ascend_wait_flag("V_MTE3", 6)
            T.copy(data[slot * H : (slot + 1) * H], T.view(X, (total, H), "uint8")[r, :], l2_cache_ctrl="NORMAL_LV" if fast4k else "NORMAL_FV")
            T.copy(scales[slot * (H // 32) : (slot + 1) * (H // 32)], T.view(XS, (total, H // 32), "uint8")[r, :])
            if pos + 2 * workers < rows:
                T.ascend_set_flag("MTE3_V", 4 + slot)


@T.macro
def prepare_wave(XBF, X, XS, cu, used, ids, has_used, batch, total, bx, sid, wave, tiles, full_wave, source, data, scales, H, full_rows, fast4k):
    # The 256x256 schedule assigns 16 AIVs per M tile. Match the Cube
    # mapping of valid TND rows, including pad requests and short chunks.
    tid = wave * 4 + bx // 8
    if tid < tiles:
        origin = T.alloc_var("int32", init=0)
        rows = T.alloc_var("int32", init=0)
        if full_wave != 0:
            origin = cu[tid // (full_rows // 256)] + (tid % (full_rows // 256)) * 256
            rows = 256
        else:
            cursor = T.alloc_var("int32", init=0)
            for b in T.serial(batch):
                if rows == 0 and ids[b] >= 0:
                    n = T.if_then_else(has_used > 0, used[b], cu[b + 1] - cu[b])
                    count = (n + 255) // 256
                    if tid < cursor + count:
                        off = (tid - cursor) * 256
                        origin = cu[b] + off
                        rows = T.min(256, n - off)
                    cursor = cursor + count
        lane = (bx % 8) * 2 + sid
        encode_prefill_pairs(XBF, X, XS, total, H, origin, rows, lane, 16, source, data, scales, fast4k)

    # Every AIV joins the barrier, even on a partial wave. Only live Cube
    # tiles consume a flag. Alternate the two flags across adjacent waves.
    T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
    T.ascend_sync_inter_wait("PIPE_MTE3", 6)
    if sid == 0 and tid < tiles:
        if wave % 2 == 0:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
        else:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
    T.ascend_set_flag("MTE3_MTE2", 6)
    T.ascend_wait_flag("MTE3_MTE2", 6)


@T.macro
def wait_wave(wave):
    if wave % 2 == 0:
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
    else:
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 5)
    T.ascend_set_flag("MTE1_MTE2", 7)
    T.ascend_wait_flag("MTE1_MTE2", 7)


@T.macro
def pool_interior_512(ub_p2, ub_ape, ub_pool, offset, end, short_loop):
    # Groups 2 and above use four rows entirely inside this AIV's current tile.
    mask32 = S.pset(32)
    for g in T.serial(2, end):
        rb = offset + 2 * g
        for c in (T.serial(8) if short_loop else T.Unroll(8, explicit=True)):
            co = c * 64
            k0, s0 = S.vld(ub_p2[rb - 3, co]), S.vadd(S.vld(ub_p2[rb - 3, 1024 + co]), S.vld(ub_ape[0, co]), mask32)
            k1, s1 = S.vld(ub_p2[rb - 2, co]), S.vadd(S.vld(ub_p2[rb - 2, 1024 + co]), S.vld(ub_ape[1, co]), mask32)
            k2, s2 = S.vld(ub_p2[rb - 1, 512 + co]), S.vadd(S.vld(ub_p2[rb - 1, 1536 + co]), S.vld(ub_ape[0, 512 + co]), mask32)
            k3, s3 = S.vld(ub_p2[rb, 512 + co]), S.vadd(S.vld(ub_p2[rb, 1536 + co]), S.vld(ub_ape[1, 512 + co]), mask32)
            mx = S.vmax(S.vmax(s0, s1, mask32), S.vmax(s2, s3, mask32), mask32)
            e0, e1, e2, e3 = S.vexpdif(s0, mx), S.vexpdif(s1, mx), S.vexpdif(s2, mx), S.vexpdif(s3, mx)
            pv = S.vdiv(
                S.vadd(S.vadd(S.vmul(e0, k0, mask32), S.vmul(e1, k1, mask32), mask32),
                       S.vadd(S.vmul(e2, k2, mask32), S.vmul(e3, k3, mask32), mask32), mask32),
                S.vadd(S.vadd(e0, e1, mask32), S.vadd(e2, e3, mask32), mask32), mask32, precision="ftz_true")
            S.vsts(ub_pool[g, co], pv, mask32)


@T.macro
def _load_d512_4k(x, wkv, wgate, a, b, row, branch, bank, ak, bk):
    if branch < 4:
        T.copy(wkv[branch * 256:(branch + 1) * 256, bk:bk + 256], b[bank, :, :])
    else:
        T.copy(wgate[(branch - 4) * 256:(branch - 3) * 256, bk:bk + 256], b[bank, :, :])
    T.copy(x[row:row + 256, ak:ak + 256], a[bank, :, :], l2_cache_ctrl="NORMAL_FV")


@T.macro
def _mm_d512_4k(a, b, sa, sb, a0, a1, b0, b1, sa0, sa1, sb0, sb1, acc, halves,
                bank, xa, xb, col, width, first, clear, end, wave):
    # Two independent K=128 loads per K=256 panel. Each L0 bank can be
    # refilled as soon as its own MAD retires. The first panel has no owner.
    if not first:
        T.ascend_wait_flag("M_MTE1", 0)
    T.copy(a[bank, :, :128], a0)
    T.copy(b[bank, col:col + width, :128], b0[:width, :])
    if wave == 0:
        T.copy(sa[:, xa:xa + 2], sa0)
    else:
        T.copy(sa[:, xb:xb + 2], sa0)
    T.copy(sb[col:col + width, xb:xb + 2], sb0[:width, :])
    T.ascend_set_flag("MTE1_M", 0)
    if not first:
        T.ascend_wait_flag("M_MTE1", 1)
    T.copy(a[bank, :, 128:256], a1)
    T.copy(b[bank, col:col + width, 128:256], b1[:width, :])
    if wave == 0:
        T.copy(sa[:, xa + 2:xa + 4], sa1)
    else:
        T.copy(sa[:, xb + 2:xb + 4], sa1)
    T.copy(sb[col:col + width, xb + 2:xb + 4], sb1[:width, :])
    T.ascend_set_flag("MTE1_M", 1)
    if width == 256 or col == 128:
        T.ascend_set_flag("MTE1_MTE2", bank)

    T.ascend_wait_flag("MTE1_M", 0)
    if width == 256:
        T.gemm_blockscaled(a0, b0, acc, sa0, sb0, transpose_B=True, clear_accum=clear, unit_flag_ctrl=2)
    else:
        T.gemm_blockscaled(a0, b0[:128, :], halves[col // 128, :, :], sa0, sb0[:128, :],
                           transpose_B=True, clear_accum=clear, unit_flag_ctrl=2)
    T.ascend_set_flag("M_MTE1", 0)
    T.ascend_wait_flag("MTE1_M", 1)
    if width == 256:
        T.gemm_blockscaled(a1, b1, acc, sa1, sb1, transpose_B=True, clear_accum=False, unit_flag_ctrl=2)
    else:
        T.gemm_blockscaled(a1, b1[:128, :], halves[col // 128, :, :], sa1, sb1[:128, :],
                           transpose_B=True, clear_accum=False, unit_flag_ctrl=end)
    T.ascend_set_flag("M_MTE1", 1)


@T.macro
def _project_d512_4k(x, xs, wkv, wgate, work, a, b, sa, sb, prefix,
                     a0, a1, b0, b1, sa0, sa1, sb0, sb1, acc, halves, m, branch, waves):
    # Four 256-row tiles per wave. The first wave alone has its activation
    # columns packed in consumption order. The weight K order never changes.
    for p in T.serial(1, 3):
        T.copy(x[m * 256:(m + 1) * 256, p * 256:(p + 1) * 256], a[p, :, :])
        T.ascend_set_flag("MTE2_MTE1", p)
    for w in T.serial(waves):
        row = w * 1024 + m * 256
        following = row + 1024
        xstart = T.alloc_var("int32", init=0)
        if w > 0:
            xstart = m
            # K=0 can use the first 16 scale pairs while the previous wave
            # still needs the full scale buffer. Reopen L0C one N half at a time.
            for half in T.Unroll(2, explicit=True):
                if half == 0:
                    T.ascend_wait_flag("MTE2_MTE1", w % 3)
                _mm_d512_4k(a, b, prefix, sb, a0, a1, b0, b1, sa0, sa1, sb0, sb1, acc, halves,
                            w % 3, (m % 4) * 4, (m % 4) * 4, half * 128, 128, False, True, 2, w)
            T.ascend_wait_flag("MTE1_MTE2", w % 3)
            k = (m + 3) * 256
            _load_d512_4k(x, wkv, wgate, a, b, row, branch, w % 3, k, k)
            T.ascend_set_flag("MTE2_MTE1", w % 3)

        # Three L1 banks span wave boundaries, since 28 panels advance the
        # starting bank by one. Refill the released panel three steps ahead.
        for kt in T.serial(T.if_then_else(w == 0, 0, 1), 26):
            bank = (w + kt) % 3
            T.ascend_wait_flag("MTE2_MTE1", bank)
            _mm_d512_4k(a, b, sa, sb, a0, a1, b0, b1, sa0, sa1, sb0, sb1, acc, halves,
                        bank, (kt % 28) * 4, T.floormod(m + kt, 28) * 4, 0, 256,
                        (w == 0 and kt == 0), kt == 0, 2, w)
            T.ascend_wait_flag("MTE1_MTE2", bank)
            nxt = kt + 3
            if nxt < 28:
                if w == 0 and nxt == 4:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 3)
                    T.copy(xs[row:row + 256, 16:48], sa[:, 16:48])
                if w == 0 and nxt == 12:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2)
                    T.copy(xs[row:row + 256, 48:80], sa[:, 48:80])
                if w == 0 and nxt == 20:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 4)
                    T.copy(xs[row:row + 256, 80:112], sa[:, 80:112])
                _load_d512_4k(x, wkv, wgate, a, b, row, branch, bank,
                              ((xstart + nxt) % 28) * 256, ((m + nxt) % 28) * 256)
                T.ascend_set_flag("MTE2_MTE1", bank)
            elif w + 1 < waves:
                if w % 2 == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 5)
                else:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7)
                T.copy(xs[following:following + 256, :16], prefix[:, :])
                _load_d512_4k(x, wkv, wgate, a, b, following, branch, bank, m * 256, m * 256)
                T.ascend_set_flag("MTE2_MTE1", bank)

        if w >= 2:
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
        # Finish the last two panels by N half. FIXPIPE can publish the
        # first half while Cube still accumulates the second half.
        for half in T.Unroll(2, explicit=True):
            for step in T.serial(2):
                kt = 26 + step
                bank = (w + kt) % 3
                if half == 0:
                    T.ascend_wait_flag("MTE2_MTE1", bank)
                _mm_d512_4k(a, b, sa, sb, a0, a1, b0, b1, sa0, sa1, sb0, sb1, acc, halves,
                            bank, (kt % 28) * 4, T.floormod(m + kt, 28) * 4, half * 128, 128,
                            False, False, T.Select(kt == 27, 3, 2), w)
                if half == 1:
                    T.ascend_wait_flag("MTE1_MTE2", bank)
                    if w + 1 < waves:
                        if step == 1:
                            # Both final readers of sa have retired. Panel 1
                            # was prefetched but cannot issue before this copy.
                            T.copy(xs[following:following + 256, :], sa[:, :])
                            T.ascend_set_flag("MTE2_MTE1", (w + 2) % 3)
                        k = (m + 1 + step) * 256
                        _load_d512_4k(x, wkv, wgate, a, b, following, branch, bank, k, k)
                        if step == 1:
                            T.ascend_set_flag("MTE2_MTE1", bank)
            out = branch * 256 + half * 128
            T.copy(halves[half, :, :], work[w % 2, m * 256:(m + 1) * 256, out:out + 128],
                   unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
            if w + 1 == waves:
                if half == 1:
                    T.ascend_sync_inter_arrive("PIPE_FIX", 10)
                    T.ascend_sync_inter_wait("PIPE_FIX", 10)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", half * 9)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + half * 9)
            elif half == 1:
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)


@tilelang.jit(
    target="ascend",
    pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def build_compress_d512(weight_dtype: int = 1, num_cores: int = 32, pool_size=8, quant_mode=0, online=False, has_ape=True, emit_idx=True, tile_m=256, tile_n=256, norm_fp32=False, split_start=False, full_rows=4096, single=False):
    norm_dtype = "float32" if norm_fp32 else "bfloat16"
    H = 7168
    D_c = 512
    R = 2
    TILE_M, TILE_N = tile_m, tile_n
    BRANCHES = (4 * D_c) // TILE_N
    HALF = BRANCHES // 2
    VECTORS_PER_TILE = 2 * BRANCHES
    ROWS_PER_VECTOR = TILE_M // VECTORS_PER_TILE
    TILE_K = 256 if weight_dtype == 1 else 128
    K_FULL = H // TILE_K  # 28 (FP8) or 56 (BF16), exact zero tail!
    SF_PAIRS = TILE_K // 64
    # Short tiles leave L1 room to prefetch extra weight slices during quantization.
    L1_STAGES = (6 if TILE_N == 128 else 4) if online and TILE_M <= 128 else 3
    # Short single-request tiles fit in one wave. They share the flat input
    # encoder with D=128 and need no lookahead or per-tile metadata scan.
    streamed = online and TILE_M == 256 and TILE_N == 256
    fast4k = streamed and split_start and full_rows == 4096 and num_cores == 32
    INV_D = 1.0 / float(D_c)
    P2_ROWS = 16
    WAVE_M_TILES = num_cores // BRANCHES
    WAVE_ROWS = WAVE_M_TILES * TILE_M
    IN_DTYPE = "float8_e4m3fn" if weight_dtype == 1 else "bfloat16"
    OUT_DTYPE = "uint8" if quant_mode == 1 else "bfloat16"
    OUT_COLS = 528 if quant_mode == 1 else D_c
    UB_OUT_COLS = 544 if quant_mode == 1 else D_c  # 32B-aligned UB stride
    U32_STRIDE = UB_OUT_COLS // 4

    T_total = T.dynamic("T_total")
    T_sf = T_total if online else T.dynamic("T_sf")
    N_sf = T.dynamic("N_sf")
    B_dyn = T.dynamic("B_dyn")
    W_ring = T.dynamic("W_ring")
    num_state_slots = T.dynamic("num_state_slots")
    comp_total_rows = T.dynamic("comp_total_rows")
    max_comp = T.dynamic("max_comp")


    @T.prim_func
    def compressor_prefill(
        X: T.Tensor((T_total, H), IN_DTYPE),
        XBF: T.Tensor((T_total if online else 1,H), "bfloat16"),
        X_SCALE: T.Tensor((T_sf, H // 64), "int16"),
        W_kv: T.Tensor((2 * D_c, H), IN_DTYPE),
        W_gate: T.Tensor((2 * D_c, H), IN_DTYPE),
        W_kv_SCALE: T.Tensor((N_sf, H // 64), "int16"),
        W_gate_SCALE: T.Tensor((N_sf, H // 64), "int16"),
        CU_SEQLENS: T.Tensor((B_dyn + 1,), "int32"),
        START_POS: T.Tensor((B_dyn,), "int32"),
        SEQUSED: T.Tensor((B_dyn,), "int32"),
        APE: T.Tensor((R, 2 * D_c), "float32"),
        NORM_W: T.Tensor((D_c,), norm_dtype),
        STATE_CACHE: T.Tensor((num_state_slots, pool_size, 4 * D_c), "float32"),
        STATE_INDICES: T.Tensor((B_dyn,), "int32"),
        SLOT: T.Tensor((B_dyn, max_comp), "int32"),
        COMP_CACHE: T.Tensor((comp_total_rows, OUT_COLS), OUT_DTYPE),
        RING_CACHE: T.Tensor((B_dyn, W_ring, D_c), "bfloat16"),
        KV_RAW: T.Tensor((T_total, D_c), "bfloat16"),
        RAW_IDX: T.Tensor((T_total, 3) if emit_idx else (B_dyn,), "int32"),
        WORK_BUF: T.Tensor((2, WAVE_ROWS, 4 * D_c), "float32"),
        HAS_SEQUSED: T.int32,
        EPS: T.float32,
    ):
        with T.MixedKernel(num_cores, sids=2) as (bx, sid):
            if online and not streamed:
                with T.Vector():
                    source = T.alloc_shared((2 * H,), "bfloat16")
                    data = T.alloc_shared((2 * H,), "uint8")
                    scales = T.alloc_shared((2 * H // 32,), "uint8")
                    encode_prefill_pairs(
                        XBF, X, X_SCALE, T_total, H, 0, T_total, bx * 2 + sid, 64, source, data, scales, fast4k
                    )
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                    T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                    if sid == 0:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
            if streamed:
                source = T.alloc_shared(((16384 if split_start else 2 * H),), "bfloat16")
                data = T.alloc_shared(((16384 if split_start else 2 * H),), "uint8")
                scales = T.alloc_shared(((16384 if split_start else 2 * H) // 32,), "uint8")
            x_l1 = T.alloc_l1((L1_STAGES, TILE_M, TILE_K), IN_DTYPE)
            w_l1 = T.alloc_l1((L1_STAGES, TILE_N, TILE_K), IN_DTYPE)
            if weight_dtype == 1:
                l1_sfa = T.alloc_l1((TILE_M, H // 64), "int16")  # 56KB: full-K scale preloaded ONCE per task!
                l1_sfb = T.alloc_l1((TILE_N, H // 64), "int16")  # 56KB (total L1 = 496KB < 512KB)
                if fast4k:
                    next_sfa = T.alloc_l1((256, 16), "int16")  # 8 KiB, total L1 504 KiB.
                l0a_0 = T.alloc_l0a((TILE_M, 128), "float8_e4m3fn")
                l0a_1 = T.alloc_l0a((TILE_M, 128), "float8_e4m3fn")
                l0b_0 = T.alloc_l0b((TILE_N, 128), "float8_e4m3fn")
                l0b_1 = T.alloc_l0b((TILE_N, 128), "float8_e4m3fn")
                l0_sfa_0 = T.alloc_l0a_sf(l0a_0, sf_dtype="int16")
                l0_sfa_1 = T.alloc_l0a_sf(l0a_1, sf_dtype="int16")
                l0_sfb_0 = T.alloc_l0b_sf(l0b_0, sf_dtype="int16")
                l0_sfb_1 = T.alloc_l0b_sf(l0b_1, sf_dtype="int16")
            l0c = T.alloc_l0c((TILE_M, TILE_N), "float32")

            if split_start:
                # This specialization is 256 x 256. In NZ, each N half is
                # contiguous in L0C. Alias the accumulator, without extra L0 space.
                halves = T.view(l0c, (2, TILE_M, 128), "float32")
                T.annotate_layout({halves: make_ascend_l0c_layout(halves)})
            # AIV UB. The streamed input encoder also needs scratch space.
            ub_p2 = T.alloc_shared((P2_ROWS, 4 * D_c), "float32")           # 128KB
            ub_prev = T.alloc_shared((3, 4 * D_c), "float32")               # 24KB
            ub_ape = T.alloc_shared((R, 2 * D_c), "float32")                # 8KB
            ub_norm = T.alloc_shared((D_c,), norm_dtype)
            ub_pool = T.alloc_shared((P2_ROWS // R, D_c), "float32")        # 16KB
            zero_raw = T.alloc_shared((D_c,), "bfloat16")
            raw_bf = T.alloc_shared((P2_ROWS, D_c), "bfloat16")
            if split_start and quant_mode == 0:
                # Pooling is the last reader of ub_prev. PIPE_V drains those reads
                # before the BF16 pack. MTE3 -> V -> MTE2 protects the next refill.
                ub_cmp = T.view(ub_prev, (3 * 4 * 2, D_c), "bfloat16")
            else:
                ub_cmp = T.alloc_shared((P2_ROWS // R, UB_OUT_COLS), OUT_DTYPE)
            ub_cmp_u32 = T.view(ub_cmp, (P2_ROWS // R, U32_STRIDE), dtype="uint32") if quant_mode == 1 else None
            ub_ridx = T.alloc_shared((P2_ROWS, 8), "int32") if emit_idx else None                 # 0.5KB
            ub_slot = T.alloc_shared((16,), "int32")

            if split_start:
                # The split schedule guarantees at least 1024 physical input rows.
                # Overlap read-only UB staging with replay-time validation of the live length.
                with T.Vector():
                    if fast4k:
                        pos = (bx * 2 + sid) * 8
                        shift = (pos // 256) * 256
                        T.copy(XBF[pos:pos + 8, shift:shift + 1024], T.view(source, (16, 1024), "bfloat16")[:8, :],
                               l2_cache_ctrl="NOTALLOC_KEEP")
                    else:
                        pos = (bx * 2 + sid) * 4
                        T.copy(XBF[pos:pos + 4, :2048], T.view(source, (8, 2048), "bfloat16")[:4, :])
                    T.ascend_set_flag("MTE2_V", 4)

            # Check the live TND lengths on device on every replay. The split path
            # requires every request to fill its share of the physical input.
            full_wave = T.alloc_var("int32", init=1 if streamed else 0)
            total_m_tiles = T.alloc_var("int32", init=0)
            if split_start and single:
                # B=1, cu=[0,full_rows] by contract. Live length and state can change on replay.
                live_rows = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[0], full_rows)
                if STATE_INDICES[0] >= 0:
                    total_m_tiles = (live_rows + 255) // 256
                if live_rows != full_rows or STATE_INDICES[0] < 0:
                    full_wave = 0
            else:
                for bi in T.serial(B_dyn):
                    if STATE_INDICES[bi] >= 0:
                        qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                        ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                        if streamed:
                            if ui != full_rows:
                                full_wave = 0
                        if ui > 0:
                            total_m_tiles = total_m_tiles + (ui + TILE_M - 1) // TILE_M
                    else:
                        full_wave = 0
            n_waves = (total_m_tiles + WAVE_M_TILES - 1) // WAVE_M_TILES

            if streamed:
                with T.Vector():
                    if split_start and full_wave == 0:
                        T.ascend_wait_flag("MTE2_V", 4)
                        T.ascend_set_flag("V_MTE2", 7)
                        T.ascend_wait_flag("V_MTE2", 7)
                    if n_waves > 0:
                        if split_start and full_wave != 0:
                            # Keep the first 8192 values per UB bank. Four staggered K
                            # stripes (1024 + 3 x 2048) overlap quantization with projection.
                            lane = bx * 2 + sid
                            if fast4k:
                                encode_group(XBF, X, X_SCALE, T_total, H, 1024, 0, 8, 0, 1024, lane, 64, source, data, scales, True)
                                _publish_prefix(sid, 7)
                                encode_group(XBF, X, X_SCALE, T_total, H, 2048, 1024, 4, 0, 1024, lane, 64, source, data, scales, True)
                                _publish_prefix(sid, 3)
                                encode_group(XBF, X, X_SCALE, T_total, H, 2048, 3072, 4, 0, 1024, lane, 64, source, data, scales, True)
                                _publish_prefix(sid, 2)
                                encode_group(XBF, X, X_SCALE, T_total, H, 2048, 5120, 4, 0, 1024, lane, 64, source, data, scales, True)
                                _publish_prefix(sid, 4)
                            else:
                                encode_group(XBF, X, X_SCALE, T_total, H, 2048, 0, 4, 0, 1024, lane, 64, source, data, scales)
                                _publish_prefix(sid, 7)
                                encode_group(XBF, X, X_SCALE, T_total, H, 2048, 2048, 4, 0, 1024, lane, 64, source, data, scales)
                                _publish_prefix(sid, 3)
                                encode_part(XBF, X, X_SCALE, T_total, H, 3072, 4096, 0, 1024, lane, 64, source, data, scales)
                                _publish_prefix(sid, 2)
                        else:
                            prepare_wave(
                                XBF, X, X_SCALE, CU_SEQLENS, SEQUSED, STATE_INDICES, HAS_SEQUSED,
                                B_dyn, T_total, bx, sid, 0, total_m_tiles, full_wave, source, data, scales, H, full_rows, fast4k,
                            )

            with T.Cube():
                if weight_dtype == 1:
                    # Persistent W_SCALE in L1 (loaded ONCE per kernel!) + cross-wave L1 prefetch
                    local_m0 = bx // BRANCHES
                    branch0 = bx % BRANCHES
                    # Preserve the 256-row schedule's reduction order for subtiles.
                    base_k0 = (local_m0 // (256 // TILE_M)) % K_FULL
                    x_row_cur = T.alloc_var("int32", init=0)
                    valid_m_cur = T.alloc_var("int32", init=0)
                    if local_m0 < total_m_tiles:
                        if full_wave != 0:
                            x_row_cur = local_m0 * TILE_M if split_start else CU_SEQLENS[local_m0 // (full_rows // 256)] + (local_m0 % (full_rows // 256)) * TILE_M
                            valid_m_cur = TILE_M
                        else:
                            acc_m0 = T.alloc_var("int32", init=0)
                            found0 = T.alloc_var("int32", init=0)
                            for bi in T.serial(B_dyn):
                                if found0 == 0 and STATE_INDICES[bi] >= 0:
                                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                    if ui > 0:
                                        mt_b = (ui + TILE_M - 1) // TILE_M
                                        if local_m0 < acc_m0 + mt_b:
                                            toff0 = (local_m0 - acc_m0) * TILE_M
                                            x_row_cur = CU_SEQLENS[bi] + toff0
                                            valid_m_cur = T.min(TILE_M, ui - toff0)
                                            found0 = 1
                                        acc_m0 = acc_m0 + mt_b
                        if branch0 < HALF:
                            T.copy(W_kv_SCALE[branch0 * TILE_N : (branch0 + 1) * TILE_N, 0 : H // 64], l1_sfb[:, :])
                        else:
                            T.copy(W_gate_SCALE[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, 0 : H // 64], l1_sfb[:, :])
                        k0_col = base_k0 * TILE_K
                        if branch0 < HALF:
                            T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        else:
                            T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        if online:
                            for p in T.serial(1, L1_STAGES):
                                k_col = ((base_k0 + p) % K_FULL) * TILE_K
                                if branch0 < HALF:
                                    T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                else:
                                    T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                        if online:
                            if split_start and full_wave != 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7)
                            else:
                                wait_wave(0)
                        if fast4k and full_wave != 0:
                            T.copy(X_SCALE[x_row_cur:x_row_cur + 256, :16], l1_sfa[:, :16])
                            T.copy(X[x_row_cur:x_row_cur + 256, :256], x_l1[0, :, :])
                        else:
                            if split_start and full_wave != 0:
                                T.copy(X_SCALE[x_row_cur:x_row_cur+TILE_M, 0:32], l1_sfa[:, 0:32], l2_cache_ctrl="NORMAL_FV")
                            else:
                                T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                            T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                        T.ascend_set_flag("MTE2_MTE1", 0)

                    # The flat encoder signals even inactive Cube tiles. Drain those credits.
                    if online and not streamed:
                        if local_m0 >= total_m_tiles:
                            wait_wave(0)
                    if fast4k and full_wave != 0:
                        _project_d512_4k(
                            X, X_SCALE, W_kv, W_gate, WORK_BUF, x_l1, w_l1, l1_sfa, l1_sfb, next_sfa,
                            l0a_0, l0a_1, l0b_0, l0b_1, l0_sfa_0, l0_sfa_1, l0_sfb_0, l0_sfb_1,
                            l0c, halves, local_m0, branch0, n_waves,
                        )
                    # A replay may change live lengths. The original TND schedule
                    # consumes the same first-panel credit in all other cases.
                    generic_waves = T.if_then_else(full_wave != 0, 0, n_waves) if fast4k else n_waves
                    for w in T.serial(generic_waves):
                        slot_w = w % 2
                        m_tile_id = w * WAVE_M_TILES + local_m0
                        if m_tile_id < total_m_tiles:
                            if w == 0 or full_wave == 0:
                                for p in T.serial(1, L1_STAGES):
                                    k_col = ((base_k0 + p) % K_FULL) * TILE_K
                                    T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k_col : k_col + TILE_K], x_l1[p, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                    if not online or w > 0:
                                        if branch0 < HALF:
                                            T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                        else:
                                            T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", p)

                            # The last full wave has no L1 lookahead. Keep its
                            # final K tiles resident until both N halves consume them.
                            split_tail = T.if_then_else(full_wave != 0 and w + 1 == n_waves, 1, 0) if split_start else 0
                            for kt in T.serial(K_FULL - split_tail * 2):
                                s = kt % L1_STAGES
                                sf_c = ((base_k0 + kt) % K_FULL) * SF_PAIRS
                                T.ascend_wait_flag("MTE2_MTE1", s)
                                if w > 0 or kt > 0:
                                    T.ascend_wait_flag("M_MTE1", 0)
                                T.copy(x_l1[s, :, 0:128], l0a_0)
                                T.copy(w_l1[s, :, 0:128], l0b_0)
                                T.copy(l1_sfa[:, sf_c : sf_c + 2], l0_sfa_0)
                                T.copy(l1_sfb[:, sf_c : sf_c + 2], l0_sfb_0)
                                T.ascend_set_flag("MTE1_M", 0)
                                if w > 0 or kt > 0:
                                    T.ascend_wait_flag("M_MTE1", 1)
                                T.copy(x_l1[s, :, 128:256], l0a_1)
                                T.copy(w_l1[s, :, 128:256], l0b_1)
                                T.copy(l1_sfa[:, sf_c + 2 : sf_c + 4], l0_sfa_1)
                                T.copy(l1_sfb[:, sf_c + 2 : sf_c + 4], l0_sfb_1)
                                T.ascend_set_flag("MTE1_M", 1)
                                T.ascend_set_flag("MTE1_MTE2", s)

                                T.ascend_wait_flag("MTE1_M", 0)
                                T.gemm_blockscaled(
                                    l0a_0, l0b_0, l0c, transpose_B=True, clear_accum=(kt == 0),
                                    unit_flag_ctrl=2, SFA=l0_sfa_0, SFB=l0_sfb_0,
                                )
                                T.ascend_set_flag("M_MTE1", 0)
                                T.ascend_wait_flag("MTE1_M", 1)
                                T.gemm_blockscaled(
                                    l0a_1, l0b_1, l0c, transpose_B=True, clear_accum=False,
                                    unit_flag_ctrl=T.Select(kt == K_FULL - 1, 3, 2), SFA=l0_sfa_1, SFB=l0_sfb_1,
                                )
                                T.ascend_set_flag("M_MTE1", 1)
                                T.ascend_wait_flag("MTE1_MTE2", s)
                                nxt = kt + L1_STAGES
                                if nxt < K_FULL:
                                    # Starting K differs by M tile. Fence the first suffix prefetch.
                                    if split_start and full_wave != 0 and w == 0 and base_k0 + nxt == 8:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 3)
                                        T.copy(X_SCALE[x_row_cur:x_row_cur+TILE_M, 32:64], l1_sfa[:, 32:64], l2_cache_ctrl="NORMAL_FV")
                                    if split_start and full_wave != 0 and w == 0 and base_k0 + nxt == 16:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2)
                                        T.copy(X_SCALE[x_row_cur:x_row_cur+TILE_M, 64:H//64], l1_sfa[:, 64:H//64], l2_cache_ctrl="NORMAL_FV")
                                    k_col = ((base_k0 + nxt) % K_FULL) * TILE_K
                                    T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k_col : k_col + TILE_K], x_l1[s, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                    if branch0 < HALF:
                                        T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", s)
                                elif streamed and full_wave != 0 and w + 1 < n_waves and nxt < K_FULL + 2:
                                    # K has 28 slices and L1 has 3 stages. Slices 25
                                    # and 26 release slots 1 and 2 for the next wave.
                                    # Slot 0 and X scales stay live through slice 27.
                                    future = m_tile_id + WAVE_M_TILES
                                    future_row = future * TILE_M if split_start else CU_SEQLENS[future // (full_rows // 256)] + (future % (full_rows // 256)) * TILE_M
                                    if nxt == K_FULL:
                                        wait_wave(w + 1)
                                    k_col = ((base_k0 + nxt - K_FULL + 1) % K_FULL) * TILE_K
                                    T.copy(X[future_row : future_row + TILE_M, k_col : k_col + TILE_K], x_l1[s, 0:TILE_M, :], l2_cache_ctrl="NORMAL_FV")
                                    if branch0 < HALF:
                                        T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])

                            if w >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                            if split_start and split_tail != 0:
                                # Each half finishes the same FP32 K reduction. Consume the
                                # L1 ready flags once, then read the resident tiles again.
                                # Unit flag 3 hands each finished half to FIXP. The two
                                # paired AIVs wait on 0/16 and then 9/25, respectively.
                                for half_id in T.Unroll(2, explicit=True):
                                    for step in T.serial(2):
                                        kt = K_FULL - 2 + step
                                        s = kt % L1_STAGES
                                        sf_c = ((base_k0 + kt) % K_FULL) * SF_PAIRS
                                        if half_id == 0:
                                            T.ascend_wait_flag("MTE2_MTE1", s)
                                        T.ascend_wait_flag("M_MTE1", 0)
                                        T.copy(x_l1[s, :, 0:128], l0a_0)
                                        T.copy(w_l1[s, half_id * 128:(half_id + 1) * 128, 0:128], l0b_0[0:128, :])
                                        T.copy(l1_sfa[:, sf_c : sf_c + 2], l0_sfa_0)
                                        T.copy(l1_sfb[half_id * 128:(half_id + 1) * 128, sf_c : sf_c + 2], l0_sfb_0[0:128, :])
                                        T.ascend_set_flag("MTE1_M", 0)
                                        T.ascend_wait_flag("M_MTE1", 1)
                                        T.copy(x_l1[s, :, 128:256], l0a_1)
                                        T.copy(w_l1[s, half_id * 128:(half_id + 1) * 128, 128:256], l0b_1[0:128, :])
                                        T.copy(l1_sfa[:, sf_c + 2 : sf_c + 4], l0_sfa_1)
                                        T.copy(l1_sfb[half_id * 128:(half_id + 1) * 128, sf_c + 2 : sf_c + 4], l0_sfb_1[0:128, :])
                                        T.ascend_set_flag("MTE1_M", 1)

                                        T.ascend_wait_flag("MTE1_M", 0)
                                        T.gemm_blockscaled(
                                            l0a_0, l0b_0[0:128, :], halves[half_id, :, :], transpose_B=True, clear_accum=False,
                                            unit_flag_ctrl=2, SFA=l0_sfa_0, SFB=l0_sfb_0[0:128, :],
                                        )
                                        T.ascend_set_flag("M_MTE1", 0)
                                        T.ascend_wait_flag("MTE1_M", 1)
                                        T.gemm_blockscaled(
                                            l0a_1, l0b_1[0:128, :], halves[half_id, :, :], transpose_B=True, clear_accum=False,
                                            unit_flag_ctrl=T.Select(kt == K_FULL - 1, 3, 2), SFA=l0_sfa_1, SFB=l0_sfb_1[0:128, :],
                                        )
                                        T.ascend_set_flag("M_MTE1", 1)
                                    out_col = branch0 * TILE_N + half_id * 128
                                    T.copy(halves[half_id, :, :],
                                           WORK_BUF[slot_w, local_m0 * TILE_M:(local_m0 + 1) * TILE_M, out_col:out_col + 128],
                                           unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
                                    # All 32 FIXP producers must publish the second half
                                    # before a paired AIV can read from other cores.
                                    if half_id == 1:
                                        T.ascend_sync_inter_arrive("PIPE_FIX", 10)
                                        T.ascend_sync_inter_wait("PIPE_FIX", 10)
                                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", half_id * 9)
                                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + half_id * 9)
                            else:
                                T.copy(
                                    l0c[0:TILE_M, 0:TILE_N],
                                    WORK_BUF[slot_w, local_m0 * TILE_M : (local_m0 + 1) * TILE_M, branch0 * TILE_N : (branch0 + 1) * TILE_N],
                                    unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV",
                                )
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)

                            # Cross-wave prefetch for wave w+1 (overlapped with MAD + FixPipe!)
                            nxt_mt = m_tile_id + WAVE_M_TILES
                            if nxt_mt < total_m_tiles:
                                if full_wave != 0:
                                    x_row_cur = nxt_mt * TILE_M if split_start else CU_SEQLENS[nxt_mt // (full_rows // 256)] + (nxt_mt % (full_rows // 256)) * TILE_M
                                    valid_m_cur = TILE_M
                                else:
                                    acc_mn = T.alloc_var("int32", init=0)
                                    found_n = T.alloc_var("int32", init=0)
                                    for bi in T.serial(B_dyn):
                                        if found_n == 0 and STATE_INDICES[bi] >= 0:
                                            qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                            ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                            if ui > 0:
                                                mt_b = (ui + TILE_M - 1) // TILE_M
                                                if nxt_mt < acc_mn + mt_b:
                                                    toffn = (nxt_mt - acc_mn) * TILE_M
                                                    x_row_cur = CU_SEQLENS[bi] + toffn
                                                    valid_m_cur = T.min(TILE_M, ui - toffn)
                                                    found_n = 1
                                                acc_mn = acc_mn + mt_b
                                if streamed and full_wave == 0:
                                    wait_wave(w + 1)
                                T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                k0_col = base_k0 * TILE_K
                                T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                if branch0 < HALF:
                                    T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                else:
                                    T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 0)
                                if full_wave != 0:
                                    T.ascend_set_flag("MTE2_MTE1", 1)
                                    T.ascend_set_flag("MTE2_MTE1", 2)
                    if local_m0 < total_m_tiles:
                        T.ascend_wait_flag("M_MTE1", 0)
                        T.ascend_wait_flag("M_MTE1", 1)
                else:
                    for w in T.serial(n_waves):
                        slot_w = w % 2
                        local_m = bx // BRANCHES
                        branch = bx % BRANCHES
                        m_tile_id = w * WAVE_M_TILES + local_m
                        if m_tile_id < total_m_tiles:
                            acc_m = T.alloc_var("int32", init=0)
                            x_row = T.alloc_var("int32", init=0)
                            valid_m = T.alloc_var("int32", init=0)
                            found = T.alloc_var("int32", init=0)
                            for bi in T.serial(B_dyn):
                                if found == 0 and STATE_INDICES[bi] >= 0:
                                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                    if ui > 0:
                                        mt_b = (ui + TILE_M - 1) // TILE_M
                                        if m_tile_id < acc_m + mt_b:
                                            toff = (m_tile_id - acc_m) * TILE_M
                                            x_row = CU_SEQLENS[bi] + toff
                                            valid_m = T.min(TILE_M, ui - toff)
                                            found = 1
                                        acc_m = acc_m + mt_b
                            base_k = (bx // BRANCHES) % K_FULL
                            for p in T.serial(L1_STAGES):
                                k_col = ((base_k + p) % K_FULL) * TILE_K
                                T.copy(X[x_row : x_row + valid_m, k_col : k_col + TILE_K], x_l1[p, 0:valid_m, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                if branch < HALF:
                                    T.copy(W_kv[branch * TILE_N : (branch + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                else:
                                    T.copy(W_gate[(branch - HALF) * TILE_N : (branch - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                T.ascend_set_flag("MTE2_MTE1", p)
                            for kt in T.serial(K_FULL):
                                s = kt % L1_STAGES
                                T.ascend_wait_flag("MTE2_MTE1", s)
                                if kt == K_FULL - 1:
                                    T.gemm(x_l1[s, :, :], w_l1[s, :, :], l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                                else:
                                    T.gemm(x_l1[s, :, :], w_l1[s, :, :], l0c, transpose_B=True, clear_accum=(kt == 0), unit_flag_ctrl=2)
                                T.ascend_set_flag("MTE1_MTE2", s)
                                T.ascend_wait_flag("MTE1_MTE2", s)
                                nxt = kt + L1_STAGES
                                if nxt < K_FULL:
                                    k_col = ((base_k + nxt) % K_FULL) * TILE_K
                                    T.copy(X[x_row : x_row + valid_m, k_col : k_col + TILE_K], x_l1[s, 0:valid_m, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                    if branch < HALF:
                                        T.copy(W_kv[branch * TILE_N : (branch + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[(branch - HALF) * TILE_N : (branch - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", s)
                            if w >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                            T.copy(
                                l0c[0:TILE_M, 0:TILE_N],
                                WORK_BUF[slot_w, local_m * TILE_M : (local_m + 1) * TILE_M, branch * TILE_N : (branch + 1) * TILE_N],
                                unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV",
                            )
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
            with T.Vector():
                if has_ape:
                    T.copy(APE[0:R, 0 : 2 * D_c], ub_ape[0:R, 0 : 2 * D_c])
                else:
                    T.fill(ub_ape, 0.0)
                T.copy(NORM_W[0:D_c], ub_norm[0:D_c])
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)

                # Clear only padding and inactive requests, including when no GEMM wave runs.
                aiv_id = bx * 2 + sid
                if emit_idx:
                    for j in T.Unroll(3, explicit=True):
                        ub_ridx[0, j] = -1
                    T.ascend_set_flag("S_MTE3", 0)
                    T.ascend_wait_flag("S_MTE3", 0)
                for bi in T.serial(B_dyn):
                    begin = CU_SEQLENS[bi]
                    length = CU_SEQLENS[bi + 1] - begin
                    used = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], length)
                    live = T.if_then_else(STATE_INDICES[bi] < 0, 0, used)
                    if aiv_id < length - live:
                        T.fill(zero_raw, 0.0)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        for r in T.serial(live + aiv_id, length, 64):
                            T.copy(zero_raw, KV_RAW[begin+r, :])
                            if emit_idx:
                                T.copy(ub_ridx[0:1, 0:3], RAW_IDX[begin+r:begin+r+1, 0:3])
                        # The UB allocator may reuse zero_raw for subsequent MTE2
                        # loads. Finish the padding stores before reusing it.
                        T.ascend_set_flag("MTE3_MTE2", 2)
                        T.ascend_wait_flag("MTE3_MTE2", 2)
                        T.ascend_set_flag("MTE3_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)
                if emit_idx:
                    T.ascend_set_flag("MTE3_S", 0)
                    T.ascend_wait_flag("MTE3_S", 0)

                for w in T.serial(n_waves):
                    slot_w = w % 2
                    # While Cube projects w, prepare the next wave's inputs.
                    if streamed:
                        if w + 1 < n_waves:
                            prepare_wave(
                                XBF, X, X_SCALE, CU_SEQLENS, SEQUSED, STATE_INDICES, HAS_SEQUSED,
                                B_dyn, T_total, bx, sid, w + 1, total_m_tiles, full_wave, source, data, scales, H, full_rows, fast4k,
                            )
                    m_tile_aic = w * WAVE_M_TILES + (bx // BRANCHES)
                    if m_tile_aic < total_m_tiles:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)

                    T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)

                    local_m = aiv_id // VECTORS_PER_TILE
                    sub_chunk = aiv_id % VECTORS_PER_TILE
                    m_tile_id = w * WAVE_M_TILES + local_m

                    first_write = T.alloc_var("int32", init=0)
                    end_write = T.alloc_var("int32", init=0)
                    dest_slot = T.alloc_var("int32", init=0)
                    first_position = T.alloc_var("int64", init=0)
                    if m_tile_id < total_m_tiles:
                        acc_m = T.alloc_var("int32", init=0)
                        b = T.alloc_var("int32", init=0)
                        toff = T.alloc_var("int32", init=0)
                        c0_s = T.alloc_var("int32", init=0)
                        sr = T.alloc_var("int32", init=0)
                        s_pos = T.alloc_var("int64", init=0)
                        u_len = T.alloc_var("int32", init=0)
                        if full_wave != 0:
                            b = m_tile_id // (full_rows // 256)
                            toff = (m_tile_id % (full_rows // 256)) * TILE_M
                            c0_s = CU_SEQLENS[b]
                            sr = STATE_INDICES[b]
                            s_pos = T.int64(START_POS[b])
                            u_len = full_rows
                        else:
                            found = T.alloc_var("int32", init=0)
                            for bi in T.serial(B_dyn):
                                if found == 0 and STATE_INDICES[bi] >= 0:
                                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                                    if ui > 0:
                                        mt_b = (ui + TILE_M - 1) // TILE_M
                                        if m_tile_id < acc_m + mt_b:
                                            b = bi
                                            toff = (m_tile_id - acc_m) * TILE_M
                                            c0_s = CU_SEQLENS[bi]
                                            sr = STATE_INDICES[bi]
                                            s_pos = T.int64(START_POS[bi])
                                            u_len = ui
                                            found = 1
                                        acc_m = acc_m + mt_b
                        lp0 = toff + sub_chunk * ROWS_PER_VECTOR
                        if lp0 < u_len:
                            n_raw = T.min(ROWS_PER_VECTOR, u_len - lp0)
                            pos_start = s_pos + lp0
                            pos_end = pos_start + n_raw
                            n_cmp = pos_end // 2 - pos_start // 2
                            j0 = pos_start // 2 - s_pos // 2
                            p0 = T.if_then_else(pos_start % 2 == 1, pos_start, pos_start + 1)
                            w_row0 = local_m * TILE_M + sub_chunk * ROWS_PER_VECTOR
                            h_hist = T.min(s_pos, 2)
                            rc_start = T.max(s_pos - 2, 0)
                            t0 = c0_s + lp0

                            if split_start and full_wave != 0 and w + 1 == n_waves:
                                # Each AIV needs 16 rows from all eight branches. The first
                                # rendezvous publishes columns 0..127 of every branch.
                                # Flatten rows and branches for a single strided DMA.
                                src_halves = T.view(WORK_BUF, (2, WAVE_ROWS * BRANCHES, TILE_N), "float32")
                                dst_halves = T.view(ub_p2, (P2_ROWS * BRANCHES, TILE_N), "float32")
                                T.copy(src_halves[slot_w, w_row0 * 8:w_row0 * 8 + 128, 0:128], dst_halves[:, 0:128])
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 9)
                                # Only the two missing Raw slices are needed by RMSNorm.
                                # Event 3 publishes Raw, 4 the current rows, 1 the history.
                                T.copy(WORK_BUF[slot_w, w_row0:w_row0 + 16, 640:768], ub_p2[:, 640:768])
                                T.copy(WORK_BUF[slot_w, w_row0:w_row0 + 16, 896:1024], ub_p2[:, 896:1024])
                                T.ascend_set_flag("MTE2_V", 3)
                                for branch_tail in T.Unroll(6, explicit=True):
                                    col = (branch_tail + T.if_then_else(branch_tail >= 2, 2, 0)) * 256 + 128
                                    T.copy(WORK_BUF[slot_w, w_row0:w_row0 + 16, col:col + 128], ub_p2[:, col:col + 128])
                                T.ascend_set_flag("MTE2_V", 4)
                            else:
                                T.copy(WORK_BUF[slot_w, w_row0 : w_row0 + n_raw, 0 : 4 * D_c], ub_p2[0:n_raw, 0 : 4 * D_c])
                            if n_cmp > 0:
                                for pk in T.serial(3):
                                    ap = p0 - 3 + pk
                                    if ap >= 0 and ap < s_pos:
                                        T.copy(STATE_CACHE[sr, ap % pool_size, 0 : 4 * D_c], ub_prev[pk, 0 : 4 * D_c])
                                    elif ap >= s_pos:
                                        rw_idx = w_row0 + (ap - pos_start)
                                        if rw_idx >= 0:
                                            T.copy(WORK_BUF[slot_w, rw_idx : rw_idx + 1, 0 : 4 * D_c], ub_prev[pk : pk + 1, 0 : 4 * D_c])
                                        else:
                                            T.copy(WORK_BUF[1 - slot_w, WAVE_ROWS + rw_idx : WAVE_ROWS + rw_idx + 1, 0 : 4 * D_c], ub_prev[pk : pk + 1, 0 : 4 * D_c])
                                T.copy(SLOT[b, j0 : j0 + n_cmp], ub_slot[0:n_cmp])
                                T.ascend_set_flag("MTE2_S", 1)
                            T.ascend_set_flag("MTE2_V", 1)
                            if split_start and full_wave != 0 and w + 1 == n_waves:
                                T.ascend_wait_flag("MTE2_V", 3)
                            else:
                                T.ascend_wait_flag("MTE2_V", 1)

                            # A request spanning multiple waves reads old state only in its first wave.
                            # store_state_tail waits for all MTE2 writes via MTE2_MTE3,
                            # independently of the earlier Raw-only MTE2_V event.
                            if full_wave != 0 and full_rows > 1024 and pool_size <= 1024:
                                if lp0 + n_raw > full_rows - pool_size:
                                    begin = T.max(0, full_rows - pool_size - lp0)
                                    store_state_tail(ub_p2, STATE_CACHE, sr, pos_start, begin, n_raw, pool_size, False)

                            # 1) BF16 raw KV for both outputs, plus optional ring indices
                            with T.SimdVF():
                                mask32 = S.pset(32)
                                one_v = S.vdup(T.float32(1.0), T.float32)
                                for r in T.serial(n_raw):
                                    x0, x1 = S.vld(ub_p2[r, 512]), S.vld(ub_p2[r, 576])
                                    x2, x3 = S.vld(ub_p2[r, 640]), S.vld(ub_p2[r, 704])
                                    x4, x5 = S.vld(ub_p2[r, 768]), S.vld(ub_p2[r, 832])
                                    x6, x7 = S.vld(ub_p2[r, 896]), S.vld(ub_p2[r, 960])
                                    q01 = S.vadd(S.vmul(x0, x0, mask32), S.vmul(x1, x1, mask32), mask32)
                                    q23 = S.vadd(S.vmul(x2, x2, mask32), S.vmul(x3, x3, mask32), mask32)
                                    q45 = S.vadd(S.vmul(x4, x4, mask32), S.vmul(x5, x5, mask32), mask32)
                                    q67 = S.vadd(S.vmul(x6, x6, mask32), S.vmul(x7, x7, mask32), mask32)
                                    ss_acc = S.vadd(S.vadd(q01, q23, mask32), S.vadd(q45, q67, mask32), mask32)
                                    sb = S.vdupv(S.vcadd(ss_acc, mask32), mask32)
                                    inv = S.vdiv(one_v, S.vsqrt(S.vadds(S.vmuls(sb, T.float32(INV_D), mask32), EPS, mask32), mask32), mask32, precision="ftz_true")
                                    for ch in T.Unroll(4, explicit=True):
                                        v0 = S.vld(ub_p2[r, 512 + ch * 128])
                                        v1 = S.vld(ub_p2[r, 512 + ch * 128 + 64])
                                        nw0 = S.vld(ub_norm[ch * 128]) if norm_fp32 else S.vcvt(S.vld(ub_norm[ch * 128], "UNPK_B16"), T.float32)
                                        nw1 = S.vld(ub_norm[ch * 128 + 64]) if norm_fp32 else S.vcvt(S.vld(ub_norm[ch * 128 + 64], "UNPK_B16"), T.float32)
                                        y0 = S.vmul(S.vmul(v0, inv, mask32), nw0, mask32)
                                        y1 = S.vmul(S.vmul(v1, inv, mask32), nw1, mask32)
                                        S.vsts(raw_bf[r, ch*128], S.vcvt(y0,T.bfloat16), mask32, dist="PK_B32")
                                        S.vsts(raw_bf[r, ch*128+64], S.vcvt(y1,T.bfloat16), mask32, dist="PK_B32")
                            if emit_idx:
                                for r in T.serial(n_raw):
                                    ap = pos_start + r
                                    b_vis = (ap + 1) // 2
                                    r_start = T.if_then_else(b_vis == 0, 0, 2 * (b_vis - 1))
                                    for jj in T.Unroll(3, explicit=True):
                                        aj = r_start + jj
                                        ub_ridx[r, jj] = T.if_then_else(aj <= ap, aj % W_ring, -1)
                            T.ascend_set_flag("V_MTE3", 1)
                            if not split_start:
                                store_raw_rows(raw_bf, RING_CACHE, KV_RAW, ub_ridx, RAW_IDX, b, t0, u_len, lp0, n_raw, pos_start, W_ring, emit_idx, fast4k)
                            if split_start and full_wave != 0 and w + 1 == n_waves:
                                # Branch data have arrived. Let the halo load while
                                # Vector computes the six groups that do not use it.
                                T.ascend_wait_flag("MTE2_V", 4)
                                with T.SimdVF():
                                    pool_interior_512(ub_p2, ub_ape, ub_pool, p0 - pos_start, 8, True)
                                T.ascend_wait_flag("MTE2_V", 1)
                            # 2) Compressed KV (full FP32 softmax + RMSNorm + output)
                            if n_cmp > 0:
                                for pk in T.serial(3):
                                    ap = p0 - 3 + pk
                                    if ap < 0:
                                        with T.SimdVF():
                                            mask32 = S.pset(32)
                                            z_v = S.vdup(T.float32(0.0), T.float32)
                                            ninf_v = T.reinterpret(S.vdup(T.uint32(0xFF800000), T.uint32), "float32x64")
                                            for c in T.Unroll(16, explicit=True):
                                                S.vsts(ub_prev[pk, c * 64], z_v, mask32)
                                                S.vsts(ub_prev[pk, 1024 + c * 64], ninf_v, mask32)
                                T.ascend_pipe_barrier("PIPE_V")

                                off_p0 = p0 - pos_start
                                # Keep one 64-lane pooling body in the specialized VF.
                                with T.SimdVF():
                                    mask32 = S.pset(32)
                                    for c in (T.serial(8) if split_start else T.Unroll(8, explicit=True)):
                                        co = c * 64
                                        k0, s0 = S.vld(ub_prev[0, co]), S.vadd(S.vld(ub_prev[0, 1024 + co]), S.vld(ub_ape[0, co]), mask32)
                                        k1, s1 = S.vld(ub_prev[1, co]), S.vadd(S.vld(ub_prev[1, 1024 + co]), S.vld(ub_ape[1, co]), mask32)
                                        k2, s2 = S.vld(ub_prev[2, 512 + co]), S.vadd(S.vld(ub_prev[2, 1536 + co]), S.vld(ub_ape[0, 512 + co]), mask32)
                                        k3, s3 = S.vld(ub_p2[off_p0, 512 + co]), S.vadd(S.vld(ub_p2[off_p0, 1536 + co]), S.vld(ub_ape[1, 512 + co]), mask32)
                                        mx = S.vmax(S.vmax(s0, s1, mask32), S.vmax(s2, s3, mask32), mask32)
                                        e0, e1, e2, e3 = S.vexpdif(s0, mx), S.vexpdif(s1, mx), S.vexpdif(s2, mx), S.vexpdif(s3, mx)
                                        pv = S.vdiv(
                                            S.vadd(S.vadd(S.vmul(e0, k0, mask32), S.vmul(e1, k1, mask32), mask32),
                                                   S.vadd(S.vmul(e2, k2, mask32), S.vmul(e3, k3, mask32), mask32), mask32),
                                            S.vadd(S.vadd(e0, e1, mask32), S.vadd(e2, e3, mask32), mask32), mask32, precision="ftz_true")
                                        S.vsts(ub_pool[0, co], pv, mask32)
                                    if n_cmp >= 2:
                                        for c in (T.serial(8) if split_start else T.Unroll(8, explicit=True)):
                                            co = c * 64
                                            k0, s0 = S.vld(ub_prev[2, co]), S.vadd(S.vld(ub_prev[2, 1024 + co]), S.vld(ub_ape[0, co]), mask32)
                                            k1, s1 = S.vld(ub_p2[off_p0, co]), S.vadd(S.vld(ub_p2[off_p0, 1024 + co]), S.vld(ub_ape[1, co]), mask32)
                                            k2, s2 = S.vld(ub_p2[off_p0 + 1, 512 + co]), S.vadd(S.vld(ub_p2[off_p0 + 1, 1536 + co]), S.vld(ub_ape[0, 512 + co]), mask32)
                                            k3, s3 = S.vld(ub_p2[off_p0 + 2, 512 + co]), S.vadd(S.vld(ub_p2[off_p0 + 2, 1536 + co]), S.vld(ub_ape[1, 512 + co]), mask32)
                                            mx = S.vmax(S.vmax(s0, s1, mask32), S.vmax(s2, s3, mask32), mask32)
                                            e0, e1, e2, e3 = S.vexpdif(s0, mx), S.vexpdif(s1, mx), S.vexpdif(s2, mx), S.vexpdif(s3, mx)
                                            pv = S.vdiv(
                                                S.vadd(S.vadd(S.vmul(e0, k0, mask32), S.vmul(e1, k1, mask32), mask32),
                                                       S.vadd(S.vmul(e2, k2, mask32), S.vmul(e3, k3, mask32), mask32), mask32),
                                                S.vadd(S.vadd(e0, e1, mask32), S.vadd(e2, e3, mask32), mask32), mask32, precision="ftz_true")
                                            S.vsts(ub_pool[1, co], pv, mask32)
                                    if not split_start or full_wave == 0 or w + 1 < n_waves:
                                        pool_interior_512(ub_p2, ub_ape, ub_pool, off_p0, n_cmp, split_start)
                                T.ascend_pipe_barrier("PIPE_V")

                            # On the split schedule, issue pooling while the raw store is in flight.
                            if split_start:
                                store_raw_rows(raw_bf, RING_CACHE, KV_RAW, ub_ridx, RAW_IDX, b, t0, u_len, lp0, n_raw, pos_start, W_ring, emit_idx, fast4k)
                            if n_cmp > 0:
                                with T.SimdVF():
                                    mask32 = S.pset(32)
                                    one_v = S.vdup(T.float32(1.0), T.float32)
                                    for g in T.serial(n_cmp):
                                        p0v, p1v = S.vld(ub_pool[g, 0]), S.vld(ub_pool[g, 64])
                                        p2v, p3v = S.vld(ub_pool[g, 128]), S.vld(ub_pool[g, 192])
                                        p4v, p5v = S.vld(ub_pool[g, 256]), S.vld(ub_pool[g, 320])
                                        p6v, p7v = S.vld(ub_pool[g, 384]), S.vld(ub_pool[g, 448])
                                        q01 = S.vadd(S.vmul(p0v, p0v, mask32), S.vmul(p1v, p1v, mask32), mask32)
                                        q23 = S.vadd(S.vmul(p2v, p2v, mask32), S.vmul(p3v, p3v, mask32), mask32)
                                        q45 = S.vadd(S.vmul(p4v, p4v, mask32), S.vmul(p5v, p5v, mask32), mask32)
                                        q67 = S.vadd(S.vmul(p6v, p6v, mask32), S.vmul(p7v, p7v, mask32), mask32)
                                        ss_acc = S.vadd(S.vadd(q01, q23, mask32), S.vadd(q45, q67, mask32), mask32)
                                        sb = S.vdupv(S.vcadd(ss_acc, mask32), mask32)
                                        inv = S.vdiv(one_v, S.vsqrt(S.vadds(S.vmuls(sb, T.float32(INV_D), mask32), EPS, mask32), mask32), mask32, precision="ftz_true")
                                        for ch in T.Unroll(4, explicit=True):
                                            v0 = S.vld(ub_pool[g, ch * 128])
                                            v1 = S.vld(ub_pool[g, ch * 128 + 64])
                                            nw0 = S.vld(ub_norm[ch * 128]) if norm_fp32 else S.vcvt(S.vld(ub_norm[ch * 128], "UNPK_B16"), T.float32)
                                            nw1 = S.vld(ub_norm[ch * 128 + 64]) if norm_fp32 else S.vcvt(S.vld(ub_norm[ch * 128 + 64], "UNPK_B16"), T.float32)
                                            y0 = S.vmul(S.vmul(v0, inv, mask32), nw0, mask32)
                                            y1 = S.vmul(S.vmul(v1, inv, mask32), nw1, mask32)
                                            if quant_mode == 1:
                                                store_mxfp8_128_chunk(ub_cmp, ub_cmp_u32, g, ch, y0, y1)
                                            else:
                                                S.vsts(ub_cmp[g, ch * 128], S.vcvt(y0, T.bfloat16), mask32, dist="PK_B32")
                                                S.vsts(ub_cmp[g, ch * 128 + 64], S.vcvt(y1, T.bfloat16), mask32, dist="PK_B32")
                                T.ascend_wait_flag("MTE2_S", 1)
                                s0 = ub_slot[0]
                                is_contig = T.alloc_var("int32", init=T.if_then_else(s0 >= 0, 1, 0))
                                for g in T.serial(1, n_cmp):
                                    if ub_slot[g] != s0 + g:
                                        is_contig = 0
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                if is_contig == 1:
                                    T.copy(ub_cmp[0:n_cmp, 0:OUT_COLS], COMP_CACHE[s0 : s0 + n_cmp, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                else:
                                    for g in T.serial(n_cmp):
                                        sl = ub_slot[g]
                                        if sl >= 0:
                                            T.copy(ub_cmp[g : g + 1, 0:OUT_COLS], COMP_CACHE[sl : sl + 1, 0:OUT_COLS], l2_cache_ctrl="NOTALLOC_CI")
                                T.ascend_set_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_set_flag("S_MTE2", 1)
                                T.ascend_wait_flag("S_MTE2", 1)
                            T.ascend_set_flag("V_MTE2", 1)
                            T.ascend_wait_flag("V_MTE2", 1)

                            if full_wave == 0 or full_rows <= 1024 or pool_size > 1024:
                                first_write = T.max(0, u_len - pool_size - lp0)
                                end_write = n_raw
                                dest_slot = sr
                                first_position = pos_start

                    # Single-wave requests must finish reading old state before writing it.
                    # No slot is recycled after the final wave.
                    if not split_start or full_wave == 0 or full_rows <= 1024 or pool_size > 1024 or w + 1 < n_waves:
                        # Every AIV, including idle ones, must finish old-ring reads
                        # before any AIV can overwrite an aliased slot in this wave.
                        T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                        if first_write < end_write:
                            store_state_tail(ub_p2, STATE_CACHE, dest_slot, first_position, first_write, end_write, pool_size)

                        # The next wave may read this wave's predecessor for its overlap window.
                        T.ascend_sync_inter_arrive("PIPE_MTE2", 8)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                    if w >= 1 and m_tile_aic + WAVE_M_TILES < total_m_tiles:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 1)
    return compressor_prefill

def _scale_words(scale, dtype):
    if scale.storage_offset() % 2:
        scale = scale.clone()
    return scale.view(dtype)


def _prefill_tile(dim, batch, total, mx, packed, online):
    """Specialize on tensor shapes only. Replay can change device metadata."""
    if batch == 1:
        if dim == 128 and not mx and not packed:
            if total <= 128:
                return 16, 128
            if total <= 256:
                return 32, 128
            if total <= 512:
                return 64, 128
            if total <= 1024:
                return 128, 128
            if total <= 2048:
                return 128, 256
        if dim == 512 and online:
            if total <= 128:
                return 64, 128
            if total <= 256:
                return 128, 128
            if total <= 512:
                return 128, 256
    return 256, 256


def build_kernel(
    max_reqs,
    hidden,
    dim,
    slots,
    capacity=None,
    cache_rows=None,
    eps=1e-6,
    *,
    max_T=None,
    max_q_len=None,
    weight_dtype=0,
    quant_mode=0,
    want_raw=None,
):
    """Return a launcher that specializes on TND geometry and the input ring capacity."""
    if weight_dtype not in (0, 1) or quant_mode not in (0, 1):
        raise ValueError("invalid quantization mode")
    if want_raw is not None and want_raw != int(dim == 512):
        raise ValueError("prefill writes kv_raw exactly for D=512; omit want_raw to use the stage default")
    mx = bool(weight_dtype)
    packed = bool(quant_mode)
    stride = dim + dim // 32 if packed else dim
    if (
        dim not in (128, 512)
        or hidden != 7168
        or cache_rows is None
        or cache_rows < 0
        or cache_rows % 128 != 0
        or (capacity is not None and capacity < 3)
        or (max_q_len is not None and (max_q_len < 1))
    ):
        raise ValueError("expected H=7168, D=128/512, capacity >= 3")
    wide = dim == 512

    def launch(
        x,
        cu_seqlens,
        start_pos,
        *,
        wkv,
        wgate,
        ape=None,
        norm_w,
        state_cache,
        state_indices,
        slot,
        comp_offsets,
        comp_cache,
        seqused=None,
        x_scale=None,
        wkv_scale=None,
        wgate_scale=None,
        kv_raw=None,
        kv_fun_ring_cache=None,
        raw_idx=None,
    ):
        def check_tensor(tensor, shape, dtype):
            if (
                tuple(tensor.shape) != tuple(shape)
                or tensor.dtype != dtype
                or tensor.device != x.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"expected contiguous {dtype} tensor of shape {shape} on {x.device}")

        if state_cache.ndim != 3 or state_cache.shape[1] < 3:
            raise ValueError("state_cache must have shape [slots,C,4D] with C >= 3")
        ring_rows = state_cache.shape[1]
        if capacity is not None and capacity != ring_rows:
            raise ValueError("capacity hint disagrees with state_cache")
        if start_pos.ndim != 1 or x.ndim != 2 or slot.ndim != 2:
            raise ValueError("expected start_pos[B], x[T,H], slot[B,N]")
        b = len(start_pos)
        t = len(x)
        check_tensor(cu_seqlens, (b + 1,), torch.int32)
        check_tensor(start_pos, (b,), torch.int32)
        check_tensor(comp_offsets, (b,), torch.int32)
        check_tensor(state_indices, (b,), torch.int32)
        if seqused is not None:
            check_tensor(seqused, (b,), torch.int32)
        # Metadata values stay on device. The caller guarantees valid, disjoint slots.
        bound = max_q_len if max_q_len is not None else t
        if (b > max_reqs or (max_T is not None and t > max_T)
                or slot.shape[0] != b or t > b * bound):
            raise ValueError("invalid packed geometry")
        if not wide and any(a is not None for a in (kv_raw, kv_fun_ring_cache, raw_idx)):
            raise ValueError("raw buffers require D=512")

        wd = torch.float8_e4m3fn if mx else torch.bfloat16
        cd = torch.uint8 if packed else torch.bfloat16
        online = mx and x.dtype == torch.bfloat16
        if mx:
            for sf in (wkv_scale, wgate_scale):
                if sf is None:
                    raise ValueError("missing weight scale")
                check_tensor(sf, (2 * dim, hidden // 32), torch.uint8)
        elif any(sf is not None for sf in (wkv_scale, wgate_scale)):
            raise ValueError("unexpected weight scale")
        if mx and not online:
            if x_scale is None:
                raise ValueError("missing activation scale")
            check_tensor(x_scale, (t, hidden // 32), torch.uint8)
        elif x_scale is not None:
            raise ValueError("unexpected activation scale")
        norm_fp32 = norm_w.dtype == torch.float32
        has_ape = ape is not None
        if has_ape:
            check_tensor(ape, (2, 2 * dim), torch.float32)
        for tensor, shape, dtype in (
            (x, (t, hidden), torch.bfloat16 if online else wd),
            (wkv, (2 * dim, hidden), wd),
            (wgate, (2 * dim, hidden), wd),
            (norm_w, (dim,), torch.float32 if norm_fp32 else torch.bfloat16),
            (slot, (b, slot.shape[1]), torch.int32),
            (state_cache, (slots, ring_rows, 4 * dim), torch.float32),
            (comp_cache, (cache_rows // 128, 128, 1, stride), cd),
        ):
            check_tensor(tensor, shape, dtype)
        if wide:
            if kv_raw is None or kv_fun_ring_cache is None or kv_fun_ring_cache.ndim != 3:
                raise ValueError("prefill requires kv_raw[T,D] and kv_fun_ring_cache[B,W,D]")
            width = kv_fun_ring_cache.shape[1]
            check_tensor(kv_raw, (t, dim), torch.bfloat16)
            check_tensor(kv_fun_ring_cache, (b, width, dim), torch.bfloat16)
            if raw_idx is not None:
                check_tensor(raw_idx, (t, 3), torch.int32)
            if width < 1:
                raise ValueError("raw ring width must be positive")
        if not t:
            return
        if online:
            xbf = x
            x = torch.empty((t,hidden),dtype=torch.float8_e4m3fn,device=x.device)
            x_scale = torch.empty((t,hidden//32),dtype=torch.uint8,device=x.device)
        else:
            xbf = torch.empty((1,hidden),dtype=torch.bfloat16,device=x.device)
        dummy = torch.empty((1,hidden//64), dtype=torch.int16, device=x.device)
        sx,sk,sg = (tuple(_scale_words(a, torch.int16) for a in (x_scale,wkv_scale,wgate_scale))
                    if mx else (dummy,dummy,dummy))
        tile_m, tile_n = _prefill_tile(dim, b, t, mx, packed, online)
        wave_rows = (32 // (4 * dim // tile_n)) * tile_m
        work = torch.empty((2, wave_rows, 4 * dim), dtype=torch.float32, device=x.device)
        extra = ()
        if wide:
            extra = (kv_fun_ring_cache, kv_raw, raw_idx if raw_idx is not None else state_indices)
        impl = build_compress_d512 if wide else build_compress_d128
        rows = t // b if b and t % b == 0 else 0
        # Specialize on physical shape only. Keep the original 4K mapping for
        # unsplit schedules, including TND requests with padded storage.
        # A dense 4K request fills four waves. Other startup splits are
        # retained only for the original short and medium shapes.
        split = (
            wide and online and packed and (
                rows == 4096 or (
                    b in (1, 2, 4) and 1024 <= t <= 16384 and t % 1024 == 0
                    and rows in (256, 512, 1024, 2048, 3072, 8192, 16384)
                    and (rows != 3072 or b <= 2)
                )
            )
        )
        options = {"emit_idx": raw_idx is not None, "split_start": split,
                   "full_rows": rows if split else 4096, "single": split and b == 1} if wide else {}
        if dim == 128 and not mx and not packed and rows == 4096:
            options["stream_4k"] = True
        kernel = impl(
            weight_dtype, 32, ring_rows, quant_mode, online=online, has_ape=has_ape,
            tile_m=tile_m, tile_n=tile_n, norm_fp32=norm_fp32, **options,
        )
        used = state_indices if seqused is None else seqused
        kernel(x,xbf,sx,wkv,wgate,sk,sg,cu_seqlens,start_pos,used,
               ape if has_ape else torch.empty((2,2*dim),device=x.device,dtype=torch.float32),
               norm_w,state_cache,state_indices,slot,comp_cache.view(cache_rows,stride),
               *extra,work,int(seqused is not None),float(eps))
    return launch
