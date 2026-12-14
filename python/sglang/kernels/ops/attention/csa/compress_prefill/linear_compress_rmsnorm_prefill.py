"""BF16 and MXFP8 compressor prefill for Ascend 950DT. Public entry: build_kernel."""

import os
import torch
import torch_npu
import tilelang
from tilelang.transform import PassConfigKey
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@T.macro
def encode_vector_row(src, data, scales, src_offset, scale_offset, dim):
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
            S.vsts(data[128 * chunk], T.reinterpret("uint8x256", packed), full, dist="PK_B32", extent=128)
            # The four low exponent bytes belong to this 128-element vector.
            word = T.reinterpret("uint32x64", S.vpack(S.vpack(exponent)))
            S.vsts(
                T.view(scales, (scale_offset // 4 + dim // 128,), "uint32")[scale_offset // 4 + chunk],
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
            encode_vector_row(source, data, scales, 0, 0, H)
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
def finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, n_groups, inv_d, eps, weight_dtype):
    T.ascend_pipe_barrier("PIPE_V")
    with T.SimdVF():
        mask32 = S.pset(32)
        one_v = S.vdup(T.float32(1.0), T.float32)
        nw0 = S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
        nw1 = S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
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
def store_state_tail(ub_p2, STATE_CACHE, dest_slot, first_position, first_write, end_write, pool_size):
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
    T.ascend_set_flag("MTE3_MTE2", 2)
    T.ascend_wait_flag("MTE3_MTE2", 2)


@tilelang.jit(
    target="ascend",
    pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def build_compress_d128(weight_dtype: int = 1, num_cores: int = 32, pool_size=8, quant_mode=0, want_raw=0, online=False, has_ape=True, tile_m=256, tile_n=256):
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
    L1_STAGES = 3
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
        NORM_W: T.Tensor((D_c,), "bfloat16"),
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

            ub_p2 = T.alloc_shared((P2_ROWS, 4 * D_c), "float32")          # 128KB (full FP32!)
            ub_pool = T.alloc_shared((P2_ROWS // R, D_c), "float32")       # 16KB
            ub_prev = T.alloc_shared((3, 4 * D_c), "float32")              # 6KB
            ub_ape = T.alloc_shared((R, 2 * D_c), "float32")               # 2KB
            ub_norm = T.alloc_shared((D_c,), "bfloat16")                   # 0.25KB
            ub_cmp = T.alloc_shared((P2_ROWS // R, UB_OUT_COLS), OUT_DTYPE)
            ub_cmp_u32 = T.view(ub_cmp, (P2_ROWS // R, UB_OUT_COLS // 4), dtype="uint32") if quant_mode == 1 else None
            ub_slot = T.alloc_shared((32,), "int32")

            # Count total M-tiles in-kernel (zero host metadata!)
            total_m_tiles = T.alloc_var("int32", init=0)
            for bi in T.serial(B_dyn):
                if STATE_INDICES[bi] >= 0:
                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                    if ui > 0:
                        total_m_tiles = total_m_tiles + (ui + TILE_M - 1) // TILE_M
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
                else:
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

                for w in T.serial(n_waves):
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
                                # Half 0: g = 0,1 via ub_pool[0:2], g = 2..n0-1 fused in-register (zero ub_pool round-trip!)
                                with T.SimdVF():
                                    mask32 = S.pset(32)
                                    one_v = S.vdup(T.float32(1.0), T.float32)
                                    nw0 = S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
                                    nw1 = S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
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
                                    finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, T.min(n0, 2), INV_D, EPS, quant_mode)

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
                                            nw0 = S.vcvt(S.vld(ub_norm[0], "UNPK_B16"), T.float32)
                                            nw1 = S.vcvt(S.vld(ub_norm[64], "UNPK_B16"), T.float32)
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
                                    finish_pooled_128(ub_pool, ub_cmp, ub_cmp_u32, ub_norm, n_cmp, INV_D, EPS, quant_mode)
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
def store_mxfp8_128_chunk(ub_u8, ub_u32, row, chunk_idx, lo, hi, u32_stride):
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
    S.vsts(ub_u8[row, chunk_idx * 128], T.reinterpret(packed, "uint8x256"), mask32, dist="PK_B32", extent=128)

    code_u16 = S.vpack(code)
    code_u8 = S.vpack(code_u16)
    word0 = T.reinterpret(code_u8, "uint32x64")
    mask1 = S.pset(32, "PAT_VL1")
    off = S.vdup(T.uint32(row * u32_stride + 128 + chunk_idx), T.uint32)
    S.vscatter(word0, ub_u32[0, 0], off, mask1)


@T.macro
def prepare_wave(XBF, X, XS, cu, used, ids, has_used, batch, total, bx, sid, wave, tiles, source, data, scales, H):
    # The 256x256 schedule assigns 16 AIVs per M tile. Match the Cube
    # mapping of valid TND rows, including pad requests and short chunks.
    tid = wave * 4 + bx // 8
    if tid < tiles:
        origin = T.alloc_var("int32", init=0)
        rows = T.alloc_var("int32", init=0)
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
        encode_rows(XBF, X, XS, total, H, origin, rows, lane, 16, source, data, scales)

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


@tilelang.jit(
    target="ascend",
    pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
)
def build_compress_d512(weight_dtype: int = 1, num_cores: int = 32, pool_size=8, quant_mode=0, online=False, has_ape=True, emit_idx=True, tile_m=256, tile_n=256):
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
    L1_STAGES = 3
    # Short single-request tiles fit in one wave. They share the flat input
    # encoder with D=128 and need no lookahead or per-tile metadata scan.
    streamed = online and TILE_M == 256 and TILE_N == 256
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
        NORM_W: T.Tensor((D_c,), "bfloat16"),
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
                quantize_activation(XBF, X, X_SCALE, bx, sid, T_total, H)
            if streamed:
                source = T.alloc_shared((H,), "bfloat16")
                data = T.alloc_shared((H,), "uint8")
                scales = T.alloc_shared((H // 32,), "uint8")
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
            l0c = T.alloc_l0c((TILE_M, TILE_N), "float32")

            # AIV UB (~210KB < 248KB, full FP32!)
            ub_p2 = T.alloc_shared((P2_ROWS, 4 * D_c), "float32")           # 128KB
            ub_prev = T.alloc_shared((3, 4 * D_c), "float32")               # 24KB
            ub_ape = T.alloc_shared((R, 2 * D_c), "float32")                # 8KB
            ub_norm = T.alloc_shared((D_c,), "bfloat16")                    # 1KB
            ub_pool = T.alloc_shared((P2_ROWS // R, D_c), "float32")        # 16KB
            zero_raw = T.alloc_shared((D_c,), "bfloat16")
            raw_bf = T.alloc_shared((P2_ROWS, D_c), "bfloat16")
            ub_cmp = T.alloc_shared((P2_ROWS // R, UB_OUT_COLS), OUT_DTYPE) # 4.4KB or 8KB
            ub_cmp_u32 = T.view(ub_cmp, (P2_ROWS // R, U32_STRIDE), dtype="uint32") if quant_mode == 1 else None
            ub_ridx = T.alloc_shared((P2_ROWS, 8), "int32") if emit_idx else None                 # 0.5KB
            ub_slot = T.alloc_shared((16,), "int32")

            total_m_tiles = T.alloc_var("int32", init=0)
            for bi in T.serial(B_dyn):
                if STATE_INDICES[bi] >= 0:
                    qi = CU_SEQLENS[bi + 1] - CU_SEQLENS[bi]
                    ui = T.if_then_else(HAS_SEQUSED > 0, SEQUSED[bi], qi)
                    if ui > 0:
                        total_m_tiles = total_m_tiles + (ui + TILE_M - 1) // TILE_M
            n_waves = (total_m_tiles + WAVE_M_TILES - 1) // WAVE_M_TILES

            if streamed:
                with T.Vector():
                    if n_waves > 0:
                        prepare_wave(
                            XBF, X, X_SCALE, CU_SEQLENS, SEQUSED, STATE_INDICES, HAS_SEQUSED,
                            B_dyn, T_total, bx, sid, 0, total_m_tiles, source, data, scales, H,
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
                        if streamed:
                            wait_wave(0)
                        T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                        k0_col = base_k0 * TILE_K
                        T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                        if branch0 < HALF:
                            T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        else:
                            T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                        T.ascend_set_flag("MTE2_MTE1", 0)

                    for w in T.serial(n_waves):
                        slot_w = w % 2
                        m_tile_id = w * WAVE_M_TILES + local_m0
                        if m_tile_id < total_m_tiles:
                            for p in T.serial(1, L1_STAGES):
                                k_col = ((base_k0 + p) % K_FULL) * TILE_K
                                T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k_col : k_col + TILE_K], x_l1[p, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                if branch0 < HALF:
                                    T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
                                else:
                                    T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[p, :, :])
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
                                    if branch0 < HALF:
                                        T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    else:
                                        T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k_col : k_col + TILE_K], w_l1[s, :, :])
                                    T.ascend_set_flag("MTE2_MTE1", s)

                            if w >= 2:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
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
                                if streamed:
                                    wait_wave(w + 1)
                                T.copy(X_SCALE[x_row_cur : x_row_cur + valid_m_cur, 0 : H // 64], l1_sfa[0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                k0_col = base_k0 * TILE_K
                                T.copy(X[x_row_cur : x_row_cur + valid_m_cur, k0_col : k0_col + TILE_K], x_l1[0, 0:valid_m_cur, :], l2_cache_ctrl="NORMAL_FV")
                                if branch0 < HALF:
                                    T.copy(W_kv[branch0 * TILE_N : (branch0 + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                else:
                                    T.copy(W_gate[(branch0 - HALF) * TILE_N : (branch0 - HALF + 1) * TILE_N, k0_col : k0_col + TILE_K], w_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 0)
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
                                B_dyn, T_total, bx, sid, w + 1, total_m_tiles, source, data, scales, H,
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
                            T.ascend_wait_flag("MTE2_V", 1)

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
                                        nw0 = S.vcvt(S.vld(ub_norm[ch * 128], "UNPK_B16"), T.float32)
                                        nw1 = S.vcvt(S.vld(ub_norm[ch * 128 + 64], "UNPK_B16"), T.float32)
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
                            T.copy(raw_bf[:n_raw, :], KV_RAW[t0:t0+n_raw, :])
                            if emit_idx:
                                T.copy(ub_ridx[0:n_raw, 0:3], RAW_IDX[t0 : t0 + n_raw, 0:3])
                            T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_wait_flag("MTE3_V", 1)
                            T.ascend_set_flag("MTE3_S", 1)
                            T.ascend_wait_flag("MTE3_S", 1)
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
                                with T.SimdVF():
                                    mask32 = S.pset(32)
                                    for c in T.Unroll(8, explicit=True):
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
                                        for c in T.Unroll(8, explicit=True):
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
                                    for g in T.serial(2, n_cmp):
                                        rb = off_p0 + 2 * g
                                        for c in T.Unroll(8, explicit=True):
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
                                T.ascend_pipe_barrier("PIPE_V")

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
                                            nw0 = S.vcvt(S.vld(ub_norm[ch * 128], "UNPK_B16"), T.float32)
                                            nw1 = S.vcvt(S.vld(ub_norm[ch * 128 + 64], "UNPK_B16"), T.float32)
                                            y0 = S.vmul(S.vmul(v0, inv, mask32), nw0, mask32)
                                            y1 = S.vmul(S.vmul(v1, inv, mask32), nw1, mask32)
                                            if quant_mode == 1:
                                                store_mxfp8_128_chunk(ub_cmp, ub_cmp_u32, g, ch, y0, y1, U32_STRIDE)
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

                            first_write = T.max(0, u_len - pool_size - lp0)
                            end_write = n_raw
                            dest_slot = sr
                            first_position = pos_start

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
        has_ape = ape is not None
        if has_ape:
            check_tensor(ape, (2, 2 * dim), torch.float32)
        for tensor, shape, dtype in (
            (x, (t, hidden), torch.bfloat16 if online else wd),
            (wkv, (2 * dim, hidden), wd),
            (wgate, (2 * dim, hidden), wd),
            (norm_w, (dim,), torch.bfloat16),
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
        options = {"emit_idx": raw_idx is not None} if wide else {}
        kernel = impl(
            weight_dtype, 32, ring_rows, quant_mode, online=online, has_ape=has_ape,
            tile_m=tile_m, tile_n=tile_n, **options,
        )
        used = state_indices if seqused is None else seqused
        kernel(x,xbf,sx,wkv,wgate,sk,sg,cu_seqlens,start_pos,used,
               ape if has_ape else torch.empty((2,2*dim),device=x.device,dtype=torch.float32),
               norm_w,state_cache,state_indices,slot,comp_cache.view(cache_rows,stride),
               *extra,work,int(seqused is not None),float(eps))
    return launch
