#pragma once

#if defined(__DAV_VEC__)

// Quantize one 256-element BF16 row already in registers (by0=[0..127], by1=[128..255])
// into MXFP8 (E4M3 + packed UE8M0 uint16_t SF words, gran_k=32).
//
// Precomputed loop-invariant vectors/masks are passed in so the per-token loop
// stays minimal and register-resident.
//
// When kCoalesceSf == false: stores 4 uint16_t SF words at ub_y_sf + t * kSfStrideU16.
// When kCoalesceSf == true:  scatters 4 uint16_t SF words into [tile_col_u16 .. tile_col_u16 + 4)
//                            of ub_y_sf + t * kSfStrideU16 (so all H-tiles coalesce into one 2D DMA).
template <uint32_t kTileH, uint32_t kSfStrideU16, bool kCoalesceSf>
__simd_callee__ inline void vf_quant_mxfp8_row_256(
    vector_bf16 by0,
    vector_bf16 by1,
    __ubuf__ float8_e4m3_t* ub_y_fp8_row,
    __ubuf__ uint16_t* ub_y_sf_row,
    const vector_bool& mask_b8,
    const vector_bool& mask_b16,
    const vector_bool& mask_sf4,
    const vector_u16& v_abs_mask,
    const vector_u16& v_finite_bias,
    const vector_u16& v_except_bias,
    const vector_u16& v_254,
    const vector_u16& v_inv_gather_idx,
    const vector_u16& v_sf_place_idx) {
    // 1. Deinterleave 256 BF16 elements into 8 datablocks x 16 pairs (each datablock = 1 gran_k=32 group).
    vector_bf16 even_bf16, odd_bf16;
    vdintlv(even_bf16, odd_bf16, by0, by1);

    // 2. Per-group abs-max across 32 elements (16 even + 16 odd).
    vector_u16 even_abs, odd_abs, pair_max, gmax;
    vand(even_abs, reinterpret_cast<vector_u16&>(even_bf16), v_abs_mask, mask_b16);
    vand(odd_abs, reinterpret_cast<vector_u16&>(odd_bf16), v_abs_mask, mask_b16);
    vmax(pair_max, even_abs, odd_abs, mask_b16);
    vcgmax(gmax, pair_max, mask_b16, __cce_simd::MODE_ZEROING);

    // 3. Convert group abs-max (BF16 bits) -> UE8M0 exponent & BF16 inverse scale.
    vector_bool inf_nan;
    vector_u16 bias, exp_u16, inv_u16;
    vcmps_ge(inf_nan, gmax, static_cast<uint16_t>(0x7F80), mask_b16);
    vsel(bias, v_except_bias, v_finite_bias, inf_nan);
    vmaxs(exp_u16, gmax, static_cast<uint16_t>(0x38E0), mask_b16);  // 1e-4 / 448.0 floor
    vadd(exp_u16, exp_u16, bias, mask_b16);
    vshrs(exp_u16, exp_u16, static_cast<int16_t>(7), mask_b16);
    vsub(inv_u16, v_254, exp_u16, mask_b16);
    vshls(inv_u16, inv_u16, static_cast<int16_t>(7), mask_b16);

    // 4. Pack 8 UE8M0 bytes -> 4 uint16_t words in lanes [0..3] and store to UB.
    vector_u8 packed_sf_u8;
    vpack(packed_sf_u8, exp_u16, __cce_simd::LOWER, __cce_simd::MODE_UNKNOWN);
    if constexpr (kCoalesceSf) {
        vector_u16 sf_placed;
        vselr(sf_placed, reinterpret_cast<vector_u16&>(packed_sf_u8), v_sf_place_idx);
        vsts(sf_placed, ub_y_sf_row, 0, __cce_simd::NORM_B16, mask_sf4);
    } else {
        vsts(reinterpret_cast<vector_u16&>(packed_sf_u8), ub_y_sf_row, 0, __cce_simd::NORM_B16, mask_sf4);
    }

    // 5. Broadcast inverse scale per datablock, multiply, and convert BF16 -> FP32 -> FP8 E4M3 RN-SAT.
    vector_bf16 inv_brc, sc_even, sc_odd;
    vselr(inv_brc, reinterpret_cast<vector_bf16&>(inv_u16), v_inv_gather_idx);
    vmul(sc_even, even_bf16, inv_brc, mask_b16);
    vmul(sc_odd, odd_bf16, inv_brc, mask_b16);

    vector_f32 f32_e0, f32_o0, f32_e1, f32_o1;
    vcvt(f32_e0, sc_even, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
    vcvt(f32_o0, sc_odd, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
    vcvt(f32_e1, sc_even, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
    vcvt(f32_o1, sc_odd, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

    vector_f8e4m3 fp8_0, fp8_1, fp8_2, fp8_3;
    vcvt(fp8_0, f32_e0, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
         __cce_simd::PART_P0, __cce_simd::MODE_ZEROING);
    vcvt(fp8_1, f32_o0, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
         __cce_simd::PART_P1, __cce_simd::MODE_ZEROING);
    vcvt(fp8_2, f32_e1, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
         __cce_simd::PART_P2, __cce_simd::MODE_ZEROING);
    vcvt(fp8_3, f32_o1, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
         __cce_simd::PART_P3, __cce_simd::MODE_ZEROING);
    vector_u8 fp8_packed;
    vor(fp8_packed, reinterpret_cast<vector_u8&>(fp8_0), reinterpret_cast<vector_u8&>(fp8_1), mask_b8);
    vor(fp8_packed, fp8_packed, reinterpret_cast<vector_u8&>(fp8_2), mask_b8);
    vor(fp8_packed, fp8_packed, reinterpret_cast<vector_u8&>(fp8_3), mask_b8);
    vsts(reinterpret_cast<vector_f8e4m3&>(fp8_packed), ub_y_fp8_row, 0, __cce_simd::NORM_B8, mask_b8);
}

// Helper to initialize loop-invariant constants for vf_quant_mxfp8_row_256.
template <bool kCoalesceSf>
__simd_callee__ inline void vf_init_mxfp8_consts(
    uint32_t tile_col_u16,
    const vector_bool& mask_b16,
    vector_bool& mask_sf4,
    vector_u16& v_abs_mask,
    vector_u16& v_finite_bias,
    vector_u16& v_except_bias,
    vector_u16& v_254,
    vector_u16& v_inv_gather_idx,
    vector_u16& v_sf_place_idx) {
    vbr(v_abs_mask, static_cast<uint16_t>(0x7FFF));
    vbr(v_finite_bias, static_cast<uint16_t>(31u - (8u << 7)));  // 0xFC1F
    vbr(v_except_bias, static_cast<uint16_t>(127));
    vbr(v_254, static_cast<uint16_t>(254));

    vector_s16 lane_s16;
    vci(lane_s16, static_cast<int16_t>(0), __cce_simd::INC_ORDER);
    vshrs(v_inv_gather_idx, reinterpret_cast<vector_u16&>(lane_s16), static_cast<int16_t>(4), mask_b16);

    if constexpr (kCoalesceSf) {
        vector_bool ge_lo;
        vcmps_ge(ge_lo, lane_s16, static_cast<int16_t>(tile_col_u16), mask_b16);
        vcmps_lt(mask_sf4, lane_s16, static_cast<int16_t>(tile_col_u16 + 4), ge_lo);
        vector_s16 v_tile_col, v_diff;
        vbr(v_tile_col, static_cast<int16_t>(tile_col_u16));
        vsub(v_diff, lane_s16, v_tile_col, mask_b16);
        v_sf_place_idx = reinterpret_cast<vector_u16&>(v_diff);
    } else {
        mask_sf4 = pset_b16(__cce_simd::PAT_VL4);
        v_sf_place_idx = v_inv_gather_idx;  // unused
    }
}

// 256-wide fused RMSNorm + optional MXFP8 quant (register-resident for BF16 norm_weight).
template <bool kNormWIsFp32, bool kStoreFP8, bool kCoalesceSf = false, uint32_t kSfStrideU16 = 16>
__simd_callee__ inline void vf_apply_rmsnorm_quant_256_fast_impl(
    __ubuf__ const bfloat16_t* ub_layer_in,
    __ubuf__ const void* ub_norm_w,
    __ubuf__ const float* ub_inv_rms,
    __ubuf__ bfloat16_t* ub_y_norm,
    __ubuf__ float8_e4m3_t* ub_y_fp8,
    __ubuf__ uint16_t* ub_y_sf,
    uint32_t sub_actual_m,
    uint32_t tile_col_u16 = 0,
    uint32_t fp8_stride_bytes = 256) {
    constexpr uint32_t kTileH = 256;
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    const vector_bool mask_b8 = pset_b8(__cce_simd::PAT_ALL);

    vector_bool mask_sf4 = mask_b16;
    vector_u16 v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx;
    if constexpr (kStoreFP8) {
        vf_init_mxfp8_consts<kCoalesceSf>(
            tile_col_u16, mask_b16, mask_sf4,
            v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
    }

    if constexpr (!kNormWIsFp32) {
        auto ub_w_bf16 = reinterpret_cast<__ubuf__ const bfloat16_t*>(ub_norm_w);
        vector_bf16 bw0, bw1;
        vector_f32 vw0_e, vw0_o, vw1_e, vw1_o;
        vlds(bw0, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + 0), 0, __cce_simd::NORM);
        vlds(bw1, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + 128), 0, __cce_simd::NORM);
        vcvt(vw0_e, bw0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(vw0_o, bw0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
        vcvt(vw1_e, bw1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(vw1_o, bw1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

        for (uint32_t t = 0; t < sub_actual_m; ++t) {
            vector_bf16 bx0, bx1, by0_e, by0_o, by1_e, by1_o, by0, by1;
            vector_f32 v_inv, vx0_e, vx0_o, vx1_e, vx1_o, vy0_e, vy0_o, vy1_e, vy1_o;
            vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
            vlds(bx0, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + 0), 0, __cce_simd::NORM);
            vlds(bx1, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + 128), 0, __cce_simd::NORM);

            vcvt(vx0_e, bx0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(vx0_o, bx0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
            vcvt(vx1_e, bx1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(vx1_o, bx1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vmul(vy0_e, vx0_e, v_inv, mask_b32);
            vmul(vy0_o, vx0_o, v_inv, mask_b32);
            vmul(vy1_e, vx1_e, v_inv, mask_b32);
            vmul(vy1_o, vx1_o, v_inv, mask_b32);

            vmul(vy0_e, vy0_e, vw0_e, mask_b32);
            vmul(vy0_o, vy0_o, vw0_o, mask_b32);
            vmul(vy1_e, vy1_e, vw1_e, mask_b32);
            vmul(vy1_o, vy1_o, vw1_o, mask_b32);

            vcvt(by0_e, vy0_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(by0_o, vy0_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
            vcvt(by1_e, vy1_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(by1_o, vy1_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vsel(by0, by0_e, by0_o, mask_b32);
            vsel(by1, by1_e, by1_o, mask_b32);
            vsts(by0, ub_y_norm + t * kTileH + 0, 0, __cce_simd::NORM_B16, mask_b16);
            vsts(by1, ub_y_norm + t * kTileH + 128, 0, __cce_simd::NORM_B16, mask_b16);

            if constexpr (kStoreFP8) {
                vf_quant_mxfp8_row_256<kTileH, kSfStrideU16, kCoalesceSf>(
                    by0, by1, ub_y_fp8 + t * fp8_stride_bytes, ub_y_sf + t * kSfStrideU16,
                    mask_b8, mask_b16, mask_sf4,
                    v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
            }
        }
    } else {
        auto ub_w_f32 = reinterpret_cast<__ubuf__ const float*>(ub_norm_w);
        for (uint32_t c = 0; c < kTileH / 64; ++c) {
            const uint32_t h_off = c * 64;
            vector_f32 vw;
            vlds(vw, const_cast<__ubuf__ float*>(ub_w_f32 + h_off), 0, __cce_simd::NORM);
            for (uint32_t t = 0; t < sub_actual_m; ++t) {
                vector_bf16 bx, by;
                vector_f32 vx, v_inv, vy;
                vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
                vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + h_off), 0, __cce_simd::UNPK_B16);
                vcvt(vx, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vmul(vy, vx, v_inv, mask_b32);
                vmul(vy, vy, vw, mask_b32);
                vcvt(by, vy, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vsts(by, ub_y_norm + t * kTileH + h_off, 0, __cce_simd::PK_B32, mask_b32);
            }
        }
        if constexpr (kStoreFP8) {
            mem_bar(__cce_simd::VST_VLD);
            for (uint32_t t = 0; t < sub_actual_m; ++t) {
                vector_bf16 by0, by1;
                vlds(by0, ub_y_norm + t * kTileH + 0, 0, __cce_simd::NORM);
                vlds(by1, ub_y_norm + t * kTileH + 128, 0, __cce_simd::NORM);
                vf_quant_mxfp8_row_256<kTileH, kSfStrideU16, kCoalesceSf>(
                    by0, by1, ub_y_fp8 + t * fp8_stride_bytes, ub_y_sf + t * kSfStrideU16,
                    mask_b8, mask_b16, mask_sf4,
                    v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
            }
        }
    }
}

template <bool kNormWIsFp32, bool kStoreFP8, bool kCoalesceSf = false, uint32_t kSfStrideU16 = 16>
__simd_vf__ inline void vf_apply_rmsnorm_quant_256_fast(
    __ubuf__ const bfloat16_t* ub_layer_in,
    __ubuf__ const void* ub_norm_w,
    __ubuf__ const float* ub_inv_rms,
    __ubuf__ bfloat16_t* ub_y_norm,
    __ubuf__ float8_e4m3_t* ub_y_fp8,
    __ubuf__ uint16_t* ub_y_sf,
    uint32_t sub_actual_m,
    uint32_t tile_col_u16 = 0,
    uint32_t fp8_stride_bytes = 256) {
    vf_apply_rmsnorm_quant_256_fast_impl<kNormWIsFp32, kStoreFP8, kCoalesceSf, kSfStrideU16>(
        ub_layer_in, ub_norm_w, ub_inv_rms, ub_y_norm, ub_y_fp8, ub_y_sf,
        sub_actual_m, tile_col_u16, fp8_stride_bytes);
}

__simd_vf__ inline void vf_quant_mxfp8_256_inplace(
    __ubuf__ bfloat16_t* ub_y_bf16,
    __ubuf__ float8_e4m3_t* ub_y_fp8,
    __ubuf__ uint16_t* ub_y_sf,
    uint32_t sub_actual_m) {
    const vector_bool mask_b8 = pset_b8(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    vector_bool mask_sf4 = mask_b16;
    vector_u16 v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx;
    vf_init_mxfp8_consts<false>(
        0, mask_b16, mask_sf4,
        v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_bf16 by0, by1;
        vlds(by0, ub_y_bf16 + t * 256 + 0, 0, __cce_simd::NORM);
        vlds(by1, ub_y_bf16 + t * 256 + 128, 0, __cce_simd::NORM);
        vf_quant_mxfp8_row_256<256, 16, false>(
            by0, by1, ub_y_fp8 + t * 256, ub_y_sf + t * 16,
            mask_b8, mask_b16, mask_sf4,
            v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
    }
}

// Generic fused RMSNorm + optional MXFP8 quant for kTileH in {128, 256, 512}.
// ub_y_sf stride is 16 uint16_t words (32B) per row (covers up to 512 elements = 8 uint16_t words).
template <bool kNormWIsFp32, uint32_t kTileH, bool kStoreFP8>
__simd_vf__ inline void vf_apply_rmsnorm_quant(
    __ubuf__ const bfloat16_t* ub_layer_in,
    __ubuf__ const void* ub_norm_w,
    __ubuf__ const float* ub_inv_rms,
    __ubuf__ bfloat16_t* ub_y_norm,
    __ubuf__ float8_e4m3_t* ub_y_fp8,
    __ubuf__ uint16_t* ub_y_sf,
    uint32_t sub_actual_m) {
    static_assert(kTileH == 128 || kTileH == 256 || kTileH == 512);
    if constexpr (kTileH == 256) {
        vf_apply_rmsnorm_quant_256_fast_impl<kNormWIsFp32, kStoreFP8, false, 16>(
            ub_layer_in, ub_norm_w, ub_inv_rms, ub_y_norm, ub_y_fp8, ub_y_sf, sub_actual_m);
        return;
    }

    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    const vector_bool mask_b8 = pset_b8(__cce_simd::PAT_ALL);

    vector_bool mask_sf4 = mask_b16;
    vector_u16 v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx;
    if constexpr (kStoreFP8 && kTileH == 128) {
        vf_init_mxfp8_consts<false>(
            0, mask_b16, mask_sf4,
            v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
    }

    if constexpr (kTileH == 512) {
        for (uint32_t half = 0; half < 2; ++half) {
            if constexpr (kStoreFP8) {
                vf_init_mxfp8_consts<true>(
                    half * 4, mask_b16, mask_sf4,
                    v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
            }
            const uint32_t h_off = half * 256;
            const uint32_t norm_w_bytes = kNormWIsFp32 ? sizeof(float) : sizeof(bfloat16_t);
            auto ub_w_ptr = reinterpret_cast<__ubuf__ const uint8_t*>(ub_norm_w) + h_off * norm_w_bytes;
            if constexpr (!kNormWIsFp32) {
                auto ub_w_bf16 = reinterpret_cast<__ubuf__ const bfloat16_t*>(ub_w_ptr);
                vector_bf16 bw0, bw1;
                vector_f32 vw0_e, vw0_o, vw1_e, vw1_o;
                vlds(bw0, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + 0), 0, __cce_simd::NORM);
                vlds(bw1, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + 128), 0, __cce_simd::NORM);
                vcvt(vw0_e, bw0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vw0_o, bw0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vcvt(vw1_e, bw1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vw1_o, bw1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                for (uint32_t t = 0; t < sub_actual_m; ++t) {
                    vector_bf16 bx0, bx1, by0_e, by0_o, by1_e, by1_o, by0, by1;
                    vector_f32 v_inv, vx0_e, vx0_o, vx1_e, vx1_o, vy0_e, vy0_o, vy1_e, vy1_o;
                    vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
                    vlds(bx0, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + h_off + 0), 0,
                         __cce_simd::NORM);
                    vlds(bx1, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + h_off + 128), 0,
                         __cce_simd::NORM);

                    vcvt(vx0_e, bx0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(vx0_o, bx0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                    vcvt(vx1_e, bx1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(vx1_o, bx1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                    vmul(vy0_e, vx0_e, v_inv, mask_b32);
                    vmul(vy0_o, vx0_o, v_inv, mask_b32);
                    vmul(vy1_e, vx1_e, v_inv, mask_b32);
                    vmul(vy1_o, vx1_o, v_inv, mask_b32);

                    vmul(vy0_e, vy0_e, vw0_e, mask_b32);
                    vmul(vy0_o, vy0_o, vw0_o, mask_b32);
                    vmul(vy1_e, vy1_e, vw1_e, mask_b32);
                    vmul(vy1_o, vy1_o, vw1_o, mask_b32);

                    vcvt(by0_e, vy0_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(by0_o, vy0_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                    vcvt(by1_e, vy1_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(by1_o, vy1_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                    vsel(by0, by0_e, by0_o, mask_b32);
                    vsel(by1, by1_e, by1_o, mask_b32);
                    vsts(by0, ub_y_norm + t * kTileH + h_off + 0, 0, __cce_simd::NORM_B16, mask_b16);
                    vsts(by1, ub_y_norm + t * kTileH + h_off + 128, 0, __cce_simd::NORM_B16, mask_b16);

                    if constexpr (kStoreFP8) {
                        vf_quant_mxfp8_row_256<kTileH, 16, true>(
                            by0, by1,
                            ub_y_fp8 + t * kTileH + h_off,
                            ub_y_sf + t * 16,
                            mask_b8, mask_b16, mask_sf4,
                            v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
                    }
                }
            } else {
                auto ub_w_f32 = reinterpret_cast<__ubuf__ const float*>(ub_w_ptr);
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t c_off = h_off + c * 64;
                    vector_f32 vw;
                    vlds(vw, const_cast<__ubuf__ float*>(ub_w_f32 + c * 64), 0, __cce_simd::NORM);
                    for (uint32_t t = 0; t < sub_actual_m; ++t) {
                        vector_bf16 bx, by;
                        vector_f32 vx, v_inv, vy;
                        vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
                        vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + c_off), 0,
                             __cce_simd::UNPK_B16);
                        vcvt(vx, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                        vmul(vy, vx, v_inv, mask_b32);
                        vmul(vy, vy, vw, mask_b32);
                        vcvt(by, vy, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                        vsts(by, ub_y_norm + t * kTileH + c_off, 0, __cce_simd::PK_B32, mask_b32);
                    }
                }
                if constexpr (kStoreFP8) {
                    mem_bar(__cce_simd::VST_VLD);
                    for (uint32_t t = 0; t < sub_actual_m; ++t) {
                        vector_bf16 by0, by1;
                        vlds(by0, ub_y_norm + t * kTileH + h_off + 0, 0, __cce_simd::NORM);
                        vlds(by1, ub_y_norm + t * kTileH + h_off + 128, 0, __cce_simd::NORM);
                        vf_quant_mxfp8_row_256<kTileH, 16, true>(
                            by0, by1,
                            ub_y_fp8 + t * kTileH + h_off,
                            ub_y_sf + t * 16,
                            mask_b8, mask_b16, mask_sf4,
                            v_abs_mask, v_finite_bias, v_except_bias, v_254, v_inv_gather_idx, v_sf_place_idx);
                    }
                }
            }
        }
        return;
    }

    // kTileH == 128
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t h_off = c * 64;
        vector_f32 vw;
        if constexpr (kNormWIsFp32) {
            auto ub_w_f32 = reinterpret_cast<__ubuf__ const float*>(ub_norm_w);
            vlds(vw, const_cast<__ubuf__ float*>(ub_w_f32 + h_off), 0, __cce_simd::NORM);
        } else {
            auto ub_w_bf16 = reinterpret_cast<__ubuf__ const bfloat16_t*>(ub_norm_w);
            vector_bf16 bw;
            vlds(bw, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + h_off), 0, __cce_simd::UNPK_B16);
            vcvt(vw, bw, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        }

        for (uint32_t t = 0; t < sub_actual_m; ++t) {
            vector_bf16 bx, by;
            vector_f32 vx, v_inv, vy;
            vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
            vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + h_off), 0, __cce_simd::UNPK_B16);
            vcvt(vx, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vmul(vy, vx, v_inv, mask_b32);
            vmul(vy, vy, vw, mask_b32);
            vcvt(by, vy, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vsts(by, ub_y_norm + t * kTileH + h_off, 0, __cce_simd::PK_B32, mask_b32);
        }
    }
    if constexpr (kStoreFP8) {
        mem_bar(__cce_simd::VST_VLD);
        const vector_bool mask_sf2 = pset_b16(__cce_simd::PAT_VL2);
        const vector_bool mask_fp8_128 = pset_b8(__cce_simd::PAT_VL128);
        for (uint32_t t = 0; t < sub_actual_m; ++t) {
            vector_bf16 by0;
            vlds(by0, ub_y_norm + t * kTileH, 0, __cce_simd::NORM);

            // First 4 datablocks hold the 128 elements (64 even, 64 odd).
            vector_bf16 even_bf16, odd_bf16;
            vdintlv(even_bf16, odd_bf16, by0, by0);

            vector_u16 even_abs, odd_abs, pair_max, gmax;
            vand(even_abs, reinterpret_cast<vector_u16&>(even_bf16), v_abs_mask, mask_b16);
            vand(odd_abs, reinterpret_cast<vector_u16&>(odd_bf16), v_abs_mask, mask_b16);
            vmax(pair_max, even_abs, odd_abs, mask_b16);
            vcgmax(gmax, pair_max, mask_b16, __cce_simd::MODE_ZEROING);

            vector_bool inf_nan;
            vector_u16 bias, exp_u16, inv_u16;
            vcmps_ge(inf_nan, gmax, static_cast<uint16_t>(0x7F80), mask_b16);
            vsel(bias, v_except_bias, v_finite_bias, inf_nan);
            vmaxs(exp_u16, gmax, static_cast<uint16_t>(0x38E0), mask_b16);
            vadd(exp_u16, exp_u16, bias, mask_b16);
            vshrs(exp_u16, exp_u16, static_cast<int16_t>(7), mask_b16);
            vsub(inv_u16, v_254, exp_u16, mask_b16);
            vshls(inv_u16, inv_u16, static_cast<int16_t>(7), mask_b16);

            vector_u8 packed_sf_u8;
            vpack(packed_sf_u8, exp_u16, __cce_simd::LOWER, __cce_simd::MODE_UNKNOWN);
            vsts(reinterpret_cast<vector_u16&>(packed_sf_u8), ub_y_sf + t * 16, 0, __cce_simd::NORM_B16, mask_sf2);

            vector_bf16 inv_brc, sc_even, sc_odd;
            vselr(inv_brc, reinterpret_cast<vector_bf16&>(inv_u16), v_inv_gather_idx);
            vmul(sc_even, even_bf16, inv_brc, mask_b16);
            vmul(sc_odd, odd_bf16, inv_brc, mask_b16);

            vector_f32 f32_e0, f32_o0, f32_e1, f32_o1;
            vcvt(f32_e0, sc_even, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(f32_o0, sc_odd, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(f32_e1, sc_even, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
            vcvt(f32_o1, sc_odd, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vector_f8e4m3 fp8_0, fp8_1, fp8_2, fp8_3;
            vcvt(fp8_0, f32_e0, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_P0, __cce_simd::MODE_ZEROING);
            vcvt(fp8_1, f32_o0, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_P1, __cce_simd::MODE_ZEROING);
            vcvt(fp8_2, f32_e1, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_P2, __cce_simd::MODE_ZEROING);
            vcvt(fp8_3, f32_o1, mask_b8, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_P3, __cce_simd::MODE_ZEROING);
            vector_u8 fp8_packed;
            vor(fp8_packed, reinterpret_cast<vector_u8&>(fp8_0), reinterpret_cast<vector_u8&>(fp8_1), mask_b8);
            vor(fp8_packed, fp8_packed, reinterpret_cast<vector_u8&>(fp8_2), mask_b8);
            vor(fp8_packed, fp8_packed, reinterpret_cast<vector_u8&>(fp8_3), mask_b8);
            vsts(reinterpret_cast<vector_f8e4m3&>(fp8_packed), ub_y_fp8 + t * kTileH, 0, __cce_simd::NORM_B8,
                 mask_fp8_128);
        }
    }
}

#endif  // defined(__DAV_VEC__)
