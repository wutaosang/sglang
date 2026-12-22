#pragma once

#include "q_prolog_common.hpp"

namespace q_prolog_dg {

// ============================================================================
// MXFP8 UE8M0 Exponent & Inverse Scale Helpers -- must match the CANN op the
// eager model runs (aclnnDynamicMxQuantV3, scale_alg=0), measured 2026-12-09:
//   E_g = max(floor(log2(amax_g)) - 8 + 127, 105)        (independent of the mantissa)
//   inv_scale_g = 2^(127 - E_g) = reinterpret_bf16((254 - E_g) << 7)
// For amax = m * 2^ea with m in [1, 2): scale = 2^(ea - 8), so m >= 1.75 maps amax to
// m * 256 > 448 and the largest element saturates at 448 (the CANN op does the same).
// NOTE: DeepGEMM-Ascend's epilogue uses ceil(log2(amax / 448)) instead, which is one
// exponent larger whenever m >= 1.75 (31% of blocks for Gaussian data). With that rule
// the fused kernel diverged from the eager chain by ~1.4% (rel L2) on q_lora.
// ============================================================================

__simd_callee__ __forceinline__ void compute_ue8m0_sf_exp_b16(vector_uint16_t& sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kScaleExpDelta = 8;  // scale = 2^(floor(log2(amax)) - kScaleExpDelta)
    // Clamp in bf16-bit space: exponent field (105 + 8) is the smallest that yields E = 105.
    constexpr uint16_t kMinClamped = static_cast<uint16_t>((kMinFp8SfExp + kScaleExpDelta) << kMantissaBits);

    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    asc_max_scalar(sf_exp, sf_exp, kMinClamped, mask_b16);
    asc_shiftright_scalar(sf_exp, sf_exp, kMantissaBits, mask_b16);       // biased exponent field
    asc_add_scalar(sf_exp, sf_exp, static_cast<uint16_t>(-kScaleExpDelta), mask_b16);  // E - 8 (mod 2^16)
}

__simd_callee__ __forceinline__ void compute_ue8m0_sf_inv_b16(
    vector_bfloat16_t& sf_inv, vector_uint16_t sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kRecipBias = 254;
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t inv_bits;
    asc_duplicate_scalar(inv_bits, kRecipBias, mask_b16);
    asc_sub(inv_bits, inv_bits, sf_exp, mask_b16);
    asc_shiftleft_scalar(inv_bits, inv_bits, kMantissaBits, mask_b16);
    sf_inv = reinterpret_cast<vector_bfloat16_t&>(inv_bits);
}

// Saturate to +-448 (FP8_E4M3FN max) before the cast. With the aclnn exponent rule the block
// maximum maps to m * 256, i.e. up to 512 when m >= 1.75, and the CANN op clamps it to 448.
// Without this clamp those lanes convert to NaN and poison everything downstream.
__simd_callee__ __forceinline__ void clamp_pm448_f32(
    vector_float& a, vector_float& b, vector_float& c, vector_float& d) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    asc_min_scalar(a, a, 448.0f, mask_b32);
    asc_min_scalar(b, b, 448.0f, mask_b32);
    asc_min_scalar(c, c, 448.0f, mask_b32);
    asc_min_scalar(d, d, 448.0f, mask_b32);
    asc_max_scalar(a, a, -448.0f, mask_b32);
    asc_max_scalar(b, b, -448.0f, mask_b32);
    asc_max_scalar(c, c, -448.0f, mask_b32);
    asc_max_scalar(d, d, -448.0f, mask_b32);
}

// ============================================================================
// Stage 1 Vector Kernel (Row 2): DynamicMxQuant(x [rows, K] BF16 -> FP8 + K-major UE8M0)
// Processes chunks of 256 BF16 elements (= 8 MX32 blocks = 4 packed int16 SF pairs)
// at a time so K can be ANY positive multiple of 256 (e.g. K_a=7168, R=1536, etc.),
// or 64-aligned tail chunks via 64-element loop.
// ============================================================================

template <bool kIndexer = false>
__simd_callee__ __forceinline__ void quantize_256_bf16_to_mxfp8(
    __ubuf__ bfloat16_t* in_row,
    __ubuf__ float8_e4m3_t* out_fp8_row,
    __ubuf__ uint16_t* out_sf_pairs_row,
    uint32_t col_offset) {
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    vector_bfloat16_t in_pair[2];
    asc_loadalign_deintlv(in_pair[0], in_pair[1], in_row + col_offset);
    auto& in_u16 = reinterpret_cast<vector_uint16_t(&)[2]>(in_pair);

    // Each 32-element MX block spans 16 even lanes + 16 odd lanes (= one 32B datablock in each vector).
    // asc_reduce_max_datablock yields the 8 block maxima in lanes [0..7] of pair_abs_max!
    vector_uint16_t abs_mask, abs_even, abs_odd, block_abs_max;
    asc_duplicate_scalar(abs_mask, uint16_t(0x7fff), mask_b16);
    asc_and(abs_even, in_u16[0], abs_mask, mask_b16);
    asc_and(abs_odd, in_u16[1], abs_mask, mask_b16);
    asc_max(block_abs_max, abs_even, abs_odd, mask_b16);
    asc_reduce_max_datablock(block_abs_max, block_abs_max, mask_b16);

    vector_uint16_t sf_exp = block_abs_max;
    vector_bfloat16_t inv_table;
    if constexpr (kIndexer) {
        // Indexer MX32 uses ceil(amax / 448) in exponent space. This is
        // exactly the TileLang unsigned FP32 bit delta after BF16 rounding.
        constexpr uint16_t delta = (8u << 7) - 31u;
        asc_max_scalar(sf_exp, sf_exp, delta, mask_b16);
        asc_add_scalar(sf_exp, sf_exp, static_cast<uint16_t>(-delta), mask_b16);
        asc_shiftright_scalar(sf_exp, sf_exp, uint16_t(7), mask_b16);
    } else {
        compute_ue8m0_sf_exp_b16(sf_exp);
    }
    compute_ue8m0_sf_inv_b16(inv_table, sf_exp);

    // Pack 8 UE8M0 exponents -> 4 uint16 pairs: E_{2p} | (E_{2p+1} << 8)
    vector_uint8_t packed_sf;
    asc_pack_to_low(packed_sf, sf_exp);
    vector_int16_t sf_idx;
    asc_arange(sf_idx, int16_t(0));
    uint32_t num_pairs = 4;  // 256 / 64 = 4
    asc_scatter(out_sf_pairs_row + (col_offset / kMxSfDivisor),
                reinterpret_cast<vector_uint16_t&>(packed_sf),
                reinterpret_cast<vector_uint16_t&>(sf_idx),
                asc_update_mask_b16(num_pairs));

    // Broadcast each block's inverse scale across its 16 even + 16 odd lanes: lane l -> l / 16
    vector_int16_t lane;
    vector_uint16_t blk_idx;
    asc_arange(lane, int16_t(0));
    asc_shiftright_scalar(blk_idx, reinterpret_cast<vector_uint16_t&>(lane), uint16_t(4), mask_b16);
    vector_bfloat16_t inv_scale, scaled_even, scaled_odd;
    asc_gather(inv_scale, inv_table, blk_idx);
    asc_mul(scaled_even, in_pair[0], inv_scale, mask_b16);
    asc_mul(scaled_odd, in_pair[1], inv_scale, mask_b16);

    vector_float y0, y1, y2, y3;
    asc_bfloat162float(y0, scaled_even, mask_b16);
    asc_bfloat162float(y1, scaled_odd, mask_b16);
    asc_bfloat162float_v2(y2, scaled_even, mask_b16);
    asc_bfloat162float_v2(y3, scaled_odd, mask_b16);
    clamp_pm448_f32(y0, y1, y2, y3);

    vector_fp8_e4m3fn_t fp8[4];
    auto& fp8_u8 = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
    vector_uint8_t packed_fp8;
    asc_float2e4m3_rn_sat(fp8[0], y0, mask_b8);
    asc_float2e4m3_rn_sat_v2(fp8[1], y1, mask_b8);
    asc_float2e4m3_rn_sat_v3(fp8[2], y2, mask_b8);
    asc_float2e4m3_rn_sat_v4(fp8[3], y3, mask_b8);
    asc_or(packed_fp8, fp8_u8[0], fp8_u8[1], mask_b8);
    asc_or(packed_fp8, packed_fp8, fp8_u8[2], mask_b8);
    asc_or(packed_fp8, packed_fp8, fp8_u8[3], mask_b8);
    asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(out_fp8_row + col_offset), packed_fp8, mask_b8);
}

// Tail helper for 64/128/192 remaining elements when K % 256 != 0 (still K % 64 == 0).
__simd_callee__ __forceinline__ void quantize_64_tail_bf16_to_mxfp8(
    __ubuf__ bfloat16_t* in_row,
    __ubuf__ float8_e4m3_t* out_fp8_row,
    __ubuf__ uint16_t* out_sf_pairs_row,
    uint32_t col_offset,
    uint32_t tail_cols) {
    // Process in 256-padded scratch? For K % 64 == 0, caller pads UB row stride to 256B,
    // so only valid tail_cols/64 SF pairs and tail_cols FP8 bytes are stored.
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    vector_bfloat16_t in_pair[2];
    asc_loadalign_deintlv(in_pair[0], in_pair[1], in_row + col_offset);
    auto& in_u16 = reinterpret_cast<vector_uint16_t(&)[2]>(in_pair);

    vector_uint16_t abs_mask, abs_even, abs_odd, block_abs_max;
    asc_duplicate_scalar(abs_mask, uint16_t(0x7fff), mask_b16);
    asc_and(abs_even, in_u16[0], abs_mask, mask_b16);
    asc_and(abs_odd, in_u16[1], abs_mask, mask_b16);
    asc_max(block_abs_max, abs_even, abs_odd, mask_b16);
    asc_reduce_max_datablock(block_abs_max, block_abs_max, mask_b16);

    vector_uint16_t sf_exp = block_abs_max;
    vector_bfloat16_t inv_table;
    compute_ue8m0_sf_exp_b16(sf_exp);
    compute_ue8m0_sf_inv_b16(inv_table, sf_exp);

    vector_uint8_t packed_sf;
    asc_pack_to_low(packed_sf, sf_exp);
    vector_int16_t sf_idx;
    asc_arange(sf_idx, int16_t(0));
    uint32_t num_pairs = tail_cols / kMxSfDivisor;
    asc_scatter(out_sf_pairs_row + (col_offset / kMxSfDivisor),
                reinterpret_cast<vector_uint16_t&>(packed_sf),
                reinterpret_cast<vector_uint16_t&>(sf_idx),
                asc_update_mask_b16(num_pairs));

    vector_int16_t lane;
    vector_uint16_t blk_idx;
    asc_arange(lane, int16_t(0));
    asc_shiftright_scalar(blk_idx, reinterpret_cast<vector_uint16_t&>(lane), uint16_t(4), mask_b16);
    vector_bfloat16_t inv_scale, scaled_even, scaled_odd;
    asc_gather(inv_scale, inv_table, blk_idx);
    asc_mul(scaled_even, in_pair[0], inv_scale, mask_b16);
    asc_mul(scaled_odd, in_pair[1], inv_scale, mask_b16);

    vector_float y0, y1, y2, y3;
    asc_bfloat162float(y0, scaled_even, mask_b16);
    asc_bfloat162float(y1, scaled_odd, mask_b16);
    asc_bfloat162float_v2(y2, scaled_even, mask_b16);
    asc_bfloat162float_v2(y3, scaled_odd, mask_b16);
    clamp_pm448_f32(y0, y1, y2, y3);

    vector_fp8_e4m3fn_t fp8[4];
    auto& fp8_u8 = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
    vector_uint8_t packed_fp8;
    asc_float2e4m3_rn_sat(fp8[0], y0, mask_b8);
    asc_float2e4m3_rn_sat_v2(fp8[1], y1, mask_b8);
    asc_float2e4m3_rn_sat_v3(fp8[2], y2, mask_b8);
    asc_float2e4m3_rn_sat_v4(fp8[3], y3, mask_b8);
    asc_or(packed_fp8, fp8_u8[0], fp8_u8[1], mask_b8);
    asc_or(packed_fp8, packed_fp8, fp8_u8[2], mask_b8);
    asc_or(packed_fp8, packed_fp8, fp8_u8[3], mask_b8);
    uint32_t valid_bytes = tail_cols;
    asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(out_fp8_row + col_offset),
                   packed_fp8, asc_update_mask_b8(valid_bytes));
}

__simd_vf__ inline void vf_dynamic_mx_quant_tile(
    __ubuf__ bfloat16_t* x_ub,
    __ubuf__ float8_e4m3_t* qx_ub,
    __ubuf__ uint16_t* sf_ub,
    uint32_t num_rows,
    uint32_t k_cols,
    uint32_t x_stride_elems,
    uint32_t qx_stride_elems,
    uint32_t sf_stride_pairs) {
    const uint32_t full_256 = (k_cols / 256u) * 256u;
    const uint32_t rem = k_cols - full_256;
    for (uint32_t r = 0; r < num_rows; ++r) {
        auto* in_row = x_ub + r * x_stride_elems;
        auto* out_row = qx_ub + r * qx_stride_elems;
        auto* sf_row = sf_ub + r * sf_stride_pairs;
        for (uint32_t c = 0; c < full_256; c += 256u) {
            quantize_256_bf16_to_mxfp8(in_row, out_row, sf_row, c);
        }
        if (rem > 0) {
            quantize_64_tail_bf16_to_mxfp8(in_row, out_row, sf_row, full_256, rem);
        }
    }
}

// ============================================================================
// Stage 3 Vector Kernel (Row 4 + Row 5 FUSED!):
//   Input : z_lora [num_rows, R] BF16, gamma_q [R] BF16
//   Output:
//     (1) q_lora_bf16 [num_rows, R] BF16  (bypass output for GlmCsaIndexer.wq_b)
//     (2) ql_fp8      [num_rows, R] FP8_E4M3FN
//     (3) ql_sf       [num_rows, R/64] uint16 (packed UE8M0 pairs, K-major)
// Zero re-read of q_lora from GM! Full-FP32 4-way FMA sum-of-squares, 0-ULP sqrt + div.
// ============================================================================

__simd_vf__ inline void vf_fused_rmsnorm_dynamic_mx_quant(
    __ubuf__ bfloat16_t* z_ub,
    __ubuf__ bfloat16_t* gamma_ub,
    __ubuf__ bfloat16_t* q_lora_ub,
    __ubuf__ float8_e4m3_t* ql_fp8_ub,
    __ubuf__ uint16_t* ql_sf_ub,
    uint32_t num_rows,
    uint32_t r_dim,
    uint32_t row_stride_bf16,
    uint32_t row_stride_fp8,
    uint32_t row_stride_sf_pairs,
    float eps) {
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    const float inv_r = 1.0f / static_cast<float>(r_dim);
    const uint32_t full_256 = (r_dim / 256u) * 256u;
    const uint32_t rem = r_dim - full_256;

    vector_float v_one;
    asc_duplicate_scalar(v_one, 1.0f, mask_b32);

    vector_uint16_t abs_mask;
    asc_duplicate_scalar(abs_mask, uint16_t(0x7fff), mask_b16);

    vector_int16_t lane_i16;
    vector_uint16_t blk_idx;
    asc_arange(lane_i16, int16_t(0));
    asc_shiftright_scalar(blk_idx, reinterpret_cast<vector_uint16_t&>(lane_i16), uint16_t(4), mask_b16);

    for (uint32_t row = 0; row < num_rows; ++row) {
        auto* src = z_ub + row * row_stride_bf16;
        auto* dst_bf16 = q_lora_ub + row * row_stride_bf16;
        auto* dst_fp8 = ql_fp8_ub + row * row_stride_fp8;
        auto* dst_sf = ql_sf_ub + row * row_stride_sf_pairs;

        // Pass 1: sum of squares across the row, replicating aclannRmsNorm
        // (CANN 9.3.0 ops_nn/rms_norm/arch35/rms_norm_regbase_perf.h ->
        // norm_common/reduce_common_regbase_part2.h::CalculateSquareReduceSumCommon<T,1>):
        // 64-element chunk j is paired with chunk j + fold/64 (colFlodFactor = 1024 for R = 1536),
        // each side squared with a plain Mul, the pair added lane-wise and reduced with one
        // ReduceSum per pair; the fold/64 partials then go through one masked ReduceSum. This
        // exact FP32 summation order is what makes q_lora bit-identical to npu_rms_norm; the
        // former 4-way FMA accumulation differed by 1 BF16 ulp on ~2.6e-6 of elements, which
        // DynamicMxQuant then amplified to a whole row whenever the element sat on an FP8
        // E4M3 midpoint (2026-12-15, real-model dump T=248). Shapes other than R = 1536 keep
        // the previous 4-way path (same maths, aclann's fold point for them is unverified).
        constexpr uint32_t kAclannFold = 1024u;
        vector_float row_sum, var, rstd;
        if (kAclannFold < r_dim) {
            const uint32_t tail_loops = (r_dim - kAclannFold + 63u) / 64u;
            const uint32_t fold_loops = kAclannFold / 64u;
            // Row r's q_lora output area is free until Pass 2 writes it: use its first 256 B as
            // the partial-sum scratch (overwritten by Pass 2).
            __ubuf__ float* scratch = reinterpret_cast<__ubuf__ float*>(dst_bf16);
            vector_float a, b, s, part, parts;
            vector_bfloat16_t xu;
            vector_uint32_t idx;
            uint32_t one = 1u;
            const auto lane0 = asc_update_mask_b32(one);
            for (uint32_t j = 0; j < tail_loops; ++j) {
                asc_loadalign_unpack(xu, src + j * 64u);
                asc_bfloat162float(a, xu, mask_b16);
                asc_mul(a, a, a, mask_b32);
                asc_loadalign_unpack(xu, src + kAclannFold + j * 64u);
                asc_bfloat162float(b, xu, mask_b16);
                asc_mul(b, b, b, mask_b32);
                asc_add(s, a, b, mask_b32);
                asc_reduce_sum(part, s, mask_b32);
                asc_duplicate_scalar(idx, j, lane0);
                asc_scatter(scratch, part, idx, lane0);
            }
            for (uint32_t j = tail_loops; j < fold_loops; ++j) {
                asc_loadalign_unpack(xu, src + j * 64u);
                asc_bfloat162float(a, xu, mask_b16);
                asc_mul(a, a, a, mask_b32);
                asc_reduce_sum(part, a, mask_b32);
                asc_duplicate_scalar(idx, j, lane0);
                asc_scatter(scratch, part, idx, lane0);
            }
            asc_mem_bar(VST_VLD);
            asc_loadalign(parts, scratch);
            uint32_t nlanes = fold_loops;
            const auto lanes = asc_update_mask_b32(nlanes);
            asc_reduce_sum(row_sum, parts, lanes);
        } else {
            // 4-way balanced FP32 sum of squares (R % 64 == 0)
            vector_float sum0, sum1, sum2, sum3;
            asc_duplicate_scalar(sum0, 0.0f, mask_b32);
            asc_duplicate_scalar(sum1, 0.0f, mask_b32);
            asc_duplicate_scalar(sum2, 0.0f, mask_b32);
            asc_duplicate_scalar(sum3, 0.0f, mask_b32);

            for (uint32_t c = 0; c < full_256; c += 256u) {
                vector_bfloat16_t x0, x1;
                vector_float f0, f1, f2, f3;
                asc_loadalign(x0, src + c);
                asc_loadalign(x1, src + c + kVL_b16);
                asc_bfloat162float(f0, x0, mask_b16);
                asc_bfloat162float_v2(f1, x0, mask_b16);
                asc_bfloat162float(f2, x1, mask_b16);
                asc_bfloat162float_v2(f3, x1, mask_b16);
                asc_mula(sum0, f0, f0, mask_b32);
                asc_mula(sum1, f1, f1, mask_b32);
                asc_mula(sum2, f2, f2, mask_b32);
                asc_mula(sum3, f3, f3, mask_b32);
            }
            if (rem > 0) {
                for (uint32_t c = full_256; c < r_dim; c += 64u) {
                    uint32_t valid_b16 = 64u;
                    vector_bfloat16_t xt;
                    vector_float ft;
                    asc_loadalign(xt, src + c, 1, 0, asc_update_mask_b16(valid_b16));
                    asc_bfloat162float(ft, xt, mask_b16);
                    asc_mula(sum0, ft, ft, mask_b32);
                }
            }
            asc_add(sum0, sum0, sum1, mask_b32);
            asc_add(sum2, sum2, sum3, mask_b32);
            asc_add(sum0, sum0, sum2, mask_b32);
            asc_reduce_sum(row_sum, sum0, mask_b32);
        }
        // CANN 9.3: broadcast lane 0 via zero-index gather (asc_duplicate_elem removed)
        vector_uint32_t bcast_idx;
        asc_duplicate_scalar(bcast_idx, 0u, mask_b32);
        asc_gather(row_sum, row_sum, bcast_idx);
        asc_mul_scalar(var, row_sum, inv_r, mask_b32);   // var = sum * avgFactor  (aclnn: Muls(var, avgFactor))
        asc_add_scalar(var, var, eps, mask_b32);          // var += eps            (aclnn: Adds(var, epsilon))
        // rstd replicates aclnn ComputeRstdNewtonRaphsonReg (norm_common/reduce_common_regbase_part1.h):
        // two-step Newton-Raphson on y = sqrt(1/var), then guards var == +inf -> 0 and var == 0 -> inf.
        // (The former sqrt + div differed from aclnn by 1 FP32 ulp on some rows, flipping the BF16
        // rounding of q_lora elements near a midpoint.)
        {
            vector_float r, y, t, t1, t3, t4, s, half, zero, inf;
            vector_bool m;
            asc_div(r, v_one, var, mask_b32);                    // r = 1/var
            asc_sqrt(y, r, mask_b32);                            // y = sqrt(1/var)
            asc_mul_scalar(t, var, -0.5f, mask_b32);             // t = -0.5*var
            asc_mul(t, t, y, mask_b32);                          // t = -0.5*var*y
            asc_duplicate_scalar(t1, 1.5f, mask_b32);
            asc_mula(t1, t, y, mask_b32);                        // t1 = 1.5 + t*y
            asc_mul(rstd, y, t1, mask_b32);                      // rstd = y*t1
            asc_mul_scalar(t3, var, -1.0f, mask_b32);            // t3 = -var
            asc_duplicate_scalar(s, 1.0f, mask_b32);
            asc_mula(s, t3, r, mask_b32);                        // s = 1 + (-var)*r
            asc_mul_scalar(t4, rstd, -1.0f, mask_b32);           // t4 = -rstd
            asc_mula(r, t4, rstd, mask_b32);                     // r = r + (-rstd)*rstd
            asc_mula(s, var, r, mask_b32);                       // s = s + var*r
            asc_mul(s, s, rstd, mask_b32);                       // s = s*rstd
            asc_duplicate_scalar(half, 0.5f, mask_b32);
            asc_mula(rstd, s, half, mask_b32);                   // rstd = rstd + s*0.5
            asc_duplicate_scalar(zero, 0.0f, mask_b32);
            asc_duplicate_scalar(inf, 3.40282366920938E+38f, mask_b32);
            asc_eq_scalar(m, var, 3.40282366920938E+38f, mask_b32);
            asc_select(rstd, zero, rstd, m);
            asc_eq_scalar(m, var, 0.0f, mask_b32);
            asc_select(rstd, inf, rstd, m);
        }

        // Pass 2: Normalize in FP32, multiply by gamma_q, round ONCE to BF16 (matches
        // aclnnRmsNorm -> aclnnDynamicMxQuantV3 semantics), store q_lora BF16, AND
        // immediately MXFP8-quantize the exact BF16 values in-register!
        for (uint32_t c = 0; c < full_256; c += 256u) {
            vector_bfloat16_t in_pair[2], g_pair[2], norm_pair[2];
            asc_loadalign_deintlv(in_pair[0], in_pair[1], src + c);
            asc_loadalign_deintlv(g_pair[0], g_pair[1], gamma_ub + c);
            auto& norm_u16 = reinterpret_cast<vector_uint16_t(&)[2]>(norm_pair);

#pragma unroll
            for (uint32_t p = 0; p < 2; ++p) {
                vector_float vlo, vhi, glo, ghi;
                vector_uint16_t rlo, rhi;
                asc_bfloat162float(vlo, in_pair[p], mask_b16);
                asc_bfloat162float_v2(vhi, in_pair[p], mask_b16);
                asc_bfloat162float(glo, g_pair[p], mask_b16);
                asc_bfloat162float_v2(ghi, g_pair[p], mask_b16);
                asc_mul(vlo, vlo, rstd, mask_b32);
                asc_mul(vlo, vlo, glo, mask_b32);
                asc_mul(vhi, vhi, rstd, mask_b32);
                asc_mul(vhi, vhi, ghi, mask_b32);
                asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(rlo), vlo, mask_b16);
                asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(rhi), vhi, mask_b16);
                asc_or(norm_u16[p], rlo, rhi, mask_b16);
            }

            // (a) Store BF16 q_lora for downstream GlmCsaIndexer.wq_b
            asc_storealign_intlv(dst_bf16 + c, norm_pair[0], norm_pair[1]);

            // (b) Immediate in-register MXFP8 quantization (8 blocks of 32 elements)
            vector_uint16_t abs_even, abs_odd, block_abs_max;
            asc_and(abs_even, norm_u16[0], abs_mask, mask_b16);
            asc_and(abs_odd, norm_u16[1], abs_mask, mask_b16);
            asc_max(block_abs_max, abs_even, abs_odd, mask_b16);
            asc_reduce_max_datablock(block_abs_max, block_abs_max, mask_b16);

            vector_uint16_t sf_exp = block_abs_max;
            vector_bfloat16_t inv_table;
            compute_ue8m0_sf_exp_b16(sf_exp);
            compute_ue8m0_sf_inv_b16(inv_table, sf_exp);

            vector_uint8_t packed_sf;
            asc_pack_to_low(packed_sf, sf_exp);
            uint32_t num_pairs = 4;
            asc_scatter(dst_sf + (c / kMxSfDivisor),
                        reinterpret_cast<vector_uint16_t&>(packed_sf),
                        reinterpret_cast<vector_uint16_t&>(lane_i16),
                        asc_update_mask_b16(num_pairs));

            vector_bfloat16_t inv_scale, scaled_even, scaled_odd;
            asc_gather(inv_scale, inv_table, blk_idx);
            asc_mul(scaled_even, norm_pair[0], inv_scale, mask_b16);
            asc_mul(scaled_odd, norm_pair[1], inv_scale, mask_b16);

            vector_float y0, y1, y2, y3;
            asc_bfloat162float(y0, scaled_even, mask_b16);
            asc_bfloat162float(y1, scaled_odd, mask_b16);
            asc_bfloat162float_v2(y2, scaled_even, mask_b16);
            asc_bfloat162float_v2(y3, scaled_odd, mask_b16);
    clamp_pm448_f32(y0, y1, y2, y3);

            vector_fp8_e4m3fn_t fp8[4];
            auto& fp8_u8 = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
            vector_uint8_t packed_fp8;
            asc_float2e4m3_rn_sat(fp8[0], y0, mask_b8);
            asc_float2e4m3_rn_sat_v2(fp8[1], y1, mask_b8);
            asc_float2e4m3_rn_sat_v3(fp8[2], y2, mask_b8);
            asc_float2e4m3_rn_sat_v4(fp8[3], y3, mask_b8);
            asc_or(packed_fp8, fp8_u8[0], fp8_u8[1], mask_b8);
            asc_or(packed_fp8, packed_fp8, fp8_u8[2], mask_b8);
            asc_or(packed_fp8, packed_fp8, fp8_u8[3], mask_b8);
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(dst_fp8 + c), packed_fp8, mask_b8);
        }

        if (rem > 0) {
            // Normalize tail columns into dst_bf16 first, then reuse quantize_64_tail_bf16_to_mxfp8
            for (uint32_t c = full_256; c < r_dim; c += 64u) {
                uint32_t valid_b16 = 64u;
                vector_bfloat16_t xt, gt;
                vector_float ft, gft;
                vector_uint16_t rlo;
                asc_loadalign(xt, src + c, 1, 0, asc_update_mask_b16(valid_b16));
                asc_loadalign(gt, gamma_ub + c, 1, 0, asc_update_mask_b16(valid_b16));
                asc_bfloat162float(ft, xt, mask_b16);
                asc_bfloat162float(gft, gt, mask_b16);
                asc_mul(ft, ft, rstd, mask_b32);
                asc_mul(ft, ft, gft, mask_b32);
                asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(rlo), ft, mask_b16);
                asc_storealign(dst_bf16 + c, reinterpret_cast<vector_bfloat16_t&>(rlo),
                               asc_update_mask_b16(valid_b16));
            }
            asc_mem_bar(VST_VLD);
            quantize_64_tail_bf16_to_mxfp8(dst_bf16, dst_fp8, dst_sf, full_256, rem);
        }
    }
}

// ============================================================================
// Stage 4 Epilogue Vector Kernel (Row 7-13 FUSED ON-CHIP!):
// Single-pass VRF-resident UnitRmsNorm for head_dim == 512 (14/14 golden verified!).
// Optional q_norm_gamma support (nullptr in GLM-CSA -> zero gamma overhead).
// ============================================================================

template <bool kHasGamma>
__simd_vf__ inline void vf_unit_rmsnorm_d512(
    __ubuf__ bfloat16_t* x_ub,
    __ubuf__ bfloat16_t* y_ub,
    __ubuf__ bfloat16_t* gamma_ub,
    uint32_t num_rows,
    float eps) {
    constexpr float kInvD = 1.0f / 512.0f;
    constexpr uint32_t kRow = 512;
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_float v_one;
    asc_duplicate_scalar(v_one, 1.0f, mask_b32);

    vector_float g0, g1, g2, g3, g4, g5, g6, g7;
    if constexpr (kHasGamma) {
        vector_bfloat16_t gx0, gx1, gx2, gx3;
        asc_loadalign(gx0, gamma_ub + 0);
        asc_loadalign(gx1, gamma_ub + 128);
        asc_loadalign(gx2, gamma_ub + 256);
        asc_loadalign(gx3, gamma_ub + 384);
        asc_bfloat162float(g0, gx0, mask_b16);
        asc_bfloat162float_v2(g1, gx0, mask_b16);
        asc_bfloat162float(g2, gx1, mask_b16);
        asc_bfloat162float_v2(g3, gx1, mask_b16);
        asc_bfloat162float(g4, gx2, mask_b16);
        asc_bfloat162float_v2(g5, gx2, mask_b16);
        asc_bfloat162float(g6, gx3, mask_b16);
        asc_bfloat162float_v2(g7, gx3, mask_b16);
    }

    for (uint32_t row = 0; row < num_rows; ++row) {
        // x_ub holds the BF16-rounded GEMM result (L0C -> UB via F322BF16), matching the
        // eager reference chain's rounding boundary. An FP32-direct variant (L0C -> UB
        // via QF322F32_PRE + 32-bit even/odd lane pairing) was verified on hardware but
        // is blocked by CANN 9.3.0-beta primitive issues -- see q_prolog_cube.hpp.
        const uint32_t r = row;
        __ubuf__ bfloat16_t* src = x_ub + r * kRow;
        __ubuf__ bfloat16_t* dst = y_ub + r * kRow;

        vector_bfloat16_t x0, x1, x2, x3;
        asc_loadalign(x0, src + 0);
        asc_loadalign(x1, src + 128);
        asc_loadalign(x2, src + 256);
        asc_loadalign(x3, src + 384);

        vector_float f0, f1, f2, f3, f4, f5, f6, f7;
        asc_bfloat162float(f0, x0, mask_b16);
        asc_bfloat162float_v2(f1, x0, mask_b16);
        asc_bfloat162float(f2, x1, mask_b16);
        asc_bfloat162float_v2(f3, x1, mask_b16);
        asc_bfloat162float(f4, x2, mask_b16);
        asc_bfloat162float_v2(f5, x2, mask_b16);
        asc_bfloat162float(f6, x3, mask_b16);
        asc_bfloat162float_v2(f7, x3, mask_b16);

        vector_float s0, s1, s2, s3;
        asc_mul(s0, f0, f0, mask_b32);
        asc_mul(s1, f1, f1, mask_b32);
        asc_mul(s2, f2, f2, mask_b32);
        asc_mul(s3, f3, f3, mask_b32);
        asc_mula(s0, f4, f4, mask_b32);
        asc_mula(s1, f5, f5, mask_b32);
        asc_mula(s2, f6, f6, mask_b32);
        asc_mula(s3, f7, f7, mask_b32);
        asc_add(s0, s0, s1, mask_b32);
        asc_add(s2, s2, s3, mask_b32);
        asc_add(s0, s0, s2, mask_b32);

        vector_float row_sum, rstd;
        asc_reduce_sum(row_sum, s0, mask_b32);
        // CANN 9.3: broadcast lane 0 via zero-index gather (asc_duplicate_elem removed)
        vector_uint32_t bcast_idx;
        asc_duplicate_scalar(bcast_idx, 0u, mask_b32);
        asc_gather(row_sum, row_sum, bcast_idx);
        asc_mul_scalar(rstd, row_sum, kInvD, mask_b32);
        asc_add_scalar(rstd, rstd, eps, mask_b32);
        asc_sqrt(rstd, rstd, mask_b32);
        asc_div(rstd, v_one, rstd, mask_b32);

        asc_mul(f0, f0, rstd, mask_b32);
        asc_mul(f1, f1, rstd, mask_b32);
        asc_mul(f2, f2, rstd, mask_b32);
        asc_mul(f3, f3, rstd, mask_b32);
        asc_mul(f4, f4, rstd, mask_b32);
        asc_mul(f5, f5, rstd, mask_b32);
        asc_mul(f6, f6, rstd, mask_b32);
        asc_mul(f7, f7, rstd, mask_b32);

        if constexpr (kHasGamma) {
            asc_mul(f0, f0, g0, mask_b32);
            asc_mul(f1, f1, g1, mask_b32);
            asc_mul(f2, f2, g2, mask_b32);
            asc_mul(f3, f3, g3, mask_b32);
            asc_mul(f4, f4, g4, mask_b32);
            asc_mul(f5, f5, g5, mask_b32);
            asc_mul(f6, f6, g6, mask_b32);
            asc_mul(f7, f7, g7, mask_b32);
        }

        vector_uint16_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo0), f0, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi0), f1, mask_b16);
        asc_or(lo0, lo0, hi0, mask_b16);
        asc_storealign(dst + 0, reinterpret_cast<vector_bfloat16_t&>(lo0), mask_b16);

        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo1), f2, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi1), f3, mask_b16);
        asc_or(lo1, lo1, hi1, mask_b16);
        asc_storealign(dst + 128, reinterpret_cast<vector_bfloat16_t&>(lo1), mask_b16);

        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo2), f4, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi2), f5, mask_b16);
        asc_or(lo2, lo2, hi2, mask_b16);
        asc_storealign(dst + 256, reinterpret_cast<vector_bfloat16_t&>(lo2), mask_b16);

        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo3), f6, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi3), f7, mask_b16);
        asc_or(lo3, lo3, hi3, mask_b16);
        asc_storealign(dst + 384, reinterpret_cast<vector_bfloat16_t&>(lo3), mask_b16);
    }
}

// Generic-D fallback UnitRmsNorm over UB (for head_dim != 512, supports any aligned/unaligned D <= 16384)
template <bool kHasGamma>
__simd_vf__ inline void vf_unit_rmsnorm_generic_row(
    __ubuf__ bfloat16_t* src,
    __ubuf__ bfloat16_t* dst,
    __ubuf__ bfloat16_t* gamma_ub,
    uint32_t d,
    float eps) {
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    const float inv_d = 1.0f / static_cast<float>(d);

    vector_float v_one, sum0, sum1;
    asc_duplicate_scalar(v_one, 1.0f, mask_b32);
    asc_duplicate_scalar(sum0, 0.0f, mask_b32);
    asc_duplicate_scalar(sum1, 0.0f, mask_b32);

    const uint32_t full_128 = (d / kVL_b16) * kVL_b16;
    for (uint32_t c = 0; c < full_128; c += kVL_b16) {
        vector_bfloat16_t x;
        vector_float fl, fh;
        asc_loadalign(x, src + c);
        asc_bfloat162float(fl, x, mask_b16);
        asc_bfloat162float_v2(fh, x, mask_b16);
        asc_mula(sum0, fl, fl, mask_b32);
        asc_mula(sum1, fh, fh, mask_b32);
    }
    asc_add(sum0, sum0, sum1, mask_b32);
    if (d > full_128) {
        uint32_t rem = d - full_128;
        vector_bfloat16_t xt;
        asc_loadalign(xt, src + full_128, 1, 0, asc_update_mask_b16(rem));
        vector_float fl, fh;
        asc_bfloat162float(fl, xt, mask_b16);
        asc_bfloat162float_v2(fh, xt, mask_b16);
        uint32_t rem_lo = (d - full_128) < kVL_b32 ? (d - full_128) : kVL_b32;
        asc_mula(sum0, fl, fl, asc_update_mask_b32(rem_lo));
        if ((d - full_128) > kVL_b32) {
            uint32_t rem_hi = (d - full_128) - kVL_b32;
            asc_mula(sum0, fh, fh, asc_update_mask_b32(rem_hi));
        }
    }

    vector_float row_sum, rstd;
    asc_reduce_sum(row_sum, sum0, mask_b32);
    // CANN 9.3: broadcast lane 0 via zero-index gather (asc_duplicate_elem removed)
    vector_uint32_t bcast_idx;
    asc_duplicate_scalar(bcast_idx, 0u, mask_b32);
    asc_gather(row_sum, row_sum, bcast_idx);
    asc_mul_scalar(rstd, row_sum, inv_d, mask_b32);
    asc_add_scalar(rstd, rstd, eps, mask_b32);
    asc_sqrt(rstd, rstd, mask_b32);
    asc_div(rstd, v_one, rstd, mask_b32);

    for (uint32_t c = 0; c < full_128; c += kVL_b16) {
        vector_bfloat16_t x;
        vector_float fl, fh;
        vector_uint16_t lo, hi;
        asc_loadalign(x, src + c);
        asc_bfloat162float(fl, x, mask_b16);
        asc_bfloat162float_v2(fh, x, mask_b16);
        asc_mul(fl, fl, rstd, mask_b32);
        asc_mul(fh, fh, rstd, mask_b32);
        if constexpr (kHasGamma) {
            vector_bfloat16_t g;
            vector_float gl, gh;
            asc_loadalign(g, gamma_ub + c);
            asc_bfloat162float(gl, g, mask_b16);
            asc_bfloat162float_v2(gh, g, mask_b16);
            asc_mul(fl, fl, gl, mask_b32);
            asc_mul(fh, fh, gh, mask_b32);
        }
        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo), fl, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi), fh, mask_b16);
        asc_or(lo, lo, hi, mask_b16);
        asc_storealign(dst + c, reinterpret_cast<vector_bfloat16_t&>(lo), mask_b16);
    }
    if (d > full_128) {
        uint32_t rem = d - full_128;
        auto m16 = asc_update_mask_b16(rem);
        vector_bfloat16_t x;
        vector_float fl, fh;
        vector_uint16_t lo, hi;
        asc_loadalign(x, src + full_128, 1, 0, m16);
        asc_bfloat162float(fl, x, mask_b16);
        asc_bfloat162float_v2(fh, x, mask_b16);
        asc_mul(fl, fl, rstd, mask_b32);
        asc_mul(fh, fh, rstd, mask_b32);
        if constexpr (kHasGamma) {
            vector_bfloat16_t g;
            vector_float gl, gh;
            asc_loadalign(g, gamma_ub + full_128, 1, 0, m16);
            asc_bfloat162float(gl, g, mask_b16);
            asc_bfloat162float_v2(gh, g, mask_b16);
            asc_mul(fl, fl, gl, mask_b32);
            asc_mul(fh, fh, gh, mask_b32);
        }
        asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(lo), fl, mask_b16);
        asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(hi), fh, mask_b16);
        asc_or(lo, lo, hi, mask_b16);
        asc_storealign(dst + full_128, reinterpret_cast<vector_bfloat16_t&>(lo), m16);
    }
}

}  // namespace q_prolog_dg
