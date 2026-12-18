#pragma once

// Optimized kernels inspired by DeepGEMM-Ascend mega_mhc:
// 1. small_t_aiv_split_h (T <= 16, H >= 1024, H % 256 == 0):
//    Pure-AIV Split-H, 2-AIV balanced token split, fused mhc_post + AIV fn dot-product,
//    persistent workspace (eliminates Cross-Core Barrier #3 -> only 2 FFTS barriers).
// 2. med_t_bf16_split_h (17 <= T <= 128, H >= 1024, H % 256 == 0):
//    2-Split BF16 Ozaki Prenorm GEMM on Cube (4x faster Cube MAC vs FP32 mad, 2x smaller NZ),
//    persistent workspace (eliminates Cross-Core Barrier #3 -> only 2 FFTS barriers).

namespace small_t_aiv_split_h {

constexpr uint32_t kTileH = 256;
constexpr uint32_t kMaxSubM = 8;  // T <= 16 -> each AIV handles <= 8 tokens

// UB Layout (all 256B-aligned, total ~79 KB <= 253,952 B)
constexpr uint32_t kUbPostMixOffset = 0;                               // 256 B (16 * 4 * 4)
constexpr uint32_t kUbCombMixOffset = kUbPostMixOffset + 256;          // 1,024 B (16 * 16 * 4)
constexpr uint32_t kUbMixesRawOffset = kUbCombMixOffset + 1024;        // 256 B ([8, 8] float)
constexpr uint32_t kUbMixTmpOffset = kUbMixesRawOffset + 256;          // 256 B
constexpr uint32_t kUbPostTmpOffset = kUbMixTmpOffset + 256;           // 256 B
constexpr uint32_t kUbHcSqrSumOffset = kUbPostTmpOffset + 256;         // 256 B
constexpr uint32_t kUbRmsSqrSumOffset = kUbHcSqrSumOffset + 256;       // 256 B
constexpr uint32_t kUbInvRmsOffset = kUbRmsSqrSumOffset + 256;         // 256 B
constexpr uint32_t kUbRmsInvOffset = kUbInvRmsOffset + 256;            // 256 B
constexpr uint32_t kUbScalesOffset = kUbRmsInvOffset + 256;            // 256 B
constexpr uint32_t kUbBasesOffset = kUbScalesOffset + 256;             // 256 B
constexpr uint32_t kUbNormWOffset = kUbBasesOffset + 256;              // 1,024 B (256 fp32)
constexpr uint32_t kUbPartialOutOffset = kUbNormWOffset + 1024;        // 512 B ([8, 16] float)
constexpr uint32_t kUbPartialInOffset = kUbPartialOutOffset + 512;     // 16,384 B (up to 32 * [8, 16] float)
constexpr uint32_t kUbXOffset = kUbPartialInOffset + 16384;            // 4,096 B ([8, 256] bf16)
constexpr uint32_t kUbResOffset = kUbXOffset + 4096;                   // 16,384 B ([8, 4, 256] bf16)
constexpr uint32_t kUbLiOffset = kUbResOffset + 16384;                 // 4,096 B ([8, 256] bf16)
constexpr uint32_t kUbFnOffset = kUbLiOffset + 4096;                   // 32,768 B ([8, 4, 256] fp32)

#if defined(__DAV_VEC__)

template <bool kEnableSoftClamp>
__simd_vf__ inline void vf_mhc_post_256_only(
    __ubuf__ const bfloat16_t* ub_x,
    __ubuf__ bfloat16_t* ub_res_inplace,
    __ubuf__ const float* ub_post_mix,
    __ubuf__ const float* ub_comb_mix,
    __ubuf__ float* ub_partial_out,
    uint32_t sub_actual_m,
    float soft_clamp_limit) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    vector_f32 v_limit, v_inv_limit, v_one, v_neg2, v_pos20, v_neg20;
    if constexpr (kEnableSoftClamp) {
        vbr(v_limit, soft_clamp_limit);
        vbr(v_inv_limit, 1.0f / soft_clamp_limit);
        vbr(v_one, 1.0f);
        vbr(v_neg2, -2.0f);
        vbr(v_pos20, 20.0f);
        vbr(v_neg20, -20.0f);
    }

    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 sq_acc;
        vbr(sq_acc, 0.0f);

        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t h_off = c * 64;
            vector_bf16 bx;
            vector_f32 vx;
            vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_x + t * kTileH + h_off), 0, __cce_simd::UNPK_B16);
            vcvt(vx, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

            vector_bf16 br0, br1, br2, br3;
            vector_f32 r0, r1, r2, r3;
            vlds(br0, ub_res_inplace + (t * kNumRoutes + 0) * kTileH + h_off, 0, __cce_simd::UNPK_B16);
            vcvt(r0, br0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vlds(br1, ub_res_inplace + (t * kNumRoutes + 1) * kTileH + h_off, 0, __cce_simd::UNPK_B16);
            vcvt(r1, br1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vlds(br2, ub_res_inplace + (t * kNumRoutes + 2) * kTileH + h_off, 0, __cce_simd::UNPK_B16);
            vcvt(r2, br2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vlds(br3, ub_res_inplace + (t * kNumRoutes + 3) * kTileH + h_off, 0, __cce_simd::UNPK_B16);
            vcvt(r3, br3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

            for (uint32_t j = 0; j < kNumRoutes; ++j) {
                vector_f32 v_pm, v_c0, v_c1, v_c2, v_c3, acc;
                vlds(v_pm, const_cast<__ubuf__ float*>(ub_post_mix + t * kNumRoutes + j), 0, __cce_simd::BRC_B32);
                vlds(v_c0, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 0 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c1, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 1 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c2, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 2 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c3, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 3 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);

                vmul(acc, v_pm, vx, mask_b32);
                vmula(acc, v_c0, r0, mask_b32);
                vmula(acc, v_c1, r1, mask_b32);
                vmula(acc, v_c2, r2, mask_b32);
                vmula(acc, v_c3, r3, mask_b32);

                vector_bf16 by;
                vector_f32 vy;
                vcvt(by, acc, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vy, by, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

                if constexpr (kEnableSoftClamp) {
                    vector_f32 vz, ve, vnum, vden, vt;
                    vmul(vz, vy, v_inv_limit, mask_b32);
                    vmin(vz, vz, v_pos20, mask_b32);
                    vmax(vz, vz, v_neg20, mask_b32);
                    vmul(ve, vz, v_neg2, mask_b32);
                    vexp(ve, ve, mask_b32);
                    vsub(vnum, v_one, ve, mask_b32);
                    vadd(vden, v_one, ve, mask_b32);
                    vdiv(vt, vnum, vden, mask_b32);
                    vmul(vy, v_limit, vt, mask_b32);
                    vcvt(by, vy, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(vy, by, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                }

                vsts(by, ub_res_inplace + (t * kNumRoutes + j) * kTileH + h_off, 0, __cce_simd::PK_B32, mask_b32);
                vmula(sq_acc, vy, vy, mask_b32);
            }
        }

        vector_f32 red;
        vcadd(red, sq_acc, mask_b32);
        vsts(red, ub_partial_out + t * 16 + 8, 0, __cce_simd::ONEPT_B32, mask_b32);
    }
}

__simd_vf__ inline void vf_aiv_gemm_256(
    __ubuf__ const bfloat16_t* ub_res,
    __ubuf__ const float* ub_fn,
    __ubuf__ float* ub_partial_out,
    uint32_t sub_actual_m) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 m0, m1, m2, m3, m4, m5, m6, m7;
        vbr(m0, 0.0f); vbr(m1, 0.0f); vbr(m2, 0.0f); vbr(m3, 0.0f);
        vbr(m4, 0.0f); vbr(m5, 0.0f); vbr(m6, 0.0f); vbr(m7, 0.0f);

        for (uint32_t j = 0; j < kNumRoutes; ++j) {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t h_off = c * 64;
                vector_bf16 by;
                vector_f32 vy, wf;
                vlds(by, const_cast<__ubuf__ bfloat16_t*>(ub_res + (t * kNumRoutes + j) * kTileH + h_off), 0,
                     __cce_simd::UNPK_B16);
                vcvt(vy, by, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (0 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m0, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (1 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m1, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (2 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m2, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (3 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m3, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (4 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m4, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (5 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m5, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (6 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m6, vy, wf, mask_b32);
                vlds(wf, const_cast<__ubuf__ float*>(ub_fn + (7 * kNumRoutes + j) * kTileH + h_off), 0, __cce_simd::NORM);
                vmula(m7, vy, wf, mask_b32);
            }
        }

        vector_f32 red;
        vcadd(red, m0, mask_b32); vsts(red, ub_partial_out + t * 16 + 0, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m1, mask_b32); vsts(red, ub_partial_out + t * 16 + 1, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m2, mask_b32); vsts(red, ub_partial_out + t * 16 + 2, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m3, mask_b32); vsts(red, ub_partial_out + t * 16 + 3, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m4, mask_b32); vsts(red, ub_partial_out + t * 16 + 4, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m5, mask_b32); vsts(red, ub_partial_out + t * 16 + 5, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m6, mask_b32); vsts(red, ub_partial_out + t * 16 + 6, 0, __cce_simd::ONEPT_B32, mask_b32);
        vcadd(red, m7, mask_b32); vsts(red, ub_partial_out + t * 16 + 7, 0, __cce_simd::ONEPT_B32, mask_b32);
    }
}

__simd_vf__ inline void vf_reduce_partial1_small(
    __ubuf__ const float* ub_partial_in,
    __ubuf__ float* ub_mixes_raw,
    __ubuf__ float* ub_hc_sqr_sum,
    uint32_t n_h_splits,
    uint32_t sub_actual_m) {
    uint32_t cnt8 = 8;
    const vector_bool mask_8 = plt_b32(cnt8, __cce_simd::POST_UPDATE);
    uint32_t cnt9 = 9;
    const vector_bool mask_9 = plt_b32(cnt9, __cce_simd::POST_UPDATE);
    const vector_bool mask_all = pset_b32(__cce_simd::PAT_ALL);
    vector_s32 v_idx8;
    vbr(v_idx8, int32_t{8});
    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 acc, v_cur, v_sq;
        vbr(acc, 0.0f);
        for (uint32_t s = 0; s < n_h_splits; ++s) {
            vlds(v_cur, const_cast<__ubuf__ float*>(ub_partial_in + (s * kMaxSubM + t) * 16), 0, __cce_simd::NORM);
            vadd(acc, acc, v_cur, mask_9);
        }
        vsts(acc, ub_mixes_raw + t * kNumHCOutputs, 0, __cce_simd::NORM_B32, mask_8);
        vselr((vector_u32&)v_sq, (vector_u32&)acc, (vector_u32&)v_idx8);
        vsts(v_sq, ub_hc_sqr_sum + t, 0, __cce_simd::ONEPT_B32, mask_all);
    }
}

__simd_vf__ inline void vf_reduce_partial2_small(
    __ubuf__ const float* ub_partial_in,
    __ubuf__ float* ub_rms_sqr_sum,
    uint32_t n_h_splits) {
    uint32_t cnt16 = 16;
    const vector_bool mask_16 = plt_b32(cnt16, __cce_simd::POST_UPDATE);
    vector_f32 acc, v_cur;
    vbr(acc, 0.0f);
    for (uint32_t s = 0; s < n_h_splits; ++s) {
        vlds(v_cur, const_cast<__ubuf__ float*>(ub_partial_in + s * 16), 0, __cce_simd::NORM);
        vadd(acc, acc, v_cur, mask_16);
    }
    vsts(acc, ub_rms_sqr_sum, 0, __cce_simd::NORM_B32, mask_16);
}

#endif  // defined(__DAV_VEC__)

}  // namespace small_t_aiv_split_h

template <bool kEnableSoftClamp, bool kNormWIsFp32, bool kStoreFP8 = false>
__global__ __mix__(1, 2) void fused_mhc_post_ihc_pre_small_t_aiv_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ bfloat16_t* gm_residual,
    __gm__ float* gm_post_mix,
    __gm__ float* gm_comb_mix,
    __gm__ float* gm_fn,
    __gm__ float* gm_hc_scale,
    __gm__ float* gm_hc_base,
    __gm__ uint8_t* gm_norm_weight,
    __gm__ bfloat16_t* gm_y,
    __gm__ bfloat16_t* gm_residual_mid,
    __gm__ float* gm_post_next,
    __gm__ float* gm_ws,
    __gm__ float8_e4m3_t* gm_y_fp8,
    __gm__ uint16_t* gm_y_sf,
    uint32_t shape_m,
    uint32_t shape_h,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit) {
#if defined(__DAV_VEC__)
    using namespace small_t_aiv_split_h;
    const uint32_t num_splits = static_cast<uint32_t>(get_block_num());
    const uint32_t s_idx = static_cast<uint32_t>(get_block_idx());
    const uint32_t sub_idx = static_cast<uint32_t>(get_subblockid());
    const uint32_t h_idx = s_idx * kTileH;

    // Balanced token split across sub_idx 0 and 1
    const uint32_t sub0_m = (shape_m + 1) / 2;
    const uint32_t sub_m_idx = (sub_idx == 0) ? 0U : sub0_m;
    const uint32_t sub_actual_m = (sub_idx == 0) ? sub0_m : (shape_m - sub0_m);

    const uint32_t stride_h_bytes = shape_h * sizeof(bfloat16_t);
    constexpr uint32_t norm_w_elem_bytes = kNormWIsFp32 ? sizeof(float) : sizeof(bfloat16_t);

    auto ub_post_mix = (__ubuf__ float*)get_imm(kUbPostMixOffset);
    auto ub_comb_mix = (__ubuf__ float*)get_imm(kUbCombMixOffset);
    auto ub_mixes_raw = (__ubuf__ float*)get_imm(kUbMixesRawOffset);
    auto ub_mix_tmp = (__ubuf__ float*)get_imm(kUbMixTmpOffset);
    auto ub_post_tmp = (__ubuf__ float*)get_imm(kUbPostTmpOffset);
    auto ub_hc_sqr_sum = (__ubuf__ float*)get_imm(kUbHcSqrSumOffset);
    auto ub_rms_sqr_sum = (__ubuf__ float*)get_imm(kUbRmsSqrSumOffset);
    auto ub_inv_rms = (__ubuf__ float*)get_imm(kUbInvRmsOffset);
    auto ub_rms_inv = (__ubuf__ float*)get_imm(kUbRmsInvOffset);
    auto ub_scales = (__ubuf__ float*)get_imm(kUbScalesOffset);
    auto ub_bases = (__ubuf__ float*)get_imm(kUbBasesOffset);
    auto ub_norm_w = (__ubuf__ uint8_t*)get_imm(kUbNormWOffset);
    auto ub_partial_out = (__ubuf__ float*)get_imm(kUbPartialOutOffset);
    auto ub_partial_in = (__ubuf__ float*)get_imm(kUbPartialInOffset);
    auto ub_x = (__ubuf__ bfloat16_t*)get_imm(kUbXOffset);
    auto ub_res = (__ubuf__ bfloat16_t*)get_imm(kUbResOffset);
    auto ub_li = (__ubuf__ bfloat16_t*)get_imm(kUbLiOffset);
    auto ub_fn = (__ubuf__ float*)get_imm(kUbFnOffset);

    // Workspace layout:
    //   partial1: [2 (sub_idx), num_splits, kMaxSubM (8), 16] float
    //   partial2: [2 (sub_idx), num_splits, 16] float
    auto gm_partial1 = gm_ws;
    auto gm_partial2 = gm_partial1 + static_cast<uint64_t>(2) * num_splits * kMaxSubM * 16;

    // ==================== STEP 1: Pure-AIV mhc_post + fn dot-product ====================
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(ub_post_mix, gm_post_mix + sub_m_idx * kNumRoutes, 0, 1,
                                 sub_actual_m * kNumRoutes * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_comb_mix, gm_comb_mix + sub_m_idx * kNumCombElems, 0, 1,
                                 sub_actual_m * kNumCombElems * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_x, gm_x + static_cast<uint64_t>(sub_m_idx) * shape_h + h_idx, 0,
                                 sub_actual_m, kTileH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                 stride_h_bytes, kTileH * sizeof(bfloat16_t));
        copy_gm_to_ubuf_align_v2(ub_res, gm_residual + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_idx,
                                 0, sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                 kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
        // Load all 8*4 = 32 rows of fn[:, :, h_idx:h_idx+256] in ONE DMA!
        copy_gm_to_ubuf_align_v2(ub_fn, gm_fn + h_idx, 0, kNumHCOutputs * kNumRoutes, kTileH * sizeof(float),
                                 0, 0, false, kL2LoadNormalLast, shape_h * sizeof(float), kTileH * sizeof(float));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // Defer metadata loads behind EVENT_ID0
        copy_gm_to_ubuf_align_v2(ub_scales, gm_hc_scale, 0, 1, 2 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_bases, gm_hc_base, 0, 1, kNumHCOutputs * sizeof(float), 0, 0, false,
                                 kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight + static_cast<uint64_t>(h_idx) * norm_w_elem_bytes, 0, 1,
                                 kTileH * norm_w_elem_bytes, 0, 0, false, kL2LoadNormalLast, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vf_mhc_post_256_only<kEnableSoftClamp>(
            ub_x, ub_res, ub_post_mix, ub_comb_mix, ub_partial_out, sub_actual_m, soft_clamp_limit);
        vf_aiv_gemm_256(ub_res, ub_fn, ub_partial_out, sub_actual_m);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        copy_ubuf_to_gm_align_v2(
            gm_partial1 + (static_cast<uint64_t>(sub_idx) * num_splits + s_idx) * kMaxSubM * 16,
            ub_partial_out, 0, 1, sub_actual_m * 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
        copy_ubuf_to_gm_align_v2(
            gm_residual_mid + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_idx,
            ub_res, 0, sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t),
            kL2StoreNotAllocClean, stride_h_bytes, kTileH * sizeof(bfloat16_t));
    }

    // Cross-Core Barrier #1
    constexpr uint64_t kSyncFlag0 = 0x1ULL | (0ULL << 8);
    ffts_cross_core_sync(PIPE_MTE3, kSyncFlag0);
    wait_flag_dev(PIPE_MTE2, 0);

    // ==================== STEP 2: Reduce Partial1 + Gates + PreApply (IN UB!) ====================
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(
            ub_partial_in,
            gm_partial1 + static_cast<uint64_t>(sub_idx) * num_splits * kMaxSubM * 16,
            0, num_splits, sub_actual_m * 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
            kMaxSubM * 16 * sizeof(float), kMaxSubM * 16 * sizeof(float));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        vf_reduce_partial1_small(ub_partial_in, ub_mixes_raw, ub_hc_sqr_sum, num_splits, sub_actual_m);
        vf_compute_inv_rms(ub_hc_sqr_sum, ub_inv_rms, shape_h, rms_eps);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        vf_compute_mixes(ub_mixes_raw, ub_inv_rms, ub_scales, ub_bases, ub_mix_tmp, ub_post_tmp,
                         sub_actual_m, hc_eps, hc_post_mult_value);

        if (s_idx == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_v2(gm_post_next + static_cast<uint64_t>(sub_m_idx) * kNumRoutes,
                                     ub_post_tmp, 0, sub_actual_m, kNumRoutes * sizeof(float),
                                     kL2StoreNotAllocClean, kNumRoutes * sizeof(float), kNumHCOutputs * sizeof(float));
        }

        vf_zero_sqr_sum(ub_rms_sqr_sum);
        vf_pre_apply_mix<kTileH>(ub_res, ub_mix_tmp, ub_li, ub_rms_sqr_sum, sub_actual_m, true);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

        copy_ubuf_to_gm_align_v2(
            gm_partial2 + (static_cast<uint64_t>(sub_idx) * num_splits + s_idx) * 16,
            ub_rms_sqr_sum, 0, 1, 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
    }

    // Cross-Core Barrier #2 (NO Barrier #3 needed thanks to separate gm_ws!)
    constexpr uint64_t kSyncFlag1 = 0x1ULL | (1ULL << 8);
    ffts_cross_core_sync(PIPE_MTE3, kSyncFlag1);
    wait_flag_dev(PIPE_MTE2, 1);

    // ==================== STEP 3: Reduce Partial2 + RMSNorm (IN UB!) -> gm_y ====================
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(
            ub_partial_in,
            gm_partial2 + static_cast<uint64_t>(sub_idx) * num_splits * 16,
            0, num_splits, 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
            16 * sizeof(float), 16 * sizeof(float));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        vf_reduce_partial2_small(ub_partial_in, ub_rms_sqr_sum, num_splits);
        vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
        auto ub_y_fp8 = reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbXOffset));
        auto ub_y_sf = reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbXOffset + 2048));
        vf_apply_rmsnorm_quant<kNormWIsFp32, kTileH, kStoreFP8>(
            ub_li, ub_norm_w, ub_rms_inv, ub_li, ub_y_fp8, ub_y_sf, sub_actual_m);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);

        copy_ubuf_to_gm_align_v2(gm_y + static_cast<uint64_t>(sub_m_idx) * shape_h + h_idx, ub_li, 0,
                                 sub_actual_m, kTileH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                 kTileH * sizeof(bfloat16_t));
        if constexpr (kStoreFP8) {
            copy_ubuf_to_gm_align_v2(
                gm_y_fp8 + static_cast<uint64_t>(sub_m_idx) * shape_h + h_idx, ub_y_fp8, 0,
                sub_actual_m, kTileH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                shape_h * sizeof(float8_e4m3_t), kTileH * sizeof(float8_e4m3_t));
            copy_ubuf_to_gm_align_v2(
                gm_y_sf + static_cast<uint64_t>(sub_m_idx) * (shape_h / 64) + (h_idx / 64), ub_y_sf, 0,
                sub_actual_m, 4 * sizeof(uint16_t), kL2StoreNotAllocClean,
                (shape_h / 64) * sizeof(uint16_t), 16 * sizeof(uint16_t));
        }
    }
#endif
}

// ============================================================================
// Path 0b-opt: Single-Kernel UB-Resident Medium-T Split-H (17 <= T <= 128)
//   - 2-Split BF16 Ozaki Prenorm GEMM on Cube (4x faster Cube MAC vs FP32 mad)
//   - Uses persistent gm_ws (eliminates Cross-Core Barrier #3 -> only 2 barriers)
// ============================================================================
namespace med_t_bf16_split_h {

constexpr uint32_t kBlockM = 16;
constexpr uint32_t kSubBlockM = kBlockM / kNumSubAIVs;  // 8
constexpr uint32_t kTileH = 256;
constexpr uint32_t kTileK = kNumRoutes * kTileH;        // 1024
constexpr uint32_t kMadK = 256;
constexpr uint32_t kFracK16 = 16;                       // BF16 fractal K = 16
constexpr uint32_t kNZMStride = kSubBlockM + 1;         // 9
constexpr uint32_t kFnNZMStride = 5;                    // 4 + 1 bank-conflict-free stride for 4 fn rows/AIV
constexpr uint32_t kMaxLocalTiles = 7;

constexpr uint32_t kFlagL1FnInitDone = 3;
constexpr uint32_t kFlagL1Ready0 = 4;
constexpr uint32_t kFlagL1Ready1 = 5;
constexpr uint32_t kFlagL1Free0 = 6;
constexpr uint32_t kFlagL1Free1 = 7;
constexpr uint32_t kFlagMixesReady = 8;

// L1 (192 KB <= 512 KB): 2 * 32KB new_res_bf16 + 2 * 32KB fn0_bf16 + 2 * 32KB fn1_bf16
constexpr uint32_t kL1NewResBytes = kBlockM * kTileK * sizeof(bfloat16_t);  // 32,768 B
constexpr uint32_t kL1NewResOffset0 = 0;
constexpr uint32_t kL1NewResOffset1 = kL1NewResBytes;
constexpr uint32_t kL1FnBytes = kBlockN * kTileK * sizeof(bfloat16_t);      // 32,768 B
constexpr uint32_t kL1Fn0Offset0 = 2 * kL1NewResBytes;                      // 65,536 B
constexpr uint32_t kL1Fn0Offset1 = kL1Fn0Offset0 + kL1FnBytes;              // 98,304 B
constexpr uint32_t kL1Fn1Offset0 = kL1Fn0Offset1 + kL1FnBytes;              // 131,072 B
constexpr uint32_t kL1Fn1Offset1 = kL1Fn1Offset0 + kL1FnBytes;              // 163,840 B

constexpr uint32_t kL0AStageBytes = kBlockM * kMadK * sizeof(bfloat16_t);   // 8,192 B
constexpr uint32_t kL0BStageBytes = kBlockN * kMadK * sizeof(bfloat16_t);   // 8,192 B

// UB Layout (all 256B-aligned, total = 242,432 B <= 253,952 B)
constexpr uint32_t kUbPostMixOffset = 0;                               // 256 B
constexpr uint32_t kUbCombMixOffset = kUbPostMixOffset + 256;          // 512 B
constexpr uint32_t kUbMixesRawOffset = kUbCombMixOffset + 512;         // 256 B
constexpr uint32_t kUbMixTmpOffset = kUbMixesRawOffset + 256;          // 256 B
constexpr uint32_t kUbPostTmpOffset = kUbMixTmpOffset + 256;           // 256 B
constexpr uint32_t kUbHcSqrSumOffset = kUbPostTmpOffset + 256;         // 256 B
constexpr uint32_t kUbRmsSqrSumOffset = kUbHcSqrSumOffset + 256;       // 256 B
constexpr uint32_t kUbInvRmsOffset = kUbRmsSqrSumOffset + 256;         // 256 B
constexpr uint32_t kUbRmsInvOffset = kUbInvRmsOffset + 256;            // 256 B
constexpr uint32_t kUbScalesOffset = kUbRmsInvOffset + 256;            // 256 B
constexpr uint32_t kUbBasesOffset = kUbScalesOffset + 256;             // 256 B
constexpr uint32_t kUbPartialOutOffset = kUbBasesOffset + 256;         // 512 B
constexpr uint32_t kUbPartialInOffset = kUbPartialOutOffset + 512;     // 8,192 B
constexpr uint32_t kUbNormWOffset = kUbPartialInOffset + 8192;         // 7,168 B
constexpr uint32_t kUbFnTmpOffset = kUbNormWOffset + 7168;             // 512 B (scratch for 2x128 bf16 pack)
constexpr uint32_t kUbXBytes = kSubBlockM * kTileH * 2;                // 4,096 B
constexpr uint32_t kUbResBytes = kSubBlockM * kNumRoutes * kTileH * 2; // 16,384 B
constexpr uint32_t kUbNzBytes = (kTileK / kFracK16) * kNZMStride * kFracK16 * 2;       // 18,432 B
constexpr uint32_t kUbFnF32Bytes = 4 * kNumRoutes * kTileH * 4;        // 16,384 B (4 fn rows * 1024 floats)
constexpr uint32_t kUbFnNzBytes = (kTileK / kFracK16) * kFnNZMStride * kFracK16 * 2;   // 10,240 B

constexpr uint32_t kUbX0Offset = kUbFnTmpOffset + 512;                 // 8,192 B (2 * 4 KB)
constexpr uint32_t kUbNz0Offset = kUbX0Offset + 2 * kUbXBytes;         // 36,864 B (2 * 18 KB)
constexpr uint32_t kUbFnF32Offset = kUbNz0Offset + 2 * kUbNzBytes;     // 16,384 B
constexpr uint32_t kUbFn0NzOffset = kUbFnF32Offset + kUbFnF32Bytes;    // 10,240 B
constexpr uint32_t kUbFn1NzOffset = kUbFn0NzOffset + kUbFnNzBytes;     // 10,240 B
constexpr uint32_t kUbResBaseOffset = kUbFn1NzOffset + kUbFnNzBytes;   // 114,688 B (7 * 16 KB)
constexpr uint32_t kUbLiBaseOffset = kUbResBaseOffset + kMaxLocalTiles * kUbResBytes;  // 28,672 B (7 * 4 KB)

#if defined(__DAV_VEC__)

__simd_vf__ inline void vf_zero_ub_bf16(__ubuf__ bfloat16_t* dst, uint32_t num_elems) {
    vector_bool mask = pset_b16(__cce_simd::PAT_ALL);
    vector_bf16 z;
    vbr(z, static_cast<bfloat16_t>(0.0f));
    for (uint32_t i = 0; i < num_elems; i += 128) {
        vsts(z, dst + i, 0, __cce_simd::NORM_B16, mask);
    }
}

template <uint32_t kNZMStrideVal>
__simd_vf__ inline void vf_zero_nz_tail_bf16(
    __ubuf__ bfloat16_t* ub_nz0,
    __ubuf__ bfloat16_t* ub_nz1,
    uint32_t sub_actual_m) {
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    constexpr int32_t kNzStoreCfg = static_cast<int32_t>(kNZMStrideVal << 16);
    vector_bf16 z;
    vbr(z, static_cast<bfloat16_t>(0.0f));
    for (uint32_t fg = 0; fg < (kTileK / kFracK16) / 8; ++fg) {
        const uint32_t fg_off = fg * 8 * kNZMStrideVal * kFracK16;
        for (uint32_t r = sub_actual_m; r < kSubBlockM; ++r) {
            vsstb(z, ub_nz0 + fg_off + r * kFracK16, kNzStoreCfg, mask_b16);
            vsstb(z, ub_nz1 + fg_off + r * kFracK16, kNzStoreCfg, mask_b16);
        }
    }
}

// 128-wide mhc_post + optional soft_clamp + hc_sqr_sum + BF16 NZ pack (zero mem_bar, zero UB read-back)
template <bool kEnableSoftClamp, uint32_t kNZMStrideVal>
__simd_vf__ inline void vf_mhc_post_and_pack_bf16_nz_256(
    __ubuf__ const bfloat16_t* ub_x,
    __ubuf__ bfloat16_t* ub_res_inplace,
    __ubuf__ const float* ub_post_mix,
    __ubuf__ const float* ub_comb_mix,
    __ubuf__ bfloat16_t* ub_nz_bf16,
    __ubuf__ float* ub_hc_sqr_sum,
    uint32_t sub_actual_m,
    bool is_first_h,
    float soft_clamp_limit) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    constexpr int32_t kNzStoreCfg = static_cast<int32_t>(kNZMStrideVal << 16);

    vector_f32 v_limit, v_inv_limit, v_one, v_neg2, v_pos20, v_neg20;
    if constexpr (kEnableSoftClamp) {
        vbr(v_limit, soft_clamp_limit);
        vbr(v_inv_limit, 1.0f / soft_clamp_limit);
        vbr(v_one, 1.0f);
        vbr(v_neg2, -2.0f);
        vbr(v_pos20, 20.0f);
        vbr(v_neg20, -20.0f);
    }

    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 sq_acc;
        vbr(sq_acc, 0.0f);

        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t h_off = half * 128;
            vector_bf16 bx, br0, br1, br2, br3;
            vector_f32 vx_e, vx_o, r0_e, r0_o, r1_e, r1_o, r2_e, r2_o, r3_e, r3_o;
            vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_x + t * kTileH + h_off), 0, __cce_simd::NORM);
            vcvt(vx_e, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(vx_o, bx, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br0, ub_res_inplace + (t * kNumRoutes + 0) * kTileH + h_off, 0, __cce_simd::NORM);
            vcvt(r0_e, br0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r0_o, br0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br1, ub_res_inplace + (t * kNumRoutes + 1) * kTileH + h_off, 0, __cce_simd::NORM);
            vcvt(r1_e, br1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r1_o, br1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br2, ub_res_inplace + (t * kNumRoutes + 2) * kTileH + h_off, 0, __cce_simd::NORM);
            vcvt(r2_e, br2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r2_o, br2, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br3, ub_res_inplace + (t * kNumRoutes + 3) * kTileH + h_off, 0, __cce_simd::NORM);
            vcvt(r3_e, br3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r3_o, br3, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            for (uint32_t j = 0; j < kNumRoutes; ++j) {
                vector_f32 v_pm, v_c0, v_c1, v_c2, v_c3, acc_e, acc_o;
                vlds(v_pm, const_cast<__ubuf__ float*>(ub_post_mix + t * kNumRoutes + j), 0, __cce_simd::BRC_B32);
                vlds(v_c0, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 0 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c1, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 1 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c2, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 2 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);
                vlds(v_c3, const_cast<__ubuf__ float*>(ub_comb_mix + t * kNumCombElems + 3 * kNumRoutes + j), 0,
                     __cce_simd::BRC_B32);

                vmul(acc_e, v_pm, vx_e, mask_b32);
                vmul(acc_o, v_pm, vx_o, mask_b32);
                vmula(acc_e, v_c0, r0_e, mask_b32);
                vmula(acc_o, v_c0, r0_o, mask_b32);
                vmula(acc_e, v_c1, r1_e, mask_b32);
                vmula(acc_o, v_c1, r1_o, mask_b32);
                vmula(acc_e, v_c2, r2_e, mask_b32);
                vmula(acc_o, v_c2, r2_o, mask_b32);
                vmula(acc_e, v_c3, r3_e, mask_b32);
                vmula(acc_o, v_c3, r3_o, mask_b32);

                vector_bf16 by_e, by_o, by;
                vector_f32 vy_e, vy_o;
                vcvt(by_e, acc_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(by_o, acc_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vcvt(vy_e, by_e, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vy_o, by_o, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                if constexpr (kEnableSoftClamp) {
                    vector_f32 vz, ve, vnum, vden, vt;
                    vmul(vz, vy_e, v_inv_limit, mask_b32);
                    vmin(vz, vz, v_pos20, mask_b32);
                    vmax(vz, vz, v_neg20, mask_b32);
                    vmul(ve, vz, v_neg2, mask_b32);
                    vexp(ve, ve, mask_b32);
                    vsub(vnum, v_one, ve, mask_b32);
                    vadd(vden, v_one, ve, mask_b32);
                    vdiv(vt, vnum, vden, mask_b32);
                    vmul(vy_e, v_limit, vt, mask_b32);
                    vcvt(by_e, vy_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                    vcvt(vy_e, by_e, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

                    vmul(vz, vy_o, v_inv_limit, mask_b32);
                    vmin(vz, vz, v_pos20, mask_b32);
                    vmax(vz, vz, v_neg20, mask_b32);
                    vmul(ve, vz, v_neg2, mask_b32);
                    vexp(ve, ve, mask_b32);
                    vsub(vnum, v_one, ve, mask_b32);
                    vadd(vden, v_one, ve, mask_b32);
                    vdiv(vt, vnum, vden, mask_b32);
                    vmul(vy_o, v_limit, vt, mask_b32);
                    vcvt(by_o, vy_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                         __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                    vcvt(vy_o, by_o, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                }

                vsel(by, by_e, by_o, mask_b32);
                vsts(by, ub_res_inplace + (t * kNumRoutes + j) * kTileH + h_off, 0, __cce_simd::NORM_B16, mask_b16);
                __ubuf__ bfloat16_t* nz_ptr =
                    ub_nz_bf16 + (j * 16 + half * 8) * kNZMStrideVal * kFracK16 + t * kFracK16;
                vsstb(by, nz_ptr, kNzStoreCfg, mask_b16);
                vmula(sq_acc, vy_e, vy_e, mask_b32);
                vmula(sq_acc, vy_o, vy_o, mask_b32);
            }
        }

        vector_f32 sq_red, sq_prev;
        vcadd(sq_red, sq_acc, mask_b32);
        if (!is_first_h) {
            vlds(sq_prev, ub_hc_sqr_sum + t, 0, __cce_simd::BRC_B32);
            vadd(sq_red, sq_red, sq_prev, mask_b32);
        }
        vsts(sq_red, ub_hc_sqr_sum + t, 0, __cce_simd::ONEPT_B32, mask_b32);
    }
}

__simd_vf__ inline void vf_pre_apply_mix_all_tiles_256(
    __ubuf__ const float* ub_mix_tmp,
    __ubuf__ float* ub_rms_sqr_sum,
    uint32_t local_tiles,
    uint32_t sub_actual_m) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 sq_acc;
        vbr(sq_acc, 0.0f);

        vector_f32 v_pre0, v_pre1, v_pre2, v_pre3;
        vlds(v_pre0, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 0), 0, __cce_simd::BRC_B32);
        vlds(v_pre1, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 1), 0, __cce_simd::BRC_B32);
        vlds(v_pre2, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 2), 0, __cce_simd::BRC_B32);
        vlds(v_pre3, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 3), 0, __cce_simd::BRC_B32);

        for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
            auto ub_res_cur = (__ubuf__ const bfloat16_t*)get_imm(kUbResBaseOffset + h_step * kUbResBytes);
            auto ub_li_cur = (__ubuf__ bfloat16_t*)get_imm(kUbLiBaseOffset + h_step * kUbXBytes);
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t h_off = half * 128;
                vector_bf16 br0, br1, br2, br3, by_e, by_o, by;
                vector_f32 r0_e, r0_o, r1_e, r1_o, r2_e, r2_o, r3_e, r3_o, acc_e, acc_o, vf_e, vf_o;

                vlds(br0, const_cast<__ubuf__ bfloat16_t*>(ub_res_cur + (t * kNumRoutes + 0) * kTileH + h_off), 0,
                     __cce_simd::NORM);
                vcvt(r0_e, br0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(r0_o, br0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                vlds(br1, const_cast<__ubuf__ bfloat16_t*>(ub_res_cur + (t * kNumRoutes + 1) * kTileH + h_off), 0,
                     __cce_simd::NORM);
                vcvt(r1_e, br1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(r1_o, br1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                vlds(br2, const_cast<__ubuf__ bfloat16_t*>(ub_res_cur + (t * kNumRoutes + 2) * kTileH + h_off), 0,
                     __cce_simd::NORM);
                vcvt(r2_e, br2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(r2_o, br2, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                vlds(br3, const_cast<__ubuf__ bfloat16_t*>(ub_res_cur + (t * kNumRoutes + 3) * kTileH + h_off), 0,
                     __cce_simd::NORM);
                vcvt(r3_e, br3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(r3_o, br3, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

                vmul(acc_e, v_pre0, r0_e, mask_b32);
                vmul(acc_o, v_pre0, r0_o, mask_b32);
                vmula(acc_e, v_pre1, r1_e, mask_b32);
                vmula(acc_o, v_pre1, r1_o, mask_b32);
                vmula(acc_e, v_pre2, r2_e, mask_b32);
                vmula(acc_o, v_pre2, r2_o, mask_b32);
                vmula(acc_e, v_pre3, r3_e, mask_b32);
                vmula(acc_o, v_pre3, r3_o, mask_b32);

                vcvt(by_e, acc_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(by_o, acc_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vsel(by, by_e, by_o, mask_b32);
                vsts(by, ub_li_cur + t * kTileH + h_off, 0, __cce_simd::NORM_B16, mask_b16);

                vcvt(vf_e, by_e, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vf_o, by_o, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vmula(sq_acc, vf_e, vf_e, mask_b32);
                vmula(sq_acc, vf_o, vf_o, mask_b32);
            }
        }

        vector_f32 sq_red;
        vcadd(sq_red, sq_acc, mask_b32);
        vsts(sq_red, ub_rms_sqr_sum + t, 0, __cce_simd::ONEPT_B32, mask_b32);
    }
}

template <bool kNormWIsFp32>
__simd_vf__ inline void vf_apply_rmsnorm_256_fast(
    __ubuf__ const bfloat16_t* ub_layer_in,
    __ubuf__ const void* ub_norm_w,
    __ubuf__ const float* ub_inv_rms,
    __ubuf__ bfloat16_t* ub_y_norm,
    uint32_t sub_actual_m) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    if constexpr (!kNormWIsFp32) {
        auto ub_w_bf16 = reinterpret_cast<__ubuf__ const bfloat16_t*>(ub_norm_w);
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t h_off = half * 128;
            vector_bf16 bw;
            vector_f32 vw_e, vw_o;
            vlds(bw, const_cast<__ubuf__ bfloat16_t*>(ub_w_bf16 + h_off), 0, __cce_simd::NORM);
            vcvt(vw_e, bw, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(vw_o, bw, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            for (uint32_t t = 0; t < sub_actual_m; ++t) {
                vector_bf16 bx, by_e, by_o, by;
                vector_f32 vx_e, vx_o, v_inv, vy_e, vy_o;
                vlds(v_inv, const_cast<__ubuf__ float*>(ub_inv_rms + t), 0, __cce_simd::BRC_B32);
                vlds(bx, const_cast<__ubuf__ bfloat16_t*>(ub_layer_in + t * kTileH + h_off), 0, __cce_simd::NORM);
                vcvt(vx_e, bx, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(vx_o, bx, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vmul(vy_e, vx_e, v_inv, mask_b32);
                vmul(vy_o, vx_o, v_inv, mask_b32);
                vmul(vy_e, vy_e, vw_e, mask_b32);
                vmul(vy_o, vy_o, vw_o, mask_b32);
                vcvt(by_e, vy_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(by_o, vy_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
                vsel(by, by_e, by_o, mask_b32);
                vsts(by, ub_y_norm + t * kTileH + h_off, 0, __cce_simd::NORM_B16, mask_b16);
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
    }
}

// Split 4 rows of FP32 fn [4, 4, 256] into two BF16 NZ buffers [64, 5, 16]
__simd_vf__ inline void vf_split_fn4_bf16_nz_256(
    __ubuf__ const float* ub_fn_f32,
    __ubuf__ bfloat16_t* ub_fn_tmp,
    __ubuf__ bfloat16_t* ub_fn0_nz,
    __ubuf__ bfloat16_t* ub_fn1_nz) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    constexpr int32_t kNzStoreCfg = static_cast<int32_t>(kFnNZMStride << 16);

    for (uint32_t o = 0; o < 4; ++o) {
        for (uint32_t r = 0; r < kNumRoutes; ++r) {
            const __ubuf__ float* src = ub_fn_f32 + (o * kNumRoutes + r) * kTileH;
            for (uint32_t half = 0; half < 2; ++half) {
                vector_f32 f0, f1, hi0_f, hi1_f, rem0, rem1;
                vector_bf16 b0_lo, b0_hi, b1_lo, b1_hi;
                vlds(f0, const_cast<__ubuf__ float*>(src + half * 128 + 0), 0, __cce_simd::NORM);
                vlds(f1, const_cast<__ubuf__ float*>(src + half * 128 + 64), 0, __cce_simd::NORM);

                vcvt(b0_lo, f0, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(b0_hi, f1, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(hi0_f, b0_lo, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(hi1_f, b0_hi, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vsub(rem0, f0, hi0_f, mask_b32);
                vsub(rem1, f1, hi1_f, mask_b32);
                vcvt(b1_lo, rem0, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(b1_hi, rem1, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                     __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);

                vsts(b0_lo, ub_fn_tmp + 0, 0, __cce_simd::PK_B32, mask_b32);
                vsts(b0_hi, ub_fn_tmp + 64, 0, __cce_simd::PK_B32, mask_b32);
                vsts(b1_lo, ub_fn_tmp + 128, 0, __cce_simd::PK_B32, mask_b32);
                vsts(b1_hi, ub_fn_tmp + 192, 0, __cce_simd::PK_B32, mask_b32);
                mem_bar(__cce_simd::VST_VLD);

                vector_bf16 v0_128, v1_128;
                vlds(v0_128, ub_fn_tmp + 0, 0, __cce_simd::NORM);
                vlds(v1_128, ub_fn_tmp + 128, 0, __cce_simd::NORM);
                const uint32_t frac_off = (r * 16 + half * 8) * kFnNZMStride * kFracK16 + o * kFracK16;
                vsstb(v0_128, ub_fn0_nz + frac_off, kNzStoreCfg, mask_b16);
                vsstb(v1_128, ub_fn1_nz + frac_off, kNzStoreCfg, mask_b16);
            }
        }
    }
}

#endif  // defined(__DAV_VEC__)

}  // namespace med_t_bf16_split_h

template <bool kEnableSoftClamp, bool kNormWIsFp32, uint32_t kTokPerBlk = 16, bool kStoreFP8 = false>
__global__ __mix__(1, 2) void fused_mhc_post_ihc_pre_med_t_bf16_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ bfloat16_t* gm_residual,
    __gm__ float* gm_post_mix,
    __gm__ float* gm_comb_mix,
    __gm__ float* gm_fn,
    __gm__ bfloat16_t* gm_fn0,
    __gm__ bfloat16_t* gm_fn1,
    __gm__ float* gm_hc_scale,
    __gm__ float* gm_hc_base,
    __gm__ uint8_t* gm_norm_weight,
    __gm__ bfloat16_t* gm_y,
    __gm__ bfloat16_t* gm_residual_mid,
    __gm__ float* gm_post_next,
    __gm__ float* gm_ws,
    __gm__ float8_e4m3_t* gm_y_fp8,
    __gm__ uint16_t* gm_y_sf,
    uint32_t shape_m,
    uint32_t shape_h,
    uint32_t n_h_splits,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit) {
    using namespace med_t_bf16_split_h;
    // Real tokens per block; Cube M / NZ / partial-buffer slots stay 16 (8 per AIV).
    // With kTokPerBlk=12 each AIV fills 6 of its 8 NZ rows and the remaining 2 stay zero.
    constexpr uint32_t kTokensPerBlock = kTokPerBlk;
    constexpr uint32_t kSubTokens = kTokPerBlk / kNumSubAIVs;
    const uint32_t block_idx = static_cast<uint32_t>(get_block_idx());
    const uint32_t num_m_blocks = (shape_m + kTokensPerBlock - 1) / kTokensPerBlock;
    const uint32_t m_blk = block_idx / n_h_splits;
    const uint32_t h_split = block_idx % n_h_splits;
    const uint32_t total_tiles = shape_h / kTileH;
    const uint32_t base_tiles = total_tiles / n_h_splits;
    const uint32_t rem_tiles = total_tiles % n_h_splits;
    const uint32_t h_tile_begin = h_split * base_tiles + ((h_split < rem_tiles) ? h_split : rem_tiles);
    const uint32_t local_tiles = base_tiles + ((h_split < rem_tiles) ? 1U : 0U);
    const uint32_t h_begin = h_tile_begin * kTileH;

#if defined(__DAV_CUBE__)
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};
    __cbuf__ bfloat16_t* l1_fn0[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset1)};
    __cbuf__ bfloat16_t* l1_fn1[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset1)};
    __ca__ bfloat16_t* l0a[2] = {(__ca__ bfloat16_t*)get_imm(0), (__ca__ bfloat16_t*)get_imm(kL0AStageBytes)};
    __cb__ bfloat16_t* l0b[4] = {(__cb__ bfloat16_t*)get_imm(0),
                                 (__cb__ bfloat16_t*)get_imm(kL0BStageBytes),
                                 (__cb__ bfloat16_t*)get_imm(2 * kL0BStageBytes),
                                 (__cb__ bfloat16_t*)get_imm(3 * kL0BStageBytes)};
    auto l0c = (__cc__ float*)get_imm(0);
    auto ub_mixes_raw_dst = (__ubuf__ float*)get_imm(kUbMixesRawOffset);

    // Zero all 4 L1 fn buffers (128 KB) so rows 8..15 stay 0
    constexpr uint64_t kFillFnCfg = uint64_t{1} | (uint64_t{(4 * kL1FnBytes) / 32} << 16);
    create_cbuf_matrix(l1_fn0[0], kFillFnCfg, uint32_t{0});
    pipe_barrier(PIPE_MTE2);
    // fn is pre-split to bf16 hi/lo (ws_fn0/ws_fn1); Cube MTE2 loads it GM -> L1 (NZ) directly.
    constexpr uint64_t kL1FnBatchBlocks = (kBlockN * kTileH * sizeof(bfloat16_t)) / 32;
    constexpr uint64_t kMte2FnNzPara =
        uint64_t{kNumRoutes} | (uint64_t{1} << 16) | (uint64_t{kBlockN} << 32) | (kL1FnBatchBlocks << 48);
    set_mte2_nz_para(kMte2FnNzPara);
    auto load_fn_mte2 = [&](uint32_t tile_h, uint32_t slot) __aicore__ {
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn0[slot], gm_fn0 + tile_h, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kTileH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn1[slot], gm_fn1 + tile_h, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kTileH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
    };

    constexpr uint32_t kNumKSteps = kTileK / kMadK;  // 4
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

    if (local_tiles > 0) {
        load_fn_mte2(h_begin, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }

    uint32_t global_k_step = 0;
    for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
        const uint32_t hb = h_step & 1;
        const uint32_t ready_flag = (hb == 0) ? kFlagL1Ready0 : kFlagL1Ready1;
        const uint32_t free_flag = (hb == 0) ? kFlagL1Free0 : kFlagL1Free1;
        const auto ev_fn = (hb == 0) ? EVENT_ID4 : EVENT_ID5;

        if (h_step + 1 < local_tiles) {
            const uint32_t next_hb = 1 - hb;
            const auto next_ev_fn = (next_hb == 0) ? EVENT_ID4 : EVENT_ID5;
            if (h_step + 1 >= 2) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_ev_fn);
            }
            load_fn_mte2(h_begin + (h_step + 1) * kTileH, next_hb);
            set_flag(PIPE_MTE2, PIPE_MTE1, next_ev_fn);
        }

        wait_intra_block(PIPE_MTE1, ready_flag);
        wait_intra_block(PIPE_MTE1, 16 | ready_flag);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);

        #pragma unroll
        for (uint32_t k_step = 0; k_step < kNumKSteps; ++k_step) {
            const uint32_t k_idx = k_step * kMadK;
            const uint32_t kb = global_k_step & 1;
            const auto ev_k = (kb == 0) ? EVENT_ID0 : EVENT_ID1;

            wait_flag(PIPE_M, PIPE_MTE1, ev_k);
            load_cbuf_to_ca(l0a[kb], l1_new_res[hb], 0, k_idx / kFracK16, kBlockM / 16, kMadK / kFracK16,
                            kBlockM / 16, kBlockM / 16, 0);
            load_cbuf_to_cb(l0b[kb * 2 + 0], l1_fn0[hb], 0, k_idx / kFracK16, kBlockN / 16, kMadK / kFracK16,
                            kBlockN / 16, kBlockN / 16, 0);
            load_cbuf_to_cb(l0b[kb * 2 + 1], l1_fn1[hb], 0, k_idx / kFracK16, kBlockN / 16, kMadK / kFracK16,
                            kBlockN / 16, kBlockN / 16, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev_k);
            wait_flag(PIPE_MTE1, PIPE_M, ev_k);
            mad(l0c, l0a[kb], l0b[kb * 2 + 0], kBlockM, kMadK, kBlockN, 0, true, false, global_k_step == 0);
            mad(l0c, l0a[kb], l0b[kb * 2 + 1], kBlockM, kMadK, kBlockN, 0, true, false, false);
            set_flag(PIPE_M, PIPE_MTE1, ev_k);
            ++global_k_step;
        }

        if (h_step + 2 < local_tiles) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);  // issued after the last l1_fn -> L0B load of this tile
            set_intra_block(PIPE_MTE1, free_flag);
            set_intra_block(PIPE_MTE1, 16 | free_flag);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

    set_loop3_para(uint64_t{1});
    copy_matrix_cc_to_ub(
        ub_mixes_raw_dst, l0c, 0, kNumHCOutputs, kBlockM, kNumHCOutputs, kBlockM,
        1, false, 0, 0, static_cast<QuantMode_t>(0), 0, false, true,
        static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
    set_intra_block(PIPE_FIX, kFlagMixesReady);
    set_intra_block(PIPE_FIX, 16 | kFlagMixesReady);

#elif defined(__DAV_VEC__)
    const uint32_t sub_idx = static_cast<uint32_t>(get_subblockid());
    const uint32_t sub_flag_hi = (sub_idx == 0) ? 0U : 16U;
    const uint32_t m_idx = m_blk * kTokensPerBlock;
    const uint32_t actual_m = (shape_m - m_idx < kTokensPerBlock) ? (shape_m - m_idx) : kTokensPerBlock;
    const uint32_t sub_m_offset = sub_idx * kSubBlockM;      // 8-row NZ / partial slot of this AIV (unchanged)
    const uint32_t sub_tok_offset = sub_idx * kSubTokens;    // first token of this AIV
    const uint32_t sub_m_idx = m_idx + sub_tok_offset;
    const uint32_t sub_actual_m =
        (actual_m > sub_tok_offset)
            ? (((actual_m - sub_tok_offset) < kSubTokens) ? (actual_m - sub_tok_offset) : kSubTokens)
            : 0;

    const uint32_t stride_h_bytes = shape_h * sizeof(bfloat16_t);
    constexpr uint32_t norm_w_elem_bytes = kNormWIsFp32 ? sizeof(float) : sizeof(bfloat16_t);

    auto ub_post_mix = (__ubuf__ float*)get_imm(kUbPostMixOffset);
    auto ub_comb_mix = (__ubuf__ float*)get_imm(kUbCombMixOffset);
    auto ub_mixes_raw = (__ubuf__ float*)get_imm(kUbMixesRawOffset);
    auto ub_mix_tmp = (__ubuf__ float*)get_imm(kUbMixTmpOffset);
    auto ub_post_tmp = (__ubuf__ float*)get_imm(kUbPostTmpOffset);
    auto ub_hc_sqr_sum = (__ubuf__ float*)get_imm(kUbHcSqrSumOffset);
    auto ub_rms_sqr_sum = (__ubuf__ float*)get_imm(kUbRmsSqrSumOffset);
    auto ub_inv_rms = (__ubuf__ float*)get_imm(kUbInvRmsOffset);
    auto ub_rms_inv = (__ubuf__ float*)get_imm(kUbRmsInvOffset);
    auto ub_scales = (__ubuf__ float*)get_imm(kUbScalesOffset);
    auto ub_bases = (__ubuf__ float*)get_imm(kUbBasesOffset);
    auto ub_partial_out = (__ubuf__ float*)get_imm(kUbPartialOutOffset);
    auto ub_partial_in = (__ubuf__ float*)get_imm(kUbPartialInOffset);
    auto ub_norm_w = (__ubuf__ uint8_t*)get_imm(kUbNormWOffset);

    __ubuf__ bfloat16_t* ub_x[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbX0Offset),
                                    (__ubuf__ bfloat16_t*)get_imm(kUbX0Offset + kUbXBytes)};
    __ubuf__ bfloat16_t* ub_nz[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset),
                                     (__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset + kUbNzBytes)};
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};
    __cbuf__ bfloat16_t* l1_fn0[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset1)};
    __cbuf__ bfloat16_t* l1_fn1[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset1)};

    auto gm_partial1 = gm_ws;
    auto gm_partial2 = gm_partial1 + static_cast<uint64_t>(num_m_blocks) * n_h_splits * kBlockM * 16;

    __gm__ bfloat16_t* gm_x_row = gm_x + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;
    __gm__ bfloat16_t* gm_res_row = gm_residual + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_begin;
    __gm__ bfloat16_t* gm_new_res_row = gm_residual_mid + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_begin;
    __gm__ bfloat16_t* gm_y_row = gm_y + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;

    // Issue critical-path MTE2 first
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(ub_post_mix, gm_post_mix + sub_m_idx * kNumRoutes, 0, 1,
                                 sub_actual_m * kNumRoutes * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_comb_mix, gm_comb_mix + sub_m_idx * kNumCombElems, 0, 1,
                                 sub_actual_m * kNumCombElems * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_x[0], gm_x_row, 0, sub_actual_m, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                 kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
        auto ub_res0 = (__ubuf__ bfloat16_t*)get_imm(kUbResBaseOffset);
        copy_gm_to_ubuf_align_v2(ub_res0, gm_res_row, 0, sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t),
                                 0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(ub_scales, gm_hc_scale, 0, 1, 2 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_bases, gm_hc_base, 0, 1, kNumHCOutputs * sizeof(float), 0, 0, false,
                                 kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight + static_cast<uint64_t>(h_begin) * norm_w_elem_bytes, 0, 1,
                                 local_tiles * kTileH * norm_w_elem_bytes, 0, 0, false, kL2LoadNormalLast, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }

    vf_zero_sqr_sum(ub_hc_sqr_sum);
    if (sub_actual_m < kSubBlockM) {
        vf_zero_nz_tail_bf16<kNZMStride>(ub_nz[0], ub_nz[1], sub_actual_m);
    }

    // ==================== STEP 1: Phase 1 + 2-Split BF16 Cube GEMM ====================
    for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
        const uint32_t h_idx = h_step * kTileH;
        const uint32_t hb = h_step & 1;
        const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
        const auto ev_nz_free = (hb == 0) ? EVENT_ID4 : EVENT_ID5;
        const uint32_t ready_flag = (hb == 0) ? kFlagL1Ready0 : kFlagL1Ready1;
        const uint32_t free_flag = (hb == 0) ? kFlagL1Free0 : kFlagL1Free1;
        auto ub_res_cur = (__ubuf__ bfloat16_t*)get_imm(kUbResBaseOffset + h_step * kUbResBytes);

        // Prefetch next tile's x & res (fn_f32 is single-buffered so loaded after vf_split_fn4)
        if (sub_actual_m > 0 && h_step + 1 < local_tiles) {
            const uint32_t next_hb = 1 - hb;
            const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
            if (h_step + 1 >= 2) {
                wait_flag(PIPE_V, PIPE_MTE2, next_ev);
            }
            copy_gm_to_ubuf_align_v2(ub_x[next_hb], gm_x_row + (h_step + 1) * kTileH, 0, sub_actual_m,
                                     kTileH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kTileH * sizeof(bfloat16_t));
            auto ub_res_next = (__ubuf__ bfloat16_t*)get_imm(kUbResBaseOffset + (h_step + 1) * kUbResBytes);
            copy_gm_to_ubuf_align_v2(ub_res_next, gm_res_row + (h_step + 1) * kTileH, 0,
                                     sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                     kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
            set_flag(PIPE_MTE2, PIPE_V, next_ev);
        }

        if (h_step == 0 || sub_actual_m > 0) {
            wait_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (h_step >= 2) {
            wait_flag(PIPE_MTE3, PIPE_V, ev_nz_free);
        }
        if (sub_actual_m > 0) {
            vf_mhc_post_and_pack_bf16_nz_256<kEnableSoftClamp, kNZMStride>(
                ub_x[hb], ub_res_cur, ub_post_mix, ub_comb_mix, ub_nz[hb],
                ub_hc_sqr_sum, sub_actual_m, h_step == 0, soft_clamp_limit);
            if (h_step + 2 < local_tiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);

        if (h_step >= 2) {
            wait_intra_block(PIPE_MTE3, free_flag);
        }
        copy_ubuf_to_cbuf(l1_new_res[hb] + sub_m_offset * kFracK16, ub_nz[hb], 0, kTileK / kFracK16,
                          kSubBlockM, 1, kSubBlockM);
        set_intra_block(PIPE_MTE3, sub_flag_hi | ready_flag);
        if (h_step + 2 < local_tiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev_nz_free);
        }

        if (sub_actual_m > 0 && h_step + 1 < local_tiles) {
            copy_ubuf_to_gm_align_v2(gm_new_res_row + h_idx, ub_res_cur, 0, sub_actual_m * kNumRoutes,
                                     kTileH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     kTileH * sizeof(bfloat16_t));
        }
    }

    wait_intra_block(PIPE_V, kFlagMixesReady);
    if (sub_actual_m > 0) {
        med_t_split_h::vf_pack_partial1_8(ub_mixes_raw, ub_hc_sqr_sum, ub_partial_out, sub_actual_m);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm_align_v2(
            gm_partial1 + ((static_cast<uint64_t>(m_blk) * n_h_splits + h_split) * kBlockM + sub_m_offset) * 16,
            ub_partial_out, 0, 1, sub_actual_m * 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
    }

    // Cross-Core Barrier #1
    constexpr uint64_t kSyncFlag0 = 0x1ULL | (0ULL << 8);
    ffts_cross_core_sync(PIPE_MTE3, kSyncFlag0);
    wait_flag_dev(PIPE_MTE2, 0);

    // ==================== STEP 2: Reduce Partial1 + Phase 2a + Phase 2b (100% IN UB!) ====================
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(
            ub_partial_in,
            gm_partial1 + (static_cast<uint64_t>(m_blk) * n_h_splits * kBlockM + sub_m_offset) * 16,
            0, n_h_splits, sub_actual_m * 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
            kBlockM * 16 * sizeof(float), kSubBlockM * 16 * sizeof(float));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        med_t_split_h::vf_reduce_partial1_8(ub_partial_in, ub_mixes_raw, ub_hc_sqr_sum, n_h_splits, sub_actual_m);
        vf_compute_inv_rms(ub_hc_sqr_sum, ub_inv_rms, shape_h, rms_eps);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        vf_compute_mixes(ub_mixes_raw, ub_inv_rms, ub_scales, ub_bases, ub_mix_tmp, ub_post_tmp,
                         sub_actual_m, hc_eps, hc_post_mult_value);

        if (h_split == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_v2(gm_post_next + static_cast<uint64_t>(sub_m_idx) * kNumRoutes,
                                     ub_post_tmp, 0, sub_actual_m, kNumRoutes * sizeof(float),
                                     kL2StoreNotAllocClean, kNumRoutes * sizeof(float), kNumHCOutputs * sizeof(float));
        }

        vf_zero_sqr_sum(ub_rms_sqr_sum);
        vf_pre_apply_mix_all_tiles_256(ub_mix_tmp, ub_rms_sqr_sum, local_tiles, sub_actual_m);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm_align_v2(
            gm_partial2 + ((static_cast<uint64_t>(m_blk) * n_h_splits + h_split) * 2 + sub_idx) * 16,
            ub_rms_sqr_sum, 0, 1, 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
    }

    // Cross-Core Barrier #2 (NO Barrier #3 needed thanks to separate gm_ws!)
    constexpr uint64_t kSyncFlag1 = 0x1ULL | (1ULL << 8);
    ffts_cross_core_sync(PIPE_MTE3, kSyncFlag1);
    wait_flag_dev(PIPE_MTE2, 1);

    // ==================== STEP 3: Reduce Partial2 + Phase 2c + Phase 2d (100% IN UB!) ====================
    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(
            ub_partial_in,
            gm_partial2 + (static_cast<uint64_t>(m_blk) * n_h_splits * 2 + sub_idx) * 16,
            0, n_h_splits, 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
            2 * 16 * sizeof(float), 16 * sizeof(float));
        const uint32_t defer_start = (local_tiles > 1U) ? (local_tiles - 1U) : 0U;
        for (uint32_t h_step = defer_start; h_step < local_tiles; ++h_step) {
            auto ub_res_cur = (__ubuf__ bfloat16_t*)get_imm(kUbResBaseOffset + h_step * kUbResBytes);
            copy_ubuf_to_gm_align_v2(gm_new_res_row + h_step * kTileH, ub_res_cur, 0,
                                     sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t),
                                     kL2StoreNotAllocClean, stride_h_bytes, kTileH * sizeof(bfloat16_t));
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        med_t_split_h::vf_reduce_partial2_8(ub_partial_in, ub_rms_sqr_sum, n_h_splits);
        vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
        constexpr uint32_t kUbFp8TileBytes = kSubBlockM * kTileH * sizeof(float8_e4m3_t);
        constexpr uint32_t kUbSfAllOffset = kUbX0Offset + kMaxLocalTiles * kUbFp8TileBytes;
        auto ub_sf_all = reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbSfAllOffset));
        __gm__ float8_e4m3_t* gm_y_fp8_row = gm_y_fp8 + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;
        __gm__ uint16_t* gm_y_sf_row = gm_y_sf + static_cast<uint64_t>(sub_m_idx) * (shape_h / 64) + (h_begin / 64);
        for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
            const auto ev_s3 = ((h_step & 1) == 0) ? EVENT_ID5 : EVENT_ID6;
            auto ub_li_cur = (__ubuf__ bfloat16_t*)get_imm(kUbLiBaseOffset + h_step * kUbXBytes);
            auto ub_fp8_cur =
                reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbX0Offset + h_step * kUbFp8TileBytes));
            const __ubuf__ uint8_t* w_ptr = ub_norm_w + static_cast<uint64_t>(h_step * kTileH) * norm_w_elem_bytes;
            vf_apply_rmsnorm_quant_256_fast<kNormWIsFp32, kStoreFP8, true, 128>(
                ub_li_cur, w_ptr, ub_rms_inv, ub_li_cur, ub_fp8_cur, ub_sf_all, sub_actual_m, h_step * 4);
            set_flag(PIPE_V, PIPE_MTE3, ev_s3);
            wait_flag(PIPE_V, PIPE_MTE3, ev_s3);
            copy_ubuf_to_gm_align_v2(gm_y_row + h_step * kTileH, ub_li_cur, 0, sub_actual_m,
                                     kTileH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     kTileH * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8_row + h_step * kTileH, ub_fp8_cur, 0, sub_actual_m,
                    kTileH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), kTileH * sizeof(float8_e4m3_t));
            }
        }
        if constexpr (kStoreFP8) {
            copy_ubuf_to_gm_align_v2(
                gm_y_sf_row, ub_sf_all, 0, sub_actual_m,
                local_tiles * 4 * sizeof(uint16_t), kL2StoreNotAllocClean,
                (shape_h / 64) * sizeof(uint16_t), 128 * sizeof(uint16_t));
        }
    }
#endif
}

// ============================================================================
// Path 0c-opt: Single-Kernel Streaming Medium-T BF16 Cube (129 <= T <= 512)
//   - 2-Split BF16 Ozaki Prenorm GEMM on Cube (replaces FP32 Cube MAD)
//   - kTokPerBlk in {16, 12} -> T=192 hits 32/32 cores (16x2) vs 24/32 cores!
//   - Uses persistent gm_ws for partial1/partial2 -> ZERO Barrier #3!
// ============================================================================
namespace med_t_stream_bf16 {

constexpr uint32_t kBlockM = 16;
constexpr uint32_t kSubBlockM = kBlockM / kNumSubAIVs;  // 8
constexpr uint32_t kTileH = 256;
constexpr uint32_t kTileK = kNumRoutes * kTileH;        // 1024
constexpr uint32_t kMadK = 256;
constexpr uint32_t kFracK16 = 16;
constexpr uint32_t kNZMStride = kSubBlockM + 1;         // 9
constexpr uint32_t kMaxLocalTiles = 28;

constexpr uint32_t kFlagL1NewResReady0 = 4;
constexpr uint32_t kFlagL1NewResReady1 = 5;
constexpr uint32_t kFlagL1NewResFree0 = 6;
constexpr uint32_t kFlagL1NewResFree1 = 7;
constexpr uint32_t kFlagMixesReady = 8;

// L1 (192 KB <= 512 KB): 2 * 32 KB new_res_bf16 + 2 * 32 KB fn0_bf16 + 2 * 32 KB fn1_bf16
constexpr uint32_t kL1NewResBytes = kBlockM * kTileK * sizeof(bfloat16_t);  // 32,768 B
constexpr uint32_t kL1NewResOffset0 = 0;
constexpr uint32_t kL1NewResOffset1 = kL1NewResBytes;
constexpr uint32_t kL1FnBytes = kBlockN * kTileK * sizeof(bfloat16_t);      // 32,768 B
constexpr uint32_t kL1Fn0Offset0 = 2 * kL1NewResBytes;                      // 65,536 B
constexpr uint32_t kL1Fn0Offset1 = kL1Fn0Offset0 + kL1FnBytes;              // 98,304 B
constexpr uint32_t kL1Fn1Offset0 = kL1Fn0Offset1 + kL1FnBytes;              // 131,072 B
constexpr uint32_t kL1Fn1Offset1 = kL1Fn1Offset0 + kL1FnBytes;              // 163,840 B

constexpr uint32_t kL0AStageBytes = kBlockM * kMadK * sizeof(bfloat16_t);   // 8,192 B
constexpr uint32_t kL0BStageBytes = kBlockN * kMadK * sizeof(bfloat16_t);   // 8,192 B

// UB Zone A: Persistent state (38,400 B)
constexpr uint32_t kUbPostMixOffset = 0;                               // 256 B
constexpr uint32_t kUbCombMixOffset = kUbPostMixOffset + 256;          // 512 B
constexpr uint32_t kUbMixesRawOffset = kUbCombMixOffset + 512;         // 256 B
constexpr uint32_t kUbMixTmpOffset = kUbMixesRawOffset + 256;          // 256 B
constexpr uint32_t kUbPostTmpOffset = kUbMixTmpOffset + 256;           // 256 B
constexpr uint32_t kUbHcSqrSumOffset = kUbPostTmpOffset + 256;         // 256 B
constexpr uint32_t kUbRmsSqrSumOffset = kUbHcSqrSumOffset + 256;       // 256 B
constexpr uint32_t kUbInvRmsOffset = kUbRmsSqrSumOffset + 256;         // 256 B
constexpr uint32_t kUbRmsInvOffset = kUbInvRmsOffset + 256;            // 256 B
constexpr uint32_t kUbScalesOffset = kUbRmsInvOffset + 256;            // 256 B
constexpr uint32_t kUbBasesOffset = kUbScalesOffset + 256;             // 256 B
constexpr uint32_t kUbPartialOutOffset = kUbBasesOffset + 256;         // 512 B
constexpr uint32_t kUbPartialInOffset = kUbPartialOutOffset + 512;     // 2,048 B
constexpr uint32_t kUbNormWOffset = kUbPartialInOffset + 2048;         // 32,768 B (H <= 8192)
constexpr uint32_t kUbScratchBase = kUbNormWOffset + kMaxCachedNormWBytes;  // 38,400 B

constexpr uint32_t kUbXBytes = kSubBlockM * kTileH * 2;                // 4,096 B
constexpr uint32_t kUbResBytes = kSubBlockM * kNumRoutes * kTileH * 2; // 16,384 B
constexpr uint32_t kUbNzBytes = (kTileK / kFracK16) * kNZMStride * kFracK16 * 2;  // 18,432 B

// UB Zone B1 (Step 1): 38,400 + 8,192 + 32,768 + 36,864 = 116,224 B <= 253,952 B
constexpr uint32_t kUbX0Offset = kUbScratchBase;
constexpr uint32_t kUbRes0Offset = kUbX0Offset + 2 * kUbXBytes;
constexpr uint32_t kUbNz0Offset = kUbRes0Offset + 2 * kUbResBytes;

// UB Zone B2 (Step 2 & 3): 38,400 + 32,768 + 114,688 = 185,856 B <= 253,952 B
constexpr uint32_t kUbP2Res0Offset = kUbScratchBase;
constexpr uint32_t kUbLiCacheBaseOffset = kUbP2Res0Offset + 2 * kUbResBytes;

// Step 3 reuses dead kUbP2Res0Offset (32 KB) for 4-stage FP8 ring (8 KB) + coalesced SF (2 KB).
constexpr uint32_t kUbFp8StageBytes = kSubBlockM * kTileH * sizeof(uint8_t);  // 2,048 B
constexpr uint32_t kUbFp8BaseOffset = kUbP2Res0Offset;                        // 4 * 2,048 = 8,192 B
constexpr uint32_t kUbSfAllOffset = kUbFp8BaseOffset + 4 * kUbFp8StageBytes;  // 2,048 B (8 x 128 u16)

#if defined(__DAV_VEC__)

// 128-wide single-tile pre_apply_mix (matching vf_pre_apply_mix_all_tiles_256 throughput)
__simd_vf__ inline void vf_pre_apply_mix_256_fast(
    __ubuf__ const bfloat16_t* ub_res,
    __ubuf__ const float* ub_mix_tmp,
    __ubuf__ bfloat16_t* ub_li,
    __ubuf__ float* ub_rms_sqr_sum,
    uint32_t sub_actual_m,
    bool is_first_h) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    for (uint32_t t = 0; t < sub_actual_m; ++t) {
        vector_f32 sq_acc;
        vbr(sq_acc, 0.0f);

        vector_f32 v_pre0, v_pre1, v_pre2, v_pre3;
        vlds(v_pre0, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 0), 0, __cce_simd::BRC_B32);
        vlds(v_pre1, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 1), 0, __cce_simd::BRC_B32);
        vlds(v_pre2, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 2), 0, __cce_simd::BRC_B32);
        vlds(v_pre3, const_cast<__ubuf__ float*>(ub_mix_tmp + t * kNumHCOutputs + 3), 0, __cce_simd::BRC_B32);

        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t h_off = half * 128;
            vector_bf16 br0, br1, br2, br3, by_e, by_o, by;
            vector_f32 r0_e, r0_o, r1_e, r1_o, r2_e, r2_o, r3_e, r3_o, acc_e, acc_o, vf_e, vf_o;

            vlds(br0, const_cast<__ubuf__ bfloat16_t*>(ub_res + (t * kNumRoutes + 0) * kTileH + h_off), 0,
                 __cce_simd::NORM);
            vcvt(r0_e, br0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r0_o, br0, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br1, const_cast<__ubuf__ bfloat16_t*>(ub_res + (t * kNumRoutes + 1) * kTileH + h_off), 0,
                 __cce_simd::NORM);
            vcvt(r1_e, br1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r1_o, br1, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br2, const_cast<__ubuf__ bfloat16_t*>(ub_res + (t * kNumRoutes + 2) * kTileH + h_off), 0,
                 __cce_simd::NORM);
            vcvt(r2_e, br2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r2_o, br2, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vlds(br3, const_cast<__ubuf__ bfloat16_t*>(ub_res + (t * kNumRoutes + 3) * kTileH + h_off), 0,
                 __cce_simd::NORM);
            vcvt(r3_e, br3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(r3_o, br3, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);

            vmul(acc_e, v_pre0, r0_e, mask_b32);
            vmul(acc_o, v_pre0, r0_o, mask_b32);
            vmula(acc_e, v_pre1, r1_e, mask_b32);
            vmula(acc_o, v_pre1, r1_o, mask_b32);
            vmula(acc_e, v_pre2, r2_e, mask_b32);
            vmula(acc_o, v_pre2, r2_o, mask_b32);
            vmula(acc_e, v_pre3, r3_e, mask_b32);
            vmula(acc_o, v_pre3, r3_o, mask_b32);

            vcvt(by_e, acc_e, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(by_o, acc_o, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
                 __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
            vsel(by, by_e, by_o, mask_b32);
            vsts(by, ub_li + t * kTileH + h_off, 0, __cce_simd::NORM_B16, mask_b16);

            vcvt(vf_e, by_e, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
            vcvt(vf_o, by_o, mask_b16, __cce_simd::PART_ODD, __cce_simd::MODE_ZEROING);
            vmula(sq_acc, vf_e, vf_e, mask_b32);
            vmula(sq_acc, vf_o, vf_o, mask_b32);
        }

        vector_f32 sq_red, sq_prev;
        vcadd(sq_red, sq_acc, mask_b32);
        if (!is_first_h) {
            vlds(sq_prev, ub_rms_sqr_sum + t, 0, __cce_simd::BRC_B32);
            vadd(sq_red, sq_red, sq_prev, mask_b32);
        }
        vsts(sq_red, ub_rms_sqr_sum + t, 0, __cce_simd::ONEPT_B32, mask_b32);
    }
}

#endif  // defined(__DAV_VEC__)

}  // namespace med_t_stream_bf16

template <bool kEnableSoftClamp, bool kNormWIsFp32, uint32_t kTokPerBlk = 16, bool kStoreFP8 = false>
__global__ __mix__(1, 2) void fused_mhc_post_ihc_pre_med_t_stream_bf16_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ bfloat16_t* gm_residual,
    __gm__ float* gm_post_mix,
    __gm__ float* gm_comb_mix,
    __gm__ float* gm_fn,
    __gm__ bfloat16_t* gm_fn0,
    __gm__ bfloat16_t* gm_fn1,
    __gm__ float* gm_hc_scale,
    __gm__ float* gm_hc_base,
    __gm__ uint8_t* gm_norm_weight,
    __gm__ bfloat16_t* gm_y,
    __gm__ bfloat16_t* gm_residual_mid,
    __gm__ float* gm_post_next,
    __gm__ float* gm_ws,
    __gm__ float8_e4m3_t* gm_y_fp8,
    __gm__ uint16_t* gm_y_sf,
    uint32_t shape_m,
    uint32_t shape_h,
    uint32_t n_h_splits,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit) {
    using namespace med_t_stream_bf16;
    constexpr uint32_t kTokensPerBlock = kTokPerBlk;
    constexpr uint32_t kSubTokens = kTokPerBlk / kNumSubAIVs;
    const uint32_t block_idx = static_cast<uint32_t>(get_block_idx());
    const uint32_t num_m_blocks = (shape_m + kTokensPerBlock - 1) / kTokensPerBlock;
    const uint32_t m_blk = block_idx / n_h_splits;
    const uint32_t h_split = block_idx % n_h_splits;
    const uint32_t total_tiles = shape_h / kTileH;
    const uint32_t base_tiles = total_tiles / n_h_splits;
    const uint32_t rem_tiles = total_tiles % n_h_splits;
    const uint32_t h_tile_begin = h_split * base_tiles + ((h_split < rem_tiles) ? h_split : rem_tiles);
    const uint32_t local_tiles = base_tiles + ((h_split < rem_tiles) ? 1U : 0U);
    const uint32_t h_begin = h_tile_begin * kTileH;

#if defined(__DAV_CUBE__)
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};
    __cbuf__ bfloat16_t* l1_fn0[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset1)};
    __cbuf__ bfloat16_t* l1_fn1[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset1)};
    __ca__ bfloat16_t* l0a[2] = {(__ca__ bfloat16_t*)get_imm(0), (__ca__ bfloat16_t*)get_imm(kL0AStageBytes)};
    __cb__ bfloat16_t* l0b[4] = {(__cb__ bfloat16_t*)get_imm(0),
                                 (__cb__ bfloat16_t*)get_imm(kL0BStageBytes),
                                 (__cb__ bfloat16_t*)get_imm(2 * kL0BStageBytes),
                                 (__cb__ bfloat16_t*)get_imm(3 * kL0BStageBytes)};
    auto l0c = (__cc__ float*)get_imm(0);
    auto ub_mixes_raw_dst = (__ubuf__ float*)get_imm(kUbMixesRawOffset);

    constexpr uint64_t kFillFnCfg = uint64_t{1} | (uint64_t{(4 * kL1FnBytes) / 32} << 16);
    create_cbuf_matrix(l1_fn0[0], kFillFnCfg, uint32_t{0});
    pipe_barrier(PIPE_MTE2);

    constexpr uint64_t kL1FnBatchBlocks = (kBlockN * kTileH * sizeof(bfloat16_t)) / 32;
    constexpr uint64_t kMte2FnNzPara =
        uint64_t{kNumRoutes} | (uint64_t{1} << 16) | (uint64_t{kBlockN} << 32) | (kL1FnBatchBlocks << 48);
    set_mte2_nz_para(kMte2FnNzPara);
    auto load_fn_mte2 = [&](uint32_t tile_h, uint32_t slot) __aicore__ {
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn0[slot], gm_fn0 + tile_h, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kTileH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn1[slot], gm_fn1 + tile_h, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kTileH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
    };

    constexpr uint32_t kNumKSteps = kTileK / kMadK;  // 4
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

    if (local_tiles > 0) {
        load_fn_mte2(h_begin, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }

    uint32_t global_k_step = 0;
    for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
        const uint32_t hb = h_step & 1;
        const uint32_t ready_flag = (hb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
        const uint32_t free_flag = (hb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;
        const auto ev_fn = (hb == 0) ? EVENT_ID4 : EVENT_ID5;

        if (h_step + 1 < local_tiles) {
            const uint32_t next_hb = 1 - hb;
            const auto next_ev_fn = (next_hb == 0) ? EVENT_ID4 : EVENT_ID5;
            if (h_step + 1 >= 2) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_ev_fn);
            }
            load_fn_mte2(h_begin + (h_step + 1) * kTileH, next_hb);
            set_flag(PIPE_MTE2, PIPE_MTE1, next_ev_fn);
        }

        wait_intra_block(PIPE_MTE1, ready_flag);
        wait_intra_block(PIPE_MTE1, 16 | ready_flag);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);

        #pragma unroll
        for (uint32_t k_step = 0; k_step < kNumKSteps; ++k_step) {
            const uint32_t k_idx = k_step * kMadK;
            const uint32_t kb = global_k_step & 1;
            const auto ev_k = (kb == 0) ? EVENT_ID0 : EVENT_ID1;

            wait_flag(PIPE_M, PIPE_MTE1, ev_k);
            load_cbuf_to_ca(l0a[kb], l1_new_res[hb], 0, k_idx / kFracK16, kBlockM / 16, kMadK / kFracK16,
                            kBlockM / 16, kBlockM / 16, 0);
            load_cbuf_to_cb(l0b[kb * 2 + 0], l1_fn0[hb], 0, k_idx / kFracK16, kBlockN / 16, kMadK / kFracK16,
                            kBlockN / 16, kBlockN / 16, 0);
            load_cbuf_to_cb(l0b[kb * 2 + 1], l1_fn1[hb], 0, k_idx / kFracK16, kBlockN / 16, kMadK / kFracK16,
                            kBlockN / 16, kBlockN / 16, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev_k);
            wait_flag(PIPE_MTE1, PIPE_M, ev_k);
            mad(l0c, l0a[kb], l0b[kb * 2 + 0], kBlockM, kMadK, kBlockN, 0, true, false, global_k_step == 0);
            mad(l0c, l0a[kb], l0b[kb * 2 + 1], kBlockM, kMadK, kBlockN, 0, true, false, false);
            set_flag(PIPE_M, PIPE_MTE1, ev_k);
            ++global_k_step;
        }

        if (h_step + 2 < local_tiles) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);
            set_intra_block(PIPE_MTE1, free_flag);
            set_intra_block(PIPE_MTE1, 16 | free_flag);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

    set_loop3_para(uint64_t{1});
    copy_matrix_cc_to_ub(
        ub_mixes_raw_dst, l0c, 0, kNumHCOutputs, kBlockM, kNumHCOutputs, kBlockM,
        1, false, 0, 0, static_cast<QuantMode_t>(0), 0, false, true,
        static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
    set_intra_block(PIPE_FIX, kFlagMixesReady);
    set_intra_block(PIPE_FIX, 16 | kFlagMixesReady);

#elif defined(__DAV_VEC__)
    const uint32_t sub_idx = static_cast<uint32_t>(get_subblockid());
    const uint32_t sub_flag_hi = (sub_idx == 0) ? 0U : 16U;
    const uint32_t m_idx = m_blk * kTokensPerBlock;
    const uint32_t actual_m = (shape_m - m_idx < kTokensPerBlock) ? (shape_m - m_idx) : kTokensPerBlock;
    const uint32_t sub_m_offset = sub_idx * kSubBlockM;
    const uint32_t sub_tok_offset = sub_idx * kSubTokens;
    const uint32_t sub_m_idx = m_idx + sub_tok_offset;
    const uint32_t sub_actual_m =
        (actual_m > sub_tok_offset)
            ? (((actual_m - sub_tok_offset) < kSubTokens) ? (actual_m - sub_tok_offset) : kSubTokens)
            : 0;

    const uint32_t stride_h_bytes = shape_h * sizeof(bfloat16_t);
    constexpr uint32_t norm_w_elem_bytes = kNormWIsFp32 ? sizeof(float) : sizeof(bfloat16_t);

    auto ub_post_mix = (__ubuf__ float*)get_imm(kUbPostMixOffset);
    auto ub_comb_mix = (__ubuf__ float*)get_imm(kUbCombMixOffset);
    auto ub_mixes_raw = (__ubuf__ float*)get_imm(kUbMixesRawOffset);
    auto ub_mix_tmp = (__ubuf__ float*)get_imm(kUbMixTmpOffset);
    auto ub_post_tmp = (__ubuf__ float*)get_imm(kUbPostTmpOffset);
    auto ub_hc_sqr_sum = (__ubuf__ float*)get_imm(kUbHcSqrSumOffset);
    auto ub_rms_sqr_sum = (__ubuf__ float*)get_imm(kUbRmsSqrSumOffset);
    auto ub_inv_rms = (__ubuf__ float*)get_imm(kUbInvRmsOffset);
    auto ub_rms_inv = (__ubuf__ float*)get_imm(kUbRmsInvOffset);
    auto ub_scales = (__ubuf__ float*)get_imm(kUbScalesOffset);
    auto ub_bases = (__ubuf__ float*)get_imm(kUbBasesOffset);
    auto ub_partial_out = (__ubuf__ float*)get_imm(kUbPartialOutOffset);
    auto ub_partial_in = (__ubuf__ float*)get_imm(kUbPartialInOffset);
    auto ub_norm_w = (__ubuf__ uint8_t*)get_imm(kUbNormWOffset);

    __ubuf__ bfloat16_t* ub_x[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbX0Offset),
                                    (__ubuf__ bfloat16_t*)get_imm(kUbX0Offset + kUbXBytes)};
    __ubuf__ bfloat16_t* ub_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbRes0Offset),
                                      (__ubuf__ bfloat16_t*)get_imm(kUbRes0Offset + kUbResBytes)};
    __ubuf__ bfloat16_t* ub_nz[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset),
                                     (__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset + kUbNzBytes)};
    __ubuf__ bfloat16_t* ub_p2_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2Res0Offset),
                                         (__ubuf__ bfloat16_t*)get_imm(kUbP2Res0Offset + kUbResBytes)};
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};

    auto gm_partial1 = gm_ws;
    auto gm_partial2 = gm_partial1 + static_cast<uint64_t>(num_m_blocks) * n_h_splits * kBlockM * 16;

    __gm__ bfloat16_t* gm_x_row = gm_x + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;
    __gm__ bfloat16_t* gm_res_row = gm_residual + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_begin;
    __gm__ bfloat16_t* gm_new_res_row = gm_residual_mid + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h + h_begin;
    __gm__ bfloat16_t* gm_y_row = gm_y + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;

    if (sub_actual_m > 0) {
        copy_gm_to_ubuf_align_v2(ub_post_mix, gm_post_mix + sub_m_idx * kNumRoutes, 0, 1,
                                 sub_actual_m * kNumRoutes * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_comb_mix, gm_comb_mix + sub_m_idx * kNumCombElems, 0, 1,
                                 sub_actual_m * kNumCombElems * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_x[0], gm_x_row, 0, sub_actual_m, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                 kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
        copy_gm_to_ubuf_align_v2(ub_res[0], gm_res_row, 0, sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t),
                                 0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf_align_v2(ub_scales, gm_hc_scale, 0, 1, 2 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_bases, gm_hc_base, 0, 1, kNumHCOutputs * sizeof(float), 0, 0, false,
                                 kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight + static_cast<uint64_t>(h_begin) * norm_w_elem_bytes, 0, 1,
                                 local_tiles * kTileH * norm_w_elem_bytes, 0, 0, false, kL2LoadNormalLast, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }

    vf_zero_sqr_sum(ub_hc_sqr_sum);
    if (sub_actual_m < kSubBlockM) {
        med_t_bf16_split_h::vf_zero_nz_tail_bf16<kNZMStride>(ub_nz[0], ub_nz[1], sub_actual_m);
        if (sub_actual_m == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        }
    }

    // ==================== STEP 1: Phase 1 + 2-Split BF16 Cube GEMM ====================
    for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
        const uint32_t h_idx = h_step * kTileH;
        const uint32_t hb = h_step & 1;
        const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
        const auto ev_nz_free = (hb == 0) ? EVENT_ID4 : EVENT_ID5;
        const uint32_t ready_flag = (hb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
        const uint32_t free_flag = (hb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;

        if (sub_actual_m > 0) {
            if (h_step + 1 < local_tiles) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_x[next_hb], gm_x_row + (h_step + 1) * kTileH, 0, sub_actual_m,
                                         kTileH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                         stride_h_bytes, kTileH * sizeof(bfloat16_t));
                copy_gm_to_ubuf_align_v2(ub_res[next_hb], gm_res_row + (h_step + 1) * kTileH, 0,
                                         sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                         kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev_nz_free);
            }
            med_t_bf16_split_h::vf_mhc_post_and_pack_bf16_nz_256<kEnableSoftClamp, kNZMStride>(
                ub_x[hb], ub_res[hb], ub_post_mix, ub_comb_mix, ub_nz[hb],
                ub_hc_sqr_sum, sub_actual_m, h_step == 0, soft_clamp_limit);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
        }

        if (h_step >= 2) {
            wait_intra_block(PIPE_MTE3, free_flag);
        }
        copy_ubuf_to_cbuf(l1_new_res[hb] + sub_m_offset * kFracK16, ub_nz[hb], 0, kTileK / kFracK16,
                          kSubBlockM, 1, kSubBlockM);
        set_intra_block(PIPE_MTE3, sub_flag_hi | ready_flag);
        if (sub_actual_m > 0 && h_step + 2 < local_tiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev_nz_free);
        }

        if (sub_actual_m > 0) {
            copy_ubuf_to_gm_align_v2(gm_new_res_row + h_idx, ub_res[hb], 0, sub_actual_m * kNumRoutes,
                                     kTileH * sizeof(bfloat16_t), kL2StoreNormalLast, stride_h_bytes,
                                     kTileH * sizeof(bfloat16_t));
            if (h_step + 2 < local_tiles) {
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
        }
    }

    wait_intra_block(PIPE_V, kFlagMixesReady);

    if (n_h_splits > 1U) {
        if (sub_actual_m > 0) {
            med_t_split_h::vf_pack_partial1_8(ub_mixes_raw, ub_hc_sqr_sum, ub_partial_out, sub_actual_m);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm_align_v2(
                gm_partial1 + ((static_cast<uint64_t>(m_blk) * n_h_splits + h_split) * kBlockM + sub_m_offset) * 16,
                ub_partial_out, 0, 1, sub_actual_m * 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
        }
        constexpr uint64_t kSyncFlag0 = 0x1ULL | (0ULL << 8);
        ffts_cross_core_sync(PIPE_MTE3, kSyncFlag0);
        wait_flag_dev(PIPE_MTE2, 0);
    } else if (sub_actual_m > 0) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }

    // ==================== STEP 2: Phase 2a + Stream residual_mid (L2) -> ub_li_cache ====================
    if (sub_actual_m > 0) {
        if (n_h_splits > 1U) {
            copy_gm_to_ubuf_align_v2(
                ub_partial_in,
                gm_partial1 + (static_cast<uint64_t>(m_blk) * n_h_splits * kBlockM + sub_m_offset) * 16,
                0, n_h_splits, sub_actual_m * 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
                kBlockM * 16 * sizeof(float), kSubBlockM * 16 * sizeof(float));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            copy_gm_to_ubuf_align_v2(ub_p2_res[0], gm_new_res_row, 0, sub_actual_m * kNumRoutes,
                                     kTileH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kTileH * sizeof(bfloat16_t));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            med_t_split_h::vf_reduce_partial1_8(ub_partial_in, ub_mixes_raw, ub_hc_sqr_sum, n_h_splits, sub_actual_m);
        } else {
            copy_gm_to_ubuf_align_v2(ub_p2_res[0], gm_new_res_row, 0, sub_actual_m * kNumRoutes,
                                     kTileH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kTileH * sizeof(bfloat16_t));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        vf_compute_inv_rms(ub_hc_sqr_sum, ub_inv_rms, shape_h, rms_eps);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        vf_compute_mixes(ub_mixes_raw, ub_inv_rms, ub_scales, ub_bases, ub_mix_tmp, ub_post_tmp,
                         sub_actual_m, hc_eps, hc_post_mult_value);

        if (h_split == 0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm_align_v2(gm_post_next + static_cast<uint64_t>(sub_m_idx) * kNumRoutes,
                                     ub_post_tmp, 0, sub_actual_m, kNumRoutes * sizeof(float),
                                     kL2StoreNotAllocClean, kNumRoutes * sizeof(float), kNumHCOutputs * sizeof(float));
        }

        vf_zero_sqr_sum(ub_rms_sqr_sum);
        for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
            if (h_step + 1 < local_tiles) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_p2_res[next_hb], gm_new_res_row + (h_step + 1) * kTileH, 0,
                                         sub_actual_m * kNumRoutes, kTileH * sizeof(bfloat16_t), 0, 0, false,
                                         kL2LoadNotAllocKeep, stride_h_bytes, kTileH * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            auto ub_li_cur = (__ubuf__ bfloat16_t*)get_imm(kUbLiCacheBaseOffset + h_step * kUbXBytes);
            vf_pre_apply_mix_256_fast(ub_p2_res[hb], ub_mix_tmp, ub_li_cur, ub_rms_sqr_sum, sub_actual_m, h_step == 0);
            if (h_step + 2 < local_tiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
        }

        if (n_h_splits > 1U) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            copy_ubuf_to_gm_align_v2(
                gm_partial2 + ((static_cast<uint64_t>(m_blk) * n_h_splits + h_split) * 2 + sub_idx) * 16,
                ub_rms_sqr_sum, 0, 1, 16 * sizeof(float), kL2StoreNormalLast, 0, 0);
        }
    }

    if (n_h_splits > 1U) {
        constexpr uint64_t kSyncFlag1 = 0x1ULL | (1ULL << 8);
        ffts_cross_core_sync(PIPE_MTE3, kSyncFlag1);
        wait_flag_dev(PIPE_MTE2, 1);

        if (sub_actual_m > 0) {
            copy_gm_to_ubuf_align_v2(
                ub_partial_in,
                gm_partial2 + (static_cast<uint64_t>(m_blk) * n_h_splits * 2 + sub_idx) * 16,
                0, n_h_splits, 16 * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep,
                2 * 16 * sizeof(float), 16 * sizeof(float));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
    }

    // ==================== STEP 3: Phase 2c + Phase 2d (+ MXFP8 Quant) ====================
    if (sub_actual_m > 0) {
        if (n_h_splits > 1U) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            med_t_split_h::vf_reduce_partial2_8(ub_partial_in, ub_rms_sqr_sum, n_h_splits);
        }
        vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
        auto ub_sf_all = reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbSfAllOffset));
        __gm__ float8_e4m3_t* gm_y_fp8_row = gm_y_fp8 + static_cast<uint64_t>(sub_m_idx) * shape_h + h_begin;
        __gm__ uint16_t* gm_y_sf_row = gm_y_sf + static_cast<uint64_t>(sub_m_idx) * (shape_h / 64) + (h_begin / 64);

        for (uint32_t h_step = 0; h_step < local_tiles; ++h_step) {
            const uint32_t slot = h_step & 3;
            const auto ev_s3 = (slot == 0) ? EVENT_ID4 : (slot == 1) ? EVENT_ID5 : (slot == 2) ? EVENT_ID6 : EVENT_ID7;
            auto ub_li_cur = (__ubuf__ bfloat16_t*)get_imm(kUbLiCacheBaseOffset + h_step * kUbXBytes);
            auto ub_fp8_cur =
                reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbFp8BaseOffset + slot * kUbFp8StageBytes));
            const __ubuf__ uint8_t* w_ptr = ub_norm_w + static_cast<uint64_t>(h_step * kTileH) * norm_w_elem_bytes;
            if constexpr (kStoreFP8) {
                if (h_step >= 4) {
                    wait_flag(PIPE_MTE3, PIPE_V, ev_s3);
                }
            }
            vf_apply_rmsnorm_quant_256_fast<kNormWIsFp32, kStoreFP8, true, 128>(
                ub_li_cur, w_ptr, ub_rms_inv, ub_li_cur, ub_fp8_cur, ub_sf_all, sub_actual_m, h_step * 4);
            set_flag(PIPE_V, PIPE_MTE3, ev_s3);
            wait_flag(PIPE_V, PIPE_MTE3, ev_s3);
            copy_ubuf_to_gm_align_v2(gm_y_row + h_step * kTileH, ub_li_cur, 0, sub_actual_m,
                                     kTileH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     kTileH * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8_row + h_step * kTileH, ub_fp8_cur, 0, sub_actual_m,
                    kTileH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), kTileH * sizeof(float8_e4m3_t));
                if (h_step + 4 < local_tiles) {
                    set_flag(PIPE_MTE3, PIPE_V, ev_s3);
                }
            }
        }
        if constexpr (kStoreFP8) {
            copy_ubuf_to_gm_align_v2(
                gm_y_sf_row, ub_sf_all, 0, sub_actual_m,
                local_tiles * 4 * sizeof(uint16_t), kL2StoreNotAllocClean,
                (shape_h / 64) * sizeof(uint16_t), 128 * sizeof(uint16_t));
        }
    }
#endif
}
