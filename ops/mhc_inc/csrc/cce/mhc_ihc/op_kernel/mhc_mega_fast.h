#pragma once

// Phase 2 (v4 - 256-Wide 512B DMA + Decoupled L2-Hinted Pipeline):
//   1. split_fn_bf16_kernel: 64-AIV cooperative split of fn [8, 4*H] FP32 -> ws_fn0, ws_fn1 BF16 (L2-resident).
//   2. fused_mhc_post_ihc_pre_mega_fast_kernel (kBlockM=32, kBlockH=256, kBlockK=1024):
//      - 512B strided HBM DMA bursts (2x wider than kBlockH=128) + NOTALLOC_KEEP on res/x, NORMAL_LAST on fn!
//      - 28 H-tiles (vs 56) -> 2x fewer loop iterations, syncs, and vcadd reductions!
//      - Cube-offloaded 3-split BF16 Ozaki Post MAD ([16, 32] @ [32, 256] -> Fixpipe F322BF16 to UB).
//      - Cube 2-split BF16 Ozaki Prenorm GEMM (l1_new_res [32, 1024] x l1_fn [16, 1024] = [hi | lo] -> FP32 L0C -> UB).
//      - 3-wave overlapped prev1 Phase 2b (256-wide PreApply) + prev2 Phase 2d (256-wide RMSNorm).

namespace mega_fast {

constexpr uint32_t kBlockM = 32;
constexpr uint32_t kSubBlockM = kBlockM / kNumSubAIVs;  // 16
constexpr uint32_t kBlockH = 256;
constexpr uint32_t kBlockK = kNumRoutes * kBlockH;      // 1024
constexpr uint32_t kMadK = 256;
constexpr uint32_t kFracK16 = 16;
constexpr uint32_t kNZMStride = kSubBlockM + 1;         // 17

constexpr uint32_t kPostMadM = 16;   // 4 tokens x 4 routes
constexpr uint32_t kPostMadN = 256;  // kBlockH = 256!
constexpr uint32_t kPostMadK = 32;   // 16 residual + 16 x
constexpr uint32_t kNumPostMadsPerAIV = 4;
constexpr uint32_t kNumPostSplits = 3;

// Intra-block synchronization flags (all <= 15)
constexpr uint32_t kFlagCoeffReady = 1;
constexpr uint32_t kFlagCoeffFree = 2;
constexpr uint32_t kFlagUbNewResReady0 = 3;
constexpr uint32_t kFlagUbNewResReady1 = 4;
constexpr uint32_t kFlagUbNewResFree0 = 5;
constexpr uint32_t kFlagUbNewResFree1 = 6;
constexpr uint32_t kFlagL1NewResReady0 = 7;
constexpr uint32_t kFlagL1NewResReady1 = 8;
constexpr uint32_t kFlagL1NewResFree0 = 9;
constexpr uint32_t kFlagL1NewResFree1 = 10;
constexpr uint32_t kFlagMixesReady = 11;
constexpr uint32_t kFlagMixesConsumed = 12;

// L1 Layout (Total = 466,944 B = 456 KB <= 524,288 B)
constexpr uint32_t kL1CoeffPerAivBytes = kNumPostMadsPerAIV * kNumPostSplits * kPostMadM * kPostMadK * 2;  // 12,288 B
constexpr uint32_t kL1CoeffBytes = 2 * kL1CoeffPerAivBytes;                                                // 24,576 B
constexpr uint32_t kL1ResBytes = kBlockM * kNumRoutes * kBlockH * 2;                                       // 65,536 B
constexpr uint32_t kL1XBytes = kBlockM * kBlockH * 2;                                                      // 16,384 B
constexpr uint32_t kL1NewResBytes = kBlockM * kBlockK * 2;                                                 // 65,536 B
constexpr uint32_t kL1FnBytes = kBlockN * kBlockK * 2;                                                     // 32,768 B

constexpr uint32_t kL1CoeffOffset = 0;
constexpr uint32_t kResXStages = 3;  // triple-buffered res/x tiles: deeper MTE2 prefetch
constexpr uint32_t kL1ResOffset0 = kL1CoeffOffset + kL1CoeffBytes;         // 24,576 (3 stages)
constexpr uint32_t kL1XOffset0 = kL1ResOffset0 + kResXStages * kL1ResBytes;  // 221,184 (3 stages)
constexpr uint32_t kL1NewResOffset0 = kL1XOffset0 + kResXStages * kL1XBytes;  // 270,336
constexpr uint32_t kL1NewResOffset1 = kL1NewResOffset0 + kL1NewResBytes;   // 335,872
// fn is pre-packed as one NZ-ready BF16 tensor [16, 4*H] (rows 0..7 = hi split, rows 8..15 = lo split),
// so a single L1 tile [16, 1024] carries both Ozaki splits in the N dimension: no N-padding waste
// (2x less MTE2 fn traffic vs two 8-row tiles) and 1 prenorm MAD per k-step instead of 2.
constexpr uint32_t kL1FnOffset0 = kL1NewResOffset1 + kL1NewResBytes;      // 401,408
constexpr uint32_t kL1FnOffset1 = kL1FnOffset0 + kL1FnBytes;               // 434,176
constexpr uint32_t kFnPackedRows = 2 * kNumHCOutputs;                       // 16 (hi | lo)

// L0A Layout (40 KB <= 64 KB): Post [2 x 3 KB] + Prenorm [2 x 16 KB]
constexpr uint32_t kL0APostStageBytes = kNumPostSplits * kPostMadM * kPostMadK * 2;  // 3,072 B
constexpr uint32_t kL0APrenormOffset0 = 8192;
constexpr uint32_t kL0APrenormStageBytes = kBlockM * kMadK * 2;                      // 16,384 B

// L0B Layout (48 KB <= 64 KB): Post [2 x 16 KB] + Prenorm [2 x 8 KB]
constexpr uint32_t kL0BPostStageBytes = kPostMadK * kPostMadN * 2;                   // 16,384 B
constexpr uint32_t kL0BPrenormOffset0 = 2 * kL0BPostStageBytes;                      // 32,768 B
constexpr uint32_t kL0BPrenormStageBytes = kBlockN * kMadK * 2;                      // 8,192 B

// L0C Layout (36 KB <= 128 KB): Prenorm [2 KB] + Post [2 x 16 KB]
constexpr uint32_t kL0CPrenormOffset = 0;
constexpr uint32_t kL0CPostOffset0 = 4096;
constexpr uint32_t kL0CPostStageBytes = kPostMadM * kPostMadN * 4;                   // 16,384 B

// UB Layout (all 256B-aligned, Total = 237,312 B <= 253,952 B)
// Zone A: Persistent state (20,224 B; covers H <= 7680 in bf16)
constexpr uint32_t kMegaMaxCachedNormWBytes = 15360;
constexpr uint32_t kUbPostMixOffset = 0;                               // 256 B
constexpr uint32_t kUbCombMixOffset = kUbPostMixOffset + 256;          // 1,024 B
constexpr uint32_t kUbMixesRawOffset = kUbCombMixOffset + 1024;        // 1,024 B ([16 tokens, 16] fp32 per AIV: hi | lo)
constexpr uint32_t kUbMixTmp0Offset = kUbMixesRawOffset + 1024;        // 512 B
constexpr uint32_t kUbMixTmp1Offset = kUbMixTmp0Offset + 512;          // 512 B
constexpr uint32_t kUbPostTmpOffset = kUbMixTmp1Offset + 512;          // 512 B
constexpr uint32_t kUbHcSqrSumOffset = kUbPostTmpOffset + 512;         // 256 B
constexpr uint32_t kUbRmsSqrSumOffset = kUbHcSqrSumOffset + 256;       // 256 B
constexpr uint32_t kUbInvRmsOffset = kUbRmsSqrSumOffset + 256;         // 256 B
constexpr uint32_t kUbRmsInvOffset = kUbInvRmsOffset + 256;            // 256 B
constexpr uint32_t kUbScalesOffset = kUbRmsInvOffset + 256;            // 256 B
constexpr uint32_t kUbBasesOffset = kUbScalesOffset + 256;             // 256 B
constexpr uint32_t kUbNormWOffset = kUbBasesOffset + 256;              // 15,360 B
constexpr uint32_t kUbScratchBase = kUbNormWOffset + kMegaMaxCachedNormWBytes;  // 20,224 B

// Zone B1: Main Phase 1 (256-wide) + Overlapped prev1 Phase 2b (256-wide) + prev2 Phase 2d (256-wide)
// Note: ub_coeff (12 KB) + ub_coeff_tmp (2 KB) alias ub_inter_res[0] at the start of each M-block!
constexpr uint32_t kUbNewRes256Bytes = kSubBlockM * kNumRoutes * kBlockH * 2;          // 32,768 B
constexpr uint32_t kUbNz256Bytes = (kBlockK / kFracK16) * kNZMStride * kFracK16 * 2;   // 34,816 B
constexpr uint32_t kUbP2d256Bytes = kSubBlockM * kBlockH * 2;                          // 8,192 B

constexpr uint32_t kUbNewRes0Offset = kUbScratchBase;                                  // 65,536 B (2 x 32 KB)
constexpr uint32_t kUbNz0Offset = kUbNewRes0Offset + 2 * kUbNewRes256Bytes;            // 69,632 B (2 x 34 KB)
constexpr uint32_t kUbInterRes0Offset = kUbNz0Offset + 2 * kUbNz256Bytes;              // 65,536 B (2 x 32 KB)
constexpr uint32_t kUbP2d0Offset = kUbInterRes0Offset + 2 * kUbNewRes256Bytes;         // 16,384 B (2 x 8 KB)
constexpr uint32_t kUbP2dFp8256Bytes = kSubBlockM * kBlockH * sizeof(uint8_t);         // 4,096 B
constexpr uint32_t kUbP2dSfBytes = kSubBlockM * 16 * sizeof(uint16_t);                 // 512 B
constexpr uint32_t kUbP2dFp80Offset = kUbP2d0Offset + 2 * kUbP2d256Bytes;              // 8,192 B (2 x 4 KB)
constexpr uint32_t kUbP2dSf0Offset = kUbP2dFp80Offset + 2 * kUbP2dFp8256Bytes;         // 1,024 B (2 x 512 B)
// Total UB = 247,040 B <= 253,952 B

// Coeff scratch aliases ub_inter_res[0] (used ONLY before prev1/prev2 prefetch!)
constexpr uint32_t kUbCoeffOffset = kUbInterRes0Offset;                                // 12,288 B
constexpr uint32_t kUbCoeffTmpOffset = kUbCoeffOffset + kL1CoeffPerAivBytes;           // 2,048 B

// Zone B2: Epilogue Phase 2b (256-H) & Phase 2d (512-H)
constexpr uint32_t kUbP2d512Bytes = kSubBlockM * 512 * 2;                              // 16,384 B
constexpr uint32_t kUbP2dFp8512Bytes = kSubBlockM * 512 * sizeof(uint8_t);             // 8,192 B
constexpr uint32_t kUbP2Res0Offset = kUbScratchBase;
constexpr uint32_t kUbP2Li0Offset = kUbP2Res0Offset + 2 * kUbNewRes256Bytes;
constexpr uint32_t kUbP2dIn0Offset = kUbScratchBase;
constexpr uint32_t kUbP2dOut0Offset = kUbP2dIn0Offset + 2 * kUbP2d512Bytes;
constexpr uint32_t kUbP2dFp85120Offset = kUbP2dOut0Offset + 2 * kUbP2d512Bytes;        // 16,384 B (2 x 8 KB)
constexpr uint32_t kUbP2dSf5120Offset = kUbP2dFp85120Offset + 2 * kUbP2dFp8512Bytes;   // 1,024 B (2 x 512 B)

#if defined(__DAV_VEC__)

__simd_vf__ inline void vf_split_coeff_3x_bf16(
    __ubuf__ const float* ub_comb_mix,
    __ubuf__ const float* ub_post_mix,
    __ubuf__ bfloat16_t* ub_coeff_zero,
    __ubuf__ bfloat16_t* ub_comb_s0,
    __ubuf__ bfloat16_t* ub_comb_s1,
    __ubuf__ bfloat16_t* ub_comb_s2,
    __ubuf__ bfloat16_t* ub_post_s0,
    __ubuf__ bfloat16_t* ub_post_s1,
    __ubuf__ bfloat16_t* ub_post_s2) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    vector_bf16 z;
    vbr(z, static_cast<bfloat16_t>(0.0f));
    for (uint32_t i = 0; i < kL1CoeffPerAivBytes / 2; i += 128) {
        vsts(z, ub_coeff_zero + i, 0, __cce_simd::NORM_B16, mask_b16);
    }

    for (uint32_t i = 0; i < 256; i += 64) {
        vector_f32 rem, hi;
        vector_bf16 b0, b1, b2;
        vlds(rem, const_cast<__ubuf__ float*>(ub_comb_mix + i), 0, __cce_simd::NORM);
        vcvt(b0, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b1, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b2, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsts(b0, ub_comb_s0 + i, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b1, ub_comb_s1 + i, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b2, ub_comb_s2 + i, 0, __cce_simd::PK_B32, mask_b32);
    }

    {
        vector_f32 rem, hi;
        vector_bf16 b0, b1, b2;
        vlds(rem, const_cast<__ubuf__ float*>(ub_post_mix), 0, __cce_simd::NORM);
        vcvt(b0, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b1, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b2, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsts(b0, ub_post_s0, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b1, ub_post_s1, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b2, ub_post_s2, 0, __cce_simd::PK_B32, mask_b32);
    }
}

// Vectorized replacement for the scalar 3-split coefficient packing (one sub-block = 16 tokens).
// For group g (tokens 4g..4g+3) and split s it writes 1024 B at ub_coeff + (g*3+s)*512 bf16 elements:
//   elems [0,256): res-fractal, A[m = tl*4 + j][k = tl*4 + i] = comb_s[s][token 4g+tl][i*4 + j]
//   elems [256,512): x-fractal, A[m = tl*4 + j][16 + 4g + tl] = post_s[s][token 4g+tl][j]
// All other entries are 0. Each 256-element half-fractal (8 rows x 16 cols) is built with one UB lane-gather
// (vgather2) plus one mask-select, instead of ~80 scalar stores per (group, split).
// Lane layout of a 128-lane bf16 vector: lane = r*16 + c (r = row 0..7, c = col 0..15).
#define MHC_GATHER_HALF(IDX, KEEP, SRC_PTR, DST_PTR)                                                 \
    vgather2(gath, const_cast<__ubuf__ bfloat16_t*>(SRC_PTR), (vector_u16&)IDX, mask_b16);           \
    vsel((vector_u16&)gath, (vector_u16&)gath, (vector_u16&)zero_b, KEEP);                           \
    vsts(gath, DST_PTR, 0, __cce_simd::NORM_B16, mask_b16);

__simd_vf__ inline void vf_pack_coeff_3x_bf16_vec(
    __ubuf__ const bfloat16_t* ub_comb_s0,
    __ubuf__ const bfloat16_t* ub_comb_s1,
    __ubuf__ const bfloat16_t* ub_comb_s2,
    __ubuf__ const bfloat16_t* ub_post_s0,
    __ubuf__ const bfloat16_t* ub_post_s1,
    __ubuf__ const bfloat16_t* ub_post_s2,
    __ubuf__ bfloat16_t* ub_coeff) {
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    vector_s16 zero, c3m, fifteen, three, eight;
    vbr(zero, static_cast<int16_t>(0));
    vbr(c3m, static_cast<int16_t>(-4));  // 0xFFFC
    vbr(fifteen, static_cast<int16_t>(15));
    vbr(three, static_cast<int16_t>(3));
    vbr(eight, static_cast<int16_t>(8));
    vector_bf16 zero_b;
    vbr(zero_b, static_cast<bfloat16_t>(0.0f));
    vector_bf16 gath;

    vector_s16 lane, c;
    vci(lane, static_cast<int16_t>(0), __cce_simd::INC_ORDER);
    vand(c, lane, fifteen, mask_b16);
    // rows 0..7
    vector_s16 idx_x0, tl0, jj0, d0, t0, dm0, ct0, idx_res0;
    vector_bool keep_res0;
    vshrs(idx_x0, lane, static_cast<int16_t>(4), mask_b16);
    vshrs(tl0, idx_x0, static_cast<int16_t>(2), mask_b16);
    vand(jj0, idx_x0, three, mask_b16);
    vshls(t0, tl0, static_cast<int16_t>(2), mask_b16);
    vsub(d0, c, t0, mask_b16);
    vsub(ct0, c, tl0, mask_b16);
    vand(dm0, d0, c3m, mask_b16);
    vcmps_eq(keep_res0, dm0, static_cast<int16_t>(0), mask_b16);
    vshls(d0, d0, static_cast<int16_t>(2), mask_b16);
    vshls(t0, tl0, static_cast<int16_t>(4), mask_b16);
    vadd(idx_res0, t0, d0, mask_b16);
    vadd(idx_res0, idx_res0, jj0, mask_b16);
    vsel((vector_u16&)idx_res0, (vector_u16&)idx_res0, (vector_u16&)zero, keep_res0);
    // rows 8..15
    vector_s16 idx_x1, tl1, jj1, d1, t1, dm1, ct1, idx_res1;
    vector_bool keep_res1;
    vshrs(idx_x1, lane, static_cast<int16_t>(4), mask_b16);
    vadd(idx_x1, idx_x1, eight, mask_b16);
    vshrs(tl1, idx_x1, static_cast<int16_t>(2), mask_b16);
    vand(jj1, idx_x1, three, mask_b16);
    vshls(t1, tl1, static_cast<int16_t>(2), mask_b16);
    vsub(d1, c, t1, mask_b16);
    vsub(ct1, c, tl1, mask_b16);
    vand(dm1, d1, c3m, mask_b16);
    vcmps_eq(keep_res1, dm1, static_cast<int16_t>(0), mask_b16);
    vshls(d1, d1, static_cast<int16_t>(2), mask_b16);
    vshls(t1, tl1, static_cast<int16_t>(4), mask_b16);
    vadd(idx_res1, t1, d1, mask_b16);
    vadd(idx_res1, idx_res1, jj1, mask_b16);
    vsel((vector_u16&)idx_res1, (vector_u16&)idx_res1, (vector_u16&)zero, keep_res1);
    // ---- group 0 (tokens 0..3): x-column = 0 + tl ----
    vector_s16 g4_0, gx_0;
    vector_bool keep_x0_0, keep_x1_0;
    vbr(g4_0, static_cast<int16_t>(0));
    vsub(gx_0, ct0, g4_0, mask_b16);
    vcmps_eq(keep_x0_0, gx_0, static_cast<int16_t>(0), mask_b16);
    vsub(gx_0, ct1, g4_0, mask_b16);
    vcmps_eq(keep_x1_0, gx_0, static_cast<int16_t>(0), mask_b16);
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 0, ub_coeff + 0)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 0, ub_coeff + 128)
    MHC_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s0 + 0, ub_coeff + 256)
    MHC_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s0 + 0, ub_coeff + 384)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 0, ub_coeff + 512)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 0, ub_coeff + 640)
    MHC_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s1 + 0, ub_coeff + 768)
    MHC_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s1 + 0, ub_coeff + 896)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 0, ub_coeff + 1024)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 0, ub_coeff + 1152)
    MHC_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s2 + 0, ub_coeff + 1280)
    MHC_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s2 + 0, ub_coeff + 1408)
    // ---- group 1 (tokens 4..7): x-column = 4 + tl ----
    vector_s16 g4_1, gx_1;
    vector_bool keep_x0_1, keep_x1_1;
    vbr(g4_1, static_cast<int16_t>(4));
    vsub(gx_1, ct0, g4_1, mask_b16);
    vcmps_eq(keep_x0_1, gx_1, static_cast<int16_t>(0), mask_b16);
    vsub(gx_1, ct1, g4_1, mask_b16);
    vcmps_eq(keep_x1_1, gx_1, static_cast<int16_t>(0), mask_b16);
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 64, ub_coeff + 1536)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 64, ub_coeff + 1664)
    MHC_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s0 + 16, ub_coeff + 1792)
    MHC_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s0 + 16, ub_coeff + 1920)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 64, ub_coeff + 2048)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 64, ub_coeff + 2176)
    MHC_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s1 + 16, ub_coeff + 2304)
    MHC_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s1 + 16, ub_coeff + 2432)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 64, ub_coeff + 2560)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 64, ub_coeff + 2688)
    MHC_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s2 + 16, ub_coeff + 2816)
    MHC_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s2 + 16, ub_coeff + 2944)
    // ---- group 2 (tokens 8..11): x-column = 8 + tl ----
    vector_s16 g4_2, gx_2;
    vector_bool keep_x0_2, keep_x1_2;
    vbr(g4_2, static_cast<int16_t>(8));
    vsub(gx_2, ct0, g4_2, mask_b16);
    vcmps_eq(keep_x0_2, gx_2, static_cast<int16_t>(0), mask_b16);
    vsub(gx_2, ct1, g4_2, mask_b16);
    vcmps_eq(keep_x1_2, gx_2, static_cast<int16_t>(0), mask_b16);
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 128, ub_coeff + 3072)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 128, ub_coeff + 3200)
    MHC_GATHER_HALF(idx_x0, keep_x0_2, ub_post_s0 + 32, ub_coeff + 3328)
    MHC_GATHER_HALF(idx_x1, keep_x1_2, ub_post_s0 + 32, ub_coeff + 3456)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 128, ub_coeff + 3584)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 128, ub_coeff + 3712)
    MHC_GATHER_HALF(idx_x0, keep_x0_2, ub_post_s1 + 32, ub_coeff + 3840)
    MHC_GATHER_HALF(idx_x1, keep_x1_2, ub_post_s1 + 32, ub_coeff + 3968)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 128, ub_coeff + 4096)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 128, ub_coeff + 4224)
    MHC_GATHER_HALF(idx_x0, keep_x0_2, ub_post_s2 + 32, ub_coeff + 4352)
    MHC_GATHER_HALF(idx_x1, keep_x1_2, ub_post_s2 + 32, ub_coeff + 4480)
    // ---- group 3 (tokens 12..15): x-column = 12 + tl ----
    vector_s16 g4_3, gx_3;
    vector_bool keep_x0_3, keep_x1_3;
    vbr(g4_3, static_cast<int16_t>(12));
    vsub(gx_3, ct0, g4_3, mask_b16);
    vcmps_eq(keep_x0_3, gx_3, static_cast<int16_t>(0), mask_b16);
    vsub(gx_3, ct1, g4_3, mask_b16);
    vcmps_eq(keep_x1_3, gx_3, static_cast<int16_t>(0), mask_b16);
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 192, ub_coeff + 4608)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 192, ub_coeff + 4736)
    MHC_GATHER_HALF(idx_x0, keep_x0_3, ub_post_s0 + 48, ub_coeff + 4864)
    MHC_GATHER_HALF(idx_x1, keep_x1_3, ub_post_s0 + 48, ub_coeff + 4992)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 192, ub_coeff + 5120)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 192, ub_coeff + 5248)
    MHC_GATHER_HALF(idx_x0, keep_x0_3, ub_post_s1 + 48, ub_coeff + 5376)
    MHC_GATHER_HALF(idx_x1, keep_x1_3, ub_post_s1 + 48, ub_coeff + 5504)
    MHC_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 192, ub_coeff + 5632)
    MHC_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 192, ub_coeff + 5760)
    MHC_GATHER_HALF(idx_x0, keep_x0_3, ub_post_s2 + 48, ub_coeff + 5888)
    MHC_GATHER_HALF(idx_x1, keep_x1_3, ub_post_s2 + 48, ub_coeff + 6016)
}
#undef MHC_GATHER_HALF

// 256-wide lightweight AIV epilogue after Cube Post MAD:
//   optional soft_clamp + hc_sqr_sum + BF16 NZ pack (64 fractals of [17, 16] bf16)
template <bool kEnableSoftClamp>
__simd_vf__ inline void vf_post_epilogue_pack_bf16_nz_256(
    __ubuf__ bfloat16_t* ub_new_res,
    __ubuf__ bfloat16_t* ub_nz_bf16,
    __ubuf__ float* ub_hc_sqr_sum,
    uint32_t sub_actual_m,
    bool is_first_h,
    float soft_clamp_limit) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    constexpr int32_t kNzStoreCfg = static_cast<int32_t>(kNZMStride << 16);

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

        for (uint32_t j = 0; j < kNumRoutes; ++j) {
            __ubuf__ bfloat16_t* row_ptr = ub_new_res + (t * kNumRoutes + j) * kBlockH;
            if constexpr (kEnableSoftClamp) {
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t h_off = c * 64;
                    vector_bf16 by;
                    vector_f32 vy, vz, ve, vnum, vden, vt;
                    vlds(by, row_ptr + h_off, 0, __cce_simd::UNPK_B16);
                    vcvt(vy, by, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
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
                    vsts(by, row_ptr + h_off, 0, __cce_simd::PK_B32, mask_b32);
                    vmula(sq_acc, vy, vy, mask_b32);
                }
                mem_bar(__cce_simd::VST_VLD);
                vector_bf16 v0, v1;
                vlds(v0, row_ptr + 0, 0, __cce_simd::NORM);
                vlds(v1, row_ptr + 128, 0, __cce_simd::NORM);
                __ubuf__ bfloat16_t* nz0 = ub_nz_bf16 + (j * 16 + 0) * kNZMStride * kFracK16 + t * kFracK16;
                __ubuf__ bfloat16_t* nz1 = ub_nz_bf16 + (j * 16 + 8) * kNZMStride * kFracK16 + t * kFracK16;
                vsstb(v0, nz0, kNzStoreCfg, mask_b16);
                vsstb(v1, nz1, kNzStoreCfg, mask_b16);
            } else {
                vector_bf16 v0, v1, b0, b1, b2, b3;
                vector_f32 f0, f1, f2, f3;
                vlds(v0, row_ptr + 0, 0, __cce_simd::NORM);
                vlds(v1, row_ptr + 128, 0, __cce_simd::NORM);
                __ubuf__ bfloat16_t* nz0 = ub_nz_bf16 + (j * 16 + 0) * kNZMStride * kFracK16 + t * kFracK16;
                __ubuf__ bfloat16_t* nz1 = ub_nz_bf16 + (j * 16 + 8) * kNZMStride * kFracK16 + t * kFracK16;
                vsstb(v0, nz0, kNzStoreCfg, mask_b16);
                vsstb(v1, nz1, kNzStoreCfg, mask_b16);

                vlds(b0, row_ptr + 0, 0, __cce_simd::UNPK_B16);
                vlds(b1, row_ptr + 64, 0, __cce_simd::UNPK_B16);
                vlds(b2, row_ptr + 128, 0, __cce_simd::UNPK_B16);
                vlds(b3, row_ptr + 192, 0, __cce_simd::UNPK_B16);
                vcvt(f0, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f1, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f2, b2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f3, b3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vmula(sq_acc, f0, f0, mask_b32);
                vmula(sq_acc, f1, f1, mask_b32);
                vmula(sq_acc, f2, f2, mask_b32);
                vmula(sq_acc, f3, f3, mask_b32);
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

__simd_vf__ inline void vf_split_fn_chunk_1024(
    __ubuf__ const float* ub_in,
    __ubuf__ bfloat16_t* ub_out0,
    __ubuf__ bfloat16_t* ub_out1) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    for (uint32_t i = 0; i < 1024; i += 64) {
        vector_f32 f, hi, rem;
        vector_bf16 b0, b1;
        vlds(f, const_cast<__ubuf__ float*>(ub_in + i), 0, __cce_simd::NORM);
        vcvt(b0, f, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, f, hi, mask_b32);
        vcvt(b1, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsts(b0, ub_out0 + i, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b1, ub_out1 + i, 0, __cce_simd::PK_B32, mask_b32);
    }
}

#endif  // defined(__DAV_VEC__)

}  // namespace mega_fast

// Cooperative 64-AIV pre-split of fn [8, 4*H] FP32 -> ws_fn0, ws_fn1 [8, 4*H] BF16 (L2-resident, 1024-wide)
extern "C" __global__ __mix__(1, 2) void split_fn_bf16_kernel(
    __gm__ const float* gm_fn,
    __gm__ bfloat16_t* gm_fn0,
    __gm__ bfloat16_t* gm_fn1,
    uint32_t total_elems) {
#if defined(__DAV_VEC__)
    const uint32_t num_aivs = static_cast<uint32_t>(get_block_num()) * kNumSubAIVs;
    const uint32_t aiv_id = static_cast<uint32_t>(get_block_idx()) * kNumSubAIVs + static_cast<uint32_t>(get_subblockid());
    const uint32_t total_chunks = total_elems / 1024;

    __ubuf__ float* ub_in[2] = {(__ubuf__ float*)get_imm(0), (__ubuf__ float*)get_imm(4096)};
    __ubuf__ bfloat16_t* ub_out0[2] = {(__ubuf__ bfloat16_t*)get_imm(8192), (__ubuf__ bfloat16_t*)get_imm(10240)};
    __ubuf__ bfloat16_t* ub_out1[2] = {(__ubuf__ bfloat16_t*)get_imm(12288), (__ubuf__ bfloat16_t*)get_imm(14336)};

    if (aiv_id < total_chunks) {
        copy_gm_to_ubuf_align_v2(ub_in[0], const_cast<__gm__ float*>(gm_fn + static_cast<uint64_t>(aiv_id) * 1024),
                                 0, 1, 1024 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    uint32_t step = 0;
    for (uint32_t c = aiv_id; c < total_chunks; c += num_aivs, ++step) {
        const uint32_t sb = step & 1;
        const auto ev = (sb == 0) ? EVENT_ID0 : EVENT_ID1;
        const uint32_t next_c = c + num_aivs;
        if (next_c < total_chunks) {
            const uint32_t nsb = 1 - sb;
            const auto nev = (nsb == 0) ? EVENT_ID0 : EVENT_ID1;
            if (step + 1 >= 2) {
                wait_flag(PIPE_V, PIPE_MTE2, nev);
            }
            copy_gm_to_ubuf_align_v2(ub_in[nsb], const_cast<__gm__ float*>(gm_fn + static_cast<uint64_t>(next_c) * 1024),
                                     0, 1, 1024 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, nev);
        }

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (step >= 2) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        mega_fast::vf_split_fn_chunk_1024(ub_in[sb], ub_out0[sb], ub_out1[sb]);
        if (next_c + num_aivs < total_chunks) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm_align_v2(gm_fn0 + static_cast<uint64_t>(c) * 1024, ub_out0[sb],
                                 0, 1, 1024 * sizeof(bfloat16_t), kL2StoreNormalLast, 0, 0);
        copy_ubuf_to_gm_align_v2(gm_fn1 + static_cast<uint64_t>(c) * 1024, ub_out1[sb],
                                 0, 1, 1024 * sizeof(bfloat16_t), kL2StoreNormalLast, 0, 0);
        if (next_c + num_aivs < total_chunks) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
    }
    pipe_barrier(PIPE_ALL);
#endif
}

// Pack caller-provided pre-split fn0 (hi) / fn1 (lo) [8, 4*H] BF16 into one NZ-ready tensor
// gm_out[16, 4*H] = [fn0; fn1] (rows 0..7 = hi, rows 8..15 = lo). Pure DMA, 64-AIV cooperative.
extern "C" __global__ __mix__(1, 2) void pack_fn_hilo_kernel(
    __gm__ const bfloat16_t* gm_fn0,
    __gm__ const bfloat16_t* gm_fn1,
    __gm__ bfloat16_t* gm_out,
    uint32_t total_elems) {
#if defined(__DAV_VEC__)
    const uint32_t num_aivs = static_cast<uint32_t>(get_block_num()) * kNumSubAIVs;
    const uint32_t aiv_id = static_cast<uint32_t>(get_block_idx()) * kNumSubAIVs + static_cast<uint32_t>(get_subblockid());
    constexpr uint32_t kChunk = 4096;  // 8 KB per buffer (total_elems = 32*H is a multiple of 4096 for H % 128 == 0)
    __ubuf__ bfloat16_t* ub_hi = (__ubuf__ bfloat16_t*)get_imm(0);
    __ubuf__ bfloat16_t* ub_lo = (__ubuf__ bfloat16_t*)get_imm(kChunk * 2);
    const uint32_t total_chunks = total_elems / kChunk;
    for (uint32_t c = aiv_id; c < total_chunks; c += num_aivs) {
        copy_gm_to_ubuf_align_v2(ub_hi, const_cast<__gm__ bfloat16_t*>(gm_fn0 + static_cast<uint64_t>(c) * kChunk), 0, 1,
                                 kChunk * sizeof(bfloat16_t), 0, 0, false, kL2LoadNormalLast, 0, 0);
        copy_gm_to_ubuf_align_v2(ub_lo, const_cast<__gm__ bfloat16_t*>(gm_fn1 + static_cast<uint64_t>(c) * kChunk), 0, 1,
                                 kChunk * sizeof(bfloat16_t), 0, 0, false, kL2LoadNormalLast, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_v2(gm_out + static_cast<uint64_t>(c) * kChunk, ub_hi, 0, 1,
                                 kChunk * sizeof(bfloat16_t), kL2StoreNormalLast, 0, 0);
        copy_ubuf_to_gm_align_v2(gm_out + static_cast<uint64_t>(total_elems) + static_cast<uint64_t>(c) * kChunk, ub_lo, 0, 1,
                                 kChunk * sizeof(bfloat16_t), kL2StoreNormalLast, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    pipe_barrier(PIPE_ALL);
#endif
}

template <bool kEnableSoftClamp, bool kNormWIsFp32, bool kStoreFP8 = false>
__global__ __mix__(1, 2) void fused_mhc_post_ihc_pre_mega_fast_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ bfloat16_t* gm_residual,
    __gm__ float* gm_post_mix,
    __gm__ float* gm_comb_mix,
    __gm__ bfloat16_t* gm_fn_hilo,
    __gm__ float* gm_hc_scale,
    __gm__ float* gm_hc_base,
    __gm__ uint8_t* gm_norm_weight,
    __gm__ bfloat16_t* gm_y,
    __gm__ bfloat16_t* gm_residual_mid,
    __gm__ float* gm_post_next,
    __gm__ float8_e4m3_t* gm_y_fp8,
    __gm__ uint16_t* gm_y_sf,
    uint32_t shape_m,
    uint32_t shape_h,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit) {
    using namespace mega_fast;
    const uint32_t num_m_blocks = (shape_m + kBlockM - 1) / kBlockM;
    const uint32_t grid_dim = static_cast<uint32_t>(get_block_num());
    const uint32_t block_idx = static_cast<uint32_t>(get_block_idx());
    const uint32_t num_h_blocks = shape_h / kBlockH;

#if defined(__DAV_CUBE__)
    auto l1_coeff = (__cbuf__ bfloat16_t*)get_imm(kL1CoeffOffset);
    __cbuf__ bfloat16_t* l1_res[3] = {(__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0 + kL1ResBytes),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0 + 2 * kL1ResBytes)};
    __cbuf__ bfloat16_t* l1_x[3] = {(__cbuf__ bfloat16_t*)get_imm(kL1XOffset0),
                                    (__cbuf__ bfloat16_t*)get_imm(kL1XOffset0 + kL1XBytes),
                                    (__cbuf__ bfloat16_t*)get_imm(kL1XOffset0 + 2 * kL1XBytes)};
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};
    __cbuf__ bfloat16_t* l1_fn[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1FnOffset0),
                                     (__cbuf__ bfloat16_t*)get_imm(kL1FnOffset1)};

    __ca__ bfloat16_t* l0a_post[2] = {(__ca__ bfloat16_t*)get_imm(0),
                                      (__ca__ bfloat16_t*)get_imm(kL0APostStageBytes)};
    __ca__ bfloat16_t* l0a_prenorm[2] = {(__ca__ bfloat16_t*)get_imm(kL0APrenormOffset0),
                                         (__ca__ bfloat16_t*)get_imm(kL0APrenormOffset0 + kL0APrenormStageBytes)};
    __cb__ bfloat16_t* l0b_post[2] = {(__cb__ bfloat16_t*)get_imm(0),
                                      (__cb__ bfloat16_t*)get_imm(kL0BPostStageBytes)};
    __cb__ bfloat16_t* l0b_prenorm[2] = {(__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0),
                                         (__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0 + kL0BPrenormStageBytes)};
    auto l0c_prenorm = (__cc__ float*)get_imm(kL0CPrenormOffset);
    __cc__ float* l0c_post[2] = {(__cc__ float*)get_imm(kL0CPostOffset0),
                                 (__cc__ float*)get_imm(kL0CPostOffset0 + kL0CPostStageBytes)};

    __ubuf__ bfloat16_t* ub_new_res_dst[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset),
                                              (__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset + kUbNewRes256Bytes)};
    auto ub_mixes_raw_dst = (__ubuf__ float*)get_imm(kUbMixesRawOffset);

    constexpr uint64_t kL1FnBatchBlocks = (kBlockN * kBlockH * sizeof(bfloat16_t)) / 32;  // 256
    constexpr uint64_t kMte2FnNzPara =
        uint64_t{kNumRoutes} | (uint64_t{1} << 16) | (uint64_t{kBlockN} << 32) | (kL1FnBatchBlocks << 48);
    constexpr uint64_t kMte2ResNzPara = uint64_t{1} | (uint64_t{1} << 16) | (uint64_t{kBlockM * kNumRoutes} << 32);
    constexpr uint64_t kMte2XNzPara = uint64_t{1} | (uint64_t{1} << 16) | (uint64_t{kBlockM} << 32);
    constexpr uint64_t kFillResCfg = uint64_t{1} | (uint64_t{kL1ResBytes / 32} << 16);
    constexpr uint64_t kFillXCfg = uint64_t{1} | (uint64_t{kL1XBytes / 32} << 16);
    constexpr uint32_t kNumKSteps = kBlockK / kMadK;  // 4

    auto load_res_x_mte2 = [&](uint32_t m_idx, uint32_t actual_m, uint32_t h_idx, uint32_t hb) __aicore__ {
        if (actual_m < kBlockM) {
            create_cbuf_matrix(l1_res[hb], kFillResCfg, uint32_t{0});
            create_cbuf_matrix(l1_x[hb], kFillXCfg, uint32_t{0});
            pipe_barrier(PIPE_MTE2);
        }
        set_mte2_nz_para(kMte2ResNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_res[hb], gm_residual + static_cast<uint64_t>(m_idx) * kNumRoutes * shape_h + h_idx,
            0, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), kL2LoadNotAllocKeep,
            actual_m * kNumRoutes, kBlockH, 0, false);
        set_mte2_nz_para(kMte2XNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_x[hb], gm_x + static_cast<uint64_t>(m_idx) * shape_h + h_idx,
            0, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), kL2LoadNotAllocKeep,
            actual_m, kBlockH, 0, false);
    };

    auto load_fn_mte2 = [&](uint32_t h_idx, uint32_t fn_slot) __aicore__ {
        set_mte2_nz_para(kMte2FnNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn[fn_slot], gm_fn_hilo + h_idx, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kFnPackedRows, kBlockH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
    };

    auto run_prenorm = [&](uint32_t ph_step, uint32_t& global_k_step) __aicore__ {
        const uint32_t phb = ph_step & 1;
        const auto ev_fn = (phb == 0) ? EVENT_ID4 : EVENT_ID5;
        const uint32_t ready_l1 = (phb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
        const uint32_t free_l1 = (phb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;

        wait_intra_block(PIPE_MTE1, ready_l1);
        wait_intra_block(PIPE_MTE1, 16 | ready_l1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);

        for (uint32_t k_step = 0; k_step < kNumKSteps; ++k_step) {
            const uint32_t k_idx = k_step * kMadK;
            const uint32_t kb = global_k_step & 1;
            const auto ev_k = (kb == 0) ? EVENT_ID4 : EVENT_ID5;

            if (global_k_step >= 2) {
                wait_flag(PIPE_M, PIPE_MTE1, ev_k);
            }
            load_cbuf_to_ca(l0a_prenorm[kb], l1_new_res[phb], 0, k_idx / kFracK16,
                            kBlockM / 16, kMadK / kFracK16, kBlockM / 16, kBlockM / 16, 0);
            load_cbuf_to_cb(l0b_prenorm[kb], l1_fn[phb], 0, k_idx / kFracK16,
                            kBlockN / 16, kMadK / kFracK16, kBlockN / 16, kBlockN / 16, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev_k);
            wait_flag(PIPE_MTE1, PIPE_M, ev_k);
            // One MAD: N = 16 holds [hi | lo] of the 8 fn rows; AIV sums columns o and 8 + o.
            mad(l0c_prenorm, l0a_prenorm[kb], l0b_prenorm[kb],
                kBlockM, kMadK, kBlockN, 0, true, false, global_k_step == 0);
            set_flag(PIPE_M, PIPE_MTE1, ev_k);
            ++global_k_step;
        }
        set_intra_block(PIPE_MTE1, free_l1);
        set_intra_block(PIPE_MTE1, 16 | free_l1);
        if (ph_step + 2 < num_h_blocks) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);
        }
    };

    for (uint32_t m_block_idx = block_idx; m_block_idx < num_m_blocks; m_block_idx += grid_dim) {
        const uint32_t m_idx = m_block_idx * kBlockM;
        const uint32_t actual_m = (shape_m - m_idx < kBlockM) ? (shape_m - m_idx) : kBlockM;

        if (m_block_idx > block_idx) {
            wait_intra_block(PIPE_S, kFlagMixesConsumed);
            wait_intra_block(PIPE_S, 16 | kFlagMixesConsumed);
        }

        // Prefetch res/x[0..1] and fn[0..1] while waiting for AIV l1_coeff
        load_res_x_mte2(m_idx, actual_m, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        if (num_h_blocks > 1) {
            load_res_x_mte2(m_idx, actual_m, kBlockH, 1);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        load_fn_mte2(0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        load_fn_mte2(kBlockH, 1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        wait_intra_block(PIPE_MTE1, kFlagCoeffReady);
        wait_intra_block(PIPE_MTE1, 16 | kFlagCoeffReady);

        uint32_t global_k_step = 0;
        uint32_t post_stage = 0;

        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t hb = h_step & 1;
            const uint32_t rb = h_step % kResXStages;
            const auto ev_rx = ((rb == 0) ? EVENT_ID0 : (rb == 1) ? EVENT_ID1 : EVENT_ID6);
            const uint32_t ready_ub = (hb == 0) ? kFlagUbNewResReady0 : kFlagUbNewResReady1;
            const uint32_t free_ub = (hb == 0) ? kFlagUbNewResFree0 : kFlagUbNewResFree1;

            // Prefetch tile h+2 into the stage of tile h-1 (released during the previous iteration).
            if (h_step + 2 < num_h_blocks) {
                const uint32_t pf_b = (h_step + 2) % kResXStages;
                const auto pf_ev = ((pf_b == 0) ? EVENT_ID0 : (pf_b == 1) ? EVENT_ID1 : EVENT_ID6);
                if (h_step >= 1) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, pf_ev);
                }
                load_res_x_mte2(m_idx, actual_m, (h_step + 2) * kBlockH, pf_b);
                set_flag(PIPE_MTE2, PIPE_MTE1, pf_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, ev_rx);
            if (h_step >= 2) {
                wait_intra_block(PIPE_FIX, free_ub);
                wait_intra_block(PIPE_FIX, 16 | free_ub);
            }

            // ---- Post MAD: 8 groups of 4 tokens, N = 256! ----
            for (uint32_t sub = 0; sub < 2; ++sub) {
                for (uint32_t g = 0; g < kNumPostMadsPerAIV; ++g) {
                    const uint32_t pm_idx = sub * kNumPostMadsPerAIV + g;
                    const uint32_t ps = post_stage & 1;
                    const auto ev_p = (ps == 0) ? EVENT_ID2 : EVENT_ID3;

                    if (post_stage >= 2) {
                        wait_flag(PIPE_M, PIPE_MTE1, ev_p);
                        wait_flag(PIPE_FIX, PIPE_M, ev_p);
                    }

                    __cbuf__ bfloat16_t* coeff_src = l1_coeff + pm_idx * (kNumPostSplits * kPostMadM * kPostMadK);
                    load_cbuf_to_ca(l0a_post[ps], coeff_src, 0, 0,
                                    kPostMadM / 16, (kNumPostSplits * kPostMadK) / kFracK16,
                                    kPostMadM / 16, kPostMadM / 16, 0);
                    load_cbuf_to_cb(l0b_post[ps], l1_res[rb], pm_idx, 0,
                                    1, kPostMadN / 16, (kBlockM * kNumRoutes) / 16, kPostMadN / 16, 1);
                    load_cbuf_to_cb(l0b_post[ps] + 16 * kPostMadN, l1_x[rb], sub, 0,
                                    1, kPostMadN / 16, kBlockM / 16, kPostMadN / 16, 1);

                    set_flag(PIPE_MTE1, PIPE_M, ev_p);
                    wait_flag(PIPE_MTE1, PIPE_M, ev_p);

                    __ca__ bfloat16_t* a_s0 = l0a_post[ps];
                    __ca__ bfloat16_t* a_s1 = a_s0 + kPostMadM * kPostMadK;
                    __ca__ bfloat16_t* a_s2 = a_s1 + kPostMadM * kPostMadK;
                    mad(l0c_post[ps], a_s0, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, true);
                    mad(l0c_post[ps], a_s1, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, false);
                    mad(l0c_post[ps], a_s2, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, false);
                    set_flag(PIPE_M, PIPE_MTE1, ev_p);
                    set_flag(PIPE_M, PIPE_FIX, ev_p);
                    wait_flag(PIPE_M, PIPE_FIX, ev_p);

                    set_loop3_para(uint64_t{1});
                    copy_matrix_cc_to_ub(
                        ub_new_res_dst[hb] + g * kPostMadM * kPostMadN,
                        l0c_post[ps],
                        0, kPostMadN, kPostMadM, kPostMadN, kPostMadM,
                        0, sub != 0, 0, 0, QuantMode_t::F322BF16, 0, false, true,
                        static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_M, ev_p);
                    ++post_stage;
                }
                set_intra_block(PIPE_FIX, (sub == 0 ? 0U : 16U) | ready_ub);
            }

            // Immediately release l1_res[rb]/l1_x[rb] BEFORE Prenorm (stage is reloaded for tile h+3).
            if (h_step + kResXStages < num_h_blocks) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ev_rx);
            }

            // ---- Interleaved Prenorm GEMM for previous H-tile (h_step - 1) ----
            if (h_step >= 1) {
                const uint32_t prev_h = h_step - 1;
                run_prenorm(prev_h, global_k_step);
                if (prev_h + 2 < num_h_blocks) {
                    const uint32_t fn_slot = prev_h & 1;
                    const auto ev_fn = (fn_slot == 0) ? EVENT_ID4 : EVENT_ID5;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);
                    load_fn_mte2((prev_h + 2) * kBlockH, fn_slot);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);
                }
            }
        }

        // Release l1_coeff for next M-block
        set_intra_block(PIPE_MTE1, kFlagCoeffFree);
        set_intra_block(PIPE_MTE1, 16 | kFlagCoeffFree);

        // Drain Post MAD pipe flags
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

        // Final Prenorm GEMM for last H-tile (num_h_blocks - 1)
        run_prenorm(num_h_blocks - 1, global_k_step);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

        // Drain last 2 ub_new_res free flags from AIV
        wait_intra_block(PIPE_FIX, kFlagUbNewResFree0);
        wait_intra_block(PIPE_FIX, 16 | kFlagUbNewResFree0);
        wait_intra_block(PIPE_FIX, kFlagUbNewResFree1);
        wait_intra_block(PIPE_FIX, 16 | kFlagUbNewResFree1);

        set_loop3_para(uint64_t{1});
        copy_matrix_cc_to_ub(
            ub_mixes_raw_dst, l0c_prenorm, 0, kBlockN, kBlockM, kBlockN, kBlockM,
            1, false, 0, 0, static_cast<QuantMode_t>(0), 0, false, true,
            static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        set_intra_block(PIPE_FIX, kFlagMixesReady);
        set_intra_block(PIPE_FIX, 16 | kFlagMixesReady);
    }

    if (block_idx < num_m_blocks) {
        wait_intra_block(PIPE_S, kFlagMixesConsumed);
        wait_intra_block(PIPE_S, 16 | kFlagMixesConsumed);
    }

#elif defined(__DAV_VEC__)
    const uint32_t sub_idx = static_cast<uint32_t>(get_subblockid());
    const uint32_t sub_flag_hi = (sub_idx == 0) ? 0U : 16U;

    auto ub_post_mix = (__ubuf__ float*)get_imm(kUbPostMixOffset);
    auto ub_comb_mix = (__ubuf__ float*)get_imm(kUbCombMixOffset);
    auto ub_mixes_raw = (__ubuf__ float*)get_imm(kUbMixesRawOffset);
    __ubuf__ float* ub_mix_tmp[2] = {(__ubuf__ float*)get_imm(kUbMixTmp0Offset),
                                     (__ubuf__ float*)get_imm(kUbMixTmp1Offset)};
    auto ub_post_tmp = (__ubuf__ float*)get_imm(kUbPostTmpOffset);
    auto ub_hc_sqr_sum = (__ubuf__ float*)get_imm(kUbHcSqrSumOffset);
    auto ub_rms_sqr_sum = (__ubuf__ float*)get_imm(kUbRmsSqrSumOffset);
    auto ub_inv_rms = (__ubuf__ float*)get_imm(kUbInvRmsOffset);
    auto ub_rms_inv = (__ubuf__ float*)get_imm(kUbRmsInvOffset);
    auto ub_scales = (__ubuf__ float*)get_imm(kUbScalesOffset);
    auto ub_bases = (__ubuf__ float*)get_imm(kUbBasesOffset);
    auto ub_norm_w = (__ubuf__ uint8_t*)get_imm(kUbNormWOffset);
    auto ub_coeff = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffOffset);
    auto ub_comb_s0 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 0);
    auto ub_comb_s1 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 512);
    auto ub_comb_s2 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 1024);
    auto ub_post_s0 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 1536);
    auto ub_post_s1 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 1664);
    auto ub_post_s2 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 1792);

    __ubuf__ bfloat16_t* ub_new_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset),
                                          (__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset + kUbNewRes256Bytes)};
    __ubuf__ bfloat16_t* ub_nz[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset),
                                     (__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset + kUbNz256Bytes)};
    __ubuf__ bfloat16_t* ub_inter_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbInterRes0Offset),
                                            (__ubuf__ bfloat16_t*)get_imm(kUbInterRes0Offset + kUbNewRes256Bytes)};
    __ubuf__ bfloat16_t* ub_p2d[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2d0Offset),
                                      (__ubuf__ bfloat16_t*)get_imm(kUbP2d0Offset + kUbP2d256Bytes)};
    __ubuf__ float8_e4m3_t* ub_p2d_fp8[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp80Offset)),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp80Offset + kUbP2dFp8256Bytes))};
    __ubuf__ uint16_t* ub_p2d_sf[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbP2dSf0Offset)),
        reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbP2dSf0Offset + kUbP2dSfBytes))};

    __ubuf__ bfloat16_t* ub_p2_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2Res0Offset),
                                         (__ubuf__ bfloat16_t*)get_imm(kUbP2Res0Offset + kUbNewRes256Bytes)};
    __ubuf__ bfloat16_t* ub_p2_li[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2Li0Offset),
                                        (__ubuf__ bfloat16_t*)get_imm(kUbP2Li0Offset + kUbP2d256Bytes)};
    __ubuf__ bfloat16_t* ub_p2d_in[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2dIn0Offset),
                                         (__ubuf__ bfloat16_t*)get_imm(kUbP2dIn0Offset + kUbP2d512Bytes)};
    __ubuf__ bfloat16_t* ub_p2d_out[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2dOut0Offset),
                                          (__ubuf__ bfloat16_t*)get_imm(kUbP2dOut0Offset + kUbP2d512Bytes)};
    __ubuf__ float8_e4m3_t* ub_p2d_fp8_512[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp85120Offset)),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp85120Offset + kUbP2dFp8512Bytes))};
    __ubuf__ uint16_t* ub_p2d_sf_512[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbP2dSf5120Offset)),
        reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbP2dSf5120Offset + kUbP2dSfBytes))};

    auto l1_coeff = (__cbuf__ bfloat16_t*)get_imm(kL1CoeffOffset);
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};

    constexpr uint32_t norm_w_elem_bytes = kNormWIsFp32 ? sizeof(float) : sizeof(bfloat16_t);
    const bool cache_norm_w = (shape_h * norm_w_elem_bytes <= kMegaMaxCachedNormWBytes);
    const uint32_t stride_h_bytes = shape_h * sizeof(bfloat16_t);
    const uint32_t num_512_blocks = shape_h / 512;

    copy_gm_to_ubuf_align_v2(ub_scales, gm_hc_scale, 0, 1, 2 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
    copy_gm_to_ubuf_align_v2(ub_bases, gm_hc_base, 0, 1, kNumHCOutputs * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
    if (cache_norm_w) {
        copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight, 0, 1, shape_h * norm_w_elem_bytes, 0, 0, false,
                                 kL2LoadNormalLast, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    bool has_prev1 = false;
    uint32_t prev1_sub_m_idx = 0;
    uint32_t prev1_sub_actual_m = 0;
    uint32_t prev1_mix_slot = 0;
    bool has_prev2 = false;
    uint32_t prev2_sub_m_idx = 0;
    uint32_t prev2_sub_actual_m = 0;
    uint32_t wave_idx = 0;

    for (uint32_t m_block_idx = block_idx; m_block_idx < num_m_blocks; m_block_idx += grid_dim, ++wave_idx) {
        const uint32_t m_idx = m_block_idx * kBlockM;
        const uint32_t actual_m = (shape_m - m_idx < kBlockM) ? (shape_m - m_idx) : kBlockM;
        const uint32_t sub_m_offset = sub_idx * kSubBlockM;
        const uint32_t sub_m_idx = m_idx + sub_m_offset;
        const uint32_t sub_actual_m =
            (actual_m > sub_m_offset)
                ? (((actual_m - sub_m_offset) < kSubBlockM) ? (actual_m - sub_m_offset) : kSubBlockM)
                : 0;
        const uint32_t cur_mix_slot = wave_idx & 1;

        __gm__ bfloat16_t* gm_new_res_row = gm_residual_mid + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev1_new_res_row = gm_residual_mid + static_cast<uint64_t>(prev1_sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev1_y_row = gm_y + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h;
        __gm__ bfloat16_t* gm_prev2_y_row = gm_y + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h;

        // 1. Load post_mix & comb_mix, prepare 3-split BF16 l1_coeff ONCE for this M-block
        if (sub_actual_m > 0) {
            copy_gm_to_ubuf_align_v2(ub_post_mix, gm_post_mix + sub_m_idx * kNumRoutes, 0, 1,
                                     sub_actual_m * kNumRoutes * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep, 0, 0);
            copy_gm_to_ubuf_align_v2(ub_comb_mix, gm_comb_mix + sub_m_idx * kNumCombElems, 0, 1,
                                     sub_actual_m * kNumCombElems * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        vf_split_coeff_3x_bf16(ub_comb_mix, ub_post_mix, ub_coeff,
                               ub_comb_s0, ub_comb_s1, ub_comb_s2,
                               ub_post_s0, ub_post_s1, ub_post_s2);
        vf_zero_sqr_sums(ub_hc_sqr_sum, ub_rms_sqr_sum);
        if (sub_actual_m < kSubBlockM) {
            constexpr uint32_t kTotalNzElems = (kBlockK / kFracK16) * kNZMStride * kFracK16;
            med_t_bf16_split_h::vf_zero_ub_bf16(ub_nz[0], kTotalNzElems);
            med_t_bf16_split_h::vf_zero_ub_bf16(ub_nz[1], kTotalNzElems);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        if (sub_actual_m > 0) {
            vf_pack_coeff_3x_bf16_vec(ub_comb_s0, ub_comb_s1, ub_comb_s2, ub_post_s0, ub_post_s1, ub_post_s2, ub_coeff);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        if (m_block_idx > block_idx) {
            wait_intra_block(PIPE_MTE3, kFlagCoeffFree);
        }
        copy_ubuf_to_cbuf(l1_coeff + sub_idx * (kL1CoeffPerAivBytes / 2), ub_coeff,
                          0, 1, kL1CoeffPerAivBytes / 32, 0, 0);
        set_intra_block(PIPE_MTE3, sub_flag_hi | kFlagCoeffReady);
        // Wait for ub_coeff -> l1_coeff MTE3 to finish before ub_inter_res[0] aliases it!
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        // Prefetch h_step = 0 (256-wide!) of overlapped prev1 Phase 2b + prev2 Phase 2d
        if (has_prev1) {
            copy_gm_to_ubuf_align_v2(ub_inter_res[0], gm_prev1_new_res_row, 0, prev1_sub_actual_m * kNumRoutes,
                                     kBlockH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kBlockH * sizeof(bfloat16_t));
        }
        if (cache_norm_w && has_prev2) {
            copy_gm_to_ubuf_align_v2(ub_p2d[0], gm_prev2_y_row, 0, prev2_sub_actual_m,
                                     kBlockH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kBlockH * sizeof(bfloat16_t));
        }
        if (has_prev1 || (cache_norm_w && has_prev2)) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }

        // 2. Main H-loop (28 tiles of 256!)
        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t h_idx = h_step * kBlockH;
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
            const auto ev_p2 = (hb == 0) ? EVENT_ID2 : EVENT_ID3;
            const auto ev_nz = (hb == 0) ? EVENT_ID4 : EVENT_ID5;
            const auto ev_p2d = (hb == 0) ? EVENT_ID6 : EVENT_ID7;
            const uint32_t ready_ub = (hb == 0) ? kFlagUbNewResReady0 : kFlagUbNewResReady1;
            const uint32_t free_ub = (hb == 0) ? kFlagUbNewResFree0 : kFlagUbNewResFree1;
            const uint32_t ready_l1 = (hb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
            const uint32_t free_l1 = (hb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;

            // Prefetch next H-tile for prev1/prev2
            if ((has_prev1 || (cache_norm_w && has_prev2)) && (h_step + 1 < num_h_blocks)) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev_p2 = (next_hb == 0) ? EVENT_ID2 : EVENT_ID3;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, next_ev_p2);
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev_p2);
                }
                if (has_prev1) {
                    copy_gm_to_ubuf_align_v2(ub_inter_res[next_hb], gm_prev1_new_res_row + (h_step + 1) * kBlockH,
                                             0, prev1_sub_actual_m * kNumRoutes, kBlockH * sizeof(bfloat16_t),
                                             0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, kBlockH * sizeof(bfloat16_t));
                }
                if (cache_norm_w && has_prev2) {
                    copy_gm_to_ubuf_align_v2(ub_p2d[next_hb], gm_prev2_y_row + (h_step + 1) * kBlockH,
                                             0, prev2_sub_actual_m, kBlockH * sizeof(bfloat16_t),
                                             0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, kBlockH * sizeof(bfloat16_t));
                }
                set_flag(PIPE_MTE2, PIPE_V, next_ev_p2);
            }

            // Wait for AIC Post MAD Fixpipe to land ub_new_res[hb] (32 KB)
            wait_intra_block(PIPE_V, ready_ub);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev_nz);
            }
            if (sub_actual_m > 0) {
                vf_post_epilogue_pack_bf16_nz_256<kEnableSoftClamp>(
                    ub_new_res[hb], ub_nz[hb], ub_hc_sqr_sum, sub_actual_m, h_step == 0, soft_clamp_limit);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            if (h_step >= 2) {
                wait_intra_block(PIPE_MTE3, free_l1);
            }
            copy_ubuf_to_cbuf(l1_new_res[hb] + sub_m_offset * kFracK16, ub_nz[hb], 0,
                              kBlockK / kFracK16, kSubBlockM, 1, kSubBlockM);
            set_intra_block(PIPE_MTE3, sub_flag_hi | ready_l1);
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev_nz);
            }

            if (sub_actual_m > 0) {
                copy_ubuf_to_gm_align_v2(gm_new_res_row + h_idx, ub_new_res[hb], 0, sub_actual_m * kNumRoutes,
                                         kBlockH * sizeof(bfloat16_t), kL2StoreNormalLast, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
            }
            set_intra_block(PIPE_MTE3, sub_flag_hi | free_ub);

            // Overlapped 256-wide prev1 Phase 2b + prev2 Phase 2d
            if (has_prev1 || (cache_norm_w && has_prev2)) {
                wait_flag(PIPE_MTE2, PIPE_V, ev_p2);
            }
            if (has_prev1) {
                vf_pre_apply_mix<kBlockH>(ub_inter_res[hb], ub_mix_tmp[prev1_mix_slot], ub_inter_res[hb],
                                          ub_rms_sqr_sum, prev1_sub_actual_m, h_step == 0);
                set_flag(PIPE_V, PIPE_MTE3, ev_p2);
                wait_flag(PIPE_V, PIPE_MTE3, ev_p2);
                copy_ubuf_to_gm_align_v2(gm_prev1_y_row + h_idx, ub_inter_res[hb], 0, prev1_sub_actual_m,
                                         kBlockH * sizeof(bfloat16_t), kL2StoreNormalLast, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
            }
            if (cache_norm_w && has_prev2) {
                if constexpr (kStoreFP8) {
                    if (h_step >= 2) {
                        wait_flag(PIPE_MTE3, PIPE_V, ev_p2d);
                    }
                }
                vf_apply_rmsnorm_quant_256_fast<kNormWIsFp32, kStoreFP8, false, 16>(
                    ub_p2d[hb], ub_norm_w + static_cast<uint64_t>(h_idx) * norm_w_elem_bytes, ub_rms_inv,
                    ub_p2d[hb], ub_p2d_fp8[hb], ub_p2d_sf[hb], prev2_sub_actual_m);
                set_flag(PIPE_V, PIPE_MTE3, ev_p2d);
                wait_flag(PIPE_V, PIPE_MTE3, ev_p2d);
                copy_ubuf_to_gm_align_v2(gm_prev2_y_row + h_idx, ub_p2d[hb], 0, prev2_sub_actual_m,
                                         kBlockH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
                if constexpr (kStoreFP8) {
                    copy_ubuf_to_gm_align_v2(
                        gm_y_fp8 + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h + h_idx,
                        ub_p2d_fp8[hb], 0, prev2_sub_actual_m,
                        kBlockH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                        shape_h * sizeof(float8_e4m3_t), kBlockH * sizeof(float8_e4m3_t));
                    copy_ubuf_to_gm_align_v2(
                        gm_y_sf + static_cast<uint64_t>(prev2_sub_m_idx) * (shape_h / 64) + (h_idx / 64),
                        ub_p2d_sf[hb], 0, prev2_sub_actual_m,
                        4 * sizeof(uint16_t), kL2StoreNotAllocClean,
                        (shape_h / 64) * sizeof(uint16_t), 16 * sizeof(uint16_t));
                    if (h_step + 2 < num_h_blocks) {
                        set_flag(PIPE_MTE3, PIPE_V, ev_p2d);
                    }
                }
            }
            if ((has_prev1 || (cache_norm_w && has_prev2)) && (h_step + 2 < num_h_blocks)) {
                set_flag(PIPE_MTE3, PIPE_MTE2, ev_p2);
                set_flag(PIPE_V, PIPE_MTE2, ev_p2);
            }
        }

        // Drain last 2 l1_new_res free flags from AIC
        wait_intra_block(PIPE_MTE3, kFlagL1NewResFree0);
        wait_intra_block(PIPE_MTE3, kFlagL1NewResFree1);

        if (has_prev1) {
            pipe_barrier(PIPE_ALL);
            vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
            if (!cache_norm_w) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

                copy_gm_to_ubuf_align_v2(ub_p2d_in[0], gm_prev1_y_row, 0, prev1_sub_actual_m, 512 * sizeof(bfloat16_t),
                                         0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
                copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight, 0, 1, 512 * norm_w_elem_bytes, 0, 0, false,
                                         kL2LoadNormalLast, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                for (uint32_t h_step = 0; h_step < num_512_blocks; ++h_step) {
                    const uint32_t hb = h_step & 1;
                    const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;

                    if (h_step + 1 < num_512_blocks) {
                        const uint32_t next_hb = 1 - hb;
                        const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                        if (h_step + 1 >= 2) {
                            wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                        }
                        copy_gm_to_ubuf_align_v2(ub_p2d_in[next_hb], gm_prev1_y_row + (h_step + 1) * 512, 0,
                                                 prev1_sub_actual_m, 512 * sizeof(bfloat16_t), 0, 0, false,
                                                 kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
                        copy_gm_to_ubuf_align_v2(
                            ub_norm_w + next_hb * 2048,
                            gm_norm_weight + static_cast<uint64_t>((h_step + 1) * 512) * norm_w_elem_bytes,
                            0, 1, 512 * norm_w_elem_bytes, 0, 0, false, kL2LoadNormalLast, 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, next_ev);
                    }

                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    if (h_step >= 2) {
                        wait_flag(PIPE_MTE3, PIPE_V, ev);
                    }
                    vf_apply_rmsnorm_quant<kNormWIsFp32, 512, kStoreFP8>(
                        ub_p2d_in[hb], ub_norm_w + hb * 2048, ub_rms_inv,
                        ub_p2d_out[hb], ub_p2d_fp8_512[hb], ub_p2d_sf_512[hb], prev1_sub_actual_m);
                    if (h_step + 2 < num_512_blocks) {
                        set_flag(PIPE_V, PIPE_MTE2, ev);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);

                    copy_ubuf_to_gm_align_v2(gm_prev1_y_row + h_step * 512, ub_p2d_out[hb], 0, prev1_sub_actual_m,
                                             512 * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                             512 * sizeof(bfloat16_t));
                    if constexpr (kStoreFP8) {
                        copy_ubuf_to_gm_align_v2(
                            gm_y_fp8 + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h + h_step * 512,
                            ub_p2d_fp8_512[hb], 0, prev1_sub_actual_m,
                            512 * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                            shape_h * sizeof(float8_e4m3_t), 512 * sizeof(float8_e4m3_t));
                        copy_ubuf_to_gm_align_v2(
                            gm_y_sf + static_cast<uint64_t>(prev1_sub_m_idx) * (shape_h / 64) + (h_step * 512 / 64),
                            ub_p2d_sf_512[hb], 0, prev1_sub_actual_m,
                            8 * sizeof(uint16_t), kL2StoreNotAllocClean,
                            (shape_h / 64) * sizeof(uint16_t), 16 * sizeof(uint16_t));
                    }
                    if (h_step + 2 < num_512_blocks) {
                        set_flag(PIPE_MTE3, PIPE_V, ev);
                    }
                }
            }
            pipe_barrier(PIPE_ALL);
        }

        wait_intra_block(PIPE_V, kFlagMixesReady);
        pipe_barrier(PIPE_ALL);

        if (sub_actual_m > 0) {
            vf_compute_inv_rms(ub_hc_sqr_sum, ub_inv_rms, shape_h, rms_eps);
            pipe_barrier(PIPE_ALL);
            vf_compute_mixes<true>(ub_mixes_raw, ub_inv_rms, ub_scales, ub_bases, ub_mix_tmp[cur_mix_slot],
                                    ub_post_tmp, sub_actual_m, hc_eps, hc_post_mult_value);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            pipe_barrier(PIPE_ALL);
            set_intra_block(PIPE_S, sub_flag_hi | kFlagMixesConsumed);

            copy_ubuf_to_gm_align_v2(gm_post_next + static_cast<uint64_t>(sub_m_idx) * kNumRoutes,
                                     ub_post_tmp, 0, sub_actual_m, kNumRoutes * sizeof(float), kL2StoreNotAllocClean,
                                     kNumRoutes * sizeof(float), kNumHCOutputs * sizeof(float));
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        } else {
            pipe_barrier(PIPE_ALL);
            set_intra_block(PIPE_S, sub_flag_hi | kFlagMixesConsumed);
        }

        if (cache_norm_w) {
            prev2_sub_m_idx = prev1_sub_m_idx;
            prev2_sub_actual_m = prev1_sub_actual_m;
            has_prev2 = has_prev1;
        }
        prev1_sub_m_idx = sub_m_idx;
        prev1_sub_actual_m = sub_actual_m;
        prev1_mix_slot = cur_mix_slot;
        has_prev1 = (sub_actual_m > 0);
        pipe_barrier(PIPE_ALL);
    }

    // Epilogue 1: Drain prev2 Phase 2d (512-wide)
    if (cache_norm_w && has_prev2) {
        __gm__ bfloat16_t* gm_prev2_y_row = gm_y + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        copy_gm_to_ubuf_align_v2(ub_p2d_in[0], gm_prev2_y_row, 0, prev2_sub_actual_m, 512 * sizeof(bfloat16_t),
                                 0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t h_step = 0; h_step < num_512_blocks; ++h_step) {
            const uint32_t h_idx = h_step * 512;
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;

            if (h_step + 1 < num_512_blocks) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_p2d_in[next_hb], gm_prev2_y_row + (h_step + 1) * 512, 0,
                                         prev2_sub_actual_m, 512 * sizeof(bfloat16_t), 0, 0, false,
                                         kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            vf_apply_rmsnorm_quant<kNormWIsFp32, 512, kStoreFP8>(
                ub_p2d_in[hb], ub_norm_w + static_cast<uint64_t>(h_idx) * norm_w_elem_bytes, ub_rms_inv,
                ub_p2d_out[hb], ub_p2d_fp8_512[hb], ub_p2d_sf_512[hb], prev2_sub_actual_m);
            if (h_step + 2 < num_512_blocks) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            copy_ubuf_to_gm_align_v2(gm_prev2_y_row + h_idx, ub_p2d_out[hb], 0, prev2_sub_actual_m,
                                     512 * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     512 * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8 + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h + h_idx,
                    ub_p2d_fp8_512[hb], 0, prev2_sub_actual_m,
                    512 * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), 512 * sizeof(float8_e4m3_t));
                copy_ubuf_to_gm_align_v2(
                    gm_y_sf + static_cast<uint64_t>(prev2_sub_m_idx) * (shape_h / 64) + (h_idx / 64),
                    ub_p2d_sf_512[hb], 0, prev2_sub_actual_m,
                    8 * sizeof(uint16_t), kL2StoreNotAllocClean,
                    (shape_h / 64) * sizeof(uint16_t), 16 * sizeof(uint16_t));
            }
            if (h_step + 2 < num_512_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
        }
        pipe_barrier(PIPE_ALL);
    }

    // Epilogue 2: Drain prev1 (Phase 2b 256-wide + Phase 2c + Phase 2d 512-wide)
    if (has_prev1) {
        __gm__ bfloat16_t* gm_prev_new_res_row = gm_residual_mid + static_cast<uint64_t>(prev1_sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev_y_row = gm_y + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h;

        vf_zero_sqr_sum(ub_rms_sqr_sum);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        copy_gm_to_ubuf_align_v2(ub_p2_res[0], gm_prev_new_res_row, 0, prev1_sub_actual_m * kNumRoutes,
                                 kBlockH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                 stride_h_bytes, kBlockH * sizeof(bfloat16_t));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t h_idx = h_step * kBlockH;
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;

            if (h_step + 1 < num_h_blocks) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_p2_res[next_hb], gm_prev_new_res_row + (h_step + 1) * kBlockH,
                                         0, prev1_sub_actual_m * kNumRoutes, kBlockH * sizeof(bfloat16_t),
                                         0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            vf_pre_apply_mix<kBlockH>(ub_p2_res[hb], ub_mix_tmp[prev1_mix_slot], ub_p2_li[hb], ub_rms_sqr_sum,
                                      prev1_sub_actual_m, h_step == 0);
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            copy_ubuf_to_gm_align_v2(gm_prev_y_row + h_idx, ub_p2_li[hb], 0, prev1_sub_actual_m,
                                     kBlockH * sizeof(bfloat16_t), kL2StoreNormalLast, stride_h_bytes,
                                     kBlockH * sizeof(bfloat16_t));
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
        }
        pipe_barrier(PIPE_ALL);

        vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        copy_gm_to_ubuf_align_v2(ub_p2d_in[0], gm_prev_y_row, 0, prev1_sub_actual_m, 512 * sizeof(bfloat16_t),
                                 0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
        if (!cache_norm_w) {
            copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight, 0, 1, 512 * norm_w_elem_bytes, 0, 0, false,
                                     kL2LoadNormalLast, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t h_step = 0; h_step < num_512_blocks; ++h_step) {
            const uint32_t h_idx = h_step * 512;
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;

            if (h_step + 1 < num_512_blocks) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_p2d_in[next_hb], gm_prev_y_row + (h_step + 1) * 512, 0,
                                         prev1_sub_actual_m, 512 * sizeof(bfloat16_t), 0, 0, false,
                                         kL2LoadNotAllocKeep, stride_h_bytes, 512 * sizeof(bfloat16_t));
                if (!cache_norm_w) {
                    copy_gm_to_ubuf_align_v2(
                        ub_norm_w + next_hb * 2048,
                        gm_norm_weight + static_cast<uint64_t>((h_step + 1) * 512) * norm_w_elem_bytes,
                        0, 1, 512 * norm_w_elem_bytes, 0, 0, false, kL2LoadNormalLast, 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            const __ubuf__ uint8_t* w_ptr = cache_norm_w
                ? (ub_norm_w + static_cast<uint64_t>(h_idx) * norm_w_elem_bytes)
                : (ub_norm_w + hb * 2048);
            vf_apply_rmsnorm_quant<kNormWIsFp32, 512, kStoreFP8>(
                ub_p2d_in[hb], w_ptr, ub_rms_inv,
                ub_p2d_out[hb], ub_p2d_fp8_512[hb], ub_p2d_sf_512[hb], prev1_sub_actual_m);
            if (h_step + 2 < num_512_blocks) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            copy_ubuf_to_gm_align_v2(gm_prev_y_row + h_idx, ub_p2d_out[hb], 0, prev1_sub_actual_m,
                                     512 * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     512 * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8 + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h + h_idx,
                    ub_p2d_fp8_512[hb], 0, prev1_sub_actual_m,
                    512 * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), 512 * sizeof(float8_e4m3_t));
                copy_ubuf_to_gm_align_v2(
                    gm_y_sf + static_cast<uint64_t>(prev1_sub_m_idx) * (shape_h / 64) + (h_idx / 64),
                    ub_p2d_sf_512[hb], 0, prev1_sub_actual_m,
                    8 * sizeof(uint16_t), kL2StoreNotAllocClean,
                    (shape_h / 64) * sizeof(uint16_t), 16 * sizeof(uint16_t));
            }
            if (h_step + 2 < num_512_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
        }
        pipe_barrier(PIPE_ALL);
    }
#endif
}

// ============================================================================
// mega_fast_m16: kBlockM = 16 (kSubBlockM = 8) optimized for T = 513..4096, H <= 7168
//   - 2x more waves/core (4 waves/core at T=2048, H=7168) -> cuts Epilogue from 100% P2d + 50% P2b to 25%
//   - Full H <= 7168 layer_input cached in UB (ub_li_cache = 112 KB) -> ZERO intermediate y GM round-trip
//   - Double-buffered ub_mixes_raw[2] + early Fixpipe -> removes wave-boundary AIC stall
//   - Coalesced ub_sf_all -> 1 single 2D SF DMA per M-block when kStoreFP8=true
//   - Separate l1_fn0[2]/l1_fn1[2] -> ZERO extra pack_fn_hilo_kernel launch when fn0/fn1 provided
// ============================================================================
namespace mega_fast_m16 {

constexpr uint32_t kBlockM = 16;
constexpr uint32_t kSubBlockM = kBlockM / kNumSubAIVs;  // 8
constexpr uint32_t kBlockH = 256;
constexpr uint32_t kBlockK = kNumRoutes * kBlockH;      // 1024
constexpr uint32_t kMadK = 256;
constexpr uint32_t kFracK16 = 16;
constexpr uint32_t kNZMStride = kSubBlockM + 1;         // 9

constexpr uint32_t kPostMadM = 16;   // 4 tokens x 4 routes
constexpr uint32_t kPostMadN = 256;  // kBlockH = 256
constexpr uint32_t kPostMadK = 32;   // 16 residual + 16 x
constexpr uint32_t kNumPostMadsPerAIV = 2;
constexpr uint32_t kNumPostSplits = 3;
constexpr uint32_t kResXStages = 3;

// Intra-block synchronization flags (all <= 15)
constexpr uint32_t kFlagCoeffReady = 1;
constexpr uint32_t kFlagCoeffFree = 2;
constexpr uint32_t kFlagUbNewResReady0 = 3;
constexpr uint32_t kFlagUbNewResReady1 = 4;
constexpr uint32_t kFlagUbNewResFree0 = 5;
constexpr uint32_t kFlagUbNewResFree1 = 6;
constexpr uint32_t kFlagL1NewResReady0 = 7;
constexpr uint32_t kFlagL1NewResReady1 = 8;
constexpr uint32_t kFlagL1NewResFree0 = 9;
constexpr uint32_t kFlagL1NewResFree1 = 10;
constexpr uint32_t kFlagMixesReady = 11;
constexpr uint32_t kFlagMixesConsumed = 12;

// L1 Layout (Total = 331,776 B = 324 KB <= 524,288 B)
constexpr uint32_t kL1CoeffPerAivBytes = kNumPostMadsPerAIV * kNumPostSplits * kPostMadM * kPostMadK * 2;  // 6,144 B
constexpr uint32_t kL1CoeffBytes = 2 * kL1CoeffPerAivBytes;                                                // 12,288 B
constexpr uint32_t kL1ResBytes = kBlockM * kNumRoutes * kBlockH * 2;                                       // 32,768 B
constexpr uint32_t kL1XBytes = kBlockM * kBlockH * 2;                                                      // 8,192 B
constexpr uint32_t kL1NewResBytes = kBlockM * kBlockK * 2;                                                 // 32,768 B
constexpr uint32_t kL1FnBytes = kBlockN * kBlockK * 2;                                                     // 32,768 B

constexpr uint32_t kL1CoeffOffset = 0;
constexpr uint32_t kL1ResOffset0 = kL1CoeffOffset + kL1CoeffBytes;             // 12,288 (3 stages)
constexpr uint32_t kL1XOffset0 = kL1ResOffset0 + kResXStages * kL1ResBytes;    // 110,592 (3 stages)
constexpr uint32_t kL1NewResOffset0 = kL1XOffset0 + kResXStages * kL1XBytes;   // 135,168
constexpr uint32_t kL1NewResOffset1 = kL1NewResOffset0 + kL1NewResBytes;      // 167,936
constexpr uint32_t kL1Fn0Offset0 = kL1NewResOffset1 + kL1NewResBytes;         // 200,704
constexpr uint32_t kL1Fn0Offset1 = kL1Fn0Offset0 + kL1FnBytes;                // 233,472
constexpr uint32_t kL1Fn1Offset0 = kL1Fn0Offset1 + kL1FnBytes;                // 266,240
constexpr uint32_t kL1Fn1Offset1 = kL1Fn1Offset0 + kL1FnBytes;                // 299,008

// L0A Layout (24 KB <= 64 KB): Post [2 x 3 KB] + Prenorm [2 x 8 KB]
constexpr uint32_t kL0APostStageBytes = kNumPostSplits * kPostMadM * kPostMadK * 2;  // 3,072 B
constexpr uint32_t kL0APrenormOffset0 = 8192;
constexpr uint32_t kL0APrenormStageBytes = kBlockM * kMadK * 2;                      // 8,192 B

// L0B Layout (64 KB == 64 KB): Post [2 x 16 KB] + Prenorm [4 x 8 KB]
constexpr uint32_t kL0BPostStageBytes = kPostMadK * kPostMadN * 2;                   // 16,384 B
constexpr uint32_t kL0BPrenormOffset0 = 2 * kL0BPostStageBytes;                      // 32,768 B
constexpr uint32_t kL0BPrenormStageBytes = kBlockN * kMadK * 2;                      // 8,192 B

// L0C Layout (36 KB <= 128 KB): Prenorm [1 KB] + Post [2 x 16 KB]
constexpr uint32_t kL0CPrenormOffset = 0;
constexpr uint32_t kL0CPostOffset0 = 4096;
constexpr uint32_t kL0CPostStageBytes = kPostMadM * kPostMadN * 4;                   // 16,384 B

// UB Layout (all 256B-aligned, Total = 250,880 B <= 253,952 B, covers H <= 7168 in bf16)
constexpr uint32_t kMegaM16MaxCachedNormWBytes = 15360;
constexpr uint32_t kMaxHTiles = 28;  // 28 * 256 = 7168
constexpr uint32_t kUbPostMixOffset = 0;                               // 256 B
constexpr uint32_t kUbCombMixOffset = kUbPostMixOffset + 256;          // 1,024 B
constexpr uint32_t kUbMixesRaw0Offset = kUbCombMixOffset + 1024;       // 256 B (slot 0)
constexpr uint32_t kUbMixesRaw1Offset = kUbMixesRaw0Offset + 256;      // 256 B (slot 1)
constexpr uint32_t kUbMixTmp0Offset = kUbMixesRaw1Offset + 256;        // 256 B
constexpr uint32_t kUbMixTmp1Offset = kUbMixTmp0Offset + 256;          // 256 B
constexpr uint32_t kUbPostTmpOffset = kUbMixTmp1Offset + 256;          // 256 B
constexpr uint32_t kUbHcSqrSumOffset = kUbPostTmpOffset + 256;         // 256 B
constexpr uint32_t kUbRmsSqrSumOffset = kUbHcSqrSumOffset + 256;       // 256 B
constexpr uint32_t kUbInvRmsOffset = kUbRmsSqrSumOffset + 256;         // 256 B
constexpr uint32_t kUbRmsInvOffset = kUbInvRmsOffset + 256;            // 256 B
constexpr uint32_t kUbScalesOffset = kUbRmsInvOffset + 256;            // 256 B
constexpr uint32_t kUbBasesOffset = kUbScalesOffset + 256;             // 256 B
constexpr uint32_t kUbNormWOffset = kUbBasesOffset + 256;              // 15,360 B
constexpr uint32_t kUbScratchBase = kUbNormWOffset + kMegaM16MaxCachedNormWBytes;  // 19,456 B

constexpr uint32_t kUbNewRes256Bytes = kSubBlockM * kNumRoutes * kBlockH * 2;          // 16,384 B
constexpr uint32_t kUbNz256Bytes = (kBlockK / kFracK16) * kNZMStride * kFracK16 * 2;   // 18,432 B
constexpr uint32_t kUbLiTileBytes = kSubBlockM * kBlockH * 2;                          // 4,096 B
constexpr uint32_t kUbLiCacheBytes = kMaxHTiles * kUbLiTileBytes;                      // 114,688 B
constexpr uint32_t kUbP2dOutBytes = kSubBlockM * kBlockH * 2;                          // 4,096 B
constexpr uint32_t kUbP2dFp8Bytes = kSubBlockM * kBlockH * sizeof(uint8_t);            // 2,048 B
constexpr uint32_t kUbSfAllBytes = kSubBlockM * 128 * sizeof(uint16_t);                // 2,048 B

constexpr uint32_t kUbNewRes0Offset = kUbScratchBase;                                  // 32,768 B (2 x 16 KB)
constexpr uint32_t kUbNz0Offset = kUbNewRes0Offset + 2 * kUbNewRes256Bytes;            // 36,864 B (2 x 18 KB)
constexpr uint32_t kUbInterRes0Offset = kUbNz0Offset + 2 * kUbNz256Bytes;              // 32,768 B (2 x 16 KB)
constexpr uint32_t kUbLiCacheOffset = kUbInterRes0Offset + 2 * kUbNewRes256Bytes;      // 114,688 B
constexpr uint32_t kUbP2dOut0Offset = kUbLiCacheOffset + kUbLiCacheBytes;              // 8,192 B (2 x 4 KB)
constexpr uint32_t kUbP2dFp80Offset = kUbP2dOut0Offset + 2 * kUbP2dOutBytes;           // 4,096 B (2 x 2 KB)
constexpr uint32_t kUbSfAllOffset = kUbP2dFp80Offset + 2 * kUbP2dFp8Bytes;             // 2,048 B
// Total UB = 250,880 B <= 253,952 B!

// Coeff scratch aliases ub_inter_res[0] (used ONLY before prev1 prefetch!)
constexpr uint32_t kUbCoeffOffset = kUbInterRes0Offset;                                // 6,144 B
constexpr uint32_t kUbCoeffTmpOffset = kUbCoeffOffset + kL1CoeffPerAivBytes;           // 1,024 B

#if defined(__DAV_VEC__)

__simd_vf__ inline void vf_split_coeff_3x_bf16_m16(
    __ubuf__ const float* ub_comb_mix,
    __ubuf__ const float* ub_post_mix,
    __ubuf__ bfloat16_t* ub_comb_s0,
    __ubuf__ bfloat16_t* ub_comb_s1,
    __ubuf__ bfloat16_t* ub_comb_s2,
    __ubuf__ bfloat16_t* ub_post_s0,
    __ubuf__ bfloat16_t* ub_post_s1,
    __ubuf__ bfloat16_t* ub_post_s2) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);

    for (uint32_t i = 0; i < 128; i += 64) {
        vector_f32 rem, hi;
        vector_bf16 b0, b1, b2;
        vlds(rem, const_cast<__ubuf__ float*>(ub_comb_mix + i), 0, __cce_simd::NORM);
        vcvt(b0, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b1, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b2, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsts(b0, ub_comb_s0 + i, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b1, ub_comb_s1 + i, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b2, ub_comb_s2 + i, 0, __cce_simd::PK_B32, mask_b32);
    }

    {
        vector_f32 rem, hi;
        vector_bf16 b0, b1, b2;
        vlds(rem, const_cast<__ubuf__ float*>(ub_post_mix), 0, __cce_simd::NORM);
        vcvt(b0, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b1, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vcvt(hi, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsub(rem, rem, hi, mask_b32);
        vcvt(b2, rem, mask_b32, __cce_simd::ROUND_R, __cce_simd::RS_ENABLE,
             __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
        vsts(b0, ub_post_s0, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b1, ub_post_s1, 0, __cce_simd::PK_B32, mask_b32);
        vsts(b2, ub_post_s2, 0, __cce_simd::PK_B32, mask_b32);
    }
}

#define MHC_M16_GATHER_HALF(IDX, KEEP, SRC_PTR, DST_PTR)                                             \
    vgather2(gath, const_cast<__ubuf__ bfloat16_t*>(SRC_PTR), (vector_u16&)IDX, mask_b16);           \
    vsel((vector_u16&)gath, (vector_u16&)gath, (vector_u16&)zero_b, KEEP);                           \
    vsts(gath, DST_PTR, 0, __cce_simd::NORM_B16, mask_b16);

__simd_vf__ inline void vf_pack_coeff_3x_bf16_vec_m16(
    __ubuf__ const bfloat16_t* ub_comb_s0,
    __ubuf__ const bfloat16_t* ub_comb_s1,
    __ubuf__ const bfloat16_t* ub_comb_s2,
    __ubuf__ const bfloat16_t* ub_post_s0,
    __ubuf__ const bfloat16_t* ub_post_s1,
    __ubuf__ const bfloat16_t* ub_post_s2,
    __ubuf__ bfloat16_t* ub_coeff,
    uint32_t sub_idx) {
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    vector_s16 zero, c3m, fifteen, three, eight;
    vbr(zero, static_cast<int16_t>(0));
    vbr(c3m, static_cast<int16_t>(-4));  // 0xFFFC
    vbr(fifteen, static_cast<int16_t>(15));
    vbr(three, static_cast<int16_t>(3));
    vbr(eight, static_cast<int16_t>(8));
    vector_bf16 zero_b;
    vbr(zero_b, static_cast<bfloat16_t>(0.0f));
    vector_bf16 gath;

    vector_s16 lane, c;
    vci(lane, static_cast<int16_t>(0), __cce_simd::INC_ORDER);
    vand(c, lane, fifteen, mask_b16);
    // rows 0..7
    vector_s16 idx_x0, tl0, jj0, d0, t0, dm0, ct0, idx_res0;
    vector_bool keep_res0;
    vshrs(idx_x0, lane, static_cast<int16_t>(4), mask_b16);
    vshrs(tl0, idx_x0, static_cast<int16_t>(2), mask_b16);
    vand(jj0, idx_x0, three, mask_b16);
    vshls(t0, tl0, static_cast<int16_t>(2), mask_b16);
    vsub(d0, c, t0, mask_b16);
    vsub(ct0, c, tl0, mask_b16);
    vand(dm0, d0, c3m, mask_b16);
    vcmps_eq(keep_res0, dm0, static_cast<int16_t>(0), mask_b16);
    vshls(d0, d0, static_cast<int16_t>(2), mask_b16);
    vshls(t0, tl0, static_cast<int16_t>(4), mask_b16);
    vadd(idx_res0, t0, d0, mask_b16);
    vadd(idx_res0, idx_res0, jj0, mask_b16);
    vsel((vector_u16&)idx_res0, (vector_u16&)idx_res0, (vector_u16&)zero, keep_res0);
    // rows 8..15
    vector_s16 idx_x1, tl1, jj1, d1, t1, dm1, ct1, idx_res1;
    vector_bool keep_res1;
    vshrs(idx_x1, lane, static_cast<int16_t>(4), mask_b16);
    vadd(idx_x1, idx_x1, eight, mask_b16);
    vshrs(tl1, idx_x1, static_cast<int16_t>(2), mask_b16);
    vand(jj1, idx_x1, three, mask_b16);
    vshls(t1, tl1, static_cast<int16_t>(2), mask_b16);
    vsub(d1, c, t1, mask_b16);
    vsub(ct1, c, tl1, mask_b16);
    vand(dm1, d1, c3m, mask_b16);
    vcmps_eq(keep_res1, dm1, static_cast<int16_t>(0), mask_b16);
    vshls(d1, d1, static_cast<int16_t>(2), mask_b16);
    vshls(t1, tl1, static_cast<int16_t>(4), mask_b16);
    vadd(idx_res1, t1, d1, mask_b16);
    vadd(idx_res1, idx_res1, jj1, mask_b16);
    vsel((vector_u16&)idx_res1, (vector_u16&)idx_res1, (vector_u16&)zero, keep_res1);

    const int16_t x_col_base = static_cast<int16_t>(sub_idx * kSubBlockM);
    // ---- group 0 (local tokens 0..3): x-column = x_col_base + 0 + tl ----
    vector_s16 g4_0, gx_0;
    vector_bool keep_x0_0, keep_x1_0;
    vbr(g4_0, x_col_base);
    vsub(gx_0, ct0, g4_0, mask_b16);
    vcmps_eq(keep_x0_0, gx_0, static_cast<int16_t>(0), mask_b16);
    vsub(gx_0, ct1, g4_0, mask_b16);
    vcmps_eq(keep_x1_0, gx_0, static_cast<int16_t>(0), mask_b16);
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 0, ub_coeff + 0)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 0, ub_coeff + 128)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s0 + 0, ub_coeff + 256)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s0 + 0, ub_coeff + 384)
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 0, ub_coeff + 512)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 0, ub_coeff + 640)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s1 + 0, ub_coeff + 768)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s1 + 0, ub_coeff + 896)
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 0, ub_coeff + 1024)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 0, ub_coeff + 1152)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_0, ub_post_s2 + 0, ub_coeff + 1280)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_0, ub_post_s2 + 0, ub_coeff + 1408)
    // ---- group 1 (local tokens 4..7): x-column = x_col_base + 4 + tl ----
    vector_s16 g4_1, gx_1;
    vector_bool keep_x0_1, keep_x1_1;
    vbr(g4_1, static_cast<int16_t>(x_col_base + 4));
    vsub(gx_1, ct0, g4_1, mask_b16);
    vcmps_eq(keep_x0_1, gx_1, static_cast<int16_t>(0), mask_b16);
    vsub(gx_1, ct1, g4_1, mask_b16);
    vcmps_eq(keep_x1_1, gx_1, static_cast<int16_t>(0), mask_b16);
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s0 + 64, ub_coeff + 1536)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s0 + 64, ub_coeff + 1664)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s0 + 16, ub_coeff + 1792)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s0 + 16, ub_coeff + 1920)
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s1 + 64, ub_coeff + 2048)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s1 + 64, ub_coeff + 2176)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s1 + 16, ub_coeff + 2304)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s1 + 16, ub_coeff + 2432)
    MHC_M16_GATHER_HALF(idx_res0, keep_res0, ub_comb_s2 + 64, ub_coeff + 2560)
    MHC_M16_GATHER_HALF(idx_res1, keep_res1, ub_comb_s2 + 64, ub_coeff + 2688)
    MHC_M16_GATHER_HALF(idx_x0, keep_x0_1, ub_post_s2 + 16, ub_coeff + 2816)
    MHC_M16_GATHER_HALF(idx_x1, keep_x1_1, ub_post_s2 + 16, ub_coeff + 2944)
}
#undef MHC_M16_GATHER_HALF

template <bool kEnableSoftClamp>
__simd_vf__ inline void vf_post_epilogue_pack_bf16_nz_256_m16(
    __ubuf__ bfloat16_t* ub_new_res,
    __ubuf__ bfloat16_t* ub_nz_bf16,
    __ubuf__ float* ub_hc_sqr_sum,
    uint32_t sub_actual_m,
    bool is_first_h,
    float soft_clamp_limit) {
    const vector_bool mask_b32 = pset_b32(__cce_simd::PAT_ALL);
    const vector_bool mask_b16 = pset_b16(__cce_simd::PAT_ALL);
    constexpr int32_t kNzStoreCfg = static_cast<int32_t>(kNZMStride << 16);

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

        for (uint32_t j = 0; j < kNumRoutes; ++j) {
            __ubuf__ bfloat16_t* row_ptr = ub_new_res + (t * kNumRoutes + j) * kBlockH;
            if constexpr (kEnableSoftClamp) {
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t h_off = c * 64;
                    vector_bf16 by;
                    vector_f32 vy, vz, ve, vnum, vden, vt;
                    vlds(by, row_ptr + h_off, 0, __cce_simd::UNPK_B16);
                    vcvt(vy, by, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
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
                    vsts(by, row_ptr + h_off, 0, __cce_simd::PK_B32, mask_b32);
                    vmula(sq_acc, vy, vy, mask_b32);
                }
                mem_bar(__cce_simd::VST_VLD);
                vector_bf16 v0, v1;
                vlds(v0, row_ptr + 0, 0, __cce_simd::NORM);
                vlds(v1, row_ptr + 128, 0, __cce_simd::NORM);
                __ubuf__ bfloat16_t* nz0 = ub_nz_bf16 + (j * 16 + 0) * kNZMStride * kFracK16 + t * kFracK16;
                __ubuf__ bfloat16_t* nz1 = ub_nz_bf16 + (j * 16 + 8) * kNZMStride * kFracK16 + t * kFracK16;
                vsstb(v0, nz0, kNzStoreCfg, mask_b16);
                vsstb(v1, nz1, kNzStoreCfg, mask_b16);
            } else {
                vector_bf16 v0, v1, b0, b1, b2, b3;
                vector_f32 f0, f1, f2, f3;
                vlds(v0, row_ptr + 0, 0, __cce_simd::NORM);
                vlds(v1, row_ptr + 128, 0, __cce_simd::NORM);
                __ubuf__ bfloat16_t* nz0 = ub_nz_bf16 + (j * 16 + 0) * kNZMStride * kFracK16 + t * kFracK16;
                __ubuf__ bfloat16_t* nz1 = ub_nz_bf16 + (j * 16 + 8) * kNZMStride * kFracK16 + t * kFracK16;
                vsstb(v0, nz0, kNzStoreCfg, mask_b16);
                vsstb(v1, nz1, kNzStoreCfg, mask_b16);

                vlds(b0, row_ptr + 0, 0, __cce_simd::UNPK_B16);
                vlds(b1, row_ptr + 64, 0, __cce_simd::UNPK_B16);
                vlds(b2, row_ptr + 128, 0, __cce_simd::UNPK_B16);
                vlds(b3, row_ptr + 192, 0, __cce_simd::UNPK_B16);
                vcvt(f0, b0, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f1, b1, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f2, b2, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vcvt(f3, b3, mask_b16, __cce_simd::PART_EVEN, __cce_simd::MODE_ZEROING);
                vmula(sq_acc, f0, f0, mask_b32);
                vmula(sq_acc, f1, f1, mask_b32);
                vmula(sq_acc, f2, f2, mask_b32);
                vmula(sq_acc, f3, f3, mask_b32);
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

#endif  // defined(__DAV_VEC__)

}  // namespace mega_fast_m16

template <bool kEnableSoftClamp, bool kStoreFP8 = false>
__global__ __mix__(1, 2) void fused_mhc_post_ihc_pre_mega_fast_m16_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ bfloat16_t* gm_residual,
    __gm__ float* gm_post_mix,
    __gm__ float* gm_comb_mix,
    __gm__ bfloat16_t* gm_fn0,
    __gm__ bfloat16_t* gm_fn1,
    __gm__ float* gm_hc_scale,
    __gm__ float* gm_hc_base,
    __gm__ uint8_t* gm_norm_weight,
    __gm__ bfloat16_t* gm_y,
    __gm__ bfloat16_t* gm_residual_mid,
    __gm__ float* gm_post_next,
    __gm__ float8_e4m3_t* gm_y_fp8,
    __gm__ uint16_t* gm_y_sf,
    uint32_t shape_m,
    uint32_t shape_h,
    float norm_eps,
    float rms_eps,
    float hc_eps,
    float hc_post_mult_value,
    float soft_clamp_limit) {
    using namespace mega_fast_m16;
    const uint32_t num_m_blocks = (shape_m + kBlockM - 1) / kBlockM;
    const uint32_t grid_dim = static_cast<uint32_t>(get_block_num());
    const uint32_t block_idx = static_cast<uint32_t>(get_block_idx());
    const uint32_t num_h_blocks = shape_h / kBlockH;

#if defined(__DAV_CUBE__)
    auto l1_coeff = (__cbuf__ bfloat16_t*)get_imm(kL1CoeffOffset);
    __cbuf__ bfloat16_t* l1_res[3] = {(__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0 + kL1ResBytes),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1ResOffset0 + 2 * kL1ResBytes)};
    __cbuf__ bfloat16_t* l1_x[3] = {(__cbuf__ bfloat16_t*)get_imm(kL1XOffset0),
                                    (__cbuf__ bfloat16_t*)get_imm(kL1XOffset0 + kL1XBytes),
                                    (__cbuf__ bfloat16_t*)get_imm(kL1XOffset0 + 2 * kL1XBytes)};
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};
    __cbuf__ bfloat16_t* l1_fn0[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn0Offset1)};
    __cbuf__ bfloat16_t* l1_fn1[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset0),
                                      (__cbuf__ bfloat16_t*)get_imm(kL1Fn1Offset1)};

    __ca__ bfloat16_t* l0a_post[2] = {(__ca__ bfloat16_t*)get_imm(0),
                                      (__ca__ bfloat16_t*)get_imm(kL0APostStageBytes)};
    __ca__ bfloat16_t* l0a_prenorm[2] = {(__ca__ bfloat16_t*)get_imm(kL0APrenormOffset0),
                                         (__ca__ bfloat16_t*)get_imm(kL0APrenormOffset0 + kL0APrenormStageBytes)};
    __cb__ bfloat16_t* l0b_post[2] = {(__cb__ bfloat16_t*)get_imm(0),
                                      (__cb__ bfloat16_t*)get_imm(kL0BPostStageBytes)};
    __cb__ bfloat16_t* l0b_prenorm[4] = {(__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0),
                                         (__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0 + kL0BPrenormStageBytes),
                                         (__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0 + 2 * kL0BPrenormStageBytes),
                                         (__cb__ bfloat16_t*)get_imm(kL0BPrenormOffset0 + 3 * kL0BPrenormStageBytes)};
    auto l0c_prenorm = (__cc__ float*)get_imm(kL0CPrenormOffset);
    __cc__ float* l0c_post[2] = {(__cc__ float*)get_imm(kL0CPostOffset0),
                                 (__cc__ float*)get_imm(kL0CPostOffset0 + kL0CPostStageBytes)};

    __ubuf__ bfloat16_t* ub_new_res_dst[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset),
                                              (__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset + kUbNewRes256Bytes)};
    __ubuf__ float* ub_mixes_raw_dst[2] = {(__ubuf__ float*)get_imm(kUbMixesRaw0Offset),
                                           (__ubuf__ float*)get_imm(kUbMixesRaw1Offset)};

    // Zero all 4 L1 fn buffers (128 KB) once so rows 8..15 stay 0
    constexpr uint64_t kFillFnCfg = uint64_t{1} | (uint64_t{(4 * kL1FnBytes) / 32} << 16);
    create_cbuf_matrix(l1_fn0[0], kFillFnCfg, uint32_t{0});
    pipe_barrier(PIPE_MTE2);

    constexpr uint64_t kL1FnBatchBlocks = (kBlockN * kBlockH * sizeof(bfloat16_t)) / 32;  // 256
    constexpr uint64_t kMte2FnNzPara =
        uint64_t{kNumRoutes} | (uint64_t{1} << 16) | (uint64_t{kBlockN} << 32) | (kL1FnBatchBlocks << 48);
    constexpr uint64_t kMte2ResNzPara = uint64_t{1} | (uint64_t{1} << 16) | (uint64_t{kBlockM * kNumRoutes} << 32);
    constexpr uint64_t kMte2XNzPara = uint64_t{1} | (uint64_t{1} << 16) | (uint64_t{kBlockM} << 32);
    constexpr uint64_t kFillResCfg = uint64_t{1} | (uint64_t{kL1ResBytes / 32} << 16);
    constexpr uint64_t kFillXCfg = uint64_t{1} | (uint64_t{kL1XBytes / 32} << 16);
    constexpr uint32_t kNumKSteps = kBlockK / kMadK;  // 4

    auto load_res_x_mte2 = [&](uint32_t m_idx, uint32_t actual_m, uint32_t h_idx, uint32_t rb) __aicore__ {
        if (actual_m < kBlockM) {
            create_cbuf_matrix(l1_res[rb], kFillResCfg, uint32_t{0});
            create_cbuf_matrix(l1_x[rb], kFillXCfg, uint32_t{0});
            pipe_barrier(PIPE_MTE2);
        }
        set_mte2_nz_para(kMte2ResNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_res[rb], gm_residual + static_cast<uint64_t>(m_idx) * kNumRoutes * shape_h + h_idx,
            0, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), kL2LoadNotAllocKeep,
            actual_m * kNumRoutes, kBlockH, 0, false);
        set_mte2_nz_para(kMte2XNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_x[rb], gm_x + static_cast<uint64_t>(m_idx) * shape_h + h_idx,
            0, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), kL2LoadNotAllocKeep,
            actual_m, kBlockH, 0, false);
    };

    auto load_fn_mte2 = [&](uint32_t h_idx, uint32_t fn_slot) __aicore__ {
        set_mte2_nz_para(kMte2FnNzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn0[fn_slot], gm_fn0 + h_idx, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kBlockH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
        copy_gm_to_cbuf_multi_nd2nz(
            l1_fn1[fn_slot], gm_fn1 + h_idx, 0, static_cast<uint64_t>(kNumRoutes) * shape_h * sizeof(bfloat16_t),
            kL2LoadNormalLast, kNumHCOutputs, kBlockH, static_cast<uint64_t>(shape_h) * sizeof(bfloat16_t), false);
    };

    auto run_prenorm = [&](uint32_t ph_step, uint32_t& global_k_step) __aicore__ {
        const uint32_t phb = ph_step & 1;
        const auto ev_fn = (phb == 0) ? EVENT_ID4 : EVENT_ID5;
        const uint32_t ready_l1 = (phb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
        const uint32_t free_l1 = (phb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;

        wait_intra_block(PIPE_MTE1, ready_l1);
        wait_intra_block(PIPE_MTE1, 16 | ready_l1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);

        for (uint32_t k_step = 0; k_step < kNumKSteps; ++k_step) {
            const uint32_t k_idx = k_step * kMadK;
            const uint32_t kb = global_k_step & 1;
            const auto ev_k = (kb == 0) ? EVENT_ID4 : EVENT_ID5;
            const auto ev_k_b1 = (kb == 0) ? EVENT_ID6 : EVENT_ID7;

            if (global_k_step >= 2) {
                wait_flag(PIPE_M, PIPE_MTE1, ev_k);
            }
            load_cbuf_to_ca(l0a_prenorm[kb], l1_new_res[phb], 0, k_idx / kFracK16,
                            kBlockM / 16, kMadK / kFracK16, kBlockM / 16, kBlockM / 16, 0);
            load_cbuf_to_cb(l0b_prenorm[kb * 2 + 0], l1_fn0[phb], 0, k_idx / kFracK16,
                            kBlockN / 16, kMadK / kFracK16, kBlockN / 16, kBlockN / 16, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev_k);
            wait_flag(PIPE_MTE1, PIPE_M, ev_k);
            mad(l0c_prenorm, l0a_prenorm[kb], l0b_prenorm[kb * 2 + 0],
                kBlockM, kMadK, kBlockN, 0, true, false, global_k_step == 0);

            load_cbuf_to_cb(l0b_prenorm[kb * 2 + 1], l1_fn1[phb], 0, k_idx / kFracK16,
                            kBlockN / 16, kMadK / kFracK16, kBlockN / 16, kBlockN / 16, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev_k_b1);
            wait_flag(PIPE_MTE1, PIPE_M, ev_k_b1);
            mad(l0c_prenorm, l0a_prenorm[kb], l0b_prenorm[kb * 2 + 1],
                kBlockM, kMadK, kBlockN, 0, true, false, false);
            set_flag(PIPE_M, PIPE_MTE1, ev_k);
            ++global_k_step;
        }
        set_intra_block(PIPE_MTE1, free_l1);
        set_intra_block(PIPE_MTE1, 16 | free_l1);
        if (ph_step + 2 < num_h_blocks) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);
        }
    };

    uint32_t wave_idx = 0;
    for (uint32_t m_block_idx = block_idx; m_block_idx < num_m_blocks; m_block_idx += grid_dim, ++wave_idx) {
        const uint32_t m_idx = m_block_idx * kBlockM;
        const uint32_t actual_m = (shape_m - m_idx < kBlockM) ? (shape_m - m_idx) : kBlockM;
        const uint32_t cur_mix_slot = wave_idx & 1;

        // Prefetch res/x[0..1] and fn[0..1] while waiting for AIV l1_coeff
        load_res_x_mte2(m_idx, actual_m, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        if (num_h_blocks > 1) {
            load_res_x_mte2(m_idx, actual_m, kBlockH, 1);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        load_fn_mte2(0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        load_fn_mte2(kBlockH, 1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        wait_intra_block(PIPE_MTE1, kFlagCoeffReady);
        wait_intra_block(PIPE_MTE1, 16 | kFlagCoeffReady);

        uint32_t global_k_step = 0;
        uint32_t post_stage = 0;

        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t hb = h_step & 1;
            const uint32_t rb = h_step % kResXStages;
            const auto ev_rx = ((rb == 0) ? EVENT_ID0 : (rb == 1) ? EVENT_ID1 : EVENT_ID6);
            const uint32_t ready_ub = (hb == 0) ? kFlagUbNewResReady0 : kFlagUbNewResReady1;
            const uint32_t free_ub = (hb == 0) ? kFlagUbNewResFree0 : kFlagUbNewResFree1;

            if (h_step + 2 < num_h_blocks) {
                const uint32_t pf_b = (h_step + 2) % kResXStages;
                const auto pf_ev = ((pf_b == 0) ? EVENT_ID0 : (pf_b == 1) ? EVENT_ID1 : EVENT_ID6);
                if (h_step >= 1) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, pf_ev);
                }
                load_res_x_mte2(m_idx, actual_m, (h_step + 2) * kBlockH, pf_b);
                set_flag(PIPE_MTE2, PIPE_MTE1, pf_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, ev_rx);
            if (h_step >= 2) {
                wait_intra_block(PIPE_FIX, free_ub);
                wait_intra_block(PIPE_FIX, 16 | free_ub);
            }

            // ---- Post MAD: 4 groups of 4 tokens (2 per AIV), N = 256 ----
            for (uint32_t sub = 0; sub < 2; ++sub) {
                for (uint32_t g = 0; g < kNumPostMadsPerAIV; ++g) {
                    const uint32_t pm_idx = sub * kNumPostMadsPerAIV + g;
                    const uint32_t ps = post_stage & 1;
                    const auto ev_p = (ps == 0) ? EVENT_ID2 : EVENT_ID3;

                    if (post_stage >= 2) {
                        wait_flag(PIPE_M, PIPE_MTE1, ev_p);
                        wait_flag(PIPE_FIX, PIPE_M, ev_p);
                    }

                    __cbuf__ bfloat16_t* coeff_src = l1_coeff + pm_idx * (kNumPostSplits * kPostMadM * kPostMadK);
                    load_cbuf_to_ca(l0a_post[ps], coeff_src, 0, 0,
                                    kPostMadM / 16, (kNumPostSplits * kPostMadK) / kFracK16,
                                    kPostMadM / 16, kPostMadM / 16, 0);
                    load_cbuf_to_cb(l0b_post[ps], l1_res[rb], pm_idx, 0,
                                    1, kPostMadN / 16, (kBlockM * kNumRoutes) / 16, kPostMadN / 16, 1);
                    load_cbuf_to_cb(l0b_post[ps] + 16 * kPostMadN, l1_x[rb], 0, 0,
                                    1, kPostMadN / 16, kBlockM / 16, kPostMadN / 16, 1);

                    set_flag(PIPE_MTE1, PIPE_M, ev_p);
                    wait_flag(PIPE_MTE1, PIPE_M, ev_p);

                    __ca__ bfloat16_t* a_s0 = l0a_post[ps];
                    __ca__ bfloat16_t* a_s1 = a_s0 + kPostMadM * kPostMadK;
                    __ca__ bfloat16_t* a_s2 = a_s1 + kPostMadM * kPostMadK;
                    mad(l0c_post[ps], a_s0, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, true);
                    mad(l0c_post[ps], a_s1, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, false);
                    mad(l0c_post[ps], a_s2, l0b_post[ps], kPostMadM, kPostMadK, kPostMadN, 0, true, false, false);
                    set_flag(PIPE_M, PIPE_MTE1, ev_p);
                    set_flag(PIPE_M, PIPE_FIX, ev_p);
                    wait_flag(PIPE_M, PIPE_FIX, ev_p);

                    set_loop3_para(uint64_t{1});
                    copy_matrix_cc_to_ub(
                        ub_new_res_dst[hb] + g * kPostMadM * kPostMadN,
                        l0c_post[ps],
                        0, kPostMadN, kPostMadM, kPostMadN, kPostMadM,
                        0, sub != 0, 0, 0, QuantMode_t::F322BF16, 0, false, true,
                        static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_M, ev_p);
                    ++post_stage;
                }
                set_intra_block(PIPE_FIX, (sub == 0 ? 0U : 16U) | ready_ub);
            }

            if (h_step + kResXStages < num_h_blocks) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ev_rx);
            }

            if (h_step >= 1) {
                const uint32_t prev_h = h_step - 1;
                run_prenorm(prev_h, global_k_step);
                if (prev_h + 2 < num_h_blocks) {
                    const uint32_t fn_slot = prev_h & 1;
                    const auto ev_fn = (fn_slot == 0) ? EVENT_ID4 : EVENT_ID5;
                    wait_flag(PIPE_MTE1, PIPE_MTE2, ev_fn);
                    load_fn_mte2((prev_h + 2) * kBlockH, fn_slot);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ev_fn);
                }
            }
        }

        // Release l1_coeff for next M-block
        set_intra_block(PIPE_MTE1, kFlagCoeffFree);
        set_intra_block(PIPE_MTE1, 16 | kFlagCoeffFree);

        // Drain Post MAD pipe flags
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

        // Final Prenorm GEMM for last H-tile
        run_prenorm(num_h_blocks - 1, global_k_step);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

        // Wait for double-buffered ub_mixes_raw[cur_mix_slot] to be free before Fixpipe
        if (wave_idx >= 2) {
            wait_intra_block(PIPE_FIX, kFlagMixesConsumed);
            wait_intra_block(PIPE_FIX, 16 | kFlagMixesConsumed);
        }

        // Issue Prenorm Fixpipe & notify AIV BEFORE waiting on ub_new_res free flags
        set_loop3_para(uint64_t{1});
        copy_matrix_cc_to_ub(
            ub_mixes_raw_dst[cur_mix_slot], l0c_prenorm, 0, kNumHCOutputs, kBlockM, kNumHCOutputs, kBlockM,
            1, false, 0, 0, static_cast<QuantMode_t>(0), 0, false, true,
            static_cast<QuantMode_post>(0), 0, false, false, 0, false, false, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        set_intra_block(PIPE_FIX, kFlagMixesReady);
        set_intra_block(PIPE_FIX, 16 | kFlagMixesReady);

        // Drain last 2 ub_new_res free flags from AIV before next wave overwrites ub_new_res
        wait_intra_block(PIPE_FIX, kFlagUbNewResFree0);
        wait_intra_block(PIPE_FIX, 16 | kFlagUbNewResFree0);
        wait_intra_block(PIPE_FIX, kFlagUbNewResFree1);
        wait_intra_block(PIPE_FIX, 16 | kFlagUbNewResFree1);
    }

    // Drain remaining MixesConsumed signals
    if (wave_idx >= 1) {
        wait_intra_block(PIPE_S, kFlagMixesConsumed);
        wait_intra_block(PIPE_S, 16 | kFlagMixesConsumed);
    }
    if (wave_idx >= 2) {
        wait_intra_block(PIPE_S, kFlagMixesConsumed);
        wait_intra_block(PIPE_S, 16 | kFlagMixesConsumed);
    }

#elif defined(__DAV_VEC__)
    const uint32_t sub_idx = static_cast<uint32_t>(get_subblockid());
    const uint32_t sub_flag_hi = (sub_idx == 0) ? 0U : 16U;

    auto ub_post_mix = (__ubuf__ float*)get_imm(kUbPostMixOffset);
    auto ub_comb_mix = (__ubuf__ float*)get_imm(kUbCombMixOffset);
    __ubuf__ float* ub_mixes_raw[2] = {(__ubuf__ float*)get_imm(kUbMixesRaw0Offset),
                                       (__ubuf__ float*)get_imm(kUbMixesRaw1Offset)};
    __ubuf__ float* ub_mix_tmp[2] = {(__ubuf__ float*)get_imm(kUbMixTmp0Offset),
                                     (__ubuf__ float*)get_imm(kUbMixTmp1Offset)};
    auto ub_post_tmp = (__ubuf__ float*)get_imm(kUbPostTmpOffset);
    auto ub_hc_sqr_sum = (__ubuf__ float*)get_imm(kUbHcSqrSumOffset);
    auto ub_rms_sqr_sum = (__ubuf__ float*)get_imm(kUbRmsSqrSumOffset);
    auto ub_inv_rms = (__ubuf__ float*)get_imm(kUbInvRmsOffset);
    auto ub_rms_inv = (__ubuf__ float*)get_imm(kUbRmsInvOffset);
    auto ub_scales = (__ubuf__ float*)get_imm(kUbScalesOffset);
    auto ub_bases = (__ubuf__ float*)get_imm(kUbBasesOffset);
    auto ub_norm_w = (__ubuf__ uint8_t*)get_imm(kUbNormWOffset);
    auto ub_coeff = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffOffset);
    auto ub_comb_s0 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 0);
    auto ub_comb_s1 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 256);
    auto ub_comb_s2 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 512);
    auto ub_post_s0 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 768);
    auto ub_post_s1 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 896);
    auto ub_post_s2 = (__ubuf__ bfloat16_t*)get_imm(kUbCoeffTmpOffset + 1024);

    __ubuf__ bfloat16_t* ub_new_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset),
                                          (__ubuf__ bfloat16_t*)get_imm(kUbNewRes0Offset + kUbNewRes256Bytes)};
    __ubuf__ bfloat16_t* ub_nz[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset),
                                     (__ubuf__ bfloat16_t*)get_imm(kUbNz0Offset + kUbNz256Bytes)};
    __ubuf__ bfloat16_t* ub_inter_res[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbInterRes0Offset),
                                            (__ubuf__ bfloat16_t*)get_imm(kUbInterRes0Offset + kUbNewRes256Bytes)};
    auto ub_li_cache = (__ubuf__ bfloat16_t*)get_imm(kUbLiCacheOffset);
    __ubuf__ bfloat16_t* ub_p2d_out[2] = {(__ubuf__ bfloat16_t*)get_imm(kUbP2dOut0Offset),
                                          (__ubuf__ bfloat16_t*)get_imm(kUbP2dOut0Offset + kUbP2dOutBytes)};
    __ubuf__ float8_e4m3_t* ub_p2d_fp8[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp80Offset)),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(get_imm(kUbP2dFp80Offset + kUbP2dFp8Bytes))};
    auto ub_sf_all = reinterpret_cast<__ubuf__ uint16_t*>(get_imm(kUbSfAllOffset));

    auto l1_coeff = (__cbuf__ bfloat16_t*)get_imm(kL1CoeffOffset);
    __cbuf__ bfloat16_t* l1_new_res[2] = {(__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset0),
                                          (__cbuf__ bfloat16_t*)get_imm(kL1NewResOffset1)};

    const uint32_t stride_h_bytes = shape_h * sizeof(bfloat16_t);

    copy_gm_to_ubuf_align_v2(ub_scales, gm_hc_scale, 0, 1, 2 * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
    copy_gm_to_ubuf_align_v2(ub_bases, gm_hc_base, 0, 1, kNumHCOutputs * sizeof(float), 0, 0, false, kL2LoadNormalLast, 0, 0);
    copy_gm_to_ubuf_align_v2(ub_norm_w, gm_norm_weight, 0, 1, shape_h * sizeof(bfloat16_t), 0, 0, false,
                             kL2LoadNormalLast, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    bool has_prev1 = false;
    uint32_t prev1_sub_m_idx = 0;
    uint32_t prev1_sub_actual_m = 0;
    uint32_t prev1_mix_slot = 0;
    bool has_prev2 = false;
    uint32_t prev2_sub_m_idx = 0;
    uint32_t prev2_sub_actual_m = 0;
    uint32_t wave_idx = 0;

    for (uint32_t m_block_idx = block_idx; m_block_idx < num_m_blocks; m_block_idx += grid_dim, ++wave_idx) {
        const uint32_t m_idx = m_block_idx * kBlockM;
        const uint32_t actual_m = (shape_m - m_idx < kBlockM) ? (shape_m - m_idx) : kBlockM;
        const uint32_t sub_m_offset = sub_idx * kSubBlockM;
        const uint32_t sub_m_idx = m_idx + sub_m_offset;
        const uint32_t sub_actual_m =
            (actual_m > sub_m_offset)
                ? (((actual_m - sub_m_offset) < kSubBlockM) ? (actual_m - sub_m_offset) : kSubBlockM)
                : 0;
        const uint32_t cur_mix_slot = wave_idx & 1;

        __gm__ bfloat16_t* gm_new_res_row = gm_residual_mid + static_cast<uint64_t>(sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev1_new_res_row = gm_residual_mid + static_cast<uint64_t>(prev1_sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev2_y_row = gm_y + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h;

        // 1. Load post_mix & comb_mix, prepare 3-split BF16 l1_coeff ONCE for this M-block
        if (sub_actual_m > 0) {
            copy_gm_to_ubuf_align_v2(ub_post_mix, gm_post_mix + sub_m_idx * kNumRoutes, 0, 1,
                                     sub_actual_m * kNumRoutes * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep, 0, 0);
            copy_gm_to_ubuf_align_v2(ub_comb_mix, gm_comb_mix + sub_m_idx * kNumCombElems, 0, 1,
                                     sub_actual_m * kNumCombElems * sizeof(float), 0, 0, false, kL2LoadNotAllocKeep, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        vf_split_coeff_3x_bf16_m16(ub_comb_mix, ub_post_mix,
                                   ub_comb_s0, ub_comb_s1, ub_comb_s2,
                                   ub_post_s0, ub_post_s1, ub_post_s2);
        vf_zero_sqr_sums(ub_hc_sqr_sum, ub_rms_sqr_sum);
        if (sub_actual_m < kSubBlockM) {
            constexpr uint32_t kTotalNzElems = (kBlockK / kFracK16) * kNZMStride * kFracK16;
            med_t_bf16_split_h::vf_zero_ub_bf16(ub_nz[0], kTotalNzElems);
            med_t_bf16_split_h::vf_zero_ub_bf16(ub_nz[1], kTotalNzElems);
        }
        if (sub_actual_m > 0) {
            vf_pack_coeff_3x_bf16_vec_m16(ub_comb_s0, ub_comb_s1, ub_comb_s2,
                                          ub_post_s0, ub_post_s1, ub_post_s2, ub_coeff, sub_idx);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        if (m_block_idx > block_idx) {
            wait_intra_block(PIPE_MTE3, kFlagCoeffFree);
        }
        copy_ubuf_to_cbuf(l1_coeff + sub_idx * (kL1CoeffPerAivBytes / 2), ub_coeff,
                          0, 1, kL1CoeffPerAivBytes / 32, 0, 0);
        set_intra_block(PIPE_MTE3, sub_flag_hi | kFlagCoeffReady);
        // Wait for ub_coeff -> l1_coeff MTE3 to finish before ub_inter_res[0] aliases it
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);

        // Prefetch h_step = 0 of overlapped prev1 Phase 2b (prev2 Phase 2d reads ub_li_cache in UB!)
        if (has_prev1) {
            copy_gm_to_ubuf_align_v2(ub_inter_res[0], gm_prev1_new_res_row, 0, prev1_sub_actual_m * kNumRoutes,
                                     kBlockH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                     stride_h_bytes, kBlockH * sizeof(bfloat16_t));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }

        // 2. Main H-loop (28 tiles of 256)
        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t h_idx = h_step * kBlockH;
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
            const auto ev_p2 = (hb == 0) ? EVENT_ID2 : EVENT_ID3;
            const auto ev_nz = (hb == 0) ? EVENT_ID4 : EVENT_ID5;
            const auto ev_p2d = (hb == 0) ? EVENT_ID6 : EVENT_ID7;
            const uint32_t ready_ub = (hb == 0) ? kFlagUbNewResReady0 : kFlagUbNewResReady1;
            const uint32_t free_ub = (hb == 0) ? kFlagUbNewResFree0 : kFlagUbNewResFree1;
            const uint32_t ready_l1 = (hb == 0) ? kFlagL1NewResReady0 : kFlagL1NewResReady1;
            const uint32_t free_l1 = (hb == 0) ? kFlagL1NewResFree0 : kFlagL1NewResFree1;

            if (has_prev1 && (h_step + 1 < num_h_blocks)) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev_p2 = (next_hb == 0) ? EVENT_ID2 : EVENT_ID3;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev_p2);
                }
                copy_gm_to_ubuf_align_v2(ub_inter_res[next_hb], gm_prev1_new_res_row + (h_step + 1) * kBlockH,
                                         0, prev1_sub_actual_m * kNumRoutes, kBlockH * sizeof(bfloat16_t),
                                         0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes, kBlockH * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev_p2);
            }

            // Wait for AIC Post MAD Fixpipe to land ub_new_res[hb]
            wait_intra_block(PIPE_V, ready_ub);
            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev_nz);
            }
            if (sub_actual_m > 0) {
                vf_post_epilogue_pack_bf16_nz_256_m16<kEnableSoftClamp>(
                    ub_new_res[hb], ub_nz[hb], ub_hc_sqr_sum, sub_actual_m, h_step == 0, soft_clamp_limit);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);

            if (h_step >= 2) {
                wait_intra_block(PIPE_MTE3, free_l1);
            }
            copy_ubuf_to_cbuf(l1_new_res[hb] + sub_m_offset * kFracK16, ub_nz[hb], 0,
                              kBlockK / kFracK16, kSubBlockM, 1, kSubBlockM);
            set_intra_block(PIPE_MTE3, sub_flag_hi | ready_l1);
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev_nz);
            }

            if (sub_actual_m > 0) {
                copy_ubuf_to_gm_align_v2(gm_new_res_row + h_idx, ub_new_res[hb], 0, sub_actual_m * kNumRoutes,
                                         kBlockH * sizeof(bfloat16_t), kL2StoreNormalLast, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
            }
            set_intra_block(PIPE_MTE3, sub_flag_hi | free_ub);

            // Lockstep in-UB Phase 2d (prev2) BEFORE Phase 2b (prev1) overwrites ub_li_cache[h_step]!
            __ubuf__ bfloat16_t* ub_li_cur = ub_li_cache + h_step * (kUbLiTileBytes / sizeof(bfloat16_t));
            if (has_prev2) {
                if (h_step >= 2) {
                    wait_flag(PIPE_MTE3, PIPE_V, ev_p2d);
                }
                vf_apply_rmsnorm_quant_256_fast<false, kStoreFP8, true, 128>(
                    ub_li_cur, ub_norm_w + static_cast<uint64_t>(h_idx) * sizeof(bfloat16_t), ub_rms_inv,
                    ub_p2d_out[hb], ub_p2d_fp8[hb], ub_sf_all, prev2_sub_actual_m, h_step * 4);
                set_flag(PIPE_V, PIPE_MTE3, ev_p2d);
                wait_flag(PIPE_V, PIPE_MTE3, ev_p2d);
                copy_ubuf_to_gm_align_v2(gm_prev2_y_row + h_idx, ub_p2d_out[hb], 0, prev2_sub_actual_m,
                                         kBlockH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
                if constexpr (kStoreFP8) {
                    copy_ubuf_to_gm_align_v2(
                        gm_y_fp8 + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h + h_idx,
                        ub_p2d_fp8[hb], 0, prev2_sub_actual_m,
                        kBlockH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                        shape_h * sizeof(float8_e4m3_t), kBlockH * sizeof(float8_e4m3_t));
                }
                if (h_step + 2 < num_h_blocks) {
                    set_flag(PIPE_MTE3, PIPE_V, ev_p2d);
                }
            }
            if (has_prev1) {
                wait_flag(PIPE_MTE2, PIPE_V, ev_p2);
                med_t_stream_bf16::vf_pre_apply_mix_256_fast(
                    ub_inter_res[hb], ub_mix_tmp[prev1_mix_slot], ub_li_cur,
                    ub_rms_sqr_sum, prev1_sub_actual_m, h_step == 0);
                if (h_step + 2 < num_h_blocks) {
                    set_flag(PIPE_V, PIPE_MTE2, ev_p2);
                }
            }
        }

        // Drain last 2 l1_new_res free flags from AIC
        wait_intra_block(PIPE_MTE3, kFlagL1NewResFree0);
        wait_intra_block(PIPE_MTE3, kFlagL1NewResFree1);

        if (has_prev2) {
            if constexpr (kStoreFP8) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
                copy_ubuf_to_gm_align_v2(
                    gm_y_sf + static_cast<uint64_t>(prev2_sub_m_idx) * (shape_h / 64),
                    ub_sf_all, 0, prev2_sub_actual_m,
                    (shape_h / 64) * sizeof(uint16_t), kL2StoreNotAllocClean,
                    (shape_h / 64) * sizeof(uint16_t), 128 * sizeof(uint16_t));
            }
            // Ensure ub_p2d_out[0..1], ub_p2d_fp8[0..1], ub_sf_all MTE3 writes finish before next wave
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        }

        if (has_prev1) {
            vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);
        }

        wait_intra_block(PIPE_V, kFlagMixesReady);

        if (sub_actual_m > 0) {
            vf_compute_inv_rms(ub_hc_sqr_sum, ub_inv_rms, shape_h, rms_eps);
            vf_compute_mixes<false>(ub_mixes_raw[cur_mix_slot], ub_inv_rms, ub_scales, ub_bases,
                                    ub_mix_tmp[cur_mix_slot], ub_post_tmp, sub_actual_m, hc_eps, hc_post_mult_value);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            set_intra_block(PIPE_S, sub_flag_hi | kFlagMixesConsumed);

            copy_ubuf_to_gm_align_v2(gm_post_next + static_cast<uint64_t>(sub_m_idx) * kNumRoutes,
                                     ub_post_tmp, 0, sub_actual_m, kNumRoutes * sizeof(float), kL2StoreNotAllocClean,
                                     kNumRoutes * sizeof(float), kNumHCOutputs * sizeof(float));
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        } else {
            set_intra_block(PIPE_S, sub_flag_hi | kFlagMixesConsumed);
        }

        prev2_sub_m_idx = prev1_sub_m_idx;
        prev2_sub_actual_m = prev1_sub_actual_m;
        has_prev2 = has_prev1;
        prev1_sub_m_idx = sub_m_idx;
        prev1_sub_actual_m = sub_actual_m;
        prev1_mix_slot = cur_mix_slot;
        has_prev1 = (sub_actual_m > 0);
        pipe_barrier(PIPE_ALL);
    }

    // Epilogue 1: Drain prev2 Phase 2d directly from ub_li_cache (ZERO GM reads!)
    if (has_prev2) {
        __gm__ bfloat16_t* gm_prev2_y_row = gm_y + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h;
        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t h_idx = h_step * kBlockH;
            const uint32_t hb = h_step & 1;
            const auto ev_p2d = (hb == 0) ? EVENT_ID6 : EVENT_ID7;
            __ubuf__ bfloat16_t* ub_li_cur = ub_li_cache + h_step * (kUbLiTileBytes / sizeof(bfloat16_t));

            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev_p2d);
            }
            vf_apply_rmsnorm_quant_256_fast<false, kStoreFP8, true, 128>(
                ub_li_cur, ub_norm_w + static_cast<uint64_t>(h_idx) * sizeof(bfloat16_t), ub_rms_inv,
                ub_p2d_out[hb], ub_p2d_fp8[hb], ub_sf_all, prev2_sub_actual_m, h_step * 4);
            set_flag(PIPE_V, PIPE_MTE3, ev_p2d);
            wait_flag(PIPE_V, PIPE_MTE3, ev_p2d);
            copy_ubuf_to_gm_align_v2(gm_prev2_y_row + h_idx, ub_p2d_out[hb], 0, prev2_sub_actual_m,
                                     kBlockH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     kBlockH * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8 + static_cast<uint64_t>(prev2_sub_m_idx) * shape_h + h_idx,
                    ub_p2d_fp8[hb], 0, prev2_sub_actual_m,
                    kBlockH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), kBlockH * sizeof(float8_e4m3_t));
            }
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev_p2d);
            }
        }
        if constexpr (kStoreFP8) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm_align_v2(
                gm_y_sf + static_cast<uint64_t>(prev2_sub_m_idx) * (shape_h / 64),
                ub_sf_all, 0, prev2_sub_actual_m,
                (shape_h / 64) * sizeof(uint16_t), kL2StoreNotAllocClean,
                (shape_h / 64) * sizeof(uint16_t), 128 * sizeof(uint16_t));
        }
        pipe_barrier(PIPE_ALL);
    }

    // Epilogue 2: Drain prev1 (Phase 2b -> ub_li_cache + Phase 2c + Phase 2d from ub_li_cache)
    if (has_prev1) {
        __gm__ bfloat16_t* gm_prev_new_res_row = gm_residual_mid + static_cast<uint64_t>(prev1_sub_m_idx) * kNumRoutes * shape_h;
        __gm__ bfloat16_t* gm_prev_y_row = gm_y + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h;

        vf_zero_sqr_sum(ub_rms_sqr_sum);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

        copy_gm_to_ubuf_align_v2(ub_inter_res[0], gm_prev_new_res_row, 0, prev1_sub_actual_m * kNumRoutes,
                                 kBlockH * sizeof(bfloat16_t), 0, 0, false, kL2LoadNotAllocKeep,
                                 stride_h_bytes, kBlockH * sizeof(bfloat16_t));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t hb = h_step & 1;
            const auto ev = (hb == 0) ? EVENT_ID0 : EVENT_ID1;
            __ubuf__ bfloat16_t* ub_li_cur = ub_li_cache + h_step * (kUbLiTileBytes / sizeof(bfloat16_t));

            if (h_step + 1 < num_h_blocks) {
                const uint32_t next_hb = 1 - hb;
                const auto next_ev = (next_hb == 0) ? EVENT_ID0 : EVENT_ID1;
                if (h_step + 1 >= 2) {
                    wait_flag(PIPE_V, PIPE_MTE2, next_ev);
                }
                copy_gm_to_ubuf_align_v2(ub_inter_res[next_hb], gm_prev_new_res_row + (h_step + 1) * kBlockH,
                                         0, prev1_sub_actual_m * kNumRoutes, kBlockH * sizeof(bfloat16_t),
                                         0, 0, false, kL2LoadNotAllocKeep, stride_h_bytes,
                                         kBlockH * sizeof(bfloat16_t));
                set_flag(PIPE_MTE2, PIPE_V, next_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            med_t_stream_bf16::vf_pre_apply_mix_256_fast(
                ub_inter_res[hb], ub_mix_tmp[prev1_mix_slot], ub_li_cur, ub_rms_sqr_sum,
                prev1_sub_actual_m, h_step == 0);
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
        }
        vf_compute_rms_inv(ub_rms_sqr_sum, ub_rms_inv, shape_h, norm_eps);

        for (uint32_t h_step = 0; h_step < num_h_blocks; ++h_step) {
            const uint32_t h_idx = h_step * kBlockH;
            const uint32_t hb = h_step & 1;
            const auto ev_p2d = (hb == 0) ? EVENT_ID6 : EVENT_ID7;
            __ubuf__ bfloat16_t* ub_li_cur = ub_li_cache + h_step * (kUbLiTileBytes / sizeof(bfloat16_t));

            if (h_step >= 2) {
                wait_flag(PIPE_MTE3, PIPE_V, ev_p2d);
            }
            vf_apply_rmsnorm_quant_256_fast<false, kStoreFP8, true, 128>(
                ub_li_cur, ub_norm_w + static_cast<uint64_t>(h_idx) * sizeof(bfloat16_t), ub_rms_inv,
                ub_p2d_out[hb], ub_p2d_fp8[hb], ub_sf_all, prev1_sub_actual_m, h_step * 4);
            set_flag(PIPE_V, PIPE_MTE3, ev_p2d);
            wait_flag(PIPE_V, PIPE_MTE3, ev_p2d);
            copy_ubuf_to_gm_align_v2(gm_prev_y_row + h_idx, ub_p2d_out[hb], 0, prev1_sub_actual_m,
                                     kBlockH * sizeof(bfloat16_t), kL2StoreNotAllocClean, stride_h_bytes,
                                     kBlockH * sizeof(bfloat16_t));
            if constexpr (kStoreFP8) {
                copy_ubuf_to_gm_align_v2(
                    gm_y_fp8 + static_cast<uint64_t>(prev1_sub_m_idx) * shape_h + h_idx,
                    ub_p2d_fp8[hb], 0, prev1_sub_actual_m,
                    kBlockH * sizeof(float8_e4m3_t), kL2StoreNotAllocClean,
                    shape_h * sizeof(float8_e4m3_t), kBlockH * sizeof(float8_e4m3_t));
            }
            if (h_step + 2 < num_h_blocks) {
                set_flag(PIPE_MTE3, PIPE_V, ev_p2d);
            }
        }
        if constexpr (kStoreFP8) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm_align_v2(
                gm_y_sf + static_cast<uint64_t>(prev1_sub_m_idx) * (shape_h / 64),
                ub_sf_all, 0, prev1_sub_actual_m,
                (shape_h / 64) * sizeof(uint16_t), kL2StoreNotAllocClean,
                (shape_h / 64) * sizeof(uint16_t), 128 * sizeof(uint16_t));
        }
        pipe_barrier(PIPE_ALL);
    }
#endif
}
