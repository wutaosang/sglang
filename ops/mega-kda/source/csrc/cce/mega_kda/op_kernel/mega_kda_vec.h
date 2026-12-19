#pragma once

#include <cstdint>

#include "mega_kda_memory.h"
#include "mega_kda_params.h"
#include "mega_kda_sync.h"
#include "mega_kda_hw_guards.h"
#include "mega_kda_cubeh0.h"

namespace megakda {
namespace vec {

static constexpr float QK_L2NORM_EPS = 1e-6f;
static constexpr float INV_HEAD_DIM  = 1.0f / 128.0f;

__aicore__ inline bool is_valid_slot(int32_t slot, int32_t pad_slot_id) {
    return (slot >= 0) && (slot > pad_slot_id);
}

__aicore__ inline bool is_valid_pool_slot(int32_t slot, int32_t pad_slot_id, uint32_t pool_size) {
    return (slot >= 0) && (slot > pad_slot_id) && (static_cast<uint32_t>(slot) < pool_size);
}

__aicore__ inline int32_t load_idx_elem(
    MKDA_GM const void* ptr, uint32_t i, uint32_t mask, uint32_t bit
) {
    if ((mask & bit) != 0u) {
        return static_cast<int32_t>(to_gm_ptr<const int64_t>(ptr)[i]);
    }
    return to_gm_ptr<const int32_t>(ptr)[i];
}

__aicore__ inline uint32_t batch_eff_steps(const MegaKdaParams& p, uint32_t b) {
    if (p.query_start_loc == nullptr) {
        return p.S;
    }
    if (b >= p.query_start_loc_b) {
        return 0u;
    }
    const int32_t s0 = load_idx_elem(p.query_start_loc, b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
    const int32_t s1 = load_idx_elem(p.query_start_loc, b + 1u, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
    const int32_t len = s1 - s0;
    if (len <= 0) {
        return 0u;
    }
    const uint32_t ulen = static_cast<uint32_t>(len);
    return (ulen < p.S) ? ulen : p.S;
}

__aicore__ inline int32_t load_conv_slot(const MegaKdaParams& p, uint32_t b) {
    if (batch_eff_steps(p, b) == 0u || b >= p.conv_idx_len) {
        return p.pad_slot_id;
    }
    const int32_t slot = load_idx_elem(p.conv_state_indices, b, p.idx_i64_mask, MKDA_I64_CONV_IDX);
    return is_valid_pool_slot(slot, p.pad_slot_id, p.conv_pool_size) ? slot : p.pad_slot_id;
}

__aicore__ inline int32_t load_conv_acc(const MegaKdaParams& p, uint32_t b) {
    if (p.conv_num_accepted_tokens == nullptr || b >= p.conv_acc_len) {
        return 1;
    }
    return load_idx_elem(p.conv_num_accepted_tokens, b, p.idx_i64_mask, MKDA_I64_CONV_ACC);
}

__aicore__ inline int32_t load_num_acc(const MegaKdaParams& p, uint32_t b) {
    if (p.num_accepted_tokens == nullptr || b >= p.num_acc_len) {
        return (p.replayssm_enabled != 0u) ? 0 : 1;
    }
    return load_idx_elem(p.num_accepted_tokens, b, p.idx_i64_mask, MKDA_I64_NUM_ACC);
}

__aicore__ inline int32_t load_init_slot(const MegaKdaParams& p, uint32_t b) {
    if (batch_eff_steps(p, b) == 0u || b >= p.init_idx_len) {
        return p.pad_slot_id;
    }
    const int32_t slot = load_idx_elem(p.initial_state_indices, b, p.idx_i64_mask, MKDA_I64_INIT_IDX);
    return is_valid_pool_slot(slot, p.pad_slot_id, p.init_pool_size) ? slot : p.pad_slot_id;
}

__aicore__ inline int32_t load_ssm_slot_checked(const MegaKdaParams& p, uint32_t idx_pos) {
    if (idx_pos >= p.ssm_idx_len) {
        return p.pad_slot_id;
    }
    const int32_t slot = load_idx_elem(p.ssm_state_indices, idx_pos, p.idx_i64_mask, MKDA_I64_SSM_IDX);
    return is_valid_pool_slot(slot, p.pad_slot_id, p.rec_pool_size) ? slot : p.pad_slot_id;
}

__aicore__ inline int32_t load_ssm_slot(const MegaKdaParams& p, uint32_t b, uint32_t idx_pos) {
    if (batch_eff_steps(p, b) == 0u) {
        return p.pad_slot_id;
    }
    return load_ssm_slot_checked(p, idx_pos);
}

__aicore__ inline int32_t load_ring_slot(const MegaKdaParams& p, uint32_t b) {
    if (batch_eff_steps(p, b) == 0u) {
        return p.pad_slot_id;
    }
    int32_t slot = p.pad_slot_id;
    if (p.replayssm_ring_indices != nullptr) {
        if (b >= p.ring_idx_len) return p.pad_slot_id;
        slot = load_idx_elem(p.replayssm_ring_indices, b, p.idx_i64_mask, MKDA_I64_RING_IDX);
    } else {
        if (b >= p.ssm_idx_len) return p.pad_slot_id;
        slot = load_idx_elem(p.ssm_state_indices, b, p.idx_i64_mask, MKDA_I64_SSM_IDX);
    }
    return is_valid_pool_slot(slot, p.pad_slot_id, p.ring_pool_size) ? slot : p.pad_slot_id;
}

__aicore__ inline int32_t load_track_slot(const MegaKdaParams& p, uint32_t b) {
    if (p.replayssm_track_indices == nullptr || batch_eff_steps(p, b) == 0u || b >= p.track_idx_len) {
        return p.pad_slot_id;
    }
    const int32_t slot = load_idx_elem(p.replayssm_track_indices, b, p.idx_i64_mask, MKDA_I64_TRACK_IDX);
    return is_valid_pool_slot(slot, p.pad_slot_id, p.rec_pool_size) ? slot : p.pad_slot_id;
}

__aicore__ inline int32_t load_track_step(const MegaKdaParams& p, uint32_t b) {
    if (p.replayssm_steps_to_track == nullptr || batch_eff_steps(p, b) == 0u || b >= p.track_idx_len) {
        return -1;
    }
    return load_idx_elem(p.replayssm_steps_to_track, b, p.idx_i64_mask, MKDA_I64_TRACK_STEP);
}

__aicore__ inline uint32_t clamp_conv_hist_off(int32_t acc, uint32_t conv_state_len) {
    uint32_t off = (acc > 0) ? static_cast<uint32_t>(acc - 1) : 0u;
    const uint32_t max_off = (conv_state_len >= 3u) ? (conv_state_len - 3u) : 0u;
    return (off <= max_off) ? off : max_off;
}

// =============================================================================
// Low-level 256B SIMD Register Primitives (Ascend 950 dav-3510)
// =============================================================================

__simd_callee__ inline vector_float v_mul(const vector_float& a, const vector_float& b, const vector_bool& m) {
    vector_float r;
    asc_mul(r, a, b, m);
    return r;
}

__simd_callee__ inline void unpack_bf16_64(
    vector_float& dst, __ubuf__ const bf16* ptr, int32_t elem_off, const vector_bool& m64
) {
    asc_loadalign_unpack((vector_bf16&)dst, const_cast<__ubuf__ bf16*>(ptr), elem_off);
    asc_shiftleft_scalar((vector_uint32_t&)dst, (vector_uint32_t&)dst, 16, m64);
}

// Note: unpack_bf16_pair_vshl_vand, unpack_bf16_vshl, store_bf16_pk / store_bf16_128,
// store_bf16_split2, and quant_bf16_to_mxfp8_chunk256_vf are canonically defined in
// mega_kda_hw_guards.h (G6).

__simd_callee__ inline void pack_bf16_128(
    vector_bf16& out, const vector_float& r0, const vector_float& r1, const vector_bool& m16
) {
    vector_float ev, od;
    asc_deintlv(ev, od, r0, r1);
    vector_bf16 bf_ev, bf_od;
    asc_float2bfloat16_rn(bf_ev, ev, m16);
    asc_float2bfloat16_rn_v2(bf_od, od, m16);
    asc_or((vector_uint16_t&)out, (vector_uint16_t&)bf_ev, (vector_uint16_t&)bf_od, m16);
}

// Native IEEE-754 FP16 (half) 256B SIMD primitives (single-cycle hardware vcvt + UNPK_B16/PK_B32!)
__simd_callee__ inline void unpack_fp16_64(
    vector_float& dst, __ubuf__ const half* ptr, int32_t elem_off, const vector_bool& m64
) {
    vector_half h;
    asc_loadalign_unpack(h, const_cast<__ubuf__ half*>(ptr), elem_off);
    asc_half2float(dst, h, m64, std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
}

__simd_callee__ inline void unpack_fp16_pair(
    vector_float& ev, vector_float& od, const vector_half& packed, const vector_bool& m16
) {
    // Note: dav-3510 vcvt(PART_ODD) predicates on odd 16-bit lane bits (bytes 2,6,10,...),
    // which are 0 in a b32 mask and 1 in a b16 mask (0x5555...). Always pass m16 here!
    asc_half2float(ev, packed, m16, std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
    asc_half2float(od, packed, m16, std::integral_constant<asc_position_mode, asc_position_mode::ODD>{});
}

__simd_callee__ inline void store_fp16_128(
    __ubuf__ half* dst, int32_t elem_off, const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    constexpr auto kEven = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    vector_half h0, h1;
    asc_float2half_rn(h0, r0, m64, kEven);
    asc_float2half_rn(h1, r1, m64, kEven);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst + elem_off), (vector_uint32_t&)h0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst + elem_off + 64), (vector_uint32_t&)h1, m64);
}

template <bool IsFp16>
__simd_callee__ inline void unpack_state16_64(
    vector_float& dst, __ubuf__ const void* ptr, int32_t elem_off, const vector_bool& m64
) {
    if constexpr (IsFp16) {
        unpack_fp16_64(dst, reinterpret_cast<__ubuf__ const half*>(ptr), elem_off, m64);
    } else {
        unpack_bf16_64(dst, reinterpret_cast<__ubuf__ const bf16*>(ptr), elem_off, m64);
    }
}

template <bool IsFp16>
__simd_callee__ inline void store_state16_128(
    __ubuf__ void* dst, int32_t elem_off, const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    if constexpr (IsFp16) {
        store_fp16_128(reinterpret_cast<__ubuf__ half*>(dst), elem_off, r0, r1, m64);
    } else {
        store_bf16_128(reinterpret_cast<__ubuf__ bf16*>(dst), elem_off, r0, r1, m64);
    }
}

// Ozaki-2 FP16-Split pack for native FP16 CubeH0:
//   Scale by 256.0f (exact 2^8) before splitting so lo = s - fp16(s) stays well above FP16
//   min normal (2^-14 = 6.1e-5) under -cce-ftz=true (|k_eff|<=1 -> <=256, |q_eff|<=0.09 -> <=23),
//   unlocking full 21-bit mantissa precision; AIV Stage C2 rescales UW by 1/256.0f (exact 2^-8)!
static constexpr float FP16_CH0_SCALE     = 256.0f;
static constexpr float FP16_CH0_INV_SCALE = 1.0f / 256.0f;

__simd_callee__ inline void store_fp16_split2_128(
    __ubuf__ bf16* dst_hi, __ubuf__ bf16* dst_lo, int32_t elem_off,
    const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    constexpr auto kEven = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    vector_float s0, s1;
    asc_mul_scalar(s0, r0, FP16_CH0_SCALE, m64);
    asc_mul_scalar(s1, r1, FP16_CH0_SCALE, m64);
    vector_half h0, h1;
    asc_float2half_rn(h0, s0, m64, kEven);
    asc_float2half_rn(h1, s1, m64, kEven);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_hi + elem_off), (vector_uint32_t&)h0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_hi + elem_off + 64), (vector_uint32_t&)h1, m64);
    vector_float hi0, hi1, lo0, lo1;
    asc_half2float(hi0, h0, m64, kEven);
    asc_half2float(hi1, h1, m64, kEven);
    asc_sub(lo0, s0, hi0, m64);
    asc_sub(lo1, s1, hi1, m64);
    asc_float2half_rn(h0, lo0, m64, kEven);
    asc_float2half_rn(h1, lo1, m64, kEven);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_lo + elem_off), (vector_uint32_t&)h0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_lo + elem_off + 64), (vector_uint32_t&)h1, m64);
}
__simd_callee__ inline void sigmoid_64(vector_float& dst, const vector_float& x, const vector_bool& m64) {
    vector_float neg_x, e_v, one;
    asc_neg(neg_x, x, m64);
    asc_exp(e_v, neg_x, m64);
    asc_add_scalar(e_v, e_v, 1.0f, m64);
    asc_duplicate_scalar(one, 1.0f);
    asc_div(dst, one, e_v, m64);
}

__simd_callee__ inline void silu_64(vector_float& dst, const vector_float& x, const vector_bool& m64) {
    vector_float neg_x, e_v;
    asc_neg(neg_x, x, m64);
    asc_exp(e_v, neg_x, m64);
    asc_add_scalar(e_v, e_v, 1.0f, m64);
    asc_div(dst, x, e_v, m64);
}

// =============================================================================
// Phase 1 VF: Causal K=4 Conv1D + SiLU for one sequence of S tokens (128 cols)
//   - conv_hist_wb holds [H_orig[0..2], raw_bf16[0..S-1]] (len S + 3)
//   - raw_seq_fp32 holds [S, 128] FP32 from L0C->UB
//   - Exact FP32 parenthesization: (h0*w0 + h1*w1) + (h2*w2 + raw*w3)
//   - Exact BF16 history rounding: h2_next = float(BF16(raw))
//   - Max live VRegs <= 20 (zero UB stack spills!)
// =============================================================================
static __simd_vf__ void conv1d_silu_seq_vf(
    __ubuf__ bf16* conv_out_seq,
    __ubuf__ bf16* conv_hist_wb,
    __ubuf__ const float* raw_seq_fp32,
    __ubuf__ const void* conv_w,
    uint32_t seq_len,
    bool conv_w_f32,
    bool conv_f16 = false
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    // Load 4 filter taps [4, 128] (BF16 or FP32) -> FP32 vector regs
    vector_float w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    if (conv_w_f32) {
        __ubuf__ float* wf = const_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ const float*>(conv_w));
        asc_loadalign(w0_lo, wf, 0);
        asc_loadalign(w0_hi, wf, 64);
        asc_loadalign(w1_lo, wf, 128);
        asc_loadalign(w1_hi, wf, 192);
        asc_loadalign(w2_lo, wf, 256);
        asc_loadalign(w2_hi, wf, 320);
        asc_loadalign(w3_lo, wf, 384);
        asc_loadalign(w3_hi, wf, 448);
    } else {
        __ubuf__ const bf16* wb = reinterpret_cast<__ubuf__ const bf16*>(conv_w);
        unpack_bf16_64(w0_lo, wb, 0, m64);
        unpack_bf16_64(w0_hi, wb, 64, m64);
        unpack_bf16_64(w1_lo, wb, 128, m64);
        unpack_bf16_64(w1_hi, wb, 192, m64);
        unpack_bf16_64(w2_lo, wb, 256, m64);
        unpack_bf16_64(w2_hi, wb, 320, m64);
        unpack_bf16_64(w3_lo, wb, 384, m64);
        unpack_bf16_64(w3_hi, wb, 448, m64);
    }

    // Load initial 3 history rows [0..2] -> FP32 vector regs
    vector_float h0_lo, h0_hi, h1_lo, h1_hi, h2_lo, h2_hi;
    if (__builtin_expect(conv_f16, 0)) {
        __ubuf__ const half* ch = reinterpret_cast<__ubuf__ const half*>(conv_hist_wb);
        unpack_fp16_64(h0_lo, ch, 0, m64);
        unpack_fp16_64(h0_hi, ch, 64, m64);
        unpack_fp16_64(h1_lo, ch, 128, m64);
        unpack_fp16_64(h1_hi, ch, 192, m64);
        unpack_fp16_64(h2_lo, ch, 256, m64);
        unpack_fp16_64(h2_hi, ch, 320, m64);
    } else {
        unpack_bf16_64(h0_lo, conv_hist_wb, 0, m64);
        unpack_bf16_64(h0_hi, conv_hist_wb, 64, m64);
        unpack_bf16_64(h1_lo, conv_hist_wb, 128, m64);
        unpack_bf16_64(h1_hi, conv_hist_wb, 192, m64);
        unpack_bf16_64(h2_lo, conv_hist_wb, 256, m64);
        unpack_bf16_64(h2_hi, conv_hist_wb, 320, m64);
    }

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const int32_t r_off = static_cast<int32_t>(t * HEAD_DIM);
        vector_float raw_lo, raw_hi;
        asc_loadalign(raw_lo, const_cast<__ubuf__ float*>(raw_seq_fp32), r_off);
        asc_loadalign(raw_hi, const_cast<__ubuf__ float*>(raw_seq_fp32), r_off + 64);

        // Exact BF16 rounding of raw QKV before Conv1D (matches PyTorch/CANN Golden & FusedConv,
        // prevents MXFP8 bucket flips on legacy/G>=2 paths — BUG-02!) + pack to conv_hist_wb[3 + t].
        vector_bf16 raw_bf0, raw_bf1;
        asc_float2bfloat16_rn(raw_bf0, raw_lo, m64);
        asc_float2bfloat16_rn(raw_bf1, raw_hi, m64);
        const int32_t wb_off = static_cast<int32_t>((3u + t) * HEAD_DIM);
        asc_shiftleft_scalar((vector_uint32_t&)raw_lo, (vector_uint32_t&)raw_bf0, 16, m64);
        asc_shiftleft_scalar((vector_uint32_t&)raw_hi, (vector_uint32_t&)raw_bf1, 16, m64);
        if (__builtin_expect(conv_f16, 0)) {
            store_fp16_128(reinterpret_cast<__ubuf__ half*>(conv_hist_wb), wb_off, raw_lo, raw_hi, m64);
        } else {
            asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_hist_wb + wb_off),
                                (vector_uint32_t&)raw_bf0, m64);
            asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_hist_wb + wb_off + 64),
                                (vector_uint32_t&)raw_bf1, m64);
        }

        // (h0*w0 + h1*w1) + (h2*w2 + raw*w3)
        vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
        vector_float p23_lo = asc_fma(raw_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
        vector_float c_lo;
        asc_add(c_lo, p01_lo, p23_lo, m64);

        vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
        vector_float p23_hi = asc_fma(raw_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
        vector_float c_hi;
        asc_add(c_hi, p01_hi, p23_hi, m64);

        vector_float s_lo, s_hi;
        silu_64(s_lo, c_lo, m64);
        silu_64(s_hi, c_hi, m64);

        store_bf16_128(conv_out_seq, r_off, s_lo, s_hi, m64);

        if (t + 1u < seq_len) {
            h0_lo = h1_lo; h0_hi = h1_hi;
            h1_lo = h2_lo; h1_hi = h2_hi;
            h2_lo = raw_lo; h2_hi = raw_hi;
        }
    }
    asc_mem_bar(VST_VLD);
}

static constexpr uint32_t FUSED_CONV_HIST_OFF_B  = 32768u; // [32768..48128): 3 x 5120 B BF16 [3+S, 128]
static constexpr uint32_t FUSED_CONV_HIST_STRIDE = 5120u;
static constexpr uint32_t FUSED_CONV_W_OFF_B     = 48128u; // [48128..54272): 3 x 2048 B BF16/FP32 [4, 128]
static constexpr uint32_t FUSED_CONV_W_STRIDE    = 2048u;
static constexpr uint32_t FUSED_REP_RAWK_OFF_B   = 54272u; // [54272..56320): <=8 x 256 B BF16 rawk
static constexpr uint32_t FUSED_REP_RAWV_OFF_B   = 56320u; // [56320..58368): <=8 x 256 B BF16 rawv
static constexpr uint32_t FUSED_REP_GK_OFF_B     = 58368u; // [58368..62464): <=8 x 512 B FP32 g
static constexpr uint32_t FUSED_REP_BETA_OFF_B   = 62464u; // [62464..62720): <=64 x 4 B FP32 beta (total 62720 <= 65536!)

// =============================================================================
// Phase 1B VF: Fused 3-Branch (Q, K, V) BF16-Input Causal K=4 Conv1D + 2x-Unrolled SiLU
//   - Replaces 6 separate VF launches per item (3x deinterleave + 3x conv1d_silu) with 1 VF!
//   - When DeintlvBf16W=true (CONV_LAYOUT_3_N_D_4 BF16): deinterleaves [128,4]->[4,128] and
//     converts to FP32 100% in registers (0 UB writeback, 0 conv_w barriers)!
//   - 2-token unrolled SiLU overlaps 4 independent VEXP/VDIV chains across tokens (t, t+1)!
//   - conv_hist_wb[0..2] is 100% READ-ONLY -> runs concurrently with async conv_state MTE3!
// =============================================================================
template <bool DeintlvBf16W, bool WriteQKSum = false, bool ConvF16 = false, bool SplitBrVloop = false>
static __simd_vf__ void conv1d_silu_3br_bf16in_vf(
    __ubuf__ bf16* out_q,
    __ubuf__ bf16* out_k,
    __ubuf__ bf16* out_v,
    __ubuf__ const uint8_t* state_slot_u8,
    uint32_t seq_len,
    bool conv_w_f32,
    __ubuf__ float* qk_sum_out = nullptr
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);

    for (uint32_t br = 0u; br < 3u; ++br) {
        __ubuf__ bf16* conv_out_seq = (br == 0u) ? out_q : ((br == 1u) ? out_k : out_v);
        __ubuf__ const bf16* conv_hist_wb = reinterpret_cast<__ubuf__ const bf16*>(
            state_slot_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
        __ubuf__ half* conv_hist_f16 = const_cast<__ubuf__ half*>(
            reinterpret_cast<__ubuf__ const half*>(conv_hist_wb));
        __ubuf__ const void* conv_w = static_cast<__ubuf__ const void*>(
            state_slot_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE);

        vector_float w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
        if constexpr (DeintlvBf16W) {
            __ubuf__ bf16* wb = const_cast<__ubuf__ bf16*>(reinterpret_cast<__ubuf__ const bf16*>(conv_w));
            vector_bf16 v0, v1, v2, v3;
            asc_loadalign(v0, wb, 0);
            asc_loadalign(v1, wb, 128);
            asc_loadalign(v2, wb, 256);
            asc_loadalign(v3, wb, 384);
            vector_bf16 e01, o01, e23, o23, b0, b1, b2, b3;
            asc_deintlv(e01, o01, v0, v1);
            asc_deintlv(e23, o23, v2, v3);
            asc_deintlv(b0, b2, e01, e23);
            asc_deintlv(b1, b3, o01, o23);
            vector_uint32_t v_hi16;
            asc_duplicate_scalar(v_hi16, static_cast<uint32_t>(0xFFFF0000u));
            vector_float ev, od;
            unpack_bf16_pair_vshl_vand(ev, od, b0, v_hi16, m64);
            asc_intlv(w0_lo, w0_hi, ev, od);
            unpack_bf16_pair_vshl_vand(ev, od, b1, v_hi16, m64);
            asc_intlv(w1_lo, w1_hi, ev, od);
            unpack_bf16_pair_vshl_vand(ev, od, b2, v_hi16, m64);
            asc_intlv(w2_lo, w2_hi, ev, od);
            unpack_bf16_pair_vshl_vand(ev, od, b3, v_hi16, m64);
            asc_intlv(w3_lo, w3_hi, ev, od);
        } else if (conv_w_f32) {
            __ubuf__ float* wf = const_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ const float*>(conv_w));
            asc_loadalign(w0_lo, wf, 0);
            asc_loadalign(w0_hi, wf, 64);
            asc_loadalign(w1_lo, wf, 128);
            asc_loadalign(w1_hi, wf, 192);
            asc_loadalign(w2_lo, wf, 256);
            asc_loadalign(w2_hi, wf, 320);
            asc_loadalign(w3_lo, wf, 384);
            asc_loadalign(w3_hi, wf, 448);
        } else {
            __ubuf__ const bf16* wb = reinterpret_cast<__ubuf__ const bf16*>(conv_w);
            unpack_bf16_64(w0_lo, wb, 0, m64);
            unpack_bf16_64(w0_hi, wb, 64, m64);
            unpack_bf16_64(w1_lo, wb, 128, m64);
            unpack_bf16_64(w1_hi, wb, 192, m64);
            unpack_bf16_64(w2_lo, wb, 256, m64);
            unpack_bf16_64(w2_hi, wb, 320, m64);
            unpack_bf16_64(w3_lo, wb, 384, m64);
            unpack_bf16_64(w3_hi, wb, 448, m64);
        }

        vector_float h0_lo, h0_hi, h1_lo, h1_hi, h2_lo, h2_hi;
        if constexpr (ConvF16) {
            unpack_fp16_64(h0_lo, conv_hist_f16, 0, m64);
            unpack_fp16_64(h0_hi, conv_hist_f16, 64, m64);
            unpack_fp16_64(h1_lo, conv_hist_f16, 128, m64);
            unpack_fp16_64(h1_hi, conv_hist_f16, 192, m64);
            unpack_fp16_64(h2_lo, conv_hist_f16, 256, m64);
            unpack_fp16_64(h2_hi, conv_hist_f16, 320, m64);
        } else {
            unpack_bf16_64(h0_lo, conv_hist_wb, 0, m64);
            unpack_bf16_64(h0_hi, conv_hist_wb, 64, m64);
            unpack_bf16_64(h1_lo, conv_hist_wb, 128, m64);
            unpack_bf16_64(h1_hi, conv_hist_wb, 192, m64);
            unpack_bf16_64(h2_lo, conv_hist_wb, 256, m64);
            unpack_bf16_64(h2_hi, conv_hist_wb, 320, m64);
        }

        uint32_t t = 0u;
#if CCE_MEGA_KDA_TU_ROLE == 2
        if constexpr (WriteQKSum && !ConvF16 && SplitBrVloop) {
            if (br < 2u) {
                asm volatile(".p2align 3\n\tsnop\n");
                for (; t + 1u < seq_len; t += 2u) {
                    const int32_t r0 = static_cast<int32_t>(t * HEAD_DIM);
                    const int32_t wb0 = static_cast<int32_t>((3u + t) * HEAD_DIM);
                    vector_float raw0_lo, raw0_hi, raw1_lo, raw1_hi;
                    unpack_bf16_64(raw0_lo, conv_hist_wb, wb0, m64);
                    unpack_bf16_64(raw0_hi, conv_hist_wb, wb0 + 64, m64);
                    unpack_bf16_64(raw1_lo, conv_hist_wb, wb0 + 128, m64);
                    unpack_bf16_64(raw1_hi, conv_hist_wb, wb0 + 192, m64);

                    vector_float c0_lo, c0_hi, c1_lo, c1_hi;
                    {
                        vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
                        vector_float p23_lo = asc_fma(raw0_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
                        asc_add(c0_lo, p01_lo, p23_lo, m64);
                        vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
                        vector_float p23_hi = asc_fma(raw0_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
                        asc_add(c0_hi, p01_hi, p23_hi, m64);
                    }
                    {
                        vector_float p01_lo = asc_fma(h2_lo, w1_lo, v_mul(h1_lo, w0_lo, m64), m64);
                        vector_float p23_lo = asc_fma(raw1_lo, w3_lo, v_mul(raw0_lo, w2_lo, m64), m64);
                        asc_add(c1_lo, p01_lo, p23_lo, m64);
                        vector_float p01_hi = asc_fma(h2_hi, w1_hi, v_mul(h1_hi, w0_hi, m64), m64);
                        vector_float p23_hi = asc_fma(raw1_hi, w3_hi, v_mul(raw0_hi, w2_hi, m64), m64);
                        asc_add(c1_hi, p01_hi, p23_hi, m64);
                    }

                    h0_lo = h2_lo;   h0_hi = h2_hi;
                    h1_lo = raw0_lo; h1_hi = raw0_hi;
                    h2_lo = raw1_lo; h2_hi = raw1_hi;

                    vector_float n0_lo, n0_hi, n1_lo, n1_hi;
                    asc_neg(n0_lo, c0_lo, m64); asc_neg(n0_hi, c0_hi, m64);
                    asc_neg(n1_lo, c1_lo, m64); asc_neg(n1_hi, c1_hi, m64);
                    vector_float e0_lo, e0_hi, e1_lo, e1_hi;
                    asc_exp(e0_lo, n0_lo, m64); asc_exp(e0_hi, n0_hi, m64);
                    asc_exp(e1_lo, n1_lo, m64); asc_exp(e1_hi, n1_hi, m64);
                    asc_add_scalar(e0_lo, e0_lo, 1.0f, m64); asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
                    asc_add_scalar(e1_lo, e1_lo, 1.0f, m64); asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);
                    vector_float s0_lo, s0_hi, s1_lo, s1_hi;
                    asc_div(s0_lo, c0_lo, e0_lo, m64); asc_div(s0_hi, c0_hi, e0_hi, m64);
                    asc_div(s1_lo, c1_lo, e1_lo, m64); asc_div(s1_hi, c1_hi, e1_hi, m64);

                    vector_bf16 bf0_lo, bf0_hi, bf1_lo, bf1_hi;
                    asc_float2bfloat16_rn(bf0_lo, s0_lo, m64); asc_float2bfloat16_rn(bf0_hi, s0_hi, m64);
                    asc_float2bfloat16_rn(bf1_lo, s1_lo, m64); asc_float2bfloat16_rn(bf1_hi, s1_hi, m64);
                    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0),       (vector_uint32_t&)bf0_lo, m64);
                    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 64),  (vector_uint32_t&)bf0_hi, m64);
                    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 128), (vector_uint32_t&)bf1_lo, m64);
                    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 192), (vector_uint32_t&)bf1_hi, m64);

                    vector_float q0_lo, q0_hi, q1_lo, q1_hi;
                    asc_shiftleft_scalar((vector_uint32_t&)q0_lo, (vector_uint32_t&)bf0_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q0_hi, (vector_uint32_t&)bf0_hi, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q1_lo, (vector_uint32_t&)bf1_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q1_hi, (vector_uint32_t&)bf1_hi, 16, m64);
                    vector_float sq0 = asc_fma(q0_hi, q0_hi, v_mul(q0_lo, q0_lo, m64), m64);
                    vector_float sq1 = asc_fma(q1_hi, q1_hi, v_mul(q1_lo, q1_lo, m64), m64);
                    vector_float sum0, sum1;
                    asc_reduce_sum(sum0, sq0, m64);
                    asc_reduce_sum(sum1, sq1, m64);
                    asc_storealign_1st(qk_sum_out + br * 16u + t, sum0);
                    asc_storealign_1st(qk_sum_out + br * 16u + t + 1u, sum1);
                }
            } else {
                asm volatile(".p2align 3\n\tsnop\n");
                for (; t + 1u < seq_len; t += 2u) {
                    const int32_t r0 = static_cast<int32_t>(t * HEAD_DIM);
                    const int32_t wb0 = static_cast<int32_t>((3u + t) * HEAD_DIM);
                    vector_float raw0_lo, raw0_hi, raw1_lo, raw1_hi;
                    unpack_bf16_64(raw0_lo, conv_hist_wb, wb0, m64);
                    unpack_bf16_64(raw0_hi, conv_hist_wb, wb0 + 64, m64);
                    unpack_bf16_64(raw1_lo, conv_hist_wb, wb0 + 128, m64);
                    unpack_bf16_64(raw1_hi, conv_hist_wb, wb0 + 192, m64);

                    vector_float c0_lo, c0_hi, c1_lo, c1_hi;
                    {
                        vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
                        vector_float p23_lo = asc_fma(raw0_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
                        asc_add(c0_lo, p01_lo, p23_lo, m64);
                        vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
                        vector_float p23_hi = asc_fma(raw0_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
                        asc_add(c0_hi, p01_hi, p23_hi, m64);
                    }
                    {
                        vector_float p01_lo = asc_fma(h2_lo, w1_lo, v_mul(h1_lo, w0_lo, m64), m64);
                        vector_float p23_lo = asc_fma(raw1_lo, w3_lo, v_mul(raw0_lo, w2_lo, m64), m64);
                        asc_add(c1_lo, p01_lo, p23_lo, m64);
                        vector_float p01_hi = asc_fma(h2_hi, w1_hi, v_mul(h1_hi, w0_hi, m64), m64);
                        vector_float p23_hi = asc_fma(raw1_hi, w3_hi, v_mul(raw0_hi, w2_hi, m64), m64);
                        asc_add(c1_hi, p01_hi, p23_hi, m64);
                    }

                    h0_lo = h2_lo;   h0_hi = h2_hi;
                    h1_lo = raw0_lo; h1_hi = raw0_hi;
                    h2_lo = raw1_lo; h2_hi = raw1_hi;

                    vector_float n0_lo, n0_hi, n1_lo, n1_hi;
                    asc_neg(n0_lo, c0_lo, m64); asc_neg(n0_hi, c0_hi, m64);
                    asc_neg(n1_lo, c1_lo, m64); asc_neg(n1_hi, c1_hi, m64);
                    vector_float e0_lo, e0_hi, e1_lo, e1_hi;
                    asc_exp(e0_lo, n0_lo, m64); asc_exp(e0_hi, n0_hi, m64);
                    asc_exp(e1_lo, n1_lo, m64); asc_exp(e1_hi, n1_hi, m64);
                    asc_add_scalar(e0_lo, e0_lo, 1.0f, m64); asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
                    asc_add_scalar(e1_lo, e1_lo, 1.0f, m64); asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);
                    vector_float s0_lo, s0_hi, s1_lo, s1_hi;
                    asc_div(s0_lo, c0_lo, e0_lo, m64); asc_div(s0_hi, c0_hi, e0_hi, m64);
                    asc_div(s1_lo, c1_lo, e1_lo, m64); asc_div(s1_hi, c1_hi, e1_hi, m64);

                    store_bf16_128(conv_out_seq, r0, s0_lo, s0_hi, m64);
                    store_bf16_128(conv_out_seq, r0 + 128, s1_lo, s1_hi, m64);
                }
            }
        } else
#endif
        for (; t + 1u < seq_len; t += 2u) {
            const int32_t r0 = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t wb0 = static_cast<int32_t>((3u + t) * HEAD_DIM);
            vector_float raw0_lo, raw0_hi, raw1_lo, raw1_hi;
            unpack_bf16_64(raw0_lo, conv_hist_wb, wb0, m64);
            unpack_bf16_64(raw0_hi, conv_hist_wb, wb0 + 64, m64);
            unpack_bf16_64(raw1_lo, conv_hist_wb, wb0 + 128, m64);
            unpack_bf16_64(raw1_hi, conv_hist_wb, wb0 + 192, m64);

            vector_float c0_lo, c0_hi, c1_lo, c1_hi;
            {
                vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
                vector_float p23_lo = asc_fma(raw0_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
                asc_add(c0_lo, p01_lo, p23_lo, m64);
                vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
                vector_float p23_hi = asc_fma(raw0_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
                asc_add(c0_hi, p01_hi, p23_hi, m64);
            }
            {
                vector_float p01_lo = asc_fma(h2_lo, w1_lo, v_mul(h1_lo, w0_lo, m64), m64);
                vector_float p23_lo = asc_fma(raw1_lo, w3_lo, v_mul(raw0_lo, w2_lo, m64), m64);
                asc_add(c1_lo, p01_lo, p23_lo, m64);
                vector_float p01_hi = asc_fma(h2_hi, w1_hi, v_mul(h1_hi, w0_hi, m64), m64);
                vector_float p23_hi = asc_fma(raw1_hi, w3_hi, v_mul(raw0_hi, w2_hi, m64), m64);
                asc_add(c1_hi, p01_hi, p23_hi, m64);
            }

            h0_lo = h2_lo;   h0_hi = h2_hi;
            h1_lo = raw0_lo; h1_hi = raw0_hi;
            h2_lo = raw1_lo; h2_hi = raw1_hi;
            if constexpr (ConvF16) {
                asc_mem_bar(VLD_VST);
                store_fp16_128(conv_hist_f16, wb0,       h1_lo, h1_hi, m64);
                store_fp16_128(conv_hist_f16, wb0 + 128, h2_lo, h2_hi, m64);
            }

            vector_float n0_lo, n0_hi, n1_lo, n1_hi;
            asc_neg(n0_lo, c0_lo, m64);
            asc_neg(n0_hi, c0_hi, m64);
            asc_neg(n1_lo, c1_lo, m64);
            asc_neg(n1_hi, c1_hi, m64);

            vector_float e0_lo, e0_hi, e1_lo, e1_hi;
            asc_exp(e0_lo, n0_lo, m64);
            asc_exp(e0_hi, n0_hi, m64);
            asc_exp(e1_lo, n1_lo, m64);
            asc_exp(e1_hi, n1_hi, m64);

            asc_add_scalar(e0_lo, e0_lo, 1.0f, m64);
            asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
            asc_add_scalar(e1_lo, e1_lo, 1.0f, m64);
            asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);

            vector_float s0_lo, s0_hi, s1_lo, s1_hi;
            asc_div(s0_lo, c0_lo, e0_lo, m64);
            asc_div(s0_hi, c0_hi, e0_hi, m64);
            asc_div(s1_lo, c1_lo, e1_lo, m64);
            asc_div(s1_hi, c1_hi, e1_hi, m64);

            if constexpr (WriteQKSum) {
                vector_bf16 bf0_lo, bf0_hi, bf1_lo, bf1_hi;
                asc_float2bfloat16_rn(bf0_lo, s0_lo, m64);
                asc_float2bfloat16_rn(bf0_hi, s0_hi, m64);
                asc_float2bfloat16_rn(bf1_lo, s1_lo, m64);
                asc_float2bfloat16_rn(bf1_hi, s1_hi, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0),       (vector_uint32_t&)bf0_lo, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 64),  (vector_uint32_t&)bf0_hi, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 128), (vector_uint32_t&)bf1_lo, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r0 + 192), (vector_uint32_t&)bf1_hi, m64);
                // Register-round float(BF16(s)) -> precompute exact Q/K L2-norm sum-of-squares (0 Stage A0!)
                {
                    vector_float q0_lo, q0_hi, q1_lo, q1_hi;
                    asc_shiftleft_scalar((vector_uint32_t&)q0_lo, (vector_uint32_t&)bf0_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q0_hi, (vector_uint32_t&)bf0_hi, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q1_lo, (vector_uint32_t&)bf1_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q1_hi, (vector_uint32_t&)bf1_hi, 16, m64);
                    vector_float sq0 = asc_fma(q0_hi, q0_hi, v_mul(q0_lo, q0_lo, m64), m64);
                    vector_float sq1 = asc_fma(q1_hi, q1_hi, v_mul(q1_lo, q1_lo, m64), m64);
                    vector_float sum0, sum1;
                    asc_reduce_sum(sum0, sq0, m64);
                    asc_reduce_sum(sum1, sq1, m64);
                    asc_storealign_1st(qk_sum_out + br * 16u + t, sum0);
                    asc_storealign_1st(qk_sum_out + br * 16u + t + 1u, sum1);
                }
            } else {
                store_bf16_128(conv_out_seq, r0, s0_lo, s0_hi, m64);
                store_bf16_128(conv_out_seq, r0 + 128, s1_lo, s1_hi, m64);
            }
        }
        if (t < seq_len) {
            const int32_t r_off  = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t wb_off = static_cast<int32_t>((3u + t) * HEAD_DIM);
            vector_float raw_lo, raw_hi;
            unpack_bf16_64(raw_lo, conv_hist_wb, wb_off, m64);
            unpack_bf16_64(raw_hi, conv_hist_wb, wb_off + 64, m64);
            vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
            vector_float p23_lo = asc_fma(raw_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
            vector_float c_lo;
            asc_add(c_lo, p01_lo, p23_lo, m64);
            vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
            vector_float p23_hi = asc_fma(raw_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
            vector_float c_hi;
            asc_add(c_hi, p01_hi, p23_hi, m64);
            if constexpr (ConvF16) {
                asc_mem_bar(VLD_VST);
                store_fp16_128(conv_hist_f16, wb_off, raw_lo, raw_hi, m64);
            }
            vector_float s_lo, s_hi;
            silu_64(s_lo, c_lo, m64);
            silu_64(s_hi, c_hi, m64);
            if constexpr (WriteQKSum) {
                vector_bf16 bf_lo, bf_hi;
                asc_float2bfloat16_rn(bf_lo, s_lo, m64);
                asc_float2bfloat16_rn(bf_hi, s_hi, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r_off),      (vector_uint32_t&)bf_lo, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(conv_out_seq + r_off + 64), (vector_uint32_t&)bf_hi, m64);
                if (!SplitBrVloop || br < 2u) {
                    vector_float q_lo, q_hi;
                    asc_shiftleft_scalar((vector_uint32_t&)q_lo, (vector_uint32_t&)bf_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)q_hi, (vector_uint32_t&)bf_hi, 16, m64);
                    vector_float sq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
                    vector_float sum;
                    asc_reduce_sum(sum, sq, m64);
                    asc_storealign_1st(qk_sum_out + br * 16u + t, sum);
                }
            } else {
                store_bf16_128(conv_out_seq, r_off, s_lo, s_hi, m64);
            }
        }
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (DeintlvBf16W && WriteQKSum && !ConvF16 && !SplitBrVloop) {
        asm volatile("snop\n");
    }
#elif CCE_MEGA_KDA_TU_ROLE == 2
    // dav-3510 4KB VF I-cache layout guard (zero-runtime-cost cold tail):
    // separates conv110 from quant1/tok_a0/tok_sch mod-4K in B=256 S=1 (0 executed insns).
    if constexpr (!DeintlvBf16W && !WriteQKSum && ConvF16 && !SplitBrVloop) {
        if (__builtin_expect(seq_len == 0xFFFFu, 0)) {
#if CCE_MEGA_KDA_WEIGHT_ND == 0
            asm volatile(".rept 755\n\tsnop\n\t.endr\n");
#else
            asm volatile(".rept 756\n\tsnop\n\t.endr\n");
#endif
        }
    }
#if defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
    // 18-TU NZ n12.o 4KB layout guard (zero-runtime-cost cold tail): shifts hot conv1d<1,1,0,1> to pg=1 (0 mod 8).
    if constexpr (!DeintlvBf16W && WriteQKSum && !ConvF16 && !SplitBrVloop) {
        if (__builtin_expect(seq_len == 0xFFFFu, 0)) {
            asm volatile(".rept 2\n\tsnop\n\t.endr\n");
        }
    }
#endif
#endif
}

// Convert FusedConv new raw QKV rows [3 .. 3+seq_len-1] in-place from BF16 -> FP16
// before writing back FP16 conv_state[0 .. seq_len+1] (rows 1..2 are already FP16).
static __simd_vf__ void conv_f16_pack_wb_3br_vf(
    __ubuf__ uint8_t* state_slot_u8,
    uint32_t seq_len
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    for (uint32_t br = 0u; br < 3u; ++br) {
        __ubuf__ bf16* hist_wb = reinterpret_cast<__ubuf__ bf16*>(
            state_slot_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
        __ubuf__ half* hist_f16 = reinterpret_cast<__ubuf__ half*>(hist_wb);
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const int32_t off = static_cast<int32_t>((3u + t) * HEAD_DIM);
            vector_float r0, r1;
            unpack_bf16_64(r0, hist_wb, off, m64);
            unpack_bf16_64(r1, hist_wb, off + 64, m64);
            store_fp16_128(hist_f16, off, r0, r1, m64);
        }
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void conv1d_silu_seq_f32state_vf(
    __ubuf__ bf16* conv_out_seq,
    __ubuf__ float* conv_hist_wb_f32,
    __ubuf__ const float* raw_seq_fp32,
    __ubuf__ const void* conv_w,
    uint32_t seq_len,
    bool conv_w_f32
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    // Load 4 filter taps [4, 128] (BF16 or FP32) -> FP32 vector regs
    vector_float w0_lo, w0_hi, w1_lo, w1_hi, w2_lo, w2_hi, w3_lo, w3_hi;
    if (conv_w_f32) {
        __ubuf__ float* wf = const_cast<__ubuf__ float*>(reinterpret_cast<__ubuf__ const float*>(conv_w));
        asc_loadalign(w0_lo, wf, 0);
        asc_loadalign(w0_hi, wf, 64);
        asc_loadalign(w1_lo, wf, 128);
        asc_loadalign(w1_hi, wf, 192);
        asc_loadalign(w2_lo, wf, 256);
        asc_loadalign(w2_hi, wf, 320);
        asc_loadalign(w3_lo, wf, 384);
        asc_loadalign(w3_hi, wf, 448);
    } else {
        __ubuf__ const bf16* wb = reinterpret_cast<__ubuf__ const bf16*>(conv_w);
        unpack_bf16_64(w0_lo, wb, 0, m64);
        unpack_bf16_64(w0_hi, wb, 64, m64);
        unpack_bf16_64(w1_lo, wb, 128, m64);
        unpack_bf16_64(w1_hi, wb, 192, m64);
        unpack_bf16_64(w2_lo, wb, 256, m64);
        unpack_bf16_64(w2_hi, wb, 320, m64);
        unpack_bf16_64(w3_lo, wb, 384, m64);
        unpack_bf16_64(w3_hi, wb, 448, m64);
    }

    // Load initial 3 FP32 history rows [0..2] -> FP32 vector regs
    vector_float h0_lo, h0_hi, h1_lo, h1_hi, h2_lo, h2_hi;
    asc_loadalign(h0_lo, conv_hist_wb_f32, 0);
    asc_loadalign(h0_hi, conv_hist_wb_f32, 64);
    asc_loadalign(h1_lo, conv_hist_wb_f32, 128);
    asc_loadalign(h1_hi, conv_hist_wb_f32, 192);
    asc_loadalign(h2_lo, conv_hist_wb_f32, 256);
    asc_loadalign(h2_hi, conv_hist_wb_f32, 320);

    for (uint32_t t = 0u; t < seq_len; ++t) {
        const int32_t r_off = static_cast<int32_t>(t * HEAD_DIM);
        vector_float raw_lo, raw_hi;
        asc_loadalign(raw_lo, const_cast<__ubuf__ float*>(raw_seq_fp32), r_off);
        asc_loadalign(raw_hi, const_cast<__ubuf__ float*>(raw_seq_fp32), r_off + 64);

        // (h0*w0 + h1*w1) + (h2*w2 + raw*w3)
        vector_float p01_lo = asc_fma(h1_lo, w1_lo, v_mul(h0_lo, w0_lo, m64), m64);
        vector_float p23_lo = asc_fma(raw_lo, w3_lo, v_mul(h2_lo, w2_lo, m64), m64);
        vector_float c_lo;
        asc_add(c_lo, p01_lo, p23_lo, m64);

        vector_float p01_hi = asc_fma(h1_hi, w1_hi, v_mul(h0_hi, w0_hi, m64), m64);
        vector_float p23_hi = asc_fma(raw_hi, w3_hi, v_mul(h2_hi, w2_hi, m64), m64);
        vector_float c_hi;
        asc_add(c_hi, p01_hi, p23_hi, m64);

        vector_float s_lo, s_hi;
        silu_64(s_lo, c_lo, m64);
        silu_64(s_hi, c_hi, m64);

        store_bf16_128(conv_out_seq, r_off, s_lo, s_hi, m64);

        // Store full FP32 raw to conv_hist_wb_f32[3 + t] and keep exact FP32 history window!
        const int32_t wb_off = static_cast<int32_t>((3u + t) * HEAD_DIM);
        asc_storealign(conv_hist_wb_f32 + wb_off, raw_lo, m64);
        asc_storealign(conv_hist_wb_f32 + wb_off + 64, raw_hi, m64);

        if (t + 1u < seq_len) {
            h0_lo = h1_lo; h0_hi = h1_hi;
            h1_lo = h2_lo; h1_hi = h2_hi;
            h2_lo = raw_lo; h2_hi = raw_hi;
        }
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void conv1d_zero_seq_vf(__ubuf__ bf16* conv_out_seq, uint32_t seq_len) {
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_float zf;
    asc_duplicate_scalar(zf, 0.0f);
    vector_bf16 zb;
    pack_bf16_128(zb, zf, zf, m16);
    for (uint32_t t = 0u; t < seq_len; ++t) {
        asc_storealign(conv_out_seq + static_cast<int32_t>(t * HEAD_DIM), zb, m16);
    }
    asc_mem_bar(VST_VLD);
}

// In-place [128, 4] BF16 -> [4, 128] BF16 deinterleave via 2 rounds (4 VDINTLV.B16 instructions).
// Zero extra UB, zero extra HBM traffic, 0.00e+00 bit-exact with contiguous [3, N, 4, 128]!
static __simd_vf__ void conv1d_deinterleave_w_vf(__ubuf__ bf16* conv_w) {
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    vector_bf16 v0, v1, v2, v3;
    asc_loadalign(v0, conv_w, 0);
    asc_loadalign(v1, conv_w, 128);
    asc_loadalign(v2, conv_w, 256);
    asc_loadalign(v3, conv_w, 384);
    vector_bf16 e01, o01, e23, o23;
    asc_deintlv(e01, o01, v0, v1);
    asc_deintlv(e23, o23, v2, v3);
    vector_bf16 w0, w1, w2, w3;
    asc_deintlv(w0, w2, e01, e23);
    asc_deintlv(w1, w3, o01, o23);
    asc_mem_bar(VLD_VST);
    asc_storealign(conv_w,       w0, m16);
    asc_storealign(conv_w + 128, w1, m16);
    asc_storealign(conv_w + 256, w2, m16);
    asc_storealign(conv_w + 384, w3, m16);
    asc_mem_bar(VST_VLD);
}

// In-place [128, 4] FP32 -> [4, 128] FP32 deinterleave via 2 rounds x 2 halves (8 VDINTLV.B32 instructions).
// Peak 12 live VRegs (0 spills), zero extra UB, 0.00e+00 bit-exact with contiguous FP32 [3, N, 4, 128]!
static __simd_vf__ void conv1d_deinterleave_w_f32_vf(__ubuf__ float* conv_w) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_float v0, v1, v2, v3;
    asc_loadalign(v0, conv_w, 0);
    asc_loadalign(v1, conv_w, 64);
    asc_loadalign(v2, conv_w, 128);
    asc_loadalign(v3, conv_w, 192);
    vector_float e01, o01, e23, o23;
    asc_deintlv(e01, o01, v0, v1);
    asc_deintlv(e23, o23, v2, v3);
    vector_float w0_lo, w1_lo, w2_lo, w3_lo;
    asc_deintlv(w0_lo, w2_lo, e01, e23);
    asc_deintlv(w1_lo, w3_lo, o01, o23);

    vector_float v4, v5, v6, v7;
    asc_loadalign(v4, conv_w, 256);
    asc_loadalign(v5, conv_w, 320);
    asc_loadalign(v6, conv_w, 384);
    asc_loadalign(v7, conv_w, 448);
    vector_float e45, o45, e67, o67;
    asc_deintlv(e45, o45, v4, v5);
    asc_deintlv(e67, o67, v6, v7);
    vector_float w0_hi, w1_hi, w2_hi, w3_hi;
    asc_deintlv(w0_hi, w2_hi, e45, e67);
    asc_deintlv(w1_hi, w3_hi, o45, o67);

    asc_mem_bar(VLD_VST);
    asc_storealign(conv_w,       w0_lo, m64);
    asc_storealign(conv_w + 64,  w0_hi, m64);
    asc_storealign(conv_w + 128, w1_lo, m64);
    asc_storealign(conv_w + 192, w1_hi, m64);
    asc_storealign(conv_w + 256, w2_lo, m64);
    asc_storealign(conv_w + 320, w2_hi, m64);
    asc_storealign(conv_w + 384, w3_lo, m64);
    asc_storealign(conv_w + 448, w3_hi, m64);
    asc_mem_bar(VST_VLD);
}

// In-place [128] BF16 -> [128] FP32 unpack in a 512 B UB buffer (norm_gamma / dt_bias).
static __simd_vf__ void unpack_bf16_128_inplace_vf(__ubuf__ float* buf_f32) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    __ubuf__ const bf16* src_bf = reinterpret_cast<__ubuf__ const bf16*>(buf_f32);
    vector_float lo, hi;
    unpack_bf16_64(lo, src_bf, 0, m64);
    unpack_bf16_64(hi, src_bf, 64, m64);
    asc_mem_bar(VLD_VST);
    asc_storealign(buf_f32, lo, m64);
    asc_storealign(buf_f32 + 64, hi, m64);
    asc_mem_bar(VST_VLD);
}

__aicore__ inline void aiv_load_norm_gamma(__ubuf__ float* dst_f32, const MegaKdaParams& p) {
    if (p.norm_weight_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(dst_f32),
            to_gm_ptr<bf16>(p.output_norm_weight),
            1u, HEAD_DIM * sizeof(bf16), 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(bf16), HEAD_DIM * sizeof(bf16));
        pipe_sync<PIPE_MTE2, PIPE_V>(3u);
        unpack_bf16_128_inplace_vf(dst_f32);
    } else {
        asc_copy_gm2ub_align(
            dst_f32,
            to_gm_ptr<float>(p.output_norm_weight),
            1u, HEAD_DIM * sizeof(float), 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(float), HEAD_DIM * sizeof(float));
        pipe_sync<PIPE_MTE2, PIPE_V>(3u);
    }
}

__aicore__ inline float load_a_log_f32(const MegaKdaParams& p, uint32_t head) {
    if (p.a_log_is_bf16 != 0u) {
        const uint16_t bits = to_gm_ptr<const uint16_t>(p.A_log)[head];
        union {
            uint32_t u;
            float f;
        } cvt;
        cvt.u = static_cast<uint32_t>(bits) << 16u;
        return cvt.f;
    }
    return to_gm_ptr<const float>(p.A_log)[head];
}

// =============================================================================
// Phase 1 AIV Driver: Process one 128-col QKV slice (branch in {0,1,2}, head in [0,N))
//   - Direct 4-layout zero-copy conv1d_weight DMA (including raw [3*P,1,4] & strided [3,N,4,128]!)
//   - Double-buffered sequence pipeline (MTE2 next hist || PIPE_V cur Conv+SiLU || MTE3 prev wb)
// =============================================================================
__aicore__ inline void aiv_load_conv_weight(
    __ubuf__ void* dst_ub,
    const MegaKdaParams& p,
    uint32_t branch,
    uint32_t head
) {
    if (p.conv_weight_is_fp32 != 0u) {
        __ubuf__ float* dst_f32 = reinterpret_cast<__ubuf__ float*>(dst_ub);
        __gm__ float* w_gm = to_gm_ptr<float>(p.conv1d_weight);
        constexpr uint32_t F32_ROW_BYTES = HEAD_DIM * sizeof(float); // 512 B
        if (p.conv_layout == CONV_LAYOUT_3_N_4_D || p.conv_layout == CONV_LAYOUT_3_N_D_4) {
            const uint64_t off =
                static_cast<uint64_t>(branch) * p.conv_branch_stride_elems +
                static_cast<uint64_t>(p.conv_head_offset + head) * (CONV_K * HEAD_DIM);
            asc_copy_gm2ub_align(
                dst_f32, w_gm + off,
                1u, CONV_K * F32_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                CONV_K * F32_ROW_BYTES, CONV_K * F32_ROW_BYTES);
        } else if (p.conv_layout == CONV_LAYOUT_4_3P) {
            const uint64_t off =
                static_cast<uint64_t>(branch) * p.conv_branch_stride_elems +
                static_cast<uint64_t>(p.conv_head_offset + head) * HEAD_DIM;
            const uint64_t stride_bytes = (3ull * p.conv_branch_stride_elems) * sizeof(float);
            asc_copy_gm2ub_align(
                dst_f32, w_gm + off,
                CONV_K, F32_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                stride_bytes, F32_ROW_BYTES);
        } else {
            const uint64_t off = static_cast<uint64_t>(branch) * (CONV_K * HEAD_DIM);
            asc_copy_gm2ub_align(
                dst_f32, w_gm + off,
                1u, CONV_K * F32_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                CONV_K * F32_ROW_BYTES, CONV_K * F32_ROW_BYTES);
        }
        return;
    }
    __ubuf__ bf16* dst_bf16 = reinterpret_cast<__ubuf__ bf16*>(dst_ub);
    __gm__ bf16* w_gm = to_gm_ptr<bf16>(p.conv1d_weight);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16); // 256 B
    if (p.conv_layout == CONV_LAYOUT_3_N_4_D || p.conv_layout == CONV_LAYOUT_3_N_D_4) {
        // [3, N_conv, 4, 128] or physical [3, N_conv, 128, 4] -> single 1024 B contiguous burst!
        const uint64_t off =
            static_cast<uint64_t>(branch) * p.conv_branch_stride_elems +
            static_cast<uint64_t>(p.conv_head_offset + head) * (CONV_K * HEAD_DIM);
        asc_copy_gm2ub_align(
            dst_bf16, w_gm + off,
            1u, CONV_K * ROW_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            CONV_K * ROW_BYTES, CONV_K * ROW_BYTES);
    } else if (p.conv_layout == CONV_LAYOUT_4_3P) {
        // [4, 3*P_conv] contiguous -> 4 rows of 256 B with stride 3*P_conv*2 B
        const uint64_t off =
            static_cast<uint64_t>(branch) * p.conv_branch_stride_elems +
            static_cast<uint64_t>(p.conv_head_offset + head) * HEAD_DIM;
        const uint64_t stride_bytes = (3ull * p.conv_branch_stride_elems) * sizeof(bf16);
        asc_copy_gm2ub_align(
            dst_bf16, w_gm + off,
            CONV_K, ROW_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            stride_bytes, ROW_BYTES);
    } else {
        // [3, 4, 128] head-shared contiguous -> 1024 B contiguous burst
        const uint64_t off = static_cast<uint64_t>(branch) * (CONV_K * HEAD_DIM);
        asc_copy_gm2ub_align(
            dst_bf16, w_gm + off,
            1u, CONV_K * ROW_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            CONV_K * ROW_BYTES, CONV_K * ROW_BYTES);
    }
}

__aicore__ inline void aiv_run_conv1d_slice(
    __ubuf__ ConvUBPlan& ub,
    const MegaKdaParams& p,
    __ubuf__ const float* raw_fp32_base,
    __gm__ bf16* ws_branch_group_base,
    uint32_t branch,
    uint32_t head,
    uint32_t b_group_start,   // absolute sequence index of group start
    uint32_t seq_in_group_0,  // first sequence index (relative to group) owned by this AIV
    uint32_t my_seqs
) {
    if (my_seqs == 0u) return;

    const uint32_t S = p.S;
    const bool conv_f32 = (p.conv_state_is_fp32 == 1u);
    const bool conv_f16 = (p.conv_state_is_fp32 == 2u);
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t ch_off =
        (static_cast<uint64_t>(branch) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes =
        conv_row_elems * (conv_f32 ? sizeof(float) : sizeof(bf16));
    const uint64_t conv_slot_stride_elems = p.stride_conv_slot;
    const uint64_t ws_row_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t F32_ROW_BYTES = HEAD_DIM * sizeof(float);

    __gm__ bf16*  conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    __gm__ float* conv_state_f32_gm  = to_gm_ptr<float>(p.conv_state);

    // Load conv1d weights for (branch, head) once
    aiv_load_conv_weight(ub.conv_w, p, branch, head);

    // Prefetch first sequence's history (slot 0) if non-null
    const uint32_t b0_abs = b_group_start + seq_in_group_0;
    int32_t cur_idx = load_conv_slot(p, b0_abs);
    int32_t cur_acc = load_conv_acc(p, b0_abs);
    uint32_t cur_eff_s = batch_eff_steps(p, b0_abs);
    if (is_valid_slot(cur_idx, p.pad_slot_id)) {
        const uint32_t hist_off = clamp_conv_hist_off(cur_acc, p.conv_state_len);
        const uint64_t st_elem =
            static_cast<uint64_t>(cur_idx) * conv_slot_stride_elems +
            static_cast<uint64_t>(hist_off) * conv_row_elems + ch_off;
        if (conv_f32) {
            asc_copy_gm2ub_align(
                ub.conv_hist_wb_f32[0], conv_state_f32_gm + st_elem,
                3u, F32_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                conv_row_stride_bytes, F32_ROW_BYTES);
        } else {
            asc_copy_gm2ub_align(
                ub.conv_hist_wb[0], conv_state_bf16_gm + st_elem,
                3u, ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                conv_row_stride_bytes, ROW_BYTES);
        }
    }
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    for (uint32_t si = 0u; si < my_seqs; ++si) {
        const uint32_t slot = si & 1u;
        const uint32_t nxt_slot = slot ^ 1u;

        int32_t nxt_idx = p.pad_slot_id;
        int32_t nxt_acc = 0;
        uint32_t nxt_eff_s = 0u;
        if (si + 1u < my_seqs) {
            if (si >= 1u) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(nxt_slot);
            }
            const uint32_t b_nxt = b_group_start + seq_in_group_0 + si + 1u;
            nxt_idx = load_conv_slot(p, b_nxt);
            nxt_acc = load_conv_acc(p, b_nxt);
            nxt_eff_s = batch_eff_steps(p, b_nxt);
            if (is_valid_slot(nxt_idx, p.pad_slot_id)) {
                const uint32_t hist_off = clamp_conv_hist_off(nxt_acc, p.conv_state_len);
                const uint64_t st_elem =
                    static_cast<uint64_t>(nxt_idx) * conv_slot_stride_elems +
                    static_cast<uint64_t>(hist_off) * conv_row_elems + ch_off;
                if (conv_f32) {
                    asc_copy_gm2ub_align(
                        ub.conv_hist_wb_f32[nxt_slot], conv_state_f32_gm + st_elem,
                        3u, F32_ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP,
                        conv_row_stride_bytes, F32_ROW_BYTES);
                } else {
                    asc_copy_gm2ub_align(
                        ub.conv_hist_wb[nxt_slot], conv_state_bf16_gm + st_elem,
                        3u, ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP,
                        conv_row_stride_bytes, ROW_BYTES);
                }
            }
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_slot);
        }

        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
        if (si == 0u && p.conv_layout == CONV_LAYOUT_3_N_D_4) {
            if (conv_w_f32) {
                conv1d_deinterleave_w_f32_vf(ub.conv_w_f32);
            } else {
                conv1d_deinterleave_w_vf(ub.conv_w);
            }
        }
        if (si >= 2u) {
            pipe_wait<PIPE_MTE3, PIPE_V>(slot);
        }

        const bool cur_valid = is_valid_slot(cur_idx, p.pad_slot_id) && (cur_eff_s > 0u);
        if (!cur_valid) {
            conv1d_zero_seq_vf(ub.conv_out[slot], S);
        } else {
            __ubuf__ const void* cw_ptr = conv_w_f32
                ? static_cast<__ubuf__ const void*>(ub.conv_w_f32)
                : static_cast<__ubuf__ const void*>(ub.conv_w);
            if (conv_f32) {
                conv1d_silu_seq_f32state_vf(
                    ub.conv_out[slot],
                    ub.conv_hist_wb_f32[slot],
                    raw_fp32_base + static_cast<uint64_t>(si) * S * HEAD_DIM,
                    cw_ptr,
                    cur_eff_s,
                    conv_w_f32);
            } else {
                conv1d_silu_seq_vf(
                    ub.conv_out[slot],
                    ub.conv_hist_wb[slot],
                    raw_fp32_base + static_cast<uint64_t>(si) * S * HEAD_DIM,
                    cw_ptr,
                    cur_eff_s,
                    conv_w_f32,
                    conv_f16);
            }
            if (cur_eff_s < S) {
                conv1d_zero_seq_vf(ub.conv_out[slot] + cur_eff_s * HEAD_DIM, S - cur_eff_s);
            }
        }

        pipe_sync<PIPE_V, PIPE_MTE3>(slot);

        // Store conv_out [S, 128] -> ws_branch:
        //   - branch 0 (Q): [group_rows, P] (needed for in-place y_gated -> O_proj!)
        //   - branch 1/2 (K/V): Head-major [N, group_rows, 128] -> 1 contiguous 2 KB burst!
        if (branch == 0u) {
            const uint64_t ws_elem =
                static_cast<uint64_t>(seq_in_group_0 + si) * S * p.P +
                static_cast<uint64_t>(head) * HEAD_DIM;
            asc_copy_ub2gm_align(
                ws_branch_group_base + ws_elem,
                ub.conv_out[slot],
                S, ROW_BYTES,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                ws_row_stride_bytes, ROW_BYTES);
        } else {
            const uint64_t kv_elem =
                (static_cast<uint64_t>(head) * p.group_rows +
                 static_cast<uint64_t>(seq_in_group_0 + si) * S) * HEAD_DIM;
            const uint32_t seq_bytes = S * ROW_BYTES;
            asc_copy_ub2gm_align(
                ws_branch_group_base + kv_elem,
                ub.conv_out[slot],
                1u, seq_bytes,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                seq_bytes, seq_bytes);
        }

        // Single 2D DMA: store conv_hist_wb[1 .. cur_eff_s+2] -> conv_state[cur_idx, 0 : cur_eff_s+2]
        if (cur_valid) {
            const uint64_t st_wb_elem =
                static_cast<uint64_t>(cur_idx) * conv_slot_stride_elems + ch_off;
            if (conv_f32) {
                asc_copy_ub2gm_align(
                    conv_state_f32_gm + st_wb_elem,
                    ub.conv_hist_wb_f32[slot] + HEAD_DIM,
                    cur_eff_s + 2u, F32_ROW_BYTES,
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    conv_row_stride_bytes, F32_ROW_BYTES);
            } else {
                asc_copy_ub2gm_align(
                    conv_state_bf16_gm + st_wb_elem,
                    ub.conv_hist_wb[slot] + HEAD_DIM,
                    cur_eff_s + 2u, ROW_BYTES,
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    conv_row_stride_bytes, ROW_BYTES);
            }
        }

        if (si + 2u < my_seqs) {
            pipe_arrive<PIPE_MTE3, PIPE_V>(slot);
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
        }

        cur_idx = nxt_idx;
        cur_acc = nxt_acc;
        cur_eff_s = nxt_eff_s;
    }

    // Ensure all PIPE_V and PIPE_MTE3 work on conv_w/conv_hist_wb completes before next slice's PIPE_MTE2!
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

// =============================================================================
// Phase 1B Pure-AIV Conv1D + SiLU reading L2-resident FP32 ws_raw_qkv ([rows_g, 3*P])
//   Used in Multi-Group Step B (and Bal28 Prologue) after AIC computed QKV(g+1)!
//   2D 512B-aligned MTE2 bursts per sequence + double-buffered MTE2 || PIPE_V || MTE3!
// =============================================================================
__aicore__ inline void aiv_run_conv1d_from_gm_group(
    __ubuf__ ConvUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const float* raw_qkv_gm,
    __gm__ bf16* ws_q,
    __gm__ bf16* ws_k,
    __gm__ bf16* ws_v,
    uint32_t b_group_start,
    uint32_t b_cnt,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    const uint32_t total_ch = 3u * p.N;
    const uint32_t total_items = total_ch * b_cnt;
    const uint32_t item_start = (total_items * aiv_id) / num_aiv;
    const uint32_t item_end   = (total_items * (aiv_id + 1u)) / num_aiv;
    if (item_start >= item_end) return;

    const uint32_t S = p.S;
    const bool conv_f32 = (p.conv_state_is_fp32 == 1u);
    const bool conv_f16 = (p.conv_state_is_fp32 == 2u);
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes =
        conv_row_elems * (conv_f32 ? sizeof(float) : sizeof(bf16));
    const uint64_t conv_slot_stride_elems = p.stride_conv_slot;
    const uint64_t ws_row_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    const uint64_t raw_row_stride_bytes = static_cast<uint64_t>(3u * p.P) * sizeof(float);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t RAW_ROW_BYTES = HEAD_DIM * sizeof(float);  // 512 B

    __gm__ bf16*  conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    __gm__ float* conv_state_f32_gm  = to_gm_ptr<float>(p.conv_state);

    uint32_t cur_item = item_start;
    while (cur_item < item_end) {
        const uint32_t ch = cur_item / b_cnt;
        const uint32_t seq0 = cur_item - ch * b_cnt;
        const uint32_t ch_end = (ch + 1u) * b_cnt;
        const uint32_t seg_end = (item_end < ch_end) ? item_end : ch_end;
        const uint32_t seg_seqs = seg_end - cur_item;

        const uint32_t branch = ch / p.N;
        const uint32_t head   = ch - branch * p.N;
        const uint32_t raw_ch_off = ch * HEAD_DIM;
        const uint64_t conv_ch_off =
            (static_cast<uint64_t>(branch) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
        __gm__ bf16* ws_br = (branch == 0u) ? ws_q : ((branch == 1u) ? ws_k : ws_v);
        __gm__ const float* raw_ch_base = raw_qkv_gm + raw_ch_off;

        aiv_load_conv_weight(ub.conv_w, p, branch, head);

        // Prefetch sequence 0 (slot 0)
        int32_t cur_idx = load_conv_slot(p, b_group_start + seq0);
        int32_t cur_acc = load_conv_acc(p, b_group_start + seq0);
        uint32_t cur_eff_s = batch_eff_steps(p, b_group_start + seq0);
        if (is_valid_slot(cur_idx, p.pad_slot_id)) {
            const uint32_t hist_off = clamp_conv_hist_off(cur_acc, p.conv_state_len);
            const uint64_t st_elem =
                static_cast<uint64_t>(cur_idx) * conv_slot_stride_elems +
                static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
            if (conv_f32) {
                asc_copy_gm2ub_align(
                    ub.conv_hist_wb_f32[0], conv_state_f32_gm + st_elem,
                    3u, RAW_ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    conv_row_stride_bytes, RAW_ROW_BYTES);
            } else {
                asc_copy_gm2ub_align(
                    ub.conv_hist_wb[0], conv_state_bf16_gm + st_elem,
                    3u, ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    conv_row_stride_bytes, ROW_BYTES);
            }
            asc_copy_gm2ub_align(
                ub.raw_qkv_gm[0],
                const_cast<__gm__ float*>(raw_ch_base + static_cast<uint64_t>(seq0) * S * (3u * p.P)),
                S, RAW_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                raw_row_stride_bytes, RAW_ROW_BYTES);
        }
        pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

        for (uint32_t si = 0u; si < seg_seqs; ++si) {
            const uint32_t slot = si & 1u;
            const uint32_t nxt_slot = slot ^ 1u;

            int32_t nxt_idx = p.pad_slot_id;
            int32_t nxt_acc = 0;
            uint32_t nxt_eff_s = 0u;
            if (si + 1u < seg_seqs) {
                if (si >= 1u) {
                    pipe_wait<PIPE_MTE3, PIPE_MTE2>(nxt_slot);
                }
                const uint32_t s_nxt = seq0 + si + 1u;
                nxt_idx = load_conv_slot(p, b_group_start + s_nxt);
                nxt_acc = load_conv_acc(p, b_group_start + s_nxt);
                nxt_eff_s = batch_eff_steps(p, b_group_start + s_nxt);
                if (is_valid_slot(nxt_idx, p.pad_slot_id)) {
                    const uint32_t hist_off = clamp_conv_hist_off(nxt_acc, p.conv_state_len);
                    const uint64_t st_elem =
                        static_cast<uint64_t>(nxt_idx) * conv_slot_stride_elems +
                        static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
                    if (conv_f32) {
                        asc_copy_gm2ub_align(
                            ub.conv_hist_wb_f32[nxt_slot], conv_state_f32_gm + st_elem,
                            3u, RAW_ROW_BYTES, 0u, 0u, false,
                            asc_load_l2_cache_mode::NOTALLOC_KEEP,
                            conv_row_stride_bytes, RAW_ROW_BYTES);
                    } else {
                        asc_copy_gm2ub_align(
                            ub.conv_hist_wb[nxt_slot], conv_state_bf16_gm + st_elem,
                            3u, ROW_BYTES, 0u, 0u, false,
                            asc_load_l2_cache_mode::NOTALLOC_KEEP,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    asc_copy_gm2ub_align(
                        ub.raw_qkv_gm[nxt_slot],
                        const_cast<__gm__ float*>(raw_ch_base + static_cast<uint64_t>(s_nxt) * S * (3u * p.P)),
                        S, RAW_ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        raw_row_stride_bytes, RAW_ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_slot);
            }

            pipe_wait<PIPE_MTE2, PIPE_V>(slot);
            const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
            if (si == 0u && p.conv_layout == CONV_LAYOUT_3_N_D_4) {
                if (conv_w_f32) {
                    conv1d_deinterleave_w_f32_vf(ub.conv_w_f32);
                } else {
                    conv1d_deinterleave_w_vf(ub.conv_w);
                }
            }
            if (si >= 2u) {
                pipe_wait<PIPE_MTE3, PIPE_V>(slot);
            }

            const bool cur_valid = is_valid_slot(cur_idx, p.pad_slot_id) && (cur_eff_s > 0u);
            if (!cur_valid) {
                conv1d_zero_seq_vf(ub.conv_out[slot], S);
            } else {
                __ubuf__ const void* cw_ptr = conv_w_f32
                    ? static_cast<__ubuf__ const void*>(ub.conv_w_f32)
                    : static_cast<__ubuf__ const void*>(ub.conv_w);
                if (conv_f32) {
                    conv1d_silu_seq_f32state_vf(
                        ub.conv_out[slot],
                        ub.conv_hist_wb_f32[slot],
                        ub.raw_qkv_gm[slot],
                        cw_ptr,
                        cur_eff_s,
                        conv_w_f32);
                } else {
                    conv1d_silu_seq_vf(
                        ub.conv_out[slot],
                        ub.conv_hist_wb[slot],
                        ub.raw_qkv_gm[slot],
                        cw_ptr,
                        cur_eff_s,
                        conv_w_f32,
                        conv_f16);
                }
                if (cur_eff_s < S) {
                    conv1d_zero_seq_vf(ub.conv_out[slot] + cur_eff_s * HEAD_DIM, S - cur_eff_s);
                }
            }

            pipe_sync<PIPE_V, PIPE_MTE3>(slot);

            if (branch == 0u) {
                const uint64_t ws_elem =
                    static_cast<uint64_t>(seq0 + si) * S * p.P +
                    static_cast<uint64_t>(head) * HEAD_DIM;
                asc_copy_ub2gm_align(
                    ws_br + ws_elem,
                    ub.conv_out[slot],
                    S, ROW_BYTES,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    ws_row_stride_bytes, ROW_BYTES);
            } else {
                const uint64_t kv_elem =
                    (static_cast<uint64_t>(head) * p.group_rows +
                     static_cast<uint64_t>(seq0 + si) * S) * HEAD_DIM;
                const uint32_t seq_bytes = S * ROW_BYTES;
                asc_copy_ub2gm_align(
                    ws_br + kv_elem,
                    ub.conv_out[slot],
                    1u, seq_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    seq_bytes, seq_bytes);
            }

            if (cur_valid) {
                const uint64_t st_wb_elem =
                    static_cast<uint64_t>(cur_idx) * conv_slot_stride_elems + conv_ch_off;
                if (conv_f32) {
                    asc_copy_ub2gm_align(
                        conv_state_f32_gm + st_wb_elem,
                        ub.conv_hist_wb_f32[slot] + HEAD_DIM,
                        cur_eff_s + 2u, RAW_ROW_BYTES,
                        asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                        conv_row_stride_bytes, RAW_ROW_BYTES);
                } else {
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem,
                        ub.conv_hist_wb[slot] + HEAD_DIM,
                        cur_eff_s + 2u, ROW_BYTES,
                        asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                        conv_row_stride_bytes, ROW_BYTES);
                }
            }

            if (si + 2u < seg_seqs) {
                pipe_arrive<PIPE_MTE3, PIPE_V>(slot);
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
            }

            cur_idx = nxt_idx;
            cur_acc = nxt_acc;
            cur_eff_s = nxt_eff_s;
        }

        pipe_sync<PIPE_V, PIPE_MTE2>(0u);
        pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
        pipe_barrier(PIPE_MTE3);
        cur_item = seg_end;
    }
}

// =============================================================================
// Phase 1C Self-Owned Panel Conv1D + SiLU (for G == 1 Head-Panel Streaming!)
//   Processes the EXACT SAME cyclic head-major (h, b) items that
//   `aiv_run_recurrent_range[_replay](..., h0*b_cnt, (h0+panel_n)*b_cnt, aiv_id, num_aiv, true)`
//   immediately consumes on the SAME AIV!
//   -> ZERO cross-AIV barrier between Conv1D(p) and Recurrent(p) (100% AIC-free overlap)!
//   -> Double-buffered conv_w_pp[2] + raw_qkv_gm[2] + conv_hist_wb[2] + conv_out[2]!
// =============================================================================
__aicore__ inline void conv1d_panel_decode_task(
    uint32_t t_idx, uint32_t first_item, uint32_t num_aiv, uint32_t b_cnt,
    uint32_t& b_loc, uint32_t& head, uint32_t& br
) {
    const uint32_t ii = t_idx / 3u;
    br = t_idx - ii * 3u;
    const uint32_t item = first_item + ii * num_aiv;
    head = item / b_cnt;
    b_loc = item - head * b_cnt;
}

__aicore__ inline void conv1d_panel_issue_prefetch(
    __ubuf__ ConvUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const float* raw_panel_gm,
    __gm__ bf16* conv_state_bf16_gm,
    __gm__ float* conv_state_f32_gm,
    uint32_t b_group_start,
    uint32_t h0,
    uint32_t panel_n,
    uint64_t conv_row_stride_bytes,
    uint64_t conv_slot_stride_elems,
    uint64_t raw_panel_cols,
    uint64_t raw_row_stride_bytes,
    bool conv_f32,
    uint32_t slot,
    uint32_t b_loc,
    uint32_t head,
    uint32_t br,
    int32_t& out_idx,
    uint32_t& out_eff_s
) {
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t RAW_ROW_BYTES = HEAD_DIM * sizeof(float);
    const uint32_t S = p.S;

    aiv_load_conv_weight(
        (p.conv_weight_is_fp32 != 0u) ? static_cast<__ubuf__ void*>(ub.conv_w_f32_pp[slot])
                                      : static_cast<__ubuf__ void*>(ub.conv_w_pp[slot]),
        p, br, head);
    const uint32_t b_abs = b_group_start + b_loc;
    out_idx = load_conv_slot(p, b_abs);
    out_eff_s = batch_eff_steps(p, b_abs);
    const int32_t acc = load_conv_acc(p, b_abs);
    if (is_valid_slot(out_idx, p.pad_slot_id)) {
        const uint32_t hist_off = clamp_conv_hist_off(acc, p.conv_state_len);
        const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
        const uint64_t conv_ch_off =
            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
        const uint64_t st_elem =
            static_cast<uint64_t>(out_idx) * conv_slot_stride_elems +
            static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
        if (conv_f32) {
            asc_copy_gm2ub_align(
                ub.conv_hist_wb_f32[slot], conv_state_f32_gm + st_elem,
                3u, RAW_ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                conv_row_stride_bytes, RAW_ROW_BYTES);
        } else {
            asc_copy_gm2ub_align(
                ub.conv_hist_wb[slot], conv_state_bf16_gm + st_elem,
                3u, ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                conv_row_stride_bytes, ROW_BYTES);
        }
        const uint32_t raw_ch_off = (br * panel_n + (head - h0)) * HEAD_DIM;
        const uint64_t raw_elem = static_cast<uint64_t>(b_loc) * S * raw_panel_cols + raw_ch_off;
        asc_copy_gm2ub_align(
            ub.raw_qkv_gm[slot],
            const_cast<__gm__ float*>(raw_panel_gm + raw_elem),
            S, RAW_ROW_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            raw_row_stride_bytes, RAW_ROW_BYTES);
    }
}

static __aicore__ __attribute__((noinline)) void aiv_run_conv1d_panel_self_owned(
    __ubuf__ ConvUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const float* raw_panel_gm,
    __gm__ bf16* ws_q,
    __gm__ bf16* ws_k,
    __gm__ bf16* ws_v,
    uint32_t b_group_start,
    uint32_t b_cnt,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    const uint32_t w_start = h0 * b_cnt;
    const uint32_t w_end   = (h0 + panel_n) * b_cnt;
    const uint32_t first_item = w_start + aiv_id;
    if (first_item >= w_end) return;

    const uint32_t my_items = (w_end - 1u - first_item) / num_aiv + 1u;
    const uint32_t total_tasks = my_items * 3u;
    const uint32_t S = p.S;
    const bool conv_f32 = (p.conv_state_is_fp32 == 1u);
    const bool conv_f16 = (p.conv_state_is_fp32 == 2u);
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes =
        conv_row_elems * (conv_f32 ? sizeof(float) : sizeof(bf16));
    const uint64_t conv_slot_stride_elems = p.stride_conv_slot;
    const uint64_t ws_row_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    const uint64_t raw_panel_cols = static_cast<uint64_t>(3u * panel_n * HEAD_DIM);
    const uint64_t raw_row_stride_bytes = raw_panel_cols * sizeof(float);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t RAW_ROW_BYTES = HEAD_DIM * sizeof(float);

    __gm__ bf16*  conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    __gm__ float* conv_state_f32_gm  = to_gm_ptr<float>(p.conv_state);

    uint32_t cur_b = 0u, cur_h = 0u, cur_br = 0u;
    int32_t cur_idx = p.pad_slot_id;
    uint32_t cur_eff_s = 0u;
    conv1d_panel_decode_task(0u, first_item, num_aiv, b_cnt, cur_b, cur_h, cur_br);
    conv1d_panel_issue_prefetch(
        ub, p, raw_panel_gm, conv_state_bf16_gm, conv_state_f32_gm,
        b_group_start, h0, panel_n, conv_row_stride_bytes, conv_slot_stride_elems,
        raw_panel_cols, raw_row_stride_bytes, conv_f32, 0u, cur_b, cur_h, cur_br, cur_idx, cur_eff_s);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    for (uint32_t ti = 0u; ti < total_tasks; ++ti) {
        const uint32_t slot = ti & 1u;
        const uint32_t nxt_slot = slot ^ 1u;

        uint32_t nxt_b = 0u, nxt_h = 0u, nxt_br = 0u;
        int32_t nxt_idx = p.pad_slot_id;
        uint32_t nxt_eff_s = 0u;
        if (ti + 1u < total_tasks) {
            if (ti >= 1u) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(nxt_slot);
                pipe_wait<PIPE_V, PIPE_MTE2>(nxt_slot);
            }
            conv1d_panel_decode_task(ti + 1u, first_item, num_aiv, b_cnt, nxt_b, nxt_h, nxt_br);
            conv1d_panel_issue_prefetch(
                ub, p, raw_panel_gm, conv_state_bf16_gm, conv_state_f32_gm,
                b_group_start, h0, panel_n, conv_row_stride_bytes, conv_slot_stride_elems,
                raw_panel_cols, raw_row_stride_bytes, conv_f32, nxt_slot, nxt_b, nxt_h, nxt_br, nxt_idx, nxt_eff_s);
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_slot);
        }

        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        if (ti >= 2u) {
            pipe_wait<PIPE_MTE3, PIPE_V>(slot);
        }

        const bool cur_valid = is_valid_slot(cur_idx, p.pad_slot_id) && (cur_eff_s > 0u);
        if (!cur_valid) {
            conv1d_zero_seq_vf(ub.conv_out[slot], S);
        } else {
            const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
            if (p.conv_layout == CONV_LAYOUT_3_N_D_4) {
                if (conv_w_f32) {
                    conv1d_deinterleave_w_f32_vf(ub.conv_w_f32_pp[slot]);
                } else {
                    conv1d_deinterleave_w_vf(ub.conv_w_pp[slot]);
                }
            }
            __ubuf__ const void* cw_ptr = conv_w_f32
                ? static_cast<__ubuf__ const void*>(ub.conv_w_f32_pp[slot])
                : static_cast<__ubuf__ const void*>(ub.conv_w_pp[slot]);
            if (conv_f32) {
                conv1d_silu_seq_f32state_vf(
                    ub.conv_out[slot],
                    ub.conv_hist_wb_f32[slot],
                    ub.raw_qkv_gm[slot],
                    cw_ptr,
                    cur_eff_s,
                    conv_w_f32);
            } else {
                conv1d_silu_seq_vf(
                    ub.conv_out[slot],
                    ub.conv_hist_wb[slot],
                    ub.raw_qkv_gm[slot],
                    cw_ptr,
                    cur_eff_s,
                    conv_w_f32,
                    conv_f16);
            }
            if (cur_eff_s < S) {
                conv1d_zero_seq_vf(ub.conv_out[slot] + cur_eff_s * HEAD_DIM, S - cur_eff_s);
            }
        }

        if (ti + 2u < total_tasks) {
            pipe_arrive<PIPE_V, PIPE_MTE2>(slot);
        }
        pipe_sync<PIPE_V, PIPE_MTE3>(slot);

        __gm__ bf16* ws_br = (cur_br == 0u) ? ws_q : ((cur_br == 1u) ? ws_k : ws_v);
        if (cur_br == 0u) {
            const uint64_t ws_elem =
                static_cast<uint64_t>(cur_b) * S * p.P +
                static_cast<uint64_t>(cur_h) * HEAD_DIM;
            asc_copy_ub2gm_align(
                ws_br + ws_elem,
                ub.conv_out[slot],
                S, ROW_BYTES,
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                ws_row_stride_bytes, ROW_BYTES);
        } else {
            const uint64_t kv_elem =
                (static_cast<uint64_t>(cur_h) * p.group_rows +
                 static_cast<uint64_t>(cur_b) * S) * HEAD_DIM;
            const uint32_t seq_bytes = S * ROW_BYTES;
            asc_copy_ub2gm_align(
                ws_br + kv_elem,
                ub.conv_out[slot],
                1u, seq_bytes,
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                seq_bytes, seq_bytes);
        }

        if (cur_valid) {
            const uint64_t conv_ch_off =
                (static_cast<uint64_t>(cur_br) * p.conv_state_n_total + p.conv_state_head_offset + cur_h) * HEAD_DIM;
            const uint64_t st_wb_elem =
                static_cast<uint64_t>(cur_idx) * conv_slot_stride_elems + conv_ch_off;
            if (conv_f32) {
                asc_copy_ub2gm_align(
                    conv_state_f32_gm + st_wb_elem,
                    ub.conv_hist_wb_f32[slot] + HEAD_DIM,
                    cur_eff_s + 2u, RAW_ROW_BYTES,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    conv_row_stride_bytes, RAW_ROW_BYTES);
            } else {
                asc_copy_ub2gm_align(
                    conv_state_bf16_gm + st_wb_elem,
                    ub.conv_hist_wb[slot] + HEAD_DIM,
                    cur_eff_s + 2u, ROW_BYTES,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    conv_row_stride_bytes, ROW_BYTES);
            }
        }

        if (ti + 2u < total_tasks) {
            pipe_arrive<PIPE_MTE3, PIPE_V>(slot);
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
        }

        cur_b = nxt_b;
        cur_h = nxt_h;
        cur_br = nxt_br;
        cur_idx = nxt_idx;
        cur_eff_s = nxt_eff_s;
    }

    // Local-AIV full drain: guarantees all MTE3 writes to ws_q/ws_k/ws_v are visible to this AIV's
    // immediate Recurrent MTE2 loads without touching AIC or issuing any cross-core sync!
    pipe_barrier(PIPE_ALL);
}

// =============================================================================
// Phase 2 VF 1: Pure-Vector Beta Sigmoid Extractor (N-agnostic 16-head slice!)
//   Extracts beta[t, head_in_16] for t = 0..S-1 from [S, 16] BF16 -> sigmoid -> beta_act[0..S-1]
// =============================================================================
static __simd_vf__ void rec_extract_beta_vf(
    __ubuf__ float* dst_beta_act,
    __ubuf__ const bf16* beta_src_bf16,
    uint32_t head_in_16,
    uint32_t seq_len
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane, elem_idx;
    asc_arange(lane, 0);

    // Clamp lane >= seq_len to 0 so gather stays strictly in-bounds
    vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(seq_len), m64);
    vector_float zero_f;
    asc_duplicate_scalar(zero_f, 0.0f);
    vector_float lane_clamped = asc_select(
        reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
    lane = reinterpret_cast<const vector_int32_t&>(lane_clamped);

    // elem_idx = lane * 16 + head_in_16 (always 16-wide slice -> single VSHLI #4, N-agnostic!)
    asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane, 4, m64);
    asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);

    // Parity of elem_idx equals (head_in_16 & 1) for ALL lanes!
    vector_int32_t word_idx;
    asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);

    vector_float raw_w = asc_gather(
        reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(beta_src_bf16)),
        (vector_uint32_t&)word_idx, m64);

    vector_float raw_b;
    if ((head_in_16 & 1u) == 0u) {
        asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
    } else {
        vector_uint32_t hi_mask;
        asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
        asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
    }

    vector_float b_act;
    sigmoid_64(b_act, raw_b, m64);
    asc_storealign(dst_beta_act, b_act, m64);
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// Phase 2 VF 2: Algebraic-Fused Ping-Pong Recurrent KDA + RMSNorm + OutputGate
//   Computes one token `t`:
//     1. Q/K L2Norm (eps=1e-6), Q *= scale, decay_exp, k_dec, q_dec, kq = dot(k, q_s)
//     2. Pass 1 (READ-ONLY S_cur):
//          kv[v] = sum_k(S_cur[v,k] * k_dec[k])
//          sq[v] = sum_k(S_cur[v,k] * q_dec[k])
//     3. Mid (128-elem):
//          delta = (v - kv) * beta_act[t]
//          out   = sq + delta * kq    (EXACT algebraic identity!)
//          y_gated[t] = BF16(out * rsqrt(mean(out^2) + rms_norm_eps) * gamma * sigmoid(gate[t]))
//     4. Pass 2 (PURE STREAMING S_cur -> S_nxt, ZERO vreduce_sum, ZERO vstore_first!):
//          S_nxt[v] = S_cur[v] * decay_exp + delta[v] * k_hat
//   Max live VRegs = 15 << 32 (ZERO spills, full VLOOP unrolling!)
// =============================================================================
enum TokenStateOut : uint32_t {
    TOK_OUT_NONE      = 0u,  // ReplaySSM Phase V final token: skip Pass 2 state update!
    TOK_OUT_F32       = 1u,  // Write FP32 S_nxt -> s_nxt
    TOK_OUT_F32_BF16  = 2u,  // Write FP32 S_nxt -> s_nxt AND BF16(S_nxt) -> s_bf16_out
    TOK_OUT_BF16_ONLY = 3u,  // Write ONLY BF16(S_nxt) -> s_bf16_out (skip 64 KB FP32 write!)
};

template <bool SrcBf16, bool SrcFp16>
__simd_callee__ inline void rec_token_fused_pass1_impl(
    __ubuf__ const float* s_cur,
    __ubuf__ RecurrentUBPlan& ub,
    const vector_float& k_dec_lo,
    const vector_float& k_dec_hi,
    const vector_float& q_dec_lo,
    const vector_float& q_dec_hi,
    const vector_bool& m64
) {
    #pragma unroll 4
    for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
        const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
        vector_float s_lo, s_hi;
        if constexpr (SrcBf16) {
            unpack_state16_64<SrcFp16>(s_lo, s_cur, row_off, m64);
            unpack_state16_64<SrcFp16>(s_hi, s_cur, row_off + 64, m64);
        } else {
            asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
            asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
        }
        vector_float pk = asc_fma(s_hi, k_dec_hi, v_mul(s_lo, k_dec_lo, m64), m64);
        vector_float pq = asc_fma(s_hi, q_dec_hi, v_mul(s_lo, q_dec_lo, m64), m64);
        vector_float rk, rq;
        asc_reduce_sum(rk, pk, m64);
        asc_reduce_sum(rq, pq, m64);
        asc_storealign_1st(ub.kv_buf + v, rk);
        asc_storealign_1st(ub.sq_buf + v, rq);
    }
}

template <TokenStateOut StateOut, bool SrcBf16, bool SrcFp16, bool DstFp16>
__simd_callee__ inline void rec_token_fused_pass2_impl(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    const vector_float& k_lo,
    const vector_float& k_hi,
    const vector_float& dec_lo,
    const vector_float& dec_hi,
    const vector_bool& m64
) {
    #pragma unroll 4
    for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
        const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
        vector_float s_lo, s_hi;
        if constexpr (SrcBf16) {
            unpack_state16_64<SrcFp16>(s_lo, s_cur, row_off, m64);
            unpack_state16_64<SrcFp16>(s_hi, s_cur, row_off + 64, m64);
        } else {
            asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
            asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
        }
        vector_float d_v = asc_loadalign_brc_elem(ub.delta_buf + v);
        vector_float dk_lo = v_mul(d_v, k_lo, m64);
        vector_float dk_hi = v_mul(d_v, k_hi, m64);
        vector_float sn_lo = asc_fma(s_lo, dec_lo, dk_lo, m64);
        vector_float sn_hi = asc_fma(s_hi, dec_hi, dk_hi, m64);
        if constexpr (StateOut == TOK_OUT_F32 || StateOut == TOK_OUT_F32_BF16) {
            asc_storealign(s_nxt + row_off, sn_lo, m64);
            asc_storealign(s_nxt + row_off + 64, sn_hi, m64);
        }
        if constexpr (StateOut == TOK_OUT_F32_BF16 || StateOut == TOK_OUT_BF16_ONLY) {
            store_state16_128<DstFp16>(s_bf16_out, row_off, sn_lo, sn_hi, m64);
        }
    }
}

template <bool SaveReplayG = false, TokenStateOut StateOut = TOK_OUT_F32, bool SrcBf16 = false, bool AnyFp16 = false>
static __simd_vf__ void rec_token_fused_vf_impl(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t t,
    float a_log_val,
    float scale,
    float lower_bound,
    float rms_norm_eps,
    __ubuf__ bf16* s_bf16_out,
    bool src_fp16 = false,
    bool dst_fp16 = false
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);

    // 1. Load & L2-normalize Q and K (eps = 1e-6)
    vector_float q_lo, q_hi, k_lo, k_hi;
    unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
    unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
    unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
    unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);

    {
        vector_float one;
        asc_duplicate_scalar(one, 1.0f);

        // Normalize Q & multiply by scale
        vector_float qsq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
        vector_float qsum, qinv;
        asc_reduce_sum(qsum, qsq, m64);
        asc_add_scalar(qsum, qsum, QK_L2NORM_EPS, m1);
        asc_sqrt(qsum, qsum, m1);
        vector_float sc_v;
        asc_duplicate_scalar(sc_v, scale);
        asc_div(qsum, sc_v, qsum, m1);
        asc_duplicate(qinv, qsum, m64);
        asc_mul(q_lo, q_lo, qinv, m64);
        asc_mul(q_hi, q_hi, qinv, m64);

        // Normalize K
        vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
        vector_float ksum, kinv;
        asc_reduce_sum(ksum, ksq, m64);
        asc_add_scalar(ksum, ksum, QK_L2NORM_EPS, m1);
        asc_sqrt(ksum, ksum, m1);
        asc_div(ksum, one, ksum, m1);
        asc_duplicate(kinv, ksum, m64);
        asc_mul(k_lo, k_lo, kinv, m64);
        asc_mul(k_hi, k_hi, kinv, m64);
    }

    // Scalar kq = dot(k_hat, q_hat * scale) broadcast to all 64 lanes
    vector_float kq_v;
    {
        vector_float kqp = asc_fma(k_hi, q_hi, v_mul(k_lo, q_lo, m64), m64);
        vector_float kqs;
        asc_reduce_sum(kqs, kqp, m64);
        asc_duplicate(kq_v, kqs, m64);
    }

    // 2. Compute decay_exp = exp(lower_bound / (1 + exp(-exp(A_log) * (raw_decay + dt_bias))))
    vector_float dec_lo, dec_hi;
    {
        vector_float al_v, neg_ea, lb_v;
        asc_duplicate_scalar(al_v, a_log_val);
        asc_exp(neg_ea, al_v, m64);
        asc_neg(neg_ea, neg_ea, m64);
        asc_duplicate_scalar(lb_v, lower_bound);

        vector_float d_lo, dtb_lo, e_lo;
        unpack_bf16_64(d_lo, ub.io[io_slot].decay, t_off, m64);
        asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
        asc_add(d_lo, d_lo, dtb_lo, m64);
        asc_mul(d_lo, d_lo, neg_ea, m64);
        asc_exp(e_lo, d_lo, m64);
        asc_add_scalar(e_lo, e_lo, 1.0f, m64);
        asc_div(e_lo, lb_v, e_lo, m64);
        if constexpr (SaveReplayG) {
            asc_storealign(ub.replay_g_out + t_off, e_lo, m64);
        }
        asc_exp(dec_lo, e_lo, m64);

        vector_float d_hi, dtb_hi, e_hi;
        unpack_bf16_64(d_hi, ub.io[io_slot].decay, t_off + 64, m64);
        asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);
        asc_add(d_hi, d_hi, dtb_hi, m64);
        asc_mul(d_hi, d_hi, neg_ea, m64);
        asc_exp(e_hi, d_hi, m64);
        asc_add_scalar(e_hi, e_hi, 1.0f, m64);
        asc_div(e_hi, lb_v, e_hi, m64);
        if constexpr (SaveReplayG) {
            asc_storealign(ub.replay_g_out + t_off + 64, e_hi, m64);
        }
        asc_exp(dec_hi, e_hi, m64);
    }

    vector_float k_dec_lo = v_mul(k_lo, dec_lo, m64);
    vector_float k_dec_hi = v_mul(k_hi, dec_hi, m64);
    vector_float q_dec_lo = v_mul(q_lo, dec_lo, m64);
    vector_float q_dec_hi = v_mul(q_hi, dec_hi, m64);

    // 3. Pass 1: Read-Only S_cur -> BOTH kv[v] and sq[v] in ONE single pass!
    constexpr bool has_16b_out = (StateOut == TOK_OUT_F32_BF16 || StateOut == TOK_OUT_BF16_ONLY);
#if CCE_MEGA_KDA_TU_ROLE == 2
    // T008: Self-compensating mid-function snop alignment (+8B = 0 mod 8 net per VF) locks S=1 tok_{a0,a1,sch} VLOOPs to mod8==0!
    if constexpr (!AnyFp16 && SrcBf16) {
#if CCE_MEGA_KDA_WEIGHT_ND == 0
        if constexpr ((SaveReplayG && StateOut == TOK_OUT_NONE) || (!SaveReplayG && StateOut == TOK_OUT_F32)) {
            asm volatile("snop\n");
        }
#else
        if constexpr (!SaveReplayG && StateOut == TOK_OUT_BF16_ONLY) {
            asm volatile("snop\n");
        }
#endif
    }
#endif
    if constexpr (AnyFp16 && SrcBf16) {
        if constexpr (has_16b_out) {
            if (src_fp16) {
                rec_token_fused_pass1_impl<true, true>(s_cur, ub, k_dec_lo, k_dec_hi, q_dec_lo, q_dec_hi, m64);
            } else {
                rec_token_fused_pass1_impl<true, false>(s_cur, ub, k_dec_lo, k_dec_hi, q_dec_lo, q_dec_hi, m64);
            }
        } else {
            rec_token_fused_pass1_impl<true, true>(s_cur, ub, k_dec_lo, k_dec_hi, q_dec_lo, q_dec_hi, m64);
        }
    } else {
        rec_token_fused_pass1_impl<SrcBf16, false>(s_cur, ub, k_dec_lo, k_dec_hi, q_dec_lo, q_dec_hi, m64);
    }
    asc_mem_bar(VST_VLD);

    // 4. Mid: delta = (v - kv)*beta, out = sq + delta*kq, RMSNorm + Sigmoid OutputGate -> y_gated[t]
    {
        vector_float beta_v = asc_loadalign_brc_elem(ub.beta_act + t);

        vector_float v_lo, v_hi, kv_lo, kv_hi, sq_lo, sq_hi;
        unpack_bf16_64(v_lo, ub.io[io_slot].v, t_off, m64);
        unpack_bf16_64(v_hi, ub.io[io_slot].v, t_off + 64, m64);
        asc_loadalign(kv_lo, ub.kv_buf, 0);
        asc_loadalign(kv_hi, ub.kv_buf, 64);
        asc_loadalign(sq_lo, ub.sq_buf, 0);
        asc_loadalign(sq_hi, ub.sq_buf, 64);

        vector_float d_lo, d_hi;
        asc_sub(d_lo, v_lo, kv_lo, m64);
        asc_sub(d_hi, v_hi, kv_hi, m64);
        asc_mul(d_lo, d_lo, beta_v, m64);
        asc_mul(d_hi, d_hi, beta_v, m64);
        asc_storealign(ub.delta_buf, d_lo, m64);
        asc_storealign(ub.delta_buf + 64, d_hi, m64);

        // out = sq + delta * kq
        vector_float o_lo = asc_fma(d_lo, kq_v, sq_lo, m64);
        vector_float o_hi = asc_fma(d_hi, kq_v, sq_hi, m64);

        // RMSNorm: inv_rms = 1 / sqrt(mean(out^2) + rms_norm_eps)
        vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
        vector_float osum, inv_rms;
        asc_reduce_sum(osum, osq, m64);
        asc_mul_scalar(osum, osum, INV_HEAD_DIM, m1);
        asc_add_scalar(osum, osum, rms_norm_eps, m1);
        asc_sqrt(osum, osum, m1);
        vector_float one;
        asc_duplicate_scalar(one, 1.0f);
        asc_div(osum, one, osum, m1);
        asc_duplicate(inv_rms, osum, m64);

        vector_float g_lo, g_hi, gam_lo, gam_hi;
        asc_loadalign(gam_lo, ub.norm_gamma, 0);
        asc_loadalign(gam_hi, ub.norm_gamma, 64);
        unpack_bf16_64(g_lo, ub.io[io_slot].gate, t_off, m64);
        unpack_bf16_64(g_hi, ub.io[io_slot].gate, t_off + 64, m64);
        sigmoid_64(g_lo, g_lo, m64);
        sigmoid_64(g_hi, g_hi, m64);

        asc_mul(o_lo, o_lo, inv_rms, m64);
        asc_mul(o_hi, o_hi, inv_rms, m64);
        asc_mul(o_lo, o_lo, gam_lo, m64);
        asc_mul(o_hi, o_hi, gam_hi, m64);
        asc_mul(o_lo, o_lo, g_lo, m64);
        asc_mul(o_hi, o_hi, g_hi, m64);

        store_bf16_128(ub.y_gated[y_slot], t_off, o_lo, o_hi, m64);
    }
    asc_mem_bar(VST_VLD);

    // 5. Pass 2: Pure Streaming State Update S_nxt[v] = S_cur[v] * decay + delta[v] * k_hat
    //    - TOK_OUT_NONE      : skipped on t == S - 1 in ReplaySSM mode
    //    - TOK_OUT_F32       : FP32 -> s_nxt
    //    - TOK_OUT_F32_BF16  : FP32 -> s_nxt AND fused register-direct BF16 -> s_bf16_out (0 extra pass!)
    //    - TOK_OUT_BF16_ONLY : register-direct BF16 -> s_bf16_out only (skips 64 KB FP32 write!)
    if constexpr (StateOut != TOK_OUT_NONE) {
#if CCE_MEGA_KDA_TU_ROLE == 2
        if constexpr (!AnyFp16 && SrcBf16 && !SaveReplayG && StateOut == TOK_OUT_BF16_ONLY) {
            asm volatile("snop\n");
        }
#endif
        if constexpr (AnyFp16 && SrcBf16 && has_16b_out) {
            if (src_fp16 && dst_fp16) {
                rec_token_fused_pass2_impl<StateOut, true, true, true>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
            } else if (src_fp16) {
                rec_token_fused_pass2_impl<StateOut, true, true, false>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
            } else {
                rec_token_fused_pass2_impl<StateOut, true, false, true>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
            }
        } else if constexpr (AnyFp16 && SrcBf16) {
            rec_token_fused_pass2_impl<StateOut, true, true, false>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
        } else if constexpr (AnyFp16 && has_16b_out) {
            rec_token_fused_pass2_impl<StateOut, false, false, true>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
        } else {
            rec_token_fused_pass2_impl<StateOut, SrcBf16, false, false>(s_nxt, s_cur, s_bf16_out, ub, k_lo, k_hi, dec_lo, dec_hi, m64);
        }
        asc_mem_bar(VST_VLD);
    }
#if CCE_MEGA_KDA_TU_ROLE == 2 && CCE_MEGA_KDA_WEIGHT_ND == 0
    if constexpr (!AnyFp16 && SrcBf16) {
        if constexpr ((SaveReplayG && StateOut == TOK_OUT_NONE) ||
                      (!SaveReplayG && (StateOut == TOK_OUT_F32 || StateOut == TOK_OUT_BF16_ONLY))) {
            asm volatile("snop\n");
        }
    }
#endif
    (void)src_fp16;
    (void)dst_fp16;
}

#if CCE_MEGA_KDA_TU_ROLE == 2
template <bool SaveReplayG, TokenStateOut StateOut, bool SrcBf16>
static __aicore__ __attribute__((noinline)) void rec_token_fused_vf_f16_cold(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t t,
    float a_log_val,
    float scale,
    float lower_bound,
    float rms_norm_eps,
    __ubuf__ bf16* s_bf16_out,
    bool src_fp16,
    bool dst_fp16
) {
    rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, true>(
        s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
        s_bf16_out, src_fp16, dst_fp16);
}
#endif

template <bool SaveReplayG = false, TokenStateOut StateOut = TOK_OUT_F32, bool SrcBf16 = false>
__aicore__ inline void rec_token_fused_vf(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t t,
    float a_log_val,
    float scale,
    float lower_bound,
    float rms_norm_eps,
    __ubuf__ bf16* s_bf16_out,
    bool src_fp16 = false,
    bool dst_fp16 = false
) {
    constexpr bool has_16b_out = (StateOut == TOK_OUT_F32_BF16 || StateOut == TOK_OUT_BF16_ONLY);
    if constexpr (SrcBf16 && has_16b_out) {
        if (__builtin_expect(src_fp16 || dst_fp16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            rec_token_fused_vf_f16_cold<SaveReplayG, StateOut, SrcBf16>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, src_fp16, dst_fp16);
#else
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, true>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, src_fp16, dst_fp16);
#endif
        } else {
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, false>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, false, false);
        }
    } else if constexpr (SrcBf16) {
        if (__builtin_expect(src_fp16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            rec_token_fused_vf_f16_cold<SaveReplayG, StateOut, SrcBf16>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, true, false);
#else
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, true>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, true, false);
#endif
        } else {
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, false>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, false, false);
        }
    } else if constexpr (has_16b_out) {
        if (__builtin_expect(dst_fp16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            rec_token_fused_vf_f16_cold<SaveReplayG, StateOut, SrcBf16>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, false, true);
#else
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, true>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, false, true);
#endif
        } else {
            rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, false>(
                s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
                s_bf16_out, false, false);
        }
    } else {
        rec_token_fused_vf_impl<SaveReplayG, StateOut, SrcBf16, false>(
            s_nxt, s_cur, ub, io_slot, y_slot, t, a_log_val, scale, lower_bound, rms_norm_eps,
            s_bf16_out, false, false);
    }
}

enum ReplayOutMode : uint32_t {
    REP_OUT_F32        = 0u,  // Write FP32 S_nxt -> s_nxt
    REP_OUT_F32_BF16   = 1u,  // Write FP32 S_nxt -> s_nxt AND BF16(S_nxt) -> s_bf16_out (mid-loop track)
    REP_OUT_F32RN_BF16 = 2u,  // Write BF16(S_nxt) -> s_bf16_out AND float(BF16(S_nxt)) -> s_nxt (ReplaySSM commit!)
    REP_OUT_BF16_ONLY  = 3u,  // Write ONLY BF16(S_nxt) -> s_bf16_out (commit_kda_replayssm final step!)
};

// =============================================================================
// Phase 2 VF 2B (v6.2 Roofline Breakthrough): Exact Chunkwise-KDA Phase V +
//   Fused Register-Direct FP32 -> BF16 -> MXFP8 Output Quantization!
//
//   Since ReplaySSM Phase V never writes back final state H_S, we unroll the exact
//   delta-rule recurrence from H_0 with cumulative log-decay G_t = sum_{m=0..t} g_m:
//     u_t = H_0 (k_hat_t * exp(G_t)),   w_t = H_0 (q_hat_t * exp(G_t))   (READ-ONLY H_0!)
//     A_{t,j} = <k_hat_j * exp(G_t - G_j), k_hat_t>,  M_{t,j} = <k_hat_j * exp(G_t - G_j), q_hat_t>
//     kv_t = u_t + sum_{j<t} A_{t,j} * delta_j,       delta_t = beta_t * (v_t - kv_t)
//     o_t  = w_t + sum_{j<=t} M_{t,j} * delta_j
//   Eliminates 100% of Pass 2 state writes (5 x 64 KB UB sweeps), reduces VALU by ~35%,
//   cuts VF launches 7 -> 1 per item, and quantizes y_gated directly from registers!
// =============================================================================
__simd_callee__ inline void quant_bf16_pair_to_mxfp8_reg(
    __ubuf__ fp8* dst_fp8_pair,
    __ubuf__ uint8_t*& sc_ptr,
    vector_store_unalign& stu,
    __ubuf__ uint16_t* rec_ub_slot,
    const vector_bf16& y_even_bf,
    const vector_bf16& y_odd_bf,
    uint32_t scale_alg,
    const vector_bool& m16,
    const vector_bool& m32,
    const vector_bool& m_vl8
) {
    vector_uint16_t u0, u1;
    asc_deintlv(u0, u1, (vector_uint16_t&)y_even_bf, (vector_uint16_t&)y_odd_bf);

    vector_uint16_t v_0, v_8, v_255, v_262;
    asc_duplicate_scalar(v_0, static_cast<uint16_t>(0u));
    asc_duplicate_scalar(v_8, static_cast<uint16_t>(8u));
    asc_duplicate_scalar(v_255, static_cast<uint16_t>(255u));
    asc_duplicate_scalar(v_262, static_cast<uint16_t>(262u));

    vector_uint16_t exp_u16;
    if (scale_alg == 0u) {
        vector_uint16_t v_exp_mask;
        asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));
        vector_uint16_t e0 = asc_and(u0, v_exp_mask, m16);
        vector_uint16_t e1 = asc_and(u1, v_exp_mask, m16);
        vector_uint16_t em = asc_max(e0, e1, m16);
        vector_uint16_t blk = asc_reduce_max_datablock(em, m16);
        exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
    } else {
        vector_uint16_t v_abs_mask, v_mant_mask, v_1;
        asc_duplicate_scalar(v_abs_mask, static_cast<uint16_t>(0x7FFFu));
        asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu));
        asc_duplicate_scalar(v_1, static_cast<uint16_t>(1u));
        vector_uint16_t a0 = asc_and(u0, v_abs_mask, m16);
        vector_uint16_t a1 = asc_and(u1, v_abs_mask, m16);
        vector_uint16_t am = asc_max(a0, a1, m16);
        vector_uint16_t blk = asc_reduce_max_datablock(am, m16);
        vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
        vector_uint16_t mant = asc_and(blk, v_mant_mask, m16);
        vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16);
        vector_uint16_t e_inc = asc_add(e_raw, v_1, m16);
        vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16);
        vector_bool do_inc = asc_and(gt60, not_inf, m16);
        exp_u16 = asc_select(e_inc, e_raw, do_inc);
    }

    vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16);
    vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16);
    vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16);
    sc_u16 = asc_select(v_255, sc_u16, is_inf);

    vector_uint8_t sc_u8, sc_hi_dum;
    asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16);
    asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u);

    vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16);
    vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16);
    vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16);
    rec_u16 = asc_select(v_0, rec_u16, is_zero);
    rec_u16 = asc_select(v_0, rec_u16, is_inf);

    asc_storealign(rec_ub_slot, rec_u16, m_vl8);
    asc_mem_bar(VST_VLD);

    vector_bfloat16_t rec_brc;
    asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(rec_ub_slot));

    vector_bfloat16_t s0, s1;
    asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
    asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);

    vector_bfloat16_t b_lo, b_hi;
    asc_intlv(b_lo, b_hi, s0, s1);

    vector_uint32_t v_hi16;
    asc_duplicate_scalar(v_hi16, static_cast<uint32_t>(0xFFFF0000u));
    {
        vector_float ev, od, v0, v1;
        unpack_bf16_pair_vshl_vand(ev, od, b_lo, v_hi16, m32);
        asc_intlv(v0, v1, ev, od);
        vector_fp8_e4m3fn_t q0, q1;
        asc_float2e4m3_rn_sat(q0, v0, m32,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_float2e4m3_rn_sat(q1, v1, m32,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8_pair), (vector_uint32_t&)q0, m32);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8_pair + 64u), (vector_uint32_t&)q1, m32);
    }
    {
        vector_float ev, od, v2, v3;
        unpack_bf16_pair_vshl_vand(ev, od, b_hi, v_hi16, m32);
        asc_intlv(v2, v3, ev, od);
        vector_fp8_e4m3fn_t q2, q3;
        asc_float2e4m3_rn_sat(q2, v2, m32,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_float2e4m3_rn_sat(q3, v3, m32,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8_pair + 128u), (vector_uint32_t&)q2, m32);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8_pair + 192u), (vector_uint32_t&)q3, m32);
    }
}

template <bool SrcBf16, bool ShortEffS, bool SrcFp16>
__simd_callee__ inline void rec_chunk_phase_v_stage_b(
    __ubuf__ const float* s_cur,
    __ubuf__ const float* s_kqeff,
    __ubuf__ float* s_uw,
    uint32_t eff_s,
    const vector_bool& m64
) {
    constexpr auto kEven = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    const uint32_t n_cols = 2u * eff_s;
    uint32_t col = 0u;
    if constexpr (!ShortEffS) {
    if (n_cols == 12u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
        vector_float k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
        vector_float k6_lo, k6_hi, k7_lo, k7_hi, k8_lo, k8_hi;
        vector_float k9_lo, k9_hi, k10_lo, k10_hi, k11_lo, k11_hi;
        if constexpr (SrcBf16 && SrcFp16) {
            // Pre-deinterleave k0..k11 ONCE -> 1x 256B VLD + unpack_fp16_pair(m16) + 2-row ping-pong!
            vector_float t_lo, t_hi;
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 0);    asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 64);   asc_deintlv(k0_lo,  k0_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 128);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 192);  asc_deintlv(k1_lo,  k1_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 256);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 320);  asc_deintlv(k2_lo,  k2_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 384);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 448);  asc_deintlv(k3_lo,  k3_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 512);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 576);  asc_deintlv(k4_lo,  k4_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 640);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 704);  asc_deintlv(k5_lo,  k5_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 768);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 832);  asc_deintlv(k6_lo,  k6_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 896);  asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 960);  asc_deintlv(k7_lo,  k7_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 1024); asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 1088); asc_deintlv(k8_lo,  k8_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 1152); asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 1216); asc_deintlv(k9_lo,  k9_hi,  t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 1280); asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 1344); asc_deintlv(k10_lo, k10_hi, t_lo, t_hi);
            asc_loadalign(t_lo, const_cast<__ubuf__ float*>(s_kqeff), 1408); asc_loadalign(t_hi, const_cast<__ubuf__ float*>(s_kqeff), 1472); asc_deintlv(k11_lo, k11_hi, t_lo, t_hi);

            const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
            __ubuf__ const half* sh = reinterpret_cast<__ubuf__ const half*>(s_cur);
            vector_float s0_ev, s0_od, s1_ev, s1_od;
            {
                vector_half vh0;
                asc_loadalign(vh0, const_cast<__ubuf__ half*>(sh), 0);
                unpack_fp16_pair(s0_ev, s0_od, vh0, m16);
            }
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
                const uint32_t v1 = v + 1u;
                const int32_t off1 = static_cast<int32_t>(v1 * HEAD_DIM);
                const int32_t off2 = static_cast<int32_t>((v + 2u) * HEAD_DIM);
                vector_float p0, p1, r0, r1;
                vector_half vh1;

                p0 = asc_fma(s0_od, k0_hi, v_mul(s0_ev, k0_lo, m64), m64);
                p1 = asc_fma(s0_od, k1_hi, v_mul(s0_ev, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                asc_loadalign(vh1, const_cast<__ubuf__ half*>(sh), off1);
                p0 = asc_fma(s0_od, k2_hi, v_mul(s0_ev, k2_lo, m64), m64);
                p1 = asc_fma(s0_od, k3_hi, v_mul(s0_ev, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v,       r0); asc_storealign_1st(s_uw + 128 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s0_od, k4_hi, v_mul(s0_ev, k4_lo, m64), m64);
                p1 = asc_fma(s0_od, k5_hi, v_mul(s0_ev, k5_lo, m64), m64);
                asc_storealign_1st(s_uw + 256 + v, r0); asc_storealign_1st(s_uw + 384 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                unpack_fp16_pair(s1_ev, s1_od, vh1, m16);
                p0 = asc_fma(s0_od, k6_hi, v_mul(s0_ev, k6_lo, m64), m64);
                p1 = asc_fma(s0_od, k7_hi, v_mul(s0_ev, k7_lo, m64), m64);
                asc_storealign_1st(s_uw + 512 + v, r0); asc_storealign_1st(s_uw + 640 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s0_od, k8_hi, v_mul(s0_ev, k8_lo, m64), m64);
                p1 = asc_fma(s0_od, k9_hi, v_mul(s0_ev, k9_lo, m64), m64);
                asc_storealign_1st(s_uw + 768 + v, r0); asc_storealign_1st(s_uw + 896 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s0_od, k10_hi, v_mul(s0_ev, k10_lo, m64), m64);
                p1 = asc_fma(s0_od, k11_hi, v_mul(s0_ev, k11_lo, m64), m64);
                asc_storealign_1st(s_uw + 1024 + v, r0); asc_storealign_1st(s_uw + 1152 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 1280 + v, r0); asc_storealign_1st(s_uw + 1408 + v, r1);

                vector_half vh0;
                p0 = asc_fma(s1_od, k0_hi, v_mul(s1_ev, k0_lo, m64), m64);
                p1 = asc_fma(s1_od, k1_hi, v_mul(s1_ev, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                asc_loadalign(vh0, const_cast<__ubuf__ half*>(sh), off2);
                p0 = asc_fma(s1_od, k2_hi, v_mul(s1_ev, k2_lo, m64), m64);
                p1 = asc_fma(s1_od, k3_hi, v_mul(s1_ev, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v1,       r0); asc_storealign_1st(s_uw + 128 + v1, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s1_od, k4_hi, v_mul(s1_ev, k4_lo, m64), m64);
                p1 = asc_fma(s1_od, k5_hi, v_mul(s1_ev, k5_lo, m64), m64);
                asc_storealign_1st(s_uw + 256 + v1, r0); asc_storealign_1st(s_uw + 384 + v1, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                unpack_fp16_pair(s0_ev, s0_od, vh0, m16);
                p0 = asc_fma(s1_od, k6_hi, v_mul(s1_ev, k6_lo, m64), m64);
                p1 = asc_fma(s1_od, k7_hi, v_mul(s1_ev, k7_lo, m64), m64);
                asc_storealign_1st(s_uw + 512 + v1, r0); asc_storealign_1st(s_uw + 640 + v1, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s1_od, k8_hi, v_mul(s1_ev, k8_lo, m64), m64);
                p1 = asc_fma(s1_od, k9_hi, v_mul(s1_ev, k9_lo, m64), m64);
                asc_storealign_1st(s_uw + 768 + v1, r0); asc_storealign_1st(s_uw + 896 + v1, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s1_od, k10_hi, v_mul(s1_ev, k10_lo, m64), m64);
                p1 = asc_fma(s1_od, k11_hi, v_mul(s1_ev, k11_lo, m64), m64);
                asc_storealign_1st(s_uw + 1024 + v1, r0); asc_storealign_1st(s_uw + 1152 + v1, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 1280 + v1, r0); asc_storealign_1st(s_uw + 1408 + v1, r1);
            }
            col = 12u;
        } else {
        asc_loadalign(k0_lo,  const_cast<__ubuf__ float*>(s_kqeff), 0);
        asc_loadalign(k0_hi,  const_cast<__ubuf__ float*>(s_kqeff), 64);
        asc_loadalign(k1_lo,  const_cast<__ubuf__ float*>(s_kqeff), 128);
        asc_loadalign(k1_hi,  const_cast<__ubuf__ float*>(s_kqeff), 192);
        asc_loadalign(k2_lo,  const_cast<__ubuf__ float*>(s_kqeff), 256);
        asc_loadalign(k2_hi,  const_cast<__ubuf__ float*>(s_kqeff), 320);
        asc_loadalign(k3_lo,  const_cast<__ubuf__ float*>(s_kqeff), 384);
        asc_loadalign(k3_hi,  const_cast<__ubuf__ float*>(s_kqeff), 448);
        asc_loadalign(k4_lo,  const_cast<__ubuf__ float*>(s_kqeff), 512);
        asc_loadalign(k4_hi,  const_cast<__ubuf__ float*>(s_kqeff), 576);
        asc_loadalign(k5_lo,  const_cast<__ubuf__ float*>(s_kqeff), 640);
        asc_loadalign(k5_hi,  const_cast<__ubuf__ float*>(s_kqeff), 704);
        asc_loadalign(k6_lo,  const_cast<__ubuf__ float*>(s_kqeff), 768);
        asc_loadalign(k6_hi,  const_cast<__ubuf__ float*>(s_kqeff), 832);
        asc_loadalign(k7_lo,  const_cast<__ubuf__ float*>(s_kqeff), 896);
        asc_loadalign(k7_hi,  const_cast<__ubuf__ float*>(s_kqeff), 960);
        asc_loadalign(k8_lo,  const_cast<__ubuf__ float*>(s_kqeff), 1024);
        asc_loadalign(k8_hi,  const_cast<__ubuf__ float*>(s_kqeff), 1088);
        asc_loadalign(k9_lo,  const_cast<__ubuf__ float*>(s_kqeff), 1152);
        asc_loadalign(k9_hi,  const_cast<__ubuf__ float*>(s_kqeff), 1216);
        asc_loadalign(k10_lo, const_cast<__ubuf__ float*>(s_kqeff), 1280);
        asc_loadalign(k10_hi, const_cast<__ubuf__ float*>(s_kqeff), 1344);
        asc_loadalign(k11_lo, const_cast<__ubuf__ float*>(s_kqeff), 1408);
        asc_loadalign(k11_hi, const_cast<__ubuf__ float*>(s_kqeff), 1472);

        if constexpr (SrcBf16) {
            __ubuf__ const bf16* sb = reinterpret_cast<__ubuf__ const bf16*>(s_cur);
            vector_float s_lo, s_hi;
            unpack_bf16_64(s_lo, sb, 0,  m64);
            unpack_bf16_64(s_hi, sb, 64, m64);
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
                const int32_t next_off = static_cast<int32_t>((v + 1u) * HEAD_DIM);
                vector_float p0, p1, r0, r1;
                p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
                p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
                p1 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v,       r0);
                asc_storealign_1st(s_uw + 128 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
                p1 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
                asc_storealign_1st(s_uw + 256 + v, r0);
                asc_storealign_1st(s_uw + 384 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                asc_storealign_1st(s_uw + 512 + v, r0);
                asc_storealign_1st(s_uw + 640 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                vector_bf16 nxt_raw_lo, nxt_raw_hi;
                asc_loadalign_unpack(nxt_raw_lo, const_cast<__ubuf__ bf16*>(sb), next_off);
                asc_loadalign_unpack(nxt_raw_hi, const_cast<__ubuf__ bf16*>(sb), next_off + 64);

                p0 = asc_fma(s_hi, k8_hi, v_mul(s_lo, k8_lo, m64), m64);
                p1 = asc_fma(s_hi, k9_hi, v_mul(s_lo, k9_lo, m64), m64);
                asc_storealign_1st(s_uw + 768 + v, r0);
                asc_storealign_1st(s_uw + 896 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k10_hi, v_mul(s_lo, k10_lo, m64), m64);
                p1 = asc_fma(s_hi, k11_hi, v_mul(s_lo, k11_lo, m64), m64);
                asc_storealign_1st(s_uw + 1024 + v, r0);
                asc_storealign_1st(s_uw + 1152 + v, r1);
                asc_shiftleft_scalar((vector_uint32_t&)s_lo, (vector_uint32_t&)nxt_raw_lo, 16, m64);
                asc_shiftleft_scalar((vector_uint32_t&)s_hi, (vector_uint32_t&)nxt_raw_hi, 16, m64);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 1280 + v, r0);
                asc_storealign_1st(s_uw + 1408 + v, r1);
            }
        } else {
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
                const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
                vector_float s_lo, s_hi;
                asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
                asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);

                vector_float p0, p1, r0, r1;
                p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
                p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
                p1 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v,       r0);
                asc_storealign_1st(s_uw + 128 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
                p1 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
                asc_storealign_1st(s_uw + 256 + v, r0);
                asc_storealign_1st(s_uw + 384 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                asc_storealign_1st(s_uw + 512 + v, r0);
                asc_storealign_1st(s_uw + 640 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k8_hi, v_mul(s_lo, k8_lo, m64), m64);
                p1 = asc_fma(s_hi, k9_hi, v_mul(s_lo, k9_lo, m64), m64);
                asc_storealign_1st(s_uw + 768 + v, r0);
                asc_storealign_1st(s_uw + 896 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k10_hi, v_mul(s_lo, k10_lo, m64), m64);
                p1 = asc_fma(s_hi, k11_hi, v_mul(s_lo, k11_lo, m64), m64);
                asc_storealign_1st(s_uw + 1024 + v, r0);
                asc_storealign_1st(s_uw + 1152 + v, r1);
                asc_reduce_sum(r0, p0, m64);
                asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 1280 + v, r0);
                asc_storealign_1st(s_uw + 1408 + v, r1);
            }
        }
        col = 12u;
        }
    }
    } else if constexpr (SrcBf16) {
        if (n_cols == 10u) {
            vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
            vector_float k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
            vector_float k6_lo, k6_hi, k7_lo, k7_hi, k8_lo, k8_hi, k9_lo, k9_hi;
            asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kqeff), 0);    asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kqeff), 64);
            asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kqeff), 128);  asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kqeff), 192);
            asc_loadalign(k2_lo, const_cast<__ubuf__ float*>(s_kqeff), 256);  asc_loadalign(k2_hi, const_cast<__ubuf__ float*>(s_kqeff), 320);
            asc_loadalign(k3_lo, const_cast<__ubuf__ float*>(s_kqeff), 384);  asc_loadalign(k3_hi, const_cast<__ubuf__ float*>(s_kqeff), 448);
            asc_loadalign(k4_lo, const_cast<__ubuf__ float*>(s_kqeff), 512);  asc_loadalign(k4_hi, const_cast<__ubuf__ float*>(s_kqeff), 576);
            asc_loadalign(k5_lo, const_cast<__ubuf__ float*>(s_kqeff), 640);  asc_loadalign(k5_hi, const_cast<__ubuf__ float*>(s_kqeff), 704);
            asc_loadalign(k6_lo, const_cast<__ubuf__ float*>(s_kqeff), 768);  asc_loadalign(k6_hi, const_cast<__ubuf__ float*>(s_kqeff), 832);
            asc_loadalign(k7_lo, const_cast<__ubuf__ float*>(s_kqeff), 896);  asc_loadalign(k7_hi, const_cast<__ubuf__ float*>(s_kqeff), 960);
            asc_loadalign(k8_lo, const_cast<__ubuf__ float*>(s_kqeff), 1024); asc_loadalign(k8_hi, const_cast<__ubuf__ float*>(s_kqeff), 1088);
            asc_loadalign(k9_lo, const_cast<__ubuf__ float*>(s_kqeff), 1152); asc_loadalign(k9_hi, const_cast<__ubuf__ float*>(s_kqeff), 1216);
            vector_float s_lo, s_hi;
            unpack_state16_64<SrcFp16>(s_lo, s_cur, 0,  m64);
            unpack_state16_64<SrcFp16>(s_hi, s_cur, 64, m64);
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
                const int32_t next_off = static_cast<int32_t>((v + 1u) * HEAD_DIM);
                vector_float p0, p1, r0, r1;
                p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
                p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
                p1 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v,       r0); asc_storealign_1st(s_uw + 128 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
                p1 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
                asc_storealign_1st(s_uw + 256 + v, r0); asc_storealign_1st(s_uw + 384 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                if constexpr (SrcFp16) {
                    __ubuf__ const half* sh = reinterpret_cast<__ubuf__ const half*>(s_cur);
                    vector_half nxt_raw_lo, nxt_raw_hi;
                    asc_loadalign_unpack(nxt_raw_lo, const_cast<__ubuf__ half*>(sh), next_off);
                    asc_loadalign_unpack(nxt_raw_hi, const_cast<__ubuf__ half*>(sh), next_off + 64);

                    p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                    p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                    asc_storealign_1st(s_uw + 512 + v, r0); asc_storealign_1st(s_uw + 640 + v, r1);
                    asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                    p0 = asc_fma(s_hi, k8_hi, v_mul(s_lo, k8_lo, m64), m64);
                    p1 = asc_fma(s_hi, k9_hi, v_mul(s_lo, k9_lo, m64), m64);
                    asc_storealign_1st(s_uw + 768 + v, r0); asc_storealign_1st(s_uw + 896 + v, r1);
                    asc_half2float(s_lo, nxt_raw_lo, m64, kEven);
                    asc_half2float(s_hi, nxt_raw_hi, m64, kEven);
                } else {
                    __ubuf__ const bf16* sb = reinterpret_cast<__ubuf__ const bf16*>(s_cur);
                    vector_bf16 nxt_raw_lo, nxt_raw_hi;
                    asc_loadalign_unpack(nxt_raw_lo, const_cast<__ubuf__ bf16*>(sb), next_off);
                    asc_loadalign_unpack(nxt_raw_hi, const_cast<__ubuf__ bf16*>(sb), next_off + 64);

                    p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                    p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                    asc_storealign_1st(s_uw + 512 + v, r0); asc_storealign_1st(s_uw + 640 + v, r1);
                    asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                    p0 = asc_fma(s_hi, k8_hi, v_mul(s_lo, k8_lo, m64), m64);
                    p1 = asc_fma(s_hi, k9_hi, v_mul(s_lo, k9_lo, m64), m64);
                    asc_storealign_1st(s_uw + 768 + v, r0); asc_storealign_1st(s_uw + 896 + v, r1);
                    asc_shiftleft_scalar((vector_uint32_t&)s_lo, (vector_uint32_t&)nxt_raw_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)s_hi, (vector_uint32_t&)nxt_raw_hi, 16, m64);
                }
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 1024 + v, r0); asc_storealign_1st(s_uw + 1152 + v, r1);
            }
            col = 10u;
        } else if (n_cols == 8u) {
            vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi;
            vector_float k4_lo, k4_hi, k5_lo, k5_hi, k6_lo, k6_hi, k7_lo, k7_hi;
            asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kqeff), 0);   asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kqeff), 64);
            asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kqeff), 128); asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kqeff), 192);
            asc_loadalign(k2_lo, const_cast<__ubuf__ float*>(s_kqeff), 256); asc_loadalign(k2_hi, const_cast<__ubuf__ float*>(s_kqeff), 320);
            asc_loadalign(k3_lo, const_cast<__ubuf__ float*>(s_kqeff), 384); asc_loadalign(k3_hi, const_cast<__ubuf__ float*>(s_kqeff), 448);
            asc_loadalign(k4_lo, const_cast<__ubuf__ float*>(s_kqeff), 512); asc_loadalign(k4_hi, const_cast<__ubuf__ float*>(s_kqeff), 576);
            asc_loadalign(k5_lo, const_cast<__ubuf__ float*>(s_kqeff), 640); asc_loadalign(k5_hi, const_cast<__ubuf__ float*>(s_kqeff), 704);
            asc_loadalign(k6_lo, const_cast<__ubuf__ float*>(s_kqeff), 768); asc_loadalign(k6_hi, const_cast<__ubuf__ float*>(s_kqeff), 832);
            asc_loadalign(k7_lo, const_cast<__ubuf__ float*>(s_kqeff), 896); asc_loadalign(k7_hi, const_cast<__ubuf__ float*>(s_kqeff), 960);
            vector_float s_lo, s_hi;
            unpack_state16_64<SrcFp16>(s_lo, s_cur, 0,  m64);
            unpack_state16_64<SrcFp16>(s_hi, s_cur, 64, m64);
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
                const int32_t next_off = static_cast<int32_t>((v + 1u) * HEAD_DIM);
                vector_float p0, p1, r0, r1;
                p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
                p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                p0 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
                p1 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
                asc_storealign_1st(s_uw + v,       r0); asc_storealign_1st(s_uw + 128 + v, r1);
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                if constexpr (SrcFp16) {
                    __ubuf__ const half* sh = reinterpret_cast<__ubuf__ const half*>(s_cur);
                    vector_half nxt_raw_lo, nxt_raw_hi;
                    asc_loadalign_unpack(nxt_raw_lo, const_cast<__ubuf__ half*>(sh), next_off);
                    asc_loadalign_unpack(nxt_raw_hi, const_cast<__ubuf__ half*>(sh), next_off + 64);

                    p0 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
                    p1 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
                    asc_storealign_1st(s_uw + 256 + v, r0); asc_storealign_1st(s_uw + 384 + v, r1);
                    asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                    p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                    p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                    asc_storealign_1st(s_uw + 512 + v, r0); asc_storealign_1st(s_uw + 640 + v, r1);
                    asc_half2float(s_lo, nxt_raw_lo, m64, kEven);
                    asc_half2float(s_hi, nxt_raw_hi, m64, kEven);
                } else {
                    __ubuf__ const bf16* sb = reinterpret_cast<__ubuf__ const bf16*>(s_cur);
                    vector_bf16 nxt_raw_lo, nxt_raw_hi;
                    asc_loadalign_unpack(nxt_raw_lo, const_cast<__ubuf__ bf16*>(sb), next_off);
                    asc_loadalign_unpack(nxt_raw_hi, const_cast<__ubuf__ bf16*>(sb), next_off + 64);

                    p0 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
                    p1 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
                    asc_storealign_1st(s_uw + 256 + v, r0); asc_storealign_1st(s_uw + 384 + v, r1);
                    asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);

                    p0 = asc_fma(s_hi, k6_hi, v_mul(s_lo, k6_lo, m64), m64);
                    p1 = asc_fma(s_hi, k7_hi, v_mul(s_lo, k7_lo, m64), m64);
                    asc_storealign_1st(s_uw + 512 + v, r0); asc_storealign_1st(s_uw + 640 + v, r1);
                    asc_shiftleft_scalar((vector_uint32_t&)s_lo, (vector_uint32_t&)nxt_raw_lo, 16, m64);
                    asc_shiftleft_scalar((vector_uint32_t&)s_hi, (vector_uint32_t&)nxt_raw_hi, 16, m64);
                }
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + 768 + v, r0); asc_storealign_1st(s_uw + 896 + v, r1);
            }
            col = 8u;
        } else if (n_cols == 4u) {
            vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi;
            asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kqeff), 0);   asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kqeff), 64);
            asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kqeff), 128); asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kqeff), 192);
            asc_loadalign(k2_lo, const_cast<__ubuf__ float*>(s_kqeff), 256); asc_loadalign(k2_hi, const_cast<__ubuf__ float*>(s_kqeff), 320);
            asc_loadalign(k3_lo, const_cast<__ubuf__ float*>(s_kqeff), 384); asc_loadalign(k3_hi, const_cast<__ubuf__ float*>(s_kqeff), 448);
            #pragma unroll 1
            for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
                const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
                vector_float s_lo, s_hi;
                unpack_state16_64<SrcFp16>(s_lo, s_cur, row_off,      m64);
                unpack_state16_64<SrcFp16>(s_hi, s_cur, row_off + 64, m64);
                vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
                vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
                vector_float r0, r1;
                asc_reduce_sum(r0, p0, m64); asc_reduce_sum(r1, p1, m64);
                asc_storealign_1st(s_uw + v,       r0); asc_storealign_1st(s_uw + 128 + v, r1);
                vector_float p2 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
                vector_float p3 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
                vector_float r2, r3;
                asc_reduce_sum(r2, p2, m64); asc_reduce_sum(r3, p3, m64);
                asc_storealign_1st(s_uw + 256 + v, r2); asc_storealign_1st(s_uw + 384 + v, r3);
            }
            col = 4u;
        }
    }
    for (; col + 5u < n_cols; col += 6u) {
        const int32_t c0 = static_cast<int32_t>(col * HEAD_DIM);
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
        vector_float k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
        asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kqeff), c0);
        asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 64);
        asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 128);
        asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 192);
        asc_loadalign(k2_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 256);
        asc_loadalign(k2_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 320);
        asc_loadalign(k3_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 384);
        asc_loadalign(k3_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 448);
        asc_loadalign(k4_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 512);
        asc_loadalign(k4_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 576);
        asc_loadalign(k5_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 640);
        asc_loadalign(k5_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 704);

        __ubuf__ float* dst0 = s_uw + c0;
        __ubuf__ float* dst1 = dst0 + 128;
        __ubuf__ float* dst2 = dst0 + 256;
        __ubuf__ float* dst3 = dst0 + 384;
        __ubuf__ float* dst4 = dst0 + 512;
        __ubuf__ float* dst5 = dst0 + 640;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            if constexpr (SrcBf16) {
                unpack_state16_64<SrcFp16>(s_lo, s_cur, row_off, m64);
                unpack_state16_64<SrcFp16>(s_hi, s_cur, row_off + 64, m64);
            } else {
                asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
                asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
            }

            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
            vector_float r0, r1;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_storealign_1st(dst0 + v, r0);
            asc_storealign_1st(dst1 + v, r1);

            vector_float p2 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
            vector_float p3 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
            vector_float r2, r3;
            asc_reduce_sum(r2, p2, m64);
            asc_reduce_sum(r3, p3, m64);
            asc_storealign_1st(dst2 + v, r2);
            asc_storealign_1st(dst3 + v, r3);

            vector_float p4 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
            vector_float p5 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
            vector_float r4, r5;
            asc_reduce_sum(r4, p4, m64);
            asc_reduce_sum(r5, p5, m64);
            asc_storealign_1st(dst4 + v, r4);
            asc_storealign_1st(dst5 + v, r5);
        }
    }
    for (; col + 1u < n_cols; col += 2u) {
        const int32_t c0 = static_cast<int32_t>(col * HEAD_DIM);
        vector_float k0_lo, k0_hi, k1_lo, k1_hi;
        asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kqeff), c0);
        asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 64);
        asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kqeff), c0 + 128);
        asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kqeff), c0 + 192);
        __ubuf__ float* dst0 = s_uw + c0;
        __ubuf__ float* dst1 = dst0 + 128;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            if constexpr (SrcBf16) {
                unpack_state16_64<SrcFp16>(s_lo, s_cur, row_off, m64);
                unpack_state16_64<SrcFp16>(s_hi, s_cur, row_off + 64, m64);
            } else {
                asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
                asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
            }
            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
            vector_float r0, r1;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_storealign_1st(dst0 + v, r0);
            asc_storealign_1st(dst1 + v, r1);
        }
    }
}

template <bool SrcBf16, bool YgOutMXFP8, bool FuseBeta = false, bool SaveSchb = false, bool PrecompQKSum = false, bool ShortEffS = false, bool SrcFp16 = false>
static __simd_vf__ void rec_chunk_phase_v_vf(
    __ubuf__ const float* s_cur,
    __ubuf__ float* scratch,     // 64 KB free state_buf[wr_slot]
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t eff_s,              // 2 <= eff_s <= 8 (SaveSchb: <= 6)
    uint32_t full_s,             // p.S <= 16
    float a_log_val,
    float scale,
    float lower_bound,
    float rms_norm_eps,
    uint32_t mx_scale_alg,
    uint32_t head_in_16 = 0u,
    __ubuf__ float* schb_delta_out = nullptr
) {
    const vector_bool m64   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1    = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);

    // Scratch layout inside 64 KB wr_slot (total 21.5 KB <= 64 KB, all 256B-aligned):
    //   [0    .. 2048): s_kqeff [2*eff_s, 128] = [K_eff[0..eff_s-1], Q_eff[0..eff_s-1]]
    //   [2048 .. 3072): s_kinv  [8, 128]  (K_inv[j] = k_hat[j] * exp(-G[j]) for j < eff_s-1)
    //   [3072 .. 5120): s_uw    [2*eff_s, 128] = [u[0..eff_s-1], w[0..eff_s-1]]
    //   [5120 .. 5184): s_A     [8, 8]
    //   [5184 .. 5248): s_M     [8, 8]
    //   [5248 .. 5312): s_norm  [64] (batched Q/K inv-norms in Stage A; batched O inv-rms in Stage C2)
    //   [5312 .. 5376): s_rec   [64] (batched MXFP8 BF16 pow2 reciprocals in Stage C2b)
    __ubuf__ float* s_kqeff = scratch;
    __ubuf__ float* s_kinv  = scratch + 2048u;
    __ubuf__ float* s_uw    = scratch + 3072u;
    __ubuf__ float* s_A     = scratch + 5120u;
    __ubuf__ float* s_M     = scratch + 5184u;
    __ubuf__ float* s_norm  = scratch + 5248u;
    __ubuf__ uint16_t* s_rec_u16 = reinterpret_cast<__ubuf__ uint16_t*>(scratch + 5312u);

    // -------------------------------------------------------------------------
    // Stage A: Batched Q/K Norms (12 VSQRT+VDIV -> 1!) overlapped with FuseBeta +
    //          Compact 2-Token 4-Way/6-Way Overlapped Decay/VEXP/VDIV!
    //   - When PrecompQKSum=true, ub.sq_buf[0..15 / 16..31] already holds exact Q/K sum-of-squares
    //     computed in registers inside conv1d_silu_3br_bf16in_vf (ZERO Pass A0 unpacks/FMAs/barriers!).
    // -------------------------------------------------------------------------
    {
        if constexpr (!PrecompQKSum) {
            #pragma unroll 1
            for (uint32_t t = 0u; t < eff_s; ++t) {
                const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
                vector_float q_lo, q_hi, k_lo, k_hi;
                unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
                unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
                unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
                unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
                vector_float qsq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
                vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
                vector_float qsum, ksum;
                asc_reduce_sum(qsum, qsq, m64);
                asc_reduce_sum(ksum, ksq, m64);
                asc_storealign_1st(s_norm + t, qsum);
                asc_storealign_1st(s_norm + 16u + t, ksum);
            }
            asc_mem_bar(VST_VLD);
        }

        // Overlap 3 independent SFU chains: Q/K batched VSQRT+VDIV || exp(a_log) || FuseBeta VEXP+VDIV!
        vector_float norms;
        if constexpr (PrecompQKSum) {
            asc_loadalign(norms, ub.sq_buf, 0);
        } else {
            asc_loadalign(norms, s_norm, 0);
        }

        vector_float one, sc_v, al_v, neg_ea, lb_v;
        asc_duplicate_scalar(one, 1.0f);
        asc_duplicate_scalar(sc_v, scale);
        asc_duplicate_scalar(al_v, a_log_val);
        asc_duplicate_scalar(lb_v, lower_bound);

        vector_int32_t lane;
        asc_arange(lane, 0);
        vector_bool is_q_lane = asc_lt_scalar(lane, 16, m64);
        vector_float num_vec = asc_select(sc_v, one, is_q_lane);

        vector_float neg_b, eb;
        if constexpr (FuseBeta) {
            vector_int32_t elem_idx, word_idx;
            vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(full_s), m64);
            vector_float zero_f;
            asc_duplicate_scalar(zero_f, 0.0f);
            vector_float lane_clamped = asc_select(
                reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
            vector_int32_t lane_c = reinterpret_cast<const vector_int32_t&>(lane_clamped);
            asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane_c, 4, m64);
            asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);
            asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);
            vector_float raw_w = asc_gather(
                reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(ub.io[io_slot].beta)),
                (vector_uint32_t&)word_idx, m64);
            vector_float raw_b;
            if ((head_in_16 & 1u) == 0u) {
                asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
            } else {
                vector_uint32_t hi_mask;
                asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
                asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
            }
            asc_neg(neg_b, raw_b, m64);
        }

        asc_add_scalar(norms, norms, QK_L2NORM_EPS, m64);
        asc_sqrt(norms, norms, m64);
        asc_exp(neg_ea, al_v, m64);
        if constexpr (FuseBeta) {
            asc_exp(eb, neg_b, m64);
        }
        asc_neg(neg_ea, neg_ea, m64);
        if constexpr (FuseBeta) {
            asc_add_scalar(eb, eb, 1.0f, m64);
        }
        asc_div(norms, num_vec, norms, m64);
        if constexpr (FuseBeta) {
            vector_float b_act;
            asc_div(b_act, one, eb, m64);
            asc_storealign(ub.beta_act, b_act, m64);
        }
        asc_storealign(s_norm, norms, m64);

        vector_float dtb_lo, dtb_hi, G_lo, G_hi;
        asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
        asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);
        asc_duplicate_scalar(G_lo, 0.0f);
        asc_duplicate_scalar(G_hi, 0.0f);
        vector_float prev_invG_lo, prev_invG_hi;
        if constexpr (SaveSchb) {
            asc_duplicate_scalar(prev_invG_lo, 1.0f);
            asc_duplicate_scalar(prev_invG_hi, 1.0f);
        }
        asc_mem_bar(VST_VLD);

        // Compact 2-token Stage A1 loop (3 iters for eff_s=6, 4-way/8-way overlapped SFU, 0 I-cache bloat!)
        uint32_t t = 0u;
        #pragma unroll 1
        for (; t + 1u < eff_s; t += 2u) {
            const int32_t t0_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);
            const int32_t q0_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            const int32_t q1_col = q0_col + static_cast<int32_t>(HEAD_DIM);

            vector_float d0_lo, d0_hi, d1_lo, d1_hi;
            unpack_bf16_64(d0_lo, ub.io[io_slot].decay, t0_off, m64);
            unpack_bf16_64(d0_hi, ub.io[io_slot].decay, t0_off + 64, m64);
            unpack_bf16_64(d1_lo, ub.io[io_slot].decay, t1_off, m64);
            unpack_bf16_64(d1_hi, ub.io[io_slot].decay, t1_off + 64, m64);
            asc_add(d0_lo, d0_lo, dtb_lo, m64); asc_add(d0_hi, d0_hi, dtb_hi, m64);
            asc_add(d1_lo, d1_lo, dtb_lo, m64); asc_add(d1_hi, d1_hi, dtb_hi, m64);
            asc_mul(d0_lo, d0_lo, neg_ea, m64); asc_mul(d0_hi, d0_hi, neg_ea, m64);
            asc_mul(d1_lo, d1_lo, neg_ea, m64); asc_mul(d1_hi, d1_hi, neg_ea, m64);

            vector_float e0_lo, e0_hi, e1_lo, e1_hi;
            asc_exp(e0_lo, d0_lo, m64);
            asc_exp(e0_hi, d0_hi, m64);
            asc_exp(e1_lo, d1_lo, m64);
            asc_exp(e1_hi, d1_hi, m64);

            // Tuck token t's Q/K unpack + scale + M[t,t] inside the 4-way VEXP latency shadow!
            vector_float q0_lo, q0_hi, k0_lo, k0_hi;
            unpack_bf16_64(q0_lo, ub.io[io_slot].q, t0_off, m64);
            unpack_bf16_64(q0_hi, ub.io[io_slot].q, t0_off + 64, m64);
            unpack_bf16_64(k0_lo, ub.io[io_slot].k, t0_off, m64);
            unpack_bf16_64(k0_hi, ub.io[io_slot].k, t0_off + 64, m64);
            vector_float qinv0 = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv0 = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q0_lo, q0_lo, qinv0, m64); asc_mul(q0_hi, q0_hi, qinv0, m64);
            asc_mul(k0_lo, k0_lo, kinv0, m64); asc_mul(k0_hi, k0_hi, kinv0, m64);
            {
                vector_float pd = asc_fma(k0_hi, q0_hi, v_mul(k0_lo, q0_lo, m64), m64);
                vector_float rd;
                asc_reduce_sum(rd, pd, m64);
                asc_storealign_1st(s_M + t * 8u + t, rd);
            }

            asc_add_scalar(e0_lo, e0_lo, 1.0f, m64);
            asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
            asc_add_scalar(e1_lo, e1_lo, 1.0f, m64);
            asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);
            asc_div(e0_lo, lb_v, e0_lo, m64);
            asc_div(e0_hi, lb_v, e0_hi, m64);
            asc_div(e1_lo, lb_v, e1_lo, m64);
            asc_div(e1_hi, lb_v, e1_hi, m64);
            if constexpr (!SaveSchb) {
                asc_storealign(ub.replay_g_out + t0_off,      e0_lo, m64);
                asc_storealign(ub.replay_g_out + t0_off + 64, e0_hi, m64);
                asc_storealign(ub.replay_g_out + t1_off,      e1_lo, m64);
                asc_storealign(ub.replay_g_out + t1_off + 64, e1_hi, m64);
            }

            vector_float G0_lo, G0_hi, nG0_lo, nG0_hi;
            asc_add(G0_lo, G_lo, e0_lo, m64);
            asc_add(G0_hi, G_hi, e0_hi, m64);
            asc_add(G_lo, G0_lo, e1_lo, m64);
            asc_add(G_hi, G0_hi, e1_hi, m64);
            asc_neg(nG0_lo, G0_lo, m64);
            asc_neg(nG0_hi, G0_hi, m64);

            // 6-way overlapped VEXP(G0, G1, -G0) (keeps Stage A1 at 0 S95 scalar spills!)
            vector_float eG0_lo, eG0_hi, eG1_lo, eG1_hi, invG0_lo, invG0_hi;
            asc_exp(eG0_lo,   G0_lo,  m64);
            asc_exp(eG0_hi,   G0_hi,  m64);
            asc_exp(eG1_lo,   G_lo,   m64);
            asc_exp(eG1_hi,   G_hi,   m64);
            asc_exp(invG0_lo, nG0_lo, m64);
            asc_exp(invG0_hi, nG0_hi, m64);

            if constexpr (SaveSchb) {
                asc_storealign(ub.replay_g_out + t0_off,      v_mul(eG0_lo, prev_invG_lo, m64), m64);
                asc_storealign(ub.replay_g_out + t0_off + 64, v_mul(eG0_hi, prev_invG_hi, m64), m64);
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t0_off,      k0_lo, m64);
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t0_off + 64, k0_hi, m64);
                asc_storealign(ub.replay_g_out + t1_off,      v_mul(eG1_lo, invG0_lo, m64), m64);
                asc_storealign(ub.replay_g_out + t1_off + 64, v_mul(eG1_hi, invG0_hi, m64), m64);
            }

            asc_storealign(s_kqeff + t0_off,      v_mul(k0_lo, eG0_lo,   m64), m64);
            asc_storealign(s_kqeff + t0_off + 64, v_mul(k0_hi, eG0_hi,   m64), m64);
            asc_storealign(s_kqeff + q0_col,      v_mul(q0_lo, eG0_lo,   m64), m64);
            asc_storealign(s_kqeff + q0_col + 64, v_mul(q0_hi, eG0_hi,   m64), m64);
            asc_storealign(s_kinv  + t0_off,      v_mul(k0_lo, invG0_lo, m64), m64);
            asc_storealign(s_kinv  + t0_off + 64, v_mul(k0_hi, invG0_hi, m64), m64);

            vector_float q1_lo, q1_hi, k1_lo, k1_hi;
            unpack_bf16_64(q1_lo, ub.io[io_slot].q, t1_off, m64);
            unpack_bf16_64(q1_hi, ub.io[io_slot].q, t1_off + 64, m64);
            unpack_bf16_64(k1_lo, ub.io[io_slot].k, t1_off, m64);
            unpack_bf16_64(k1_hi, ub.io[io_slot].k, t1_off + 64, m64);
            vector_float qinv1 = asc_loadalign_brc_elem(s_norm + t + 1u);
            vector_float kinv1 = asc_loadalign_brc_elem(s_norm + 16u + t + 1u);
            asc_mul(q1_lo, q1_lo, qinv1, m64); asc_mul(q1_hi, q1_hi, qinv1, m64);
            asc_mul(k1_lo, k1_lo, kinv1, m64); asc_mul(k1_hi, k1_hi, kinv1, m64);
            {
                vector_float pd = asc_fma(k1_hi, q1_hi, v_mul(k1_lo, q1_lo, m64), m64);
                vector_float rd;
                asc_reduce_sum(rd, pd, m64);
                asc_storealign_1st(s_M + (t + 1u) * 8u + (t + 1u), rd);
            }
            if constexpr (SaveSchb) {
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t1_off,      k1_lo, m64);
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t1_off + 64, k1_hi, m64);
            }
            asc_storealign(s_kqeff + t1_off,      v_mul(k1_lo, eG1_lo, m64), m64);
            asc_storealign(s_kqeff + t1_off + 64, v_mul(k1_hi, eG1_hi, m64), m64);
            asc_storealign(s_kqeff + q1_col,      v_mul(q1_lo, eG1_lo, m64), m64);
            asc_storealign(s_kqeff + q1_col + 64, v_mul(q1_hi, eG1_hi, m64), m64);

            if (t + 2u < eff_s) {
                vector_float nG1_lo, nG1_hi, invG1_lo, invG1_hi;
                asc_neg(nG1_lo, G_lo, m64);
                asc_neg(nG1_hi, G_hi, m64);
                asc_exp(invG1_lo, nG1_lo, m64);
                asc_exp(invG1_hi, nG1_hi, m64);
                asc_storealign(s_kinv + t1_off,      v_mul(k1_lo, invG1_lo, m64), m64);
                asc_storealign(s_kinv + t1_off + 64, v_mul(k1_hi, invG1_hi, m64), m64);
                if constexpr (SaveSchb) {
                    prev_invG_lo = invG1_lo;
                    prev_invG_hi = invG1_hi;
                }
            }
        }
        if (t < eff_s) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            vector_float q_lo, q_hi, k_lo, k_hi;
            unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
            unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
            unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
            unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
            vector_float qinv = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q_lo, q_lo, qinv, m64); asc_mul(q_hi, q_hi, qinv, m64);
            asc_mul(k_lo, k_lo, kinv, m64); asc_mul(k_hi, k_hi, kinv, m64);
            vector_float p_diag = asc_fma(k_hi, q_hi, v_mul(k_lo, q_lo, m64), m64);
            vector_float r_diag;
            asc_reduce_sum(r_diag, p_diag, m64);
            asc_storealign_1st(s_M + t * 8u + t, r_diag);

            vector_float d_lo, d_hi, e_lo, e_hi;
            unpack_bf16_64(d_lo, ub.io[io_slot].decay, t_off, m64);
            unpack_bf16_64(d_hi, ub.io[io_slot].decay, t_off + 64, m64);
            asc_add(d_lo, d_lo, dtb_lo, m64); asc_add(d_hi, d_hi, dtb_hi, m64);
            asc_mul(d_lo, d_lo, neg_ea, m64); asc_mul(d_hi, d_hi, neg_ea, m64);
            asc_exp(e_lo, d_lo, m64); asc_exp(e_hi, d_hi, m64);
            asc_add_scalar(e_lo, e_lo, 1.0f, m64); asc_add_scalar(e_hi, e_hi, 1.0f, m64);
            asc_div(e_lo, lb_v, e_lo, m64); asc_div(e_hi, lb_v, e_hi, m64);
            if constexpr (!SaveSchb) {
                asc_storealign(ub.replay_g_out + t_off, e_lo, m64);
                asc_storealign(ub.replay_g_out + t_off + 64, e_hi, m64);
            }
            asc_add(G_lo, G_lo, e_lo, m64); asc_add(G_hi, G_hi, e_hi, m64);
            vector_float eG_lo, eG_hi;
            asc_exp(eG_lo, G_lo, m64); asc_exp(eG_hi, G_hi, m64);
            if constexpr (SaveSchb) {
                asc_storealign(ub.replay_g_out + t_off,      v_mul(eG_lo, prev_invG_lo, m64), m64);
                asc_storealign(ub.replay_g_out + t_off + 64, v_mul(eG_hi, prev_invG_hi, m64), m64);
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t_off,      k_lo, m64);
                asc_storealign(ub.replay_g_out + 6 * HEAD_DIM + t_off + 64, k_hi, m64);
            }
            asc_storealign(s_kqeff + t_off,      v_mul(k_lo, eG_lo, m64), m64);
            asc_storealign(s_kqeff + t_off + 64, v_mul(k_hi, eG_hi, m64), m64);
            asc_storealign(s_kqeff + q_col,      v_mul(q_lo, eG_lo, m64), m64);
            asc_storealign(s_kqeff + q_col + 64, v_mul(q_hi, eG_hi, m64), m64);
        }
    }
    asc_mem_bar(VST_VLD);

    // -------------------------------------------------------------------------
    // Stage B: Read-Only H_0 @ [K_eff, Q_eff] (compile-time SrcBf16/SrcFp16 -> 0 BF16 bloat!)
    // -------------------------------------------------------------------------
    rec_chunk_phase_v_stage_b<SrcBf16, ShortEffS, (SrcBf16 && SrcFp16)>(s_cur, s_kqeff, s_uw, eff_s, m64);

    // -------------------------------------------------------------------------
    // Stage C1: Zero-VEXP Factorized Intra-Chunk Coupling A[t,j] & M[t,j]
    //   A[t, j] = <K_inv[j], K_eff[t]>,  M[t, j] = <K_inv[j], Q_eff[t]>
    // -------------------------------------------------------------------------
    {
        for (uint32_t t = 0u; t < eff_s; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            vector_float kt_lo, kt_hi, qt_lo, qt_hi;
            asc_loadalign(kt_lo, s_kqeff, t_off);
            asc_loadalign(kt_hi, s_kqeff, t_off + 64);
            asc_loadalign(qt_lo, s_kqeff, q_col);
            asc_loadalign(qt_hi, s_kqeff, q_col + 64);

            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float kj_lo, kj_hi;
                asc_loadalign(kj_lo, s_kinv, j_off);
                asc_loadalign(kj_hi, s_kinv, j_off + 64);

                vector_float pa = asc_fma(kj_hi, kt_hi, v_mul(kj_lo, kt_lo, m64), m64);
                vector_float pm = asc_fma(kj_hi, qt_hi, v_mul(kj_lo, qt_lo, m64), m64);
                vector_float ra, rm;
                asc_reduce_sum(ra, pa, m64);
                asc_reduce_sum(rm, pm, m64);
                asc_storealign_1st(s_A + t * 8u + j, ra);
                asc_storealign_1st(s_M + t * 8u + j, rm);
            }
        }
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (SrcBf16 && YgOutMXFP8 && FuseBeta && !SaveSchb && PrecompQKSum && !ShortEffS && !SrcFp16) {
        asm volatile("snop\n");
    }
#endif

    // -------------------------------------------------------------------------
    // Stage C2: Compact Latency-Hidden Triangular Solve (C2a) +
    //           Batched O-Norms (6 VSQRT+VDIV -> 1!) +
    //           2-Pass 4-Way Sigmoid + Single-Barrier MXFP8 Quant (C2b, 0 dead copies!)
    // -------------------------------------------------------------------------
    {
        __ubuf__ float* s_u = s_uw;
        __ubuf__ float* s_w = s_uw + eff_s * HEAD_DIM;

        // Sub-loop C2a: eff_s==6 register-held d0..d4 (0 s_u stores/reloads, 0 internal SMEM_BAR!)
        #define MKDA_C2A_FINISH(TI, D_LO, D_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
            const int32_t off = static_cast<int32_t>((TI) * HEAD_DIM); \
            vector_float bv = asc_loadalign_brc_elem(ub.beta_act + (TI)); \
            vector_float vl, vh; \
            unpack_bf16_64(vl, ub.io[io_slot].v, off,      m64); \
            unpack_bf16_64(vh, ub.io[io_slot].v, off + 64, m64); \
            asc_sub((D_LO), vl, (KV_LO), m64); asc_sub((D_HI), vh, (KV_HI), m64); \
            asc_mul((D_LO), (D_LO), bv, m64);  asc_mul((D_HI), (D_HI), bv, m64); \
            if constexpr (SaveSchb) { \
                asc_storealign(schb_delta_out + off,      (D_LO), m64); \
                asc_storealign(schb_delta_out + off + 64, (D_HI), m64); \
            } \
            vector_float mtt = asc_loadalign_brc_elem(s_M + (TI) * 8u + (TI)); \
            (O_LO) = asc_fma((D_LO), mtt, (O_LO), m64); \
            (O_HI) = asc_fma((D_HI), mtt, (O_HI), m64); \
            asc_storealign(s_w + off,      (O_LO), m64); \
            asc_storealign(s_w + off + 64, (O_HI), m64); \
            vector_float osq = asc_fma((O_HI), (O_HI), v_mul((O_LO), (O_LO), m64), m64); \
            vector_float osum; \
            asc_reduce_sum(osum, osq, m64); \
            asc_storealign_1st(s_norm + (TI), osum); \
        } while (0)
        #define MKDA_C2A_FMA(TI, JI, DJ_LO, DJ_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
            vector_float av = asc_loadalign_brc_elem(s_A + (TI) * 8u + (JI)); \
            vector_float mv = asc_loadalign_brc_elem(s_M + (TI) * 8u + (JI)); \
            (KV_LO) = asc_fma((DJ_LO), av, (KV_LO), m64); (KV_HI) = asc_fma((DJ_HI), av, (KV_HI), m64); \
            (O_LO)  = asc_fma((DJ_LO), mv, (O_LO),  m64); (O_HI)  = asc_fma((DJ_HI), mv, (O_HI),  m64); \
        } while (0)
        if constexpr (ShortEffS) {
            // Isolated register-held C2a for eff_s in {2,3,4,5} (0 s_u reloads, 0 internal VST_VLD!)
            vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi;
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
                asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
                MKDA_C2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
                asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
                MKDA_C2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            if (eff_s >= 3u) {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
                asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
                MKDA_C2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            if (eff_s >= 4u) {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
                asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
                MKDA_C2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            if (eff_s >= 5u) {
                vector_float kv_lo, kv_hi, o_lo, o_hi, d4_lo, d4_hi;
                asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
                asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
                MKDA_C2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
        } else if (eff_s == 6u) {
            vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi, d4_lo, d4_hi;
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
                asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
                MKDA_C2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
                asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
                MKDA_C2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
                asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
                MKDA_C2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
                asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
                MKDA_C2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi;
                asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
                asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
                MKDA_C2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            {
                vector_float kv_lo, kv_hi, o_lo, o_hi, d5_lo, d5_hi;
                asc_loadalign(kv_lo, s_u, 640); asc_loadalign(kv_hi, s_u, 704);
                asc_loadalign(o_lo,  s_w, 640); asc_loadalign(o_hi,  s_w, 704);
                MKDA_C2A_FMA(5u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(5u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(5u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(5u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FMA(5u, 4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
                MKDA_C2A_FINISH(5u, d5_lo, d5_hi, kv_lo, kv_hi, o_lo, o_hi);
            }
            #undef MKDA_C2A_FINISH
            #undef MKDA_C2A_FMA
        } else {
        #pragma unroll 1
        for (uint32_t t = 0u; t < eff_s; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, t_off);
            asc_loadalign(kv_hi, s_u, t_off + 64);
            asc_loadalign(o_lo,  s_w, t_off);
            asc_loadalign(o_hi,  s_w, t_off + 64);

            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float dj_lo, dj_hi;
                asc_loadalign(dj_lo, s_u, j_off);
                asc_loadalign(dj_hi, s_u, j_off + 64);
                vector_float a_v = asc_loadalign_brc_elem(s_A + t * 8u + j);
                vector_float m_v = asc_loadalign_brc_elem(s_M + t * 8u + j);
                kv_lo = asc_fma(dj_lo, a_v, kv_lo, m64);
                kv_hi = asc_fma(dj_hi, a_v, kv_hi, m64);
                o_lo  = asc_fma(dj_lo, m_v, o_lo,  m64);
                o_hi  = asc_fma(dj_hi, m_v, o_hi,  m64);
            }

            vector_float beta_v = asc_loadalign_brc_elem(ub.beta_act + t);
            vector_float v_lo, v_hi, d_lo, d_hi;
            unpack_bf16_64(v_lo, ub.io[io_slot].v, t_off, m64);
            unpack_bf16_64(v_hi, ub.io[io_slot].v, t_off + 64, m64);
            asc_sub(d_lo, v_lo, kv_lo, m64);
            asc_sub(d_hi, v_hi, kv_hi, m64);
            asc_mul(d_lo, d_lo, beta_v, m64);
            asc_mul(d_hi, d_hi, beta_v, m64);

            if constexpr (SaveSchb) {
                asc_storealign(schb_delta_out + t_off, d_lo, m64);
                asc_storealign(schb_delta_out + t_off + 64, d_hi, m64);
            }
            if (t + 1u < eff_s) {
                asc_storealign(s_u + t_off, d_lo, m64);
                asc_storealign(s_u + t_off + 64, d_hi, m64);
            }

            vector_float m_tt = asc_loadalign_brc_elem(s_M + t * 8u + t);
            o_lo = asc_fma(d_lo, m_tt, o_lo, m64);
            o_hi = asc_fma(d_hi, m_tt, o_hi, m64);
            asc_storealign(s_w + t_off, o_lo, m64);
            asc_storealign(s_w + t_off + 64, o_hi, m64);

            vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
            vector_float osum;
            asc_reduce_sum(osum, osq, m64);
            asc_storealign_1st(s_norm + t, osum);

            if (t + 1u < eff_s) {
                asc_mem_bar(VST_VLD);
            }
        }
        }
        asc_mem_bar(VST_VLD);

        // Batched O-Norms: 1 VSQRT + 1 VDIV for all eff_s tokens (prevent CSE of 1.0f across Stage B -> 0 spills, 0 f32 select!)
        vector_float one_c, gam_lo, gam_hi;
        asc_loadalign(gam_lo, ub.norm_gamma, 0);
        asc_loadalign(gam_hi, ub.norm_gamma, 64);
        asc_sub(one_c, gam_lo, gam_lo, m64);
        asc_add_scalar(one_c, one_c, 1.0f, m64);
        {
            vector_float os;
            asc_loadalign(os, s_norm, 0);
            asc_mul_scalar(os, os, INV_HEAD_DIM, m1);
            asc_add_scalar(os, os, rms_norm_eps, m1);
            asc_sqrt(os, os, m1);
            asc_div(os, one_c, os, m1);
            asc_storealign(s_norm, os, m1);
        }
        asc_mem_bar(VST_VLD);

        if constexpr (YgOutMXFP8) {
            __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
            __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
            __ubuf__ uint16_t* s_u_bf = reinterpret_cast<__ubuf__ uint16_t*>(s_u);
            vector_store_unalign stu;

            // Hoist ALL MXFP8 quant constants outside the loop!
            vector_uint16_t v_0, v_8, v_255, v_262, v_exp_mask;
            asc_duplicate_scalar(v_0,        static_cast<uint16_t>(0u));
            asc_duplicate_scalar(v_8,        static_cast<uint16_t>(8u));
            asc_duplicate_scalar(v_255,      static_cast<uint16_t>(255u));
            asc_duplicate_scalar(v_262,      static_cast<uint16_t>(262u));
            asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));

            #define MKDA_MX_EMIT_SCALE(PI, U0, U1) do { \
                asc_storealign(s_u_bf + (PI) * 256u,        (U0), m16); \
                asc_storealign(s_u_bf + (PI) * 256u + 128u, (U1), m16); \
                vector_uint16_t exp_u16; \
                if (mx_scale_alg == 0u) { \
                    vector_uint16_t e0 = asc_and((U0), v_exp_mask, m16); \
                    vector_uint16_t e1 = asc_and((U1), v_exp_mask, m16); \
                    vector_uint16_t em = asc_max(e0, e1, m16); \
                    vector_uint16_t blk = asc_reduce_max_datablock(em, m16); \
                    exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
                } else { \
                    vector_uint16_t v_abs_mask, v_mant_mask, v_1; \
                    asc_duplicate_scalar(v_abs_mask,  static_cast<uint16_t>(0x7FFFu)); \
                    asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu)); \
                    asc_duplicate_scalar(v_1,         static_cast<uint16_t>(1u)); \
                    vector_uint16_t a0 = asc_and((U0), v_abs_mask, m16); \
                    vector_uint16_t a1 = asc_and((U1), v_abs_mask, m16); \
                    vector_uint16_t am = asc_max(a0, a1, m16); \
                    vector_uint16_t blk = asc_reduce_max_datablock(am, m16); \
                    vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
                    vector_uint16_t mant = asc_and(blk, v_mant_mask, m16); \
                    vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16); \
                    vector_uint16_t e_inc = asc_add(e_raw, v_1, m16); \
                    vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16); \
                    vector_bool do_inc = asc_and(gt60, not_inf, m16); \
                    exp_u16 = asc_select(e_inc, e_raw, do_inc); \
                } \
                vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16); \
                vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16); \
                vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16); \
                sc_u16 = asc_select(v_255, sc_u16, is_inf); \
                vector_uint8_t sc_u8, sc_hi_dum; \
                asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16); \
                asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u); \
                vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16); \
                vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16); \
                vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16); \
                rec_u16 = asc_select(v_0, rec_u16, is_zero); \
                rec_u16 = asc_select(v_0, rec_u16, is_inf); \
                asc_storealign(s_rec_u16 + (PI) * 16u, rec_u16, m_vl8); \
            } while (0)

            // Compact branchless complete-pair loop (strict 4-way VEXP+VDIV with o0/o1 hidden under VEXP, 0 I-cache bloat!)
            const uint32_t n_pairs = (eff_s + 1u) >> 1u;
            uint32_t p = 0u;
            #pragma unroll 1
            for (; (p << 1u) + 1u < eff_s; ++p) {
                const uint32_t t0 = p << 1u;
                const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
                const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);

                vector_float g0_lo, g0_hi, g1_lo, g1_hi;
                unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
                unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
                unpack_bf16_64(g1_lo, ub.io[io_slot].gate, t1_off,      m64);
                unpack_bf16_64(g1_hi, ub.io[io_slot].gate, t1_off + 64, m64);

                asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
                asc_neg(g1_lo, g1_lo, m64); asc_neg(g1_hi, g1_hi, m64);
                asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
                asc_exp(g1_lo, g1_lo, m64); asc_exp(g1_hi, g1_hi, m64);

                // Hide o0/o1 load + inv_rms + gamma multiplies inside the 4-way VEXP latency shadow!
                vector_float o0_lo, o0_hi, o1_lo, o1_hi;
                asc_loadalign(o0_lo, s_w, t0_off);      asc_loadalign(o0_hi, s_w, t0_off + 64);
                asc_loadalign(o1_lo, s_w, t1_off);      asc_loadalign(o1_hi, s_w, t1_off + 64);
                vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
                vector_float inv1 = asc_loadalign_brc_elem(s_norm + t0 + 1u);
                asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
                asc_mul(o1_lo, o1_lo, inv1,   m64); asc_mul(o1_hi, o1_hi, inv1,   m64);
                asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
                asc_mul(o1_lo, o1_lo, gam_lo, m64); asc_mul(o1_hi, o1_hi, gam_hi, m64);

                asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
                asc_add_scalar(g1_lo, g1_lo, 1.0f, m64); asc_add_scalar(g1_hi, g1_hi, 1.0f, m64);
                asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
                asc_div(g1_lo, one_c, g1_lo, m64); asc_div(g1_hi, one_c, g1_hi, m64);

                asc_mul(o0_lo, o0_lo, g0_lo,  m64); asc_mul(o0_hi, o0_hi, g0_hi,  m64);
                asc_mul(o1_lo, o1_lo, g1_lo,  m64); asc_mul(o1_hi, o1_hi, g1_hi,  m64);

                vector_bf16 y0_bf, y1_bf;
                pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
                pack_bf16_128(y1_bf, o1_lo, o1_hi, m16);
                vector_uint16_t u0, u1;
                asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, (vector_uint16_t&)y1_bf);
                MKDA_MX_EMIT_SCALE(p, u0, u1);
            }
            if ((p << 1u) < eff_s) {
                const uint32_t t0 = p << 1u;
                const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
                vector_float g0_lo, g0_hi, o0_lo, o0_hi;
                unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
                unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
                asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
                asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
                asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
                asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
                asc_loadalign(o0_lo, s_w, t0_off); asc_loadalign(o0_hi, s_w, t0_off + 64);
                vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
                asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
                asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
                asc_mul(o0_lo, o0_lo, g0_lo,  m64); asc_mul(o0_hi, o0_hi, g0_hi,  m64);
                vector_bf16 y0_bf;
                pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
                vector_uint16_t u0, u1;
                asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, v_0);
                MKDA_MX_EMIT_SCALE(p, u0, u1);
            }
            #undef MKDA_MX_EMIT_SCALE

            // Ultra-compact zero-padding for eff_s < full_s (6 insns instead of 130!)
            uint32_t t_done = n_pairs << 1u;
            if (t_done < full_s) {
                vector_uint8_t z_u8 = reinterpret_cast<const vector_uint8_t&>(v_0);
                vector_uint32_t z_u32 = reinterpret_cast<const vector_uint32_t&>(v_0);
                for (; t_done < full_s; t_done += 2u) {
                    asc_storeunalign_postupdate(sc_ptr, stu, z_u8, 8u);
                    asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + t_done * HEAD_DIM), z_u32, m64);
                }
            }
            asc_storeunalign_post(sc_ptr, stu, 0);
            asc_mem_bar(VST_VLD);

            // Pass C2b-2: Branchless VLOOP FP8 cast + store (0 SMEM_BAR, 1 single copy!)
            #pragma unroll 1
            for (uint32_t p = 0u; p < n_pairs; ++p) {
                vector_uint16_t u0, u1;
                asc_loadalign(u0, s_u_bf, static_cast<int32_t>(p * 256u));
                asc_loadalign(u1, s_u_bf, static_cast<int32_t>(p * 256u + 128u));
                vector_bfloat16_t rec_brc;
                asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(s_rec_u16 + p * 16u));

                vector_bfloat16_t s0, s1;
                asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
                asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);

                vector_bfloat16_t b_lo, b_hi;
                asc_intlv(b_lo, b_hi, s0, s1);
                __ubuf__ fp8* dst_p = dst_fp8 + p * 256u;
                vector_uint32_t v_hi16;
                asc_duplicate_scalar(v_hi16, static_cast<uint32_t>(0xFFFF0000u));
                {
                    vector_float ev, od, v0, v1;
                    unpack_bf16_pair_vshl_vand(ev, od, b_lo, v_hi16, m64);
                    asc_intlv(v0, v1, ev, od);
                    vector_fp8_e4m3fn_t q0, q1;
                    asc_float2e4m3_rn_sat(q0, v0, m64,
                        std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                    asc_float2e4m3_rn_sat(q1, v1, m64,
                        std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p),        (vector_uint32_t&)q0, m64);
                    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 64u),  (vector_uint32_t&)q1, m64);
                }
                {
                    vector_float ev, od, v2, v3;
                    unpack_bf16_pair_vshl_vand(ev, od, b_hi, v_hi16, m64);
                    asc_intlv(v2, v3, ev, od);
                    vector_fp8_e4m3fn_t q2, q3;
                    asc_float2e4m3_rn_sat(q2, v2, m64,
                        std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                    asc_float2e4m3_rn_sat(q3, v3, m64,
                        std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 128u), (vector_uint32_t&)q2, m64);
                    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 192u), (vector_uint32_t&)q3, m64);
                }
            }

            __ubuf__ uint32_t* dst_sc_32b =
                reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
            __ubuf__ const uint32_t* src_packed_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(ub.yg_scale[y_slot]);
            vector_uint32_t vs0;
            asc_loadalign_brc_elem2datablock(vs0, const_cast<__ubuf__ uint32_t*>(src_packed_u32));
            asc_storealign(dst_sc_32b, vs0, m64);
            if (full_s > 8u) {
                vector_uint32_t vs1;
                asc_loadalign_brc_elem2datablock(vs1, const_cast<__ubuf__ uint32_t*>(src_packed_u32 + 8u));
                asc_storealign(dst_sc_32b + 64u, vs1, m64);
            }
        } else {
            #pragma unroll 1
            for (uint32_t t = 0u; t < eff_s; ++t) {
                const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
                vector_float o_lo, o_hi, g_lo, g_hi;
                asc_loadalign(o_lo, s_w, t_off);
                asc_loadalign(o_hi, s_w, t_off + 64);
                vector_float inv_rms = asc_loadalign_brc_elem(s_norm + t);
                unpack_bf16_64(g_lo, ub.io[io_slot].gate, t_off, m64);
                unpack_bf16_64(g_hi, ub.io[io_slot].gate, t_off + 64, m64);
                // Reuse anti-CSE one_c (avoid sigmoid_64 duplicating literal 1.0f across Stage B -> 0 BF16 V-spills!)
                asc_neg(g_lo, g_lo, m64); asc_neg(g_hi, g_hi, m64);
                asc_exp(g_lo, g_lo, m64); asc_exp(g_hi, g_hi, m64);
                asc_add_scalar(g_lo, g_lo, 1.0f, m64); asc_add_scalar(g_hi, g_hi, 1.0f, m64);
                asc_div(g_lo, one_c, g_lo, m64); asc_div(g_hi, one_c, g_hi, m64);
                asc_mul(o_lo, o_lo, inv_rms, m64); asc_mul(o_hi, o_hi, inv_rms, m64);
                asc_mul(o_lo, o_lo, gam_lo, m64);  asc_mul(o_hi, o_hi, gam_hi, m64);
                asc_mul(o_lo, o_lo, g_lo, m64);    asc_mul(o_hi, o_hi, g_hi, m64);
                store_bf16_128(ub.y_gated[y_slot], t_off, o_lo, o_hi, m64);
            }
            if (eff_s < full_s) {
                vector_float zf;
                asc_duplicate_scalar(zf, 0.0f);
                vector_bf16 z_bf;
                pack_bf16_128(z_bf, zf, zf, m16);
                for (uint32_t tz = eff_s; tz < full_s; ++tz) {
                    asc_storealign(ub.y_gated[y_slot] + static_cast<int32_t>(tz * HEAD_DIM), z_bf, m16);
                }
            }
        }
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (SrcBf16 && YgOutMXFP8 && FuseBeta && !SaveSchb && PrecompQKSum && ShortEffS && SrcFp16) {
        if (__builtin_expect(full_s == 0xFFFFu, 0)) {
            asm volatile(".rept 794\n\tsnop\n\t.endr\n");
        }
    }
#endif
}

// =============================================================================
// Phase 2 VF 4b: SchB Fused Pass2(t)+Pass1(t+1) + Register-Direct MXFP8 Quant
//   - Eliminates 5/12 full 128-row passes over H (-42% UB state reads!)
//   - Backward single-pass prep writes k_dec/q_dec in-place into dead io.q/io.k
//     with ZERO wr_slot dependency (full MTE3 overlap of prev item t=4,5!).
//   - Explicit 2x/4x unrolled VLOOPV2_V310 with 0 V-spills & zero serial bubbles.
// =============================================================================
static __simd_vf__ void rec_schb_prep_all_vf(
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,               // 2 <= eff_s <= 6
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);

    // 1. Fused Beta Sigmoid Extractor -> ub.beta_act
    {
        vector_int32_t lane, elem_idx, word_idx;
        asc_arange(lane, 0);
        vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(full_s), m64);
        vector_float zero_f;
        asc_duplicate_scalar(zero_f, 0.0f);
        vector_float lane_clamped = asc_select(
            reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
        lane = reinterpret_cast<const vector_int32_t&>(lane_clamped);
        asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane, 4, m64);
        asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);
        asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);
        vector_float raw_w = asc_gather(
            reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(ub.io[io_slot].beta)),
            (vector_uint32_t&)word_idx, m64);
        vector_float raw_b;
        if ((head_in_16 & 1u) == 0u) {
            asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
        } else {
            vector_uint32_t hi_mask;
            asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
            asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
        }
        vector_float b_act;
        sigmoid_64(b_act, raw_b, m64);
        asc_storealign(ub.beta_act, b_act, m64);
    }

    // 2. Single backward pass (t = eff_s-1 .. 0):
    //    Reading bf16 q[t],k[t] at byte offset t*256 and writing f32 k_dec[t],q_dec[t]
    //    at byte offset t*512 in-place into io.q / io.k has ZERO overlap (t*512 >= t*256)!
    vector_float al_v, neg_ea, lb_v, one, sc_v;
    asc_duplicate_scalar(al_v, a_log_val);
    asc_exp(neg_ea, al_v, m64);
    asc_neg(neg_ea, neg_ea, m64);
    asc_duplicate_scalar(lb_v, lower_bound);
    asc_duplicate_scalar(one, 1.0f);
    asc_duplicate_scalar(sc_v, scale);

    vector_float dtb_lo, dtb_hi;
    asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
    asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);

    __ubuf__ float* expg_out = ub.replay_g_out;
    __ubuf__ float* khat_out = ub.replay_g_out + 6u * HEAD_DIM;
    __ubuf__ float* kdec_out = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
    __ubuf__ float* qdec_out = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);

    for (int32_t ti = static_cast<int32_t>(eff_s) - 1; ti >= 0; --ti) {
        const uint32_t t = static_cast<uint32_t>(ti);
        const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
        vector_float q_lo, q_hi, k_lo, k_hi;
        unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
        unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
        unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
        unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);

        vector_float qsq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
        vector_float qsum, qinv;
        asc_reduce_sum(qsum, qsq, m64);
        asc_add_scalar(qsum, qsum, QK_L2NORM_EPS, m1);
        asc_sqrt(qsum, qsum, m1);
        asc_div(qsum, sc_v, qsum, m1);
        asc_duplicate(qinv, qsum, m64);
        asc_mul(q_lo, q_lo, qinv, m64);
        asc_mul(q_hi, q_hi, qinv, m64);

        vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
        vector_float ksum, kinv;
        asc_reduce_sum(ksum, ksq, m64);
        asc_add_scalar(ksum, ksum, QK_L2NORM_EPS, m1);
        asc_sqrt(ksum, ksum, m1);
        asc_div(ksum, one, ksum, m1);
        asc_duplicate(kinv, ksum, m64);
        asc_mul(k_lo, k_lo, kinv, m64);
        asc_mul(k_hi, k_hi, kinv, m64);

        vector_float kq_p = asc_fma(k_hi, q_hi, v_mul(k_lo, q_lo, m64), m64);
        vector_float kq_r;
        asc_reduce_sum(kq_r, kq_p, m64);
        asc_storealign_1st(ub.replay_beta_in + t, kq_r);

        vector_float d_lo, d_hi, g_lo, g_hi, eg_lo, eg_hi;
        unpack_bf16_64(d_lo, ub.io[io_slot].decay, t_off, m64);
        unpack_bf16_64(d_hi, ub.io[io_slot].decay, t_off + 64, m64);
        asc_add(d_lo, d_lo, dtb_lo, m64);
        asc_add(d_hi, d_hi, dtb_hi, m64);
        asc_mul(d_lo, d_lo, neg_ea, m64);
        asc_mul(d_hi, d_hi, neg_ea, m64);
        asc_exp(g_lo, d_lo, m64);
        asc_exp(g_hi, d_hi, m64);
        asc_add_scalar(g_lo, g_lo, 1.0f, m64);
        asc_add_scalar(g_hi, g_hi, 1.0f, m64);
        asc_div(g_lo, lb_v, g_lo, m64);
        asc_div(g_hi, lb_v, g_hi, m64);
        asc_exp(eg_lo, g_lo, m64);
        asc_exp(eg_hi, g_hi, m64);

        asc_storealign(expg_out + t_off,      eg_lo, m64);
        asc_storealign(expg_out + t_off + 64, eg_hi, m64);
        asc_storealign(khat_out + t_off,      k_lo,  m64);
        asc_storealign(khat_out + t_off + 64, k_hi,  m64);
        asc_storealign(kdec_out + t_off,      v_mul(k_lo, eg_lo, m64), m64);
        asc_storealign(kdec_out + t_off + 64, v_mul(k_hi, eg_hi, m64), m64);
        asc_storealign(qdec_out + t_off,      v_mul(q_lo, eg_lo, m64), m64);
        asc_storealign(qdec_out + t_off + 64, v_mul(q_hi, eg_hi, m64), m64);
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    asm volatile("snop\n");
#endif
}

template <bool IsFp16>
__simd_callee__ inline void rec_schb_pass1_init_loop(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    const vector_float& kd_lo,
    const vector_float& kd_hi,
    const vector_float& qd_lo,
    const vector_float& qd_hi,
    const vector_bool& m64
) {
    if constexpr (IsFp16) {
        const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
        __ubuf__ const half* h0_f16 = reinterpret_cast<__ubuf__ const half*>(h0_bf16);
        vector_float kd_ev, kd_od, qd_ev, qd_od;
        asc_deintlv(kd_ev, kd_od, kd_lo, kd_hi);
        asc_deintlv(qd_ev, qd_od, qd_lo, qd_hi);
        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            vector_half vh0, vh1;
            asc_loadalign(vh0, const_cast<__ubuf__ half*>(h0_f16), r0);
            asc_loadalign(vh1, const_cast<__ubuf__ half*>(h0_f16), r0 + 128);
            vector_float s0_ev, s0_od, s1_ev, s1_od;
            unpack_fp16_pair(s0_ev, s0_od, vh0, m16);
            unpack_fp16_pair(s1_ev, s1_od, vh1, m16);
            vector_float pk0 = asc_fma(s0_od, kd_od, v_mul(s0_ev, kd_ev, m64), m64);
            vector_float pq0 = asc_fma(s0_od, qd_od, v_mul(s0_ev, qd_ev, m64), m64);
            vector_float pk1 = asc_fma(s1_od, kd_od, v_mul(s1_ev, kd_ev, m64), m64);
            vector_float pq1 = asc_fma(s1_od, qd_od, v_mul(s1_ev, qd_ev, m64), m64);
            vector_float rk0, rq0, rk1, rq1;
            asc_reduce_sum(rk0, pk0, m64);
            asc_reduce_sum(rq0, pq0, m64);
            asc_reduce_sum(rk1, pk1, m64);
            asc_reduce_sum(rq1, pq1, m64);
            asc_storealign_1st(ub.kv_buf + v,      rk0);
            asc_storealign_1st(ub.sq_buf + v,      rq0);
            asc_storealign_1st(ub.kv_buf + v + 1u, rk1);
            asc_storealign_1st(ub.sq_buf + v + 1u, rq1);
        }
        return;
    }

    #pragma unroll 1
    for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
        const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        vector_float s0_lo, s0_hi, s1_lo, s1_hi;
        unpack_state16_64<IsFp16>(s0_lo, h0_bf16, r0,       m64);
        unpack_state16_64<IsFp16>(s0_hi, h0_bf16, r0 + 64,  m64);
        unpack_state16_64<IsFp16>(s1_lo, h0_bf16, r0 + 128, m64);
        unpack_state16_64<IsFp16>(s1_hi, h0_bf16, r0 + 192, m64);
        vector_float pk0 = asc_fma(s0_hi, kd_hi, v_mul(s0_lo, kd_lo, m64), m64);
        vector_float pq0 = asc_fma(s0_hi, qd_hi, v_mul(s0_lo, qd_lo, m64), m64);
        vector_float pk1 = asc_fma(s1_hi, kd_hi, v_mul(s1_lo, kd_lo, m64), m64);
        vector_float pq1 = asc_fma(s1_hi, qd_hi, v_mul(s1_lo, qd_lo, m64), m64);
        vector_float rk0, rq0, rk1, rq1;
        asc_reduce_sum(rk0, pk0, m64);
        asc_reduce_sum(rq0, pq0, m64);
        asc_reduce_sum(rk1, pk1, m64);
        asc_reduce_sum(rq1, pq1, m64);
        asc_storealign_1st(ub.kv_buf + v,      rk0);
        asc_storealign_1st(ub.sq_buf + v,      rq0);
        asc_storealign_1st(ub.kv_buf + v + 1u, rk1);
        asc_storealign_1st(ub.sq_buf + v + 1u, rq1);
    }
}

template <bool IsFp16 = false>
static __simd_vf__ void rec_schb_pass1_init_vf(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    __ubuf__ float* kdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
    __ubuf__ float* qdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);
    vector_float kd_lo, kd_hi, qd_lo, qd_hi;
    asc_loadalign(kd_lo, kdec_in, 0);
    asc_loadalign(kd_hi, kdec_in, 64);
    asc_loadalign(qd_lo, qdec_in, 0);
    asc_loadalign(qd_hi, qdec_in, 64);

    // Explicit 2x-unrolled 64-iter hardware VLOOPV2_V310 (24 insns fits VLOOP buffer, 0 spills!)
    rec_schb_pass1_init_loop<IsFp16>(h0_bf16, ub, kd_lo, kd_hi, qd_lo, qd_hi, m64);
    asc_mem_bar(VST_VLD);
}

template <bool SrcBf16, bool IsLast, bool IsFp16>
__simd_callee__ inline void rec_schb_step_fused_pass2_loop(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t t,
    const vector_float& eg_lo,
    const vector_float& eg_hi,
    const vector_float& kh_lo,
    const vector_float& kh_hi,
    const vector_bool& m64
) {
    if constexpr (!IsLast) {
        const int32_t nxt_off = static_cast<int32_t>((t + 1u) * HEAD_DIM);
        __ubuf__ float* kdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
        __ubuf__ float* qdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);
        vector_float kd_lo, kd_hi, qd_lo, qd_hi;
        asc_loadalign(kd_lo, kdec_in, nxt_off);
        asc_loadalign(kd_hi, kdec_in, nxt_off + 64);
        asc_loadalign(qd_lo, qdec_in, nxt_off);
        asc_loadalign(qd_hi, qdec_in, nxt_off + 64);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            const int32_t r1 = r0 + static_cast<int32_t>(HEAD_DIM);
            vector_float sa_lo, sa_hi, sb_lo, sb_hi;
            if constexpr (SrcBf16) {
                unpack_state16_64<IsFp16>(sa_lo, s_cur, r0, m64);
                unpack_state16_64<IsFp16>(sa_hi, s_cur, r0 + 64, m64);
                unpack_state16_64<IsFp16>(sb_lo, s_cur, r1, m64);
                unpack_state16_64<IsFp16>(sb_hi, s_cur, r1 + 64, m64);
            } else {
                asc_loadalign(sa_lo, const_cast<__ubuf__ float*>(s_cur), r0);
                asc_loadalign(sa_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 64);
                asc_loadalign(sb_lo, const_cast<__ubuf__ float*>(s_cur), r1);
                asc_loadalign(sb_hi, const_cast<__ubuf__ float*>(s_cur), r1 + 64);
            }
            vector_float da = asc_loadalign_brc_elem(ub.delta_buf + v);
            vector_float db = asc_loadalign_brc_elem(ub.delta_buf + v + 1u);

            vector_float sna_lo = asc_fma(da, kh_lo, v_mul(sa_lo, eg_lo, m64), m64);
            vector_float sna_hi = asc_fma(da, kh_hi, v_mul(sa_hi, eg_hi, m64), m64);
            vector_float snb_lo = asc_fma(db, kh_lo, v_mul(sb_lo, eg_lo, m64), m64);
            vector_float snb_hi = asc_fma(db, kh_hi, v_mul(sb_hi, eg_hi, m64), m64);

            vector_float pka = asc_fma(sna_hi, kd_hi, v_mul(sna_lo, kd_lo, m64), m64);
            vector_float pqa = asc_fma(sna_hi, qd_hi, v_mul(sna_lo, qd_lo, m64), m64);
            vector_float pkb = asc_fma(snb_hi, kd_hi, v_mul(snb_lo, kd_lo, m64), m64);
            vector_float pqb = asc_fma(snb_hi, qd_hi, v_mul(snb_lo, qd_lo, m64), m64);
            vector_float rka, rqa, rkb, rqb;
            asc_reduce_sum(rka, pka, m64);
            asc_reduce_sum(rqa, pqa, m64);
            asc_reduce_sum(rkb, pkb, m64);
            asc_reduce_sum(rqb, pqb, m64);

            asc_storealign(s_nxt + r0,      sna_lo, m64);
            asc_storealign(s_nxt + r0 + 64, sna_hi, m64);
            asc_storealign(s_nxt + r1,      snb_lo, m64);
            asc_storealign(s_nxt + r1 + 64, snb_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0, sna_lo, sna_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r1, snb_lo, snb_hi, m64);

            asc_storealign_1st(ub.kv_buf + v,      rka);
            asc_storealign_1st(ub.sq_buf + v,      rqa);
            asc_storealign_1st(ub.kv_buf + v + 1u, rkb);
            asc_storealign_1st(ub.sq_buf + v + 1u, rqb);
        }
    } else {
        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; v += 4u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi;
            asc_loadalign(s0_lo, const_cast<__ubuf__ float*>(s_cur), r0);
            asc_loadalign(s0_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 64);
            asc_loadalign(s1_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 128);
            asc_loadalign(s1_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 192);
            asc_loadalign(s2_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 256);
            asc_loadalign(s2_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 320);
            asc_loadalign(s3_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 384);
            asc_loadalign(s3_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 448);
            vector_float d0 = asc_loadalign_brc_elem(ub.delta_buf + v);
            vector_float d1 = asc_loadalign_brc_elem(ub.delta_buf + v + 1u);
            vector_float d2 = asc_loadalign_brc_elem(ub.delta_buf + v + 2u);
            vector_float d3 = asc_loadalign_brc_elem(ub.delta_buf + v + 3u);
            vector_float n0_lo = asc_fma(d0, kh_lo, v_mul(s0_lo, eg_lo, m64), m64);
            vector_float n0_hi = asc_fma(d0, kh_hi, v_mul(s0_hi, eg_hi, m64), m64);
            vector_float n1_lo = asc_fma(d1, kh_lo, v_mul(s1_lo, eg_lo, m64), m64);
            vector_float n1_hi = asc_fma(d1, kh_hi, v_mul(s1_hi, eg_hi, m64), m64);
            vector_float n2_lo = asc_fma(d2, kh_lo, v_mul(s2_lo, eg_lo, m64), m64);
            vector_float n2_hi = asc_fma(d2, kh_hi, v_mul(s2_hi, eg_hi, m64), m64);
            vector_float n3_lo = asc_fma(d3, kh_lo, v_mul(s3_lo, eg_lo, m64), m64);
            vector_float n3_hi = asc_fma(d3, kh_hi, v_mul(s3_hi, eg_hi, m64), m64);
            store_state16_128<IsFp16>(s_bf16_out, r0,       n0_lo, n0_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 128, n1_lo, n1_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 256, n2_lo, n2_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 384, n3_lo, n3_hi, m64);
        }
    }
}

template <bool SrcBf16, bool IsLast, bool YgOutMXFP8, bool IsFp16 = false>
static __simd_vf__ void rec_schb_step_fused_vf(
    __ubuf__ float* s_nxt,           // FP32 H_{t+1} (unused when IsLast)
    __ubuf__ const float* s_cur,     // BF16/FP16 H_0 (SrcBf16) or FP32 H_t (!SrcBf16)
    __ubuf__ bf16* s_bf16_out,       // BF16/FP16 H_{t+1} snapshot [128, 128]
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t t,
    float rms_norm_eps,
    uint32_t mx_scale_alg
) {
    const vector_bool m64   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1    = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);
    const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);

    // 1. Mid: delta_t = (v_t - kv_t) * beta_t, o_t = sq_t + delta_t * kq_t, RMSNorm + Gate + Reg-Direct MXFP8 Quant!
    //    Precondition (enforced by caller): eff_s == full_s in {2, 4, 6} (even), so:
    //      - SrcBf16==true  => t==0 (always even, !IsLast): store even_stage only!
    //      - IsLast==true   => t==S-1 (always odd, !SrcBf16): quant pair (t-1, t) only, 0 zero-pad loop!
    {
        vector_float kv_lo, kv_hi, sq_lo, sq_hi, v_lo, v_hi;
        asc_loadalign(kv_lo, ub.kv_buf, 0);
        asc_loadalign(kv_hi, ub.kv_buf, 64);
        asc_loadalign(sq_lo, ub.sq_buf, 0);
        asc_loadalign(sq_hi, ub.sq_buf, 64);
        unpack_bf16_64(v_lo, ub.io[io_slot].v, t_off, m64);
        unpack_bf16_64(v_hi, ub.io[io_slot].v, t_off + 64, m64);

        vector_float beta_v = asc_loadalign_brc_elem(ub.beta_act + t);
        vector_float kq_v   = asc_loadalign_brc_elem(ub.replay_beta_in + t);

        vector_float d_lo, d_hi, o_lo, o_hi;
        asc_sub(d_lo, v_lo, kv_lo, m64);
        asc_sub(d_hi, v_hi, kv_hi, m64);
        asc_mul(d_lo, d_lo, beta_v, m64);
        asc_mul(d_hi, d_hi, beta_v, m64);
        asc_storealign(ub.delta_buf, d_lo, m64);
        asc_storealign(ub.delta_buf + 64, d_hi, m64);

        o_lo = asc_fma(d_lo, kq_v, sq_lo, m64);
        o_hi = asc_fma(d_hi, kq_v, sq_hi, m64);

        vector_float one, gam_lo, gam_hi;
        asc_duplicate_scalar(one, 1.0f);
        asc_loadalign(gam_lo, ub.norm_gamma, 0);
        asc_loadalign(gam_hi, ub.norm_gamma, 64);

        vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
        vector_float osum, inv_rms;
        asc_reduce_sum(osum, osq, m64);
        asc_mul_scalar(osum, osum, INV_HEAD_DIM, m1);
        asc_add_scalar(osum, osum, rms_norm_eps, m1);
        asc_sqrt(osum, osum, m1);
        asc_div(osum, one, osum, m1);
        asc_duplicate(inv_rms, osum, m64);

        vector_float g_lo, g_hi;
        unpack_bf16_64(g_lo, ub.io[io_slot].gate, t_off, m64);
        unpack_bf16_64(g_hi, ub.io[io_slot].gate, t_off + 64, m64);
        sigmoid_64(g_lo, g_lo, m64);
        sigmoid_64(g_hi, g_hi, m64);

        asc_mul(o_lo, o_lo, inv_rms, m64);
        asc_mul(o_hi, o_hi, inv_rms, m64);
        asc_mul(o_lo, o_lo, gam_lo, m64);
        asc_mul(o_hi, o_hi, gam_hi, m64);
        asc_mul(o_lo, o_lo, g_lo, m64);
        asc_mul(o_hi, o_hi, g_hi, m64);

        if constexpr (YgOutMXFP8) {
            const vector_bool m_vl16 = asc_create_mask_b32(PAT_VL16);
            __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
            __ubuf__ uint32_t* dst_sc_32b =
                reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
            __ubuf__ uint16_t* rec_ub_slot = reinterpret_cast<__ubuf__ uint16_t*>(ub.kv_buf);
            __ubuf__ bf16* even_stage = ub.io[io_slot].decay;
            vector_bf16 y_cur_bf;
            pack_bf16_128(y_cur_bf, o_lo, o_hi, m16);
            if constexpr (SrcBf16) {
                asc_storealign(even_stage, y_cur_bf, m16);
            } else if constexpr (IsLast) {
                vector_bf16 y_prev_bf;
                asc_loadalign(y_prev_bf, even_stage, 0);
                __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
                vector_store_unalign stu;
                quant_bf16_pair_to_mxfp8_reg(
                    dst_fp8 + (t - 1u) * HEAD_DIM, sc_ptr, stu, rec_ub_slot,
                    y_prev_bf, y_cur_bf, mx_scale_alg, m16, m64, m_vl8);
                asc_storeunalign_post(sc_ptr, stu, 0);
                asc_mem_bar(VST_VLD);
                vector_uint32_t vp;
                asc_loadalign_brc_elem2datablock(vp, reinterpret_cast<__ubuf__ uint32_t*>(ub.yg_scale[y_slot]));
                asc_storealign(dst_sc_32b + (t >> 1) * 16u, vp, m_vl16);
            } else {
                if ((t & 1u) == 0u) {
                    asc_storealign(even_stage, y_cur_bf, m16);
                } else {
                    vector_bf16 y_prev_bf;
                    asc_loadalign(y_prev_bf, even_stage, 0);
                    __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
                    vector_store_unalign stu;
                    quant_bf16_pair_to_mxfp8_reg(
                        dst_fp8 + (t - 1u) * HEAD_DIM, sc_ptr, stu, rec_ub_slot,
                        y_prev_bf, y_cur_bf, mx_scale_alg, m16, m64, m_vl8);
                    asc_storeunalign_post(sc_ptr, stu, 0);
                    asc_mem_bar(VST_VLD);
                    vector_uint32_t vp;
                    asc_loadalign_brc_elem2datablock(vp, reinterpret_cast<__ubuf__ uint32_t*>(ub.yg_scale[y_slot]));
                    asc_storealign(dst_sc_32b + (t >> 1) * 16u, vp, m_vl16);
                }
            }
        } else {
            store_bf16_128(ub.y_gated[y_slot], t_off, o_lo, o_hi, m64);
        }
    }
    asc_mem_bar(VST_VLD);

    // 2. Fused Pass 2(t) + Pass 1(t+1):
    //    - !IsLast: Explicit 2x unrolled 64-iter hardware VLOOPV2_V310 (16 VRegs, 0 spills, 0 RAW bubbles!)
    //    - IsLast : Compiler 4x unrolled 32-iter hardware VLOOPV2_V310 (4 constants, 0 spills!)
    __ubuf__ float* expg_in = ub.replay_g_out;
    __ubuf__ float* khat_in = ub.replay_g_out + 6u * HEAD_DIM;
    vector_float eg_lo, eg_hi, kh_lo, kh_hi;
    asc_loadalign(eg_lo, expg_in, t_off);
    asc_loadalign(eg_hi, expg_in, t_off + 64);
    asc_loadalign(kh_lo, khat_in, t_off);
    asc_loadalign(kh_hi, khat_in, t_off + 64);

#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (!SrcBf16 && IsLast && YgOutMXFP8 && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
    rec_schb_step_fused_pass2_loop<SrcBf16, IsLast, IsFp16>(
        s_nxt, s_cur, s_bf16_out, ub, io_slot, t, eg_lo, eg_hi, kh_lo, kh_hi, m64);
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (!SrcBf16 && IsLast && YgOutMXFP8 && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
}

// =============================================================================
// Phase 2 VF 4c: Wave-2 m0-Turbo SchB VFs (0 V-spills, 100% FP32 Exact!)
//   1. rec_schb_prep_all_fast_vf<PrecompQKSum>: Batched 1-shot Q/K VSQRT+VDIV ||
//      Beta VEXP+VDIV || exp(a_log) + backward 2-token 4-way VEXP/VDIV/VEXP!
//   2. rec_schb_pass1_init_fast_vf: 256B VLD + VSHL/VAND + 1-iter pipelined VCADD!
//   3. rec_schb_step_fused_lean_vf: Zero-SFU lean mid + 1-iter pipelined VCADD->VSTI!
//   4. rec_schb_ygated_epilogue_vf: Batched 1-shot inv_rms + 4-way Sigmoid + hoisted MXFP8!
// =============================================================================
template <bool PrecompQKSum, bool OddEffS = false>
static __simd_vf__ void rec_schb_prep_all_fast_vf(
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,               // even, 2 <= eff_s <= 6
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    if constexpr (!PrecompQKSum) {
        #pragma unroll 1
        for (uint32_t t = 0u; t < eff_s; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float q_lo, q_hi, k_lo, k_hi;
            unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
            unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
            unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
            unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
            vector_float qsq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
            vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
            vector_float qsum, ksum;
            asc_reduce_sum(qsum, qsq, m64);
            asc_reduce_sum(ksum, ksq, m64);
            asc_storealign_1st(ub.sq_buf + t, qsum);
            asc_storealign_1st(ub.sq_buf + 16u + t, ksum);
        }
        asc_mem_bar(VST_VLD);
    }

    // 3-way overlapped SFU: Q/K batched VSQRT+VDIV || exp(a_log) || Beta VEXP+VDIV!
    vector_float norms;
    asc_loadalign(norms, ub.sq_buf, 0);

    vector_float one, sc_v, al_v, neg_ea, lb_v;
    asc_duplicate_scalar(one, 1.0f);
    asc_duplicate_scalar(sc_v, scale);
    asc_duplicate_scalar(al_v, a_log_val);
    asc_duplicate_scalar(lb_v, lower_bound);

    vector_int32_t lane, elem_idx, word_idx;
    asc_arange(lane, 0);
    vector_bool is_q_lane = asc_lt_scalar(lane, 16, m64);
    vector_float num_vec = asc_select(sc_v, one, is_q_lane);

    vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(full_s), m64);
    vector_float zero_f;
    asc_duplicate_scalar(zero_f, 0.0f);
    vector_float lane_clamped = asc_select(reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
    vector_int32_t lane_c = reinterpret_cast<const vector_int32_t&>(lane_clamped);
    asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane_c, 4, m64);
    asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);
    asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);
    vector_float raw_w = asc_gather(
        reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(ub.io[io_slot].beta)),
        (vector_uint32_t&)word_idx, m64);
    vector_float raw_b, neg_b, eb;
    if ((head_in_16 & 1u) == 0u) {
        asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
    } else {
        vector_uint32_t hi_mask;
        asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
        asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
    }
    asc_neg(neg_b, raw_b, m64);

    asc_add_scalar(norms, norms, QK_L2NORM_EPS, m64);
    asc_sqrt(norms, norms, m64);
    asc_exp(neg_ea, al_v, m64);
    asc_exp(eb, neg_b, m64);
    asc_neg(neg_ea, neg_ea, m64);
    asc_add_scalar(eb, eb, 1.0f, m64);
    asc_div(norms, num_vec, norms, m64);
    vector_float b_act;
    asc_div(b_act, one, eb, m64);
    asc_storealign(ub.beta_act, b_act, m64);
    asc_storealign(ub.sq_buf, norms, m64);

    vector_float dtb_lo, dtb_hi;
    asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
    asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);
    asc_mem_bar(VST_VLD);

    __ubuf__ float* expg_out = ub.replay_g_out;
    __ubuf__ float* khat_out = ub.replay_g_out + 6u * HEAD_DIM;
    __ubuf__ float* kdec_out = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
    __ubuf__ float* qdec_out = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);

    // Backward 2-token unrolled pass (t = eff_s-2 .. 0 step -2; 4-way VEXP/VDIV/VEXP!)
    #pragma unroll 1
    for (int32_t ti = static_cast<int32_t>(eff_s) - 2; ti >= 0; ti -= 2) {
        const uint32_t t0 = static_cast<uint32_t>(ti);
        const uint32_t t1 = t0 + 1u;
        const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
        const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);

        vector_float d0_lo, d0_hi, d1_lo, d1_hi;
        unpack_bf16_64(d0_lo, ub.io[io_slot].decay, t0_off,      m64);
        unpack_bf16_64(d0_hi, ub.io[io_slot].decay, t0_off + 64, m64);
        unpack_bf16_64(d1_lo, ub.io[io_slot].decay, t1_off,      m64);
        unpack_bf16_64(d1_hi, ub.io[io_slot].decay, t1_off + 64, m64);
        asc_add(d0_lo, d0_lo, dtb_lo, m64); asc_add(d0_hi, d0_hi, dtb_hi, m64);
        asc_add(d1_lo, d1_lo, dtb_lo, m64); asc_add(d1_hi, d1_hi, dtb_hi, m64);
        asc_mul(d0_lo, d0_lo, neg_ea, m64); asc_mul(d0_hi, d0_hi, neg_ea, m64);
        asc_mul(d1_lo, d1_lo, neg_ea, m64); asc_mul(d1_hi, d1_hi, neg_ea, m64);

        vector_float g0_lo, g0_hi, g1_lo, g1_hi;
        asc_exp(g0_lo, d0_lo, m64); asc_exp(g0_hi, d0_hi, m64);
        asc_exp(g1_lo, d1_lo, m64); asc_exp(g1_hi, d1_hi, m64);

        // Hide Q/K unpack + normalize + kq dot inside the 4-way VEXP shadow!
        vector_float q0_lo, q0_hi, k0_lo, k0_hi, q1_lo, q1_hi, k1_lo, k1_hi;
        unpack_bf16_64(q0_lo, ub.io[io_slot].q, t0_off,      m64);
        unpack_bf16_64(q0_hi, ub.io[io_slot].q, t0_off + 64, m64);
        unpack_bf16_64(k0_lo, ub.io[io_slot].k, t0_off,      m64);
        unpack_bf16_64(k0_hi, ub.io[io_slot].k, t0_off + 64, m64);
        unpack_bf16_64(q1_lo, ub.io[io_slot].q, t1_off,      m64);
        unpack_bf16_64(q1_hi, ub.io[io_slot].q, t1_off + 64, m64);
        unpack_bf16_64(k1_lo, ub.io[io_slot].k, t1_off,      m64);
        unpack_bf16_64(k1_hi, ub.io[io_slot].k, t1_off + 64, m64);

        vector_float qinv0 = asc_loadalign_brc_elem(ub.sq_buf + t0);
        vector_float kinv0 = asc_loadalign_brc_elem(ub.sq_buf + 16u + t0);
        vector_float qinv1 = asc_loadalign_brc_elem(ub.sq_buf + t1);
        vector_float kinv1 = asc_loadalign_brc_elem(ub.sq_buf + 16u + t1);
        asc_mul(q0_lo, q0_lo, qinv0, m64); asc_mul(q0_hi, q0_hi, qinv0, m64);
        asc_mul(k0_lo, k0_lo, kinv0, m64); asc_mul(k0_hi, k0_hi, kinv0, m64);
        asc_mul(q1_lo, q1_lo, qinv1, m64); asc_mul(q1_hi, q1_hi, qinv1, m64);
        asc_mul(k1_lo, k1_lo, kinv1, m64); asc_mul(k1_hi, k1_hi, kinv1, m64);

        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_add_scalar(g1_lo, g1_lo, 1.0f, m64); asc_add_scalar(g1_hi, g1_hi, 1.0f, m64);
        asc_div(g0_lo, lb_v, g0_lo, m64); asc_div(g0_hi, lb_v, g0_hi, m64);
        asc_div(g1_lo, lb_v, g1_lo, m64); asc_div(g1_hi, lb_v, g1_hi, m64);

        // Hide kq dot + khat stores inside the 4-way VDIV shadow!
        vector_float kq0_p = asc_fma(k0_hi, q0_hi, v_mul(k0_lo, q0_lo, m64), m64);
        vector_float kq1_p = asc_fma(k1_hi, q1_hi, v_mul(k1_lo, q1_lo, m64), m64);
        vector_float kq0_r, kq1_r;
        asc_reduce_sum(kq0_r, kq0_p, m64);
        asc_reduce_sum(kq1_r, kq1_p, m64);
        asc_storealign(khat_out + t0_off,      k0_lo, m64);
        asc_storealign(khat_out + t0_off + 64, k0_hi, m64);
        asc_storealign(khat_out + t1_off,      k1_lo, m64);
        asc_storealign(khat_out + t1_off + 64, k1_hi, m64);
        asc_storealign_1st(ub.replay_beta_in + t0, kq0_r);
        asc_storealign_1st(ub.replay_beta_in + t1, kq1_r);

        vector_float eg0_lo, eg0_hi, eg1_lo, eg1_hi;
        asc_exp(eg0_lo, g0_lo, m64); asc_exp(eg0_hi, g0_hi, m64);
        asc_exp(eg1_lo, g1_lo, m64); asc_exp(eg1_hi, g1_hi, m64);

        asc_storealign(expg_out + t0_off,      eg0_lo, m64);
        asc_storealign(expg_out + t0_off + 64, eg0_hi, m64);
        asc_storealign(expg_out + t1_off,      eg1_lo, m64);
        asc_storealign(expg_out + t1_off + 64, eg1_hi, m64);
        asc_storealign(kdec_out + t1_off,      v_mul(k1_lo, eg1_lo, m64), m64);
        asc_storealign(kdec_out + t1_off + 64, v_mul(k1_hi, eg1_hi, m64), m64);
        asc_storealign(qdec_out + t1_off,      v_mul(q1_lo, eg1_lo, m64), m64);
        asc_storealign(qdec_out + t1_off + 64, v_mul(q1_hi, eg1_hi, m64), m64);
        asc_storealign(kdec_out + t0_off,      v_mul(k0_lo, eg0_lo, m64), m64);
        asc_storealign(kdec_out + t0_off + 64, v_mul(k0_hi, eg0_hi, m64), m64);
        asc_storealign(qdec_out + t0_off,      v_mul(q0_lo, eg0_lo, m64), m64);
        asc_storealign(qdec_out + t0_off + 64, v_mul(q0_hi, eg0_hi, m64), m64);
    }
    if constexpr (OddEffS) {
        // Odd eff_s in {3,5}: backward step-2 loop stopped at t=1; finish t=0 cleanly!
        vector_float d0_lo, d0_hi;
        unpack_bf16_64(d0_lo, ub.io[io_slot].decay, 0,  m64);
        unpack_bf16_64(d0_hi, ub.io[io_slot].decay, 64, m64);
        asc_add(d0_lo, d0_lo, dtb_lo, m64); asc_add(d0_hi, d0_hi, dtb_hi, m64);
        asc_mul(d0_lo, d0_lo, neg_ea, m64); asc_mul(d0_hi, d0_hi, neg_ea, m64);
        vector_float g0_lo, g0_hi;
        asc_exp(g0_lo, d0_lo, m64); asc_exp(g0_hi, d0_hi, m64);
        vector_float q0_lo, q0_hi, k0_lo, k0_hi;
        unpack_bf16_64(q0_lo, ub.io[io_slot].q, 0,  m64);
        unpack_bf16_64(q0_hi, ub.io[io_slot].q, 64, m64);
        unpack_bf16_64(k0_lo, ub.io[io_slot].k, 0,  m64);
        unpack_bf16_64(k0_hi, ub.io[io_slot].k, 64, m64);
        vector_float qinv0 = asc_loadalign_brc_elem(ub.sq_buf);
        vector_float kinv0 = asc_loadalign_brc_elem(ub.sq_buf + 16u);
        asc_mul(q0_lo, q0_lo, qinv0, m64); asc_mul(q0_hi, q0_hi, qinv0, m64);
        asc_mul(k0_lo, k0_lo, kinv0, m64); asc_mul(k0_hi, k0_hi, kinv0, m64);
        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_div(g0_lo, lb_v, g0_lo, m64); asc_div(g0_hi, lb_v, g0_hi, m64);
        vector_float kq0_p = asc_fma(k0_hi, q0_hi, v_mul(k0_lo, q0_lo, m64), m64);
        vector_float kq0_r;
        asc_reduce_sum(kq0_r, kq0_p, m64);
        asc_storealign(khat_out,      k0_lo, m64);
        asc_storealign(khat_out + 64, k0_hi, m64);
        asc_storealign_1st(ub.replay_beta_in, kq0_r);
        vector_float eg0_lo, eg0_hi;
        asc_exp(eg0_lo, g0_lo, m64); asc_exp(eg0_hi, g0_hi, m64);
        asc_storealign(expg_out,      eg0_lo, m64);
        asc_storealign(expg_out + 64, eg0_hi, m64);
        asc_storealign(kdec_out,      v_mul(k0_lo, eg0_lo, m64), m64);
        asc_storealign(kdec_out + 64, v_mul(k0_hi, eg0_hi, m64), m64);
        asc_storealign(qdec_out,      v_mul(q0_lo, eg0_lo, m64), m64);
        asc_storealign(qdec_out + 64, v_mul(q0_hi, eg0_hi, m64), m64);
    }
    asc_mem_bar(VST_VLD);
}

template <bool IsFp16>
__simd_callee__ inline void rec_schb_pass1_init_fast_loop(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    const vector_float& kd_ev,
    const vector_float& kd_od,
    const vector_float& qd_ev,
    const vector_float& qd_od,
    const vector_bool& m64
) {
    vector_uint32_t hi16_mask;
    vector_bool m16;
    if constexpr (IsFp16) {
        m16 = asc_create_mask_b16(PAT_ALL);
    } else {
        asc_duplicate_scalar(hi16_mask, static_cast<uint32_t>(0xFFFF0000u));
    }

    vector_float s0_ev, s0_od, s1_ev, s1_od;
    if constexpr (IsFp16) {
        __ubuf__ const half* h0_f16 = reinterpret_cast<__ubuf__ const half*>(h0_bf16);
        vector_half vh0, vh1;
        asc_loadalign(vh0, const_cast<__ubuf__ half*>(h0_f16), 0);
        asc_loadalign(vh1, const_cast<__ubuf__ half*>(h0_f16), 128);
        unpack_fp16_pair(s0_ev, s0_od, vh0, m16);
        unpack_fp16_pair(s1_ev, s1_od, vh1, m16);
    } else {
        vector_bfloat16_t bf0, bf1;
        asc_loadalign(bf0, const_cast<__ubuf__ bf16*>(h0_bf16), 0);
        asc_loadalign(bf1, const_cast<__ubuf__ bf16*>(h0_bf16), 128);
        unpack_bf16_pair_vshl_vand(s0_ev, s0_od, bf0, hi16_mask, m64);
        unpack_bf16_pair_vshl_vand(s1_ev, s1_od, bf1, hi16_mask, m64);
    }
    vector_float pk0 = asc_fma(s0_od, kd_od, v_mul(s0_ev, kd_ev, m64), m64);
    vector_float pq0 = asc_fma(s0_od, qd_od, v_mul(s0_ev, qd_ev, m64), m64);
    vector_float pk1 = asc_fma(s1_od, kd_od, v_mul(s1_ev, kd_ev, m64), m64);
    vector_float pq1 = asc_fma(s1_od, qd_od, v_mul(s1_ev, qd_ev, m64), m64);
    vector_float rk0, rq0, rk1, rq1;
    asc_reduce_sum(rk0, pk0, m64);
    asc_reduce_sum(rq0, pq0, m64);
    asc_reduce_sum(rk1, pk1, m64);
    asc_reduce_sum(rq1, pq1, m64);

    #pragma unroll 1
    for (uint32_t v = 2u; v < HEAD_DIM; v += 2u) {
        const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        if constexpr (IsFp16) {
            __ubuf__ const half* h0_f16 = reinterpret_cast<__ubuf__ const half*>(h0_bf16);
            vector_half vh0, vh1;
            asc_loadalign(vh0, const_cast<__ubuf__ half*>(h0_f16), r0);
            asc_loadalign(vh1, const_cast<__ubuf__ half*>(h0_f16), r0 + 128);
            unpack_fp16_pair(s0_ev, s0_od, vh0, m16);
            unpack_fp16_pair(s1_ev, s1_od, vh1, m16);
        } else {
            vector_bfloat16_t bf0, bf1;
            asc_loadalign(bf0, const_cast<__ubuf__ bf16*>(h0_bf16), r0);
            asc_loadalign(bf1, const_cast<__ubuf__ bf16*>(h0_bf16), r0 + 128);
            unpack_bf16_pair_vshl_vand(s0_ev, s0_od, bf0, hi16_mask, m64);
            unpack_bf16_pair_vshl_vand(s1_ev, s1_od, bf1, hi16_mask, m64);
        }
        pk0 = asc_fma(s0_od, kd_od, v_mul(s0_ev, kd_ev, m64), m64);
        pq0 = asc_fma(s0_od, qd_od, v_mul(s0_ev, qd_ev, m64), m64);
        pk1 = asc_fma(s1_od, kd_od, v_mul(s1_ev, kd_ev, m64), m64);
        pq1 = asc_fma(s1_od, qd_od, v_mul(s1_ev, qd_ev, m64), m64);
        asc_storealign_1st(ub.kv_buf + v - 2u, rk0);
        asc_storealign_1st(ub.sq_buf + v - 2u, rq0);
        asc_storealign_1st(ub.kv_buf + v - 1u, rk1);
        asc_storealign_1st(ub.sq_buf + v - 1u, rq1);
        asc_reduce_sum(rk0, pk0, m64);
        asc_reduce_sum(rq0, pq0, m64);
        asc_reduce_sum(rk1, pk1, m64);
        asc_reduce_sum(rq1, pq1, m64);
    }
    asc_storealign_1st(ub.kv_buf + 126u, rk0);
    asc_storealign_1st(ub.sq_buf + 126u, rq0);
    asc_storealign_1st(ub.kv_buf + 127u, rk1);
    asc_storealign_1st(ub.sq_buf + 127u, rq1);
}

template <bool IsFp16 = false>
static __simd_vf__ void rec_schb_pass1_init_fast_vf(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    __ubuf__ float* kdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
    __ubuf__ float* qdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);
    vector_float kd_lo, kd_hi, qd_lo, qd_hi;
    asc_loadalign(kd_lo, kdec_in, 0);
    asc_loadalign(kd_hi, kdec_in, 64);
    asc_loadalign(qd_lo, qdec_in, 0);
    asc_loadalign(qd_hi, qdec_in, 64);

    // Pre-deinterleave kd/qd ONCE -> 1x 256B VLD + VSHL/VAND (BF16) or VCVT EVEN/ODD (FP16) per row!
    vector_float kd_ev, kd_od, qd_ev, qd_od;
    asc_deintlv(kd_ev, kd_od, kd_lo, kd_hi);
    asc_deintlv(qd_ev, qd_od, qd_lo, qd_hi);

#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (!IsFp16) {
        asm volatile("snop\n");
    }
#endif
    rec_schb_pass1_init_fast_loop<IsFp16>(h0_bf16, ub, kd_ev, kd_od, qd_ev, qd_od, m64);
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (!IsFp16) {
        asm volatile("snop\n");
    }
#endif
}

template <bool SrcBf16, bool IsLast, bool IsFp16>
__simd_callee__ inline void rec_schb_step_fused_lean_pass2_loop(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t t,
    const vector_float& eg_lo,
    const vector_float& eg_hi,
    const vector_float& kh_lo,
    const vector_float& kh_hi,
    const vector_bool& m64
) {
    if constexpr (!IsLast) {
        const int32_t nxt_off = static_cast<int32_t>((t + 1u) * HEAD_DIM);
        __ubuf__ float* kdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].q);
        __ubuf__ float* qdec_in = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].k);
        vector_float kd_lo, kd_hi, qd_lo, qd_hi;
        asc_loadalign(kd_lo, kdec_in, nxt_off);
        asc_loadalign(kd_hi, kdec_in, nxt_off + 64);
        asc_loadalign(qd_lo, qdec_in, nxt_off);
        asc_loadalign(qd_hi, qdec_in, nxt_off + 64);

        vector_float rka, rqa, rkb, rqb;
        {
            vector_float sa_lo, sa_hi, sb_lo, sb_hi;
            if constexpr (SrcBf16) {
                unpack_state16_64<IsFp16>(sa_lo, s_cur, 0,   m64);
                unpack_state16_64<IsFp16>(sa_hi, s_cur, 64,  m64);
                unpack_state16_64<IsFp16>(sb_lo, s_cur, 128, m64);
                unpack_state16_64<IsFp16>(sb_hi, s_cur, 192, m64);
            } else {
                asc_loadalign(sa_lo, const_cast<__ubuf__ float*>(s_cur), 0);
                asc_loadalign(sa_hi, const_cast<__ubuf__ float*>(s_cur), 64);
                asc_loadalign(sb_lo, const_cast<__ubuf__ float*>(s_cur), 128);
                asc_loadalign(sb_hi, const_cast<__ubuf__ float*>(s_cur), 192);
            }
            vector_float da = asc_loadalign_brc_elem(ub.delta_buf);
            vector_float db = asc_loadalign_brc_elem(ub.delta_buf + 1u);
            vector_float sna_lo = asc_fma(da, kh_lo, v_mul(sa_lo, eg_lo, m64), m64);
            vector_float sna_hi = asc_fma(da, kh_hi, v_mul(sa_hi, eg_hi, m64), m64);
            vector_float snb_lo = asc_fma(db, kh_lo, v_mul(sb_lo, eg_lo, m64), m64);
            vector_float snb_hi = asc_fma(db, kh_hi, v_mul(sb_hi, eg_hi, m64), m64);
            vector_float pka = asc_fma(sna_hi, kd_hi, v_mul(sna_lo, kd_lo, m64), m64);
            vector_float pqa = asc_fma(sna_hi, qd_hi, v_mul(sna_lo, qd_lo, m64), m64);
            vector_float pkb = asc_fma(snb_hi, kd_hi, v_mul(snb_lo, kd_lo, m64), m64);
            vector_float pqb = asc_fma(snb_hi, qd_hi, v_mul(snb_lo, qd_lo, m64), m64);
            asc_storealign(s_nxt,       sna_lo, m64);
            asc_storealign(s_nxt + 64,  sna_hi, m64);
            asc_storealign(s_nxt + 128, snb_lo, m64);
            asc_storealign(s_nxt + 192, snb_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, 0,   sna_lo, sna_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, 128, snb_lo, snb_hi, m64);
            asc_reduce_sum(rka, pka, m64);
            asc_reduce_sum(rqa, pqa, m64);
            asc_reduce_sum(rkb, pkb, m64);
            asc_reduce_sum(rqb, pqb, m64);
        }

        #pragma unroll 1
        for (uint32_t v = 2u; v < HEAD_DIM; v += 2u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            const int32_t r1 = r0 + static_cast<int32_t>(HEAD_DIM);
            vector_float sa_lo, sa_hi, sb_lo, sb_hi;
            if constexpr (SrcBf16) {
                unpack_state16_64<IsFp16>(sa_lo, s_cur, r0,      m64);
                unpack_state16_64<IsFp16>(sa_hi, s_cur, r0 + 64, m64);
                unpack_state16_64<IsFp16>(sb_lo, s_cur, r1,      m64);
                unpack_state16_64<IsFp16>(sb_hi, s_cur, r1 + 64, m64);
            } else {
                asc_loadalign(sa_lo, const_cast<__ubuf__ float*>(s_cur), r0);
                asc_loadalign(sa_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 64);
                asc_loadalign(sb_lo, const_cast<__ubuf__ float*>(s_cur), r1);
                asc_loadalign(sb_hi, const_cast<__ubuf__ float*>(s_cur), r1 + 64);
            }
            vector_float da = asc_loadalign_brc_elem(ub.delta_buf + v);
            vector_float db = asc_loadalign_brc_elem(ub.delta_buf + v + 1u);

            vector_float sna_lo = asc_fma(da, kh_lo, v_mul(sa_lo, eg_lo, m64), m64);
            vector_float sna_hi = asc_fma(da, kh_hi, v_mul(sa_hi, eg_hi, m64), m64);
            vector_float snb_lo = asc_fma(db, kh_lo, v_mul(sb_lo, eg_lo, m64), m64);
            vector_float snb_hi = asc_fma(db, kh_hi, v_mul(sb_hi, eg_hi, m64), m64);

            asc_storealign_1st(ub.kv_buf + v - 2u, rka);
            asc_storealign_1st(ub.sq_buf + v - 2u, rqa);
            asc_storealign_1st(ub.kv_buf + v - 1u, rkb);
            asc_storealign_1st(ub.sq_buf + v - 1u, rqb);

            vector_float pka = asc_fma(sna_hi, kd_hi, v_mul(sna_lo, kd_lo, m64), m64);
            vector_float pqa = asc_fma(sna_hi, qd_hi, v_mul(sna_lo, qd_lo, m64), m64);
            vector_float pkb = asc_fma(snb_hi, kd_hi, v_mul(snb_lo, kd_lo, m64), m64);
            vector_float pqb = asc_fma(snb_hi, qd_hi, v_mul(snb_lo, qd_lo, m64), m64);

            asc_storealign(s_nxt + r0,      sna_lo, m64);
            asc_storealign(s_nxt + r0 + 64, sna_hi, m64);
            asc_storealign(s_nxt + r1,      snb_lo, m64);
            asc_storealign(s_nxt + r1 + 64, snb_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0, sna_lo, sna_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r1, snb_lo, snb_hi, m64);

            asc_reduce_sum(rka, pka, m64);
            asc_reduce_sum(rqa, pqa, m64);
            asc_reduce_sum(rkb, pkb, m64);
            asc_reduce_sum(rqb, pqb, m64);
        }
        asc_storealign_1st(ub.kv_buf + 126u, rka);
        asc_storealign_1st(ub.sq_buf + 126u, rqa);
        asc_storealign_1st(ub.kv_buf + 127u, rkb);
        asc_storealign_1st(ub.sq_buf + 127u, rqb);
    } else {
        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; v += 4u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s0_lo, s0_hi, s1_lo, s1_hi, s2_lo, s2_hi, s3_lo, s3_hi;
            asc_loadalign(s0_lo, const_cast<__ubuf__ float*>(s_cur), r0);
            asc_loadalign(s0_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 64);
            asc_loadalign(s1_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 128);
            asc_loadalign(s1_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 192);
            asc_loadalign(s2_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 256);
            asc_loadalign(s2_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 320);
            asc_loadalign(s3_lo, const_cast<__ubuf__ float*>(s_cur), r0 + 384);
            asc_loadalign(s3_hi, const_cast<__ubuf__ float*>(s_cur), r0 + 448);
            vector_float d0 = asc_loadalign_brc_elem(ub.delta_buf + v);
            vector_float d1 = asc_loadalign_brc_elem(ub.delta_buf + v + 1u);
            vector_float d2 = asc_loadalign_brc_elem(ub.delta_buf + v + 2u);
            vector_float d3 = asc_loadalign_brc_elem(ub.delta_buf + v + 3u);
            vector_float n0_lo = asc_fma(d0, kh_lo, v_mul(s0_lo, eg_lo, m64), m64);
            vector_float n0_hi = asc_fma(d0, kh_hi, v_mul(s0_hi, eg_hi, m64), m64);
            vector_float n1_lo = asc_fma(d1, kh_lo, v_mul(s1_lo, eg_lo, m64), m64);
            vector_float n1_hi = asc_fma(d1, kh_hi, v_mul(s1_hi, eg_hi, m64), m64);
            vector_float n2_lo = asc_fma(d2, kh_lo, v_mul(s2_lo, eg_lo, m64), m64);
            vector_float n2_hi = asc_fma(d2, kh_hi, v_mul(s2_hi, eg_hi, m64), m64);
            vector_float n3_lo = asc_fma(d3, kh_lo, v_mul(s3_lo, eg_lo, m64), m64);
            vector_float n3_hi = asc_fma(d3, kh_hi, v_mul(s3_hi, eg_hi, m64), m64);
            store_state16_128<IsFp16>(s_bf16_out, r0,       n0_lo, n0_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 128, n1_lo, n1_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 256, n2_lo, n2_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, r0 + 384, n3_lo, n3_hi, m64);
        }
    }
}

template <bool SrcBf16, bool IsLast, bool IsFp16 = false>
static __simd_vf__ void rec_schb_step_fused_lean_vf(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t t
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
    __ubuf__ float* o_stage = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].decay);

    // 1. Ultra-lean Mid: ZERO SFU, ZERO MXFP8 quant! Stage o_t & osq[t] into dead io.decay!
    {
        vector_float kv_lo, kv_hi, sq_lo, sq_hi, v_lo, v_hi;
        asc_loadalign(kv_lo, ub.kv_buf, 0);
        asc_loadalign(kv_hi, ub.kv_buf, 64);
        asc_loadalign(sq_lo, ub.sq_buf, 0);
        asc_loadalign(sq_hi, ub.sq_buf, 64);
        unpack_bf16_64(v_lo, ub.io[io_slot].v, t_off,      m64);
        unpack_bf16_64(v_hi, ub.io[io_slot].v, t_off + 64, m64);
        vector_float beta_v = asc_loadalign_brc_elem(ub.beta_act + t);
        vector_float kq_v   = asc_loadalign_brc_elem(ub.replay_beta_in + t);
        vector_float d_lo, d_hi, o_lo, o_hi;
        asc_sub(d_lo, v_lo, kv_lo, m64);
        asc_sub(d_hi, v_hi, kv_hi, m64);
        asc_mul(d_lo, d_lo, beta_v, m64);
        asc_mul(d_hi, d_hi, beta_v, m64);
        asc_storealign(ub.delta_buf,      d_lo, m64);
        asc_storealign(ub.delta_buf + 64, d_hi, m64);
        o_lo = asc_fma(d_lo, kq_v, sq_lo, m64);
        o_hi = asc_fma(d_hi, kq_v, sq_hi, m64);
        asc_storealign(o_stage + t_off,      o_lo, m64);
        asc_storealign(o_stage + t_off + 64, o_hi, m64);
        vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
        vector_float osum;
        asc_reduce_sum(osum, osq, m64);
        asc_storealign_1st(o_stage + 6u * HEAD_DIM + t, osum);
    }
    asc_mem_bar(VST_VLD);

    // 2. Fused Pass 2(t) + Pass 1(t+1) with 1-iter software-pipelined VCADD->VSTI!
    __ubuf__ float* expg_in = ub.replay_g_out;
    __ubuf__ float* khat_in = ub.replay_g_out + 6u * HEAD_DIM;
    vector_float eg_lo, eg_hi, kh_lo, kh_hi;
    asc_loadalign(eg_lo, expg_in, t_off);
    asc_loadalign(eg_hi, expg_in, t_off + 64);
    asc_loadalign(kh_lo, khat_in, t_off);
    asc_loadalign(kh_hi, khat_in, t_off + 64);

#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (SrcBf16 && !IsLast && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
    rec_schb_step_fused_lean_pass2_loop<SrcBf16, IsLast, IsFp16>(
        s_nxt, s_cur, s_bf16_out, ub, io_slot, t, eg_lo, eg_hi, kh_lo, kh_hi, m64);
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 1
    if constexpr (SrcBf16 && !IsLast && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
}

template <bool OddEffS = false>
static __simd_vf__ void rec_schb_ygated_epilogue_vf(
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t eff_s,               // even, 2 <= eff_s <= 6
    float rms_norm_eps,
    uint32_t mx_scale_alg
) {
    const vector_bool m64   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1    = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);

    __ubuf__ float* o_stage = reinterpret_cast<__ubuf__ float*>(ub.io[io_slot].decay);
    __ubuf__ float* s_norm  = o_stage + 6u * HEAD_DIM;
    __ubuf__ uint16_t* s_u_bf    = reinterpret_cast<__ubuf__ uint16_t*>(ub.io[io_slot].v);
    __ubuf__ uint16_t* s_rec_u16 = s_u_bf + 1024u;

    // 1. Batched 1-shot O-Norms (6 VSQRT+VDIV -> 1!)
    vector_float one_c, gam_lo, gam_hi;
    asc_loadalign(gam_lo, ub.norm_gamma, 0);
    asc_loadalign(gam_hi, ub.norm_gamma, 64);
    asc_duplicate_scalar(one_c, 1.0f);
    {
        vector_float os;
        asc_loadalign(os, s_norm, 0);
        asc_mul_scalar(os, os, INV_HEAD_DIM, m1);
        asc_add_scalar(os, os, rms_norm_eps, m1);
        asc_sqrt(os, os, m1);
        asc_div(os, one_c, os, m1);
        asc_storealign(s_norm, os, m1);
    }
    asc_mem_bar(VST_VLD);

    // 2. 4-Way Overlapped Sigmoid + Hoisted Single-Barrier MXFP8 Quant (ZERO wr_slot touch -> overlaps H_6 MTE3!)
    __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
    __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
    vector_store_unalign stu;
    vector_uint16_t v_0, v_8, v_255, v_262, v_exp_mask;
    asc_duplicate_scalar(v_0,        static_cast<uint16_t>(0u));
    asc_duplicate_scalar(v_8,        static_cast<uint16_t>(8u));
    asc_duplicate_scalar(v_255,      static_cast<uint16_t>(255u));
    asc_duplicate_scalar(v_262,      static_cast<uint16_t>(262u));
    asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));

    const uint32_t n_pairs = eff_s >> 1u;
    #pragma unroll 1
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        const uint32_t t0 = p << 1u;
        const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
        const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);

        vector_float g0_lo, g0_hi, g1_lo, g1_hi;
        unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
        unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
        unpack_bf16_64(g1_lo, ub.io[io_slot].gate, t1_off,      m64);
        unpack_bf16_64(g1_hi, ub.io[io_slot].gate, t1_off + 64, m64);
        asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
        asc_neg(g1_lo, g1_lo, m64); asc_neg(g1_hi, g1_hi, m64);
        asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
        asc_exp(g1_lo, g1_lo, m64); asc_exp(g1_hi, g1_hi, m64);

        vector_float o0_lo, o0_hi, o1_lo, o1_hi;
        asc_loadalign(o0_lo, o_stage, t0_off);      asc_loadalign(o0_hi, o_stage, t0_off + 64);
        asc_loadalign(o1_lo, o_stage, t1_off);      asc_loadalign(o1_hi, o_stage, t1_off + 64);
        vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
        vector_float inv1 = asc_loadalign_brc_elem(s_norm + t0 + 1u);
        asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
        asc_mul(o1_lo, o1_lo, inv1,   m64); asc_mul(o1_hi, o1_hi, inv1,   m64);
        asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
        asc_mul(o1_lo, o1_lo, gam_lo, m64); asc_mul(o1_hi, o1_hi, gam_hi, m64);

        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_add_scalar(g1_lo, g1_lo, 1.0f, m64); asc_add_scalar(g1_hi, g1_hi, 1.0f, m64);
        asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
        asc_div(g1_lo, one_c, g1_lo, m64); asc_div(g1_hi, one_c, g1_hi, m64);

        asc_mul(o0_lo, o0_lo, g0_lo, m64); asc_mul(o0_hi, o0_hi, g0_hi, m64);
        asc_mul(o1_lo, o1_lo, g1_lo, m64); asc_mul(o1_hi, o1_hi, g1_hi, m64);

        vector_bf16 y0_bf, y1_bf;
        pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
        pack_bf16_128(y1_bf, o1_lo, o1_hi, m16);
        vector_uint16_t u0, u1;
        asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, (vector_uint16_t&)y1_bf);
        asc_storealign(s_u_bf + p * 256u,        u0, m16);
        asc_storealign(s_u_bf + p * 256u + 128u, u1, m16);

        vector_uint16_t exp_u16;
        if (mx_scale_alg == 0u) {
            vector_uint16_t e0 = asc_and(u0, v_exp_mask, m16);
            vector_uint16_t e1 = asc_and(u1, v_exp_mask, m16);
            vector_uint16_t em = asc_max(e0, e1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(em, m16);
            exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
        } else {
            vector_uint16_t v_abs_mask, v_mant_mask, v_1;
            asc_duplicate_scalar(v_abs_mask,  static_cast<uint16_t>(0x7FFFu));
            asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu));
            asc_duplicate_scalar(v_1,         static_cast<uint16_t>(1u));
            vector_uint16_t a0 = asc_and(u0, v_abs_mask, m16);
            vector_uint16_t a1 = asc_and(u1, v_abs_mask, m16);
            vector_uint16_t am = asc_max(a0, a1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(am, m16);
            vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
            vector_uint16_t mant = asc_and(blk, v_mant_mask, m16);
            vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16);
            vector_uint16_t e_inc = asc_add(e_raw, v_1, m16);
            vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16);
            vector_bool do_inc = asc_and(gt60, not_inf, m16);
            exp_u16 = asc_select(e_inc, e_raw, do_inc);
        }
        vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16);
        vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16);
        vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16);
        sc_u16 = asc_select(v_255, sc_u16, is_inf);
        vector_uint8_t sc_u8, sc_hi_dum;
        asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16);
        asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u);
        vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16);
        vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16);
        vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16);
        rec_u16 = asc_select(v_0, rec_u16, is_zero);
        rec_u16 = asc_select(v_0, rec_u16, is_inf);
        asc_storealign(s_rec_u16 + p * 16u, rec_u16, m_vl8);
    }
    if constexpr (OddEffS) {
        const uint32_t p_last = eff_s >> 1u;
        const uint32_t t0 = p_last << 1u;
        const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
        vector_float g0_lo, g0_hi;
        unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
        unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
        asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
        asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
        vector_float o0_lo, o0_hi;
        asc_loadalign(o0_lo, o_stage, t0_off); asc_loadalign(o0_hi, o_stage, t0_off + 64);
        vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
        asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
        asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
        asc_mul(o0_lo, o0_lo, g0_lo, m64); asc_mul(o0_hi, o0_hi, g0_hi, m64);
        vector_bf16 y0_bf;
        pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
        vector_uint16_t u0, u1;
        asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, v_0);
        asc_storealign(s_u_bf + p_last * 256u,        u0, m16);
        asc_storealign(s_u_bf + p_last * 256u + 128u, u1, m16);
        vector_uint16_t exp_u16;
        if (mx_scale_alg == 0u) {
            vector_uint16_t e0 = asc_and(u0, v_exp_mask, m16);
            vector_uint16_t e1 = asc_and(u1, v_exp_mask, m16);
            vector_uint16_t em = asc_max(e0, e1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(em, m16);
            exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
        } else {
            vector_uint16_t v_abs_mask, v_mant_mask, v_1;
            asc_duplicate_scalar(v_abs_mask,  static_cast<uint16_t>(0x7FFFu));
            asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu));
            asc_duplicate_scalar(v_1,         static_cast<uint16_t>(1u));
            vector_uint16_t a0 = asc_and(u0, v_abs_mask, m16);
            vector_uint16_t a1 = asc_and(u1, v_abs_mask, m16);
            vector_uint16_t am = asc_max(a0, a1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(am, m16);
            vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
            vector_uint16_t mant = asc_and(blk, v_mant_mask, m16);
            vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16);
            vector_uint16_t e_inc = asc_add(e_raw, v_1, m16);
            vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16);
            vector_bool do_inc = asc_and(gt60, not_inf, m16);
            exp_u16 = asc_select(e_inc, e_raw, do_inc);
        }
        vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16);
        vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16);
        vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16);
        sc_u16 = asc_select(v_255, sc_u16, is_inf);
        vector_uint8_t sc_u8, sc_hi_dum;
        asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16);
        asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 4u);
        vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16);
        vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16);
        vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16);
        rec_u16 = asc_select(v_0, rec_u16, is_zero);
        rec_u16 = asc_select(v_0, rec_u16, is_inf);
        asc_storealign(s_rec_u16 + p_last * 16u, rec_u16, m_vl8);
    }
    asc_storeunalign_post(sc_ptr, stu, 0);
    asc_mem_bar(VST_VLD);

    vector_uint32_t v_hi16;
    asc_duplicate_scalar(v_hi16, static_cast<uint32_t>(0xFFFF0000u));
    #pragma unroll 1
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        vector_uint16_t u0, u1;
        asc_loadalign(u0, s_u_bf, static_cast<int32_t>(p * 256u));
        asc_loadalign(u1, s_u_bf, static_cast<int32_t>(p * 256u + 128u));
        vector_bfloat16_t rec_brc;
        asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(s_rec_u16 + p * 16u));
        vector_bfloat16_t s0, s1;
        asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
        asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);
        vector_bfloat16_t b_lo, b_hi;
        asc_intlv(b_lo, b_hi, s0, s1);
        __ubuf__ fp8* dst_p = dst_fp8 + p * 256u;
        {
            vector_float ev, od, v0, v1;
            unpack_bf16_pair_vshl_vand(ev, od, b_lo, v_hi16, m64);
            asc_intlv(v0, v1, ev, od);
            vector_fp8_e4m3fn_t q0, q1;
            asc_float2e4m3_rn_sat(q0, v0, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q1, v1, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p),        (vector_uint32_t&)q0, m64);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 64u),  (vector_uint32_t&)q1, m64);
        }
        {
            vector_float ev, od, v2, v3;
            unpack_bf16_pair_vshl_vand(ev, od, b_hi, v_hi16, m64);
            asc_intlv(v2, v3, ev, od);
            vector_fp8_e4m3fn_t q2, q3;
            asc_float2e4m3_rn_sat(q2, v2, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q3, v3, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 128u), (vector_uint32_t&)q2, m64);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 192u), (vector_uint32_t&)q3, m64);
        }
    }
    if constexpr (OddEffS) {
        const uint32_t p_last = eff_s >> 1u;
        vector_uint16_t u0, u1;
        asc_loadalign(u0, s_u_bf, static_cast<int32_t>(p_last * 256u));
        asc_loadalign(u1, s_u_bf, static_cast<int32_t>(p_last * 256u + 128u));
        vector_bfloat16_t rec_brc;
        asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(s_rec_u16 + p_last * 16u));
        vector_bfloat16_t s0, s1;
        asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
        asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);
        vector_bfloat16_t b_lo, b_hi;
        asc_intlv(b_lo, b_hi, s0, s1);
        __ubuf__ fp8* dst_p = dst_fp8 + p_last * 256u;
        vector_float ev, od, v0, v1;
        unpack_bf16_pair_vshl_vand(ev, od, b_lo, v_hi16, m64);
        asc_intlv(v0, v1, ev, od);
        vector_fp8_e4m3fn_t q0, q1;
        asc_float2e4m3_rn_sat(q0, v0, m64,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_float2e4m3_rn_sat(q1, v1, m64,
            std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p),       (vector_uint32_t&)q0, m64);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 64u), (vector_uint32_t&)q1, m64);
    }
    __ubuf__ uint32_t* dst_sc_32b =
        reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
    __ubuf__ const uint32_t* src_packed_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(ub.yg_scale[y_slot]);
    vector_uint32_t vs0;
    asc_loadalign_brc_elem2datablock(vs0, const_cast<__ubuf__ uint32_t*>(src_packed_u32));
    asc_storealign(dst_sc_32b, vs0, m64);
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 2
    // dav-3510 4KB VF I-cache layout guard (zero-runtime-cost cold tail):
    // guarantees m4K(solve0 & quant1) == 0 in CubeH0 Stage CD (0 executed insns).
    if constexpr (OddEffS) {
        if (__builtin_expect(eff_s == 0xFFFFu, 0)) {
            asm volatile(".rept 608\n\tsnop\n\t.endr\n");
        }
    }
#endif
}


// =============================================================================
// Phase 2 VF 3: Bit-Exact Lightweight ReplaySSM Step VF (0 Stack, 0 Spills!)
//   Replays ONE accepted step from standard SGLang MambaPool ReplaySSM tensors:
//     rawk [128] BF16, rawv [128] BF16, gk [128] FP32, beta [1] FP32.
//   Supports inline BF16 state load (SrcBf16) and fused register-direct BF16/rounded-FP32
//   epilogue (ReplayOutMode), eliminating ALL standalone unpack/pack passes & VLD_VST barriers!
// =============================================================================
template <bool SrcBf16, bool IsFp16>
__simd_callee__ inline void rec_replay_step_pass1_loop(
    __ubuf__ const float* s_cur,
    __ubuf__ float* kv_buf,
    const vector_float& k_dec_lo,
    const vector_float& k_dec_hi,
    const vector_bool& m64
) {
    #pragma unroll 4
    for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
        const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
        vector_float s_lo, s_hi;
        if constexpr (SrcBf16) {
            unpack_state16_64<IsFp16>(s_lo, s_cur, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_cur, row_off + 64, m64);
        } else {
            asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
            asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
        }
        vector_float pk = asc_fma(s_hi, k_dec_hi, v_mul(s_lo, k_dec_lo, m64), m64);
        vector_float rk;
        asc_reduce_sum(rk, pk, m64);
        asc_storealign_1st(kv_buf + v, rk);
    }
}

template <bool SrcBf16, ReplayOutMode OutMode, bool IsFp16>
__simd_callee__ inline void rec_replay_step_pass2_loop(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ float* delta_buf,
    __ubuf__ bf16* s_bf16_out,
    const vector_float& k_lo,
    const vector_float& k_hi,
    const vector_float& dec_lo,
    const vector_float& dec_hi,
    const vector_bool& m64
) {
    constexpr auto kEven = std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{};
    #pragma unroll 4
    for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
        const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
        vector_float s_lo, s_hi;
        if constexpr (SrcBf16) {
            unpack_state16_64<IsFp16>(s_lo, s_cur, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_cur, row_off + 64, m64);
        } else {
            asc_loadalign(s_lo, const_cast<__ubuf__ float*>(s_cur), row_off);
            asc_loadalign(s_hi, const_cast<__ubuf__ float*>(s_cur), row_off + 64);
        }
        vector_float d_v = asc_loadalign_brc_elem(delta_buf + v);
        vector_float dk_lo = v_mul(d_v, k_lo, m64);
        vector_float dk_hi = v_mul(d_v, k_hi, m64);
        vector_float sn_lo = asc_fma(s_lo, dec_lo, dk_lo, m64);
        vector_float sn_hi = asc_fma(s_hi, dec_hi, dk_hi, m64);

        if constexpr (OutMode == REP_OUT_F32) {
            asc_storealign(s_nxt + row_off, sn_lo, m64);
            asc_storealign(s_nxt + row_off + 64, sn_hi, m64);
        } else if constexpr (OutMode == REP_OUT_F32_BF16) {
            asc_storealign(s_nxt + row_off, sn_lo, m64);
            asc_storealign(s_nxt + row_off + 64, sn_hi, m64);
            store_state16_128<IsFp16>(s_bf16_out, row_off, sn_lo, sn_hi, m64);
        } else if constexpr (OutMode == REP_OUT_F32RN_BF16) {
            if constexpr (IsFp16) {
                vector_half h_lo, h_hi;
                asc_float2half_rn(h_lo, sn_lo, m64, kEven);
                asc_float2half_rn(h_hi, sn_hi, m64, kEven);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(s_bf16_out + row_off),
                                    (vector_uint32_t&)h_lo, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(s_bf16_out + row_off + 64),
                                    (vector_uint32_t&)h_hi, m64);
                vector_float rn_lo, rn_hi;
                asc_half2float(rn_lo, h_lo, m64, kEven);
                asc_half2float(rn_hi, h_hi, m64, kEven);
                asc_storealign(s_nxt + row_off, rn_lo, m64);
                asc_storealign(s_nxt + row_off + 64, rn_hi, m64);
            } else {
                vector_bf16 bf_lo, bf_hi;
                asc_float2bfloat16_rn(bf_lo, sn_lo, m64);
                asc_float2bfloat16_rn(bf_hi, sn_hi, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(s_bf16_out + row_off),
                                    (vector_uint32_t&)bf_lo, m64);
                asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(s_bf16_out + row_off + 64),
                                    (vector_uint32_t&)bf_hi, m64);
                vector_float rn_lo, rn_hi;
                asc_shiftleft_scalar((vector_uint32_t&)rn_lo, (vector_uint32_t&)bf_lo, 16, m64);
                asc_shiftleft_scalar((vector_uint32_t&)rn_hi, (vector_uint32_t&)bf_hi, 16, m64);
                asc_storealign(s_nxt + row_off, rn_lo, m64);
                asc_storealign(s_nxt + row_off + 64, rn_hi, m64);
            }
        } else {
            store_state16_128<IsFp16>(s_bf16_out, row_off, sn_lo, sn_hi, m64);
        }
    }
}

template <bool SrcBf16 = false, ReplayOutMode OutMode = REP_OUT_F32, bool IsFp16 = false>
static __simd_vf__ void rec_replay_step_vf_impl(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ const bf16* rawk_ptr,
    __ubuf__ const bf16* rawv_ptr,
    __ubuf__ const float* gk_ptr,
    __ubuf__ const float* beta_ptr,
    __ubuf__ float* kv_buf,
    __ubuf__ float* delta_buf,
    __ubuf__ bf16* s_bf16_out
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);

    // 1. Load & L2-normalize K (exact same eps=1e-6f reduction as rec_token_fused_vf)
    vector_float k_lo, k_hi;
    unpack_bf16_64(k_lo, rawk_ptr, 0, m64);
    unpack_bf16_64(k_hi, rawk_ptr, 64, m64);
    {
        vector_float one;
        asc_duplicate_scalar(one, 1.0f);
        vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
        vector_float ksum, kinv;
        asc_reduce_sum(ksum, ksq, m64);
        asc_add_scalar(ksum, ksum, QK_L2NORM_EPS, m1);
        asc_sqrt(ksum, ksum, m1);
        asc_div(ksum, one, ksum, m1);
        asc_duplicate(kinv, ksum, m64);
        asc_mul(k_lo, k_lo, kinv, m64);
        asc_mul(k_hi, k_hi, kinv, m64);
    }

    // 2. Load pre-activated FP32 log-decay gate gk -> exp(gk)
    vector_float gk_lo, gk_hi, dec_lo, dec_hi;
    asc_loadalign(gk_lo, const_cast<__ubuf__ float*>(gk_ptr), 0);
    asc_loadalign(gk_hi, const_cast<__ubuf__ float*>(gk_ptr), 64);
    asc_exp(dec_lo, gk_lo, m64);
    asc_exp(dec_hi, gk_hi, m64);

    vector_float k_dec_lo = v_mul(k_lo, dec_lo, m64);
    vector_float k_dec_hi = v_mul(k_hi, dec_hi, m64);

    // 3. Pass 1: Read-Only S_cur -> kv[v] = sum_k(S_cur[v,k] * k_dec[k])
    rec_replay_step_pass1_loop<SrcBf16, SrcBf16 && IsFp16>(s_cur, kv_buf, k_dec_lo, k_dec_hi, m64);
    asc_mem_bar(VST_VLD);

    // 4. Mid: delta = (v - kv) * beta
    {
        vector_float beta_v = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_ptr));
        vector_float v_lo, v_hi, kv_lo, kv_hi;
        unpack_bf16_64(v_lo, rawv_ptr, 0, m64);
        unpack_bf16_64(v_hi, rawv_ptr, 64, m64);
        asc_loadalign(kv_lo, kv_buf, 0);
        asc_loadalign(kv_hi, kv_buf, 64);

        vector_float d_lo, d_hi;
        asc_sub(d_lo, v_lo, kv_lo, m64);
        asc_sub(d_hi, v_hi, kv_hi, m64);
        asc_mul(d_lo, d_lo, beta_v, m64);
        asc_mul(d_hi, d_hi, beta_v, m64);
        asc_storealign(delta_buf, d_lo, m64);
        asc_storealign(delta_buf + 64, d_hi, m64);
    }
    asc_mem_bar(VST_VLD);

    // 5. Pass 2: Pure Streaming State Update S_nxt[v] = S_cur[v] * dec + delta[v] * k_hat
    rec_replay_step_pass2_loop<SrcBf16, OutMode, (SrcBf16 || (OutMode != REP_OUT_F32)) && IsFp16>(
        s_nxt, s_cur, delta_buf, s_bf16_out, k_lo, k_hi, dec_lo, dec_hi, m64);
    asc_mem_bar(VST_VLD);
}

#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
template <bool SrcBf16 = false, ReplayOutMode OutMode = REP_OUT_F32>
static __simd_vf__ void rec_replay_step_vf_rt(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ const bf16* rawk_ptr,
    __ubuf__ const bf16* rawv_ptr,
    __ubuf__ const float* gk_ptr,
    __ubuf__ const float* beta_ptr,
    __ubuf__ float* kv_buf,
    __ubuf__ float* delta_buf,
    __ubuf__ bf16* s_bf16_out,
    bool is_fp16
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);

    vector_float k_lo, k_hi;
    unpack_bf16_64(k_lo, rawk_ptr, 0, m64);
    unpack_bf16_64(k_hi, rawk_ptr, 64, m64);
    {
        vector_float one;
        asc_duplicate_scalar(one, 1.0f);
        vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
        vector_float ksum, kinv;
        asc_reduce_sum(ksum, ksq, m64);
        asc_add_scalar(ksum, ksum, QK_L2NORM_EPS, m1);
        asc_sqrt(ksum, ksum, m1);
        asc_div(ksum, one, ksum, m1);
        asc_duplicate(kinv, ksum, m64);
        asc_mul(k_lo, k_lo, kinv, m64);
        asc_mul(k_hi, k_hi, kinv, m64);
    }

    vector_float gk_lo, gk_hi, dec_lo, dec_hi;
    asc_loadalign(gk_lo, const_cast<__ubuf__ float*>(gk_ptr), 0);
    asc_loadalign(gk_hi, const_cast<__ubuf__ float*>(gk_ptr), 64);
    asc_exp(dec_lo, gk_lo, m64);
    asc_exp(dec_hi, gk_hi, m64);

    vector_float k_dec_lo = v_mul(k_lo, dec_lo, m64);
    vector_float k_dec_hi = v_mul(k_hi, dec_hi, m64);

#if CCE_MEGA_KDA_TU_ROLE == 2 && CCE_MEGA_KDA_WEIGHT_ND != 0
    // T008: Self-compensating snop pair (+8B = 0 mod 8 net) locks all 3 hot BF16 VLOOPs in rep1_bf (B=256 S=1 a1) to mod8==0!
    if constexpr (SrcBf16 && OutMode == REP_OUT_BF16_ONLY) {
        asm volatile("snop\n");
    }
#endif
    if constexpr (SrcBf16) {
        if (__builtin_expect(is_fp16, 0)) {
            rec_replay_step_pass1_loop<true, true>(s_cur, kv_buf, k_dec_lo, k_dec_hi, m64);
        } else {
            rec_replay_step_pass1_loop<true, false>(s_cur, kv_buf, k_dec_lo, k_dec_hi, m64);
        }
    } else {
        rec_replay_step_pass1_loop<false, false>(s_cur, kv_buf, k_dec_lo, k_dec_hi, m64);
    }
    asc_mem_bar(VST_VLD);

    {
        vector_float beta_v = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_ptr));
        vector_float v_lo, v_hi, kv_lo, kv_hi;
        unpack_bf16_64(v_lo, rawv_ptr, 0, m64);
        unpack_bf16_64(v_hi, rawv_ptr, 64, m64);
        asc_loadalign(kv_lo, kv_buf, 0);
        asc_loadalign(kv_hi, kv_buf, 64);

        vector_float d_lo, d_hi;
        asc_sub(d_lo, v_lo, kv_lo, m64);
        asc_sub(d_hi, v_hi, kv_hi, m64);
        asc_mul(d_lo, d_lo, beta_v, m64);
        asc_mul(d_hi, d_hi, beta_v, m64);
        asc_storealign(delta_buf, d_lo, m64);
        asc_storealign(delta_buf + 64, d_hi, m64);
    }
    asc_mem_bar(VST_VLD);

    if constexpr (SrcBf16 || (OutMode != REP_OUT_F32)) {
        if (__builtin_expect(is_fp16, 0)) {
            rec_replay_step_pass2_loop<SrcBf16, OutMode, true>(
                s_nxt, s_cur, delta_buf, s_bf16_out, k_lo, k_hi, dec_lo, dec_hi, m64);
        } else {
            rec_replay_step_pass2_loop<SrcBf16, OutMode, false>(
                s_nxt, s_cur, delta_buf, s_bf16_out, k_lo, k_hi, dec_lo, dec_hi, m64);
        }
    } else {
        rec_replay_step_pass2_loop<SrcBf16, OutMode, false>(
            s_nxt, s_cur, delta_buf, s_bf16_out, k_lo, k_hi, dec_lo, dec_hi, m64);
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 2 && CCE_MEGA_KDA_WEIGHT_ND != 0
    if constexpr (SrcBf16 && OutMode == REP_OUT_BF16_ONLY) {
        asm volatile("snop\n");
    }
#endif
}
#endif

template <bool SrcBf16 = false, ReplayOutMode OutMode = REP_OUT_F32>
__aicore__ inline void rec_replay_step_vf(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ const bf16* rawk_ptr,
    __ubuf__ const bf16* rawv_ptr,
    __ubuf__ const float* gk_ptr,
    __ubuf__ const float* beta_ptr,
    __ubuf__ float* kv_buf,
    __ubuf__ float* delta_buf,
    __ubuf__ bf16* s_bf16_out,
    bool is_fp16 = false
) {
#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
    rec_replay_step_vf_rt<SrcBf16, OutMode>(
        s_nxt, s_cur, rawk_ptr, rawv_ptr, gk_ptr, beta_ptr, kv_buf, delta_buf, s_bf16_out, is_fp16);
#else
    if constexpr (SrcBf16 || (OutMode != REP_OUT_F32)) {
        if (__builtin_expect(is_fp16, 0)) {
            rec_replay_step_vf_impl<SrcBf16, OutMode, true>(
                s_nxt, s_cur, rawk_ptr, rawv_ptr, gk_ptr, beta_ptr, kv_buf, delta_buf, s_bf16_out);
        } else {
            rec_replay_step_vf_impl<SrcBf16, OutMode, false>(
                s_nxt, s_cur, rawk_ptr, rawv_ptr, gk_ptr, beta_ptr, kv_buf, delta_buf, s_bf16_out);
        }
    } else {
        rec_replay_step_vf_impl<SrcBf16, OutMode, false>(
            s_nxt, s_cur, rawk_ptr, rawv_ptr, gk_ptr, beta_ptr, kv_buf, delta_buf, s_bf16_out);
    }
#endif
}

// =============================================================================
// v6.2 Chunkwise WY Pre-Commit VF (2 <= acc <= 6, BF16 H_0 -> in-place BF16 H_final):
//   Replaces `acc` serial 64 KB state decay + rank-1 write passes with:
//     - Stage A: L2-norm rawk[0..acc-1], cumulative log-decay G[t], k_eff[t] = k_hat[t] * exp(G[t])
//     - Stage B: 1 single read-only pass over H_0 BF16 -> u[t] = H_0 @ k_eff[t] (<= 14 live VRegs!)
//     - Stage C: Tiny acc x acc lower-triangular solve -> delta[t] = (v[t] - kv[t]) * beta[t]
//     - Stage D/E: 1 single fused pass over H_0 BF16 -> H_final = exp(G_tot)*H_0 + sum(delta[t]*k_end[t]^T)
//   Cuts a=4 pre-commit vector time by ~2.5x (~70 us -> ~28 us on B16_a4) with ~1e-6 FP32 accuracy!
// =============================================================================
// Dedicated Ultra-Lean acc == 3 Pre-Commit VF (~180 insns, 100% VLOOPV2_V310, 0 spills!):
//   - Fused Stage A + C1 + D in registers (batched 1 VSQRT+VDIV, 10-way VEXP, 0 s_keff/s_kinv reload!)
//   - Stage B: 2-row unrolled VLOOP with fast unpack_bf16_64 (VLDS + VSHLI #16)
//   - Stage C2: 100% register-resident d0, d1, d2 (0 internal SMEM_BAR!)
//   - Stage E: 2-row unrolled VLOOP (4 independent FMA chains -> hides RAW latency, preserves VLOOP!)
template <bool IsFp16>
__simd_callee__ inline void rec_replay_chunk_a3_stage_b(
    __ubuf__ const bf16* s_bf16_inout,
    __ubuf__ float* s_u3,
    const vector_float& ke0_lo, const vector_float& ke0_hi,
    const vector_float& ke1_lo, const vector_float& ke1_hi,
    const vector_float& ke2_lo, const vector_float& ke2_hi,
    const vector_bool& m64
) {
    __ubuf__ float* d0 = s_u3;
    __ubuf__ float* d1 = s_u3 + 128;
    __ubuf__ float* d2 = s_u3 + 256;

    if constexpr (IsFp16) {
        const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
        __ubuf__ const half* sh = reinterpret_cast<__ubuf__ const half*>(s_bf16_inout);
        vector_float k0_ev, k0_od, k1_ev, k1_od, k2_ev, k2_od;
        asc_deintlv(k0_ev, k0_od, ke0_lo, ke0_hi);
        asc_deintlv(k1_ev, k1_od, ke1_lo, ke1_hi);
        asc_deintlv(k2_ev, k2_od, ke2_lo, ke2_hi);
        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
            const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
            vector_half vha, vhb;
            asc_loadalign(vha, const_cast<__ubuf__ half*>(sh), r0);
            asc_loadalign(vhb, const_cast<__ubuf__ half*>(sh), r0 + 128);
            vector_float sa_ev, sa_od, sb_ev, sb_od;
            unpack_fp16_pair(sa_ev, sa_od, vha, m16);
            unpack_fp16_pair(sb_ev, sb_od, vhb, m16);

            vector_float pa0 = asc_fma(sa_od, k0_od, v_mul(sa_ev, k0_ev, m64), m64);
            vector_float pa1 = asc_fma(sa_od, k1_od, v_mul(sa_ev, k1_ev, m64), m64);
            vector_float pa2 = asc_fma(sa_od, k2_od, v_mul(sa_ev, k2_ev, m64), m64);
            vector_float pb0 = asc_fma(sb_od, k0_od, v_mul(sb_ev, k0_ev, m64), m64);
            vector_float pb1 = asc_fma(sb_od, k1_od, v_mul(sb_ev, k1_ev, m64), m64);
            vector_float pb2 = asc_fma(sb_od, k2_od, v_mul(sb_ev, k2_ev, m64), m64);

            vector_float ra0, ra1, ra2, rb0, rb1, rb2;
            asc_reduce_sum(ra0, pa0, m64);
            asc_reduce_sum(ra1, pa1, m64);
            asc_reduce_sum(ra2, pa2, m64);
            asc_reduce_sum(rb0, pb0, m64);
            asc_reduce_sum(rb1, pb1, m64);
            asc_reduce_sum(rb2, pb2, m64);
            asc_storealign_1st(d0 + v,      ra0);
            asc_storealign_1st(d1 + v,      ra1);
            asc_storealign_1st(d2 + v,      ra2);
            asc_storealign_1st(d0 + v + 1u, rb0);
            asc_storealign_1st(d1 + v + 1u, rb1);
            asc_storealign_1st(d2 + v + 1u, rb2);
        }
        return;
    }

    #pragma unroll 1
    for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
        const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        const int32_t r1 = r0 + static_cast<int32_t>(HEAD_DIM);
        vector_float sa_lo, sa_hi, sb_lo, sb_hi;
        unpack_state16_64<IsFp16>(sa_lo, s_bf16_inout, r0,      m64);
        unpack_state16_64<IsFp16>(sa_hi, s_bf16_inout, r0 + 64, m64);
        unpack_state16_64<IsFp16>(sb_lo, s_bf16_inout, r1,      m64);
        unpack_state16_64<IsFp16>(sb_hi, s_bf16_inout, r1 + 64, m64);

        vector_float pa0 = asc_fma(sa_hi, ke0_hi, v_mul(sa_lo, ke0_lo, m64), m64);
        vector_float pa1 = asc_fma(sa_hi, ke1_hi, v_mul(sa_lo, ke1_lo, m64), m64);
        vector_float pa2 = asc_fma(sa_hi, ke2_hi, v_mul(sa_lo, ke2_lo, m64), m64);
        vector_float pb0 = asc_fma(sb_hi, ke0_hi, v_mul(sb_lo, ke0_lo, m64), m64);
        vector_float pb1 = asc_fma(sb_hi, ke1_hi, v_mul(sb_lo, ke1_lo, m64), m64);
        vector_float pb2 = asc_fma(sb_hi, ke2_hi, v_mul(sb_lo, ke2_lo, m64), m64);

        vector_float ra0, ra1, ra2, rb0, rb1, rb2;
        asc_reduce_sum(ra0, pa0, m64);
        asc_reduce_sum(ra1, pa1, m64);
        asc_reduce_sum(ra2, pa2, m64);
        asc_reduce_sum(rb0, pb0, m64);
        asc_reduce_sum(rb1, pb1, m64);
        asc_reduce_sum(rb2, pb2, m64);
        asc_storealign_1st(d0 + v,      ra0);
        asc_storealign_1st(d1 + v,      ra1);
        asc_storealign_1st(d2 + v,      ra2);
        asc_storealign_1st(d0 + v + 1u, rb0);
        asc_storealign_1st(d1 + v + 1u, rb1);
        asc_storealign_1st(d2 + v + 1u, rb2);
    }
}

template <bool IsFp16>
__simd_callee__ inline void rec_replay_chunk_a3_stage_e(
    __ubuf__ bf16* s_bf16_inout,
    __ubuf__ float* s_u3,
    const vector_float& dec_lo, const vector_float& dec_hi,
    const vector_float& k0_lo, const vector_float& k0_hi,
    const vector_float& k1_lo, const vector_float& k1_hi,
    const vector_float& k2_lo, const vector_float& k2_hi,
    const vector_bool& m64
) {
    #pragma unroll 1
    for (uint32_t v = 0u; v < HEAD_DIM; v += 2u) {
        const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        const int32_t r1 = r0 + 128;
        vector_float s0_lo, s0_hi, s1_lo, s1_hi;
        unpack_state16_64<IsFp16>(s0_lo, s_bf16_inout, r0,      m64);
        unpack_state16_64<IsFp16>(s0_hi, s_bf16_inout, r0 + 64, m64);
        unpack_state16_64<IsFp16>(s1_lo, s_bf16_inout, r1,      m64);
        unpack_state16_64<IsFp16>(s1_hi, s_bf16_inout, r1 + 64, m64);

        asc_mul(s0_lo, s0_lo, dec_lo, m64); asc_mul(s0_hi, s0_hi, dec_hi, m64);
        asc_mul(s1_lo, s1_lo, dec_lo, m64); asc_mul(s1_hi, s1_hi, dec_hi, m64);

        vector_float d0a = asc_loadalign_brc_elem(s_u3 + v);
        vector_float d0b = asc_loadalign_brc_elem(s_u3 + v + 1u);
        vector_float d1a = asc_loadalign_brc_elem(s_u3 + 128u + v);
        vector_float d1b = asc_loadalign_brc_elem(s_u3 + 128u + v + 1u);
        vector_float d2a = asc_loadalign_brc_elem(s_u3 + 256u + v);
        vector_float d2b = asc_loadalign_brc_elem(s_u3 + 256u + v + 1u);

        s0_lo = asc_fma(d0a, k0_lo, s0_lo, m64); s0_hi = asc_fma(d0a, k0_hi, s0_hi, m64);
        s1_lo = asc_fma(d0b, k0_lo, s1_lo, m64); s1_hi = asc_fma(d0b, k0_hi, s1_hi, m64);
        s0_lo = asc_fma(d1a, k1_lo, s0_lo, m64); s0_hi = asc_fma(d1a, k1_hi, s0_hi, m64);
        s1_lo = asc_fma(d1b, k1_lo, s1_lo, m64); s1_hi = asc_fma(d1b, k1_hi, s1_hi, m64);
        s0_lo = asc_fma(d2a, k2_lo, s0_lo, m64); s0_hi = asc_fma(d2a, k2_hi, s0_hi, m64);
        s1_lo = asc_fma(d2b, k2_lo, s1_lo, m64); s1_hi = asc_fma(d2b, k2_hi, s1_hi, m64);

        store_state16_128<IsFp16>(s_bf16_inout, r0, s0_lo, s0_hi, m64);
        store_state16_128<IsFp16>(s_bf16_inout, r1, s1_lo, s1_hi, m64);
    }
}

template <bool IsFp16 = false>
static __simd_vf__ void rec_replay_chunk_a3_bf16_vf(
    __ubuf__ bf16* s_bf16_inout,     // [128, 128] BF16 or FP16 (read H_0, overwrite row-by-row with H_final)
    __ubuf__ float* scratch,         // >= 5 KB
    __ubuf__ const bf16* rawk_in,    // [3, 128] BF16
    __ubuf__ const bf16* rawv_in,    // [3, 128] BF16
    __ubuf__ const float* gk_in,     // [3, 128] FP32
    __ubuf__ const float* beta_in    // [3]      FP32
) {
#if CCE_MEGA_KDA_TU_ROLE == 2 && ( \
    (defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)) || \
    (defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 2) && (CCE_MEGA_KDA_WEIGHT_ND == 0)) || \
    ((!defined(CCE_MEGA_KDA_DM_SCOPE) || (CCE_MEGA_KDA_DM_SCOPE < 2)) && (CCE_MEGA_KDA_WEIGHT_ND != 0)))
    if constexpr (!IsFp16) {
        asm volatile("snop\n");
    }
#endif
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);

    __ubuf__ float* s_u3    = scratch;          // [3, 128]
    __ubuf__ float* s_kend3 = scratch + 512u;   // [3, 128]
    __ubuf__ float* s_dec3  = scratch + 1024u;  // [128]
    __ubuf__ float* s_A3    = scratch + 1152u;  // [64] (A10, A20, A21)
    __ubuf__ float* s_n3    = scratch + 1216u;  // [64] (batched K norms)

    vector_float ke0_lo, ke0_hi, ke1_lo, ke1_hi, ke2_lo, ke2_hi;
    {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
        unpack_bf16_64(k0_lo, rawk_in, 0,   m64); unpack_bf16_64(k0_hi, rawk_in, 64,  m64);
        unpack_bf16_64(k1_lo, rawk_in, 128, m64); unpack_bf16_64(k1_hi, rawk_in, 192, m64);
        unpack_bf16_64(k2_lo, rawk_in, 256, m64); unpack_bf16_64(k2_hi, rawk_in, 320, m64);

        vector_float sq0 = asc_fma(k0_hi, k0_hi, v_mul(k0_lo, k0_lo, m64), m64);
        vector_float sq1 = asc_fma(k1_hi, k1_hi, v_mul(k1_lo, k1_lo, m64), m64);
        vector_float sq2 = asc_fma(k2_hi, k2_hi, v_mul(k2_lo, k2_lo, m64), m64);
        vector_float sm0, sm1, sm2;
        asc_reduce_sum(sm0, sq0, m64);
        asc_reduce_sum(sm1, sq1, m64);
        asc_reduce_sum(sm2, sq2, m64);
        asc_storealign_1st(s_n3 + 0u, sm0);
        asc_storealign_1st(s_n3 + 1u, sm1);
        asc_storealign_1st(s_n3 + 2u, sm2);

        // Hide s_n3 store latency behind G prefix sum, then overlap batched K-norm VSQRT+VDIV with 10-way VEXP!
        vector_float G0_lo, G0_hi, g1_lo, g1_hi, g2_lo, g2_hi;
        asc_loadalign(G0_lo, const_cast<__ubuf__ float*>(gk_in), 0);
        asc_loadalign(G0_hi, const_cast<__ubuf__ float*>(gk_in), 64);
        asc_loadalign(g1_lo, const_cast<__ubuf__ float*>(gk_in), 128);
        asc_loadalign(g1_hi, const_cast<__ubuf__ float*>(gk_in), 192);
        asc_loadalign(g2_lo, const_cast<__ubuf__ float*>(gk_in), 256);
        asc_loadalign(g2_hi, const_cast<__ubuf__ float*>(gk_in), 320);

        vector_float G1_lo, G1_hi, G2_lo, G2_hi, nG0_lo, nG0_hi, nG1_lo, nG1_hi;
        asc_add(G1_lo, G0_lo, g1_lo, m64); asc_add(G1_hi, G0_hi, g1_hi, m64);
        asc_add(G2_lo, G1_lo, g2_lo, m64); asc_add(G2_hi, G1_hi, g2_hi, m64);
        asc_neg(nG0_lo, G0_lo, m64); asc_neg(nG0_hi, G0_hi, m64);
        asc_neg(nG1_lo, G1_lo, m64); asc_neg(nG1_hi, G1_hi, m64);
        asc_mem_bar(VST_VLD);

        vector_float kn, one_k;
        asc_loadalign(kn, s_n3, 0);
        asc_duplicate_scalar(one_k, 1.0f);
        asc_add_scalar(kn, kn, QK_L2NORM_EPS, m1);
        asc_sqrt(kn, kn, m1);

        vector_float eG0_lo, eG0_hi, eG1_lo, eG1_hi, eG2_lo, eG2_hi;
        vector_float invG0_lo, invG0_hi, invG1_lo, invG1_hi;
        asc_exp(eG0_lo,   G0_lo,  m64); asc_exp(eG0_hi,   G0_hi,  m64);
        asc_exp(eG1_lo,   G1_lo,  m64); asc_exp(eG1_hi,   G1_hi,  m64);
        asc_exp(eG2_lo,   G2_lo,  m64);
        asc_div(kn, one_k, kn, m1);
        asc_exp(eG2_hi,   G2_hi,  m64);
        asc_exp(invG0_lo, nG0_lo, m64); asc_exp(invG0_hi, nG0_hi, m64);
        asc_exp(invG1_lo, nG1_lo, m64); asc_exp(invG1_hi, nG1_hi, m64);

        asc_storealign(s_n3, kn, m1);
        asc_storealign(s_dec3,      eG2_lo, m64);
        asc_storealign(s_dec3 + 64, eG2_hi, m64);
        asc_mem_bar(VST_VLD);

        vector_float n0 = asc_loadalign_brc_elem(s_n3 + 0u);
        vector_float n1 = asc_loadalign_brc_elem(s_n3 + 1u);
        vector_float n2 = asc_loadalign_brc_elem(s_n3 + 2u);
        asc_mul(k0_lo, k0_lo, n0, m64); asc_mul(k0_hi, k0_hi, n0, m64);
        asc_mul(k1_lo, k1_lo, n1, m64); asc_mul(k1_hi, k1_hi, n1, m64);
        asc_mul(k2_lo, k2_lo, n2, m64); asc_mul(k2_hi, k2_hi, n2, m64);

        ke0_lo = v_mul(k0_lo, eG0_lo, m64); ke0_hi = v_mul(k0_hi, eG0_hi, m64);
        ke1_lo = v_mul(k1_lo, eG1_lo, m64); ke1_hi = v_mul(k1_hi, eG1_hi, m64);
        ke2_lo = v_mul(k2_lo, eG2_lo, m64); ke2_hi = v_mul(k2_hi, eG2_hi, m64);

        // Fused Stage C1 + Stage D 100% in registers!
        vector_float ki0_lo = v_mul(k0_lo, invG0_lo, m64);
        vector_float ki0_hi = v_mul(k0_hi, invG0_hi, m64);
        vector_float ki1_lo = v_mul(k1_lo, invG1_lo, m64);
        vector_float ki1_hi = v_mul(k1_hi, invG1_hi, m64);

        vector_float p10 = asc_fma(ki0_hi, ke1_hi, v_mul(ki0_lo, ke1_lo, m64), m64);
        vector_float p20 = asc_fma(ki0_hi, ke2_hi, v_mul(ki0_lo, ke2_lo, m64), m64);
        vector_float p21 = asc_fma(ki1_hi, ke2_hi, v_mul(ki1_lo, ke2_lo, m64), m64);
        vector_float r10, r20, r21;
        asc_reduce_sum(r10, p10, m64);
        asc_reduce_sum(r20, p20, m64);
        asc_reduce_sum(r21, p21, m64);
        asc_storealign_1st(s_A3 + 0u, r10);
        asc_storealign_1st(s_A3 + 1u, r20);
        asc_storealign_1st(s_A3 + 2u, r21);

        asc_storealign(s_kend3 + 0,   v_mul(ki0_lo, eG2_lo, m64), m64);
        asc_storealign(s_kend3 + 64,  v_mul(ki0_hi, eG2_hi, m64), m64);
        asc_storealign(s_kend3 + 128, v_mul(ki1_lo, eG2_lo, m64), m64);
        asc_storealign(s_kend3 + 192, v_mul(ki1_hi, eG2_hi, m64), m64);
        asc_storealign(s_kend3 + 256, k2_lo, m64);
        asc_storealign(s_kend3 + 320, k2_hi, m64);
    }

    // Stage B (acc==3): 2 rows/iter VLOOP with fast BF16/FP16 unpack (ke0..2 already in regs!)
    rec_replay_chunk_a3_stage_b<IsFp16>(s_bf16_inout, s_u3, ke0_lo, ke0_hi, ke1_lo, ke1_hi, ke2_lo, ke2_hi, m64);
    asc_mem_bar(VST_VLD);

    // Stage C2 (acc==3): 100% register-resident triangular solve (0 internal SMEM_BAR!)
    {
        vector_float u0_lo, u0_hi, u1_lo, u1_hi, u2_lo, u2_hi;
        asc_loadalign(u0_lo, s_u3, 0);   asc_loadalign(u0_hi, s_u3, 64);
        asc_loadalign(u1_lo, s_u3, 128); asc_loadalign(u1_hi, s_u3, 192);
        asc_loadalign(u2_lo, s_u3, 256); asc_loadalign(u2_hi, s_u3, 320);

        vector_float v0_lo, v0_hi, v1_lo, v1_hi, v2_lo, v2_hi;
        unpack_bf16_64(v0_lo, rawv_in, 0,   m64); unpack_bf16_64(v0_hi, rawv_in, 64,  m64);
        unpack_bf16_64(v1_lo, rawv_in, 128, m64); unpack_bf16_64(v1_hi, rawv_in, 192, m64);
        unpack_bf16_64(v2_lo, rawv_in, 256, m64); unpack_bf16_64(v2_hi, rawv_in, 320, m64);

        vector_float b0  = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 0u);
        vector_float b1  = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 1u);
        vector_float b2  = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 2u);
        vector_float a10 = asc_loadalign_brc_elem(s_A3 + 0u);
        vector_float a20 = asc_loadalign_brc_elem(s_A3 + 1u);
        vector_float a21 = asc_loadalign_brc_elem(s_A3 + 2u);

        vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi;
        asc_sub(d0_lo, v0_lo, u0_lo, m64); asc_sub(d0_hi, v0_hi, u0_hi, m64);
        asc_mul(d0_lo, d0_lo, b0, m64);    asc_mul(d0_hi, d0_hi, b0, m64);
        u1_lo = asc_fma(a10, d0_lo, u1_lo, m64); u1_hi = asc_fma(a10, d0_hi, u1_hi, m64);
        u2_lo = asc_fma(a20, d0_lo, u2_lo, m64); u2_hi = asc_fma(a20, d0_hi, u2_hi, m64);
        asc_storealign(s_u3, d0_lo, m64); asc_storealign(s_u3 + 64, d0_hi, m64);

        asc_sub(d1_lo, v1_lo, u1_lo, m64); asc_sub(d1_hi, v1_hi, u1_hi, m64);
        asc_mul(d1_lo, d1_lo, b1, m64);    asc_mul(d1_hi, d1_hi, b1, m64);
        u2_lo = asc_fma(a21, d1_lo, u2_lo, m64); u2_hi = asc_fma(a21, d1_hi, u2_hi, m64);
        asc_storealign(s_u3 + 128, d1_lo, m64); asc_storealign(s_u3 + 192, d1_hi, m64);

        asc_sub(d2_lo, v2_lo, u2_lo, m64); asc_sub(d2_hi, v2_hi, u2_hi, m64);
        asc_mul(d2_lo, d2_lo, b2, m64);    asc_mul(d2_hi, d2_hi, b2, m64);
        asc_storealign(s_u3 + 256, d2_lo, m64); asc_storealign(s_u3 + 320, d2_hi, m64);
    }

    // Load dec + k_end BEFORE SMEM_BAR to hide s_u3 store latency!
    vector_float dec_lo, dec_hi, k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
    asc_loadalign(dec_lo, s_dec3, 0);   asc_loadalign(dec_hi, s_dec3, 64);
    asc_loadalign(k0_lo, s_kend3, 0);   asc_loadalign(k0_hi, s_kend3, 64);
    asc_loadalign(k1_lo, s_kend3, 128); asc_loadalign(k1_hi, s_kend3, 192);
    asc_loadalign(k2_lo, s_kend3, 256); asc_loadalign(k2_hi, s_kend3, 320);
    asc_mem_bar(VST_VLD);

#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
    // Guarantee Stage E VLOOPV2_V310 is 8B-aligned (mod8==0) alongside Stage B (+0x1e8 / +0x378)
    if constexpr (!IsFp16) {
        asm volatile("snop\n");
    }
#endif
    // Stage E (acc==3): 2-row unrolled VLOOP (4 independent accumulators -> hides FMA latency + preserves VLOOP!)
    rec_replay_chunk_a3_stage_e<IsFp16>(
        s_bf16_inout, s_u3, dec_lo, dec_hi, k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, m64);
#if (CCE_MEGA_KDA_TU_ROLE == 1) || (CCE_MEGA_KDA_TU_ROLE == 2 && ( \
    (defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)) || \
    (defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 2) && (CCE_MEGA_KDA_WEIGHT_ND == 0)) || \
    ((!defined(CCE_MEGA_KDA_DM_SCOPE) || (CCE_MEGA_KDA_DM_SCOPE < 2)) && (CCE_MEGA_KDA_WEIGHT_ND != 0))))
    if constexpr (!IsFp16) {
        asm volatile("snop\n");
    }
#endif
}

template <bool IsFp16>
__simd_callee__ inline void rec_replay_chunk_stage_b(
    __ubuf__ const bf16* s_bf16_inout,
    __ubuf__ float* s_keff,
    __ubuf__ float* s_u,
    uint32_t acc,
    const vector_bool& m64
) {
    uint32_t col = 0u;
    if (acc == 6u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
        vector_float k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);
        asc_loadalign(k2_lo, s_keff, 256);
        asc_loadalign(k2_hi, s_keff, 320);
        asc_loadalign(k3_lo, s_keff, 384);
        asc_loadalign(k3_hi, s_keff, 448);
        asc_loadalign(k4_lo, s_keff, 512);
        asc_loadalign(k4_hi, s_keff, 576);
        asc_loadalign(k5_lo, s_keff, 640);
        asc_loadalign(k5_hi, s_keff, 704);

        __ubuf__ float* d0 = s_u;
        __ubuf__ float* d1 = s_u + 128;
        __ubuf__ float* d2 = s_u + 256;
        __ubuf__ float* d3 = s_u + 384;
        __ubuf__ float* d4 = s_u + 512;
        __ubuf__ float* d5 = s_u + 640;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);

            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
            vector_float r0, r1;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_storealign_1st(d0 + v, r0);
            asc_storealign_1st(d1 + v, r1);

            vector_float p2 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
            vector_float p3 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
            vector_float r2, r3;
            asc_reduce_sum(r2, p2, m64);
            asc_reduce_sum(r3, p3, m64);
            asc_storealign_1st(d2 + v, r2);
            asc_storealign_1st(d3 + v, r3);

            vector_float p4 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
            vector_float p5 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
            vector_float r4, r5;
            asc_reduce_sum(r4, p4, m64);
            asc_reduce_sum(r5, p5, m64);
            asc_storealign_1st(d4 + v, r4);
            asc_storealign_1st(d5 + v, r5);
        }
        col = 6u;
    } else if (acc >= 4u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);
        asc_loadalign(k2_lo, s_keff, 256);
        asc_loadalign(k2_hi, s_keff, 320);
        asc_loadalign(k3_lo, s_keff, 384);
        asc_loadalign(k3_hi, s_keff, 448);

        __ubuf__ float* d0 = s_u;
        __ubuf__ float* d1 = s_u + 128;
        __ubuf__ float* d2 = s_u + 256;
        __ubuf__ float* d3 = s_u + 384;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);

            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
            vector_float r0, r1;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_storealign_1st(d0 + v, r0);
            asc_storealign_1st(d1 + v, r1);

            vector_float p2 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
            vector_float p3 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
            vector_float r2, r3;
            asc_reduce_sum(r2, p2, m64);
            asc_reduce_sum(r3, p3, m64);
            asc_storealign_1st(d2 + v, r2);
            asc_storealign_1st(d3 + v, r3);
        }
        col = 4u;
    }
    for (; col + 1u < acc; col += 2u) {
        const int32_t c0 = static_cast<int32_t>(col * HEAD_DIM);
        vector_float k0_lo, k0_hi, k1_lo, k1_hi;
        asc_loadalign(k0_lo, s_keff, c0);
        asc_loadalign(k0_hi, s_keff, c0 + 64);
        asc_loadalign(k1_lo, s_keff, c0 + 128);
        asc_loadalign(k1_hi, s_keff, c0 + 192);
        __ubuf__ float* d0 = s_u + c0;
        __ubuf__ float* d1 = d0 + 128;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
            vector_float r0, r1;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_storealign_1st(d0 + v, r0);
            asc_storealign_1st(d1 + v, r1);
        }
    }
    if (col < acc) {
        const int32_t c0 = static_cast<int32_t>(col * HEAD_DIM);
        vector_float k0_lo, k0_hi;
        asc_loadalign(k0_lo, s_keff, c0);
        asc_loadalign(k0_hi, s_keff, c0 + 64);
        __ubuf__ float* d0 = s_u + c0;

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
            vector_float r0;
            asc_reduce_sum(r0, p0, m64);
            asc_storealign_1st(d0 + v, r0);
        }
    }
}

template <bool IsFp16>
__simd_callee__ inline void rec_replay_chunk_stage_e(
    __ubuf__ bf16* s_bf16_inout,
    __ubuf__ float* s_keff,
    __ubuf__ float* s_u,
    uint32_t acc,
    const vector_float& dec_lo,
    const vector_float& dec_hi,
    const vector_bool& m64
) {
    if (acc == 4u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);
        asc_loadalign(k2_lo, s_keff, 256);
        asc_loadalign(k2_hi, s_keff, 320);
        asc_loadalign(k3_lo, s_keff, 384);
        asc_loadalign(k3_hi, s_keff, 448);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            vector_float d0 = asc_loadalign_brc_elem(s_u + v);
            vector_float d1 = asc_loadalign_brc_elem(s_u + 128 + v);
            vector_float d2 = asc_loadalign_brc_elem(s_u + 256 + v);
            vector_float d3 = asc_loadalign_brc_elem(s_u + 384 + v);
            s_lo = asc_fma(d0, k0_lo, s_lo, m64);
            s_hi = asc_fma(d0, k0_hi, s_hi, m64);
            s_lo = asc_fma(d1, k1_lo, s_lo, m64);
            s_hi = asc_fma(d1, k1_hi, s_hi, m64);
            s_lo = asc_fma(d2, k2_lo, s_lo, m64);
            s_hi = asc_fma(d2, k2_hi, s_hi, m64);
            s_lo = asc_fma(d3, k3_lo, s_lo, m64);
            s_hi = asc_fma(d3, k3_hi, s_hi, m64);
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    } else if (acc == 2u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            vector_float d0 = asc_loadalign_brc_elem(s_u + v);
            vector_float d1 = asc_loadalign_brc_elem(s_u + 128 + v);
            s_lo = asc_fma(d0, k0_lo, s_lo, m64);
            s_hi = asc_fma(d0, k0_hi, s_hi, m64);
            s_lo = asc_fma(d1, k1_lo, s_lo, m64);
            s_hi = asc_fma(d1, k1_hi, s_hi, m64);
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    } else if (acc == 6u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi;
        vector_float k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);
        asc_loadalign(k2_lo, s_keff, 256);
        asc_loadalign(k2_hi, s_keff, 320);
        asc_loadalign(k3_lo, s_keff, 384);
        asc_loadalign(k3_hi, s_keff, 448);
        asc_loadalign(k4_lo, s_keff, 512);
        asc_loadalign(k4_hi, s_keff, 576);
        asc_loadalign(k5_lo, s_keff, 640);
        asc_loadalign(k5_hi, s_keff, 704);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            vector_float d0 = asc_loadalign_brc_elem(s_u + v);
            vector_float d1 = asc_loadalign_brc_elem(s_u + 128 + v);
            vector_float d2 = asc_loadalign_brc_elem(s_u + 256 + v);
            vector_float d3 = asc_loadalign_brc_elem(s_u + 384 + v);
            vector_float d4 = asc_loadalign_brc_elem(s_u + 512 + v);
            vector_float d5 = asc_loadalign_brc_elem(s_u + 640 + v);
            s_lo = asc_fma(d0, k0_lo, s_lo, m64);
            s_hi = asc_fma(d0, k0_hi, s_hi, m64);
            s_lo = asc_fma(d1, k1_lo, s_lo, m64);
            s_hi = asc_fma(d1, k1_hi, s_hi, m64);
            s_lo = asc_fma(d2, k2_lo, s_lo, m64);
            s_hi = asc_fma(d2, k2_hi, s_hi, m64);
            s_lo = asc_fma(d3, k3_lo, s_lo, m64);
            s_hi = asc_fma(d3, k3_hi, s_hi, m64);
            s_lo = asc_fma(d4, k4_lo, s_lo, m64);
            s_hi = asc_fma(d4, k4_hi, s_hi, m64);
            s_lo = asc_fma(d5, k5_lo, s_lo, m64);
            s_hi = asc_fma(d5, k5_hi, s_hi, m64);
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    } else if (acc == 5u) {
        vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi, k4_lo, k4_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);
        asc_loadalign(k1_lo, s_keff, 128);
        asc_loadalign(k1_hi, s_keff, 192);
        asc_loadalign(k2_lo, s_keff, 256);
        asc_loadalign(k2_hi, s_keff, 320);
        asc_loadalign(k3_lo, s_keff, 384);
        asc_loadalign(k3_hi, s_keff, 448);
        asc_loadalign(k4_lo, s_keff, 512);
        asc_loadalign(k4_hi, s_keff, 576);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            vector_float d0 = asc_loadalign_brc_elem(s_u + v);
            vector_float d1 = asc_loadalign_brc_elem(s_u + 128 + v);
            vector_float d2 = asc_loadalign_brc_elem(s_u + 256 + v);
            vector_float d3 = asc_loadalign_brc_elem(s_u + 384 + v);
            vector_float d4 = asc_loadalign_brc_elem(s_u + 512 + v);
            s_lo = asc_fma(d0, k0_lo, s_lo, m64);
            s_hi = asc_fma(d0, k0_hi, s_hi, m64);
            s_lo = asc_fma(d1, k1_lo, s_lo, m64);
            s_hi = asc_fma(d1, k1_hi, s_hi, m64);
            s_lo = asc_fma(d2, k2_lo, s_lo, m64);
            s_hi = asc_fma(d2, k2_hi, s_hi, m64);
            s_lo = asc_fma(d3, k3_lo, s_lo, m64);
            s_hi = asc_fma(d3, k3_hi, s_hi, m64);
            s_lo = asc_fma(d4, k4_lo, s_lo, m64);
            s_hi = asc_fma(d4, k4_hi, s_hi, m64);
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    } else if (acc == 1u) {
        vector_float k0_lo, k0_hi;
        asc_loadalign(k0_lo, s_keff, 0);
        asc_loadalign(k0_hi, s_keff, 64);

        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            vector_float d0 = asc_loadalign_brc_elem(s_u + v);
            s_lo = asc_fma(d0, k0_lo, s_lo, m64);
            s_hi = asc_fma(d0, k0_hi, s_hi, m64);
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    } else {
        #pragma unroll 1
        for (uint32_t v = 0u; v < HEAD_DIM; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * HEAD_DIM);
            vector_float s_lo, s_hi;
            unpack_state16_64<IsFp16>(s_lo, s_bf16_inout, row_off, m64);
            unpack_state16_64<IsFp16>(s_hi, s_bf16_inout, row_off + 64, m64);
            asc_mul(s_lo, s_lo, dec_lo, m64);
            asc_mul(s_hi, s_hi, dec_hi, m64);
            for (uint32_t t = 0u; t < acc; ++t) {
                const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
                vector_float dt = asc_loadalign_brc_elem(s_u + t_off + v);
                vector_float kt_lo, kt_hi;
                asc_loadalign(kt_lo, s_keff, t_off);
                asc_loadalign(kt_hi, s_keff, t_off + 64);
                s_lo = asc_fma(dt, kt_lo, s_lo, m64);
                s_hi = asc_fma(dt, kt_hi, s_hi, m64);
            }
            store_state16_128<IsFp16>(s_bf16_inout, row_off, s_lo, s_hi, m64);
        }
    }
}

#if CCE_MEGA_KDA_TU_ROLE == 2
// Ultra-tuned register-resident, zero-stall, 2/2 VLOOPV2_V310 BF16 Chunk Replay for acc == 5 and acc == 6!
// Split into compact __simd_vf__ stages so BiSheng ALWAYS emits hardware VLOOPV2_V310 on Stage B & Stage E!
// Scratch layout (2504 floats = 10.0 KB <= 24.3 KB PRECOM_OFF_SCRATCH):
//   [0    .. 768) : s_kinv [6, 128] -> overwritten in-place by s_kend in Stage D
//   [768  .. 1536): s_keff [6, 128]
//   [1536 .. 2304): s_u    [6, 128] -> overwritten in-place by delta in Stage C2
//   [2304 .. 2432): s_dec  [128]
//   [2432 .. 2496): s_A    [6, 8]
//   [2496 .. 2504): s_n    [8]
template <uint32_t ACC>
static __simd_vf__ void rec_replay_a56_prep_vf(
    __ubuf__ float* scratch,
    __ubuf__ const bf16* rawk_in,
    __ubuf__ const float* gk_in
) {
    static_assert(ACC == 5u || ACC == 6u, "ACC must be 5 or 6");
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);

    __ubuf__ float* s_kinv = scratch;
    __ubuf__ float* s_keff = scratch + 768u;
    __ubuf__ float* s_dec  = scratch + 2304u;
    __ubuf__ float* s_A    = scratch + 2432u;
    __ubuf__ float* s_n    = scratch + 2496u;

    // Stage A1: Batched K-norm across all ACC steps (1 single VSQRT + 1 single VDIV!)
    {
        vector_float sq0, sq1, sq2, sq3, sq4, sq5;
        {
            vector_float ka_lo, ka_hi, kb_lo, kb_hi, kc_lo, kc_hi;
            unpack_bf16_64(ka_lo, rawk_in,   0, m64); unpack_bf16_64(ka_hi, rawk_in,  64, m64);
            unpack_bf16_64(kb_lo, rawk_in, 128, m64); unpack_bf16_64(kb_hi, rawk_in, 192, m64);
            unpack_bf16_64(kc_lo, rawk_in, 256, m64); unpack_bf16_64(kc_hi, rawk_in, 320, m64);
            sq0 = asc_fma(ka_hi, ka_hi, v_mul(ka_lo, ka_lo, m64), m64);
            sq1 = asc_fma(kb_hi, kb_hi, v_mul(kb_lo, kb_lo, m64), m64);
            sq2 = asc_fma(kc_hi, kc_hi, v_mul(kc_lo, kc_lo, m64), m64);
            unpack_bf16_64(ka_lo, rawk_in, 384, m64); unpack_bf16_64(ka_hi, rawk_in, 448, m64);
            unpack_bf16_64(kb_lo, rawk_in, 512, m64); unpack_bf16_64(kb_hi, rawk_in, 576, m64);
            sq3 = asc_fma(ka_hi, ka_hi, v_mul(ka_lo, ka_lo, m64), m64);
            sq4 = asc_fma(kb_hi, kb_hi, v_mul(kb_lo, kb_lo, m64), m64);
            if constexpr (ACC == 6u) {
                unpack_bf16_64(kc_lo, rawk_in, 640, m64); unpack_bf16_64(kc_hi, rawk_in, 704, m64);
                sq5 = asc_fma(kc_hi, kc_hi, v_mul(kc_lo, kc_lo, m64), m64);
            }
        }
        vector_float r0, r1, r2, r3, r4, r5;
        asc_reduce_sum(r0, sq0, m64);
        asc_reduce_sum(r1, sq1, m64);
        asc_reduce_sum(r2, sq2, m64);
        asc_reduce_sum(r3, sq3, m64);
        asc_reduce_sum(r4, sq4, m64);
        if constexpr (ACC == 6u) { asc_reduce_sum(r5, sq5, m64); }
        asc_storealign_1st(s_n + 0u, r0);
        asc_storealign_1st(s_n + 1u, r1);
        asc_storealign_1st(s_n + 2u, r2);
        asc_storealign_1st(s_n + 3u, r3);
        asc_storealign_1st(s_n + 4u, r4);
        if constexpr (ACC == 6u) { asc_storealign_1st(s_n + 5u, r5); }
        asc_mem_bar(VST_VLD);

        vector_float kn, one_k;
        asc_loadalign(kn, s_n, 0);
        asc_duplicate_scalar(one_k, 1.0f);
        asc_add_scalar(kn, kn, QK_L2NORM_EPS, m1);
        asc_sqrt(kn, kn, m1);
        asc_div(kn, one_k, kn, m1);
        asc_storealign(s_n, kn, m1);
        asc_mem_bar(VST_VLD);
    }

    // Stage A2: Cumulative G_t + 4-way pipelined VEXP -> s_keff, s_kinv, s_dec
    {
        vector_float G_lo, G_hi;
        asc_duplicate_scalar(G_lo, 0.0f);
        asc_duplicate_scalar(G_hi, 0.0f);

        #pragma unroll
        for (uint32_t t = 0u; t < ACC; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float nt = asc_loadalign_brc_elem(s_n + t);
            vector_float k_lo, k_hi, g_lo, g_hi;
            unpack_bf16_64(k_lo, rawk_in, t_off,      m64);
            unpack_bf16_64(k_hi, rawk_in, t_off + 64, m64);
            asc_loadalign(g_lo, const_cast<__ubuf__ float*>(gk_in), t_off);
            asc_loadalign(g_hi, const_cast<__ubuf__ float*>(gk_in), t_off + 64);
            asc_add(G_lo, G_lo, g_lo, m64);
            asc_add(G_hi, G_hi, g_hi, m64);
            asc_mul(k_lo, k_lo, nt, m64);
            asc_mul(k_hi, k_hi, nt, m64);

            vector_float eG_lo, eG_hi;
            asc_exp(eG_lo, G_lo, m64);
            asc_exp(eG_hi, G_hi, m64);
            if (t + 1u < ACC) {
                vector_float nG_lo, nG_hi, invG_lo, invG_hi;
                asc_neg(nG_lo, G_lo, m64);
                asc_neg(nG_hi, G_hi, m64);
                asc_exp(invG_lo, nG_lo, m64);
                asc_exp(invG_hi, nG_hi, m64);
                asc_storealign(s_keff + t_off,      v_mul(k_lo, eG_lo, m64),   m64);
                asc_storealign(s_keff + t_off + 64, v_mul(k_hi, eG_hi, m64),   m64);
                asc_storealign(s_kinv + t_off,      v_mul(k_lo, invG_lo, m64), m64);
                asc_storealign(s_kinv + t_off + 64, v_mul(k_hi, invG_hi, m64), m64);
            } else {
                asc_storealign(s_keff + t_off,      v_mul(k_lo, eG_lo, m64), m64);
                asc_storealign(s_keff + t_off + 64, v_mul(k_hi, eG_hi, m64), m64);
                asc_storealign(s_kinv + t_off,      k_lo,                    m64);
                asc_storealign(s_kinv + t_off + 64, k_hi,                    m64);
                asc_storealign(s_dec,               eG_lo,                   m64);
                asc_storealign(s_dec + 64,          eG_hi,                   m64);
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Stage C1 (Batched VREDUCE_SUM) + Stage D (in-place k_end = k_inv * dec)
    {
        vector_float ki0_lo, ki0_hi, ki1_lo, ki1_hi, ki2_lo, ki2_hi, ki3_lo, ki3_hi, ki4_lo, ki4_hi;
        asc_loadalign(ki0_lo, s_kinv,   0); asc_loadalign(ki0_hi, s_kinv,  64);
        asc_loadalign(ki1_lo, s_kinv, 128); asc_loadalign(ki1_hi, s_kinv, 192);
        asc_loadalign(ki2_lo, s_kinv, 256); asc_loadalign(ki2_hi, s_kinv, 320);
        asc_loadalign(ki3_lo, s_kinv, 384); asc_loadalign(ki3_hi, s_kinv, 448);
        if constexpr (ACC == 6u) {
            asc_loadalign(ki4_lo, s_kinv, 512); asc_loadalign(ki4_hi, s_kinv, 576);
        }

        {
            vector_float k1_lo, k1_hi, k2_lo, k2_hi;
            asc_loadalign(k1_lo, s_keff, 128); asc_loadalign(k1_hi, s_keff, 192);
            asc_loadalign(k2_lo, s_keff, 256); asc_loadalign(k2_hi, s_keff, 320);
            vector_float p10 = asc_fma(ki0_hi, k1_hi, v_mul(ki0_lo, k1_lo, m64), m64);
            vector_float p20 = asc_fma(ki0_hi, k2_hi, v_mul(ki0_lo, k2_lo, m64), m64);
            vector_float p21 = asc_fma(ki1_hi, k2_hi, v_mul(ki1_lo, k2_lo, m64), m64);
            vector_float r10, r20, r21;
            asc_reduce_sum(r10, p10, m64);
            asc_reduce_sum(r20, p20, m64);
            asc_reduce_sum(r21, p21, m64);
            asc_storealign_1st(s_A +  8u + 0u, r10);
            asc_storealign_1st(s_A + 16u + 0u, r20);
            asc_storealign_1st(s_A + 16u + 1u, r21);
        }
        {
            vector_float kt_lo, kt_hi;
            asc_loadalign(kt_lo, s_keff, 384); asc_loadalign(kt_hi, s_keff, 448);
            vector_float p0 = asc_fma(ki0_hi, kt_hi, v_mul(ki0_lo, kt_lo, m64), m64);
            vector_float p1 = asc_fma(ki1_hi, kt_hi, v_mul(ki1_lo, kt_lo, m64), m64);
            vector_float p2 = asc_fma(ki2_hi, kt_hi, v_mul(ki2_lo, kt_lo, m64), m64);
            vector_float r0, r1, r2;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_reduce_sum(r2, p2, m64);
            asc_storealign_1st(s_A + 24u + 0u, r0);
            asc_storealign_1st(s_A + 24u + 1u, r1);
            asc_storealign_1st(s_A + 24u + 2u, r2);
        }
        {
            vector_float kt_lo, kt_hi;
            asc_loadalign(kt_lo, s_keff, 512); asc_loadalign(kt_hi, s_keff, 576);
            vector_float p0 = asc_fma(ki0_hi, kt_hi, v_mul(ki0_lo, kt_lo, m64), m64);
            vector_float p1 = asc_fma(ki1_hi, kt_hi, v_mul(ki1_lo, kt_lo, m64), m64);
            vector_float p2 = asc_fma(ki2_hi, kt_hi, v_mul(ki2_lo, kt_lo, m64), m64);
            vector_float p3 = asc_fma(ki3_hi, kt_hi, v_mul(ki3_lo, kt_lo, m64), m64);
            vector_float r0, r1, r2, r3;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_reduce_sum(r2, p2, m64);
            asc_reduce_sum(r3, p3, m64);
            asc_storealign_1st(s_A + 32u + 0u, r0);
            asc_storealign_1st(s_A + 32u + 1u, r1);
            asc_storealign_1st(s_A + 32u + 2u, r2);
            asc_storealign_1st(s_A + 32u + 3u, r3);
        }
        if constexpr (ACC == 6u) {
            vector_float kt_lo, kt_hi;
            asc_loadalign(kt_lo, s_keff, 640); asc_loadalign(kt_hi, s_keff, 704);
            vector_float p0 = asc_fma(ki0_hi, kt_hi, v_mul(ki0_lo, kt_lo, m64), m64);
            vector_float p1 = asc_fma(ki1_hi, kt_hi, v_mul(ki1_lo, kt_lo, m64), m64);
            vector_float p2 = asc_fma(ki2_hi, kt_hi, v_mul(ki2_lo, kt_lo, m64), m64);
            vector_float p3 = asc_fma(ki3_hi, kt_hi, v_mul(ki3_lo, kt_lo, m64), m64);
            vector_float p4 = asc_fma(ki4_hi, kt_hi, v_mul(ki4_lo, kt_lo, m64), m64);
            vector_float r0, r1, r2, r3, r4;
            asc_reduce_sum(r0, p0, m64);
            asc_reduce_sum(r1, p1, m64);
            asc_reduce_sum(r2, p2, m64);
            asc_reduce_sum(r3, p3, m64);
            asc_reduce_sum(r4, p4, m64);
            asc_storealign_1st(s_A + 40u + 0u, r0);
            asc_storealign_1st(s_A + 40u + 1u, r1);
            asc_storealign_1st(s_A + 40u + 2u, r2);
            asc_storealign_1st(s_A + 40u + 3u, r3);
            asc_storealign_1st(s_A + 40u + 4u, r4);
        }

        vector_float dec_lo, dec_hi;
        asc_loadalign(dec_lo, s_dec,  0);
        asc_loadalign(dec_hi, s_dec, 64);
        asc_storealign(s_kinv +   0, v_mul(ki0_lo, dec_lo, m64), m64);
        asc_storealign(s_kinv +  64, v_mul(ki0_hi, dec_hi, m64), m64);
        asc_storealign(s_kinv + 128, v_mul(ki1_lo, dec_lo, m64), m64);
        asc_storealign(s_kinv + 192, v_mul(ki1_hi, dec_hi, m64), m64);
        asc_storealign(s_kinv + 256, v_mul(ki2_lo, dec_lo, m64), m64);
        asc_storealign(s_kinv + 320, v_mul(ki2_hi, dec_hi, m64), m64);
        asc_storealign(s_kinv + 384, v_mul(ki3_lo, dec_lo, m64), m64);
        asc_storealign(s_kinv + 448, v_mul(ki3_hi, dec_hi, m64), m64);
        if constexpr (ACC == 6u) {
            asc_storealign(s_kinv + 512, v_mul(ki4_lo, dec_lo, m64), m64);
            asc_storealign(s_kinv + 576, v_mul(ki4_hi, dec_hi, m64), m64);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Compact Software-Pipelined Stage B __simd_vf__ (cross-row prefetch + interleaved FMA/VCADD/VST!)
template <uint32_t ACC>
static __simd_vf__ __attribute__((aligned(8))) void rec_replay_a56_stageb_vf(
    __ubuf__ const bf16* s_bf16_in,
    __ubuf__ float* s_keff,
    __ubuf__ float* s_u
) {
    static_assert(ACC == 5u || ACC == 6u, "ACC must be 5 or 6");
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
    asc_loadalign(k0_lo, s_keff,   0); asc_loadalign(k0_hi, s_keff,  64);
    asc_loadalign(k1_lo, s_keff, 128); asc_loadalign(k1_hi, s_keff, 192);
    asc_loadalign(k2_lo, s_keff, 256); asc_loadalign(k2_hi, s_keff, 320);
    asc_loadalign(k3_lo, s_keff, 384); asc_loadalign(k3_hi, s_keff, 448);
    asc_loadalign(k4_lo, s_keff, 512); asc_loadalign(k4_hi, s_keff, 576);
    if constexpr (ACC == 6u) {
        asc_loadalign(k5_lo, s_keff, 640); asc_loadalign(k5_hi, s_keff, 704);
    }

    __ubuf__ float* d0 = s_u;
    __ubuf__ float* d1 = s_u + 128;
    __ubuf__ float* d2 = s_u + 256;
    __ubuf__ float* d3 = s_u + 384;
    __ubuf__ float* d4 = s_u + 512;
    __ubuf__ float* d5 = s_u + 640;

    vector_float s_lo, s_hi;
    unpack_bf16_64(s_lo, s_bf16_in, 0,  m64);
    unpack_bf16_64(s_hi, s_bf16_in, 64, m64);

    asm volatile(".p2align 3\n\tsnop\n");
    #pragma unroll 1
    for (uint32_t v = 0u; v < HEAD_DIM - 1u; ++v) {
        const int32_t nxt_off = static_cast<int32_t>((v + 1u) * HEAD_DIM);
        vector_float p0 = v_mul(s_lo, k0_lo, m64);
        vector_float p1 = v_mul(s_lo, k1_lo, m64);
        vector_float p2 = v_mul(s_lo, k2_lo, m64);
        vector_float p3 = v_mul(s_lo, k3_lo, m64);
        vector_float p4 = v_mul(s_lo, k4_lo, m64);
        vector_float p5;
        if constexpr (ACC == 6u) { p5 = v_mul(s_lo, k5_lo, m64); }

        vector_float s_nxt_lo, s_nxt_hi;
        unpack_bf16_64(s_nxt_lo, s_bf16_in, nxt_off, m64);

        p0 = asc_fma(s_hi, k0_hi, p0, m64);
        p1 = asc_fma(s_hi, k1_hi, p1, m64);
        vector_float ra, rb;
        asc_reduce_sum(ra, p0, m64);
        asc_reduce_sum(rb, p1, m64);
        p2 = asc_fma(s_hi, k2_hi, p2, m64);
        p3 = asc_fma(s_hi, k3_hi, p3, m64);
        asc_storealign_1st(d0 + v, ra);
        asc_storealign_1st(d1 + v, rb);
        asc_reduce_sum(ra, p2, m64);
        asc_reduce_sum(rb, p3, m64);
        p4 = asc_fma(s_hi, k4_hi, p4, m64);
        if constexpr (ACC == 6u) { p5 = asc_fma(s_hi, k5_hi, p5, m64); }
        unpack_bf16_64(s_nxt_hi, s_bf16_in, nxt_off + 64, m64);
        asc_storealign_1st(d2 + v, ra);
        asc_storealign_1st(d3 + v, rb);
        asc_reduce_sum(ra, p4, m64);
        if constexpr (ACC == 6u) { asc_reduce_sum(rb, p5, m64); }
        asc_storealign_1st(d4 + v, ra);
        if constexpr (ACC == 6u) { asc_storealign_1st(d5 + v, rb); }

        s_lo = s_nxt_lo;
        s_hi = s_nxt_hi;
    }
    {
        constexpr uint32_t v = HEAD_DIM - 1u;
        vector_float p0 = asc_fma(s_hi, k0_hi, v_mul(s_lo, k0_lo, m64), m64);
        vector_float p1 = asc_fma(s_hi, k1_hi, v_mul(s_lo, k1_lo, m64), m64);
        vector_float p2 = asc_fma(s_hi, k2_hi, v_mul(s_lo, k2_lo, m64), m64);
        vector_float p3 = asc_fma(s_hi, k3_hi, v_mul(s_lo, k3_lo, m64), m64);
        vector_float p4 = asc_fma(s_hi, k4_hi, v_mul(s_lo, k4_lo, m64), m64);
        vector_float r0, r1, r2, r3, r4;
        asc_reduce_sum(r0, p0, m64); asc_storealign_1st(d0 + v, r0);
        asc_reduce_sum(r1, p1, m64); asc_storealign_1st(d1 + v, r1);
        asc_reduce_sum(r2, p2, m64); asc_storealign_1st(d2 + v, r2);
        asc_reduce_sum(r3, p3, m64); asc_storealign_1st(d3 + v, r3);
        asc_reduce_sum(r4, p4, m64); asc_storealign_1st(d4 + v, r4);
        if constexpr (ACC == 6u) {
            vector_float p5 = asc_fma(s_hi, k5_hi, v_mul(s_lo, k5_lo, m64), m64);
            vector_float r5;
            asc_reduce_sum(r5, p5, m64); asc_storealign_1st(d5 + v, r5);
        }
    }
    asc_mem_bar(VST_VLD);
}

// Compact Stage C2 __simd_vf__: 100% Register-Resident Triangular Solve (0 internal VST_VLD, 16 VRegs!)
template <uint32_t ACC>
static __simd_vf__ void rec_replay_a56_stagec2_vf(
    __ubuf__ float* s_u,
    __ubuf__ float* s_A,
    __ubuf__ const bf16* rawv_in,
    __ubuf__ const float* beta_in
) {
    static_assert(ACC == 5u || ACC == 6u, "ACC must be 5 or 6");
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    vector_float u0_lo, u0_hi, u1_lo, u1_hi, u2_lo, u2_hi, u3_lo, u3_hi, u4_lo, u4_hi, u5_lo, u5_hi;
    asc_loadalign(u0_lo, s_u,   0); asc_loadalign(u0_hi, s_u,  64);
    asc_loadalign(u1_lo, s_u, 128); asc_loadalign(u1_hi, s_u, 192);
    asc_loadalign(u2_lo, s_u, 256); asc_loadalign(u2_hi, s_u, 320);
    asc_loadalign(u3_lo, s_u, 384); asc_loadalign(u3_hi, s_u, 448);
    asc_loadalign(u4_lo, s_u, 512); asc_loadalign(u4_hi, s_u, 576);
    if constexpr (ACC == 6u) {
        asc_loadalign(u5_lo, s_u, 640); asc_loadalign(u5_hi, s_u, 704);
    }

    {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 0, m64); unpack_bf16_64(v_hi, rawv_in, 64, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 0u);
        asc_sub(u0_lo, v_lo, u0_lo, m64); asc_sub(u0_hi, v_hi, u0_hi, m64);
        asc_mul(u0_lo, u0_lo, bt, m64);   asc_mul(u0_hi, u0_hi, bt, m64);
        asc_storealign(s_u + 0, u0_lo, m64); asc_storealign(s_u + 64, u0_hi, m64);
        vector_float a1 = asc_loadalign_brc_elem(s_A +  8u + 0u);
        vector_float a2 = asc_loadalign_brc_elem(s_A + 16u + 0u);
        vector_float a3 = asc_loadalign_brc_elem(s_A + 24u + 0u);
        vector_float a4 = asc_loadalign_brc_elem(s_A + 32u + 0u);
        u1_lo = asc_fma(a1, u0_lo, u1_lo, m64); u1_hi = asc_fma(a1, u0_hi, u1_hi, m64);
        u2_lo = asc_fma(a2, u0_lo, u2_lo, m64); u2_hi = asc_fma(a2, u0_hi, u2_hi, m64);
        u3_lo = asc_fma(a3, u0_lo, u3_lo, m64); u3_hi = asc_fma(a3, u0_hi, u3_hi, m64);
        u4_lo = asc_fma(a4, u0_lo, u4_lo, m64); u4_hi = asc_fma(a4, u0_hi, u4_hi, m64);
        if constexpr (ACC == 6u) {
            vector_float a5 = asc_loadalign_brc_elem(s_A + 40u + 0u);
            u5_lo = asc_fma(a5, u0_lo, u5_lo, m64); u5_hi = asc_fma(a5, u0_hi, u5_hi, m64);
        }
    }
    {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 128, m64); unpack_bf16_64(v_hi, rawv_in, 192, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 1u);
        asc_sub(u1_lo, v_lo, u1_lo, m64); asc_sub(u1_hi, v_hi, u1_hi, m64);
        asc_mul(u1_lo, u1_lo, bt, m64);   asc_mul(u1_hi, u1_hi, bt, m64);
        asc_storealign(s_u + 128, u1_lo, m64); asc_storealign(s_u + 192, u1_hi, m64);
        vector_float a2 = asc_loadalign_brc_elem(s_A + 16u + 1u);
        vector_float a3 = asc_loadalign_brc_elem(s_A + 24u + 1u);
        vector_float a4 = asc_loadalign_brc_elem(s_A + 32u + 1u);
        u2_lo = asc_fma(a2, u1_lo, u2_lo, m64); u2_hi = asc_fma(a2, u1_hi, u2_hi, m64);
        u3_lo = asc_fma(a3, u1_lo, u3_lo, m64); u3_hi = asc_fma(a3, u1_hi, u3_hi, m64);
        u4_lo = asc_fma(a4, u1_lo, u4_lo, m64); u4_hi = asc_fma(a4, u1_hi, u4_hi, m64);
        if constexpr (ACC == 6u) {
            vector_float a5 = asc_loadalign_brc_elem(s_A + 40u + 1u);
            u5_lo = asc_fma(a5, u1_lo, u5_lo, m64); u5_hi = asc_fma(a5, u1_hi, u5_hi, m64);
        }
    }
    {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 256, m64); unpack_bf16_64(v_hi, rawv_in, 320, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 2u);
        asc_sub(u2_lo, v_lo, u2_lo, m64); asc_sub(u2_hi, v_hi, u2_hi, m64);
        asc_mul(u2_lo, u2_lo, bt, m64);   asc_mul(u2_hi, u2_hi, bt, m64);
        asc_storealign(s_u + 256, u2_lo, m64); asc_storealign(s_u + 320, u2_hi, m64);
        vector_float a3 = asc_loadalign_brc_elem(s_A + 24u + 2u);
        vector_float a4 = asc_loadalign_brc_elem(s_A + 32u + 2u);
        u3_lo = asc_fma(a3, u2_lo, u3_lo, m64); u3_hi = asc_fma(a3, u2_hi, u3_hi, m64);
        u4_lo = asc_fma(a4, u2_lo, u4_lo, m64); u4_hi = asc_fma(a4, u2_hi, u4_hi, m64);
        if constexpr (ACC == 6u) {
            vector_float a5 = asc_loadalign_brc_elem(s_A + 40u + 2u);
            u5_lo = asc_fma(a5, u2_lo, u5_lo, m64); u5_hi = asc_fma(a5, u2_hi, u5_hi, m64);
        }
    }
    {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 384, m64); unpack_bf16_64(v_hi, rawv_in, 448, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 3u);
        asc_sub(u3_lo, v_lo, u3_lo, m64); asc_sub(u3_hi, v_hi, u3_hi, m64);
        asc_mul(u3_lo, u3_lo, bt, m64);   asc_mul(u3_hi, u3_hi, bt, m64);
        asc_storealign(s_u + 384, u3_lo, m64); asc_storealign(s_u + 448, u3_hi, m64);
        vector_float a4 = asc_loadalign_brc_elem(s_A + 32u + 3u);
        u4_lo = asc_fma(a4, u3_lo, u4_lo, m64); u4_hi = asc_fma(a4, u3_hi, u4_hi, m64);
        if constexpr (ACC == 6u) {
            vector_float a5 = asc_loadalign_brc_elem(s_A + 40u + 3u);
            u5_lo = asc_fma(a5, u3_lo, u5_lo, m64); u5_hi = asc_fma(a5, u3_hi, u5_hi, m64);
        }
    }
    {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 512, m64); unpack_bf16_64(v_hi, rawv_in, 576, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 4u);
        asc_sub(u4_lo, v_lo, u4_lo, m64); asc_sub(u4_hi, v_hi, u4_hi, m64);
        asc_mul(u4_lo, u4_lo, bt, m64);   asc_mul(u4_hi, u4_hi, bt, m64);
        asc_storealign(s_u + 512, u4_lo, m64); asc_storealign(s_u + 576, u4_hi, m64);
        if constexpr (ACC == 6u) {
            vector_float a5 = asc_loadalign_brc_elem(s_A + 40u + 4u);
            u5_lo = asc_fma(a5, u4_lo, u5_lo, m64); u5_hi = asc_fma(a5, u4_hi, u5_hi, m64);
        }
    }
    if constexpr (ACC == 6u) {
        vector_float v_lo, v_hi;
        unpack_bf16_64(v_lo, rawv_in, 640, m64); unpack_bf16_64(v_hi, rawv_in, 704, m64);
        vector_float bt = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + 5u);
        asc_sub(u5_lo, v_lo, u5_lo, m64); asc_sub(u5_hi, v_hi, u5_hi, m64);
        asc_mul(u5_lo, u5_lo, bt, m64);   asc_mul(u5_hi, u5_hi, bt, m64);
        asc_storealign(s_u + 640, u5_lo, m64); asc_storealign(s_u + 704, u5_hi, m64);
    }
    asc_mem_bar(VST_VLD);
}

// Compact Software-Pipelined Stage E __simd_vf__ (hides 4-cycle VLDS+VSHLI RAW across da4/da5 FMA!)
template <uint32_t ACC>
static __simd_vf__ __attribute__((aligned(8))) void rec_replay_a56_stagee_vf(
    __ubuf__ bf16* s_bf16_inout,
    __ubuf__ const float* s_kend,
    __ubuf__ const float* s_dec,
    __ubuf__ const float* s_delta
) {
    static_assert(ACC == 5u || ACC == 6u, "ACC must be 5 or 6");
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    vector_float dec_lo, dec_hi;
    vector_float k0_lo, k0_hi, k1_lo, k1_hi, k2_lo, k2_hi, k3_lo, k3_hi, k4_lo, k4_hi, k5_lo, k5_hi;
    asc_loadalign(dec_lo, const_cast<__ubuf__ float*>(s_dec),  0);
    asc_loadalign(dec_hi, const_cast<__ubuf__ float*>(s_dec), 64);
    asc_loadalign(k0_lo, const_cast<__ubuf__ float*>(s_kend),   0);
    asc_loadalign(k0_hi, const_cast<__ubuf__ float*>(s_kend),  64);
    asc_loadalign(k1_lo, const_cast<__ubuf__ float*>(s_kend), 128);
    asc_loadalign(k1_hi, const_cast<__ubuf__ float*>(s_kend), 192);
    asc_loadalign(k2_lo, const_cast<__ubuf__ float*>(s_kend), 256);
    asc_loadalign(k2_hi, const_cast<__ubuf__ float*>(s_kend), 320);
    asc_loadalign(k3_lo, const_cast<__ubuf__ float*>(s_kend), 384);
    asc_loadalign(k3_hi, const_cast<__ubuf__ float*>(s_kend), 448);
    asc_loadalign(k4_lo, const_cast<__ubuf__ float*>(s_kend), 512);
    asc_loadalign(k4_hi, const_cast<__ubuf__ float*>(s_kend), 576);
    if constexpr (ACC == 6u) {
        asc_loadalign(k5_lo, const_cast<__ubuf__ float*>(s_kend), 640);
        asc_loadalign(k5_hi, const_cast<__ubuf__ float*>(s_kend), 704);
    }

    __ubuf__ float* du = const_cast<__ubuf__ float*>(s_delta);

    vector_float s0_lo, s0_hi, s1_lo, s1_hi;
    unpack_bf16_64(s0_lo, s_bf16_inout,   0, m64);
    unpack_bf16_64(s0_hi, s_bf16_inout,  64, m64);
    unpack_bf16_64(s1_lo, s_bf16_inout, 128, m64);
    unpack_bf16_64(s1_hi, s_bf16_inout, 192, m64);

    asm volatile(".p2align 3\n");
    #pragma unroll 1
    for (uint32_t v = 0u; v < HEAD_DIM - 2u; v += 2u) {
        const int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        const int32_t r1 = r0 + 128;
        const int32_t rn0 = r0 + 256;
        const int32_t rn1 = r0 + 384;

        vector_float da0 = asc_loadalign_brc_elem(du + v);
        vector_float db0 = asc_loadalign_brc_elem(du + v + 1u);
        vector_float da1 = asc_loadalign_brc_elem(du + 128u + v);
        vector_float db1 = asc_loadalign_brc_elem(du + 128u + v + 1u);

        asc_mul(s0_lo, s0_lo, dec_lo, m64); asc_mul(s0_hi, s0_hi, dec_hi, m64);
        asc_mul(s1_lo, s1_lo, dec_lo, m64); asc_mul(s1_hi, s1_hi, dec_hi, m64);

        s0_lo = asc_fma(da0, k0_lo, s0_lo, m64); s0_hi = asc_fma(da0, k0_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k0_lo, s1_lo, m64); s1_hi = asc_fma(db0, k0_hi, s1_hi, m64);
        da0 = asc_loadalign_brc_elem(du + 256u + v);
        db0 = asc_loadalign_brc_elem(du + 256u + v + 1u);

        s0_lo = asc_fma(da1, k1_lo, s0_lo, m64); s0_hi = asc_fma(da1, k1_hi, s0_hi, m64);
        s1_lo = asc_fma(db1, k1_lo, s1_lo, m64); s1_hi = asc_fma(db1, k1_hi, s1_hi, m64);
        da1 = asc_loadalign_brc_elem(du + 384u + v);
        db1 = asc_loadalign_brc_elem(du + 384u + v + 1u);

        s0_lo = asc_fma(da0, k2_lo, s0_lo, m64); s0_hi = asc_fma(da0, k2_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k2_lo, s1_lo, m64); s1_hi = asc_fma(db0, k2_hi, s1_hi, m64);
        da0 = asc_loadalign_brc_elem(du + 512u + v);
        db0 = asc_loadalign_brc_elem(du + 512u + v + 1u);

        vector_float sn0_lo, sn0_hi, sn1_lo, sn1_hi;
        unpack_bf16_64(sn0_lo, s_bf16_inout, rn0,      m64);
        unpack_bf16_64(sn0_hi, s_bf16_inout, rn0 + 64, m64);

        s0_lo = asc_fma(da1, k3_lo, s0_lo, m64); s0_hi = asc_fma(da1, k3_hi, s0_hi, m64);
        s1_lo = asc_fma(db1, k3_lo, s1_lo, m64); s1_hi = asc_fma(db1, k3_hi, s1_hi, m64);
        if constexpr (ACC == 6u) {
            da1 = asc_loadalign_brc_elem(du + 640u + v);
            db1 = asc_loadalign_brc_elem(du + 640u + v + 1u);
        }

        unpack_bf16_64(sn1_lo, s_bf16_inout, rn1,      m64);
        unpack_bf16_64(sn1_hi, s_bf16_inout, rn1 + 64, m64);

        s0_lo = asc_fma(da0, k4_lo, s0_lo, m64); s0_hi = asc_fma(da0, k4_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k4_lo, s1_lo, m64); s1_hi = asc_fma(db0, k4_hi, s1_hi, m64);

        if constexpr (ACC == 6u) {
            s0_lo = asc_fma(da1, k5_lo, s0_lo, m64); s0_hi = asc_fma(da1, k5_hi, s0_hi, m64);
            s1_lo = asc_fma(db1, k5_lo, s1_lo, m64); s1_hi = asc_fma(db1, k5_hi, s1_hi, m64);
        }

        store_bf16_128(s_bf16_inout, r0, s0_lo, s0_hi, m64);
        store_bf16_128(s_bf16_inout, r1, s1_lo, s1_hi, m64);

        s0_lo = sn0_lo; s0_hi = sn0_hi;
        s1_lo = sn1_lo; s1_hi = sn1_hi;
    }
    {
        constexpr uint32_t v = HEAD_DIM - 2u;
        constexpr int32_t r0 = static_cast<int32_t>(v * HEAD_DIM);
        constexpr int32_t r1 = r0 + 128;
        vector_float da0 = asc_loadalign_brc_elem(du + v);
        vector_float db0 = asc_loadalign_brc_elem(du + v + 1u);
        vector_float da1 = asc_loadalign_brc_elem(du + 128u + v);
        vector_float db1 = asc_loadalign_brc_elem(du + 128u + v + 1u);
        asc_mul(s0_lo, s0_lo, dec_lo, m64); asc_mul(s0_hi, s0_hi, dec_hi, m64);
        asc_mul(s1_lo, s1_lo, dec_lo, m64); asc_mul(s1_hi, s1_hi, dec_hi, m64);
        s0_lo = asc_fma(da0, k0_lo, s0_lo, m64); s0_hi = asc_fma(da0, k0_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k0_lo, s1_lo, m64); s1_hi = asc_fma(db0, k0_hi, s1_hi, m64);
        da0 = asc_loadalign_brc_elem(du + 256u + v); db0 = asc_loadalign_brc_elem(du + 256u + v + 1u);
        s0_lo = asc_fma(da1, k1_lo, s0_lo, m64); s0_hi = asc_fma(da1, k1_hi, s0_hi, m64);
        s1_lo = asc_fma(db1, k1_lo, s1_lo, m64); s1_hi = asc_fma(db1, k1_hi, s1_hi, m64);
        da1 = asc_loadalign_brc_elem(du + 384u + v); db1 = asc_loadalign_brc_elem(du + 384u + v + 1u);
        s0_lo = asc_fma(da0, k2_lo, s0_lo, m64); s0_hi = asc_fma(da0, k2_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k2_lo, s1_lo, m64); s1_hi = asc_fma(db0, k2_hi, s1_hi, m64);
        da0 = asc_loadalign_brc_elem(du + 512u + v); db0 = asc_loadalign_brc_elem(du + 512u + v + 1u);
        s0_lo = asc_fma(da1, k3_lo, s0_lo, m64); s0_hi = asc_fma(da1, k3_hi, s0_hi, m64);
        s1_lo = asc_fma(db1, k3_lo, s1_lo, m64); s1_hi = asc_fma(db1, k3_hi, s1_hi, m64);
        if constexpr (ACC == 6u) {
            da1 = asc_loadalign_brc_elem(du + 640u + v); db1 = asc_loadalign_brc_elem(du + 640u + v + 1u);
        }
        s0_lo = asc_fma(da0, k4_lo, s0_lo, m64); s0_hi = asc_fma(da0, k4_hi, s0_hi, m64);
        s1_lo = asc_fma(db0, k4_lo, s1_lo, m64); s1_hi = asc_fma(db0, k4_hi, s1_hi, m64);
        if constexpr (ACC == 6u) {
            s0_lo = asc_fma(da1, k5_lo, s0_lo, m64); s0_hi = asc_fma(da1, k5_hi, s0_hi, m64);
            s1_lo = asc_fma(db1, k5_lo, s1_lo, m64); s1_hi = asc_fma(db1, k5_hi, s1_hi, m64);
        }
        store_bf16_128(s_bf16_inout, r0, s0_lo, s0_hi, m64);
        store_bf16_128(s_bf16_inout, r1, s1_lo, s1_hi, m64);
    }
}

template <uint32_t ACC>
static __aicore__ __attribute__((noinline, aligned(8))) void rec_replay_a56_prep_run(
    __ubuf__ float* scratch,
    __ubuf__ const bf16* rawk_in,
    __ubuf__ const float* gk_in
) {
    rec_replay_a56_prep_vf<ACC>(scratch, rawk_in, gk_in);
}

template <uint32_t ACC>
static __aicore__ __attribute__((noinline, aligned(8))) void rec_replay_a56_stageb_run(
    __ubuf__ const bf16* s_bf16_in,
    __ubuf__ float* s_keff,
    __ubuf__ float* s_u
) {
    rec_replay_a56_stageb_vf<ACC>(s_bf16_in, s_keff, s_u);
}

template <uint32_t ACC>
static __aicore__ __attribute__((noinline, aligned(8))) void rec_replay_a56_stagec2_run(
    __ubuf__ float* s_u,
    __ubuf__ float* s_A,
    __ubuf__ const bf16* rawv_in,
    __ubuf__ const float* beta_in
) {
    rec_replay_a56_stagec2_vf<ACC>(s_u, s_A, rawv_in, beta_in);
}

template <uint32_t ACC>
static __aicore__ __attribute__((noinline, aligned(8))) void rec_replay_a56_stagee_run(
    __ubuf__ bf16* s_bf16_inout,
    __ubuf__ const float* s_kend,
    __ubuf__ const float* s_dec,
    __ubuf__ const float* s_delta
) {
    rec_replay_a56_stagee_vf<ACC>(s_bf16_inout, s_kend, s_dec, s_delta);
}

template <uint32_t ACC>
__aicore__ inline void rec_replay_chunk_a56_bf16_vf(
    __ubuf__ bf16* s_bf16_inout,
    __ubuf__ float* scratch,
    __ubuf__ const bf16* rawk_in,
    __ubuf__ const bf16* rawv_in,
    __ubuf__ const float* gk_in,
    __ubuf__ const float* beta_in
) {
    rec_replay_a56_prep_run<ACC>(scratch, rawk_in, gk_in);
    rec_replay_a56_stageb_run<ACC>(s_bf16_inout, scratch + 768u, scratch + 1536u);
    rec_replay_a56_stagec2_run<ACC>(scratch + 1536u, scratch + 2432u, rawv_in, beta_in);
    rec_replay_a56_stagee_run<ACC>(s_bf16_inout, scratch, scratch + 2304u, scratch + 1536u);
}
#endif

template <bool IsFp16 = false>
static __simd_vf__ void rec_replay_chunk_bf16_vf(
    __ubuf__ bf16* s_bf16_inout,     // [128, 128] BF16 or FP16 (read H_0, overwrite row-by-row with H_final)
    __ubuf__ float* scratch,         // 64 KB free wr_slot (>= 16.5 KB used)
    __ubuf__ const bf16* rawk_in,    // [acc, 128] BF16
    __ubuf__ const bf16* rawv_in,    // [acc, 128] BF16
    __ubuf__ const float* gk_in,     // [acc, 128] FP32
    __ubuf__ const float* beta_in,   // [acc]      FP32
    uint32_t acc                     // 1 <= acc <= 6
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1  = asc_create_mask_b32(PAT_VL8);

    // Scratch layout inside 64 KB wr_slot (16.25 KB total):
    //   [0    .. 1024): s_kinv [6, 128] (k_hat[t]*exp(-G[t]) for t<acc-1; k_hat[acc-1] on last!)
    //   [1024 .. 1152): s_dec  [128]    (dec_tot = exp(G[acc-1]) saved from Stage A -> 0 VEXP in Stage D!)
    //   [2048 .. 3072): s_keff [6, 128] (k_eff[t] in B/C1, overwritten with k_end[t] in D)
    //   [3072 .. 4096): s_u    [6, 128] (u[t] in B, overwritten in-place with delta[t] in C)
    //   [4096 .. 4160): s_A    [6, 8]
    __ubuf__ float* s_kinv = scratch;
    __ubuf__ float* s_dec  = scratch + 1024u;
    __ubuf__ float* s_keff = scratch + 2048u;
    __ubuf__ float* s_u    = scratch + 3072u;
    __ubuf__ float* s_A    = scratch + 4096u;

    // Stage A: K L2-norm + cumulative log-decay G_t + k_eff_t = k_hat_t*exp(G_t) + k_inv_t = k_hat_t*exp(-G_t)
    {
        vector_float one, G_lo, G_hi;
        asc_duplicate_scalar(one, 1.0f);
        asc_duplicate_scalar(G_lo, 0.0f);
        asc_duplicate_scalar(G_hi, 0.0f);

        for (uint32_t t = 0u; t < acc; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float k_lo, k_hi;
            unpack_bf16_64(k_lo, rawk_in, t_off, m64);
            unpack_bf16_64(k_hi, rawk_in, t_off + 64, m64);

            vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
            vector_float ksum, kinv;
            asc_reduce_sum(ksum, ksq, m64);
            asc_add_scalar(ksum, ksum, QK_L2NORM_EPS, m1);
            asc_sqrt(ksum, ksum, m1);
            asc_div(ksum, one, ksum, m1);
            asc_duplicate(kinv, ksum, m64);
            asc_mul(k_lo, k_lo, kinv, m64);
            asc_mul(k_hi, k_hi, kinv, m64);

            vector_float g_lo, g_hi, eG_lo, eG_hi;
            asc_loadalign(g_lo, const_cast<__ubuf__ float*>(gk_in), t_off);
            asc_loadalign(g_hi, const_cast<__ubuf__ float*>(gk_in), t_off + 64);
            asc_add(G_lo, G_lo, g_lo, m64);
            asc_add(G_hi, G_hi, g_hi, m64);

            asc_exp(eG_lo, G_lo, m64);
            asc_exp(eG_hi, G_hi, m64);
            asc_storealign(s_keff + t_off,      v_mul(k_lo, eG_lo, m64), m64);
            asc_storealign(s_keff + t_off + 64, v_mul(k_hi, eG_hi, m64), m64);

            if (t + 1u < acc) {
                vector_float nG_lo, nG_hi, invG_lo, invG_hi;
                asc_neg(nG_lo, G_lo, m64);
                asc_neg(nG_hi, G_hi, m64);
                asc_exp(invG_lo, nG_lo, m64);
                asc_exp(invG_hi, nG_hi, m64);
                asc_storealign(s_kinv + t_off,      v_mul(k_lo, invG_lo, m64), m64);
                asc_storealign(s_kinv + t_off + 64, v_mul(k_hi, invG_hi, m64), m64);
            } else {
                asc_storealign(s_kinv + t_off,      k_lo, m64);
                asc_storealign(s_kinv + t_off + 64, k_hi, m64);
                asc_storealign(s_dec,               eG_lo, m64);
                asc_storealign(s_dec + 64,          eG_hi, m64);
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Stage B: Read-Only H_0 @ K_eff[0..acc-1] in 1 single pass (BF16 or FP16, 0 spills!)
    rec_replay_chunk_stage_b<IsFp16>(s_bf16_inout, s_keff, s_u, acc, m64);

    // Stage C1: Zero-VEXP Factorized Intra-Chunk Coupling A[t, j] = <K_inv[j], K_eff[t]>
    // NOTE: Start t at 0u (matching Stage C2) so BiSheng never CSE-aliases s_A+32 across C1/C2!
    {
        for (uint32_t t = 0u; t < acc; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float kt_lo, kt_hi;
            asc_loadalign(kt_lo, s_keff, t_off);
            asc_loadalign(kt_hi, s_keff, t_off + 64);
            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float kj_lo, kj_hi;
                asc_loadalign(kj_lo, s_kinv, j_off);
                asc_loadalign(kj_hi, s_kinv, j_off + 64);
                vector_float pa = asc_fma(kj_hi, kt_hi, v_mul(kj_lo, kt_lo, m64), m64);
                vector_float ra;
                asc_reduce_sum(ra, pa, m64);
                asc_storealign_1st(s_A + t * 8u + j, ra);
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Stage C2: Forward substitution -> overwrite s_u[t] in-place with delta[t]
    // NOTE: Keep compact loop so BiSheng preserves all 17 hardware VLOOPs in Stage B & Stage E!
    {
        for (uint32_t t = 0u; t < acc; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float kv_lo, kv_hi;
            asc_loadalign(kv_lo, s_u, t_off);
            asc_loadalign(kv_hi, s_u, t_off + 64);
            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float a_v = asc_loadalign_brc_elem(s_A + t * 8u + j);
                vector_float dj_lo, dj_hi;
                asc_loadalign(dj_lo, s_u, j_off);
                asc_loadalign(dj_hi, s_u, j_off + 64);
                kv_lo = asc_fma(a_v, dj_lo, kv_lo, m64);
                kv_hi = asc_fma(a_v, dj_hi, kv_hi, m64);
            }
            vector_float v_lo, v_hi, d_lo, d_hi;
            unpack_bf16_64(v_lo, rawv_in, t_off, m64);
            unpack_bf16_64(v_hi, rawv_in, t_off + 64, m64);
            vector_float beta_v = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_in) + t);
            asc_sub(d_lo, v_lo, kv_lo, m64);
            asc_sub(d_hi, v_hi, kv_hi, m64);
            asc_mul(d_lo, d_lo, beta_v, m64);
            asc_mul(d_hi, d_hi, beta_v, m64);
            asc_storealign(s_u + t_off, d_lo, m64);
            asc_storealign(s_u + t_off + 64, d_hi, m64);
            asc_mem_bar(VST_VLD);
        }
    }

    // Stage D: Zero-VEXP Factorized k_end[t] = K_inv[t] * dec_tot (overwrites s_keff!)
    vector_float dec_lo, dec_hi;
    {
        asc_loadalign(dec_lo, s_dec, 0);
        asc_loadalign(dec_hi, s_dec, 64);

        for (uint32_t t = 0u; t < acc; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float k_lo, k_hi;
            asc_loadalign(k_lo, s_kinv, t_off);
            asc_loadalign(k_hi, s_kinv, t_off + 64);
            if (t + 1u < acc) {
                asc_mul(k_lo, k_lo, dec_lo, m64);
                asc_mul(k_hi, k_hi, dec_hi, m64);
            }
            asc_storealign(s_keff + t_off,      k_lo, m64);
            asc_storealign(s_keff + t_off + 64, k_hi, m64);
        }
    }
    asc_mem_bar(VST_VLD);

    // Stage E: 1 single fused FP32 pass over H_0 BF16/FP16 -> overwrite in-place with BF16/FP16(H_final) (0 spills!)
    rec_replay_chunk_stage_e<IsFp16>(s_bf16_inout, s_keff, s_u, acc, dec_lo, dec_hi, m64);
}

// =============================================================================
// Phase 2 AIV Driver: Double-Buffered Ping-Pong Recurrent KDA over an item range
//   Item ordering:
//     - head_major == true : item = h * b_count + b_local  (enables Head-Panel O_proj overlap on G=1!)
//     - head_major == false: item = b_local * N + h        (enables M-tile O_proj overlap!)
//   Overlaps:
//     - MTE3(snapshot t) 100% hidden behind PIPE_V(token t+1) via state_buf[2]!
//     - MTE3(final snapshot + y_gated of item i) 100% overlapped with MTE2(init state + io of item i+1)!
// =============================================================================
__aicore__ inline bool resolve_legacy_init_state_elem(
    const MegaKdaParams& p,
    uint32_t b_abs,
    uint32_t head,
    uint64_t& init_elem_out
) {
    if (batch_eff_steps(p, b_abs) == 0u) {
        return false;
    }
    if (p.initial_state_indices != nullptr) {
        const int32_t init_slot = load_init_slot(p, b_abs);
        if (!is_valid_slot(init_slot, p.pad_slot_id)) {
            return false;
        }
        init_elem_out =
            static_cast<uint64_t>(init_slot) * p.stride_init_slot +
            static_cast<uint64_t>(head) * (HEAD_DIM * HEAD_DIM);
        return true;
    }
    const int32_t acc = load_num_acc(p, b_abs);
    uint32_t init_t = (acc > 0) ? static_cast<uint32_t>(acc - 1) : 0u;
    if (init_t >= p.S) init_t = p.S - 1u;
    if (p.rec_state_is_5d != 0u) {
        const int32_t init_slot = load_ssm_slot(p, b_abs, b_abs);
        if (!is_valid_slot(init_slot, p.pad_slot_id)) {
            return false;
        }
        init_elem_out =
            static_cast<uint64_t>(init_slot) * p.stride_rec_slot +
            static_cast<uint64_t>(init_t) * p.stride_rec_step +
            static_cast<uint64_t>(head) * (HEAD_DIM * HEAD_DIM);
        return true;
    }
    const int32_t init_slot = load_ssm_slot(p, b_abs, b_abs * p.S + init_t);
    if (!is_valid_slot(init_slot, p.pad_slot_id)) {
        return false;
    }
    init_elem_out =
        static_cast<uint64_t>(init_slot) * p.stride_rec_slot +
        static_cast<uint64_t>(head) * (HEAD_DIM * HEAD_DIM);
    return true;
}

__aicore__ inline bool resolve_legacy_out_state_elem(
    const MegaKdaParams& p,
    uint32_t b_abs,
    uint32_t head,
    uint32_t t,
    bool has_out_5d,
    uint64_t out_5d_base,
    uint64_t& dst_elem_out
) {
    if (p.rec_state_is_5d != 0u) {
        if (!has_out_5d) {
            return false;
        }
        dst_elem_out = out_5d_base + static_cast<uint64_t>(t) * p.stride_rec_step;
        return true;
    }
    const int32_t out_slot = load_ssm_slot_checked(p, b_abs * p.S + t);
    if (!is_valid_slot(out_slot, p.pad_slot_id)) {
        return false;
    }
    dst_elem_out =
        static_cast<uint64_t>(out_slot) * p.stride_rec_slot +
        static_cast<uint64_t>(head) * (HEAD_DIM * HEAD_DIM);
    return true;
}

template <bool HasExtGate, bool FusedConv = false, bool AllowRecScna = false>
__aicore__ inline void aiv_issue_rec_item_prefetch(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t io_slot,
    uint32_t st_slot,
    __gm__ const bf16* ws_q,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_local,
    uint32_t head,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u
) {
    const uint32_t S = p.S;
    const uint32_t b_abs = b_group_start + b_local;
    const uint64_t row_off_ws = static_cast<uint64_t>(b_local) * S * p.P + static_cast<uint64_t>(head) * HEAD_DIM;
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);

    if constexpr (FusedConv) {
        const int32_t conv_slot = load_conv_slot(p, b_abs);
        const uint32_t eff_s = batch_eff_steps(p, b_abs);
        if (is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u)) {
            const int32_t conv_acc = load_conv_acc(p, b_abs);
            const uint32_t hist_off = clamp_conv_hist_off(conv_acc, p.conv_state_len);
            const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
            const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
            const uint64_t raw_panel_cols = static_cast<uint64_t>(3u * panel_n * HEAD_DIM);
            const uint64_t raw_row_stride_bytes = raw_panel_cols * sizeof(bf16);
            __ubuf__ uint8_t* st_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[st_slot]);
            __gm__ const bf16* conv_st_gm = to_gm_ptr<const bf16>(p.conv_state);
            #pragma unroll
            for (uint32_t br = 0u; br < 3u; ++br) {
                __ubuf__ bf16* hist_dst =
                    reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                __ubuf__ void* w_dst =
                    static_cast<__ubuf__ void*>(st_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE);
                aiv_load_conv_weight(w_dst, p, br, head);
                const uint64_t conv_ch_off =
                    (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
                const uint64_t st_elem =
                    static_cast<uint64_t>(conv_slot) * p.stride_conv_slot +
                    static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
                asc_copy_gm2ub_align(
                    hist_dst, const_cast<__gm__ bf16*>(conv_st_gm + st_elem),
                    3u, ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    conv_row_stride_bytes, ROW_BYTES);
                const uint32_t raw_ch_off = (br * panel_n + (head - panel_h0)) * HEAD_DIM;
                const uint64_t raw_elem = static_cast<uint64_t>(b_local) * S * raw_panel_cols + raw_ch_off;
                const asc_load_l2_cache_mode raw_l2 =
                    (AllowRecScna && FusedConv && (CCE_MEGA_KDA_TU_ROLE != 1) && (p.B >= 24u))
                        ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
                asc_copy_gm2ub_align(
                    hist_dst + 3u * HEAD_DIM,
                    const_cast<__gm__ bf16*>(raw_panel_bf16_gm + raw_elem),
                    S, ROW_BYTES, 0u, 0u, false,
                    raw_l2,
                    raw_row_stride_bytes, ROW_BYTES);
            }
        }
    }

    // 1. Load initial recurrent state [128, 128] (FP32 64 KB or BF16 32 KB) into state_buf[st_slot]
    //    Supports single-pool 4D/5D recurrent_state AND zero-copy dual-pool initial_state_source!
    uint64_t state_elem = 0ull;
    if (!resolve_legacy_init_state_elem(p, b_abs, head, state_elem)) {
        return;  // Padded/null request row: prevent HBM underflow & protect pad slot!
    }
    const bool schb_l2_hot =
        (p.rec_state_is_bf16 != 0u) && (static_cast<uint64_t>(p.B) * p.S * p.N <= 3072ull);
    const asc_load_l2_cache_mode st_l2 =
        (((p.runtime_flags & MKDA_FLAG_STATE_L2_NORMAL) != 0u) || schb_l2_hot)
            ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    if (p.init_state_is_bf16 != 0u) {
        __gm__ const bf16* init_state_bf16_gm = to_gm_ptr<const bf16>(p.initial_state_source);
        constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[st_slot]),
            const_cast<__gm__ bf16*>(init_state_bf16_gm + state_elem),
            1u, STATE_BF16_BYTES,
            0u, 0u, false, st_l2,
            STATE_BF16_BYTES, STATE_BF16_BYTES);
    } else {
        __gm__ const float* init_state_gm = to_gm_ptr<const float>(p.initial_state_source);
        asc_copy_gm2ub_align(
            ub.state_buf[st_slot],
            const_cast<__gm__ float*>(init_state_gm + state_elem),
            1u, HEAD_DIM * HEAD_DIM * sizeof(float),
            0u, 0u, false, st_l2,
            HEAD_DIM * HEAD_DIM * sizeof(float), HEAD_DIM * HEAD_DIM * sizeof(float));
    }

    // 2. Load Q, K, V, decay, gate [S, 128] BF16 + beta [S, N_pad] BF16 + dt_bias [128] FP32
    //    K and V are head-major [N, group_rows, 128] => single contiguous 2 KB burst each!
    if constexpr (!FusedConv) {
        const uint64_t kv_off_ws =
            (static_cast<uint64_t>(head) * p.group_rows + static_cast<uint64_t>(b_local) * S) * HEAD_DIM;
        const uint32_t seq_bytes = S * ROW_BYTES;

        asc_copy_gm2ub_align(
            ub.io[io_slot].q, const_cast<__gm__ bf16*>(ws_q + row_off_ws),
            S, ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            ws_stride_bytes, ROW_BYTES);
        asc_copy_gm2ub_align(
            ub.io[io_slot].k, const_cast<__gm__ bf16*>(ws_k + kv_off_ws),
            1u, seq_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            seq_bytes, seq_bytes);
        asc_copy_gm2ub_align(
            ub.io[io_slot].v, const_cast<__gm__ bf16*>(ws_v + kv_off_ws),
            1u, seq_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            seq_bytes, seq_bytes);
    }
    const asc_load_l2_cache_mode sc_l2_rec =
        (AllowRecScna && FusedConv && (CCE_MEGA_KDA_TU_ROLE != 1) && (p.B >= 24u))
            ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
            : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    asc_copy_gm2ub_align(
        ub.io[io_slot].decay, const_cast<__gm__ bf16*>(ws_decay + row_off_ws),
        S, ROW_BYTES, 0u, 0u, false, sc_l2_rec,
        ws_stride_bytes, ROW_BYTES);

    __gm__ const bf16* gate_src = nullptr;
    uint64_t gate_stride_bytes = ws_stride_bytes;
    asc_load_l2_cache_mode gate_l2_rec = sc_l2_rec;
    if constexpr (HasExtGate) {
        gate_src = to_gm_ptr<const bf16>(p.ext_output_gate) +
                   static_cast<uint64_t>(b_abs) * S * p.stride_ext_gate_row +
                   static_cast<uint64_t>(head) * HEAD_DIM;
        gate_stride_bytes = p.stride_ext_gate_row * sizeof(bf16);
        gate_l2_rec = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    } else {
        gate_src = ws_gate + row_off_ws;
    }
    asc_copy_gm2ub_align(
        ub.io[io_slot].gate, const_cast<__gm__ bf16*>(gate_src),
        S, ROW_BYTES, 0u, 0u, false, gate_l2_rec,
        gate_stride_bytes, ROW_BYTES);

    constexpr uint32_t BETA_SLICE_BYTES = FRACTAL_W * sizeof(bf16);
    const uint32_t beta_h0 = head & ~(FRACTAL_W - 1u);
    if (p.N_pad == FRACTAL_W) {
        const uint32_t beta_bytes = S * BETA_SLICE_BYTES;
        asc_copy_gm2ub_align(
            ub.io[io_slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * FRACTAL_W),
            1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_bytes, beta_bytes);
    } else {
        const uint64_t beta_stride_bytes = static_cast<uint64_t>(p.N_pad) * sizeof(bf16);
        asc_copy_gm2ub_align(
            ub.io[io_slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * p.N_pad + beta_h0),
            S, BETA_SLICE_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_stride_bytes, BETA_SLICE_BYTES);
    }

    if (p.dt_bias_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.io[io_slot].dt_bias),
            to_gm_ptr<bf16>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(bf16), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(bf16), HEAD_DIM * sizeof(bf16));
    } else {
        asc_copy_gm2ub_align(
            ub.io[io_slot].dt_bias,
            to_gm_ptr<float>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(float), HEAD_DIM * sizeof(float));
    }
}

__aicore__ inline void decode_rec_item(
    uint32_t item, uint32_t b_count, uint32_t N, bool head_major, uint32_t& b_local, uint32_t& head
) {
    if (head_major) {
        head = item / b_count;
        b_local = item - head * b_count;
    } else {
        b_local = item / N;
        head = item - b_local * N;
    }
}

// =============================================================================
// MegaKDA v6.0 MXFP8 (W8A8) AIV Dynamic BF16 -> fp8_e4m3fn + e8m0 Quantizers
//   Canonical quant_bf16_to_mxfp8_chunk256_vf lives in mega_kda_hw_guards.h (G6).
// =============================================================================

// In-place quantize ub.y_gated[y_slot] ([S, 128] BF16) -> FP8 [0..S*128 B) + 32B-strided scales at [+2048 B..) in 1 VF!
__aicore__ inline void aiv_quant_ygated_inplace(
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t y_slot,
    uint32_t S,
    uint32_t scale_alg
) {
    if ((S & 1u) != 0u) {
        conv1d_zero_seq_vf(ub.y_gated[y_slot] + S * HEAD_DIM, 1u);
    }
    const uint32_t n_chunks = (S + 1u) >> 1u;
    __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
    __ubuf__ uint32_t* dst_sc_32b =
        reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
    quant_bf16_to_mxfp8_chunk256_vf<true>(
        dst_fp8, ub.yg_scale[y_slot], ub.y_gated[y_slot],
        reinterpret_cast<__ubuf__ uint16_t*>(ub.delta_buf),
        n_chunks, scale_alg, dst_sc_32b, S);
}

template <bool YgOutNZ = false>
__aicore__ inline void aiv_store_ygated_mxfp8_to_ws(
    __gm__ fp8* ws_yg_fp8,
    __gm__ uint8_t* ws_yg_scale,
    __ubuf__ bf16* y_ub_base,
    uint32_t b_cur,
    uint32_t h_cur,
    uint32_t b_count,
    uint32_t S,
    uint32_t P
) {
    if constexpr (YgOutNZ) {
        // FP8 FRACTAL_NZ [P/32, m_pad, 32]: HEAD_DIM=128 = 4 fractals x 32 bytes
        const uint64_t m_pad_rows = ((static_cast<uint64_t>(b_count) * S + 15ull) / 16ull) * 16ull;
        const uint64_t kf_base = static_cast<uint64_t>(h_cur) * 4ull;
        const uint64_t m_off = static_cast<uint64_t>(b_cur) * S;
        __ubuf__ fp8* fp8_ub = reinterpret_cast<__ubuf__ fp8*>(y_ub_base);
        #pragma unroll
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint64_t dst_el = ((kf_base + f) * m_pad_rows + m_off) * 32ull;
            asc_copy_ub2gm_align(
                ws_yg_fp8 + dst_el,
                fp8_ub + f * 32u,
                S, 32u,
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                32ull, HEAD_DIM);
        }
    } else {
        (void)b_count;
        const uint64_t fp8_off =
            static_cast<uint64_t>(b_cur) * S * P + static_cast<uint64_t>(h_cur) * HEAD_DIM;
        asc_copy_ub2gm_align(
            ws_yg_fp8 + fp8_off,
            reinterpret_cast<__ubuf__ fp8*>(y_ub_base),
            S, HEAD_DIM,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint64_t>(P), HEAD_DIM);
    }

    const uint32_t p_scale = P >> 5;
    const uint64_t sc_off =
        static_cast<uint64_t>(b_cur) * S * p_scale + static_cast<uint64_t>(h_cur) * 4ull;
    __ubuf__ uint8_t* sc_32b = reinterpret_cast<__ubuf__ uint8_t*>(y_ub_base) + 2048u;
    asc_copy_ub2gm_align(
        ws_yg_scale + sc_off,
        sc_32b,
        S, 4u,
        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint64_t>(p_scale), 32u);
}

template <bool YgOutNZ>
__aicore__ inline void aiv_store_ygated_to_ws(
    __gm__ bf16* ws_dst,
    __ubuf__ bf16* y_ub,
    uint32_t b_cur,
    uint32_t h_cur,
    uint32_t b_count,
    uint32_t S,
    uint32_t P,
    uint64_t ws_stride_bytes
) {
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    if constexpr (YgOutNZ) {
        const uint64_t m_pad_rows = static_cast<uint64_t>(b_count) * S;
        const uint64_t kf_base = static_cast<uint64_t>(h_cur) * 8ull;
        const uint64_t m_off = static_cast<uint64_t>(b_cur) * S;
        #pragma unroll
        for (uint32_t f = 0u; f < 8u; ++f) {
            const uint64_t dst_el = ((kf_base + f) * m_pad_rows + m_off) * FRACTAL_W;
            asc_copy_ub2gm_align(
                ws_dst + dst_el,
                y_ub + f * FRACTAL_W,
                S, FRACTAL_W * sizeof(bf16),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                FRACTAL_W * sizeof(bf16), ROW_BYTES);
        }
    } else {
        const uint64_t y_dst_elem =
            static_cast<uint64_t>(b_cur) * S * P + static_cast<uint64_t>(h_cur) * HEAD_DIM;
        asc_copy_ub2gm_align(
            ws_dst + y_dst_elem,
            y_ub,
            S, ROW_BYTES,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            ws_stride_bytes, ROW_BYTES);
    }
}

__aicore__ inline void aiv_drain_st_slot(
    bool st_mte3_busy[3], bool& hi_mte3_busy, uint32_t hi_mte3_slot,
    bool& conv_mte3_busy, uint32_t conv_mte3_slot, uint32_t slot
) {
    if (st_mte3_busy[slot]) {
        pipe_wait<PIPE_MTE3, PIPE_V>(slot);
        st_mte3_busy[slot] = false;
    }
    if (hi_mte3_busy && hi_mte3_slot == slot) {
        pipe_wait<PIPE_MTE3, PIPE_V>(3u);
        hi_mte3_busy = false;
    }
    if (conv_mte3_busy && conv_mte3_slot == slot) {
        pipe_wait<PIPE_MTE3, PIPE_V>(6u);
        conv_mte3_busy = false;
    }
}

/* DO NOT de-specialize OddEffS without a bisheng VF 8-byte alignment pass (G9):
 * Removing the OddEffS=true instantiation shifts downstream `.vector.thread` VFs in
 * mxfp8_lr_nz.o by an odd number of 4-byte instructions, flipping rec_chunk_phase_v_vf<S=6>
 * VLOOP alignment (`entry % 8`: 4->0) and regressing B=32 S=6 a0/a3 by +10..+38 us aiv_vec_time.
 * Forcing `-mllvm -align-all-nofallthru-blocks=3` simultaneously misaligns rec_schb_m0_turbo_vf
 * (+38..+40 us aiv_vec_time on B=16 SchB) and ShortEffS VLOOPs (+15..+51 us on B=16 S2/S3/S5 a3).
 */
#if CCE_MEGA_KDA_TU_ROLE == 1
static __aicore__ __attribute__((noinline)) void aiv_schb_m0_pass1_f16_cold(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
);
static __aicore__ __attribute__((noinline)) void aiv_schb_m0_step_f16_cold(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t t,
    uint32_t mode  // 0=SrcBf16(t==0), 1=IsLast, 2=Mid
);
// Compact <=6-arg cold FP16 helpers for TU_ROLE==1 (0 stack args / 0 extra S95 refs!)
static __aicore__ __attribute__((noinline)) void aiv_tu1_deinterleave_conv_w_f32_cold(
    __ubuf__ uint8_t* cur_u8
);
static __aicore__ __attribute__((noinline)) void aiv_tu1_fused_conv_f16_cold(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __ubuf__ uint8_t* cur_u8,
    int32_t conv_slot,
    uint32_t packed_meta  // [0]=io_slot, [1]=valid, [7:2]=eff_s, [11:8]=ev_id, [31:12]=h_cur
);
static __aicore__ __attribute__((noinline)) void aiv_schb_nonm0_pass1_f16_cold(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
);
template <bool YgOutMXFP8>
static __aicore__ __attribute__((noinline)) void aiv_schb_nonm0_step_f16_cold(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t packed_meta  // [0]=io_slot, [1]=y_slot, [3:2]=mode, [31:4]=t
);
#endif

template <bool HasExtGate, bool EarlyPrefetch = true, bool YgOutNZ = false, bool YgOutMXFP8 = false, bool FusedConv = false, bool OddEffS = false, int FastSchBMode = 0>
static __aicore__ __attribute__((noinline)) void aiv_run_recurrent_range_impl(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* ws_q_or_gated,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_count,
    uint32_t item_start,
    uint32_t item_end,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool head_major,
    __gm__ bf16* ws_yg_out = nullptr,
    __gm__ fp8* ws_yg_fp8_out = nullptr,
    __gm__ uint8_t* ws_yg_scale_out = nullptr,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u
) {
    // Count how many items this AIV owns in [item_start, item_end)
    const uint32_t first_item = item_start + aiv_id;
    if (first_item >= item_end) return;

    const uint32_t my_count = (item_end - 1u - first_item) / num_aiv + 1u;
#if (CCE_MEGA_KDA_TU_ROLE == 1) && (CCE_MEGA_KDA_GATE_MODE == 2)
    const bool wave16 = YgOutMXFP8 && FusedConv && head_major && p.B == 16u && b_count == 16u &&
        p.S == 6u && p.N == 96u && p.H == 7168u && num_aiv == 64u &&
        p.rec_state_is_bf16 == 1u && !p.replayssm_enabled &&
        !(p.runtime_flags & MKDA_FLAG_HP_PANELS_MASK) && panel_n >= 4u &&
        !(panel_n & 3u) && item_start == panel_h0 * 16u && item_end == (panel_h0 + panel_n) * 16u;
#endif
    const uint32_t S = p.S;
    const bool init_bf16 = (p.init_state_is_bf16 != 0u);
    const bool rec_bf16  = (p.rec_state_is_bf16 != 0u);
    const bool init_f16  = (p.init_state_is_bf16 == 2u);
    const bool rec_f16   = (p.rec_state_is_bf16 == 2u);
    const bool conv_f16  = (p.conv_state_is_fp32 == 2u);
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    constexpr uint32_t STATE_BYTES = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);

    __gm__ float* rec_state_gm      = to_gm_ptr<float>(p.recurrent_state);
    __gm__ bf16*  rec_state_bf16_gm = to_gm_ptr<bf16>(p.recurrent_state);
    __gm__ bf16*  conv_state_bf16_gm = FusedConv ? to_gm_ptr<bf16>(p.conv_state) : nullptr;
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);

    // Hybrid L2 Write-Absorption Budget for 5D BF16 intermediate_ssm (~100-107 MB usable L2):
    //   - <= 96 MB  (B<=4 S=6 N=96): 100% NORMAL_FIRST_VICTIM
    //   - 96..192MB (B=8  S=6 N=96): Front-head contention shielding (head < 3264/(B*S) = 68h = 107 MB, NORMAL_LAST_VICTIM)
    //   - > 192 MB  (B=16 S=6 N=96): Step-tail L2 absorption (t >= S - 3072/(B*N) = 4 -> 100.7 MB, NORMAL_LAST_VICTIM)
    const uint64_t total_interm_states =
        static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.S) * static_cast<uint64_t>(p.N);
    const bool force_l2_normal = ((p.runtime_flags & MKDA_FLAG_STATE_L2_NORMAL) != 0u);
    const bool schb_l2_hot = rec_bf16 && (total_interm_states <= 3072ull);
    const bool schb_l2_front_head =
        rec_bf16 && (!force_l2_normal) && (!schb_l2_hot) && (total_interm_states <= 6144ull);
    // BF16 weights (2x MXFP8) + ND ws_x_nz/ws_yg_nz compete heavily for L2 at B>=16:
    // restrict >192 MB step-tail L2 pinning strictly to MXFP8 (prevents +12.1 us BF16 ND SchB thrash!).
    const bool schb_l2_step_tail =
        YgOutMXFP8 && rec_bf16 && (!force_l2_normal) && (total_interm_states > 6144ull) && (p.S >= 3u);
    const uint64_t schb_l2_head_budget = YgOutMXFP8 ? 3072ull : 3264ull;
    const uint32_t schb_l2_head_lim =
        schb_l2_front_head ? static_cast<uint32_t>(schb_l2_head_budget / (static_cast<uint64_t>(p.B) * p.S)) : 0u;
    const uint32_t schb_l2_steps =
        schb_l2_step_tail ? static_cast<uint32_t>(3072ull / (static_cast<uint64_t>(p.B) * p.N)) : 0u;
    const uint32_t schb_l2_t_min =
        (schb_l2_steps > 0u && schb_l2_steps < p.S) ? (p.S - schb_l2_steps) : p.S;
    const asc_store_l2_cache_mode st_store_l2 =
        (force_l2_normal || schb_l2_hot)
            ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    // Hybrid 3-Buffer / BIU-Friendly Ring + 2x32 KB Ping-Pong BF16 MTE3 (0 extra UB!):
    //   - EarlyPrefetch == true  (G==1 BF16 & Final group):
    //       Launches next item's state + IO prefetch at t==0 into 3rd slot `pref_st`,
    //       100% overlapping MTE2 with tokens t=1..S-1.
    //   - EarlyPrefetch == false (Step A & G==1 FP32 Legacy with concurrent AIC QKV):
    //       Defers next item's MTE2 prefetch until end of item (after t==S-1), avoiding
    //       3-way 64 KB MTE2 + 64 KB MTE3 + AIC BIU saturation!
    //   - BF16 Legacy (`rec_bf16 == true`) splits 64 KB `state_buf[wr_slot]` into lower 32 KB
    //     (event `wr_slot`) + upper 32 KB (event `3u`, tracked by `hi_mte3_busy/hi_mte3_slot`)
    //     so PIPE_V(t) overlaps 100% with PIPE_MTE3(t-1) (-65 us on S=8, -4..5 us on S=6)!
    //   - FusedConv uses dedicated event `6u` (`conv_mte3_busy/conv_mte3_slot`) for conv_state MTE3.
    bool st_mte3_busy[3] = {false, false, false};
    bool hi_mte3_busy    = false;
    uint32_t hi_mte3_slot = 0u;
    bool conv_mte3_busy  = false;
    uint32_t conv_mte3_slot = 0u;
    bool y_mte3_busy[2]  = {false, false};
    uint32_t cur_st  = 0u;
    uint32_t alt_st  = 1u;
    uint32_t pref_st = 2u;

    // Prologue: prefetch item 0 into io[0] & state_buf[0]
    uint32_t b_cur = 0u, h_cur = 0u;
    decode_rec_item(first_item, b_count, p.N, head_major, b_cur, h_cur);
#if (CCE_MEGA_KDA_TU_ROLE == 1) && (CCE_MEGA_KDA_GATE_MODE == 2)
    if (wave16) {
        const uint32_t shift = ((b_cur & 7u) << 2u);
        const uint32_t offset = shift < panel_n ? shift : 0u;
        h_cur += offset;
        if (h_cur >= panel_h0 + panel_n) h_cur -= panel_n;
    }
#endif
    aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
        ub, p, 0u, cur_st,
        ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
        b_group_start, b_cur, h_cur, raw_panel_bf16_gm, panel_h0, panel_n);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
    if constexpr (FusedConv) {
        pipe_arrive<PIPE_MTE2, PIPE_MTE3>(0u);
    }

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t io_slot = ii & 1u;
        const uint32_t y_slot  = ii & 1u;
        const uint32_t b_abs   = b_group_start + b_cur;

        pipe_wait<PIPE_MTE2, PIPE_V>(io_slot);
        if constexpr (FusedConv) {
            pipe_wait<PIPE_MTE2, PIPE_MTE3>(io_slot);
        }

        if (y_mte3_busy[y_slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + y_slot);
            y_mte3_busy[y_slot] = false;
        }

        uint32_t b_nxt = 0u, h_nxt = 0u;
        const bool has_next = (ii + 1u < my_count);
        if (has_next) {
            decode_rec_item(first_item + (ii + 1u) * num_aiv, b_count, p.N, head_major, b_nxt, h_nxt);
#if (CCE_MEGA_KDA_TU_ROLE == 1) && (CCE_MEGA_KDA_GATE_MODE == 2)
            if (wave16) {
                const uint32_t shift = ((b_nxt & 7u) << 2u);
                const uint32_t offset = shift < panel_n ? shift : 0u;
                h_nxt += offset;
                if (h_nxt >= panel_h0 + panel_n) h_nxt -= panel_n;
            }
#endif
        }

        uint64_t dummy_init_elem = 0ull;
        const bool valid_init = resolve_legacy_init_state_elem(p, b_abs, h_cur, dummy_init_elem);

        uint32_t rd_slot = cur_st;
        uint32_t wr_slot = alt_st;
        bool y_flushed = false;

        if constexpr (FusedConv) {
            const uint32_t eff_s_conv = batch_eff_steps(p, b_abs);
            const int32_t conv_slot = load_conv_slot(p, b_abs);
            const bool valid_conv = is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s_conv > 0u);
            if (valid_conv) {
                if (conv_mte3_busy) {
                    pipe_wait<PIPE_MTE3, PIPE_V>(6u);
                    conv_mte3_busy = false;
                }
                __ubuf__ uint8_t* cur_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[cur_st]);
#if CCE_MEGA_KDA_TU_ROLE == 1
                if (__builtin_expect(conv_f16, 0)) {
                    const uint32_t conv_meta =
                        (io_slot & 1u) | (static_cast<uint32_t>(valid_init) << 1u) |
                        ((eff_s_conv & 0x3Fu) << 2u) | (6u << 8u) | (h_cur << 12u);
                    aiv_tu1_fused_conv_f16_cold(ub, p, cur_u8, conv_slot, conv_meta);
                    conv_mte3_busy = true;
                    conv_mte3_slot = cur_st;
                } else {
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s_conv + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(6u);
                    conv_mte3_busy = true;
                    conv_mte3_slot = cur_st;
                    if (valid_init) {
                        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                            conv1d_silu_3br_bf16in_vf<true, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, false, ub.sq_buf);
                        } else {
                            if (__builtin_expect(p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32, 0)) {
                                aiv_tu1_deinterleave_conv_w_f32_cold(cur_u8);
                            }
                            conv1d_silu_3br_bf16in_vf<false, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, conv_w_f32, ub.sq_buf);
                        }
                    }
                }
#else
                if (!conv_f16) {
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s_conv + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(6u);
                    conv_mte3_busy = true;
                    conv_mte3_slot = cur_st;
                }

                if (valid_init) {
                    const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                    if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                        if (__builtin_expect(conv_f16, 0)) {
                            conv1d_silu_3br_bf16in_vf<true, true, true>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, false, ub.sq_buf);
                        } else {
                            conv1d_silu_3br_bf16in_vf<true, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, false, ub.sq_buf);
                        }
                    } else {
                        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                            #pragma unroll
                            for (uint32_t br = 0u; br < 3u; ++br) {
                                conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                    cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                            }
                        }
                        if (__builtin_expect(conv_f16, 0)) {
                            conv1d_silu_3br_bf16in_vf<false, true, true>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, conv_w_f32, ub.sq_buf);
                        } else {
                            conv1d_silu_3br_bf16in_vf<false, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s_conv, conv_w_f32, ub.sq_buf);
                        }
                    }
                } else if (__builtin_expect(conv_f16, 0)) {
                    conv_f16_pack_wb_3br_vf(cur_u8, eff_s_conv);
                }
                if (__builtin_expect(conv_f16, 0)) {
                    pipe_sync<PIPE_V, PIPE_MTE3>(6u);
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s_conv + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(6u);
                    conv_mte3_busy = true;
                    conv_mte3_slot = cur_st;
                }
#endif
            } else if (valid_init) {
                conv1d_zero_seq_vf(ub.io[io_slot].q, S);
                conv1d_zero_seq_vf(ub.io[io_slot].k, S);
                conv1d_zero_seq_vf(ub.io[io_slot].v, S);
            }
        }

        if (!valid_init) {
            conv1d_zero_seq_vf(ub.y_gated[y_slot], S);
            if constexpr (YgOutMXFP8) {
                aiv_quant_ygated_inplace(ub, y_slot, S, p.mx_quant_scale_alg);
            }
            if constexpr (EarlyPrefetch) {
                if (has_next) {
                    const uint32_t nxt_io = io_slot ^ 1u;
                    aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                    pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                    aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                        ub, p, nxt_io, pref_st,
                        ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                        b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                    pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                    if constexpr (FusedConv) {
                        pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                    }
                }
            }
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
        } else {
            const uint32_t eff_s = batch_eff_steps(p, b_abs);
            bool has_out_5d = false;
            uint64_t out_5d_base = 0ull;
            if (p.rec_state_is_5d != 0u) {
                const int32_t out_slot_5d = load_ssm_slot_checked(p, b_abs);
                if (is_valid_slot(out_slot_5d, p.pad_slot_id)) {
                    has_out_5d = true;
                    out_5d_base =
                        static_cast<uint64_t>(out_slot_5d) * p.stride_rec_slot +
                        static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                }
            }
            const float a_log_val = load_a_log_f32(p, h_cur);
            if (p.dt_bias_is_bf16 != 0u) {
                unpack_bf16_128_inplace_vf(ub.io[io_slot].dt_bias);
            }
            // On BF16 G=1 Head-Panel with B*S*N > 6144 (e.g. B=16 SchB, 288 MiB streaming state writes),
            // compressed 7-pass PIPE_V creates denser 32 KB HBM MTE3 write bursts that contend with
            // concurrent AIC BF16 weight reads (+2.7 us on B=16 ND SchB).
            // Gate symmetrically for BOTH NZ and ND so BF16 NZ == ND (0.00e+00) stays bit-exact!
            // (MXFP8 untouched; BF16 B<=8 keeps -11..-16 us; BF16 B=32 G>1 keeps -15..-25 us!)
            const bool skip_chunk_schb_bf16_g1_large =
                (!YgOutMXFP8) && (p.num_groups == 1u) && (total_interm_states > 6144ull);
            const bool use_chunk_schb =
                rec_bf16 && init_bf16 && (p.rec_state_is_bf16 == p.init_state_is_bf16) &&
                (!skip_chunk_schb_bf16_g1_large) &&
                (eff_s == S) && ((OddEffS || (!YgOutMXFP8)) ? true : ((eff_s & 1u) == 0u)) &&
                (eff_s >= 2u) && (eff_s <= 6u) &&
                (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
            constexpr bool FastSchB = OddEffS || (CCE_MEGA_KDA_TU_ROLE == 1 && FastSchBMode != 0);
            constexpr bool AllowM0Turbo = (CCE_MEGA_KDA_TU_ROLE != 1) || (FastSchBMode != 1);
            constexpr bool AllowNonM0SchB = (!OddEffS) && ((CCE_MEGA_KDA_TU_ROLE != 1) || (FastSchBMode != 2));
            if constexpr (!FastSchB) {
                if (!use_chunk_schb) {
                    rec_extract_beta_vf(ub.beta_act, ub.io[io_slot].beta, h_cur & (FRACTAL_W - 1u), S);
                }
            }

            if (FastSchB || use_chunk_schb) {
                bool ran_m0_turbo = false;
                if constexpr (YgOutMXFP8 && AllowM0Turbo) {
                    const uint64_t schb_bn = static_cast<uint64_t>(p.B) * p.N;
                    if ((OddEffS || (CCE_MEGA_KDA_TU_ROLE == 1 && FastSchBMode == 2)) || (schb_bn >= 1536ull && schb_bn < 3072ull)) {
                        ran_m0_turbo = true;
                    rec_schb_prep_all_fast_vf<FusedConv, OddEffS>(
                        ub, io_slot, eff_s, S,
                        a_log_val, p.scale, p.lower_bound, h_cur & (FRACTAL_W - 1u));
                    if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                        aiv_schb_m0_pass1_f16_cold(
                            reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
#else
                        rec_schb_pass1_init_fast_vf<true>(
                            reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
#endif
                    } else {
                        rec_schb_pass1_init_fast_vf<false>(
                            reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
                    }

                    for (uint32_t t = 0u; t < eff_s; ++t) {
                        uint64_t dst_elem = 0ull;
                        const bool valid_out =
                            resolve_legacy_out_state_elem(p, b_abs, h_cur, t, has_out_5d, out_5d_base, dst_elem);
                        const bool is_last = (t + 1u == eff_s);
                        uint32_t bf_slot = wr_slot;
                        bool use_hi = false;
                        __ubuf__ bf16* bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);

                        if (t == 0u) {
                            bf_slot = rd_slot;
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]);
                            aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, wr_slot);
                            if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                                aiv_schb_m0_step_f16_cold(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t, 0u);
#else
                                rec_schb_step_fused_lean_vf<true, false, true>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
#endif
                            } else {
                                rec_schb_step_fused_lean_vf<true, false, false>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
                            }
                        } else {
                            use_hi = ((t & 1u) != 0u);
                            if (use_hi) {
                                if (hi_mte3_busy) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(3u);
                                    hi_mte3_busy = false;
                                }
                                if (conv_mte3_busy && conv_mte3_slot == wr_slot) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(6u);
                                    conv_mte3_busy = false;
                                }
                                bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]) +
                                             (HEAD_DIM * HEAD_DIM);
                            } else {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);
                            }
                            if (is_last) {
                                if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                                    aiv_schb_m0_step_f16_cold(
                                        nullptr, ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t, 1u);
#else
                                    rec_schb_step_fused_lean_vf<false, true, true>(
                                        nullptr, ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
#endif
                                } else {
                                    rec_schb_step_fused_lean_vf<false, true, false>(
                                        nullptr, ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
                                }
                            } else {
                                if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                                    aiv_schb_m0_step_f16_cold(
                                        ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t, 2u);
#else
                                    rec_schb_step_fused_lean_vf<false, false, true>(
                                        ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
#endif
                                } else {
                                    rec_schb_step_fused_lean_vf<false, false, false>(
                                        ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, io_slot, t);
                                }
                            }
                        }

                        if (valid_out) {
                            const uint32_t ev_id = use_hi ? 3u : bf_slot;
                            const bool is_b32_schb = YgOutMXFP8 && (static_cast<uint64_t>(p.B) * p.N >= 3072ull);
                            const bool use_l2_tail =
                                (schb_l2_front_head && (h_cur < schb_l2_head_lim)) ||
                                (schb_l2_step_tail && (t >= schb_l2_t_min) && (!is_b32_schb || (h_cur < 76u)));
                            const asc_store_l2_cache_mode step_store_l2 =
                                use_l2_tail ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : st_store_l2;
                            pipe_sync<PIPE_V, PIPE_MTE3>(ev_id);
                            asc_copy_ub2gm_align(
                                rec_state_bf16_gm + dst_elem,
                                bf_out_ptr,
                                1u, STATE_BF16_BYTES,
                                step_store_l2,
                                STATE_BF16_BYTES, STATE_BF16_BYTES);
                            pipe_arrive<PIPE_MTE3, PIPE_V>(ev_id);
                            if (use_hi) {
                                hi_mte3_busy = true;
                                hi_mte3_slot = wr_slot;
                            } else {
                                st_mte3_busy[bf_slot] = true;
                            }
                        }

                        if constexpr (EarlyPrefetch) {
                            if (t == 0u && has_next) {
                                const uint32_t nxt_io = io_slot ^ 1u;
                                aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                                pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                                aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                                    ub, p, nxt_io, pref_st,
                                    ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                    b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                                pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                                if constexpr (FusedConv) {
                                    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                                }
                            }
                        }

                        if (t == 0u && !is_last) {
                            const uint32_t tmp = rd_slot;
                            rd_slot = wr_slot;
                            wr_slot = tmp;
                        }
                    }
                    rec_schb_ygated_epilogue_vf<OddEffS>(ub, io_slot, y_slot, eff_s, p.rms_norm_eps, p.mx_quant_scale_alg);
                    pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
                    }
                }
                if constexpr (AllowNonM0SchB) {
                if ((CCE_MEGA_KDA_TU_ROLE == 1 && FastSchBMode == 1) || !ran_m0_turbo) {
                // Fused Pass2(t)+Pass1(t+1) + Reg-Direct MXFP8 Quant (7 passes vs 12, 2x/4x unrolled VLOOPs!)
                /* DO NOT merge with rec_schb_prep_all_fast_vf (R1-D empirical verdict): replacing compact
                 * 1-loop rec_schb_prep_all_vf (123 insns) on !ran_m0_turbo regresses MXFP8 B=32 SchB by
                 * +3.5..+4.7 us (aiv_vec +14.0 us) and causes +20 S95 scalar spills on BF16 for only 492 B/TU. */
                rec_schb_prep_all_vf(
                    ub, io_slot, eff_s, S,
                    a_log_val, p.scale, p.lower_bound, h_cur & (FRACTAL_W - 1u));
                if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                    aiv_schb_nonm0_pass1_f16_cold(reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
#else
                    rec_schb_pass1_init_vf<true>(reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
#endif
                } else {
                    rec_schb_pass1_init_vf<false>(reinterpret_cast<__ubuf__ const bf16*>(ub.state_buf[rd_slot]), ub, io_slot);
                }

                for (uint32_t t = 0u; t < eff_s; ++t) {
                    uint64_t dst_elem = 0ull;
                    const bool valid_out =
                        resolve_legacy_out_state_elem(p, b_abs, h_cur, t, has_out_5d, out_5d_base, dst_elem);
                    const bool is_last = (t + 1u == eff_s);
                    uint32_t bf_slot = wr_slot;
                    bool use_hi = false;
                    __ubuf__ bf16* bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);

                    if (t == 0u) {
                        bf_slot = rd_slot;
                        bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]);
                        aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, wr_slot);
                        if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                            const uint32_t smeta = (io_slot & 1u) | ((y_slot & 1u) << 1u) | (0u << 2u) | (t << 4u);
                            aiv_schb_nonm0_step_f16_cold<YgOutMXFP8>(
                                ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, p, smeta);
#else
                            rec_schb_step_fused_vf<true, false, YgOutMXFP8, true>(
                                ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr,
                                ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
#endif
                        } else {
                            rec_schb_step_fused_vf<true, false, YgOutMXFP8, false>(
                                ub.state_buf[wr_slot], ub.state_buf[rd_slot], bf_out_ptr,
                                ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
                        }
                    } else {
                        use_hi = ((t & 1u) != 0u);
                        if (use_hi) {
                            if (hi_mte3_busy) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(3u);
                                hi_mte3_busy = false;
                            }
                            if (conv_mte3_busy && conv_mte3_slot == wr_slot) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(6u);
                                conv_mte3_busy = false;
                            }
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]) +
                                         (HEAD_DIM * HEAD_DIM);
                        } else {
                            if (st_mte3_busy[wr_slot]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = false;
                            }
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);
                        }
                        if (is_last) {
                            if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                                const uint32_t smeta = (io_slot & 1u) | ((y_slot & 1u) << 1u) | (1u << 2u) | (t << 4u);
                                aiv_schb_nonm0_step_f16_cold<YgOutMXFP8>(
                                    nullptr, ub.state_buf[rd_slot], bf_out_ptr, ub, p, smeta);
#else
                                rec_schb_step_fused_vf<false, true, YgOutMXFP8, true>(
                                    nullptr, ub.state_buf[rd_slot], bf_out_ptr,
                                    ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
#endif
                            } else {
                                rec_schb_step_fused_vf<false, true, YgOutMXFP8, false>(
                                    nullptr, ub.state_buf[rd_slot], bf_out_ptr,
                                    ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
                            }
                        } else {
                            if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                                const uint32_t smeta = (io_slot & 1u) | ((y_slot & 1u) << 1u) | (2u << 2u) | (t << 4u);
                                aiv_schb_nonm0_step_f16_cold<YgOutMXFP8>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr, ub, p, smeta);
#else
                                rec_schb_step_fused_vf<false, false, YgOutMXFP8, true>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr,
                                    ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
#endif
                            } else {
                                rec_schb_step_fused_vf<false, false, YgOutMXFP8, false>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot], bf_out_ptr,
                                    ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
                            }
                        }
                    }

                    if (valid_out) {
                        const uint32_t ev_id = use_hi ? 3u : bf_slot;
                        const bool is_b32_schb = YgOutMXFP8 && (static_cast<uint64_t>(p.B) * p.N >= 3072ull);
                        const bool use_l2_tail =
                            (schb_l2_front_head && (h_cur < schb_l2_head_lim)) ||
                            (schb_l2_step_tail && (t >= schb_l2_t_min) && (!is_b32_schb || (h_cur < 76u)));
                        const asc_store_l2_cache_mode step_store_l2 =
                            use_l2_tail ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : st_store_l2;
                        pipe_sync<PIPE_V, PIPE_MTE3>(ev_id);
                        asc_copy_ub2gm_align(
                            rec_state_bf16_gm + dst_elem,
                            bf_out_ptr,
                            1u, STATE_BF16_BYTES,
                            step_store_l2,
                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(ev_id);
                        if (use_hi) {
                            hi_mte3_busy = true;
                            hi_mte3_slot = wr_slot;
                        } else {
                            st_mte3_busy[bf_slot] = true;
                        }
                    }

                    if constexpr (EarlyPrefetch) {
                        if (t == 0u && has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                            if constexpr (FusedConv) {
                                pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                            }
                        }
                    }

                    if (t == 0u && !is_last) {
                        const uint32_t tmp = rd_slot;
                        rd_slot = wr_slot;
                        wr_slot = tmp;
                    }
                }
                pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
                }
                }
            } else if constexpr (!FastSchB) {
            // When S <= 2 (especially S == 1), launch next item's state+IO prefetch BEFORE t==0 compute
            // so S==1 achieves 100% MTE2||PIPE_V overlap! For S > 2, keep post-(t==0) prefetch so
            // previous item's MTE3 commit on pref_st gets 1 extra token to drain before wait.
            if constexpr (EarlyPrefetch) {
                if (S <= 2u && has_next) {
                    const uint32_t nxt_io = io_slot ^ 1u;
                    aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                    pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                    aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                        ub, p, nxt_io, pref_st,
                        ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                        b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                    pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                    if constexpr (FusedConv) {
                        pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                    }
                }
            }

#if CCE_MEGA_KDA_TU_ROLE == 1
            if ((!FusedConv) && (!rec_bf16)) {
                if constexpr (!FusedConv) {
                for (uint32_t t = 0u; t < eff_s; ++t) {
                    aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, wr_slot);
#else
            if (!rec_bf16) {
                for (uint32_t t = 0u; t < eff_s; ++t) {
                    aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, wr_slot);
#endif

                    if (t == 0u && init_bf16) {
                        rec_token_fused_vf<false, TOK_OUT_F32, true>(
                            ub.state_buf[wr_slot],
                            ub.state_buf[rd_slot],
                            ub, io_slot, y_slot, t,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                            nullptr, init_f16, false);
                    } else {
                        rec_token_fused_vf<false, TOK_OUT_F32, false>(
                            ub.state_buf[wr_slot],
                            ub.state_buf[rd_slot],
                            ub, io_slot, y_slot, t,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                            nullptr);
                    }

                    uint64_t dst_elem = 0ull;
                    if (resolve_legacy_out_state_elem(p, b_abs, h_cur, t, has_out_5d, out_5d_base, dst_elem)) {
                        pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                        asc_copy_ub2gm_align(
                            rec_state_gm + dst_elem,
                            ub.state_buf[wr_slot],
                            1u, STATE_BYTES,
                            st_store_l2,
                            STATE_BYTES, STATE_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = true;
                    }

                    if constexpr (EarlyPrefetch) {
                        if (S > 2u && t == 0u && has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                            if constexpr (FusedConv) {
                                pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                            }
                        }
                    }

                    const uint32_t tmp = rd_slot;
                    rd_slot = wr_slot;
                    wr_slot = tmp;
                }
#if CCE_MEGA_KDA_TU_ROLE == 1
                }
            } else {
#else
            } else {
#endif
                // Fused Zero-Extra-Pass BF16 Legacy loop with 2x32 KB Ping-Pong MTE3 inside state_buf[wr_slot]!
                // Supports BOTH init_bf16==true (BF16->BF16) and init_bf16==false (FP32->BF16) with 0 aliasing!
                for (uint32_t t = 0u; t < eff_s; ++t) {
                    uint64_t dst_elem = 0ull;
                    const bool valid_out =
                        resolve_legacy_out_state_elem(p, b_abs, h_cur, t, has_out_5d, out_5d_base, dst_elem);
                    const bool is_last = (t + 1u == eff_s);
                    uint32_t bf_slot = wr_slot;
                    bool use_hi = false;
                    __ubuf__ bf16* bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);

                    if (t == 0u) {
                        if (init_bf16) {
                            bf_slot = rd_slot;
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]);
                            if (is_last) {
                                rec_token_fused_vf<false, TOK_OUT_BF16_ONLY, true>(
                                    nullptr,
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    bf_out_ptr, init_f16, rec_f16);
                            } else {
                                aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, wr_slot);
                                rec_token_fused_vf<false, TOK_OUT_F32_BF16, true>(
                                    ub.state_buf[wr_slot],
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    bf_out_ptr, init_f16, rec_f16);
                            }
                        } else {
#if CCE_MEGA_KDA_TU_ROLE == 1
                            if constexpr (!FusedConv) {
#endif
                            // FP32 initial_state_source -> BF16/FP16 recurrent_state:
                            //   Keep FP32 state in-place in rd_slot (same float* offset, 0 cross-row alias)
                            //   and stream 16-bit snapshot into disjoint lower 32 KB of wr_slot!
                            bf_slot = wr_slot;
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);
                            if (st_mte3_busy[wr_slot]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = false;
                            }
                            if (is_last) {
                                rec_token_fused_vf<false, TOK_OUT_BF16_ONLY, false>(
                                    nullptr,
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    bf_out_ptr, false, rec_f16);
                            } else {
                                rec_token_fused_vf<false, TOK_OUT_F32_BF16, false>(
                                    ub.state_buf[rd_slot],
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    bf_out_ptr, false, rec_f16);
                            }
#if CCE_MEGA_KDA_TU_ROLE == 1
                            }
#endif
                        }
                    } else {
                        // Ping-pong lower 32 KB (event wr_slot) & upper 32 KB (event 3u) inside 64 KB wr_slot!
                        use_hi = ((t & 1u) != 0u);
                        if (use_hi) {
                            if (hi_mte3_busy) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(3u);
                                hi_mte3_busy = false;
                            }
                            if (conv_mte3_busy && conv_mte3_slot == wr_slot) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(6u);
                                conv_mte3_busy = false;
                            }
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]) +
                                         (HEAD_DIM * HEAD_DIM);
                        } else {
                            if (st_mte3_busy[wr_slot]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = false;
                            }
                            bf_out_ptr = reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]);
                        }
                        if (is_last) {
                            rec_token_fused_vf<false, TOK_OUT_BF16_ONLY, false>(
                                nullptr,
                                ub.state_buf[rd_slot],
                                ub, io_slot, y_slot, t,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                bf_out_ptr, false, rec_f16);
                        } else {
                            rec_token_fused_vf<false, TOK_OUT_F32_BF16, false>(
                                ub.state_buf[rd_slot],
                                ub.state_buf[rd_slot],
                                ub, io_slot, y_slot, t,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                bf_out_ptr, false, rec_f16);
                        }
                    }

                    if (valid_out) {
                        const uint32_t ev_id = use_hi ? 3u : bf_slot;
                        const bool is_b32_schb = YgOutMXFP8 && (static_cast<uint64_t>(p.B) * p.N >= 3072ull);
                        const bool use_l2_tail =
                            (schb_l2_front_head && (h_cur < schb_l2_head_lim)) ||
                            (schb_l2_step_tail && (t >= schb_l2_t_min) && (!is_b32_schb || (h_cur < 76u)));
                        const asc_store_l2_cache_mode step_store_l2 =
                            use_l2_tail ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : st_store_l2;
                        pipe_sync<PIPE_V, PIPE_MTE3>(ev_id);
                        asc_copy_ub2gm_align(
                            rec_state_bf16_gm + dst_elem,
                            bf_out_ptr,
                            1u, STATE_BF16_BYTES,
                            step_store_l2,
                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(ev_id);
                        if (use_hi) {
                            hi_mte3_busy = true;
                            hi_mte3_slot = wr_slot;
                        } else {
                            st_mte3_busy[bf_slot] = true;
                        }
                    }

                    if constexpr (EarlyPrefetch) {
                        if (S > 2u && t == 0u && has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, pref_st);
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                            if constexpr (FusedConv) {
                                pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                            }
                        }
                    }

                    if (t == 0u && init_bf16 && !is_last) {
                        const uint32_t tmp = rd_slot;
                        rd_slot = wr_slot;
                        wr_slot = tmp;
                    }
                }
            }
            if (eff_s < S) {
                conv1d_zero_seq_vf(ub.y_gated[y_slot] + eff_s * HEAD_DIM, S - eff_s);
            }
            if constexpr (YgOutMXFP8) {
                aiv_quant_ygated_inplace(ub, y_slot, S, p.mx_quant_scale_alg);
            }
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
            }
        }

        if (!y_flushed) {
            if constexpr (YgOutMXFP8) {
                aiv_store_ygated_mxfp8_to_ws<YgOutNZ>(
                    ws_yg_fp8_out, ws_yg_scale_out,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P);
            } else {
                aiv_store_ygated_to_ws<YgOutNZ>(
                    YgOutNZ ? ws_yg_out : ws_q_or_gated,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P, ws_stride_bytes);
            }
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + y_slot);
            y_mte3_busy[y_slot] = true;
        }

        if (has_next) {
            const bool rd_busy = st_mte3_busy[rd_slot] ||
                                 (hi_mte3_busy && hi_mte3_slot == rd_slot) ||
                                 (conv_mte3_busy && conv_mte3_slot == rd_slot);
            const bool wr_busy = st_mte3_busy[wr_slot] ||
                                 (hi_mte3_busy && hi_mte3_slot == wr_slot) ||
                                 (conv_mte3_busy && conv_mte3_slot == wr_slot);
            if constexpr (!EarlyPrefetch) {
                const uint32_t nxt_io = io_slot ^ 1u;
                const uint32_t load_slot  = (!rd_busy && wr_busy) ? rd_slot : wr_slot;
                const uint32_t other_slot = (load_slot == wr_slot) ? rd_slot : wr_slot;
                aiv_drain_st_slot(st_mte3_busy, hi_mte3_busy, hi_mte3_slot, conv_mte3_busy, conv_mte3_slot, load_slot);
                pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                aiv_issue_rec_item_prefetch<HasExtGate, FusedConv, (YgOutMXFP8 && !YgOutNZ)>(
                    ub, p, nxt_io, load_slot,
                    ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                    b_group_start, b_nxt, h_nxt, raw_panel_bf16_gm, panel_h0, panel_n);
                pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                if constexpr (FusedConv) {
                    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                }
                cur_st = load_slot;
                alt_st = other_slot;
            } else {
                cur_st = pref_st;
                if (rd_busy && !wr_busy) {
                    alt_st  = wr_slot;
                    pref_st = rd_slot;
                } else {
                    alt_st  = rd_slot;
                    pref_st = wr_slot;
                }
            }
            b_cur = b_nxt;
            h_cur = h_nxt;
        }
    }

    if (st_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(0u);
    if (st_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(1u);
    if (st_mte3_busy[2]) pipe_wait<PIPE_MTE3, PIPE_V>(2u);
    if (hi_mte3_busy)    pipe_wait<PIPE_MTE3, PIPE_V>(3u);
    if (y_mte3_busy[0])  pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (y_mte3_busy[1])  pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    if (conv_mte3_busy)  pipe_wait<PIPE_MTE3, PIPE_V>(6u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

#if CCE_MEGA_KDA_TU_ROLE == 1
static __aicore__ __attribute__((noinline)) void aiv_schb_m0_pass1_f16_cold(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
) {
    rec_schb_pass1_init_fast_vf<true>(h0_bf16, ub, io_slot);
}

static __aicore__ __attribute__((noinline)) void aiv_schb_m0_step_f16_cold(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t t,
    uint32_t mode
) {
    if (mode == 0u) {
        rec_schb_step_fused_lean_vf<true, false, true>(s_nxt, s_cur, s_bf16_out, ub, io_slot, t);
    } else if (mode == 1u) {
        rec_schb_step_fused_lean_vf<false, true, true>(s_nxt, s_cur, s_bf16_out, ub, io_slot, t);
    } else {
        rec_schb_step_fused_lean_vf<false, false, true>(s_nxt, s_cur, s_bf16_out, ub, io_slot, t);
    }
}

static __aicore__ __attribute__((noinline)) void aiv_tu1_deinterleave_conv_w_f32_cold(
    __ubuf__ uint8_t* cur_u8
) {
    for (uint32_t br = 0u; br < 3u; ++br) {
        conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
            cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
    }
#if (CCE_MEGA_KDA_GATE_MODE == 1 && CCE_MEGA_KDA_WEIGHT_ND == 0) || (CCE_MEGA_KDA_GATE_MODE == 2)
    asm volatile("nop\n");
#endif
}

static __aicore__ __attribute__((noinline)) void aiv_tu1_fused_conv_f16_cold(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __ubuf__ uint8_t* cur_u8,
    int32_t conv_slot,
    uint32_t packed_meta
) {
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    const uint32_t io_slot    = packed_meta & 1u;
    const bool valid_flag     = ((packed_meta >> 1u) & 1u) != 0u;
    const uint32_t eff_s_conv = (packed_meta >> 2u) & 0x3Fu;
    const uint32_t ev_id      = (packed_meta >> 8u) & 0xFu;
    const uint32_t h_cur      = packed_meta >> 12u;
    __gm__ bf16* conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    const uint64_t conv_row_stride_bytes =
        static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM * sizeof(bf16);
    if (valid_flag) {
        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
            conv1d_silu_3br_bf16in_vf<true, true, true>(
                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                cur_u8, eff_s_conv, false, ub.sq_buf);
        } else {
            if (__builtin_expect(p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32, 0)) {
                aiv_tu1_deinterleave_conv_w_f32_cold(cur_u8);
            }
            conv1d_silu_3br_bf16in_vf<false, true, true>(
                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                cur_u8, eff_s_conv, conv_w_f32, ub.sq_buf);
        }
    } else {
        conv_f16_pack_wb_3br_vf(cur_u8, eff_s_conv);
    }
    pipe_sync<PIPE_V, PIPE_MTE3>(ev_id);
    #pragma unroll
    for (uint32_t br = 0u; br < 3u; ++br) {
        __ubuf__ bf16* hist_wb =
            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
        const uint64_t conv_ch_off =
            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
        const uint64_t st_wb_elem =
            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
        asc_copy_ub2gm_align(
            conv_state_bf16_gm + st_wb_elem,
            hist_wb + HEAD_DIM,
            eff_s_conv + 2u, ROW_BYTES,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
            conv_row_stride_bytes, ROW_BYTES);
    }
    pipe_arrive<PIPE_MTE3, PIPE_V>(ev_id);
}

static __aicore__ __attribute__((noinline)) void aiv_schb_nonm0_pass1_f16_cold(
    __ubuf__ const bf16* h0_bf16,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot
) {
    rec_schb_pass1_init_vf<true>(h0_bf16, ub, io_slot);
}

template <bool YgOutMXFP8>
static __aicore__ __attribute__((noinline)) void aiv_schb_nonm0_step_f16_cold(
    __ubuf__ float* s_nxt,
    __ubuf__ const float* s_cur,
    __ubuf__ bf16* s_bf16_out,
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t packed_meta
) {
    const uint32_t io_slot = packed_meta & 1u;
    const uint32_t y_slot  = (packed_meta >> 1u) & 1u;
    const uint32_t mode    = (packed_meta >> 2u) & 3u;
    const uint32_t t       = packed_meta >> 4u;
    if (mode == 0u) {
        rec_schb_step_fused_vf<true, false, YgOutMXFP8, true>(
            s_nxt, s_cur, s_bf16_out, ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
    } else if (mode == 1u) {
        rec_schb_step_fused_vf<false, true, YgOutMXFP8, true>(
            s_nxt, s_cur, s_bf16_out, ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
    } else {
        rec_schb_step_fused_vf<false, false, YgOutMXFP8, true>(
            s_nxt, s_cur, s_bf16_out, ub, io_slot, y_slot, t, p.rms_norm_eps, p.mx_quant_scale_alg);
    }
}

#endif

#if CCE_MEGA_KDA_TU_ROLE == 1
__aicore__ inline bool aiv_even_effs_schb_fast_ok(const MegaKdaParams& p) {
    if ((p.S != 2u && p.S != 4u && p.S != 6u) ||
        (p.rec_state_is_bf16 == 0u) || (p.init_state_is_bf16 == 0u) ||
        (p.rec_state_is_bf16 != p.init_state_is_bf16) ||
        (p.lower_bound < -6.0f) || (p.lower_bound > 0.0f)) {
        return false;
    }
    if (p.query_start_loc != nullptr) {
        for (uint32_t b = 0u; b < p.B; ++b) {
            if (batch_eff_steps(p, b) != p.S) return false;
        }
    }
    return true;
}
#endif

__aicore__ inline bool aiv_odd_effs_schb_fast_ok(const MegaKdaParams& p) {
    if ((p.S != 3u && p.S != 5u) ||
        (p.rec_state_is_bf16 == 0u) || (p.init_state_is_bf16 == 0u) ||
        (p.rec_state_is_bf16 != p.init_state_is_bf16) ||
        (p.lower_bound < -6.0f) || (p.lower_bound > 0.0f)) {
        return false;
    }
    if (p.query_start_loc != nullptr) {
        for (uint32_t b = 0u; b < p.B; ++b) {
            if (batch_eff_steps(p, b) != p.S) return false;
        }
    }
    return true;
}

template <bool HasExtGate, bool EarlyPrefetch = true, bool YgOutNZ = false, bool YgOutMXFP8 = false, bool FusedConv = false>
__aicore__ inline void aiv_run_recurrent_range(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* ws_q_or_gated,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_count,
    uint32_t item_start,
    uint32_t item_end,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool head_major,
    __gm__ bf16* ws_yg_out = nullptr,
    __gm__ fp8* ws_yg_fp8_out = nullptr,
    __gm__ uint8_t* ws_yg_scale_out = nullptr,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u
) {
    if constexpr (YgOutMXFP8 && FusedConv) {
#if CCE_MEGA_KDA_TU_ROLE == 1
        if (__builtin_expect(aiv_even_effs_schb_fast_ok(p), 1)) {
            const uint64_t schb_bn = static_cast<uint64_t>(p.B) * p.N;
            if (schb_bn >= 1536ull && schb_bn < 3072ull) {
                aiv_run_recurrent_range_impl<HasExtGate, EarlyPrefetch, YgOutNZ, YgOutMXFP8, FusedConv, false, 2>(
                    ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                    b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major,
                    ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
            } else {
                aiv_run_recurrent_range_impl<HasExtGate, EarlyPrefetch, YgOutNZ, YgOutMXFP8, FusedConv, false, 1>(
                    ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                    b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major,
                    ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
            }
            return;
        }
#endif
        if (__builtin_expect(!aiv_odd_effs_schb_fast_ok(p), 1)) {
            aiv_run_recurrent_range_impl<HasExtGate, EarlyPrefetch, YgOutNZ, YgOutMXFP8, FusedConv, false>(
                ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major,
                ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
            return;
        }
        aiv_run_recurrent_range_impl<HasExtGate, EarlyPrefetch, YgOutNZ, YgOutMXFP8, FusedConv, true>(
            ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
            b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major,
            ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
        return;
    }
    aiv_run_recurrent_range_impl<HasExtGate, EarlyPrefetch, YgOutNZ, YgOutMXFP8, FusedConv, false>(
        ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
        b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major,
        ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
}

// =============================================================================
// Phase 2B: Fused Lazy ReplaySSM Recurrent Driver (Standard SGLang MambaPool Format!)
//   Per (request b, head h), in ONE fused pass without leaving UB:
//     1. Loads 1 base state S_base = recurrent_state[ssm_slot] (64 KB)
//     2. Phase R (if num_accepted_tokens[b] > 0):
//          - Loads acc steps of replayssm_{rawv, rawk, g, beta}[ring_slot, h, 0:acc] (~1-8 KB)
//          - Replays acc steps in UB (optional Radix extra_buffer track snapshot at track_step)
//          - Asynchronously commits 1 snapshot S_cur -> recurrent_state[ssm_slot] (64 KB)
//     3. Phase V (current verify t = 0..S-1):
//          - Continues directly from S_cur hot in UB (0 reload!), skips Pass 2 on t == S-1
//          - Writes ZERO 64 KB state snapshots to recurrent_state (512 KB -> 0 KB!)
//          - Flushes S steps of (rawv, rawk, g_fp32, beta_fp32) -> replayssm_*[ring_slot, h, 0:S] (~8 KB)
//   Total HBM state traffic per step: 1 read + 1 write (128 KB + ~12 KB) vs 576 KB (-76%!)
// =============================================================================
struct RecBMeta {
    uint32_t b_abs;
    uint32_t eff_s;
    int32_t  ssm_slot;
    int32_t  ring_slot;
    int32_t  conv_slot;
    int32_t  conv_acc;
    int32_t  raw_acc;
};

__aicore__ inline void refresh_rec_b_meta(RecBMeta& m, const MegaKdaParams& p, uint32_t b_abs, bool need_conv) {
    if (m.b_abs == b_abs) return;
    m.b_abs = b_abs;
    const uint32_t eff_s = batch_eff_steps(p, b_abs);
    m.eff_s = eff_s;
    if (eff_s == 0u) {
        m.ssm_slot  = p.pad_slot_id;
        m.ring_slot = p.pad_slot_id;
        m.conv_slot = p.pad_slot_id;
        m.conv_acc  = 1;
        m.raw_acc   = 0;
        return;
    }
    m.ssm_slot = load_ssm_slot_checked(p, b_abs);
    if (p.replayssm_ring_indices != nullptr) {
        int32_t rs = (b_abs < p.ring_idx_len)
            ? load_idx_elem(p.replayssm_ring_indices, b_abs, p.idx_i64_mask, MKDA_I64_RING_IDX)
            : p.pad_slot_id;
        m.ring_slot = is_valid_pool_slot(rs, p.pad_slot_id, p.ring_pool_size) ? rs : p.pad_slot_id;
    } else {
        m.ring_slot = is_valid_pool_slot(m.ssm_slot, p.pad_slot_id, p.ring_pool_size) ? m.ssm_slot : p.pad_slot_id;
    }
    if (need_conv) {
        int32_t cs = (b_abs < p.conv_idx_len)
            ? load_idx_elem(p.conv_state_indices, b_abs, p.idx_i64_mask, MKDA_I64_CONV_IDX)
            : p.pad_slot_id;
        m.conv_slot = is_valid_pool_slot(cs, p.pad_slot_id, p.conv_pool_size) ? cs : p.pad_slot_id;
        m.conv_acc  = load_conv_acc(p, b_abs);
    } else {
        m.conv_slot = p.pad_slot_id;
        m.conv_acc  = 1;
    }
    m.raw_acc = load_num_acc(p, b_abs);
}

template <bool HasExtGate, bool FusedConv = false, bool PrefetchReplayIn = false>
__aicore__ inline void aiv_issue_rec_item_prefetch_replay(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t io_slot,
    uint32_t st_slot,
    __gm__ const bf16* ws_q,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_local,
    uint32_t head,
    const RecBMeta& bm,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u,
    bool skip_phase_r = false
) {
    const uint32_t S = p.S;
    const uint32_t b_abs = b_group_start + b_local;
    const int32_t ssm_slot = bm.ssm_slot;
    const bool valid_ssm = is_valid_slot(ssm_slot, p.pad_slot_id);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);

    // 0. When FusedConv=true (BF16 conv_state + BF16 rec_state): load conv_w[0..2] + [conv_hist, raw_panel_bf16]
    //    into the free upper 32 KB of state_buf[st_slot] (ZERO ws_q/k/v GM roundtrip, ZERO extra UB!)
    if constexpr (FusedConv) {
        const int32_t conv_slot = bm.conv_slot;
        const uint32_t eff_s = bm.eff_s;
        if (is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u)) {
            const int32_t conv_acc = bm.conv_acc;
            const uint32_t hist_off = clamp_conv_hist_off(conv_acc, p.conv_state_len);
            const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
            const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
            const uint64_t raw_panel_cols = static_cast<uint64_t>(3u * panel_n * HEAD_DIM);
            const uint64_t raw_row_stride_bytes = raw_panel_cols * sizeof(bf16);
            __ubuf__ uint8_t* st_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[st_slot]);
            __gm__ const bf16* conv_st_gm = to_gm_ptr<const bf16>(p.conv_state);
            #pragma unroll
            for (uint32_t br = 0u; br < 3u; ++br) {
                __ubuf__ bf16* hist_dst =
                    reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                __ubuf__ void* w_dst =
                    static_cast<__ubuf__ void*>(st_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE);
                aiv_load_conv_weight(w_dst, p, br, head);
                const uint64_t conv_ch_off =
                    (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
                const uint64_t st_elem =
                    static_cast<uint64_t>(conv_slot) * p.stride_conv_slot +
                    static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
                asc_copy_gm2ub_align(
                    hist_dst, const_cast<__gm__ bf16*>(conv_st_gm + st_elem),
                    3u, ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    conv_row_stride_bytes, ROW_BYTES);
                const uint32_t raw_ch_off = (br * panel_n + (head - panel_h0)) * HEAD_DIM;
                const uint64_t raw_elem = static_cast<uint64_t>(b_local) * S * raw_panel_cols + raw_ch_off;
                const asc_load_l2_cache_mode raw_l2_rep =
                    (FusedConv && (CCE_MEGA_KDA_TU_ROLE != 1) && (p.B >= 24u) && (bm.raw_acc > 0))
                        ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
                asc_copy_gm2ub_align(
                    hist_dst + 3u * HEAD_DIM,
                    const_cast<__gm__ bf16*>(raw_panel_bf16_gm + raw_elem),
                    S, ROW_BYTES, 0u, 0u, false,
                    raw_l2_rep,
                    raw_row_stride_bytes, ROW_BYTES);
            }
        }
    }

    if (!valid_ssm) {
        return;  // Padded/null request row: zero wasted HBM reads!
    }

    const uint64_t row_off_ws = static_cast<uint64_t>(b_local) * S * p.P + static_cast<uint64_t>(head) * HEAD_DIM;
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);

    // 1. Load 1 base state [128, 128] FP32 (64 KB) or BF16 (32 KB) directly at state_buf[st_slot]+0
    const uint64_t state_elem =
        static_cast<uint64_t>(ssm_slot) * p.stride_rec_slot +
        static_cast<uint64_t>(head) * (HEAD_DIM * HEAD_DIM);
    const bool small_bf16_state =
        (p.rec_state_is_bf16 != 0u) && (static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.N) <= 768ull);
    const asc_load_l2_cache_mode st_l2 =
        (((p.runtime_flags & MKDA_FLAG_STATE_L2_NORMAL) != 0u) || small_bf16_state)
            ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    if (p.rec_state_is_bf16 != 0u) {
        __gm__ bf16* rec_state_bf16_gm = to_gm_ptr<bf16>(p.recurrent_state);
        constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[st_slot]),
            rec_state_bf16_gm + state_elem,
            1u, STATE_BF16_BYTES,
            0u, 0u, false, st_l2,
            STATE_BF16_BYTES, STATE_BF16_BYTES);
        if constexpr (PrefetchReplayIn && FusedConv) {
            if ((!skip_phase_r) && is_valid_slot(bm.ring_slot, p.pad_slot_id) && (bm.raw_acc > 0)) {
                const uint32_t L = p.replayssm_cache_len;
                const uint32_t uacc = static_cast<uint32_t>(bm.raw_acc);
                const uint32_t acc = (uacc <= L) ? uacc : L;
                if (acc <= REPLAY_CHUNK) {
                    __ubuf__ uint8_t* st_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[st_slot]);
                    const uint64_t rslot = static_cast<uint64_t>(bm.ring_slot);
                    const uint64_t rawk_base = rslot * p.stride_rawk_slot + static_cast<uint64_t>(head) * L * HEAD_DIM;
                    const uint64_t rawv_base = rslot * p.stride_rawv_slot + static_cast<uint64_t>(head) * L * HEAD_DIM;
                    const uint64_t gk_base   = rslot * p.stride_g_slot    + static_cast<uint64_t>(head) * L * HEAD_DIM;
                    const uint64_t beta_base = rslot * p.stride_beta_slot + static_cast<uint64_t>(head) * L;
                    const uint32_t beta_bytes = ((acc + 7u) / 8u) * 8u * static_cast<uint32_t>(sizeof(float));
                    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ float*>(st_u8 + FUSED_REP_BETA_OFF_B),
                        to_gm_ptr<float>(p.replayssm_beta) + beta_base,
                        1u, beta_bytes, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, beta_bytes, beta_bytes);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_REP_RAWK_OFF_B),
                        to_gm_ptr<bf16>(p.replayssm_rawk) + rawk_base,
                        1u, acc * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, acc * ROW_BYTES, acc * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_REP_RAWV_OFF_B),
                        to_gm_ptr<bf16>(p.replayssm_rawv) + rawv_base,
                        1u, acc * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, acc * ROW_BYTES, acc * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ float*>(st_u8 + FUSED_REP_GK_OFF_B),
                        to_gm_ptr<float>(p.replayssm_g) + gk_base,
                        1u, acc * G_ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, acc * G_ROW_BYTES, acc * G_ROW_BYTES);
                }
            }
        }
    } else {
        __gm__ float* rec_state_gm = to_gm_ptr<float>(p.recurrent_state);
        asc_copy_gm2ub_align(
            ub.state_buf[st_slot], rec_state_gm + state_elem,
            1u, HEAD_DIM * HEAD_DIM * sizeof(float),
            0u, 0u, false, st_l2,
            HEAD_DIM * HEAD_DIM * sizeof(float), HEAD_DIM * HEAD_DIM * sizeof(float));
    }

    // 2. Load Q, K, V (only when !FusedConv!), decay, gate [S, 128] BF16 + beta [S, N_pad] BF16 + dt_bias [128]
    if constexpr (!FusedConv) {
        const uint64_t kv_off_ws =
            (static_cast<uint64_t>(head) * p.group_rows + static_cast<uint64_t>(b_local) * S) * HEAD_DIM;
        const uint32_t seq_bytes = S * ROW_BYTES;

        asc_copy_gm2ub_align(
            ub.io[io_slot].q, const_cast<__gm__ bf16*>(ws_q + row_off_ws),
            S, ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            ws_stride_bytes, ROW_BYTES);
        asc_copy_gm2ub_align(
            ub.io[io_slot].k, const_cast<__gm__ bf16*>(ws_k + kv_off_ws),
            1u, seq_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            seq_bytes, seq_bytes);
        asc_copy_gm2ub_align(
            ub.io[io_slot].v, const_cast<__gm__ bf16*>(ws_v + kv_off_ws),
            1u, seq_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            seq_bytes, seq_bytes);
    }
    const asc_load_l2_cache_mode sc_l2_rep =
        (FusedConv && (CCE_MEGA_KDA_TU_ROLE != 1) && (p.B >= 24u) && (bm.raw_acc > 0))
            ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
            : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    asc_copy_gm2ub_align(
        ub.io[io_slot].decay, const_cast<__gm__ bf16*>(ws_decay + row_off_ws),
        S, ROW_BYTES, 0u, 0u, false, sc_l2_rep,
        ws_stride_bytes, ROW_BYTES);

    __gm__ const bf16* gate_src = nullptr;
    uint64_t gate_stride_bytes = ws_stride_bytes;
    asc_load_l2_cache_mode gate_l2_rep = sc_l2_rep;
    if constexpr (HasExtGate) {
        gate_src = to_gm_ptr<const bf16>(p.ext_output_gate) +
                   static_cast<uint64_t>(b_abs) * S * p.stride_ext_gate_row +
                   static_cast<uint64_t>(head) * HEAD_DIM;
        gate_stride_bytes = p.stride_ext_gate_row * sizeof(bf16);
        gate_l2_rep = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    } else {
        gate_src = ws_gate + row_off_ws;
    }
    asc_copy_gm2ub_align(
        ub.io[io_slot].gate, const_cast<__gm__ bf16*>(gate_src),
        S, ROW_BYTES, 0u, 0u, false, gate_l2_rep,
        gate_stride_bytes, ROW_BYTES);

    constexpr uint32_t BETA_SLICE_BYTES = FRACTAL_W * sizeof(bf16);
    const uint32_t beta_h0 = head & ~(FRACTAL_W - 1u);
    if (p.N_pad == FRACTAL_W) {
        const uint32_t beta_bytes = S * BETA_SLICE_BYTES;
        asc_copy_gm2ub_align(
            ub.io[io_slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * FRACTAL_W),
            1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_bytes, beta_bytes);
    } else {
        const uint64_t beta_stride_bytes = static_cast<uint64_t>(p.N_pad) * sizeof(bf16);
        asc_copy_gm2ub_align(
            ub.io[io_slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * p.N_pad + beta_h0),
            S, BETA_SLICE_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_stride_bytes, BETA_SLICE_BYTES);
    }

    if (p.dt_bias_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.io[io_slot].dt_bias),
            to_gm_ptr<bf16>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(bf16), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(bf16), HEAD_DIM * sizeof(bf16));
    } else {
        asc_copy_gm2ub_align(
            ub.io[io_slot].dt_bias,
            to_gm_ptr<float>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(float), HEAD_DIM * sizeof(float));
    }
}

/* DO NOT de-specialize ShortEffS: bisheng 15.0.5 loses compile-time dead-branch elimination
 * and exceeds the 32 KB L1 I-Cache on S=2..5 a3 when ShortEffS=true (~16.4 KB) is merged into
 * the full ReplaySSM driver (~35.8 KB), regressing mx_nz_B16_S5_a3 +7.4 us (aiv_vec +14.5 us,
 * aiv_scalar +5.0 us, icache_miss 0.022->0.038), mx_nd_B16_S2_a3 +2.2 us, and mx_nd_B16_S5_a3 +2.1 us.
 */
#if CCE_MEGA_KDA_TU_ROLE == 2
static __aicore__ __attribute__((noinline)) void aiv_fused_conv_f16_cold(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* conv_state_bf16_gm,
    __ubuf__ uint8_t* cur_u8,
    uint32_t cur_st,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t h_cur,
    int32_t conv_slot,
    uint64_t conv_row_stride_bytes,
    bool valid_ssm
) {
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    if (valid_ssm) {
        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
            conv1d_silu_3br_bf16in_vf<true, true, true>(
                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                cur_u8, eff_s, false, ub.sq_buf);
        } else {
            if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                        cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                }
            }
            conv1d_silu_3br_bf16in_vf<false, true, true>(
                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                cur_u8, eff_s, conv_w_f32, ub.sq_buf);
        }
    } else {
        conv_f16_pack_wb_3br_vf(cur_u8, eff_s);
    }
    pipe_sync<PIPE_V, PIPE_MTE3>(cur_st);
    #pragma unroll
    for (uint32_t br = 0u; br < 3u; ++br) {
        __ubuf__ bf16* hist_wb =
            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
        const uint64_t conv_ch_off =
            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
        const uint64_t st_wb_elem =
            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
        asc_copy_ub2gm_align(
            conv_state_bf16_gm + st_wb_elem,
            hist_wb + HEAD_DIM,
            eff_s + 2u, ROW_BYTES,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
            conv_row_stride_bytes, ROW_BYTES);
    }
    pipe_arrive<PIPE_MTE3, PIPE_V>(cur_st);
}

#endif
#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
static __aicore__ __attribute__((noinline)) void aiv_replay_chunk_f16_cold(
    __ubuf__ bf16* st_ub,
    __ubuf__ float* scratch_ub,
    __ubuf__ const bf16* rk_ptr,
    __ubuf__ const bf16* rv_ptr,
    __ubuf__ const float* gk_ptr,
    __ubuf__ const float* bt_ptr,
    uint32_t acc
) {
    if (acc == 3u) {
        rec_replay_chunk_a3_bf16_vf<true>(st_ub, scratch_ub, rk_ptr, rv_ptr, gk_ptr, bt_ptr);
    } else {
        rec_replay_chunk_bf16_vf<true>(st_ub, scratch_ub, rk_ptr, rv_ptr, gk_ptr, bt_ptr, acc);
    }
}
#endif

#if CCE_MEGA_KDA_TU_ROLE == 1
template <bool YgOutMXFP8, bool FusedConv, bool ShortEffS>
static __aicore__ __attribute__((noinline)) void aiv_chunk_phase_v_f16_cold(
    __ubuf__ const float* s_rd,
    __ubuf__ float* s_wr,
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    float a_log_val,
    uint32_t packed_meta  // [0]=io_slot, [1]=y_slot, [7:2]=eff_s, [11:8]=h_mod16
) {
    const uint32_t io_slot = packed_meta & 1u;
    const uint32_t y_slot  = (packed_meta >> 1u) & 1u;
    const uint32_t eff_s   = (packed_meta >> 2u) & 0x3Fu;
    const uint32_t h_mod16 = (packed_meta >> 8u) & 0xFu;
    rec_chunk_phase_v_vf<true, YgOutMXFP8, true, false, FusedConv, ShortEffS, true>(
        s_rd, s_wr, ub, io_slot, y_slot, eff_s, p.S,
        a_log_val, p.scale, p.lower_bound, p.rms_norm_eps, p.mx_quant_scale_alg,
        h_mod16, nullptr);
}
#endif

template <bool HasExtGate, bool EarlyPrefetch = true, bool YgOutNZ = false, bool AllowSkipPhaseR = false, bool YgOutMXFP8 = false, bool FusedConv = false, bool ShortEffS = false, bool PrefetchReplayIn = false, bool MedEffSFast = false>
static __aicore__ __attribute__((noinline)) void aiv_run_recurrent_range_replay_impl(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* ws_q_or_gated,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_count,
    uint32_t item_start,
    uint32_t item_end,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool head_major,
    bool skip_phase_r = false,
    __gm__ bf16* ws_yg_out = nullptr,
    __gm__ fp8* ws_yg_fp8_out = nullptr,
    __gm__ uint8_t* ws_yg_scale_out = nullptr,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u
) {
    const uint32_t first_item = item_start + aiv_id;
    if (first_item >= item_end) return;

    const uint32_t my_count = (item_end - 1u - first_item) / num_aiv + 1u;
    const uint32_t S = p.S;
    const uint32_t L = p.replayssm_cache_len;
    const uint32_t min_chunk_acc = (S >= 2u) ? 1u : 2u;
    const bool rec_bf16 = (p.rec_state_is_bf16 != 0u);
    const bool rec_f16  = (p.rec_state_is_bf16 == 2u);
    const bool conv_f16 = (p.conv_state_is_fp32 == 2u);
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    const uint32_t beta_wr_cnt = ((S + 7u) / 8u) * 8u;  // 32B-aligned, <= L (L % 8 == 0)

    __gm__ float* rec_state_gm      = to_gm_ptr<float>(p.recurrent_state);
    __gm__ bf16*  rec_state_bf16_gm = to_gm_ptr<bf16>(p.recurrent_state);
    __gm__ bf16*  conv_state_bf16_gm = FusedConv ? to_gm_ptr<bf16>(p.conv_state) : nullptr;
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
    const bool has_track = (p.replayssm_track_indices != nullptr) && (p.replayssm_steps_to_track != nullptr);

    __gm__ bf16*  rawv_gm = to_gm_ptr<bf16>(p.replayssm_rawv);
    __gm__ bf16*  rawk_gm = to_gm_ptr<bf16>(p.replayssm_rawk);
    __gm__ float* gk_gm   = to_gm_ptr<float>(p.replayssm_g);
    __gm__ float* beta_gm = to_gm_ptr<float>(p.replayssm_beta);

    const asc_store_l2_cache_mode st_store_l2 =
        ((p.runtime_flags & MKDA_FLAG_STATE_L2_NORMAL) != 0u)
            ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
            : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    bool st_mte3_busy[3] = {false, false, false};
    bool y_mte3_busy[2]  = {false, false};
    bool replay_out_mte3_busy = false;
    uint32_t cur_st  = 0u;
    uint32_t alt_st  = 1u;
    uint32_t pref_st = 2u;

    // Prologue: prefetch item 0 into io[0] & state_buf[0] (cache b-indexed GM metadata!)
    RecBMeta bm_cache{};
    bm_cache.b_abs = 0xFFFFFFFFu;
    uint32_t b_cur = 0u, h_cur = 0u;
    decode_rec_item(first_item, b_count, p.N, head_major, b_cur, h_cur);
    refresh_rec_b_meta(bm_cache, p, b_group_start + b_cur, FusedConv);
    aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
        ub, p, 0u, cur_st,
        ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
        b_group_start, b_cur, h_cur, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
        AllowSkipPhaseR ? skip_phase_r : false);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
    if constexpr (FusedConv) {
        pipe_arrive<PIPE_MTE2, PIPE_MTE3>(0u);
    }

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t io_slot = ii & 1u;
        const uint32_t y_slot  = ii & 1u;
        const uint32_t b_abs   = b_group_start + b_cur;

        pipe_wait<PIPE_MTE2, PIPE_V>(io_slot);
        if constexpr (FusedConv) {
            pipe_wait<PIPE_MTE2, PIPE_MTE3>(io_slot);
        }

        if (y_mte3_busy[y_slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + y_slot);
            y_mte3_busy[y_slot] = false;
        }

        uint32_t b_nxt = 0u, h_nxt = 0u;
        const bool has_next = (ii + 1u < my_count);
        if (has_next) {
            decode_rec_item(first_item + (ii + 1u) * num_aiv, b_count, p.N, head_major, b_nxt, h_nxt);
        }

        refresh_rec_b_meta(bm_cache, p, b_abs, FusedConv);
        const uint32_t eff_s = bm_cache.eff_s;
        const int32_t ssm_slot = bm_cache.ssm_slot;
        const int32_t ring_slot = bm_cache.ring_slot;
        const int32_t cur_conv_slot = bm_cache.conv_slot;
        const int32_t cur_raw_acc = bm_cache.raw_acc;
        const bool valid_ssm = (eff_s > 0u) && is_valid_slot(ssm_slot, p.pad_slot_id);
        const bool valid_ring = valid_ssm && is_valid_slot(ring_slot, p.pad_slot_id);

        uint32_t rd_slot = cur_st;
        uint32_t wr_slot = alt_st;

        // Round 2B Fused Conv1D + SiLU in UB (0 ws_q/k/v GM roundtrip! Async conv_state MTE3 || Conv1D PIPE_V!)
        if constexpr (FusedConv) {
            const int32_t conv_slot = cur_conv_slot;
            const bool valid_conv = is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u);
            if (valid_conv) {
                __ubuf__ uint8_t* cur_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[cur_st]);
#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
                if (__builtin_expect(conv_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                    const uint32_t conv_meta =
                        (io_slot & 1u) | (static_cast<uint32_t>(valid_ssm) << 1u) |
                        ((eff_s & 0x3Fu) << 2u) | ((cur_st & 0xFu) << 8u) | (h_cur << 12u);
                    aiv_tu1_fused_conv_f16_cold(ub, p, cur_u8, conv_slot, conv_meta);
#else
                    aiv_fused_conv_f16_cold(
                        ub, p, conv_state_bf16_gm, cur_u8, cur_st, io_slot,
                        eff_s, h_cur, conv_slot, conv_row_stride_bytes, valid_ssm);
#endif
                    st_mte3_busy[cur_st] = true;
                } else {
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(cur_st);
                    st_mte3_busy[cur_st] = true;
                    if (valid_ssm) {
                        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                            conv1d_silu_3br_bf16in_vf<true, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, false, ub.sq_buf);
                        } else {
#if CCE_MEGA_KDA_TU_ROLE == 1
                            if (__builtin_expect(p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32, 0)) {
                                aiv_tu1_deinterleave_conv_w_f32_cold(cur_u8);
                            }
#else
                            if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                                #pragma unroll
                                for (uint32_t br = 0u; br < 3u; ++br) {
                                    conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                        cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                                }
                            }
#endif
                            conv1d_silu_3br_bf16in_vf<false, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                        }
                    }
                }
#else
                if (!conv_f16) {
                    // 1) Immediately launch read-only conv_state writeback MTE3 (overlaps Conv1D + Rec t==0!)
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(cur_st);
                    st_mte3_busy[cur_st] = true;
                }

                // 2) Simultaneously run fused 3-branch BF16-input Conv1D+2x-unrolled SiLU -> ub.io[io_slot].{q,k,v} + ub.sq_buf!
                if (valid_ssm) {
                    const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                    if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                        if (__builtin_expect(conv_f16, 0)) {
                            conv1d_silu_3br_bf16in_vf<true, true, true>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, false, ub.sq_buf);
                        } else {
                            conv1d_silu_3br_bf16in_vf<true, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, false, ub.sq_buf);
                        }
                    } else {
                        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                            #pragma unroll
                            for (uint32_t br = 0u; br < 3u; ++br) {
                                conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                    cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                            }
                        }
                        if (__builtin_expect(conv_f16, 0)) {
                            conv1d_silu_3br_bf16in_vf<false, true, true>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                        } else {
                            conv1d_silu_3br_bf16in_vf<false, true, false>(
                                ub.io[io_slot].q, ub.io[io_slot].k, ub.io[io_slot].v,
                                cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                        }
                    }
                } else if (__builtin_expect(conv_f16, 0)) {
                    conv_f16_pack_wb_3br_vf(cur_u8, eff_s);
                }
                if (__builtin_expect(conv_f16, 0)) {
                    pipe_sync<PIPE_V, PIPE_MTE3>(cur_st);
                    #pragma unroll
                    for (uint32_t br = 0u; br < 3u; ++br) {
                        __ubuf__ bf16* hist_wb =
                            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                        const uint64_t conv_ch_off =
                            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                        const uint64_t st_wb_elem =
                            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                        asc_copy_ub2gm_align(
                            conv_state_bf16_gm + st_wb_elem,
                            hist_wb + HEAD_DIM,
                            eff_s + 2u, ROW_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            conv_row_stride_bytes, ROW_BYTES);
                    }
                    pipe_arrive<PIPE_MTE3, PIPE_V>(cur_st);
                    st_mte3_busy[cur_st] = true;
                }
#endif
            } else if (valid_ssm) {
                conv1d_zero_seq_vf(ub.io[io_slot].q, S);
                conv1d_zero_seq_vf(ub.io[io_slot].k, S);
                conv1d_zero_seq_vf(ub.io[io_slot].v, S);
                conv1d_zero_seq_vf(reinterpret_cast<__ubuf__ bf16*>(ub.sq_buf), 1u);
            }
        }

        // Wait for previous item's 8 KB replayssm MTE3 AFTER FusedConv (hides MTE3 behind Conv1D+SiLU!)
        if (replay_out_mte3_busy) {
            pipe_wait<PIPE_MTE3, PIPE_MTE2>(6u);
            pipe_wait<PIPE_MTE3, PIPE_V>(6u);
            replay_out_mte3_busy = false;
        }

        if (!valid_ssm) {
            // Padded / null sequence row: zero output, skip state commit & ring writes!
            conv1d_zero_seq_vf(ub.y_gated[y_slot], S);
            if constexpr (YgOutMXFP8) {
                aiv_quant_ygated_inplace(ub, y_slot, S, p.mx_quant_scale_alg);
            }
            if constexpr (EarlyPrefetch) {
                if (has_next) {
                    const uint32_t nxt_io = io_slot ^ 1u;
                    if (st_mte3_busy[pref_st]) {
                        pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                        st_mte3_busy[pref_st] = false;
                    }
                    pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                    refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, FusedConv);
                    aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
                        ub, p, nxt_io, pref_st,
                        ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                        b_group_start, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
                        AllowSkipPhaseR ? skip_phase_r : false);
                    pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                    if constexpr (FusedConv) {
                        pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                    }
                }
            }
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
            if constexpr (YgOutMXFP8) {
                aiv_store_ygated_mxfp8_to_ws<YgOutNZ>(
                    ws_yg_fp8_out, ws_yg_scale_out,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P);
            } else {
                aiv_store_ygated_to_ws<YgOutNZ>(
                    YgOutNZ ? ws_yg_out : ws_q_or_gated,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P, ws_stride_bytes);
            }
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + y_slot);
            y_mte3_busy[y_slot] = true;
        } else {
            const float a_log_val = load_a_log_f32(p, h_cur);
            if (p.dt_bias_is_bf16 != 0u) {
                unpack_bf16_128_inplace_vf(ub.io[io_slot].dt_bias);
            }
            const int32_t raw_acc = cur_raw_acc;
            const bool run_phase_r = (AllowSkipPhaseR ? !skip_phase_r : true) && valid_ring && (raw_acc > 0);
            const uint32_t prev_acc =
                run_phase_r
                    ? ((static_cast<uint32_t>(raw_acc) <= L) ? static_cast<uint32_t>(raw_acc) : L)
                    : 0u;
            const uint64_t rawv_base =
                static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot +
                static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
            const uint64_t rawk_base =
                static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot +
                static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
            const uint64_t gk_base =
                static_cast<uint64_t>(ring_slot) * p.stride_g_slot +
                static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
            const uint64_t beta_base =
                static_cast<uint64_t>(ring_slot) * p.stride_beta_slot +
                static_cast<uint64_t>(h_cur) * L;

            bool inline_chunk_bf16 = false;
            bool pre_rep_hit = false;
            if constexpr (PrefetchReplayIn && FusedConv) {
                inline_chunk_bf16 =
                    rec_bf16 && (prev_acc >= min_chunk_acc) && (prev_acc <= 6u) &&
                    (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f) &&
                    !(has_track && is_valid_slot(load_track_slot(p, b_abs), p.pad_slot_id) && (load_track_step(p, b_abs) >= 0));
                pre_rep_hit = inline_chunk_bf16 && (prev_acc > 0u) && (prev_acc <= REPLAY_CHUNK);
            }

            // Overlap Phase R's first replay chunk + beta MTE2 load with rec_extract_beta_vf!
            if ((prev_acc > 0u) && (!pre_rep_hit)) {
                const uint32_t first_chunk = (prev_acc < REPLAY_CHUNK) ? prev_acc : REPLAY_CHUNK;
                const uint32_t beta_rd_cnt = ((prev_acc + 7u) / 8u) * 8u;
                asc_copy_gm2ub_align(
                    ub.replay_beta_in,
                    beta_gm + beta_base,
                    1u, beta_rd_cnt * sizeof(float), 0u, 0u, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    beta_rd_cnt * sizeof(float), beta_rd_cnt * sizeof(float));
                asc_copy_gm2ub_align(
                    ub.replay_in.rawk,
                    rawk_gm + rawk_base,
                    1u, first_chunk * ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    first_chunk * ROW_BYTES, first_chunk * ROW_BYTES);
                asc_copy_gm2ub_align(
                    ub.replay_in.rawv,
                    rawv_gm + rawv_base,
                    1u, first_chunk * ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    first_chunk * ROW_BYTES, first_chunk * ROW_BYTES);
                asc_copy_gm2ub_align(
                    ub.replay_in.g,
                    gk_gm + gk_base,
                    1u, first_chunk * G_ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    first_chunk * G_ROW_BYTES, first_chunk * G_ROW_BYTES);
                pipe_arrive<PIPE_MTE2, PIPE_V>(5u);
            }

            if constexpr (!(PrefetchReplayIn && FusedConv)) {
                inline_chunk_bf16 =
                    rec_bf16 && (prev_acc >= min_chunk_acc) && (prev_acc <= 6u) &&
                    (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f) &&
                    !(has_track && is_valid_slot(load_track_slot(p, b_abs), p.pad_slot_id) && (load_track_step(p, b_abs) >= 0));
            }
            // Extract current verify round's beta_act [0..S-1] (fused into rec_chunk_phase_v_vf when BF16 & state remains BF16!)
            constexpr bool FastChunk = ShortEffS || (CCE_MEGA_KDA_TU_ROLE == 1 && MedEffSFast);
            const bool fuse_beta_in_chunk_v =
                rec_bf16 && ((prev_acc == 0u) || inline_chunk_bf16) && (eff_s >= 2u) && (eff_s <= 8u) &&
                (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
            if constexpr (!FastChunk) {
                if (!fuse_beta_in_chunk_v) {
                    rec_extract_beta_vf(ub.beta_act, ub.io[io_slot].beta, h_cur & (FRACTAL_W - 1u), S);
                }
            }

#if CCE_MEGA_KDA_TU_ROLE == 1
            if ((!FastChunk) && (!FusedConv) && (!rec_bf16)) {
                if constexpr (!FastChunk && !FusedConv) {
#else
            if ((!ShortEffS) && (!rec_bf16)) {
                if constexpr (!ShortEffS) {
#endif
                // ---- FP32 Straight-Line Fast Path (100% zero runtime branches!) ----
                if (prev_acc > 0u) {
                    const int32_t trk_slot = has_track ? load_track_slot(p, b_abs) : p.pad_slot_id;
                    const int32_t trk_step = has_track ? load_track_step(p, b_abs) : -1;
                    const bool do_track = has_track && is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0);

                    bool tracked_on_last = false;
                    for (uint32_t r_base = 0u; r_base < prev_acc; r_base += REPLAY_CHUNK) {
                        const uint32_t chunk =
                            ((prev_acc - r_base) < REPLAY_CHUNK) ? (prev_acc - r_base) : REPLAY_CHUNK;
                        if (r_base == 0u) {
                            pipe_wait<PIPE_MTE2, PIPE_V>(5u);
                        } else {
                            pipe_sync<PIPE_V, PIPE_MTE2>(5u);
                            const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                            asc_copy_gm2ub_align(
                                ub.replay_in.rawk, rawk_gm + rawk_base + ch_off,
                                1u, chunk * ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * ROW_BYTES, chunk * ROW_BYTES);
                            asc_copy_gm2ub_align(
                                ub.replay_in.rawv, rawv_gm + rawv_base + ch_off,
                                1u, chunk * ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * ROW_BYTES, chunk * ROW_BYTES);
                            asc_copy_gm2ub_align(
                                ub.replay_in.g, gk_gm + gk_base + ch_off,
                                1u, chunk * G_ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                            pipe_sync<PIPE_MTE2, PIPE_V>(5u);
                        }

                        for (uint32_t rc = 0u; rc < chunk; ++rc) {
                            const uint32_t r = r_base + rc;
                            uint32_t dst_slot = rd_slot;
                            if (st_mte3_busy[rd_slot]) {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                dst_slot = wr_slot;
                            }
                            rec_replay_step_vf<false, REP_OUT_F32>(
                                ub.state_buf[dst_slot],
                                ub.state_buf[rd_slot],
                                ub.replay_in.rawk + rc * HEAD_DIM,
                                ub.replay_in.rawv + rc * HEAD_DIM,
                                ub.replay_in.g + rc * HEAD_DIM,
                                ub.replay_beta_in + r,
                                ub.kv_buf,
                                ub.delta_buf,
                                nullptr);
                            if (dst_slot != rd_slot) {
                                const uint32_t tmp = rd_slot;
                                rd_slot = wr_slot;
                                wr_slot = tmp;
                            }

                            if (do_track && (r == static_cast<uint32_t>(trk_step))) {
                                const uint64_t trk_elem =
                                    static_cast<uint64_t>(trk_slot) * p.stride_rec_slot +
                                    static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                                pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                                asc_copy_ub2gm_align(
                                    rec_state_gm + trk_elem,
                                    ub.state_buf[rd_slot],
                                    1u, STATE_BYTES,
                                    st_store_l2,
                                    STATE_BYTES, STATE_BYTES);
                                if (r + 1u < prev_acc) {
                                    pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                                    st_mte3_busy[rd_slot] = true;
                                } else {
                                    tracked_on_last = true;
                                }
                            }
                        }
                    }

                    const uint64_t commit_elem =
                        static_cast<uint64_t>(ssm_slot) * p.stride_rec_slot +
                        static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                    if (!tracked_on_last) {
                        pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                    }
                    asc_copy_ub2gm_align(
                        rec_state_gm + commit_elem,
                        ub.state_buf[rd_slot],
                        1u, STATE_BYTES,
                        st_store_l2,
                        STATE_BYTES, STATE_BYTES);
                    pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                    st_mte3_busy[rd_slot] = true;
                }

                // When S <= 2 (S==1), launch next item's state+IO prefetch BEFORE Phase V t==0!
                if constexpr (EarlyPrefetch) {
                    if (S <= 2u && has_next) {
                        const uint32_t nxt_io = io_slot ^ 1u;
                        if (st_mte3_busy[pref_st]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                            st_mte3_busy[pref_st] = false;
                        }
                        pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                        refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, false);
                        aiv_issue_rec_item_prefetch_replay<HasExtGate>(
                            ub, p, nxt_io, pref_st,
                            ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                            b_group_start, b_nxt, h_nxt, bm_cache);
                        pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                    }
                }

                for (uint32_t t = 0u; t < eff_s; ++t) {
                    if (t + 1u == eff_s) {
                        rec_token_fused_vf<true, TOK_OUT_NONE, false>(
                            nullptr,
                            ub.state_buf[rd_slot],
                            ub, io_slot, y_slot, t,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                            nullptr);
                    } else if (st_mte3_busy[rd_slot]) {
                        if (st_mte3_busy[wr_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                            st_mte3_busy[wr_slot] = false;
                        }
                        rec_token_fused_vf<true, TOK_OUT_F32, false>(
                            ub.state_buf[wr_slot],
                            ub.state_buf[rd_slot],
                            ub, io_slot, y_slot, t,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                            nullptr);
                        const uint32_t tmp = rd_slot;
                        rd_slot = wr_slot;
                        wr_slot = tmp;
                    } else {
                        rec_token_fused_vf<true, TOK_OUT_F32, false>(
                            ub.state_buf[rd_slot],
                            ub.state_buf[rd_slot],
                            ub, io_slot, y_slot, t,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                            nullptr);
                    }

                    if constexpr (EarlyPrefetch) {
                        if (S > 2u && t == 0u && has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            if (st_mte3_busy[pref_st]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                                st_mte3_busy[pref_st] = false;
                            }
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, false);
                            aiv_issue_rec_item_prefetch_replay<HasExtGate>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, bm_cache);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                        }
                    }
                }
                }
            } else {
                // ---- Zero-Extra-Pass Fused BF16 ReplaySSM Path (Inline Chunkwise Replay + Round 2B FusedConv!) ----
                bool state_is_bf16 = (prev_acc == 0u);
                if (prev_acc > 0u) {
                    const int32_t trk_slot = has_track ? load_track_slot(p, b_abs) : p.pad_slot_id;
                    const int32_t trk_step = has_track ? load_track_step(p, b_abs) : -1;
                    const bool do_track = has_track && is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0);
                    const uint64_t commit_elem =
                        static_cast<uint64_t>(ssm_slot) * p.stride_rec_slot +
                        static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);

                    if (FastChunk || inline_chunk_bf16) {
                        if (!pre_rep_hit) {
                            pipe_wait<PIPE_MTE2, PIPE_V>(5u);
                        }
                        if (st_mte3_busy[rd_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(rd_slot);
                            st_mte3_busy[rd_slot] = false;
                        }
                        if (st_mte3_busy[wr_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                            st_mte3_busy[wr_slot] = false;
                        }
                        __ubuf__ const uint8_t* rd_u8 = reinterpret_cast<__ubuf__ const uint8_t*>(ub.state_buf[rd_slot]);
                        __ubuf__ const bf16*  rk_ptr = pre_rep_hit ? reinterpret_cast<__ubuf__ const bf16*>(rd_u8 + FUSED_REP_RAWK_OFF_B) : ub.replay_in.rawk;
                        __ubuf__ const bf16*  rv_ptr = pre_rep_hit ? reinterpret_cast<__ubuf__ const bf16*>(rd_u8 + FUSED_REP_RAWV_OFF_B) : ub.replay_in.rawv;
                        __ubuf__ const float* gk_ptr = pre_rep_hit ? reinterpret_cast<__ubuf__ const float*>(rd_u8 + FUSED_REP_GK_OFF_B)  : ub.replay_in.g;
                        __ubuf__ const float* bt_ptr = pre_rep_hit ? reinterpret_cast<__ubuf__ const float*>(rd_u8 + FUSED_REP_BETA_OFF_B): ub.replay_beta_in;
#if CCE_MEGA_KDA_TU_ROLE == 1 || CCE_MEGA_KDA_TU_ROLE == 2
                        if (__builtin_expect(rec_f16, 0)) {
                            aiv_replay_chunk_f16_cold(
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                ub.state_buf[wr_slot],
                                rk_ptr, rv_ptr, gk_ptr, bt_ptr, prev_acc);
                        } else if (prev_acc == 3u) {
                            rec_replay_chunk_a3_bf16_vf<false>(
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                ub.state_buf[wr_slot],
                                rk_ptr, rv_ptr, gk_ptr, bt_ptr);
                        } else {
                            rec_replay_chunk_bf16_vf<false>(
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                ub.state_buf[wr_slot],
                                rk_ptr, rv_ptr, gk_ptr, bt_ptr, prev_acc);
                        }
#else
                        if (prev_acc == 3u) {
                            if (__builtin_expect(rec_f16, 0)) {
                                rec_replay_chunk_a3_bf16_vf<true>(
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    ub.state_buf[wr_slot],
                                    rk_ptr, rv_ptr, gk_ptr, bt_ptr);
                            } else {
                                rec_replay_chunk_a3_bf16_vf<false>(
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    ub.state_buf[wr_slot],
                                    rk_ptr, rv_ptr, gk_ptr, bt_ptr);
                            }
                        } else {
                            if (__builtin_expect(rec_f16, 0)) {
                                rec_replay_chunk_bf16_vf<true>(
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    ub.state_buf[wr_slot],
                                    rk_ptr, rv_ptr, gk_ptr, bt_ptr, prev_acc);
                            } else {
                                rec_replay_chunk_bf16_vf<false>(
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    ub.state_buf[wr_slot],
                                    rk_ptr, rv_ptr, gk_ptr, bt_ptr, prev_acc);
                            }
                        }
#endif
                        pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                        asc_copy_ub2gm_align(
                            rec_state_bf16_gm + commit_elem,
                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                            1u, STATE_BF16_BYTES, st_store_l2,
                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                        st_mte3_busy[rd_slot] = true;
                        state_is_bf16 = true;
                    } else if constexpr (!FastChunk) {
                    for (uint32_t r_base = 0u; r_base < prev_acc; r_base += REPLAY_CHUNK) {
                        const uint32_t chunk =
                            ((prev_acc - r_base) < REPLAY_CHUNK) ? (prev_acc - r_base) : REPLAY_CHUNK;
                        if (r_base == 0u) {
                            pipe_wait<PIPE_MTE2, PIPE_V>(5u);
                        } else {
                            pipe_sync<PIPE_V, PIPE_MTE2>(5u);
                            const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                            asc_copy_gm2ub_align(
                                ub.replay_in.rawk, rawk_gm + rawk_base + ch_off,
                                1u, chunk * ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * ROW_BYTES, chunk * ROW_BYTES);
                            asc_copy_gm2ub_align(
                                ub.replay_in.rawv, rawv_gm + rawv_base + ch_off,
                                1u, chunk * ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * ROW_BYTES, chunk * ROW_BYTES);
                            asc_copy_gm2ub_align(
                                ub.replay_in.g, gk_gm + gk_base + ch_off,
                                1u, chunk * G_ROW_BYTES, 0u, 0u, false,
                                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                            pipe_sync<PIPE_MTE2, PIPE_V>(5u);
                        }

                        for (uint32_t rc = 0u; rc < chunk; ++rc) {
                            const uint32_t r = r_base + rc;
                            const bool is_last = (r + 1u == prev_acc);
                            const bool is_trk  = do_track && (r == static_cast<uint32_t>(trk_step));
                            __ubuf__ const bf16* rk_p = ub.replay_in.rawk + rc * HEAD_DIM;
                            __ubuf__ const bf16* rv_p = ub.replay_in.rawv + rc * HEAD_DIM;
                            __ubuf__ const float* g_p = ub.replay_in.g + rc * HEAD_DIM;
                            __ubuf__ const float* b_p = ub.replay_beta_in + r;

                            if (r == 0u) {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                if (is_last) {
                                    if (st_mte3_busy[rd_slot]) {
                                        pipe_wait<PIPE_MTE3, PIPE_V>(rd_slot);
                                        st_mte3_busy[rd_slot] = false;
                                    }
                                    rec_replay_step_vf<true, REP_OUT_F32RN_BF16>(
                                        ub.state_buf[wr_slot], ub.state_buf[rd_slot],
                                        rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                        reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), rec_f16);
                                    pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                                    if (is_trk) {
                                        const uint64_t trk_elem =
                                            static_cast<uint64_t>(trk_slot) * p.stride_rec_slot +
                                            static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                                        asc_copy_ub2gm_align(
                                            rec_state_bf16_gm + trk_elem,
                                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                            1u, STATE_BF16_BYTES, st_store_l2,
                                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                                    }
                                    asc_copy_ub2gm_align(
                                        rec_state_bf16_gm + commit_elem,
                                        reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                        1u, STATE_BF16_BYTES, st_store_l2,
                                        STATE_BF16_BYTES, STATE_BF16_BYTES);
                                    pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                                    st_mte3_busy[rd_slot] = true;
                                } else if (is_trk) {
                                    if (st_mte3_busy[rd_slot]) {
                                        pipe_wait<PIPE_MTE3, PIPE_V>(rd_slot);
                                        st_mte3_busy[rd_slot] = false;
                                    }
                                    rec_replay_step_vf<true, REP_OUT_F32_BF16>(
                                        ub.state_buf[wr_slot], ub.state_buf[rd_slot],
                                        rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                        reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), rec_f16);
                                    const uint64_t trk_elem =
                                        static_cast<uint64_t>(trk_slot) * p.stride_rec_slot +
                                        static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                                    pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                                    asc_copy_ub2gm_align(
                                        rec_state_bf16_gm + trk_elem,
                                        reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                        1u, STATE_BF16_BYTES, st_store_l2,
                                        STATE_BF16_BYTES, STATE_BF16_BYTES);
                                    pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                                    st_mte3_busy[rd_slot] = true;
                                } else {
                                    rec_replay_step_vf<true, REP_OUT_F32>(
                                        ub.state_buf[wr_slot], ub.state_buf[rd_slot],
                                        rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf, nullptr, rec_f16);
                                }
                                const uint32_t tmp = rd_slot;
                                rd_slot = wr_slot;
                                wr_slot = tmp;
                            } else if (is_last) {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                rec_replay_step_vf<false, REP_OUT_F32RN_BF16>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot],
                                    rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), rec_f16);
                                pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                                if (is_trk) {
                                    const uint64_t trk_elem =
                                        static_cast<uint64_t>(trk_slot) * p.stride_rec_slot +
                                        static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                                    asc_copy_ub2gm_align(
                                        rec_state_bf16_gm + trk_elem,
                                        reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                                        1u, STATE_BF16_BYTES, st_store_l2,
                                        STATE_BF16_BYTES, STATE_BF16_BYTES);
                                }
                                asc_copy_ub2gm_align(
                                    rec_state_bf16_gm + commit_elem,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                                    1u, STATE_BF16_BYTES, st_store_l2,
                                    STATE_BF16_BYTES, STATE_BF16_BYTES);
                                pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = true;
                            } else if (is_trk) {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                rec_replay_step_vf<false, REP_OUT_F32_BF16>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot],
                                    rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), rec_f16);
                                const uint64_t trk_elem =
                                    static_cast<uint64_t>(trk_slot) * p.stride_rec_slot +
                                    static_cast<uint64_t>(h_cur) * (HEAD_DIM * HEAD_DIM);
                                pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                                asc_copy_ub2gm_align(
                                    rec_state_bf16_gm + trk_elem,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                                    1u, STATE_BF16_BYTES, st_store_l2,
                                    STATE_BF16_BYTES, STATE_BF16_BYTES);
                                pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = true;
                            } else {
                                rec_replay_step_vf<false, REP_OUT_F32>(
                                    ub.state_buf[rd_slot], ub.state_buf[rd_slot],
                                    rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf, nullptr);
                            }
                        }
                    }
                    }
                }

                // Phase V: rd_slot holds FP32 if prev_acc > 0, or raw BF16 (0..32KB) if prev_acc == 0!
                const bool use_chunk_v = (eff_s >= 2u) && (eff_s <= 8u) &&
                                         (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
                if (FastChunk || use_chunk_v) {
                    if constexpr (EarlyPrefetch) {
                        if (has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            if (st_mte3_busy[pref_st]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                                st_mte3_busy[pref_st] = false;
                            }
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, FusedConv);
                            aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
                                AllowSkipPhaseR ? skip_phase_r : false);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                            if constexpr (FusedConv) {
                                pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                            }
                        }
                    }
                    if (st_mte3_busy[wr_slot]) {
                        pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = false;
                    }
                    if (FastChunk || state_is_bf16) {
                        if (__builtin_expect(rec_f16, 0)) {
#if CCE_MEGA_KDA_TU_ROLE == 1
                            const uint32_t cp_meta =
                                (io_slot & 1u) | ((y_slot & 1u) << 1u) |
                                ((eff_s & 0x3Fu) << 2u) | ((h_cur & (FRACTAL_W - 1u)) << 8u);
                            aiv_chunk_phase_v_f16_cold<YgOutMXFP8, FusedConv, ShortEffS>(
                                ub.state_buf[rd_slot], ub.state_buf[wr_slot],
                                ub, p, a_log_val, cp_meta);
#else
                            rec_chunk_phase_v_vf<true, YgOutMXFP8, true, false, FusedConv, ShortEffS, true>(
                                ub.state_buf[rd_slot], ub.state_buf[wr_slot],
                                ub, io_slot, y_slot, eff_s, S,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps, p.mx_quant_scale_alg,
                                h_cur & (FRACTAL_W - 1u), nullptr);
#endif
                        } else {
                            rec_chunk_phase_v_vf<true, YgOutMXFP8, true, false, FusedConv, ShortEffS, false>(
                                ub.state_buf[rd_slot], ub.state_buf[wr_slot],
                                ub, io_slot, y_slot, eff_s, S,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps, p.mx_quant_scale_alg,
                                h_cur & (FRACTAL_W - 1u), nullptr);
                        }
                    } else if constexpr (!FastChunk) {
                        rec_chunk_phase_v_vf<false, YgOutMXFP8, false, false, false>(
                            ub.state_buf[rd_slot], ub.state_buf[wr_slot],
                            ub, io_slot, y_slot, eff_s, S,
                            a_log_val, p.scale, p.lower_bound, p.rms_norm_eps, p.mx_quant_scale_alg);
                    }
                } else if constexpr (!FastChunk) {
                    if constexpr (EarlyPrefetch) {
                        if (S <= 2u && has_next) {
                            const uint32_t nxt_io = io_slot ^ 1u;
                            if (st_mte3_busy[pref_st]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                                st_mte3_busy[pref_st] = false;
                            }
                            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                            refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, FusedConv);
                            aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
                                ub, p, nxt_io, pref_st,
                                ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                b_group_start, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
                                AllowSkipPhaseR ? skip_phase_r : false);
                            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                            if constexpr (FusedConv) {
                                pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                            }
                        }
                    }

                    bool cur_is_bf16 = state_is_bf16;
                    for (uint32_t t = 0u; t < eff_s; ++t) {
                        if (cur_is_bf16) {
                            if (t + 1u == eff_s) {
                                rec_token_fused_vf<true, TOK_OUT_NONE, true>(
                                    nullptr,
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    nullptr, rec_f16, false);
                            } else {
                                if (st_mte3_busy[wr_slot]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                    st_mte3_busy[wr_slot] = false;
                                }
                                rec_token_fused_vf<true, TOK_OUT_F32, true>(
                                    ub.state_buf[wr_slot],
                                    ub.state_buf[rd_slot],
                                    ub, io_slot, y_slot, t,
                                    a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                    nullptr, rec_f16, false);
                                const uint32_t tmp = rd_slot;
                                rd_slot = wr_slot;
                                wr_slot = tmp;
                                cur_is_bf16 = false;
                            }
                        } else if (t + 1u == eff_s) {
                            rec_token_fused_vf<true, TOK_OUT_NONE, false>(
                                nullptr,
                                ub.state_buf[rd_slot],
                                ub, io_slot, y_slot, t,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                nullptr);
                        } else {
                            rec_token_fused_vf<true, TOK_OUT_F32, false>(
                                ub.state_buf[rd_slot],
                                ub.state_buf[rd_slot],
                                ub, io_slot, y_slot, t,
                                a_log_val, p.scale, p.lower_bound, p.rms_norm_eps,
                                nullptr);
                        }

                        if constexpr (EarlyPrefetch) {
                            if (S > 2u && t == 0u && has_next) {
                                const uint32_t nxt_io = io_slot ^ 1u;
                                if (st_mte3_busy[pref_st]) {
                                    pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                                    st_mte3_busy[pref_st] = false;
                                }
                                pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                                refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, FusedConv);
                                aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
                                    ub, p, nxt_io, pref_st,
                                    ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                                    b_group_start, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
                                    AllowSkipPhaseR ? skip_phase_r : false);
                                pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                                if constexpr (FusedConv) {
                                    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                                }
                            }
                        }
                    }
                    if (eff_s < S) {
                        conv1d_zero_seq_vf(ub.y_gated[y_slot] + eff_s * HEAD_DIM, S - eff_s);
                    }
                    if constexpr (YgOutMXFP8) {
                        aiv_quant_ygated_inplace(ub, y_slot, S, p.mx_quant_scale_alg);
                    }
                }
            }

#if CCE_MEGA_KDA_TU_ROLE == 1
            if constexpr (!FastChunk && !FusedConv) {
#else
            if constexpr (!ShortEffS) {
#endif
                if (!rec_bf16) {
                    if (eff_s < S) {
                        conv1d_zero_seq_vf(ub.y_gated[y_slot] + eff_s * HEAD_DIM, S - eff_s);
                    }
                    if constexpr (YgOutMXFP8) {
                        aiv_quant_ygated_inplace(ub, y_slot, S, p.mx_quant_scale_alg);
                    }
                }
            }
            // Flush y_gated [S, 128] -> ws_q_or_gated (or disjoint ws_yg_out / ws_yg_fp8+scale) + 4 compact ReplaySSM tensors
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + y_slot);
            if constexpr (YgOutMXFP8) {
                aiv_store_ygated_mxfp8_to_ws<YgOutNZ>(
                    ws_yg_fp8_out, ws_yg_scale_out,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P);
            } else {
                aiv_store_ygated_to_ws<YgOutNZ>(
                    YgOutNZ ? ws_yg_out : ws_q_or_gated,
                    ub.y_gated[y_slot], b_cur, h_cur, b_count, S, p.P, ws_stride_bytes);
            }

            if (valid_ring) {
                const uint32_t eff_beta_wr = ((eff_s + 7u) / 8u) * 8u;
                const uint32_t kv_bytes = eff_s * ROW_BYTES;
                const uint32_t g_bytes  = eff_s * G_ROW_BYTES;
                const uint32_t b_bytes  = eff_beta_wr * sizeof(float);
                // BUG-06: ReplaySSM Ring MUST use NORMAL_FIRST_VICTIM for L2 write-combining!
                constexpr asc_store_l2_cache_mode ring_l2 = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
                asc_copy_ub2gm_align(
                    rawv_gm + rawv_base,
                    ub.io[io_slot].v,
                    1u, kv_bytes, ring_l2, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(
                    rawk_gm + rawk_base,
                    ub.io[io_slot].k,
                    1u, kv_bytes, ring_l2, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(
                    gk_gm + gk_base,
                    ub.replay_g_out,
                    1u, g_bytes, ring_l2, g_bytes, g_bytes);
                asc_copy_ub2gm_align(
                    beta_gm + beta_base,
                    ub.beta_act,
                    1u, b_bytes, ring_l2, b_bytes, b_bytes);
                pipe_arrive<PIPE_MTE3, PIPE_V>(6u);
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(6u);
                replay_out_mte3_busy = true;
            }
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + y_slot);
            y_mte3_busy[y_slot] = true;
        }

        if (has_next) {
            if constexpr (!EarlyPrefetch) {
                const uint32_t nxt_io = io_slot ^ 1u;
                // Choose a non-busy state slot for next item prefetch (prefer pref_st, which is oldest)
                if (st_mte3_busy[pref_st]) {
                    pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                    st_mte3_busy[pref_st] = false;
                }
                pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
                refresh_rec_b_meta(bm_cache, p, b_group_start + b_nxt, FusedConv);
                aiv_issue_rec_item_prefetch_replay<HasExtGate, FusedConv, PrefetchReplayIn>(
                    ub, p, nxt_io, pref_st,
                    ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                    b_group_start, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n,
                    AllowSkipPhaseR ? skip_phase_r : false);
                pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
                if constexpr (FusedConv) {
                    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_io);
                }
            }
            cur_st = pref_st;
            if (st_mte3_busy[rd_slot] && !st_mte3_busy[wr_slot]) {
                alt_st  = wr_slot;
                pref_st = rd_slot;
            } else {
                alt_st  = rd_slot;
                pref_st = wr_slot;
            }
            b_cur = b_nxt;
            h_cur = h_nxt;
        }
    }

    if (st_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(0u);
    if (st_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(1u);
    if (st_mte3_busy[2]) pipe_wait<PIPE_MTE3, PIPE_V>(2u);
    if (y_mte3_busy[0])  pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (y_mte3_busy[1])  pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    if (replay_out_mte3_busy) {
        pipe_wait<PIPE_MTE3, PIPE_MTE2>(6u);
        pipe_wait<PIPE_MTE3, PIPE_V>(6u);
    }
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

#if CCE_MEGA_KDA_TU_ROLE == 1
__aicore__ inline bool aiv_med_effs_replay_fast_ok(const MegaKdaParams& p) {
    if ((p.S < 6u) || (p.S > 8u) ||
        (p.rec_state_is_bf16 == 0u) ||
        (p.lower_bound < -6.0f) || (p.lower_bound > 0.0f)) {
        return false;
    }
    if (p.replayssm_track_indices != nullptr && p.replayssm_steps_to_track != nullptr) {
        return false;
    }
    const uint32_t L = p.replayssm_cache_len;
    for (uint32_t b = 0u; b < p.B; ++b) {
        const uint32_t es = batch_eff_steps(p, b);
        if (es != 0u && (es < 2u || es > 8u)) return false;
        const int32_t raw_acc = load_num_acc(p, b);
        if (raw_acc > 0) {
            const uint32_t uacc = static_cast<uint32_t>(raw_acc);
            const uint32_t acc = (uacc <= L) ? uacc : L;
            if (acc > 6u) return false;
        }
    }
    return true;
}
#endif

__aicore__ inline bool aiv_short_effs_replay_fast_ok(const MegaKdaParams& p) {
    if ((p.S < 2u) || (p.S > 5u) ||
        (p.rec_state_is_bf16 == 0u) ||
        (p.lower_bound < -6.0f) || (p.lower_bound > 0.0f)) {
        return false;
    }
    if (p.replayssm_track_indices != nullptr && p.replayssm_steps_to_track != nullptr) {
        return false;
    }
    const uint32_t L = p.replayssm_cache_len;
    for (uint32_t b = 0u; b < p.B; ++b) {
        const uint32_t es = batch_eff_steps(p, b);
        if (es != 0u && (es < 2u || es > 5u)) return false;
        const int32_t raw_acc = load_num_acc(p, b);
        if (raw_acc > 0) {
            const uint32_t uacc = static_cast<uint32_t>(raw_acc);
            const uint32_t acc = (uacc <= L) ? uacc : L;
            if (acc > 6u) return false;
        }
    }
    return true;
}

template <bool HasExtGate, bool EarlyPrefetch = true, bool YgOutNZ = false, bool AllowSkipPhaseR = false, bool YgOutMXFP8 = false, bool FusedConv = false, bool PrefetchReplayIn = false>
__aicore__ inline void aiv_run_recurrent_range_replay(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* ws_q_or_gated,
    __gm__ const bf16* ws_k,
    __gm__ const bf16* ws_v,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* ws_gate,
    uint32_t b_group_start,
    uint32_t b_count,
    uint32_t item_start,
    uint32_t item_end,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool head_major,
    bool skip_phase_r = false,
    __gm__ bf16* ws_yg_out = nullptr,
    __gm__ fp8* ws_yg_fp8_out = nullptr,
    __gm__ uint8_t* ws_yg_scale_out = nullptr,
    __gm__ const bf16* raw_panel_bf16_gm = nullptr,
    uint32_t panel_h0 = 0u,
    uint32_t panel_n = 0u
) {
    if constexpr (YgOutMXFP8 && FusedConv) {
#if CCE_MEGA_KDA_TU_ROLE == 1
        if (__builtin_expect(aiv_med_effs_replay_fast_ok(p), 1)) {
            aiv_run_recurrent_range_replay_impl<HasExtGate, EarlyPrefetch, YgOutNZ, AllowSkipPhaseR, YgOutMXFP8, FusedConv, false, PrefetchReplayIn, true>(
                ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major, skip_phase_r,
                ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
            return;
        }
#endif
        if (__builtin_expect(!aiv_short_effs_replay_fast_ok(p), 1)) {
            aiv_run_recurrent_range_replay_impl<HasExtGate, EarlyPrefetch, YgOutNZ, AllowSkipPhaseR, YgOutMXFP8, FusedConv, false, PrefetchReplayIn>(
                ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
                b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major, skip_phase_r,
                ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
            return;
        }
        aiv_run_recurrent_range_replay_impl<HasExtGate, EarlyPrefetch, YgOutNZ, AllowSkipPhaseR, YgOutMXFP8, FusedConv, true, PrefetchReplayIn>(
            ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
            b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major, skip_phase_r,
            ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
        return;
    }
    aiv_run_recurrent_range_replay_impl<HasExtGate, EarlyPrefetch, YgOutNZ, AllowSkipPhaseR, YgOutMXFP8, FusedConv, false, PrefetchReplayIn>(
        ub, p, ws_q_or_gated, ws_k, ws_v, ws_decay, ws_beta, ws_gate,
        b_group_start, b_count, item_start, item_end, aiv_id, num_aiv, head_major, skip_phase_r,
        ws_yg_out, ws_yg_fp8_out, ws_yg_scale_out, raw_panel_bf16_gm, panel_h0, panel_n);
}

__aicore__ inline bool dev_all_valid_replay_ring(const MegaKdaParams& p) {
    if (p.replayssm_enabled == 0u || p.replayssm_rawv == nullptr || p.replayssm_beta == nullptr) {
        return false;
    }
    for (uint32_t b = 0u; b < p.B; ++b) {
        if (batch_eff_steps(p, b) == 0u) continue;
        const int32_t ssm_slot = load_ssm_slot(p, b, b);
        if (!is_valid_slot(ssm_slot, p.pad_slot_id)) continue;
        const int32_t ring_slot = load_ring_slot(p, b);
        if (!is_valid_slot(ring_slot, p.pad_slot_id)) return false;
    }
    return true;
}

template <bool PrecompQKSum = false, bool IsFp16 = false>
__simd_callee__ inline void rec_cube_prep_body(
    __ubuf__ bf16* xkq_ub,
    __ubuf__ float* am_ub,
    __ubuf__ float* g_out_ub,
    __ubuf__ float* beta_out_ub,
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);

    // Scratch layout inside 16 KB prep_scratch (total 12,544 B <= 16,384 B, all 256B-aligned):
    //   [0    .. 2048): s_kqeff [2*eff_s, 128] = [K_eff[0..eff_s-1], Q_eff[0..eff_s-1]]
    //   [2048 .. 3072): s_kinv  [8, 128]       = K_inv[j] = k_hat[j] * exp(-G[j])
    //   [3072 .. 3136): s_norm  [64]           = batched Q/K inv-norms
    __ubuf__ float* s_kqeff = scratch;
    __ubuf__ float* s_kinv  = scratch + 2048u;
    __ubuf__ float* s_norm  = scratch + 3072u;
    __ubuf__ bf16* xkq_hi   = xkq_ub;
    __ubuf__ bf16* xkq_lo   = xkq_ub + 16u * HEAD_DIM;
    __ubuf__ float* s_A     = am_ub;
    __ubuf__ float* s_M     = am_ub + 64u;

    #define MKDA_STORE_2BF16_128(HI_P, LO_P, OFF, F0, F1) do { \
        if constexpr (IsFp16) { \
            store_fp16_split2_128((HI_P), (LO_P), (OFF), (F0), (F1), m64); \
        } else { \
            vector_bf16 bh0_, bh1_; \
            asc_float2bfloat16_rn(bh0_, (F0), m64); \
            asc_float2bfloat16_rn(bh1_, (F1), m64); \
            asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>((HI_P) + (OFF)),      (vector_uint32_t&)bh0_, m64); \
            asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>((HI_P) + (OFF) + 64), (vector_uint32_t&)bh1_, m64); \
            vector_float fh0_, fh1_, rem0_, rem1_; \
            asc_shiftleft_scalar((vector_uint32_t&)fh0_, (vector_uint32_t&)bh0_, 16, m64); \
            asc_shiftleft_scalar((vector_uint32_t&)fh1_, (vector_uint32_t&)bh1_, 16, m64); \
            asc_sub(rem0_, (F0), fh0_, m64); \
            asc_sub(rem1_, (F1), fh1_, m64); \
            store_bf16_128((LO_P), (OFF), rem0_, rem1_, m64); \
        } \
    } while (0)

    // -------------------------------------------------------------------------
    // Stage A: Batched Q/K Norms (12 VSQRT+VDIV -> 1!) || exp(a_log) || FuseBeta
    //          + Compact 2-Token 4-Way/6-Way Overlapped Decay/VEXP/VDIV + 2-BF16 Split!
    // -------------------------------------------------------------------------
    {
        if constexpr (!PrecompQKSum) {
            #pragma unroll 1
            for (uint32_t t = 0u; t < eff_s; ++t) {
                const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
                vector_float q_lo, q_hi, k_lo, k_hi;
                unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
                unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
                unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
                unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
                vector_float qsq = asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64);
                vector_float ksq = asc_fma(k_hi, k_hi, v_mul(k_lo, k_lo, m64), m64);
                vector_float qsum, ksum;
                asc_reduce_sum(qsum, qsq, m64);
                asc_reduce_sum(ksum, ksq, m64);
                asc_storealign_1st(s_norm + t, qsum);
                asc_storealign_1st(s_norm + 16u + t, ksum);
            }
            asc_mem_bar(VST_VLD);
        }

        vector_float norms;
        if constexpr (PrecompQKSum) {
            asc_loadalign(norms, ub.sq_buf, 0);
        } else {
            asc_loadalign(norms, s_norm, 0);
        }

        vector_float one, sc_v, al_v, neg_ea, lb_v;
        asc_duplicate_scalar(one, 1.0f);
        asc_duplicate_scalar(sc_v, scale);
        asc_duplicate_scalar(al_v, a_log_val);
        asc_duplicate_scalar(lb_v, lower_bound);

        vector_int32_t lane;
        asc_arange(lane, 0);
        vector_bool is_q_lane = asc_lt_scalar(lane, 16, m64);
        vector_float num_vec = asc_select(sc_v, one, is_q_lane);

        vector_float neg_b, eb;
        {
            vector_int32_t elem_idx, word_idx;
            vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(full_s), m64);
            vector_float zero_f;
            asc_duplicate_scalar(zero_f, 0.0f);
            vector_float lane_clamped = asc_select(
                reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
            vector_int32_t lane_c = reinterpret_cast<const vector_int32_t&>(lane_clamped);
            asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane_c, 4, m64);
            asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);
            asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);
            vector_float raw_w = asc_gather(
                reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(ub.io[io_slot].beta)),
                (vector_uint32_t&)word_idx, m64);
            vector_float raw_b;
            if ((head_in_16 & 1u) == 0u) {
                asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
            } else {
                vector_uint32_t hi_mask;
                asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
                asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
            }
            asc_neg(neg_b, raw_b, m64);
        }

        asc_add_scalar(norms, norms, QK_L2NORM_EPS, m64);
        asc_sqrt(norms, norms, m64);
        asc_exp(neg_ea, al_v, m64);
        asc_exp(eb, neg_b, m64);
        asc_neg(neg_ea, neg_ea, m64);
        asc_add_scalar(eb, eb, 1.0f, m64);
        asc_div(norms, num_vec, norms, m64);
        {
            vector_float b_act;
            asc_div(b_act, one, eb, m64);
            asc_storealign(beta_out_ub, b_act, m64);
        }
        asc_storealign(s_norm, norms, m64);

        vector_float dtb_lo, dtb_hi, G_lo, G_hi;
        asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
        asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);
        asc_duplicate_scalar(G_lo, 0.0f);
        asc_duplicate_scalar(G_hi, 0.0f);
        asc_mem_bar(VST_VLD);

        uint32_t t = 0u;
        #pragma unroll 1
        for (; t + 1u < eff_s; t += 2u) {
            const int32_t t0_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);
            const int32_t q0_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            const int32_t q1_col = q0_col + static_cast<int32_t>(HEAD_DIM);

            vector_float d0_lo, d0_hi, d1_lo, d1_hi;
            unpack_bf16_64(d0_lo, ub.io[io_slot].decay, t0_off, m64);
            unpack_bf16_64(d0_hi, ub.io[io_slot].decay, t0_off + 64, m64);
            unpack_bf16_64(d1_lo, ub.io[io_slot].decay, t1_off, m64);
            unpack_bf16_64(d1_hi, ub.io[io_slot].decay, t1_off + 64, m64);
            asc_add(d0_lo, d0_lo, dtb_lo, m64); asc_add(d0_hi, d0_hi, dtb_hi, m64);
            asc_add(d1_lo, d1_lo, dtb_lo, m64); asc_add(d1_hi, d1_hi, dtb_hi, m64);
            asc_mul(d0_lo, d0_lo, neg_ea, m64); asc_mul(d0_hi, d0_hi, neg_ea, m64);
            asc_mul(d1_lo, d1_lo, neg_ea, m64); asc_mul(d1_hi, d1_hi, neg_ea, m64);

            vector_float e0_lo, e0_hi, e1_lo, e1_hi;
            asc_exp(e0_lo, d0_lo, m64);
            asc_exp(e0_hi, d0_hi, m64);
            asc_exp(e1_lo, d1_lo, m64);
            asc_exp(e1_hi, d1_hi, m64);

            // Tuck token t's Q/K unpack + scale + M[t,t] inside the 4-way VEXP latency shadow!
            vector_float q0_lo, q0_hi, k0_lo, k0_hi;
            unpack_bf16_64(q0_lo, ub.io[io_slot].q, t0_off, m64);
            unpack_bf16_64(q0_hi, ub.io[io_slot].q, t0_off + 64, m64);
            unpack_bf16_64(k0_lo, ub.io[io_slot].k, t0_off, m64);
            unpack_bf16_64(k0_hi, ub.io[io_slot].k, t0_off + 64, m64);
            vector_float qinv0 = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv0 = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q0_lo, q0_lo, qinv0, m64); asc_mul(q0_hi, q0_hi, qinv0, m64);
            asc_mul(k0_lo, k0_lo, kinv0, m64); asc_mul(k0_hi, k0_hi, kinv0, m64);
            {
                vector_float pd = asc_fma(k0_hi, q0_hi, v_mul(k0_lo, q0_lo, m64), m64);
                vector_float rd;
                asc_reduce_sum(rd, pd, m64);
                asc_storealign_1st(s_M + t * 8u + t, rd);
            }

            asc_add_scalar(e0_lo, e0_lo, 1.0f, m64);
            asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
            asc_add_scalar(e1_lo, e1_lo, 1.0f, m64);
            asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);
            asc_div(e0_lo, lb_v, e0_lo, m64);
            asc_div(e0_hi, lb_v, e0_hi, m64);
            asc_div(e1_lo, lb_v, e1_lo, m64);
            asc_div(e1_hi, lb_v, e1_hi, m64);
            asc_storealign(g_out_ub + t0_off,      e0_lo, m64);
            asc_storealign(g_out_ub + t0_off + 64, e0_hi, m64);
            asc_storealign(g_out_ub + t1_off,      e1_lo, m64);
            asc_storealign(g_out_ub + t1_off + 64, e1_hi, m64);

            vector_float G0_lo, G0_hi, nG0_lo, nG0_hi;
            asc_add(G0_lo, G_lo, e0_lo, m64);
            asc_add(G0_hi, G_hi, e0_hi, m64);
            asc_add(G_lo, G0_lo, e1_lo, m64);
            asc_add(G_hi, G0_hi, e1_hi, m64);
            asc_neg(nG0_lo, G0_lo, m64);
            asc_neg(nG0_hi, G0_hi, m64);

            vector_float eG0_lo, eG0_hi, eG1_lo, eG1_hi, invG0_lo, invG0_hi;
            asc_exp(eG0_lo,   G0_lo,  m64);
            asc_exp(eG0_hi,   G0_hi,  m64);
            asc_exp(eG1_lo,   G_lo,   m64);
            asc_exp(eG1_hi,   G_hi,   m64);
            asc_exp(invG0_lo, nG0_lo, m64);
            asc_exp(invG0_hi, nG0_hi, m64);

            {
                vector_float kf0 = v_mul(k0_lo, eG0_lo, m64);
                vector_float kf1 = v_mul(k0_hi, eG0_hi, m64);
                asc_storealign(s_kqeff + t0_off,      kf0, m64);
                asc_storealign(s_kqeff + t0_off + 64, kf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, t0_off, kf0, kf1);
            }
            {
                vector_float qf0 = v_mul(q0_lo, eG0_lo, m64);
                vector_float qf1 = v_mul(q0_hi, eG0_hi, m64);
                asc_storealign(s_kqeff + q0_col,      qf0, m64);
                asc_storealign(s_kqeff + q0_col + 64, qf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, q0_col, qf0, qf1);
            }
            asc_storealign(s_kinv + t0_off,      v_mul(k0_lo, invG0_lo, m64), m64);
            asc_storealign(s_kinv + t0_off + 64, v_mul(k0_hi, invG0_hi, m64), m64);

            vector_float q1_lo, q1_hi, k1_lo, k1_hi;
            unpack_bf16_64(q1_lo, ub.io[io_slot].q, t1_off, m64);
            unpack_bf16_64(q1_hi, ub.io[io_slot].q, t1_off + 64, m64);
            unpack_bf16_64(k1_lo, ub.io[io_slot].k, t1_off, m64);
            unpack_bf16_64(k1_hi, ub.io[io_slot].k, t1_off + 64, m64);
            vector_float qinv1 = asc_loadalign_brc_elem(s_norm + t + 1u);
            vector_float kinv1 = asc_loadalign_brc_elem(s_norm + 16u + t + 1u);
            asc_mul(q1_lo, q1_lo, qinv1, m64); asc_mul(q1_hi, q1_hi, qinv1, m64);
            asc_mul(k1_lo, k1_lo, kinv1, m64); asc_mul(k1_hi, k1_hi, kinv1, m64);
            {
                vector_float pd = asc_fma(k1_hi, q1_hi, v_mul(k1_lo, q1_lo, m64), m64);
                vector_float rd;
                asc_reduce_sum(rd, pd, m64);
                asc_storealign_1st(s_M + (t + 1u) * 8u + (t + 1u), rd);
            }
            {
                vector_float kf0 = v_mul(k1_lo, eG1_lo, m64);
                vector_float kf1 = v_mul(k1_hi, eG1_hi, m64);
                asc_storealign(s_kqeff + t1_off,      kf0, m64);
                asc_storealign(s_kqeff + t1_off + 64, kf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, t1_off, kf0, kf1);
            }
            {
                vector_float qf0 = v_mul(q1_lo, eG1_lo, m64);
                vector_float qf1 = v_mul(q1_hi, eG1_hi, m64);
                asc_storealign(s_kqeff + q1_col,      qf0, m64);
                asc_storealign(s_kqeff + q1_col + 64, qf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, q1_col, qf0, qf1);
            }

            if (t + 2u < eff_s) {
                vector_float nG1_lo, nG1_hi, invG1_lo, invG1_hi;
                asc_neg(nG1_lo, G_lo, m64);
                asc_neg(nG1_hi, G_hi, m64);
                asc_exp(invG1_lo, nG1_lo, m64);
                asc_exp(invG1_hi, nG1_hi, m64);
                asc_storealign(s_kinv + t1_off,      v_mul(k1_lo, invG1_lo, m64), m64);
                asc_storealign(s_kinv + t1_off + 64, v_mul(k1_hi, invG1_hi, m64), m64);
            }
        }
        if (t < eff_s) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            vector_float q_lo, q_hi, k_lo, k_hi;
            unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
            unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
            unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
            unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
            vector_float qinv = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q_lo, q_lo, qinv, m64); asc_mul(q_hi, q_hi, qinv, m64);
            asc_mul(k_lo, k_lo, kinv, m64); asc_mul(k_hi, k_hi, kinv, m64);
            {
                vector_float p_diag = asc_fma(k_hi, q_hi, v_mul(k_lo, q_lo, m64), m64);
                vector_float r_diag;
                asc_reduce_sum(r_diag, p_diag, m64);
                asc_storealign_1st(s_M + t * 8u + t, r_diag);
            }

            vector_float d_lo, d_hi, e_lo, e_hi;
            unpack_bf16_64(d_lo, ub.io[io_slot].decay, t_off, m64);
            unpack_bf16_64(d_hi, ub.io[io_slot].decay, t_off + 64, m64);
            asc_add(d_lo, d_lo, dtb_lo, m64); asc_add(d_hi, d_hi, dtb_hi, m64);
            asc_mul(d_lo, d_lo, neg_ea, m64); asc_mul(d_hi, d_hi, neg_ea, m64);
            asc_exp(e_lo, d_lo, m64); asc_exp(e_hi, d_hi, m64);
            asc_add_scalar(e_lo, e_lo, 1.0f, m64); asc_add_scalar(e_hi, e_hi, 1.0f, m64);
            asc_div(e_lo, lb_v, e_lo, m64); asc_div(e_hi, lb_v, e_hi, m64);
            asc_storealign(g_out_ub + t_off,      e_lo, m64);
            asc_storealign(g_out_ub + t_off + 64, e_hi, m64);
            asc_add(G_lo, G_lo, e_lo, m64); asc_add(G_hi, G_hi, e_hi, m64);
            vector_float eG_lo, eG_hi;
            asc_exp(eG_lo, G_lo, m64); asc_exp(eG_hi, G_hi, m64);
            {
                vector_float kf0 = v_mul(k_lo, eG_lo, m64);
                vector_float kf1 = v_mul(k_hi, eG_hi, m64);
                asc_storealign(s_kqeff + t_off,      kf0, m64);
                asc_storealign(s_kqeff + t_off + 64, kf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, t_off, kf0, kf1);
            }
            {
                vector_float qf0 = v_mul(q_lo, eG_lo, m64);
                vector_float qf1 = v_mul(q_hi, eG_hi, m64);
                asc_storealign(s_kqeff + q_col,      qf0, m64);
                asc_storealign(s_kqeff + q_col + 64, qf1, m64);
                MKDA_STORE_2BF16_128(xkq_hi, xkq_lo, q_col, qf0, qf1);
            }
        }
    }
    #undef MKDA_STORE_2BF16_128
    if (2u * eff_s < 16u) {
        vector_uint32_t z0;
        asc_duplicate_scalar(z0, 0u);
        for (uint32_t zr = 2u * eff_s; zr < 16u; ++zr) {
            const int32_t z_off = static_cast<int32_t>(zr * HEAD_DIM);
            asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(xkq_hi + z_off), z0, m64);
            asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(xkq_lo + z_off), z0, m64);
        }
    }
    asc_mem_bar(VST_VLD);

    // -------------------------------------------------------------------------
    // Stage C1: Zero-VEXP Factorized Intra-Chunk Coupling A[t,j] & M[t,j]
    //   A[t, j] = <K_inv[j], K_eff[t]>,  M[t, j] = <K_inv[j], Q_eff[t]>
    //   NOTE: Must start at t = 0u without `#pragma unroll 1` (matches rec_chunk_phase_v_vf;
    //         t = 1u triggers a bisheng VLOOPV2_V310 +1 trip-count / -1 row miscompile!)
    // -------------------------------------------------------------------------
    {
        for (uint32_t t = 0u; t < eff_s; ++t) {
        const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
        const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
        vector_float kt_lo, kt_hi, qt_lo, qt_hi;
        asc_loadalign(kt_lo, s_kqeff, t_off);
        asc_loadalign(kt_hi, s_kqeff, t_off + 64);
        asc_loadalign(qt_lo, s_kqeff, q_col);
        asc_loadalign(qt_hi, s_kqeff, q_col + 64);

        for (uint32_t j = 0u; j < t; ++j) {
            const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
            vector_float kj_lo, kj_hi;
            asc_loadalign(kj_lo, s_kinv, j_off);
            asc_loadalign(kj_hi, s_kinv, j_off + 64);

            vector_float pa = asc_fma(kj_hi, kt_hi, v_mul(kj_lo, kt_lo, m64), m64);
            vector_float pm = asc_fma(kj_hi, qt_hi, v_mul(kj_lo, qt_lo, m64), m64);
            vector_float ra, rm;
            asc_reduce_sum(ra, pa, m64);
            asc_reduce_sum(rm, pm, m64);
            asc_storealign_1st(s_A + t * 8u + j, ra);
            asc_storealign_1st(s_M + t * 8u + j, rm);
        }
    }
    }
    asc_mem_bar(VST_VLD);
}

template <bool PrecompQKSum = false>
static __simd_vf__ void rec_cube_prep_f16_vf(
    __ubuf__ bf16* xkq_ub,
    __ubuf__ float* am_ub,
    __ubuf__ float* g_out_ub,
    __ubuf__ float* beta_out_ub,
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16
) {
    rec_cube_prep_body<PrecompQKSum, true>(
        xkq_ub, am_ub, g_out_ub, beta_out_ub, scratch, ub, io_slot, eff_s, full_s,
        a_log_val, scale, lower_bound, head_in_16);
#if CCE_MEGA_KDA_TU_ROLE == 2
    // dav-3510 4KB VF I-cache layout guard (zero-runtime-cost cold tail):
    // guarantees m4K(conv110s & prep1) == 0 and m4K(conv110/quant1 & tok_{a0,sch}) == 0 (0 executed insns).
    if constexpr (PrecompQKSum) {
        if (__builtin_expect(eff_s == 0xFFFFu, 0)) {
            asm volatile(".rept 920\n\tsnop\n\t.endr\n");
        }
    }
#endif
}

template <bool PrecompQKSum = false>
static __simd_vf__ void rec_cube_prep_std_vf(
    __ubuf__ bf16* xkq_ub,
    __ubuf__ float* am_ub,
    __ubuf__ float* g_out_ub,
    __ubuf__ float* beta_out_ub,
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16
) {
    rec_cube_prep_body<PrecompQKSum, false>(
        xkq_ub, am_ub, g_out_ub, beta_out_ub, scratch, ub, io_slot, eff_s, full_s,
        a_log_val, scale, lower_bound, head_in_16);
}

template <bool PrecompQKSum = false>
__aicore__ inline void rec_cube_prep_vf(
    __ubuf__ bf16* xkq_ub,
    __ubuf__ float* am_ub,
    __ubuf__ float* g_out_ub,
    __ubuf__ float* beta_out_ub,
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16,
    bool rec_is_bf16 = true
) {
    if (rec_is_bf16) {
        rec_cube_prep_std_vf<PrecompQKSum>(
            xkq_ub, am_ub, g_out_ub, beta_out_ub, scratch, ub, io_slot, eff_s, full_s,
            a_log_val, scale, lower_bound, head_in_16);
    } else {
        rec_cube_prep_f16_vf<PrecompQKSum>(
            xkq_ub, am_ub, g_out_ub, beta_out_ub, scratch, ub, io_slot, eff_s, full_s,
            a_log_val, scale, lower_bound, head_in_16);
    }
}

template <bool ShortEffS = false, bool IsBf16 = true>
static __simd_vf__ void rec_cube_solve_mxfp8_vf_impl(
    __ubuf__ float* uw_ub,
    __ubuf__ const float* am_ub,
    __ubuf__ const bf16* v_ub,
    __ubuf__ const bf16* gate_ub,
    __ubuf__ const float* beta_ub,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t y_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float rms_norm_eps,
    uint32_t mx_scale_alg,
    float one_c_val = 1.0f
) {
    const vector_bool m64   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1    = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);

    if constexpr (!IsBf16) {
        const uint32_t uw_rows = 2u * eff_s;
        for (uint32_t r = 0u; r < uw_rows; ++r) {
            const int32_t off = static_cast<int32_t>(r * HEAD_DIM);
            vector_float x0, x1;
            asc_loadalign(x0, uw_ub, off);
            asc_loadalign(x1, uw_ub, off + 64);
            asc_mul_scalar(x0, x0, FP16_CH0_INV_SCALE, m64);
            asc_mul_scalar(x1, x1, FP16_CH0_INV_SCALE, m64);
            asc_storealign(uw_ub + off,      x0, m64);
            asc_storealign(uw_ub + off + 64, x1, m64);
        }
        asc_mem_bar(VST_VLD);
    }

    __ubuf__ float* s_u = uw_ub;
    __ubuf__ float* s_w = uw_ub + eff_s * HEAD_DIM;
    __ubuf__ float* s_A = const_cast<__ubuf__ float*>(am_ub);
    __ubuf__ float* s_M = const_cast<__ubuf__ float*>(am_ub + 64u);
    __ubuf__ float* s_norm = ub.delta_buf;
    __ubuf__ uint16_t* s_rec_u16 = reinterpret_cast<__ubuf__ uint16_t*>(ub.delta_buf + 64u);

    // Sub-loop C2a: eff_s==6 register-held d0..d4 (0 s_u stores/reloads, 0 internal VST_VLD barriers!)
    #define MKDA_SC2A_FINISH(TI, D_LO, D_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
        const int32_t off = static_cast<int32_t>((TI) * HEAD_DIM); \
        vector_float bv = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_ub + (TI))); \
        vector_float vl, vh; \
        unpack_bf16_64(vl, v_ub, off,      m64); \
        unpack_bf16_64(vh, v_ub, off + 64, m64); \
        asc_sub((D_LO), vl, (KV_LO), m64); asc_sub((D_HI), vh, (KV_HI), m64); \
        asc_mul((D_LO), (D_LO), bv, m64);  asc_mul((D_HI), (D_HI), bv, m64); \
        vector_float mtt = asc_loadalign_brc_elem(s_M + (TI) * 8u + (TI)); \
        (O_LO) = asc_fma((D_LO), mtt, (O_LO), m64); \
        (O_HI) = asc_fma((D_HI), mtt, (O_HI), m64); \
        asc_storealign(s_w + off,      (O_LO), m64); \
        asc_storealign(s_w + off + 64, (O_HI), m64); \
        vector_float osq = asc_fma((O_HI), (O_HI), v_mul((O_LO), (O_LO), m64), m64); \
        vector_float osum; \
        asc_reduce_sum(osum, osq, m64); \
        asc_storealign_1st(s_norm + (TI), osum); \
    } while (0)
    #define MKDA_SC2A_FMA(TI, JI, DJ_LO, DJ_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
        vector_float av = asc_loadalign_brc_elem(s_A + (TI) * 8u + (JI)); \
        vector_float mv = asc_loadalign_brc_elem(s_M + (TI) * 8u + (JI)); \
        (KV_LO) = asc_fma((DJ_LO), av, (KV_LO), m64); (KV_HI) = asc_fma((DJ_HI), av, (KV_HI), m64); \
        (O_LO)  = asc_fma((DJ_LO), mv, (O_LO),  m64); (O_HI)  = asc_fma((DJ_HI), mv, (O_HI),  m64); \
    } while (0)
    if constexpr (ShortEffS) {
        if (eff_s >= 2u) {
        vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi;
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_SC2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
            asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
            MKDA_SC2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 3u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
            asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
            MKDA_SC2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 4u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
            asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
            MKDA_SC2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 5u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d4_lo, d4_hi;
            asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
            asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
            MKDA_SC2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        } else {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d0_lo, d0_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_SC2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
    } else if (eff_s == 6u) {
        vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi, d4_lo, d4_hi;
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_SC2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
            asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
            MKDA_SC2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
            asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
            MKDA_SC2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
            asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
            MKDA_SC2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
            asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
            MKDA_SC2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d5_lo, d5_hi;
            asc_loadalign(kv_lo, s_u, 640); asc_loadalign(kv_hi, s_u, 704);
            asc_loadalign(o_lo,  s_w, 640); asc_loadalign(o_hi,  s_w, 704);
            MKDA_SC2A_FMA(5u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(5u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(5u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(5u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FMA(5u, 4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_SC2A_FINISH(5u, d5_lo, d5_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        #undef MKDA_SC2A_FINISH
        #undef MKDA_SC2A_FMA
    } else {
        #pragma unroll 1
        for (uint32_t t = 0u; t < eff_s; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, t_off);
            asc_loadalign(kv_hi, s_u, t_off + 64);
            asc_loadalign(o_lo,  s_w, t_off);
            asc_loadalign(o_hi,  s_w, t_off + 64);

            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float dj_lo, dj_hi;
                asc_loadalign(dj_lo, s_u, j_off);
                asc_loadalign(dj_hi, s_u, j_off + 64);
                vector_float a_v = asc_loadalign_brc_elem(s_A + t * 8u + j);
                vector_float m_v = asc_loadalign_brc_elem(s_M + t * 8u + j);
                kv_lo = asc_fma(dj_lo, a_v, kv_lo, m64);
                kv_hi = asc_fma(dj_hi, a_v, kv_hi, m64);
                o_lo  = asc_fma(dj_lo, m_v, o_lo,  m64);
                o_hi  = asc_fma(dj_hi, m_v, o_hi,  m64);
            }

            vector_float beta_v = asc_loadalign_brc_elem(const_cast<__ubuf__ float*>(beta_ub + t));
            vector_float v_lo, v_hi, d_lo, d_hi;
            unpack_bf16_64(v_lo, v_ub, t_off, m64);
            unpack_bf16_64(v_hi, v_ub, t_off + 64, m64);
            asc_sub(d_lo, v_lo, kv_lo, m64);
            asc_sub(d_hi, v_hi, kv_hi, m64);
            asc_mul(d_lo, d_lo, beta_v, m64);
            asc_mul(d_hi, d_hi, beta_v, m64);

            if (t + 1u < eff_s) {
                asc_storealign(s_u + t_off, d_lo, m64);
                asc_storealign(s_u + t_off + 64, d_hi, m64);
            }

            vector_float m_tt = asc_loadalign_brc_elem(s_M + t * 8u + t);
            o_lo = asc_fma(d_lo, m_tt, o_lo, m64);
            o_hi = asc_fma(d_hi, m_tt, o_hi, m64);
            asc_storealign(s_w + t_off, o_lo, m64);
            asc_storealign(s_w + t_off + 64, o_hi, m64);

            vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
            vector_float osum;
            asc_reduce_sum(osum, osq, m64);
            asc_storealign_1st(s_norm + t, osum);

            if (t + 1u < eff_s) {
                asc_mem_bar(VST_VLD);
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Batched O-Norms: 1 VSQRT + 1 VDIV for all eff_s tokens!
    vector_float one_c, gam_lo, gam_hi;
    asc_duplicate_scalar(one_c, one_c_val);
    {
        vector_float os;
        asc_loadalign(os, s_norm, 0);
        asc_mul_scalar(os, os, INV_HEAD_DIM, m1);
        asc_add_scalar(os, os, rms_norm_eps, m1);
        asc_sqrt(os, os, m1);
        asc_div(os, one_c, os, m1);
        asc_storealign(s_norm, os, m1);
    }
    asc_loadalign(gam_lo, ub.norm_gamma, 0);
    asc_loadalign(gam_hi, ub.norm_gamma, 64);
    asc_mem_bar(VST_VLD);

    // Sub-loop C2b: 2-Pass 4-Way Sigmoid + Single-Barrier MXFP8 Quant (0 VCVTFF!)
    __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
    __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
    __ubuf__ uint16_t* s_u_bf = reinterpret_cast<__ubuf__ uint16_t*>(s_u);
    vector_store_unalign stu;

    vector_uint16_t v_0, v_8, v_255, v_262, v_exp_mask;
    asc_duplicate_scalar(v_0,        static_cast<uint16_t>(0u));
    asc_duplicate_scalar(v_8,        static_cast<uint16_t>(8u));
    asc_duplicate_scalar(v_255,      static_cast<uint16_t>(255u));
    asc_duplicate_scalar(v_262,      static_cast<uint16_t>(262u));
    asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));

    #define MKDA_SMX_EMIT_SCALE(PI, U0, U1) do { \
        asc_storealign(s_u_bf + (PI) * 256u,        (U0), m16); \
        asc_storealign(s_u_bf + (PI) * 256u + 128u, (U1), m16); \
        vector_uint16_t exp_u16; \
        if (mx_scale_alg == 0u) { \
            vector_uint16_t e0 = asc_and((U0), v_exp_mask, m16); \
            vector_uint16_t e1 = asc_and((U1), v_exp_mask, m16); \
            vector_uint16_t em = asc_max(e0, e1, m16); \
            vector_uint16_t blk = asc_reduce_max_datablock(em, m16); \
            exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
        } else { \
            vector_uint16_t v_abs_mask, v_mant_mask, v_1; \
            asc_duplicate_scalar(v_abs_mask,  static_cast<uint16_t>(0x7FFFu)); \
            asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu)); \
            asc_duplicate_scalar(v_1,         static_cast<uint16_t>(1u)); \
            vector_uint16_t a0 = asc_and((U0), v_abs_mask, m16); \
            vector_uint16_t a1 = asc_and((U1), v_abs_mask, m16); \
            vector_uint16_t am = asc_max(a0, a1, m16); \
            vector_uint16_t blk = asc_reduce_max_datablock(am, m16); \
            vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
            vector_uint16_t mant = asc_and(blk, v_mant_mask, m16); \
            vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16); \
            vector_uint16_t e_inc = asc_add(e_raw, v_1, m16); \
            vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16); \
            vector_bool do_inc = asc_and(gt60, not_inf, m16); \
            exp_u16 = asc_select(e_inc, e_raw, do_inc); \
        } \
        vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16); \
        vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16); \
        vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16); \
        sc_u16 = asc_select(v_255, sc_u16, is_inf); \
        vector_uint8_t sc_u8, sc_hi_dum; \
        asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16); \
        asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u); \
        vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16); \
        vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16); \
        vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16); \
        rec_u16 = asc_select(v_0, rec_u16, is_zero); \
        rec_u16 = asc_select(v_0, rec_u16, is_inf); \
        asc_storealign(s_rec_u16 + (PI) * 16u, rec_u16, m_vl8); \
    } while (0)

    const uint32_t n_pairs = (eff_s + 1u) >> 1u;
    uint32_t p = 0u;
    #pragma unroll 1
    for (; (p << 1u) + 1u < eff_s; ++p) {
        const uint32_t t0 = p << 1u;
        const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
        const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);

        vector_float g0_lo, g0_hi, g1_lo, g1_hi;
        unpack_bf16_64(g0_lo, gate_ub, t0_off,      m64);
        unpack_bf16_64(g0_hi, gate_ub, t0_off + 64, m64);
        unpack_bf16_64(g1_lo, gate_ub, t1_off,      m64);
        unpack_bf16_64(g1_hi, gate_ub, t1_off + 64, m64);

        asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
        asc_neg(g1_lo, g1_lo, m64); asc_neg(g1_hi, g1_hi, m64);
        asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
        asc_exp(g1_lo, g1_lo, m64); asc_exp(g1_hi, g1_hi, m64);

        vector_float o0_lo, o0_hi, o1_lo, o1_hi;
        asc_loadalign(o0_lo, s_w, t0_off); asc_loadalign(o0_hi, s_w, t0_off + 64);
        asc_loadalign(o1_lo, s_w, t1_off); asc_loadalign(o1_hi, s_w, t1_off + 64);
        vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
        vector_float inv1 = asc_loadalign_brc_elem(s_norm + t0 + 1u);
        asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
        asc_mul(o1_lo, o1_lo, inv1,   m64); asc_mul(o1_hi, o1_hi, inv1,   m64);
        asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
        asc_mul(o1_lo, o1_lo, gam_lo, m64); asc_mul(o1_hi, o1_hi, gam_hi, m64);

        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_add_scalar(g1_lo, g1_lo, 1.0f, m64); asc_add_scalar(g1_hi, g1_hi, 1.0f, m64);
        asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
        asc_div(g1_lo, one_c, g1_lo, m64); asc_div(g1_hi, one_c, g1_hi, m64);

        asc_mul(o0_lo, o0_lo, g0_lo, m64); asc_mul(o0_hi, o0_hi, g0_hi, m64);
        asc_mul(o1_lo, o1_lo, g1_lo, m64); asc_mul(o1_hi, o1_hi, g1_hi, m64);

        vector_bf16 y0_bf, y1_bf;
        pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
        pack_bf16_128(y1_bf, o1_lo, o1_hi, m16);
        vector_uint16_t u0, u1;
        asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, (vector_uint16_t&)y1_bf);
        MKDA_SMX_EMIT_SCALE(p, u0, u1);
    }
    if ((p << 1u) < eff_s) {
        const uint32_t t0 = p << 1u;
        const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
        vector_float g0_lo, g0_hi, o0_lo, o0_hi;
        unpack_bf16_64(g0_lo, gate_ub, t0_off,      m64);
        unpack_bf16_64(g0_hi, gate_ub, t0_off + 64, m64);
        asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
        asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
        asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
        asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
        asc_loadalign(o0_lo, s_w, t0_off); asc_loadalign(o0_hi, s_w, t0_off + 64);
        vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
        asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
        asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
        asc_mul(o0_lo, o0_lo, g0_lo,  m64); asc_mul(o0_hi, o0_hi, g0_hi,  m64);
        vector_bf16 y0_bf;
        pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
        vector_uint16_t u0, u1;
        asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, v_0);
        MKDA_SMX_EMIT_SCALE(p, u0, u1);
    }
    #undef MKDA_SMX_EMIT_SCALE

    uint32_t t_done = n_pairs << 1u;
    if (t_done < full_s) {
        vector_uint8_t z_u8 = reinterpret_cast<const vector_uint8_t&>(v_0);
        vector_uint32_t z_u32 = reinterpret_cast<const vector_uint32_t&>(v_0);
        for (; t_done < full_s; t_done += 2u) {
            asc_storeunalign_postupdate(sc_ptr, stu, z_u8, 8u);
            asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + t_done * HEAD_DIM), z_u32, m64);
        }
    }
    asc_storeunalign_post(sc_ptr, stu, 0);
    asc_mem_bar(VST_VLD);

    vector_uint32_t hi_mask;
    asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
    #pragma unroll 1
    for (uint32_t p2 = 0u; p2 < n_pairs; ++p2) {
        vector_uint16_t u0, u1;
        asc_loadalign(u0, s_u_bf, static_cast<int32_t>(p2 * 256u));
        asc_loadalign(u1, s_u_bf, static_cast<int32_t>(p2 * 256u + 128u));
        vector_bfloat16_t rec_brc;
        asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(s_rec_u16 + p2 * 16u));

        vector_bfloat16_t s0, s1;
        asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
        asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);

        vector_bfloat16_t b_lo, b_hi;
        asc_intlv(b_lo, b_hi, s0, s1);
        __ubuf__ fp8* dst_p = dst_fp8 + p2 * 256u;
        {
            vector_float ev, od, v0, v1;
            unpack_bf16_pair_vshl_vand(ev, od, b_lo, hi_mask, m64);
            asc_intlv(v0, v1, ev, od);
            vector_fp8_e4m3fn_t q0, q1;
            asc_float2e4m3_rn_sat(q0, v0, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q1, v1, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p),        (vector_uint32_t&)q0, m64);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 64u),  (vector_uint32_t&)q1, m64);
        }
        {
            vector_float ev, od, v2, v3;
            unpack_bf16_pair_vshl_vand(ev, od, b_hi, hi_mask, m64);
            asc_intlv(v2, v3, ev, od);
            vector_fp8_e4m3fn_t q2, q3;
            asc_float2e4m3_rn_sat(q2, v2, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q3, v3, m64,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 128u), (vector_uint32_t&)q2, m64);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 192u), (vector_uint32_t&)q3, m64);
        }
    }

    __ubuf__ uint32_t* dst_sc_32b =
        reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
    __ubuf__ const uint32_t* src_packed_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(ub.yg_scale[y_slot]);
    vector_uint32_t vs0;
    asc_loadalign_brc_elem2datablock(vs0, const_cast<__ubuf__ uint32_t*>(src_packed_u32));
    asc_storealign(dst_sc_32b, vs0, m64);
    if (full_s > 8u) {
        vector_uint32_t vs1;
        asc_loadalign_brc_elem2datablock(vs1, const_cast<__ubuf__ uint32_t*>(src_packed_u32 + 8u));
        asc_storealign(dst_sc_32b + 64u, vs1, m64);
    }
    asc_mem_bar(VST_VLD);
}

template <bool ShortEffS = false>
__aicore__ inline void rec_cube_solve_mxfp8_vf(
    __ubuf__ float* uw_ub,
    __ubuf__ const float* am_ub,
    __ubuf__ const bf16* v_ub,
    __ubuf__ const bf16* gate_ub,
    __ubuf__ const float* beta_ub,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t y_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float rms_norm_eps,
    uint32_t mx_scale_alg,
    float one_c_val = 1.0f,
    bool is_fp16 = false
) {
    if (__builtin_expect(is_fp16, 0)) {
        rec_cube_solve_mxfp8_vf_impl<ShortEffS, false>(
            uw_ub, am_ub, v_ub, gate_ub, beta_ub, ub, y_slot, eff_s, full_s,
            rms_norm_eps, mx_scale_alg, one_c_val);
    } else {
        rec_cube_solve_mxfp8_vf_impl<ShortEffS, true>(
            uw_ub, am_ub, v_ub, gate_ub, beta_ub, ub, y_slot, eff_s, full_s,
            rms_norm_eps, mx_scale_alg, one_c_val);
    }
}

__aicore__ inline bool aiv_has_replay_acc_ge(const MegaKdaParams& p, uint32_t min_acc);

__aicore__ inline void aiv_issue_cube_prep_prefetch(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t slot,
    __gm__ const bf16* raw_panel_bf16_gm,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    uint32_t b_cur,
    uint32_t head,
    uint32_t panel_h0,
    uint32_t panel_n,
    bool ext_scna = false
) {
    const uint32_t S = p.S;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    const int32_t conv_slot = load_conv_slot(p, b_cur);
    const uint32_t eff_s = batch_eff_steps(p, b_cur);
    if (is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u)) {
        const int32_t conv_acc = load_conv_acc(p, b_cur);
        const uint32_t hist_off = clamp_conv_hist_off(conv_acc, p.conv_state_len);
        const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
        const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
        const uint64_t raw_panel_cols = static_cast<uint64_t>(3u * panel_n * HEAD_DIM);
        const uint64_t raw_row_stride_bytes = raw_panel_cols * sizeof(bf16);
        __ubuf__ uint8_t* st_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[slot]);
        __gm__ const bf16* conv_st_gm = to_gm_ptr<const bf16>(p.conv_state);
        #pragma unroll
        for (uint32_t br = 0u; br < 3u; ++br) {
            __ubuf__ bf16* hist_dst =
                reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
            __ubuf__ void* w_dst =
                static_cast<__ubuf__ void*>(st_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE);
            aiv_load_conv_weight(w_dst, p, br, head);
            const uint64_t conv_ch_off =
                (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
            const uint64_t st_elem =
                static_cast<uint64_t>(conv_slot) * p.stride_conv_slot +
                static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
            asc_copy_gm2ub_align(
                hist_dst, const_cast<__gm__ bf16*>(conv_st_gm + st_elem),
                3u, ROW_BYTES, 0u, 0u, false,
                asc_load_l2_cache_mode::NOTALLOC_KEEP,
                conv_row_stride_bytes, ROW_BYTES);
            const uint32_t raw_ch_off = (br * panel_n + (head - panel_h0)) * HEAD_DIM;
            const uint64_t raw_elem = static_cast<uint64_t>(b_cur) * S * raw_panel_cols + raw_ch_off;
            const asc_load_l2_cache_mode raw_l2_prep =
                ext_scna
                    ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                    : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            asc_copy_gm2ub_align(
                hist_dst + 3u * HEAD_DIM,
                const_cast<__gm__ bf16*>(raw_panel_bf16_gm + raw_elem),
                S, ROW_BYTES, 0u, 0u, false,
                raw_l2_prep,
                raw_row_stride_bytes, ROW_BYTES);
        }
    }

    const int32_t ssm_slot = load_ssm_slot(p, b_cur, b_cur);
    if (!is_valid_slot(ssm_slot, p.pad_slot_id) || eff_s == 0u) return;

    const uint64_t row_off_ws = static_cast<uint64_t>(b_cur) * S * p.P + static_cast<uint64_t>(head) * HEAD_DIM;
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    const asc_load_l2_cache_mode sc_l2_prep =
        ext_scna
            ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
            : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    asc_copy_gm2ub_align(
        ub.io[slot].decay, const_cast<__gm__ bf16*>(ws_decay + row_off_ws),
        S, ROW_BYTES, 0u, 0u, false, sc_l2_prep,
        ws_stride_bytes, ROW_BYTES);

    constexpr uint32_t BETA_SLICE_BYTES = FRACTAL_W * sizeof(bf16);
    const uint32_t beta_h0 = head & ~(FRACTAL_W - 1u);
    if (p.N_pad == FRACTAL_W) {
        const uint32_t beta_bytes = S * BETA_SLICE_BYTES;
        asc_copy_gm2ub_align(
            ub.io[slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_cur) * S * FRACTAL_W),
            1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_bytes, beta_bytes);
    } else {
        const uint64_t beta_stride_bytes = static_cast<uint64_t>(p.N_pad) * sizeof(bf16);
        asc_copy_gm2ub_align(
            ub.io[slot].beta,
            const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_cur) * S * p.N_pad + beta_h0),
            S, BETA_SLICE_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            beta_stride_bytes, BETA_SLICE_BYTES);
    }

    if (p.dt_bias_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.io[slot].dt_bias),
            to_gm_ptr<bf16>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(bf16), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(bf16), HEAD_DIM * sizeof(bf16));
    } else {
        asc_copy_gm2ub_align(
            ub.io[slot].dt_bias,
            to_gm_ptr<float>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(float), HEAD_DIM * sizeof(float));
    }
}

static __aicore__ __attribute__((noinline)) void aiv_run_cube_prep_panel(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const bf16* raw_panel_bf16_gm,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ bf16* ws_xkq_out,
    __gm__ float* ws_am_out,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv,
    uint32_t raw_h0_override = 0xFFFFFFFFu,
    uint32_t raw_pn_override = 0u,
    uint32_t xkq_stride_n_override = 0u,
    uint32_t xkq_h_off = 0u
) {
    if (panel_n == 0u) return;
    const uint32_t total_items = panel_n * p.B;
    if (aiv_id >= total_items) return;
    const uint32_t raw_h0 = (raw_h0_override != 0xFFFFFFFFu) ? raw_h0_override : panel_h0;
    const uint32_t raw_pn = (raw_pn_override != 0u) ? raw_pn_override : panel_n;
    const uint32_t xkq_sn = (xkq_stride_n_override != 0u) ? xkq_stride_n_override : panel_n;

    const uint32_t my_count = (total_items - 1u - aiv_id) / num_aiv + 1u;
    const uint32_t S = p.S;
    const uint32_t L = p.replayssm_cache_len;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);
    constexpr uint32_t xkq_rows = 32u;
    constexpr uint32_t xkq_bytes = xkq_rows * HEAD_DIM * static_cast<uint32_t>(sizeof(bf16));
    constexpr uint64_t xkq_item_elems = static_cast<uint64_t>(xkq_rows) * HEAD_DIM;
    constexpr uint32_t AM_BYTES  = 128u * sizeof(float);
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);

    __gm__ bf16*  conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    __gm__ bf16*  rawv_gm = to_gm_ptr<bf16>(p.replayssm_rawv);
    __gm__ bf16*  rawk_gm = to_gm_ptr<bf16>(p.replayssm_rawk);
    __gm__ float* gk_gm   = to_gm_ptr<float>(p.replayssm_g);
    __gm__ float* beta_gm = to_gm_ptr<float>(p.replayssm_beta);

    __ubuf__ float* prep_scratch = ub.state_buf[2];
    __ubuf__ uint8_t* out_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[2]);
    __ubuf__ bf16*  xkq_ub[2]      = { reinterpret_cast<__ubuf__ bf16*>(out_u8 + 16384u),
                                       reinterpret_cast<__ubuf__ bf16*>(out_u8 + 32768u) };
    __ubuf__ float* am_ub[2]       = { reinterpret_cast<__ubuf__ float*>(out_u8 + 24576u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 40960u) };
    __ubuf__ float* g_out_ub[2]    = { reinterpret_cast<__ubuf__ float*>(out_u8 + 25088u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 41472u) };
    __ubuf__ float* beta_out_ub[2] = { reinterpret_cast<__ubuf__ float*>(out_u8 + 29184u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 45568u) };

    bool conv_mte3_busy[2] = {false, false};
    bool out_mte3_busy[2]  = {false, false};
    bool v_mte2_busy[2]    = {false, false};

    uint32_t cur_local = aiv_id;
    uint32_t h_rel = cur_local / p.B;
    uint32_t b_cur = cur_local - h_rel * p.B;
    uint32_t h_cur = panel_h0 + h_rel;

    const bool prep_ext_scna = (p.B >= 24u) && aiv_has_replay_acc_ge(p, 1u);
    aiv_issue_cube_prep_prefetch(ub, p, 0u, raw_panel_bf16_gm, ws_decay, ws_beta, b_cur, h_cur, raw_h0, raw_pn, prep_ext_scna);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(0u);

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t slot = ii & 1u;
        const uint32_t nxt_slot = slot ^ 1u;
        const bool has_next = (ii + 1u < my_count);
        const uint32_t nxt_local = cur_local + num_aiv;
        uint32_t b_nxt = 0u, h_nxt = 0u;
        if (has_next) {
            const uint32_t nh_rel = nxt_local / p.B;
            b_nxt = nxt_local - nh_rel * p.B;
            h_nxt = panel_h0 + nh_rel;
        }

        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        pipe_wait<PIPE_MTE2, PIPE_MTE3>(slot);

        if (has_next) {
            if (conv_mte3_busy[nxt_slot]) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(nxt_slot);
                conv_mte3_busy[nxt_slot] = false;
            }
            if (v_mte2_busy[nxt_slot]) {
                pipe_wait<PIPE_V, PIPE_MTE2>(nxt_slot);
                v_mte2_busy[nxt_slot] = false;
            }
            aiv_issue_cube_prep_prefetch(ub, p, nxt_slot, raw_panel_bf16_gm, ws_decay, ws_beta, b_nxt, h_nxt, raw_h0, raw_pn, prep_ext_scna);
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_slot);
            pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt_slot);
        }

        if (out_mte3_busy[slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + slot);
            out_mte3_busy[slot] = false;
        }

        const uint32_t eff_s = batch_eff_steps(p, b_cur);
        const int32_t conv_slot = load_conv_slot(p, b_cur);
        const int32_t ssm_slot  = load_ssm_slot(p, b_cur, b_cur);
        const int32_t ring_slot = load_ring_slot(p, b_cur);
        const bool valid_conv = is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u);
        const bool valid_ssm  = is_valid_slot(ssm_slot, p.pad_slot_id) && (eff_s > 0u);
        const bool valid_ring = valid_ssm && is_valid_slot(ring_slot, p.pad_slot_id);

        const bool conv_f16  = (p.conv_state_is_fp32 == 2u);
        const bool rec_bf16  = (p.rec_state_is_bf16 != 2u);
        bool precomp_qk = false;
        if (valid_conv) {
            __ubuf__ uint8_t* cur_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[slot]);
            if (!conv_f16) {
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    __ubuf__ bf16* hist_wb =
                        reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                    const uint64_t conv_ch_off =
                        (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                    const uint64_t st_wb_elem = static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem, hist_wb + HEAD_DIM,
                        eff_s + 2u, ROW_BYTES, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                        conv_row_stride_bytes, ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
                conv_mte3_busy[slot] = true;
            }

            if (valid_ssm) {
                const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                    if (__builtin_expect(conv_f16, 0)) {
                        conv1d_silu_3br_bf16in_vf<true, true, true>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v, cur_u8, eff_s, false, ub.sq_buf);
                    } else {
                        conv1d_silu_3br_bf16in_vf<true, true, false>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v, cur_u8, eff_s, false, ub.sq_buf);
                    }
                    precomp_qk = true;
                } else {
                    if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                        #pragma unroll
                        for (uint32_t br = 0u; br < 3u; ++br) {
                            conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                        }
                    }
                    if (__builtin_expect(conv_f16, 0)) {
                        conv1d_silu_3br_bf16in_vf<false, false, true>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v, cur_u8, eff_s, conv_w_f32, nullptr);
                    } else {
                        conv1d_silu_3br_bf16in_vf<false, false, false>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v, cur_u8, eff_s, conv_w_f32, nullptr);
                    }
                }
            } else if (__builtin_expect(conv_f16, 0)) {
                conv_f16_pack_wb_3br_vf(cur_u8, eff_s);
            }
            if (__builtin_expect(conv_f16, 0)) {
                pipe_sync<PIPE_V, PIPE_MTE3>(slot);
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    __ubuf__ bf16* hist_wb =
                        reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                    const uint64_t conv_ch_off =
                        (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                    const uint64_t st_wb_elem = static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem, hist_wb + HEAD_DIM,
                        eff_s + 2u, ROW_BYTES, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                        conv_row_stride_bytes, ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
                conv_mte3_busy[slot] = true;
            }
        } else if (valid_ssm) {
            conv1d_zero_seq_vf(ub.io[slot].q, S);
            conv1d_zero_seq_vf(ub.io[slot].k, S);
            conv1d_zero_seq_vf(ub.io[slot].v, S);
        }

        if (valid_ssm) {
            if (p.dt_bias_is_bf16 != 0u) {
                unpack_bf16_128_inplace_vf(ub.io[slot].dt_bias);
            }
            const float a_log_val = load_a_log_f32(p, h_cur);
            const uint32_t h16 = h_cur & (FRACTAL_W - 1u);
            if (precomp_qk) {
                rec_cube_prep_vf<true>(
                    xkq_ub[slot], am_ub[slot], g_out_ub[slot], beta_out_ub[slot], prep_scratch, ub, slot, eff_s, S,
                    a_log_val, p.scale, p.lower_bound, h16, rec_bf16);
            } else {
                rec_cube_prep_vf<false>(
                    xkq_ub[slot], am_ub[slot], g_out_ub[slot], beta_out_ub[slot], prep_scratch, ub, slot, eff_s, S,
                    a_log_val, p.scale, p.lower_bound, h16, rec_bf16);
            }
            pipe_arrive<PIPE_V, PIPE_MTE2>(slot);
            v_mte2_busy[slot] = true;

            pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
            const uint64_t xkq_bh_idx = static_cast<uint64_t>(b_cur) * xkq_sn + (xkq_h_off + (h_cur - panel_h0));
            __gm__ bf16* xkq_dst_hi = ws_xkq_out + xkq_bh_idx * xkq_item_elems;
            __gm__ bf16* xkq_dst_lo = xkq_dst_hi + 16ull * HEAD_DIM;
            // RC-5a: Zero-Vector-ALU FRACTAL_NZ [8_k, 16_m, 16_k] MTE3 pack for Hi+Lo BF16 KQ2!
            #pragma unroll
            for (uint32_t kf = 0u; kf < 8u; ++kf) {
                asc_copy_ub2gm_align(
                    xkq_dst_hi + static_cast<uint64_t>(kf) * 256ull,
                    xkq_ub[slot] + kf * FRACTAL_W,
                    FRACTAL_W, FRACTAL_W * static_cast<uint32_t>(sizeof(bf16)),
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    FRACTAL_W * static_cast<uint32_t>(sizeof(bf16)),
                    HEAD_DIM * static_cast<uint32_t>(sizeof(bf16)));
                asc_copy_ub2gm_align(
                    xkq_dst_lo + static_cast<uint64_t>(kf) * 256ull,
                    xkq_ub[slot] + 16u * HEAD_DIM + kf * FRACTAL_W,
                    FRACTAL_W, FRACTAL_W * static_cast<uint32_t>(sizeof(bf16)),
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    FRACTAL_W * static_cast<uint32_t>(sizeof(bf16)),
                    HEAD_DIM * static_cast<uint32_t>(sizeof(bf16)));
            }
            asc_copy_ub2gm_align(
                ws_am_out + static_cast<uint64_t>(cur_local) * 128ull,
                am_ub[slot], 1u, AM_BYTES,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, AM_BYTES, AM_BYTES);

            if (valid_ring) {
                const uint64_t rawv_base = static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot + static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t rawk_base = static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot + static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t gk_base   = static_cast<uint64_t>(ring_slot) * p.stride_g_slot    + static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t beta_base = static_cast<uint64_t>(ring_slot) * p.stride_beta_slot + static_cast<uint64_t>(h_cur) * L;
                const uint32_t eff_beta_wr = ((eff_s + 7u) / 8u) * 8u;
                const uint32_t kv_bytes = eff_s * ROW_BYTES;
                const uint32_t g_bytes  = eff_s * G_ROW_BYTES;
                const uint32_t b_bytes  = eff_beta_wr * sizeof(float);
                asc_copy_ub2gm_align(
                    rawv_gm + rawv_base, ub.io[slot].v, 1u, kv_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(
                    rawk_gm + rawk_base, ub.io[slot].k, 1u, kv_bytes,
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(
                    gk_gm + gk_base, g_out_ub[slot], 1u, g_bytes,
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN, g_bytes, g_bytes);
                asc_copy_ub2gm_align(
                    beta_gm + beta_base, beta_out_ub[slot], 1u, b_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, b_bytes, b_bytes);
            }
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
            out_mte3_busy[slot] = true;
        }

        cur_local = nxt_local;
        b_cur = b_nxt;
        h_cur = h_nxt;
    }

    if (conv_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (conv_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
    if (v_mte2_busy[0])    pipe_wait<PIPE_V, PIPE_MTE2>(0u);
    if (v_mte2_busy[1])    pipe_wait<PIPE_V, PIPE_MTE2>(1u);
    if (out_mte3_busy[0])  pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (out_mte3_busy[1])  pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline void aiv_cube_solve_in_ptrs(
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t s,
    __ubuf__ float*& uw_p,
    __ubuf__ float*& am_p,
    __ubuf__ bf16*& v_p,
    __ubuf__ bf16*& g_p,
    __ubuf__ float*& b_p
) {
    __ubuf__ uint8_t* base = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[s]);
    uw_p = reinterpret_cast<__ubuf__ float*>(base);
    am_p = reinterpret_cast<__ubuf__ float*>(base + 8192u);
    v_p  = reinterpret_cast<__ubuf__ bf16*>(base + 8704u);
    g_p  = reinterpret_cast<__ubuf__ bf16*>(base + 12800u);
    b_p  = reinterpret_cast<__ubuf__ float*>(base + 16896u);
}

template <bool HasExtGate>
__aicore__ inline void aiv_cube_solve_prefetch(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t s,
    uint32_t local_item,
    uint32_t b_abs,
    uint32_t h_abs,
    __gm__ const float* ws_uw,
    __gm__ const float* ws_am,
    __gm__ const bf16* ws_gate,
    __gm__ const bf16* rawv_gm,
    __gm__ const float* beta_gm,
    uint64_t uw_item_elems,
    uint64_t ws_stride_bytes,
    bool ext_scna = false
) {
    const uint32_t eff_s = batch_eff_steps(p, b_abs);
    const int32_t ssm_slot = load_ssm_slot(p, b_abs, b_abs);
    const int32_t ring_slot = load_ring_slot(p, b_abs);
    if (eff_s == 0u || !is_valid_slot(ssm_slot, p.pad_slot_id) || !is_valid_slot(ring_slot, p.pad_slot_id)) {
        return;
    }
    const uint32_t S = p.S;
    const uint32_t L = p.replayssm_cache_len;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t AM_BYTES  = 128u * sizeof(float);

    __ubuf__ float *uw_p, *am_p, *b_p;
    __ubuf__ bf16 *v_p, *g_p;
    aiv_cube_solve_in_ptrs(ub, s, uw_p, am_p, v_p, g_p, b_p);

    const uint32_t uw_bytes = 2u * eff_s * HEAD_DIM * static_cast<uint32_t>(sizeof(float));
    // ws_uw & ws_am are single-consumer ephemeral scratch: NOTALLOC_CLEAN hits L2 and drops dead lines cleanly!
    asc_copy_gm2ub_align(
        uw_p, const_cast<__gm__ float*>(ws_uw + static_cast<uint64_t>(local_item) * uw_item_elems),
        1u, uw_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, uw_bytes, uw_bytes);
    asc_copy_gm2ub_align(
        am_p, const_cast<__gm__ float*>(ws_am + static_cast<uint64_t>(local_item) * 128ull),
        1u, AM_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, AM_BYTES, AM_BYTES);

    const uint64_t rawv_base = static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot + static_cast<uint64_t>(h_abs) * L * HEAD_DIM;
    const uint64_t beta_base = static_cast<uint64_t>(ring_slot) * p.stride_beta_slot + static_cast<uint64_t>(h_abs) * L;
    const uint32_t v_bytes = eff_s * ROW_BYTES;
    const uint32_t b_bytes = ((eff_s + 7u) / 8u) * 8u * static_cast<uint32_t>(sizeof(float));
    asc_copy_gm2ub_align(
        v_p, const_cast<__gm__ bf16*>(rawv_gm + rawv_base),
        1u, v_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, v_bytes, v_bytes);
    asc_copy_gm2ub_align(
        b_p, const_cast<__gm__ float*>(beta_gm + beta_base),
        1u, b_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, b_bytes, b_bytes);

    __gm__ const bf16* gate_src = nullptr;
    uint64_t gate_stride_bytes = ws_stride_bytes;
    asc_load_l2_cache_mode gate_l2_slv =
        ext_scna
            ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
            : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    if constexpr (HasExtGate) {
        gate_src = to_gm_ptr<const bf16>(p.ext_output_gate) +
                   static_cast<uint64_t>(b_abs) * S * p.stride_ext_gate_row +
                   static_cast<uint64_t>(h_abs) * HEAD_DIM;
        gate_stride_bytes = p.stride_ext_gate_row * sizeof(bf16);
        gate_l2_slv = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    } else {
        gate_src = ws_gate + static_cast<uint64_t>(b_abs) * S * p.P + static_cast<uint64_t>(h_abs) * HEAD_DIM;
    }
    asc_copy_gm2ub_align(
        g_p, const_cast<__gm__ bf16*>(gate_src),
        eff_s, ROW_BYTES, 0u, 0u, false, gate_l2_slv,
        gate_stride_bytes, ROW_BYTES);
}

template <bool HasExtGate, bool YgOutNZ = false, bool ShortEffS = false>
static __aicore__ __attribute__((noinline)) void aiv_run_cube_solve_panel_mxfp8_nd_impl(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const float* ws_uw,
    __gm__ const float* ws_am,
    __gm__ const bf16* ws_gate,
    __gm__ fp8* ws_yg_fp8_out,
    __gm__ uint8_t* ws_yg_scale_out,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    if (panel_n == 0u) return;
    const uint32_t total_items = panel_n * p.B;
    if (aiv_id >= total_items) return;

    const uint32_t my_count = (total_items - 1u - aiv_id) / num_aiv + 1u;
    const uint32_t S = p.S;
    const uint64_t uw_item_elems = static_cast<uint64_t>(2u * S) * HEAD_DIM;
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);

    __gm__ const bf16*  rawv_gm = to_gm_ptr<const bf16>(p.replayssm_rawv);
    __gm__ const float* beta_gm = to_gm_ptr<const float>(p.replayssm_beta);

    bool y_mte3_busy[2] = {false, false};

    uint32_t cur_local = aiv_id;
    uint32_t h_rel = cur_local / p.B;
    uint32_t b_cur = cur_local - h_rel * p.B;
    uint32_t h_cur = panel_h0 + h_rel;

    const bool slv_ext_scna = (p.B >= 24u) && aiv_has_replay_acc_ge(p, 1u);
    aiv_cube_solve_prefetch<HasExtGate>(
        ub, p, 0u, cur_local, b_cur, h_cur, ws_uw, ws_am, ws_gate, rawv_gm, beta_gm, uw_item_elems, ws_stride_bytes, slv_ext_scna);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t slot = ii & 1u;
        const uint32_t nxt_slot = slot ^ 1u;
        const bool has_next = (ii + 1u < my_count);
        const uint32_t nxt_local = cur_local + num_aiv;
        uint32_t b_nxt = 0u, h_nxt = 0u;
        if (has_next) {
            const uint32_t nh_rel = nxt_local / p.B;
            b_nxt = nxt_local - nh_rel * p.B;
            h_nxt = panel_h0 + nh_rel;
        }

        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        if (has_next) {
            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_slot);
            aiv_cube_solve_prefetch<HasExtGate>(
                ub, p, nxt_slot, nxt_local, b_nxt, h_nxt, ws_uw, ws_am, ws_gate, rawv_gm, beta_gm, uw_item_elems, ws_stride_bytes, slv_ext_scna);
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_slot);
        }
        if (y_mte3_busy[slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + slot);
            y_mte3_busy[slot] = false;
        }

        const uint32_t eff_s = batch_eff_steps(p, b_cur);
        const int32_t ssm_slot = load_ssm_slot(p, b_cur, b_cur);
        const int32_t ring_slot = load_ring_slot(p, b_cur);
        if (eff_s > 0u && is_valid_slot(ssm_slot, p.pad_slot_id) && is_valid_slot(ring_slot, p.pad_slot_id)) {
            __ubuf__ float *uw_p, *am_p, *b_p;
            __ubuf__ bf16 *v_p, *g_p;
            aiv_cube_solve_in_ptrs(ub, slot, uw_p, am_p, v_p, g_p, b_p);
            rec_cube_solve_mxfp8_vf<ShortEffS>(
                uw_p, am_p, v_p, g_p, b_p, ub, slot, eff_s, S, p.rms_norm_eps, p.mx_quant_scale_alg,
                1.0f, p.rec_state_is_bf16 == 2u);
        } else {
            conv1d_zero_seq_vf(ub.y_gated[slot], S);
            aiv_quant_ygated_inplace(ub, slot, S, p.mx_quant_scale_alg);
        }

        pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
        aiv_store_ygated_mxfp8_to_ws<YgOutNZ>(
            ws_yg_fp8_out, ws_yg_scale_out, ub.y_gated[slot], b_cur, h_cur, p.B, S, p.P);
        pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
        y_mte3_busy[slot] = true;

        cur_local = nxt_local;
        b_cur = b_nxt;
        h_cur = h_nxt;
    }

    if (y_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (y_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

template <bool HasExtGate, bool YgOutNZ = false>
__aicore__ inline void aiv_run_cube_solve_panel_mxfp8_nd(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const float* ws_uw,
    __gm__ const float* ws_am,
    __gm__ const bf16* ws_gate,
    __gm__ fp8* ws_yg_fp8_out,
    __gm__ uint8_t* ws_yg_scale_out,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    if (__builtin_expect((p.S < 2u) || (p.S > 5u), 1)) {
        aiv_run_cube_solve_panel_mxfp8_nd_impl<HasExtGate, YgOutNZ, false>(
            ub, p, ws_uw, ws_am, ws_gate, ws_yg_fp8_out, ws_yg_scale_out, panel_h0, panel_n, aiv_id, num_aiv);
    } else {
        aiv_run_cube_solve_panel_mxfp8_nd_impl<HasExtGate, YgOutNZ, true>(
            ub, p, ws_uw, ws_am, ws_gate, ws_yg_fp8_out, ws_yg_scale_out, panel_h0, panel_n, aiv_id, num_aiv);
    }
}



// =============================================================================
// Phase 2C: Companion Multi-Layer Commit/Flush Driver (commit_kda_replayssm)
//   Replays accepted [0..accept_lens[b]-1] across [num_layers, B, N] in-place into
//   checkpoint_state (plus optional Radix extra_buffer track_slot snapshot).
//   - 3-stage MTE2 || PIPE_V || MTE3 ring over state_buf[3] + replay_in[2] + beta_in[2]!
//   - Fused BF16 zero-extra-pass path (inline BF16 load on r==0, BF16-only epilogue on r==acc-1!)
//   - Uses exact same rec_replay_step_vf -> 100% bit-exact with fused MegaKDA!
// =============================================================================
__aicore__ inline int32_t load_commit_ssm_slot(const CommitReplaySsmParams& p, uint32_t b) {
    return load_idx_elem(p.ssm_state_indices, b, p.idx_i64_mask, COMMIT_I64_SSM_IDX);
}

__aicore__ inline int32_t load_commit_ring_slot(const CommitReplaySsmParams& p, uint32_t b) {
    if (p.ring_indices != nullptr) {
        return load_idx_elem(p.ring_indices, b, p.idx_i64_mask, COMMIT_I64_RING_IDX);
    }
    return load_idx_elem(p.ssm_state_indices, b, p.idx_i64_mask, COMMIT_I64_SSM_IDX);
}

__aicore__ inline int32_t load_commit_acc(const CommitReplaySsmParams& p, uint32_t b) {
    return load_idx_elem(p.accept_lens, b, p.idx_i64_mask, COMMIT_I64_ACCEPT_LEN);
}

__aicore__ inline uint64_t find_next_valid_commit_item(
    uint64_t start_item,
    uint64_t total_items,
    uint64_t stride,
    uint64_t BN,
    const CommitReplaySsmParams& p
) {
    for (uint64_t item = start_item; item < total_items; item += stride) {
        const uint64_t rem = item % BN;
        const uint32_t b   = static_cast<uint32_t>(rem / p.N);
        const int32_t ssm_slot = load_commit_ssm_slot(p, b);
        if (!is_valid_slot(ssm_slot, p.null_block_id)) continue;
        const int32_t ring_slot = load_commit_ring_slot(p, b);
        if (!is_valid_slot(ring_slot, p.null_block_id)) continue;
        if (load_commit_acc(p, b) <= 0) continue;
        return item;
    }
    return total_items;
}

__aicore__ inline void aiv_issue_commit_item_prefetch(
    __ubuf__ CommitReplayUBPlan& ub,
    const CommitReplaySsmParams& p,
    uint32_t io_slot,
    uint32_t st_slot,
    uint64_t item,
    uint64_t BN
) {
    const uint32_t L = p.cache_len;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);

    const uint32_t layer = static_cast<uint32_t>(item / BN);
    const uint64_t rem   = item - static_cast<uint64_t>(layer) * BN;
    const uint32_t b     = static_cast<uint32_t>(rem / p.N);
    const uint32_t h     = static_cast<uint32_t>(rem - static_cast<uint64_t>(b) * p.N);

    const int32_t ssm_slot  = load_commit_ssm_slot(p, b);
    const int32_t ring_slot = load_commit_ring_slot(p, b);
    const int32_t raw_acc   = load_commit_acc(p, b);
    const uint32_t acc = (static_cast<uint32_t>(raw_acc) <= L) ? static_cast<uint32_t>(raw_acc) : L;

    const uint64_t st_elem =
        static_cast<uint64_t>(layer) * p.stride_state_layer +
        static_cast<uint64_t>(ssm_slot) * p.stride_state_slot +
        static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
    const uint64_t rawv_base =
        static_cast<uint64_t>(layer) * p.stride_rawv_layer +
        static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot +
        static_cast<uint64_t>(h) * L * HEAD_DIM;
    const uint64_t rawk_base =
        static_cast<uint64_t>(layer) * p.stride_rawk_layer +
        static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot +
        static_cast<uint64_t>(h) * L * HEAD_DIM;
    const uint64_t gk_base =
        static_cast<uint64_t>(layer) * p.stride_g_layer +
        static_cast<uint64_t>(ring_slot) * p.stride_g_slot +
        static_cast<uint64_t>(h) * L * HEAD_DIM;
    const uint64_t beta_base =
        static_cast<uint64_t>(layer) * p.stride_beta_layer +
        static_cast<uint64_t>(ring_slot) * p.stride_beta_slot +
        static_cast<uint64_t>(h) * L;

    const uint32_t beta_rd_cnt = ((acc + 7u) / 8u) * 8u;
    const uint32_t first_chunk = (acc < REPLAY_CHUNK) ? acc : REPLAY_CHUNK;
    if (p.state_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[st_slot]),
            to_gm_ptr<bf16>(p.checkpoint_state) + st_elem,
            1u, STATE_BF16_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NOTALLOC_KEEP,
            STATE_BF16_BYTES, STATE_BF16_BYTES);
    } else {
        asc_copy_gm2ub_align(
            ub.state_buf[st_slot],
            to_gm_ptr<float>(p.checkpoint_state) + st_elem,
            1u, STATE_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NOTALLOC_KEEP,
            STATE_BYTES, STATE_BYTES);
    }
    asc_copy_gm2ub_align(
        ub.beta_in[io_slot],
        const_cast<__gm__ float*>(to_gm_ptr<const float>(p.replayssm_beta) + beta_base),
        1u, beta_rd_cnt * sizeof(float), 0u, 0u, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        beta_rd_cnt * sizeof(float), beta_rd_cnt * sizeof(float));
    asc_copy_gm2ub_align(
        ub.replay_in[io_slot].rawk,
        const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(p.replayssm_rawk) + rawk_base),
        1u, first_chunk * ROW_BYTES, 0u, 0u, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        first_chunk * ROW_BYTES, first_chunk * ROW_BYTES);
    asc_copy_gm2ub_align(
        ub.replay_in[io_slot].rawv,
        const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(p.replayssm_rawv) + rawv_base),
        1u, first_chunk * ROW_BYTES, 0u, 0u, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        first_chunk * ROW_BYTES, first_chunk * ROW_BYTES);
    asc_copy_gm2ub_align(
        ub.replay_in[io_slot].g,
        const_cast<__gm__ float*>(to_gm_ptr<const float>(p.replayssm_g) + gk_base),
        1u, first_chunk * G_ROW_BYTES, 0u, 0u, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        first_chunk * G_ROW_BYTES, first_chunk * G_ROW_BYTES);
}

__aicore__ inline void aiv_run_commit_replayssm(
    __ubuf__ CommitReplayUBPlan& ub,
    const CommitReplaySsmParams& p,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    const uint64_t total_items =
        static_cast<uint64_t>(p.num_layers) * static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.N);
    if (static_cast<uint64_t>(aiv_id) >= total_items) return;

    const uint32_t L = p.cache_len;
    const bool state_bf16 = (p.state_is_bf16 != 0u);
    const bool state_fp16 = (p.state_is_bf16 == 2u);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);

    __gm__ float* st_gm      = to_gm_ptr<float>(p.checkpoint_state);
    __gm__ bf16*  st_bf16_gm = to_gm_ptr<bf16>(p.checkpoint_state);
    __gm__ const bf16*  rawv_gm = to_gm_ptr<const bf16>(p.replayssm_rawv);
    __gm__ const bf16*  rawk_gm = to_gm_ptr<const bf16>(p.replayssm_rawk);
    __gm__ const float* gk_gm   = to_gm_ptr<const float>(p.replayssm_g);
    const bool has_track = (p.track_indices != nullptr) && (p.steps_to_track != nullptr);

    const uint64_t BN = static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.N);
    const uint64_t stride = static_cast<uint64_t>(num_aiv);

    uint64_t cur_item = find_next_valid_commit_item(
        static_cast<uint64_t>(aiv_id), total_items, stride, BN, p);
    if (cur_item >= total_items) return;

    bool st_mte3_busy[3] = {false, false, false};
    uint32_t cur_st  = 0u;
    uint32_t alt_st  = 1u;
    uint32_t pref_st = 2u;
    uint32_t io_slot = 0u;

    // Prologue: prefetch first valid item into (io_slot=0, cur_st=0)
    aiv_issue_commit_item_prefetch(ub, p, io_slot, cur_st, cur_item, BN);
    pipe_arrive<PIPE_MTE2, PIPE_V>(io_slot);

    while (cur_item < total_items) {
        pipe_wait<PIPE_MTE2, PIPE_V>(io_slot);

        const uint64_t nxt_item = find_next_valid_commit_item(
            cur_item + stride, total_items, stride, BN, p);
        const bool has_next = (nxt_item < total_items);
        if (has_next) {
            const uint32_t nxt_io = io_slot ^ 1u;
            if (st_mte3_busy[pref_st]) {
                pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);
                st_mte3_busy[pref_st] = false;
            }
            pipe_sync<PIPE_V, PIPE_MTE2>(nxt_io);
            aiv_issue_commit_item_prefetch(ub, p, nxt_io, pref_st, nxt_item, BN);
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt_io);
        }

        const uint32_t layer = static_cast<uint32_t>(cur_item / BN);
        const uint64_t rem   = cur_item - static_cast<uint64_t>(layer) * BN;
        const uint32_t b     = static_cast<uint32_t>(rem / p.N);
        const uint32_t h     = static_cast<uint32_t>(rem - static_cast<uint64_t>(b) * p.N);

        const int32_t ssm_slot  = load_commit_ssm_slot(p, b);
        const int32_t ring_slot = load_commit_ring_slot(p, b);
        const int32_t raw_acc   = load_commit_acc(p, b);
        const uint32_t acc = (static_cast<uint32_t>(raw_acc) <= L) ? static_cast<uint32_t>(raw_acc) : L;

        const uint64_t st_elem =
            static_cast<uint64_t>(layer) * p.stride_state_layer +
            static_cast<uint64_t>(ssm_slot) * p.stride_state_slot +
            static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
        const int32_t trk_slot = has_track
            ? load_idx_elem(p.track_indices, b, p.idx_i64_mask, COMMIT_I64_TRACK_IDX)
            : p.null_block_id;
        const int32_t trk_step = has_track
            ? load_idx_elem(p.steps_to_track, b, p.idx_i64_mask, COMMIT_I64_TRACK_STEP)
            : -1;
        const bool do_track = has_track && is_valid_slot(trk_slot, p.null_block_id) && (trk_step >= 0);

        uint32_t rd_slot = cur_st;
        uint32_t wr_slot = alt_st;

        if (!state_bf16) {
            bool tracked_on_last = false;
            for (uint32_t r_base = 0u; r_base < acc; r_base += REPLAY_CHUNK) {
                const uint32_t chunk = ((acc - r_base) < REPLAY_CHUNK) ? (acc - r_base) : REPLAY_CHUNK;
                if (r_base > 0u) {
                    const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                    const uint64_t rawv_base =
                        static_cast<uint64_t>(layer) * p.stride_rawv_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    const uint64_t rawk_base =
                        static_cast<uint64_t>(layer) * p.stride_rawk_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    const uint64_t gk_base =
                        static_cast<uint64_t>(layer) * p.stride_g_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_g_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    pipe_sync<PIPE_V, PIPE_MTE2>(io_slot);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].rawk, const_cast<__gm__ bf16*>(rawk_gm + rawk_base + ch_off),
                        1u, chunk * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * ROW_BYTES, chunk * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].rawv, const_cast<__gm__ bf16*>(rawv_gm + rawv_base + ch_off),
                        1u, chunk * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * ROW_BYTES, chunk * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].g, const_cast<__gm__ float*>(gk_gm + gk_base + ch_off),
                        1u, chunk * G_ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                    pipe_sync<PIPE_MTE2, PIPE_V>(io_slot);
                }
                for (uint32_t rc = 0u; rc < chunk; ++rc) {
                    const uint32_t r = r_base + rc;
                    uint32_t dst_slot = rd_slot;
                    if (st_mte3_busy[rd_slot]) {
                        if (st_mte3_busy[wr_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                            st_mte3_busy[wr_slot] = false;
                        }
                        dst_slot = wr_slot;
                    }
                    rec_replay_step_vf<false, REP_OUT_F32>(
                        ub.state_buf[dst_slot],
                        ub.state_buf[rd_slot],
                        ub.replay_in[io_slot].rawk + rc * HEAD_DIM,
                        ub.replay_in[io_slot].rawv + rc * HEAD_DIM,
                        ub.replay_in[io_slot].g + rc * HEAD_DIM,
                        ub.beta_in[io_slot] + r,
                        ub.kv_buf,
                        ub.delta_buf,
                        nullptr);
                    if (dst_slot != rd_slot) {
                        const uint32_t tmp = rd_slot;
                        rd_slot = wr_slot;
                        wr_slot = tmp;
                    }
                    if (do_track && (r == static_cast<uint32_t>(trk_step))) {
                        const uint64_t trk_elem =
                            static_cast<uint64_t>(layer) * p.stride_state_layer +
                            static_cast<uint64_t>(trk_slot) * p.stride_state_slot +
                            static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                        pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                        asc_copy_ub2gm_align(
                            st_gm + trk_elem,
                            ub.state_buf[rd_slot],
                            1u, STATE_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            STATE_BYTES, STATE_BYTES);
                        if (r + 1u < acc) {
                            pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                            st_mte3_busy[rd_slot] = true;
                        } else {
                            tracked_on_last = true;
                        }
                    }
                }
            }

            if (!tracked_on_last) {
                pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
            }
            asc_copy_ub2gm_align(
                st_gm + st_elem,
                ub.state_buf[rd_slot],
                1u, STATE_BYTES,
                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                STATE_BYTES, STATE_BYTES);
            pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
            st_mte3_busy[rd_slot] = true;
        } else {
            // Fused Zero-Extra-Pass BF16 Commit:
            //   - r == 0 reads BF16 directly at offset +0 (0 unpack pass!)
            //   - r == acc - 1 writes ONLY 32 KB BF16 directly from registers (0 pack pass, skips 64 KB FP32 write!)
            for (uint32_t r_base = 0u; r_base < acc; r_base += REPLAY_CHUNK) {
                const uint32_t chunk = ((acc - r_base) < REPLAY_CHUNK) ? (acc - r_base) : REPLAY_CHUNK;
                if (r_base > 0u) {
                    const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                    const uint64_t rawv_base =
                        static_cast<uint64_t>(layer) * p.stride_rawv_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    const uint64_t rawk_base =
                        static_cast<uint64_t>(layer) * p.stride_rawk_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    const uint64_t gk_base =
                        static_cast<uint64_t>(layer) * p.stride_g_layer +
                        static_cast<uint64_t>(ring_slot) * p.stride_g_slot +
                        static_cast<uint64_t>(h) * L * HEAD_DIM;
                    pipe_sync<PIPE_V, PIPE_MTE2>(io_slot);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].rawk, const_cast<__gm__ bf16*>(rawk_gm + rawk_base + ch_off),
                        1u, chunk * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * ROW_BYTES, chunk * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].rawv, const_cast<__gm__ bf16*>(rawv_gm + rawv_base + ch_off),
                        1u, chunk * ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * ROW_BYTES, chunk * ROW_BYTES);
                    asc_copy_gm2ub_align(
                        ub.replay_in[io_slot].g, const_cast<__gm__ float*>(gk_gm + gk_base + ch_off),
                        1u, chunk * G_ROW_BYTES, 0u, 0u, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                    pipe_sync<PIPE_MTE2, PIPE_V>(io_slot);
                }
                for (uint32_t rc = 0u; rc < chunk; ++rc) {
                    const uint32_t r = r_base + rc;
                    const bool is_last = (r + 1u == acc);
                    const bool is_trk  = do_track && (r == static_cast<uint32_t>(trk_step));
                    __ubuf__ const bf16* rk_p = ub.replay_in[io_slot].rawk + rc * HEAD_DIM;
                    __ubuf__ const bf16* rv_p = ub.replay_in[io_slot].rawv + rc * HEAD_DIM;
                    __ubuf__ const float* g_p = ub.replay_in[io_slot].g + rc * HEAD_DIM;
                    __ubuf__ const float* b_p = ub.beta_in[io_slot] + r;

                    if (r == 0u) {
                        if (is_last) {
                            rec_replay_step_vf<true, REP_OUT_BF16_ONLY>(
                                nullptr, ub.state_buf[rd_slot],
                                rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), state_fp16);
                            pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                            if (is_trk) {
                                const uint64_t trk_elem =
                                    static_cast<uint64_t>(layer) * p.stride_state_layer +
                                    static_cast<uint64_t>(trk_slot) * p.stride_state_slot +
                                    static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                                asc_copy_ub2gm_align(
                                    st_bf16_gm + trk_elem,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    1u, STATE_BF16_BYTES,
                                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                    STATE_BF16_BYTES, STATE_BF16_BYTES);
                            }
                            asc_copy_ub2gm_align(
                                st_bf16_gm + st_elem,
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                1u, STATE_BF16_BYTES,
                                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                STATE_BF16_BYTES, STATE_BF16_BYTES);
                            pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                            st_mte3_busy[rd_slot] = true;
                        } else {
                            if (st_mte3_busy[wr_slot]) {
                                pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                                st_mte3_busy[wr_slot] = false;
                            }
                            if (is_trk) {
                                rec_replay_step_vf<true, REP_OUT_F32_BF16>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot],
                                    rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), state_fp16);
                                const uint64_t trk_elem =
                                    static_cast<uint64_t>(layer) * p.stride_state_layer +
                                    static_cast<uint64_t>(trk_slot) * p.stride_state_slot +
                                    static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                                pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                                asc_copy_ub2gm_align(
                                    st_bf16_gm + trk_elem,
                                    reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    1u, STATE_BF16_BYTES,
                                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                    STATE_BF16_BYTES, STATE_BF16_BYTES);
                                pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                                st_mte3_busy[rd_slot] = true;
                            } else {
                                rec_replay_step_vf<true, REP_OUT_F32>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot],
                                    rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf, nullptr, state_fp16);
                            }
                            const uint32_t tmp = rd_slot;
                            rd_slot = wr_slot;
                            wr_slot = tmp;
                        }
                    } else if (is_last) {
                        if (st_mte3_busy[wr_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                            st_mte3_busy[wr_slot] = false;
                        }
                        rec_replay_step_vf<false, REP_OUT_BF16_ONLY>(
                            nullptr, ub.state_buf[rd_slot],
                            rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), state_fp16);
                        pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                        if (is_trk) {
                            const uint64_t trk_elem =
                                static_cast<uint64_t>(layer) * p.stride_state_layer +
                                static_cast<uint64_t>(trk_slot) * p.stride_state_slot +
                                static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                            asc_copy_ub2gm_align(
                                st_bf16_gm + trk_elem,
                                reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                                1u, STATE_BF16_BYTES,
                                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                STATE_BF16_BYTES, STATE_BF16_BYTES);
                        }
                        asc_copy_ub2gm_align(
                            st_bf16_gm + st_elem,
                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                            1u, STATE_BF16_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = true;
                    } else if (is_trk) {
                        if (st_mte3_busy[wr_slot]) {
                            pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot);
                            st_mte3_busy[wr_slot] = false;
                        }
                        rec_replay_step_vf<false, REP_OUT_F32_BF16>(
                            ub.state_buf[rd_slot], ub.state_buf[rd_slot],
                            rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf,
                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), state_fp16);
                        const uint64_t trk_elem =
                            static_cast<uint64_t>(layer) * p.stride_state_layer +
                            static_cast<uint64_t>(trk_slot) * p.stride_state_slot +
                            static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                        pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                        asc_copy_ub2gm_align(
                            st_bf16_gm + trk_elem,
                            reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                            1u, STATE_BF16_BYTES,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                            STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = true;
                    } else {
                        rec_replay_step_vf<false, REP_OUT_F32>(
                            ub.state_buf[rd_slot], ub.state_buf[rd_slot],
                            rk_p, rv_p, g_p, b_p, ub.kv_buf, ub.delta_buf, nullptr);
                    }
                }
            }
        }

        if (has_next) {
            cur_st = pref_st;
            if (st_mte3_busy[rd_slot] && !st_mte3_busy[wr_slot]) {
                alt_st  = wr_slot;
                pref_st = rd_slot;
            } else {
                alt_st  = rd_slot;
                pref_st = wr_slot;
            }
            io_slot ^= 1u;
        }
        cur_item = nxt_item;
    }

    if (st_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(0u);
    if (st_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(1u);
    if (st_mte3_busy[2]) pipe_wait<PIPE_MTE3, PIPE_V>(2u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

// =============================================================================
// Prologue Idle-AIV Packer for Full-ND Dual-Engine Mode:
//   Converts hidden [m_valid, H] BF16 ND -> ws_x_nz [H/16, m_pad, 16] BF16 FRACTAL_NZ
//   inside the free Prologue window (100% overlapped with AIC QKV(P0), 0 extra workspace!).
//   Uses only UB [0..8 KB), well below persistent norm_gamma at 245 KB.
// =============================================================================
__aicore__ inline void aiv_pack_x_nd2nz(
    __gm__ bf16* ws_x_nz,
    __gm__ const bf16* hidden_g,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t H,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    const uint32_t k_fracs = H / FRACTAL_W;
    if (aiv_id >= k_fracs) return;
    constexpr uint32_t F_BYTES = FRACTAL_W * sizeof(bf16);
    const uint32_t out_bytes = m_pad * F_BYTES;
    const uint64_t src_stride = static_cast<uint64_t>(H) * sizeof(bf16);
    __ubuf__ bf16* slot_buf[2] = { ub_ptr<bf16>(0ull), ub_ptr<bf16>(4096ull) };
    const uint32_t my_cnt = (k_fracs - 1u - aiv_id) / num_aiv + 1u;
    for (uint32_t ii = 0u; ii < my_cnt; ++ii) {
        const uint32_t kf = aiv_id + ii * num_aiv;
        const uint32_t s = ii & 1u;
        if (ii >= 2u) {
            pipe_wait<PIPE_MTE3, PIPE_MTE2>(s);
        }
        asc_copy_gm2ub_align(
            slot_buf[s],
            const_cast<__gm__ bf16*>(hidden_g + static_cast<uint64_t>(kf) * FRACTAL_W),
            m_valid, F_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            src_stride, F_BYTES);
        if (m_pad > m_valid) {
            pipe_sync<PIPE_MTE2, PIPE_S>(s);
            const uint32_t pad_elems = (m_pad - m_valid) * FRACTAL_W;
            __ubuf__ bf16* zdst = slot_buf[s] + m_valid * FRACTAL_W;
            for (uint32_t zi = 0u; zi < pad_elems; ++zi) {
                zdst[zi] = static_cast<bf16>(0.0f);
            }
            pipe_sync<PIPE_S, PIPE_MTE3>(s);
        } else {
            pipe_sync<PIPE_MTE2, PIPE_MTE3>(s);
        }
        asc_copy_ub2gm_align(
            ws_x_nz + static_cast<uint64_t>(kf) * m_pad * FRACTAL_W,
            slot_buf[s],
            1u, out_bytes,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            out_bytes, out_bytes);
        if (ii + 2u < my_cnt) {
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(s);
        }
    }
    pipe_barrier(PIPE_ALL);
}

// =============================================================================
// Idle-AIV Prologue Packer for MXFP8 Full-ND Dual-Engine:
//   Converts ws_x_fp8 [m_valid, H] FP8 ND -> ws_x_fp8_nz [H/32, m_pad, 32] FP8 FRACTAL_NZ
//   in ~0.8 us across 64 AIVs (100% hidden behind AIC Prologue QKV(P0)!).
// =============================================================================
__aicore__ inline void aiv_pack_x_fp8_nd2nz(
    __gm__ fp8* ws_x_fp8_nz,
    __gm__ const fp8* x_fp8_g,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t H,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    // Fast 4x-wide 128B-burst path (4 k-fracs per gm2ub, 1 single burst/AIV on H=7168 @ 64 AIV!):
    if (((H & 127u) == 0u) && (m_pad <= 128u)) {
        const uint32_t n_grp = H >> 7;
        if (aiv_id >= n_grp) return;
        const uint32_t slot_bytes = m_pad * 128u;
        const uint64_t src_stride = static_cast<uint64_t>(H);
        __ubuf__ fp8* slot_buf[2] = { ub_ptr<fp8>(0ull), ub_ptr<fp8>(static_cast<uint64_t>(slot_bytes)) };
        if (m_pad > m_valid) {
            const uint32_t pad_u32 = (m_pad - m_valid) * 32u;
            __ubuf__ uint32_t* z0 = reinterpret_cast<__ubuf__ uint32_t*>(slot_buf[0] + m_valid * 128u);
            __ubuf__ uint32_t* z1 = reinterpret_cast<__ubuf__ uint32_t*>(slot_buf[1] + m_valid * 128u);
            for (uint32_t zi = 0u; zi < pad_u32; ++zi) {
                z0[zi] = 0u;
                z1[zi] = 0u;
            }
            pipe_sync<PIPE_S, PIPE_MTE3>(0u);
        }
        const uint32_t my_cnt = (n_grp - 1u - aiv_id) / num_aiv + 1u;
        for (uint32_t ii = 0u; ii < my_cnt; ++ii) {
            const uint32_t grp = aiv_id + ii * num_aiv;
            const uint32_t s = ii & 1u;
            if (ii >= 2u) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(s);
            }
            asc_copy_gm2ub_align(
                slot_buf[s],
                const_cast<__gm__ fp8*>(x_fp8_g + static_cast<uint64_t>(grp) * 128ull),
                m_valid, 128u, 0u, 0u, false,
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                src_stride, 128u);
            pipe_sync<PIPE_MTE2, PIPE_MTE3>(s);
            const uint64_t kf0 = static_cast<uint64_t>(grp) * 4ull;
            for (uint32_t j = 0u; j < 4u; ++j) {
                asc_copy_ub2gm_align(
                    ws_x_fp8_nz + (kf0 + j) * static_cast<uint64_t>(m_pad) * 32ull,
                    slot_buf[s] + j * 32u,
                    m_pad, 32u,
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    32u, 128u);
            }
            if (ii + 2u < my_cnt) {
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(s);
            }
        }
        pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
        pipe_sync<PIPE_MTE3, PIPE_V>(0u);
        return;
    }
    const uint32_t k_fracs = H >> 5;
    if (aiv_id >= k_fracs) return;
    constexpr uint32_t F_BYTES = 32u;
    const uint32_t out_bytes = m_pad * F_BYTES;
    const uint64_t src_stride = static_cast<uint64_t>(H);
    const uint64_t slot_stride = (out_bytes <= 4096u)
        ? 4096ull
        : ((static_cast<uint64_t>(out_bytes) + 511ull) & ~511ull);
    __ubuf__ fp8* slot_buf[2] = { ub_ptr<fp8>(0ull), ub_ptr<fp8>(slot_stride) };
    if (m_pad > m_valid) {
        // Pre-zero UB tail padding ONCE before loop (gm2ub only writes [0..m_valid*32)):
        // turns every iteration into a pure PIPE_MTE2 -> PIPE_MTE3 burst (0 scalar sync per iter!).
        const uint32_t pad_u32 = (m_pad - m_valid) * 8u;
        __ubuf__ uint32_t* z0 = reinterpret_cast<__ubuf__ uint32_t*>(slot_buf[0] + m_valid * 32u);
        __ubuf__ uint32_t* z1 = reinterpret_cast<__ubuf__ uint32_t*>(slot_buf[1] + m_valid * 32u);
        for (uint32_t zi = 0u; zi < pad_u32; ++zi) {
            z0[zi] = 0u;
            z1[zi] = 0u;
        }
        pipe_sync<PIPE_S, PIPE_MTE3>(0u);
    }
    const uint32_t my_cnt = (k_fracs - 1u - aiv_id) / num_aiv + 1u;
    for (uint32_t ii = 0u; ii < my_cnt; ++ii) {
        const uint32_t kf = aiv_id + ii * num_aiv;
        const uint32_t s = ii & 1u;
        if (ii >= 2u) {
            pipe_wait<PIPE_MTE3, PIPE_MTE2>(s);
        }
        asc_copy_gm2ub_align(
            slot_buf[s],
            const_cast<__gm__ fp8*>(x_fp8_g + static_cast<uint64_t>(kf) * 32ull),
            m_valid, F_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            src_stride, F_BYTES);
        pipe_sync<PIPE_MTE2, PIPE_MTE3>(s);
        asc_copy_ub2gm_align(
            ws_x_fp8_nz + static_cast<uint64_t>(kf) * m_pad * 32ull,
            slot_buf[s],
            1u, out_bytes,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            out_bytes, out_bytes);
        if (ii + 2u < my_cnt) {
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(s);
        }
    }
    // Ensure all trailing UB->GM MTE3 bursts drain before any caller overwrites UB[0..2*slot_stride)
    // (critical when aiv_precommit_replay_g1 runs immediately after on ND B=32 a3!).
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_V>(0u);
}
//   Hides ReplaySSM lazy commit inside the idle Prologue AIV window whenever
//   max valid num_accepted_tokens >= min_acc, cutting a>=1 (NZ) / a>=3 (ND) latency by 11-22 us
//   with 0.00e+00 bit-exactness and 0 us overhead on a == 0!
// =============================================================================
__aicore__ inline bool aiv_has_replay_acc_ge(const MegaKdaParams& p, uint32_t min_acc) {
    if (p.replayssm_enabled == 0u) return false;
    for (uint32_t b = 0u; b < p.B; ++b) {
        const int32_t a = load_num_acc(p, b);
        if (a > 0 && static_cast<uint32_t>(a) >= min_acc &&
            is_valid_slot(load_ssm_slot(p, b, b), p.pad_slot_id) &&
            is_valid_slot(load_ring_slot(p, b), p.pad_slot_id)) {
            return true;
        }
    }
    return false;
}

__aicore__ inline bool aiv_has_mixed_replay_acc(const MegaKdaParams& p) {
    if (p.replayssm_enabled == 0u || p.num_accepted_tokens == nullptr || p.B <= 1u) return false;
    const uint32_t L = p.replayssm_cache_len;
    uint32_t first_acc = 0xFFFFFFFFu;
    for (uint32_t b = 0u; b < p.B; ++b) {
        const int32_t raw_acc = load_num_acc(p, b);
        const uint32_t acc = (raw_acc > 0)
            ? ((static_cast<uint32_t>(raw_acc) <= L) ? static_cast<uint32_t>(raw_acc) : L)
            : 0u;
        if (first_acc == 0xFFFFFFFFu) {
            first_acc = acc;
        } else if (acc != first_acc) {
            return true;
        }
    }
    return false;
}

__aicore__ inline bool aiv_precom_find_next(
    uint32_t cand, uint32_t w_end, uint32_t num_aiv, const MegaKdaParams& p,
    uint32_t& out_item
) {
    while (cand < w_end) {
        const uint32_t b = cand % p.B;
        if (load_num_acc(p, b) > 0 &&
            is_valid_slot(load_ssm_slot(p, b, b), p.pad_slot_id) &&
            is_valid_slot(load_ring_slot(p, b), p.pad_slot_id)) {
            out_item = cand;
            return true;
        }
        cand += num_aiv;
    }
    return false;
}

// Co-located 64 KB state_buf[slot] layout for 1-slot in-place BF16 chunk replay (all 256B-aligned!):
//   [0     .. 32768): H_0 / H_final [128, 128] BF16 (32 KB)
//   [32768 .. 34816): rawk [acc, 128] BF16 (<= 1.5 KB)
//   [34816 .. 36864): rawv [acc, 128] BF16 (<= 1.5 KB)
//   [36864 .. 40960): gk   [acc, 128] FP32 (<= 3.0 KB)
//   [40960 .. 41216): beta [acc]      FP32 (<=  32 B)
//   [41216 .. 57856): scratch (4160 floats = 16.25 KB) -> total 57,856 B <= 65,536 B!
static constexpr uint32_t PRECOM_OFF_RAWK    = 32768u;
static constexpr uint32_t PRECOM_OFF_RAWV    = 34816u;
static constexpr uint32_t PRECOM_OFF_GK      = 36864u;
static constexpr uint32_t PRECOM_OFF_BETA    = 40960u;
static constexpr uint32_t PRECOM_OFF_SCRATCH = 41216u;

__aicore__ inline bool aiv_precom_is_chunk_bf16(
    const MegaKdaParams& p, uint32_t b, bool state_bf16, bool has_track, uint32_t& out_acc
) {
    const uint32_t L = p.replayssm_cache_len;
    const uint32_t raw_acc = static_cast<uint32_t>(load_num_acc(p, b));
    const uint32_t acc = (raw_acc <= L) ? raw_acc : L;
    out_acc = acc;
    if (!state_bf16 || acc < 1u || acc > 6u || p.lower_bound < -6.0f || p.lower_bound > 0.0f) {
        return false;
    }
    if (has_track) {
        const int32_t trk_slot = load_track_slot(p, b);
        const int32_t trk_step = load_track_step(p, b);
        if (is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0)) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void aiv_precom_load_state(
    __ubuf__ RecurrentUBPlan& ub, uint32_t st_slot, uint32_t item, const MegaKdaParams& p,
    __gm__ const bf16* st_bf16_gm, __gm__ const float* st_gm,
    __gm__ const bf16* rawk_gm, __gm__ const bf16* rawv_gm,
    __gm__ const float* gk_gm, __gm__ const float* beta_gm,
    bool state_bf16, bool has_track
) {
    constexpr uint32_t ROW_BYTES        = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES      = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES      = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    const uint32_t h = item / p.B;
    const uint32_t b = item - h * p.B;
    const int32_t sslot = load_ssm_slot(p, b, b);
    const uint64_t elem = static_cast<uint64_t>(sslot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
    const asc_load_l2_cache_mode pre_rd_l2 =
        (state_bf16 && (static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.N) <= 768ull))
            ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
            : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    if (state_bf16) {
        __ubuf__ uint8_t* slot_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[st_slot]);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8),
            const_cast<__gm__ bf16*>(st_bf16_gm + elem), 1u, STATE_BF16_BYTES, 0u, 0u, false,
            pre_rd_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
        uint32_t acc = 0u;
        if (aiv_precom_is_chunk_bf16(p, b, true, has_track, acc)) {
            const uint32_t L = p.replayssm_cache_len;
            const int32_t rslot = load_ring_slot(p, b);
            const uint64_t rawv_base = static_cast<uint64_t>(rslot) * p.stride_rawv_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t rawk_base = static_cast<uint64_t>(rslot) * p.stride_rawk_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t gk_base   = static_cast<uint64_t>(rslot) * p.stride_g_slot    + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t beta_base = static_cast<uint64_t>(rslot) * p.stride_beta_slot + static_cast<uint64_t>(h) * L;
            const uint32_t beta_bytes = dev_ceil_align(acc, 8u) * static_cast<uint32_t>(sizeof(float));
            constexpr asc_load_l2_cache_mode ring_ld_l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                const_cast<__gm__ bf16*>(rawk_gm + rawk_base),
                1u, acc * ROW_BYTES, 0u, 0u, false, ring_ld_l2, acc * ROW_BYTES, acc * ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                const_cast<__gm__ bf16*>(rawv_gm + rawv_base),
                1u, acc * ROW_BYTES, 0u, 0u, false, ring_ld_l2, acc * ROW_BYTES, acc * ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_GK),
                const_cast<__gm__ float*>(gk_gm + gk_base),
                1u, acc * G_ROW_BYTES, 0u, 0u, false, ring_ld_l2, acc * G_ROW_BYTES, acc * G_ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_BETA),
                const_cast<__gm__ float*>(beta_gm + beta_base),
                1u, beta_bytes, 0u, 0u, false, ring_ld_l2, beta_bytes, beta_bytes);
        }
    } else {
        asc_copy_gm2ub_align(ub.state_buf[st_slot],
            const_cast<__gm__ float*>(st_gm + elem), 1u, STATE_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NOTALLOC_KEEP, STATE_BYTES, STATE_BYTES);
    }
}

struct PrecomBMeta {
    uint32_t b;
    int32_t  sslot;
    int32_t  rslot;
    uint32_t acc;
    bool     valid;
    bool     use_chunk_bf16;
};

__aicore__ inline void refresh_precom_b_meta(
    PrecomBMeta& m, const MegaKdaParams& p, uint32_t b, bool state_bf16, bool has_track
) {
    if (m.b == b) return;
    m.b = b;
    const int32_t raw_acc = load_num_acc(p, b);
    const int32_t sslot   = load_ssm_slot(p, b, b);
    const int32_t rslot   = load_ring_slot(p, b);
    m.sslot = sslot;
    m.rslot = rslot;
    m.valid = (raw_acc > 0) && is_valid_slot(sslot, p.pad_slot_id) && is_valid_slot(rslot, p.pad_slot_id);
    if (!m.valid) {
        m.acc = 0u;
        m.use_chunk_bf16 = false;
        return;
    }
    const uint32_t L = p.replayssm_cache_len;
    const uint32_t uacc = static_cast<uint32_t>(raw_acc);
    m.acc = (uacc <= L) ? uacc : L;
    bool chunk_ok = state_bf16 && (m.acc >= 1u) && (m.acc <= 6u) &&
                    (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
    if (chunk_ok && has_track) {
        const int32_t trk_slot = load_track_slot(p, b);
        const int32_t trk_step = load_track_step(p, b);
        if (is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0)) {
            chunk_ok = false;
        }
    }
    m.use_chunk_bf16 = chunk_ok;
}

__aicore__ inline uint32_t precom_b_rot_shift(uint32_t B) {
    if (B <= 2u)  return 5u;
    if (B <= 4u)  return 4u;
    if (B <= 8u)  return 3u;
    if (B <= 16u) return 2u;
    if (B <= 32u) return 1u;
    return 0u;
}

__aicore__ inline bool aiv_precom_find_next_cached(
    uint32_t cand, uint32_t w_end, uint32_t num_aiv, const MegaKdaParams& p,
    bool state_bf16, bool has_track, PrecomBMeta& cache,
    uint32_t& out_item, uint32_t& out_h, uint32_t& out_b,
    bool allow_b_rot = true
) {
#if CCE_MEGA_KDA_TU_ROLE == 2
    // Wave-D6: For TP8 N=12 B in {64, 128, 256} (64 AIVs), stream (B/64) seqs x 12 contiguous 32 KB heads/AIV!
    //   -> 64 distinct ssm_slots in parallel (100% HBM bank spread) + 12 contiguous heads/slot (0 row thrashing!)
    if (allow_b_rot && (p.N == 12u) && (num_aiv == 64u) &&
        ((p.B == 128u && w_end == 1536u) || (p.B == 256u && w_end == 3072u) || (p.B == 64u && w_end == 768u))) {
        const uint32_t aiv_lane = cand & 63u;
        while (cand < w_end) {
            const uint32_t k  = cand >> 6;  // 0..11 (B=64), 0..23 (B=128), 0..47 (B=256)
            const uint32_t sg = k / 12u;    // 0..(B/64 - 1)
            const uint32_t h  = k - sg * 12u;
            const uint32_t b  = aiv_lane + (sg << 6);
            refresh_precom_b_meta(cache, p, b, state_bf16, has_track);
            if (cache.valid) {
                out_item = cand;
                out_h = h;
                out_b = b;
                return true;
            }
            cand += num_aiv;
        }
        return false;
    }
#endif
    const uint32_t h_shift = precom_b_rot_shift(p.B);
    while (cand < w_end) {
        const uint32_t h = cand / p.B;
        const uint32_t b_raw = cand - h * p.B;
        uint32_t b = b_raw;
        if (allow_b_rot && p.B > 1u) {
            uint32_t rot = h >> h_shift;
            if (rot >= p.B) rot %= p.B;
            b = b_raw + rot;
            if (b >= p.B) b -= p.B;
        }
        refresh_precom_b_meta(cache, p, b, state_bf16, has_track);
        if (cache.valid) {
            out_item = cand;
            out_h = h;
            out_b = b;
            return true;
        }
        cand += num_aiv;
    }
    return false;
}

__aicore__ inline void aiv_precom_load_state_cached(
    __ubuf__ RecurrentUBPlan& ub, uint32_t st_slot, uint32_t h, const PrecomBMeta& m,
    const MegaKdaParams& p,
    __gm__ const bf16* st_bf16_gm, __gm__ const float* st_gm,
    __gm__ const bf16* rawk_gm, __gm__ const bf16* rawv_gm,
    __gm__ const float* gk_gm, __gm__ const float* beta_gm,
    bool state_bf16,
    asc_load_l2_cache_mode pre_h0_l2,
    asc_load_l2_cache_mode pre_ring_l2
) {
    constexpr uint32_t ROW_BYTES        = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES      = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES      = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    const uint64_t elem = static_cast<uint64_t>(m.sslot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
    if (state_bf16) {
        __ubuf__ uint8_t* slot_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[st_slot]);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8),
            const_cast<__gm__ bf16*>(st_bf16_gm + elem), 1u, STATE_BF16_BYTES, 0u, 0u, false,
            pre_h0_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
        if (m.use_chunk_bf16) {
            const uint32_t L = p.replayssm_cache_len;
            const uint32_t acc = m.acc;
            const uint64_t rawv_base = static_cast<uint64_t>(m.rslot) * p.stride_rawv_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t rawk_base = static_cast<uint64_t>(m.rslot) * p.stride_rawk_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t gk_base   = static_cast<uint64_t>(m.rslot) * p.stride_g_slot    + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t beta_base = static_cast<uint64_t>(m.rslot) * p.stride_beta_slot + static_cast<uint64_t>(h) * L;
            const uint32_t beta_bytes = dev_ceil_align(acc, 8u) * static_cast<uint32_t>(sizeof(float));
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                const_cast<__gm__ bf16*>(rawk_gm + rawk_base),
                1u, acc * ROW_BYTES, 0u, 0u, false, pre_ring_l2, acc * ROW_BYTES, acc * ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                const_cast<__gm__ bf16*>(rawv_gm + rawv_base),
                1u, acc * ROW_BYTES, 0u, 0u, false, pre_ring_l2, acc * ROW_BYTES, acc * ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_GK),
                const_cast<__gm__ float*>(gk_gm + gk_base),
                1u, acc * G_ROW_BYTES, 0u, 0u, false, pre_ring_l2, acc * G_ROW_BYTES, acc * G_ROW_BYTES);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_BETA),
                const_cast<__gm__ float*>(beta_gm + beta_base),
                1u, beta_bytes, 0u, 0u, false, pre_ring_l2, beta_bytes, beta_bytes);
        }
    } else {
        asc_copy_gm2ub_align(ub.state_buf[st_slot],
            const_cast<__gm__ float*>(st_gm + elem), 1u, STATE_BYTES, 0u, 0u, false,
            asc_load_l2_cache_mode::NOTALLOC_KEEP, STATE_BYTES, STATE_BYTES);
    }
}

#if CCE_MEGA_KDA_TU_ROLE == 2
static __aicore__ __attribute__((noinline)) void aiv_precom_store_bf16_state(
    __gm__ bf16* dst, __ubuf__ bf16* src, asc_store_l2_cache_mode mode
) {
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    asc_copy_ub2gm_align(dst, src, 1u, STATE_BF16_BYTES, mode, STATE_BF16_BYTES, STATE_BF16_BYTES);
}
#endif

static __aicore__ __attribute__((noinline)) void aiv_precommit_replay_g1(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t h_start,
    uint32_t h_end,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool allow_b_rot = true,
    bool bypass_l2_store = false
) {
    const uint32_t w_start = h_start * p.B;
    const uint32_t w_end   = h_end * p.B;
    const uint32_t first_item = w_start + aiv_id;
    if (first_item >= w_end) return;

    const uint32_t L = p.replayssm_cache_len;
    const bool state_bf16 = (p.rec_state_is_bf16 != 0u);
    const bool state_fp16 = (p.rec_state_is_bf16 == 2u);
    const bool has_track = (p.replayssm_track_indices != nullptr && p.replayssm_steps_to_track != nullptr);
    constexpr uint32_t ROW_BYTES        = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES      = HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BYTES      = HEAD_DIM * HEAD_DIM * sizeof(float);
    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);

    __gm__ float* st_gm       = to_gm_ptr<float>(p.recurrent_state);
    __gm__ bf16*  st_bf16_gm  = to_gm_ptr<bf16>(p.recurrent_state);
    __gm__ const bf16*  rawv_gm = to_gm_ptr<const bf16>(p.replayssm_rawv);
    __gm__ const bf16*  rawk_gm = to_gm_ptr<const bf16>(p.replayssm_rawk);
    __gm__ const float* gk_gm   = to_gm_ptr<const float>(p.replayssm_g);
    __gm__ const float* beta_gm = to_gm_ptr<const float>(p.replayssm_beta);
    const uint64_t bn_prod = static_cast<uint64_t>(p.B) * p.N;
    const bool b16_l2_win = (p.N >= 48u) && (bn_prod >= 1152ull && bn_prod <= 1920ull && p.S >= 3u);
    const bool small_l2_win = state_bf16 && (p.N >= 48u) && (bn_prod <= 768ull) && !bypass_l2_store;
    const asc_load_l2_cache_mode pre_h0_l2 =
        b16_l2_win
            ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
            : (small_l2_win
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : ((p.N < 48u && state_bf16)
                    ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                    : asc_load_l2_cache_mode::NOTALLOC_KEEP));
    const asc_load_l2_cache_mode pre_ring_l2 =
        (bypass_l2_store || (p.N < 48u) || (p.B == 16u && p.N == 96u && p.S == 6u))
            ? asc_load_l2_cache_mode::NOTALLOC_KEEP
            : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const asc_store_l2_cache_mode st_store_l2 =
        bypass_l2_store
            ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
            : ((state_bf16 && (b16_l2_win || small_l2_win))
                ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                : ((state_bf16 && (h_end - h_start) * p.B <= 56u * 32u)
                    ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                    : asc_store_l2_cache_mode::NOTALLOC_CLEAN));

    PrecomBMeta bm_cache{};
    bm_cache.b = 0xFFFFFFFFu;

    uint32_t cur_item = 0u, cur_h = 0u, cur_b = 0u;
    if (!aiv_precom_find_next_cached(first_item, w_end, num_aiv, p, state_bf16, has_track, bm_cache, cur_item, cur_h, cur_b, allow_b_rot)) return;
    PrecomBMeta cur_meta = bm_cache;

    uint32_t cur_st = 0u, alt_st = 1u, pref_st = 2u;
    bool st_mte3_busy[3] = {false, false, false};
    bool st_mte3_mte2_busy[3] = {false, false, false};

    aiv_precom_load_state_cached(
        ub, cur_st, cur_h, cur_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, state_bf16, pre_h0_l2, pre_ring_l2);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    while (true) {
        uint32_t nxt_item = 0u, nxt_h = 0u, nxt_b = 0u;
        const bool has_next = aiv_precom_find_next_cached(
            cur_item + num_aiv, w_end, num_aiv, p, state_bf16, has_track, bm_cache, nxt_item, nxt_h, nxt_b, allow_b_rot);
        const PrecomBMeta nxt_meta = bm_cache;

        const uint32_t h = cur_h;
        const uint32_t b = cur_b;
        const int32_t sslot = cur_meta.sslot;
        const int32_t rslot = cur_meta.rslot;
        const uint32_t acc = cur_meta.acc;
        const bool use_chunk_bf16 = cur_meta.use_chunk_bf16;
        const uint64_t commit_elem = static_cast<uint64_t>(sslot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);

        pipe_wait<PIPE_MTE2, PIPE_V>(0u);

        uint32_t rd_slot = cur_st;
        uint32_t wr_slot = alt_st;
        bool used_1slot_inplace = false;

        if (use_chunk_bf16) {
            if (has_next) {
                if (st_mte3_mte2_busy[pref_st]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(pref_st); st_mte3_mte2_busy[pref_st] = false; }
                if (st_mte3_busy[pref_st])      { pipe_wait<PIPE_MTE3, PIPE_V>(pref_st); mkda_guard_pipe_v_to_mte2(0u); st_mte3_busy[pref_st] = false; }
                aiv_precom_load_state_cached(
                    ub, pref_st, nxt_h, nxt_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, true, pre_h0_l2, pre_ring_l2);
                pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
            }
            __ubuf__ uint8_t* slot_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[rd_slot]);
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (__builtin_expect(state_fp16, 0)) {
                aiv_replay_chunk_f16_cold(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                    acc);
            } else if (acc == 3u) {
                rec_replay_chunk_a3_bf16_vf<false>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
            } else if (acc == 6u) {
                rec_replay_chunk_a56_bf16_vf<6u>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
            } else if (acc == 5u) {
                rec_replay_chunk_a56_bf16_vf<5u>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
            } else {
                rec_replay_chunk_bf16_vf<false>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                    acc);
            }
#elif CCE_MEGA_KDA_TU_ROLE == 1
            if (__builtin_expect(state_fp16, 0)) {
                aiv_replay_chunk_f16_cold(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                    acc);
            } else if (acc == 3u) {
                rec_replay_chunk_a3_bf16_vf<false>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
            } else {
                rec_replay_chunk_bf16_vf<false>(
                    reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                    reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                    reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                    reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                    acc);
            }
#else
            if (acc == 3u) {
                if (__builtin_expect(state_fp16, 0)) {
                    rec_replay_chunk_a3_bf16_vf<true>(
                        reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                        reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
                } else {
                    rec_replay_chunk_a3_bf16_vf<false>(
                        reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                        reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
                }
            } else {
                if (__builtin_expect(state_fp16, 0)) {
                    rec_replay_chunk_bf16_vf<true>(
                        reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                        reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                        acc);
                } else {
                    rec_replay_chunk_bf16_vf<false>(
                        reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                        reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                        reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                        reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                        acc);
                }
            }
#endif

            pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
#if CCE_MEGA_KDA_TU_ROLE == 2
            const uint32_t l2_b_lim = (acc <= 3u) ? 24u : 0u;
            const asc_store_l2_cache_mode item_store_l2 =
                ((p.N == 12u) && (p.B == 128u) && (b >= l2_b_lim))
                    ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : st_store_l2;
            aiv_precom_store_bf16_state(st_bf16_gm + commit_elem, reinterpret_cast<__ubuf__ bf16*>(slot_u8), item_store_l2);
#else
            asc_copy_ub2gm_align(st_bf16_gm + commit_elem, reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
#endif
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(rd_slot);
            st_mte3_mte2_busy[rd_slot] = true;
            used_1slot_inplace = true;
        } else {
            // Drain any pending chunk-mode MTE3->MTE2 slot before legacy fallback touches wr_slot
            if (st_mte3_mte2_busy[wr_slot]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(wr_slot); pipe_sync<PIPE_MTE2, PIPE_V>(2u); st_mte3_mte2_busy[wr_slot] = false; }
            if (!state_bf16) {
            const int32_t trk_slot = has_track ? load_track_slot(p, b) : p.pad_slot_id;
            const int32_t trk_step = has_track ? load_track_step(p, b) : -1;
            const bool do_track = has_track && is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0);
            const uint64_t rawv_base = static_cast<uint64_t>(rslot) * p.stride_rawv_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t rawk_base = static_cast<uint64_t>(rslot) * p.stride_rawk_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t gk_base   = static_cast<uint64_t>(rslot) * p.stride_g_slot    + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t beta_base = static_cast<uint64_t>(rslot) * p.stride_beta_slot + static_cast<uint64_t>(h) * L;
            pipe_sync<PIPE_V, PIPE_MTE2>(1u);
            const uint32_t beta_bytes = dev_ceil_align(acc, 8u) * static_cast<uint32_t>(sizeof(float));
            asc_copy_gm2ub_align(ub.replay_beta_in, const_cast<__gm__ float*>(beta_gm + beta_base),
                1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, beta_bytes, beta_bytes);

            bool tracked_on_last = false;
            for (uint32_t r_base = 0u; r_base < acc; r_base += REPLAY_CHUNK) {
                const uint32_t chunk = ((acc - r_base) < REPLAY_CHUNK) ? (acc - r_base) : REPLAY_CHUNK;
                const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                pipe_sync<PIPE_V, PIPE_MTE2>(1u);
                asc_copy_gm2ub_align(ub.replay_in.rawk, const_cast<__gm__ bf16*>(rawk_gm + rawk_base + ch_off),
                    1u, chunk * ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * ROW_BYTES, chunk * ROW_BYTES);
                asc_copy_gm2ub_align(ub.replay_in.rawv, const_cast<__gm__ bf16*>(rawv_gm + rawv_base + ch_off),
                    1u, chunk * ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * ROW_BYTES, chunk * ROW_BYTES);
                asc_copy_gm2ub_align(ub.replay_in.g, const_cast<__gm__ float*>(gk_gm + gk_base + ch_off),
                    1u, chunk * G_ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                pipe_sync<PIPE_MTE2, PIPE_V>(1u);

                if (r_base == 0u && has_next) {
                    if (st_mte3_mte2_busy[pref_st]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(pref_st); st_mte3_mte2_busy[pref_st] = false; }
                    if (st_mte3_busy[pref_st])      { pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);    st_mte3_busy[pref_st] = false; }
                    mkda_guard_pipe_v_to_mte2(0u);
                    aiv_precom_load_state_cached(
                        ub, pref_st, nxt_h, nxt_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, state_bf16, pre_h0_l2, pre_ring_l2);
                    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
                }
                for (uint32_t rc = 0u; rc < chunk; ++rc) {
                    const uint32_t r = r_base + rc;
                    uint32_t dst_slot = rd_slot;
                    if (st_mte3_busy[rd_slot]) {
                        if (st_mte3_busy[wr_slot]) { pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot); st_mte3_busy[wr_slot] = false; }
                        dst_slot = wr_slot;
                    }
                    rec_replay_step_vf<false, REP_OUT_F32>(
                        ub.state_buf[dst_slot], ub.state_buf[rd_slot],
                        ub.replay_in.rawk + rc * HEAD_DIM, ub.replay_in.rawv + rc * HEAD_DIM,
                        ub.replay_in.g + rc * HEAD_DIM, ub.replay_beta_in + r,
                        ub.kv_buf, ub.delta_buf, nullptr);
                    if (dst_slot != rd_slot) { const uint32_t tmp = rd_slot; rd_slot = wr_slot; wr_slot = tmp; }
                    if (do_track && (r == static_cast<uint32_t>(trk_step))) {
                        const uint64_t trk_elem = static_cast<uint64_t>(trk_slot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                        pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                        asc_copy_ub2gm_align(st_gm + trk_elem, ub.state_buf[rd_slot], 1u, STATE_BYTES, st_store_l2, STATE_BYTES, STATE_BYTES);
                        if (r + 1u < acc) { pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot); st_mte3_busy[rd_slot] = true; }
                        else { tracked_on_last = true; }
                    }
                }
            }
            if (!tracked_on_last) pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
            asc_copy_ub2gm_align(st_gm + commit_elem, ub.state_buf[rd_slot], 1u, STATE_BYTES, st_store_l2, STATE_BYTES, STATE_BYTES);
            pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
            st_mte3_busy[rd_slot] = true;
        } else {
            const int32_t trk_slot = has_track ? load_track_slot(p, b) : p.pad_slot_id;
            const int32_t trk_step = has_track ? load_track_step(p, b) : -1;
            const bool do_track = has_track && is_valid_slot(trk_slot, p.pad_slot_id) && (trk_step >= 0);
            const uint64_t rawv_base = static_cast<uint64_t>(rslot) * p.stride_rawv_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t rawk_base = static_cast<uint64_t>(rslot) * p.stride_rawk_slot + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t gk_base   = static_cast<uint64_t>(rslot) * p.stride_g_slot    + static_cast<uint64_t>(h) * L * HEAD_DIM;
            const uint64_t beta_base = static_cast<uint64_t>(rslot) * p.stride_beta_slot + static_cast<uint64_t>(h) * L;
            pipe_sync<PIPE_V, PIPE_MTE2>(1u);
            const uint32_t beta_bytes = dev_ceil_align(acc, 8u) * static_cast<uint32_t>(sizeof(float));
            asc_copy_gm2ub_align(ub.replay_beta_in, const_cast<__gm__ float*>(beta_gm + beta_base),
                1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, beta_bytes, beta_bytes);

            for (uint32_t r_base = 0u; r_base < acc; r_base += REPLAY_CHUNK) {
                const uint32_t chunk = ((acc - r_base) < REPLAY_CHUNK) ? (acc - r_base) : REPLAY_CHUNK;
                const uint64_t ch_off = static_cast<uint64_t>(r_base) * HEAD_DIM;
                pipe_sync<PIPE_V, PIPE_MTE2>(1u);
                asc_copy_gm2ub_align(ub.replay_in.rawk, const_cast<__gm__ bf16*>(rawk_gm + rawk_base + ch_off),
                    1u, chunk * ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * ROW_BYTES, chunk * ROW_BYTES);
                asc_copy_gm2ub_align(ub.replay_in.rawv, const_cast<__gm__ bf16*>(rawv_gm + rawv_base + ch_off),
                    1u, chunk * ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * ROW_BYTES, chunk * ROW_BYTES);
                asc_copy_gm2ub_align(ub.replay_in.g, const_cast<__gm__ float*>(gk_gm + gk_base + ch_off),
                    1u, chunk * G_ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, chunk * G_ROW_BYTES, chunk * G_ROW_BYTES);
                pipe_sync<PIPE_MTE2, PIPE_V>(1u);

                if (r_base == 0u && has_next) {
                    if (st_mte3_mte2_busy[pref_st]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(pref_st); st_mte3_mte2_busy[pref_st] = false; }
                    if (st_mte3_busy[pref_st])      { pipe_wait<PIPE_MTE3, PIPE_V>(pref_st);    st_mte3_busy[pref_st] = false; }
                    mkda_guard_pipe_v_to_mte2(0u);
                    aiv_precom_load_state_cached(
                        ub, pref_st, nxt_h, nxt_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, state_bf16, pre_h0_l2, pre_ring_l2);
                    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
                }
                for (uint32_t rc = 0u; rc < chunk; ++rc) {
                    const uint32_t r = r_base + rc;
                    const bool is_last = (r + 1u == acc);
                    const bool is_trk  = do_track && (r == static_cast<uint32_t>(trk_step));
                    __ubuf__ const bf16* rk_p = ub.replay_in.rawk + rc * HEAD_DIM;
                    __ubuf__ const bf16* rv_p = ub.replay_in.rawv + rc * HEAD_DIM;
                    __ubuf__ const float* g_p = ub.replay_in.g + rc * HEAD_DIM;
                    __ubuf__ const float* b_p = ub.replay_beta_in + r;
                    if (r == 0u) {
                        if (is_last) {
                            rec_replay_step_vf<true, REP_OUT_BF16_ONLY>(
                                nullptr, ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                                ub.kv_buf, ub.delta_buf, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), state_fp16);
                            pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                            if (is_trk) {
                                const uint64_t trk_elem = static_cast<uint64_t>(trk_slot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                                asc_copy_ub2gm_align(st_bf16_gm + trk_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                            }
                            asc_copy_ub2gm_align(st_bf16_gm + commit_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                            pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                            st_mte3_busy[rd_slot] = true;
                        } else {
                            if (st_mte3_busy[wr_slot]) { pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot); st_mte3_busy[wr_slot] = false; }
                            if (is_trk) {
                                rec_replay_step_vf<true, REP_OUT_F32_BF16>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                                    ub.kv_buf, ub.delta_buf, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]), state_fp16);
                                const uint64_t trk_elem = static_cast<uint64_t>(trk_slot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                                pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
                                asc_copy_ub2gm_align(st_bf16_gm + trk_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[rd_slot]),
                                    1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                                pipe_arrive<PIPE_MTE3, PIPE_V>(rd_slot);
                                st_mte3_busy[rd_slot] = true;
                            } else {
                                rec_replay_step_vf<true, REP_OUT_F32>(
                                    ub.state_buf[wr_slot], ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                                    ub.kv_buf, ub.delta_buf, nullptr, state_fp16);
                            }
                            const uint32_t tmp = rd_slot; rd_slot = wr_slot; wr_slot = tmp;
                        }
                    } else if (is_last) {
                        if (st_mte3_busy[wr_slot]) { pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot); st_mte3_busy[wr_slot] = false; }
                        rec_replay_step_vf<false, REP_OUT_BF16_ONLY>(
                            nullptr, ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                            ub.kv_buf, ub.delta_buf, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), state_fp16);
                        pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                        if (is_trk) {
                            const uint64_t trk_elem = static_cast<uint64_t>(trk_slot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                            asc_copy_ub2gm_align(st_bf16_gm + trk_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                                1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                        }
                        asc_copy_ub2gm_align(st_bf16_gm + commit_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                            1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = true;
                    } else if (is_trk) {
                        if (st_mte3_busy[wr_slot]) { pipe_wait<PIPE_MTE3, PIPE_V>(wr_slot); st_mte3_busy[wr_slot] = false; }
                        rec_replay_step_vf<false, REP_OUT_F32_BF16>(
                            ub.state_buf[rd_slot], ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                            ub.kv_buf, ub.delta_buf, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]), state_fp16);
                        const uint64_t trk_elem = static_cast<uint64_t>(trk_slot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);
                        pipe_sync<PIPE_V, PIPE_MTE3>(wr_slot);
                        asc_copy_ub2gm_align(st_bf16_gm + trk_elem, reinterpret_cast<__ubuf__ bf16*>(ub.state_buf[wr_slot]),
                            1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
                        pipe_arrive<PIPE_MTE3, PIPE_V>(wr_slot);
                        st_mte3_busy[wr_slot] = true;
                    } else {
                        rec_replay_step_vf<false, REP_OUT_F32>(
                            ub.state_buf[rd_slot], ub.state_buf[rd_slot], rk_p, rv_p, g_p, b_p,
                            ub.kv_buf, ub.delta_buf, nullptr);
                    }
                }
            }
            }
        }
        if (!has_next) break;
        cur_st = pref_st;
        if (used_1slot_inplace) {
            alt_st = rd_slot;
            pref_st = wr_slot;
        } else if (st_mte3_busy[rd_slot] && !st_mte3_busy[wr_slot]) {
            alt_st = wr_slot;
            pref_st = rd_slot;
        } else {
            alt_st = rd_slot;
            pref_st = wr_slot;
        }
        cur_item = nxt_item;
        cur_h = nxt_h;
        cur_b = nxt_b;
        cur_meta = nxt_meta;
    }

    if (st_mte3_mte2_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (st_mte3_mte2_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
    if (st_mte3_mte2_busy[2]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(2u);
    if (st_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(0u);
    if (st_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(1u);
    if (st_mte3_busy[2]) pipe_wait<PIPE_MTE3, PIPE_V>(2u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_ALL);
}

#if CCE_MEGA_KDA_TU_ROLE == 2
__aicore__ inline uint32_t precom_b16_map_k_to_u(
    uint32_t k,
    uint32_t num_aiv,
    uint32_t M,
    uint32_t h_cnt,
    uint32_t W_tot,
    const uint32_t* pref_w,
    const uint32_t* act_acc
) {
    if (k == 0u) return 0u;
    const uint32_t total_items = M * h_cnt;
    if (k >= num_aiv) return total_items;
    const uint32_t target = static_cast<uint32_t>((static_cast<uint64_t>(k) * W_tot) / num_aiv);
    uint32_t m = 0u;
    while (m + 1u < M && pref_w[m + 1u] <= target) {
        ++m;
    }
    const uint32_t w_m = act_acc[m] + 2u;
    uint32_t r = (target - pref_w[m]) / w_m;
    if (r >= h_cnt) r = h_cnt - 1u;
    return m * h_cnt + r;
}

__aicore__ inline void precom_b16_decode_u(
    uint32_t u,
    uint32_t h_start,
    uint32_t h_cnt,
    const int32_t* act_sslot,
    const int32_t* act_rslot,
    const uint32_t* act_acc,
    uint32_t& out_h,
    PrecomBMeta& out_meta
) {
    const uint32_t m = (h_cnt == 32u) ? (u >> 5) : ((h_cnt == 64u) ? (u >> 6) : (u / h_cnt));
    const uint32_t r = (h_cnt == 32u) ? (u & 31u) : ((h_cnt == 64u) ? (u & 63u) : (u - m * h_cnt));
    out_h = h_start + r;
    out_meta.b = m;
    out_meta.sslot = act_sslot[m];
    out_meta.rslot = act_rslot[m];
    out_meta.acc = act_acc[m];
    out_meta.valid = true;
    out_meta.use_chunk_bf16 = true;
}

// B<=20 Seq-Major Dynamic Active-Balanced PreCommit Replay:
//   Partitions active sequences (acc > 0) weighted by (acc + 2) across all 64 AIVs
//   in contiguous head order [h_start, h_end), eliminating strided 96-head DRAM row misses
//   under scattered Cold-L2 slots while preserving zero straggler skew on mixed acceptance.
static __aicore__ __attribute__((noinline)) void aiv_precommit_replay_b16_seqmajor(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t h_start,
    uint32_t h_end,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    if (h_end <= h_start || p.B == 0u || p.replayssm_enabled == 0u || aiv_id >= num_aiv) return;
    const uint32_t h_cnt = h_end - h_start;
    const uint32_t L = p.replayssm_cache_len;
    const bool state_bf16 = (p.rec_state_is_bf16 != 0u);
    const bool state_fp16 = (p.rec_state_is_bf16 == 2u);
    const bool has_track = (p.replayssm_track_indices != nullptr && p.replayssm_steps_to_track != nullptr);
    if (__builtin_expect(!state_bf16 || has_track || p.B > 20u || L == 0u || p.lower_bound < -6.0f || p.lower_bound > 0.0f, 0)) {
        aiv_precommit_replay_g1(ub, p, h_start, h_end, aiv_id, num_aiv);
        return;
    }

    int32_t  act_sslot[20];
    int32_t  act_rslot[20];
    uint32_t act_acc[20];
    uint32_t pref_w[21];
    pref_w[0] = 0u;
    uint32_t M = 0u;
    for (uint32_t b = 0u; b < p.B; ++b) {
        const int32_t raw_acc = load_num_acc(p, b);
        const int32_t sslot   = load_ssm_slot(p, b, b);
        const int32_t rslot   = load_ring_slot(p, b);
        if (raw_acc > 0 && is_valid_slot(sslot, p.pad_slot_id) && is_valid_slot(rslot, p.pad_slot_id)) {
            const uint32_t uacc = (static_cast<uint32_t>(raw_acc) <= L) ? static_cast<uint32_t>(raw_acc) : L;
            if (__builtin_expect(uacc > 6u, 0)) {
                aiv_precommit_replay_g1(ub, p, h_start, h_end, aiv_id, num_aiv);
                return;
            }
            act_sslot[M]   = sslot;
            act_rslot[M]   = rslot;
            act_acc[M]     = uacc;
            pref_w[M + 1u] = pref_w[M] + h_cnt * (uacc + 2u);
            ++M;
        }
    }
    if (M == 0u) return;

    const uint32_t W_tot   = pref_w[M];
    const uint32_t u_begin = precom_b16_map_k_to_u(aiv_id,      num_aiv, M, h_cnt, W_tot, pref_w, act_acc);
    const uint32_t u_end   = precom_b16_map_k_to_u(aiv_id + 1u, num_aiv, M, h_cnt, W_tot, pref_w, act_acc);
    if (u_begin >= u_end) return;

    constexpr uint32_t STATE_BF16_BYTES = HEAD_DIM * HEAD_DIM * sizeof(bf16);
    __gm__ float* st_gm       = to_gm_ptr<float>(p.recurrent_state);
    __gm__ bf16*  st_bf16_gm  = to_gm_ptr<bf16>(p.recurrent_state);
    __gm__ const bf16*  rawv_gm = to_gm_ptr<const bf16>(p.replayssm_rawv);
    __gm__ const bf16*  rawk_gm = to_gm_ptr<const bf16>(p.replayssm_rawk);
    __gm__ const float* gk_gm   = to_gm_ptr<const float>(p.replayssm_g);
    __gm__ const float* beta_gm = to_gm_ptr<const float>(p.replayssm_beta);

    const asc_load_l2_cache_mode  pre_h0_l2   = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    const asc_load_l2_cache_mode  pre_ring_l2 = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    const asc_store_l2_cache_mode st_store_l2 = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;

    uint32_t cur_u = u_begin;
    uint32_t cur_h = 0u;
    PrecomBMeta cur_meta{};
    precom_b16_decode_u(cur_u, h_start, h_cnt, act_sslot, act_rslot, act_acc, cur_h, cur_meta);

    uint32_t cur_st = 0u, alt_st = 1u, pref_st = 2u;
    bool st_mte3_mte2_busy[3] = {false, false, false};

    aiv_precom_load_state_cached(
        ub, cur_st, cur_h, cur_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, true, pre_h0_l2, pre_ring_l2);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    while (true) {
        const bool has_next = (cur_u + 1u < u_end);
        uint32_t nxt_h = 0u;
        PrecomBMeta nxt_meta{};
        if (has_next) {
            precom_b16_decode_u(cur_u + 1u, h_start, h_cnt, act_sslot, act_rslot, act_acc, nxt_h, nxt_meta);
        }

        const uint32_t h = cur_h;
        const int32_t sslot = cur_meta.sslot;
        const uint32_t acc = cur_meta.acc;
        const uint64_t commit_elem = static_cast<uint64_t>(sslot) * p.stride_rec_slot + static_cast<uint64_t>(h) * (HEAD_DIM * HEAD_DIM);

        pipe_wait<PIPE_MTE2, PIPE_V>(0u);
        const uint32_t rd_slot = cur_st;
        const uint32_t wr_slot = alt_st;

        if (has_next) {
            if (st_mte3_mte2_busy[pref_st]) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(pref_st);
                st_mte3_mte2_busy[pref_st] = false;
            }
            aiv_precom_load_state_cached(
                ub, pref_st, nxt_h, nxt_meta, p, st_bf16_gm, st_gm, rawk_gm, rawv_gm, gk_gm, beta_gm, true, pre_h0_l2, pre_ring_l2);
            pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
        }

        __ubuf__ uint8_t* slot_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[rd_slot]);
        if (__builtin_expect(state_fp16, 0)) {
            aiv_replay_chunk_f16_cold(
                reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                acc);
        } else if (acc == 3u) {
            rec_replay_chunk_a3_bf16_vf<false>(
                reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
        } else if (acc == 6u) {
            rec_replay_chunk_a56_bf16_vf<6u>(
                reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
        } else if (acc == 5u) {
            rec_replay_chunk_a56_bf16_vf<5u>(
                reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA));
        } else {
            rec_replay_chunk_bf16_vf<false>(
                reinterpret_cast<__ubuf__ bf16*>(slot_u8),
                reinterpret_cast<__ubuf__ float*>(slot_u8 + PRECOM_OFF_SCRATCH),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWK),
                reinterpret_cast<__ubuf__ const bf16*>(slot_u8 + PRECOM_OFF_RAWV),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_GK),
                reinterpret_cast<__ubuf__ const float*>(slot_u8 + PRECOM_OFF_BETA),
                acc);
        }

        pipe_sync<PIPE_V, PIPE_MTE3>(rd_slot);
        asc_copy_ub2gm_align(
            st_bf16_gm + commit_elem,
            reinterpret_cast<__ubuf__ bf16*>(slot_u8),
            1u, STATE_BF16_BYTES, st_store_l2, STATE_BF16_BYTES, STATE_BF16_BYTES);
        pipe_arrive<PIPE_MTE3, PIPE_MTE2>(rd_slot);
        st_mte3_mte2_busy[rd_slot] = true;

        if (!has_next) break;
        cur_st  = pref_st;
        alt_st  = rd_slot;
        pref_st = wr_slot;
        cur_u += 1u;
        cur_h = nxt_h;
        cur_meta = nxt_meta;
    }

    if (st_mte3_mte2_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (st_mte3_mte2_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
    if (st_mte3_mte2_busy[2]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(2u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_ALL);
}
#endif

// =============================================================================
// Stage 2 Fusion: 64-AIV Ragged 2D [T, H] <-> Dense 3D [B, S, H] Pack / Unpack
//   Out-of-line (__attribute__((noinline))) to keep dense 3D hot loops' I-cache
//   footprint identical to v5.8, with 2x32 KB ping-pong UB for MTE2 || MTE3 overlap!
// =============================================================================
__aicore__ inline void aiv_copy_bf16_row_pp(
    __ubuf__ bf16* ub_buf0,
    __ubuf__ bf16* ub_buf1,
    uint32_t& pp_slot,
    bool pp_busy[2],
    __gm__ bf16* dst,
    __gm__ const bf16* src,
    uint32_t elems
) {
    constexpr uint32_t CHUNK_ELEMS = 16384u;  // 32 KB (covers H=7168 & P=12288 in 1 single burst!)
    for (uint32_t off = 0u; off < elems; off += CHUNK_ELEMS) {
        const uint32_t n = ((elems - off) < CHUNK_ELEMS) ? (elems - off) : CHUNK_ELEMS;
        const uint32_t bytes = n * static_cast<uint32_t>(sizeof(bf16));
        const uint32_t s = pp_slot;
        __ubuf__ bf16* ub_buf = (s == 0u) ? ub_buf0 : ub_buf1;
        if (pp_busy[s]) {
            if (s == 0u) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
            } else {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
            }
            pp_busy[s] = false;
        }
        asc_copy_gm2ub_align(
            ub_buf, const_cast<__gm__ bf16*>(src + off),
            1u, bytes, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            bytes, bytes);
        if (s == 0u) {
            pipe_sync<PIPE_MTE2, PIPE_MTE3>(0u);
        } else {
            pipe_sync<PIPE_MTE2, PIPE_MTE3>(1u);
        }
        asc_copy_ub2gm_align(
            dst + off, ub_buf,
            1u, bytes,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            bytes, bytes);
        if (s == 0u) {
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(0u);
        } else {
            pipe_arrive<PIPE_MTE3, PIPE_MTE2>(1u);
        }
        pp_busy[s] = true;
        pp_slot = s ^ 1u;
    }
}

__aicore__ inline void aiv_zero_bf16_row_chunked(
    __ubuf__ bf16* ub_zero,
    __gm__ bf16* dst,
    uint32_t elems
) {
    constexpr uint32_t CHUNK_ELEMS = 16384u;  // 32 KB pre-zeroed UB buffer
    for (uint32_t off = 0u; off < elems; off += CHUNK_ELEMS) {
        const uint32_t n = ((elems - off) < CHUNK_ELEMS) ? (elems - off) : CHUNK_ELEMS;
        const uint32_t bytes = n * static_cast<uint32_t>(sizeof(bf16));
        asc_copy_ub2gm_align(
            dst + off, ub_zero,
            1u, bytes,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            bytes, bytes);
    }
}

static __aicore__ __attribute__((noinline)) void aiv_pack_ragged_2d_to_bsh(
    const MegaKdaParams& p,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    if ASC_IS_AIV {
    const uint32_t total_rows = p.B * p.S;
    if (aiv_id >= total_rows) return;

    __ubuf__ bf16* ub_zero  = ub_ptr<bf16>(0ull);
    __ubuf__ bf16* ub_copy0 = ub_ptr<bf16>(32768ull);  // 32 KB offset
    __ubuf__ bf16* ub_copy1 = ub_ptr<bf16>(65536ull);  // 64 KB offset
    conv1d_zero_seq_vf(ub_zero, 128u);  // 128 * 128 BF16 = 32 KB zeros
    pipe_sync<PIPE_V, PIPE_MTE3>(0u);

    __gm__ const bf16* src_h = to_gm_ptr<const bf16>(p.hidden_raw_2d);
    __gm__ bf16*       dst_h = const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(p.hidden));
    const bool pack_gate = (p.ext_gate_is_ragged_2d != 0u);
    __gm__ const bf16* src_g = pack_gate ? to_gm_ptr<const bf16>(p.ext_gate_raw_2d) : nullptr;
    __gm__ bf16*       dst_g = pack_gate ? const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(p.ext_output_gate)) : nullptr;

    uint32_t pp_slot = 0u;
    bool pp_busy[2] = {false, false};

    for (uint32_t r = aiv_id; r < total_rows; r += num_aiv) {
        const uint32_t b = r / p.S;
        const uint32_t t = r - b * p.S;
        const uint32_t eff_s = batch_eff_steps(p, b);
        bool valid_tok = false;
        uint32_t src_row = 0u;
        if (t < eff_s) {
            const int32_t s0 = load_idx_elem(p.query_start_loc, b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
            if (s0 >= 0) {
                src_row = static_cast<uint32_t>(s0) + t;
                valid_tok = (src_row < p.hidden_2d_rows);
            }
        }
        if (valid_tok) {
            aiv_copy_bf16_row_pp(
                ub_copy0, ub_copy1, pp_slot, pp_busy,
                dst_h + static_cast<uint64_t>(r) * p.H,
                src_h + static_cast<uint64_t>(src_row) * p.H,
                p.H);
            if (pack_gate) {
                aiv_copy_bf16_row_pp(
                    ub_copy0, ub_copy1, pp_slot, pp_busy,
                    dst_g + static_cast<uint64_t>(r) * p.P,
                    src_g + static_cast<uint64_t>(src_row) * p.ext_gate_raw_2d_stride,
                    p.P);
            }
        } else {
            aiv_zero_bf16_row_chunked(ub_zero, dst_h + static_cast<uint64_t>(r) * p.H, p.H);
            if (pack_gate) {
                aiv_zero_bf16_row_chunked(ub_zero, dst_g + static_cast<uint64_t>(r) * p.P, p.P);
            }
        }
    }
    if (pp_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (pp_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
    pipe_barrier(PIPE_ALL);
    }
}

static __aicore__ __attribute__((noinline)) void aiv_unpack_bsh_to_ragged_2d(
    const MegaKdaParams& p,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    if ASC_IS_AIV {
    const uint32_t total_rows = p.B * p.S;
    __ubuf__ bf16* ub_zero  = ub_ptr<bf16>(0ull);
    __ubuf__ bf16* ub_copy0 = ub_ptr<bf16>(32768ull);
    __ubuf__ bf16* ub_copy1 = ub_ptr<bf16>(65536ull);

    __gm__ const bf16* src_o = to_gm_ptr<const bf16>(p.output);
    __gm__ bf16*       dst_o = to_gm_ptr<bf16>(p.output_raw_2d);

    uint32_t pp_slot = 0u;
    bool pp_busy[2] = {false, false};

    for (uint32_t r = aiv_id; r < total_rows; r += num_aiv) {
        const uint32_t b = r / p.S;
        const uint32_t t = r - b * p.S;
        const uint32_t eff_s = batch_eff_steps(p, b);
        if (t < eff_s) {
            const int32_t s0 = load_idx_elem(p.query_start_loc, b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
            if (s0 >= 0) {
                const uint32_t dst_row = static_cast<uint32_t>(s0) + t;
                if (dst_row < p.hidden_2d_rows) {
                    aiv_copy_bf16_row_pp(
                        ub_copy0, ub_copy1, pp_slot, pp_busy,
                        dst_o + static_cast<uint64_t>(dst_row) * p.H,
                        src_o + static_cast<uint64_t>(r) * p.H,
                        p.H);
                }
            }
        }
    }
    if (pp_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (pp_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);

    // Zero any unmapped leading/trailing pad rows in output_raw_2d [0..T)
    uint32_t lead_end = 0u;
    uint32_t tail_start = 0u;
    if (p.query_start_loc != nullptr && p.query_start_loc_b > 0u) {
        const int32_t s_first = load_idx_elem(p.query_start_loc, 0u, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
        const int32_t s_last  = load_idx_elem(p.query_start_loc, p.query_start_loc_b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
        lead_end   = (s_first > 0) ? ((static_cast<uint32_t>(s_first) < p.hidden_2d_rows) ? static_cast<uint32_t>(s_first) : p.hidden_2d_rows) : 0u;
        tail_start = (s_last  > 0) ? ((static_cast<uint32_t>(s_last)  < p.hidden_2d_rows) ? static_cast<uint32_t>(s_last)  : p.hidden_2d_rows) : 0u;
    }
    const bool need_zero = (lead_end > 0u) || (tail_start < p.hidden_2d_rows);
    if (need_zero) {
        conv1d_zero_seq_vf(ub_zero, 128u);
        pipe_sync<PIPE_V, PIPE_MTE3>(0u);
        for (uint32_t row = aiv_id; row < lead_end; row += num_aiv) {
            aiv_zero_bf16_row_chunked(ub_zero, dst_o + static_cast<uint64_t>(row) * p.H, p.H);
        }
        for (uint32_t row = tail_start + aiv_id; row < p.hidden_2d_rows; row += num_aiv) {
            aiv_zero_bf16_row_chunked(ub_zero, dst_o + static_cast<uint64_t>(row) * p.H, p.H);
        }
    }
    pipe_barrier(PIPE_ALL);
    }
}

// =============================================================================
// MegaKDA v6.0 MXFP8 Prologue Activation Preparation (64-AIV, noinline, 0 spills):
//   Handles ALL 3 dynamic/ragged activation modes in ONE fused pass:
//     1) Dense BF16 hidden_states       -> ws_x_fp8 + ws_x_scale (bit-exact with npu_dynamic_mx_quant)
//     2) Ragged 2D BF16 hidden_raw_2d   -> fused pack + quant directly to ws_x_fp8 + ws_x_scale
//                                          (+ pack ext_gate_raw_2d when ext_gate_is_ragged_2d != 0)
//     3) Ragged 2D Pre-Quant FP8 hidden -> pack FP8 + scale directly to ws_x_fp8 + ws_x_scale
//                                          (+ pack ext_gate_raw_2d when ext_gate_is_ragged_2d != 0)
//   (Dense Pre-Quant FP8 needs ZERO prologue work — AIC reads p.hidden + p.hidden_scale directly!)
// =============================================================================
__aicore__ inline void aiv_zero_bytes_chunked(
    __ubuf__ const uint8_t* ub_zero,
    __gm__ uint8_t* dst,
    uint32_t total_bytes
) {
    constexpr uint32_t MAX_ZERO_BYTES = 32768u;
    for (uint32_t off = 0u; off < total_bytes; off += MAX_ZERO_BYTES) {
        const uint32_t len = ((total_bytes - off) < MAX_ZERO_BYTES) ? (total_bytes - off) : MAX_ZERO_BYTES;
        asc_copy_ub2gm_align(
            dst + off,
            const_cast<__ubuf__ uint8_t*>(ub_zero),
            1u, len,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint64_t>(len), dev_ceil_align(len, 32u));
    }
}

__aicore__ inline void aiv_copy_bytes_pp(
    __ubuf__ uint8_t* ub0,
    __ubuf__ uint8_t* ub1,
    uint32_t& slot,
    bool busy[2],
    __gm__ uint8_t* dst,
    __gm__ const uint8_t* src,
    uint32_t total_bytes
) {
    constexpr uint32_t MAX_CHUNK = 32768u;
    for (uint32_t off = 0u; off < total_bytes; off += MAX_CHUNK) {
        const uint32_t len = ((total_bytes - off) < MAX_CHUNK) ? (total_bytes - off) : MAX_CHUNK;
        const uint32_t s = slot;
        slot ^= 1u;
        __ubuf__ uint8_t* buf = (s == 0u) ? ub0 : ub1;
        if (busy[s]) {
            if (s == 0u) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
            else         pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
        }
        const uint32_t len_al = dev_ceil_align(len, 32u);
        asc_copy_gm2ub_align(
            buf, const_cast<__gm__ uint8_t*>(src + off),
            1u, len, 0u, 0u, false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            static_cast<uint64_t>(len), len_al);
        if (s == 0u) pipe_sync<PIPE_MTE2, PIPE_MTE3>(0u);
        else         pipe_sync<PIPE_MTE2, PIPE_MTE3>(1u);
        asc_copy_ub2gm_align(
            dst + off, buf,
            1u, len,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint64_t>(len), len_al);
        if (s == 0u) pipe_arrive<PIPE_MTE3, PIPE_MTE2>(0u);
        else         pipe_arrive<PIPE_MTE3, PIPE_MTE2>(1u);
        busy[s] = true;
    }
}

template <bool WriteXNZ = false>
static __aicore__ __attribute__((noinline)) void aiv_prepare_hidden_mxfp8(
    const MegaKdaParams& p,
    uint32_t aiv_id,
    uint32_t num_aiv,
    __gm__ fp8* dst_fp8_nz_override = nullptr,
    uint32_t m_pad_override = 0u,
    bool uniform_2d = false
) {
    if ASC_IS_AIV {
        const uint32_t total_rows = p.B * p.S;
        if (total_rows == 0u) return;

        __gm__ fp8*     dst_fp8 = reinterpret_cast<__gm__ fp8*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_fp8);
        __gm__ uint8_t* dst_sc  = to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_scale;
        const uint32_t H = p.H;
        const uint32_t h_scale = H >> 5;

        // Mode A: Dense BF16 -> Dynamic MXFP8 quant (1-wave exact tile_k + optional direct FRACTAL_NZ write!)
        if ((p.hidden_2d_rows == 0u || uniform_2d) && p.hidden_is_prequant_fp8 == 0u) {
            uint32_t tile_k = 4096u;
            if (total_rows <= num_aiv) {
                const uint32_t max_kt = num_aiv / total_rows;  // >= 1
                uint32_t tk = dev_ceil_align(dev_ceil_div(H, max_kt), 256u);
                if (tk > 8192u) tk = 4096u;
                tile_k = tk;
            } else if ((H % 3584u) == 0u && ((total_rows * (H / 3584u)) % num_aiv) == 0u) {
                tile_k = 3584u;
            }
            const bool single_wave = (total_rows * dev_ceil_div(H, tile_k)) <= num_aiv;
            const uint64_t src_slot_bytes = dev_ceil_align(tile_k * static_cast<uint32_t>(sizeof(bf16)) + 512u, 256u);
            const uint64_t dst_slot_bytes = dev_ceil_align(tile_k + 256u, 256u);
            const uint64_t sc_slot_bytes  = dev_ceil_align((tile_k >> 5) + 256u, 256u);
            const uint64_t n_slots = single_wave ? 1ull : 2ull;
            const uint64_t off_dst0 = n_slots * src_slot_bytes;
            const uint64_t off_sc0  = off_dst0 + n_slots * dst_slot_bytes;
            const uint64_t off_rec  = off_sc0 + n_slots * sc_slot_bytes;

            __ubuf__ bf16*     ub_src[2] = { ub_ptr<bf16>(0ull),       ub_ptr<bf16>(single_wave ? 0ull : src_slot_bytes) };
            __ubuf__ fp8*      ub_dst[2] = { ub_ptr<fp8>(off_dst0),    ub_ptr<fp8>(single_wave ? off_dst0 : (off_dst0 + dst_slot_bytes)) };
            __ubuf__ uint8_t*  ub_sc[2]  = { ub_ptr<uint8_t>(off_sc0), ub_ptr<uint8_t>(single_wave ? off_sc0 : (off_sc0 + sc_slot_bytes)) };
            __ubuf__ uint16_t* rec_ub    = ub_ptr<uint16_t>(off_rec);

            __gm__ const bf16* src_gm = to_gm_ptr<const bf16>(uniform_2d ? p.hidden_raw_2d : p.hidden);
            const uint32_t k_tiles = dev_ceil_div(H, tile_k);
            const uint32_t total_tasks = total_rows * k_tiles;

            uint32_t step = 0u;
            for (uint32_t tid = aiv_id; tid < total_tasks; tid += num_aiv) {
                const uint32_t row = tid / k_tiles;
                const uint32_t kt  = tid - row * k_tiles;
                const uint32_t k0  = kt * tile_k;
                const uint32_t kl  = ((H - k0) < tile_k) ? (H - k0) : tile_k;
                const uint32_t s   = single_wave ? 0u : (step & 1u);
                if (step >= 2u) {
                    if (s == 0u) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
                    else         pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
                }
                asc_copy_gm2ub_align(
                    ub_src[s],
                    const_cast<__gm__ bf16*>(src_gm + static_cast<uint64_t>(row) * H + k0),
                    kl * static_cast<uint32_t>(sizeof(bf16)));
                if (s == 0u) pipe_sync<PIPE_MTE2, PIPE_V>(0u);
                else         pipe_sync<PIPE_MTE2, PIPE_V>(1u);

                const uint32_t kl_al256 = dev_ceil_align(kl, 256u);
                if (kl_al256 > kl) {
                    conv1d_zero_seq_vf(ub_src[s] + kl, (kl_al256 - kl + HEAD_DIM - 1u) / HEAD_DIM);
                }
                quant_bf16_to_mxfp8_chunk256_vf(
                    ub_dst[s], ub_sc[s], ub_src[s], rec_ub, kl_al256 >> 8, p.mx_quant_scale_alg);

                if (s == 0u) pipe_sync<PIPE_V, PIPE_MTE3>(0u);
                else         pipe_sync<PIPE_V, PIPE_MTE3>(1u);

                if constexpr (WriteXNZ) {
                    const uint32_t kf0 = k0 >> 5;
                    const uint32_t k_blocks = kl >> 5;
                    asc_copy_ub2gm_align(
                        dst_fp8_nz_override + (static_cast<uint64_t>(kf0) * m_pad_override + row) * 32ull,
                        ub_dst[s],
                        static_cast<uint16_t>(k_blocks), 32u,
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        static_cast<uint64_t>(m_pad_override) * 32ull, 32u);
                } else {
                    asc_copy_ub2gm_align(
                        dst_fp8 + static_cast<uint64_t>(row) * H + k0,
                        ub_dst[s],
                        1u, kl,
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        static_cast<uint64_t>(kl), dev_ceil_align(kl, 32u));
                }
                const uint32_t sc_bytes = kl >> 5;
                asc_copy_ub2gm_align(
                    dst_sc + static_cast<uint64_t>(row) * h_scale + (k0 >> 5),
                    ub_sc[s],
                    1u, sc_bytes,
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    static_cast<uint64_t>(sc_bytes), dev_ceil_align(sc_bytes, 32u));
                if (!single_wave) {
                    if (s == 0u) pipe_arrive<PIPE_MTE3, PIPE_MTE2>(0u);
                    else         pipe_arrive<PIPE_MTE3, PIPE_MTE2>(1u);
                }
                step += 1u;
            }
            if (!single_wave) {
                if (step >= 1u) {
                    if (((step - 1u) & 1u) == 0u) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
                    else                          pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
                }
                if (step >= 2u) {
                    if (((step - 2u) & 1u) == 0u) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
                    else                          pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
                }
            }
            if constexpr (WriteXNZ) {
                if (m_pad_override > total_rows) {
                    pipe_barrier(PIPE_ALL);
                    __ubuf__ bf16* ub_zero = ub_ptr<bf16>(0ull);
                    conv1d_zero_seq_vf(ub_zero, 4u);  // 1024 B zeros (>= 15 * 32 B max pad rows!)
                    pipe_sync<PIPE_V, PIPE_MTE3>(0u);
                    const uint32_t pad_bytes = (m_pad_override - total_rows) * 32u;
                    const uint32_t k_fracs = H >> 5;
                    for (uint32_t kf = aiv_id; kf < k_fracs; kf += num_aiv) {
                        asc_copy_ub2gm_align(
                            dst_fp8_nz_override + (static_cast<uint64_t>(kf) * m_pad_override + total_rows) * 32ull,
                            reinterpret_cast<__ubuf__ fp8*>(ub_zero),
                            1u, pad_bytes,
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            static_cast<uint64_t>(pad_bytes), pad_bytes);
                    }
                }
            }
            pipe_barrier(PIPE_ALL);
            return;
        }

        // Mode B/C: 2D Ragged Pack (+ Fused Quant when BF16, or Direct Copy when Pre-Quant FP8)
        if (p.hidden_2d_rows > 0u) {
            if (aiv_id >= total_rows) return;
            __ubuf__ bf16*     ub_zero  = ub_ptr<bf16>(0ull);      // 32 KB zeros [0..32 KB)
            __ubuf__ bf16*     ub_copy0 = ub_ptr<bf16>(32768ull);  // 32 KB slot 0 [32..64 KB)
            __ubuf__ bf16*     ub_copy1 = ub_ptr<bf16>(65536ull);  // 32 KB slot 1 [64..96 KB)
            __ubuf__ fp8*      ub_qdst  = ub_ptr<fp8>(98304ull);   // 4 KB FP8 [96..100 KB)
            __ubuf__ uint8_t*  ub_qsc   = ub_ptr<uint8_t>(102400ull); // 1 KB scale
            __ubuf__ uint16_t* rec_ub   = ub_ptr<uint16_t>(103424ull); // 1 KB rec

            conv1d_zero_seq_vf(ub_zero, 128u);  // 32 KB zeros
            pipe_sync<PIPE_V, PIPE_MTE3>(0u);

            const bool pack_gate = (p.ext_gate_is_ragged_2d != 0u);
            __gm__ const bf16* src_g = pack_gate ? to_gm_ptr<const bf16>(p.ext_gate_raw_2d) : nullptr;
            __gm__ bf16*       dst_g = pack_gate ? const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(p.ext_output_gate)) : nullptr;

            uint32_t pp_slot = 0u;
            bool pp_busy[2] = {false, false};

            for (uint32_t r = aiv_id; r < total_rows; r += num_aiv) {
                const uint32_t b = r / p.S;
                const uint32_t t = r - b * p.S;
                const uint32_t eff_s = batch_eff_steps(p, b);
                bool valid_tok = false;
                uint32_t src_row = 0u;
                if (t < eff_s) {
                    const int32_t s0 = load_idx_elem(p.query_start_loc, b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
                    if (s0 >= 0) {
                        src_row = static_cast<uint32_t>(s0) + t;
                        valid_tok = (src_row < p.hidden_2d_rows);
                    }
                }
                if (valid_tok) {
                    if (p.hidden_is_prequant_fp8 != 0u) {
                        aiv_copy_bytes_pp(
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_copy0),
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_copy1),
                            pp_slot, pp_busy,
                            reinterpret_cast<__gm__ uint8_t*>(dst_fp8 + static_cast<uint64_t>(r) * H),
                            to_gm_ptr<const uint8_t>(p.hidden_raw_2d) + static_cast<uint64_t>(src_row) * H,
                            H);
                        aiv_copy_bytes_pp(
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_copy0),
                            reinterpret_cast<__ubuf__ uint8_t*>(ub_copy1),
                            pp_slot, pp_busy,
                            dst_sc + static_cast<uint64_t>(r) * h_scale,
                            to_gm_ptr<const uint8_t>(p.hidden_scale_raw_2d) + static_cast<uint64_t>(src_row) * h_scale,
                            h_scale);
                    } else {
                        // Drain pp_slot before reusing ub_copy0 for BF16 quant!
                        if (pp_busy[0]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u); pp_busy[0] = false; }
                        if (pp_busy[1]) { pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u); pp_busy[1] = false; }
                        __gm__ const bf16* src_h = to_gm_ptr<const bf16>(p.hidden_raw_2d) + static_cast<uint64_t>(src_row) * H;
                        constexpr uint32_t TILE_K = 4096u;
                        for (uint32_t k0 = 0u; k0 < H; k0 += TILE_K) {
                            const uint32_t kl = ((H - k0) < TILE_K) ? (H - k0) : TILE_K;
                            asc_copy_gm2ub_align(ub_copy0, const_cast<__gm__ bf16*>(src_h + k0), kl * static_cast<uint32_t>(sizeof(bf16)));
                            pipe_sync<PIPE_MTE2, PIPE_V>(0u);
                            const uint32_t kl_al256 = dev_ceil_align(kl, 256u);
                            if (kl_al256 > kl) {
                                conv1d_zero_seq_vf(ub_copy0 + kl, (kl_al256 - kl + HEAD_DIM - 1u) / HEAD_DIM);
                            }
                            quant_bf16_to_mxfp8_chunk256_vf(ub_qdst, ub_qsc, ub_copy0, rec_ub, kl_al256 >> 8, p.mx_quant_scale_alg);
                            pipe_sync<PIPE_V, PIPE_MTE3>(0u);
                            asc_copy_ub2gm_align(
                                dst_fp8 + static_cast<uint64_t>(r) * H + k0, ub_qdst,
                                1u, kl, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                static_cast<uint64_t>(kl), dev_ceil_align(kl, 32u));
                            const uint32_t sc_bytes = kl >> 5;
                            asc_copy_ub2gm_align(
                                dst_sc + static_cast<uint64_t>(r) * h_scale + (k0 >> 5), ub_qsc,
                                1u, sc_bytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                static_cast<uint64_t>(sc_bytes), dev_ceil_align(sc_bytes, 32u));
                            pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
                        }
                    }
                    if (pack_gate) {
                        aiv_copy_bf16_row_pp(
                            ub_copy0, ub_copy1, pp_slot, pp_busy,
                            dst_g + static_cast<uint64_t>(r) * p.P,
                            src_g + static_cast<uint64_t>(src_row) * p.ext_gate_raw_2d_stride,
                            p.P);
                    }
                } else {
                    aiv_zero_bytes_chunked(
                        reinterpret_cast<__ubuf__ const uint8_t*>(ub_zero),
                        reinterpret_cast<__gm__ uint8_t*>(dst_fp8 + static_cast<uint64_t>(r) * H), H);
                    aiv_zero_bytes_chunked(
                        reinterpret_cast<__ubuf__ const uint8_t*>(ub_zero),
                        dst_sc + static_cast<uint64_t>(r) * h_scale, h_scale);
                    if (pack_gate) {
                        aiv_zero_bf16_row_chunked(ub_zero, dst_g + static_cast<uint64_t>(r) * p.P, p.P);
                    }
                }
            }
            if (pp_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
            if (pp_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
            pipe_barrier(PIPE_ALL);
        }
    }
}



// =============================================================================
// v6.3-T2 V40 (M8-V7): Strict 2-BF16 CubeH0 AIV Drivers
//   - Leaf SIMD helpers (unpack_bf16_vshl, store_bf16_split2) unified in mega_kda_hw_guards.h (G6)
//   - PackKQNZ=false (avoids +5.7 us v_vec from 32x asc_gather)
//   - NORMAL_FIRST_VICTIM on scratch loads (avoids +5.4..7.0 us v_m2 strided scna regression)
// =============================================================================

// =============================================================================
// v6.3 CubeH0 Split VF 2: Stage C2a + Batched O-Norm + 4-Way Sigmoid + MXFP8 Quant
//   - Consumes L2-hot UW[2*eff_s, 128] FP32 from CubeH0 + AM/V pack + ws_gate!
//   - Exact match to rec_chunk_phase_v_vf Stage C2 (0 V-spills!)
// =============================================================================
template <bool YgOutMXFP8, bool ShortEffS = false, bool IsFp16 = false>
static __simd_vf__ void rec_chunk_stage_c2_ch0_vf_impl(
    __ubuf__ float* s_uw,        // [2*eff_s, 128] FP32 (mutable: s_u reused as BF16 quant scratch)
    __ubuf__ const float* am_pack, // [s_A(64f), s_M(64f), s_beta(64f), s_v(eff_s*64f)]
    __ubuf__ float* scratch_small, // [s_norm(64f), s_rec_u16(64u16)]
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float rms_norm_eps,
    uint32_t mx_scale_alg
) {
#if CCE_MEGA_KDA_TU_ROLE == 2 && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    // 18-TU n12.o self-compensating snop pad (+8B at tail, 0 at head): locks all 3 c2_ch0 VLOOPV2_V310 to mod8==0.
#endif
    const vector_bool m64   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1    = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);

    if constexpr (IsFp16) {
        const uint32_t uw_rows = 2u * eff_s;
        for (uint32_t r = 0u; r < uw_rows; ++r) {
            const int32_t off = static_cast<int32_t>(r * HEAD_DIM);
            vector_float x0, x1;
            asc_loadalign(x0, s_uw, off);
            asc_loadalign(x1, s_uw, off + 64);
            asc_mul_scalar(x0, x0, FP16_CH0_INV_SCALE, m64);
            asc_mul_scalar(x1, x1, FP16_CH0_INV_SCALE, m64);
            asc_storealign(s_uw + off,      x0, m64);
            asc_storealign(s_uw + off + 64, x1, m64);
        }
        asc_mem_bar(VST_VLD);
    }

    __ubuf__ float* s_u = s_uw;
    __ubuf__ float* s_w = s_uw + eff_s * HEAD_DIM;
    __ubuf__ float* s_A = const_cast<__ubuf__ float*>(am_pack);
    __ubuf__ float* s_M = const_cast<__ubuf__ float*>(am_pack + 64u);
    __ubuf__ float* s_beta = const_cast<__ubuf__ float*>(am_pack + 128u);
    __ubuf__ const bf16* s_v = reinterpret_cast<__ubuf__ const bf16*>(am_pack + 192u);
    __ubuf__ float* s_norm = scratch_small;
    __ubuf__ uint16_t* s_rec_u16 = reinterpret_cast<__ubuf__ uint16_t*>(scratch_small + 64u);

    // Sub-loop C2a: eff_s==6 register-held d0..d4 (0 s_u reloads, 0 internal SMEM_BAR!)
    #define MKDA_CH0_C2A_FINISH(TI, D_LO, D_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
        const int32_t off = static_cast<int32_t>((TI) * HEAD_DIM); \
        vector_float bv = asc_loadalign_brc_elem(s_beta + (TI)); \
        vector_float vl, vh; \
        unpack_bf16_64(vl, s_v, off,      m64); \
        unpack_bf16_64(vh, s_v, off + 64, m64); \
        asc_sub((D_LO), vl, (KV_LO), m64); asc_sub((D_HI), vh, (KV_HI), m64); \
        asc_mul((D_LO), (D_LO), bv, m64);  asc_mul((D_HI), (D_HI), bv, m64); \
        vector_float mtt = asc_loadalign_brc_elem(s_M + (TI) * 8u + (TI)); \
        (O_LO) = asc_fma((D_LO), mtt, (O_LO), m64); \
        (O_HI) = asc_fma((D_HI), mtt, (O_HI), m64); \
        asc_storealign(s_w + off,      (O_LO), m64); \
        asc_storealign(s_w + off + 64, (O_HI), m64); \
        vector_float osq = asc_fma((O_HI), (O_HI), v_mul((O_LO), (O_LO), m64), m64); \
        vector_float osum; \
        asc_reduce_sum(osum, osq, m64); \
        asc_storealign_1st(s_norm + (TI), osum); \
    } while (0)
    #define MKDA_CH0_C2A_FMA(TI, JI, DJ_LO, DJ_HI, KV_LO, KV_HI, O_LO, O_HI) do { \
        vector_float av = asc_loadalign_brc_elem(s_A + (TI) * 8u + (JI)); \
        vector_float mv = asc_loadalign_brc_elem(s_M + (TI) * 8u + (JI)); \
        (KV_LO) = asc_fma((DJ_LO), av, (KV_LO), m64); (KV_HI) = asc_fma((DJ_HI), av, (KV_HI), m64); \
        (O_LO)  = asc_fma((DJ_LO), mv, (O_LO),  m64); (O_HI)  = asc_fma((DJ_HI), mv, (O_HI),  m64); \
    } while (0)
    if constexpr (ShortEffS) {
        if (eff_s >= 2u) {
        vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi;
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_CH0_C2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
            asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
            MKDA_CH0_C2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 3u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
            asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
            MKDA_CH0_C2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 4u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
            asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
            MKDA_CH0_C2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        if (eff_s >= 5u) {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d4_lo, d4_hi;
            asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
            asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
            MKDA_CH0_C2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        } else {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d0_lo, d0_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_CH0_C2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
    } else if (eff_s == 6u) {
        vector_float d0_lo, d0_hi, d1_lo, d1_hi, d2_lo, d2_hi, d3_lo, d3_hi, d4_lo, d4_hi;
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 0);   asc_loadalign(kv_hi, s_u, 64);
            asc_loadalign(o_lo,  s_w, 0);   asc_loadalign(o_hi,  s_w, 64);
            MKDA_CH0_C2A_FINISH(0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 128); asc_loadalign(kv_hi, s_u, 192);
            asc_loadalign(o_lo,  s_w, 128); asc_loadalign(o_hi,  s_w, 192);
            MKDA_CH0_C2A_FMA(1u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 256); asc_loadalign(kv_hi, s_u, 320);
            asc_loadalign(o_lo,  s_w, 256); asc_loadalign(o_hi,  s_w, 320);
            MKDA_CH0_C2A_FMA(2u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(2u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 384); asc_loadalign(kv_hi, s_u, 448);
            asc_loadalign(o_lo,  s_w, 384); asc_loadalign(o_hi,  s_w, 448);
            MKDA_CH0_C2A_FMA(3u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(3u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(3u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, 512); asc_loadalign(kv_hi, s_u, 576);
            asc_loadalign(o_lo,  s_w, 512); asc_loadalign(o_hi,  s_w, 576);
            MKDA_CH0_C2A_FMA(4u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(4u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        {
            vector_float kv_lo, kv_hi, o_lo, o_hi, d5_lo, d5_hi;
            asc_loadalign(kv_lo, s_u, 640); asc_loadalign(kv_hi, s_u, 704);
            asc_loadalign(o_lo,  s_w, 640); asc_loadalign(o_hi,  s_w, 704);
            MKDA_CH0_C2A_FMA(5u, 0u, d0_lo, d0_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(5u, 1u, d1_lo, d1_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(5u, 2u, d2_lo, d2_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(5u, 3u, d3_lo, d3_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FMA(5u, 4u, d4_lo, d4_hi, kv_lo, kv_hi, o_lo, o_hi);
            MKDA_CH0_C2A_FINISH(5u, d5_lo, d5_hi, kv_lo, kv_hi, o_lo, o_hi);
        }
        #undef MKDA_CH0_C2A_FINISH
        #undef MKDA_CH0_C2A_FMA
    } else {
        #pragma unroll 1
        for (uint32_t t = 0u; t < eff_s; ++t) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            vector_float kv_lo, kv_hi, o_lo, o_hi;
            asc_loadalign(kv_lo, s_u, t_off);
            asc_loadalign(kv_hi, s_u, t_off + 64);
            asc_loadalign(o_lo,  s_w, t_off);
            asc_loadalign(o_hi,  s_w, t_off + 64);

            for (uint32_t j = 0u; j < t; ++j) {
                const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
                vector_float dj_lo, dj_hi;
                asc_loadalign(dj_lo, s_u, j_off);
                asc_loadalign(dj_hi, s_u, j_off + 64);
                vector_float a_v = asc_loadalign_brc_elem(s_A + t * 8u + j);
                vector_float m_v = asc_loadalign_brc_elem(s_M + t * 8u + j);
                kv_lo = asc_fma(dj_lo, a_v, kv_lo, m64);
                kv_hi = asc_fma(dj_hi, a_v, kv_hi, m64);
                o_lo  = asc_fma(dj_lo, m_v, o_lo,  m64);
                o_hi  = asc_fma(dj_hi, m_v, o_hi,  m64);
            }

            vector_float beta_v = asc_loadalign_brc_elem(s_beta + t);
            vector_float v_lo, v_hi, d_lo, d_hi;
            unpack_bf16_64(v_lo, s_v, t_off, m64);
            unpack_bf16_64(v_hi, s_v, t_off + 64, m64);
            asc_sub(d_lo, v_lo, kv_lo, m64);
            asc_sub(d_hi, v_hi, kv_hi, m64);
            asc_mul(d_lo, d_lo, beta_v, m64);
            asc_mul(d_hi, d_hi, beta_v, m64);
            if (t + 1u < eff_s) {
                asc_storealign(s_u + t_off, d_lo, m64);
                asc_storealign(s_u + t_off + 64, d_hi, m64);
            }
            vector_float m_tt = asc_loadalign_brc_elem(s_M + t * 8u + t);
            o_lo = asc_fma(d_lo, m_tt, o_lo, m64);
            o_hi = asc_fma(d_hi, m_tt, o_hi, m64);
            asc_storealign(s_w + t_off, o_lo, m64);
            asc_storealign(s_w + t_off + 64, o_hi, m64);
            vector_float osq = asc_fma(o_hi, o_hi, v_mul(o_lo, o_lo, m64), m64);
            vector_float osum;
            asc_reduce_sum(osum, osq, m64);
            asc_storealign_1st(s_norm + t, osum);
            if (t + 1u < eff_s) {
                asc_mem_bar(VST_VLD);
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Batched O-Norms: 1 VSQRT + 1 VDIV for all eff_s tokens
    vector_float one_c, gam_lo, gam_hi;
    asc_loadalign(gam_lo, ub.norm_gamma, 0);
    asc_loadalign(gam_hi, ub.norm_gamma, 64);
    asc_sub(one_c, gam_lo, gam_lo, m64);
    asc_add_scalar(one_c, one_c, 1.0f, m64);
    {
        vector_float os;
        asc_loadalign(os, s_norm, 0);
        asc_mul_scalar(os, os, INV_HEAD_DIM, m1);
        asc_add_scalar(os, os, rms_norm_eps, m1);
        asc_sqrt(os, os, m1);
        asc_div(os, one_c, os, m1);
        asc_storealign(s_norm, os, m1);
    }
    asc_mem_bar(VST_VLD);

    if constexpr (YgOutMXFP8) {
        __ubuf__ fp8* dst_fp8 = reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[y_slot]);
        __ubuf__ uint8_t* sc_ptr = ub.yg_scale[y_slot];
        __ubuf__ uint16_t* s_u_bf = reinterpret_cast<__ubuf__ uint16_t*>(s_u);
        vector_store_unalign stu;

        vector_uint16_t v_0, v_8, v_255, v_262, v_exp_mask;
        asc_duplicate_scalar(v_0,        static_cast<uint16_t>(0u));
        asc_duplicate_scalar(v_8,        static_cast<uint16_t>(8u));
        asc_duplicate_scalar(v_255,      static_cast<uint16_t>(255u));
        asc_duplicate_scalar(v_262,      static_cast<uint16_t>(262u));
        asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));

        #define MKDA_CH0_EMIT_SCALE(PI, U0, U1) do { \
            asc_storealign(s_u_bf + (PI) * 256u,        (U0), m16); \
            asc_storealign(s_u_bf + (PI) * 256u + 128u, (U1), m16); \
            vector_uint16_t exp_u16; \
            if (mx_scale_alg == 0u) { \
                vector_uint16_t e0 = asc_and((U0), v_exp_mask, m16); \
                vector_uint16_t e1 = asc_and((U1), v_exp_mask, m16); \
                vector_uint16_t em = asc_max(e0, e1, m16); \
                vector_uint16_t blk = asc_reduce_max_datablock(em, m16); \
                exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
            } else { \
                vector_uint16_t v_abs_mask, v_mant_mask, v_1; \
                asc_duplicate_scalar(v_abs_mask,  static_cast<uint16_t>(0x7FFFu)); \
                asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu)); \
                asc_duplicate_scalar(v_1,         static_cast<uint16_t>(1u)); \
                vector_uint16_t a0 = asc_and((U0), v_abs_mask, m16); \
                vector_uint16_t a1 = asc_and((U1), v_abs_mask, m16); \
                vector_uint16_t am = asc_max(a0, a1, m16); \
                vector_uint16_t blk = asc_reduce_max_datablock(am, m16); \
                vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16); \
                vector_uint16_t mant = asc_and(blk, v_mant_mask, m16); \
                vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16); \
                vector_uint16_t e_inc = asc_add(e_raw, v_1, m16); \
                vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16); \
                vector_bool do_inc = asc_and(gt60, not_inf, m16); \
                exp_u16 = asc_select(e_inc, e_raw, do_inc); \
            } \
            vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16); \
            vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16); \
            vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16); \
            sc_u16 = asc_select(v_255, sc_u16, is_inf); \
            vector_uint8_t sc_u8, sc_hi_dum; \
            asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16); \
            asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u); \
            vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16); \
            vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16); \
            vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16); \
            rec_u16 = asc_select(v_0, rec_u16, is_zero); \
            rec_u16 = asc_select(v_0, rec_u16, is_inf); \
            asc_storealign(s_rec_u16 + (PI) * 16u, rec_u16, m_vl8); \
        } while (0)

        const uint32_t n_pairs = (eff_s + 1u) >> 1u;
        uint32_t p = 0u;
        #pragma unroll 1
        for (; (p << 1u) + 1u < eff_s; ++p) {
            const uint32_t t0 = p << 1u;
            const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
            const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);

            vector_float g0_lo, g0_hi, g1_lo, g1_hi;
            unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
            unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
            unpack_bf16_64(g1_lo, ub.io[io_slot].gate, t1_off,      m64);
            unpack_bf16_64(g1_hi, ub.io[io_slot].gate, t1_off + 64, m64);
            asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
            asc_neg(g1_lo, g1_lo, m64); asc_neg(g1_hi, g1_hi, m64);
            asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
            asc_exp(g1_lo, g1_lo, m64); asc_exp(g1_hi, g1_hi, m64);

            vector_float o0_lo, o0_hi, o1_lo, o1_hi;
            asc_loadalign(o0_lo, s_w, t0_off);      asc_loadalign(o0_hi, s_w, t0_off + 64);
            asc_loadalign(o1_lo, s_w, t1_off);      asc_loadalign(o1_hi, s_w, t1_off + 64);
            vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
            vector_float inv1 = asc_loadalign_brc_elem(s_norm + t0 + 1u);
            asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
            asc_mul(o1_lo, o1_lo, inv1,   m64); asc_mul(o1_hi, o1_hi, inv1,   m64);
            asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
            asc_mul(o1_lo, o1_lo, gam_lo, m64); asc_mul(o1_hi, o1_hi, gam_hi, m64);

            asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
            asc_add_scalar(g1_lo, g1_lo, 1.0f, m64); asc_add_scalar(g1_hi, g1_hi, 1.0f, m64);
            asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
            asc_div(g1_lo, one_c, g1_lo, m64); asc_div(g1_hi, one_c, g1_hi, m64);

            asc_mul(o0_lo, o0_lo, g0_lo,  m64); asc_mul(o0_hi, o0_hi, g0_hi,  m64);
            asc_mul(o1_lo, o1_lo, g1_lo,  m64); asc_mul(o1_hi, o1_hi, g1_hi,  m64);

            vector_bf16 y0_bf, y1_bf;
            pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
            pack_bf16_128(y1_bf, o1_lo, o1_hi, m16);
            vector_uint16_t u0, u1;
            asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, (vector_uint16_t&)y1_bf);
            MKDA_CH0_EMIT_SCALE(p, u0, u1);
        }
        if ((p << 1u) < eff_s) {
            const uint32_t t0 = p << 1u;
            const int32_t t0_off = static_cast<int32_t>(t0 * HEAD_DIM);
            vector_float g0_lo, g0_hi, o0_lo, o0_hi;
            unpack_bf16_64(g0_lo, ub.io[io_slot].gate, t0_off,      m64);
            unpack_bf16_64(g0_hi, ub.io[io_slot].gate, t0_off + 64, m64);
            asc_neg(g0_lo, g0_lo, m64); asc_neg(g0_hi, g0_hi, m64);
            asc_exp(g0_lo, g0_lo, m64); asc_exp(g0_hi, g0_hi, m64);
            asc_add_scalar(g0_lo, g0_lo, 1.0f, m64); asc_add_scalar(g0_hi, g0_hi, 1.0f, m64);
            asc_div(g0_lo, one_c, g0_lo, m64); asc_div(g0_hi, one_c, g0_hi, m64);
            asc_loadalign(o0_lo, s_w, t0_off); asc_loadalign(o0_hi, s_w, t0_off + 64);
            vector_float inv0 = asc_loadalign_brc_elem(s_norm + t0);
            asc_mul(o0_lo, o0_lo, inv0,   m64); asc_mul(o0_hi, o0_hi, inv0,   m64);
            asc_mul(o0_lo, o0_lo, gam_lo, m64); asc_mul(o0_hi, o0_hi, gam_hi, m64);
            asc_mul(o0_lo, o0_lo, g0_lo,  m64); asc_mul(o0_hi, o0_hi, g0_hi,  m64);
            vector_bf16 y0_bf;
            pack_bf16_128(y0_bf, o0_lo, o0_hi, m16);
            vector_uint16_t u0, u1;
            asc_deintlv(u0, u1, (vector_uint16_t&)y0_bf, v_0);
            MKDA_CH0_EMIT_SCALE(p, u0, u1);
        }
        #undef MKDA_CH0_EMIT_SCALE

        uint32_t t_done = n_pairs << 1u;
        if (t_done < full_s) {
            vector_uint8_t z_u8 = reinterpret_cast<const vector_uint8_t&>(v_0);
            vector_uint32_t z_u32 = reinterpret_cast<const vector_uint32_t&>(v_0);
            for (; t_done < full_s; t_done += 2u) {
                asc_storeunalign_postupdate(sc_ptr, stu, z_u8, 8u);
                asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + t_done * HEAD_DIM), z_u32, m64);
            }
        }
        asc_storeunalign_post(sc_ptr, stu, 0);
        asc_mem_bar(VST_VLD);

        #pragma unroll 1
        for (uint32_t p = 0u; p < n_pairs; ++p) {
            vector_uint16_t u0, u1;
            asc_loadalign(u0, s_u_bf, static_cast<int32_t>(p * 256u));
            asc_loadalign(u1, s_u_bf, static_cast<int32_t>(p * 256u + 128u));
            vector_bfloat16_t rec_brc;
            asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(s_rec_u16 + p * 16u));

            vector_bfloat16_t s0, s1;
            asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
            asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);

            vector_bfloat16_t b_lo, b_hi;
            asc_intlv(b_lo, b_hi, s0, s1);
            __ubuf__ fp8* dst_p = dst_fp8 + p * 256u;
            vector_uint32_t hi_mask_q;
            asc_duplicate_scalar(hi_mask_q, 0xFFFF0000u);
            {
                vector_float v0, v1;
                unpack_bf16_vshl(v0, v1, b_lo, hi_mask_q, m64);
                vector_fp8_e4m3fn_t q0, q1;
                asc_float2e4m3_rn_sat(q0, v0, m64,
                    std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                asc_float2e4m3_rn_sat(q1, v1, m64,
                    std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p),        (vector_uint32_t&)q0, m64);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 64u),  (vector_uint32_t&)q1, m64);
            }
            {
                vector_float v2, v3;
                unpack_bf16_vshl(v2, v3, b_hi, hi_mask_q, m64);
                vector_fp8_e4m3fn_t q2, q3;
                asc_float2e4m3_rn_sat(q2, v2, m64,
                    std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                asc_float2e4m3_rn_sat(q3, v3, m64,
                    std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 128u), (vector_uint32_t&)q2, m64);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_p + 192u), (vector_uint32_t&)q3, m64);
            }
        }

        __ubuf__ uint32_t* dst_sc_32b =
            reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[y_slot]) + 2048u);
        __ubuf__ const uint32_t* src_packed_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(ub.yg_scale[y_slot]);
        vector_uint32_t vs0;
        asc_loadalign_brc_elem2datablock(vs0, const_cast<__ubuf__ uint32_t*>(src_packed_u32));
        asc_storealign(dst_sc_32b, vs0, m64);
        if (full_s > 8u) {
            vector_uint32_t vs1;
            asc_loadalign_brc_elem2datablock(vs1, const_cast<__ubuf__ uint32_t*>(src_packed_u32 + 8u));
            asc_storealign(dst_sc_32b + 64u, vs1, m64);
        }
    }
#if CCE_MEGA_KDA_TU_ROLE == 2 && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    if constexpr (YgOutMXFP8 && !ShortEffS && !IsFp16) {
        asm volatile("snop\n\tsnop\n");
    }
#endif
}

template <bool YgOutMXFP8, bool ShortEffS = false>
__aicore__ inline void rec_chunk_stage_c2_ch0_vf(
    __ubuf__ float* s_uw,
    __ubuf__ const float* am_pack,
    __ubuf__ float* scratch_small,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t y_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float rms_norm_eps,
    uint32_t mx_scale_alg,
    bool is_fp16 = false
) {
    if (__builtin_expect(is_fp16, 0)) {
        rec_chunk_stage_c2_ch0_vf_impl<YgOutMXFP8, ShortEffS, true>(
            s_uw, am_pack, scratch_small, ub, io_slot, y_slot, eff_s, full_s, rms_norm_eps, mx_scale_alg);
    } else {
        rec_chunk_stage_c2_ch0_vf_impl<YgOutMXFP8, ShortEffS, false>(
            s_uw, am_pack, scratch_small, ub, io_slot, y_slot, eff_s, full_s, rms_norm_eps, mx_scale_alg);
    }
}

// =============================================================================
// v6.3 CubeH0 Split Driver A: FusedConv + Stage A + Stage C1 -> ws_ch0_kq + ws_ch0_am + Ring
//   - NEVER reads H_0 (saves 32 KB/item MTE2) and NEVER reads ws_gate!
//   - Double-buffered over state_buf[0/1] & io[0/1] (strict 1-to-1 event pairing!)
// =============================================================================
template <bool FusedConv>
__aicore__ inline void aiv_issue_ch0_stage_a_prefetch_replay(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t slot,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    uint32_t b_local,
    uint32_t head,
    const RecBMeta& bm,
    __gm__ const bf16* raw_panel_bf16_gm,
    uint32_t panel_h0,
    uint32_t panel_n,
    bool skip_beta = false
) {
    const uint32_t S = p.S;
    const bool valid_ssm = is_valid_slot(bm.ssm_slot, p.pad_slot_id);
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);

    if constexpr (FusedConv) {
        const int32_t conv_slot = bm.conv_slot;
        const uint32_t eff_s = bm.eff_s;
        if (is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u)) {
            const uint32_t hist_off = clamp_conv_hist_off(bm.conv_acc, p.conv_state_len);
            const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
            const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
            const uint64_t raw_panel_cols = static_cast<uint64_t>(3u * panel_n * HEAD_DIM);
            const uint64_t raw_row_stride_bytes = raw_panel_cols * sizeof(bf16);
            __ubuf__ uint8_t* st_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub.state_buf[slot]);
            __gm__ const bf16* conv_st_gm = to_gm_ptr<const bf16>(p.conv_state);
            #pragma unroll
            for (uint32_t br = 0u; br < 3u; ++br) {
                __ubuf__ bf16* hist_dst =
                    reinterpret_cast<__ubuf__ bf16*>(st_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                __ubuf__ void* w_dst =
                    static_cast<__ubuf__ void*>(st_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE);
                aiv_load_conv_weight(w_dst, p, br, head);
                const uint64_t conv_ch_off =
                    (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + head) * HEAD_DIM;
                const uint64_t st_elem =
                    static_cast<uint64_t>(conv_slot) * p.stride_conv_slot +
                    static_cast<uint64_t>(hist_off) * conv_row_elems + conv_ch_off;
                asc_copy_gm2ub_align(
                    hist_dst, const_cast<__gm__ bf16*>(conv_st_gm + st_elem),
                    3u, ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    conv_row_stride_bytes, ROW_BYTES);
                const uint32_t raw_ch_off = (br * panel_n + (head - panel_h0)) * HEAD_DIM;
                const uint64_t raw_elem = static_cast<uint64_t>(b_local) * S * raw_panel_cols + raw_ch_off;
                asc_copy_gm2ub_align(
                    hist_dst + 3u * HEAD_DIM,
                    const_cast<__gm__ bf16*>(raw_panel_bf16_gm + raw_elem),
                    S, ROW_BYTES, 0u, 0u, false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    raw_row_stride_bytes, ROW_BYTES);
            }
        }
    }

    if (!valid_ssm) return;

    const uint64_t row_off_ws = static_cast<uint64_t>(b_local) * S * p.P + static_cast<uint64_t>(head) * HEAD_DIM;
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    asc_copy_gm2ub_align(
        ub.io[slot].decay, const_cast<__gm__ bf16*>(ws_decay + row_off_ws),
        S, ROW_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        ws_stride_bytes, ROW_BYTES);

    constexpr uint32_t BETA_SLICE_BYTES = FRACTAL_W * sizeof(bf16);
    const uint32_t beta_h0 = head & ~(FRACTAL_W - 1u);
    if (!skip_beta) {
        if (p.N_pad == FRACTAL_W) {
            const uint32_t beta_bytes = S * BETA_SLICE_BYTES;
            asc_copy_gm2ub_align(
                ub.io[slot].beta,
                const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * FRACTAL_W),
                1u, beta_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                beta_bytes, beta_bytes);
        } else {
            const uint64_t beta_stride_bytes = static_cast<uint64_t>(p.N_pad) * sizeof(bf16);
            asc_copy_gm2ub_align(
                ub.io[slot].beta,
                const_cast<__gm__ bf16*>(ws_beta + static_cast<uint64_t>(b_local) * S * p.N_pad + beta_h0),
                S, BETA_SLICE_BYTES, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                beta_stride_bytes, BETA_SLICE_BYTES);
        }
    }

    if (p.dt_bias_is_bf16 != 0u) {
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ bf16*>(ub.io[slot].dt_bias),
            to_gm_ptr<bf16>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(bf16), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(bf16), HEAD_DIM * sizeof(bf16));
    } else {
        asc_copy_gm2ub_align(
            ub.io[slot].dt_bias,
            to_gm_ptr<float>(p.dt_bias) + static_cast<uint64_t>(head) * HEAD_DIM,
            1u, HEAD_DIM * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            HEAD_DIM * sizeof(float), HEAD_DIM * sizeof(float));
    }
}

// =============================================================================
// v6.3 V17 Stage A+C1 VF (Branch-Streamed Bal32 + 2-BF16 Split KQ + Lean 768B AM!)
//   - Scratch layout inside 64 KB state_buf[slot] (upper [32768..54272) holds 1-br FusedConv):
//       [0     .. 2048) floats (0     .. 8192 B) : s_kqeff [2*eff_s, 128] FP32
//       [2048  .. 3072) floats (8192  .. 12288 B): s_kinv  [8, 128] FP32
//       [3072  .. 4096) floats (12288 .. 16384 B): kq_hi_out [16, 128] BF16 (4096 B)
//       [4096  .. 5120) floats (16384 .. 20480 B): kq_lo_out [16, 128] BF16 (4096 B, contiguous!)
//       [5120  .. 5312) floats (20480 .. 21248 B): am_pack_out (768 B: s_A, s_M, s_beta; NO v_bf16!)
//       [5376  .. 5440) floats (21504 .. 21760 B): s_norm [64] FP32
// =============================================================================
template <bool Split2 = true, bool PackKQNZ = false, bool IsFp16 = false>
static __simd_vf__ void rec_chunk_stage_ac1_v17_vf_impl(
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16,
    __ubuf__ bf16* kq_nz_dst = nullptr,
    __ubuf__ float* am_dst_override = nullptr,
    __ubuf__ float* replay_g_dst_override = nullptr,
    __ubuf__ float* beta_dst_override = nullptr
) {
#if CCE_MEGA_KDA_TU_ROLE == 2 && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
    // 18-TU NZ n12.o self-compensating snop pair (+8B = 0 mod 8 net): locks all 3 PackKQNZ ac1 VLOOPV2_V310 to mod8==0.
    if constexpr (Split2 && PackKQNZ && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);

    __ubuf__ float* s_kqeff     = scratch;
    __ubuf__ float* s_kinv      = scratch + 2048u;
    __ubuf__ bf16*  kq_hi_out   = ((!PackKQNZ) && (kq_nz_dst != nullptr)) ? kq_nz_dst : reinterpret_cast<__ubuf__ bf16*>(scratch + 3072u);
    __ubuf__ bf16*  kq_lo_out   = ((!PackKQNZ) && (kq_nz_dst != nullptr)) ? (kq_nz_dst + 2048u) : reinterpret_cast<__ubuf__ bf16*>(scratch + 4096u);
    __ubuf__ float* am_pack_out = (am_dst_override != nullptr) ? am_dst_override : (scratch + 5120u);
    __ubuf__ float* g_out_ptr   = (replay_g_dst_override != nullptr) ? replay_g_dst_override : ub.replay_g_out;
    __ubuf__ float* b_out_ptr   = (beta_dst_override != nullptr) ? beta_dst_override : ub.beta_act;
    __ubuf__ float* s_A         = am_pack_out;
    __ubuf__ float* s_M         = am_pack_out + 64u;
    __ubuf__ float* s_beta_pack = am_pack_out + 128u;
    __ubuf__ float* s_norm      = scratch + 5376u;

#if CCE_MEGA_KDA_TU_ROLE != 2
    // Compute Q sum-of-squares (K sum-of-squares already in ub.sq_buf[16..31] from Conv(K)!)
    #pragma unroll 1
    for (uint32_t t = 0u; t < eff_s; ++t) {
        const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
        vector_float q_lo, q_hi, qsum;
        unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
        unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
        asc_reduce_sum(qsum, asc_fma(q_hi, q_hi, v_mul(q_lo, q_lo, m64), m64), m64);
        asc_storealign_1st(ub.sq_buf + t, qsum);
    }
#endif
    asc_mem_bar(VST_VLD);

    // Stage A: Batched Q/K norms + FuseBeta + 2-token Decay/VEXP/VDIV
    {
        vector_float norms;
        asc_loadalign(norms, ub.sq_buf, 0);

        vector_float one, sc_v, al_v, neg_ea, lb_v;
        asc_duplicate_scalar(one, 1.0f);
        asc_duplicate_scalar(sc_v, scale);
        asc_duplicate_scalar(al_v, a_log_val);
        asc_duplicate_scalar(lb_v, lower_bound);

        vector_int32_t lane;
        asc_arange(lane, 0);
        vector_bool is_q_lane = asc_lt_scalar(lane, 16, m64);
        vector_float num_vec = asc_select(sc_v, one, is_q_lane);

        vector_float neg_b, eb;
        {
            vector_int32_t elem_idx, word_idx;
            vector_bool valid_m = asc_lt_scalar(lane, static_cast<int32_t>(full_s), m64);
            vector_float zero_f;
            asc_duplicate_scalar(zero_f, 0.0f);
            vector_float lane_clamped = asc_select(reinterpret_cast<const vector_float&>(lane), zero_f, valid_m);
            vector_int32_t lane_c = reinterpret_cast<const vector_int32_t&>(lane_clamped);
            asc_shiftleft_scalar((vector_uint32_t&)elem_idx, (vector_uint32_t&)lane_c, 4, m64);
            asc_add_scalar(elem_idx, elem_idx, static_cast<int32_t>(head_in_16), m64);
            asc_shiftright_scalar((vector_uint32_t&)word_idx, (vector_uint32_t&)elem_idx, 1, m64);
            vector_float raw_w = asc_gather(
                reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ bf16*>(ub.io[io_slot].beta)),
                (vector_uint32_t&)word_idx, m64);
            vector_float raw_b;
            if ((head_in_16 & 1u) == 0u) {
                asc_shiftleft_scalar((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, 16, m64);
            } else {
                vector_uint32_t hi_mask;
                asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
                asc_and((vector_uint32_t&)raw_b, (vector_uint32_t&)raw_w, hi_mask, m64);
            }
            asc_neg(neg_b, raw_b, m64);
        }

        asc_add_scalar(norms, norms, QK_L2NORM_EPS, m64);
        asc_sqrt(norms, norms, m64);
        asc_exp(neg_ea, al_v, m64);
        asc_exp(eb, neg_b, m64);
        asc_neg(neg_ea, neg_ea, m64);
        asc_add_scalar(eb, eb, 1.0f, m64);
        asc_div(norms, num_vec, norms, m64);
        {
            vector_float b_act;
            asc_div(b_act, one, eb, m64);
            asc_storealign(b_out_ptr, b_act, m64);
            asc_storealign(s_beta_pack, b_act, m64);
        }
        asc_storealign(s_norm, norms, m64);

        vector_float dtb_lo, dtb_hi, G_lo, G_hi;
        asc_loadalign(dtb_lo, ub.io[io_slot].dt_bias, 0);
        asc_loadalign(dtb_hi, ub.io[io_slot].dt_bias, 64);
        asc_duplicate_scalar(G_lo, 0.0f);
        asc_duplicate_scalar(G_hi, 0.0f);
        asc_mem_bar(VST_VLD);

        uint32_t t = 0u;
        #pragma unroll 1
        for (; t + 1u < eff_s; t += 2u) {
            const int32_t t0_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t t1_off = t0_off + static_cast<int32_t>(HEAD_DIM);
            const int32_t q0_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            const int32_t q1_col = q0_col + static_cast<int32_t>(HEAD_DIM);

            vector_float d0_lo, d0_hi, d1_lo, d1_hi;
            unpack_bf16_64(d0_lo, ub.io[io_slot].decay, t0_off, m64);
            unpack_bf16_64(d0_hi, ub.io[io_slot].decay, t0_off + 64, m64);
            unpack_bf16_64(d1_lo, ub.io[io_slot].decay, t1_off, m64);
            unpack_bf16_64(d1_hi, ub.io[io_slot].decay, t1_off + 64, m64);
            asc_add(d0_lo, d0_lo, dtb_lo, m64); asc_add(d0_hi, d0_hi, dtb_hi, m64);
            asc_add(d1_lo, d1_lo, dtb_lo, m64); asc_add(d1_hi, d1_hi, dtb_hi, m64);
            asc_mul(d0_lo, d0_lo, neg_ea, m64); asc_mul(d0_hi, d0_hi, neg_ea, m64);
            asc_mul(d1_lo, d1_lo, neg_ea, m64); asc_mul(d1_hi, d1_hi, neg_ea, m64);

            vector_float e0_lo, e0_hi, e1_lo, e1_hi;
            asc_exp(e0_lo, d0_lo, m64); asc_exp(e0_hi, d0_hi, m64);
            asc_exp(e1_lo, d1_lo, m64); asc_exp(e1_hi, d1_hi, m64);

            vector_float q0_lo, q0_hi, k0_lo, k0_hi;
            unpack_bf16_64(q0_lo, ub.io[io_slot].q, t0_off, m64);
            unpack_bf16_64(q0_hi, ub.io[io_slot].q, t0_off + 64, m64);
            unpack_bf16_64(k0_lo, ub.io[io_slot].k, t0_off, m64);
            unpack_bf16_64(k0_hi, ub.io[io_slot].k, t0_off + 64, m64);
            vector_float qinv0 = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv0 = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q0_lo, q0_lo, qinv0, m64); asc_mul(q0_hi, q0_hi, qinv0, m64);
            asc_mul(k0_lo, k0_lo, kinv0, m64); asc_mul(k0_hi, k0_hi, kinv0, m64);
            {
                vector_float rd;
                asc_reduce_sum(rd, asc_fma(k0_hi, q0_hi, v_mul(k0_lo, q0_lo, m64), m64), m64);
                asc_storealign_1st(s_M + t * 8u + t, rd);
            }

            asc_add_scalar(e0_lo, e0_lo, 1.0f, m64); asc_add_scalar(e0_hi, e0_hi, 1.0f, m64);
            asc_add_scalar(e1_lo, e1_lo, 1.0f, m64); asc_add_scalar(e1_hi, e1_hi, 1.0f, m64);
            asc_div(e0_lo, lb_v, e0_lo, m64); asc_div(e0_hi, lb_v, e0_hi, m64);
            asc_div(e1_lo, lb_v, e1_lo, m64); asc_div(e1_hi, lb_v, e1_hi, m64);
            asc_storealign(g_out_ptr + t0_off,      e0_lo, m64);
            asc_storealign(g_out_ptr + t0_off + 64, e0_hi, m64);
            asc_storealign(g_out_ptr + t1_off,      e1_lo, m64);
            asc_storealign(g_out_ptr + t1_off + 64, e1_hi, m64);

            vector_float G0_lo, G0_hi, nG0_lo, nG0_hi;
            asc_add(G0_lo, G_lo, e0_lo, m64); asc_add(G0_hi, G_hi, e0_hi, m64);
            asc_add(G_lo, G0_lo, e1_lo, m64); asc_add(G_hi, G0_hi, e1_hi, m64);
            asc_neg(nG0_lo, G0_lo, m64); asc_neg(nG0_hi, G0_hi, m64);

            vector_float eG0_lo, eG0_hi, eG1_lo, eG1_hi, invG0_lo, invG0_hi;
            asc_exp(eG0_lo,   G0_lo,  m64); asc_exp(eG0_hi,   G0_hi,  m64);
            asc_exp(eG1_lo,   G_lo,   m64); asc_exp(eG1_hi,   G_hi,   m64);
            asc_exp(invG0_lo, nG0_lo, m64); asc_exp(invG0_hi, nG0_hi, m64);

            vector_float ke0_lo = v_mul(k0_lo, eG0_lo, m64);
            vector_float ke0_hi = v_mul(k0_hi, eG0_hi, m64);
            vector_float qe0_lo = v_mul(q0_lo, eG0_lo, m64);
            vector_float qe0_hi = v_mul(q0_hi, eG0_hi, m64);
            asc_storealign(s_kqeff + t0_off,      ke0_lo, m64);
            asc_storealign(s_kqeff + t0_off + 64, ke0_hi, m64);
            asc_storealign(s_kqeff + q0_col,      qe0_lo, m64);
            asc_storealign(s_kqeff + q0_col + 64, qe0_hi, m64);
            if constexpr (Split2) {
                if constexpr (IsFp16) {
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, t0_off, ke0_lo, ke0_hi, m64);
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, q0_col, qe0_lo, qe0_hi, m64);
                } else {
                    store_bf16_split2(kq_hi_out, kq_lo_out, t0_off, ke0_lo, ke0_hi, m64);
                    store_bf16_split2(kq_hi_out, kq_lo_out, q0_col, qe0_lo, qe0_hi, m64);
                }
            } else {
                if constexpr (IsFp16) {
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), t0_off, ke0_lo, ke0_hi, m64);
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), q0_col, qe0_lo, qe0_hi, m64);
                } else {
                    store_bf16_128(kq_hi_out, t0_off, ke0_lo, ke0_hi, m64);
                    store_bf16_128(kq_hi_out, q0_col, qe0_lo, qe0_hi, m64);
                }
            }
            asc_storealign(s_kinv + t0_off,      v_mul(k0_lo, invG0_lo, m64), m64);
            asc_storealign(s_kinv + t0_off + 64, v_mul(k0_hi, invG0_hi, m64), m64);

            vector_float q1_lo, q1_hi, k1_lo, k1_hi;
            unpack_bf16_64(q1_lo, ub.io[io_slot].q, t1_off, m64);
            unpack_bf16_64(q1_hi, ub.io[io_slot].q, t1_off + 64, m64);
            unpack_bf16_64(k1_lo, ub.io[io_slot].k, t1_off, m64);
            unpack_bf16_64(k1_hi, ub.io[io_slot].k, t1_off + 64, m64);
            vector_float qinv1 = asc_loadalign_brc_elem(s_norm + t + 1u);
            vector_float kinv1 = asc_loadalign_brc_elem(s_norm + 16u + t + 1u);
            asc_mul(q1_lo, q1_lo, qinv1, m64); asc_mul(q1_hi, q1_hi, qinv1, m64);
            asc_mul(k1_lo, k1_lo, kinv1, m64); asc_mul(k1_hi, k1_hi, kinv1, m64);
            {
                vector_float rd;
                asc_reduce_sum(rd, asc_fma(k1_hi, q1_hi, v_mul(k1_lo, q1_lo, m64), m64), m64);
                asc_storealign_1st(s_M + (t + 1u) * 8u + (t + 1u), rd);
            }
            vector_float ke1_lo = v_mul(k1_lo, eG1_lo, m64);
            vector_float ke1_hi = v_mul(k1_hi, eG1_hi, m64);
            vector_float qe1_lo = v_mul(q1_lo, eG1_lo, m64);
            vector_float qe1_hi = v_mul(q1_hi, eG1_hi, m64);
            asc_storealign(s_kqeff + t1_off,      ke1_lo, m64);
            asc_storealign(s_kqeff + t1_off + 64, ke1_hi, m64);
            asc_storealign(s_kqeff + q1_col,      qe1_lo, m64);
            asc_storealign(s_kqeff + q1_col + 64, qe1_hi, m64);
            if constexpr (Split2) {
                if constexpr (IsFp16) {
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, t1_off, ke1_lo, ke1_hi, m64);
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, q1_col, qe1_lo, qe1_hi, m64);
                } else {
                    store_bf16_split2(kq_hi_out, kq_lo_out, t1_off, ke1_lo, ke1_hi, m64);
                    store_bf16_split2(kq_hi_out, kq_lo_out, q1_col, qe1_lo, qe1_hi, m64);
                }
            } else {
                if constexpr (IsFp16) {
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), t1_off, ke1_lo, ke1_hi, m64);
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), q1_col, qe1_lo, qe1_hi, m64);
                } else {
                    store_bf16_128(kq_hi_out, t1_off, ke1_lo, ke1_hi, m64);
                    store_bf16_128(kq_hi_out, q1_col, qe1_lo, qe1_hi, m64);
                }
            }

            if (t + 2u < eff_s) {
                vector_float nG1_lo, nG1_hi, invG1_lo, invG1_hi;
                asc_neg(nG1_lo, G_lo, m64); asc_neg(nG1_hi, G_hi, m64);
                asc_exp(invG1_lo, nG1_lo, m64); asc_exp(invG1_hi, nG1_hi, m64);
                asc_storealign(s_kinv + t1_off,      v_mul(k1_lo, invG1_lo, m64), m64);
                asc_storealign(s_kinv + t1_off + 64, v_mul(k1_hi, invG1_hi, m64), m64);
            }
        }
        if (t < eff_s) {
            const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
            const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
            vector_float q_lo, q_hi, k_lo, k_hi;
            unpack_bf16_64(q_lo, ub.io[io_slot].q, t_off, m64);
            unpack_bf16_64(q_hi, ub.io[io_slot].q, t_off + 64, m64);
            unpack_bf16_64(k_lo, ub.io[io_slot].k, t_off, m64);
            unpack_bf16_64(k_hi, ub.io[io_slot].k, t_off + 64, m64);
            vector_float qinv = asc_loadalign_brc_elem(s_norm + t);
            vector_float kinv = asc_loadalign_brc_elem(s_norm + 16u + t);
            asc_mul(q_lo, q_lo, qinv, m64); asc_mul(q_hi, q_hi, qinv, m64);
            asc_mul(k_lo, k_lo, kinv, m64); asc_mul(k_hi, k_hi, kinv, m64);
            vector_float r_diag;
            asc_reduce_sum(r_diag, asc_fma(k_hi, q_hi, v_mul(k_lo, q_lo, m64), m64), m64);
            asc_storealign_1st(s_M + t * 8u + t, r_diag);

            vector_float d_lo, d_hi, e_lo, e_hi;
            unpack_bf16_64(d_lo, ub.io[io_slot].decay, t_off, m64);
            unpack_bf16_64(d_hi, ub.io[io_slot].decay, t_off + 64, m64);
            asc_add(d_lo, d_lo, dtb_lo, m64); asc_add(d_hi, d_hi, dtb_hi, m64);
            asc_mul(d_lo, d_lo, neg_ea, m64); asc_mul(d_hi, d_hi, neg_ea, m64);
            asc_exp(e_lo, d_lo, m64); asc_exp(e_hi, d_hi, m64);
            asc_add_scalar(e_lo, e_lo, 1.0f, m64); asc_add_scalar(e_hi, e_hi, 1.0f, m64);
            asc_div(e_lo, lb_v, e_lo, m64); asc_div(e_hi, lb_v, e_hi, m64);
            asc_storealign(g_out_ptr + t_off, e_lo, m64);
            asc_storealign(g_out_ptr + t_off + 64, e_hi, m64);
            asc_add(G_lo, G_lo, e_lo, m64); asc_add(G_hi, G_hi, e_hi, m64);
            vector_float eG_lo, eG_hi;
            asc_exp(eG_lo, G_lo, m64); asc_exp(eG_hi, G_hi, m64);
            vector_float ke_lo = v_mul(k_lo, eG_lo, m64);
            vector_float ke_hi = v_mul(k_hi, eG_hi, m64);
            vector_float qe_lo = v_mul(q_lo, eG_lo, m64);
            vector_float qe_hi = v_mul(q_hi, eG_hi, m64);
            asc_storealign(s_kqeff + t_off,      ke_lo, m64);
            asc_storealign(s_kqeff + t_off + 64, ke_hi, m64);
            asc_storealign(s_kqeff + q_col,      qe_lo, m64);
            asc_storealign(s_kqeff + q_col + 64, qe_hi, m64);
            if constexpr (Split2) {
                if constexpr (IsFp16) {
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, t_off, ke_lo, ke_hi, m64);
                    store_fp16_split2_128(kq_hi_out, kq_lo_out, q_col, qe_lo, qe_hi, m64);
                } else {
                    store_bf16_split2(kq_hi_out, kq_lo_out, t_off, ke_lo, ke_hi, m64);
                    store_bf16_split2(kq_hi_out, kq_lo_out, q_col, qe_lo, qe_hi, m64);
                }
            } else {
                if constexpr (IsFp16) {
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), t_off, ke_lo, ke_hi, m64);
                    store_fp16_128(reinterpret_cast<__ubuf__ half*>(kq_hi_out), q_col, qe_lo, qe_hi, m64);
                } else {
                    store_bf16_128(kq_hi_out, t_off, ke_lo, ke_hi, m64);
                    store_bf16_128(kq_hi_out, q_col, qe_lo, qe_hi, m64);
                }
            }
        }
    }
    asc_mem_bar(VST_VLD);

    // Zero rows [2*eff_s .. 15] of kq_hi_out (and kq_lo_out when Split2)
    const uint32_t n_cols = 2u * eff_s;
    if (n_cols < 16u) {
        vector_uint16_t z16;
        asc_duplicate_scalar(z16, static_cast<uint16_t>(0u));
        for (uint32_t c = n_cols; c < 16u; ++c) {
            asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(kq_hi_out + c * HEAD_DIM), z16, m16);
            if constexpr (Split2) {
                asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(kq_lo_out + c * HEAD_DIM), z16, m16);
            }
        }
    }
    if constexpr (PackKQNZ && Split2) {
        // Zero-MTE3-overhead in-UB FRACTAL_NZ [2, 8_kf, 16_m, 16_k] pack (32 gathers -> 1x 8KB aligned MTE3!)
        asc_mem_bar(VST_VLD);
        __ubuf__ float* hi_nd_f = reinterpret_cast<__ubuf__ float*>(kq_hi_out);
        __ubuf__ float* lo_nd_f = reinterpret_cast<__ubuf__ float*>(kq_lo_out);
        __ubuf__ float* hi_nz_f = reinterpret_cast<__ubuf__ float*>(kq_nz_dst);
        __ubuf__ float* lo_nz_f = reinterpret_cast<__ubuf__ float*>(kq_nz_dst + 2048u);
        vector_int32_t lane, r_lo, c_in, base_idx;
        asc_arange(lane, 0);
        asc_shiftright_scalar((vector_uint32_t&)r_lo, (vector_uint32_t&)lane, 3u, m64);
        asc_shiftleft_scalar((vector_uint32_t&)r_lo, (vector_uint32_t&)r_lo, 6u, m64);
        vector_uint32_t mask7;
        asc_duplicate_scalar(mask7, 7u);
        asc_and((vector_uint32_t&)c_in, (vector_uint32_t&)lane, mask7, m64);
        asc_add(base_idx, r_lo, c_in, m64);
        #pragma unroll
        for (uint32_t kf = 0u; kf < 8u; ++kf) {
            vector_int32_t idx;
            asc_add_scalar(idx, base_idx, static_cast<int32_t>(kf * 8u), m64);
            vector_float vh0 = asc_gather(hi_nd_f,        (vector_uint32_t&)idx, m64);
            vector_float vh1 = asc_gather(hi_nd_f + 512u, (vector_uint32_t&)idx, m64);
            vector_float vl0 = asc_gather(lo_nd_f,        (vector_uint32_t&)idx, m64);
            vector_float vl1 = asc_gather(lo_nd_f + 512u, (vector_uint32_t&)idx, m64);
            asc_storealign(hi_nz_f + kf * 128u,       vh0, m64);
            asc_storealign(hi_nz_f + kf * 128u + 64u, vh1, m64);
            asc_storealign(lo_nz_f + kf * 128u,       vl0, m64);
            asc_storealign(lo_nz_f + kf * 128u + 64u, vl1, m64);
        }
    }

#if CCE_MEGA_KDA_TU_ROLE == 2
    if constexpr (Split2 && !PackKQNZ && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
    // Stage C1: A[t,j] & M[t,j]
    for (uint32_t t = 0u; t < eff_s; ++t) {
        const int32_t t_off = static_cast<int32_t>(t * HEAD_DIM);
        const int32_t q_col = static_cast<int32_t>((eff_s + t) * HEAD_DIM);
        vector_float kt_lo, kt_hi, qt_lo, qt_hi;
        asc_loadalign(kt_lo, s_kqeff, t_off);
        asc_loadalign(kt_hi, s_kqeff, t_off + 64);
        asc_loadalign(qt_lo, s_kqeff, q_col);
        asc_loadalign(qt_hi, s_kqeff, q_col + 64);
        for (uint32_t j = 0u; j < t; ++j) {
            const int32_t j_off = static_cast<int32_t>(j * HEAD_DIM);
            vector_float kj_lo, kj_hi, ra, rm;
            asc_loadalign(kj_lo, s_kinv, j_off);
            asc_loadalign(kj_hi, s_kinv, j_off + 64);
            asc_reduce_sum(ra, asc_fma(kj_hi, kt_hi, v_mul(kj_lo, kt_lo, m64), m64), m64);
            asc_reduce_sum(rm, asc_fma(kj_hi, qt_hi, v_mul(kj_lo, qt_lo, m64), m64), m64);
            asc_storealign_1st(s_A + t * 8u + j, ra);
            asc_storealign_1st(s_M + t * 8u + j, rm);
        }
    }
    asc_mem_bar(VST_VLD);
#if CCE_MEGA_KDA_TU_ROLE == 2
    if constexpr (Split2 && !PackKQNZ && !IsFp16) {
        asm volatile("snop\n");
    }
#if defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
    if constexpr (Split2 && PackKQNZ && !IsFp16) {
        asm volatile("snop\n");
    }
#endif
    if constexpr (Split2 && !PackKQNZ && IsFp16) {
        if (__builtin_expect(eff_s == 0xFFFFu, 0)) {
#if defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 1) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
            // Restores exact v6.5-RC1 mod-4K offsets [08c..be0) for a56_*_vf<6> (0 mod 8, -1072 B vs 292).
            asm volatile(".rept 24\n\tsnop\n\t.endr\n");
#elif defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
            asm volatile(".rept 224\n\tsnop\n\t.endr\n");
#else
            asm volatile(".rept 292\n\tsnop\n\t.endr\n");
#endif
        }
    }
#endif
}

template <bool Split2 = true, bool PackKQNZ = false>
__aicore__ inline void rec_chunk_stage_ac1_v17_vf(
    __ubuf__ float* scratch,
    __ubuf__ RecurrentUBPlan& ub,
    uint32_t io_slot,
    uint32_t eff_s,
    uint32_t full_s,
    float a_log_val,
    float scale,
    float lower_bound,
    uint32_t head_in_16,
    __ubuf__ bf16* kq_nz_dst = nullptr,
    __ubuf__ float* am_dst_override = nullptr,
    __ubuf__ float* replay_g_dst_override = nullptr,
    __ubuf__ float* beta_dst_override = nullptr,
    bool is_fp16 = false
) {
    if (__builtin_expect(is_fp16, 0)) {
        rec_chunk_stage_ac1_v17_vf_impl<Split2, PackKQNZ, true>(
            scratch, ub, io_slot, eff_s, full_s, a_log_val, scale, lower_bound,
            head_in_16, kq_nz_dst, am_dst_override, replay_g_dst_override, beta_dst_override);
    } else {
        rec_chunk_stage_ac1_v17_vf_impl<Split2, PackKQNZ, false>(
            scratch, ub, io_slot, eff_s, full_s, a_log_val, scale, lower_bound,
            head_in_16, kq_nz_dst, am_dst_override, replay_g_dst_override, beta_dst_override);
    }
}

// =============================================================================
// v6.3 V17 Driver 3: Stage C2 reading L2-hot UW + 768B AM + rawv_gm (ZERO duplicate v!) + Gate
// =============================================================================
template <bool HasExtGate>
__aicore__ inline void aiv_issue_v17_stage_cd_prefetch(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    uint32_t slot,
    __gm__ const bf16* ws_gate,
    __gm__ const bf16* ws_v_fallback,
    __gm__ const float* ws_ch0_uw_panel,
    __gm__ const uint8_t* ws_ch0_am_panel,
    uint32_t b_l,
    uint32_t h_l,
    uint32_t panel_h0,
    uint32_t panel_n,
    const RecBMeta& bm
) {
    const bool valid = (bm.eff_s > 0u) && is_valid_slot(bm.ssm_slot, p.pad_slot_id);
    if (!valid) return;
    const uint32_t S = p.S;
    const uint32_t L = p.replayssm_cache_len;
    const uint32_t uw_stride_elems = 2u * S * HEAD_DIM;
    constexpr uint32_t V17_AM_STRIDE = 1024u;
    constexpr uint32_t V17_AM_BYTES  = 768u;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    const uint64_t ws_stride_bytes = static_cast<uint64_t>(p.P) * sizeof(bf16);
    const uint32_t item_idx = b_l * panel_n + (h_l - panel_h0);
    __ubuf__ float* s_uw_ub = &ub.state_buf[slot][0];
    __ubuf__ uint8_t* am_ub = reinterpret_cast<__ubuf__ uint8_t*>(&ub.state_buf[slot][0] + 2048u);
    __ubuf__ bf16* v_dst_ub = reinterpret_cast<__ubuf__ bf16*>(&ub.state_buf[slot][0] + 2048u + 192u);

    cubeh0::aiv_load_cubeh0_uw(
        s_uw_ub,
        ws_ch0_uw_panel + static_cast<uint64_t>(item_idx) * uw_stride_elems,
        2u * bm.eff_s,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);

    asc_copy_gm2ub_align(
        am_ub,
        const_cast<__gm__ uint8_t*>(ws_ch0_am_panel + static_cast<uint64_t>(item_idx) * V17_AM_STRIDE),
        1u, V17_AM_BYTES, 0u, 0u, false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, V17_AM_BYTES, V17_AM_BYTES);

    const uint32_t v_bytes = bm.eff_s * ROW_BYTES;
    if (is_valid_slot(bm.ring_slot, p.pad_slot_id)) {
        __gm__ const bf16* rawv_gm = to_gm_ptr<const bf16>(p.replayssm_rawv);
        const uint64_t rawv_base =
            static_cast<uint64_t>(bm.ring_slot) * p.stride_rawv_slot +
            static_cast<uint64_t>(h_l) * L * HEAD_DIM;
        asc_copy_gm2ub_align(
            v_dst_ub, const_cast<__gm__ bf16*>(rawv_gm + rawv_base),
            1u, v_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, v_bytes, v_bytes);
    } else {
        const uint64_t v_off = (static_cast<uint64_t>(b_l) * p.N + h_l) * S * HEAD_DIM;
        asc_copy_gm2ub_align(
            v_dst_ub, const_cast<__gm__ bf16*>(ws_v_fallback + v_off),
            1u, v_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, v_bytes, v_bytes);
    }

    __gm__ const bf16* gate_src = nullptr;
    uint64_t gate_stride_bytes = ws_stride_bytes;
    if constexpr (HasExtGate) {
        gate_src = to_gm_ptr<const bf16>(p.ext_output_gate) +
                   static_cast<uint64_t>(b_l) * S * p.stride_ext_gate_row +
                   static_cast<uint64_t>(h_l) * HEAD_DIM;
        gate_stride_bytes = p.stride_ext_gate_row * sizeof(bf16);
    } else {
        gate_src = ws_gate + static_cast<uint64_t>(b_l) * S * p.P + static_cast<uint64_t>(h_l) * HEAD_DIM;
    }
    constexpr asc_load_l2_cache_mode gate_l2 =
        HasExtGate ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    asc_copy_gm2ub_align(
        ub.io[slot].gate, const_cast<__gm__ bf16*>(gate_src),
        S, ROW_BYTES, 0u, 0u, false, gate_l2, gate_stride_bytes, ROW_BYTES);
}

#if CCE_MEGA_KDA_TU_ROLE == 2
// Surgical Stage C 288 B Scale-Burst helpers (N=12, S=6, b_count=64, num_aiv=64 -> 1 seq/AIV!):
//   Replaces 72 x 4B strided RMW ws_yg_scale MTE3 commands per AIV with ONE contiguous 288 B MTE3 burst!
static __simd_vf__ void stagec_stash_yg_scale_256b_vf(
    __ubuf__ uint32_t* dst_h64_u32,
    __ubuf__ const uint32_t* src_sc32b_u32
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    asc_mem_bar(VST_VLD);
    vector_uint32_t v;
    asc_loadalign(v, const_cast<__ubuf__ uint32_t*>(src_sc32b_u32), 0);
    asc_storealign(dst_h64_u32, v, m64);
}

static __simd_vf__ void stagec_pack_yg_scale_12x6_vf(
    __ubuf__ uint32_t* dst_288b_u32,
    __ubuf__ const uint32_t* src_12x64_u32
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m8  = asc_create_mask_b32(PAT_VL8);
    asc_mem_bar(VST_VLD);
    // Lanes 0..63 -> t = (i * 43) >> 9 (exact for i in [0..63]), h = i - t * 12, idx = (h << 6) + (t << 3)
    vector_int32_t i_s, i32, i8, i2, p40, p3, p43, t_s, t8, t4, t12, h_s, h64, t_off, idx0;
    asc_arange(i_s, 0);
    asc_shiftleft_scalar((vector_uint32_t&)i32, (vector_uint32_t&)i_s, 5, m64);
    asc_shiftleft_scalar((vector_uint32_t&)i8,  (vector_uint32_t&)i_s, 3, m64);
    asc_shiftleft_scalar((vector_uint32_t&)i2,  (vector_uint32_t&)i_s, 1, m64);
    asc_add(p40, i32, i8,  m64);
    asc_add(p3,  i2,  i_s, m64);
    asc_add(p43, p40, p3,  m64);
    asc_shiftright_scalar((vector_uint32_t&)t_s, (vector_uint32_t&)p43, 9, m64);
    asc_shiftleft_scalar((vector_uint32_t&)t8, (vector_uint32_t&)t_s, 3, m64);
    asc_shiftleft_scalar((vector_uint32_t&)t4, (vector_uint32_t&)t_s, 2, m64);
    asc_add(t12, t8, t4, m64);
    asc_sub(h_s, i_s, t12, m64);
    asc_shiftleft_scalar((vector_uint32_t&)h64,   (vector_uint32_t&)h_s, 6, m64);
    asc_shiftleft_scalar((vector_uint32_t&)t_off, (vector_uint32_t&)t_s, 3, m64);
    asc_add(idx0, h64, t_off, m64);
    vector_float v0 = asc_gather(
        reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ uint32_t*>(src_12x64_u32)),
        (vector_uint32_t&)idx0, m64);
    asc_storealign(reinterpret_cast<__ubuf__ float*>(dst_288b_u32), v0, m64);

    // Lanes 0..7 (out 64..71 -> t=5, h=4..11): idx1 = (j << 6) + (4*64 + 5*8) = (j << 6) + 296
    vector_int32_t idx1;
    asc_shiftleft_scalar((vector_uint32_t&)idx1, (vector_uint32_t&)i_s, 6, m8);
    asc_add_scalar(idx1, idx1, 296, m8);
    vector_float v1 = asc_gather(
        reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ uint32_t*>(src_12x64_u32)),
        (vector_uint32_t&)idx1, m8);
    asc_storealign(reinterpret_cast<__ubuf__ float*>(dst_288b_u32 + 64u), v1, m8);
}

// 5-insn Stage C Scale-Burst packer for M-Split b_count=32 (64 AIVs -> 2 AIVs/seq, 6 heads/AIV):
//   Packs [ii=0..5, t=0..5] -> 6 rows x 32 B stride (valid 24 B/row) for ONE 2D MTE3 burst (6x24B, dst_stride=48B)!
static __simd_vf__ void stagec_pack_yg_scale_6x6_s32_vf(
    __ubuf__ uint32_t* dst_6x8_u32,
    __ubuf__ const uint32_t* src_6x64_u32
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    asc_mem_bar(VST_VLD);
    vector_int32_t k_s, t_s, ii_s, ii64, t8, idx;
    asc_arange(k_s, 0);
    asc_shiftright_scalar((vector_uint32_t&)t_s, (vector_uint32_t&)k_s, 3, m64);
    asc_shiftleft_scalar((vector_uint32_t&)t8,   (vector_uint32_t&)t_s, 3, m64);
    asc_sub(ii_s, k_s, t8, m64);
    asc_shiftleft_scalar((vector_uint32_t&)ii64, (vector_uint32_t&)ii_s, 6, m64);
    asc_add(idx, ii64, t8, m64);
    vector_float v0 = asc_gather(
        reinterpret_cast<__ubuf__ float*>(const_cast<__ubuf__ uint32_t*>(src_6x64_u32)),
        (vector_uint32_t&)idx, m64);
    asc_storealign(reinterpret_cast<__ubuf__ float*>(dst_6x8_u32), v0, m64);
}
#endif

template <bool HasExtGate, bool YgOutNZ, bool YgOutMXFP8, bool ShortEffS = false>
static __aicore__ __attribute__((noinline)) void aiv_run_v17_stage_cd_replay_impl(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const bf16* ws_gate,
    __gm__ const bf16* ws_v_fallback,
    __gm__ const float* ws_ch0_uw_panel,
    __gm__ const uint8_t* ws_ch0_am_panel,
    __gm__ fp8* ws_yg_fp8_out,
    __gm__ uint8_t* ws_yg_scale_out,
    uint32_t b_count,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv,
    uint32_t h_sub_start = 0u,
    uint32_t h_sub_end = 0u
) {
    const uint32_t hs = (h_sub_end > h_sub_start) ? h_sub_start : panel_h0;
    const uint32_t he = (h_sub_end > h_sub_start) ? h_sub_end   : (panel_h0 + panel_n);
    const uint32_t item_start = hs * b_count;
    const uint32_t item_end   = he * b_count;
    const uint32_t rem0 = item_start % num_aiv;
    const uint32_t delta = (aiv_id >= rem0) ? (aiv_id - rem0) : (num_aiv + aiv_id - rem0);
    const uint32_t first_item = item_start + delta;
    if (first_item >= item_end) return;

    const uint32_t my_count = (item_end - 1u - first_item) / num_aiv + 1u;
    const uint32_t S = p.S;
#if CCE_MEGA_KDA_TU_ROLE == 2
    const bool burst_sc = (!YgOutNZ) && YgOutMXFP8 && (b_count == 64u) && (num_aiv == 64u) &&
                          (panel_n == 12u) && (panel_h0 == 0u) && (h_sub_end == h_sub_start) &&
                          (S == 6u) && (p.P == 1536u);
    const bool burst_sc_b32 = (!YgOutNZ) && YgOutMXFP8 && (b_count == 32u) && (num_aiv == 64u) &&
                              (panel_n == 12u) && (panel_h0 == 0u) && (h_sub_end == h_sub_start) &&
                              (S == 6u) && (p.P == 1536u);
    __ubuf__ uint32_t* sc_stage_u32 = reinterpret_cast<__ubuf__ uint32_t*>(&ub.state_buf[2][0]);
    __ubuf__ uint32_t* sc_out_u32   = sc_stage_u32 + 768u;
#endif

    bool y_mte3_busy[2] = {false, false};
    RecBMeta bm_cache{};
    bm_cache.b_abs = 0xFFFFFFFFu;
    uint32_t b_cur = 0u, h_cur = 0u;
#if CCE_MEGA_KDA_TU_ROLE == 2
    if (burst_sc_b32) {
        b_cur = aiv_id & 31u;
        h_cur = (aiv_id >> 5) * 6u;
    } else
#endif
    {
        decode_rec_item(first_item, b_count, p.N, true, b_cur, h_cur);
    }
    refresh_rec_b_meta(bm_cache, p, b_cur, false);
    aiv_issue_v17_stage_cd_prefetch<HasExtGate>(
        ub, p, 0u, ws_gate, ws_v_fallback, ws_ch0_uw_panel, ws_ch0_am_panel, b_cur, h_cur, panel_h0, panel_n, bm_cache);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t slot = ii & 1u;
        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        if (y_mte3_busy[slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + slot);
            y_mte3_busy[slot] = false;
        }
        uint32_t b_nxt = 0u, h_nxt = 0u;
        const bool has_next = (ii + 1u < my_count);
        if (has_next) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (burst_sc_b32) {
                b_nxt = b_cur;
                h_nxt = h_cur + 1u;
            } else
#endif
            {
                decode_rec_item(first_item + (ii + 1u) * num_aiv, b_count, p.N, true, b_nxt, h_nxt);
            }
        }

        refresh_rec_b_meta(bm_cache, p, b_cur, false);
        const uint32_t eff_s = bm_cache.eff_s;
        const bool valid_ssm = (eff_s > 0u) && is_valid_slot(bm_cache.ssm_slot, p.pad_slot_id);

        if (has_next) {
            const uint32_t nxt = slot ^ 1u;
            pipe_sync<PIPE_V, PIPE_MTE2>(nxt);
            refresh_rec_b_meta(bm_cache, p, b_nxt, false);
            aiv_issue_v17_stage_cd_prefetch<HasExtGate>(
                ub, p, nxt, ws_gate, ws_v_fallback, ws_ch0_uw_panel, ws_ch0_am_panel, b_nxt, h_nxt, panel_h0, panel_n, bm_cache);
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt);
        }

        if (valid_ssm) {
            rec_chunk_stage_c2_ch0_vf<YgOutMXFP8, ShortEffS>(
                &ub.state_buf[slot][0],
                &ub.state_buf[slot][0] + 2048u,
                &ub.state_buf[slot][0] + 3072u,
                ub, slot, slot, eff_s, S, p.rms_norm_eps, p.mx_quant_scale_alg,
                p.rec_state_is_bf16 == 2u);
        } else {
            conv1d_zero_seq_vf(ub.y_gated[slot], S);
            if constexpr (YgOutMXFP8) {
                aiv_quant_ygated_inplace(ub, slot, S, p.mx_quant_scale_alg);
            }
        }

#if CCE_MEGA_KDA_TU_ROLE == 2
        if (burst_sc || burst_sc_b32) {
            __ubuf__ const uint32_t* sc_src_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(
                reinterpret_cast<__ubuf__ uint8_t*>(ub.y_gated[slot]) + 2048u);
            stagec_stash_yg_scale_256b_vf(sc_stage_u32 + (burst_sc ? h_cur : ii) * 64u, sc_src_u32);
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
            const uint64_t fp8_off =
                static_cast<uint64_t>(b_cur) * S * p.P + static_cast<uint64_t>(h_cur) * HEAD_DIM;
            asc_copy_ub2gm_align(
                ws_yg_fp8_out + fp8_off,
                reinterpret_cast<__ubuf__ fp8*>(ub.y_gated[slot]),
                S, HEAD_DIM,
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                static_cast<uint64_t>(p.P), HEAD_DIM);
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
            y_mte3_busy[slot] = true;
        } else
#endif
        {
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
            if constexpr (YgOutMXFP8) {
                aiv_store_ygated_mxfp8_to_ws<YgOutNZ>(
                    ws_yg_fp8_out, ws_yg_scale_out,
                    ub.y_gated[slot], b_cur, h_cur, b_count, S, p.P);
            }
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
            y_mte3_busy[slot] = true;
        }

        b_cur = b_nxt;
        h_cur = h_nxt;
    }

#if CCE_MEGA_KDA_TU_ROLE == 2
    if (burst_sc) {
        stagec_pack_yg_scale_12x6_vf(sc_out_u32, sc_stage_u32);
        pipe_sync<PIPE_V, PIPE_MTE3>(6u);
        asc_copy_ub2gm_align(
            ws_yg_scale_out + static_cast<uint64_t>(aiv_id) * 288ull,
            reinterpret_cast<__ubuf__ uint8_t*>(sc_out_u32),
            1u, 288u,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            288ull, 288ull);
    } else if (burst_sc_b32) {
        stagec_pack_yg_scale_6x6_s32_vf(sc_out_u32, sc_stage_u32);
        pipe_sync<PIPE_V, PIPE_MTE3>(6u);
        const uint64_t sc_off = static_cast<uint64_t>(aiv_id & 31u) * 288ull + static_cast<uint64_t>(aiv_id >> 5) * 24ull;
        asc_copy_ub2gm_align(
            ws_yg_scale_out + sc_off,
            reinterpret_cast<__ubuf__ uint8_t*>(sc_out_u32),
            6u, 24u,
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            48ull, 32ull);
    }
#endif

    if (y_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (y_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

template <bool HasExtGate, bool YgOutNZ, bool YgOutMXFP8>
__aicore__ inline void aiv_run_v17_stage_cd_replay(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const bf16* ws_gate,
    __gm__ const bf16* ws_v_fallback,
    __gm__ const float* ws_ch0_uw_panel,
    __gm__ const uint8_t* ws_ch0_am_panel,
    __gm__ fp8* ws_yg_fp8_out,
    __gm__ uint8_t* ws_yg_scale_out,
    uint32_t b_count,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv
#if CCE_MEGA_KDA_TU_ROLE == 2
    , uint32_t h_sub_start = 0u,
    uint32_t h_sub_end = 0u
#endif
) {
    if constexpr (YgOutMXFP8) {
        if (__builtin_expect((p.S < 2u) || (p.S > 5u), 1)) {
            aiv_run_v17_stage_cd_replay_impl<HasExtGate, YgOutNZ, YgOutMXFP8, false>(
                ub, p, ws_gate, ws_v_fallback, ws_ch0_uw_panel, ws_ch0_am_panel,
                ws_yg_fp8_out, ws_yg_scale_out, b_count, panel_h0, panel_n, aiv_id, num_aiv
#if CCE_MEGA_KDA_TU_ROLE == 2
                , h_sub_start, h_sub_end
#endif
            );
            return;
        }
        aiv_run_v17_stage_cd_replay_impl<HasExtGate, YgOutNZ, YgOutMXFP8, true>(
            ub, p, ws_gate, ws_v_fallback, ws_ch0_uw_panel, ws_ch0_am_panel,
            ws_yg_fp8_out, ws_yg_scale_out, b_count, panel_h0, panel_n, aiv_id, num_aiv
#if CCE_MEGA_KDA_TU_ROLE == 2
            , h_sub_start, h_sub_end
#endif
        );
        return;
    }
    aiv_run_v17_stage_cd_replay_impl<HasExtGate, YgOutNZ, YgOutMXFP8, false>(
        ub, p, ws_gate, ws_v_fallback, ws_ch0_uw_panel, ws_ch0_am_panel,
        ws_yg_fp8_out, ws_yg_scale_out, b_count, panel_h0, panel_n, aiv_id, num_aiv
#if CCE_MEGA_KDA_TU_ROLE == 2
        , h_sub_start, h_sub_end
#endif
    );
}

#if CCE_MEGA_KDA_TU_ROLE == 2
static __aicore__ __attribute__((noinline)) void aiv_ch0_stage_a_conv_f16_cold(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ bf16* conv_state_bf16_gm,
    __ubuf__ uint8_t* cur_u8,
    uint32_t slot,
    uint32_t eff_s,
    uint32_t h_cur,
    int32_t conv_slot,
    uint64_t conv_row_stride_bytes,
    bool valid_ssm
) {
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    if (valid_ssm) {
        const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
            conv1d_silu_3br_bf16in_vf<true, true, true>(
                ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                cur_u8, eff_s, false, ub.sq_buf);
        } else {
            if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                        cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                }
            }
            conv1d_silu_3br_bf16in_vf<false, true, true>(
                ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                cur_u8, eff_s, conv_w_f32, ub.sq_buf);
        }
    } else {
        conv_f16_pack_wb_3br_vf(cur_u8, eff_s);
    }
    pipe_sync<PIPE_V, PIPE_MTE3>(slot);
    #pragma unroll
    for (uint32_t br = 0u; br < 3u; ++br) {
        __ubuf__ bf16* hist_wb =
            reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
        const uint64_t conv_ch_off =
            (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
        const uint64_t st_wb_elem =
            static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
        asc_copy_ub2gm_align(
            conv_state_bf16_gm + st_wb_elem,
            hist_wb + HEAD_DIM,
            eff_s + 2u, ROW_BYTES,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            conv_row_stride_bytes, ROW_BYTES);
    }
    pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
}
#endif

// =============================================================================
// v6.3 V18 Fused-3-Branch Conv1D + Ozaki-2 2-BF16 Split Stage A+C1 + Lean 768B AM
//   - Single-pass Fused 3-Branch Conv1D (v_m2 ~ 28 us, NO split-branch Conv bloat!)
//   - Always Ozaki-2 2-BF16 Split (KQ_hi + KQ_lo contiguous 8 KB -> <6e-4 FP32 Golden!)
//   - Lean 768 B AM (1024 B stride; v read directly from L2-hot rawv_gm in StageCD!)
// =============================================================================
template <bool HasExtGate, bool PackKQNZ = false>
static __aicore__ __attribute__((noinline)) void aiv_run_cubeh0_stage_a_split2_fused(
    __ubuf__ RecurrentUBPlan& ub,
    const MegaKdaParams& p,
    __gm__ const bf16* ws_decay,
    __gm__ const bf16* ws_beta,
    __gm__ const bf16* raw_panel_bf16_gm,
    __gm__ bf16* ws_v_fallback,
    __gm__ bf16* ws_ch0_kq_panel,
    __gm__ uint8_t* ws_ch0_am_panel,
    uint32_t b_count,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t aiv_id,
    uint32_t num_aiv,
    uint32_t h_sub_start = 0u,
    uint32_t h_sub_end = 0u
#if CCE_MEGA_KDA_TU_ROLE == 2
    , bool ring_wr_na = false
#endif
) {
    const uint32_t hs = (h_sub_end > h_sub_start) ? h_sub_start : panel_h0;
    const uint32_t he = (h_sub_end > h_sub_start) ? h_sub_end   : (panel_h0 + panel_n);
    const uint32_t item_start = hs * b_count;
    const uint32_t item_end   = he * b_count;
    const uint32_t rem0 = item_start % num_aiv;
    const uint32_t delta = (aiv_id >= rem0) ? (aiv_id - rem0) : (num_aiv + aiv_id - rem0);
    const uint32_t first_item = item_start + delta;
    if (first_item >= item_end) return;

    const uint32_t my_count = (item_end - 1u - first_item) / num_aiv + 1u;
    const uint32_t S = p.S;
    const uint32_t L = p.replayssm_cache_len;
    constexpr uint32_t V17_AM_STRIDE = 1024u;
    constexpr uint32_t V17_AM_BYTES  = 768u;
    constexpr uint32_t ROW_BYTES = HEAD_DIM * sizeof(bf16);
    constexpr uint32_t G_ROW_BYTES = HEAD_DIM * sizeof(float);

    __gm__ bf16*  conv_state_bf16_gm = to_gm_ptr<bf16>(p.conv_state);
    const uint64_t conv_row_elems = static_cast<uint64_t>(3u * p.conv_state_n_total) * HEAD_DIM;
    const uint64_t conv_row_stride_bytes = conv_row_elems * sizeof(bf16);
    __gm__ bf16*  rawv_gm = to_gm_ptr<bf16>(p.replayssm_rawv);
    __gm__ bf16*  rawk_gm = to_gm_ptr<bf16>(p.replayssm_rawk);
    __gm__ float* gk_gm   = to_gm_ptr<float>(p.replayssm_g);
    __gm__ float* beta_gm = to_gm_ptr<float>(p.replayssm_beta);
#if CCE_MEGA_KDA_TU_ROLE == 2
    const asc_store_l2_cache_mode conv_wr_l2 =
        (p.N == 12u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                     : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const asc_store_l2_cache_mode ring_wr_l2 =
        ((p.N == 12u) || ring_wr_na) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                                     : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
#endif

    // Decoupled ub.state_buf[2] (64 KB) ping-pong for KQ2_NZ & AM -> ZERO MTE3<->MTE2 stall on ub.state_buf[0/1]!
    __ubuf__ float*   prep_scratch = &ub.state_buf[2][0];
    __ubuf__ uint8_t* out_u8       = reinterpret_cast<__ubuf__ uint8_t*>(prep_scratch);
    __ubuf__ bf16*    kq2_ub[2]    = { reinterpret_cast<__ubuf__ bf16*>(out_u8 + 24576u),
                                       reinterpret_cast<__ubuf__ bf16*>(out_u8 + 40960u) };
    __ubuf__ float*   am_ub[2]     = { reinterpret_cast<__ubuf__ float*>(out_u8 + 32768u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 49152u) };
    // V57: Double-buffer replay_g_out (2x4KB) & beta_act (2x256B) in empty gaps of ub.state_buf[2] (+33792/+50176)!
    __ubuf__ float*   rg_ub[2]     = { reinterpret_cast<__ubuf__ float*>(out_u8 + 33792u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 50176u) };
    __ubuf__ float*   rb_ub[2]     = { reinterpret_cast<__ubuf__ float*>(out_u8 + 37888u),
                                       reinterpret_cast<__ubuf__ float*>(out_u8 + 54272u) };

    bool conv_mte3_busy[2]   = {false, false};
    bool out_mte3_busy[2]    = {false, false};
    bool replay_mte3_busy[2] = {false, false};

    RecBMeta bm_cache{};
    bm_cache.b_abs = 0xFFFFFFFFu;
    uint32_t b_cur = 0u, h_cur = 0u;
    decode_rec_item(first_item, b_count, p.N, true, b_cur, h_cur);
    refresh_rec_b_meta(bm_cache, p, b_cur, true);
    aiv_issue_ch0_stage_a_prefetch_replay<true>(
        ub, p, 0u, ws_decay, ws_beta, b_cur, h_cur, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n);
    pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
    pipe_arrive<PIPE_MTE2, PIPE_MTE3>(0u);

    for (uint32_t ii = 0u; ii < my_count; ++ii) {
        const uint32_t slot = ii & 1u;
        const uint32_t nxt  = slot ^ 1u;
        pipe_wait<PIPE_MTE2, PIPE_V>(slot);
        pipe_wait<PIPE_MTE2, PIPE_MTE3>(slot);

        RecBMeta cur_bm = bm_cache;
        if (cur_bm.b_abs != b_cur) {
            refresh_rec_b_meta(cur_bm, p, b_cur, true);
        }

        uint32_t b_nxt = 0u, h_nxt = 0u;
        const bool has_next = (ii + 1u < my_count);
        if (has_next) {
            decode_rec_item(first_item + (ii + 1u) * num_aiv, b_count, p.N, true, b_nxt, h_nxt);
            if (conv_mte3_busy[nxt]) {
                pipe_wait<PIPE_MTE3, PIPE_MTE2>(nxt);
                conv_mte3_busy[nxt] = false;
            }
            pipe_sync<PIPE_V, PIPE_MTE2>(nxt);
            refresh_rec_b_meta(bm_cache, p, b_nxt, true);
#if CCE_MEGA_KDA_TU_ROLE == 2
            const bool hoist_beta = (b_count == num_aiv) && (p.N_pad == FRACTAL_W) && (ii >= 1u);
            aiv_issue_ch0_stage_a_prefetch_replay<true>(
                ub, p, nxt, ws_decay, ws_beta, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n, hoist_beta);
#else
            aiv_issue_ch0_stage_a_prefetch_replay<true>(
                ub, p, nxt, ws_decay, ws_beta, b_nxt, h_nxt, bm_cache, raw_panel_bf16_gm, panel_h0, panel_n);
#endif
            pipe_arrive<PIPE_MTE2, PIPE_V>(nxt);
            pipe_arrive<PIPE_MTE2, PIPE_MTE3>(nxt);
        }

        if (out_mte3_busy[slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(4u + slot);
            out_mte3_busy[slot] = false;
        }
        if (replay_mte3_busy[slot]) {
            pipe_wait<PIPE_MTE3, PIPE_V>(6u + slot);
            replay_mte3_busy[slot] = false;
        }

        const uint32_t eff_s = cur_bm.eff_s;
        const int32_t ssm_slot = cur_bm.ssm_slot;
        const int32_t ring_slot = cur_bm.ring_slot;
        const int32_t conv_slot = cur_bm.conv_slot;
        const bool valid_ssm = (eff_s > 0u) && is_valid_slot(ssm_slot, p.pad_slot_id);
        const bool valid_ring = valid_ssm && is_valid_slot(ring_slot, p.pad_slot_id);
        const bool valid_conv = is_valid_slot(conv_slot, p.pad_slot_id) && (eff_s > 0u);

        __ubuf__ uint8_t* cur_u8 = reinterpret_cast<__ubuf__ uint8_t*>(&ub.state_buf[slot][0]);
        const bool conv_f16 = (p.conv_state_is_fp32 == 2u);
        const bool rec_f16  = (p.rec_state_is_bf16 == 2u);

        if (valid_conv) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (__builtin_expect(conv_f16, 0)) {
                aiv_ch0_stage_a_conv_f16_cold(
                    ub, p, conv_state_bf16_gm, cur_u8, slot, eff_s, h_cur,
                    conv_slot, conv_row_stride_bytes, valid_ssm);
                conv_mte3_busy[slot] = true;
            } else {
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    __ubuf__ bf16* hist_wb =
                        reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                    const uint64_t conv_ch_off =
                        (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                    const uint64_t st_wb_elem =
                        static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem,
                        hist_wb + HEAD_DIM,
                        eff_s + 2u, ROW_BYTES,
                        conv_wr_l2,
                        conv_row_stride_bytes, ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
                conv_mte3_busy[slot] = true;
                if (valid_ssm) {
                    const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                    if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                        conv1d_silu_3br_bf16in_vf<true, true, false, true>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, false, ub.sq_buf);
                    } else {
                        if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                            #pragma unroll
                            for (uint32_t br = 0u; br < 3u; ++br) {
                                conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                    cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                            }
                        }
                        conv1d_silu_3br_bf16in_vf<false, true, false>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                    }
                }
            }
#else
            if (!conv_f16) {
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    __ubuf__ bf16* hist_wb =
                        reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                    const uint64_t conv_ch_off =
                        (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                    const uint64_t st_wb_elem =
                        static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem,
                        hist_wb + HEAD_DIM,
                        eff_s + 2u, ROW_BYTES,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        conv_row_stride_bytes, ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
                conv_mte3_busy[slot] = true;
            }

            if (valid_ssm) {
                const bool conv_w_f32 = (p.conv_weight_is_fp32 != 0u);
                if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && !conv_w_f32) {
                    if (__builtin_expect(conv_f16, 0)) {
                        conv1d_silu_3br_bf16in_vf<true, true, true>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, false, ub.sq_buf);
                    } else {
                        conv1d_silu_3br_bf16in_vf<true, true, false>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, false, ub.sq_buf);
                    }
                } else {
                    if (p.conv_layout == CONV_LAYOUT_3_N_D_4 && conv_w_f32) {
                        #pragma unroll
                        for (uint32_t br = 0u; br < 3u; ++br) {
                            conv1d_deinterleave_w_f32_vf(reinterpret_cast<__ubuf__ float*>(
                                cur_u8 + FUSED_CONV_W_OFF_B + br * FUSED_CONV_W_STRIDE));
                        }
                    }
                    if (__builtin_expect(conv_f16, 0)) {
                        conv1d_silu_3br_bf16in_vf<false, true, true>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                    } else {
                        conv1d_silu_3br_bf16in_vf<false, true, false>(
                            ub.io[slot].q, ub.io[slot].k, ub.io[slot].v,
                            cur_u8, eff_s, conv_w_f32, ub.sq_buf);
                    }
                }
            } else if (__builtin_expect(conv_f16, 0)) {
                conv_f16_pack_wb_3br_vf(cur_u8, eff_s);
            }
            if (__builtin_expect(conv_f16, 0)) {
                pipe_sync<PIPE_V, PIPE_MTE3>(slot);
                #pragma unroll
                for (uint32_t br = 0u; br < 3u; ++br) {
                    __ubuf__ bf16* hist_wb =
                        reinterpret_cast<__ubuf__ bf16*>(cur_u8 + FUSED_CONV_HIST_OFF_B + br * FUSED_CONV_HIST_STRIDE);
                    const uint64_t conv_ch_off =
                        (static_cast<uint64_t>(br) * p.conv_state_n_total + p.conv_state_head_offset + h_cur) * HEAD_DIM;
                    const uint64_t st_wb_elem =
                        static_cast<uint64_t>(conv_slot) * p.stride_conv_slot + conv_ch_off;
                    asc_copy_ub2gm_align(
                        conv_state_bf16_gm + st_wb_elem,
                        hist_wb + HEAD_DIM,
                        eff_s + 2u, ROW_BYTES,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        conv_row_stride_bytes, ROW_BYTES);
                }
                pipe_arrive<PIPE_MTE3, PIPE_MTE2>(slot);
                conv_mte3_busy[slot] = true;
            }
#endif
        } else if (valid_ssm) {
            conv1d_zero_seq_vf(ub.io[slot].q, S);
            conv1d_zero_seq_vf(ub.io[slot].k, S);
            conv1d_zero_seq_vf(ub.io[slot].v, S);
            conv1d_zero_seq_vf(reinterpret_cast<__ubuf__ bf16*>(ub.sq_buf), 1u);
        }

        const uint32_t item_idx = b_cur * panel_n + (h_cur - panel_h0);
        if (valid_ssm) {
            const float a_log_val = load_a_log_f32(p, h_cur);
            if (p.dt_bias_is_bf16 != 0u) {
                unpack_bf16_128_inplace_vf(ub.io[slot].dt_bias);
            }
            rec_chunk_stage_ac1_v17_vf<true, PackKQNZ>(
                prep_scratch, ub, slot, eff_s, S, a_log_val, p.scale, p.lower_bound,
                h_cur & (FRACTAL_W - 1u), kq2_ub[slot], am_ub[slot], rg_ub[slot], rb_ub[slot], rec_f16);

            pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
            // Store contiguous 8 KB FRACTAL_NZ KQ2 [2, 8, 16, 16] -> L2 ws_ch0_kq_panel
            asc_copy_ub2gm_align(
                ws_ch0_kq_panel + static_cast<uint64_t>(item_idx) * cubeh0::KQ2_ELEMS,
                kq2_ub[slot], 1u, cubeh0::KQ2_BYTES,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                cubeh0::KQ2_BYTES, cubeh0::KQ2_BYTES);
            // Store lean 768 B AM -> L2 ws_ch0_am_panel (stride 1024 B)
            asc_copy_ub2gm_align(
                ws_ch0_am_panel + static_cast<uint64_t>(item_idx) * V17_AM_STRIDE,
                reinterpret_cast<__ubuf__ uint8_t*>(am_ub[slot]), 1u, V17_AM_BYTES,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                V17_AM_BYTES, V17_AM_BYTES);
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
            out_mte3_busy[slot] = true;

            if (valid_ring) {
                const uint64_t rawv_base =
                    static_cast<uint64_t>(ring_slot) * p.stride_rawv_slot +
                    static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t rawk_base =
                    static_cast<uint64_t>(ring_slot) * p.stride_rawk_slot +
                    static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t gk_base =
                    static_cast<uint64_t>(ring_slot) * p.stride_g_slot +
                    static_cast<uint64_t>(h_cur) * L * HEAD_DIM;
                const uint64_t beta_base =
                    static_cast<uint64_t>(ring_slot) * p.stride_beta_slot +
                    static_cast<uint64_t>(h_cur) * L;
                const uint32_t eff_beta_wr = ((eff_s + 7u) / 8u) * 8u;
                const uint32_t kv_bytes = eff_s * ROW_BYTES;
                const uint32_t g_bytes  = eff_s * G_ROW_BYTES;
                const uint32_t b_bytes  = eff_beta_wr * sizeof(float);
                asc_copy_ub2gm_align(rawv_gm + rawv_base, ub.io[slot].v, 1u, kv_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kv_bytes, kv_bytes);
#if CCE_MEGA_KDA_TU_ROLE == 2
                asc_copy_ub2gm_align(rawk_gm + rawk_base, ub.io[slot].k, 1u, kv_bytes, ring_wr_l2, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(gk_gm   + gk_base,   rg_ub[slot],   1u, g_bytes, ring_wr_l2, g_bytes, g_bytes);
                asc_copy_ub2gm_align(beta_gm + beta_base, rb_ub[slot],   1u, b_bytes, ring_wr_l2, b_bytes, b_bytes);
#else
                asc_copy_ub2gm_align(rawk_gm + rawk_base, ub.io[slot].k, 1u, kv_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kv_bytes, kv_bytes);
                asc_copy_ub2gm_align(gk_gm   + gk_base,   rg_ub[slot],   1u, g_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, g_bytes, g_bytes);
                asc_copy_ub2gm_align(beta_gm + beta_base, rb_ub[slot],   1u, b_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, b_bytes, b_bytes);
#endif
                pipe_arrive<PIPE_MTE3, PIPE_V>(6u + slot);
                replay_mte3_busy[slot] = true;
            } else {
                const uint64_t v_off = (static_cast<uint64_t>(b_cur) * p.N + h_cur) * S * HEAD_DIM;
                const uint32_t kv_bytes = eff_s * ROW_BYTES;
                asc_copy_ub2gm_align(
                    ws_v_fallback + v_off, ub.io[slot].v, 1u, kv_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, kv_bytes, kv_bytes);
                pipe_arrive<PIPE_MTE3, PIPE_V>(6u + slot);
                replay_mte3_busy[slot] = true;
            }
        } else {
            conv1d_zero_seq_vf(kq2_ub[slot], 32u);
            pipe_sync<PIPE_V, PIPE_MTE3>(4u + slot);
            asc_copy_ub2gm_align(
                ws_ch0_kq_panel + static_cast<uint64_t>(item_idx) * cubeh0::KQ2_ELEMS,
                kq2_ub[slot], 1u, cubeh0::KQ2_BYTES,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                cubeh0::KQ2_BYTES, cubeh0::KQ2_BYTES);
            pipe_arrive<PIPE_MTE3, PIPE_V>(4u + slot);
            out_mte3_busy[slot] = true;
        }
        b_cur = b_nxt;
        h_cur = h_nxt;
    }

    if (replay_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(6u);
    if (replay_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(7u);
    if (out_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_V>(4u);
    if (out_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_V>(5u);
    if (conv_mte3_busy[0]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(0u);
    if (conv_mte3_busy[1]) pipe_wait<PIPE_MTE3, PIPE_MTE2>(1u);
    pipe_sync<PIPE_V, PIPE_MTE2>(0u);
    pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace vec
}  // namespace megakda
