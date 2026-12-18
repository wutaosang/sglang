#pragma once

// =============================================================================
// recurrent_kda_kernel.h - Pure 256B SIMD VF + MTE DMA Decode / MTP fast path.
//
// Used when T_seq <= 4 (Fixed) or T_total <= 4 (Varlen), including optional
// initial/final state, paged pools, empty sequences, output_h, and track_state.
// Adaptive V_ROWS per AIV work item maximizes 56-AIV utilization while
// eliminating redundant Q/K/Gate recomputation at large B * H:
//   - B * H <= 16 : V_ROWS = 32  (4 items/head)
//   - B * H <= 32 : V_ROWS = 64  (2 items/head)
//   - B * H >  32 : V_ROWS = 128 (1 item/head -> zero duplicate frontend work)
// Computes exact token-by-token FP32 Delta-Rule recurrence in UB without any
// PIPE_S elementwise GM loops or full-cache flushes.
// =============================================================================

#include <cstdint>

#include "config.h"
#include "params.h"
#include "platform.h"

namespace kda_ascend {

namespace rec {

static constexpr uint32_t MAX_T_REC = 4;
static constexpr float NORM_EPS = 1e-6f;

struct alignas(64) RecurrentUBPlan {
    alignas(64) float S[KDA_D * KDA_D];             // 64 KB (active prefix [V_ROWS, 128])
    alignas(64) bf16 state_bf16_io[KDA_D * KDA_D];  // 32 KB (used only when !StateFP32)
    alignas(64) float dt_bias[KDA_D];               // 512 B
    alignas(64) bf16 q_in[MAX_T_REC][KDA_D];        // 1024 B
    alignas(64) bf16 k_in[MAX_T_REC][KDA_D];        // 1024 B
    alignas(64) bf16 g_in[MAX_T_REC][KDA_D];        // 1024 B
    alignas(64) bf16 v_in[MAX_T_REC][KDA_D];        // 1024 B (strided rows, stride 128)
    alignas(64) bf16 out_bf16[MAX_T_REC][KDA_D];    // 1024 B
    alignas(64) float u_buf[KDA_D];                 // 512 B
    alignas(64) float o_buf[KDA_D];                 // 512 B
    alignas(64) float beta_act[16];                 // 64 B (activated sigmoid(beta) for t=0..3)
};

static_assert(sizeof(RecurrentUBPlan) <= 256 * 1024, "RecurrentUBPlan exceeds 256 KB UB limit!");

inline constexpr uint32_t select_rec_v_rows_host(uint32_t work_heads, uint32_t max_cores)
{
    const uint32_t total_aivs = max_cores * 2u;
    if (work_heads * 4u <= total_aivs) return 32u;
    if (work_heads * 2u <= total_aivs) return 64u;
    return 128u;
}

__aicore__ inline constexpr uint32_t select_rec_v_rows(uint32_t work_heads, uint32_t max_cores)
{
    const uint32_t total_aivs = max_cores * 2u;
    if (work_heads * 4u <= total_aivs) return 32u;
    if (work_heads * 2u <= total_aivs) return 64u;
    return 128u;
}

__simd_callee__ inline vector_float rec_mul(const vector_float &a, const vector_float &b, const vector_bool &m)
{
    vector_float r;
    asc_mul(r, a, b, m);
    return r;
}

__simd_callee__ inline void rec_unpack_bf16_64(vector_float &dst, __ubuf__ const bf16 *ptr, int32_t elem_off,
                                               const vector_bool &m)
{
    asc_loadalign_unpack((vector_bf16 &)dst, const_cast<__ubuf__ bf16 *>(ptr), elem_off);
    asc_shiftleft_scalar((vector_uint32_t &)dst, (vector_uint32_t &)dst, 16, m);
}

__simd_callee__ inline void rec_pack_bf16_128(vector_bf16 &out, const vector_float &r0, const vector_float &r1,
                                              const vector_bool &m16)
{
    vector_float ev, od;
    asc_deintlv(ev, od, r0, r1);
    vector_bf16 bf_ev, bf_od;
    asc_float2bfloat16_rn(bf_ev, ev, m16);
    asc_float2bfloat16_rn_v2(bf_od, od, m16);
    asc_or((vector_uint16_t &)out, (vector_uint16_t &)bf_ev, (vector_uint16_t &)bf_od, m16);
}

__simd_callee__ inline void rec_l2norm_128(vector_float &lo, vector_float &hi, const vector_bool &m64,
                                           const vector_bool &m1)
{
    vector_float sq = asc_fma(hi, hi, rec_mul(lo, lo, m64), m64);
    vector_float sum_v;
    asc_reduce_sum(sum_v, sq, m64);
    asc_add_scalar(sum_v, sum_v, NORM_EPS, m1);
    asc_sqrt(sum_v, sum_v, m1);
    vector_float one;
    asc_duplicate_scalar(one, 1.0f);
    asc_div(sum_v, one, sum_v, m1);
    vector_float inv_norm;
    asc_duplicate(inv_norm, sum_v, m64);
    asc_mul(lo, lo, inv_norm, m64);
    asc_mul(hi, hi, inv_norm, m64);
}

__simd_callee__ inline void rec_gate_decay_64(vector_float &dec_out, __ubuf__ const bf16 *g_ptr,
                                              __ubuf__ const float *dtb_ptr, int32_t elem_off,
                                              const vector_float &neg_a_log_exp, float lower_bound, bool gate_preact,
                                              const vector_bool &m64)
{
    vector_float gf;
    rec_unpack_bf16_64(gf, g_ptr, elem_off, m64);
    if (gate_preact) {
        asc_exp(dec_out, gf, m64);
        return;
    }
    vector_float dtb, act;
    asc_loadalign(dtb, const_cast<__ubuf__ float *>(dtb_ptr), elem_off);
    asc_add(gf, gf, dtb, m64);
    asc_mul(gf, gf, neg_a_log_exp, m64);
    asc_exp(act, gf, m64);
    asc_add_scalar(act, act, 1.0f, m64);
    vector_float lb_v;
    asc_duplicate_scalar(lb_v, lower_bound);
    asc_div(act, lb_v, act, m64);
    asc_exp(dec_out, act, m64);
}

static __simd_vf__ void rec_state_zero_vf(__ubuf__ float *S, uint32_t v_rows)
{
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    vector_float z;
    asc_duplicate_scalar(z, 0.0f);
    const uint32_t total = v_rows * KDA_D;
    for (uint32_t off = 0; off < total; off += NUM_FLOAT_IN_VEC) {
        asc_storealign(S + off, z, m64);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void rec_state_bf16_to_fp32_vf(__ubuf__ float *dst_f32, __ubuf__ const bf16 *src_bf16,
                                                  uint32_t v_rows)
{
    vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const uint32_t total = v_rows * KDA_D;
    for (uint32_t off = 0; off < total; off += NUM_FLOAT_IN_VEC) {
        vector_float f;
        rec_unpack_bf16_64(f, src_bf16, static_cast<int32_t>(off), m64);
        asc_storealign(dst_f32 + off, f, m64);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void rec_state_fp32_to_bf16_vf(__ubuf__ bf16 *dst_bf16, __ubuf__ const float *src_f32,
                                                  uint32_t v_rows)
{
    vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    const uint32_t total = v_rows * KDA_D;
    for (uint32_t off = 0; off < total; off += NUM_BF16_IN_VEC) {
        vector_float f0, f1;
        asc_loadalign(f0, const_cast<__ubuf__ float *>(src_f32), static_cast<int32_t>(off));
        asc_loadalign(f1, const_cast<__ubuf__ float *>(src_f32), static_cast<int32_t>(off + NUM_FLOAT_IN_VEC));
        vector_bf16 packed;
        rec_pack_bf16_128(packed, f0, f1, m16);
        asc_storealign(dst_bf16 + off, packed, m16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void rec_step_vf(__ubuf__ RecurrentUBPlan &ub, uint32_t v_rows, int32_t t_seq, float a_log_val,
                                    float lower_bound, float out_scale, uint32_t step_flags)
{
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_bool m1 = asc_create_mask_b32(PAT_VL8);
    const vector_bool m16 = asc_create_mask_b16(PAT_ALL);
    const bool update_state_in_ub = (step_flags & 1u) != 0u;
    const bool gate_preact = (step_flags & 2u) != 0u;
    const bool skip_l2norm = (step_flags & 4u) != 0u;

    vector_float neg_a_log_exp;
    {
        vector_float al_v;
        asc_duplicate_scalar(al_v, a_log_val);
        asc_exp(neg_a_log_exp, al_v, m64);
        asc_neg(neg_a_log_exp, neg_a_log_exp, m64);
    }

    for (int32_t t = 0; t < t_seq; ++t) {
        const uint32_t tu = static_cast<uint32_t>(t);

        vector_float q_lo, q_hi, k_lo, k_hi;
        rec_unpack_bf16_64(q_lo, ub.q_in[tu], 0, m64);
        rec_unpack_bf16_64(q_hi, ub.q_in[tu], static_cast<int32_t>(KDA_D_HALF), m64);
        rec_unpack_bf16_64(k_lo, ub.k_in[tu], 0, m64);
        rec_unpack_bf16_64(k_hi, ub.k_in[tu], static_cast<int32_t>(KDA_D_HALF), m64);

        if (!skip_l2norm) {
            rec_l2norm_128(q_lo, q_hi, m64, m1);
            rec_l2norm_128(k_lo, k_hi, m64, m1);
        }
        asc_mul_scalar(q_lo, q_lo, out_scale, m64);
        asc_mul_scalar(q_hi, q_hi, out_scale, m64);

        vector_float dec_lo, dec_hi;
        rec_gate_decay_64(dec_lo, ub.g_in[tu], ub.dt_bias, 0, neg_a_log_exp, lower_bound, gate_preact, m64);
        rec_gate_decay_64(dec_hi, ub.g_in[tu], ub.dt_bias, static_cast<int32_t>(KDA_D_HALF), neg_a_log_exp, lower_bound,
                          gate_preact, m64);

        vector_float k_dec_lo = rec_mul(k_lo, dec_lo, m64);
        vector_float k_dec_hi = rec_mul(k_hi, dec_hi, m64);

// Pass 1: v_pred[v] = sum_k(S[v, k] * (k_hat[k] * decay[k]))
#pragma unroll 4
        for (uint32_t v = 0; v < v_rows; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * KDA_D);
            vector_float s_lo, s_hi;
            asc_loadalign(s_lo, ub.S, row_off);
            asc_loadalign(s_hi, ub.S, row_off + static_cast<int32_t>(KDA_D_HALF));
            vector_float prod = asc_fma(s_hi, k_dec_hi, rec_mul(s_lo, k_dec_lo, m64), m64);
            vector_float rsum;
            asc_reduce_sum(rsum, prod, m64);
            asc_storealign_1st(ub.u_buf + v, rsum);
        }
        asc_mem_bar(VST_VLD);

        // u = (v - v_pred) * beta_t
        {
            vector_float beta_v = asc_loadalign_brc_elem(ub.beta_act + tu);

            vector_float v_lo, vp_lo, res_lo;
            rec_unpack_bf16_64(v_lo, ub.v_in[tu], 0, m64);
            asc_loadalign(vp_lo, ub.u_buf, 0);
            asc_sub(res_lo, v_lo, vp_lo, m64);
            asc_mul(res_lo, res_lo, beta_v, m64);
            asc_storealign(ub.u_buf, res_lo, m64);

            if (v_rows > NUM_FLOAT_IN_VEC) {
                vector_float v_hi, vp_hi, res_hi;
                rec_unpack_bf16_64(v_hi, ub.v_in[tu], static_cast<int32_t>(KDA_D_HALF), m64);
                asc_loadalign(vp_hi, ub.u_buf, static_cast<int32_t>(KDA_D_HALF));
                asc_sub(res_hi, v_hi, vp_hi, m64);
                asc_mul(res_hi, res_hi, beta_v, m64);
                asc_storealign(ub.u_buf + KDA_D_HALF, res_hi, m64);
            }
        }
        asc_mem_bar(VST_VLD);

        // Pass 2: S_new[v] = S[v] * decay + u[v] * k_hat; out[t, v] = S_new[v] . q_sc
        const bool write_s = update_state_in_ub || (t + 1 < t_seq);
#pragma unroll 4
        for (uint32_t v = 0; v < v_rows; ++v) {
            const int32_t row_off = static_cast<int32_t>(v * KDA_D);
            vector_float s_lo, s_hi;
            asc_loadalign(s_lo, ub.S, row_off);
            asc_loadalign(s_hi, ub.S, row_off + static_cast<int32_t>(KDA_D_HALF));
            vector_float u_v = asc_loadalign_brc_elem(ub.u_buf + v);
            vector_float uk_lo = rec_mul(u_v, k_lo, m64);
            vector_float uk_hi = rec_mul(u_v, k_hi, m64);
            vector_float sn_lo = asc_fma(s_lo, dec_lo, uk_lo, m64);
            vector_float sn_hi = asc_fma(s_hi, dec_hi, uk_hi, m64);
            if (write_s) {
                asc_storealign(ub.S + row_off, sn_lo, m64);
                asc_storealign(ub.S + row_off + static_cast<int32_t>(KDA_D_HALF), sn_hi, m64);
            }
            vector_float op = asc_fma(sn_hi, q_hi, rec_mul(sn_lo, q_lo, m64), m64);
            vector_float osum;
            asc_reduce_sum(osum, op, m64);
            asc_storealign_1st(ub.o_buf + v, osum);
        }
        asc_mem_bar(VST_VLD);

        // Pack output [V_ROWS] FP32 -> BF16
        vector_float o_lo, o_hi;
        asc_loadalign(o_lo, ub.o_buf, 0);
        if (v_rows > NUM_FLOAT_IN_VEC) {
            asc_loadalign(o_hi, ub.o_buf, static_cast<int32_t>(KDA_D_HALF));
        } else {
            asc_duplicate_scalar(o_hi, 0.0f);
        }
        vector_bf16 o_bf;
        rec_pack_bf16_128(o_bf, o_lo, o_hi, m16);
        asc_storealign(ub.out_bf16[tu], o_bf, m16);
        asc_mem_bar(VST_VLD);
    }
}

template <bool StateFP32>
__global__ __mix__(1, 2) void recurrent_kda_aiv_kernel(const KdaAscendParams p)
{
    AscendC::InitSocState();
    kda_gm_dcache_flush();
    if ASC_IS_AIC {
        kda_sync_all();
        return;
    }

    int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void *>(pc), 8);
    asc_set_gm2ub_loop_size(1ul, 1ul);
    asc_set_ub2gm_loop_size(1ul, 1ul);
    asc_set_ctrl(1ull << 49);

    const uint32_t aiv_id = get_block_idx() * 2u + get_subblockid();
    const bool is_varlen = (p.cu_seqlens != nullptr);
    const int32_t N_seqs = is_varlen ? ((p.N > 0) ? p.N : 1) : ((p.B > 0) ? p.B : 1);
    const int32_t H = p.H;
    const int32_t fixed_t_seq = is_varlen ? 0 : static_cast<int32_t>(p.T_total / N_seqs);
    if (!is_varlen) {
        if (fixed_t_seq <= 0 || fixed_t_seq > static_cast<int32_t>(MAX_T_REC)) {
            return;
        }
    } else {
        if (p.T_total <= 0 || p.T_total > static_cast<int64_t>(MAX_T_REC)) {
            return;
        }
    }

    const uint32_t max_cores = clamp_grid_cores(p.num_ai_cores);
    const uint32_t work_heads = static_cast<uint32_t>(N_seqs) * static_cast<uint32_t>(H);
    const uint32_t v_rows = select_rec_v_rows(work_heads, max_cores);
    const uint32_t num_v_tiles = KDA_D / v_rows;
    const uint32_t total_items = work_heads * num_v_tiles;

    const uint32_t needed_cores = (total_items + 1u) / 2u;
    const uint32_t grid_size = (needed_cores < max_cores) ? ((needed_cores < 1u) ? 1u : needed_cores) : max_cores;
    const uint32_t num_aiv = grid_size * 2u;
    if (aiv_id >= num_aiv) {
        return;
    }

    __ubuf__ RecurrentUBPlan *ub_ptr = (__ubuf__ RecurrentUBPlan *)0;
    __ubuf__ RecurrentUBPlan &ub = *ub_ptr;

    const int32_t h_total = H * static_cast<int32_t>(KDA_D);
    const uint32_t row_stride_bytes = static_cast<uint32_t>(h_total) * sizeof(bf16);
    const float out_scale = p.scale;
    const float lower_bound = p.lower_bound;
    const bool update_state_ub = (p.final_state != nullptr);
    const asc_store_l2_cache_mode out_store_mode = ((p.runtime_flags & KDA_FLAG_OUT_L2_NORMAL) != 0u)
                                                       ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                                                       : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
    const asc_store_l2_cache_mode st_store_mode = ((p.runtime_flags & KDA_FLAG_STATE_L2_NORMAL) != 0u)
                                                      ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                                                      : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    for (uint32_t item = aiv_id; item < total_items; item += num_aiv) {
        const uint32_t v_tile = item % num_v_tiles;
        const uint32_t ih = item / num_v_tiles;
        const uint32_t head_idx = ih % static_cast<uint32_t>(H);
        const uint32_t seq_idx = ih / static_cast<uint32_t>(H);
        const ChainStateInfo st_info = resolve_chain_state_info(p, seq_idx);
        const int32_t out_slot = resolve_state_out_slot(p, seq_idx);
        const bool load_init = (p.initial_state != nullptr) && st_info.load_init && (st_info.slot >= 0);
        bool do_store_final = update_state_ub && (out_slot >= 0);

        int64_t bos = 0;
        int32_t T_seq = fixed_t_seq;
        if (is_varlen) {
            const bool cu_is_i32 = (p.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u;
            bos = read_cu_offset(p.cu_seqlens, static_cast<int32_t>(seq_idx), cu_is_i32);
            const int64_t eos = read_cu_offset(p.cu_seqlens, static_cast<int32_t>(seq_idx) + 1, cu_is_i32);
            T_seq = (eos > bos) ? static_cast<int32_t>(eos - bos) : 0;
            if (T_seq > static_cast<int32_t>(MAX_T_REC)) {
                continue;
            }
        } else {
            bos = static_cast<int64_t>(seq_idx) * T_seq;
        }
        const int64_t tok_base = bos * h_total + static_cast<int64_t>(head_idx) * KDA_D;
        const int64_t v_row0 = static_cast<int64_t>(v_tile) * v_rows;
        const int64_t init_state_off =
            (st_info.slot >= 0)
                ? state_slot_elem_offset(p, st_info.slot, head_idx, static_cast<uint32_t>(v_row0), 0u, false)
                : 0;
        const int64_t final_state_off =
            (out_slot >= 0) ? state_slot_elem_offset(p, out_slot, head_idx, static_cast<uint32_t>(v_row0), 0u, true)
                            : 0;

        const bool has_track = (p.track_state != nullptr);
        const int32_t track_c = has_track ? resolve_track_chunk_idx(p, seq_idx) : -1;
        const bool do_track_0 = has_track && (track_c == 0);
        const bool do_track_1 = has_track && (T_seq > 0) && (track_c == 1);
        const int64_t track_off = has_track ? ((static_cast<int64_t>(seq_idx) * H + static_cast<int64_t>(head_idx)) *
                                                   (static_cast<int64_t>(KDA_D) * KDA_D) +
                                               v_row0 * KDA_D)
                                            : 0;

        if (T_seq == 0 && do_store_final && load_init && p.initial_state == p.final_state && st_info.slot == out_slot &&
            (((p.runtime_flags & KDA_FLAG_STRIDED_STATE) == 0u) ||
             (p.init_state_slot_stride == p.final_state_slot_stride))) {
            do_store_final = false;
        }
        if (T_seq == 0 && !do_store_final && !do_track_0) {
            continue;
        }

        // 1. DMA initial_state, dt_bias, q, k, g, v into UB
        const bool beta_preact = (p.runtime_flags & KDA_FLAG_BETA_PREACTIVATED) != 0u;
        const bool gate_preact = (p.runtime_flags & KDA_FLAG_GATE_PREACTIVATED) != 0u;
        const bool skip_l2norm = (p.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
        const uint32_t t_cnt = static_cast<uint32_t>(T_seq);
        if (T_seq > 0) {
            if (!gate_preact) {
                asc_copy_gm2ub_align(ub.dt_bias, unconst_gm(p.dt_bias + static_cast<int64_t>(head_idx) * KDA_D),
                                     KDA_D * sizeof(float));
            }
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(ub.q_in),
                                 reinterpret_cast<KDA_DEV_GM uint8_t *>(unconst_gm(p.q + tok_base)), t_cnt,
                                 KDA_D * sizeof(bf16), 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 row_stride_bytes, KDA_D * sizeof(bf16));
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(ub.k_in),
                                 reinterpret_cast<KDA_DEV_GM uint8_t *>(unconst_gm(p.k + tok_base)), t_cnt,
                                 KDA_D * sizeof(bf16), 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 row_stride_bytes, KDA_D * sizeof(bf16));
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(ub.g_in),
                                 reinterpret_cast<KDA_DEV_GM uint8_t *>(unconst_gm(p.g + tok_base)), t_cnt,
                                 KDA_D * sizeof(bf16), 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 row_stride_bytes, KDA_D * sizeof(bf16));
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(ub.v_in),
                                 reinterpret_cast<KDA_DEV_GM uint8_t *>(unconst_gm(p.v + tok_base + v_row0)), t_cnt,
                                 v_rows * sizeof(bf16), 0, 0, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 row_stride_bytes, KDA_D * sizeof(bf16));
        }

        bool loaded_bf16_state = false;
        if (load_init) {
            if constexpr (StateFP32) {
                asc_copy_gm2ub_align(
                    ub.S, unconst_gm(static_cast<KDA_DEV_GM const float *>(p.initial_state) + init_state_off),
                    v_rows * KDA_D * sizeof(float));
            } else {
                asc_copy_gm2ub_align(ub.state_bf16_io,
                                     unconst_gm(static_cast<KDA_DEV_GM const bf16 *>(p.initial_state) + init_state_off),
                                     v_rows * KDA_D * sizeof(bf16));
                loaded_bf16_state = true;
            }
        }

        // Wait for all MTE2 DMA transfers to settle before PIPE_V consumes UB
        kda_pipe_sync<PIPE_MTE2, PIPE_V>(0);

        if (load_init) {
            if (loaded_bf16_state) {
                rec_state_bf16_to_fp32_vf(ub.S, ub.state_bf16_io, v_rows);
            }
        } else {
            rec_state_zero_vf(ub.S, v_rows);
        }

        // Emit entering chunk-0 state (track_state[track_c==0] and/or output_h) before ub.S mutates
        const bool do_out_h = (T_seq > 0) && (p.output_h != nullptr);
        if (do_track_0 || do_out_h) {
            const bool out_h_fp32 = (p.runtime_flags & KDA_FLAG_OUTPUT_H_FP32) != 0u;
            if (do_out_h && !out_h_fp32) {
                rec_state_fp32_to_bf16_vf(ub.state_bf16_io, ub.S, v_rows);
            }
            kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
            if (do_track_0) {
                asc_copy_ub2gm_align(p.track_state + track_off, ub.S, 1u, v_rows * KDA_D * sizeof(float), st_store_mode,
                                     0u, 0u);
            }
            if (do_out_h) {
                int64_t seq_chunk_base = static_cast<int64_t>(seq_idx);
                if (p.seq_chunk_offsets != nullptr) {
                    seq_chunk_base = p.seq_chunk_offsets[seq_idx];
                } else if (is_varlen) {
                    const bool cu_is_i32 = (p.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u;
                    seq_chunk_base = 0;
                    for (uint32_t s = 0u; s < seq_idx; ++s) {
                        if (read_cu_offset(p.cu_seqlens, static_cast<int32_t>(s) + 1, cu_is_i32) >
                            read_cu_offset(p.cu_seqlens, static_cast<int32_t>(s), cu_is_i32)) {
                            ++seq_chunk_base;
                        }
                    }
                }
                const int64_t h_off =
                    (seq_chunk_base * H + static_cast<int64_t>(head_idx)) * (static_cast<int64_t>(KDA_D) * KDA_D) +
                    v_row0 * KDA_D;
                if (out_h_fp32) {
                    asc_copy_ub2gm_align(reinterpret_cast<KDA_DEV_GM float *>(p.output_h) + h_off, ub.S, 1u,
                                         v_rows * KDA_D * sizeof(float), asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0u,
                                         0u);
                } else {
                    asc_copy_ub2gm_align(reinterpret_cast<KDA_DEV_GM bf16 *>(p.output_h) + h_off, ub.state_bf16_io, 1u,
                                         v_rows * KDA_D * sizeof(bf16), asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0u,
                                         0u);
                }
            }
            if (T_seq > 0 || (do_store_final && !StateFP32)) {
                kda_pipe_sync<PIPE_MTE3, PIPE_V>(0);
            }
        }

        if (T_seq > 0) {
            const float a_log_val = gate_preact ? 0.0f : p.A_log[head_idx];
            __ubuf__ RecurrentUBPlan *ubl = resolve_ub_ptr(ub_ptr);
            kda_pipe_sync<PIPE_V, PIPE_S>(0);
            for (int32_t t = 0; t < T_seq; ++t) {
                const float b_raw = bf16_to_f32(p.beta[(bos + t) * H + head_idx]);
                ubl->beta_act[t] = beta_preact ? b_raw : (1.0f / (1.0f + kda_expf(-b_raw)));
            }
            kda_ub_dcci_line(ubl->beta_act);
            kda_pipe_sync<PIPE_S, PIPE_V>(0);

            const bool need_s_ub = do_store_final || do_track_1;
            const uint32_t step_flags = (need_s_ub ? 1u : 0u) | (gate_preact ? 2u : 0u) | (skip_l2norm ? 4u : 0u);
            rec_step_vf(ub, v_rows, T_seq, a_log_val, lower_bound, out_scale, step_flags);
        }

        if (do_store_final && !StateFP32) {
            rec_state_fp32_to_bf16_vf(ub.state_bf16_io, ub.S, v_rows);
        }

        // Ensure PIPE_V finished writing out_bf16 & state before MTE3 stores to GM
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);

        if (T_seq > 0) {
            asc_copy_ub2gm_align(reinterpret_cast<KDA_DEV_GM uint8_t *>(p.out + tok_base + v_row0),
                                 reinterpret_cast<__ubuf__ uint8_t *>(ub.out_bf16), t_cnt, v_rows * sizeof(bf16),
                                 out_store_mode, row_stride_bytes, KDA_D * sizeof(bf16));
        }

        if (do_store_final) {
            if constexpr (StateFP32) {
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM float *>(p.final_state) + final_state_off, ub.S, 1u,
                                     v_rows * KDA_D * sizeof(float), st_store_mode, 0u, 0u);
            } else {
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM bf16 *>(p.final_state) + final_state_off, ub.state_bf16_io,
                                     1u, v_rows * KDA_D * sizeof(bf16), st_store_mode, 0u, 0u);
            }
        }
        if (do_track_1) {
            asc_copy_ub2gm_align(p.track_state + track_off, ub.S, 1u, v_rows * KDA_D * sizeof(float), st_store_mode, 0u,
                                 0u);
        }
        // Protect UB against next round-robin MTE2 overwriting before MTE3 drains
        if (item + num_aiv < total_items) {
            kda_pipe_sync<PIPE_MTE3, PIPE_MTE2>(0);
        }
    }
    kda_sync_all();
}

}  // namespace rec

// =============================================================================
// Host-side launch: T_seq <= 4 (Fixed) or T_total <= 4 (Varlen) decode / MTP /
// dummy-capture fast path. Adapts V_ROWS in {32, 64, 128} so all 56 AIVs stay
// saturated when N * H is large.
// =============================================================================
template <bool StateFP32 = false>
inline void launch_recurrent_kda_ascend(const KdaAscendParams &params)
{
    const bool is_varlen = (params.cu_seqlens != nullptr);
    const int32_t N_seqs = is_varlen ? ((params.N > 0) ? params.N : 1) : ((params.B > 0) ? params.B : 1);
    const uint32_t max_cores = clamp_grid_cores_host(params.num_ai_cores);
    const uint32_t work_heads = static_cast<uint32_t>(N_seqs * params.H);
    const uint32_t v_rows = rec::select_rec_v_rows_host(work_heads, max_cores);
    const uint32_t total_items = work_heads * (KDA_D / v_rows);
    const uint32_t needed_cores = (total_items + 1u) / 2u;
    const uint32_t grid_size = (needed_cores < max_cores) ? ((needed_cores < 1u) ? 1u : needed_cores) : max_cores;

    rec::recurrent_kda_aiv_kernel<StateFP32><<<grid_size, 0, params.stream>>>(params);
    KDA_ACLRT_CHECK(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}

}  // namespace kda_ascend
