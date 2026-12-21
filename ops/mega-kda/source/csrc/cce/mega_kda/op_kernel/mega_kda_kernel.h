#pragma once

#include <cstdint>

#include "mega_kda_cube.h"
#include "mega_kda_memory.h"
#include "mega_kda_params.h"
#include "mega_kda_sync.h"
#include "mega_kda_hw_guards.h"
#include "mega_kda_cubeh0.h"
#include "mega_kda_vec.h"

namespace megakda {

struct SlotPtrs {
    __gm__ bf16* ws_q;
    __gm__ bf16* ws_k;
    __gm__ bf16* ws_v;
    __gm__ bf16* ws_decay;
    __gm__ bf16* ws_beta;
    __gm__ bf16* ws_gate;
    __gm__ fp8*     ws_yg_fp8;
    __gm__ uint8_t* ws_yg_scale;
};

__aicore__ inline SlotPtrs get_slot_ptrs(const MegaKdaParams& p, uint32_t slot) {
    __gm__ uint8_t* ws_base   = to_gm_ptr<uint8_t>(p.workspace);
    __gm__ uint8_t* slot_base = ws_base + static_cast<uint64_t>(slot) * p.ws_slot_bytes;
    SlotPtrs s{};
    // Per-slot ping-pong buffers (slot 0 / 1)
    s.ws_q     = reinterpret_cast<__gm__ bf16*>(slot_base + p.ws_off_q);
    s.ws_decay = reinterpret_cast<__gm__ bf16*>(slot_base + p.ws_off_decay);
    s.ws_beta  = reinterpret_cast<__gm__ bf16*>(slot_base + p.ws_off_beta);
    // Shared single-slot buffers (read exclusively in Step A, written exclusively in Step B!)
    // Except when fused low-rank gate is active (p.gate_rank > 0): ws_gate is per-slot for zero-race ping-pong!
    s.ws_k     = reinterpret_cast<__gm__ bf16*>(ws_base + p.ws_off_k);
    s.ws_v     = reinterpret_cast<__gm__ bf16*>(ws_base + p.ws_off_v);
    s.ws_gate  = reinterpret_cast<__gm__ bf16*>(((p.gate_rank > 0u) ? slot_base : ws_base) + p.ws_off_gate);
    s.ws_yg_fp8   = reinterpret_cast<__gm__ fp8*>(slot_base + p.ws_off_yg_fp8);
    s.ws_yg_scale = slot_base + p.ws_off_yg_scale;
    return s;
}

// Note: is_dense_uniform_2d_slow / is_dense_uniform_2d are canonically defined in mega_kda_hw_guards.h (G1/G8).

#if MKDA_ENABLE_TP
// 1-line UB-DCCI Vector SIMD reduction for n12_b128_pc_tier_tp on AIV:
//   - PIPE_V reads ub_acc/ub_ssm/ub_ring directly from UB (ZERO scalar UB DCCI on 1024-1536B!).
//   - Writes 5 summary int32s into a SINGLE 32B UB line at dst5 (UB offset 960).
//   - 100% bit-exact parity with AIC scalar scan across all tiers (0, 1, 2, 3), OOB, pad==0, separate ring.
static __simd_vf__ void tp_pc_tier_reduce_vf(
    __ubuf__ int32_t* dst5,
    __ubuf__ int32_t* ub_acc,
    __ubuf__ int32_t* ub_ssm,
    __ubuf__ int32_t* ub_ring,
    int32_t cap,
    uint32_t min_ok,
    uint32_t rec_span,
    uint32_t ring_span
) {
    const vector_bool m64 = asc_create_mask_b32(PAT_ALL);
    const vector_int32_t vzero = asc_duplicate_scalar(0);
    const vector_int32_t vcap  = asc_duplicate_scalar(cap);
    const vector_uint32_t vmin = asc_duplicate_scalar(min_ok);

    vector_int32_t a0 = asc_loadalign(ub_acc);
    vector_int32_t a1 = asc_loadalign(ub_acc + 64);

    vector_int32_t raw_min = asc_reduce_min(asc_min(a0, a1, m64), m64);
    vector_int32_t raw_max = asc_reduce_max(asc_max(a0, a1, m64), m64);
    vector_int32_t raw_sum = asc_reduce_sum(asc_add(a0, a1, m64), m64);

    vector_uint32_t s0 = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(ub_ssm));
    vector_uint32_t s1 = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(ub_ssm + 64));
    vector_uint32_t r0 = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(ub_ring));
    vector_uint32_t r1 = asc_loadalign(reinterpret_cast<__ubuf__ uint32_t*>(ub_ring + 64));

    vector_bool ok_s0 = asc_lt_scalar(asc_sub(s0, vmin, m64), rec_span, m64);
    vector_bool ok_s1 = asc_lt_scalar(asc_sub(s1, vmin, m64), rec_span, m64);
    vector_bool ok_r0 = asc_lt_scalar(asc_sub(r0, vmin, m64), ring_span, m64);
    vector_bool ok_r1 = asc_lt_scalar(asc_sub(r1, vmin, m64), ring_span, m64);
    vector_bool ok_a0 = asc_gt_scalar(a0, 0, m64);
    vector_bool ok_a1 = asc_gt_scalar(a1, 0, m64);

    vector_bool act0 = asc_and(ok_a0, asc_and(ok_s0, ok_r0, m64), m64);
    vector_bool act1 = asc_and(ok_a1, asc_and(ok_s1, ok_r1, m64), m64);

    vector_int32_t c0 = asc_select(asc_min(a0, vcap, m64), vzero, act0);
    vector_int32_t c1 = asc_select(asc_min(a1, vcap, m64), vzero, act1);

    vector_int32_t act_max = asc_reduce_max(asc_max(c0, c1, m64), m64);
    vector_int32_t act_sum = asc_reduce_sum(asc_add(c0, c1, m64), m64);

    asc_storealign_1st(dst5 + 0, raw_min);
    asc_storealign_1st(dst5 + 1, raw_max);
    asc_storealign_1st(dst5 + 2, raw_sum);
    asc_storealign_1st(dst5 + 3, act_max);
    asc_storealign_1st(dst5 + 4, act_sum);
    asc_mem_bar(VST_VLD);
}

static __aicore__ __attribute__((noinline)) int32_t n12_b128_pc_tier_tp_aiv_ub(
    const MegaKdaParams& p,
    uint32_t* out_uniform_acc
) {
    if ASC_IS_AIV {
        const uint32_t min_ok = (p.pad_slot_id < 0) ? 0u : static_cast<uint32_t>(p.pad_slot_id + 1);
        uint32_t rec_lim  = (p.rec_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.rec_pool_size;
        uint32_t ring_lim = (p.ring_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.ring_pool_size;
        if (rec_lim <= min_ok || ring_lim <= min_ok) return 0;
        const uint32_t rec_span  = rec_lim - min_ok;
        const uint32_t ring_span = ring_lim - min_ok;
        const int32_t cap = static_cast<int32_t>(p.replayssm_cache_len);
        const bool has_sep_ring = (p.replayssm_ring_indices != nullptr &&
                                   p.replayssm_ring_indices != p.ssm_state_indices);

        // Issue GM->UB DMA burst immediately (bypasses scalar L1D; ZERO prologue GM DCCI needed!).
        asc_copy_gm2ub_align(
            ub_ptr<uint8_t>(1024ull),
            to_gm_ptr<uint8_t>(p.num_accepted_tokens),
            1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        asc_copy_gm2ub_align(
            ub_ptr<uint8_t>(1536ull),
            to_gm_ptr<uint8_t>(p.ssm_state_indices),
            1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        if (has_sep_ring) {
            asc_copy_gm2ub_align(
                ub_ptr<uint8_t>(2048ull),
                to_gm_ptr<uint8_t>(p.replayssm_ring_indices),
                1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        }
        // Invalidate ONLY ONE 32B UB scalar cacheline (ub[960]) in parallel with MTE2 DMA!
        asc_ub_dcci_single(ub_ptr<uint8_t>(960ull));
        dsb(mem_dsb_t::DSB_UB);
        pipe_sync<PIPE_S, PIPE_V>(0u);
        pipe_sync<PIPE_MTE2, PIPE_V>(0u);

        tp_pc_tier_reduce_vf(
            ub_ptr<int32_t>(960ull),
            ub_ptr<int32_t>(1024ull),
            ub_ptr<int32_t>(1536ull),
            has_sep_ring ? ub_ptr<int32_t>(2048ull) : ub_ptr<int32_t>(1536ull),
            cap, min_ok, rec_span, ring_span);
        pipe_sync<PIPE_V, PIPE_S>(0u);

        __ubuf__ const int32_t* res = ub_ptr<int32_t>(960ull);
        const int32_t raw_min = res[0];
        const int32_t raw_max = res[1];
        const int32_t raw_sum = res[2];
        const int32_t act_max = res[3];
        const int32_t act_sum = res[4];

        if (raw_min == raw_max && raw_min > 0 && out_uniform_acc != nullptr) {
            int32_t a0 = (raw_min > cap) ? cap : raw_min;
#if MKDA_ENABLE_TP_GEN
            if (a0 >= 1 && a0 <= 8) {
#else
            if (a0 >= 1 && a0 <= 6) {
#endif
                *out_uniform_acc = static_cast<uint32_t>(a0);
            }
        }
#if MKDA_ENABLE_TP_GEN
        if (raw_min >= 0 && raw_max <= 8) {
            if (raw_max == 0 || act_max == 0) return 0;
            return (raw_sum >= 500) ? 2 : 1;
        }
        if (act_max >= 9) return 3;
#else
        if (raw_min >= 0 && raw_max <= 6) {
            if (raw_max == 0 || act_max == 0) return 0;
            return (raw_sum >= 500) ? 2 : 1;
        }
        if (act_max >= 7) return 3;
#endif
        if (act_sum >= 500) return 2;
        return (act_sum > 0) ? 1 : 0;
    }
    return 0;
}

// Ultra-fast 64-bit 8-way unrolled PC tier scan (~0.15 us across a0..a6).
// Returns: 0 (all acc==0), 1 (max_a in 1..3), 2 (max_a in 4..6), 3 (max_a >= 7 -> legacy PC fallback).
// Optional out_uniform_acc: set to clamped acc (1..6) ONLY when all 128 num_accepted_tokens are
// strictly identical and positive (zero extra GM loads; 0 on any hole or mixed pending).
__aicore__ inline int32_t n12_b128_pc_tier_tp(const MegaKdaParams& p, uint32_t* out_uniform_acc = nullptr) {
    if (out_uniform_acc != nullptr) *out_uniform_acc = 0u;
    if (p.replayssm_enabled == 0u || p.num_accepted_tokens == nullptr || p.num_acc_len == 0u) return 0;
    const uint32_t lim = (p.num_acc_len < 128u) ? p.num_acc_len : 128u;
    const int32_t cap = static_cast<int32_t>(p.replayssm_cache_len);
    const bool is_i64 = (p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u;
    if ASC_IS_AIV {
        if ((!is_i64) && (lim == 128u) &&
            (p.query_start_loc == nullptr) && (p.S > 0u) &&
            (p.ssm_state_indices != nullptr) && (p.ssm_idx_len >= 128u) &&
            ((p.idx_i64_mask & (MKDA_I64_SSM_IDX | MKDA_I64_RING_IDX)) == 0u) &&
            (p.pad_slot_id < 0x7FFFFFFF) &&
            ((reinterpret_cast<uint64_t>(p.num_accepted_tokens) & 7ull) == 0ull) &&
            ((reinterpret_cast<uint64_t>(p.ssm_state_indices) & 7ull) == 0ull) &&
            (p.replayssm_ring_indices == nullptr ||
             p.replayssm_ring_indices == p.ssm_state_indices ||
             (p.ring_idx_len >= 128u && ((reinterpret_cast<uint64_t>(p.replayssm_ring_indices) & 7ull) == 0ull)))) {
            return n12_b128_pc_tier_tp_aiv_ub(p, out_uniform_acc);
        }
    }
    if ((!is_i64) && (lim == 128u) && ((reinterpret_cast<uint64_t>(p.num_accepted_tokens) & 7ull) == 0ull)) {
        __gm__ const uint64_t* acc64 = reinterpret_cast<__gm__ const uint64_t*>(p.num_accepted_tokens);
        const uint64_t a0_64 = acc64[0];
        uint64_t or_all = a0_64;
        uint64_t diff_all = 0ull;
        uint64_t sum64 = 0ull;
        uint64_t has7_64 = 0ull;
        for (uint32_t c = 0u; c < 64u; c += 8u) {
            const uint64_t v0 = acc64[c];
            const uint64_t v1 = acc64[c + 1u];
            const uint64_t v2 = acc64[c + 2u];
            const uint64_t v3 = acc64[c + 3u];
            const uint64_t v4 = acc64[c + 4u];
            const uint64_t v5 = acc64[c + 5u];
            const uint64_t v6 = acc64[c + 6u];
            const uint64_t v7 = acc64[c + 7u];
            or_all   |= (v0 | v1 | v2 | v3 | v4 | v5 | v6 | v7);
            diff_all |= ((v0 ^ a0_64) | (v1 ^ a0_64) | (v2 ^ a0_64) | (v3 ^ a0_64) |
                         (v4 ^ a0_64) | (v5 ^ a0_64) | (v6 ^ a0_64) | (v7 ^ a0_64));
            sum64    += (v0 + v1 + v2 + v3) + (v4 + v5 + v6 + v7);
#if MKDA_ENABLE_TP_GEN
            auto gt8 = [](uint64_t x) -> uint64_t {
                return (x & 0x0000000800000008ull) &
                       (((x & 0x0000000700000007ull) + 0x0000000700000007ull) & 0x0000000800000008ull);
            };
            has7_64  |= gt8(v0) | gt8(v1) | gt8(v2) | gt8(v3) | gt8(v4) | gt8(v5) | gt8(v6) | gt8(v7);
#else
            has7_64  |= ((v0 & (v0 >> 1) & (v0 >> 2)) | (v1 & (v1 >> 1) & (v1 >> 2)) |
                         (v2 & (v2 >> 1) & (v2 >> 2)) | (v3 & (v3 >> 1) & (v3 >> 2)) |
                         (v4 & (v4 >> 1) & (v4 >> 2)) | (v5 & (v5 >> 1) & (v5 >> 2)) |
                         (v6 & (v6 >> 1) & (v6 >> 2)) | (v7 & (v7 >> 1) & (v7 >> 2)));
#endif
        }
        const uint32_t or32 = static_cast<uint32_t>(or_all) | static_cast<uint32_t>(or_all >> 32);
        if (or32 == 0u) return 0;
        const uint32_t lo0 = static_cast<uint32_t>(a0_64);
        const uint32_t hi0 = static_cast<uint32_t>(a0_64 >> 32);
        const bool is_uniform_raw = (lo0 == hi0) && (diff_all == 0ull);
        if (out_uniform_acc != nullptr) {
            if (is_uniform_raw) {
                int32_t a0 = static_cast<int32_t>(lo0);
                if (a0 > 0) {
                    if (a0 > cap) a0 = cap;
#if MKDA_ENABLE_TP_GEN
                    if (a0 >= 1 && a0 <= 8) {
#else
                    if (a0 >= 1 && a0 <= 6) {
#endif
                        *out_uniform_acc = static_cast<uint32_t>(a0);
                    }
                }
            }
        }
#if MKDA_ENABLE_TP_GEN
        if ((or32 & ~15u) == 0u && (has7_64 == 0ull)) {
#else
        if ((or32 & ~7u) == 0u && ((has7_64 & 0x0000000100000001ull) == 0ull)) {
#endif
            // Every acc is strictly in 0..6 (tier==3 impossible; zero carry across 32-bit halves in sum64).
            // Workload-sum tiering (sum_acc >= 500 -> Tier-2 concurrent AG||PC; < 500 -> Tier-1 K-slice AG0||Q0 + 64-AIV PC)
            // prevents realistic mixed/SGLang batches (avg ~2.5-3.0, max=6) from being trapped in Tier-2!
            // Deterministic across AIC & AIV; tier 1 vs 2 is purely a schedule choice with bit-exact parity.
            const uint32_t raw_sum = static_cast<uint32_t>(sum64) + static_cast<uint32_t>(sum64 >> 32);
            const int32_t target_tier = (raw_sum >= 500u) ? 2 : 1;
            const bool fast_32b =
                (p.query_start_loc == nullptr) && (p.S > 0u) &&
                (p.ssm_state_indices != nullptr) && (p.ssm_idx_len >= 128u) &&
                (p.replayssm_ring_indices == nullptr ||
                 (p.replayssm_ring_indices == p.ssm_state_indices && p.ring_idx_len >= 128u)) &&
                ((p.idx_i64_mask & (MKDA_I64_SSM_IDX | MKDA_I64_RING_IDX)) == 0u) &&
                (p.pad_slot_id < 0x7FFFFFFF);
            if (fast_32b) {
                uint32_t pool_lim = (p.rec_pool_size < p.ring_pool_size) ? p.rec_pool_size : p.ring_pool_size;
                if (pool_lim > 0x7FFFFFFFu) pool_lim = 0x7FFFFFFFu;
                const uint32_t min_ok = (p.pad_slot_id < 0) ? 0u : static_cast<uint32_t>(p.pad_slot_id + 1);
                if (pool_lim <= min_ok) return 0;
                const uint32_t span = pool_lim - min_ok;
                __gm__ const int32_t* acc32 = reinterpret_cast<__gm__ const int32_t*>(p.num_accepted_tokens);
                __gm__ const int32_t* ss32  = reinterpret_cast<__gm__ const int32_t*>(p.ssm_state_indices);
                for (uint32_t bb = 0u; bb < 128u; ++bb) {
                    if (acc32[bb] > 0 && (static_cast<uint32_t>(ss32[bb]) - min_ok) < span) {
                        return target_tier;
                    }
                }
                return 0;
            }
            for (uint32_t bb = 0u; bb < 128u; ++bb) {
                if (vec::load_num_acc(p, bb) > 0 &&
                    vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
                    vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
                    return target_tier;
                }
            }
            return 0;
        }
    }
    uint32_t sum_acc = 0u;
    for (uint32_t bb = 0u; bb < lim; ++bb) {
        int32_t acc = vec::load_num_acc(p, bb);
        if (acc > 0 &&
            vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
            vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
            if (acc > cap) acc = cap;
#if MKDA_ENABLE_TP_GEN
            if (acc >= 9) return 3;
#else
            if (acc >= 7) return 3;
#endif
            sum_acc += static_cast<uint32_t>(acc);
        }
    }
    if (sum_acc >= 500u) return 2;
    return (sum_acc > 0u) ? 1 : 0;
}

#if MKDA_ENABLE_TP_GEN
__aicore__ inline int32_t n12_b64_pc_tier_tp(const MegaKdaParams& p, uint32_t* out_uniform_acc = nullptr) {
    if (out_uniform_acc != nullptr) *out_uniform_acc = 0u;
    if (p.replayssm_enabled == 0u || p.num_accepted_tokens == nullptr || p.num_acc_len == 0u) return 0;
    const uint32_t lim = (p.num_acc_len < p.B) ? p.num_acc_len : p.B;
    const int32_t cap = static_cast<int32_t>(p.replayssm_cache_len);
    int32_t first_raw = vec::load_num_acc(p, 0u);
    bool all_same = (lim == p.B) && (first_raw > 0);
    bool any_active = false;
    int32_t max_active = 0;
    for (uint32_t bb = 0u; bb < lim; ++bb) {
        const int32_t raw_acc = vec::load_num_acc(p, bb);
        if (raw_acc != first_raw) all_same = false;
        if (raw_acc > 0 &&
            vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
            vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
            any_active = true;
            const int32_t clamped = (raw_acc > cap) ? cap : raw_acc;
            if (clamped > max_active) max_active = clamped;
        }
    }
    if (all_same && out_uniform_acc != nullptr) {
        const int32_t a0 = (first_raw > cap) ? cap : first_raw;
        if (a0 >= 1 && a0 <= 8) {
            *out_uniform_acc = static_cast<uint32_t>(a0);
        }
    }
    if (!any_active) return 0;
    return (max_active >= 9) ? 3 : 1;
}
#if MKDA_ENABLE_TP_GEN
static __aicore__ __attribute__((noinline)) int32_t n12_b128_pc_tier_tp_s8_aiv_ub(
    const MegaKdaParams& p,
    uint32_t* out_uniform_acc,
    uint32_t* out_act_sum
) {
    if ASC_IS_AIV {
        const uint32_t min_ok = (p.pad_slot_id < 0) ? 0u : static_cast<uint32_t>(p.pad_slot_id + 1);
        uint32_t rec_lim  = (p.rec_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.rec_pool_size;
        uint32_t ring_lim = (p.ring_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.ring_pool_size;
        if (rec_lim <= min_ok || ring_lim <= min_ok) return 0;
        const uint32_t rec_span  = rec_lim - min_ok;
        const uint32_t ring_span = ring_lim - min_ok;
        const int32_t cap = static_cast<int32_t>(p.replayssm_cache_len);
        const bool has_sep_ring = (p.replayssm_ring_indices != nullptr &&
                                   p.replayssm_ring_indices != p.ssm_state_indices);

        asc_copy_gm2ub_align(
            ub_ptr<uint8_t>(1024ull),
            to_gm_ptr<uint8_t>(p.num_accepted_tokens),
            1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        asc_copy_gm2ub_align(
            ub_ptr<uint8_t>(1536ull),
            to_gm_ptr<uint8_t>(p.ssm_state_indices),
            1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        if (has_sep_ring) {
            asc_copy_gm2ub_align(
                ub_ptr<uint8_t>(2048ull),
                to_gm_ptr<uint8_t>(p.replayssm_ring_indices),
                1u, 512u, 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 512ull, 512ull);
        }
        pipe_sync<PIPE_MTE2, PIPE_V>(0u);

        __ubuf__ int32_t* ub_acc  = ub_ptr<int32_t>(1024ull);
        __ubuf__ int32_t* ub_ssm  = ub_ptr<int32_t>(1536ull);
        __ubuf__ int32_t* ub_ring = has_sep_ring ? ub_ptr<int32_t>(2048ull) : ub_ssm;
        __ubuf__ int32_t* ub_dst  = ub_ptr<int32_t>(960ull);
        tp_pc_tier_reduce_vf(ub_dst, ub_acc, ub_ssm, ub_ring, cap, min_ok, rec_span, ring_span);
        pipe_sync<PIPE_V, PIPE_S>(0u);
        asc_ub_dcci_single(ub_dst);
        asc_sync();

        __ubuf__ const int32_t* res = ub_ptr<int32_t>(960ull);
        const int32_t raw_min = res[0];
        const int32_t raw_max = res[1];
        const int32_t act_max = res[3];
        const int32_t act_sum = res[4];
        if (out_act_sum != nullptr) {
            *out_act_sum = (act_sum > 0) ? static_cast<uint32_t>(act_sum) : 0u;
        }
        if (act_max <= 0) return 0;
        if (raw_min == raw_max && raw_min > 0 && out_uniform_acc != nullptr) {
            int32_t a0 = (raw_min > cap) ? cap : raw_min;
            if (a0 >= 1 && a0 <= 8) {
                *out_uniform_acc = static_cast<uint32_t>(a0);
            }
        }
        return (act_max <= 8) ? 1 : 2;
    }
    return 0;
}

// 100% AIC == AIV equivalent S=8 PC tier classifier:
//   0: no active sequence has acc > 0 (a0, [0]*8, OOB)
//   1: 1 <= act_max <= 8 (all active sequences fit in-place BF16 chunk replay acc<=8!)
//   2: act_max > 8 (defensive fallback when cache_len > 8 and caller passes acc >= 9)
__aicore__ inline int32_t n12_b128_pc_tier_tp_s8(
    const MegaKdaParams& p,
    uint32_t* out_uniform_acc = nullptr,
    uint32_t* out_act_sum = nullptr
) {
    if (out_uniform_acc != nullptr) *out_uniform_acc = 0u;
    if (out_act_sum != nullptr) *out_act_sum = 0u;
    if (p.replayssm_enabled == 0u || p.num_accepted_tokens == nullptr || p.num_acc_len == 0u || p.replayssm_cache_len == 0u) {
        return 0;
    }
    const uint32_t lim = (p.num_acc_len < 128u) ? p.num_acc_len : 128u;
    const int32_t cap = static_cast<int32_t>(p.replayssm_cache_len);
    const bool is_i64 = (p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u;
    if ASC_IS_AIV {
        if ((!is_i64) && (lim == 128u) &&
            (p.query_start_loc == nullptr) && (p.S > 0u) &&
            (p.ssm_state_indices != nullptr) && (p.ssm_idx_len >= 128u) &&
            ((p.idx_i64_mask & (MKDA_I64_SSM_IDX | MKDA_I64_RING_IDX)) == 0u) &&
            (p.pad_slot_id < 0x7FFFFFFF) &&
            ((reinterpret_cast<uint64_t>(p.num_accepted_tokens) & 7ull) == 0ull) &&
            ((reinterpret_cast<uint64_t>(p.ssm_state_indices) & 7ull) == 0ull) &&
            (p.replayssm_ring_indices == nullptr ||
             p.replayssm_ring_indices == p.ssm_state_indices ||
             (p.ring_idx_len >= 128u && ((reinterpret_cast<uint64_t>(p.replayssm_ring_indices) & 7ull) == 0ull)))) {
            return n12_b128_pc_tier_tp_s8_aiv_ub(p, out_uniform_acc, out_act_sum);
        }
    }
    uint32_t rec_lim  = (p.rec_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.rec_pool_size;
    uint32_t ring_lim = (p.ring_pool_size > 0x7FFFFFFFu) ? 0x7FFFFFFFu : p.ring_pool_size;
    const uint32_t min_ok = (p.pad_slot_id < 0) ? 0u : static_cast<uint32_t>(p.pad_slot_id + 1);
    if (rec_lim <= min_ok || ring_lim <= min_ok) return 0;

    int32_t act_max = 0;
    uint32_t act_sum = 0u;
    int32_t raw_first = (lim == 128u) ? vec::load_num_acc(p, 0u) : -1;
    bool all_same_raw = (lim == 128u) && (raw_first > 0);
    for (uint32_t bb = 0u; bb < lim; ++bb) {
        const int32_t raw_a = vec::load_num_acc(p, bb);
        if (raw_a != raw_first) all_same_raw = false;
        if (raw_a > 0) {
            const int32_t sslot = vec::load_ssm_slot(p, bb, bb);
            const int32_t rslot = vec::load_ring_slot(p, bb);
            if (vec::is_valid_pool_slot(sslot, p.pad_slot_id, rec_lim) &&
                vec::is_valid_pool_slot(rslot, p.pad_slot_id, ring_lim)) {
                const int32_t ca = (raw_a > cap) ? cap : raw_a;
                if (ca > act_max) act_max = ca;
                act_sum += static_cast<uint32_t>(ca);
            }
        }
    }
    if (out_act_sum != nullptr) *out_act_sum = act_sum;
    if (act_max <= 0) return 0;
    if (all_same_raw && out_uniform_acc != nullptr) {
        const int32_t a0 = (raw_first > cap) ? cap : raw_first;
        if (a0 >= 1 && a0 <= 8) *out_uniform_acc = static_cast<uint32_t>(a0);
    }
    return (act_max <= 8) ? 1 : 2;
}
#endif
#endif

__aicore__ inline void gm_dcache_invalidate_aiv_tp(const MegaKdaParams& p) {
    const uint64_t ssm_elem  = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u) ? 8ull : 4ull;
    const uint64_t conv_elem = ((p.idx_i64_mask & MKDA_I64_CONV_IDX) != 0u) ? 8ull : 4ull;
    const uint64_t ssm_n     = (p.ssm_idx_len > p.B) ? static_cast<uint64_t>(p.ssm_idx_len) : static_cast<uint64_t>(p.B);
    const uint64_t conv_n    = (p.conv_idx_len > p.B) ? static_cast<uint64_t>(p.conv_idx_len) : static_cast<uint64_t>(p.B);
    gm_dcache_invalidate_range(p.ssm_state_indices, ssm_n * ssm_elem);
    gm_dcache_invalidate_range(p.conv_state_indices, conv_n * conv_elem);
    if (p.initial_state_indices != nullptr) {
        const uint64_t ini_elem = ((p.idx_i64_mask & MKDA_I64_INIT_IDX) != 0u) ? 8ull : 4ull;
        const uint64_t ini_n    = (p.init_idx_len > p.B) ? static_cast<uint64_t>(p.init_idx_len) : static_cast<uint64_t>(p.B);
        gm_dcache_invalidate_range(p.initial_state_indices, ini_n * ini_elem);
    }
    if (p.query_start_loc != nullptr) {
        const uint64_t qsl_elem = ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.query_start_loc, static_cast<uint64_t>(p.query_start_loc_b + 1u) * qsl_elem);
    }
    if (p.num_accepted_tokens != nullptr) {
        const uint64_t acc_elem = ((p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u) ? 8ull : 4ull;
        const uint64_t acc_n    = (p.num_acc_len > p.B) ? static_cast<uint64_t>(p.num_acc_len) : static_cast<uint64_t>(p.B);
        gm_dcache_invalidate_range(p.num_accepted_tokens, acc_n * acc_elem);
    }
    if (p.conv_num_accepted_tokens != nullptr) {
        const uint64_t cacc_elem = ((p.idx_i64_mask & MKDA_I64_CONV_ACC) != 0u) ? 8ull : 4ull;
        const uint64_t cacc_n    = (p.conv_acc_len > p.B) ? static_cast<uint64_t>(p.conv_acc_len) : static_cast<uint64_t>(p.B);
        gm_dcache_invalidate_range(p.conv_num_accepted_tokens, cacc_n * cacc_elem);
    }
    if (p.replayssm_ring_indices != nullptr && p.replayssm_ring_indices != p.ssm_state_indices) {
        const uint64_t ring_elem = ((p.idx_i64_mask & MKDA_I64_RING_IDX) != 0u) ? 8ull : 4ull;
        const uint64_t ring_n    = (p.ring_idx_len > p.B) ? static_cast<uint64_t>(p.ring_idx_len) : static_cast<uint64_t>(p.B);
        gm_dcache_invalidate_range(p.replayssm_ring_indices, ring_n * ring_elem);
    }
    if (p.replayssm_track_indices != nullptr) {
        const uint64_t trk_elem = ((p.idx_i64_mask & MKDA_I64_TRACK_IDX) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.replayssm_track_indices, static_cast<uint64_t>(p.B) * trk_elem);
    }
    if (p.replayssm_steps_to_track != nullptr) {
        const uint64_t stp_elem = ((p.idx_i64_mask & MKDA_I64_TRACK_STEP) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.replayssm_steps_to_track, static_cast<uint64_t>(p.B) * stp_elem);
    }
    if (p.seq_gather_src != nullptr) {
        const uint64_t sgs_elem = ((p.idx_i64_mask & MKDA_I64_SEQ_GATHER_SRC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.seq_gather_src, static_cast<uint64_t>(p.B) * sgs_elem);
    }
    if (p.seq_gather_dst != nullptr) {
        const uint64_t sgd_elem = ((p.idx_i64_mask & MKDA_I64_SEQ_GATHER_DST) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.seq_gather_dst, static_cast<uint64_t>(p.tp_b_out_local) * sgd_elem);
    }
    if (p.seq_pad_mask != nullptr) {
        gm_dcache_invalidate_range(p.seq_pad_mask, static_cast<uint64_t>(p.B));
    }
    if (p.seq_out_zero_mask != nullptr) {
        gm_dcache_invalidate_range(p.seq_out_zero_mask, static_cast<uint64_t>(p.B));
    }
    if (p.A_log != nullptr) {
        gm_dcache_invalidate_range(p.A_log, static_cast<uint64_t>(p.N) * 4ull);
    }
    asc_sync();
}

__aicore__ inline void tp_dcci_pc_meta_and_alog(const MegaKdaParams& p) {
    const uint64_t b_bytes = static_cast<uint64_t>(p.B) * 4ull;
    gm_dcache_invalidate_range(p.ssm_state_indices, b_bytes);
    gm_dcache_invalidate_range(p.num_accepted_tokens, b_bytes);
    if (p.replayssm_ring_indices != nullptr && p.replayssm_ring_indices != p.ssm_state_indices) {
        gm_dcache_invalidate_range(p.replayssm_ring_indices, b_bytes);
    }
    if (p.A_log != nullptr) {
        gm_dcache_invalidate_range(p.A_log, static_cast<uint64_t>(p.N) * 4ull);
    }
    asc_sync();
}

__aicore__ inline bool tp_can_defer_aiv_dcci(const MegaKdaParams& p) {
#if MKDA_ENABLE_TP_GEN
    constexpr uint32_t DEFER_S = 4u;
#else
    constexpr uint32_t DEFER_S = 6u;
#endif
    if ((p.tp_world_size != 8u) || (p.tp_b_local != 16u) || (p.tp_b_out_local != 16u) ||
        (p.num_cores != 32u) || (p.B != 128u) || (p.S != DEFER_S) || (p.N != 12u) ||
        (p.P != 1536u) || (p.H != 7168u) || (p.group_b != 64u) || (p.num_groups != 2u) ||
        (p.num_slots < 2u) || (p.hidden_is_prequant_fp8 == 0u) || (p.replayssm_enabled == 0u) ||
        (p.rec_state_is_bf16 == 0u) || (p.conv_state_is_fp32 == 1u) ||
        (p.replayssm_track_indices != nullptr) || (p.replayssm_rawv == nullptr) ||
        (p.replayssm_beta == nullptr) || (p.lower_bound < -6.0f) || (p.lower_bound > 0.0f) ||
        (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr) ||
        (p.query_start_loc != nullptr) || (p.pad_slot_id >= 0x7FFFFFFF)) {
        return false;
    }
    if ((p.num_accepted_tokens == nullptr) || (p.num_acc_len < 128u) ||
        (p.ssm_state_indices == nullptr) || (p.ssm_idx_len < 128u) ||
        (p.conv_state_indices == nullptr) || (p.conv_idx_len < 128u) ||
        ((p.idx_i64_mask & (MKDA_I64_NUM_ACC | MKDA_I64_SSM_IDX | MKDA_I64_CONV_IDX | MKDA_I64_RING_IDX)) != 0u) ||
        ((reinterpret_cast<uint64_t>(p.num_accepted_tokens) & 7ull) != 0ull) ||
        ((reinterpret_cast<uint64_t>(p.ssm_state_indices) & 7ull) != 0ull)) {
        return false;
    }
    if (p.replayssm_ring_indices != nullptr && p.replayssm_ring_indices != p.ssm_state_indices) {
        if (p.ring_idx_len < 128u || ((reinterpret_cast<uint64_t>(p.replayssm_ring_indices) & 7ull) != 0ull)) {
            return false;
        }
    }
    auto a512 = [](uint64_t x) -> uint64_t { return (x + 511ull) & ~511ull; };
    const uint64_t raw_slot_b = a512(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
    const uint64_t mat_b      = a512(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
    const uint64_t beta_b     = a512(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
    const uint64_t yg_b       = a512(static_cast<uint64_t>(p.group_rows) * p.P) +
                                a512(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));
    constexpr uint64_t N12_CH0_SLOT_B = 768ull * (cubeh0::KQ2_BYTES + 6144ull + 1024ull);
    const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * N12_CH0_SLOT_B;
    return (p.ws_off_fa_tmp > p.ws_off_raw_qkv) && ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= need_bytes);
}

__aicore__ inline void tp_invalidate_meta_tight(__gm__ const uint8_t* meta_base, const MegaKdaParams& p) {
    const uint64_t b_bytes = static_cast<uint64_t>(p.B) * 4ull;
    if (p.conv_state_indices != nullptr) gm_dcache_invalidate_range(meta_base + 0ull, b_bytes);
    if (p.ssm_state_indices != nullptr)  gm_dcache_invalidate_range(meta_base + 1024ull, b_bytes);
    if (p.initial_state_indices != nullptr) gm_dcache_invalidate_range(meta_base + 2048ull, b_bytes);
    if (p.replayssm_ring_indices != nullptr && p.replayssm_ring_indices != p.ssm_state_indices) {
        gm_dcache_invalidate_range(meta_base + 3072ull, b_bytes);
    }
    if (p.num_accepted_tokens != nullptr) gm_dcache_invalidate_range(meta_base + 4096ull, b_bytes);
    if (p.conv_num_accepted_tokens != nullptr) gm_dcache_invalidate_range(meta_base + 5120ull, b_bytes);
    if (p.query_start_loc != nullptr) gm_dcache_invalidate_range(meta_base + 6144ull, static_cast<uint64_t>(p.B + 1u) * 4ull);
    asc_sync();
}

__aicore__ inline void tp_aic_invalidate_sym(const MegaKdaParams& p) {
    if (p.tp_world_size > 1u) {
        gm_dcache_invalidate_range(p.tp_peer_sym_ptrs, static_cast<uint64_t>(p.tp_world_size) * 8ull);
        gm_dcache_invalidate_range(p.tp_epoch, 64ull);
        asc_sync();
        const uint64_t my_sym = to_gm_ptr<const uint64_t>(p.tp_peer_sym_ptrs)[p.tp_rank];
        gm_dcache_invalidate_range(reinterpret_cast<__gm__ const void*>(my_sym), 128ull);
        asc_sync();
    }
}

__aicore__ inline __gm__ bf16* tp_resolve_partial_ptr(const MegaKdaParams& p) {
    const uint64_t my_sym = to_gm_ptr<const uint64_t>(p.tp_peer_sym_ptrs)[p.tp_rank];
    const uint64_t cur_ep = to_gm_ptr<const uint64_t>(p.tp_epoch)[0] + 1ull;
    const uint64_t off_p  = reinterpret_cast<__gm__ const uint64_t*>(my_sym)[5u + (cur_ep & 1ull)];
    return reinterpret_cast<__gm__ bf16*>(my_sym + off_p);
}
#endif

__aicore__ inline __gm__ const fp8* get_x_fp8_ptr(const MegaKdaParams& p) {
#if MKDA_ENABLE_TP
    if (p.tp_world_size > 1u) {
        return reinterpret_cast<__gm__ const fp8*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_fp8);
    }
#endif
#if MKDA_ENABLE_SEQ_GATHER
    if (p.seq_gather_src != nullptr) {
        return reinterpret_cast<__gm__ const fp8*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_fp8);
    }
#endif
    if (p.hidden_is_prequant_fp8 != 0u) {
        if (p.hidden_2d_rows == 0u) return to_gm_ptr<const fp8>(p.hidden);
        if (is_dense_uniform_2d(p)) return to_gm_ptr<const fp8>(p.hidden_raw_2d);
    }
    return reinterpret_cast<__gm__ const fp8*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_fp8);
}

__aicore__ inline __gm__ const uint8_t* get_x_scale_ptr(const MegaKdaParams& p) {
#if MKDA_ENABLE_TP
    if (p.tp_world_size > 1u) {
        return to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_scale;
    }
#endif
#if MKDA_ENABLE_SEQ_GATHER
    if (p.seq_gather_src != nullptr) {
        return to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_scale;
    }
#endif
    if (p.hidden_is_prequant_fp8 != 0u) {
        if (p.hidden_2d_rows == 0u) return to_gm_ptr<const uint8_t>(p.hidden_scale);
        if (is_dense_uniform_2d(p)) return to_gm_ptr<const uint8_t>(p.hidden_scale_raw_2d);
    }
    return to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_x_scale;
}

__aicore__ inline __gm__ bf16* get_out_ptr(const MegaKdaParams& p, bool uniform_2d) {
#if MKDA_ENABLE_TP
    if (p.tp_world_size > 1u) {
        return tp_resolve_partial_ptr(p);
    }
#endif
#if MKDA_ENABLE_SEQ_GATHER
    if (p.seq_gather_dst != nullptr || p.seq_gather_src != nullptr) {
        return to_gm_ptr<bf16>(p.output);
    }
#endif
    return to_gm_ptr<bf16>(uniform_2d ? p.output_raw_2d : p.output);
}

__aicore__ inline __gm__ float* get_raw_qkv_ptr(const MegaKdaParams& p) {
    return reinterpret_cast<__gm__ float*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv);
}

__aicore__ inline __gm__ bf16* get_ga_tmp_ptr(const MegaKdaParams& p) {
    return reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_ga_tmp);
}

// Select QKV N-tile width in {128, 256, 384} (1, 2, or 3 contiguous 128-col channels).
// N=384 works for ALL M <= 128 (full 512 KB double-buffered L1 KC=256!), cutting hidden reads 1.5x!
__aicore__ inline uint32_t select_qkv_cols(
    uint32_t m_tiles, uint32_t N, uint32_t num_cores, bool qkv_sliced = false
) {
    const uint32_t total_128 = 3u * N;
    const bool div3 = qkv_sliced ? ((N % 3u) == 0u) : ((total_128 % 3u) == 0u);
    const bool div2 = qkv_sliced ? ((N % 2u) == 0u) : ((total_128 % 2u) == 0u);
    if (div3 && (m_tiles * total_128 >= num_cores * 2u)) {
        return 3u;  // N_tile = 384
    }
    if (div2 && (m_tiles * total_128 > num_cores)) {
        return 2u;  // N_tile = 256
    }
    return 1u;      // N_tile = 128 (saturates all cores for TP16 mb=1!)
}

__aicore__ inline uint32_t select_z_cols(
    uint32_t m_tiles, uint32_t N, uint32_t num_qkv_tasks, uint32_t num_cores
) {
    if ((N % 3u) == 0u && (num_qkv_tasks + m_tiles * N >= num_cores * 2u)) {
        return 3u;
    }
    if ((N % 2u) == 0u && (num_qkv_tasks + m_tiles * N > num_cores)) {
        return 2u;
    }
    return 1u;
}

// =============================================================================
// Pure-AIC Bal28 16-Fractal-Balanced Dual-M QKV -> [rows_g, 3*P] FP32 ws_raw_qkv
//   + Parallel Wave-0 Aux (Beta + Fa -> L1 -> Fb)
//   Runs in Step A on AIC (in parallel with AIV Recurrent) AND in Multi-Group Prologue!
//   - When m_tiles >= 2 && even: partitions 3*P (in 16-col fractals) across all
//     available QKV cores (e.g., 24 cores x 192 cols for TP16, 26 cores x 176/192 cols
//     for TP8, 26 cores x 2*(176/192) cols for TP4) while the remaining m_tiles cores
//     run Aux in parallel -> 327-344 TFLOPS, 2.0x fewer W_qkv reads, ~0 us ND-vs-NZ gap!
//   - Fallback (m_tiles == 1 or odd): Single-M N_tile in {128, 256, 384}.
// =============================================================================
template <bool WeightND = false, bool WeightMXFP8 = false>
__aicore__ inline asc_load_l2_cache_mode select_weight_l2_mode(const MegaKdaParams& p) {
    if ((p.runtime_flags & MKDA_FLAG_L2_WEIGHT_PERSIST) != 0u) {
        return asc_load_l2_cache_mode::NORMAL_PERSISTENT;
    }
    // For TP2 (N=48) and DP8/EP64-DP64 TP1 (N=96), W_qkv + W_o = 352-704 MB >> L2:
    //   - MXFP8 WeightND: NOTALLOC_CLEAN avoids L2 tag-keep contention on gm2l1_nd2nz (-0.6..-1.7 us)!
    //   - WeightNZ & BF16: NOTALLOC_KEEP preserves optimal NZ burst & 100% BF16 v6.1 parity!
    if (p.N >= 24u) {
        if constexpr (WeightMXFP8 && WeightND) {
            return asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        }
        if constexpr (WeightMXFP8 && !WeightND) {
            if (p.replayssm_enabled == 0u) {
                const uint64_t bn = static_cast<uint64_t>(p.B) * p.N;
                if ((bn >= 1536ull && bn < 3072ull) || (bn >= 384ull && bn <= 480ull)) {
                    return asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                }
            }
        }
        return asc_load_l2_cache_mode::NOTALLOC_KEEP;
    }
    return asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
}

template <bool WeightND, bool HasLowRankGate = false, bool WeightMXFP8 = false>
__aicore__ inline void aic_run_qkv_and_aux_to_gm_group(
    const MegaKdaParams& p,
    uint32_t g,
    uint32_t slot,
    uint32_t blk
) {
    const uint32_t b_start = g * p.group_b;
    const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
    const uint32_t m_tiles = dev_ceil_div(b_cnt, p.m_tile_seqs);

    const SlotPtrs sp = get_slot_ptrs(p, slot);
    __gm__ float* raw_qkv_gm = get_raw_qkv_ptr(p);
    __gm__ const bf16* hidden_g = to_gm_ptr<const bf16>(p.hidden) + static_cast<uint64_t>(b_start) * p.S * p.H;
    __gm__ const bf16* w_qkv_gm = to_gm_ptr<const bf16>(p.w_qkv);
    __gm__ const fp8*     x_fp8_g = WeightMXFP8 ? (get_x_fp8_ptr(p) + static_cast<uint64_t>(b_start) * p.S * p.H) : nullptr;
    __gm__ const uint8_t* x_sc_g  = WeightMXFP8 ? (get_x_scale_ptr(p) + static_cast<uint64_t>(b_start) * p.S * (p.H >> 5)) : nullptr;
    __gm__ const fp8*     w_qkv_fp8 = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_qkv) : nullptr;
    __gm__ const uint8_t* w_qkv_sc  = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_qkv_scale) : nullptr;
    const uint32_t total_qkv_n = 3u * p.P;
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const bool qkv_sliced = (p.qkv_n_total != p.N) || (p.qkv_head_offset != 0u);
    const uint32_t br_nf = p.P / FRACTAL_W;

    const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode<WeightND, WeightMXFP8>(p);

    // Fast Path: 16-Fractal-Balanced Dual-M across all QKV cores + dedicated Wave-0 Aux cores
    //   - TP16 mb8..32 (144 fracs, 2 M-pairs): 24 QKV cores x 192 cols + 4 dedicated Aux cores
    //   - TP8  mb8..32 (288 fracs, 1 M-pair):  26 QKV cores x 176/192 cols + 2 dedicated Aux cores
    //   - TP4  mb16..32(576 fracs, 1 M-pair):  26 QKV cores x 2*(176/192) cols + 2 dedicated Aux cores
    if ((m_tiles >= 2u) && ((m_tiles & 1u) == 0u) && (p.num_cores >= 4u) &&
        (p.num_cores >= (m_tiles >> 1u))) {
        const uint32_t m_pairs = m_tiles >> 1u;
        const bool parallel_lr_aux =
            HasLowRankGate && (p.N <= 24u) && (p.num_cores >= 2u * m_tiles + 2u * m_pairs);
        const bool parallel_aux = parallel_lr_aux || (p.num_cores >= m_tiles + 2u * m_pairs);
        const uint32_t aux_budget = parallel_lr_aux ? (2u * m_tiles) : (parallel_aux ? m_tiles : 0u);
        const uint32_t qkv_budget = p.num_cores - aux_budget;
        const uint32_t cpm = qkv_budget / m_pairs;
        const uint32_t used_qkv_cores = cpm * m_pairs;

        if (blk < used_qkv_cores) {
            const uint32_t mp_idx  = blk / cpm;
            const uint32_t c_in_mp = blk - mp_idx * cpm;
            const uint32_t total_nf = total_qkv_n / FRACTAL_W;
            const uint32_t nf_start = (total_nf * c_in_mp) / cpm;
            const uint32_t nf_end   = (total_nf * (c_in_mp + 1u)) / cpm;
            const uint32_t nf_mine  = nf_end - nf_start;

            if (nf_mine > 0u) {
                const uint32_t mi0 = mp_idx * 2u;
                const uint32_t mi1 = mi0 + 1u;
                const uint32_t seq0_0 = mi0 * p.m_tile_seqs;
                const uint32_t seq0_1 = mi1 * p.m_tile_seqs;
                const uint32_t mv0 = (((b_cnt - seq0_0) < p.m_tile_seqs) ? (b_cnt - seq0_0) : p.m_tile_seqs) * p.S;
                const uint32_t mv1 = (((b_cnt - seq0_1) < p.m_tile_seqs) ? (b_cnt - seq0_1) : p.m_tile_seqs) * p.S;
                const uint32_t mp0 = dev_ceil_align(mv0, FRACTAL_W);
                const uint32_t mp1 = dev_ceil_align(mv1, FRACTAL_W);
                const uint32_t r0_0 = seq0_0 * p.S;
                const uint32_t r0_1 = seq0_1 * p.S;

                __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
                const uint32_t n_chunks = dev_ceil_div(nf_mine, 16u);
                bool l0c_busy = false;
                for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                    const uint32_t cf0 = nf_start + (nf_mine * ci) / n_chunks;
                    const uint32_t cf1 = nf_start + (nf_mine * (ci + 1u)) / n_chunks;
                    uint32_t sub_cf0 = cf0;
                    while (sub_cf0 < cf1) {
                        uint32_t sub_cf1 = cf1;
                        uint32_t w_n0 = sub_cf0 * FRACTAL_W;
                        const uint32_t local_n0 = sub_cf0 * FRACTAL_W;
                        if (qkv_sliced) {
                            const uint32_t br = sub_cf0 / br_nf;
                            const uint32_t br_end_cf = (br + 1u) * br_nf;
                            if (sub_cf1 > br_end_cf) sub_cf1 = br_end_cf;
                            w_n0 = (br * p.qkv_n_total + p.qkv_head_offset) * HEAD_DIM +
                                   (sub_cf0 - br * br_nf) * FRACTAL_W;
                        }
                        const uint32_t nt = (sub_cf1 - sub_cf0) * FRACTAL_W;
                        sub_cf0 = sub_cf1;
                        if (nt == 0u) continue;

                        if constexpr (WeightMXFP8) {
                            aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                                l0c0, l0c1,
                                x_fp8_g + static_cast<uint64_t>(r0_0) * p.H,
                                x_sc_g  + static_cast<uint64_t>(r0_0) * (p.H >> 5),
                                x_fp8_g + static_cast<uint64_t>(r0_1) * p.H,
                                x_sc_g  + static_cast<uint64_t>(r0_1) * (p.H >> 5),
                                w_qkv_fp8, w_qkv_sc,
                                mv0, mp0, mv1, mp1,
                                w_n0, nt, w_qkv_total_n,
                                0u, p.H, p.H,
                                true, l0c_busy, 0u,
                                a_l2, w_l2);
                        } else {
                            aic_gemm_dual_m_to_l0c<WeightND>(
                                l0c0, l0c1,
                                hidden_g + static_cast<uint64_t>(r0_0) * p.H,
                                hidden_g + static_cast<uint64_t>(r0_1) * p.H,
                                w_qkv_gm,
                                mv0, mp0, mv1, mp1,
                                w_n0, nt, w_qkv_total_n,
                                0u, p.H, p.H,
                                true, l0c_busy, 0u,
                                a_l2, w_l2);
                        }
                        l0c_busy = false;
                        pipe_sync<PIPE_M, PIPE_FIX>(0u);
                        asc_copy_l0c2gm(
                            raw_qkv_gm + static_cast<uint64_t>(r0_0) * total_qkv_n + local_n0,
                            l0c0,
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(mv0),
                            total_qkv_n, static_cast<uint16_t>(mp0),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        asc_copy_l0c2gm(
                            raw_qkv_gm + static_cast<uint64_t>(r0_1) * total_qkv_n + local_n0,
                            l0c1,
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(mv1),
                            total_qkv_n, static_cast<uint16_t>(mp1),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                        l0c_busy = true;
                    }
                }
                if (l0c_busy) {
                    pipe_wait<PIPE_FIX, PIPE_M>(0u);
                    pipe_barrier(PIPE_FIX);
                }
            }
        }

        if (parallel_lr_aux) {
            if constexpr (HasLowRankGate) {
                if (blk >= used_qkv_cores) {
                    const uint32_t aux_idx = blk - used_qkv_cores;
                    if (aux_idx < m_tiles) {
                        const uint32_t mi = aux_idx;
                        const uint32_t seq0 = mi * p.m_tile_seqs;
                        const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                        const uint32_t m_valid = m_seqs * p.S;
                        const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                        if constexpr (WeightMXFP8) {
                            aic_run_fused_aux_tile_mxfp8<WeightND>(
                                p,
                                x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                                sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                                sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                                m_valid, m_pad, a_l2, w_l2);
                        } else {
                            aic_run_fused_aux_tile<WeightND>(
                                p,
                                hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                                sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                                m_valid, m_pad, a_l2, w_l2);
                        }
                    } else {
                        const uint32_t lr_cores = (p.num_cores - used_qkv_cores) - m_tiles;
                        for (uint32_t mi = aux_idx - m_tiles; mi < m_tiles; mi += lr_cores) {
                            const uint32_t seq0 = mi * p.m_tile_seqs;
                            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                            const uint32_t m_valid = m_seqs * p.S;
                            const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                            if constexpr (WeightMXFP8) {
                                aic_run_lowrank_gate_tile_mxfp8<false>(
                                    p,
                                    x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                    x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                                    sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                                    get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                                    m_valid, m_pad, a_l2, w_l2);
                            } else {
                                aic_run_lowrank_gate_tile<false>(
                                    p,
                                    hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                    sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                                    get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                                    m_valid, m_pad, a_l2, w_l2);
                            }
                        }
                    }
                }
            }
        } else if (parallel_aux) {
            if (blk >= used_qkv_cores) {
                const uint32_t aux_cores = p.num_cores - used_qkv_cores;
                for (uint32_t mi = blk - used_qkv_cores; mi < m_tiles; mi += aux_cores) {
                    const uint32_t seq0 = mi * p.m_tile_seqs;
                    const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                    const uint32_t m_valid = m_seqs * p.S;
                    const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                    if constexpr (WeightMXFP8) {
                        aic_run_fused_aux_tile_mxfp8<WeightND>(
                            p,
                            x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                            sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                            sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                            m_valid, m_pad, a_l2, w_l2);
                        if constexpr (HasLowRankGate) {
                            aic_run_lowrank_gate_tile_mxfp8<false>(
                                p,
                                x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                                sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                                get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                                m_valid, m_pad, a_l2, w_l2);
                        }
                    } else {
                        aic_run_fused_aux_tile<WeightND>(
                            p,
                            hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                            sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                            m_valid, m_pad, a_l2, w_l2);
                        if constexpr (HasLowRankGate) {
                            aic_run_lowrank_gate_tile<false>(
                                p,
                                hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                                sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                                get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                                m_valid, m_pad, a_l2, w_l2);
                        }
                    }
                }
            }
        } else {
            for (uint32_t mi = blk; mi < m_tiles; mi += p.num_cores) {
                const uint32_t seq0 = mi * p.m_tile_seqs;
                const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                const uint32_t m_valid = m_seqs * p.S;
                const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                if constexpr (WeightMXFP8) {
                    aic_run_fused_aux_tile_mxfp8<WeightND>(
                        p,
                        x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                        x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                        sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                        sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                        m_valid, m_pad, a_l2, w_l2);
                    if constexpr (HasLowRankGate) {
                        aic_run_lowrank_gate_tile_mxfp8<false>(
                            p,
                            x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                            sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                            get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                            m_valid, m_pad, a_l2, w_l2);
                    }
                } else {
                    aic_run_fused_aux_tile<WeightND>(
                        p,
                        hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                        sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                        sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                        m_valid, m_pad, a_l2, w_l2);
                    if constexpr (HasLowRankGate) {
                        aic_run_lowrank_gate_tile<false>(
                            p,
                            hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                            get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                            m_valid, m_pad, a_l2, w_l2);
                    }
                }
            }
        }
        return;
    }

    // Fast Path 2 (m_tiles == 1, N >= 48, e.g. TP2 N=48 / DP8 & EP64-DP64 TP1 N=96):
    //   27-core 16-fractal balanced Single-M QKV + 1 dedicated parallel Aux core (+ 1 LR Gate core when HasLowRankGate)!
    //   Eliminates wave-4 tail imbalance (96 tasks on 28 cores) & hides Aux/LR-Gate 100%!
    if ((m_tiles == 1u) && (p.N >= 48u) && (p.num_cores >= 4u)) {
        const uint32_t m_valid = b_cnt * p.S;
        const uint32_t m_pad   = dev_ceil_align(m_valid, FRACTAL_W);
        const bool split_lr_core = HasLowRankGate && (p.num_cores >= 6u);
        const uint32_t qkv_cores = split_lr_core ? (p.num_cores - 2u) : (p.num_cores - 1u);

        if (blk < qkv_cores) {
            const uint32_t total_nf = total_qkv_n / FRACTAL_W;
            const uint32_t nf_start = (total_nf * blk) / qkv_cores;
            const uint32_t nf_end   = (total_nf * (blk + 1u)) / qkv_cores;
            const uint32_t nf_mine  = nf_end - nf_start;
            if (nf_mine > 0u) {
                __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
                // m_pad <= 64 fits [64, 384] FP32 = 96 KB <= 128 KB double-buffered L0C (1.5x fewer hidden loads!)
                const uint32_t max_nf_chunk = (m_pad <= 64u) ? 24u : 16u;
                const uint32_t n_chunks = dev_ceil_div(nf_mine, max_nf_chunk);
                uint32_t ci_sub = 0u;
                for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                    const uint32_t cf0 = nf_start + (nf_mine * ci) / n_chunks;
                    const uint32_t cf1 = nf_start + (nf_mine * (ci + 1u)) / n_chunks;
                    uint32_t sub_cf0 = cf0;
                    while (sub_cf0 < cf1) {
                        uint32_t sub_cf1 = cf1;
                        uint32_t w_n0 = sub_cf0 * FRACTAL_W;
                        const uint32_t local_n0 = sub_cf0 * FRACTAL_W;
                        if (qkv_sliced) {
                            const uint32_t br = sub_cf0 / br_nf;
                            const uint32_t br_end_cf = (br + 1u) * br_nf;
                            if (sub_cf1 > br_end_cf) sub_cf1 = br_end_cf;
                            w_n0 = (br * p.qkv_n_total + p.qkv_head_offset) * HEAD_DIM +
                                   (sub_cf0 - br * br_nf) * FRACTAL_W;
                        }
                        const uint32_t nt = (sub_cf1 - sub_cf0) * FRACTAL_W;
                        sub_cf0 = sub_cf1;
                        if (nt == 0u) continue;
                        const uint32_t l0c_slot = ci_sub & 1u;

                        if constexpr (WeightMXFP8) {
                            aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                                l0c[l0c_slot],
                                x_fp8_g, x_sc_g, w_qkv_fp8, w_qkv_sc,
                                m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                                0u, p.H, p.H,
                                true, (ci_sub >= 2u), l0c_slot,
                                a_l2, w_l2);
                        } else {
                            aic_gemm_tile_to_l0c<WeightND>(
                                l0c[l0c_slot],
                                hidden_g,
                                w_qkv_gm,
                                m_valid, m_pad, w_n0, nt, w_qkv_total_n,
                                0u, p.H, p.H,
                                true, (ci_sub >= 2u), l0c_slot,
                                a_l2, w_l2);
                        }
                        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
                        asc_copy_l0c2gm(
                            raw_qkv_gm + local_n0,
                            l0c[l0c_slot],
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                            total_qkv_n, static_cast<uint16_t>(m_pad),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
                        ci_sub += 1u;
                    }
                }
                if (ci_sub >= 1u) pipe_wait<PIPE_FIX, PIPE_M>((ci_sub - 1u) & 1u);
                if (ci_sub >= 2u) pipe_wait<PIPE_FIX, PIPE_M>((ci_sub - 2u) & 1u);
                if (ci_sub > 0u) {
                    pipe_barrier(PIPE_FIX);
                }
            }
        } else if constexpr (HasLowRankGate) {
            if (split_lr_core) {
                if (blk == qkv_cores) {
                    if constexpr (WeightMXFP8) {
                        aic_run_fused_aux_tile_mxfp8<WeightND>(
                            p, x_fp8_g, x_sc_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
                    } else {
                        aic_run_fused_aux_tile<WeightND>(
                            p, hidden_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
                    }
                } else {
                    if constexpr (WeightMXFP8) {
                        aic_run_lowrank_gate_tile_mxfp8<false>(
                            p, x_fp8_g, x_sc_g, sp.ws_gate, get_ga_tmp_ptr(p), m_valid, m_pad, a_l2, w_l2);
                    } else {
                        aic_run_lowrank_gate_tile<false>(
                            p, hidden_g, sp.ws_gate, get_ga_tmp_ptr(p), m_valid, m_pad, a_l2, w_l2);
                    }
                }
            } else {
                if constexpr (WeightMXFP8) {
                    aic_run_fused_aux_tile_mxfp8<WeightND>(
                        p, x_fp8_g, x_sc_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
                    aic_run_lowrank_gate_tile_mxfp8<false>(
                        p, x_fp8_g, x_sc_g, sp.ws_gate, get_ga_tmp_ptr(p), m_valid, m_pad, a_l2, w_l2);
                } else {
                    aic_run_fused_aux_tile<WeightND>(
                        p, hidden_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
                    aic_run_lowrank_gate_tile<false>(
                        p, hidden_g, sp.ws_gate, get_ga_tmp_ptr(p), m_valid, m_pad, a_l2, w_l2);
                }
            }
        } else {
            if constexpr (WeightMXFP8) {
                aic_run_fused_aux_tile_mxfp8<WeightND>(
                    p, x_fp8_g, x_sc_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
            } else {
                aic_run_fused_aux_tile<WeightND>(
                    p, hidden_g, sp.ws_beta, sp.ws_decay, m_valid, m_pad, a_l2, w_l2);
            }
        }
        return;
    }

    // Fallback (m_tiles == 1 or odd tail): Single-M writing [rows_g, 3*P]
    const uint32_t qkv_cols = select_qkv_cols(m_tiles, p.N, p.num_cores, qkv_sliced);
    const uint32_t num_qkv_n = (3u * p.N) / qkv_cols;
    const uint32_t num_qkv_tasks = m_tiles * num_qkv_n;
    const uint32_t num_aux_tasks = m_tiles;
    const uint32_t num_lr_tasks = HasLowRankGate ? m_tiles : 0u;
    const uint32_t aux_end = num_qkv_tasks + num_aux_tasks;
    const uint32_t total_tasks = aux_end + num_lr_tasks;

    {
        __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
        const bool single_l0c = (qkv_cols == 3u) && (p.m_tile_rows > 64u);
        uint32_t qkv_cnt = 0u;
        for (uint32_t t = blk; t < num_qkv_tasks; t += p.num_cores) {
            const uint32_t ni = t / m_tiles;
            const uint32_t mi = t - ni * m_tiles;
            const uint32_t seq0 = mi * p.m_tile_seqs;
            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
            const uint32_t m_valid = m_seqs * p.S;
            const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
            const uint32_t n_tile = qkv_cols * HEAD_DIM;
            const uint32_t n0 = ni * n_tile;
            const uint32_t br = n0 / p.P;
            const uint32_t w_n0 = qkv_sliced
                ? ((br * p.qkv_n_total + p.qkv_head_offset) * HEAD_DIM + (n0 - br * p.P))
                : n0;
            const uint32_t l0c_slot = single_l0c ? 0u : (qkv_cnt & 1u);
            const bool wait_free = single_l0c ? (qkv_cnt >= 1u) : (qkv_cnt >= 2u);

            if constexpr (WeightMXFP8) {
                aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                    l0c[l0c_slot],
                    x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                    w_qkv_fp8, w_qkv_sc,
                    m_valid, m_pad, w_n0, n_tile, n_tile, w_qkv_total_n,
                    0u, p.H, p.H,
                    true, wait_free, l0c_slot,
                    a_l2, w_l2);
            } else {
                aic_gemm_tile_to_l0c<WeightND>(
                    l0c[l0c_slot],
                    hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    w_qkv_gm,
                    m_valid, m_pad, w_n0, n_tile, w_qkv_total_n,
                    0u, p.H, p.H,
                    true, wait_free, l0c_slot,
                    a_l2, w_l2);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);

            const uint32_t row0 = seq0 * p.S;
            asc_copy_l0c2gm(
                raw_qkv_gm + static_cast<uint64_t>(row0) * total_qkv_n + n0,
                l0c[l0c_slot],
                static_cast<uint16_t>(n_tile), static_cast<uint16_t>(m_valid),
                total_qkv_n, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::NoQuant,
                asc_relu_pre_mode::NONE,
                false, true, false, false);

            const uint32_t next_t = single_l0c ? (t + p.num_cores) : (t + 2u * p.num_cores);
            if (next_t < num_qkv_tasks) {
                pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
            }
            qkv_cnt += 1u;
        }
        if (qkv_cnt > 0u) {
            pipe_barrier(PIPE_FIX);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
        }
    }

    for (uint32_t t = blk; t < total_tasks; t += p.num_cores) {
        if (t < num_qkv_tasks) continue;
        if (t < aux_end) {
            const uint32_t mi = t - num_qkv_tasks;
            const uint32_t seq0 = mi * p.m_tile_seqs;
            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
            const uint32_t m_valid = m_seqs * p.S;
            const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
            if constexpr (WeightMXFP8) {
                aic_run_fused_aux_tile_mxfp8<WeightND>(
                    p,
                    x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                    sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                    sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                    m_valid, m_pad, a_l2, w_l2);
            } else {
                aic_run_fused_aux_tile<WeightND>(
                    p,
                    hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                    sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                    m_valid, m_pad, a_l2, w_l2);
            }
        } else if constexpr (HasLowRankGate) {
            const uint32_t mi = t - aux_end;
            const uint32_t seq0 = mi * p.m_tile_seqs;
            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
            const uint32_t m_valid = m_seqs * p.S;
            const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
            if constexpr (WeightMXFP8) {
                aic_run_lowrank_gate_tile_mxfp8<false>(
                    p,
                    x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                    sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                    get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                    m_valid, m_pad, a_l2, w_l2);
            } else {
                aic_run_lowrank_gate_tile<false>(
                    p,
                    hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                    get_ga_tmp_ptr(p) + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                    m_valid, m_pad, a_l2, w_l2);
            }
        }
    }
}

// =============================================================================
// Pure-AIC Bal28 Z (output_gate) GEMM -> BF16 ws_gate
//   Runs in Step B (in parallel with AIV Conv1D+SiLU!) for HasExtGate==false!
//   Uses 16-fractal balanced Dual-M across up to all 28 cores (min 64 cols/core)!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_run_z_group(
    const MegaKdaParams& p,
    uint32_t g,
    uint32_t slot,
    uint32_t blk
) {
    const uint32_t b_start = g * p.group_b;
    const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
    const uint32_t m_tiles = dev_ceil_div(b_cnt, p.m_tile_seqs);

    const SlotPtrs sp = get_slot_ptrs(p, slot);
    __gm__ const bf16* hidden_g = to_gm_ptr<const bf16>(p.hidden) + static_cast<uint64_t>(b_start) * p.S * p.H;
    __gm__ const bf16* w_z_gm   = to_gm_ptr<const bf16>(p.w_z);
    const uint32_t w_z_off      = p.w_z_head_offset * HEAD_DIM;
    const uint32_t w_z_total_n  = p.w_z_n_total * HEAD_DIM;

    const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode(p);

    // Fast Path: 16-Fractal-Balanced Dual-M across all available cores (min 4 fracs = 64 cols/core)
    if ((m_tiles >= 2u) && ((m_tiles & 1u) == 0u)) {
        const uint32_t m_pairs = m_tiles >> 1u;
        const uint32_t total_nf = p.P / FRACTAL_W;
        const uint32_t max_cpm_by_cores = p.num_cores / m_pairs;
        const uint32_t max_cpm_by_width = total_nf / 4u;  // >= 64 cols per core
        const uint32_t cpm = (max_cpm_by_cores < max_cpm_by_width) ? max_cpm_by_cores : max_cpm_by_width;
        if (cpm >= 1u) {
            const uint32_t used_cores = cpm * m_pairs;
            if (blk < used_cores) {
                const uint32_t mp_idx  = blk / cpm;
                const uint32_t c_in_mp = blk - mp_idx * cpm;
                const uint32_t nf_start = (total_nf * c_in_mp) / cpm;
                const uint32_t nf_end   = (total_nf * (c_in_mp + 1u)) / cpm;
                const uint32_t nf_mine  = nf_end - nf_start;
                if (nf_mine > 0u) {
                    const uint32_t mi0 = mp_idx * 2u;
                    const uint32_t seq0_0 = mi0 * p.m_tile_seqs;
                    const uint32_t seq0_1 = (mi0 + 1u) * p.m_tile_seqs;
                    const uint32_t mv0 = (((b_cnt - seq0_0) < p.m_tile_seqs) ? (b_cnt - seq0_0) : p.m_tile_seqs) * p.S;
                    const uint32_t mv1 = (((b_cnt - seq0_1) < p.m_tile_seqs) ? (b_cnt - seq0_1) : p.m_tile_seqs) * p.S;
                    const uint32_t mp0 = dev_ceil_align(mv0, FRACTAL_W);
                    const uint32_t mp1 = dev_ceil_align(mv1, FRACTAL_W);
                    const uint32_t r0_0 = seq0_0 * p.S;
                    const uint32_t r0_1 = seq0_1 * p.S;

                    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
                    const uint32_t n_chunks = dev_ceil_div(nf_mine, 16u);
                    bool l0c_busy = false;
                    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
                        const uint32_t cf0 = nf_start + (nf_mine * ci) / n_chunks;
                        const uint32_t cf1 = nf_start + (nf_mine * (ci + 1u)) / n_chunks;
                        const uint32_t n0 = cf0 * FRACTAL_W;
                        const uint32_t nt = (cf1 - cf0) * FRACTAL_W;
                        if (nt == 0u) continue;

                        aic_gemm_dual_m_to_l0c<WeightND>(
                            l0c0, l0c1,
                            hidden_g + static_cast<uint64_t>(r0_0) * p.H,
                            hidden_g + static_cast<uint64_t>(r0_1) * p.H,
                            w_z_gm,
                            mv0, mp0, mv1, mp1,
                            w_z_off + n0, nt, w_z_total_n,
                            0u, p.H, p.H,
                            true, l0c_busy, 0u,
                            a_l2, w_l2);
                        l0c_busy = false;
                        pipe_sync<PIPE_M, PIPE_FIX>(0u);
                        asc_copy_l0c2gm(
                            sp.ws_gate + static_cast<uint64_t>(r0_0) * p.P + n0,
                            l0c0,
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(mv0),
                            p.P, static_cast<uint16_t>(mp0),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::F322BF16,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        asc_copy_l0c2gm(
                            sp.ws_gate + static_cast<uint64_t>(r0_1) * p.P + n0,
                            l0c1,
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(mv1),
                            p.P, static_cast<uint16_t>(mp1),
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::F322BF16,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                        l0c_busy = true;
                    }
                    if (l0c_busy) {
                        pipe_wait<PIPE_FIX, PIPE_M>(0u);
                        pipe_barrier(PIPE_FIX);
                    }
                }
            }
            return;
        }
    }

    const uint32_t z_cols = select_z_cols(m_tiles, p.N, 0u, p.num_cores);
    const uint32_t num_z_n = p.N / z_cols;
    const uint32_t num_z_tasks = m_tiles * num_z_n;
    const bool single_l0c = (z_cols == 3u) && (p.m_tile_rows > 64u);
    __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
    uint32_t z_cnt = 0u;
    for (uint32_t t = blk; t < num_z_tasks; t += p.num_cores) {
        const uint32_t ni = t / m_tiles;
        const uint32_t mi = t - ni * m_tiles;
        const uint32_t seq0 = mi * p.m_tile_seqs;
        const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
        const uint32_t m_valid = m_seqs * p.S;
        const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
        const uint32_t n_tile = z_cols * HEAD_DIM;
        const uint32_t n0 = ni * n_tile;
        const uint32_t l0c_slot = single_l0c ? 0u : (z_cnt & 1u);
        const bool wait_free = single_l0c ? (z_cnt >= 1u) : (z_cnt >= 2u);

        aic_gemm_tile_to_l0c<WeightND>(
            l0c[l0c_slot],
            hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
            w_z_gm,
            m_valid, m_pad, w_z_off + n0, n_tile, w_z_total_n,
            0u, p.H, p.H,
            true, wait_free, l0c_slot,
            a_l2, w_l2);
        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
        asc_copy_l0c2gm(
            sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P + n0,
            l0c[l0c_slot],
            static_cast<uint16_t>(n_tile), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        const uint32_t next_t = single_l0c ? (t + p.num_cores) : (t + 2u * p.num_cores);
        if (next_t < num_z_tasks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
        }
        z_cnt += 1u;
    }
    if (z_cnt > 0u) {
        pipe_barrier(PIPE_FIX);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

__aicore__ inline void aic_push_l0c_slice_to_ub(
    __cc__ float* slice_l0c,
    uint32_t m_valid,
    uint32_t m_pad,
    bool group_split_m,
    uint32_t& qkv_slice_seq
) {
    if (group_split_m) {
        const uint32_t ub_slot = qkv_slice_seq & 1u;
        if (qkv_slice_seq >= 2u) {
            aic_wait_2aiv<PIPE_FIX>(SyncFlags::AIV_QKV_FREE_BASE + ub_slot);
        }
        const uint64_t ub_off =
            offsetof(ConvUBPlan, raw_qkv_fp32) +
            static_cast<uint64_t>(ub_slot) * (64u * HEAD_DIM * sizeof(float));
        asc_copy_l0c2ub(
            ub_ptr<float>(ub_off), slice_l0c,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
            HEAD_DIM, static_cast<uint16_t>(m_pad),
            0, asc_dual_dst_mode::DUAL_DST_SPLIT_M,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::NoQuant,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        aic_notify_2aiv<PIPE_FIX>(SyncFlags::AIC_QKV_READY_BASE + ub_slot);
        qkv_slice_seq += 1u;
    } else {
        asc_copy_l0c2ub(
            ub_ptr<float>(offsetof(ConvUBPlan, raw_qkv_full)), slice_l0c,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
            HEAD_DIM, static_cast<uint16_t>(m_pad),
            0, asc_dual_dst_mode::DUAL_DST_DISABLE,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::NoQuant,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        aic_notify_2aiv<PIPE_FIX>(SyncFlags::AIC_QKV_READY_BASE);
        aic_wait_2aiv<PIPE_FIX>(SyncFlags::AIV_QKV_FREE_BASE);
    }
}

// =============================================================================
// Phase 1 Cooperative Frontend (Prologue g=0 and Single-Group G=1):
//   QKV L0C->UB -> Conv1D+SiLU (0 GM roundtrip!) + Aux + optional Z in same wave!
// =============================================================================
template <bool HasExtGate, bool WeightND, bool HasLowRankGate = false, bool WeightMXFP8 = false>
__aicore__ inline void run_frontend_group(
    const MegaKdaParams& p,
    uint32_t g,
    uint32_t slot,
    bool run_aux_and_z,
    uint32_t blk,
    uint32_t sub
) {
    const uint32_t b_start = g * p.group_b;
    const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
    const uint32_t m_tiles = dev_ceil_div(b_cnt, p.m_tile_seqs);

    const bool qkv_sliced = (p.qkv_n_total != p.N) || (p.qkv_head_offset != 0u);
    const uint32_t qkv_cols = select_qkv_cols(m_tiles, p.N, p.num_cores, qkv_sliced);
    const uint32_t num_qkv_n = (3u * p.N) / qkv_cols;
    const uint32_t num_qkv_tasks = m_tiles * num_qkv_n;

    const uint32_t z_cols = (!HasExtGate && !HasLowRankGate && run_aux_and_z)
        ? select_z_cols(m_tiles, p.N, num_qkv_tasks, p.num_cores) : 1u;
    const uint32_t num_z_n = p.N / z_cols;
    const uint32_t num_z_tasks = (!HasExtGate && !HasLowRankGate && run_aux_and_z) ? (m_tiles * num_z_n) : 0u;
    const uint32_t num_aux_tasks = run_aux_and_z ? m_tiles : 0u;
    const uint32_t num_lr_gate_tasks = (HasLowRankGate && run_aux_and_z) ? m_tiles : 0u;
    const uint32_t total_fe_tasks = num_qkv_tasks + num_z_tasks + num_aux_tasks + num_lr_gate_tasks;

    const uint32_t last_m_seqs = b_cnt - (m_tiles - 1u) * p.m_tile_seqs;
    const bool group_split_m =
        ((p.m_tile_seqs & 1u) == 0u) &&
        ((b_cnt & 1u) == 0u) &&
        ((p.m_tile_seqs * p.S) >= 32u) &&
        ((last_m_seqs * p.S) >= 32u);

    const SlotPtrs sp = get_slot_ptrs(p, slot);

    if ASC_IS_AIC {
        __gm__ const bf16* hidden_g = to_gm_ptr<const bf16>(p.hidden) + static_cast<uint64_t>(b_start) * p.S * p.H;
        __gm__ const bf16* w_qkv_gm = to_gm_ptr<const bf16>(p.w_qkv);
        __gm__ const fp8*     x_fp8_g = WeightMXFP8 ? (get_x_fp8_ptr(p) + static_cast<uint64_t>(b_start) * p.S * p.H) : nullptr;
        __gm__ const uint8_t* x_sc_g  = WeightMXFP8 ? (get_x_scale_ptr(p) + static_cast<uint64_t>(b_start) * p.S * (p.H >> 5)) : nullptr;
        __gm__ const fp8*     w_qkv_fp8 = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_qkv) : nullptr;
        __gm__ const uint8_t* w_qkv_sc  = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_qkv_scale) : nullptr;
        const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
        __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };

        const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode<WeightND, WeightMXFP8>(p);

        uint32_t qkv_slice_seq = 0u;
        const bool single_l0c_qkv = (qkv_cols == 3u) && (p.m_tile_rows > 64u);
        uint32_t qkv_tile_cnt = 0u;
        for (uint32_t t = blk; t < num_qkv_tasks; t += p.num_cores) {
            const uint32_t ni = t / m_tiles;
            const uint32_t mi = t - ni * m_tiles;
            const uint32_t seq0 = mi * p.m_tile_seqs;
            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
            const uint32_t m_valid = m_seqs * p.S;
            const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
            const uint32_t n_tile = qkv_cols * HEAD_DIM;
            const uint32_t n0 = ni * n_tile;
            const uint32_t br = n0 / p.P;
            const uint32_t w_n0 = qkv_sliced
                ? ((br * p.qkv_n_total + p.qkv_head_offset) * HEAD_DIM + (n0 - br * p.P))
                : n0;
            const uint32_t l0c_slot = single_l0c_qkv ? 0u : (qkv_tile_cnt & 1u);
            const bool wait_free = single_l0c_qkv ? (qkv_tile_cnt >= 1u) : (qkv_tile_cnt >= 2u);

            if constexpr (WeightMXFP8) {
                aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                    l0c[l0c_slot],
                    x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                    w_qkv_fp8, w_qkv_sc,
                    m_valid, m_pad, w_n0, n_tile, n_tile, w_qkv_total_n,
                    0u, p.H, p.H,
                    true, wait_free, l0c_slot,
                    a_l2, w_l2);
            } else {
                aic_gemm_tile_to_l0c<WeightND>(
                    l0c[l0c_slot],
                    hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                    w_qkv_gm,
                    m_valid, m_pad, w_n0, n_tile, w_qkv_total_n,
                    0u, p.H, p.H,
                    true, wait_free, l0c_slot,
                    a_l2, w_l2);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);

            for (uint32_t c = 0u; c < qkv_cols; ++c) {
                aic_push_l0c_slice_to_ub(l0c[l0c_slot] + static_cast<uint64_t>(c) * HEAD_DIM * m_pad, m_valid, m_pad, group_split_m, qkv_slice_seq);
            }

            const uint32_t next_t = single_l0c_qkv ? (t + p.num_cores) : (t + 2u * p.num_cores);
            if (next_t < num_qkv_tasks) {
                pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
            }
            qkv_tile_cnt += 1u;
        }
        if (qkv_tile_cnt > 0u) {
            pipe_barrier(PIPE_FIX);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
        }

        // 2. Pure-AIC Z & Aux (+ LowRankGate) tasks
        if (run_aux_and_z) {
            if constexpr (!HasExtGate && !HasLowRankGate) {
                __gm__ const bf16* w_z_gm = to_gm_ptr<const bf16>(p.w_z);
                const uint32_t w_z_off = p.w_z_head_offset * HEAD_DIM;
                const uint32_t w_z_total_n = p.w_z_n_total * HEAD_DIM;
                const bool single_l0c_z = (z_cols == 3u) && (p.m_tile_rows > 64u);
                uint32_t z_cnt = 0u;
                const uint32_t z_end = num_qkv_tasks + num_z_tasks;
                for (uint32_t t = blk; t < z_end; t += p.num_cores) {
                    if (t < num_qkv_tasks) continue;
                    const uint32_t zt = t - num_qkv_tasks;
                    const uint32_t ni = zt / m_tiles;
                    const uint32_t mi = zt - ni * m_tiles;
                    const uint32_t seq0 = mi * p.m_tile_seqs;
                    const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                    const uint32_t m_valid = m_seqs * p.S;
                    const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                    const uint32_t n_tile = z_cols * HEAD_DIM;
                    const uint32_t n0 = ni * n_tile;
                    const uint32_t l0c_slot = single_l0c_z ? 0u : (z_cnt & 1u);
                    const bool wait_free = single_l0c_z ? (z_cnt >= 1u) : (z_cnt >= 2u);

                    aic_gemm_tile_to_l0c<WeightND>(
                        l0c[l0c_slot],
                        hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                        w_z_gm,
                        m_valid, m_pad, w_z_off + n0, n_tile, w_z_total_n,
                        0u, p.H, p.H,
                        true, wait_free, l0c_slot,
                        a_l2, w_l2);
                    pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
                    asc_copy_l0c2gm(
                        sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P + n0,
                        l0c[l0c_slot],
                        static_cast<uint16_t>(n_tile), static_cast<uint16_t>(m_valid),
                        p.P, static_cast<uint16_t>(m_pad),
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::F322BF16,
                        asc_relu_pre_mode::NONE,
                        false, true, false, false);
                    const uint32_t next_t = single_l0c_z ? (t + p.num_cores) : (t + 2u * p.num_cores);
                    if (next_t < z_end) {
                        pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
                    }
                    z_cnt += 1u;
                }
                if (z_cnt > 0u) {
                    pipe_barrier(PIPE_FIX);
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                }
            }

            const uint32_t aux_start = num_qkv_tasks + num_z_tasks;
            const uint32_t aux_end = aux_start + num_aux_tasks;
            for (uint32_t t = blk; t < aux_end; t += p.num_cores) {
                if (t < aux_start) continue;
                const uint32_t mi = t - aux_start;
                const uint32_t seq0 = mi * p.m_tile_seqs;
                const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                const uint32_t m_valid = m_seqs * p.S;
                const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                if constexpr (WeightMXFP8) {
                    aic_run_fused_aux_tile_mxfp8<WeightND, false>(
                        p,
                        x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                        x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                        sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                        sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                        m_valid, m_pad, a_l2, w_l2);
                } else {
                    aic_run_fused_aux_tile<WeightND>(
                        p,
                        hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                        sp.ws_beta + static_cast<uint64_t>(seq0) * p.S * p.N_pad,
                        sp.ws_decay + static_cast<uint64_t>(seq0) * p.S * p.P,
                        m_valid, m_pad, a_l2, w_l2);
                }
            }
            if constexpr (HasLowRankGate) {
                __gm__ bf16* ws_ga_tmp_gm = get_ga_tmp_ptr(p);
                for (uint32_t t = blk; t < total_fe_tasks; t += p.num_cores) {
                    if (t < aux_end) continue;
                    const uint32_t mi = t - aux_end;
                    const uint32_t seq0 = mi * p.m_tile_seqs;
                    const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;
                    const uint32_t m_valid = m_seqs * p.S;
                    const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
                    if constexpr (WeightMXFP8) {
                        aic_run_lowrank_gate_tile_mxfp8<false>(
                            p,
                            x_fp8_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            x_sc_g  + static_cast<uint64_t>(seq0) * p.S * (p.H >> 5),
                            sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                            ws_ga_tmp_gm + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                            m_valid, m_pad, a_l2, w_l2);
                    } else {
                        aic_run_lowrank_gate_tile<false>(
                            p,
                            hidden_g + static_cast<uint64_t>(seq0) * p.S * p.H,
                            sp.ws_gate + static_cast<uint64_t>(seq0) * p.S * p.P,
                            ws_ga_tmp_gm + static_cast<uint64_t>(seq0) * p.S * p.gate_rank,
                            m_valid, m_pad, a_l2, w_l2);
                    }
                }
            }
        }
    } else {
        __ubuf__ ConvUBPlan& ub = *ub_ptr<ConvUBPlan>(0ull);
        const uint32_t my_qkv_tiles = (blk < num_qkv_tasks) ? ((num_qkv_tasks - 1u - blk) / p.num_cores + 1u) : 0u;
        const uint32_t total_my_slices = my_qkv_tiles * qkv_cols;

        uint32_t qkv_slice_seq = 0u;
        for (uint32_t t = blk; t < num_qkv_tasks; t += p.num_cores) {
            const uint32_t ni = t / m_tiles;
            const uint32_t mi = t - ni * m_tiles;
            const uint32_t seq0 = mi * p.m_tile_seqs;
            const uint32_t m_seqs = ((b_cnt - seq0) < p.m_tile_seqs) ? (b_cnt - seq0) : p.m_tile_seqs;

            for (uint32_t c = 0u; c < qkv_cols; ++c) {
                const uint32_t global_ch_idx = ni * qkv_cols + c;
                const uint32_t branch = global_ch_idx / p.N;
                const uint32_t head   = global_ch_idx - branch * p.N;
                __gm__ bf16* ws_br = (branch == 0u) ? sp.ws_q : ((branch == 1u) ? sp.ws_k : sp.ws_v);

                if (group_split_m) {
                    const uint32_t ub_slot = qkv_slice_seq & 1u;
                    const uint32_t half_seqs = m_seqs >> 1u;
                    aiv_wait_aic<PIPE_V>(SyncFlags::AIC_QKV_READY_BASE + ub_slot);
                    vec::aiv_run_conv1d_slice(
                        ub, p,
                        ub.raw_qkv_fp32[ub_slot],
                        ws_br, branch, head,
                        b_start, seq0 + sub * half_seqs, half_seqs);
                    if (qkv_slice_seq + 2u < total_my_slices) {
                        aiv_notify_aic<PIPE_V>(SyncFlags::AIV_QKV_FREE_BASE + ub_slot);
                    }
                    qkv_slice_seq += 1u;
                } else {
                    aiv_wait_aic<PIPE_V>(SyncFlags::AIC_QKV_READY_BASE);
                    if (sub == 0u) {
                        vec::aiv_run_conv1d_slice(
                            ub, p,
                            ub.raw_qkv_full,
                            ws_br, branch, head,
                            b_start, seq0, m_seqs);
                    }
                    aiv_notify_aic<PIPE_V>(SyncFlags::AIV_QKV_FREE_BASE);
                }
            }
        }
    }
}

// =============================================================================
// Phase 3 AIC O_proj:
//   - m_cnt >= 2: Dual-M Weight-Stationary O_proj (281-340 TFLOPS, 2.0x fewer W_o loads!)
//   - m_cnt == 1: KC=256 double-buffered streaming!
// =============================================================================
template <bool WeightND, bool WeightMXFP8 = false>
__aicore__ inline void aic_run_oproj_range(
    const MegaKdaParams& p,
    uint32_t g,
    uint32_t slot,
    uint32_t m_start_tile,
    uint32_t m_end_tile,
    uint32_t blk
) {
    if (m_start_tile >= m_end_tile) return;

    const uint32_t b_start = g * p.group_b;
    const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
    const uint32_t rows_g  = b_cnt * p.S;
    const uint32_t m_cnt   = m_end_tile - m_start_tile;

    const SlotPtrs sp = get_slot_ptrs(p, slot);
    __gm__ const bf16* y_base = sp.ws_q + static_cast<uint64_t>(m_start_tile) * p.m_tile_rows * p.P;
    __gm__ const fp8*     yg_fp8_base = WeightMXFP8 ? (sp.ws_yg_fp8 + static_cast<uint64_t>(m_start_tile) * p.m_tile_rows * p.P) : nullptr;
    __gm__ const uint8_t* yg_sc_base  = WeightMXFP8 ? (sp.ws_yg_scale + static_cast<uint64_t>(m_start_tile) * p.m_tile_rows * (p.P >> 5)) : nullptr;
    const bool out_unif_2d    = WeightMXFP8 && (p.hidden_2d_rows != 0u) && is_dense_uniform_2d(p);
    __gm__ bf16* out_base     = get_out_ptr(p, out_unif_2d) +
                                (static_cast<uint64_t>(b_start) * p.S +
                                 static_cast<uint64_t>(m_start_tile) * p.m_tile_rows) * p.H;
    const uint32_t rows_sub   = rows_g - m_start_tile * p.m_tile_rows;
    const uint32_t rows_range = (m_cnt * p.m_tile_rows < rows_sub) ? (m_cnt * p.m_tile_rows) : rows_sub;

    const uint32_t n_tile = ((p.H % 256u) == 0u) ? 256u : 128u;
    const uint32_t n_o_tiles = p.H / n_tile;

    const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode<WeightND, WeightMXFP8>(p);

    __gm__ const bf16*    w_o_gm  = to_gm_ptr<const bf16>(p.w_o);
    __gm__ const fp8*     w_o_fp8 = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_o) : nullptr;
    __gm__ const uint8_t* w_o_sc  = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_o_scale) : nullptr;
    __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };

    // Fast Path: Dual-M Weight-Stationary O_proj for all TP16/TP8/TP4 (m_cnt >= 2, 281-340 TFLOPS!)
    if (m_cnt >= 2u) {
        uint32_t o_cnt = 0u;
        bool l0c_busy = false;
        for (uint32_t ni = blk; ni < n_o_tiles; ni += p.num_cores) {
            const uint32_t n0 = ni * n_tile;
            uint32_t mi = 0u;
            for (; mi + 1u < m_cnt; mi += 2u) {
                const uint32_t r0 = mi * p.m_tile_rows;
                const uint32_t r1 = (mi + 1u) * p.m_tile_rows;
                const uint32_t mv0 = ((rows_range - r0) < p.m_tile_rows) ? (rows_range - r0) : p.m_tile_rows;
                const uint32_t mv1 = ((rows_range - r1) < p.m_tile_rows) ? (rows_range - r1) : p.m_tile_rows;
                const uint32_t mp0 = dev_ceil_align(mv0, FRACTAL_W);
                const uint32_t mp1 = dev_ceil_align(mv1, FRACTAL_W);

                if constexpr (WeightMXFP8) {
                    aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                        l0c[0], l0c[1],
                        yg_fp8_base + static_cast<uint64_t>(r0) * p.P,
                        yg_sc_base  + static_cast<uint64_t>(r0) * (p.P >> 5),
                        yg_fp8_base + static_cast<uint64_t>(r1) * p.P,
                        yg_sc_base  + static_cast<uint64_t>(r1) * (p.P >> 5),
                        w_o_fp8, w_o_sc,
                        mv0, mp0, mv1, mp1,
                        n0, n_tile, p.H,
                        0u, p.P, p.P,
                        true, l0c_busy, 0u,
                        a_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                } else {
                    aic_gemm_dual_m_to_l0c<WeightND>(
                        l0c[0], l0c[1],
                        y_base + static_cast<uint64_t>(r0) * p.P,
                        y_base + static_cast<uint64_t>(r1) * p.P,
                        w_o_gm,
                        mv0, mp0, mv1, mp1,
                        n0, n_tile, p.H,
                        0u, p.P, p.P,
                        true, l0c_busy, 0u,
                        a_l2, w_l2, p.w_o_k_stride);
                }
                l0c_busy = false;
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    out_base + static_cast<uint64_t>(r0) * p.H + n0,
                    l0c[0],
                    static_cast<uint16_t>(n_tile), static_cast<uint16_t>(mv0),
                    p.H, static_cast<uint16_t>(mp0),
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_copy_l0c2gm(
                    out_base + static_cast<uint64_t>(r1) * p.H + n0,
                    l0c[1],
                    static_cast<uint16_t>(n_tile), static_cast<uint16_t>(mv1),
                    p.H, static_cast<uint16_t>(mp1),
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                l0c_busy = true;
                o_cnt += 1u;
            }
            if (mi < m_cnt) {
                const uint32_t r0 = mi * p.m_tile_rows;
                const uint32_t mv0 = ((rows_range - r0) < p.m_tile_rows) ? (rows_range - r0) : p.m_tile_rows;
                const uint32_t mp0 = dev_ceil_align(mv0, FRACTAL_W);
                if constexpr (WeightMXFP8) {
                    aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                        l0c[0],
                        yg_fp8_base + static_cast<uint64_t>(r0) * p.P,
                        yg_sc_base  + static_cast<uint64_t>(r0) * (p.P >> 5),
                        w_o_fp8, w_o_sc,
                        mv0, mp0, n0, n_tile, n_tile, p.H,
                        0u, p.P, p.P,
                        true, l0c_busy, 0u,
                        a_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                } else {
                    aic_gemm_tile_to_l0c<WeightND>(
                        l0c[0],
                        y_base + static_cast<uint64_t>(r0) * p.P,
                        w_o_gm,
                        mv0, mp0, n0, n_tile, p.H,
                        0u, p.P, p.P,
                        true, l0c_busy, 0u,
                        a_l2, w_l2, p.w_o_k_stride);
                }
                l0c_busy = false;
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    out_base + static_cast<uint64_t>(r0) * p.H + n0,
                    l0c[0],
                    static_cast<uint16_t>(n_tile), static_cast<uint16_t>(mv0),
                    p.H, static_cast<uint16_t>(mp0),
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                l0c_busy = true;
                o_cnt += 1u;
            }
        }
        if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
        if (o_cnt > 0u) {
            pipe_barrier(PIPE_FIX);
        }
        return;
    }

    // Standard Path: Single M-tile (m_cnt == 1)
    const uint32_t total_o_tasks = m_cnt * n_o_tiles;
    uint32_t o_cnt = 0u;
    for (uint32_t t = blk; t < total_o_tasks; t += p.num_cores) {
        const uint32_t ni = t / m_cnt;
        const uint32_t mi = t - ni * m_cnt;
        const uint32_t row0 = mi * p.m_tile_rows;
        const uint32_t m_valid = ((rows_range - row0) < p.m_tile_rows) ? (rows_range - row0) : p.m_tile_rows;
        const uint32_t m_pad = dev_ceil_align(m_valid, FRACTAL_W);
        const uint32_t n0 = ni * n_tile;
        const uint32_t l0c_slot = o_cnt & 1u;

        if constexpr (WeightMXFP8) {
            aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                l0c[l0c_slot],
                yg_fp8_base + static_cast<uint64_t>(row0) * p.P,
                yg_sc_base  + static_cast<uint64_t>(row0) * (p.P >> 5),
                w_o_fp8, w_o_sc,
                m_valid, m_pad, n0, n_tile, n_tile, p.H,
                0u, p.P, p.P,
                true, (o_cnt >= 2u), l0c_slot,
                a_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
        } else {
            aic_gemm_tile_to_l0c<WeightND>(
                l0c[l0c_slot],
                y_base + static_cast<uint64_t>(row0) * p.P,
                w_o_gm,
                m_valid, m_pad, n0, n_tile, p.H,
                0u, p.P, p.P,
                true, (o_cnt >= 2u), l0c_slot,
                a_l2, w_l2, p.w_o_k_stride);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
        asc_copy_l0c2gm(
            out_base + static_cast<uint64_t>(row0) * p.H + n0,
            l0c[l0c_slot],
            static_cast<uint16_t>(n_tile), static_cast<uint16_t>(m_valid),
            p.H, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (t + 2u * p.num_cores < total_o_tasks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
        }
        o_cnt += 1u;
    }
    if (o_cnt > 0u) {
        pipe_barrier(PIPE_FIX);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

// =============================================================================
// Overlapped Final-Group Execution (G == 1 and g == G - 1)
// =============================================================================
template <bool HasExtGate, bool WeightND, bool WeightMXFP8 = false>
__aicore__ inline void run_final_group_overlapped(
    const MegaKdaParams& p,
    uint32_t g,
    uint32_t cur_slot,
    bool has_prev_oproj,
    uint32_t prev_oproj_m_start,
    uint32_t blk,
    uint32_t sub,
    uint32_t& sync_epoch
) {
    const uint32_t b_start = g * p.group_b;
    const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
    const uint32_t rows_g  = b_cnt * p.S;
    const uint32_t m_tiles = dev_ceil_div(b_cnt, p.m_tile_seqs);
    const uint32_t num_aiv = p.num_cores * 2u;
    const uint32_t aiv_id  = blk * 2u + sub;

    const uint32_t total_o_nf = p.H / FRACTAL_W;
    const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
    const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
    const uint32_t o_n0 = o_f0 * FRACTAL_W;
    const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
    const uint32_t o_max_nt = dev_ceil_div(total_o_nf, p.num_cores) * FRACTAL_W;
    const SlotPtrs sp = get_slot_ptrs(p, cur_slot);

    uint32_t heads_w0 = (b_cnt > 0u) ? (num_aiv / b_cnt) : 0u;
    if (p.N > 32u && b_cnt > 0u && b_cnt * p.N > num_aiv) {
        // Large-N (TP2 N=48, DP8/EP64-DP64 TP1 N=96): balance Wave-1 AIV Recurrent against Wave-0 O_proj
        // snapped to exact integer multiples of num_aiv waves (hides 50-66% of 176 MB W_o with 0 tail waste!)
        const uint32_t target_h =
            (b_cnt <= 2u) ? (num_aiv / b_cnt)
                          : ((b_cnt <= 6u) ? (p.N / 2u) : ((p.N * 2u) / 3u));
        uint32_t target_waves = (target_h * b_cnt) / num_aiv;
        if (target_waves == 0u) target_waves = 1u;
        uint32_t aligned_h = (target_waves * num_aiv) / b_cnt;
        if (aligned_h == 0u) aligned_h = 1u;
        if (aligned_h >= p.N) aligned_h = p.N - 1u;
        heads_w0 = aligned_h;
    }
    const bool use_head_panel =
        (m_tiles == 1u) && (o_max_nt <= 256u) && (heads_w0 >= 1u) && (heads_w0 < p.N);
    const bool use_half_mtile = (!use_head_panel) && (m_tiles >= 2u);

    if ASC_IS_AIC {
        if (has_prev_oproj) {
            const uint32_t prev_m_tiles = dev_ceil_div(p.group_b, p.m_tile_seqs);
            aic_run_oproj_range<WeightND, WeightMXFP8>(p, g - 1u, cur_slot ^ 1u, prev_oproj_m_start, prev_m_tiles, blk);
        }
        if (use_head_panel) {
            aiv_publish_to_all_aic(sync_epoch);

            const uint32_t m_pad = dev_ceil_align(rows_g, FRACTAL_W);
            __gm__ const bf16*    w_o_gm  = to_gm_ptr<const bf16>(p.w_o);
            __gm__ const fp8*     w_o_fp8 = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_o) : nullptr;
            __gm__ const uint8_t* w_o_sc  = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_o_scale) : nullptr;
            __cc__ float* l0c0 = l0c_ptr<float>(0ull);
            const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode<WeightND, WeightMXFP8>(p);

            if (o_nt > 0u) {
                if constexpr (WeightMXFP8) {
                    aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                        l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                        rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                        0u, heads_w0 * HEAD_DIM, p.P,
                        true, false, 0u, a_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                } else {
                    aic_gemm_tile_to_l0c<WeightND>(
                        l0c0, sp.ws_q, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        0u, heads_w0 * HEAD_DIM, p.P,
                        true, false, 0u, a_l2, w_l2, p.w_o_k_stride);
                }
            }

            aiv_publish_to_all_aic(sync_epoch);

            if (o_nt > 0u) {
                if constexpr (WeightMXFP8) {
                    aic_mxfp8_gemm_tile_to_l0c<WeightND>(
                        l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                        rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                        heads_w0 * HEAD_DIM, (p.N - heads_w0) * HEAD_DIM, p.P,
                        false, false, 0u, a_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                } else {
                    aic_gemm_tile_to_l0c<WeightND>(
                        l0c0, sp.ws_q, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        heads_w0 * HEAD_DIM, (p.N - heads_w0) * HEAD_DIM, p.P,
                        false, false, 0u, a_l2, w_l2, p.w_o_k_stride);
                }
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                const bool out_unif_2d = WeightMXFP8 && (p.hidden_2d_rows != 0u) && is_dense_uniform_2d(p);
                __gm__ bf16* out_g = get_out_ptr(p, out_unif_2d) + static_cast<uint64_t>(b_start) * p.S * p.H;
                asc_copy_l0c2gm(
                    out_g + o_n0, l0c0,
                    static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
                    p.H, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_barrier(PIPE_FIX);
            }
        } else if (use_half_mtile) {
            const uint32_t m_half = m_tiles >> 1u;
            aiv_publish_to_all_aic(sync_epoch);
            aic_run_oproj_range<WeightND, WeightMXFP8>(p, g, cur_slot, 0u, m_half, blk);
            aiv_publish_to_all_aic(sync_epoch);
            aic_run_oproj_range<WeightND, WeightMXFP8>(p, g, cur_slot, m_half, m_tiles, blk);
        } else {
            aiv_publish_to_all_aic(sync_epoch);
            aic_run_oproj_range<WeightND, WeightMXFP8>(p, g, cur_slot, 0u, m_tiles, blk);
        }
    } else {
        // Unified single-site AIV wave loop (collapses 10 inlined copies -> 2, slashing I-cache footprint!)
        __ubuf__ RecurrentUBPlan& ub = *ub_ptr<RecurrentUBPlan>(0ull);
        const uint32_t tot_items = b_cnt * p.N;
        uint32_t w0_end = tot_items;
        uint32_t num_waves = 1u;
        bool head_major = false;
        if (use_head_panel) {
            w0_end = heads_w0 * b_cnt;
            num_waves = 2u;
            head_major = true;
        } else if (use_half_mtile) {
            const uint32_t m_half = m_tiles >> 1u;
            w0_end = m_half * p.m_tile_seqs * p.N;
            num_waves = 2u;
            head_major = false;
        }
        uint32_t w_start = 0u;
        for (uint32_t w = 0u; w < num_waves; ++w) {
            const uint32_t w_end = (w == 0u) ? w0_end : tot_items;
            if (p.replayssm_enabled != 0u) {
                vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, false, WeightMXFP8>(
                    ub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                    b_start, b_cnt, w_start, w_end, aiv_id, num_aiv, head_major,
                    false, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
            } else {
                vec::aiv_run_recurrent_range<HasExtGate, true, false, WeightMXFP8>(
                    ub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                    b_start, b_cnt, w_start, w_end, aiv_id, num_aiv, head_major,
                    nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
            }
            aiv_publish_to_all_aic(sync_epoch);
            w_start = w_end;
        }
    }
}

// =============================================================================
// G == 1 Head-Panel Streaming Cross-Stage Macro-Pipeline (28 AIC & 32 AIC Adaptive!)
//   Eliminates the serial QKV(528MB) -> global_sync -> Recurrent Wave0 (28/32 AIC idle!)
//   bottleneck on large-N single-group shapes (e.g. N=96 B=16 S=6, B=8..16 S=8, B=32..96 S=1, N=48).
//
//   Pipeline across K >= 3 exact-wave-aligned head panels P[0 .. K-1] with 2-slot L2 raw_panel[0..1]:
//     Prologue   : AIC QKV(P0)->raw[0] (num_cores-1) || Aux(all) (1 core) [+ Z(P0)] ; AIV load norm_gamma
//     Middle p   : AIC QKV(P_{p+1})->raw[(p+1)&1] [+ Z] || AIV Self-Owned Conv1D(P_p)->Recurrent(P_p)
//     Trans  K-2 : AIC QKV(P_{K-1})->raw[(K-1)&1] [+ Z] -> O_proj(P0..P_{K-3}, c_init=true) || AIV Conv+Rec(P_{K-2})
//     Penult K-1 : AIC O_proj(P_{K-2}, c_init=false) || AIV Conv+Rec(P_{K-1})  [aiv_publish]
//     Epilogue   : AIC O_proj(P_{K-1}, c_init=false) -> L0C->GM BF16 (28x256 on 28 AIC, 32x224 on 32 AIC!)
// =============================================================================
// Exact gap-free, overlap-free cross-branch QKV fractal partition across qkv_cores
// with boundary-core slack compensation (gives Q|K and K|V boundary cores 1-2 fewer fracs
// whenever slack exists, eliminating both branch-isolation V-stragglers and boundary-split skew!).
__aicore__ inline void compute_qkv_cross_branch_range_asym(
    uint32_t q_nf,
    uint32_t k_nf,
    uint32_t v_nf,
    uint32_t qkv_cores,
    uint32_t blk,
    uint32_t& gf_start_out,
    uint32_t& gf_end_out
) {
    const uint32_t total_nf = q_nf + k_nf + v_nf;
    const uint32_t b1 = q_nf;
    const uint32_t b2 = q_nf + k_nf;
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < qkv_cores; ++i) {
        const uint32_t rem_c = qkv_cores - i;
        const uint32_t rem_nf = total_nf - cur;
        const uint32_t avg_hi = (rem_nf + rem_c - 1u) / rem_c;
        const uint32_t rem_slack = rem_c * avg_hi - rem_nf;
        const bool cross_b1 = (cur < b1) && (cur + avg_hi > b1);
        const bool cross_b2 = (cur < b2) && (cur + avg_hi > b2);
        uint32_t len = avg_hi;
        if ((cross_b1 || cross_b2) && rem_slack >= 1u && avg_hi >= 3u) {
            const uint32_t need_for_2 = (cross_b1 && (cur + avg_hi <= b2)) ? 4u : 2u;
            const uint32_t cut = (rem_slack >= need_for_2 && avg_hi >= 4u) ? 2u : 1u;
            len = avg_hi - cut;
        } else if (rem_slack > 0u) {
            uint32_t future_bnds = 0u;
            if (cur < b1) future_bnds += 1u;
            if (cur < b2) future_bnds += 1u;
            if (rem_slack > 2u * future_bnds) {
                len = avg_hi - 1u;
            }
        }
        if (i == blk) {
            gf_start_out = cur;
            gf_end_out = cur + len;
            return;
        }
        cur += len;
    }
    gf_start_out = total_nf;
    gf_end_out = total_nf;
}

__aicore__ inline void compute_qkv_cross_branch_range(
    uint32_t branch_nf,
    uint32_t qkv_cores,
    uint32_t blk,
    uint32_t& gf_start_out,
    uint32_t& gf_end_out
) {
    compute_qkv_cross_branch_range_asym(branch_nf, branch_nf, branch_nf, qkv_cores, blk, gf_start_out, gf_end_out);
}

template <bool WeightND>
__aicore__ inline void aic_preload_qkv_panel_w0_mxfp8(
    const MegaKdaParams& p,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_pad,
    uint32_t qkv_cores,
    uint32_t blk,
    asc_load_l2_cache_mode w_l2,
    bool rev_order = false,
    uint32_t w32_sq = 0u,
    uint32_t w32_sv = 0u,
    bool w32_p0_disjoint = false,
    uint32_t w32_c30_br = 0u,
    uint32_t w32_c31_br = 3u
) {
    if (blk >= qkv_cores || panel_n == 0u) return;
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t branch_nf = panel_n * (HEAD_DIM / FRACTAL_W);
    const bool use_p0_cal = (qkv_cores == 32u) && w32_p0_disjoint &&
                            (w32_sq != 0u || w32_sv != 0u) &&
                            (w32_sq < branch_nf) && (w32_sv < branch_nf);
    const bool use_cross = (!WeightND) && (!use_p0_cal) && (qkv_cores >= 6u) && ((qkv_cores % 3u) != 0u);

    uint32_t br = 0u, lf_start = 0u, nf_mine = 0u;
    bool multi_br = false;
    if (use_p0_cal) {
        if (blk >= 30u) return;
        br = blk / 10u;
        const uint32_t b_blk = blk - br * 10u;
        const uint32_t sub_f = (w32_c31_br < 3u)
            ? (((br == w32_c30_br) ? w32_sq : 0u) + ((br == w32_c31_br) ? w32_sv : 0u))
            : ((br == 0u) ? w32_sq : w32_sv);
        const uint32_t rem = branch_nf - sub_f;
        lf_start = (rem * b_blk) / 10u;
        const uint32_t lf_end = (rem * (b_blk + 1u)) / 10u;
        nf_mine = lf_end - lf_start;
    } else if (use_cross) {
        const uint32_t eff_blk = rev_order ? (qkv_cores - 1u - blk) : blk;
        uint32_t gf0 = 0u, gf1 = 0u;
        compute_qkv_cross_branch_range(branch_nf, qkv_cores, eff_blk, gf0, gf1);
        if (gf0 >= gf1) return;
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint32_t b0 = b * branch_nf;
            const uint32_t b1 = b0 + branch_nf;
            const uint32_t s = (gf0 > b0) ? gf0 : b0;
            const uint32_t e = (gf1 < b1) ? gf1 : b1;
            if (s < e) {
                if (nf_mine == 0u) {
                    br = b;
                    lf_start = s - b0;
                    nf_mine = e - s;
                } else {
                    multi_br = true;
                }
            }
        }
    } else {
        const uint32_t base_c = qkv_cores / 3u;
        const uint32_t rem_c  = qkv_cores - base_c * 3u;
        const uint32_t c0 = base_c + ((rem_c >= 1u) ? 1u : 0u);
        const uint32_t c1 = base_c + ((rem_c >= 2u) ? 1u : 0u);
        uint32_t c_br = c0, b_blk = blk;
        if (blk >= c0 + c1) {
            br = 2u; c_br = base_c; b_blk = blk - (c0 + c1);
        } else if (blk >= c0) {
            br = 1u; c_br = c1; b_blk = blk - c0;
        }
        const uint32_t b_eff = rev_order ? (c_br - 1u - b_blk) : b_blk;
        lf_start = (branch_nf * b_eff) / c_br;
        const uint32_t lf_end = (branch_nf * (b_eff + 1u)) / c_br;
        nf_mine = lf_end - lf_start;
    }
    if (nf_mine == 0u) return;

    const uint32_t max_1pass_nf = (m_pad <= 96u) ? 32u : 24u;
    const uint32_t max_slot_nf = static_cast<uint32_t>(
        CubeMem::L0C_SLOT_BYTES / (static_cast<uint64_t>(m_pad) * FRACTAL_W * sizeof(float)));
    uint32_t first_nf = nf_mine;
    if (multi_br || nf_mine > max_1pass_nf) {
        uint32_t max_nf_chunk = (m_pad <= 48u) ? 32u : ((m_pad <= 64u) ? 24u : (use_cross ? 20u : 16u));
        if (max_slot_nf < max_nf_chunk) max_nf_chunk = max_slot_nf;
        if (max_nf_chunk == 0u) max_nf_chunk = 8u;
        if (nf_mine > max_nf_chunk) {
            const uint32_t n_chunks = dev_ceil_div(nf_mine, max_nf_chunk);
            first_nf = nf_mine / n_chunks;
            if (first_nf == 0u) return;
        }
    }

    const uint32_t w_n0 = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + lf_start * FRACTAL_W;
    const uint32_t nt = first_nf * FRACTAL_W;
    aic_mxfp8_preload_w0_only<WeightND>(
        to_gm_ptr<const fp8>(p.w_qkv),
        to_gm_ptr<const uint8_t>(p.w_qkv_scale),
        m_pad, w_n0, nt, nt, w_qkv_total_n,
        0u, p.H, p.H, 0u, w_l2);
}

template <bool WeightND, bool AIsNZ = false, bool SkipFixWait = false, bool WeightMXFP8 = false>
__aicore__ inline void aic_run_qkv_panel_to_gm(
    const MegaKdaParams& p,
    __gm__ float* raw_panel_gm,
    __gm__ const bf16* hidden_g,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t qkv_cores,
    uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    __gm__ const fp8* x_fp8_override = nullptr,
    bool w0_preloaded = false,
    bool raw_bf16 = false,
    bool skip_fix_barrier = false,
    uint32_t w32_sq = 0u,
    uint32_t w32_sv = 0u,
    bool w32_p0_disjoint = false,
    bool rev_order = false,
    uint32_t w32_c30_br = 0u,
    uint32_t w32_c31_br = 3u
) {
    if (blk >= qkv_cores || panel_n == 0u) return;

    __gm__ const bf16*    w_qkv_gm  = to_gm_ptr<const bf16>(p.w_qkv);
    __gm__ const fp8*     x_fp8     = WeightMXFP8 ? ((x_fp8_override != nullptr) ? x_fp8_override : get_x_fp8_ptr(p)) : nullptr;
    __gm__ const uint8_t* x_sc      = WeightMXFP8 ? get_x_scale_ptr(p) : nullptr;
    __gm__ const fp8*     w_qkv_fp8 = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_qkv) : nullptr;
    __gm__ const uint8_t* w_qkv_sc  = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_qkv_scale) : nullptr;
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t panel_cols = 3u * panel_n * HEAD_DIM;
    const uint32_t branch_nf = panel_n * (HEAD_DIM / FRACTAL_W);
    __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };

    // Calibrated 32-Core QKV (NZ & ND; C0..29 10+10+10 on reduced Q/K/V, C30/C31 1-GEMM or K+V tails):
    const bool use_p0_cal = WeightMXFP8 && (qkv_cores == 32u) && w32_p0_disjoint &&
                            (w32_sq != 0u || w32_sv != 0u) &&
                            (w32_sq < branch_nf) && (w32_sv < branch_nf);

    // Boundary-Compensated Cross-Branch Partition for NZ non-multiple-of-3 qkv_cores (e.g. 29c Prologue split_beta_lr):
    if constexpr (WeightMXFP8 && !WeightND) {
        const bool use_cross = (!use_p0_cal) && (qkv_cores >= 6u) && ((qkv_cores % 3u) != 0u);
        if (use_cross) {
            const uint32_t eff_blk = rev_order ? (qkv_cores - 1u - blk) : blk;
            uint32_t gf0 = 0u, gf1 = 0u;
            compute_qkv_cross_branch_range(branch_nf, qkv_cores, eff_blk, gf0, gf1);
            if (gf0 >= gf1) return;

            uint32_t br_cnt = 0u;
            uint32_t single_br = 0u, single_lf0 = 0u, single_nf = 0u;
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t b0 = b * branch_nf;
                const uint32_t b1 = b0 + branch_nf;
                const uint32_t s = (gf0 > b0) ? gf0 : b0;
                const uint32_t e = (gf1 < b1) ? gf1 : b1;
                if (s < e) {
                    if (br_cnt == 0u) {
                        single_br = b;
                        single_lf0 = s - b0;
                        single_nf = e - s;
                    }
                    br_cnt += 1u;
                }
            }
            const uint32_t max_1pass_nf =
                (m_pad <= 48u || ((!SkipFixWait) && m_pad <= 96u)) ? 32u : 24u;
            if (br_cnt == 1u && single_nf <= max_1pass_nf) {
                const uint32_t w_n0 = (single_br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + single_lf0 * FRACTAL_W;
                const uint32_t dst_n0 = (single_br * branch_nf + single_lf0) * FRACTAL_W;
                const uint32_t nt = single_nf * FRACTAL_W;
                aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
                    l0c[0], x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                    m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                    0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, w0_preloaded);
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                if (raw_bf16) {
                    asc_copy_l0c2gm(
                        reinterpret_cast<__gm__ bf16*>(raw_panel_gm) + dst_n0, l0c[0],
                        static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                        panel_cols, static_cast<uint16_t>(m_pad),
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::F322BF16,
                        asc_relu_pre_mode::NONE,
                        false, true, false, false);
                } else {
                    asc_copy_l0c2gm(
                        raw_panel_gm + dst_n0, l0c[0],
                        static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                        panel_cols, static_cast<uint16_t>(m_pad),
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::NoQuant,
                        asc_relu_pre_mode::NONE,
                        false, true, false, false);
                }
                if (!skip_fix_barrier && (!SkipFixWait || (static_cast<uint64_t>(m_pad) * nt * sizeof(float) > CubeMem::L0C_SLOT_BYTES))) {
                    pipe_barrier(PIPE_FIX);
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                } else if (skip_fix_barrier) {
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                }
                return;
            }

            const uint32_t max_slot_nf = static_cast<uint32_t>(
                CubeMem::L0C_SLOT_BYTES / (static_cast<uint64_t>(m_pad) * FRACTAL_W * sizeof(float)));
            uint32_t max_nf_chunk = (m_pad <= 48u) ? 32u : ((m_pad <= 64u) ? 24u : 20u);
            if (max_slot_nf < max_nf_chunk) max_nf_chunk = max_slot_nf;
            if (max_nf_chunk == 0u) max_nf_chunk = 8u;

            uint32_t ci = 0u;
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t b0 = b * branch_nf;
                const uint32_t b1 = b0 + branch_nf;
                const uint32_t s = (gf0 > b0) ? gf0 : b0;
                const uint32_t e = (gf1 < b1) ? gf1 : b1;
                if (s >= e) continue;
                const uint32_t lf_s = s - b0;
                const uint32_t nf_b = e - s;
                const uint32_t n_chunks = dev_ceil_div(nf_b, max_nf_chunk);
                for (uint32_t k = 0u; k < n_chunks; ++k) {
                    const uint32_t l0 = lf_s + (nf_b * k) / n_chunks;
                    const uint32_t l1 = lf_s + (nf_b * (k + 1u)) / n_chunks;
                    const uint32_t chunk_nf = l1 - l0;
                    if (chunk_nf == 0u) continue;
                    const uint32_t w_n0 = (b * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + l0 * FRACTAL_W;
                    const uint32_t dst_n0 = (b * branch_nf + l0) * FRACTAL_W;
                    const uint32_t nt = chunk_nf * FRACTAL_W;
                    const uint32_t l0c_slot = ci & 1u;
                    aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
                        l0c[l0c_slot], x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                        m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                        0u, p.H, p.H, true, (ci >= 2u), l0c_slot, a_l2, w_l2,
                        0u, 0u, (ci == 0u && w0_preloaded));
                    pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
                    if (raw_bf16) {
                        asc_copy_l0c2gm(
                            reinterpret_cast<__gm__ bf16*>(raw_panel_gm) + dst_n0, l0c[l0c_slot],
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                            panel_cols, static_cast<uint16_t>(m_pad),
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::F322BF16,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                    } else {
                        asc_copy_l0c2gm(
                            raw_panel_gm + dst_n0, l0c[l0c_slot],
                            static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                            panel_cols, static_cast<uint16_t>(m_pad),
                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                            asc_unit_flag_mode::DISABLE,
                            asc_quant_mode::NoQuant,
                            asc_relu_pre_mode::NONE,
                            false, true, false, false);
                    }
                    pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
                    ci += 1u;
                }
            }
            if (ci >= 1u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 1u) & 1u);
            if (ci >= 2u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 2u) & 1u);
            if (ci > 0u && !skip_fix_barrier) pipe_barrier(PIPE_FIX);
            return;
        }
    }

    // Branch-Isolated Core Partition (Q / K / V assigned to disjoint core sets; plus 1-GEMM C30/C31 tails!):
    const uint32_t n_passes = (use_p0_cal && blk == 31u && w32_c31_br >= 3u) ? 2u : 1u;
    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        uint32_t br = 0u, lf_start = 0u, lf_end = 0u;
        if (use_p0_cal) {
            if (blk < 30u) {
                br = blk / 10u;
                const uint32_t b_blk = blk - br * 10u;
                const uint32_t b_eff = rev_order ? (9u - b_blk) : b_blk;
                const uint32_t sub_f = (w32_c31_br < 3u)
                    ? (((br == w32_c30_br) ? w32_sq : 0u) + ((br == w32_c31_br) ? w32_sv : 0u))
                    : ((br == 0u) ? w32_sq : w32_sv);
                const uint32_t rem = branch_nf - sub_f;
                lf_start = (rem * b_eff) / 10u;
                lf_end   = (rem * (b_eff + 1u)) / 10u;
            } else if (blk == 30u) {
                br = (w32_c31_br < 3u) ? w32_c30_br : 0u;
                lf_start = branch_nf - w32_sq; lf_end = branch_nf;
            } else {
                br = (w32_c31_br < 3u) ? w32_c31_br : ((pass == 0u) ? 1u : 2u);
                lf_start = branch_nf - w32_sv; lf_end = branch_nf;
            }
        } else {
            const uint32_t base_c = qkv_cores / 3u;
            const uint32_t rem_c  = qkv_cores - base_c * 3u;
            const uint32_t c0 = base_c + ((rem_c >= 1u) ? 1u : 0u);
            const uint32_t c1 = base_c + ((rem_c >= 2u) ? 1u : 0u);
            uint32_t c_br = c0, b_blk = blk;
            if (blk >= c0 + c1) {
                br = 2u; c_br = base_c; b_blk = blk - (c0 + c1);
            } else if (blk >= c0) {
                br = 1u; c_br = c1; b_blk = blk - c0;
            }
            const uint32_t b_eff = rev_order ? (c_br - 1u - b_blk) : b_blk;
            lf_start = (branch_nf * b_eff) / c_br;
            lf_end   = (branch_nf * (b_eff + 1u)) / c_br;
        }
        const uint32_t nf_mine = lf_end - lf_start;
        if (nf_mine == 0u) continue;
        const bool pass_skip_fix = skip_fix_barrier && (pass + 1u == n_passes);

        const uint32_t max_1pass_nf =
            (WeightMXFP8 && (m_pad <= 48u || ((!SkipFixWait) && m_pad <= 96u))) ? 32u : 24u;
        if (nf_mine <= max_1pass_nf) {
            const uint32_t w_n0 = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + lf_start * FRACTAL_W;
            const uint32_t dst_n0 = (br * branch_nf + lf_start) * FRACTAL_W;
            const uint32_t nt = nf_mine * FRACTAL_W;
            if constexpr (WeightMXFP8) {
                aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
                    l0c[0], x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                    m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                    0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, (pass == 0u && w0_preloaded));
            } else {
                aic_gemm_tile_to_l0c<WeightND, (!WeightND || AIsNZ), AIsNZ, (!WeightND)>(
                    l0c[0], hidden_g, w_qkv_gm,
                    m_valid, m_pad, w_n0, nt, w_qkv_total_n,
                    0u, p.H, p.H, true, false, 0u, a_l2, w_l2);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            if (raw_bf16) {
                asc_copy_l0c2gm(
                    reinterpret_cast<__gm__ bf16*>(raw_panel_gm) + dst_n0, l0c[0],
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                    panel_cols, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            } else {
                asc_copy_l0c2gm(
                    raw_panel_gm + dst_n0, l0c[0],
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                    panel_cols, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            }
            if (!pass_skip_fix && (!SkipFixWait || (static_cast<uint64_t>(m_pad) * nt * sizeof(float) > CubeMem::L0C_SLOT_BYTES))) {
                pipe_barrier(PIPE_FIX);
                pipe_sync<PIPE_FIX, PIPE_M>(0u);
            } else if (pass_skip_fix) {
                pipe_sync<PIPE_FIX, PIPE_M>(0u);
            }
            continue;
        }

        const uint32_t max_slot_nf = static_cast<uint32_t>(
            CubeMem::L0C_SLOT_BYTES / (static_cast<uint64_t>(m_pad) * FRACTAL_W * sizeof(float)));
        uint32_t max_nf_chunk = (WeightMXFP8 && m_pad <= 48u) ? 32u : ((m_pad <= 64u) ? 24u : 16u);
        if (max_slot_nf < max_nf_chunk) max_nf_chunk = max_slot_nf;
        if (max_nf_chunk == 0u) max_nf_chunk = 8u;
        const uint32_t n_chunks = dev_ceil_div(nf_mine, max_nf_chunk);
        uint32_t ci = 0u;
        for (uint32_t k = 0u; k < n_chunks; ++k) {
            const uint32_t l0 = lf_start + (nf_mine * k) / n_chunks;
            const uint32_t l1 = lf_start + (nf_mine * (k + 1u)) / n_chunks;
            const uint32_t chunk_nf = l1 - l0;
            if (chunk_nf == 0u) continue;
            const uint32_t w_n0 = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + l0 * FRACTAL_W;
            const uint32_t dst_n0 = (br * branch_nf + l0) * FRACTAL_W;
            const uint32_t nt = chunk_nf * FRACTAL_W;
            const uint32_t l0c_slot = ci & 1u;
            if constexpr (WeightMXFP8) {
                aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
                    l0c[l0c_slot], x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                    m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                    0u, p.H, p.H, true, (ci >= 2u), l0c_slot, a_l2, w_l2,
                    0u, 0u, (pass == 0u && k == 0u && w0_preloaded));
            } else {
                aic_gemm_tile_to_l0c<WeightND, (!WeightND || AIsNZ), AIsNZ, (!WeightND)>(
                    l0c[l0c_slot], hidden_g, w_qkv_gm,
                    m_valid, m_pad, w_n0, nt, w_qkv_total_n,
                    0u, p.H, p.H, true, (ci >= 2u), l0c_slot, a_l2, w_l2);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
            if (raw_bf16) {
                asc_copy_l0c2gm(
                    reinterpret_cast<__gm__ bf16*>(raw_panel_gm) + dst_n0, l0c[l0c_slot],
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                    panel_cols, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            } else {
                asc_copy_l0c2gm(
                    raw_panel_gm + dst_n0, l0c[l0c_slot],
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                    panel_cols, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            }
            pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
            ci += 1u;
        }
        if (ci >= 1u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 1u) & 1u);
        if (ci >= 2u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 2u) & 1u);
        if (ci > 0u && !pass_skip_fix) pipe_barrier(PIPE_FIX);
    }
}

template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_run_z_panel_to_gm(
    const MegaKdaParams& p,
    __gm__ bf16* ws_gate_gm,
    __gm__ const bf16* hidden_g,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t z_cores,
    uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2
) {
    if (blk >= z_cores || panel_n == 0u) return;

    __gm__ const bf16* w_z_gm = to_gm_ptr<const bf16>(p.w_z);
    const uint32_t w_z_off = p.w_z_head_offset * HEAD_DIM;
    const uint32_t w_z_total_n = p.w_z_n_total * HEAD_DIM;
    const uint32_t total_nf = panel_n * (HEAD_DIM / FRACTAL_W);
    const uint32_t nf_start = (total_nf * blk) / z_cores;
    const uint32_t nf_end   = (total_nf * (blk + 1u)) / z_cores;
    if (nf_start >= nf_end) return;

    __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
    const uint32_t nf_mine = nf_end - nf_start;
    if (nf_mine <= 24u) {
        const uint32_t n0 = h0 * HEAD_DIM + nf_start * FRACTAL_W;
        const uint32_t nt = nf_mine * FRACTAL_W;
        aic_gemm_tile_to_l0c<WeightND, (!WeightND || AIsNZ), AIsNZ>(
            l0c[0], hidden_g, w_z_gm,
            m_valid, m_pad, w_z_off + n0, nt, w_z_total_n,
            0u, p.H, p.H, true, false, 0u, a_l2, w_l2);
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            ws_gate_gm + n0, l0c[0],
            static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        pipe_barrier(PIPE_FIX);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);
        return;
    }
    const uint32_t max_nf_chunk = (m_pad <= 64u) ? 24u : 16u;
    const uint32_t n_chunks = dev_ceil_div(nf_mine, max_nf_chunk);
    uint32_t ci = 0u;
    for (uint32_t k = 0u; k < n_chunks; ++k) {
        const uint32_t c0 = nf_start + (nf_mine * k) / n_chunks;
        const uint32_t c1 = nf_start + (nf_mine * (k + 1u)) / n_chunks;
        const uint32_t chunk_nf = c1 - c0;
        if (chunk_nf == 0u) continue;
        const uint32_t n0 = h0 * HEAD_DIM + c0 * FRACTAL_W;
        const uint32_t nt = chunk_nf * FRACTAL_W;
        const uint32_t l0c_slot = ci & 1u;

        aic_gemm_tile_to_l0c<WeightND, (!WeightND || AIsNZ), AIsNZ>(
            l0c[l0c_slot], hidden_g, w_z_gm,
            m_valid, m_pad, w_z_off + n0, nt, w_z_total_n,
            0u, p.H, p.H, true, (ci >= 2u), l0c_slot, a_l2, w_l2);
        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
        asc_copy_l0c2gm(
            ws_gate_gm + n0, l0c[l0c_slot],
            static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);

        pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
        ci += 1u;
    }
    if (ci >= 1u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 1u) & 1u);
    if (ci >= 2u) pipe_wait<PIPE_FIX, PIPE_M>((ci - 2u) & 1u);
    if (ci > 0u) pipe_barrier(PIPE_FIX);
}

__aicore__ inline __gm__ float* get_raw_panel_slot_ptr(
    const MegaKdaParams& p, const HeadPanelPlan& hp, uint32_t s
) {
    return reinterpret_cast<__gm__ float*>(
        to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv +
        static_cast<uint64_t>(s) * hp.raw_slot_bytes);
}

__aicore__ inline uint64_t get_raw_panel_disjoint_off(
    const HeadPanelPlan& hp, uint32_t rows_g, uint32_t p_idx
) {
    uint64_t off = 0ull;
    for (uint32_t i = 0u; i < p_idx; ++i) {
        const uint32_t pn = hp.h_off[i + 1u] - hp.h_off[i];
        const uint64_t bytes =
            static_cast<uint64_t>(rows_g) * static_cast<uint64_t>(3u * pn * HEAD_DIM) * sizeof(bf16);
        off += ((bytes + 511ull) / 512ull) * 512ull;
    }
    return off;
}

__aicore__ inline __gm__ float* get_raw_panel_disjoint_ptr(
    const MegaKdaParams& p, const HeadPanelPlan& hp, uint32_t rows_g, uint32_t p_idx
) {
    return reinterpret_cast<__gm__ float*>(
        to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv +
        get_raw_panel_disjoint_off(hp, rows_g, p_idx));
}

#if CCE_MEGA_KDA_TU_ROLE != 1
#if defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 1) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
// 18-TU B=16 NZ isolation guard: keeps m8_dispatch & m8_preh0_dispatch 4KB-page-clean (pg=1) and hot VF a56/c2_ch0 aligned.
static __aicore__ __attribute__((noinline, aligned(4096))) void aic_run_cubeh0_panel_split2_m8_dispatch(
#else
static __aicore__ __attribute__((noinline)) void aic_run_cubeh0_panel_split2_m8_dispatch(
#endif
    const cubeh0::CubeH0PanelArgs& a, uint32_t blk
) {
    cubeh0::aic_run_cubeh0_panel_split2<2u, 6u, 7u, false>(a, blk);
}

// Register-immediate packed (br<<14 | lf0<<6 | nf) LUT for V69b Zero-26f-in-P2 Lockstep K=3:
//   P0+P1 in {50f,51f}; P0+P1+P2 = 22x74f + 8x75f; C30: P1=Fb(32h)+12f Q, P2=24f Q;
//   C31: P1=Gb(32h)+16f K, P2=12f K(l0c0)+12f V(l0c1, dual-L0C overlap) + upper-L0C 1h Fb+Gb!
__aicore__ inline uint32_t m8v69b_p1_pack(uint32_t blk) {
    switch (blk) {
        case  0u: return (0u << 14) | (194u << 6) | 25u;
        case  1u: return (0u << 14) | (219u << 6) | 25u;
        case  2u: return (2u << 14) | (  0u << 6) | 25u;
        case  3u: return (2u << 14) | ( 25u << 6) | 25u;
        case  4u: return (0u << 14) | (  0u << 6) | 24u;
        case  5u: return (0u << 14) | ( 24u << 6) | 24u;
        case  6u: return (0u << 14) | ( 48u << 6) | 24u;
        case  7u: return (0u << 14) | ( 72u << 6) | 24u;
        case  8u: return (0u << 14) | ( 96u << 6) | 24u;
        case  9u: return (0u << 14) | (120u << 6) | 24u;
        case 10u: return (2u << 14) | ( 50u << 6) | 25u;
        case 11u: return (2u << 14) | ( 75u << 6) | 25u;
        case 12u: return (2u << 14) | (100u << 6) | 26u;
        case 13u: return (2u << 14) | (126u << 6) | 26u;
        case 14u: return (1u << 14) | (  0u << 6) | 25u;
        case 15u: return (1u << 14) | ( 25u << 6) | 25u;
        case 16u: return (1u << 14) | ( 50u << 6) | 25u;
        case 17u: return (1u << 14) | ( 75u << 6) | 25u;
        case 18u: return (1u << 14) | (100u << 6) | 24u;
        case 19u: return (1u << 14) | (124u << 6) | 24u;
        case 20u: return (2u << 14) | (152u << 6) | 26u;
        case 21u: return (2u << 14) | (178u << 6) | 26u;
        case 22u: return (2u << 14) | (204u << 6) | 26u;
        case 23u: return (2u << 14) | (230u << 6) | 26u;
        case 24u: return (1u << 14) | (148u << 6) | 24u;
        case 25u: return (1u << 14) | (172u << 6) | 24u;
        case 26u: return (1u << 14) | (196u << 6) | 24u;
        case 27u: return (1u << 14) | (220u << 6) | 24u;
        case 28u: return (0u << 14) | (144u << 6) | 25u;
        default:  return (0u << 14) | (169u << 6) | 25u;
    }
}

__aicore__ inline uint32_t m8v69b_p2_pack(uint32_t blk) {
    switch (blk) {
        case  0u: return (1u << 14) | ( 48u << 6) | 24u;
        case  1u: return (1u << 14) | ( 72u << 6) | 24u;
        case  2u: return (1u << 14) | ( 96u << 6) | 25u;
        case  3u: return (1u << 14) | (121u << 6) | 25u;
        case  4u: return (1u << 14) | (146u << 6) | 25u;
        case  5u: return (1u << 14) | (171u << 6) | 25u;
        case  6u: return (1u << 14) | (196u << 6) | 25u;
        case  7u: return (1u << 14) | (221u << 6) | 25u;
        case  8u: return (2u << 14) | (  0u << 6) | 24u;
        case  9u: return (2u << 14) | ( 24u << 6) | 24u;
        case 10u: return (2u << 14) | ( 48u << 6) | 24u;
        case 11u: return (2u << 14) | ( 72u << 6) | 24u;
        case 12u: return (0u << 14) | (  0u << 6) | 23u;
        case 13u: return (0u << 14) | ( 23u << 6) | 23u;
        case 14u: return (0u << 14) | ( 46u << 6) | 23u;
        case 15u: return (0u << 14) | ( 69u << 6) | 23u;
        case 16u: return (0u << 14) | ( 92u << 6) | 23u;
        case 17u: return (0u << 14) | (115u << 6) | 23u;
        case 18u: return (2u << 14) | ( 96u << 6) | 25u;
        case 19u: return (2u << 14) | (121u << 6) | 25u;
        case 20u: return (0u << 14) | (138u << 6) | 23u;
        case 21u: return (0u << 14) | (161u << 6) | 23u;
        case 22u: return (0u << 14) | (184u << 6) | 24u;
        case 23u: return (0u << 14) | (208u << 6) | 24u;
        case 24u: return (2u << 14) | (146u << 6) | 25u;
        case 25u: return (2u << 14) | (171u << 6) | 25u;
        case 26u: return (2u << 14) | (196u << 6) | 25u;
        case 27u: return (2u << 14) | (221u << 6) | 25u;
        case 28u: return (1u << 14) | (  0u << 6) | 24u;
        default:  return (1u << 14) | ( 24u << 6) | 24u;
    }
}

static __aicore__ __attribute__((noinline)) void aic_run_cubeh0_panel_split2_m8_preh0_dispatch(
    const cubeh0::CubeH0PanelArgs& a, uint32_t blk, uint32_t wait_kq_fid
) {
    cubeh0::aic_run_cubeh0_panel_split2<2u, 6u, 7u, false, true>(a, blk, wait_kq_fid);
}
#endif

template <bool HasExtGate, bool WeightND, bool HasLowRankGate = false, bool WeightMXFP8 = false>
__aicore__ inline void run_head_panel_streamed_g1(
    const MegaKdaParams& p,
    const HeadPanelPlan& hp_in,
    uint32_t blk,
    uint32_t sub,
    uint32_t& sync_epoch
) {
    HeadPanelPlan hp = hp_in;
    const uint32_t b_cnt = p.B;
    const uint32_t rows_g = b_cnt * p.S;
    const uint32_t m_pad = dev_ceil_align(rows_g, FRACTAL_W);
    const uint32_t num_aiv = p.num_cores * 2u;
    const uint32_t aiv_id = blk * 2u + sub;
    SlotPtrs sp = get_slot_ptrs(p, 0u);

    const bool use_fused_conv_g1 =
        WeightMXFP8 && (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
        ((p.replayssm_enabled != 0u) || (p.init_state_is_bf16 != 0u));

    const bool skip_small_precom =
        WeightND && WeightMXFP8 && (p.rec_state_is_bf16 != 0u) && (p.B <= 4u);
    const uint32_t precom_min_acc = (WeightND && !WeightMXFP8) ? 3u : (skip_small_precom ? 4u : 1u);
    const bool precom_eligible =
        (p.replayssm_enabled != 0u) && (p.N >= 72u) &&
        (((p.S >= 2u) && (p.B <= 32u)) ||
         ((p.S == 1u) && (p.B >= 12u) && (static_cast<uint64_t>(p.B) * p.N <= 1920ull)));
    // AIC in MXFP8 g1 only uses did_precom_all when m_pad >= 48 (StreamO / high-token panel switch).
    // Skipping the scalar GM read on AIC for m_pad <= 32 keeps B=1..4 at literal zero-DCCI entry!
    bool did_precom_all = false;
    if (precom_eligible) {
        if ASC_IS_AIC {
            if (!WeightMXFP8 || m_pad >= 48u) {
                did_precom_all = vec::aiv_has_replay_acc_ge(p, precom_min_acc);
            }
        } else {
            did_precom_all = vec::aiv_has_replay_acc_ge(p, precom_min_acc);
        }
    }

    // Pre-commit-aware Prologue-heavy panel switch (rows_g in [72..128], m_pad >= 48 for strict AIC/AIV symmetry):
    //   - max acc >= 4 (a=4,5,6): 48+36+12 (K=3, P0 hidden behind precommit, small 12h tail!)
    if constexpr (WeightMXFP8) {
        if (use_fused_conv_g1 && did_precom_all && p.num_cores == 32u && p.N == 96u &&
            m_pad >= 48u && rows_g >= 72u && rows_g <= 128u && ((p.runtime_flags & MKDA_FLAG_HP_PANELS_MASK) == 0u)) {
            if (vec::aiv_has_replay_acc_ge(p, 4u)) {
                hp.h_off[0] = 0u;
                hp.h_off[1] = 48u;
                hp.h_off[2] = 84u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 48u;
                hp.num_panels = 3u;
                const uint64_t slot_raw =
                    static_cast<uint64_t>(rows_g) * static_cast<uint64_t>(3u * 48u * HEAD_DIM) * sizeof(bf16);
                hp.raw_slot_bytes = ((slot_raw + 511ull) / 512ull) * 512ull;
            } else if (!WeightND) {
                // NZ B=16 a3 (acc in 1..3): 24+28+28+16 K=4 (exact 6+7+7+4=24 AIV waves, small 16h tail, StreamO 52/80/96!)
                hp.h_off[0] = 0u;
                hp.h_off[1] = 24u;
                hp.h_off[2] = 52u;
                hp.h_off[3] = 80u;
                hp.h_off[4] = 96u;
                hp.max_panel_n = 28u;
                hp.num_panels = 4u;
                const uint64_t slot_raw =
                    static_cast<uint64_t>(rows_g) * static_cast<uint64_t>(3u * 28u * HEAD_DIM) * sizeof(bf16);
                hp.raw_slot_bytes = ((slot_raw + 511ull) / 512ull) * 512ull;
            }
        }
    }
    const uint32_t K = hp.num_panels;

    // Zero-extra-memory Full-ND Dual-Engine activation buffers carved from the unused tail of ws_raw_qkv:
    //   - BF16:  ws_x_nz [H/16, m_pad, 16] BF16 + ws_yg_nz [P/16, m_pad, 16] BF16
    //   - MXFP8: ws_x_fp8_nz [H/32, m_pad, 32] FP8 (packed in Prologue!) + ws_yg_fp8 in-place [P/32, m_pad, 32] FP8!
    const uint64_t avail_raw_bytes =
        ((static_cast<uint64_t>(rows_g) * 3ull * p.P * sizeof(float) + 511ull) / 512ull) * 512ull;
    const uint64_t x_nz_bytes =
        ((static_cast<uint64_t>(m_pad) * p.H * sizeof(bf16) + 511ull) / 512ull) * 512ull;
    const uint64_t yg_nz_bytes =
        ((static_cast<uint64_t>(m_pad) * p.P * sizeof(bf16) + 511ull) / 512ull) * 512ull;
    const uint64_t x_fp8_nz_bytes =
        ((static_cast<uint64_t>(m_pad) * p.H + 511ull) / 512ull) * 512ull;
    const bool use_x_nz = (!WeightMXFP8) && WeightND && (hp.raw_slot_bytes * 2ull + x_nz_bytes <= avail_raw_bytes);
    const uint64_t yg_off_in_raw = hp.raw_slot_bytes * 2ull + (use_x_nz ? x_nz_bytes : 0ull);
    const bool use_yg_nz = (!WeightMXFP8) && WeightND && (rows_g == m_pad) && (yg_off_in_raw + yg_nz_bytes <= avail_raw_bytes);
    // v6.3 Unified Zero-Env-Var Decoupled Producer-Consumer + StreamO + O_AIVSYNC gate:
    //   - MXFP8 (NZ & ND, ReplaySSM & SchB, B=1..16): enabled universally (T1/T2/T4 all-CLEAN wins!)
    //   - BF16: strictly disabled (100% untouched vs v6.1/v6.2!)
    const bool uniform_2d = WeightMXFP8 && is_dense_uniform_2d(p);
    const bool ragged_2d  = (p.hidden_2d_rows != 0u) && (!uniform_2d);
    const uint64_t disjoint_raw_total = get_raw_panel_disjoint_off(hp, rows_g, K);
    const bool pc_regime_ok = WeightMXFP8;
    const bool need_x_fp8_nz_for_pc = WeightND && ((m_pad > 32u) || (hp.use_zbaic == 0u));
    const bool pc_want =
        WeightMXFP8 && use_fused_conv_g1 && (!ragged_2d) &&
        pc_regime_ok && (K >= 2u) && (K <= MAX_HEAD_PANELS) &&
        (disjoint_raw_total + (need_x_fp8_nz_for_pc ? x_fp8_nz_bytes : 0ull) <= avail_raw_bytes);
    const uint64_t x_fp8_nz_off = pc_want ? disjoint_raw_total : (hp.raw_slot_bytes * 2ull);
    // On ND B<=5 ZBAIC (m_pad<=32, hp.use_zbaic!=0), reading X directly from GM avoids Prologue pack + sync!
    // Scoped to preserve X_NZ on ND B=4 SchB (hp.use_zbaic==0) per T1 0ad9693 README!
    const bool use_x_fp8_nz = WeightMXFP8 && WeightND && ((m_pad > 32u) || (hp.use_zbaic == 0u)) &&
                              (x_fp8_nz_off + x_fp8_nz_bytes <= avail_raw_bytes);
    const uint64_t yg_fp8_nz_bytes =
        ((static_cast<uint64_t>(m_pad) * p.P + 511ull) / 512ull) * 512ull;
    const uint64_t yg_fp8_nz_off = x_fp8_nz_off + (use_x_fp8_nz ? x_fp8_nz_bytes : 0ull);
    // Carve m_pad-aligned ws_yg_fp8 in unused ws_raw_qkv tail to unlock Dual-Engine YgNZ when rows_g != m_pad!
    // Scoped to ZBAIC (ND B<=5 40+32+24) so ND B=4 SchB (Lockstep-PC 40+40+16, hp.use_zbaic==0) keeps zero regression!
    const bool use_yg_fp8_nz_tail =
        WeightMXFP8 && WeightND && (hp.use_zbaic != 0u) && (rows_g != m_pad) &&
        (yg_fp8_nz_off + yg_fp8_nz_bytes <= avail_raw_bytes);
    const bool use_yg_fp8_nz = WeightMXFP8 && WeightND && ((rows_g == m_pad) || use_yg_fp8_nz_tail);
    if (use_yg_fp8_nz_tail) {
        sp.ws_yg_fp8 = reinterpret_cast<__gm__ fp8*>(
            to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv + yg_fp8_nz_off);
    }
    __gm__ bf16* ws_x_nz = reinterpret_cast<__gm__ bf16*>(
        to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv + hp.raw_slot_bytes * 2ull);
    __gm__ bf16* ws_yg_nz = reinterpret_cast<__gm__ bf16*>(
        to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv + yg_off_in_raw);
    __gm__ fp8* ws_x_fp8_nz = reinterpret_cast<__gm__ fp8*>(
        to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv + x_fp8_nz_off);

    // v6.2 MXFP8 Pre-Quant / Direct-NZ Pack overlapped with AIC Prologue P0 W0+SW0 HBM Preload!
    //   - Dense BF16 NZ : AIV quantizes BF16->ws_x_fp8 || AIC preloads W_qkv(P0,kc0)+SW0 -> aiv_publish!
    //   - Dense BF16 ND : AIV quantizes BF16 DIRECTLY->ws_x_fp8_nz (0 PackXNZ pass!) || AIC preloads W0 -> aiv_publish!
    //   - Pre-Quant  ND : AIV packs hidden->ws_x_fp8_nz || AIC preloads W0 -> aiv_publish!
    //   - Pre-Quant  NZ : ZERO pre-quant work, 0 sync overhead!
    const bool mxfp8_need_quant = WeightMXFP8 && (ragged_2d || p.hidden_is_prequant_fp8 == 0u);
    const bool mxfp8_direct_nz  = WeightMXFP8 && use_x_fp8_nz &&
                                  (!ragged_2d) && (p.hidden_is_prequant_fp8 == 0u);
    const bool mxfp8_need_pack  = WeightMXFP8 && use_x_fp8_nz && (!mxfp8_direct_nz);
    const bool mxfp8_overlap_p0 = WeightMXFP8 && (mxfp8_need_quant || mxfp8_need_pack) && (!ragged_2d);

    // v6.3-RC2 Clean Declarative Policy Extraction (strictly WeightMXFP8-isolated; BF16 100% untouched!):
    const bool use_decoupled_pc = pc_want && (WeightND || (!mxfp8_overlap_p0));
    const bool pc_tight_sync    = use_decoupled_pc;
    const bool pc_fast_pub      = use_decoupled_pc;
    const bool pc_zbaic         = WeightMXFP8 && use_decoupled_pc && (hp.use_zbaic != 0u);
    const bool pc_preload_qkv   = use_decoupled_pc && WeightMXFP8 && (!pc_zbaic);
    const bool pc_preload_wo    = use_decoupled_pc && WeightMXFP8;
    const bool pc_o_aivsync     = use_decoupled_pc && WeightMXFP8 && (!pc_zbaic) &&
                                  ((m_pad >= 48u) || (p.replayssm_enabled != 0u) || (rows_g <= 24u));
    const bool pc_stream_o      = use_decoupled_pc && WeightMXFP8 && (m_pad >= 48u);
    const bool nd_default_o2chunk =
        WeightND && WeightMXFP8 && (p.replayssm_enabled != 0u) && (m_pad > 48u) && (K == 4u);
    const uint32_t pc_max_ochunks =
        (use_decoupled_pc && WeightMXFP8 && hp.max_o_chunks >= 2u)
            ? static_cast<uint32_t>(hp.max_o_chunks)
            : (nd_default_o2chunk ? 2u : 3u);
    const uint32_t pc_o_first_p    = (K > pc_max_ochunks) ? (K - pc_max_ochunks) : 0u;
    const uint32_t pc_num_o_chunks = K - pc_o_first_p;
    const bool pc_o_split_elig     =
        WeightMXFP8 && pc_zbaic && (hp.use_o_split != 0u) &&
        (pc_num_o_chunks == 2u) && (m_pad <= 48u) && (p.P == 12288u) &&
        (p.H <= p.num_cores * 256u) && ((p.H / FRACTAL_W) >= p.num_cores) &&
        (hp.h_off[pc_o_first_p + 1u] >= 16u) && (hp.h_off[pc_o_first_p + 1u] < p.N);

    if constexpr (WeightMXFP8) {
        if (p.hidden_2d_rows != 0u) {
            if (!uniform_2d) {
                // Ragged 2D rare path: quant/pack to ND, sync, then optional ND->NZ pack
                if ASC_IS_AIV {
                    vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv);
                }
                global_sync_all(sync_epoch);
                if (use_x_fp8_nz) {
                    if ASC_IS_AIV {
                        vec::aiv_pack_x_fp8_nd2nz(ws_x_fp8_nz, get_x_fp8_ptr(p), rows_g, m_pad, p.H, aiv_id, num_aiv);
                    }
                    global_sync_all(sync_epoch);
                }
            }
        }
    }

    if ASC_IS_AIC {
        __gm__ const bf16*    hidden_g = to_gm_ptr<const bf16>(p.hidden);
        __gm__ const bf16*    w_o_gm   = to_gm_ptr<const bf16>(p.w_o);
        __gm__ const fp8*     x_fp8    = WeightMXFP8 ? get_x_fp8_ptr(p) : nullptr;
        __gm__ const uint8_t* x_sc     = WeightMXFP8 ? get_x_scale_ptr(p) : nullptr;
        __gm__ const fp8*     w_o_fp8  = WeightMXFP8 ? to_gm_ptr<const fp8>(p.w_o) : nullptr;
        __gm__ const uint8_t* w_o_sc   = WeightMXFP8 ? to_gm_ptr<const uint8_t>(p.w_o_scale) : nullptr;
        __gm__ bf16* out_g = get_out_ptr(p, uniform_2d);
        // When HasExtGate || HasLowRankGate, O_proj accumulates in l0c[1] ([128,256] f32 = 128 KB) so Stage K-2
        // O_proj can launch immediately after QKV(P_{K-1}) without waiting for l0c[0] FixPipe drain!
        constexpr bool OPROJ_USE_L0C1 = (HasExtGate || HasLowRankGate);
        __cc__ float* l0c0 = l0c_ptr<float>(OPROJ_USE_L0C1 ? CubeMem::L0C_SLOT_BYTES : 0ull);
        const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2 = select_weight_l2_mode<WeightND, WeightMXFP8>(p);

        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;

        // Guarded even-head (KC=256-aligned!) O_proj rebalance across Stage K-2, Stage K-1, and Epilogue:
        const uint32_t h_km2 = hp.h_off[K - 2u];
        const uint32_t h_km1 = hp.h_off[K - 1u];
        const uint32_t last_n = p.N - h_km1;
        const uint32_t o_s3_target = WeightMXFP8
            ? ((m_pad > 48u && last_n == 16u) ? 50u : (((last_n * 5u) / 2u) & ~1u))
            : (((last_n * 7u) / 2u) & ~1u);
        uint32_t o_s3_end = h_km1;
        uint32_t o_s2_end = h_km2;
        if (h_km1 - h_km2 < o_s3_target) {
            o_s3_end = (h_km1 >= 2u && ((h_km1 & ~1u) >= h_km2)) ? (h_km1 & ~1u) : h_km1;
            o_s2_end = (o_s3_end > o_s3_target) ? ((o_s3_end - o_s3_target) & ~1u) : 0u;
            if (o_s2_end > h_km2) o_s2_end = h_km2 & ~1u;
        }
        // Balanced K=3 SchB O_proj split (e.g. 32+32+32 @ B=6/10, 36+36+24 @ B=7, 40+40+16 @ B=16):
        if (WeightMXFP8 && p.replayssm_enabled == 0u && K == 3u && h_km2 >= 32u) {
            o_s2_end = h_km2 & ~1u;
            o_s3_end = h_km1 & ~1u;
        }
        // Early Stage K-3 O_proj split for K >= 5 (e.g. B=16 20+24+24+20+8):
        //   Moves O_proj(0..o_s1_end) into Stage K-3 (hidden behind Rec(P_{K-3})!) while keeping
        //   Stage K-2 QKV(P_{K-1}) + Fb/Gb strictly inside l0c[0] (zero clobber of persistent l0c[1]!).
        uint32_t o_s1_end = 0u;
        if constexpr (OPROJ_USE_L0C1 && WeightMXFP8) {
            if (K >= 5u && o_s2_end > 36u) {
                const uint32_t min_br_c = (p.num_cores >= 6u) ? ((p.num_cores - 2u) / 3u) : 1u;
                const uint32_t last_qkv_max_nf = ((last_n * (HEAD_DIM / FRACTAL_W)) + min_br_c - 1u) / min_br_c;
                if (static_cast<uint64_t>(m_pad) * last_qkv_max_nf * FRACTAL_W * sizeof(float) <= CubeMem::L0C_SLOT_BYTES) {
                    const uint32_t h_km3 = hp.h_off[K - 3u] & ~1u;
                    const uint32_t want_s1 = (o_s2_end - 36u) & ~1u;
                    o_s1_end = (want_s1 < h_km3) ? want_s1 : h_km3;
                }
            }
        }
        bool o_inited = false;

        const bool ded_fb = (p.num_cores >= 4u) && (((p.num_cores - 1u) / 3u) == (p.num_cores / 3u));
        const bool split_lr =
            HasLowRankGate && (p.num_cores >= 8u) && (((p.num_cores - 2u) / 3u) == ((p.num_cores - 1u) / 3u));
        const bool split_beta_ext =
            (!HasLowRankGate) && (p.num_cores >= 8u) && (p.N == p.N_pad) &&
            (((p.num_cores - 2u) / 3u) == ((p.num_cores - 1u) / 3u));

        __gm__ bf16* ws_fa_tmp_gm =
            reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
        __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;

        const bool nd_403224_1g =
            WeightND && WeightMXFP8 && HasLowRankGate && use_decoupled_pc && pc_zbaic &&
            (p.num_cores == 32u) && (hp.use_p0_cal != 0u) && (K == 3u) &&
            (hp.h_off[0] == 0u) && (hp.h_off[1] == 40u) && (hp.h_off[2] == 72u) && (hp.h_off[3] == 96u);

        // Prologue: QKV(P0) || Aux(Beta || Fa + Fb(P0)) [|| LowRankGate(Ga + Gb(P0)) when HasLowRankGate]
        {
            const uint32_t p0_n = hp.h_off[1] - hp.h_off[0];
            __gm__ float* raw_p0 = get_raw_panel_slot_ptr(p, hp, 0u);
            if constexpr (HasLowRankGate) {
                // Decoupled-PC ReplaySSM splits Beta off C30 up to p0_n<=36 on NZ (1-pass 29c!) and p0_n<=24 on ND B<=8 (KC=512!)
                const uint32_t eff_sb_max_p0 = WeightND
                    ? ((use_decoupled_pc && p.replayssm_enabled != 0u && m_pad <= 48u && (!nd_403224_1g)) ? 24u : 20u)
                    : ((use_decoupled_pc && p.replayssm_enabled != 0u) ? 36u : 24u);
                const bool split_beta_lr =
                    split_lr && (p.num_cores >= 32u) && (p.N == p.N_pad) &&
                    (WeightMXFP8 ? (p0_n <= eff_sb_max_p0) : (p0_n <= 18u));
                const uint32_t qkv_cores = split_beta_lr ? (p.num_cores - 3u)
                                         : (split_lr ? (p.num_cores - 2u) : (p.num_cores - 1u));
                const bool p0_use_cal =
                    WeightMXFP8 && use_decoupled_pc && (hp.use_p0_cal != 0u) &&
                    split_lr && (!split_beta_lr) && (WeightND || (!mxfp8_overlap_p0)) &&
                    (p.num_cores == 32u) && (WeightND ? nd_403224_1g : (p0_n >= 56u));
                const bool handled_p0 = p0_use_cal;
                if constexpr (WeightND && WeightMXFP8) {
                    if (p0_use_cal) {
                        // 1-GEMM-Per-Core P0 C30/31: C30=Q_tail(6f), C31=V_tail(12f)
                        constexpr uint32_t p0_c30_br = 0u;
                        constexpr uint32_t p0_c31_br = 2u;
                        if (mxfp8_overlap_p0) {
                            if (blk < 30u) {
                                aic_preload_qkv_panel_w0_mxfp8<true>(
                                    p, hp.h_off[0], p0_n, m_pad, 32u, blk, w_l2, false,
                                    static_cast<uint32_t>(hp.p0_sq), static_cast<uint32_t>(hp.p0_skv), true,
                                    p0_c30_br, p0_c31_br);
                            }
                            aiv_publish_to_all_aic(sync_epoch);
                        }
                        if (blk == 30u) {
                            if (use_x_fp8_nz) {
                                aic_run_fused_aux_tile_mxfp8<true, true, true, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            } else {
                                aic_run_fused_aux_tile_mxfp8<true, true, true, false>(
                                    p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            }
                            pipe_barrier(PIPE_FIX);
                            pipe_sync<PIPE_FIX, PIPE_M>(0u);
                            pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                        } else if (blk == 31u) {
                            if (use_x_fp8_nz) {
                                aic_run_lowrank_gate_tile_mxfp8<true, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            } else {
                                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                                    p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            }
                            pipe_barrier(PIPE_FIX);
                            pipe_sync<PIPE_FIX, PIPE_M>(0u);
                            pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                        }
                        if (use_x_fp8_nz) {
                            aic_run_qkv_panel_to_gm<true, true, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, 32u, blk, a_l2, w_l2, ws_x_fp8_nz,
                                (blk < 30u) && mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub,
                                static_cast<uint32_t>(hp.p0_sq), static_cast<uint32_t>(hp.p0_skv), true, false,
                                p0_c30_br, p0_c31_br);
                        } else {
                            aic_run_qkv_panel_to_gm<true, false, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, 32u, blk, a_l2, w_l2, nullptr,
                                (blk < 30u) && mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub,
                                static_cast<uint32_t>(hp.p0_sq), static_cast<uint32_t>(hp.p0_skv), true, false,
                                p0_c30_br, p0_c31_br);
                        }
                    }
                } else if constexpr (WeightMXFP8 && !WeightND) {
                    if (p0_use_cal) {
                        if (blk == 30u) {
                            aic_run_fused_aux_tile_mxfp8<false, true, true, false>(
                                p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        } else if (blk == 31u) {
                            aic_run_lowrank_gate_tile_mxfp8<true, false>(
                                p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                p0_n);
                        }
                        aic_run_qkv_panel_to_gm<false, false, false, true>(
                            p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                            rows_g, m_pad, 32u, blk, a_l2, w_l2, nullptr, false, use_fused_conv_g1, pc_fast_pub,
                            static_cast<uint32_t>(hp.p0_sq), static_cast<uint32_t>(hp.p0_skv), true, false);
                    }
                }
                if (!handled_p0) {
                if constexpr (WeightMXFP8) {
                    if (mxfp8_overlap_p0) {
                        if (blk < qkv_cores) {
                            aic_preload_qkv_panel_w0_mxfp8<WeightND>(
                                p, hp.h_off[0], p0_n, m_pad, qkv_cores, blk, w_l2);
                        }
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                }
                if (blk < qkv_cores) {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_qkv_panel_to_gm<WeightND, true, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, ws_x_fp8_nz, mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, nullptr, mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub);
                        }
                    } else {
                        aic_run_qkv_panel_to_gm<WeightND, false, false, false>(
                            p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    }
                } else if (split_beta_lr) {
                    if (blk == qkv_cores) {
                        if constexpr (WeightMXFP8) {
                            if (use_x_fp8_nz) {
                                aic_run_beta_only_mxfp8<WeightND, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                            } else {
                                aic_run_beta_only_mxfp8<WeightND, false>(
                                    p, x_fp8, x_sc, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                            }
                        } else {
                            aic_run_beta_only_bf16<WeightND>(
                                p, hidden_g, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                        }
                    } else if (blk == qkv_cores + 1u) {
                        if constexpr (WeightMXFP8) {
                            if (use_x_fp8_nz) {
                                aic_run_fused_aux_tile_mxfp8<WeightND, true, false, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            } else {
                                aic_run_fused_aux_tile_mxfp8<WeightND, true, false, false>(
                                    p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            }
                        } else {
                            aic_run_fused_aux_tile<WeightND, true, false>(
                                p, hidden_g, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        }
                    } else {
                        if constexpr (WeightMXFP8) {
                            if (use_x_fp8_nz) {
                                aic_run_lowrank_gate_tile_mxfp8<true, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            } else {
                                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                                    p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            }
                        } else {
                            aic_run_lowrank_gate_tile<true>(
                                p, hidden_g, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                p0_n);
                        }
                    }
                } else if (split_lr) {
                    if (blk == qkv_cores) {
                        if constexpr (WeightMXFP8) {
                            if (use_x_fp8_nz) {
                                aic_run_fused_aux_tile_mxfp8<WeightND, true, true, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            } else {
                                aic_run_fused_aux_tile_mxfp8<WeightND, true, true, false>(
                                    p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                    p0_n, ws_fa_tmp_gm);
                            }
                        } else {
                            aic_run_fused_aux_tile<WeightND, true>(
                                p, hidden_g, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        }
                    } else {
                        if constexpr (WeightMXFP8) {
                            if (use_x_fp8_nz) {
                                aic_run_lowrank_gate_tile_mxfp8<true, true>(
                                    p, ws_x_fp8_nz, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            } else {
                                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                                    p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                    p0_n);
                            }
                        } else {
                            aic_run_lowrank_gate_tile<true>(
                                p, hidden_g, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                p0_n);
                        }
                    }
                } else {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, true, true>(
                                p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                            aic_run_lowrank_gate_tile_mxfp8<true, true>(
                                p, ws_x_fp8_nz, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                p0_n);
                        } else {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, true, false>(
                                p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                            aic_run_lowrank_gate_tile_mxfp8<true, false>(
                                p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                                p0_n);
                        }
                    } else {
                        aic_run_fused_aux_tile<WeightND, true>(
                            p, hidden_g, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                            p0_n, ws_fa_tmp_gm);
                        aic_run_lowrank_gate_tile<true>(
                            p, hidden_g, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2,
                            p0_n);
                    }
                }
                }
            } else {
                const uint32_t qkv_cores = split_beta_ext ? (p.num_cores - 2u) : (p.num_cores - 1u);
                if constexpr (WeightMXFP8) {
                    if (mxfp8_overlap_p0) {
                        if (blk < qkv_cores) {
                            aic_preload_qkv_panel_w0_mxfp8<WeightND>(
                                p, hp.h_off[0], p0_n, m_pad, qkv_cores, blk, w_l2);
                        }
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                }
                if (blk < qkv_cores) {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_qkv_panel_to_gm<WeightND, true, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, ws_x_fp8_nz, mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false, true>(
                                p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, nullptr, mxfp8_overlap_p0, use_fused_conv_g1, pc_fast_pub);
                        }
                    } else {
                        aic_run_qkv_panel_to_gm<WeightND, false, false, false>(
                            p, raw_p0, hidden_g, hp.h_off[0], p0_n,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    }
                    if constexpr (!HasExtGate) {
                        aic_run_z_panel_to_gm<WeightND>(
                            p, sp.ws_gate, hidden_g, hp.h_off[0], p0_n,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    }
                } else if (split_beta_ext && blk == qkv_cores) {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_beta_only_mxfp8<WeightND, true>(
                                p, ws_x_fp8_nz, x_sc, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                        } else {
                            aic_run_beta_only_mxfp8<WeightND, false>(
                                p, x_fp8, x_sc, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                        }
                    } else {
                        aic_run_beta_only_bf16<WeightND>(
                            p, hidden_g, sp.ws_beta, rows_g, m_pad, a_l2, w_l2);
                    }
                } else if (split_beta_ext) {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, false, true>(
                                p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        } else {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, false, false>(
                                p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        }
                    } else {
                        aic_run_fused_aux_tile<WeightND, true, false>(
                            p, hidden_g, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                            p0_n, ws_fa_tmp_gm);
                    }
                } else {
                    if constexpr (WeightMXFP8) {
                        if (use_x_fp8_nz) {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, true, true>(
                                p, ws_x_fp8_nz, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        } else {
                            aic_run_fused_aux_tile_mxfp8<WeightND, true, true, false>(
                                p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                                p0_n, ws_fa_tmp_gm);
                        }
                    } else {
                        aic_run_fused_aux_tile<WeightND, true>(
                            p, hidden_g, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2,
                            p0_n, ws_fa_tmp_gm);
                    }
                }
            }
        }
        if (use_decoupled_pc) {
            if (pc_zbaic) {
                aic_publish_panel_zbaic(0u);
            } else {
                if constexpr (WeightMXFP8) {
                    if (pc_preload_qkv && K >= 2u && ded_fb) {
                        const uint32_t mid_qkv_c = split_lr ? (p.num_cores - 2u) : (p.num_cores - 1u);
                        if (blk < mid_qkv_c) {
                            aic_preload_qkv_panel_w0_mxfp8<WeightND>(
                                p, hp.h_off[1], hp.h_off[2] - hp.h_off[1], m_pad, mid_qkv_c, blk, w_l2, true);
                        }
                    }
                }
                aic_publish_panel_to_aiv(0u, pc_fast_pub);
            }
        } else {
            global_sync_all(sync_epoch);
        }

        const bool use_o_split = pc_o_split_elig && (o_nt > 0u) && (o_nt <= 256u);
        // Persistent full-96h O_proj weight scale (sb_persist_ptr) for non-StreamO / non-OSplit multi-chunk fallback:
        const uint64_t sb_full_o_bytes =
            ((static_cast<uint64_t>(o_nt) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
        const uint64_t sa_full_o_bytes =
            ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
        const uint64_t ab_512_o_bytes = 2ull * static_cast<uint64_t>(m_pad + o_nt) * 512ull;
        const bool use_sb_persist_o =
            WeightMXFP8 && use_decoupled_pc && (!pc_stream_o) && (!use_o_split) && (pc_num_o_chunks >= 2u) &&
            (o_nt > 0u) && (o_nt <= 256u) && (m_pad <= 96u) &&
            (p.P >= 512u) && ((p.P & 511u) == 0u) && (p.P <= 12288u) &&
            (ab_512_o_bytes + sa_full_o_bytes + sb_full_o_bytes <= CubeMem::L1_CAPACITY);
        const uint64_t sb_persist_off = use_sb_persist_o ? (CubeMem::L1_CAPACITY - sb_full_o_bytes) : 0ull;
        __cbuf__ e8m0* sb_persist_ptr = use_sb_persist_o ? l1_ptr<e8m0>(sb_persist_off) : nullptr;
        const uint16_t sb_persist_stride = static_cast<uint16_t>(p.P >> 6);

        // Middle + Transition stages: p_idx = 0 .. K-2
        //   AIC runs QKV(p_idx + 1) [+ Z] || Fb(p_idx + 1) [+ Gb(p_idx + 1)] (100% hidden on 28/32 AIC!).
        //   At Stage K-3 (optional, K>=5) and Transition (p_idx == K-2), AIC begins O_proj in persistent l0c[1]!
        for (uint32_t p_idx = 0u; p_idx + 1u < K; ++p_idx) {
            const uint32_t np = p_idx + 1u;
            const uint32_t h0 = hp.h_off[np];
            const uint32_t pn = hp.h_off[np + 1u] - h0;
            __gm__ float* raw_np = use_decoupled_pc
                ? get_raw_panel_disjoint_ptr(p, hp, rows_g, np)
                : get_raw_panel_slot_ptr(p, hp, np & 1u);
            const bool do_o_here =
                (!use_decoupled_pc) &&
                ((p_idx + 3u == K && o_s1_end > 0u) ||
                 (p_idx + 2u == K && o_s2_end > o_s1_end));
            const bool rev_p = WeightMXFP8 && ((np & 1u) != 0u);
            if (nd_403224_1g) {
                if constexpr (WeightND && WeightMXFP8 && HasLowRankGate) {
                    // Exact 1-GEMM-Per-Core Aux-Aware 74.4f Balance for 40+32+24 (P1:16Q/16K, P2:10K/12V!)
                    const uint32_t p1_c30_br = (np == 1u) ? 0u : 1u;
                    const uint32_t p1_c31_br = (np == 1u) ? 1u : 2u;
                    const uint32_t p1_sq     = (np == 1u) ? 16u : 10u;
                    const uint32_t p1_sv     = (np == 1u) ? 16u : 12u;
                    if (blk == 30u) {
                        aic_run_fb_panel_mxfp8(p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                        pipe_barrier(PIPE_FIX);
                        pipe_sync<PIPE_FIX, PIPE_M>(0u);
                        pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                    } else if (blk == 31u) {
                        aic_run_lowrank_gate_b_panel(p, ws_ga_tmp_gm, sp.ws_gate, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                        pipe_barrier(PIPE_FIX);
                        pipe_sync<PIPE_FIX, PIPE_M>(0u);
                        pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                    }
                    if (use_x_fp8_nz) {
                        aic_run_qkv_panel_to_gm<true, true, false, true>(
                            p, raw_np, hidden_g, h0, pn,
                            rows_g, m_pad, 32u, blk, a_l2, w_l2, ws_x_fp8_nz, false, use_fused_conv_g1, pc_fast_pub,
                            p1_sq, p1_sv, true, rev_p, p1_c30_br, p1_c31_br);
                    } else {
                        aic_run_qkv_panel_to_gm<true, false, false, true>(
                            p, raw_np, hidden_g, h0, pn,
                            rows_g, m_pad, 32u, blk, a_l2, w_l2, nullptr, false, use_fused_conv_g1, pc_fast_pub,
                            p1_sq, p1_sv, true, rev_p, p1_c30_br, p1_c31_br);
                    }
                }
            } else if (ded_fb) {
                const uint32_t qkv_cores = split_lr ? (p.num_cores - 2u) : (p.num_cores - 1u);
                if (blk < qkv_cores) {
                    const bool skip_fw = OPROJ_USE_L0C1 && do_o_here;
                if constexpr (WeightMXFP8) {
                    if (use_x_fp8_nz) {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, true, true, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, ws_x_fp8_nz, pc_preload_qkv, use_fused_conv_g1, false, 0u, 0u, false, rev_p);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, true, false, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, ws_x_fp8_nz, pc_preload_qkv, use_fused_conv_g1, pc_fast_pub, 0u, 0u, false, rev_p);
                        }
                    } else {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, false, true, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, nullptr, pc_preload_qkv, use_fused_conv_g1, false, 0u, 0u, false, rev_p);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2, nullptr, pc_preload_qkv, use_fused_conv_g1, pc_fast_pub, 0u, 0u, false, rev_p);
                        }
                    }
                } else if constexpr (WeightND) {
                    if (use_x_nz) {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, true, true>(
                                p, raw_np, ws_x_nz, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, true, false>(
                                p, raw_np, ws_x_nz, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        }
                        if constexpr (!HasExtGate && !HasLowRankGate) {
                            aic_run_z_panel_to_gm<WeightND, true>(
                                p, sp.ws_gate, ws_x_nz, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        }
                    } else {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, false, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        }
                        if constexpr (!HasExtGate && !HasLowRankGate) {
                            aic_run_z_panel_to_gm<WeightND, false>(
                                p, sp.ws_gate, hidden_g, h0, pn,
                                rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                        }
                    }
                } else {
                    if (skip_fw) {
                        aic_run_qkv_panel_to_gm<WeightND, false, true>(
                            p, raw_np, hidden_g, h0, pn,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    } else {
                        aic_run_qkv_panel_to_gm<WeightND, false, false>(
                            p, raw_np, hidden_g, h0, pn,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    }
                    if constexpr (!HasExtGate && !HasLowRankGate) {
                        aic_run_z_panel_to_gm<WeightND, false>(
                            p, sp.ws_gate, hidden_g, h0, pn,
                            rows_g, m_pad, qkv_cores, blk, a_l2, w_l2);
                    }
                }
                } else if constexpr (HasLowRankGate) {
                    if (split_lr) {
                        if (blk == qkv_cores) {
                            if constexpr (WeightMXFP8) {
                                aic_run_fb_panel_mxfp8(
                                    p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                            } else {
                                aic_run_fb_panel_parallel<WeightND>(
                                    p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2);
                            }
                        } else {
                            aic_run_lowrank_gate_b_panel(
                                p, ws_ga_tmp_gm, sp.ws_gate, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                        }
                    } else {
                        if constexpr (WeightMXFP8) {
                            aic_run_fb_panel_mxfp8(
                                p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                        } else {
                            aic_run_fb_panel_parallel<WeightND>(
                                p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2);
                        }
                        aic_run_lowrank_gate_b_panel(
                            p, ws_ga_tmp_gm, sp.ws_gate, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                    }
                } else {
                    if constexpr (WeightMXFP8) {
                        aic_run_fb_panel_mxfp8(
                            p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2, o_inited);
                    } else {
                        aic_run_fb_panel_parallel<WeightND>(
                            p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, 0u, 1u, w_l2);
                    }
                }
            } else {
                if constexpr (WeightMXFP8) {
                    aic_run_fb_panel_mxfp8(
                        p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, blk, p.num_cores, w_l2, o_inited);
                } else {
                    aic_run_fb_panel_parallel<WeightND>(
                        p, ws_fa_tmp_gm, sp.ws_decay, h0, pn, rows_g, m_pad, blk, p.num_cores, w_l2);
                }
                if constexpr (HasLowRankGate) {
                    aic_run_lowrank_gate_b_panel(
                        p, ws_ga_tmp_gm, sp.ws_gate, h0, pn, rows_g, m_pad, blk, p.num_cores, w_l2, o_inited);
                }
                const bool skip_fw = OPROJ_USE_L0C1 && do_o_here;
                if constexpr (WeightMXFP8) {
                    if (use_x_fp8_nz) {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, true, true, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2, ws_x_fp8_nz, false, use_fused_conv_g1);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, true, false, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2, ws_x_fp8_nz, false, use_fused_conv_g1, pc_fast_pub);
                        }
                    } else {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, false, true, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2, nullptr, false, use_fused_conv_g1);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false, true>(
                                p, raw_np, hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2, nullptr, false, use_fused_conv_g1, pc_fast_pub);
                        }
                    }
                } else if constexpr (WeightND) {
                    if (use_x_nz) {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, true, true>(
                                p, get_raw_panel_slot_ptr(p, hp, np & 1u), ws_x_nz, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, true, false>(
                                p, get_raw_panel_slot_ptr(p, hp, np & 1u), ws_x_nz, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        }
                        if constexpr (!HasExtGate && !HasLowRankGate) {
                            aic_run_z_panel_to_gm<WeightND, true>(
                                p, sp.ws_gate, ws_x_nz, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        }
                    } else {
                        if (skip_fw) {
                            aic_run_qkv_panel_to_gm<WeightND, false, true>(
                                p, get_raw_panel_slot_ptr(p, hp, np & 1u), hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        } else {
                            aic_run_qkv_panel_to_gm<WeightND, false, false>(
                                p, get_raw_panel_slot_ptr(p, hp, np & 1u), hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        }
                        if constexpr (!HasExtGate && !HasLowRankGate) {
                            aic_run_z_panel_to_gm<WeightND, false>(
                                p, sp.ws_gate, hidden_g, h0, pn,
                                rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                        }
                    }
                } else {
                    if (skip_fw) {
                        aic_run_qkv_panel_to_gm<WeightND, false, true>(
                            p, get_raw_panel_slot_ptr(p, hp, np & 1u), hidden_g, h0, pn,
                            rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                    } else {
                        aic_run_qkv_panel_to_gm<WeightND, false, false>(
                            p, get_raw_panel_slot_ptr(p, hp, np & 1u), hidden_g, h0, pn,
                            rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                    }
                    if constexpr (!HasExtGate && !HasLowRankGate) {
                        aic_run_z_panel_to_gm<WeightND, false>(
                            p, sp.ws_gate, hidden_g, h0, pn,
                            rows_g, m_pad, p.num_cores, blk, a_l2, w_l2);
                    }
                }
            }
            if (do_o_here && o_nt > 0u) {
                const uint32_t o_h0 = (p_idx + 3u == K) ? 0u : o_s1_end;
                const uint32_t o_h1 = (p_idx + 3u == K) ? o_s1_end : o_s2_end;
                if constexpr (WeightMXFP8) {
                    if (use_yg_fp8_nz) {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, true>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            o_h0 * HEAD_DIM, (o_h1 - o_h0) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                    } else {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            o_h0 * HEAD_DIM, (o_h1 - o_h0) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                    }
                } else if constexpr (WeightND) {
                    if (use_yg_nz) {
                        aic_gemm_tile_to_l0c<WeightND, true, true, true>(
                            l0c0, ws_yg_nz, w_o_gm,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            o_h0 * HEAD_DIM, (o_h1 - o_h0) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                    } else {
                        aic_gemm_tile_to_l0c<WeightND, false, false, true>(
                            l0c0, sp.ws_q, w_o_gm,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            o_h0 * HEAD_DIM, (o_h1 - o_h0) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                    }
                } else {
                    aic_gemm_tile_to_l0c<WeightND, true, false, true>(
                        l0c0, sp.ws_q, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        o_h0 * HEAD_DIM, (o_h1 - o_h0) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                }
                o_inited = true;
            }
            if (use_decoupled_pc) {
                if (pc_zbaic) {
                    aic_publish_panel_zbaic(np);
                } else if (np + 1u == K && pc_num_o_chunks >= 2u) {
                    // Preload O_proj Chunk 0 (kc0 + SW_o) into L1 BEFORE fused publish(K-1) + wait_o(0)!
                    if constexpr (WeightMXFP8) {
                        if (pc_preload_wo && o_nt > 0u) {
                            const uint32_t _wo_wk = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                            const uint32_t _c1k = hp.h_off[pc_o_first_p + 1u] * HEAD_DIM;
                            const uint32_t _c2k = (pc_num_o_chunks >= 3u) ? (hp.h_off[pc_o_first_p + 2u] * HEAD_DIM) : p.P;
                            const uint32_t _c3k = (pc_num_o_chunks >= 4u) ? (hp.h_off[pc_o_first_p + 3u] * HEAD_DIM) : p.P;
                            const uint64_t _so_sa_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
                            const uint64_t _so_sb_sz  = ((static_cast<uint64_t>(o_nt) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
                            const uint64_t _so_l1_need = 2ull * (static_cast<uint64_t>(m_pad) + o_nt) * 512ull + 2ull * _so_sa_cap + _so_sb_sz;
                            const bool _will_stream_o =
                                pc_stream_o && (!use_o_split) && (o_nt <= 224u) && (m_pad <= 128u) && (_so_l1_need <= CubeMem::L1_CAPACITY) &&
                                (pc_num_o_chunks >= 2u && pc_num_o_chunks <= 4u) &&
                                ((p.P & 511u) == 0u) && ((_c1k & 511u) == 0u) && ((_c2k & 511u) == 0u) && ((_c3k & 511u) == 0u);
                            if (_will_stream_o) {
                                aic_mxfp8_preload_streamo_w0<WeightND>(
                                    w_o_fp8, w_o_sc, m_pad, o_n0, o_nt, p.H,
                                    p.P, _wo_wk, p.w_o_k_offset, w_l2);
                            } else {
                                if (use_sb_persist_o) {
                                    aic_mxfp8_load_scale_dn2nz(
                                        sb_persist_ptr, w_o_sc, o_n0, o_nt, p.w_o_k_offset, p.P, _wo_wk, w_l2);
                                }
                                const uint32_t c0_end_h = hp.h_off[pc_o_first_p + 1u];
                                if (c0_end_h > 0u) {
                                    aic_mxfp8_preload_w0_only<WeightND>(
                                        w_o_fp8, w_o_sc, m_pad, o_n0, o_nt, o_nt, p.H,
                                        0u, c0_end_h * HEAD_DIM, _wo_wk, p.w_o_k_offset, w_l2,
                                        false, use_sb_persist_o, sb_persist_off);
                                }
                            }
                        }
                    }
                    // Fuse final QKV publish(K-1) + O_proj chunk-0 wait into ONE inter-AIC barrier!
                    if (!pc_fast_pub) pipe_barrier(PIPE_ALL);
                    aic_wait_2aiv<PIPE_S>(0u);
                    const uint32_t inter_id = 4u + np;
                    asc_sync_inter_arrive(PIPE_FIX, inter_id);
                    asc_sync_inter_wait(PIPE_S, inter_id);
                    aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(np));
                    if (pc_tight_sync) {
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                    } else {
                        pipe_barrier(PIPE_ALL);
                    }
                } else {
                    // Preload QKV(P_{np+1}, kc0) + SW into L1 BEFORE inter-AIC barrier!
                    if constexpr (WeightMXFP8) {
                        if (pc_preload_qkv && (np + 1u < K) && ded_fb) {
                            const uint32_t mid_qkv_c = split_lr ? (p.num_cores - 2u) : (p.num_cores - 1u);
                            const bool rev_nxt = (((np + 1u) & 1u) != 0u);
                            if (blk < mid_qkv_c) {
                                aic_preload_qkv_panel_w0_mxfp8<WeightND>(
                                    p, hp.h_off[np + 1u], hp.h_off[np + 2u] - hp.h_off[np + 1u], m_pad, mid_qkv_c, blk, w_l2, rev_nxt);
                            }
                        }
                    }
                    aic_publish_panel_to_aiv(np, pc_fast_pub);
                }
            } else {
                global_sync_all(sync_epoch);
            }
        }

        if (use_decoupled_pc) {
            // Decoupled continuous O_proj across ALL 32 AICs:
            //   Mode 1 (use_o_split): Single-stream dynamic-KC HasZbaicSplit O_proj (K=2, m_pad<=32, ZBAIC!)
            //   Mode 2 (use_stream_o): Persistent sb_full KC=512 StreamO across 2/3/4 chunks (m_pad>=48)
            //   Mode 0 (fallback):     Chunk loop with sb_persist_o
            const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
            const uint32_t so_c1k = (pc_num_o_chunks >= 2u) ? (hp.h_off[pc_o_first_p + 1u] * HEAD_DIM) : p.P;
            const uint32_t so_c2k = (pc_num_o_chunks >= 3u) ? (hp.h_off[pc_o_first_p + 2u] * HEAD_DIM) : p.P;
            const uint32_t so_c3k = (pc_num_o_chunks >= 4u) ? (hp.h_off[pc_o_first_p + 3u] * HEAD_DIM) : p.P;
            const uint64_t so_sa_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
            const uint64_t so_sb_sz  = ((static_cast<uint64_t>(o_nt) * static_cast<uint64_t>(p.P >> 5) + 511ull) & ~511ull);
            const uint64_t so_l1_need = 2ull * (static_cast<uint64_t>(m_pad) + o_nt) * 512ull + 2ull * so_sa_cap + so_sb_sz;
            const bool use_stream_o =
                WeightMXFP8 && pc_stream_o && (!use_o_split) && (o_nt > 0u) && (o_nt <= 224u) && (m_pad <= 128u) &&
                (so_l1_need <= CubeMem::L1_CAPACITY) &&
                (pc_num_o_chunks >= 2u && pc_num_o_chunks <= 4u) && ((p.P & 511u) == 0u) &&
                ((so_c1k & 511u) == 0u) && ((so_c2k & 511u) == 0u) && ((so_c3k & 511u) == 0u);
            if constexpr (WeightMXFP8) {
                if (use_o_split) {
                    const uint32_t split_k = hp.h_off[pc_o_first_p + 1u] * HEAD_DIM;
                    if (use_yg_fp8_nz) {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, true, true>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            0u, p.P, p.P,
                            true, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset,
                            0u, false, nullptr, 0u, 0u, 0ull, split_k, true);
                    } else {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, false, true>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            0u, p.P, p.P,
                            true, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset,
                            0u, false, nullptr, 0u, 0u, 0ull, split_k, true);
                    }
                } else if (use_stream_o) {
                    const bool so_w0_pre = (!pc_zbaic) && pc_preload_wo;
                    const bool so_use_zb = pc_zbaic || pc_o_aivsync;
                    // Overlap cur_l1 MMAD + b_nxt MTE2 behind AIV chunk wait on both a3 & SchB (CwyS3TailPreload)!
                    const bool so_wait_before = (p.replayssm_enabled != 0u) && (!did_precom_all);
                    if (use_yg_fp8_nz) {
                        aic_mxfp8_oproj_streamed_to_l0c<WeightND, true>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            p.P, wo_wk_full, p.w_o_k_offset,
                            so_c1k, so_c2k, so_c3k,
                            pc_zbaic, so_use_zb,
                            so_wait_before, pc_tight_sync,
                            oa_l2, w_l2, so_w0_pre);
                    } else {
                        aic_mxfp8_oproj_streamed_to_l0c<WeightND, false>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            p.P, wo_wk_full, p.w_o_k_offset,
                            so_c1k, so_c2k, so_c3k,
                            pc_zbaic, so_use_zb,
                            so_wait_before, pc_tight_sync,
                            oa_l2, w_l2, so_w0_pre);
                    }
                }
            }
            if ((!use_o_split) && (!use_stream_o)) {
                uint32_t prev_h = 0u;
                for (uint32_t c = 0u; c < pc_num_o_chunks; ++c) {
                    const uint32_t end_h = hp.h_off[pc_o_first_p + c + 1u];
                    const uint32_t k_start = prev_h * HEAD_DIM;
                    const uint32_t k_len   = (end_h > prev_h) ? ((end_h - prev_h) * HEAD_DIM) : 0u;
                    const bool need_wait   = pc_zbaic ? true : !(c == 0u && pc_num_o_chunks >= 2u);
                    const bool preload_c   = WeightMXFP8 && pc_preload_wo && (o_nt > 0u) && (k_len > 0u);
                    if constexpr (WeightMXFP8) {
                        if (preload_c && need_wait) {
                            if (pc_zbaic && c == 0u && use_sb_persist_o) {
                                aic_mxfp8_load_scale_dn2nz(
                                    sb_persist_ptr, w_o_sc, o_n0, o_nt, p.w_o_k_offset, p.P, wo_wk_full, w_l2);
                            }
                            aic_mxfp8_preload_w0_only<WeightND>(
                                w_o_fp8, w_o_sc, m_pad, o_n0, o_nt, o_nt, p.H,
                                k_start, k_len, wo_wk_full, p.w_o_k_offset, w_l2,
                                false, use_sb_persist_o, sb_persist_off);
                        }
                    }
                    if (need_wait) {
                        if (pc_zbaic || (pc_o_aivsync && c > 0u)) {
                            aic_wait_oproj_chunk_zbaic(c);
                        } else {
                            aic_wait_oproj_chunk_from_aiv(c, pc_tight_sync);
                        }
                    }
                    if (o_nt > 0u && k_len > 0u) {
                        if constexpr (WeightMXFP8) {
                            if (use_yg_fp8_nz) {
                                aic_mxfp8_gemm_tile_to_l0c<WeightND, true>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                                    k_start, k_len, p.P,
                                    (c == 0u), false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset,
                                    preload_c ? 1u : 0u, false,
                                    sb_persist_ptr, sb_persist_stride, static_cast<uint16_t>(k_start >> 6), sb_persist_off);
                            } else {
                                aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                                    k_start, k_len, p.P,
                                    (c == 0u), false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset,
                                    preload_c ? 1u : 0u, false,
                                    sb_persist_ptr, sb_persist_stride, static_cast<uint16_t>(k_start >> 6), sb_persist_off);
                            }
                        }
                    }
                    prev_h = end_h;
                }
            }
            if (o_nt > 0u) {
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    out_g + o_n0, l0c0,
                    static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
                    p.H, static_cast<uint16_t>(m_pad),
#if MKDA_ENABLE_TP
                    (p.tp_world_size > 1u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#else
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#endif
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_barrier(PIPE_FIX);
            }
        } else {
        // Penultimate stage: AIV runs Conv1D+Recurrent(P_{K-1}) || AIC runs balanced O_proj(o_s2_end .. o_s3_end)
        if (o_nt > 0u && o_s3_end > o_s2_end) {
            if constexpr (WeightMXFP8) {
                if (use_yg_fp8_nz) {
                    aic_mxfp8_gemm_tile_to_l0c<WeightND, true>(
                        l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                        rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                        o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                } else {
                    aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                        l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                        rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                        o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                }
            } else if constexpr (WeightND) {
                if (use_yg_nz) {
                    aic_gemm_tile_to_l0c<WeightND, true, true, true>(
                        l0c0, ws_yg_nz, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                } else {
                    aic_gemm_tile_to_l0c<WeightND, false, false, true>(
                        l0c0, sp.ws_q, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                }
            } else {
                aic_gemm_tile_to_l0c<WeightND, true, false, true>(
                    l0c0, sp.ws_q, w_o_gm,
                    rows_g, m_pad, o_n0, o_nt, p.H,
                    o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                    !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
            }
            o_inited = true;
        }
        aiv_publish_to_all_aic(sync_epoch);

        // Epilogue: AIC finishes final even-head O_proj(o_s3_end .. N) + FixPipe L0C -> GM BF16
        if (o_nt > 0u) {
            if (p.N > o_s3_end) {
                if constexpr (WeightMXFP8) {
                    if (use_yg_fp8_nz) {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, true>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                    } else {
                        aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                            rows_g, m_pad, o_n0, o_nt, o_nt, p.H,
                            o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                    }
                } else if constexpr (WeightND) {
                    if (use_yg_nz) {
                        aic_gemm_tile_to_l0c<WeightND, true, true, true>(
                            l0c0, ws_yg_nz, w_o_gm,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                    } else {
                        aic_gemm_tile_to_l0c<WeightND, false, false, true>(
                            l0c0, sp.ws_q, w_o_gm,
                            rows_g, m_pad, o_n0, o_nt, p.H,
                            o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                    }
                } else {
                    aic_gemm_tile_to_l0c<WeightND, true, false, true>(
                        l0c0, sp.ws_q, w_o_gm,
                        rows_g, m_pad, o_n0, o_nt, p.H,
                        o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                        !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride);
                }
            }
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                out_g + o_n0, l0c0,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
                p.H, static_cast<uint16_t>(m_pad),
#if MKDA_ENABLE_TP
                (p.tp_world_size > 1u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#else
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#endif
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16,
                asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_barrier(PIPE_FIX);
        }
        }
    } else {
        // Prologue: MXFP8 quant/pack (overlapped with AIC P0 W0 preload!) + persistent norm_gamma + optional ReplaySSM pre-commit!
        if constexpr (WeightMXFP8) {
            if (mxfp8_overlap_p0) {
                if (mxfp8_direct_nz) {
                    vec::aiv_prepare_hidden_mxfp8<true>(p, aiv_id, num_aiv, ws_x_fp8_nz, m_pad, uniform_2d);
                } else if (mxfp8_need_pack) {
                    vec::aiv_pack_x_fp8_nd2nz(ws_x_fp8_nz, get_x_fp8_ptr(p), rows_g, m_pad, p.H, aiv_id, num_aiv);
                } else if (mxfp8_need_quant) {
                    vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv, nullptr, 0u, uniform_2d);
                }
                aiv_publish_to_all_aic(sync_epoch);
                pipe_sync<PIPE_MTE3, PIPE_MTE2>(0u);
            }
            if (!ragged_2d) {
                // Deferred AIV-only scalar D-cache invalidation (100% hidden behind AIC QKV(P0)!):
                gm_dcache_invalidate();
            }
        }
        {
            __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
            if constexpr (WeightND && !WeightMXFP8) {
                if (use_x_nz) {
                    vec::aiv_pack_x_nd2nz(ws_x_nz, to_gm_ptr<const bf16>(p.hidden), rows_g, m_pad, p.H, aiv_id, num_aiv);
                }
            }
            if (did_precom_all) {
                vec::aiv_precommit_replay_g1(rub, p, 0u, p.N, aiv_id, num_aiv, !use_decoupled_pc);
            }
        }
        if (!use_decoupled_pc) {
            global_sync_all(sync_epoch);
        }

        // Process Panels 0 .. K-1: each panel runs self-owned Conv1D -> Recurrent (ZERO cross-AIV barrier!)
        for (uint32_t p_idx = 0u; p_idx < K; ++p_idx) {
            if (use_decoupled_pc) {
                if (pc_zbaic) {
                    if constexpr (WeightMXFP8) {
                        if (p.replayssm_enabled == 0u && (static_cast<uint64_t>(p.B) * p.N >= 1536ull)) {
                            aiv_wait_panel_zbaic_fast(p_idx);
                        } else {
                            aiv_wait_panel_zbaic(p_idx);
                        }
                    } else {
                        aiv_wait_panel_zbaic(p_idx);
                    }
                } else {
                    aiv_wait_panel_from_aic(p_idx, pc_tight_sync);
                }
            }
            const uint32_t h0 = hp.h_off[p_idx];
            const uint32_t h1 = hp.h_off[p_idx + 1u];
            const uint32_t pn = h1 - h0;
            __gm__ float* raw_p_aiv = use_decoupled_pc
                ? get_raw_panel_disjoint_ptr(p, hp, rows_g, p_idx)
                : get_raw_panel_slot_ptr(p, hp, p_idx & 1u);
            if (!use_fused_conv_g1) {
                __ubuf__ ConvUBPlan& cub = *ub_ptr<ConvUBPlan>(0ull);
                vec::aiv_run_conv1d_panel_self_owned(
                    cub, p, raw_p_aiv,
                    sp.ws_q, sp.ws_k, sp.ws_v,
                    0u, b_cnt, h0, pn, aiv_id, num_aiv);
            }
            {
                __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                __gm__ const bf16* raw_panel_bf16 =
                    reinterpret_cast<__gm__ const bf16*>(raw_p_aiv);
                if constexpr (WeightMXFP8) {
                    if (use_yg_fp8_nz) {
                        if (use_fused_conv_g1 && p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, true, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                                raw_panel_bf16, h0, pn);
                        } else if (use_fused_conv_g1) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                                raw_panel_bf16, h0, pn);
                        } else if (p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        } else if (p.rec_state_is_bf16 != 0u) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        } else {
                            vec::aiv_run_recurrent_range<HasExtGate, false, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        }
                    } else {
                        if (use_fused_conv_g1 && p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                                raw_panel_bf16, h0, pn);
                        } else if (use_fused_conv_g1) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                                raw_panel_bf16, h0, pn);
                        } else if (p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        } else if (p.rec_state_is_bf16 != 0u) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, false, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        } else {
                            vec::aiv_run_recurrent_range<HasExtGate, false, false, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
                        }
                    }
                } else if constexpr (WeightND) {
                    if (use_yg_nz) {
                        if (p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all, ws_yg_nz);
                        } else if (p.rec_state_is_bf16 != 0u) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                ws_yg_nz);
                        } else {
                            // FP32 Legacy runs concurrently with AIC QKV/O_proj on 1C:2V BIU:
                            // deferring MTE2 prefetch avoids 3-way 64 KB MTE2 + 64 KB MTE3 + AIC BIU contention (-7..-10 us!).
                            vec::aiv_run_recurrent_range<HasExtGate, false, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                ws_yg_nz);
                        }
                    } else {
                        if (p.replayssm_enabled != 0u) {
                            vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                                did_precom_all);
                        } else if (p.rec_state_is_bf16 != 0u) {
                            vec::aiv_run_recurrent_range<HasExtGate, true, false>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true);
                        } else {
                            vec::aiv_run_recurrent_range<HasExtGate, false, false>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true);
                        }
                    }
                } else {
                    if (p.replayssm_enabled != 0u) {
                        vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true>(
                            rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                            0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                            did_precom_all);
                    } else if (p.rec_state_is_bf16 != 0u) {
                        if (rows_g >= 64u) {
                            vec::aiv_run_recurrent_range<HasExtGate, false, false>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true);
                        } else {
                            vec::aiv_run_recurrent_range<HasExtGate, true, false>(
                                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                                0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true);
                        }
                    } else {
                        vec::aiv_run_recurrent_range<HasExtGate, false, false>(
                            rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                            0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true);
                    }
                }
            }
            if (use_decoupled_pc) {
                if (p_idx >= pc_o_first_p) {
                    const uint32_t c_id = p_idx - pc_o_first_p;
                    if (pc_zbaic || (pc_o_aivsync && c_id > 0u)) {
                        aiv_notify_oproj_chunk_zbaic(c_id);
                    } else {
                        aiv_notify_oproj_chunk_to_aic(c_id);
                    }
                }
            } else if (p_idx + 1u < K) {
                global_sync_all(sync_epoch);
            } else {
                aiv_publish_to_all_aic(sync_epoch);
            }
        }
    }
}

// =============================================================================
// Main Unified 1C:2V MegaKDA-CCE v2 Kernel (<bool HasExtGate>)
//   - G == 1: Single-wave QKV+Aux(+Z) + Head-Panel / Half-M overlapped O_proj!
//   - G >= 2: Full Heterogeneous Macro-Pipeline:
//       Step A: AIV runs Recurrent(g) || AIC runs O_proj(g-1) + QKV(g+1)->L2 + Z(g+1) + Aux(g+1)!!
//       Step B: AIV runs Pure-AIV Conv1D+SiLU(g+1) reading L2 ws_raw_qkv (~10 us)!!
// =============================================================================
template <bool HasExtGate, bool WeightND = false, bool HasLowRankGate = false, bool WeightMXFP8 = false>
__global__ __mix__(1, 2) void mega_kda_cce_kernel(const MegaKdaParams p) {
    AscendC::InitSocState();

    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;

    uint32_t sub = 0u;
    if ASC_IS_AIV {
        sub = get_subblockid();
    }
    uint32_t sync_epoch = 0u;

    if ASC_IS_AIC {
        if constexpr (WeightMXFP8) {
            if (p.hidden_2d_rows != 0u && p.query_start_loc != nullptr) {
                const uint64_t qsl_elem = ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) ? 8ull : 4ull;
                gm_dcache_invalidate_range(p.query_start_loc, static_cast<uint64_t>(p.query_start_loc_b + 1u) * qsl_elem);
                asc_sync();
            }
#if MKDA_ENABLE_TP
            if constexpr (HasLowRankGate) {
                tp_aic_invalidate_sym(p);
            }
#endif
        }
        icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
    } else {
        gm_dcache_invalidate();
        icache_preload<8u>();
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
    }

    const uint32_t G = p.num_groups;
    if (G == 0u) return;
    const uint32_t num_aiv = p.num_cores * 2u;
    const uint32_t aiv_id  = blk * 2u + sub;
    const uint32_t group_m_tiles = dev_ceil_div(p.group_b, p.m_tile_seqs);
    const bool uniform_2d = WeightMXFP8 && is_dense_uniform_2d(p);
    const bool ragged_2d  = (p.hidden_2d_rows != 0u) && (!uniform_2d);

    if constexpr (WeightMXFP8) {
#if MKDA_ENABLE_TP
        if constexpr (HasLowRankGate) {
            if (p.tp_world_size > 1u) {
                if ASC_IS_AIV {
                    vec::aiv_tp_allgather_mxfp8_x(p, aiv_id, num_aiv);
                }
                global_sync_all(sync_epoch);
            } else if (p.seq_gather_src != nullptr) {
                if ASC_IS_AIV {
                    vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, p.B);
                }
                global_sync_all(sync_epoch);
            }
        }
#elif MKDA_ENABLE_SEQ_GATHER
        if constexpr (HasLowRankGate) {
            if (p.seq_gather_src != nullptr) {
                if ASC_IS_AIV {
                    vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, p.B);
                }
                global_sync_all(sync_epoch);
            }
        }
#endif
        if (ragged_2d || p.hidden_is_prequant_fp8 == 0u) {
            if ASC_IS_AIV {
                vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv, nullptr, 0u, uniform_2d);
            }
            global_sync_all(sync_epoch);
        }
    } else if (p.hidden_2d_rows != 0u) {
        if ASC_IS_AIV {
            vec::aiv_pack_ragged_2d_to_bsh(p, aiv_id, num_aiv);
        }
        global_sync_all(sync_epoch);
    }

    // Prologue (g = 0):
    //   - Multi-Group Bal28 Dual-M QKV+Aux -> Pure-AIV Conv1D (|| Z when !HasExtGate) when G > 1 & eligible
    //   - Single-Group large-N (N >= 48): Bal28 Dual-M (m_tiles>=2 even) or 27-core Single-M (m_tiles==1)
    //   - Small-N G == 1 or odd multi-group: Cooperative Frontend L0C->UB (single inlined site!)
    const bool use_bal28_prologue =
        (p.num_cores >= 4u) &&
        (((G > 1u) && (group_m_tiles >= 2u) && ((group_m_tiles & 1u) == 0u) && (HasExtGate || HasLowRankGate || (p.N >= 12u))) ||
         ((G == 1u) && use_bal28_single_group(group_m_tiles, p.group_rows, p.N, p.runtime_flags)));
    if (use_bal28_prologue) {
        const uint32_t b0_cnt = (p.B < p.group_b) ? p.B : p.group_b;
        if ASC_IS_AIC {
            aic_run_qkv_and_aux_to_gm_group<WeightND, HasLowRankGate, WeightMXFP8>(p, 0u, 0u, blk);
        }
        global_sync_all(sync_epoch);
        if ASC_IS_AIC {
            if constexpr (!HasExtGate && !HasLowRankGate) {
                aic_run_z_group<WeightND>(p, 0u, 0u, blk);
            }
        } else {
            const SlotPtrs sp0 = get_slot_ptrs(p, 0u);
            __ubuf__ ConvUBPlan& ub = *ub_ptr<ConvUBPlan>(0ull);
            vec::aiv_run_conv1d_from_gm_group(
                ub, p, get_raw_qkv_ptr(p),
                sp0.ws_q, sp0.ws_k, sp0.ws_v,
                0u, b0_cnt, aiv_id, num_aiv);
        }
        global_sync_all(sync_epoch);
    } else {
        run_frontend_group<HasExtGate, WeightND, HasLowRankGate, WeightMXFP8>(p, 0u, 0u, true, blk, sub);
        global_sync_all(sync_epoch);
    }

    // For HasExtGate || HasLowRankGate:
    //   - group_m_tiles >= 4 (TP16): 2 M-tiles (1 clean Dual-M pair, ~50 us < 74 us Conv1D) in Step B
    //     and 2 M-tiles (1 clean Dual-M pair) in Step A (avoids 2+1 split overhead -> fastest TP16-mb32!).
    //   - group_m_tiles == 2 (TP8/TP4): all 2 M-tiles (1 Dual-M pair) in Step B -> 0 Step A O_proj!
    // For FullZ (!HasExtGate && !HasLowRankGate): Z(g+1) runs in Step B, full Dual-M O_proj(g-1) runs in Step A!
    const uint32_t stepb_oproj_m =
        (HasExtGate || HasLowRankGate) ? ((group_m_tiles >= 4u) ? 2u : group_m_tiles) : 0u;

    // Load persistent norm_gamma [128] FP32/BF16 ONCE before group loop (ConvUBPlan ends at 82.5 KB << 245 KB norm_gamma!)
    if ASC_IS_AIV {
        __ubuf__ RecurrentUBPlan& ub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_load_norm_gamma(ub.norm_gamma, p);
    }

    for (uint32_t g = 0u; g + 1u < G; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t other = cur ^ 1u;

        // Step A (100% Full Heterogeneous Overlap!!):
        //   - AIV runs Recurrent KDA(g) on slot `cur`
        //   - AIC runs remaining O_proj(g-1) (only when !HasExtGate) + Quad/Dual-M QKV(g+1) + Aux(g+1)!
        if ASC_IS_AIC {
            if (g > 0u && stepb_oproj_m < group_m_tiles) {
                aic_run_oproj_range<WeightND, WeightMXFP8>(p, g - 1u, other, stepb_oproj_m, group_m_tiles, blk);
            }
            aic_run_qkv_and_aux_to_gm_group<WeightND, HasLowRankGate, WeightMXFP8>(p, g + 1u, other, blk);
        } else {
            const uint32_t b_start = g * p.group_b;
            const uint32_t b_cnt   = ((p.B - b_start) < p.group_b) ? (p.B - b_start) : p.group_b;
            const SlotPtrs sp = get_slot_ptrs(p, cur);
            __ubuf__ RecurrentUBPlan& ub = *ub_ptr<RecurrentUBPlan>(0ull);
            // Step A runs concurrently with AIC Bal28 QKV on the shared 1C:2V BIU:
            //   - ReplaySSM cuts AIV MTE3 writes by 8x (512 KB -> 64 KB), freeing the BIU so
            //     EarlyPrefetch=true overlaps next item's 64 KB state load (-26 to -48 us at mb=32!).
            //   - Snapshot-All keeps EarlyPrefetch=false to avoid 3-way MTE2+MTE3+AIC saturation.
            if (p.replayssm_enabled != 0u) {
                vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, false, WeightMXFP8>(
                    ub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                    b_start, b_cnt, 0u, b_cnt * p.N, aiv_id, num_aiv, false,
                    false, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
            } else {
                vec::aiv_run_recurrent_range<HasExtGate, false, false, WeightMXFP8>(
                    ub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                    b_start, b_cnt, 0u, b_cnt * p.N, aiv_id, num_aiv, false,
                    nullptr, sp.ws_yg_fp8, sp.ws_yg_scale);
            }
        }
        global_sync_all(sync_epoch);

        // Step B (100% Full Heterogeneous Overlap!!):
        //   - AIV runs Pure-AIV Conv1D+SiLU(g+1) reading L2 ws_raw_qkv -> ws_q[other], shared ws_k/v + conv_state
        //   - AIC runs:
        //       * HasExtGate==false: Z(g+1) -> shared ws_gate (1 wave on 28 cores, 100% hidden!)
        //       * HasExtGate==true : first half of O_proj(g) reading ws_q[cur] -> Out[g] (100% hidden!)
        if ASC_IS_AIC {
            if constexpr (!HasExtGate && !HasLowRankGate) {
                aic_run_z_group<WeightND>(p, g + 1u, other, blk);
            } else if (stepb_oproj_m > 0u) {
                aic_run_oproj_range<WeightND, WeightMXFP8>(p, g, cur, 0u, stepb_oproj_m, blk);
            }
        } else {
            const uint32_t b_nxt_start = (g + 1u) * p.group_b;
            const uint32_t b_nxt_cnt   = ((p.B - b_nxt_start) < p.group_b) ? (p.B - b_nxt_start) : p.group_b;
            const SlotPtrs sp_nxt = get_slot_ptrs(p, other);
            __ubuf__ ConvUBPlan& ub = *ub_ptr<ConvUBPlan>(0ull);
            vec::aiv_run_conv1d_from_gm_group(
                ub, p, get_raw_qkv_ptr(p),
                sp_nxt.ws_q, sp_nxt.ws_k, sp_nxt.ws_v,
                b_nxt_start, b_nxt_cnt, aiv_id, num_aiv);
        }
        global_sync_all(sync_epoch);
    }

    // Unified final group (both G == 1 and g == G - 1, single inlined site!)
    const uint32_t final_g = G - 1u;
    const uint32_t final_slot = final_g & 1u;
    run_final_group_overlapped<HasExtGate, WeightND, WeightMXFP8>(
        p, final_g, final_slot, (final_g > 0u) && (stepb_oproj_m < group_m_tiles), stepb_oproj_m, blk, sub, sync_epoch);

#if MKDA_ENABLE_TP
    if constexpr (WeightMXFP8 && HasLowRankGate) {
        if (p.tp_world_size > 1u) {
            global_sync_all(sync_epoch);
            if ASC_IS_AIV {
                vec::aiv_tp_reducescatter_bf16_out(p, aiv_id, num_aiv);
            }
            return;
        }
    }
#endif
#if MKDA_ENABLE_SEQ_GATHER
    if constexpr (WeightMXFP8 && HasLowRankGate) {
        if (p.seq_gather_dst != nullptr) {
            global_sync_all(sync_epoch);
            if ASC_IS_AIV {
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
            return;
        }
    }
#endif
    if (ragged_2d) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_unpack_bsh_to_ragged_2d(p, aiv_id, num_aiv);
        }
    }
}

// =============================================================================
// Dedicated G == 1 Large-N (N >= 48) Head-Panel Streaming Kernel (<HasExtGate, WeightND, HasLowRankGate, WeightMXFP8>)
//   Split into its own __global__ entry point so:
//     1. mega_kda_cce_kernel keeps 100% v5.5 I-cache & register footprint (ZERO TP16/TP8/TP4/G>=2 regression!)
//     2. mega_kda_stream_g1_kernel gets dedicated I-cache preload & lean register allocation!
// =============================================================================
template <bool WeightMXFP8 = true>
__aicore__ inline void gm_dcache_invalidate_aic_g1(const MegaKdaParams& p) {
    // MXFP8 AIC in g1 ONLY reads num_accepted_tokens when m_pad >= 48 (rows_g > 32) — 0 lines on B<=4, 1 line on B>=8!
    // For 2D ragged/uniform inputs, ALWAYS line-guard invalidate query_start_loc for NPUGraph in-place replay safety!
    bool did_inv = false;
    if (p.replayssm_enabled != 0u && ((!WeightMXFP8) || (static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.S) > 32ull))) {
        const uint64_t acc_elem = ((p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.num_accepted_tokens, static_cast<uint64_t>(p.B) * acc_elem);
        did_inv = true;
    }
    if (p.hidden_2d_rows != 0u && p.query_start_loc != nullptr) {
        const uint64_t qsl_elem = ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.query_start_loc, static_cast<uint64_t>(p.query_start_loc_b + 1u) * qsl_elem);
        did_inv = true;
    }
    if (did_inv) {
        asc_sync();
    }
}

__aicore__ inline void gm_dcache_invalidate_aic_dual_m(const MegaKdaParams& p) {
    // AIC in dual_m (CubeH0) reads num_accepted_tokens, ssm_state_indices, and optional query_start_loc!
    // Unconditionally invalidate query_start_loc (covers SchB 2D uniform/ragged NPUGraph replay too!).
    bool did_inv = false;
    if (p.replayssm_enabled != 0u) {
        const uint64_t acc_elem = ((p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u) ? 8ull : 4ull;
        const uint64_t ssm_elem = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u) ? 8ull : 4ull;
        const uint64_t ssm_n    = (p.ssm_idx_len > p.B) ? static_cast<uint64_t>(p.ssm_idx_len) : static_cast<uint64_t>(p.B);
        gm_dcache_invalidate_range(p.num_accepted_tokens, static_cast<uint64_t>(p.B) * acc_elem);
        gm_dcache_invalidate_range(p.ssm_state_indices, ssm_n * ssm_elem);
        did_inv = true;
    }
    if (p.query_start_loc != nullptr) {
        const uint64_t qsl_elem = ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.query_start_loc, static_cast<uint64_t>(p.query_start_loc_b + 1u) * qsl_elem);
        did_inv = true;
    }
    if (did_inv) {
        asc_sync();
    }
}

__aicore__ inline void gm_dcache_invalidate_aiv_idx(const MegaKdaParams& p) {
    // AIV ALWAYS reads ssm_state_indices (+ conv_state_indices/init_state_indices/qsl), even in SchB!
    const uint64_t ssm_elem = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u) ? 8ull : 4ull;
    const uint64_t conv_elem = ((p.idx_i64_mask & MKDA_I64_CONV_IDX) != 0u) ? 8ull : 4ull;
    gm_dcache_invalidate_range(p.ssm_state_indices, static_cast<uint64_t>(p.ssm_idx_len) * ssm_elem);
    gm_dcache_invalidate_range(p.conv_state_indices, static_cast<uint64_t>(p.B) * conv_elem);
    if (p.initial_state_indices != nullptr) {
        const uint64_t ini_elem = ((p.idx_i64_mask & MKDA_I64_INIT_IDX) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.initial_state_indices, static_cast<uint64_t>(p.B) * ini_elem);
    }
    if (p.query_start_loc != nullptr) {
        const uint64_t qsl_elem = ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.query_start_loc, static_cast<uint64_t>(p.query_start_loc_b + 1u) * qsl_elem);
    }
    if (p.replayssm_enabled != 0u) {
        const uint64_t acc_elem  = ((p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u) ? 8ull : 4ull;
        const uint64_t ring_elem = ((p.idx_i64_mask & MKDA_I64_RING_IDX) != 0u) ? 8ull : 4ull;
        gm_dcache_invalidate_range(p.num_accepted_tokens, static_cast<uint64_t>(p.B) * acc_elem);
        gm_dcache_invalidate_range(p.replayssm_ring_indices, static_cast<uint64_t>(p.B) * ring_elem);
    }
    asc_sync();
}

template <bool HasExtGate, bool WeightND = false, bool HasLowRankGate = false, bool WeightMXFP8 = false>
__global__ __mix__(1, 2) void mega_kda_stream_g1_kernel(const MegaKdaParams p) {
    AscendC::InitSocState();

    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;

    uint32_t sub = 0u;
    if ASC_IS_AIV {
        sub = get_subblockid();
    }
    uint32_t sync_epoch = 0u;

    if ASC_IS_AIC {
        gm_dcache_invalidate_aic_g1<WeightMXFP8>(p);
#if MKDA_ENABLE_SEQ_GATHER
        if constexpr (WeightMXFP8 && HasLowRankGate) {
#if MKDA_ENABLE_TP
            tp_aic_invalidate_sym(p);
            const bool need_full_aic_inv = (p.tp_world_size > 1u) || (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr);
#else
            const bool need_full_aic_inv = (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr);
#endif
            if (need_full_aic_inv) {
                gm_dcache_invalidate_aic_dual_m(p);
                if (p.replayssm_enabled != 0u && p.replayssm_ring_indices != nullptr &&
                    p.replayssm_ring_indices != p.ssm_state_indices) {
                    const uint64_t ring_elem = ((p.idx_i64_mask & MKDA_I64_RING_IDX) != 0u) ? 8ull : 4ull;
                    const uint64_t ring_n    = (p.ring_idx_len > p.B) ? static_cast<uint64_t>(p.ring_idx_len) : static_cast<uint64_t>(p.B);
                    gm_dcache_invalidate_range(p.replayssm_ring_indices, ring_n * ring_elem);
                    asc_sync();
                }
            }
        }
#endif
        icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
    } else {
        if constexpr (!WeightMXFP8) {
            gm_dcache_invalidate();
        } else {
#if MKDA_ENABLE_SEQ_GATHER
            if constexpr (HasLowRankGate) {
#if MKDA_ENABLE_TP
                if (p.tp_world_size > 1u) {
                    gm_dcache_invalidate_aiv_tp(p);
                } else if ((p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr)) {
                    gm_dcache_invalidate();
                } else {
                    gm_dcache_invalidate_aiv_idx(p);
                }
#else
                const bool need_full_aiv_inv = (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr);
                if (need_full_aiv_inv) {
                    gm_dcache_invalidate();
                } else {
                    gm_dcache_invalidate_aiv_idx(p);
                }
#endif
            } else {
                gm_dcache_invalidate_aiv_idx(p);
            }
#else
            gm_dcache_invalidate_aiv_idx(p);
#endif
        }
        icache_preload<8u>();
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
    }

    const bool uniform_2d = WeightMXFP8 && is_dense_uniform_2d(p);
    const bool ragged_2d  = (p.hidden_2d_rows != 0u) && (!uniform_2d);
    if constexpr (WeightMXFP8) {
        if (ragged_2d) {
            if ASC_IS_AIV {
                gm_dcache_invalidate();
            }
        }
    }

    if (p.num_groups != 1u || p.m_tile_seqs == 0u) return;
    const uint32_t group_m_tiles = dev_ceil_div(p.group_b, p.m_tile_seqs);
    const bool raw_bf16 =
        WeightMXFP8 && (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
        ((p.replayssm_enabled != 0u) || (p.init_state_is_bf16 != 0u));
    const HeadPanelPlan hp = plan_head_panel_stream(
        p.num_groups, group_m_tiles, p.B, p.S, p.N, p.H, p.num_cores, p.runtime_flags,
        WeightMXFP8, WeightND, raw_bf16, (p.replayssm_enabled != 0u));
    if (hp.enabled != 0u) {
        if constexpr (!WeightMXFP8) {
            if (p.hidden_2d_rows != 0u) {
                if ASC_IS_AIV {
                    vec::aiv_pack_ragged_2d_to_bsh(p, blk * 2u + sub, p.num_cores * 2u);
                }
                global_sync_all(sync_epoch);
            }
        }
#if MKDA_ENABLE_TP
        if constexpr (WeightMXFP8 && HasLowRankGate) {
            if (p.tp_world_size > 1u) {
                if ASC_IS_AIV {
                    vec::aiv_tp_allgather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u);
                }
                global_sync_all(sync_epoch);
            } else if (p.seq_gather_src != nullptr) {
                if ASC_IS_AIV {
                    vec::aiv_seq_gather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u, 0u, p.B);
                }
                global_sync_all(sync_epoch);
            }
        }
#elif MKDA_ENABLE_SEQ_GATHER
        if constexpr (WeightMXFP8 && HasLowRankGate) {
            if (p.seq_gather_src != nullptr) {
                if ASC_IS_AIV {
                    vec::aiv_seq_gather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u, 0u, p.B);
                }
                global_sync_all(sync_epoch);
            }
        }
#endif
        run_head_panel_streamed_g1<HasExtGate, WeightND, HasLowRankGate, WeightMXFP8>(p, hp, blk, sub, sync_epoch);
#if MKDA_ENABLE_TP
        if constexpr (WeightMXFP8 && HasLowRankGate) {
            if (p.tp_world_size > 1u) {
                global_sync_all(sync_epoch);
                if ASC_IS_AIV {
                    vec::aiv_tp_reducescatter_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
                }
                return;
            }
        }
#endif
#if MKDA_ENABLE_SEQ_GATHER
        if constexpr (WeightMXFP8 && HasLowRankGate) {
            if (p.seq_gather_dst != nullptr) {
                global_sync_all(sync_epoch);
                if ASC_IS_AIV {
                    vec::aiv_seq_gather_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
                }
                return;
            }
        }
#endif
        if (ragged_2d) {
            global_sync_all(sync_epoch);
            if ASC_IS_AIV {
                vec::aiv_unpack_bsh_to_ragged_2d(p, blk * 2u + sub, p.num_cores * 2u);
            }
        }
    }
}

// =============================================================================
// Dedicated G == 1 Dual-M (m0 <= 128, m1 <= 128) MXFP8 Head-Panel Streaming Kernel
//   Reads 372 MB weights ONCE across all 32 AIC while overlapping Dual-M QKV + O_proj
//   with AIV Fused-Conv Chunkwise/SchB Rec!
//   100% isolated __global__ entry point -> ZERO I-cache/register impact on B <= 16!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_run_qkv_panel_dual_m_flat_to_gm(
    const MegaKdaParams& p,
    __gm__ float* raw_panel_gm,
    __gm__ const fp8* x0_fp8,
    __gm__ const uint8_t* x0_sc,
    __gm__ const fp8* x1_fp8,
    __gm__ const uint8_t* x1_sc,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t qkv_cores,
    uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    bool raw_bf16
) {
    if (blk >= qkv_cores || panel_n == 0u) return;

    __gm__ const fp8*     w_qkv_fp8 = to_gm_ptr<const fp8>(p.w_qkv);
    __gm__ const uint8_t* w_qkv_sc  = to_gm_ptr<const uint8_t>(p.w_qkv_scale);
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t panel_cols    = 3u * panel_n * HEAD_DIM;
    const uint32_t branch_nf     = panel_n * (HEAD_DIM / FRACTAL_W);
    const uint32_t total_nf      = 3u * branch_nf;
    const uint32_t gf0 = (total_nf * blk) / qkv_cores;
    const uint32_t gf1 = (total_nf * (blk + 1u)) / qkv_cores;
    if (gf0 >= gf1) return;

    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    constexpr uint32_t MAX_NF_CHUNK = 16u;  // 256 cols fits l0c0 (<=128KB), l0c1 (<=128KB), L0B (<=32KB @ KS=128)!

    uint32_t cur_gf = gf0;
    bool l0c_busy = false;
    while (cur_gf < gf1) {
        const uint32_t br       = cur_gf / branch_nf;
        const uint32_t br_end   = (br + 1u) * branch_nf;
        const uint32_t seg_end  = (gf1 < br_end) ? gf1 : br_end;
        const uint32_t lf_start = cur_gf - br * branch_nf;
        const uint32_t seg_nf   = seg_end - cur_gf;
        const uint32_t n_chunks = dev_ceil_div(seg_nf, MAX_NF_CHUNK);
        for (uint32_t k = 0u; k < n_chunks; ++k) {
            const uint32_t l0 = lf_start + (seg_nf * k) / n_chunks;
            const uint32_t l1 = lf_start + (seg_nf * (k + 1u)) / n_chunks;
            const uint32_t chunk_nf = l1 - l0;
            if (chunk_nf == 0u) continue;
            const uint32_t w_n0   = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + l0 * FRACTAL_W;
            const uint32_t dst_n0 = (br * branch_nf + l0) * FRACTAL_W;
            const uint32_t nt     = chunk_nf * FRACTAL_W;

            aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                l0c0, l0c1,
                x0_fp8, x0_sc, x1_fp8, x1_sc,
                w_qkv_fp8, w_qkv_sc,
                m0_valid, m0_pad, m1_valid, m1_pad,
                w_n0, nt, w_qkv_total_n,
                0u, p.H, p.H,
                true, l0c_busy, 0u, a_l2, w_l2);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);

            if (raw_bf16) {
                __gm__ bf16* dst_bf16 = reinterpret_cast<__gm__ bf16*>(raw_panel_gm);
                asc_copy_l0c2gm(
                    dst_bf16 + dst_n0, l0c0,
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m0_valid),
                    panel_cols, static_cast<uint16_t>(m0_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_copy_l0c2gm(
                    dst_bf16 + static_cast<uint64_t>(m0_valid) * panel_cols + dst_n0, l0c1,
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m1_valid),
                    panel_cols, static_cast<uint16_t>(m1_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
            } else {
                asc_copy_l0c2gm(
                    raw_panel_gm + dst_n0, l0c0,
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m0_valid),
                    panel_cols, static_cast<uint16_t>(m0_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_copy_l0c2gm(
                    raw_panel_gm + static_cast<uint64_t>(m0_valid) * panel_cols + dst_n0, l0c1,
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(m1_valid),
                    panel_cols, static_cast<uint16_t>(m1_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
            }
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
            l0c_busy = true;
        }
        cur_gf = seg_end;
    }
    if (l0c_busy) {
        pipe_wait<PIPE_FIX, PIPE_M>(0u);
        pipe_barrier(PIPE_FIX);
    }
}

__aicore__ inline uint64_t dm_align512_u64(uint64_t x) {
    return ((x + 511ull) / 512ull) * 512ull;
}

// =============================================================================
// Native Single-Call Full-M (M <= 256, e.g. B=32 S=6 -> M=192) MXFP8 Helpers
//   - Replaces Dual-M 96+96 (-55..-62 us Pure-AIC!):
//     * L0C = 192x256x4B = 192 KB <= 256 KB (O_proj 224c = 168 KB <= 256 KB)
//     * L0A = 2x(192x128) = 48 KB <= 64 KB (TRUE 2x L0A double-buffering!)
//     * L0B = 2x(256x128) = 64 KB <= 64 KB (TRUE 2x L0B double-buffering!)
//     * L1  = 512 KB w/ 100% preload_scales (KC=384 on QKV 256c, KC=512 on QKV 192c & O_proj 224c!)
//   - Supports PL_QKV + PL_WO (async W0+SW0 preload across panel/chunk barriers) + 100% L1B Epilogue!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_preload_qkv_panel_m192_w0(
    const MegaKdaParams& p,
    uint32_t h0, uint32_t panel_n,
    uint32_t m_pad,
    uint32_t qkv_cores, uint32_t blk,
    asc_load_l2_cache_mode w_l2,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u
) {
    if (blk >= qkv_cores || panel_n == 0u) return;
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t branch_nf     = panel_n * (HEAD_DIM / FRACTAL_W);
    const uint32_t total_nf      = 3u * branch_nf;
    const uint32_t gf0 = (total_nf * blk) / qkv_cores;
    const uint32_t gf1 = (total_nf * (blk + 1u)) / qkv_cores;
    if (gf0 >= gf1) return;
    const uint32_t br       = gf0 / branch_nf;
    const uint32_t br_end   = (br + 1u) * branch_nf;
    const uint32_t seg_end  = (gf1 < br_end) ? gf1 : br_end;
    const uint32_t lf_start = gf0 - br * branch_nf;
    const uint32_t seg_nf   = seg_end - gf0;
    const uint32_t MAX_NF_CHUNK = (m_pad > 256u) ? 10u : 16u;
    const uint32_t n_chunks = dev_ceil_div(seg_nf, MAX_NF_CHUNK);
    const uint32_t chunk_nf = seg_nf / n_chunks;
    if (chunk_nf == 0u) return;
    const uint32_t w_n0 = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + lf_start * FRACTAL_W;
    const uint32_t nt   = chunk_nf * FRACTAL_W;
    aic_mxfp8_preload_w0_only<WeightND>(
        to_gm_ptr<const fp8>(p.w_qkv), to_gm_ptr<const uint8_t>(p.w_qkv_scale),
        m_pad, w_n0, nt, nt, w_qkv_total_n,
        0u, p.H, p.H, 0u, w_l2, allow_hybrid_kc512, false, 0ull, false, kc_opt_flags);
}

template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_preload_qkv_panel_m192_ki0(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8,
    __gm__ const uint8_t* x_sc,
    uint32_t h0, uint32_t panel_n,
    uint32_t m_valid, uint32_t m_pad,
    uint32_t qkv_cores, uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u,
    bool skip_sa = false
) {
    if (blk >= qkv_cores || panel_n == 0u) return;
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t branch_nf     = panel_n * (HEAD_DIM / FRACTAL_W);
    const uint32_t total_nf      = 3u * branch_nf;
    const uint32_t gf0 = (total_nf * blk) / qkv_cores;
    const uint32_t gf1 = (total_nf * (blk + 1u)) / qkv_cores;
    if (gf0 >= gf1) return;
    const uint32_t br       = gf0 / branch_nf;
    const uint32_t br_end   = (br + 1u) * branch_nf;
    const uint32_t seg_end  = (gf1 < br_end) ? gf1 : br_end;
    const uint32_t lf_start = gf0 - br * branch_nf;
    const uint32_t seg_nf   = seg_end - gf0;
    const uint32_t MAX_NF_CHUNK = (m_pad > 256u) ? 10u : 16u;
    const uint32_t n_chunks = dev_ceil_div(seg_nf, MAX_NF_CHUNK);
    const uint32_t chunk_nf = seg_nf / n_chunks;
    if (chunk_nf == 0u) return;
    const uint32_t w_n0 = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + lf_start * FRACTAL_W;
    const uint32_t nt   = chunk_nf * FRACTAL_W;
    aic_mxfp8_preload_ki0_full<WeightND, AIsNZ>(
        x_fp8, x_sc,
        to_gm_ptr<const fp8>(p.w_qkv), to_gm_ptr<const uint8_t>(p.w_qkv_scale),
        m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
        0u, p.H, p.H, p.H, 0u, a_l2, w_l2, allow_hybrid_kc512, kc_opt_flags, skip_sa);
}

template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_run_qkv_panel_m192_to_gm(
    const MegaKdaParams& p,
    __gm__ float* raw_panel_gm,
    __gm__ const fp8* x_fp8,
    __gm__ const uint8_t* x_sc,
    uint32_t h0, uint32_t panel_n,
    uint32_t m_valid, uint32_t m_pad,
    uint32_t qkv_cores, uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    uint32_t preload_mode = 0u,
    bool skip_fix_barrier = false,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u
) {
    if (blk >= qkv_cores || panel_n == 0u) return;
    __gm__ const fp8*     w_qkv_fp8 = to_gm_ptr<const fp8>(p.w_qkv);
    __gm__ const uint8_t* w_qkv_sc  = to_gm_ptr<const uint8_t>(p.w_qkv_scale);
    const uint32_t w_qkv_total_n = 3u * p.qkv_n_total * HEAD_DIM;
    const uint32_t panel_cols    = 3u * panel_n * HEAD_DIM;
    const uint32_t branch_nf     = panel_n * (HEAD_DIM / FRACTAL_W);
    const uint32_t total_nf      = 3u * branch_nf;
    const uint32_t gf0 = (total_nf * blk) / qkv_cores;
    const uint32_t gf1 = (total_nf * (blk + 1u)) / qkv_cores;
    if (gf0 >= gf1) return;

    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __gm__ bf16* dst_bf16 = reinterpret_cast<__gm__ bf16*>(raw_panel_gm);
    const uint32_t MAX_NF_CHUNK = (m_pad > 256u) ? 10u : 16u;  // 160 cols (384x160x4=240KB) or 256 cols (192x256x4=192KB) <= 256KB L0C!

    uint32_t cur_gf = gf0;
    bool l0c_busy = false;
    bool first_chunk = true;
    while (cur_gf < gf1) {
        const uint32_t br       = cur_gf / branch_nf;
        const uint32_t br_end   = (br + 1u) * branch_nf;
        const uint32_t seg_end  = (gf1 < br_end) ? gf1 : br_end;
        const uint32_t lf_start = cur_gf - br * branch_nf;
        const uint32_t seg_nf   = seg_end - cur_gf;
        const uint32_t n_chunks = dev_ceil_div(seg_nf, MAX_NF_CHUNK);
        for (uint32_t k = 0u; k < n_chunks; ++k) {
            const uint32_t l0 = lf_start + (seg_nf * k) / n_chunks;
            const uint32_t l1 = lf_start + (seg_nf * (k + 1u)) / n_chunks;
            const uint32_t chunk_nf = l1 - l0;
            if (chunk_nf == 0u) continue;
            const uint32_t w_n0   = (br * p.qkv_n_total + p.qkv_head_offset + h0) * HEAD_DIM + l0 * FRACTAL_W;
            const uint32_t dst_n0 = (br * branch_nf + l0) * FRACTAL_W;
            const uint32_t nt     = chunk_nf * FRACTAL_W;

            aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
                l0c0, x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                m_valid, m_pad, w_n0, nt, nt, w_qkv_total_n,
                0u, p.H, p.H,
                true, l0c_busy, 0u, a_l2, w_l2, 0u, 0u,
                first_chunk ? preload_mode : 0u, allow_hybrid_kc512,
                nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags);
            first_chunk = false;
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                dst_bf16 + dst_n0, l0c0,
                static_cast<uint16_t>(nt), static_cast<uint16_t>(m_valid),
                panel_cols, static_cast<uint16_t>(m_pad),
                WeightND ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                         : asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
            l0c_busy = true;
        }
        cur_gf = seg_end;
    }
    if (l0c_busy) {
        pipe_wait<PIPE_FIX, PIPE_M>(0u);
        if (!skip_fix_barrier) {
            pipe_barrier(PIPE_FIX);
        }
    }
}

template <bool WeightND>
__aicore__ inline void aic_preload_p0_aux_w0(
    const MegaKdaParams& p,
    uint32_t m_pad_full, uint32_t m0_pad, uint32_t m1_pad,
    uint32_t blk,
    asc_load_l2_cache_mode w_l2
) {
    if (blk == 27u) {
        aic_mxfp8_preload_w0_only<WeightND>(
            to_gm_ptr<const fp8>(p.w_beta), to_gm_ptr<const uint8_t>(p.w_beta_scale),
            m_pad_full, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total,
            0u, p.H, p.H, 0u, w_l2);
    } else if (blk == 28u || blk == 29u) {
        aic_mxfp8_preload_w0_only<WeightND>(
            to_gm_ptr<const fp8>(p.w_fa), to_gm_ptr<const uint8_t>(p.w_fa_scale),
            (blk == 28u) ? m0_pad : m1_pad, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
            0u, p.H, p.H, 0u, w_l2);
    } else if (blk == 30u || blk == 31u) {
        const uint32_t mp = (blk == 30u) ? m0_pad : m1_pad;
        if (p.gate_a_is_nd != 0u) {
            aic_mxfp8_preload_w0_only<true>(
                to_gm_ptr<const fp8>(p.w_gate_a), to_gm_ptr<const uint8_t>(p.w_gate_a_scale),
                mp, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, p.H, p.H, 0u, w_l2);
        } else {
            aic_mxfp8_preload_w0_only<false>(
                to_gm_ptr<const fp8>(p.w_gate_a), to_gm_ptr<const uint8_t>(p.w_gate_a_scale),
                mp, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, p.H, p.H, 0u, w_l2);
        }
    }
}

template <bool WeightND, bool HasLowRankGate, bool AIsNZ = false>
__aicore__ inline void aic_run_prol_m192(
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    __gm__ float* raw_p0,
    __gm__ const fp8* x_qkv_fp8,
    __gm__ const fp8* x0_fp8, __gm__ const uint8_t* x0_sc,
    __gm__ const fp8* x1_fp8, __gm__ const uint8_t* x1_sc,
    __gm__ bf16* ws_fa_tmp_gm, __gm__ bf16* ws_ga_tmp_gm,
    uint32_t p0_n,
    uint32_t rows_g, uint32_t m_pad_full,
    uint32_t m0_valid, uint32_t m0_pad,
    uint32_t m1_valid, uint32_t m1_pad,
    uint32_t blk,
    bool split_5c,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    uint32_t p0_preload_mode = 0u,
    bool skip_fix_barrier = false,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u,
    bool p0_aux_nz = false,
    uint32_t aux_kc_opt = 0u
) {
    if constexpr (HasLowRankGate) {
        if (split_5c && p.num_cores == 32u) {
            constexpr uint32_t qkv_c = 27u;
            const bool aux_use_nz = AIsNZ && p0_aux_nz && (m0_valid == m0_pad) && (m1_valid == m1_pad);
            const uint32_t aux_pl = aux_use_nz ? p0_preload_mode : 0u;
            if (blk < qkv_c) {
                aic_run_qkv_panel_m192_to_gm<WeightND, AIsNZ>(
                    p, raw_p0, x_qkv_fp8, x0_sc,
                    0u, p0_n, rows_g, m_pad_full, qkv_c, blk, a_l2, w_l2, p0_preload_mode, skip_fix_barrier, allow_hybrid_kc512, kc_opt_flags);
            } else if (blk == 27u) {
                aic_run_beta_only_mxfp8<WeightND, AIsNZ>(
                    p, x_qkv_fp8, x0_sc, sp.ws_beta, rows_g, m_pad_full, a_l2, w_l2, aux_pl);
            } else if (aux_use_nz) {
                __gm__ const fp8* xa0 = x_qkv_fp8;
                __gm__ const fp8* xa1 = x_qkv_fp8 + static_cast<uint64_t>(m0_pad) * 32ull;
                if (blk == 28u) {
                    aic_run_fused_aux_tile_mxfp8<WeightND, true, false, AIsNZ>(
                        p, xa0, x0_sc, sp.ws_beta, sp.ws_decay,
                        m0_valid, m0_pad, a_l2, w_l2, p0_n, ws_fa_tmp_gm, aux_pl, m_pad_full, aux_kc_opt);
                } else if (blk == 29u) {
                    aic_run_fused_aux_tile_mxfp8<WeightND, true, false, AIsNZ>(
                        p, xa1, x1_sc,
                        sp.ws_beta + static_cast<uint64_t>(m0_valid) * p.N_pad,
                        sp.ws_decay + static_cast<uint64_t>(m0_valid) * p.P,
                        m1_valid, m1_pad, a_l2, w_l2, p0_n,
                        ws_fa_tmp_gm + static_cast<uint64_t>(m0_valid) * HEAD_DIM, aux_pl, m_pad_full, aux_kc_opt);
                } else if (blk == 30u) {
                    aic_run_lowrank_gate_tile_mxfp8<true, AIsNZ>(
                        p, xa0, x0_sc, sp.ws_gate, ws_ga_tmp_gm,
                        m0_valid, m0_pad, a_l2, w_l2, p0_n, aux_pl, m_pad_full, aux_kc_opt);
                } else {
                    aic_run_lowrank_gate_tile_mxfp8<true, AIsNZ>(
                        p, xa1, x1_sc,
                        sp.ws_gate + static_cast<uint64_t>(m0_valid) * p.P,
                        ws_ga_tmp_gm + static_cast<uint64_t>(m0_valid) * p.gate_rank,
                        m1_valid, m1_pad, a_l2, w_l2, p0_n, aux_pl, m_pad_full, aux_kc_opt);
                }
            } else if (blk == 28u) {
                aic_run_fused_aux_tile_mxfp8<WeightND, true, false, false>(
                    p, x0_fp8, x0_sc, sp.ws_beta, sp.ws_decay,
                    m0_valid, m0_pad, a_l2, w_l2, p0_n, ws_fa_tmp_gm, 0u, 0u, aux_kc_opt);
            } else if (blk == 29u) {
                aic_run_fused_aux_tile_mxfp8<WeightND, true, false, false>(
                    p, x1_fp8, x1_sc,
                    sp.ws_beta + static_cast<uint64_t>(m0_valid) * p.N_pad,
                    sp.ws_decay + static_cast<uint64_t>(m0_valid) * p.P,
                    m1_valid, m1_pad, a_l2, w_l2, p0_n,
                    ws_fa_tmp_gm + static_cast<uint64_t>(m0_valid) * HEAD_DIM, 0u, 0u, aux_kc_opt);
            } else if (blk == 30u) {
                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                    p, x0_fp8, x0_sc, sp.ws_gate, ws_ga_tmp_gm,
                    m0_valid, m0_pad, a_l2, w_l2, p0_n, 0u, 0u, aux_kc_opt);
            } else {
                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                    p, x1_fp8, x1_sc,
                    sp.ws_gate + static_cast<uint64_t>(m0_valid) * p.P,
                    ws_ga_tmp_gm + static_cast<uint64_t>(m0_valid) * p.gate_rank,
                    m1_valid, m1_pad, a_l2, w_l2, p0_n, 0u, 0u, aux_kc_opt);
            }
            return;
        }
    }
    const uint32_t qkv_cores_p0 = HasLowRankGate ? (p.num_cores - 2u) : (p.num_cores - 1u);
    if (blk < qkv_cores_p0) {
        aic_run_qkv_panel_m192_to_gm<WeightND, AIsNZ>(
            p, raw_p0, x_qkv_fp8, x0_sc,
            0u, p0_n, rows_g, m_pad_full, qkv_cores_p0, blk, a_l2, w_l2, p0_preload_mode, skip_fix_barrier, allow_hybrid_kc512, kc_opt_flags);
    } else if constexpr (HasLowRankGate) {
        if (blk == qkv_cores_p0) {
            aic_run_fa_and_fb_m192_mxfp8<WeightND>(
                p, x0_fp8, x0_sc, ws_fa_tmp_gm, sp.ws_decay,
                rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
        } else {
            aic_run_beta_only_mxfp8<WeightND, AIsNZ>(
                p, x_qkv_fp8, x0_sc, sp.ws_beta, rows_g, m_pad_full, a_l2, w_l2);
            aic_run_ga_and_gb_m192_mxfp8(
                p, x0_fp8, x0_sc, ws_ga_tmp_gm, sp.ws_gate,
                rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
        }
    } else {
        aic_run_beta_only_mxfp8<WeightND, AIsNZ>(
            p, x_qkv_fp8, x0_sc, sp.ws_beta, rows_g, m_pad_full, a_l2, w_l2);
        aic_run_fa_and_fb_m192_mxfp8<WeightND>(
            p, x0_fp8, x0_sc, ws_fa_tmp_gm, sp.ws_decay,
            rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
    }
}

template <bool WeightND, bool HasLowRankGate, bool AIsNZ = false>
__aicore__ inline void aic_run_qkv_ded_m192(
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    __gm__ float* raw_dst,
    __gm__ const fp8* x_qkv_fp8, __gm__ const uint8_t* x0_sc,
    __gm__ const bf16* ws_fa_tmp_gm, __gm__ const bf16* ws_ga_tmp_gm,
    uint32_t h0, uint32_t pn,
    uint32_t rows_g, uint32_t m_pad_full,
    uint32_t m0_valid, uint32_t m0_pad,
    uint32_t m1_valid, uint32_t m1_pad,
    uint32_t blk,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2,
    uint32_t preload_mode = 0u,
    bool skip_fix_barrier = false,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u
) {
    if (pn == 0u) return;
    const uint32_t qc = HasLowRankGate ? (p.num_cores - 2u) : (p.num_cores - 1u);
    if (blk < qc) {
        aic_run_qkv_panel_m192_to_gm<WeightND, AIsNZ>(
            p, raw_dst, x_qkv_fp8, x0_sc,
            h0, pn, rows_g, m_pad_full, qc, blk, a_l2, w_l2, preload_mode, skip_fix_barrier, allow_hybrid_kc512, kc_opt_flags);
    } else if constexpr (HasLowRankGate) {
        if (blk == qc) {
            aic_run_fb_panel_dual_m_mxfp8(
                p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
                m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
        } else {
            aic_run_gb_panel_dual_m(
                p, ws_ga_tmp_gm, sp.ws_gate, h0, pn,
                m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
        }
    } else {
        aic_run_fb_panel_dual_m_mxfp8(
            p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
    }
}

template <bool WeightND>
__aicore__ inline void aic_run_oproj_m192_seg(
    const MegaKdaParams& p,
    __cc__ float* l0c0,
    const SlotPtrs& sp,
    __gm__ const fp8* w_o_fp8,
    __gm__ const uint8_t* w_o_sc,
    uint32_t rows_g, uint32_t m_pad_full,
    uint32_t o_n0, uint32_t o_nt,
    uint32_t oh0, uint32_t opn,
    bool& o_inited,
    asc_load_l2_cache_mode oa_l2,
    asc_load_l2_cache_mode w_l2,
    bool yg_nz,
    uint32_t preload_mode = 0u,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u
) {
    if (o_nt == 0u || opn == 0u) return;
    if (yg_nz) {
        aic_mxfp8_gemm_tile_to_l0c<WeightND, true>(
            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
            rows_g, m_pad_full, o_n0, o_nt, o_nt, p.H,
            oh0 * HEAD_DIM, opn * HEAD_DIM, p.P,
            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset, preload_mode, allow_hybrid_kc512,
            nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags);
    } else {
        aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
            rows_g, m_pad_full, o_n0, o_nt, o_nt, p.H,
            oh0 * HEAD_DIM, opn * HEAD_DIM, p.P,
            !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset, preload_mode, allow_hybrid_kc512,
            nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags);
    }
    o_inited = true;
}

__aicore__ inline void aic_finish_oproj_m192(
    const MegaKdaParams& p,
    __gm__ bf16* out_g,
    __cc__ float* l0c0,
    uint32_t rows_g, uint32_t m_pad_full,
    uint32_t o_n0, uint32_t o_nt
) {
    if (o_nt == 0u) return;
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        out_g + o_n0, l0c0,
        static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
        p.H, static_cast<uint16_t>(m_pad_full),
#if MKDA_ENABLE_TP
        (p.tp_world_size > 1u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#else
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#endif
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_FIX);
}

template <bool HasExtGate>
static __aicore__ __attribute__((noinline)) void aiv_run_rec_m192_seg(
    __ubuf__ RecurrentUBPlan& rub,
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    bool did_precom_all,
    uint32_t rh0, uint32_t rh1,
    uint32_t aiv_id, uint32_t num_aiv,
    __gm__ const bf16* raw_bf,
    uint32_t raw_h0, uint32_t raw_pn,
    bool yg_nz
) {
    if (rh0 >= rh1) return;
    if (p.replayssm_enabled != 0u) {
        if (yg_nz) {
            vec::aiv_run_recurrent_range_replay<HasExtGate, true, true, true, true, true>(
                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                0u, p.B, rh0 * p.B, rh1 * p.B, aiv_id, num_aiv, true,
                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                raw_bf, raw_h0, raw_pn);
        } else {
            vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true, true, true>(
                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                0u, p.B, rh0 * p.B, rh1 * p.B, aiv_id, num_aiv, true,
                did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                raw_bf, raw_h0, raw_pn);
        }
    } else {
        if (yg_nz) {
            vec::aiv_run_recurrent_range<HasExtGate, true, true, true, true>(
                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                0u, p.B, rh0 * p.B, rh1 * p.B, aiv_id, num_aiv, true,
                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                raw_bf, raw_h0, raw_pn);
        } else {
            vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                0u, p.B, rh0 * p.B, rh1 * p.B, aiv_id, num_aiv, true,
                nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                raw_bf, raw_h0, raw_pn);
        }
    }
}

template <bool HasExtGate, bool WeightND, bool HasLowRankGate>
static __aicore__ __attribute__((noinline)) void run_m384_dpc_streamed(
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool uniform_2d,
    uint32_t& sync_epoch
);

template <bool HasExtGate, bool WeightND, bool HasLowRankGate>
__aicore__ inline void run_head_panel_streamed_g1_dual_m(
    const MegaKdaParams& p,
    uint32_t blk,
    uint32_t sub,
    uint32_t& sync_epoch
) {
    const uint32_t b_cnt      = p.B;
    const uint32_t rows_g     = b_cnt * p.S;
    const uint32_t m_pad_full = dev_ceil_align(rows_g, FRACTAL_W);
    const uint32_t b0         = b_cnt / 2u;
    const uint32_t b1         = b_cnt - b0;
    const uint32_t m0_valid   = b0 * p.S;
    const uint32_t m1_valid   = b1 * p.S;
    const uint32_t m0_pad     = dev_ceil_align(m0_valid, FRACTAL_W);
    const uint32_t m1_pad     = dev_ceil_align(m1_valid, FRACTAL_W);
    const uint32_t num_aiv    = p.num_cores * 2u;
    const uint32_t aiv_id     = blk * 2u + sub;
    const SlotPtrs sp         = get_slot_ptrs(p, 0u);
    const uint32_t group_m_tiles = dev_ceil_div(p.group_b, p.m_tile_seqs);

    const bool use_fused_conv_g1 =
        (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
        ((p.replayssm_enabled != 0u) || (p.init_state_is_bf16 != 0u));
    const bool precom_eligible =
        (p.replayssm_enabled != 0u) && (p.N >= 72u) &&
        (((p.S >= 2u) && (p.B <= 42u)) ||
         ((p.S == 1u) && (static_cast<uint64_t>(p.B) * p.N <= 1920ull)));
    const bool has_acc_ge1    = (p.replayssm_enabled != 0u) && vec::aiv_has_replay_acc_ge(p, 1u);
    const bool did_precom_all = precom_eligible && has_acc_ge1;

    const bool uniform_2d = is_dense_uniform_2d(p);
    const bool ragged_2d  = (p.hidden_2d_rows != 0u) && (!uniform_2d);
    // Handle non-prequant BF16 or ragged 2D hidden_states cleanly before Prologue
    if (ragged_2d || p.hidden_is_prequant_fp8 == 0u) {
        if ASC_IS_AIV {
            vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv, nullptr, 0u, uniform_2d);
        }
        global_sync_all(sync_epoch);
    }

    // =========================================================================
    // Native Single-Call Full-M (M <= 256, e.g. B=32 S=6 -> M=192) Decoupled-PC Engine
    //   Zero runtime bitmasks, zero debug env vars, 100% NZ == ND (0.00e+00) bit-exact!
    //   - Regime 1 (SchB, replayssm==0):
    //       NZ: 9+19+20+20+20+8 (K=6), ND: 16x6 (K=6), 4h L1B Epilogue + proj128_fast!
    //   - Regime 2 (ReplaySSM a0, !did_precom_all — T4 W5/6 Wave-7 WR):
    //       16+20+20+20+20 (K=5, 5c P0, PL_ki0) + 1-call 20h [36..56) FRACTAL_NZ 2-BF16 CubeH0
    //       + 1 Single Contiguous aic_mxfp8_oproj_stream_m192_to_l0c(36/76/92/96)!
    //   - Regime 3 (ReplaySSM a3, did_precom_all — T3 v30 m12 WR):
    //       16+20+20+20+20 (K=5, 5c P0, PL_ki0, O0 W0 preload behind P4) + 32+36+28 (ALL-%4 -> 100% KC=512 ND!)
    //       + PC_all(64h) at t=0 + 2-call FRACTAL_NZ 2-BF16 CubeH0 (L0CBase=192KB, Prep_b in dead raw_0..2)!
    // =========================================================================
    const bool yg_nz = (rows_g == m_pad_full);
    constexpr bool pc_fast = true;
    constexpr uint32_t dm_kc_opt = WeightND ? 5u : 0u;  // ND: 3-slot A ring asym_kc512 (KC_B=512, KC_A=256, 100% SA+SB preloaded)
    const bool dm_p0_aux_nz = WeightND && HasLowRankGate && (p.num_cores == 32u) &&
                              (m0_valid == m0_pad) && (m1_valid == m1_pad) && (p.gate_rank == HEAD_DIM);
    const bool dm_rot_aiv   = WeightND && (num_aiv == 64u);
    const uint64_t mat_bytes_g1    = dm_align512_u64(static_cast<uint64_t>(rows_g) * p.P * sizeof(bf16));
    const uint64_t avail_raw_bytes = dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * p.P * sizeof(float));
    const bool replay_cube_ok =
        (p.replayssm_enabled != 0u) && (p.S >= 2u) && (p.S <= 8u) &&
        (p.ws_off_v == p.ws_off_k + mat_bytes_g1) &&
        vec::dev_all_valid_replay_ring(p) &&
        (did_precom_all || !has_acc_ge1);
    const bool m192_dpc_eligible =
        use_fused_conv_g1 && (m_pad_full <= 256u) &&
        ((p.runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) == 0u) &&
        (p.num_cores == 32u) && (p.N == 96u) && (p.B >= 2u) && (p.B <= 42u) &&
        ((p.replayssm_enabled == 0u) || replay_cube_ok);

    if (m192_dpc_eligible) {
        __gm__ uint8_t* reg_a = reinterpret_cast<__gm__ uint8_t*>(sp.ws_k);
        const uint64_t size_a = 2ull * mat_bytes_g1;
        __gm__ uint8_t* reg_b = to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv;
        const uint64_t size_b = avail_raw_bytes;
        __gm__ uint8_t* reg_q = reinterpret_cast<__gm__ uint8_t*>(sp.ws_q);
        const uint64_t size_q = mat_bytes_g1;
        const uint32_t qc_mid = HasLowRankGate ? (p.num_cores - 2u) : (p.num_cores - 1u);
        const uint32_t total_o_nf_g = p.H / FRACTAL_W;
        const uint32_t max_o_nt_g   = dev_ceil_div(total_o_nf_g, p.num_cores) * FRACTAL_W;
        const uint32_t o_f0_g = (total_o_nf_g * blk) / p.num_cores;
        const uint32_t o_f1_g = (total_o_nf_g * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0_g = o_f0_g * FRACTAL_W;
        const uint32_t o_nt_g = (o_f1_g - o_f0_g) * FRACTAL_W;

        if (p.replayssm_enabled == 0u) {
            // -----------------------------------------------------------------
            // Regime 1: B=32 SchB (NZ 9+19+20+20+20+8 / ND 16x6, K=6, 4h L1B Epilogue)
            // -----------------------------------------------------------------
            constexpr uint32_t Kp = 6u;
            const uint32_t ph[7] = {
                0u,
                WeightND ? 16u :  9u,
                WeightND ? 32u : 28u,
                WeightND ? 48u : 48u,
                WeightND ? 64u : 68u,
                WeightND ? 80u : 88u,
                96u
            };
            constexpr uint32_t h_mid  = 68u;
            const uint32_t eff_mid    = ph[Kp - 2u];
            constexpr uint32_t tail_n = 4u;
            constexpr uint32_t h_tail = 96u - tail_n;
            (void)h_mid;

            uint64_t r_off[7] = {0ull};
            for (uint32_t i = 0u; i < Kp; ++i) {
                const uint32_t pn_i = ph[i + 1u] - ph[i];
                r_off[i + 1u] = r_off[i] + dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * pn_i * HEAD_DIM * sizeof(bf16));
            }
            const uint64_t raw_tot = r_off[Kp];
            const uint64_t x_nz_s  = WeightND ? dm_align512_u64(static_cast<uint64_t>(m_pad_full) * p.H) : 0ull;

            if ((raw_tot <= size_b) && (x_nz_s <= size_q)) {
                __gm__ fp8* ws_x_nz = WeightND ? reinterpret_cast<__gm__ fp8*>(reg_q) : nullptr;
                if ASC_IS_AIC {
                    __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
                    __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
                    __gm__ const fp8*     x_qkv    = WeightND ? ws_x_nz : x0_fp8;
                    __gm__ const fp8*     x1_fp8   = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
                    __gm__ const uint8_t* x1_sc    = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
                    __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
                    __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
                    __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
                    __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
                    __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;
                    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                    const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                    const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                    const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
                    const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                    bool o_inited = false;

                    uint32_t p0_pl_mode = 0u;
                    if constexpr (WeightND) {
                        const uint32_t p0_qc = HasLowRankGate ? 27u : (p.num_cores - 1u);
                        if (blk < p0_qc) {
                            aic_preload_qkv_panel_m192_w0<WeightND>(p, 0u, ph[1], m_pad_full, p0_qc, blk, w_l2, false, dm_kc_opt);
                        } else if (dm_p0_aux_nz) {
                            aic_preload_p0_aux_w0<WeightND>(p, m_pad_full, m0_pad, m1_pad, blk, w_l2);
                        }
                        p0_pl_mode = 1u;
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                    aic_run_prol_m192<WeightND, HasLowRankGate, WeightND>(
                        p, sp, reinterpret_cast<__gm__ float*>(reg_b),
                        x_qkv, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                        ph[1], rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                        blk, true, a_l2, w_l2, p0_pl_mode, pc_fast, false, dm_kc_opt, dm_p0_aux_nz);
                    if constexpr (WeightND) {
                        asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(0u));
                        aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                            p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, false);
                        asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(0u));
                        aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(0u));
                    } else {
                        aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                            p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                        aic_publish_panel_to_aiv(0u, pc_fast);
                    }

                    for (uint32_t pi = 1u; pi < Kp; ++pi) {
                        const uint32_t h0_i = ph[pi];
                        const uint32_t pn_i = ph[pi + 1u] - h0_i;
                        aic_run_qkv_ded_m192<WeightND, HasLowRankGate, WeightND>(
                            p, sp, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]),
                            x_qkv, x0_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                            h0_i, pn_i, rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                            blk, a_l2, w_l2, 2u, pc_fast, false, dm_kc_opt);
                        if constexpr (WeightND) {
                            asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(pi));
                            if (pi + 1u < Kp) {
                                const uint32_t nxt_pn = ph[pi + 2u] - ph[pi + 1u];
                                const bool same_pn = (nxt_pn == pn_i) && (pn_i <= 20u) && (qc_mid == 30u);
                                aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                                    p, x_qkv, x0_sc, ph[pi + 1u], nxt_pn,
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, same_pn);
                            }
                            asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(pi));
                            aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(pi));
                        } else {
                            if (pi + 1u < Kp) {
                                aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                                    p, x_qkv, x0_sc, ph[pi + 1u], ph[pi + 2u] - ph[pi + 1u],
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                            }
                            aic_publish_panel_to_aiv(pi, pc_fast);
                        }
                    }

                    if (o_nt_g > 0u) {
                        aic_mxfp8_preload_w0_only<WeightND>(
                            w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, o_nt_g, p.H,
                            0u, eff_mid * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2, false, false, 0ull, false, dm_kc_opt);
                    }
                    aic_wait_oproj_chunk_from_aiv(0u, pc_fast);
                    aic_run_oproj_m192_seg<WeightND>(
                        p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                        o_n0_g, o_nt_g, 0u, eff_mid, o_inited, oa_l2, w_l2, yg_nz, 1u, false, dm_kc_opt);

                    if (o_nt_g > 0u) {
                        aic_mxfp8_preload_w0_only<WeightND>(
                            w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, o_nt_g, p.H,
                            eff_mid * HEAD_DIM, (h_tail - eff_mid) * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2, false, false, 0ull, false, dm_kc_opt);
                    }
                    aic_wait_oproj_chunk_from_aiv(1u, pc_fast);
                    aic_run_oproj_m192_seg<WeightND>(
                        p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                        o_n0_g, o_nt_g, eff_mid, h_tail - eff_mid, o_inited, oa_l2, w_l2, yg_nz, 1u, false, dm_kc_opt);

                    const uint32_t epil_k = tail_n * HEAD_DIM;
                    const bool epil_l1b = (o_nt_g > 0u) && aic_mxfp8_can_l1b_resident(m_pad_full, o_nt_g, epil_k);
                    if (epil_l1b) {
                        aic_mxfp8_preload_l1b_full<WeightND>(
                            w_o_fp8, w_o_sc, o_n0_g, o_nt_g, o_nt_g, p.H,
                            h_tail * HEAD_DIM, epil_k, wo_wk_full, p.w_o_k_offset, w_l2);
                    } else if (o_nt_g > 0u) {
                        aic_mxfp8_preload_w0_only<WeightND>(
                            w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, o_nt_g, p.H,
                            h_tail * HEAD_DIM, epil_k, wo_wk_full, p.w_o_k_offset, w_l2, false);
                    }
                    aic_wait_oproj_chunk_from_aiv(3u, pc_fast);
                    if (epil_l1b) {
                        if (yg_nz) {
                            aic_mxfp8_gemm_l1b_resident_to_l0c<true>(
                                l0c0, sp.ws_yg_fp8, sp.ws_yg_scale,
                                rows_g, m_pad_full, o_nt_g, h_tail * HEAD_DIM, epil_k, p.P, !o_inited, oa_l2);
                        } else {
                            aic_mxfp8_gemm_l1b_resident_to_l0c<false>(
                                l0c0, sp.ws_yg_fp8, sp.ws_yg_scale,
                                rows_g, m_pad_full, o_nt_g, h_tail * HEAD_DIM, epil_k, p.P, !o_inited, oa_l2);
                        }
                        o_inited = true;
                    } else {
                        aic_run_oproj_m192_seg<WeightND>(
                            p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                            o_n0_g, o_nt_g, h_tail, tail_n, o_inited, oa_l2, w_l2, yg_nz, 1u, false);
                    }
                    aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt_g);
                } else {
                    if constexpr (WeightND) {
                        vec::aiv_pack_x_fp8_nd2nz(ws_x_nz, get_x_fp8_ptr(p), rows_g, m_pad_full, p.H, aiv_id, num_aiv);
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                    __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                    vec::aiv_load_norm_gamma(rub.norm_gamma, p);
                    for (uint32_t pi = 0u; pi < Kp; ++pi) {
                        const uint32_t h0_i = ph[pi];
                        const uint32_t h1_i = ph[pi + 1u];
                        const uint32_t pn_i = h1_i - h0_i;
                        __gm__ const bf16* raw_i = reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[pi]);
                        aiv_wait_panel_from_aic(pi, pc_fast);
                        if (pi + 1u < Kp) {
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, h0_i, h1_i, aiv_id, num_aiv, raw_i, h0_i, pn_i, yg_nz);
                            if (pi == Kp - 3u) aiv_notify_oproj_chunk_to_aic(0u);
                        } else {
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, h0_i, h_tail, aiv_id, num_aiv, raw_i, h0_i, pn_i, yg_nz);
                            aiv_notify_oproj_chunk_to_aic(1u);
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, h_tail, 96u, aiv_id, num_aiv, raw_i, h0_i, pn_i, yg_nz);
                            aiv_notify_oproj_chunk_to_aic(3u);
                        }
                    }
                }
                return;
            }
        } else if ((!did_precom_all) && (m_pad_full <= 192u) && (o_nt_g <= 224u) && (p.P == 12288u)) {
            // -----------------------------------------------------------------
            // Regime 2: B=32 ReplaySSM a0 (Zero-Env-Var v6.3 Roofline Path)
            //   - LowRankGate (N=96, P=12288, r=128, 32c):
            //       K=5 (16+20x4), ZBAIC P0..P3 + C29 Beta-only + AIsNZ Fa/Ga + 75f balanced P3/P4
            //       + 36h [36..72) 2-BF16 FRACTAL_NZ CubeH0 (NOTALLOC_CLEAN) + hide_8h [76..84)
            //       + Single Continuous StreamO(36/84/92/96) + WeightND 3-slot A ring asym_kc512!
            //       100% NZ == ND (0.00e+00)!
            //   - Fallback (!HasLowRankGate or sliced QKV/rank/cores): original 16h Regime 2
            // -----------------------------------------------------------------
            if constexpr (HasLowRankGate) {
                if ((p.qkv_n_total == 96u) && (p.qkv_head_offset == 0u) && (p.gate_rank == 128u) && (p.num_cores == 32u)) {
                    constexpr uint32_t Kp = 5u;
                    constexpr uint32_t ph[6] = {0u, 16u, 36u, 56u, 76u, 96u};
                    constexpr uint32_t c0_h0 = 36u;
                    constexpr uint32_t c0_n  = 32u;  // [36..68) unified 32h 2-BF16 CubeH0 (NZ == ND = 0.00e+00!)
                    constexpr uint32_t r4a_end = 84u;

                    uint64_t r_off[6] = {0ull};
                    for (uint32_t i = 0u; i < Kp; ++i) {
                        const uint32_t pn_i = ph[i + 1u] - ph[i];
                        r_off[i + 1u] = r_off[i] + dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * pn_i * HEAD_DIM * sizeof(bf16));
                    }
                    const uint64_t raw_tot = r_off[Kp];
                    const uint64_t x_nz_s  = WeightND ? dm_align512_u64(static_cast<uint64_t>(m_pad_full) * p.H) : 0ull;
                    const uint64_t xkq_s   = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
                    const uint64_t uw_s    = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 2ull * p.S * HEAD_DIM * sizeof(float));
                    const uint64_t am_s    = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 128ull * sizeof(float));

                    if ((raw_tot + xkq_s <= size_b) && (uw_s <= size_a) && (am_s + x_nz_s <= size_q)) {
                        __gm__ bf16*  xkq_0   = reinterpret_cast<__gm__ bf16*>(reg_b + raw_tot);
                        __gm__ float* uw_0    = reinterpret_cast<__gm__ float*>(reg_a);
                        __gm__ float* am_0    = reinterpret_cast<__gm__ float*>(reg_q);
                        __gm__ fp8*   ws_x_nz = WeightND ? reinterpret_cast<__gm__ fp8*>(reg_q + am_s) : nullptr;

                        if ASC_IS_AIC {
                            __gm__ const fp8*     x0_fp8    = get_x_fp8_ptr(p);
                            __gm__ const uint8_t* x0_sc     = get_x_scale_ptr(p);
                            __gm__ const fp8*     x_qkv     = WeightND ? ws_x_nz : x0_fp8;
                            __gm__ const fp8*     w_o_fp8   = to_gm_ptr<const fp8>(p.w_o);
                            __gm__ const uint8_t* w_o_sc    = to_gm_ptr<const uint8_t>(p.w_o_scale);
                            __gm__ bf16*          out_g     = get_out_ptr(p, uniform_2d);
                            __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
                            __gm__ bf16* ws_ga_tmp_gm = get_ga_tmp_ptr(p);
                            __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                            const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                            const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                            const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);

                            if constexpr (WeightND) {
                                // Wave-3 ND B=32 a0: 27c split_5c P0 (KS=128 bit-exact!) + 30c P1..P4 (same_pn skip_sa)
                                // + 32h [36..68) H0L2Hot=true 2-BF16 CubeH0 + CH_0->Stream_O b0+sb_full preload
                                // + 1-Call Zero-Drain 3-Slot A Ring Stream_O({36,68,88,96})!
                                __gm__ const fp8*     x1_fp8 = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
                                __gm__ const uint8_t* x1_sc  = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
                                const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;

                                constexpr uint32_t p0_qc = 27u;
                                if (blk < p0_qc) {
                                    aic_preload_qkv_panel_m192_w0<true>(p, 0u, ph[1], m_pad_full, p0_qc, blk, w_l2, false, dm_kc_opt);
                                } else if (dm_p0_aux_nz) {
                                    aic_preload_p0_aux_w0<true>(p, m_pad_full, m0_pad, m1_pad, blk, w_l2);
                                }
                                aiv_publish_to_all_aic(sync_epoch);

                                aic_run_prol_m192<true, true, true>(
                                    p, sp, reinterpret_cast<__gm__ float*>(reg_b),
                                    x_qkv, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                                    ph[1], rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                                    blk, true, a_l2, w_l2, 1u, pc_fast, false, dm_kc_opt, dm_p0_aux_nz, 8u);
                                asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(0u));
                                aic_preload_qkv_panel_m192_ki0<true, true>(
                                    p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, false);
                                asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(0u));
                                aic_notify_2aiv<PIPE_S>(w3_panel_intra_fid(0u));

                                for (uint32_t pi = 1u; pi < Kp; ++pi) {
                                    const uint32_t h0_i = ph[pi];
                                    const uint32_t pn_i = ph[pi + 1u] - h0_i;
                                    aic_run_qkv_ded_m192<true, true, true>(
                                        p, sp, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]),
                                        x_qkv, x0_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                                        h0_i, pn_i, rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                                        blk, a_l2, w_l2, 2u, pc_fast, false, dm_kc_opt);
                                    asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(pi));
                                    if (pi + 1u < Kp) {
                                        const uint32_t nxt_pn = ph[pi + 2u] - ph[pi + 1u];
                                        const bool same_pn = (nxt_pn == pn_i) && (pn_i <= 20u) && (qc_mid == 30u);
                                        aic_preload_qkv_panel_m192_ki0<true, true>(
                                            p, x_qkv, x0_sc, ph[pi + 1u], nxt_pn,
                                            rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, same_pn);
                                    }
                                    asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(pi));
                                    aic_notify_2aiv<PIPE_S>(w3_panel_intra_fid(pi));
                                }

                                // 32h [36..68) H0L2Lv 2-BF16 CubeH0 (L0CBase=0 -> hides b0+sb_full(0..96) behind CH_0 barrier!)
                                aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                                aic_run_cube_h0_panel<2u, 6u, 7u, true, 0ull>(p, xkq_0, uw_0, c0_h0, c0_n, blk, p.num_cores);
                                asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(6u));
                                const bool o_pre = (o_nt_g > 0u);
#if CCE_MEGA_KDA_TU_ROLE != 1
                                if (o_pre) {
                                    aic_mxfp8_oproj_stream_m192_w3_preload<true>(
                                        w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, p.H,
                                        0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                                }
#endif
                                asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(6u));
                                aic_notify_2aiv<PIPE_S>(w3_panel_intra_fid(6u));

                                const uint32_t o_ke[4]  = {36u * HEAD_DIM, 68u * HEAD_DIM, 88u * HEAD_DIM, 96u * HEAD_DIM};
                                const uint32_t o_cid[4] = {0u, 1u, 2u, 3u};
                                if (o_nt_g > 0u) {
#if CCE_MEGA_KDA_TU_ROLE != 1
                                    if (yg_nz) {
                                        aic_mxfp8_oproj_stream_m192_w3<true, true>(
                                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                            rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                            0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, wo_wk_full, p.w_o_k_offset, o_pre);
                                    } else {
                                        aic_mxfp8_oproj_stream_m192_w3<true, false>(
                                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                            rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                            0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, wo_wk_full, p.w_o_k_offset, o_pre);
                                    }
#endif
                                } else {
                                    aic_wait_oproj_chunk_from_aiv(0u, pc_fast);
                                    aic_wait_oproj_chunk_from_aiv(1u, pc_fast);
                                    aic_wait_oproj_chunk_from_aiv(2u, pc_fast);
                                    aic_wait_oproj_chunk_from_aiv(3u, pc_fast);
                                }
                            } else {
                                __gm__ const fp8*     w_qkv_fp8 = to_gm_ptr<const fp8>(p.w_qkv);
                                __gm__ const uint8_t* w_qkv_sc  = to_gm_ptr<const uint8_t>(p.w_qkv_scale);
                                const uint32_t w_qkv_total_n = 3u * p.P;

                                #define A0B32_MAP_P0(BR, LF0, NF) do { \
                                    if (blk < 10u)      { (BR) = 0u; (LF0) = (128u * blk) / 10u; (NF) = ((128u * (blk + 1u)) / 10u) - (LF0); } \
                                    else if (blk < 20u) { const uint32_t _bi = blk - 10u; (BR) = 1u; (LF0) = (128u * _bi) / 10u; (NF) = ((128u * (_bi + 1u)) / 10u) - (LF0); } \
                                    else if (blk < 29u) { const uint32_t _bi = blk - 20u; (BR) = 2u; (LF0) = (128u * _bi) / 9u; (NF) = ((128u * (_bi + 1u)) / 9u) - (LF0); } \
                                    else                { (BR) = 2u; (LF0) = 128u; (NF) = 0u; } \
                                } while (0)
                                #define A0B32_MAP_P12(BR, LF0, NF) do { \
                                    if (blk < 30u) { (BR) = blk / 10u; const uint32_t _bi = blk - (BR) * 10u; (LF0) = _bi * 16u; (NF) = 16u; } \
                                    else           { (BR) = 0u; (LF0) = 0u; (NF) = 0u; } \
                                } while (0)
                                #define A0B32_MAP_P3(BR, LF0, NF) do { \
                                    if (blk < 7u || blk >= 29u) { const uint32_t _bi = (blk < 7u) ? blk : (blk - 22u); (BR) = 0u; (LF0) = _bi * 16u; (NF) = 16u; } \
                                    else if (blk < 18u)         { const uint32_t _bi = blk - 7u; (BR) = 1u; (LF0) = (160u * _bi) / 11u; (NF) = ((160u * (_bi + 1u)) / 11u) - (LF0); } \
                                    else                        { const uint32_t _bi = 28u - blk; (BR) = 2u; (LF0) = (160u * _bi) / 11u; (NF) = ((160u * (_bi + 1u)) / 11u) - (LF0); } \
                                } while (0)
                                #define A0B32_MAP_P4(BR, LF0, NF) do { \
                                    if (blk < 7u || (blk >= 14u && blk < 18u)) { const uint32_t _bi = (blk < 7u) ? blk : (blk - 7u); (BR) = 0u; (LF0) = (160u * _bi) / 11u; (NF) = ((160u * (_bi + 1u)) / 11u) - (LF0); } \
                                    else if (blk < 14u || blk >= 29u)          { const uint32_t _bi = (blk < 14u) ? (blk - 7u) : (blk - 22u); (BR) = 1u; (LF0) = _bi * 16u; (NF) = 16u; } \
                                    else                                       { const uint32_t _bi = (blk == 28u) ? 0u : (blk - 17u); (BR) = 2u; (LF0) = (160u * _bi) / 11u; (NF) = ((160u * (_bi + 1u)) / 11u) - (LF0); } \
                                } while (0)
                                #define A0B32_RUN_TILE(RAW_GM, H0, PN, BR, LF0, NF, PL_MODE) do { \
                                    const uint32_t _nf = (NF); \
                                    if (_nf > 0u) { \
                                        const uint32_t _nt = _nf * FRACTAL_W; \
                                        const uint32_t _bnf = (PN) * (HEAD_DIM / FRACTAL_W); \
                                        const uint32_t _wn0 = (BR) * p.P + (H0) * HEAD_DIM + (LF0) * FRACTAL_W; \
                                        const uint32_t _dn0 = ((BR) * _bnf + (LF0)) * FRACTAL_W; \
                                        aic_mxfp8_gemm_tile_to_l0c<false, false>( \
                                            l0c0, x_qkv, x0_sc, w_qkv_fp8, w_qkv_sc, \
                                            rows_g, m_pad_full, _wn0, _nt, _nt, w_qkv_total_n, \
                                            0u, p.H, p.H, true, false, 0u, a_l2, w_l2, \
                                            0u, 0u, (PL_MODE), false, nullptr, 0u, 0u, 0ull, 0u, false, dm_kc_opt); \
                                        pipe_sync<PIPE_M, PIPE_FIX>(0u); \
                                        asc_copy_l0c2gm( \
                                            reinterpret_cast<__gm__ bf16*>(RAW_GM) + _dn0, l0c0, \
                                            static_cast<uint16_t>(_nt), static_cast<uint16_t>(rows_g), \
                                            3u * (PN) * HEAD_DIM, static_cast<uint16_t>(m_pad_full), \
                                            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, \
                                            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, \
                                            false, true, false, false); \
                                    } \
                                } while (0)
                                #define A0B32_PL_KI0(H0, BR, LF0, NF) do { \
                                    const uint32_t _nf = (NF); \
                                    if (_nf > 0u) { \
                                        const uint32_t _nt = _nf * FRACTAL_W; \
                                        const uint32_t _wn0 = (BR) * p.P + (H0) * HEAD_DIM + (LF0) * FRACTAL_W; \
                                        aic_mxfp8_preload_ki0_full<false, false>( \
                                            x_qkv, x0_sc, w_qkv_fp8, w_qkv_sc, \
                                            rows_g, m_pad_full, _wn0, _nt, _nt, w_qkv_total_n, \
                                            0u, p.H, p.H, p.H, 0u, a_l2, w_l2, false, dm_kc_opt, false); \
                                    } \
                                } while (0)

                                uint32_t br = 0u, lf0 = 0u, nf = 0u;
                                A0B32_MAP_P0(br, lf0, nf);
                                // P0 (0..16): 29c QKV + C29 Beta-only + C30 Fa+Fb(16) + C31 Ga+Gb(16)
                                if (blk < 29u) {
                                    A0B32_RUN_TILE(reg_b, 0u, 16u, br, lf0, nf, 0u);
                                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                                } else if (blk == 29u) {
                                    aic_run_beta_only_mxfp8<false, false>(
                                        p, x_qkv, x0_sc, sp.ws_beta, rows_g, m_pad_full, a_l2, w_l2);
                                } else if (blk == 30u) {
                                    aic_run_fa_and_fb_m192_mxfp8<false, false>(
                                        p, x_qkv, x0_sc, ws_fa_tmp_gm, sp.ws_decay,
                                        rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad, 16u, a_l2, w_l2);
                                } else {
                                    aic_run_ga_and_gb_m192_mxfp8<false>(
                                        p, x_qkv, x0_sc, ws_ga_tmp_gm, sp.ws_gate,
                                        rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad, 16u, a_l2, w_l2);
                                }
                                aic_publish_panel_zbaic(0u);
                                A0B32_MAP_P12(br, lf0, nf);
                                A0B32_PL_KI0(16u, br, lf0, nf);

                                // P1 (16..36): 30c QKV (16f) + C30 Fb(16..56) + C31 Gb(16..56)
                                if (blk < 30u) {
                                    A0B32_RUN_TILE(reg_b + r_off[1], 16u, 20u, br, lf0, nf, 2u);
                                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                                } else if (blk == 30u) {
                                    aic_run_fb_panel_dual_m_mxfp8(
                                        p, ws_fa_tmp_gm, sp.ws_decay, 16u, 40u,
                                        m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                                    pipe_barrier(PIPE_FIX); pipe_sync<PIPE_FIX, PIPE_M>(0u); pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                                } else {
                                    aic_run_gb_panel_dual_m(
                                        p, ws_ga_tmp_gm, sp.ws_gate, 16u, 40u,
                                        m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                                    pipe_barrier(PIPE_FIX); pipe_sync<PIPE_FIX, PIPE_M>(0u); pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                                }
                                aic_publish_panel_zbaic(1u);
                                A0B32_MAP_P12(br, lf0, nf);
                                A0B32_PL_KI0(36u, br, lf0, nf);

                                // P2 (36..56): 30c QKV (16f) + C30 Fb(56..96) + C31 Gb(56..96)
                                if (blk < 30u) {
                                    A0B32_RUN_TILE(reg_b + r_off[2], 36u, 20u, br, lf0, nf, 2u);
                                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                                } else if (blk == 30u) {
                                    aic_run_fb_panel_dual_m_mxfp8(
                                        p, ws_fa_tmp_gm, sp.ws_decay, 56u, 40u,
                                        m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                                    pipe_barrier(PIPE_FIX); pipe_sync<PIPE_FIX, PIPE_M>(0u); pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                                } else {
                                    aic_run_gb_panel_dual_m(
                                        p, ws_ga_tmp_gm, sp.ws_gate, 56u, 40u,
                                        m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                                    pipe_barrier(PIPE_FIX); pipe_sync<PIPE_FIX, PIPE_M>(0u); pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
                                }
                                aic_publish_panel_zbaic(2u);
                                A0B32_MAP_P3(br, lf0, nf);
                                A0B32_PL_KI0(56u, br, lf0, nf);

                                // P3 (56..76): ALL 32c pure QKV (balanced 74..76f across P3+P4)
                                A0B32_RUN_TILE(reg_b + r_off[3], 56u, 20u, br, lf0, nf, 2u);
                                pipe_sync<PIPE_FIX, PIPE_M>(0u);
                                aic_publish_panel_zbaic(3u);
                                A0B32_MAP_P4(br, lf0, nf);
                                A0B32_PL_KI0(76u, br, lf0, nf);

                                // P4 (76..96): ALL 32c pure QKV, aligns all 32 AICs for CubeH0
                                A0B32_RUN_TILE(reg_b + r_off[4], 76u, 20u, br, lf0, nf, 2u);
                                pipe_sync<PIPE_FIX, PIPE_M>(0u);
                                aic_publish_panel_to_aiv(4u, pc_fast);

                                aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                                aic_run_cube_h0_panel<2u, 6u, 7u, false, 0ull>(p, xkq_0, uw_0, c0_h0, c0_n, blk, p.num_cores);
                                aic_publish_panel_to_aiv(6u, pc_fast);

                                if (o_nt_g > 0u) {
                                    const uint32_t o_ke[4]  = {36u * HEAD_DIM, r4a_end * HEAD_DIM, 92u * HEAD_DIM, 96u * HEAD_DIM};
                                    const uint32_t o_cid[4] = {0u, 1u, 2u, 3u};
                                    if (yg_nz) {
                                        aic_mxfp8_oproj_stream_m192_to_l0c<false, true, false>(
                                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                            rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                            0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                                    } else {
                                        aic_mxfp8_oproj_stream_m192_to_l0c<false, false, false>(
                                            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                            rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                            0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                                    }
                                }
                                #undef A0B32_RUN_TILE
                                #undef A0B32_PL_KI0
                                #undef A0B32_MAP_P0
                                #undef A0B32_MAP_P12
                                #undef A0B32_MAP_P3
                                #undef A0B32_MAP_P4
                            }
                            aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt_g);
                        } else {
                            if constexpr (WeightND) {
                                vec::aiv_pack_x_fp8_nd2nz(ws_x_nz, get_x_fp8_ptr(p), rows_g, m_pad_full, p.H, aiv_id, num_aiv);
                                aiv_publish_to_all_aic(sync_epoch);
                            }
                            __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                            vec::aiv_load_norm_gamma(rub.norm_gamma, p);

                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(0u, pc_fast);
                            } else {
                                aiv_wait_panel_zbaic_fast(0u);
                            }
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 0u, 16u, aiv_id, num_aiv,
                                reinterpret_cast<__gm__ const bf16*>(reg_b), 0u, 16u, yg_nz);

                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(1u, pc_fast);
                            } else {
                                aiv_wait_panel_zbaic_fast(1u);
                            }
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 16u, 36u, aiv_id, num_aiv,
                                reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[1]), 16u, 20u, yg_nz);
                            aiv_notify_oproj_chunk_to_aic(0u);

                            const uint64_t am_h_elems = static_cast<uint64_t>(b_cnt) * 128ull;
                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(2u, pc_fast);
                            } else {
                                aiv_wait_panel_zbaic_fast(2u);
                            }
                            vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[2]),
                                sp.ws_decay, sp.ws_beta, xkq_0, am_0, 36u, 20u, aiv_id, num_aiv, 36u, 20u, c0_n, 0u);
                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(3u, pc_fast);
                            } else {
                                aiv_wait_panel_zbaic_fast(3u);
                            }
                            vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]),
                                sp.ws_decay, sp.ws_beta, xkq_0, am_0 + 20ull * am_h_elems,
                                56u, c0_n - 20u, aiv_id, num_aiv, 56u, 20u, c0_n, 20u);
                            aiv_notify_oproj_chunk_to_aic(4u);

                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, c0_h0 + c0_n, 76u, aiv_id, num_aiv,
                                reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]), 56u, 20u, yg_nz);

                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(4u, pc_fast);
                            } else {
                                aiv_wait_panel_from_aic(4u, pc_fast);
                            }
                            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 76u, r4a_end, aiv_id, num_aiv,
                                reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);

                            if constexpr (WeightND) {
                                w3_wait_panel_from_aic(6u, pc_fast);
                            } else {
                                aiv_wait_panel_from_aic(6u, pc_fast);
                            }
                            if (yg_nz) {
                                vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                    rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, c0_h0, c0_n, aiv_id, num_aiv);
                            } else {
                                vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                    rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, c0_h0, c0_n, aiv_id, num_aiv);
                            }
                            aiv_notify_oproj_chunk_to_aic(1u);

                            if constexpr (WeightND) {
                                aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, r4a_end, 88u, aiv_id, num_aiv,
                                    reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                                aiv_notify_oproj_chunk_to_aic(2u);
                                aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 88u, 96u, aiv_id, num_aiv,
                                    reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                                aiv_notify_oproj_chunk_to_aic(3u);
                            } else {
                                aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, r4a_end, 92u, aiv_id, num_aiv,
                                    reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                                aiv_notify_oproj_chunk_to_aic(2u);
                                aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 92u, 96u, aiv_id, num_aiv,
                                    reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                                aiv_notify_oproj_chunk_to_aic(3u);
                            }
                        }
                        return;
                    }
                }
            }
            // Fallback Regime 2 (non-LowRankGate or sliced QKV/rank/cores): original 16h path
            // -----------------------------------------------------------------
            constexpr uint32_t Kp = 5u;
            constexpr uint32_t ph[6] = {0u, 16u, 36u, 56u, 76u, 96u};
            constexpr uint32_t c0_h0 = 36u;
            constexpr uint32_t c0_n  = 16u;

            uint64_t r_off[6] = {0ull};
            for (uint32_t i = 0u; i < Kp; ++i) {
                const uint32_t pn_i = ph[i + 1u] - ph[i];
                r_off[i + 1u] = r_off[i] + dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * pn_i * HEAD_DIM * sizeof(bf16));
            }
            const uint64_t raw_tot  = r_off[Kp];
            const uint64_t xkq_slot = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
            const uint64_t uw_slot  = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 2ull * p.S * HEAD_DIM * sizeof(float));
            const uint64_t am_slot  = dm_align512_u64(static_cast<uint64_t>(c0_n) * b_cnt * 128ull * sizeof(float));
            const uint64_t x_nz_s   = WeightND ? dm_align512_u64(static_cast<uint64_t>(m_pad_full) * p.H) : 0ull;

            if ((raw_tot + xkq_slot <= size_b) && (uw_slot <= size_a) && (am_slot + x_nz_s <= size_q)) {
                __gm__ bf16*  xkq_0   = reinterpret_cast<__gm__ bf16*>(reg_b + raw_tot);
                __gm__ float* uw_0    = reinterpret_cast<__gm__ float*>(reg_a);
                __gm__ float* am_0    = reinterpret_cast<__gm__ float*>(reg_q);
                __gm__ fp8*   ws_x_nz = WeightND ? reinterpret_cast<__gm__ fp8*>(reg_q + am_slot) : nullptr;

                if ASC_IS_AIC {
                    __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
                    __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
                    __gm__ const fp8*     x_qkv    = WeightND ? ws_x_nz : x0_fp8;
                    __gm__ const fp8*     x1_fp8   = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
                    __gm__ const uint8_t* x1_sc    = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
                    __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
                    __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
                    __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
                    __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
                    __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;
                    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                    const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                    const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                    // B=32 a0 (T3 v46 / T4 bd6a711): NOTALLOC_CLEAN weights unlock full 3.44 TB/s (-5 us on NZ a0!)
                    // while leaving B=32 a3 (259.79 WR) and B=32 SchB (349.23 WR) on their winning select_weight_l2_mode!
                    const asc_load_l2_cache_mode w_l2  =
                        ((p.runtime_flags & MKDA_FLAG_L2_WEIGHT_PERSIST) != 0u)
                            ? asc_load_l2_cache_mode::NORMAL_PERSISTENT
                            : asc_load_l2_cache_mode::NOTALLOC_CLEAN;

                    uint32_t p0_pl_mode = 0u;
                    if constexpr (WeightND) {
                        const uint32_t p0_qc = HasLowRankGate ? 27u : (p.num_cores - 1u);
                        if (blk < p0_qc) {
                            aic_preload_qkv_panel_m192_w0<WeightND>(p, 0u, ph[1], m_pad_full, p0_qc, blk, w_l2, false, dm_kc_opt);
                        } else if (dm_p0_aux_nz) {
                            aic_preload_p0_aux_w0<WeightND>(p, m_pad_full, m0_pad, m1_pad, blk, w_l2);
                        }
                        p0_pl_mode = 1u;
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                    aic_run_prol_m192<WeightND, HasLowRankGate, WeightND>(
                        p, sp, reinterpret_cast<__gm__ float*>(reg_b),
                        x_qkv, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                        ph[1], rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                        blk, true, a_l2, w_l2, p0_pl_mode, pc_fast, false, dm_kc_opt, dm_p0_aux_nz);
                    if constexpr (WeightND) {
                        asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(0u));
                        aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                            p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, false);
                        asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(0u));
                        aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(0u));
                    } else {
                        aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                            p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                        aic_publish_panel_to_aiv(0u, pc_fast);
                    }

                    for (uint32_t pi = 1u; pi < Kp; ++pi) {
                        const uint32_t h0_i = ph[pi];
                        const uint32_t pn_i = ph[pi + 1u] - h0_i;
                        aic_run_qkv_ded_m192<WeightND, HasLowRankGate, WeightND>(
                            p, sp, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]),
                            x_qkv, x0_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                            h0_i, pn_i, rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                            blk, a_l2, w_l2, 2u, pc_fast, false, dm_kc_opt);
                        if constexpr (WeightND) {
                            asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(pi));
                            if (pi + 1u < Kp) {
                                const uint32_t nxt_pn = ph[pi + 2u] - ph[pi + 1u];
                                const bool same_pn = (nxt_pn == pn_i) && (pn_i <= 20u) && (qc_mid == 30u);
                                aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                                    p, x_qkv, x0_sc, ph[pi + 1u], nxt_pn,
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, same_pn);
                            }
                            asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(pi));
                            aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(pi));
                        } else {
                            if (pi + 1u < Kp) {
                                aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                                    p, x_qkv, x0_sc, ph[pi + 1u], ph[pi + 2u] - ph[pi + 1u],
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                            }
                            aic_publish_panel_to_aiv(pi, pc_fast);
                        }
                    }

                    aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                    aic_run_cube_h0_panel<2u, 6u, 7u, false, 0ull, true>(p, xkq_0, uw_0, c0_h0, c0_n, blk, p.num_cores);
                    aic_publish_panel_to_aiv(6u, pc_fast);

                    if (o_nt_g > 0u) {
                        const uint32_t o_ke[4]  = {36u * HEAD_DIM, 76u * HEAD_DIM, 92u * HEAD_DIM, 96u * HEAD_DIM};
                        const uint32_t o_cid[4] = {0u, 1u, 2u, 3u};
                        if (yg_nz) {
                            aic_mxfp8_oproj_stream_m192_to_l0c<WeightND, true, false>(
                                l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                        } else {
                            aic_mxfp8_oproj_stream_m192_to_l0c<WeightND, false, false>(
                                l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                0u, p.P, p.P, o_ke, o_cid, 4u, true, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                        }
                    }
                    aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt_g);
                } else {
                    if constexpr (WeightND) {
                        vec::aiv_pack_x_fp8_nd2nz(ws_x_nz, get_x_fp8_ptr(p), rows_g, m_pad_full, p.H, aiv_id, num_aiv);
                        aiv_publish_to_all_aic(sync_epoch);
                    }
                    __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                    vec::aiv_load_norm_gamma(rub.norm_gamma, p);

                    aiv_wait_panel_from_aic(0u, pc_fast);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 0u, 16u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b), 0u, 16u, yg_nz);
                    aiv_wait_panel_from_aic(1u, pc_fast);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 16u, 36u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[1]), 16u, 20u, yg_nz);
                    aiv_notify_oproj_chunk_to_aic(0u);

                    aiv_wait_panel_from_aic(2u, pc_fast);
                    vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[2]),
                        sp.ws_decay, sp.ws_beta, xkq_0, am_0, c0_h0, c0_n, aiv_id, num_aiv, 36u, 20u);
                    aiv_notify_oproj_chunk_to_aic(4u);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, c0_h0 + c0_n, 56u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[2]), 36u, 20u, yg_nz);

                    aiv_wait_panel_from_aic(3u, pc_fast);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 56u, 76u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]), 56u, 20u, yg_nz);

                    aiv_wait_panel_from_aic(6u, pc_fast);
                    if (yg_nz) {
                        vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                            rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, c0_h0, c0_n, aiv_id, num_aiv);
                    } else {
                        vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                            rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, c0_h0, c0_n, aiv_id, num_aiv);
                    }
                    aiv_notify_oproj_chunk_to_aic(1u);

                    aiv_wait_panel_from_aic(4u, pc_fast);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 76u, 92u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                    aiv_notify_oproj_chunk_to_aic(2u);
                    aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 92u, 96u, aiv_id, num_aiv,
                        reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), 76u, 20u, yg_nz);
                    aiv_notify_oproj_chunk_to_aic(3u);
                }
                return;
            }
        } else if ((m_pad_full <= 192u) && (max_o_nt_g <= 224u) && (p.H >= 512u) && (p.H <= 7168u) && (p.P == 12288u)) {
            // -----------------------------------------------------------------
            // Regime 3: B=32 ReplaySSM a3 (v6.3-RC7 Unified 56h [36..92) Dual-Win!)
            //   - Both NZ & ND assign IDENTICAL heads to Inline ([0..36) U [92..96)) vs strict 2-BF16 CubeH0 ([36..92))
            //     and accumulate O_proj in strictly ascending KS=128 order -> NZ == ND (0.00e+00) bit-exact!
            //   - NZ (!WeightND): Panel-aligned 3-Call 3C-56h (36+20+20+16+4) + Single-Stream O_proj [36..96)
            //   - ND ( WeightND): 2-Call 2C-56h (36+32+24+4, ALL-%4) + 3-Slot A Ring asym_kc512 + Early PIPE_FIX/skip_sa
            //                     + Tail-Hide Rec_tail([92..96)) + CHb-preloaded 2-chunk Zero-Drain Stream_O_w3 [36..96)!
            // -----------------------------------------------------------------
            constexpr uint32_t Kp     = 5u;
            constexpr uint32_t ph[6]  = {0u, 16u, 36u, 56u, 76u, 96u};
            constexpr uint32_t inl_n  = 36u; // [0..36) Inline = P0(16) + P1(20)
            constexpr uint32_t h_tail = 92u; // [92..96) 4h Inline tail (56h CubeH0 = [36..92))

            uint64_t r_off[6] = {0ull};
            for (uint32_t i = 0u; i < Kp; ++i) {
                const uint32_t pn_i = ph[i + 1u] - ph[i];
                r_off[i + 1u] = r_off[i] + dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * pn_i * HEAD_DIM * sizeof(bf16));
            }
            const uint64_t raw_tot    = r_off[Kp];
            const uint64_t uw_item_el = static_cast<uint64_t>(2u * p.S) * HEAD_DIM;
            const uint64_t x_nz_s     = WeightND ? dm_align512_u64(static_cast<uint64_t>(m_pad_full) * p.H) : 0ull;

            if constexpr (!WeightND) {
                // NZ: Panel-aligned 3-Call 3C-56h (36 + 20[P2] + 20[P3] + 16[P4] + 4[tail]) + Stream_O [36..96)
                constexpr uint32_t ca_n  = 20u; // [36..56) = exact P2
                constexpr uint32_t cb_n  = 20u; // [56..76) = exact P3
                constexpr uint32_t cc_n  = 16u; // [76..92) = P4 prefix
                constexpr uint32_t cb_h0 = inl_n + ca_n; // 56
                constexpr uint32_t cc_h0 = cb_h0 + cb_n; // 76

                const uint64_t xkq_a_s = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
                const uint64_t xkq_b_s = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
                const uint64_t uw_a_s  = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * uw_item_el * sizeof(float));
                const uint64_t uw_b_s  = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * uw_item_el * sizeof(float));
                const uint64_t uw_c_s  = dm_align512_u64(static_cast<uint64_t>(cc_n) * b_cnt * uw_item_el * sizeof(float));
                const uint64_t am_a_s  = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * 128ull * sizeof(float));
                const uint64_t am_b_s  = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * 128ull * sizeof(float));
                const uint64_t am_c_s  = dm_align512_u64(static_cast<uint64_t>(cc_n) * b_cnt * 128ull * sizeof(float));

                if ((p.S >= 5u) &&
                    (raw_tot + xkq_a_s + xkq_b_s <= size_b) &&
                    (uw_a_s + uw_b_s <= size_a) &&
                    (uw_c_s <= xkq_b_s) &&
                    (am_a_s + am_b_s + am_c_s <= size_q)) {
                    __gm__ bf16*  xkq_0 = reinterpret_cast<__gm__ bf16*>(reg_b + raw_tot);
                    __gm__ bf16*  xkq_1 = reinterpret_cast<__gm__ bf16*>(reg_b + raw_tot + xkq_a_s);
                    __gm__ bf16*  xkq_2 = xkq_0; // Reused strictly after aiv_wait_panel_from_aic(6u) (CHa done!)
                    __gm__ float* uw_0  = reinterpret_cast<__gm__ float*>(reg_a);
                    __gm__ float* uw_1  = reinterpret_cast<__gm__ float*>(reg_a + uw_a_s);
                    __gm__ float* uw_2  = reinterpret_cast<__gm__ float*>(xkq_1); // Written strictly after CHb + pub(7) + wait(4)!
                    __gm__ float* am_0  = reinterpret_cast<__gm__ float*>(reg_q);
                    __gm__ float* am_1  = reinterpret_cast<__gm__ float*>(reg_q + am_a_s);
                    __gm__ float* am_2  = reinterpret_cast<__gm__ float*>(reg_q + am_a_s + am_b_s);

                    if ASC_IS_AIC {
                        __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
                        __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
                        __gm__ const fp8*     x1_fp8   = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
                        __gm__ const uint8_t* x1_sc    = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
                        __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
                        __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
                        __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
                        __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
                        __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;
                        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                        const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                        const asc_load_l2_cache_mode w_l2  =
                            ((p.runtime_flags & MKDA_FLAG_L2_WEIGHT_PERSIST) != 0u)
                                ? asc_load_l2_cache_mode::NORMAL_PERSISTENT
                                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                        bool o_inited = false;

                        aic_run_prol_m192<false, HasLowRankGate, false>(
                            p, sp, reinterpret_cast<__gm__ float*>(reg_b),
                            x0_fp8, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                            ph[1], rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                            blk, true, a_l2, w_l2, 0u, pc_fast, false);
                        aic_preload_qkv_panel_m192_ki0<false, false>(
                            p, x0_fp8, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                        aic_publish_panel_to_aiv(0u, pc_fast);

                        bool o0_pre = false;
                        for (uint32_t pi = 1u; pi < Kp; ++pi) {
                            const uint32_t h0_i = ph[pi];
                            const uint32_t pn_i = ph[pi + 1u] - h0_i;
                            aic_run_qkv_ded_m192<false, HasLowRankGate, false>(
                                p, sp, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]),
                                x0_fp8, x0_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                                h0_i, pn_i, rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                                blk, a_l2, w_l2, 2u, pc_fast, false);
                            if (pi + 1u < Kp) {
                                aic_preload_qkv_panel_m192_ki0<false, false>(
                                    p, x0_fp8, x0_sc, ph[pi + 1u], ph[pi + 2u] - ph[pi + 1u],
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
                            } else if (o_nt_g > 0u) {
                                aic_mxfp8_preload_w0_only<false>(
                                    w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, o_nt_g, p.H,
                                    0u, inl_n * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2, false);
                                o0_pre = true;
                            }
                            aic_publish_panel_to_aiv(pi, pc_fast);
                        }

                        // O0 ([0..36)) first! W0 preloaded behind P4 FixPipe + barrier!
                        aic_wait_oproj_chunk_from_aiv(0u, pc_fast);
                        aic_run_oproj_m192_seg<false>(
                            p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                            o_n0_g, o_nt_g, 0u, inl_n, o_inited, oa_l2, w_l2, yg_nz, o0_pre ? 1u : 0u, false);

                        // 3-Call FRACTAL_NZ 2-BF16 CubeH0 over [36..92) (L0CBase=192KB keeps l0c0[0..172KB) live!)
                        aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                        aic_run_cube_h0_panel<2u, 6u, 7u, false, 196608ull>(p, xkq_0, uw_0, inl_n, ca_n, blk, p.num_cores);
                        aic_publish_panel_to_aiv(6u, pc_fast);

                        aic_wait_oproj_chunk_from_aiv(5u, pc_fast);
                        aic_run_cube_h0_panel<2u, 6u, 7u, false, 196608ull>(p, xkq_1, uw_1, cb_h0, cb_n, blk, p.num_cores);
                        aic_publish_panel_to_aiv(7u, pc_fast);

                        aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                        aic_run_cube_h0_panel<2u, 6u, 7u, false, 196608ull>(p, xkq_2, uw_2, cc_h0, cc_n, blk, p.num_cores);
                        aic_publish_panel_to_aiv(5u, pc_fast);

                        // Single-Stream Continuous O_proj [36..96) (c_init=false, persistent sb_full, 4h tail on cid 0!)
                        if (o_nt_g > 0u) {
                            const uint32_t o_ke[4]  = {cb_h0 * HEAD_DIM, cc_h0 * HEAD_DIM, h_tail * HEAD_DIM, 96u * HEAD_DIM};
                            const uint32_t o_cid[4] = {1u, 2u, 3u, 0u};
                            if (yg_nz) {
                                aic_mxfp8_oproj_stream_m192_to_l0c<false, true, false>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                    inl_n * HEAD_DIM, (96u - inl_n) * HEAD_DIM, p.P,
                                    o_ke, o_cid, 4u, !o_inited, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                            } else {
                                aic_mxfp8_oproj_stream_m192_to_l0c<false, false, false>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                    inl_n * HEAD_DIM, (96u - inl_n) * HEAD_DIM, p.P,
                                    o_ke, o_cid, 4u, !o_inited, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                            }
                        } else {
                            aic_wait_oproj_chunk_from_aiv(1u, pc_fast);
                            aic_wait_oproj_chunk_from_aiv(2u, pc_fast);
                            aic_wait_oproj_chunk_from_aiv(3u, pc_fast);
                            aic_wait_oproj_chunk_from_aiv(0u, pc_fast);
                        }
                        aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt_g);
                    } else {
                        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

                        if (did_precom_all) {
                            vec::aiv_precommit_replay_g1(rub, p, inl_n, h_tail, aiv_id, num_aiv);
                        }
                        aiv_wait_panel_from_aic(0u, pc_fast);
                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 0u, ph[1], aiv_id, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b), 0u, ph[1], yg_nz);
                        aiv_wait_panel_from_aic(1u, pc_fast);
                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, ph[1], inl_n, aiv_id, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[1]), ph[1], ph[2] - ph[1], yg_nz);
                        aiv_notify_oproj_chunk_to_aic(0u);

                        // Panel-aligned Prep_a(P2: 20h) -> Prep_b(P3: 20h) -> wait(CHa) -> Prep_c(P4[0..16): 16h)
                        aiv_wait_panel_from_aic(2u, pc_fast);
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[2]),
                            sp.ws_decay, sp.ws_beta, xkq_0, am_0,
                            inl_n, ca_n, aiv_id, num_aiv, ph[2], ph[3] - ph[2], ca_n, 0u);
                        aiv_notify_oproj_chunk_to_aic(4u);

                        aiv_wait_panel_from_aic(3u, pc_fast);
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]),
                            sp.ws_decay, sp.ws_beta, xkq_1, am_1,
                            cb_h0, cb_n, aiv_id, num_aiv, ph[3], ph[4] - ph[3], cb_n, 0u);
                        aiv_notify_oproj_chunk_to_aic(5u);

                        aiv_wait_panel_from_aic(6u, pc_fast); // CHa done: uw_0 ready, xkq_0 & cid 4 free for Prep_c!
                        aiv_wait_panel_from_aic(4u, pc_fast);
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]),
                            sp.ws_decay, sp.ws_beta, xkq_2, am_2,
                            cc_h0, cc_n, aiv_id, num_aiv, ph[4], ph[5] - ph[4], cc_n, 0u);
                        aiv_notify_oproj_chunk_to_aic(4u);

                        if (yg_nz) {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, inl_n, ca_n, aiv_id, num_aiv);
                        } else {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, inl_n, ca_n, aiv_id, num_aiv);
                        }
                        aiv_notify_oproj_chunk_to_aic(1u);

                        aiv_wait_panel_from_aic(7u, pc_fast);
                        if (yg_nz) {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                rub, p, uw_1, am_1, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cb_h0, cb_n, aiv_id, num_aiv);
                        } else {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                rub, p, uw_1, am_1, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cb_h0, cb_n, aiv_id, num_aiv);
                        }
                        aiv_notify_oproj_chunk_to_aic(2u);

                        aiv_wait_panel_from_aic(5u, pc_fast);
                        if (yg_nz) {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                rub, p, uw_2, am_2, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cc_h0, cc_n, aiv_id, num_aiv);
                        } else {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                rub, p, uw_2, am_2, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cc_h0, cc_n, aiv_id, num_aiv);
                        }
                        aiv_notify_oproj_chunk_to_aic(3u);

                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, h_tail, 96u, aiv_id, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), ph[4], ph[5] - ph[4], yg_nz);
                        aiv_notify_oproj_chunk_to_aic(0u);
                    }
                    return;
                }
            } else {
                // ND: 2-Call 2C-56h (36 + 24 + 32 + 4 @ S>=6 disjoint -> ZERO raw-reuse barrier & +4us O1 margin; 36 + 32 + 24 + 4 @ S=5!)
                //     Identical [36..92) 56h CubeH0 head set -> NZ == ND (0.00e+00) bit-exact on BOTH S=6 & S=5!
                const uint32_t ca_n  = (p.S >= 6u) ? 24u : 32u;
                const uint32_t cb_n  = 56u - ca_n;
                const uint32_t cb_h0 = inl_n + ca_n;

                const uint64_t xkq_a_s = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
                const uint64_t xkq_b_s = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * 32ull * HEAD_DIM * sizeof(bf16));
                const uint64_t uw_a_s  = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * uw_item_el * sizeof(float));
                const uint64_t uw_b_s  = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * uw_item_el * sizeof(float));
                const uint64_t am_a_s  = dm_align512_u64(static_cast<uint64_t>(ca_n) * b_cnt * 128ull * sizeof(float));
                const uint64_t am_b_s  = dm_align512_u64(static_cast<uint64_t>(cb_n) * b_cnt * 128ull * sizeof(float));

                const bool nd56_disjoint =
                    (p.S >= 5u) &&
                    (raw_tot + xkq_a_s + uw_a_s <= size_b) &&
                    (xkq_b_s <= size_a) &&
                    (uw_b_s <= xkq_a_s) &&
                    (am_a_s + am_b_s + x_nz_s <= size_q);
                const bool nd56_reuse =
                    (!nd56_disjoint) && (p.S >= 5u) &&
                    (raw_tot + xkq_a_s <= size_b) &&
                    (xkq_b_s <= r_off[3]) &&
                    (uw_a_s <= size_a) &&
                    (uw_b_s <= xkq_a_s) &&
                    (am_a_s + am_b_s + x_nz_s <= size_q);

                if (nd56_disjoint || nd56_reuse) {
                    __gm__ bf16*  xkq_0   = reinterpret_cast<__gm__ bf16*>(reg_b + raw_tot);
                    __gm__ float* uw_0    = reinterpret_cast<__gm__ float*>(nd56_disjoint ? (reg_b + raw_tot + xkq_a_s) : reg_a);
                    __gm__ float* uw_1    = reinterpret_cast<__gm__ float*>(reg_b + raw_tot); // Reuses xkq_0 after CHa+pub(6u)!
                    __gm__ float* am_0    = reinterpret_cast<__gm__ float*>(reg_q);
                    __gm__ float* am_1    = reinterpret_cast<__gm__ float*>(reg_q + am_a_s);
                    __gm__ fp8*   ws_x_nz = reinterpret_cast<__gm__ fp8*>(reg_q + am_a_s + am_b_s);
                    __gm__ bf16*  xkq_1   = reinterpret_cast<__gm__ bf16*>(nd56_disjoint ? reg_a : reg_b);

                    if ASC_IS_AIC {
                        __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
                        __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
                        __gm__ const fp8*     x1_fp8   = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
                        __gm__ const uint8_t* x1_sc    = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
                        __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
                        __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
                        __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
                        __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
                        __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;
                        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                        const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                        const asc_load_l2_cache_mode w_l2  =
                            ((p.runtime_flags & MKDA_FLAG_L2_WEIGHT_PERSIST) != 0u)
                                ? asc_load_l2_cache_mode::NORMAL_PERSISTENT
                                : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
                        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                        bool o_inited = false;

                        const uint32_t p0_qc = HasLowRankGate ? 27u : (p.num_cores - 1u);
                        if (blk < p0_qc) {
                            aic_preload_qkv_panel_m192_w0<true>(p, 0u, ph[1], m_pad_full, p0_qc, blk, w_l2, false, dm_kc_opt);
                        } else if (dm_p0_aux_nz) {
                            aic_preload_p0_aux_w0<true>(p, m_pad_full, m0_pad, m1_pad, blk, w_l2);
                        }
                        aiv_publish_to_all_aic(sync_epoch);
                        aic_run_prol_m192<true, HasLowRankGate, true>(
                            p, sp, reinterpret_cast<__gm__ float*>(reg_b),
                            ws_x_nz, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                            ph[1], rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                            blk, true, a_l2, w_l2, 1u, pc_fast, false, dm_kc_opt, dm_p0_aux_nz);
                        asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(0u));
                        aic_preload_qkv_panel_m192_ki0<true, true>(
                            p, ws_x_nz, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, false);
                        asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(0u));
                        aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(0u));

                        bool o0_pre = false;
                        for (uint32_t pi = 1u; pi < Kp; ++pi) {
                            const uint32_t h0_i = ph[pi];
                            const uint32_t pn_i = ph[pi + 1u] - h0_i;
                            aic_run_qkv_ded_m192<true, HasLowRankGate, true>(
                                p, sp, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]),
                                ws_x_nz, x0_sc, ws_fa_tmp_gm, ws_ga_tmp_gm,
                                h0_i, pn_i, rows_g, m_pad_full, m0_valid, m0_pad, m1_valid, m1_pad,
                                blk, a_l2, w_l2, 2u, pc_fast, false, dm_kc_opt);
                            asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(pi));
                            if (pi + 1u < Kp) {
                                const uint32_t nxt_pn = ph[pi + 2u] - ph[pi + 1u];
                                const bool same_pn = (nxt_pn == pn_i) && (pn_i <= 20u) && (qc_mid == 30u);
                                aic_preload_qkv_panel_m192_ki0<true, true>(
                                    p, ws_x_nz, x0_sc, ph[pi + 1u], nxt_pn,
                                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false, dm_kc_opt, same_pn);
                            } else if (o_nt_g > 0u) {
                                aic_mxfp8_preload_w0_only<true>(
                                    w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, o_nt_g, p.H,
                                    0u, inl_n * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2, false, false, 0ull, false, dm_kc_opt);
                                o0_pre = true;
                            }
                            asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(pi));
                            aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(pi));
                        }

                        // O0 ([0..36) = 9*512) preloaded behind P4!
                        aic_wait_oproj_chunk_from_aiv(0u, pc_fast);
                        aic_run_oproj_m192_seg<true>(
                            p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                            o_n0_g, o_nt_g, 0u, inl_n, o_inited, oa_l2, w_l2, yg_nz, o0_pre ? 1u : 0u, false, dm_kc_opt);

                        // 2-Call FRACTAL_NZ 2-BF16 CubeH0 (28h + 28h disjoint @ S=6 -> ZERO wait(5u) stall!) + Stream_O_w3!
                        aic_wait_oproj_chunk_from_aiv(4u, pc_fast);
                        if (nd56_reuse) {
                            aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(5u));
                        }
                        aic_run_cube_h0_panel<2u, 6u, 7u, false, 196608ull>(p, xkq_0, uw_0, inl_n, ca_n, blk, p.num_cores);
                        aic_publish_panel_to_aiv(6u, pc_fast);

                        aic_wait_oproj_chunk_from_aiv(5u, pc_fast);
                        aic_run_cube_h0_panel<2u, 6u, 7u, false, 196608ull>(p, xkq_1, uw_1, cb_h0, cb_n, blk, p.num_cores);

                        bool o_tail_pre = false;
                        asc_sync_inter_arrive(PIPE_FIX, pc_panel_inter_id(7u));
#if CCE_MEGA_KDA_TU_ROLE != 1
                        if (o_nt_g > 0u) {
                            aic_mxfp8_oproj_stream_m192_w3_preload<true>(
                                w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt_g, p.H,
                                inl_n * HEAD_DIM, (96u - inl_n) * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2);
                            o_tail_pre = true;
                        }
#endif
                        asc_sync_inter_wait(PIPE_S, pc_panel_inter_id(7u));
                        aic_notify_2aiv<PIPE_S>(pc_panel_intra_fid(7u));

                        // Zero-Drain 3-Slot A Ring Stream_O [36..96): 32h(8*512) + 28h(7*512, Rec_tail merged)!
                        if (o_nt_g > 0u) {
                            const uint32_t o_ke[4]  = {cb_h0 * HEAD_DIM, 96u * HEAD_DIM, 96u * HEAD_DIM, 96u * HEAD_DIM};
                            const uint32_t o_cid[4] = {1u, 2u, 2u, 2u};
#if CCE_MEGA_KDA_TU_ROLE != 1
                            if (yg_nz) {
                                aic_mxfp8_oproj_stream_m192_w3<true, true>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                    inl_n * HEAD_DIM, (96u - inl_n) * HEAD_DIM, p.P,
                                    o_ke, o_cid, 2u, !o_inited, oa_l2, w_l2, wo_wk_full, p.w_o_k_offset, o_tail_pre);
                            } else {
                                aic_mxfp8_oproj_stream_m192_w3<true, false>(
                                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                                    rows_g, m_pad_full, o_n0_g, o_nt_g, p.H,
                                    inl_n * HEAD_DIM, (96u - inl_n) * HEAD_DIM, p.P,
                                    o_ke, o_cid, 2u, !o_inited, oa_l2, w_l2, wo_wk_full, p.w_o_k_offset, o_tail_pre);
                            }
#endif
                        } else {
                            aic_wait_oproj_chunk_from_aiv(1u, pc_fast);
                            aic_wait_oproj_chunk_from_aiv(2u, pc_fast);
                        }
                        aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt_g);
                    } else {
                        vec::aiv_pack_x_fp8_nd2nz(ws_x_nz, get_x_fp8_ptr(p), rows_g, m_pad_full, p.H, aiv_id, num_aiv);
                        aiv_publish_to_all_aic(sync_epoch);
                        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

                        if (did_precom_all) {
                            vec::aiv_precommit_replay_g1(rub, p, inl_n, h_tail, aiv_id, num_aiv);
                        }
                        aiv_wait_panel_from_aic(0u, pc_fast);
                        const uint32_t r0_aiv = dm_rot_aiv ? ((aiv_id + 17u) & 63u) : aiv_id;
                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, 0u, ph[1], r0_aiv, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b), 0u, ph[1], yg_nz);
                        aiv_wait_panel_from_aic(1u, pc_fast);
                        const uint32_t r1_aiv = dm_rot_aiv ? ((aiv_id + 34u) & 63u) : aiv_id;
                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, ph[1], inl_n, r1_aiv, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[1]), ph[1], ph[2] - ph[1], yg_nz);
                        aiv_notify_oproj_chunk_to_aic(0u);

                        const uint64_t am_h_elems = static_cast<uint64_t>(b_cnt) * 128ull;
                        const uint32_t p2_a = ph[3] - inl_n; // 20
                        const uint32_t p3_a = cb_h0 - ph[3]; // 4 (S>=6) or 12 (S=5)
                        aiv_wait_panel_from_aic(2u, pc_fast);
                        const uint32_t pa0_aiv = dm_rot_aiv ? ((aiv_id + 7u * 19u) & 63u) : aiv_id;
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[2]),
                            sp.ws_decay, sp.ws_beta, xkq_0, am_0,
                            inl_n, p2_a, pa0_aiv, num_aiv, ph[2], ph[3] - ph[2], ca_n, 0u);
                        aiv_wait_panel_from_aic(3u, pc_fast);
                        const uint32_t pa1_aiv = dm_rot_aiv ? ((aiv_id + 8u * 19u) & 63u) : aiv_id;
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]),
                            sp.ws_decay, sp.ws_beta, xkq_0, am_0 + static_cast<uint64_t>(p2_a) * am_h_elems,
                            ph[3], p3_a, pa1_aiv, num_aiv, ph[3], ph[4] - ph[3], ca_n, p2_a);
                        aiv_notify_oproj_chunk_to_aic(4u);

                        // Disjoint reg_a xkq_1 @ S>=6 -> immediately run Prep_b with ZERO AIC barrier stall!
                        if (nd56_reuse) {
                            aiv_wait_panel_from_aic(5u, pc_fast);
                        }
                        const uint32_t p3_b = ph[4] - cb_h0;  // 16 (S>=6) or 8 (S=5)
                        const uint32_t p4_b = h_tail - ph[4]; // 16
                        const uint32_t pb0_aiv = dm_rot_aiv ? ((aiv_id + 12u * 23u) & 63u) : aiv_id;
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[3]),
                            sp.ws_decay, sp.ws_beta, xkq_1, am_1, cb_h0, p3_b, pb0_aiv, num_aiv, ph[3], ph[4] - ph[3], cb_n, 0u);
                        aiv_wait_panel_from_aic(4u, pc_fast);
                        const uint32_t pb1_aiv = dm_rot_aiv ? ((aiv_id + 13u * 23u) & 63u) : aiv_id;
                        vec::aiv_run_cube_prep_panel(rub, p, reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]),
                            sp.ws_decay, sp.ws_beta, xkq_1, am_1 + static_cast<uint64_t>(p3_b) * am_h_elems,
                            ph[4], p4_b, pb1_aiv, num_aiv, ph[4], ph[5] - ph[4], cb_n, p3_b);
                        aiv_notify_oproj_chunk_to_aic(5u);

                        // Tail-Hide Merge: run 4h Rec_tail([92..96)) hidden in AIV slack behind CubeH0-A!
                        const uint32_t t_aiv = dm_rot_aiv ? ((aiv_id + 37u) & 63u) : aiv_id;
                        aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, false, h_tail, 96u, t_aiv, num_aiv,
                            reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[4]), ph[4], ph[5] - ph[4], yg_nz);

                        aiv_wait_panel_from_aic(6u, pc_fast);
                        const uint32_t sa_aiv = dm_rot_aiv ? ((aiv_id + 29u) & 63u) : aiv_id;
                        if (yg_nz) {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, inl_n, ca_n, sa_aiv, num_aiv);
                        } else {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                rub, p, uw_0, am_0, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, inl_n, ca_n, sa_aiv, num_aiv);
                        }
                        aiv_notify_oproj_chunk_to_aic(1u);

                        aiv_wait_panel_from_aic(7u, pc_fast);
                        const uint32_t sb_aiv = dm_rot_aiv ? ((aiv_id + 43u) & 63u) : aiv_id;
                        if (yg_nz) {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, true>(
                                rub, p, uw_1, am_1, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cb_h0, cb_n, sb_aiv, num_aiv);
                        } else {
                            vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
                                rub, p, uw_1, am_1, sp.ws_gate, sp.ws_yg_fp8, sp.ws_yg_scale, cb_h0, cb_n, sb_aiv, num_aiv);
                        }
                        aiv_notify_oproj_chunk_to_aic(2u);
                    }
                    return;
                }
            }
        }
    }
    // Wave C Full-M (M <= 384, e.g. B=41..64 S=6, B=64 S=4, B=128 S=3, N=96 & TP8/DCP N=12):
    //   Isolated out-of-line Zero-Barrier 1.0x-Weight-Read Streaming Engine (0 impact on B <= 32!).
    const bool m384_dpc_eligible =
        use_fused_conv_g1 && (m_pad_full <= 384u) &&
        ((p.runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) == 0u) &&
        (p.num_cores == 32u) && ((p.N == 96u) || (p.N == 12u)) &&
        ((m_pad_full > 256u) || (m0_valid > 128u) || (m1_valid > 128u) ||
         ((p.N == 96u) && (m_pad_full > 208u)));
    if (__builtin_expect(m384_dpc_eligible, 0)) {
        run_m384_dpc_streamed<HasExtGate, WeightND, HasLowRankGate>(
            p, sp, blk, aiv_id, num_aiv, uniform_2d, sync_epoch);
        return;
    }
    const HeadPanelPlan hp = plan_head_panel_stream_dual_m(
        p.num_groups, group_m_tiles, p.B, p.S, p.N, p.H, p.num_cores, p.runtime_flags,
        true, use_fused_conv_g1);
    if (hp.enabled == 0u) return;
    const uint32_t K = hp.num_panels;
    if ASC_IS_AIC {
        __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
        __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
        __gm__ const fp8*     x1_fp8   = x0_fp8 + static_cast<uint64_t>(m0_valid) * p.H;
        __gm__ const uint8_t* x1_sc    = x0_sc  + static_cast<uint64_t>(m0_valid) * (p.H >> 5);
        __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
        __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
        __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
        __gm__ bf16*          ws_fa_tmp_gm =
            reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
        __gm__ bf16*          ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;

        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
        __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
        const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);

        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;

        // Balance O_proj across Stage K-2 (after QKV(P_{K-1}) drains L0C!), Stage K-1, and Epilogue:
        const bool ded_fb          = (p.num_cores >= 16u);
        const bool split_beta_lr   = HasLowRankGate && (p.num_cores >= 16u);
        const uint32_t h_km2 = hp.h_off[K - 2u];
        const uint32_t h_km1 = hp.h_off[K - 1u];
        const uint32_t o_s3_end = h_km1;
        const uint32_t o_s2_end =
            (h_km1 > 64u) ? ((h_km1 - 64u < h_km2) ? (h_km1 - 64u) : h_km2) : 0u;
        bool o_inited = false;

        // Prologue:
        //   split_beta_lr (>=16c): 29c Dual-M QKV(P0) || Core 29 Beta || Core 30 Fa+Fb(P0) || Core 31 Ga+Gb(P0)
        //   <16c fallback:         (C-2)c Dual-M QKV(P0) || Core C-2 Fa+Fb(P0) || Core C-1 Beta+Ga+Gb(P0)
        {
            const uint32_t p0_n = hp.h_off[1] - hp.h_off[0];
            __gm__ float* raw_p0 = get_raw_panel_slot_ptr(p, hp, 0u);
            const uint32_t qkv_cores_p0 = split_beta_lr ? (p.num_cores - 3u)
                                                        : (HasLowRankGate ? (p.num_cores - 2u) : (p.num_cores - 1u));
            if (blk < qkv_cores_p0) {
                aic_run_qkv_panel_dual_m_flat_to_gm<WeightND>(
                    p, raw_p0, x0_fp8, x0_sc, x1_fp8, x1_sc,
                    hp.h_off[0], p0_n, m0_valid, m0_pad, m1_valid, m1_pad,
                    qkv_cores_p0, blk, a_l2, w_l2, true);
            } else if constexpr (HasLowRankGate) {
                if (split_beta_lr) {
                    if (blk == qkv_cores_p0) {
                        aic_run_beta_dual_m_mxfp8<WeightND>(
                            p, x0_fp8, x0_sc, x1_fp8, x1_sc, sp.ws_beta,
                            m0_valid, m0_pad, m1_valid, m1_pad, a_l2, w_l2);
                    } else if (blk == qkv_cores_p0 + 1u) {
                        aic_run_fa_and_fb_dual_m_mxfp8<WeightND>(
                            p, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, sp.ws_decay,
                            m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
                    } else {
                        aic_run_ga_and_gb_dual_m_mxfp8(
                            p, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_ga_tmp_gm, sp.ws_gate,
                            m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
                    }
                } else if (blk == qkv_cores_p0) {
                    aic_run_fa_and_fb_dual_m_mxfp8<WeightND>(
                        p, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, sp.ws_decay,
                        m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
                } else {
                    aic_run_beta_dual_m_mxfp8<WeightND>(
                        p, x0_fp8, x0_sc, x1_fp8, x1_sc, sp.ws_beta,
                        m0_valid, m0_pad, m1_valid, m1_pad, a_l2, w_l2);
                    aic_run_ga_and_gb_dual_m_mxfp8(
                        p, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_ga_tmp_gm, sp.ws_gate,
                        m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
                }
            } else {
                aic_run_beta_dual_m_mxfp8<WeightND>(
                    p, x0_fp8, x0_sc, x1_fp8, x1_sc, sp.ws_beta,
                    m0_valid, m0_pad, m1_valid, m1_pad, a_l2, w_l2);
                aic_run_fa_and_fb_dual_m_mxfp8<WeightND>(
                    p, x0_fp8, x0_sc, x1_fp8, x1_sc, ws_fa_tmp_gm, sp.ws_decay,
                    m0_valid, m0_pad, m1_valid, m1_pad, p0_n, a_l2, w_l2);
            }
        }
        global_sync_all(sync_epoch);

        // Middle + Transition stages: p_idx = 0 .. K-2
        //   ded_fb (>=16c): 30c 10+10+10 Branch-Isolated Dual-M QKV(np) || Core 30 Fb(np) || Core 31 Gb(np)!
        //   <16c fallback:  half Fb(np) || half Gb(np) -> all-core Flat Dual-M QKV(np)!
        //   At Transition (p_idx == K-2), after QKV(P_{K-1}) drains L0C[0..1], launch Dual-M O_proj(0..o_s2_end)!
        for (uint32_t p_idx = 0u; p_idx + 1u < K; ++p_idx) {
            const uint32_t np = p_idx + 1u;
            const uint32_t h0 = hp.h_off[np];
            const uint32_t pn = hp.h_off[np + 1u] - h0;
            __gm__ float* raw_np = get_raw_panel_slot_ptr(p, hp, np & 1u);

            if (ded_fb) {
                const uint32_t qkv_cores = HasLowRankGate ? (p.num_cores - 2u) : (p.num_cores - 1u);
                if (blk < qkv_cores) {
                    aic_run_qkv_panel_dual_m_flat_to_gm<WeightND>(
                        p, raw_np, x0_fp8, x0_sc, x1_fp8, x1_sc,
                        h0, pn, m0_valid, m0_pad, m1_valid, m1_pad,
                        qkv_cores, blk, a_l2, w_l2, true);
                } else if constexpr (HasLowRankGate) {
                    if (blk == qkv_cores) {
                        aic_run_fb_panel_dual_m_mxfp8(
                            p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
                            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                    } else {
                        aic_run_gb_panel_dual_m(
                            p, ws_ga_tmp_gm, sp.ws_gate, h0, pn,
                            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                    }
                } else {
                    aic_run_fb_panel_dual_m_mxfp8(
                        p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
                        m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2);
                }
            } else {
                if constexpr (HasLowRankGate) {
                    const uint32_t half_c = p.num_cores / 2u;
                    if (blk < half_c) {
                        aic_run_fb_panel_dual_m_mxfp8(
                            p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
                            m0_valid, m0_pad, m1_valid, m1_pad, blk, half_c, w_l2);
                    } else {
                        aic_run_gb_panel_dual_m(
                            p, ws_ga_tmp_gm, sp.ws_gate, h0, pn,
                            m0_valid, m0_pad, m1_valid, m1_pad, blk - half_c, p.num_cores - half_c, w_l2);
                    }
                } else {
                    aic_run_fb_panel_dual_m_mxfp8(
                        p, ws_fa_tmp_gm, sp.ws_decay, h0, pn,
                        m0_valid, m0_pad, m1_valid, m1_pad, blk, p.num_cores, w_l2);
                }

                aic_run_qkv_panel_dual_m_flat_to_gm<WeightND>(
                    p, raw_np, x0_fp8, x0_sc, x1_fp8, x1_sc,
                    h0, pn, m0_valid, m0_pad, m1_valid, m1_pad,
                    p.num_cores, blk, a_l2, w_l2, true);
            }

            if (p_idx + 2u == K && o_nt > 0u && o_s2_end > 0u) {
                aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                    l0c0, l0c1,
                    sp.ws_yg_fp8, sp.ws_yg_scale,
                    sp.ws_yg_fp8 + static_cast<uint64_t>(m0_valid) * p.P,
                    sp.ws_yg_scale + static_cast<uint64_t>(m0_valid) * (p.P >> 5),
                    w_o_fp8, w_o_sc,
                    m0_valid, m0_pad, m1_valid, m1_pad,
                    o_n0, o_nt, p.H,
                    0u, o_s2_end * HEAD_DIM, p.P,
                    true, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
                o_inited = true;
            }
            global_sync_all(sync_epoch);
        }

        // Penultimate stage: AIV Conv+Rec(P_{K-1}) || AIC Dual-M O_proj(o_s2_end .. o_s3_end)
        if (o_nt > 0u && o_s3_end > o_s2_end) {
            aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                l0c0, l0c1,
                sp.ws_yg_fp8, sp.ws_yg_scale,
                sp.ws_yg_fp8 + static_cast<uint64_t>(m0_valid) * p.P,
                sp.ws_yg_scale + static_cast<uint64_t>(m0_valid) * (p.P >> 5),
                w_o_fp8, w_o_sc,
                m0_valid, m0_pad, m1_valid, m1_pad,
                o_n0, o_nt, p.H,
                o_s2_end * HEAD_DIM, (o_s3_end - o_s2_end) * HEAD_DIM, p.P,
                !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
            o_inited = true;
        }
        aiv_publish_to_all_aic(sync_epoch);

        // Epilogue: Dual-M O_proj(o_s3_end .. N) -> FixPipe l0c0 & l0c1 -> GM BF16
        if (o_nt > 0u) {
            if (p.N > o_s3_end) {
                aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                    l0c0, l0c1,
                    sp.ws_yg_fp8, sp.ws_yg_scale,
                    sp.ws_yg_fp8 + static_cast<uint64_t>(m0_valid) * p.P,
                    sp.ws_yg_scale + static_cast<uint64_t>(m0_valid) * (p.P >> 5),
                    w_o_fp8, w_o_sc,
                    m0_valid, m0_pad, m1_valid, m1_pad,
                    o_n0, o_nt, p.H,
                    o_s3_end * HEAD_DIM, (p.N - o_s3_end) * HEAD_DIM, p.P,
                    !o_inited, false, 0u, oa_l2, w_l2, p.w_o_k_stride, p.w_o_k_offset);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                out_g + o_n0, l0c0,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(m0_valid),
                p.H, static_cast<uint16_t>(m0_pad),
#if MKDA_ENABLE_TP
                (p.tp_world_size > 1u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#else
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#endif
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2gm(
                out_g + static_cast<uint64_t>(m0_valid) * p.H + o_n0, l0c1,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(m1_valid),
                p.H, static_cast<uint16_t>(m1_pad),
#if MKDA_ENABLE_TP
                (p.tp_world_size > 1u) ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#else
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
#endif
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_barrier(PIPE_FIX);
        }
    } else {
        // AIV Prologue: load norm_gamma + optional ReplaySSM pre-commit
        {
            __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
            if (did_precom_all) {
                vec::aiv_precommit_replay_g1(rub, p, 0u, p.N, aiv_id, num_aiv);
            }
        }
        global_sync_all(sync_epoch);

        // Panels 0 .. K-1: self-owned Fused Conv1D + Chunkwise Recurrent (ND y_gated FP8 output!)
        for (uint32_t p_idx = 0u; p_idx < K; ++p_idx) {
            const uint32_t h0 = hp.h_off[p_idx];
            const uint32_t h1 = hp.h_off[p_idx + 1u];
            const uint32_t pn = h1 - h0;
            {
                __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                __gm__ const bf16* raw_panel_bf16 =
                    reinterpret_cast<__gm__ const bf16*>(get_raw_panel_slot_ptr(p, hp, p_idx & 1u));
                if (p.replayssm_enabled != 0u) {
                    vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true, true, true>(
                        rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                        0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                        did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                        raw_panel_bf16, h0, pn);
                } else {
                    vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                        rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
                        0u, b_cnt, h0 * b_cnt, h1 * b_cnt, aiv_id, num_aiv, true,
                        nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
                        raw_panel_bf16, h0, pn);
                }
            }
            if (p_idx + 1u < K) {
                global_sync_all(sync_epoch);
            } else {
                aiv_publish_to_all_aic(sync_epoch);
            }
        }
    }
}

__aicore__ inline void aic_run_fb_panel_m384_mxfp8(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_gm,
    uint32_t h0, uint32_t pn, uint32_t rows_g,
    asc_load_l2_cache_mode w_l2
) {
    for (uint32_t r0 = 0u; r0 < rows_g; r0 += 128u) {
        const uint32_t rc = ((rows_g - r0) < 128u) ? (rows_g - r0) : 128u;
        const uint32_t rp = dev_ceil_align(rc, FRACTAL_W);
        aic_run_fb_panel_mxfp8<true>(
            p, ws_fa_tmp_gm + static_cast<uint64_t>(r0) * HEAD_DIM,
            ws_decay_gm + static_cast<uint64_t>(r0) * p.P,
            h0, pn, rc, rp, 0u, 1u, w_l2);
    }
}

__aicore__ inline void aic_run_gb_panel_m384(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_gm,
    uint32_t h0, uint32_t pn, uint32_t rows_g,
    asc_load_l2_cache_mode w_l2
) {
    for (uint32_t r0 = 0u; r0 < rows_g; r0 += 128u) {
        const uint32_t rc = ((rows_g - r0) < 128u) ? (rows_g - r0) : 128u;
        const uint32_t rp = dev_ceil_align(rc, FRACTAL_W);
        if (p.gate_rank == HEAD_DIM) {
            aic_run_lowrank_gate_b_panel<true>(
                p, ws_ga_tmp_gm + static_cast<uint64_t>(r0) * HEAD_DIM,
                ws_gate_gm + static_cast<uint64_t>(r0) * p.P,
                h0, pn, rc, rp, 0u, 1u, w_l2);
        } else {
            aic_run_lowrank_gate_b_panel<false>(
                p, ws_ga_tmp_gm + static_cast<uint64_t>(r0) * p.gate_rank,
                ws_gate_gm + static_cast<uint64_t>(r0) * p.P,
                h0, pn, rc, rp, 0u, 1u, w_l2);
        }
    }
}

template <bool HasExtGate, bool WeightND, bool HasLowRankGate>
static __aicore__ __attribute__((noinline)) void run_m384_dpc_streamed(
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool uniform_2d,
    uint32_t& sync_epoch
) {
    const uint32_t b_cnt      = p.B;
    const uint32_t rows_g     = b_cnt * p.S;
    const uint32_t m_pad_full = dev_ceil_align(rows_g, FRACTAL_W);
    const bool yg_nz          = (rows_g == m_pad_full);
    constexpr bool pc_fast    = true;

    const uint64_t mat_bytes_g1    = dm_align512_u64(static_cast<uint64_t>(rows_g) * p.P * sizeof(bf16));
    const uint64_t avail_raw_bytes = dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * p.P * sizeof(float));
    __gm__ uint8_t* reg_b = to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv;
    __gm__ uint8_t* reg_q = reinterpret_cast<__gm__ uint8_t*>(sp.ws_q);

    const bool is_n96 = (p.N == 96u);
    const uint32_t Kp = is_n96 ? 6u : 3u;
    uint32_t ph[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (is_n96) {
        ph[0] = 0u; ph[1] = 16u; ph[2] = 32u; ph[3] = 48u; ph[4] = 64u; ph[5] = 80u; ph[6] = 96u;
    } else {
        ph[0] = 0u; ph[1] = 4u;  ph[2] = 8u;  ph[3] = 12u;
    }

    uint64_t r_off[7] = {0ull};
    for (uint32_t i = 0u; i < Kp; ++i) {
        const uint32_t pn_i = ph[i + 1u] - ph[i];
        r_off[i + 1u] = r_off[i] + dm_align512_u64(static_cast<uint64_t>(rows_g) * 3ull * pn_i * HEAD_DIM * sizeof(bf16));
    }
    const uint64_t raw_tot = r_off[Kp];
    const uint64_t x_nz_s  = WeightND ? dm_align512_u64(static_cast<uint64_t>(m_pad_full) * p.H) : 0ull;
    __gm__ fp8* ws_x_nz = nullptr;
    if constexpr (WeightND) {
        if (x_nz_s <= mat_bytes_g1) {
            ws_x_nz = reinterpret_cast<__gm__ fp8*>(reg_q);
        } else if (raw_tot + x_nz_s <= avail_raw_bytes) {
            ws_x_nz = reinterpret_cast<__gm__ fp8*>(reg_b + raw_tot);
        }
    }
    if ((raw_tot > avail_raw_bytes) || (WeightND && (ws_x_nz == nullptr))) {
        return;
    }

    const bool has_replay_ge1 =
        (p.replayssm_enabled != 0u) && vec::aiv_has_replay_acc_ge(p, 1u);
    const bool precom_mixed_all =
        has_replay_ge1 && vec::aiv_has_mixed_replay_acc(p);

    if ASC_IS_AIC {
        __gm__ const fp8*     x0_fp8   = get_x_fp8_ptr(p);
        __gm__ const uint8_t* x0_sc    = get_x_scale_ptr(p);
        __gm__ const fp8*     x_qkv    = WeightND ? ws_x_nz : x0_fp8;
        __gm__ const fp8*     w_o_fp8  = to_gm_ptr<const fp8>(p.w_o);
        __gm__ const uint8_t* w_o_sc   = to_gm_ptr<const uint8_t>(p.w_o_scale);
        __gm__ bf16*          out_g    = get_out_ptr(p, uniform_2d);
        __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
        __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(p) : nullptr;
        __cc__ float* l0c0 = l0c_ptr<float>(0ull);

        const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;

        const uint32_t p0_qc  = HasLowRankGate ? 29u : 30u;
        const uint32_t qc_mid = HasLowRankGate ? 30u : 31u;

        uint32_t p0_pl_mode = 0u;
        if constexpr (WeightND) {
            aic_preload_qkv_panel_m192_w0<WeightND>(p, 0u, ph[1], m_pad_full, p0_qc, blk, w_l2, false);
            p0_pl_mode = 1u;
            aiv_publish_to_all_aic(sync_epoch);
        }

        // Prologue P0: QKV(0..p0_qc-1) || Beta(p0_qc) || Fa+Fb(p0_qc+1) || Ga+Gb(31)
        if (blk < p0_qc) {
            aic_run_qkv_panel_m192_to_gm<WeightND, WeightND>(
                p, reinterpret_cast<__gm__ float*>(reg_b), x_qkv, x0_sc,
                0u, ph[1], rows_g, m_pad_full, p0_qc, blk, a_l2, w_l2, p0_pl_mode, pc_fast, false);
        } else if (blk == p0_qc) {
            aic_run_beta_only_mxfp8<WeightND, WeightND>(
                p, x_qkv, x0_sc, sp.ws_beta, rows_g, m_pad_full, a_l2, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if (blk == p0_qc + 1u) {
            aic_mxfp8_gemm_tile_to_l0c<WeightND, WeightND>(
                l0c0, x_qkv, x0_sc,
                to_gm_ptr<const fp8>(p.w_fa), to_gm_ptr<const uint8_t>(p.w_fa_scale),
                rows_g, m_pad_full, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
                0u, p.H, p.H, true, false, 0u, a_l2, w_l2);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                ws_fa_tmp_gm, l0c0,
                static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(rows_g),
                HEAD_DIM, static_cast<uint16_t>(m_pad_full),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_barrier(PIPE_ALL);
            aic_run_fb_panel_m384_mxfp8(p, ws_fa_tmp_gm, sp.ws_decay, 0u, ph[1], rows_g, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if constexpr (HasLowRankGate) {
            __gm__ const fp8*     w_ga_gm = to_gm_ptr<const fp8>(p.w_gate_a);
            __gm__ const uint8_t* sw_ga   = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);
            const uint32_t max_r_chunk = (m_pad_full > 256u) ? 128u : 256u;
            const uint32_t r_chunks = dev_ceil_div(p.gate_rank, max_r_chunk);
            bool l0c_busy = false;
            for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
                const uint32_t rn0  = ci * max_r_chunk;
                const uint32_t rn_t = ((p.gate_rank - rn0) >= max_r_chunk) ? max_r_chunk : (p.gate_rank - rn0);
                if (p.gate_a_is_nd != 0u) {
                    aic_mxfp8_gemm_tile_to_l0c<true, false>(
                        l0c0, x0_fp8, x0_sc, w_ga_gm, sw_ga,
                        rows_g, m_pad_full, rn0, rn_t, rn_t, p.gate_rank,
                        0u, p.H, p.H, true, l0c_busy, 0u, a_l2, w_l2);
                } else {
                    aic_mxfp8_gemm_tile_to_l0c<false, false>(
                        l0c0, x0_fp8, x0_sc, w_ga_gm, sw_ga,
                        rows_g, m_pad_full, rn0, rn_t, rn_t, p.gate_rank,
                        0u, p.H, p.H, true, l0c_busy, 0u, a_l2, w_l2);
                }
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    ws_ga_tmp_gm + rn0, l0c0,
                    static_cast<uint16_t>(rn_t), static_cast<uint16_t>(rows_g),
                    p.gate_rank, static_cast<uint16_t>(m_pad_full),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                l0c_busy = true;
            }
            if (l0c_busy) {
                pipe_wait<PIPE_FIX, PIPE_M>(0u);
                pipe_barrier(PIPE_ALL);
            }
            aic_run_gb_panel_m384(p, ws_ga_tmp_gm, sp.ws_gate, 0u, ph[1], rows_g, w_l2);
            pipe_barrier(PIPE_ALL);
        }
        aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
            p, x_qkv, x0_sc, ph[1], ph[2] - ph[1], rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
        if (!precom_mixed_all) {
            aic_publish_panel_to_aiv(0u, pc_fast);
        }

        // Panels pi = 1..Kp-1: QKV(0..qc_mid-1) || Fb(qc_mid) || Gb(31)
        for (uint32_t pi = 1u; pi < Kp; ++pi) {
            const uint32_t h0_i = ph[pi];
            const uint32_t pn_i = ph[pi + 1u] - h0_i;
            if (blk < qc_mid) {
                aic_run_qkv_panel_m192_to_gm<WeightND, WeightND>(
                    p, reinterpret_cast<__gm__ float*>(reg_b + r_off[pi]), x_qkv, x0_sc,
                    h0_i, pn_i, rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, 2u, pc_fast, false);
            } else if (blk == qc_mid) {
                aic_run_fb_panel_m384_mxfp8(p, ws_fa_tmp_gm, sp.ws_decay, h0_i, pn_i, rows_g, w_l2);
                pipe_barrier(PIPE_FIX);
            } else if constexpr (HasLowRankGate) {
                aic_run_gb_panel_m384(p, ws_ga_tmp_gm, sp.ws_gate, h0_i, pn_i, rows_g, w_l2);
                pipe_barrier(PIPE_FIX);
            }
            if (pi + 1u < Kp) {
                aic_preload_qkv_panel_m192_ki0<WeightND, WeightND>(
                    p, x_qkv, x0_sc, ph[pi + 1u], ph[pi + 2u] - ph[pi + 1u],
                    rows_g, m_pad_full, qc_mid, blk, a_l2, w_l2, false);
            }
            if (!precom_mixed_all) {
                aic_publish_panel_to_aiv(pi, pc_fast);
            }
        }
        if (precom_mixed_all) {
            global_sync_all(sync_epoch);
        }

        // O_proj: 1.0x W_o weight reads (1-pass when m_pad_full*o_nt*4 <= 256KB [up to B=48!], 2-subtile 112+112 for B=49..64!)
        const uint32_t total_o_nf_g = p.H / FRACTAL_W;
        const uint32_t o_f0_g = (total_o_nf_g * blk) / p.num_cores;
        const uint32_t o_f1_g = (total_o_nf_g * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0_g = o_f0_g * FRACTAL_W;
        const uint32_t o_nt_g = (o_f1_g - o_f0_g) * FRACTAL_W;
        const bool need_o_split2 =
            (static_cast<uint64_t>(m_pad_full) * static_cast<uint64_t>(o_nt_g) * sizeof(float)) > 262144ull;
        const uint32_t o_nt0 = need_o_split2
            ? (((o_nt_g / 2u) / FRACTAL_W) * FRACTAL_W)
            : o_nt_g;
        const uint32_t o_nt1 = o_nt_g - o_nt0;

        const uint32_t n_och = is_n96 ? 4u : 3u;
        uint32_t oh_off[5] = {0u, 0u, 0u, 0u, 0u};
        if (is_n96) {
            oh_off[0] = 0u; oh_off[1] = 32u; oh_off[2] = 64u; oh_off[3] = 80u; oh_off[4] = 96u;
        } else {
            oh_off[0] = 0u; oh_off[1] = 4u;  oh_off[2] = 8u;  oh_off[3] = 12u;
        }

        bool o_inited = false;
        for (uint32_t ci = 0u; ci < n_och; ++ci) {
            const uint32_t oh0 = oh_off[ci];
            const uint32_t opn = oh_off[ci + 1u] - oh0;
            if (o_nt0 > 0u) {
                aic_mxfp8_preload_w0_only<WeightND>(
                    w_o_fp8, w_o_sc, m_pad_full, o_n0_g, o_nt0, o_nt0, p.H,
                    oh0 * HEAD_DIM, opn * HEAD_DIM, wo_wk_full, p.w_o_k_offset, w_l2, false);
            }
            aic_wait_oproj_chunk_from_aiv(ci, pc_fast);
            aic_run_oproj_m192_seg<WeightND>(
                p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                o_n0_g, o_nt0, oh0, opn, o_inited, oa_l2, w_l2, yg_nz, 1u, false);
        }
        aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g, o_nt0);

        if (o_nt1 > 0u) {
            pipe_barrier(PIPE_ALL);
            bool o_inited1 = false;
            aic_run_oproj_m192_seg<WeightND>(
                p, l0c0, sp, w_o_fp8, w_o_sc, rows_g, m_pad_full,
                o_n0_g + o_nt0, o_nt1, 0u, p.N, o_inited1, oa_l2, w_l2, yg_nz, 0u, false);
            aic_finish_oproj_m192(p, out_g, l0c0, rows_g, m_pad_full, o_n0_g + o_nt0, o_nt1);
        }
    } else {
        if constexpr (WeightND) {
            vec::aiv_pack_x_fp8_nd2nz(ws_x_nz, get_x_fp8_ptr(p), rows_g, m_pad_full, p.H, aiv_id, num_aiv);
            aiv_publish_to_all_aic(sync_epoch);
        }
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        if (precom_mixed_all) {
            // Heterogeneous mixed-a: full 64-AIV bijection b-rotated precommit overlapped with AIC P0..P_{Kp-1}!
            vec::aiv_precommit_replay_g1(rub, p, 0u, p.N, aiv_id, num_aiv, true);
            global_sync_all(sync_epoch);
        } else if (has_replay_ge1) {
            // Uniform a >= 1: hide P0 Phase-R behind AIC P0 (same-AIV (h,b) ownership -> 0 cross-AIV barrier, L2-hot!)
            vec::aiv_precommit_replay_g1(rub, p, 0u, ph[1], aiv_id, num_aiv, false);
        }
        for (uint32_t pi = 0u; pi < Kp; ++pi) {
            const uint32_t h0_i = ph[pi];
            const uint32_t h1_i = ph[pi + 1u];
            const uint32_t pn_i = h1_i - h0_i;
            __gm__ const bf16* raw_i = reinterpret_cast<__gm__ const bf16*>(reg_b + r_off[pi]);
            if (!precom_mixed_all) {
                aiv_wait_panel_from_aic(pi, pc_fast);
            }
            const bool skip_r = precom_mixed_all || (has_replay_ge1 && (pi == 0u));
            aiv_run_rec_m192_seg<HasExtGate>(rub, p, sp, skip_r, h0_i, h1_i, aiv_id, num_aiv, raw_i, h0_i, pn_i, yg_nz);
            if (is_n96) {
                if (pi == 1u)      aiv_notify_oproj_chunk_to_aic(0u);
                else if (pi == 3u) aiv_notify_oproj_chunk_to_aic(1u);
                else if (pi == 4u) aiv_notify_oproj_chunk_to_aic(2u);
                else if (pi == 5u) aiv_notify_oproj_chunk_to_aic(3u);
            } else {
                aiv_notify_oproj_chunk_to_aic(pi);
            }
        }
    }
}

template <bool HasExtGate, bool WeightND = false, bool HasLowRankGate = false>
__global__ __mix__(1, 2) void mega_kda_stream_g1_dual_m_kernel(const MegaKdaParams p) {
    AscendC::InitSocState();
    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;

    uint32_t sub = 0u;
    if ASC_IS_AIV {
        sub = get_subblockid();
    }
    uint32_t sync_epoch = 0u;

    if ASC_IS_AIC {
        gm_dcache_invalidate_aic_dual_m(p);
#if MKDA_ENABLE_SEQ_GATHER
        if constexpr (HasLowRankGate) {
#if MKDA_ENABLE_TP
            tp_aic_invalidate_sym(p);
            const bool need_ring_inv = (p.tp_world_size > 1u) || (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr);
#else
            const bool need_ring_inv = (p.seq_gather_src != nullptr) || (p.seq_gather_dst != nullptr);
#endif
            if (need_ring_inv &&
                p.replayssm_enabled != 0u && p.replayssm_ring_indices != nullptr &&
                p.replayssm_ring_indices != p.ssm_state_indices) {
                const uint64_t ring_elem = ((p.idx_i64_mask & MKDA_I64_RING_IDX) != 0u) ? 8ull : 4ull;
                const uint64_t ring_n    = (p.ring_idx_len > p.B) ? static_cast<uint64_t>(p.ring_idx_len) : static_cast<uint64_t>(p.B);
                gm_dcache_invalidate_range(p.replayssm_ring_indices, ring_n * ring_elem);
                asc_sync();
            }
        }
#endif
        icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
    } else {
        gm_dcache_invalidate();
        icache_preload<8u>();
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
    }

    if (p.num_groups != 1u || p.m_tile_seqs == 0u) return;
    const bool uniform_2d = is_dense_uniform_2d(p);
#if MKDA_ENABLE_TP
    if constexpr (HasLowRankGate) {
        if (p.tp_world_size > 1u) {
            if ASC_IS_AIV {
                vec::aiv_tp_allgather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u);
            }
            global_sync_all(sync_epoch);
        } else if (p.seq_gather_src != nullptr) {
            if ASC_IS_AIV {
                vec::aiv_seq_gather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u, 0u, p.B);
            }
            global_sync_all(sync_epoch);
        }
    }
#elif MKDA_ENABLE_SEQ_GATHER
    if constexpr (HasLowRankGate) {
        if (p.seq_gather_src != nullptr) {
            if ASC_IS_AIV {
                vec::aiv_seq_gather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u, 0u, p.B);
            }
            global_sync_all(sync_epoch);
        }
    }
#endif
    run_head_panel_streamed_g1_dual_m<HasExtGate, WeightND, HasLowRankGate>(p, blk, sub, sync_epoch);
#if MKDA_ENABLE_TP
    if constexpr (HasLowRankGate) {
        if (p.tp_world_size > 1u) {
            global_sync_all(sync_epoch);
            if ASC_IS_AIV {
                vec::aiv_tp_reducescatter_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
            }
            return;
        }
    }
#endif
#if MKDA_ENABLE_SEQ_GATHER
    if constexpr (HasLowRankGate) {
        if (p.seq_gather_dst != nullptr) {
            global_sync_all(sync_epoch);
            if ASC_IS_AIV {
                vec::aiv_seq_gather_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
            }
            return;
        }
    }
#endif
    if (p.hidden_2d_rows != 0u && (!uniform_2d)) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_unpack_bsh_to_ragged_2d(p, blk * 2u + sub, p.num_cores * 2u);
        }
    }
}


#if CCE_MEGA_KDA_TU_ROLE != 1
// =============================================================================
// Dedicated 14-TU-Isolated Entrypoint: MegaKDA v6.3 M8-V44 B=16 MXFP8 ReplaySSM
//   - Lives exclusively in TU_ROLE==2 (mxfp8_lr_{nz,nd}_dm.o) as its own __global__ ELF!
//   - Zero I-cache / register impact on TU_ROLE==1 (B<=8 + SchB), B=32 dual_m, or BF16!
//   - AIC entry runs gm_dcache_invalidate_aic_dual_m(p) (64B line-guard on ssm_state_indices
//     & num_accepted_tokens -> 100% immune to in-place index mutation / Zero-DCCI hazard!).
// =============================================================================
template <bool WeightND>
__global__ __mix__(1, 2) void mega_kda_m8v44_b16_kernel(const MegaKdaParams p) {
    AscendC::InitSocState();
    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;
    if (p.B == 0u || p.S == 0u || p.N == 0u) return;

    uint32_t sub = 0u;
    if ASC_IS_AIV {
        sub = get_subblockid();
    }
    uint32_t sync_epoch = 0u;

    if ASC_IS_AIC {
        gm_dcache_invalidate_aic_dual_m(p);
        icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
    } else {
        gm_dcache_invalidate();
        icache_preload<8u>();
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
    }

    constexpr bool HasExtGate = false;
    const uint32_t b_cnt   = p.B;
    const uint32_t rows_g  = b_cnt * p.S;
    const uint32_t m_pad   = dev_ceil_align(rows_g, FRACTAL_W);
    const uint32_t num_aiv = p.num_cores * 2u;
    const uint32_t aiv_id  = blk * 2u + sub;
    SlotPtrs sp            = get_slot_ptrs(p, 0u);

    const uint64_t m8_raw_p_b = ((static_cast<uint64_t>(rows_g) * 3ull * 32ull * HEAD_DIM * 2ull + 511ull) & ~511ull);
    const uint64_t m8_kq_slot = static_cast<uint64_t>(b_cnt) * 32ull * cubeh0::KQ2_BYTES;
    const uint64_t m8_uw_slot = static_cast<uint64_t>(b_cnt) * 32ull * (2ull * p.S * HEAD_DIM * sizeof(float));
    const uint64_t m8_am_slot = static_cast<uint64_t>(b_cnt) * 32ull * 1024ull;

    constexpr uint32_t h1 = 32u;
    constexpr uint32_t h2 = 64u;
    constexpr uint32_t p0_n = 32u;
    constexpr uint32_t p1_n = 32u;
    constexpr uint32_t p2_n = 32u;
    constexpr uint32_t p0_bnf = p0_n * (HEAD_DIM / FRACTAL_W);  // 256
    constexpr uint32_t p1_bnf = p1_n * (HEAD_DIM / FRACTAL_W);  // 256
    constexpr uint32_t p2_bnf = p2_n * (HEAD_DIM / FRACTAL_W);  // 256
    constexpr uint32_t m8_max_pn = 32u;

    __gm__ uint8_t* m8_reg = reinterpret_cast<__gm__ uint8_t*>(sp.ws_k);
    // Reuse dead raw_p_buf[1] (m8_reg, 100% dead after M8V6_PREP(1) 64-AIV barrier!) for m_pad-aligned Dual-Engine YgNZ
    // when WeightND && rows_g != m_pad -> unlocks YgNZ across ALL B in [12..20] ND with 0 extra workspace & 0 extra barriers!
    const bool use_yg_fp8_nz_reuse = WeightND && (rows_g != m_pad) &&
        (static_cast<uint64_t>(m_pad) * p.P <= m8_raw_p_b);
    const bool use_yg_fp8_nz = WeightND && ((rows_g == m_pad) || use_yg_fp8_nz_reuse);
    if (use_yg_fp8_nz_reuse) {
        sp.ws_yg_fp8 = reinterpret_cast<__gm__ fp8*>(m8_reg);
    }
    __gm__ bf16* raw_p_buf[2] = {
        sp.ws_q,
        reinterpret_cast<__gm__ bf16*>(m8_reg)
    };
    __gm__ bf16*    m8_kq_base = reinterpret_cast<__gm__ bf16*>(m8_reg + m8_raw_p_b);
    __gm__ float*   m8_uw_base = reinterpret_cast<__gm__ float*>(m8_reg + m8_raw_p_b + 2ull * m8_kq_slot);
    __gm__ uint8_t* m8_am_base = m8_reg + m8_raw_p_b + 2ull * (m8_kq_slot + m8_uw_slot);
    __gm__ fp8*     m8_x_fp8_nz = WeightND
        ? reinterpret_cast<__gm__ fp8*>(m8_reg + m8_raw_p_b + 2ull * (m8_kq_slot + m8_uw_slot + m8_am_slot))
        : nullptr;
    const bool uniform_2d = is_dense_uniform_2d(p);
    const bool ragged_2d  = (p.hidden_2d_rows != 0u) && (!uniform_2d);
    if (ragged_2d) {
        if ASC_IS_AIV {
            vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv);
        }
        global_sync_all(sync_epoch);
    }
    const bool m8_use_x_nz = WeightND;
    const bool m8_need_quant = (!ragged_2d) && (p.hidden_is_prequant_fp8 == 0u);
    const bool m8_direct_nz = WeightND && m8_need_quant;
    const bool m8_need_pack = WeightND && (!m8_direct_nz);
    const bool m8_overlap_p0 = (m8_need_quant || m8_need_pack);
#if CCE_MEGA_KDA_TU_ROLE == 2
    const asc_load_l2_cache_mode ch0_h0_l2 = asc_load_l2_cache_mode::NOTALLOC_KEEP;
#else
    const asc_load_l2_cache_mode ch0_h0_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
#endif

    if ASC_IS_AIC {
        __gm__ const fp8*     x_fp8     = m8_use_x_nz ? m8_x_fp8_nz : get_x_fp8_ptr(p);
        __gm__ const uint8_t* x_sc      = get_x_scale_ptr(p);
        __gm__ const fp8*     w_qkv_fp8 = to_gm_ptr<const fp8>(p.w_qkv);
        __gm__ const uint8_t* w_qkv_sc  = to_gm_ptr<const uint8_t>(p.w_qkv_scale);
        __gm__ const fp8*     w_o_fp8   = to_gm_ptr<const fp8>(p.w_o);
        __gm__ const uint8_t* w_o_sc    = to_gm_ptr<const uint8_t>(p.w_o_scale);
        __gm__ bf16* out_g = get_out_ptr(p, uniform_2d);
        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
        const asc_load_l2_cache_mode a_l2  = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2  = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        const uint32_t w_qkv_total_n = 3u * p.P;
        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_n0 = ((total_o_nf * blk) / p.num_cores) * FRACTAL_W;
        const uint32_t o_nt = (((total_o_nf * (blk + 1u)) / p.num_cores) - ((total_o_nf * blk) / p.num_cores)) * FRACTAL_W;
        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;

        uint32_t p0_br = 0u, p0_lf0 = 0u, p0_nf = 0u;
        if (blk < 30u) {
            p0_br = blk / 10u;
            const uint32_t bi = blk - p0_br * 10u;
            p0_lf0 = (bi < 4u) ? (bi * 25u) : (100u + (bi - 4u) * 26u);
            p0_nf  = (bi < 4u) ? 25u : 26u;
        }
        if (m8_overlap_p0) {
            if (blk < 30u && p0_nf > 0u) {
                const uint32_t wn0 = p0_br * p.P + p0_lf0 * FRACTAL_W;
                const uint32_t nt = p0_nf * FRACTAL_W;
                aic_mxfp8_preload_w0_only<WeightND>(
                    w_qkv_fp8, w_qkv_sc, m_pad, wn0, nt, nt, w_qkv_total_n, 0u, p.H, p.H, 0u, w_l2);
            }
            aiv_publish_to_all_aic(sync_epoch);
        }

        #define M8V6_RUN_TILE_L0C(L0C_PTR, RAW_GM, H0, BNF, BR, LF0, NF, PRELOADED) do { \
            const uint32_t _nf = (NF); \
            if (_nf > 0u) { \
                const uint32_t _nt = _nf * FRACTAL_W; \
                const uint32_t _wn0 = (BR) * p.P + (H0) * HEAD_DIM + (LF0) * FRACTAL_W; \
                const uint32_t _dn0 = ((BR) * (BNF) + (LF0)) * FRACTAL_W; \
                const uint32_t _pcols = 3u * (BNF) * FRACTAL_W; \
                if constexpr (WeightND) { \
                    aic_mxfp8_gemm_tile_to_l0c<true, true>( \
                        (L0C_PTR), x_fp8, x_sc, w_qkv_fp8, w_qkv_sc, \
                        rows_g, m_pad, _wn0, _nt, _nt, w_qkv_total_n, \
                        0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, (PRELOADED) ? 1u : 0u); \
                } else { \
                    aic_mxfp8_gemm_tile_to_l0c<false, false>( \
                        (L0C_PTR), x_fp8, x_sc, w_qkv_fp8, w_qkv_sc, \
                        rows_g, m_pad, _wn0, _nt, _nt, w_qkv_total_n, \
                        0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, (PRELOADED) ? 1u : 0u); \
                } \
                pipe_sync<PIPE_M, PIPE_FIX>(0u); \
                asc_copy_l0c2gm( \
                    (RAW_GM) + _dn0, (L0C_PTR), \
                    static_cast<uint16_t>(_nt), static_cast<uint16_t>(rows_g), \
                    _pcols, static_cast<uint16_t>(m_pad), \
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, \
                    asc_unit_flag_mode::DISABLE, \
                    asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, \
                    false, true, false, false); \
            } \
        } while (0)
        #define M8V6_RUN_TILE(RAW_GM, H0, BNF, BR, LF0, NF, PRELOADED) \
            M8V6_RUN_TILE_L0C(l0c0, RAW_GM, H0, BNF, BR, LF0, NF, PRELOADED)

        #define M8V6_CH0(PIDX) do { \
            const uint32_t _p = (PIDX); \
            const uint32_t _h0 = _p * 32u; \
            const uint64_t _pp_off = static_cast<uint64_t>(b_cnt) * ((_p & 1u) * m8_max_pn); \
            cubeh0::CubeH0PanelArgs _ca{}; \
            _ca.h0_gm = to_gm_ptr<const bf16>(p.recurrent_state); \
            _ca.ws_kq_gm = m8_kq_base + _pp_off * cubeh0::KQ2_ELEMS; \
            _ca.ws_uw_gm = m8_uw_base + _pp_off * (2u * p.S * HEAD_DIM); \
            _ca.ssm_indices = p.ssm_state_indices; \
            _ca.B = b_cnt; _ca.c = 32u; _ca.h0_offset = _h0; \
            _ca.stride_slot_elems = static_cast<uint32_t>(p.stride_rec_slot); \
            _ca.out_cols = 2u * p.S; _ca.num_cores = p.num_cores; \
            _ca.ssm_idx_is_i64 = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u); \
            _ca.h0_l2_mode = ch0_h0_l2; \
            _ca.kq_l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM; \
            _ca.uw_l2_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM; \
            _ca.is_fp16 = (p.rec_state_is_bf16 == 2u); \
            aic_wait_m7_ch0_kq(_p); \
            aic_run_cubeh0_panel_split2_m8_dispatch(_ca, blk); \
            aic_publish_m7_ch0_uw(_p); \
        } while (0)

        // V69b P0: 30c QKV (12x25f+18x26f) || C30 Beta+Fa(SaveFaTmp)+Fb(P0) || C31 Ga(SaveGaTmp)+Gb(P0)
        __gm__ bf16* ws_fa_tmp_gm =
            reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_fa_tmp);
        __gm__ bf16* ws_ga_tmp_gm = get_ga_tmp_ptr(p);
        if (blk < 30u) {
            M8V6_RUN_TILE(raw_p_buf[0], 0u, p0_bnf, p0_br, p0_lf0, p0_nf, m8_overlap_p0);
        } else if (blk == 30u) {
            if constexpr (WeightND) {
                aic_run_fused_aux_tile_mxfp8<true, true, true, true>(
                    p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2, p0_n, ws_fa_tmp_gm);
            } else {
                aic_run_fused_aux_tile_mxfp8<false, true, true, false>(
                    p, x_fp8, x_sc, sp.ws_beta, sp.ws_decay, rows_g, m_pad, a_l2, w_l2, p0_n, ws_fa_tmp_gm);
            }
        } else {
            if constexpr (WeightND) {
                aic_run_lowrank_gate_tile_mxfp8<true, true>(
                    p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2, p0_n);
            } else {
                aic_run_lowrank_gate_tile_mxfp8<true, false>(
                    p, x_fp8, x_sc, sp.ws_gate, ws_ga_tmp_gm, rows_g, m_pad, a_l2, w_l2, p0_n);
            }
        }
        aic_publish_panel_zbaic(0u);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);

        // V69b P1: 30c QKV (P0+P1 in {50f,51f}) || C30 Fb(P1, L1 Fa)+12f Q || C31 Gb(P1, L1 Ga)+16f K
        if (blk < 30u) {
            const uint32_t pk = m8v69b_p1_pack(blk);
            M8V6_RUN_TILE(raw_p_buf[1], h1, p1_bnf, pk >> 14, (pk >> 6) & 255u, pk & 63u, false);
        } else if (blk == 30u) {
            if (p.fb_is_nd != 0u) {
                aic_run_fb_128_impl<true, true>(p, nullptr, sp.ws_decay, h1, p1_n, rows_g, m_pad, 0u, 1u, w_l2);
            } else {
                aic_run_fb_128_impl<false, true>(p, nullptr, sp.ws_decay, h1, p1_n, rows_g, m_pad, 0u, 1u, w_l2);
            }
            M8V6_RUN_TILE(raw_p_buf[1], h1, p1_bnf, 0u, 244u, 12u, false);
        } else {
            if (p.gate_b_is_nd != 0u) {
                aic_run_lowrank_gb_128_impl<true, true>(p, nullptr, sp.ws_gate, h1, p1_n, rows_g, m_pad, 0u, 1u, w_l2);
            } else {
                aic_run_lowrank_gb_128_impl<false, true>(p, nullptr, sp.ws_gate, h1, p1_n, rows_g, m_pad, 0u, 1u, w_l2);
            }
            M8V6_RUN_TILE(raw_p_buf[1], h1, p1_bnf, 1u, 244u, 12u, false);
        }
        aic_publish_panel_zbaic(1u);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);

        // CH0(0): waits Prep(0) -> raw_p_buf[0] is now 100% free for P2 reuse!
        M8V6_CH0(0u);

        // V69b P2: Non-blocking upper-L0C 1h Fb+Gb on all 32 cores + ZERO-26f-in-P2 LUT (22x74f + 8x75f!)
        //   C30 = 24f Q; C31 = 12f K(l0c0) + 12f V(l0c1, formally race-free dual-L0C FixPipe/MMAD overlap!)
        if (p.fb_is_nd != 0u) {
            if (p.gate_b_is_nd != 0u) {
                aic_run_fb_gb_1h_pair<true, true>(p, ws_fa_tmp_gm, ws_ga_tmp_gm, sp.ws_decay, sp.ws_gate, h2 + blk, rows_g, m_pad, w_l2);
            } else {
                aic_run_fb_gb_1h_pair<true, false>(p, ws_fa_tmp_gm, ws_ga_tmp_gm, sp.ws_decay, sp.ws_gate, h2 + blk, rows_g, m_pad, w_l2);
            }
        } else {
            if (p.gate_b_is_nd != 0u) {
                aic_run_fb_gb_1h_pair<false, true>(p, ws_fa_tmp_gm, ws_ga_tmp_gm, sp.ws_decay, sp.ws_gate, h2 + blk, rows_g, m_pad, w_l2);
            } else {
                aic_run_fb_gb_1h_pair<false, false>(p, ws_fa_tmp_gm, ws_ga_tmp_gm, sp.ws_decay, sp.ws_gate, h2 + blk, rows_g, m_pad, w_l2);
            }
        }
        if (blk < 30u) {
            const uint32_t pk = m8v69b_p2_pack(blk);
            M8V6_RUN_TILE(raw_p_buf[0], h2, p2_bnf, pk >> 14, (pk >> 6) & 255u, pk & 63u, false);
        } else if (blk == 30u) {
            M8V6_RUN_TILE(raw_p_buf[0], h2, p2_bnf, 0u, 232u, 24u, false);
        } else {
            __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
            constexpr uint32_t _nt10 = 10u * FRACTAL_W;
            const uint32_t _wn0_k = 1u * p.P + h2 * HEAD_DIM + 246u * FRACTAL_W;
            const uint32_t _dn0_k = (1u * p2_bnf + 246u) * FRACTAL_W;
            if constexpr (WeightND) {
                aic_mxfp8_gemm_tile_to_l0c<true, true>(
                    l0c0, x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                    rows_g, m_pad, _wn0_k, _nt10, _nt10, w_qkv_total_n,
                    0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, 0u);
            } else {
                aic_mxfp8_gemm_tile_to_l0c<false, false>(
                    l0c0, x_fp8, x_sc, w_qkv_fp8, w_qkv_sc,
                    rows_g, m_pad, _wn0_k, _nt10, _nt10, w_qkv_total_n,
                    0u, p.H, p.H, true, false, 0u, a_l2, w_l2, 0u, 0u, 0u);
            }
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw_p_buf[0] + _dn0_k, l0c0,
                static_cast<uint16_t>(_nt10), static_cast<uint16_t>(rows_g),
                3u * p2_bnf * FRACTAL_W, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            M8V6_RUN_TILE_L0C(l0c1, raw_p_buf[0], h2, p2_bnf, 2u, 246u, 10u, false);
        }
        #undef M8V6_RUN_TILE
        #undef M8V6_RUN_TILE_L0C
        aic_publish_panel_zbaic(2u);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);

        // CH0(1) -> 5-Track O0(P0) [l0c0 0..84KB] -> CH0(2) [L0C 128KB] -> StreamO(P1+P2) -> FixPipe!
        M8V6_CH0(1u);

        constexpr uint32_t m8_c1k = h1 * HEAD_DIM;
        constexpr uint32_t m8_c2k = h2 * HEAD_DIM;
        if (o_nt > 0u) {
            if (use_yg_fp8_nz) {
                aic_mxfp8_oproj_slice_zbaic_to_l0c<WeightND, true>(
                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                    rows_g, m_pad, o_n0, o_nt, p.H, m8_c1k, wo_wk_full, p.w_o_k_offset,
                    m8_c1k, m8_c1k, 0u, 0u, true, true,
                    true, true, oa_l2, w_l2, false, p.P, 0u, true, 0, true);
            } else {
                aic_mxfp8_oproj_slice_zbaic_to_l0c<WeightND, false>(
                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                    rows_g, m_pad, o_n0, o_nt, p.H, m8_c1k, wo_wk_full, p.w_o_k_offset,
                    m8_c1k, m8_c1k, 0u, 0u, true, true,
                    true, true, oa_l2, w_l2, false, p.P, 0u, true, 0, true);
            }
        } else {
            aic_wait_oproj_chunk_zbaic(0u);
        }

        // V69b CH0(2): Preload ALL 6 H_0 slots (384 KB = 75% of CH0(2)) onto PIPE_MTE2 BEFORE sleeping in wK2!
        {
            cubeh0::CubeH0PanelArgs _ca{};
            _ca.h0_gm = to_gm_ptr<const bf16>(p.recurrent_state);
            _ca.ws_kq_gm = m8_kq_base;
            _ca.ws_uw_gm = m8_uw_base;
            _ca.ssm_indices = p.ssm_state_indices;
            _ca.B = b_cnt; _ca.c = 32u; _ca.h0_offset = h2;
            _ca.stride_slot_elems = static_cast<uint32_t>(p.stride_rec_slot);
            _ca.out_cols = 2u * p.S; _ca.num_cores = p.num_cores;
            _ca.ssm_idx_is_i64 = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u);
            _ca.h0_l2_mode = ch0_h0_l2;
            _ca.kq_l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            _ca.uw_l2_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
            _ca.is_fp16 = (p.rec_state_is_bf16 == 2u);
            aic_run_cubeh0_panel_split2_m8_preh0_dispatch(_ca, blk, 3u + 2u);
            aic_publish_m7_ch0_uw(2u);
        }
        #undef M8V6_CH0

        const uint32_t rem_k_len = p.P - m8_c1k;
        const uint32_t c2_rel_k  = m8_c2k - m8_c1k;
        if (o_nt > 0u) {
            if (use_yg_fp8_nz) {
                aic_mxfp8_oproj_slice_zbaic_to_l0c<WeightND, true>(
                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                    rows_g, m_pad, o_n0, o_nt, p.H, rem_k_len, wo_wk_full, p.w_o_k_offset + m8_c1k,
                    c2_rel_k, rem_k_len, 2u, 2u, true, true,
                    false, true, oa_l2, w_l2, false, p.P, m8_c1k, false, 1, true);
            } else {
                aic_mxfp8_oproj_slice_zbaic_to_l0c<WeightND, false>(
                    l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
                    rows_g, m_pad, o_n0, o_nt, p.H, rem_k_len, wo_wk_full, p.w_o_k_offset + m8_c1k,
                    c2_rel_k, rem_k_len, 2u, 2u, true, true,
                    false, true, oa_l2, w_l2, false, p.P, m8_c1k, false, 1, true);
            }
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                out_g + o_n0, l0c0,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
                p.H, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_barrier(PIPE_FIX);
        } else {
            aic_wait_oproj_chunk_zbaic(1u);
            aic_wait_oproj_chunk_zbaic(2u);
        }
    } else {
        if (m8_overlap_p0) {
            if (m8_direct_nz) {
                vec::aiv_prepare_hidden_mxfp8<true>(p, aiv_id, num_aiv, m8_x_fp8_nz, m_pad, uniform_2d);
            } else if (m8_need_pack) {
                vec::aiv_pack_x_fp8_nd2nz(m8_x_fp8_nz, get_x_fp8_ptr(p), rows_g, m_pad, p.H, aiv_id, num_aiv);
            } else if (m8_need_quant) {
                vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv, nullptr, 0u, uniform_2d);
            }
            aiv_publish_to_all_aic(sync_epoch);
        }
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
#if CCE_MEGA_KDA_TU_ROLE == 2
        #define M8V6_PREP(PIDX, RING_NA) do { \
            const uint32_t _p = (PIDX); \
            aiv_wait_panel_zbaic(_p); \
            const uint32_t _h0 = _p * 32u; \
            const uint64_t _pp_off = static_cast<uint64_t>(b_cnt) * ((_p & 1u) * m8_max_pn); \
            __gm__ const bf16* _raw = raw_p_buf[_p & 1u]; \
            __gm__ bf16* _kq_p = m8_kq_base + _pp_off * cubeh0::KQ2_ELEMS; \
            __gm__ uint8_t* _am_p = m8_am_base + _pp_off * 1024ull; \
            vec::aiv_run_cubeh0_stage_a_split2_fused<HasExtGate, false>( \
                rub, p, sp.ws_decay, sp.ws_beta, _raw, sp.ws_v, _kq_p, _am_p, b_cnt, _h0, 32u, aiv_id, num_aiv, 0u, 0u, (RING_NA)); \
            aiv_notify_m7_ch0_kq(_p); \
        } while (0)
#else
        #define M8V6_PREP(PIDX, RING_NA) do { \
            const uint32_t _p = (PIDX); \
            (void)(RING_NA); \
            aiv_wait_panel_zbaic(_p); \
            const uint32_t _h0 = _p * 32u; \
            const uint64_t _pp_off = static_cast<uint64_t>(b_cnt) * ((_p & 1u) * m8_max_pn); \
            __gm__ const bf16* _raw = raw_p_buf[_p & 1u]; \
            __gm__ bf16* _kq_p = m8_kq_base + _pp_off * cubeh0::KQ2_ELEMS; \
            __gm__ uint8_t* _am_p = m8_am_base + _pp_off * 1024ull; \
            vec::aiv_run_cubeh0_stage_a_split2_fused<HasExtGate, false>( \
                rub, p, sp.ws_decay, sp.ws_beta, _raw, sp.ws_v, _kq_p, _am_p, b_cnt, _h0, 32u, aiv_id, num_aiv); \
            aiv_notify_m7_ch0_kq(_p); \
        } while (0)
#endif
        #define M8V6_SOLV(PIDX) do { \
            const uint32_t _p = (PIDX); \
            aiv_wait_m7_ch0_uw(_p); \
            const uint32_t _h0 = _p * 32u; \
            const uint64_t _pp_off = static_cast<uint64_t>(b_cnt) * ((_p & 1u) * m8_max_pn); \
            __gm__ const float* _uw_p = m8_uw_base + _pp_off * (2u * p.S * HEAD_DIM); \
            __gm__ const uint8_t* _am_p = m8_am_base + _pp_off * 1024ull; \
            if (use_yg_fp8_nz) { \
                vec::aiv_run_v17_stage_cd_replay<HasExtGate, true, true>( \
                    rub, p, sp.ws_gate, sp.ws_v, _uw_p, _am_p, sp.ws_yg_fp8, sp.ws_yg_scale, b_cnt, _h0, 32u, aiv_id, num_aiv); \
            } else { \
                vec::aiv_run_v17_stage_cd_replay<HasExtGate, false, true>( \
                    rub, p, sp.ws_gate, sp.ws_v, _uw_p, _am_p, sp.ws_yg_fp8, sp.ws_yg_scale, b_cnt, _h0, 32u, aiv_id, num_aiv); \
            } \
        } while (0)
        // PreCommit Split-Hide: PC(0..h_split) hidden behind P0, PC(h_split..96) behind P1!
        // On 18-TU B=16 NZ (DM_SCOPE==1 && WEIGHT_ND==0), 56+40 (14+10 items/AIV) fills the P0 window
        // and cuts PC2 by -17% so PREP(1)/SOLV(0) never stall AIC on Cold-HBM a5/a6 (-2.88 us on NZ a6).
        const bool did_precom_all = vec::aiv_has_replay_acc_ge(p, 1u);
#if CCE_MEGA_KDA_TU_ROLE == 2
        const bool m8_ring_na = false;
#else
        const bool m8_ring_na = (!WeightND) && did_precom_all;
#endif
#if CCE_MEGA_KDA_TU_ROLE == 2 && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 1) && (CCE_MEGA_KDA_WEIGHT_ND == 0)
        const uint32_t m8_pc_split = (56u < p.N) ? 56u : p.N;
        if (did_precom_all) {
            vec::aiv_precommit_replay_b16_seqmajor(rub, p, 0u, m8_pc_split, aiv_id, num_aiv);
        }
        M8V6_PREP(0u, m8_ring_na);
        if (did_precom_all && m8_pc_split < p.N) {
            vec::aiv_precommit_replay_b16_seqmajor(rub, p, m8_pc_split, p.N, aiv_id, num_aiv);
        }
#else
        if (did_precom_all) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            vec::aiv_precommit_replay_b16_seqmajor(rub, p, 0u, 48u, aiv_id, num_aiv);
#else
            vec::aiv_precommit_replay_g1(rub, p, 0u, 48u, aiv_id, num_aiv);
#endif
        }
        M8V6_PREP(0u, m8_ring_na);
        if (did_precom_all) {
#if CCE_MEGA_KDA_TU_ROLE == 2
            vec::aiv_precommit_replay_b16_seqmajor(rub, p, 48u, p.N, aiv_id, num_aiv);
#else
            vec::aiv_precommit_replay_g1(rub, p, 48u, p.N, aiv_id, num_aiv);
#endif
        }
#endif
        M8V6_PREP(1u, m8_ring_na);
        M8V6_SOLV(0u); aiv_notify_oproj_chunk_zbaic(0u);
        M8V6_PREP(2u, m8_ring_na);
        M8V6_SOLV(1u); aiv_notify_oproj_chunk_zbaic(1u);
        M8V6_SOLV(2u); aiv_notify_oproj_chunk_zbaic(2u);
        #undef M8V6_PREP
        #undef M8V6_SOLV
    }
    if (ragged_2d) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_unpack_bsh_to_ragged_2d(p, aiv_id, num_aiv);
        }
    }
}
#endif  // CCE_MEGA_KDA_TU_ROLE != 1

#if CCE_MEGA_KDA_TU_ROLE != 1
__aicore__ inline __gm__ const void* n12_adv_idx(
    __gm__ const void* ptr, uint32_t elem_off, uint32_t idx_i64_mask, uint32_t mask_bit
) {
    if (ptr == nullptr) return nullptr;
    const uint64_t esz = ((idx_i64_mask & mask_bit) != 0u) ? 8ull : 4ull;
    return reinterpret_cast<__gm__ const uint8_t*>(ptr) + static_cast<uint64_t>(elem_off) * esz;
}

__aicore__ inline uint32_t n12_sat_sub(uint32_t len, uint32_t off) {
    return (len > off) ? (len - off) : 0u;
}

__aicore__ inline MegaKdaParams slice_n12_group_params(
    const MegaKdaParams& p,
    uint32_t b0,
    uint32_t bc,
    bool uniform_2d
) {
    MegaKdaParams gp = p;
    gp.B          = bc;
    gp.group_b    = bc;
    gp.group_rows = bc * p.S;
    gp.num_groups = 1u;
    gp.num_slots  = 1u;
    const uint64_t row0 = static_cast<uint64_t>(b0) * p.S;

    gp.hidden       = reinterpret_cast<__gm__ const uint8_t*>(get_x_fp8_ptr(p)) + row0 * p.H;
    gp.hidden_scale = reinterpret_cast<__gm__ const uint8_t*>(get_x_scale_ptr(p)) + row0 * (p.H >> 5);
    gp.output       = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, uniform_2d)) + row0 * p.H;
    gp.hidden_2d_rows         = 0u;
    gp.hidden_is_prequant_fp8 = 1u;
    if (p.ext_output_gate != nullptr) {
        gp.ext_output_gate = to_gm_ptr<const bf16>(p.ext_output_gate) + row0 * p.stride_ext_gate_row;
    }

    const uint32_t im = p.idx_i64_mask;
    gp.conv_state_indices       = n12_adv_idx(p.conv_state_indices, b0, im, MKDA_I64_CONV_IDX);
    gp.conv_idx_len             = n12_sat_sub(p.conv_idx_len, b0);
    const uint32_t ssm_off      = ((p.replayssm_enabled != 0u) || (p.rec_state_is_5d != 0u))
                                      ? b0 : static_cast<uint32_t>(row0);
    gp.ssm_state_indices        = n12_adv_idx(p.ssm_state_indices, ssm_off, im, MKDA_I64_SSM_IDX);
    gp.ssm_idx_len              = n12_sat_sub(p.ssm_idx_len, ssm_off);
    gp.initial_state_indices    = n12_adv_idx(p.initial_state_indices, b0, im, MKDA_I64_INIT_IDX);
    gp.init_idx_len             = n12_sat_sub(p.init_idx_len, b0);
    gp.replayssm_ring_indices   = n12_adv_idx(p.replayssm_ring_indices, b0, im, MKDA_I64_RING_IDX);
    gp.ring_idx_len             = n12_sat_sub(p.ring_idx_len, b0);
    gp.replayssm_track_indices  = n12_adv_idx(p.replayssm_track_indices, b0, im, MKDA_I64_TRACK_IDX);
    gp.replayssm_steps_to_track = n12_adv_idx(p.replayssm_steps_to_track, b0, im, MKDA_I64_TRACK_STEP);
    gp.track_idx_len            = n12_sat_sub(p.track_idx_len, b0);
    gp.num_accepted_tokens      = n12_adv_idx(p.num_accepted_tokens, b0, im, MKDA_I64_NUM_ACC);
    gp.num_acc_len              = n12_sat_sub(p.num_acc_len, b0);
    gp.conv_num_accepted_tokens = n12_adv_idx(p.conv_num_accepted_tokens, b0, im, MKDA_I64_CONV_ACC);
    gp.conv_acc_len             = n12_sat_sub(p.conv_acc_len, b0);
#if MKDA_ENABLE_TP
    if (uniform_2d && (p.seq_gather_src == nullptr) && (p.tp_world_size <= 1u)) {
#elif MKDA_ENABLE_SEQ_GATHER
    if (uniform_2d && (p.seq_gather_src == nullptr)) {
#else
    if (uniform_2d) {
#endif
        gp.query_start_loc   = nullptr;
        gp.query_start_loc_b = 0u;
    } else if (p.query_start_loc != nullptr) {
        gp.query_start_loc   = n12_adv_idx(p.query_start_loc, b0, im, MKDA_I64_QSTART_LOC);
        gp.query_start_loc_b = n12_sat_sub(p.query_start_loc_b, b0);
    }
    return gp;
}

__aicore__ inline void n12_split_dual_m(uint32_t hr, uint32_t& mv0, uint32_t& mp0, uint32_t& mv1, uint32_t& mp1) {
    mv0 = (hr >= 32u) ? dev_ceil_align(hr / 2u, FRACTAL_W) : (hr / 2u);
    if (mv0 >= hr) mv0 = hr - 1u;
    mv1 = hr - mv0;
    mp0 = dev_ceil_align(mv0, FRACTAL_W);
    mp1 = dev_ceil_align(mv1, FRACTAL_W);
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_n12_qkv_pair_m384(
    const MegaKdaParams& gp,
    __gm__ const fp8* x_fp8,
    __gm__ const uint8_t* x_sc,
    __gm__ const fp8* w_qkv,
    __gm__ const uint8_t* sw_qkv,
    __gm__ bf16* raw_qkv_bf16,
    __cc__ float* l0c0,
    __cc__ float* l0c1,
    uint32_t r_base,
    uint32_t hr,
    uint32_t c_idx,
    uint32_t c_tot,
    asc_load_l2_cache_mode a_l2,
    asc_load_l2_cache_mode w_l2
) {
    const uint32_t total_qkv_n   = 3u * gp.P;
    const uint32_t total_nf      = total_qkv_n / FRACTAL_W;
    const uint32_t w_qkv_total_n = 3u * gp.qkv_n_total * HEAD_DIM;
    const bool qkv_sliced        = (gp.qkv_n_total != gp.N) || (gp.qkv_head_offset != 0u);
    const uint32_t br_nf         = gp.P / FRACTAL_W;
    const uint32_t nf0 = (total_nf * c_idx) / c_tot;
    const uint32_t nf1 = (total_nf * (c_idx + 1u)) / c_tot;
    const uint32_t nf_mine = nf1 - nf0;
    if (nf_mine == 0u) return;
    const uint32_t m_pad_full = dev_ceil_align(hr, FRACTAL_W);
    if (!qkv_sliced && m_pad_full <= 192u) {
        // Single-Call Full-M (M <= 192): fits 21 fracs (336 cols) in 256 KB L0C -> 1 single K-walk over K=7168 (reads X ONCE!)
        const uint32_t max_nf_l0c = static_cast<uint32_t>(262144ull / (static_cast<uint64_t>(m_pad_full) * FRACTAL_W * 4ull));
        const uint32_t max_nf = (max_nf_l0c > 24u) ? 24u : max_nf_l0c;
        const uint32_t n_chunks = dev_ceil_div(nf_mine, max_nf);
        bool l0c_busy = false;
        for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
            const uint32_t cf0 = nf0 + (nf_mine * ci) / n_chunks;
            const uint32_t cf1 = nf0 + (nf_mine * (ci + 1u)) / n_chunks;
            const uint32_t nt = (cf1 - cf0) * FRACTAL_W;
            if (nt == 0u) continue;
            const uint32_t wn0 = cf0 * FRACTAL_W;
            aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                l0c0,
                x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                x_sc + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                w_qkv, sw_qkv,
                hr, m_pad_full, wn0, nt, nt, w_qkv_total_n,
                0u, gp.H, gp.H, true, l0c_busy, 0u, a_l2, w_l2);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw_qkv_bf16 + static_cast<uint64_t>(r_base) * total_qkv_n + wn0, l0c0,
                static_cast<uint16_t>(nt), static_cast<uint16_t>(hr),
                total_qkv_n, static_cast<uint16_t>(m_pad_full),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
            l0c_busy = true;
        }
        if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
        pipe_barrier(PIPE_FIX);
        return;
    }
    uint32_t mv0, mp0, mv1, mp1;
    n12_split_dual_m(hr, mv0, mp0, mv1, mp1);
    const uint32_t r0 = r_base;
    const uint32_t r1 = r_base + mv0;
    const uint32_t n_chunks = dev_ceil_div(nf_mine, 16u);
    bool l0c_busy = false;
    for (uint32_t ci = 0u; ci < n_chunks; ++ci) {
        const uint32_t cf0 = nf0 + (nf_mine * ci) / n_chunks;
        const uint32_t cf1 = nf0 + (nf_mine * (ci + 1u)) / n_chunks;
        uint32_t sub_cf0 = cf0;
        while (sub_cf0 < cf1) {
            uint32_t sub_cf1 = cf1;
            uint32_t w_n0 = sub_cf0 * FRACTAL_W;
            const uint32_t local_n0 = sub_cf0 * FRACTAL_W;
            if (qkv_sliced) {
                const uint32_t br = sub_cf0 / br_nf;
                const uint32_t br_end = (br + 1u) * br_nf;
                if (sub_cf1 > br_end) sub_cf1 = br_end;
                w_n0 = (br * gp.qkv_n_total + gp.qkv_head_offset) * HEAD_DIM + (sub_cf0 - br * br_nf) * FRACTAL_W;
            }
            const uint32_t nt = (sub_cf1 - sub_cf0) * FRACTAL_W;
            sub_cf0 = sub_cf1;
            if (nt == 0u) continue;
            aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
                l0c0, l0c1,
                x_fp8 + static_cast<uint64_t>(r0) * gp.H, x_sc + static_cast<uint64_t>(r0) * (gp.H >> 5),
                x_fp8 + static_cast<uint64_t>(r1) * gp.H, x_sc + static_cast<uint64_t>(r1) * (gp.H >> 5),
                w_qkv, sw_qkv,
                mv0, mp0, mv1, mp1,
                w_n0, nt, w_qkv_total_n,
                0u, gp.H, gp.H, true, l0c_busy, 0u, a_l2, w_l2, 0u, 0u, 0u, false, false, 4u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw_qkv_bf16 + static_cast<uint64_t>(r0) * total_qkv_n + local_n0, l0c0,
                static_cast<uint16_t>(nt), static_cast<uint16_t>(mv0),
                total_qkv_n, static_cast<uint16_t>(mp0),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2gm(
                raw_qkv_bf16 + static_cast<uint64_t>(r1) * total_qkv_n + local_n0, l0c1,
                static_cast<uint16_t>(nt), static_cast<uint16_t>(mv1),
                total_qkv_n, static_cast<uint16_t>(mp1),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
            l0c_busy = true;
        }
    }
    if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
    pipe_barrier(PIPE_FIX);
}

template <bool WeightND, bool HasLowRankGate>
static __aicore__ __attribute__((noinline)) void aic_run_n12_qkv_aux_m384(
    const MegaKdaParams& gp,
    const SlotPtrs& sp,
    __gm__ bf16* raw_qkv_bf16,
    uint32_t blk,
    bool allow_fused_aux = false,
    bool allow_bal32 = false,
    bool evict_w_l2 = false,
    bool defer_l0c_drain = false,
    bool wait_prev_l0c = false
#if MKDA_ENABLE_TP && (CCE_MEGA_KDA_TU_ROLE == 2)
    , bool w0_sb_preloaded = false
    , bool aux_prewarmed = false
    , uint32_t k_wait_iter = 0u
    , uint32_t k_wait_fid = 7u
#endif
) {
#if CCE_MEGA_KDA_TU_ROLE != 2
    (void)defer_l0c_drain;
    (void)wait_prev_l0c;
#endif
    const uint32_t rows_g = gp.group_rows;
    if (rows_g == 0u) return;
    __gm__ const fp8*     x_fp8   = to_gm_ptr<const fp8>(gp.hidden);
    __gm__ const uint8_t* x_sc    = to_gm_ptr<const uint8_t>(gp.hidden_scale);
    __gm__ const fp8*     w_qkv   = to_gm_ptr<const fp8>(gp.w_qkv);
    __gm__ const uint8_t* sw_qkv  = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
    __gm__ bf16* ws_fa_tmp_gm = reinterpret_cast<__gm__ bf16*>(to_gm_ptr<uint8_t>(gp.workspace) + gp.ws_off_fa_tmp);
    __gm__ bf16* ws_ga_tmp_gm = HasLowRankGate ? get_ga_tmp_ptr(gp) : nullptr;
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);

    const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2 =
        evict_w_l2 ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : select_weight_l2_mode<WeightND, true>(gp);
    const uint32_t total_qkv_n   = 3u * gp.P;
    const uint32_t total_nf      = total_qkv_n / FRACTAL_W;
    const uint32_t w_qkv_total_n = 3u * gp.qkv_n_total * HEAD_DIM;
    const bool qkv_sliced        = (gp.qkv_n_total != gp.N) || (gp.qkv_head_offset != 0u);
    const uint32_t br_nf         = gp.P / FRACTAL_W;

    if (rows_g == 1u) {
        const uint32_t mp0 = FRACTAL_W;
        const uint32_t p0_qc = HasLowRankGate ? 29u : 30u;
        if (blk < p0_qc) {
            const uint32_t nf0 = (total_nf * blk) / p0_qc;
            const uint32_t nf1 = (total_nf * (blk + 1u)) / p0_qc;
            uint32_t sub_cf0 = nf0;
            bool l0c_busy = false;
            while (sub_cf0 < nf1) {
                uint32_t sub_cf1 = nf1;
                if (sub_cf1 - sub_cf0 > 16u) sub_cf1 = sub_cf0 + 16u;
                uint32_t w_n0 = sub_cf0 * FRACTAL_W;
                const uint32_t local_n0 = sub_cf0 * FRACTAL_W;
                if (qkv_sliced) {
                    const uint32_t br = sub_cf0 / br_nf;
                    const uint32_t br_end = (br + 1u) * br_nf;
                    if (sub_cf1 > br_end) sub_cf1 = br_end;
                    w_n0 = (br * gp.qkv_n_total + gp.qkv_head_offset) * HEAD_DIM + (sub_cf0 - br * br_nf) * FRACTAL_W;
                }
                const uint32_t nt = (sub_cf1 - sub_cf0) * FRACTAL_W;
                sub_cf0 = sub_cf1;
                if (nt == 0u) continue;
                aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                    l0c0, x_fp8, x_sc, w_qkv, sw_qkv,
                    1u, mp0, w_n0, nt, nt, w_qkv_total_n, 0u, gp.H, gp.H, true, l0c_busy, 0u, a_l2, w_l2);
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    raw_qkv_bf16 + local_n0, l0c0, static_cast<uint16_t>(nt), 1u, total_qkv_n, static_cast<uint16_t>(mp0),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
                pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                l0c_busy = true;
            }
            if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_FIX);
        } else if (blk == p0_qc) {
            aic_run_beta_only_mxfp8<WeightND, false>(gp, x_fp8, x_sc, sp.ws_beta, 1u, mp0, a_l2, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if (blk == p0_qc + 1u) {
            aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                l0c0, x_fp8, x_sc, to_gm_ptr<const fp8>(gp.w_fa), to_gm_ptr<const uint8_t>(gp.w_fa_scale),
                1u, mp0, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, gp.H, gp.H, true, false, 0u, a_l2, w_l2);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                ws_fa_tmp_gm, l0c0, HEAD_DIM, 1u, HEAD_DIM, static_cast<uint16_t>(mp0),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
            pipe_barrier(PIPE_ALL);
            aic_run_fb_panel_m384_mxfp8(gp, ws_fa_tmp_gm, sp.ws_decay, 0u, gp.N, 1u, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if constexpr (HasLowRankGate) {
            __gm__ const fp8* w_ga_gm = to_gm_ptr<const fp8>(gp.w_gate_a);
            __gm__ const uint8_t* sw_ga = to_gm_ptr<const uint8_t>(gp.w_gate_a_scale);
            const uint32_t r_chunks = dev_ceil_div(gp.gate_rank, 256u);
            bool l0c_busy = false;
            for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
                const uint32_t rn0 = ci * 256u;
                const uint32_t rn_t = ((gp.gate_rank - rn0) >= 256u) ? 256u : (gp.gate_rank - rn0);
                if (gp.gate_a_is_nd != 0u) {
                    aic_mxfp8_gemm_tile_to_l0c<true, false>(
                        l0c0, x_fp8, x_sc, w_ga_gm, sw_ga, 1u, mp0, rn0, rn_t, rn_t, gp.gate_rank,
                        0u, gp.H, gp.H, true, l0c_busy, 0u, a_l2, w_l2);
                } else {
                    aic_mxfp8_gemm_tile_to_l0c<false, false>(
                        l0c0, x_fp8, x_sc, w_ga_gm, sw_ga, 1u, mp0, rn0, rn_t, rn_t, gp.gate_rank,
                        0u, gp.H, gp.H, true, l0c_busy, 0u, a_l2, w_l2);
                }
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    ws_ga_tmp_gm + rn0, l0c0, static_cast<uint16_t>(rn_t), 1u, gp.gate_rank, static_cast<uint16_t>(mp0),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
                pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                l0c_busy = true;
            }
            if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_ALL);
            aic_run_gb_panel_m384(gp, ws_ga_tmp_gm, sp.ws_gate, 0u, gp.N, 1u, w_l2);
            pipe_barrier(PIPE_ALL);
        }
        return;
    }

    const bool two_pairs = (rows_g > 256u);
    const uint32_t h0_rows = two_pairs ? dev_ceil_align((rows_g + 1u) / 2u, FRACTAL_W) : rows_g;
    const uint32_t h1_rows = two_pairs ? (rows_g - h0_rows) : 0u;

    if (two_pairs) {
        // 28 QKV cores (14 per M-pair) || 2 Beta+Fa+Fb cores (28,29) || 2 Ga+Gb cores (30,31)
        const uint32_t p0_qc = HasLowRankGate ? 28u : 30u;
#if CCE_MEGA_KDA_TU_ROLE == 2
        // Wave-D1: 29c Dual-M (192+192, 27x10f + 2x9f = 288f, 1x W_qkv!) || 3c Triple-Fused Aux (M=128 each = 384 exact!)
        const bool d1_29_3 = allow_bal32 && allow_fused_aux && HasLowRankGate && (!qkv_sliced) && (gp.num_cores == 32u) &&
                             (total_nf == 288u) && (h0_rows == 192u) && (h1_rows == 192u) &&
                             ((gp.H & 511u) == 0u) && (gp.H >= 512u) && (gp.H <= 8192u) &&
                             (gp.N_pad <= 16u) && (gp.gate_rank == HEAD_DIM) &&
                             ((gp.gate_a_is_nd != 0u) == WeightND);
        if (d1_29_3) {
            if (blk < 29u) {
                const uint32_t wn0 = (blk < 27u) ? (blk * 10u * FRACTAL_W)
                                                 : ((270u + (blk - 27u) * 9u) * FRACTAL_W);
                const uint32_t nt  = (blk < 27u) ? (10u * FRACTAL_W) : (9u * FRACTAL_W);
                aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
                    l0c0, l0c1,
                    x_fp8, x_sc, w_qkv, sw_qkv,
                    192u, 192u, wn0, nt, w_qkv_total_n,
                    0u, gp.H, gp.H, true, a_l2, w_l2, wait_prev_l0c, 0u
#if MKDA_ENABLE_TP
                    , w0_sb_preloaded, k_wait_iter, k_wait_fid
#endif
                );
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    raw_qkv_bf16 + wn0, l0c0,
                    static_cast<uint16_t>(nt), 192u,
                    total_qkv_n, 192u,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_copy_l0c2gm(
                    raw_qkv_bf16 + 192ull * total_qkv_n + wn0, l0c1,
                    static_cast<uint16_t>(nt), 192u,
                    total_qkv_n, 192u,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                if (defer_l0c_drain) {
                    pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                } else {
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                    pipe_barrier(PIPE_FIX);
                }
            } else {
                const uint32_t r_base = (blk - 29u) * 128u;
                // T017: 3 Aux cores share W_fa/W_ga/W_beta/W_fb/W_gb; keep NORMAL_FIRST_VICTIM when evict_w_l2=true
                // so cores 29..31 never clean-evict each other's shared weights while Q1 QKV cores cleanly evict W_qkv.
                const asc_load_l2_cache_mode aux_w_l2 =
                    evict_w_l2 ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : w_l2;
                aic_run_triple_aux_m128_mxfp8<WeightND>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                    x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    sp.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
                    sp.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                    sp.ws_gate  + static_cast<uint64_t>(r_base) * gp.P,
                    a_l2, aux_w_l2
#if MKDA_ENABLE_TP
                    , aux_prewarmed, k_wait_iter, k_wait_fid
#endif
                );
            }
            return;
        }
        const bool bal32_m384 = allow_bal32 && allow_fused_aux && HasLowRankGate && (!qkv_sliced) && (gp.num_cores == 32u) &&
                                (total_nf == 288u) && (h0_rows <= 192u) && (h1_rows <= 192u) &&
                                (gp.N_pad <= 16u) && (gp.gate_rank == HEAD_DIM);
#else
        (void)allow_fused_aux;
        (void)allow_bal32;
#endif
        if (blk < p0_qc) {
            const uint32_t cpm = p0_qc / 2u;
            const uint32_t mp = blk / cpm;
            const uint32_t c  = blk - mp * cpm;
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (bal32_m384) {
                const uint32_t r_base = (mp == 0u) ? 0u : h0_rows;
                const uint32_t hr = (mp == 0u) ? h0_rows : h1_rows;
                const uint32_t m_pad_full = dev_ceil_align(hr, FRACTAL_W);
                const uint32_t wn0 = c * 20u * FRACTAL_W;
                constexpr uint32_t nt = 20u * FRACTAL_W;
                aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                    l0c0,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                    x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    w_qkv, sw_qkv,
                    hr, m_pad_full, wn0, nt, nt, w_qkv_total_n,
                    0u, gp.H, gp.H, true, false, 0u, a_l2, w_l2);
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    raw_qkv_bf16 + static_cast<uint64_t>(r_base) * total_qkv_n + wn0, l0c0,
                    static_cast<uint16_t>(nt), static_cast<uint16_t>(hr),
                    total_qkv_n, static_cast<uint16_t>(m_pad_full),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_sync<PIPE_FIX, PIPE_M>(0u);
                pipe_barrier(PIPE_FIX);
            } else
#endif
            {
                aic_run_n12_qkv_pair_m384<WeightND>(
                    gp, x_fp8, x_sc, w_qkv, sw_qkv, raw_qkv_bf16, l0c0, l0c1,
                    (mp == 0u) ? 0u : h0_rows, (mp == 0u) ? h0_rows : h1_rows, c, cpm, a_l2, w_l2);
            }
        } else if (blk < p0_qc + 2u) {
            const uint32_t mp = blk - p0_qc;
            const uint32_t r_base = (mp == 0u) ? 0u : h0_rows;
            const uint32_t hr = (mp == 0u) ? h0_rows : h1_rows;
            const uint32_t m_pad_full = dev_ceil_align(hr, FRACTAL_W);
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (allow_fused_aux && m_pad_full <= 192u && gp.N_pad <= 16u) {
                // Single-Pass Full-M<=192 L1-Fused Beta+Fa+Fb + 4f (64-col) balanced QKV steal (34.7us on Q1!)
                aic_run_fused_aux_tile_mxfp8<WeightND, false, true, false>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                    x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    sp.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
                    sp.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                    hr, m_pad_full, a_l2, w_l2, gp.N,
                    ws_fa_tmp_gm + static_cast<uint64_t>(r_base) * HEAD_DIM);
                pipe_barrier(PIPE_ALL);
                if (bal32_m384) {
                    constexpr uint32_t wn0 = 280u * FRACTAL_W;
                    constexpr uint32_t nt  = 4u * FRACTAL_W;
                    aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                        l0c0,
                        x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                        x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                        w_qkv, sw_qkv,
                        hr, m_pad_full, wn0, nt, nt, w_qkv_total_n,
                        0u, gp.H, gp.H, true, false, 0u, a_l2, w_l2);
                    pipe_sync<PIPE_M, PIPE_FIX>(0u);
                    asc_copy_l0c2gm(
                        raw_qkv_bf16 + static_cast<uint64_t>(r_base) * total_qkv_n + wn0, l0c0,
                        static_cast<uint16_t>(nt), static_cast<uint16_t>(hr),
                        total_qkv_n, static_cast<uint16_t>(m_pad_full),
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                        false, true, false, false);
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                    pipe_barrier(PIPE_FIX);
                }
            } else
#endif
            {
                uint32_t mv0, mp0, mv1, mp1;
                n12_split_dual_m(hr, mv0, mp0, mv1, mp1);
                aic_run_beta_only_mxfp8<WeightND, false>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H, x_sc + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    sp.ws_beta + static_cast<uint64_t>(r_base) * gp.N_pad,
                    hr, m_pad_full, a_l2, w_l2);
                pipe_barrier(PIPE_ALL);
                aic_run_fa_and_fb_m192_mxfp8<WeightND, false>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H, x_sc + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    ws_fa_tmp_gm + static_cast<uint64_t>(r_base) * HEAD_DIM,
                    sp.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                    hr, m_pad_full, mv0, mp0, mv1, mp1, gp.N, a_l2, w_l2);
                pipe_barrier(PIPE_ALL);
            }
        } else if constexpr (HasLowRankGate) {
            const uint32_t mp = blk - (p0_qc + 2u);
            const uint32_t r_base = (mp == 0u) ? 0u : h0_rows;
            const uint32_t hr = (mp == 0u) ? h0_rows : h1_rows;
            const uint32_t m_pad_full = dev_ceil_align(hr, FRACTAL_W);
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (allow_fused_aux && m_pad_full <= 192u && gp.gate_rank == HEAD_DIM) {
                // Single-Pass Full-M<=192 L1-Fused Ga+Gb + 4f (64-col) balanced QKV steal (34.7us on Q1!)
                aic_run_lowrank_gate_tile_mxfp8<false, false, true>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                    x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    sp.ws_gate + static_cast<uint64_t>(r_base) * gp.P,
                    ws_ga_tmp_gm + static_cast<uint64_t>(r_base) * gp.gate_rank,
                    hr, m_pad_full, a_l2, w_l2, gp.N);
                pipe_barrier(PIPE_ALL);
                if (bal32_m384) {
                    constexpr uint32_t wn0 = 284u * FRACTAL_W;
                    constexpr uint32_t nt  = 4u * FRACTAL_W;
                    aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                        l0c0,
                        x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                        x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                        w_qkv, sw_qkv,
                        hr, m_pad_full, wn0, nt, nt, w_qkv_total_n,
                        0u, gp.H, gp.H, true, false, 0u, a_l2, w_l2);
                    pipe_sync<PIPE_M, PIPE_FIX>(0u);
                    asc_copy_l0c2gm(
                        raw_qkv_bf16 + static_cast<uint64_t>(r_base) * total_qkv_n + wn0, l0c0,
                        static_cast<uint16_t>(nt), static_cast<uint16_t>(hr),
                        total_qkv_n, static_cast<uint16_t>(m_pad_full),
                        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                        false, true, false, false);
                    pipe_sync<PIPE_FIX, PIPE_M>(0u);
                    pipe_barrier(PIPE_FIX);
                }
            } else
#endif
            {
                uint32_t mv0, mp0, mv1, mp1;
                n12_split_dual_m(hr, mv0, mp0, mv1, mp1);
                aic_run_ga_and_gb_m192_mxfp8<false>(
                    gp,
                    x_fp8 + static_cast<uint64_t>(r_base) * gp.H, x_sc + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                    ws_ga_tmp_gm + static_cast<uint64_t>(r_base) * gp.gate_rank,
                    sp.ws_gate + static_cast<uint64_t>(r_base) * gp.P,
                    hr, m_pad_full, mv0, mp0, mv1, mp1, gp.N, a_l2, w_l2);
                pipe_barrier(PIPE_ALL);
            }
        }
    } else if (rows_g >= 32u) {
        // 1 M-pair (rows_g in [32..256], e.g. M=192/252): 28c QKV || 2c L1-Fused Beta+Fa+Fb || 2c L1-Fused Ga+Gb!
        // Eliminates the 1-core Fa+Fb/Ga+Gb straggler (~34 us -> ~12 us) AND avoids ws_fa_tmp/ws_ga_tmp GM roundtrips!
        const uint32_t p0_qc = HasLowRankGate ? 28u : 30u;
        uint32_t mv0, mp0, mv1, mp1;
        n12_split_dual_m(rows_g, mv0, mp0, mv1, mp1);
        if (blk < p0_qc) {
            aic_run_n12_qkv_pair_m384<WeightND>(
                gp, x_fp8, x_sc, w_qkv, sw_qkv, raw_qkv_bf16, l0c0, l0c1,
                0u, rows_g, blk, p0_qc, a_l2, w_l2);
        } else if (blk < p0_qc + 2u) {
            const uint32_t mp = blk - p0_qc;
            const uint32_t r_base = (mp == 0u) ? 0u : mv0;
            const uint32_t hr = (mp == 0u) ? mv0 : mv1;
            const uint32_t hp = (mp == 0u) ? mp0 : mp1;
            aic_run_fused_aux_tile_mxfp8<WeightND, false, true, false>(
                gp,
                x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                sp.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
                sp.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                hr, hp, a_l2, w_l2, gp.N,
                ws_fa_tmp_gm + static_cast<uint64_t>(r_base) * HEAD_DIM);
            pipe_barrier(PIPE_ALL);
        } else if constexpr (HasLowRankGate) {
            const uint32_t mp = blk - (p0_qc + 2u);
            const uint32_t r_base = (mp == 0u) ? 0u : mv0;
            const uint32_t hr = (mp == 0u) ? mv0 : mv1;
            const uint32_t hp = (mp == 0u) ? mp0 : mp1;
            aic_run_lowrank_gate_tile_mxfp8<false, false>(
                gp,
                x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                sp.ws_gate + static_cast<uint64_t>(r_base) * gp.P,
                ws_ga_tmp_gm + static_cast<uint64_t>(r_base) * gp.gate_rank,
                hr, hp, a_l2, w_l2, gp.N);
            pipe_barrier(PIPE_ALL);
        }
    } else {
        // Tiny group (rows_g in [2..31]): 29c QKV || Beta || Fa+Fb || Ga+Gb
        const uint32_t p0_qc = HasLowRankGate ? 29u : 30u;
        uint32_t mv0, mp0, mv1, mp1;
        n12_split_dual_m(rows_g, mv0, mp0, mv1, mp1);
        if (blk < p0_qc) {
            aic_run_n12_qkv_pair_m384<WeightND>(
                gp, x_fp8, x_sc, w_qkv, sw_qkv, raw_qkv_bf16, l0c0, l0c1,
                0u, rows_g, blk, p0_qc, a_l2, w_l2);
        } else if (blk == p0_qc) {
            aic_run_beta_dual_m_mxfp8<WeightND>(
                gp, x_fp8, x_sc,
                x_fp8 + static_cast<uint64_t>(mv0) * gp.H, x_sc + static_cast<uint64_t>(mv0) * (gp.H >> 5),
                sp.ws_beta, mv0, mp0, mv1, mp1, a_l2, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if (blk == p0_qc + 1u) {
            aic_run_fa_and_fb_dual_m_mxfp8<WeightND>(
                gp, x_fp8, x_sc,
                x_fp8 + static_cast<uint64_t>(mv0) * gp.H, x_sc + static_cast<uint64_t>(mv0) * (gp.H >> 5),
                ws_fa_tmp_gm, sp.ws_decay, mv0, mp0, mv1, mp1, gp.N, a_l2, w_l2);
            pipe_barrier(PIPE_ALL);
        } else if constexpr (HasLowRankGate) {
            aic_run_ga_and_gb_dual_m_mxfp8(
                gp, x_fp8, x_sc,
                x_fp8 + static_cast<uint64_t>(mv0) * gp.H, x_sc + static_cast<uint64_t>(mv0) * (gp.H >> 5),
                ws_ga_tmp_gm, sp.ws_gate, mv0, mp0, mv1, mp1, gp.N, a_l2, w_l2);
            pipe_barrier(PIPE_ALL);
        }
    }
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_n12_oproj_chunk_m384(
    const MegaKdaParams& gp,
    const SlotPtrs& sp,
    uint32_t blk,
    uint32_t k_off,
    uint32_t k_len,
    bool init_c,
    bool do_fixpipe
) {
    const uint32_t rows_g = gp.group_rows;
    if (rows_g == 0u || rows_g > 256u) return;
    const uint32_t total_o_nf = gp.H / FRACTAL_W;
    const uint32_t o_f0 = (total_o_nf * blk) / gp.num_cores;
    const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / gp.num_cores;
    const uint32_t o_n0 = o_f0 * FRACTAL_W;
    const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
    if (o_nt == 0u) return;

    __gm__ const fp8*     w_o_fp8 = to_gm_ptr<const fp8>(gp.w_o);
    __gm__ const uint8_t* w_o_sc  = to_gm_ptr<const uint8_t>(gp.w_o_scale);
    __gm__ bf16*          out_g   = to_gm_ptr<bf16>(gp.output);
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(gp);
#if MKDA_ENABLE_TP
    const asc_store_l2_cache_mode out_l2 =
        ((gp.tp_world_size <= 1u) && (gp.seq_gather_dst != nullptr))
            ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
            : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#elif MKDA_ENABLE_SEQ_GATHER
    const asc_store_l2_cache_mode out_l2 =
        (gp.seq_gather_dst != nullptr) ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                                       : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#else
    const asc_store_l2_cache_mode out_l2 = asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#endif
    const uint32_t wo_wk_full = (gp.w_o_k_stride != 0u) ? gp.w_o_k_stride : gp.P;

    const uint32_t m_pad_full = dev_ceil_align(rows_g, FRACTAL_W);
    if (m_pad_full <= 192u && o_nt <= 256u &&
        static_cast<uint64_t>(m_pad_full) * static_cast<uint64_t>(o_nt) * 4ull <= 262144ull) {
        aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
            rows_g, m_pad_full, o_n0, o_nt, o_nt, gp.H,
            k_off, k_len, gp.P, init_c, false, 0u, oa_l2, w_l2, wo_wk_full, gp.w_o_k_offset);
        if (do_fixpipe) {
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                out_g + o_n0, l0c0,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(rows_g),
                gp.H, static_cast<uint16_t>(m_pad_full),
                out_l2,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_barrier(PIPE_FIX);
        }
        return;
    }

    uint32_t mv0, mp0, mv1, mp1;
    n12_split_dual_m(rows_g, mv0, mp0, mv1, mp1);
    aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
        l0c0, l0c1,
        sp.ws_yg_fp8, sp.ws_yg_scale,
        sp.ws_yg_fp8 + static_cast<uint64_t>(mv0) * gp.P, sp.ws_yg_scale + static_cast<uint64_t>(mv0) * (gp.P >> 5),
        w_o_fp8, w_o_sc,
        mv0, mp0, mv1, mp1,
        o_n0, o_nt, gp.H,
        k_off, k_len, gp.P, init_c, false, 0u, oa_l2, w_l2, wo_wk_full, gp.w_o_k_offset);
    if (do_fixpipe) {
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            out_g + o_n0, l0c0,
            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(mv0),
            gp.H, static_cast<uint16_t>(mp0),
            out_l2,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        asc_copy_l0c2gm(
            out_g + static_cast<uint64_t>(mv0) * gp.H + o_n0, l0c1,
            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(mv1),
            gp.H, static_cast<uint16_t>(mp1),
            out_l2,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        pipe_barrier(PIPE_FIX);
    }
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_n12_oproj_m384(
    const MegaKdaParams& gp,
    const SlotPtrs& sp,
    uint32_t blk,
    bool out_notalloc = true
) {
    const uint32_t rows_g = gp.group_rows;
    if (rows_g == 0u) return;
    const asc_store_l2_cache_mode out_l2 =
        out_notalloc ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                     : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const uint32_t total_o_nf = gp.H / FRACTAL_W;
    const uint32_t o_f0 = (total_o_nf * blk) / gp.num_cores;
    const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / gp.num_cores;
    const uint32_t o_n0 = o_f0 * FRACTAL_W;
    const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
    if (o_nt == 0u) return;

    __gm__ const fp8*     w_o_fp8 = to_gm_ptr<const fp8>(gp.w_o);
    __gm__ const uint8_t* w_o_sc  = to_gm_ptr<const uint8_t>(gp.w_o_scale);
    __gm__ bf16*          out_g   = to_gm_ptr<bf16>(gp.output);
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(gp);
    const uint32_t wo_wk_full = (gp.w_o_k_stride != 0u) ? gp.w_o_k_stride : gp.P;

    if (rows_g == 1u) {
        aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
            l0c0, sp.ws_yg_fp8, sp.ws_yg_scale, w_o_fp8, w_o_sc,
            1u, FRACTAL_W, o_n0, o_nt, o_nt, gp.H, 0u, gp.P, gp.P, true, false, 0u, oa_l2, w_l2, wo_wk_full, gp.w_o_k_offset);
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            out_g + o_n0, l0c0, static_cast<uint16_t>(o_nt), 1u, gp.H, FRACTAL_W,
            out_l2, asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
        pipe_barrier(PIPE_FIX);
        return;
    }

    const bool two_pairs = (rows_g > 256u);
    const uint32_t h0_rows = two_pairs ? dev_ceil_align((rows_g + 1u) / 2u, FRACTAL_W) : rows_g;
    const uint32_t n_pairs = two_pairs ? 2u : 1u;
    bool l0c_busy = false;
    for (uint32_t mp = 0u; mp < n_pairs; ++mp) {
        const uint32_t r_base = (mp == 0u) ? 0u : h0_rows;
        const uint32_t hr = (mp == 0u) ? h0_rows : (rows_g - h0_rows);
        const uint32_t m_pad_full = dev_ceil_align(hr, FRACTAL_W);
        if (m_pad_full <= 192u && o_nt <= 256u &&
            static_cast<uint64_t>(m_pad_full) * static_cast<uint64_t>(o_nt) * 4ull <= 262144ull) {
            aic_mxfp8_gemm_tile_to_l0c<WeightND, false>(
                l0c0,
                sp.ws_yg_fp8 + static_cast<uint64_t>(r_base) * gp.P,
                sp.ws_yg_scale + static_cast<uint64_t>(r_base) * (gp.P >> 5),
                w_o_fp8, w_o_sc,
                hr, m_pad_full, o_n0, o_nt, o_nt, gp.H,
                0u, gp.P, gp.P, true, l0c_busy, 0u, oa_l2, w_l2, wo_wk_full, gp.w_o_k_offset);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                out_g + static_cast<uint64_t>(r_base) * gp.H + o_n0, l0c0,
                static_cast<uint16_t>(o_nt), static_cast<uint16_t>(hr),
                gp.H, static_cast<uint16_t>(m_pad_full),
                out_l2,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
            l0c_busy = true;
            continue;
        }
        uint32_t mv0, mp0, mv1, mp1;
        n12_split_dual_m(hr, mv0, mp0, mv1, mp1);
        const uint32_t r0 = r_base;
        const uint32_t r1 = r_base + mv0;
        aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
            l0c0, l0c1,
            sp.ws_yg_fp8 + static_cast<uint64_t>(r0) * gp.P, sp.ws_yg_scale + static_cast<uint64_t>(r0) * (gp.P >> 5),
            sp.ws_yg_fp8 + static_cast<uint64_t>(r1) * gp.P, sp.ws_yg_scale + static_cast<uint64_t>(r1) * (gp.P >> 5),
            w_o_fp8, w_o_sc,
            mv0, mp0, mv1, mp1,
            o_n0, o_nt, gp.H,
            0u, gp.P, gp.P, true, l0c_busy, 0u, oa_l2, w_l2, wo_wk_full, gp.w_o_k_offset, 0u, false, false, 4u);
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            out_g + static_cast<uint64_t>(r0) * gp.H + o_n0, l0c0,
            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(mv0),
            gp.H, static_cast<uint16_t>(mp0),
            out_l2,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        asc_copy_l0c2gm(
            out_g + static_cast<uint64_t>(r1) * gp.H + o_n0, l0c1,
            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(mv1),
            gp.H, static_cast<uint16_t>(mp1),
            out_l2,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        pipe_arrive<PIPE_FIX, PIPE_M>(0u);
        l0c_busy = true;
    }
    if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
    pipe_barrier(PIPE_FIX);
}

#if CCE_MEGA_KDA_TU_ROLE == 2
template <bool KQIsNZ>
__aicore__ inline void n12_run_ch0_aic_slot_preload(
    const MegaKdaParams& p,
    const MegaKdaParams& gp,
    __gm__ const bf16* kq_gm,
    __gm__ float* uw_gm,
    uint32_t blk,
    bool h0_l2_hot,
    uint32_t wait_kq_fid
#if MKDA_ENABLE_TP
    , bool paired_1to1 = false
#endif
);
#endif

template <bool HasExtGate, bool WeightND, bool HasLowRankGate>
static __aicore__ __attribute__((noinline)) void run_n12_m384_cubeh0_g1(
    const MegaKdaParams& p,
    const MegaKdaParams& gp0,
    const SlotPtrs& sp0,
    __gm__ bf16* raw0,
    __gm__ uint8_t* reg_b,
    uint64_t raw_used_bytes,
    uint64_t xkq_bytes,
    uint64_t uw_bytes,
    bool has_any_acc,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    uint32_t& sync_epoch
) {
#if CCE_MEGA_KDA_TU_ROLE == 2
    if constexpr (HasLowRankGate && !HasExtGate) {
        const uint64_t avail_raw_all =
            (p.ws_off_fa_tmp > p.ws_off_raw_qkv) ? (p.ws_off_fa_tmp - p.ws_off_raw_qkv) : 0ull;
        const uint64_t v_fb_bytes = dm_align512_u64(static_cast<uint64_t>(gp0.group_rows) * p.P * sizeof(bf16));
        constexpr uint64_t G1_KQ2_B = 768ull * cubeh0::KQ2_BYTES;
        constexpr uint64_t G1_UW_B  = 768ull * 6144ull;
        constexpr uint64_t G1_AM_B  = 768ull * 1024ull;
        const bool fast_b64_s6 =
            (p.N == 12u) && (gp0.B == 64u) && (p.S == 6u) && (gp0.group_rows == 384u) &&
            (p.conv_state_is_fp32 == 0u) && (p.replayssm_track_indices == nullptr) &&
            (raw_used_bytes + v_fb_bytes + G1_KQ2_B + G1_UW_B + G1_AM_B <= avail_raw_all);
        if (fast_b64_s6) {
            __gm__ bf16*    ws_vfb = reinterpret_cast<__gm__ bf16*>(reg_b + raw_used_bytes);
            __gm__ bf16*    ws_kq2 = reinterpret_cast<__gm__ bf16*>(reg_b + raw_used_bytes + v_fb_bytes);
            __gm__ float*   ws_uw2 = reinterpret_cast<__gm__ float*>(reg_b + raw_used_bytes + v_fb_bytes + G1_KQ2_B);
            __gm__ uint8_t* ws_am2 = reg_b + raw_used_bytes + v_fb_bytes + G1_KQ2_B + G1_UW_B;
            if ASC_IS_AIC {
                // Wave-D7 B=64 S=6 G=1 Zero-Sync Engine:
                //   Q0 (29c Dual-M 1x W_qkv || 3c Triple-Aux) -> CH0(0) H_0 preload || Stage A -> W_o preload || Stage CD -> O0 (3 tiles)!
                aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, sp0, raw0, blk, true, true, false, false, false);
                n12_aic_pub_to_aiv(0u);
                if (has_any_acc) {
                    n12_aic_wait_from_aiv(2u);  // PC(64) committed (0us wait — hidden behind Q0!)
                }
                n12_run_ch0_aic_slot_preload<false>(p, gp0, ws_kq2, ws_uw2, blk, false, 0u);
                n12_aic_pub_to_aiv(1u);

                const uint32_t total_o_nf = p.H / FRACTAL_W;
                const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
                const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
                const uint32_t o_n0 = o_f0 * FRACTAL_W;
                const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
                const bool use_l1res_o = (o_nt > 0u) && (o_nt <= 256u) &&
                    (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
                    aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
                if (use_l1res_o) {
                    const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                    const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
                    const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                    aic_mxfp8_preload_l1b_full<WeightND>(
                        to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                        o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                    __gm__ bf16*          out_0[1] = { to_gm_ptr<bf16>(gp0.output) };
                    __gm__ const fp8*     a_0[1]   = { sp0.ws_yg_fp8 };
                    __gm__ const uint8_t* sa_0[1]  = { sp0.ws_yg_scale };
                    const uint32_t        fid_0[1] = { 1u };
#if MKDA_ENABLE_TP
                    if ((p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr)) {
                        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                    } else {
                        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                    }
#elif MKDA_ENABLE_SEQ_GATHER
                    if (p.seq_gather_dst != nullptr) {
                        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                    } else {
                        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                    }
#else
                    aic_mxfp8_gemm_l1b_resident_groups_pp128(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
                } else {
                    n12_aic_wait_from_aiv(1u);
#if MKDA_ENABLE_TP
                    aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk, (p.tp_world_size > 1u) || (p.seq_gather_dst == nullptr));
#elif MKDA_ENABLE_SEQ_GATHER
                    aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk, (p.seq_gather_dst == nullptr));
#else
                    aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk, true);
#endif
                }
            } else {
                __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
                vec::aiv_load_norm_gamma(rub.norm_gamma, p);
                if (has_any_acc) {
                    vec::aiv_precommit_replay_g1(rub, gp0, 0u, p.N, aiv_id, num_aiv, true, true);
                    n12_aiv_pub_to_aic(2u, 2);
                }
                n12_aiv_wait_from_aic(0u, 3);
                vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                    rub, gp0, sp0.ws_decay, sp0.ws_beta, raw0, ws_vfb,
                    ws_kq2, ws_am2, gp0.B, 0u, p.N, aiv_id, num_aiv);
                n12_aiv_pub_to_aic(0u, 4);

                n12_aiv_wait_from_aic(1u, 5);
                vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                    rub, gp0, sp0.ws_gate, ws_vfb, ws_uw2, ws_am2,
                    sp0.ws_yg_fp8, sp0.ws_yg_scale, gp0.B, 0u, p.N, aiv_id, num_aiv);
                n12_aiv_pub_to_aic(1u, 6);
            }
            return;
        }
    }
#endif
    __gm__ bf16*  ws_xkq = reinterpret_cast<__gm__ bf16*>(reg_b + raw_used_bytes);
    __gm__ float* ws_uw  = reinterpret_cast<__gm__ float*>(reg_b + raw_used_bytes + xkq_bytes);
    __gm__ float* ws_am  = reinterpret_cast<__gm__ float*>(reg_b + raw_used_bytes + xkq_bytes + uw_bytes);

    // Stage 0: AIC QKV+Aux(0) || AIV load_norm_gamma + L2-hot Precommit(0, 0..12h, b_rot=true)
    if ASC_IS_AIC {
        aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp0, sp0, raw0, blk);
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        if (has_any_acc) {
            vec::aiv_precommit_replay_g1(rub, gp0, 0u, p.N, aiv_id, num_aiv, true);
        }
    }
    global_sync_all(sync_epoch);

    // Stage 1: AIV 100% CubePrep(0..12h) -> 1-way publish -> AIC 100% CubeH0(0..12h) -> 1-way pub -> AIV CubeSolve(0..12h)
    if ASC_IS_AIC {
        aiv_publish_to_all_aic(sync_epoch);
        aic_run_cube_h0_panel<2u, 6u, 7u, false, 0ull>(gp0, ws_xkq, ws_uw, 0u, p.N, blk, p.num_cores);
        aic_publish_panel_to_aiv(0u, true);
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_run_cube_prep_panel(
            rub, gp0, raw0, sp0.ws_decay, sp0.ws_beta,
            ws_xkq, ws_am, 0u, p.N, aiv_id, num_aiv, 0u, p.N, p.N, 0u);
        aiv_publish_to_all_aic(sync_epoch);
        aiv_wait_panel_from_aic(0u, true);
        vec::aiv_run_cube_solve_panel_mxfp8_nd<HasExtGate, false>(
            rub, gp0, ws_uw, ws_am, sp0.ws_gate,
            sp0.ws_yg_fp8, sp0.ws_yg_scale, 0u, p.N, aiv_id, num_aiv);
    }
    global_sync_all(sync_epoch);

    // Stage 2: AIC O_proj(0)
    if ASC_IS_AIC {
#if MKDA_ENABLE_TP
        aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk, (p.tp_world_size > 1u) || (p.seq_gather_dst == nullptr));
#elif MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk, (p.seq_gather_dst == nullptr));
#else
        aic_run_n12_oproj_m384<WeightND>(gp0, sp0, blk);
#endif
    }
}

struct N12GroupPlan {
    uint32_t G_eff;
    uint32_t b0[16];
    uint32_t bc[16];
};

__aicore__ inline N12GroupPlan make_n12_group_plan(const MegaKdaParams& p, bool any_replay_acc, bool any_mixed) {
    (void)any_mixed;
    N12GroupPlan pl{};
    if (p.num_groups == 1u) {
        pl.G_eff = 1u;
        pl.b0[0] = 0u;
        pl.bc[0] = p.B;
        return pl;
    }
    const bool aiv_heavy = any_replay_acc || (p.replayssm_enabled == 0u);
    // Proven regime-optimal wave-exact schedules (A/B verified across G=4, G=5, G=7, G=8):
    //   - a3 / mix / SchB (AIV-bound): [32, 64, 64, 64, 32] (G=5, 16us Prologue, 30us L1-Fused QKV(64), 5us Split Epilogue!)
    //   - a0 (AIC-bound):              [16, 42, 42, 42, 42, 40, 32] (G=7 single-pass Dual-M + ZBAIC!)
    if (p.B == 256u && p.S == 6u && p.group_b == 64u) {
        if (aiv_heavy) {
            static constexpr uint32_t kBC5[5] = {32u, 64u, 64u, 64u, 32u};
            pl.G_eff = 5u;
            uint32_t off = 0u;
            for (uint32_t i = 0u; i < 5u; ++i) {
                pl.b0[i] = off;
                pl.bc[i] = kBC5[i];
                off += kBC5[i];
            }
            return pl;
        }
        static constexpr uint32_t kBC[7] = {16u, 42u, 42u, 42u, 42u, 40u, 32u};
        pl.G_eff = 7u;
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < 7u; ++i) {
            pl.b0[i] = off;
            pl.bc[i] = kBC[i];
            off += kBC[i];
        }
        return pl;
    }
    if (p.B == 128u && p.S == 6u && p.group_b == 64u) {
        if (aiv_heavy) {
            static constexpr uint32_t kBC3[3] = {32u, 64u, 32u};
            pl.G_eff = 3u;
            uint32_t off = 0u;
            for (uint32_t i = 0u; i < 3u; ++i) {
                pl.b0[i] = off;
                pl.bc[i] = kBC3[i];
                off += kBC3[i];
            }
            return pl;
        }
        static constexpr uint32_t kBC[4] = {16u, 42u, 42u, 28u};
        pl.G_eff = 4u;
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            pl.b0[i] = off;
            pl.bc[i] = kBC[i];
            off += kBC[i];
        }
        return pl;
    }
    uint32_t max_bc = (p.S > 0u) ? (256u / p.S) : p.group_b;
    if (max_bc == 0u) max_bc = 1u;
    if (max_bc > p.group_b) max_bc = p.group_b;
    uint32_t off = 0u;
    uint32_t cnt = 0u;
    if (p.B >= 96u && max_bc >= 32u) {
        pl.b0[cnt] = 0u;
        pl.bc[cnt] = 16u;
        off = 16u;
        cnt = 1u;
    }
    while (off < p.B && cnt < 15u) {
        const uint32_t rem = p.B - off;
        const uint32_t take = (rem < max_bc) ? rem : max_bc;
        pl.b0[cnt] = off;
        pl.bc[cnt] = take;
        off += take;
        cnt += 1u;
    }
    if (off < p.B) {
        // Fallback for very large B > 15*max_bc: equal group_b chunks (clear pl.bc[0] so use_explicit_plan is false!)
        pl.G_eff = p.num_groups;
        pl.bc[0] = 0u;
        return pl;
    }
    pl.G_eff = cnt;
    return pl;
}

__aicore__ inline void n12_get_bounds(
    const MegaKdaParams& p,
    const N12GroupPlan& pl,
    bool use_explicit_plan,
    uint32_t g,
    uint32_t& b0,
    uint32_t& bc
) {
    if (use_explicit_plan) {
        b0 = pl.b0[g];
        bc = pl.bc[g];
    } else {
        b0 = g * p.group_b;
        bc = ((p.B - b0) < p.group_b) ? (p.B - b0) : p.group_b;
    }
}

template <bool HasExtGate>
__aicore__ inline void n12_aiv_run_rec_seg(
    __ubuf__ RecurrentUBPlan& rub,
    const MegaKdaParams& p,
    const SlotPtrs& sp,
    bool did_precom_all,
    uint32_t rh0,
    uint32_t rh1,
    uint32_t aiv_id,
    uint32_t num_aiv,
    __gm__ const bf16* raw_bf
) {
    if (rh0 >= rh1) return;
    vec::aiv_run_recurrent_range_replay<HasExtGate, true, false, true, true, true, true>(
        rub, p, sp.ws_q, sp.ws_k, sp.ws_v, sp.ws_decay, sp.ws_beta, sp.ws_gate,
        0u, p.B, rh0 * p.B, rh1 * p.B, aiv_id, num_aiv, true,
        did_precom_all, nullptr, sp.ws_yg_fp8, sp.ws_yg_scale,
        raw_bf, 0u, p.N);
}

__aicore__ inline void n12_aiv_only_sync(uint32_t& aiv_ep) {
    const int64_t inter_id = 2 + static_cast<int64_t>(aiv_ep & 1u);
    aiv_ep += 1u;
    pipe_barrier(PIPE_MTE3);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

// =============================================================================
// V10 TP8 (N=12) Phase-Separated QKVx4 + L2-Hot 2-Slot Ozaki-2 CubeH0 + ZBAIC Engine
//   - Dedicated small noinline engines per regime (ZERO I-cache bloat, ZERO N=96 intrusion!):
//     1) run_n12_g4_2ch0_zbaic: a0 -> g=0,1 Pure-AIV + g=2,3 CubeH0 (266.9 us, 62.6% RF!)
//     2) run_n12_g4_4ch0_zbaic: a>=1 (a3 / mixed / a5 / a6):
//          Phase 1: QKV(0..3) [W_qkv 100% L2-pinned!] || 4x64 PC(0..3) [bypass_l2, 0 CH0 clash!]
//          Phase 2: L2-Hot 2-Slot Ping-Pong CH0(0..3) + O_proj(0..3a,3b) [40.7 MB L2 << 96 MB!]
//     3) run_n12_g2_2ch0_zbaic: G=2 (B=100,128 S=6) -> 2x CubeH0 + 2-Half Split Epilogue
// =============================================================================
struct N12Ch0Bufs {
    SlotPtrs       sp_ring[4];
    __gm__ bf16*   raw_buf[4];
    __gm__ bf16*   v_fb[2];
    __gm__ bf16*   kq_buf[2];
    __gm__ float*  uw_buf[2];
    __gm__ uint8_t* am_buf[2];
};

__aicore__ inline N12Ch0Bufs n12_make_ch0_bufs(const MegaKdaParams& p) {
    N12Ch0Bufs b{};
    const SlotPtrs sp0 = get_slot_ptrs(p, 0u);
    const SlotPtrs sp1 = get_slot_ptrs(p, 1u);
    const uint64_t raw_slot_bytes = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
    const uint64_t mat_bytes      = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
    const uint64_t beta_bytes     = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
    const uint64_t yg_fp8_bytes   = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P);
    const uint64_t yg_sc_bytes    = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));

    __gm__ uint8_t* reg_b = to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv;
    uint64_t cur_off = 0ull;
    for (uint32_t s = 0u; s < 4u; ++s) {
        b.raw_buf[s] = reinterpret_cast<__gm__ bf16*>(reg_b + cur_off);
        cur_off += raw_slot_bytes;
    }

    b.sp_ring[0] = sp0;
    b.sp_ring[1] = sp1;
    // Reuse 4 already-allocated FusedConv-unused buffers (sp0.ws_q, sp1.ws_q, sp0.ws_k, sp0.ws_v) for slots 2 & 3!
    b.sp_ring[2] = sp0;
    b.sp_ring[2].ws_decay    = sp0.ws_q;
    b.sp_ring[2].ws_gate     = sp1.ws_q;
    b.sp_ring[2].ws_beta     = reinterpret_cast<__gm__ bf16*>(reg_b + cur_off);    cur_off += beta_bytes;
    b.sp_ring[2].ws_yg_fp8   = reinterpret_cast<__gm__ fp8*>(reg_b + cur_off);     cur_off += yg_fp8_bytes;
    b.sp_ring[2].ws_yg_scale = reinterpret_cast<__gm__ uint8_t*>(reg_b + cur_off); cur_off += yg_sc_bytes;

    b.sp_ring[3] = sp1;
    b.sp_ring[3].ws_decay    = sp0.ws_k;
    b.sp_ring[3].ws_gate     = sp0.ws_v;
    b.sp_ring[3].ws_beta     = reinterpret_cast<__gm__ bf16*>(reg_b + cur_off);    cur_off += beta_bytes;
    b.sp_ring[3].ws_yg_fp8   = reinterpret_cast<__gm__ fp8*>(reg_b + cur_off);     cur_off += yg_fp8_bytes;
    b.sp_ring[3].ws_yg_scale = reinterpret_cast<__gm__ uint8_t*>(reg_b + cur_off); cur_off += yg_sc_bytes;

    for (uint32_t s = 0u; s < 2u; ++s) {
        b.v_fb[s] = reinterpret_cast<__gm__ bf16*>(reg_b + cur_off);
        cur_off += mat_bytes;
    }

#if MKDA_ENABLE_TP_GEN
    const uint64_t KQ_SLOT_B  = (p.S > 6u) ? (384ull * cubeh0::KQ2_BYTES) : (768ull * cubeh0::KQ2_BYTES);
    const uint64_t UW_SLOT_B  = (p.S > 6u) ? (384ull * 8192ull)           : (768ull * 6144ull);
    const uint64_t AM_SLOT_B  = (p.S > 6u) ? (384ull * 1024ull)           : (768ull * 1024ull);
    const uint64_t CH0_SLOT_B = KQ_SLOT_B + UW_SLOT_B + AM_SLOT_B;
#else
    constexpr uint64_t KQ_SLOT_B  = 768ull * cubeh0::KQ2_BYTES;
    constexpr uint64_t UW_SLOT_B  = 768ull * 6144ull;
    constexpr uint64_t AM_SLOT_B  = 768ull * 1024ull;
    constexpr uint64_t CH0_SLOT_B = KQ_SLOT_B + UW_SLOT_B + AM_SLOT_B;
#endif

    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint64_t base = cur_off + static_cast<uint64_t>(s) * CH0_SLOT_B;
        b.kq_buf[s] = reinterpret_cast<__gm__ bf16*>(reg_b + base);
        b.uw_buf[s] = reinterpret_cast<__gm__ float*>(reg_b + base + KQ_SLOT_B);
        b.am_buf[s] = reg_b + base + KQ_SLOT_B + UW_SLOT_B;
    }
    return b;
}

__aicore__ inline MegaKdaParams n12_make_gp(const MegaKdaParams& p, uint32_t g, bool uniform_2d) {
    const uint32_t b0 = g * p.group_b;
    const uint32_t bc = ((p.B - b0) < p.group_b) ? (p.B - b0) : p.group_b;
    return slice_n12_group_params(p, b0, bc, uniform_2d);
}

template <bool KQIsNZ = true>
__aicore__ inline void n12_run_ch0_aic_slot(
    const MegaKdaParams& p,
    const MegaKdaParams& gp,
    __gm__ const bf16* kq_gm,
    __gm__ float* uw_gm,
    uint32_t blk,
    bool h0_l2_hot
#if MKDA_ENABLE_TP
    , bool paired_1to1 = false
#endif
) {
    cubeh0::CubeH0PanelArgs ca{};
    ca.h0_gm             = to_gm_ptr<const bf16>(p.recurrent_state);
    ca.ws_kq_gm          = kq_gm;
    ca.ws_uw_gm          = uw_gm;
    ca.ssm_indices       = gp.ssm_state_indices;
    ca.B                 = gp.B;
    ca.c                 = p.N;
    ca.h0_offset         = 0u;
    ca.stride_slot_elems = static_cast<uint32_t>(p.stride_rec_slot);
    ca.out_cols          = 2u * p.S;
    ca.num_cores         = p.num_cores;
    ca.ssm_idx_is_i64    = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u);
    ca.h0_l2_mode        = h0_l2_hot ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                     : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    ca.kq_l2_mode        = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    ca.uw_l2_mode        = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    ca.is_fp16           = (p.rec_state_is_bf16 == 2u);
#if MKDA_ENABLE_TP
    ca.pad_slot_id       = (gp.ssm_state_indices != nullptr) ? p.pad_slot_id : -1;
    ca.paired_1to1       = paired_1to1;
#endif
#if MKDA_ENABLE_SEQ_GATHER
    cubeh0::aic_run_n12_cubeh0_split2<3u, 4u, 7u, KQIsNZ>(ca, blk, 0u, gp.ssm_idx_len, p.rec_pool_size);
#else
    cubeh0::aic_run_n12_cubeh0_split2<3u, 4u, 7u, KQIsNZ>(ca, blk, 0u);
#endif
}

#if CCE_MEGA_KDA_TU_ROLE == 2
template <bool KQIsNZ>
__aicore__ inline void n12_run_ch0_aic_slot_preload(
    const MegaKdaParams& p,
    const MegaKdaParams& gp,
    __gm__ const bf16* kq_gm,
    __gm__ float* uw_gm,
    uint32_t blk,
    bool h0_l2_hot,
    uint32_t wait_kq_fid
#if MKDA_ENABLE_TP
    , bool paired_1to1
#endif
) {
    cubeh0::CubeH0PanelArgs ca{};
    ca.h0_gm             = to_gm_ptr<const bf16>(p.recurrent_state);
    ca.ws_kq_gm          = kq_gm;
    ca.ws_uw_gm          = uw_gm;
    ca.ssm_indices       = gp.ssm_state_indices;
    ca.B                 = gp.B;
    ca.c                 = p.N;
    ca.h0_offset         = 0u;
    ca.stride_slot_elems = static_cast<uint32_t>(p.stride_rec_slot);
    ca.out_cols          = 2u * p.S;
    ca.num_cores         = p.num_cores;
    ca.ssm_idx_is_i64    = ((p.idx_i64_mask & MKDA_I64_SSM_IDX) != 0u);
    ca.h0_l2_mode        = h0_l2_hot ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                     : asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    ca.kq_l2_mode        = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    ca.uw_l2_mode        = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    ca.is_fp16           = (p.rec_state_is_bf16 == 2u);
#if MKDA_ENABLE_TP
    ca.pad_slot_id       = (gp.ssm_state_indices != nullptr) ? p.pad_slot_id : -1;
    ca.paired_1to1       = paired_1to1;
#endif
#if MKDA_ENABLE_SEQ_GATHER
    cubeh0::aic_run_n12_cubeh0_split2<3u, 4u, 7u, KQIsNZ, true>(ca, blk, wait_kq_fid, gp.ssm_idx_len, p.rec_pool_size);
#else
    cubeh0::aic_run_n12_cubeh0_split2<3u, 4u, 7u, KQIsNZ, true>(ca, blk, wait_kq_fid);
#endif
}
#endif

__aicore__ inline void n12_aiv_stage_cd_epilogue_split(
    __ubuf__ RecurrentUBPlan& rub,
    const MegaKdaParams& p,
    uint32_t b0_last,
    uint32_t bc_last,
    bool uniform_2d,
    const SlotPtrs& sp_last,
    __gm__ const bf16* v_fb_last,
    __gm__ const float* uw_last,
    __gm__ const uint8_t* am_last,
    uint32_t aiv_id,
    uint32_t num_aiv,
    uint32_t fid_a,
    int64_t inter_a,
    uint32_t fid_b,
    int64_t inter_b
) {
    const uint32_t bh = bc_last / 2u;
    const uint64_t rh = static_cast<uint64_t>(bh) * p.S;
    const MegaKdaParams gpa = slice_n12_group_params(p, b0_last, bh, uniform_2d);
    const MegaKdaParams gpb = slice_n12_group_params(p, b0_last + bh, bc_last - bh, uniform_2d);
    vec::aiv_run_v17_stage_cd_replay<false, false, true>(
        rub, gpa, sp_last.ws_gate, v_fb_last, uw_last, am_last,
        sp_last.ws_yg_fp8, sp_last.ws_yg_scale, gpa.B, 0u, p.N, aiv_id, num_aiv);
    n12_aiv_pub_to_aic(fid_a, inter_a);

    const uint64_t uw_off = static_cast<uint64_t>(bh) * p.N * (2ull * p.S * HEAD_DIM);
    const uint64_t am_off = static_cast<uint64_t>(bh) * p.N * 1024ull;
    vec::aiv_run_v17_stage_cd_replay<false, false, true>(
        rub, gpb,
        sp_last.ws_gate + rh * p.P,
        v_fb_last + rh * p.P,
        uw_last + uw_off,
        am_last + am_off,
        sp_last.ws_yg_fp8 + rh * p.P,
        sp_last.ws_yg_scale + rh * (p.P >> 5),
        gpb.B, 0u, p.N, aiv_id, num_aiv);
    n12_aiv_pub_to_aic(fid_b, inter_b);
}

template <bool WeightND>
__aicore__ inline void n12_aic_oproj_epilogue_split(
    const MegaKdaParams& p,
    uint32_t b0_last,
    uint32_t bc_last,
    bool uniform_2d,
    const SlotPtrs& sp_last,
    uint32_t blk,
    uint32_t fid_a,
    uint32_t fid_b
) {
    const uint32_t bh = bc_last / 2u;
    const uint64_t rh = static_cast<uint64_t>(bh) * p.S;
    const MegaKdaParams gpa = slice_n12_group_params(p, b0_last, bh, uniform_2d);
    const MegaKdaParams gpb = slice_n12_group_params(p, b0_last + bh, bc_last - bh, uniform_2d);
    SlotPtrs sp_b = sp_last;
    sp_b.ws_yg_fp8   = sp_last.ws_yg_fp8 + rh * p.P;
    sp_b.ws_yg_scale = sp_last.ws_yg_scale + rh * (p.P >> 5);

    n12_aic_wait_from_aiv(fid_a);
#if MKDA_ENABLE_TP
    const bool out_na = (p.tp_world_size > 1u) || (p.seq_gather_dst == nullptr);
#elif MKDA_ENABLE_SEQ_GATHER
    const bool out_na = (p.seq_gather_dst == nullptr);
#else
    const bool out_na = true;
#endif
    aic_run_n12_oproj_m384<WeightND>(gpa, sp_last, blk, out_na);

    n12_aic_wait_from_aiv(fid_b);
    aic_run_n12_oproj_m384<WeightND>(gpb, sp_b, blk, out_na);
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void run_n12_g4_2ch0_zbaic(
    const MegaKdaParams& p,
    const N12Ch0Bufs& b,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool uniform_2d
) {
    const MegaKdaParams gp0 = n12_make_gp(p, 0u, uniform_2d);
    const MegaKdaParams gp1 = n12_make_gp(p, 1u, uniform_2d);
    const MegaKdaParams gp2 = n12_make_gp(p, 2u, uniform_2d);
    const MegaKdaParams gp3 = n12_make_gp(p, 3u, uniform_2d);
#if MKDA_ENABLE_SEQ_GATHER
#if MKDA_ENABLE_TP
    const bool has_sg_src = (p.tp_world_size <= 1u) && (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr);
#else
    const bool has_sg_src = (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.seq_gather_dst != nullptr);
#endif
    const asc_store_l2_cache_mode sg_o_l2 =
        has_sg_dst ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#endif
#if CCE_MEGA_KDA_TU_ROLE == 2
    const bool is_b256_s6 = uniform_2d && (p.N == 12u) && (p.B == 256u) && (p.S == 6u) &&
                            (gp0.B == 64u) && (gp1.B == 64u) && (gp2.B == 64u) && (gp3.B == 64u);
#endif

    if ASC_IS_AIC {
#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b256_s6) {
            const uint32_t total_o_nf = p.H / FRACTAL_W;
            const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
            const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
            const uint32_t o_n0 = o_f0 * FRACTAL_W;
            const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
            const bool use_l1res_o = (o_nt > 0u) && (o_nt <= 256u) &&
                (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
                aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
            const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
            const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;

            // Wave-D6E B=256 S=6 a0 Engine:
            //   - 4x back-to-back Q0->Q1->Q2->Q3 (100% L2-hot W_qkv, Q3 evicts W_qkv!)
            //   - 1x Pure-AIV Rec0 (100% hidden in Q1+Q2!) + 3x CubeH0 (CH0(1,2,3) with H_0 preload!)
            //   - O0+O1 (6 unbroken tiles) hides C1+A3 completely (-10us vs CH0(3) before O0!) -> CH0(3) -> O2+O3 (6 tiles)!
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(12u); }
#endif
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk, true, true, false, true, false);
            n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(13u); }
#endif
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk, true, true, false, true, true);
            n12_aic_pub_to_aiv(1u);
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp2, b.sp_ring[2], b.raw_buf[2], blk, true, true, false, true, true);
            n12_aic_pub_to_aiv(2u);
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp3, b.sp_ring[3], b.raw_buf[3], blk, true, true, true, false, true);
            n12_aic_pub_to_aiv(3u);

            n12_run_ch0_aic_slot_preload<false>(p, gp1, b.kq_buf[0], b.uw_buf[0], blk, false, 1u);
            n12_aic_pub_to_aiv(4u);

            n12_run_ch0_aic_slot_preload<false>(p, gp2, b.kq_buf[1], b.uw_buf[1], blk, false, 2u);
            n12_aic_pub_to_aiv(5u);

            if (use_l1res_o) {
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                __gm__ bf16*          out_01[2] = { to_gm_ptr<bf16>(gp0.output), to_gm_ptr<bf16>(gp1.output) };
                __gm__ const fp8*     a_01[2]   = { b.sp_ring[0].ws_yg_fp8,      b.sp_ring[1].ws_yg_fp8 };
                __gm__ const uint8_t* sa_01[2]  = { b.sp_ring[0].ws_yg_scale,    b.sp_ring[1].ws_yg_scale };
                const uint32_t        fid_01[2] = { 0u, 3u };
#if MKDA_ENABLE_SEQ_GATHER
                if (has_sg_dst) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
                }
#else
                aic_mxfp8_gemm_l1b_resident_groups_pp128(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
            } else {
                n12_aic_wait_from_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
                n12_aic_wait_from_aiv(3u);
                aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
                n12_aic_wait_from_aiv(3u);
                aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);
#endif
            }

            n12_run_ch0_aic_slot_preload<false>(p, gp3, b.kq_buf[0], b.uw_buf[0], blk, false, 4u);
            n12_aic_pub_to_aiv(6u);

            if (use_l1res_o) {
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                __gm__ bf16*          out_23[2] = { to_gm_ptr<bf16>(gp2.output), to_gm_ptr<bf16>(gp3.output) };
                __gm__ const fp8*     a_23[2]   = { b.sp_ring[2].ws_yg_fp8,      b.sp_ring[3].ws_yg_fp8 };
                __gm__ const uint8_t* sa_23[2]  = { b.sp_ring[2].ws_yg_scale,    b.sp_ring[3].ws_yg_scale };
                const uint32_t        fid_23[2] = { 5u, 6u };
#if MKDA_ENABLE_SEQ_GATHER
                if (has_sg_dst) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(2u, out_23, a_23, sa_23, fid_23, o_n0, o_nt, p.H, p.P, oa_l2);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(2u, out_23, a_23, sa_23, fid_23, o_n0, o_nt, p.H, p.P, oa_l2);
                }
#else
                aic_mxfp8_gemm_l1b_resident_groups_pp128(2u, out_23, a_23, sa_23, fid_23, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
            } else {
                n12_aic_wait_from_aiv(5u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, !has_sg_dst);
                n12_aic_wait_from_aiv(6u);
                aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, true);
                n12_aic_wait_from_aiv(6u);
                aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, true);
#endif
            }
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(12u); }
#endif
            return;
        }
#endif
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(12u); }
#endif
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk);
        n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(13u); }
#endif
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk);
        n12_aic_pub_to_aiv(1u);
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp2, b.sp_ring[2], b.raw_buf[2], blk);
        n12_aic_pub_to_aiv(2u);

        n12_aic_wait_from_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
#else
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
#endif
        n12_aic_pub_to_aiv(3u);

        aic_run_n12_qkv_aux_m384<WeightND, true>(gp3, b.sp_ring[0], b.raw_buf[0], blk);
        n12_aic_pub_to_aiv(4u);

        n12_aic_wait_from_aiv(1u);
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);
#else
        aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);
#endif

        n12_aic_wait_from_aiv(2u);
        n12_run_ch0_aic_slot(p, gp2, b.kq_buf[0], b.uw_buf[0], blk, false);
        n12_aic_pub_to_aiv(5u);

        n12_aic_wait_from_aiv(3u);
        n12_run_ch0_aic_slot(p, gp3, b.kq_buf[1], b.uw_buf[1], blk, false);
        n12_aic_pub_to_aiv(6u);

        n12_aic_wait_from_aiv(4u);
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, !has_sg_dst);

        n12_aic_wait_from_aiv(5u);
        aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[0], blk, !has_sg_dst);
        if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(12u); }
#else
        aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, true);

        n12_aic_wait_from_aiv(5u);
        aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[0], blk, true);
#endif
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, gp0.B);
            n12_aiv_pub_to_aic(12u, 0);
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, p.group_b, p.B - p.group_b);
            n12_aiv_pub_to_aic(13u, 1);
        }
#endif
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

        n12_aiv_wait_from_aic(0u, 2);
        n12_aiv_run_rec_seg<false>(rub, gp0, b.sp_ring[0], false, 0u, p.N, aiv_id, num_aiv, b.raw_buf[0]);
        n12_aiv_pub_to_aic(0u, 3);

#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b256_s6) {
            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp1, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(1u, 5);

            n12_aiv_wait_from_aic(2u, 6);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp2, b.sp_ring[2].ws_decay, b.sp_ring[2].ws_beta, b.raw_buf[2], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], gp2.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(2u, 7);

            n12_aiv_wait_from_aic(4u, 8);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp1, b.sp_ring[1].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);

            n12_aiv_wait_from_aic(3u, 10);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp3, b.sp_ring[3].ws_decay, b.sp_ring[3].ws_beta, b.raw_buf[3], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp3.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(4u, 11);

            n12_aiv_wait_from_aic(5u, 12);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp2, b.sp_ring[2].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[2].ws_yg_fp8, b.sp_ring[2].ws_yg_scale, gp2.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(5u, 13);

            n12_aiv_wait_from_aic(6u, 14);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp3, b.sp_ring[3].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[3].ws_yg_fp8, b.sp_ring[3].ws_yg_scale, gp3.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(6u, 15);
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) {
                n12_aiv_wait_from_aic(12u, 0);
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
#endif
            return;
        }
#endif
        n12_aiv_wait_from_aic(1u, 4);
        n12_aiv_run_rec_seg<false>(rub, gp1, b.sp_ring[1], false, 0u, p.N, aiv_id, num_aiv, b.raw_buf[1]);
        n12_aiv_pub_to_aic(1u, 5);

        n12_aiv_wait_from_aic(2u, 6);
        {
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
                rub, gp2, b.sp_ring[2].ws_decay, b.sp_ring[2].ws_beta, b.raw_buf[2], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp2.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(2u, 7);

            n12_aiv_wait_from_aic(4u, 8);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
                rub, gp3, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], gp3.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);
        }

        n12_aiv_wait_from_aic(5u, 10);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp2, b.sp_ring[2].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[2].ws_yg_fp8, b.sp_ring[2].ws_yg_scale, gp2.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(4u, 11);

        n12_aiv_wait_from_aic(3u, 12);
        n12_aiv_wait_from_aic(6u, 13);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp3, b.sp_ring[0].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
            b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, gp3.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(5u, 14);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) {
            n12_aiv_wait_from_aic(12u, 0);
            vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
        }
#endif
    }
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void run_n12_g4_4ch0_zbaic(
    const MegaKdaParams& p,
    const N12Ch0Bufs& b,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool uniform_2d
) {
    const MegaKdaParams gp0 = n12_make_gp(p, 0u, uniform_2d);
    const MegaKdaParams gp1 = n12_make_gp(p, 1u, uniform_2d);
    const MegaKdaParams gp2 = n12_make_gp(p, 2u, uniform_2d);
    const MegaKdaParams gp3 = n12_make_gp(p, 3u, uniform_2d);
#if MKDA_ENABLE_SEQ_GATHER
#if MKDA_ENABLE_TP
    const bool has_sg_src = (p.tp_world_size <= 1u) && (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr);
#else
    const bool has_sg_src = (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.seq_gather_dst != nullptr);
#endif
    const asc_store_l2_cache_mode sg_o_l2 =
        has_sg_dst ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#endif
#if CCE_MEGA_KDA_TU_ROLE == 2
    const bool is_b256_s6 = uniform_2d && (p.N == 12u) && (p.B == 256u) && (p.S == 6u) &&
                            (gp0.B == 64u) && (gp1.B == 64u) && (gp2.B == 64u) && (gp3.B == 64u);
#endif

    if ASC_IS_AIC {
#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b256_s6) {
            // Wave-D6 TP8 B=256 S=6 Engine:
            //   - 4x (29c Dual-M 1x W_qkv || 3c Triple-Fused Aux) + Q0->Q1->Q2 overlapped l0c2gm drain!
            //   - Hardware nd2nz KQIsNZ=false (0 VGATHERs across 3072 items!) + CH0(1/3) 50% H_0 preload!
            //   - Continuous 9-tile L1-Resident W_o across O1+O2+O3 (1x W_o load, 0 inter-tile/group drains!)
            const uint32_t total_o_nf = p.H / FRACTAL_W;
            const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
            const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
            const uint32_t o_n0 = o_f0 * FRACTAL_W;
            const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
            const bool use_l1res_o = (o_nt > 0u) && (o_nt <= 256u) &&
                (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
                aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
            const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
            const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;

            // Wave-D6B TP8 B=256 S=6 a>=1 Engine:
            //   - 4x back-to-back Q0->Q1->Q2->Q3 (100% L2-hot W_qkv, Q3 evicts W_qkv, 100% hides PC(256) on a3/a5!)
            //   - 4x hardware nd2nz KQIsNZ=false CubeH0 with 50% H_0 preload overlap!
            //   - O0 (3 tiles) hides A2, then ONE L1 W_o preload -> 9 unbroken M=128 tiles across O1 + O2 + O3!
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(12u); }
#endif
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk, true, true, false, true, false);
            n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(13u); }
#endif
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk, true, true, false, true, true);
            n12_aic_pub_to_aiv(1u);
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp2, b.sp_ring[2], b.raw_buf[2], blk, true, true, false, true, true);
            n12_aic_pub_to_aiv(2u);
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp3, b.sp_ring[3], b.raw_buf[3], blk, true, true, true, false, true);
            n12_aic_pub_to_aiv(3u);

            // Evaluate defer_pc_b256 AFTER Q3 (0 prologue scalar GM scan latency before Q0!)
            const bool defer_pc_b256 = !vec::aiv_has_replay_acc_ge(p, 4u);
            if (defer_pc_b256) {
                // Wait A0 (formally ensures deferred PC(256) finished before reading H_0!) -> 0us wait on a3!
                n12_aic_wait_from_aiv(0u);
                n12_run_ch0_aic_slot<false>(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false);
            } else {
                // Explicit AIV->AIC PC(256)-done sync (fid=8u) before PreloadH0 (guarantees happens-before on pending>=4!)
                n12_aic_wait_from_aiv(8u);
                n12_run_ch0_aic_slot_preload<false>(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false, 0u);
            }
            n12_aic_pub_to_aiv(4u);

            n12_run_ch0_aic_slot_preload<false>(p, gp1, b.kq_buf[1], b.uw_buf[1], blk, false, 1u);
            n12_aic_pub_to_aiv(5u);

            if (use_l1res_o) {
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                __gm__ bf16*          out_0[1] = { to_gm_ptr<bf16>(gp0.output) };
                __gm__ const fp8*     a_0[1]   = { b.sp_ring[0].ws_yg_fp8 };
                __gm__ const uint8_t* sa_0[1]  = { b.sp_ring[0].ws_yg_scale };
                const uint32_t        fid_0[1] = { 2u };
#if MKDA_ENABLE_SEQ_GATHER
                if (has_sg_dst) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
                }
#else
                aic_mxfp8_gemm_l1b_resident_groups_pp128(1u, out_0, a_0, sa_0, fid_0, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
            } else {
                n12_aic_wait_from_aiv(2u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
#endif
            }

            n12_run_ch0_aic_slot_preload<false>(p, gp2, b.kq_buf[0], b.uw_buf[0], blk, false, 3u);
            n12_aic_pub_to_aiv(6u);

            n12_run_ch0_aic_slot_preload<false>(p, gp3, b.kq_buf[1], b.uw_buf[1], blk, false, 5u);
            n12_aic_pub_to_aiv(7u);

            if (use_l1res_o) {
                // ONE L1 W_o preload -> 9 continuous M=128 tiles across O1 + O2 + O3!
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                __gm__ bf16*          out_123[3] = { to_gm_ptr<bf16>(gp1.output), to_gm_ptr<bf16>(gp2.output), to_gm_ptr<bf16>(gp3.output) };
                __gm__ const fp8*     a_123[3]   = { b.sp_ring[1].ws_yg_fp8,      b.sp_ring[2].ws_yg_fp8,      b.sp_ring[3].ws_yg_fp8 };
                __gm__ const uint8_t* sa_123[3]  = { b.sp_ring[1].ws_yg_scale,    b.sp_ring[2].ws_yg_scale,    b.sp_ring[3].ws_yg_scale };
                const uint32_t        fid_123[3] = { 4u, 6u, 7u };
#if MKDA_ENABLE_SEQ_GATHER
                if (has_sg_dst) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(3u, out_123, a_123, sa_123, fid_123, o_n0, o_nt, p.H, p.P, oa_l2);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(3u, out_123, a_123, sa_123, fid_123, o_n0, o_nt, p.H, p.P, oa_l2);
                }
#else
                aic_mxfp8_gemm_l1b_resident_groups_pp128(3u, out_123, a_123, sa_123, fid_123, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
            } else {
                n12_aic_wait_from_aiv(4u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);
                n12_aic_wait_from_aiv(6u);
                aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, !has_sg_dst);
                n12_aic_wait_from_aiv(7u);
                aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);
                n12_aic_wait_from_aiv(6u);
                aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, true);
                n12_aic_wait_from_aiv(7u);
                aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, true);
#endif
            }
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(12u); }
#endif
            return;
        }
#endif
        // V11 Champion Zero-Bubble Schedule (NZ a3 = 305.92 us / 54.6% RF!, ND a3 = 315.60 us, mixed = 318.14 us!):
        //   QKV(0,1,2) || PC(0..3) -> CH0(0,1) -> QKV(3)[disjoint sp3] -> CH0(2) -> O(0)[hides A3!] -> CH0(3) -> O(1,2,3)!
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(12u); }
#endif
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk);
        n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(13u); }
#endif
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk);
        n12_aic_pub_to_aiv(1u);
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp2, b.sp_ring[2], b.raw_buf[2], blk);
        n12_aic_pub_to_aiv(2u);

        n12_aic_wait_from_aiv(0u);  // A0 -> ch0[0]
        n12_run_ch0_aic_slot(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false);
        n12_aic_pub_to_aiv(3u);

        n12_aic_wait_from_aiv(1u);  // A1 -> ch0[1]
        n12_run_ch0_aic_slot(p, gp1, b.kq_buf[1], b.uw_buf[1], blk, false);
        n12_aic_pub_to_aiv(4u);

        // Fire QKV(3) immediately into disjoint sp[3]/raw[3] with ZERO wait for C0!
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp3, b.sp_ring[3], b.raw_buf[3], blk);
        n12_aic_pub_to_aiv(5u);

        n12_aic_wait_from_aiv(3u);  // A2 -> ch0[0] (already ready while QKV3 ran!)
        n12_run_ch0_aic_slot(p, gp2, b.kq_buf[0], b.uw_buf[0], blk, false);
        n12_aic_pub_to_aiv(6u);

        n12_aic_wait_from_aiv(2u);  // C0 -> yg[0] ready (hides C1+A3 latency completely!)
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
#else
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
#endif

        n12_aic_wait_from_aiv(5u);  // A3 -> ch0[1] (ready right as O0 completes!)
        n12_run_ch0_aic_slot(p, gp3, b.kq_buf[1], b.uw_buf[1], blk, false);
        n12_aic_pub_to_aiv(7u);

        // Back-to-back O_proj(1, 2, 3) with W_o 100% L2-pinned and ZERO tail wait!
        n12_aic_wait_from_aiv(4u);  // C1 -> yg[1] ready (already done!)
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);

        n12_aic_wait_from_aiv(6u);  // C2 -> yg[2] ready
        aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, !has_sg_dst);

        n12_aic_wait_from_aiv(7u);  // C3 -> yg[3] ready (finishes before O2 ends!)
        aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, !has_sg_dst);
        if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(12u); }
#else
        aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);

        n12_aic_wait_from_aiv(6u);  // C2 -> yg[2] ready
        aic_run_n12_oproj_m384<WeightND>(gp2, b.sp_ring[2], blk, true);

        n12_aic_wait_from_aiv(7u);  // C3 -> yg[3] ready (finishes before O2 ends!)
        aic_run_n12_oproj_m384<WeightND>(gp3, b.sp_ring[3], blk, true);
#endif
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, gp0.B);
            n12_aiv_pub_to_aic(12u, 0);
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, p.group_b, p.B - p.group_b);
            n12_aiv_pub_to_aic(13u, 1);
        }
#endif
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b256_s6) {
            // Unsplit contiguous-head PC(256) (4 seqs x 12 contiguous 32 KB heads/AIV, 0 inter-group drain!)
            // For a <= 3, defer PC(256) until AFTER Q0 finishes so Q0 gets 100% uncontested cold W_qkv HBM!
            const MegaKdaParams gp_all_256 = slice_n12_group_params(p, 0u, p.B, uniform_2d);
            bool need_pc = false;
            bool has_acc4 = false;
            if (p.replayssm_enabled != 0u) {
                for (uint32_t bb = 0u; bb < 256u; ++bb) {
                    const int32_t av = vec::load_num_acc(p, bb);
                    if (av > 0 &&
                        vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
                        vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
                        need_pc = true;
                        if (av >= 4) {
                            has_acc4 = true;
                            break;
                        }
                    }
                }
            }
            const bool defer_pc_b256 = !has_acc4;
            if ((!defer_pc_b256) && need_pc) {
                vec::aiv_precommit_replay_g1(rub, gp_all_256, 0u, p.N, aiv_id, num_aiv, true, true);
                n12_aiv_pub_to_aic(8u, 11);
            }

            n12_aiv_wait_from_aic(0u, 2);   // QKV0 done (W_qkv now 100% L2-hot!)
            if (defer_pc_b256 && need_pc) {
                vec::aiv_precommit_replay_g1(rub, gp_all_256, 0u, p.N, aiv_id, num_aiv, true, true);
            }
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp0, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp0.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(0u, 3);

            n12_aiv_wait_from_aic(1u, 4);   // QKV1 done
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp1, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(1u, 5);

            n12_aiv_wait_from_aic(4u, 6);   // CH0_0 done -> run C0 to free ch0[0]!
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp0, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, gp0.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(2u, 7);

            n12_aiv_wait_from_aic(2u, 8);   // QKV2 done -> reuse ch0[0] for A2!
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp2, b.sp_ring[2].ws_decay, b.sp_ring[2].ws_beta, b.raw_buf[2], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp2.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);

            n12_aiv_wait_from_aic(5u, 10);  // CH0_1 done -> run C1 to free ch0[1]!
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp1, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(4u, 11);

            n12_aiv_wait_from_aic(3u, 12);  // QKV3 done -> reuse ch0[1] for A3!
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp3, b.sp_ring[3].ws_decay, b.sp_ring[3].ws_beta, b.raw_buf[3], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], gp3.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(5u, 13);

            n12_aiv_wait_from_aic(6u, 14);  // CH0_2 done
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp2, b.sp_ring[2].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[2].ws_yg_fp8, b.sp_ring[2].ws_yg_scale, gp2.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(6u, 15);

            n12_aiv_wait_from_aic(7u, 2);   // CH0_3 done
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp3, b.sp_ring[3].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[3].ws_yg_fp8, b.sp_ring[3].ws_yg_scale, gp3.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(7u, 3);
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) {
                n12_aiv_wait_from_aic(12u, 0);
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
#endif
            return;
        }
#endif

        // Phase 1: 4x64 DRAM-local PC(0..3) (bypass_l2=true, pre_ring_l2=NOTALLOC_KEEP) hidden behind QKV(0..2)!
        if (vec::aiv_has_replay_acc_ge(gp0, 1u)) vec::aiv_precommit_replay_g1(rub, gp0, 0u, p.N, aiv_id, num_aiv, true, true);
        if (vec::aiv_has_replay_acc_ge(gp1, 1u)) vec::aiv_precommit_replay_g1(rub, gp1, 0u, p.N, aiv_id, num_aiv, true, true);
        if (vec::aiv_has_replay_acc_ge(gp2, 1u)) vec::aiv_precommit_replay_g1(rub, gp2, 0u, p.N, aiv_id, num_aiv, true, true);
        if (vec::aiv_has_replay_acc_ge(gp3, 1u)) vec::aiv_precommit_replay_g1(rub, gp3, 0u, p.N, aiv_id, num_aiv, true, true);

        // Phase 2: L2-Hot 2-Slot Ping-Pong StageA/StageB (kq/uw/am stay 100% L2-resident!)
        n12_aiv_wait_from_aic(0u, 2);   // QKV0 done
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp0, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], gp0.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(0u, 3);

        n12_aiv_wait_from_aic(1u, 4);   // QKV1 done
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp1, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], gp1.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(1u, 5);

        n12_aiv_wait_from_aic(3u, 6);   // CH0_0 done -> run C0 to free ch0[0]!
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp0, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, gp0.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(2u, 7);

        n12_aiv_wait_from_aic(2u, 8);   // QKV2 done -> reuse ch0[0] for A2!
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp2, b.sp_ring[2].ws_decay, b.sp_ring[2].ws_beta, b.raw_buf[2], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], gp2.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(3u, 9);

        n12_aiv_wait_from_aic(4u, 10);  // CH0_1 done -> run C1 to free ch0[1]!
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp1, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
            b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, gp1.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(4u, 11);

        n12_aiv_wait_from_aic(5u, 12);  // QKV3 done -> reuse ch0[1] for A3!
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp3, b.sp_ring[3].ws_decay, b.sp_ring[3].ws_beta, b.raw_buf[3], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], gp3.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(5u, 13);

        n12_aiv_wait_from_aic(6u, 14);  // CH0_2 done
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp2, b.sp_ring[2].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[2].ws_yg_fp8, b.sp_ring[2].ws_yg_scale, gp2.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(6u, 15);

        n12_aiv_wait_from_aic(7u, 2);   // CH0_3 done
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp3, b.sp_ring[3].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
            b.sp_ring[3].ws_yg_fp8, b.sp_ring[3].ws_yg_scale, gp3.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(7u, 3);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) {
            n12_aiv_wait_from_aic(12u, 0);
            vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
        }
#endif
    }
}

#if CCE_MEGA_KDA_TU_ROLE == 2
#if defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
// Fast 64-bit 8-way unrolled zero-skipping PC scan (returns 1 if any valid seq has acc > 0, else 0).
// Scans 64B (16 int32 entries) per iteration with zero inner branches on the a0 all-zero fast path.
__aicore__ inline int32_t n12_b128_pc_tier(const MegaKdaParams& p) {
    if (p.replayssm_enabled == 0u || p.num_accepted_tokens == nullptr || p.num_acc_len == 0u) return 0;
    const uint32_t lim = (p.num_acc_len < 128u) ? p.num_acc_len : 128u;
    const bool is_i64 = (p.idx_i64_mask & MKDA_I64_NUM_ACC) != 0u;
    if ((!is_i64) && (lim == 128u) && ((reinterpret_cast<uint64_t>(p.num_accepted_tokens) & 7ull) == 0ull)) {
        __gm__ const uint64_t* acc64 = reinterpret_cast<__gm__ const uint64_t*>(p.num_accepted_tokens);
        for (uint32_t chunk = 0u; chunk < 64u; chunk += 8u) {
            const uint64_t any_nz =
                acc64[chunk] | acc64[chunk + 1u] | acc64[chunk + 2u] | acc64[chunk + 3u] |
                acc64[chunk + 4u] | acc64[chunk + 5u] | acc64[chunk + 6u] | acc64[chunk + 7u];
            if (any_nz != 0ull) {
                const uint32_t b_base = chunk << 1;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t bb = b_base + k;
                    if (vec::load_num_acc(p, bb) > 0 &&
                        vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
                        vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
                        return 1;
                    }
                }
            }
        }
        return 0;
    }
    if (is_i64 && (lim == 128u)) {
        __gm__ const uint64_t* acc64 = reinterpret_cast<__gm__ const uint64_t*>(p.num_accepted_tokens);
        for (uint32_t chunk = 0u; chunk < 128u; chunk += 8u) {
            const uint64_t any_nz =
                acc64[chunk] | acc64[chunk + 1u] | acc64[chunk + 2u] | acc64[chunk + 3u] |
                acc64[chunk + 4u] | acc64[chunk + 5u] | acc64[chunk + 6u] | acc64[chunk + 7u];
            if (any_nz != 0ull) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t bb = chunk + k;
                    if (vec::load_num_acc(p, bb) > 0 &&
                        vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
                        vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
                        return 1;
                    }
                }
            }
        }
        return 0;
    }
    for (uint32_t bb = 0u; bb < lim; ++bb) {
        if (vec::load_num_acc(p, bb) > 0 &&
            vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
            vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
            return 1;
        }
    }
    return 0;
}
#else
// Unified single-scan PC tier (0: !need_pc, 1: light PC acc in 1..3, 2: heavy PC acc>=4):
// AIC and AIV share exact (tier > 0) need_pc predicate; AIC evicts Q1 W_qkv iff (tier != 1).
__aicore__ inline int32_t n12_b128_pc_tier(const MegaKdaParams& p) {
    if (p.replayssm_enabled == 0u) return 0;
    for (uint32_t bb = 0u; bb < 128u; ++bb) {
        const int32_t acc = vec::load_num_acc(p, bb);
        if (acc > 0 &&
            vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
            vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
            return (acc >= 4) ? 2 : 1;
        }
    }
    return 0;
}
#endif
#endif

#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
// In-place group retargeting on a single stack-resident MegaKdaParams (eliminates 2x-3x ~512B stack copies,
// kept noinline to prevent I-cache bloat across AIC/AIV call sites).
static __aicore__ __attribute__((noinline)) void n12_retarget_gp_inplace(
    MegaKdaParams& gp,
    const MegaKdaParams& p,
    uint32_t b0,
    uint32_t bc,
    bool uniform_2d
) {
    gp.B          = bc;
    gp.group_b    = bc;
    gp.group_rows = bc * p.S;
    gp.num_groups = 1u;
    gp.num_slots  = 1u;
    const uint64_t row0 = static_cast<uint64_t>(b0) * p.S;

    gp.hidden       = reinterpret_cast<__gm__ const uint8_t*>(get_x_fp8_ptr(p)) + row0 * p.H;
    gp.hidden_scale = reinterpret_cast<__gm__ const uint8_t*>(get_x_scale_ptr(p)) + row0 * (p.H >> 5);
    gp.output       = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, uniform_2d)) + row0 * p.H;
    gp.hidden_2d_rows         = 0u;
    gp.hidden_is_prequant_fp8 = 1u;
    if (p.ext_output_gate != nullptr) {
        gp.ext_output_gate = to_gm_ptr<const bf16>(p.ext_output_gate) + row0 * p.stride_ext_gate_row;
    }

    const uint32_t im = p.idx_i64_mask;
    gp.conv_state_indices       = n12_adv_idx(p.conv_state_indices, b0, im, MKDA_I64_CONV_IDX);
    gp.conv_idx_len             = n12_sat_sub(p.conv_idx_len, b0);
    const uint32_t ssm_off      = ((p.replayssm_enabled != 0u) || (p.rec_state_is_5d != 0u))
                                      ? b0 : static_cast<uint32_t>(row0);
    gp.ssm_state_indices        = n12_adv_idx(p.ssm_state_indices, ssm_off, im, MKDA_I64_SSM_IDX);
    gp.ssm_idx_len              = n12_sat_sub(p.ssm_idx_len, ssm_off);
    gp.initial_state_indices    = n12_adv_idx(p.initial_state_indices, b0, im, MKDA_I64_INIT_IDX);
    gp.init_idx_len             = n12_sat_sub(p.init_idx_len, b0);
    gp.replayssm_ring_indices   = n12_adv_idx(p.replayssm_ring_indices, b0, im, MKDA_I64_RING_IDX);
    gp.ring_idx_len             = n12_sat_sub(p.ring_idx_len, b0);
    gp.replayssm_track_indices  = n12_adv_idx(p.replayssm_track_indices, b0, im, MKDA_I64_TRACK_IDX);
    gp.replayssm_steps_to_track = n12_adv_idx(p.replayssm_steps_to_track, b0, im, MKDA_I64_TRACK_STEP);
    gp.track_idx_len            = n12_sat_sub(p.track_idx_len, b0);
    gp.num_accepted_tokens      = n12_adv_idx(p.num_accepted_tokens, b0, im, MKDA_I64_NUM_ACC);
    gp.num_acc_len              = n12_sat_sub(p.num_acc_len, b0);
    gp.conv_num_accepted_tokens = n12_adv_idx(p.conv_num_accepted_tokens, b0, im, MKDA_I64_CONV_ACC);
    gp.conv_acc_len             = n12_sat_sub(p.conv_acc_len, b0);
    if (uniform_2d
#if MKDA_ENABLE_SEQ_GATHER
        && (p.seq_gather_src == nullptr)
#endif
#if MKDA_ENABLE_TP
        && (p.tp_world_size <= 1u)
#endif
    ) {
        gp.query_start_loc   = nullptr;
        gp.query_start_loc_b = 0u;
    } else if (p.query_start_loc != nullptr) {
        gp.query_start_loc   = n12_adv_idx(p.query_start_loc, b0, im, MKDA_I64_QSTART_LOC);
        gp.query_start_loc_b = n12_sat_sub(p.query_start_loc_b, b0);
    }
}
#if MKDA_ENABLE_TP
static __aicore__ inline void tp_retarget_gp_ilv(
    MegaKdaParams& gp,
    const MegaKdaParams& p,
    __gm__ uint8_t* meta_base,
    uint32_t b0,
    uint32_t bc,
    bool uniform_2d,
    bool use_ilv
) {
    n12_retarget_gp_inplace(gp, p, b0, bc, uniform_2d);
    if (use_ilv) {
        const uint32_t rem = (p.B > b0) ? (p.B - b0) : 0u;
        gp.idx_i64_mask = p.idx_i64_mask & ~(
            MKDA_I64_CONV_IDX | MKDA_I64_SSM_IDX | MKDA_I64_INIT_IDX |
            MKDA_I64_RING_IDX | MKDA_I64_NUM_ACC | MKDA_I64_CONV_ACC | MKDA_I64_QSTART_LOC);
        if (p.conv_state_indices != nullptr) {
            gp.conv_state_indices = reinterpret_cast<__gm__ const int32_t*>(meta_base + 0ull) + b0;
            gp.conv_idx_len = rem;
        }
        if (p.ssm_state_indices != nullptr) {
            gp.ssm_state_indices = reinterpret_cast<__gm__ const int32_t*>(meta_base + 1024ull) + b0;
            gp.ssm_idx_len = rem;
        }
        if (p.initial_state_indices != nullptr) {
            gp.initial_state_indices = reinterpret_cast<__gm__ const int32_t*>(meta_base + 2048ull) + b0;
            gp.init_idx_len = rem;
        }
        if (p.replayssm_ring_indices != nullptr) {
            const uint64_t r_off = (p.replayssm_ring_indices == p.ssm_state_indices) ? 1024ull : 3072ull;
            gp.replayssm_ring_indices = reinterpret_cast<__gm__ const int32_t*>(meta_base + r_off) + b0;
            gp.ring_idx_len = rem;
        }
        if (p.num_accepted_tokens != nullptr) {
            gp.num_accepted_tokens = reinterpret_cast<__gm__ const int32_t*>(meta_base + 4096ull) + b0;
            gp.num_acc_len = rem;
        }
        if (p.conv_num_accepted_tokens != nullptr) {
            gp.conv_num_accepted_tokens = reinterpret_cast<__gm__ const int32_t*>(meta_base + 5120ull) + b0;
            gp.conv_acc_len = rem;
        }
        if (p.query_start_loc != nullptr) {
            gp.query_start_loc = reinterpret_cast<__gm__ const int32_t*>(meta_base + 6144ull) + b0;
            gp.query_start_loc_b = rem;
        }
    }
}
#endif
#endif

#if MKDA_ENABLE_TP_GEN && (CCE_MEGA_KDA_TU_ROLE == 2)
// T032-M1 standalone out-of-line QKV+Aux for M=256 (B=128 S=4 -> 64x4):
//   29c Dual-M (128+128, 1x W_qkv!) || 2c Triple-Fused Aux (M=128 each = 256 exact!) || blk 31 drains prewarm+k_wait.
//   Compiled ONLY in dedicated *_n12_tp_gen TUs so B=128 S=6 *_n12_tp SASS/L1I is 100% untouched.
template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_n12_qkv_aux_m256_tp(
    const MegaKdaParams& gp,
    const SlotPtrs& sp,
    __gm__ bf16* raw_qkv_bf16,
    uint32_t blk,
    bool allow_fused_aux = false,
    bool allow_bal32 = false,
    bool evict_w_l2 = false,
    bool defer_l0c_drain = false,
    bool wait_prev_l0c = false,
    bool w0_sb_preloaded = false,
    bool aux_prewarmed = false,
    uint32_t k_wait_iter = 0u,
    uint32_t k_wait_fid = 7u
) {
    const uint32_t total_qkv_n   = 3u * gp.P;
    const uint32_t total_nf      = total_qkv_n / FRACTAL_W;
    const uint32_t w_qkv_total_n = 3u * gp.qkv_n_total * HEAD_DIM;
    const bool qkv_sliced        = (gp.qkv_n_total != gp.N) || (gp.qkv_head_offset != 0u);
    const bool d1_29_2_m256 = allow_bal32 && allow_fused_aux && (!qkv_sliced) && (gp.num_cores == 32u) &&
                              (total_nf == 288u) && (gp.group_rows == 256u) &&
                              ((gp.H & 511u) == 0u) && (gp.H >= 512u) && (gp.H <= 8192u) &&
                              (gp.N_pad <= 16u) && (gp.gate_rank == HEAD_DIM) &&
                              ((gp.gate_a_is_nd != 0u) == WeightND);
    if (!d1_29_2_m256) {
        aic_run_n12_qkv_aux_m384<WeightND, true>(
            gp, sp, raw_qkv_bf16, blk, allow_fused_aux, allow_bal32, evict_w_l2,
            defer_l0c_drain, wait_prev_l0c, w0_sb_preloaded, aux_prewarmed, k_wait_iter, k_wait_fid);
        return;
    }
    __gm__ const fp8*     x_fp8  = to_gm_ptr<const fp8>(gp.hidden);
    __gm__ const uint8_t* x_sc   = to_gm_ptr<const uint8_t>(gp.hidden_scale);
    __gm__ const fp8*     w_qkv  = to_gm_ptr<const fp8>(gp.w_qkv);
    __gm__ const uint8_t* sw_qkv = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    const asc_load_l2_cache_mode a_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    const asc_load_l2_cache_mode w_l2 =
        evict_w_l2 ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : select_weight_l2_mode<WeightND, true>(gp);

    if (blk < 29u) {
        const uint32_t wn0 = (blk < 27u) ? (blk * 10u * FRACTAL_W)
                                         : ((270u + (blk - 27u) * 9u) * FRACTAL_W);
        const uint32_t nt  = (blk < 27u) ? (10u * FRACTAL_W) : (9u * FRACTAL_W);
        aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
            l0c0, l0c1,
            x_fp8, x_sc, w_qkv, sw_qkv,
            128u, 128u, wn0, nt, w_qkv_total_n,
            0u, gp.H, gp.H, true, a_l2, w_l2, wait_prev_l0c, 0u,
            w0_sb_preloaded, k_wait_iter, k_wait_fid);
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            raw_qkv_bf16 + wn0, l0c0,
            static_cast<uint16_t>(nt), 128u,
            total_qkv_n, 128u,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        asc_copy_l0c2gm(
            raw_qkv_bf16 + 128ull * total_qkv_n + wn0, l0c1,
            static_cast<uint16_t>(nt), 128u,
            total_qkv_n, 128u,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (defer_l0c_drain) {
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);
        } else {
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_FIX);
        }
    } else if (blk < 31u) {
        const uint32_t r_base = (blk - 29u) * 128u;
        const asc_load_l2_cache_mode aux_w_l2 =
            evict_w_l2 ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : w_l2;
        aic_run_triple_aux_m128_mxfp8<WeightND>(
            gp,
            x_fp8 + static_cast<uint64_t>(r_base) * gp.H,
            x_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
            sp.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
            sp.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
            sp.ws_gate  + static_cast<uint64_t>(r_base) * gp.P,
            a_l2, aux_w_l2,
            aux_prewarmed, k_wait_iter, k_wait_fid);
    } else {
        if (aux_prewarmed) {
            pipe_barrier(PIPE_MTE2);
        }
        if (k_wait_iter != 0u) {
            aic_wait_2aiv<PIPE_S>(k_wait_fid);
        }
    }
}
#endif

#if MKDA_ENABLE_TP && (CCE_MEGA_KDA_TU_ROLE == 2)
#if MKDA_ENABLE_TP_GEN
template <bool WeightND, bool IsTpS4 = false>
#else
template <bool WeightND>
#endif
static __aicore__ __attribute__((noinline)) void aic_tp_prefetch_qkv_aux_weights(
    const MegaKdaParams& gp,
    uint32_t blk,
    int32_t pref_mode
) {
    if ASC_IS_AIC {
        if (pref_mode <= 0) return;
        const asc_load_l2_cache_mode w_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        if (blk < 29u) {
            const uint32_t wn0 = (blk < 27u) ? (blk * 160u) : ((270u + (blk - 27u) * 9u) * 16u);
            const uint32_t nt  = (blk < 27u) ? 160u : 144u;
            __gm__ const fp8*     w_qkv  = to_gm_ptr<const fp8>(gp.w_qkv);
            __gm__ const uint8_t* sw_qkv = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
            const uint64_t b512 = static_cast<uint64_t>(nt) * 512ull;
#if MKDA_ENABLE_TP_GEN
            constexpr uint64_t a256 = (IsTpS4 ? 256ull : 384ull) * 256ull;
#else
            const uint64_t a256 = 384ull * 256ull;
#endif
            __cbuf__ fp8*  b0_l1 = l1_ptr<fp8>(0ull);
            __cbuf__ e8m0* sb_l1 = l1_ptr<e8m0>(2ull * b512 + 2ull * a256);

            if (pref_mode == 1) {
                // FULL linear contiguous shared-L2 warm for BOTH WeightND & WeightNZ (100% peak sequential HBM BW!)
                __cbuf__ uint8_t* s0 = l1_ptr<uint8_t>(b512);
                __cbuf__ uint8_t* s1 = l1_ptr<uint8_t>(b512 + 114688ull);
                __gm__ uint8_t* w_base =
                    reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(w_qkv)) +
                    static_cast<uint64_t>(wn0) * 7168ull;
                const uint32_t tot_b = nt * 7168u;
                uint32_t slot = 0u;
                for (uint32_t off = 0u; off < tot_b; off += 114688u) {
                    const uint32_t len = ((tot_b - off) < 114688u) ? (tot_b - off) : 114688u;
                    asc_copy_gm2l1_align(
                        (slot == 0u) ? s0 : s1, w_base + off,
                        1u, len, 0u, 0u, false, w_l2, static_cast<uint64_t>(len), len);
                    slot ^= 1u;
                }
            } else if (pref_mode == 2) {
                // HALF linear contiguous warm (~7 us, fits inside K-slice wAG0_K0!)
                if constexpr (WeightND) {
                    __cbuf__ fp8* s0 = l1_ptr<fp8>(b512);
                    __cbuf__ fp8* s1 = l1_ptr<fp8>(b512 + b512);
                    for (uint32_t ki = 1u; ki < 7u; ++ki) {
                        aic_mxfp8_load_w_data_only<true, true>(
                            (ki & 1u) ? s0 : s1, w_qkv, wn0, nt, nt, 4608u, ki * 512u, 512u, 7168u, w_l2);
                    }
                } else {
                    // WeightNZ first half of buffer IS exact K=0..3584 -> 100% linear contiguous across 29 cores!
                    __cbuf__ uint8_t* s0 = l1_ptr<uint8_t>(b512);
                    __cbuf__ uint8_t* s1 = l1_ptr<uint8_t>(b512 + 114688ull);
                    __gm__ uint8_t* w_base =
                        reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(w_qkv)) +
                        static_cast<uint64_t>(wn0) * 3584ull;
                    const uint32_t tot_b = nt * 3584u;
                    uint32_t slot = 0u;
                    for (uint32_t off = 0u; off < tot_b; off += 114688u) {
                        const uint32_t len = ((tot_b - off) < 114688u) ? (tot_b - off) : 114688u;
                        asc_copy_gm2l1_align(
                            (slot == 0u) ? s0 : s1, w_base + off,
                            1u, len, 0u, 0u, false, w_l2, static_cast<uint64_t>(len), len);
                        slot ^= 1u;
                    }
                }
            }
            aic_mxfp8_load_w_data_only<WeightND, true>(
                b0_l1, w_qkv, wn0, nt, nt, 4608u, 0u, 512u, 7168u, w_l2);
            aic_mxfp8_load_scale_dn2nz(
                sb_l1, sw_qkv, wn0, nt, 0u, 7168u, 7168u, w_l2);
        } else if (pref_mode == 1 || pref_mode == 2 || pref_mode == 4) {
            __cbuf__ uint8_t* s0 = l1_ptr<uint8_t>(0ull);
            __cbuf__ uint8_t* s1 = l1_ptr<uint8_t>(65536ull);
            const uint32_t n_fa = (pref_mode == 2) ? 7u : 14u;
            if (blk == 29u) {
                __gm__ uint8_t* p_fa  = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(to_gm_ptr<const fp8>(gp.w_fa)));
                __gm__ uint8_t* p_sfa = const_cast<__gm__ uint8_t*>(to_gm_ptr<const uint8_t>(gp.w_fa_scale));
                __gm__ uint8_t* p_b   = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(to_gm_ptr<const fp8>(gp.w_beta)));
                __gm__ uint8_t* p_sb  = const_cast<__gm__ uint8_t*>(to_gm_ptr<const uint8_t>(gp.w_beta_scale));
                for (uint32_t c = 0u; c < n_fa; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_fa + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
                asc_copy_gm2l1_align(s0, p_sfa, 1u, 28672u, 0u, 0u, false, w_l2, 28672ull, 28672u);
                asc_copy_gm2l1_align(s1, p_b, 1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                const uint32_t wb_rem = WeightND ? 20480u : 49152u;
                asc_copy_gm2l1_align(s0, p_b + 65536ull, 1u, wb_rem, 0u, 0u, false, w_l2, static_cast<uint64_t>(wb_rem), wb_rem);
                asc_copy_gm2l1_align(s1, p_sb, 1u, 2688u, 0u, 0u, false, w_l2, 2688ull, 2688u);
            } else if (blk == 30u) {
                __gm__ uint8_t* p_ga  = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(to_gm_ptr<const fp8>(gp.w_gate_a)));
                __gm__ uint8_t* p_sga = const_cast<__gm__ uint8_t*>(to_gm_ptr<const uint8_t>(gp.w_gate_a_scale));
                for (uint32_t c = 0u; c < n_fa; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_ga + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
                asc_copy_gm2l1_align(s0, p_sga, 1u, 28672u, 0u, 0u, false, w_l2, 28672ull, 28672u);
            } else if (blk == 31u) {
                __gm__ uint8_t* p_fb = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(gp.w_fb)));
                __gm__ uint8_t* p_gb = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bf16*>(to_gm_ptr<const bf16>(gp.w_gate_b)));
                for (uint32_t c = 0u; c < 6u; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_fb + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
                for (uint32_t c = 0u; c < 6u; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_gb + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
            }
        }
    }
}
#endif

#if MKDA_ENABLE_TP_GEN
template <bool WeightND, uint32_t TpMode = 0u>
#else
template <bool WeightND>
#endif
static __aicore__ __attribute__((noinline)) void run_n12_g2_2ch0_zbaic(
    const MegaKdaParams& p,
    const N12Ch0Bufs& b,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv,
    bool uniform_2d
#if MKDA_ENABLE_TP
    , bool defer_aiv_dcci = false
#endif
) {
#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    const uint32_t b0_1 = p.group_b;
    const uint32_t bc0  = (p.group_b < p.B) ? p.group_b : p.B;
    const uint32_t bc1  = (p.B > b0_1) ? ((p.B - b0_1 < p.group_b) ? (p.B - b0_1) : p.group_b) : 0u;
    // TP8 (N=12) fast paths (TpMode: 0=B128 S6, 1=B128 S4, 2=B64 S8):
    //   Strict MKDA_ENABLE_TP_GEN isolation guarantees B=128 S=6 (*_n12_tp) SASS/L1I is 100% identical to v6.6-RC11.
#if MKDA_ENABLE_TP_GEN
    constexpr uint32_t TP_S      = (TpMode == 1u) ? 4u : ((TpMode == 2u) ? 8u : 6u);
    constexpr uint32_t TP_B      = (TpMode == 2u) ? 64u : 128u;
    constexpr uint32_t TP_BC     = (TpMode == 2u) ? 32u : 64u;
    constexpr uint32_t TP_BLOCAL = (TpMode == 2u) ? 8u : 16u;
    constexpr bool IS_M256_TP    = (TpMode == 1u) || (TpMode == 2u);
    const bool is_b128_s6 = uniform_2d && (p.N == 12u) && (p.B == TP_B) &&
                            (bc0 == TP_BC) && (bc1 == TP_BC) && (p.S == TP_S);
#else
    const bool is_b128_s6 = uniform_2d && (p.N == 12u) && (p.B == 128u) &&
                            (bc0 == 64u) && (bc1 == 64u) && (p.S == 6u);
#endif
    const bool split_ep = is_b128_s6 ? false : (bc1 == 64u);
#if MKDA_ENABLE_SEQ_GATHER
#if MKDA_ENABLE_TP
    const bool has_tp     = (p.tp_world_size > 1u);
    const bool has_sg_src = (!has_tp) && (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (!has_tp) && (p.seq_gather_dst != nullptr);
    const bool tp_sym_modes = ((p.seq_gather_src == nullptr) == (p.seq_gather_dst == nullptr));
    const bool use_tp_ilv = has_tp && is_b128_s6 && tp_sym_modes &&
                            (p.B == p.tp_world_size * p.tp_b_local) && ((p.tp_b_local & 1u) == 0u) &&
                            (p.tp_b_out_local == p.tp_b_local) && (p.tp_b_out_local <= 64u) &&
                            (num_aiv >= p.tp_world_size + 7u);
    const bool use_split_rs0 = has_tp && (num_aiv == 64u) && (p.tp_world_size <= 8u);
    const bool use_rc4_tilepipe = use_tp_ilv && use_split_rs0 &&
                                  (p.seq_gather_src == nullptr) && (p.seq_gather_dst == nullptr) &&
#if MKDA_ENABLE_TP_GEN
                                  (p.tp_world_size == 8u) && (p.tp_b_local == TP_BLOCAL) &&
                                  (p.S == TP_S) && (p.P == 1536u) && (p.H == 7168u) &&
#else
                                  (p.tp_world_size == 8u) && (p.tp_b_local == 16u) &&
                                  (p.S == 6u) && (p.P == 1536u) && (p.H == 7168u) &&
#endif
                                  (p.num_cores == 32u);
    __gm__ uint8_t* tp_meta_base = reinterpret_cast<__gm__ uint8_t*>(b.raw_buf[2]);
#else
    const bool has_sg_src = (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.seq_gather_dst != nullptr);
#endif
    const asc_store_l2_cache_mode sg_o_l2 =
        has_sg_dst ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#endif
    // v6.6-RC11 S4a-1: Defer 512B stack copy (gp = p) off AIV's critical prologue (0 -> AG0)!
    // AIC copies inside its 15-26 us wAG0_bub slack; AIV copies after AG0/AG1 inside hidden Q0/Q1!
    MegaKdaParams gp;
#if MKDA_ENABLE_TP
    // v6.6-RC6 Production Schedule (Mode B TP8 B=128 S=6 N=12):
    //   - tier 0 (a0):    64-AIV K-slice AG0(K0=2048) || Q0 + L1 b0+sb preload (pref=3)
    //   - tier 1 (a1..3): 64-AIV K-slice AG0(K0=2048) || Q0 + L1 b0+sb (pref=3) + hole-compacted PC(128) (ND & NZ)
    //   - tier 2 (a4..6): 16-AIV contiguous AG0+AG1 (L2-hot AG1 flag, 0 sync_inter skew) || 48-AIV hole-compacted PC(128) (87.5/12.5) + pref=3
    //   - Mid-pipe (all): Slim AIC ssm_state_indices-only DCCI after Q1 + hole-compacted CubeH0 (CH0/CH1)
    //   - Tail (all):     L2-resident O_proj -> sym_partial (NORMAL_LAST_VICTIM) + 3-stage RC5-D1 RS (T0 | T1..T3 | T4+T5)
    uint32_t tp_uniform_acc = 0u;
#if MKDA_ENABLE_TP_GEN
    const int32_t tp_pc_tier = (has_tp && is_b128_s6)
        ? ((TpMode == 2u) ? n12_b64_pc_tier_tp(p, &tp_uniform_acc) : n12_b128_pc_tier_tp(p, &tp_uniform_acc))
        : 0;
#else
    const int32_t tp_pc_tier = (has_tp && is_b128_s6) ? n12_b128_pc_tier_tp(p, &tp_uniform_acc) : 0;
#endif
    const bool tp_can_qkv_opt = use_rc4_tilepipe &&
                                (p.qkv_n_total == p.N) && (p.qkv_head_offset == 0u) &&
                                (p.N_pad <= 16u) && (p.gate_rank == HEAD_DIM) &&
                                ((p.gate_a_is_nd != 0u) == WeightND);
    int32_t eff_pref_mode = 0;
    uint32_t eff_kslice_k0 = 0u;
    if (tp_can_qkv_opt) {
        if (tp_pc_tier == 0 || tp_pc_tier == 1) {
            // v6.6-RC10: Tier-0/1 uses pref_mode=4 (L1 b0+sb on blk<29 + L2 warm of 2.75 MB Aux weights on blk 29..31
            // during wAG0_bub -> eliminates cold Q0_aux tail on ND & NZ without touching Tier-2 sync_inter(12)!).
            eff_pref_mode = 4;
            eff_kslice_k0 = 2048u;
        } else if (tp_pc_tier == 2) {
            eff_pref_mode = 3;
            eff_kslice_k0 = 0u;
        }
    }
    const bool tp_can_compact_pc = use_rc4_tilepipe &&
                                   (p.rec_state_is_bf16 == 1u) &&
                                   (p.replayssm_track_indices == nullptr) &&
                                   (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
#if MKDA_ENABLE_TP_GEN
    const bool use_conc_ag_pc = (TpMode != 2u) && tp_can_compact_pc && (tp_pc_tier == 2);
#else
    const bool use_conc_ag_pc = tp_can_compact_pc && (tp_pc_tier == 2);
#endif
    // v6.6-RC11 S4a-2: 1-to-1 Paired AIC blk <-> AIV {2*blk, 2*blk+1} in StA/CH/C!
    // Deletes 4 global 64-AIV asc_sync_inter barriers (StA0_bar, StA1_bar, wCH0_bub, wCH1_bub)!
    const bool use_paired_ch0 = has_tp && is_b128_s6 && (p.num_cores == 32u) && (num_aiv == 64u);
#if MKDA_ENABLE_TP_GEN
    const bool use_paired_b32 = (TpMode == 2u) && use_paired_ch0;
#endif
#endif

    if ASC_IS_AIC {
        gp = p;
        // Q0/Q1 only need hidden/hidden_scale/B/group_rows (no index ptrs); update directly without full retarget.
        gp.B          = bc0;
        gp.group_b    = bc0;
        gp.group_rows = bc0 * p.S;
        gp.num_groups = 1u;
        gp.num_slots  = 1u;
        gp.hidden       = get_x_fp8_ptr(p);
        gp.hidden_scale = get_x_scale_ptr(p);
        gp.hidden_2d_rows         = 0u;
        gp.hidden_is_prequant_fp8 = 1u;
#if MKDA_ENABLE_TP
        if (eff_pref_mode > 0) {
#if MKDA_ENABLE_TP_GEN
            aic_tp_prefetch_qkv_aux_weights<WeightND, IS_M256_TP>(gp, blk, eff_pref_mode);
#else
            aic_tp_prefetch_qkv_aux_weights<WeightND>(gp, blk, eff_pref_mode);
#endif
        }
        if (use_conc_ag_pc) {
            if (blk == 0u) { AscendC::CrossCoreWaitFlag<4, PIPE_S>(5u); }
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            asc_sync_inter_arrive(PIPE_MTE2, 12);
            asc_sync_inter_wait(PIPE_S, 12);
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        } else if (has_tp || has_sg_src) {
            n12_aic_wait_from_aiv(5u);
        }
#if MKDA_ENABLE_TP_GEN
        if constexpr (IS_M256_TP) {
            aic_run_n12_qkv_aux_m256_tp<WeightND>(
                gp, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false,
                eff_pref_mode > 0, (eff_pref_mode == 1 || eff_pref_mode == 4),
                eff_kslice_k0 >> 9, 7u);
        } else {
            aic_run_n12_qkv_aux_m384<WeightND, true>(
                gp, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false,
                eff_pref_mode > 0, (eff_pref_mode == 1 || eff_pref_mode == 4),
                eff_kslice_k0 >> 9, 7u);
        }
#else
        aic_run_n12_qkv_aux_m384<WeightND, true>(
            gp, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false,
            eff_pref_mode > 0, (eff_pref_mode == 1 || eff_pref_mode == 4),
            eff_kslice_k0 >> 9, 7u);
#endif
#elif MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(5u); }
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false);
#else
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false);
#endif
        n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_TP
        const int32_t b128_pc_tier = (has_tp && is_b128_s6) ? tp_pc_tier : (is_b128_s6 ? n12_b128_pc_tier(p) : 0);
#else
        const int32_t b128_pc_tier = is_b128_s6 ? n12_b128_pc_tier(p) : 0;
#endif
        const uint64_t row1 = static_cast<uint64_t>(b0_1) * p.S;
        gp.B            = bc1;
        gp.group_b      = bc1;
        gp.group_rows   = bc1 * p.S;
        gp.hidden       = reinterpret_cast<__gm__ const uint8_t*>(get_x_fp8_ptr(p)) + row1 * p.H;
        gp.hidden_scale = reinterpret_cast<__gm__ const uint8_t*>(get_x_scale_ptr(p)) + row1 * (p.H >> 5);
#if MKDA_ENABLE_TP
        if (use_conc_ag_pc) {
            aic_wait_l2_flag_eq1(reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12288ull));
        } else if (has_tp || has_sg_src) {
            n12_aic_wait_from_aiv(6u);
        }
#elif MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(6u); }
#endif
        // T017: Evict W_qkv on Q1 for all B=128 S=6/S=4 & B=64 S=8 modes to stop the 110+ MB L2 Victim storm.
#if MKDA_ENABLE_TP_GEN
        if constexpr (IS_M256_TP) {
            aic_run_n12_qkv_aux_m256_tp<WeightND>(gp, b.sp_ring[1], b.raw_buf[1], blk, is_b128_s6, is_b128_s6, is_b128_s6, false, is_b128_s6);
        } else {
            aic_run_n12_qkv_aux_m384<WeightND, true>(gp, b.sp_ring[1], b.raw_buf[1], blk, is_b128_s6, is_b128_s6, is_b128_s6, false, is_b128_s6);
        }
#else
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp, b.sp_ring[1], b.raw_buf[1], blk, is_b128_s6, is_b128_s6, is_b128_s6, false, is_b128_s6);
#endif
        n12_aic_pub_to_aiv(1u);

#if MKDA_ENABLE_TP
        if (use_tp_ilv) {
            if (is_b128_s6) {
                // AIC CubeH0 only reads ssm_state_indices (8 cache lines at tp_meta_base + 1024B).
                // v6.6-RC11 S4a-1: Use scalar DSB_DDR (not asc_sync()/PIPE_ALL) so CH0 H_a L1 preload
                // overlaps with Q1 PIPE_M/FIX drain (~3.8 us wPC_bub eliminated on all cases!).
                if (p.ssm_state_indices != nullptr) {
                    gm_dcache_invalidate_range(tp_meta_base + 1024ull, static_cast<uint64_t>(p.B) * 4ull);
                    dsb(mem_dsb_t::DSB_DDR);
                }
            } else {
                tp_invalidate_meta_tight(tp_meta_base, p);
            }
        }
#endif
        if (is_b128_s6) {
#if MKDA_ENABLE_TP
            if (use_tp_ilv) {
                gp.B = bc0;
                gp.group_b = bc0;
                gp.group_rows = bc0 * p.S;
                gp.idx_i64_mask = p.idx_i64_mask & ~MKDA_I64_SSM_IDX;
                if (p.ssm_state_indices != nullptr) {
                    gp.ssm_state_indices = reinterpret_cast<__gm__ const int32_t*>(tp_meta_base + 1024ull);
                    gp.ssm_idx_len = p.B;
                }
            } else {
                tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, bc0, true, false);
            }
#else
            n12_retarget_gp_inplace(gp, p, 0u, bc0, true);
#endif
            // Wave-D8-1: When PC(128) runs, wait fid=4 -> preload 4 L1 slots of H_a(gp0) during StageA(gp0) -> wait KQ(gp0) on fid=0!
            // When !need_pc (a=0), StageA(gp0) is already done before Q1 ends -> keep direct wait(0)+slot to avoid 4-slot preload startup delay!
            if (b128_pc_tier > 0) {
                n12_aic_wait_from_aiv(4u);
#if MKDA_ENABLE_TP
                n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, 0u, use_paired_ch0);
#else
                n12_run_ch0_aic_slot_preload<false>(p, gp, b.kq_buf[0], b.uw_buf[0], blk, false, 0u);
#endif
            } else {
                n12_aic_wait_from_aiv(0u);
#if MKDA_ENABLE_TP
                n12_run_ch0_aic_slot<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, use_paired_ch0);
#else
                n12_run_ch0_aic_slot<false>(p, gp, b.kq_buf[0], b.uw_buf[0], blk, false);
#endif
            }
            n12_aic_pub_to_aiv(2u);
#if MKDA_ENABLE_TP
            if (use_tp_ilv) {
                gp.B = bc1;
                gp.group_b = bc1;
                gp.group_rows = bc1 * p.S;
                if (p.ssm_state_indices != nullptr) {
                    gp.ssm_state_indices = reinterpret_cast<__gm__ const int32_t*>(tp_meta_base + 1024ull) + b0_1;
                    gp.ssm_idx_len = (p.B > b0_1) ? (p.B - b0_1) : 0u;
                }
            } else {
                tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, true, false);
            }
            n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[1], b.uw_buf[1], blk, false, 1u, use_paired_ch0);
#else
            n12_retarget_gp_inplace(gp, p, b0_1, bc1, true);
            n12_run_ch0_aic_slot_preload<false>(p, gp, b.kq_buf[1], b.uw_buf[1], blk, false, 1u);
#endif
            n12_aic_pub_to_aiv(3u);
        } else {
#if MKDA_ENABLE_TP
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, bc0, uniform_2d, use_tp_ilv);
            n12_aic_wait_from_aiv(0u);
            n12_run_ch0_aic_slot(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false);
            n12_aic_pub_to_aiv(2u);
            tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, uniform_2d, use_tp_ilv);
            n12_aic_wait_from_aiv(1u);
            n12_run_ch0_aic_slot(gp, gp, b.kq_buf[1], b.uw_buf[1], blk, false);
#else
            n12_retarget_gp_inplace(gp, p, 0u, bc0, uniform_2d);
            n12_aic_wait_from_aiv(0u);
            n12_run_ch0_aic_slot(p, gp, b.kq_buf[0], b.uw_buf[0], blk, false);
            n12_aic_pub_to_aiv(2u);
            n12_retarget_gp_inplace(gp, p, b0_1, bc1, uniform_2d);
            n12_aic_wait_from_aiv(1u);
            n12_run_ch0_aic_slot(p, gp, b.kq_buf[1], b.uw_buf[1], blk, false);
#endif
            n12_aic_pub_to_aiv(3u);
        }

        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
        const uint32_t gr0 = bc0 * p.S;
        const uint32_t gr1 = bc1 * p.S;
#if MKDA_ENABLE_TP_GEN
        constexpr uint32_t O_TPG = IS_M256_TP ? 2u : 3u;
        constexpr uint32_t O_GR  = IS_M256_TP ? 256u : 384u;
        const bool use_l1res_o_pp128 = is_b128_s6 && (!split_ep) && (o_nt > 0u) && (o_nt <= 256u) &&
            (gr0 == O_GR) && (gr1 == O_GR) &&
            (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
            aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
#else
        const bool use_l1res_o_pp128 = is_b128_s6 && (!split_ep) && (o_nt > 0u) && (o_nt <= 256u) &&
            (gr0 == 384u) && (gr1 == 384u) &&
            (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
            aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
#endif
        if (use_l1res_o_pp128) {
            const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            // T017: W_o (11.35 MB) is 100% L1-resident across all O0+O1 tiles (preloaded during C0 wait); bypass L2.
            const asc_load_l2_cache_mode w_l2  = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
            aic_mxfp8_preload_l1b_full<WeightND>(
                to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
            // Continuous 2-group (6-tile for S=6, 4-tile for S=4) L1-Resident W_o pipeline across O0 + O1
            __gm__ bf16*          out_base  = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, uniform_2d));
            __gm__ bf16*          out_01[2] = { out_base, out_base + static_cast<uint64_t>(gr0) * p.H };
            __gm__ const fp8*     a_01[2]   = { b.sp_ring[0].ws_yg_fp8,      b.sp_ring[1].ws_yg_fp8 };
            __gm__ const uint8_t* sa_01[2]  = { b.sp_ring[0].ws_yg_scale,    b.sp_ring[1].ws_yg_scale };
            const uint32_t        fid_01[2] = { 2u, 3u };
#if MKDA_ENABLE_TP
            const uint32_t        pub_01[2] = { 5u, 0xFFFFFFFFu };
            uint32_t              pub_6[6]  = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
            uint32_t              tile_pub_mask = 0u;
            uint32_t              mid_sync_tile = 0xFFFFFFFFu;
            if (use_rc4_tilepipe) {
#if MKDA_ENABLE_TP_GEN
                if constexpr (IS_M256_TP) {
                    // T032-M1/M2b-1 (4 tiles: B=128 S=4 / B=64 S=8): T0 (16r, ZBAIC 0-stall fid=5u) | T1+T2 (32r, mid-sync fid=7u) | T3 (16r, end-sync fid=6u)
                    pub_6[0] = 5u;
                    pub_6[2] = 7u;
                    tile_pub_mask = (1u << 0) | (1u << 2);
                    mid_sync_tile = 2u;
                } else {
                    // RC5-D1 (B=128 S=6, 6 tiles): T0 (16r, ZBAIC 0-stall fid=5u) | T1+T2+T3 (48r, mid-sync fid=7u) | T4+T5 (32r, end-sync fid=6u)
                    pub_6[0] = 5u;
                    pub_6[3] = 7u;
                    tile_pub_mask = (1u << 0) | (1u << 3);
                    mid_sync_tile = 3u;
                }
#else
                // RC5-D1: T0 (16r, ZBAIC 0-stall fid=5u) | T1+T2+T3 (48r, mid-sync fid=7u) | T4+T5 (32r, end-sync fid=6u)
                pub_6[0] = 5u;
                pub_6[3] = 7u;
                tile_pub_mask = (1u << 0) | (1u << 3);
                mid_sync_tile = 3u;
#endif
            }
            const uint32_t*       pub_ptr   = use_rc4_tilepipe ? pub_6 : (has_tp ? pub_01 : nullptr);
#if MKDA_ENABLE_TP_GEN
            if (has_sg_dst || has_tp) {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, O_TPG>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2, pub_ptr, tile_pub_mask, mid_sync_tile, blk);
            } else {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN, O_TPG>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2, pub_ptr, tile_pub_mask, mid_sync_tile, blk);
            }
#else
            if (has_sg_dst || has_tp) {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2, pub_ptr, tile_pub_mask, mid_sync_tile, blk);
            } else {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2, pub_ptr, tile_pub_mask, mid_sync_tile, blk);
            }
#endif
#elif MKDA_ENABLE_SEQ_GATHER
            if (has_sg_dst) {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
            } else {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
            }
#else
            aic_mxfp8_gemm_l1b_resident_groups_pp128(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
        } else {
            const uint32_t h0_0 = (gr0 > 256u) ? dev_ceil_align((gr0 + 1u) / 2u, FRACTAL_W) : gr0;
            const uint32_t h0_1 = (gr1 > 256u) ? dev_ceil_align((gr1 + 1u) / 2u, FRACTAL_W) : gr1;
            const uint32_t m_max_pad = dev_ceil_align((h0_0 > h0_1) ? h0_0 : h0_1, FRACTAL_W);
            const bool use_l1res_o = is_b128_s6 && (!split_ep) && (o_nt > 0u) && (o_nt <= 256u) &&
                (gr0 > 1u) && (gr1 > 1u) && (m_max_pad <= 192u) &&
                (static_cast<uint64_t>(m_max_pad) * static_cast<uint64_t>(o_nt) * 4ull <= 262144ull) &&
                aic_mxfp8_can_l1b_resident(m_max_pad, o_nt, p.P);
            if (use_l1res_o) {
                const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
                const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                __gm__ bf16* out_base = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, uniform_2d));
                n12_aic_wait_from_aiv(2u);
                bool l0c_busy = false;
                for (uint32_t g_i = 0u; g_i < 2u; ++g_i) {
                    if (g_i == 1u) {
#if MKDA_ENABLE_TP
                        if (has_tp) { n12_aic_pub_to_aiv(5u); }
#endif
                        n12_aic_wait_from_aiv(3u);
                    }
                    const uint32_t gr_c = (g_i == 0u) ? gr0 : gr1;
                    const SlotPtrs& sp_c = b.sp_ring[g_i];
                    __gm__ bf16* out_g = out_base + ((g_i == 0u) ? 0ull : static_cast<uint64_t>(gr0) * p.H);
                    const bool two_p = (gr_c > 256u);
                    const uint32_t hr0 = two_p ? dev_ceil_align((gr_c + 1u) / 2u, FRACTAL_W) : gr_c;
                    const uint32_t np  = two_p ? 2u : 1u;
                    for (uint32_t mp = 0u; mp < np; ++mp) {
                        const uint32_t r_base = (mp == 0u) ? 0u : hr0;
                        const uint32_t hr = (mp == 0u) ? hr0 : (gr_c - hr0);
                        const uint32_t mp_pad = dev_ceil_align(hr, FRACTAL_W);
                        aic_mxfp8_gemm_l1b_resident_to_l0c<false>(
                            l0c0,
                            sp_c.ws_yg_fp8   + static_cast<uint64_t>(r_base) * p.P,
                            sp_c.ws_yg_scale + static_cast<uint64_t>(r_base) * (p.P >> 5),
                            hr, mp_pad, o_nt, 0u, p.P, p.P, true, oa_l2, l0c_busy, 0u);
                        pipe_sync<PIPE_M, PIPE_FIX>(0u);
                        asc_copy_l0c2gm(
                            out_g + static_cast<uint64_t>(r_base) * p.H + o_n0, l0c0,
                            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(hr),
                            p.H, static_cast<uint16_t>(mp_pad),
#if MKDA_ENABLE_SEQ_GATHER
                            sg_o_l2,
#else
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
#endif
                            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                        l0c_busy = true;
                    }
                }
                if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
                pipe_barrier(PIPE_FIX);
            } else {
                n12_retarget_gp_inplace(gp, p, 0u, bc0, uniform_2d);
                n12_aic_wait_from_aiv(2u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp, b.sp_ring[0], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp, b.sp_ring[0], blk, true);
#endif
#if MKDA_ENABLE_TP
                if (has_tp) { n12_aic_pub_to_aiv(5u); }
#endif

                if (split_ep) {
                    n12_aic_oproj_epilogue_split<WeightND>(p, b0_1, bc1, uniform_2d, b.sp_ring[1], blk, 3u, 4u);
                } else {
                    n12_retarget_gp_inplace(gp, p, b0_1, bc1, uniform_2d);
                    n12_aic_wait_from_aiv(3u);
#if MKDA_ENABLE_SEQ_GATHER
                    aic_run_n12_oproj_m384<WeightND>(gp, b.sp_ring[1], blk, !has_sg_dst);
#else
                    aic_run_n12_oproj_m384<WeightND>(gp, b.sp_ring[1], blk, true);
#endif
                }
            }
        }
#if MKDA_ENABLE_TP
        if (has_tp) {
            if (use_split_rs0) {
                // Global AIC-only barrier after O1 -> wake AIV 0..7 immediately while AIV 8..63 run RS0!
                pipe_barrier(PIPE_FIX);
                asc_sync_inter_arrive(PIPE_FIX, 15);
                asc_sync_inter_wait(PIPE_S, 15);
                if (blk < 4u) {
                    aic_notify_2aiv<PIPE_S>(6u);
                }
            } else {
                n12_aic_pub_to_aiv(6u);
            }
        }
#endif
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(5u); }
#endif
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
#if MKDA_ENABLE_TP
        if (use_conc_ag_pc) {
            // Concurrent 16-AIV contiguous AG0+AG1 (AIV 0..15) || 48-AIV hole-compacted PC(128) (AIV 16..63), 87.5%/12.5% (7/8)!
            // When input is BF16, run 64-AIV balanced ping-pong local quantization FIRST -> skip subgroup barrier #1!
            const bool conc_prequant_bf16 = ((p.seq_gather_flags & MKDA_SG_SRC_IS_BF16) != 0u);
            if (aiv_id < 16u) {
                icache_preload_fn<6u>(&vec::aiv_tp_g2_conc_ag01);
            } else {
                icache_preload_fn<5u>(&vec::aiv_precommit_replay_tp_compact);
            }
            if (conc_prequant_bf16) {
                vec::aiv_tp_g2_quant_local_bf16_all64(p, tp_meta_base, bc0, aiv_id, num_aiv);
            }
            if (aiv_id < 16u) {
                vec::aiv_tp_g2_conc_ag01(p, tp_meta_base, bc0, b0_1, bc1, aiv_id, conc_prequant_bf16, defer_aiv_dcci);
                if (defer_aiv_dcci) {
                    tp_dcci_pc_meta_and_alog(p);
                }
                vec::aiv_precommit_replay_tp_compact(rub, p, aiv_id, 16u, 7u, 8u, true, tp_uniform_acc);
            } else {
                if (defer_aiv_dcci) {
                    tp_dcci_pc_meta_and_alog(p);
                }
                vec::aiv_precommit_replay_tp_compact(rub, p, aiv_id - 16u, 48u, 7u, 8u, false, tp_uniform_acc);
            }
            // Single global 64-AIV rejoin + publish PC complete (fid=4u) before AIC starts CH0(0)!
            n12_aiv_pub_to_aic(4u, 10);
            // Clear 17x64B subgroup barrier lines safely AFTER all 16 AIVs exited tp_sub16_barrier
            if (aiv_id < 17u) {
                __ubuf__ uint64_t* ub_z = ub_ptr<uint64_t>(256ull);
                ub_z[0] = 0ull;
                asc_ub_dcci_single(ub_z);
                asc_sync();
                pipe_sync<PIPE_S, PIPE_MTE3>(2u);
                asc_copy_ub2gm_align(
                    tp_meta_base + 8192ull + static_cast<uint64_t>(aiv_id) * 64ull,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub_z),
                    1u, 64u, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 64ull, 64ull);
            }
            tp_invalidate_meta_tight(tp_meta_base, p);
            gp = p;
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, bc0, true, use_tp_ilv);
            icache_preload_fn<6u>(&vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>);
            n12_aiv_wait_from_aic(0u, 2);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], bc0, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP_GEN
                , 0u, 0u, false, use_paired_b32
#endif
            );
            if (use_paired_ch0) {
                pipe_barrier(PIPE_MTE3);
                aiv_notify_aic<PIPE_MTE3>(0u);
            } else {
                n12_aiv_pub_to_aic(0u, 3);
            }

            tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, true, use_tp_ilv);
            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], bc1, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP_GEN
                , 0u, 0u, false, use_paired_b32
#endif
            );
            if (use_paired_ch0) {
                pipe_barrier(PIPE_MTE3);
                aiv_notify_aic<PIPE_MTE3>(1u);
            } else {
                n12_aiv_pub_to_aic(1u, 5);
            }
        } else {
        if (has_tp) {
            const bool bf16_2ph_t0 = (tp_pc_tier == 0);
            vec::aiv_tp_g2_prep_and_ag0(p, tp_meta_base, bc0, use_tp_ilv, aiv_id, num_aiv, eff_kslice_k0, bf16_2ph_t0, defer_aiv_dcci);
            n12_aiv_pub_to_aic(5u, 11);
            if (eff_kslice_k0 > 0u) {
                vec::aiv_tp_g2_ag0_krest(p, bc0, eff_kslice_k0, aiv_id, num_aiv);
                n12_aiv_pub_to_aic(7u, 10);
            }
            if (use_tp_ilv) {
                tp_invalidate_meta_tight(tp_meta_base, p);
            }
            if (is_b128_s6 && tp_pc_tier == 1 && tp_can_compact_pc) {
                icache_preload_fn<5u>(&vec::aiv_precommit_replay_tp_compact);
            }
            vec::aiv_tp_g2_ag1(p, b0_1, bc1, use_tp_ilv, aiv_id, num_aiv, bf16_2ph_t0);
            n12_aiv_pub_to_aic(6u, 12);
        } else if (__builtin_expect(has_sg_src, 0)) {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, bc0);
            n12_aiv_pub_to_aic(5u, 11);
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, b0_1, bc1);
            n12_aiv_pub_to_aic(6u, 12);
        }
        gp = p;
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        if (is_b128_s6) {
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, p.B, true, use_tp_ilv);
            if (tp_pc_tier > 0) {
                if (tp_pc_tier == 1 && tp_can_compact_pc) {
                    vec::aiv_precommit_replay_tp_compact(rub, gp, aiv_id, num_aiv, 0u, 0u, false, tp_uniform_acc);
                } else {
                    vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                }
                n12_aiv_pub_to_aic(4u, 10);
            }
            gp.B          = bc0;
            gp.group_b    = bc0;
            gp.group_rows = bc0 * p.S;
            icache_preload_fn<6u>(&vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>);
            n12_aiv_wait_from_aic(0u, 2);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], bc0, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP_GEN
                , 0u, 0u, false, use_paired_b32
#endif
            );
            if (use_paired_ch0) {
                pipe_barrier(PIPE_MTE3);
                aiv_notify_aic<PIPE_MTE3>(0u);
            } else {
                n12_aiv_pub_to_aic(0u, 3);
            }

            tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, true, use_tp_ilv);
            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], bc1, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP_GEN
                , 0u, 0u, false, use_paired_b32
#endif
            );
            if (use_paired_ch0) {
                pipe_barrier(PIPE_MTE3);
                aiv_notify_aic<PIPE_MTE3>(1u);
            } else {
                n12_aiv_pub_to_aic(1u, 5);
            }
        }
        }
        if (is_b128_s6) {
#elif MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, bc0);
            n12_aiv_pub_to_aic(5u, 11);
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, b0_1, bc1);
            n12_aiv_pub_to_aic(6u, 12);
        }
        gp = p;
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        if (is_b128_s6) {
            n12_retarget_gp_inplace(gp, p, 0u, p.B, true);
            // 1. Unsplit PC(128) with contiguous-head seq-major streaming -> pub(4) so AIC starts CH0(0) H_a preload during StageA(gp0)!
            if (n12_b128_pc_tier(p) > 0) {
                vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                n12_aiv_pub_to_aic(4u, 10);
            }
            // gp already points to b0=0; retargeting to g0 only updates B/group_b/group_rows.
            gp.B          = bc0;
            gp.group_b    = bc0;
            gp.group_rows = bc0 * p.S;
            n12_aiv_wait_from_aic(0u, 2);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], bc0, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(0u, 3);

            n12_retarget_gp_inplace(gp, p, b0_1, bc1, true);
            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], bc1, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(1u, 5);
#else
        gp = p;
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        if (is_b128_s6) {
            n12_retarget_gp_inplace(gp, p, 0u, p.B, true);
            // 1. Unsplit PC(128) with contiguous-head seq-major streaming -> pub(4) so AIC starts CH0(0) H_a preload during StageA(gp0)!
            if (n12_b128_pc_tier(p) > 0) {
                vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                n12_aiv_pub_to_aic(4u, 10);
            }
            // gp already points to b0=0; retargeting to g0 only updates B/group_b/group_rows.
            gp.B          = bc0;
            gp.group_b    = bc0;
            gp.group_rows = bc0 * p.S;
            n12_aiv_wait_from_aic(0u, 2);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], bc0, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(0u, 3);

            n12_retarget_gp_inplace(gp, p, b0_1, bc1, true);
            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], bc1, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(1u, 5);
#endif

            // 2. Full C0 (288B burst_sc, 0 cache-line contention!) -> continuous 3-tile O0!
#if MKDA_ENABLE_TP
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, bc0, true, use_tp_ilv);
#if MKDA_ENABLE_TP_GEN
            icache_preload_fn<4u>(&vec::aiv_run_v17_stage_cd_replay_impl<false, false, true, TpMode == 1u>);
#else
            icache_preload_fn<4u>(&vec::aiv_run_v17_stage_cd_replay_impl<false, false, true, false>);
#endif
            if (use_paired_ch0) {
                aiv_wait_aic<PIPE_S>(2u);
                pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            } else {
                n12_aiv_wait_from_aic(2u, 6);
            }
#else
            n12_retarget_gp_inplace(gp, p, 0u, bc0, true);
            n12_aiv_wait_from_aic(2u, 6);
#endif
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, bc0, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP
                , 0u, 0u, use_rc4_tilepipe
#if MKDA_ENABLE_TP_GEN
                , use_paired_b32
#endif
#endif
            );
            n12_aiv_pub_to_aic(2u, 7);

            // 3. Full C1 (288B burst_sc) 100% hidden behind continuous 3-tile O0!
#if MKDA_ENABLE_TP
            tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, true, use_tp_ilv);
            if (use_paired_ch0) {
                aiv_wait_aic<PIPE_S>(3u);
                pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            } else {
                n12_aiv_wait_from_aic(3u, 8);
            }
#else
            n12_retarget_gp_inplace(gp, p, b0_1, bc1, true);
            n12_aiv_wait_from_aic(3u, 8);
#endif
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, bc1, 0u, p.N, aiv_id, num_aiv
#if MKDA_ENABLE_TP
                , 0u, 0u, use_rc4_tilepipe
#if MKDA_ENABLE_TP_GEN
                , use_paired_b32
#endif
#endif
            );
            n12_aiv_pub_to_aic(3u, 9);
#if MKDA_ENABLE_TP
            if (has_tp) {
                if (use_rc4_tilepipe) {
                    vec::aiv_tp_rc4_preload_ctrl(p, tp_meta_base, aiv_id);
#if MKDA_ENABLE_TP_GEN
                    icache_preload_fn<4u>(&vec::aiv_tp_g2_rs_rc4<TpMode>);
                    n12_aiv_wait_from_aic(5u, 13);
                    vec::aiv_tp_g2_rs_rc4<TpMode>(p, aiv_id, num_aiv);
#else
                    icache_preload_fn<4u>(&vec::aiv_tp_g2_rs_rc4);
                    n12_aiv_wait_from_aic(5u, 13);
                    vec::aiv_tp_g2_rs_rc4(p, aiv_id, num_aiv);
#endif
                } else {
                    vec::aiv_tp_g2_preload_rs_ctrl(p, bc0, use_tp_ilv, aiv_id, tp_meta_base);
                    n12_aiv_wait_from_aic(5u, 13);
                    vec::aiv_tp_g2_rs_pipelined(p, use_split_rs0, aiv_id, num_aiv);
                }
            } else if (__builtin_expect(has_sg_dst, 0)) {
                n12_aiv_wait_from_aic(5u, 13);
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
#elif MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) {
                n12_aiv_wait_from_aic(5u, 13);
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
#endif
            return;
        }

#if MKDA_ENABLE_TP
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, p.B, uniform_2d, use_tp_ilv);
#else
        n12_retarget_gp_inplace(gp, p, 0u, p.B, uniform_2d);
#endif
        if (vec::aiv_has_replay_acc_ge(gp, 1u)) {
            vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, true);
        }

        gp.B          = bc0;
        gp.group_b    = bc0;
        gp.group_rows = bc0 * p.S;
        n12_aiv_wait_from_aic(0u, 2);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], bc0, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(0u, 3);

#if MKDA_ENABLE_TP
        tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, uniform_2d, use_tp_ilv);
#else
        n12_retarget_gp_inplace(gp, p, b0_1, bc1, uniform_2d);
#endif
        n12_aiv_wait_from_aic(1u, 4);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], bc1, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(1u, 5);

#if MKDA_ENABLE_TP
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, bc0, uniform_2d, use_tp_ilv);
#else
        n12_retarget_gp_inplace(gp, p, 0u, bc0, uniform_2d);
#endif
        n12_aiv_wait_from_aic(2u, 6);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, bc0, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(2u, 7);

#if MKDA_ENABLE_TP
        tp_retarget_gp_ilv(gp, p, tp_meta_base, b0_1, bc1, uniform_2d, use_tp_ilv);
#else
        n12_retarget_gp_inplace(gp, p, b0_1, bc1, uniform_2d);
#endif
        n12_aiv_wait_from_aic(3u, 8);
        if (split_ep) {
#if MKDA_ENABLE_TP
            n12_aiv_stage_cd_epilogue_split(
                rub, use_tp_ilv ? gp : p, use_tp_ilv ? 0u : b0_1, bc1, uniform_2d, b.sp_ring[1], b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                aiv_id, num_aiv, 3u, 9, 4u, 10);
#else
            n12_aiv_stage_cd_epilogue_split(
                rub, p, b0_1, bc1, uniform_2d, b.sp_ring[1], b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                aiv_id, num_aiv, 3u, 9, 4u, 10);
#endif
        } else {
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, bc1, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);
        }
#if MKDA_ENABLE_TP
        if (has_tp) {
            vec::aiv_tp_g2_preload_rs_ctrl(p, bc0, use_tp_ilv, aiv_id, tp_meta_base);
            n12_aiv_wait_from_aic(5u, 13);
            vec::aiv_tp_g2_rs_pipelined(p, use_split_rs0, aiv_id, num_aiv);
        } else if (__builtin_expect(has_sg_dst, 0)) {
            n12_aiv_wait_from_aic(5u, 13);
            vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
        }
#elif MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) {
            n12_aiv_wait_from_aic(5u, 13);
            vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
        }
#endif
    }
#else
    const MegaKdaParams gp0 = n12_make_gp(p, 0u, uniform_2d);
    const MegaKdaParams gp1 = n12_make_gp(p, 1u, uniform_2d);
    const uint32_t b0_1 = p.group_b;
#if MKDA_ENABLE_SEQ_GATHER
#if MKDA_ENABLE_TP
    const bool has_sg_src = (p.tp_world_size <= 1u) && (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr);
#else
    const bool has_sg_src = (p.seq_gather_src != nullptr);
    const bool has_sg_dst = (p.seq_gather_dst != nullptr);
#endif
    const asc_store_l2_cache_mode sg_o_l2 =
        has_sg_dst ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
#endif
#if CCE_MEGA_KDA_TU_ROLE == 2
    // TP8 (N=12) B=128 S=6 Wave-D5A + Wave-D8 fast path:
    //   - 29c Dual-M (192+192, 1x W_qkv) || 3c Triple-Fused Aux (M=128, overlapped L0B(Ga)) + Q0->Q1 l0c2gm overlap
    //   - Wave-D8: Adaptive Q1 evict_w_l2 (a==0 or max_acc>=4) + CH0(0) idle-window H_a L1 preload when PC(128) runs
    //   - Unsplit contiguous-head PC(128) + KQIsNZ=false CubeH0 + CH0(1) H_0 preload
    //   - Continuous 2-group (6-tile) M=128 L1-Resident W_o across O0 + O1
    const bool is_b128_s6 = uniform_2d && (p.N == 12u) && (p.B == 128u) &&
                            (gp0.B == 64u) && (gp1.B == 64u) && (p.S == 6u);
    const bool split_ep = is_b128_s6 ? false : (gp1.B == 64u);
#else
    const bool split_ep = (gp1.B == 64u);
#endif

    if ASC_IS_AIC {
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(5u); }
#endif
#if CCE_MEGA_KDA_TU_ROLE == 2
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk, is_b128_s6, is_b128_s6, false, is_b128_s6, false);
        n12_aic_pub_to_aiv(0u);
        const int32_t b128_pc_tier = is_b128_s6 ? n12_b128_pc_tier(p) : 0;
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(6u); }
#endif
        // T017: Evict W_qkv on Q1 for all B=128 S=6 modes (including a3 tier==1) to stop the 110+ MB L2 Victim storm.
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk, is_b128_s6, is_b128_s6, is_b128_s6, false, is_b128_s6);
        n12_aic_pub_to_aiv(1u);
#else
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp0, b.sp_ring[0], b.raw_buf[0], blk);
        n12_aic_pub_to_aiv(0u);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) { n12_aic_wait_from_aiv(6u); }
#endif
        aic_run_n12_qkv_aux_m384<WeightND, true>(gp1, b.sp_ring[1], b.raw_buf[1], blk);
        n12_aic_pub_to_aiv(1u);
#endif

#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b128_s6) {
            // Wave-D8-1: When PC(128) runs, wait fid=4 -> preload 4 L1 slots of H_a(gp0) during StageA(gp0) -> wait KQ(gp0) on fid=0!
            // When !need_pc (a=0), StageA(gp0) is already done before Q1 ends -> keep direct wait(0)+slot to avoid 4-slot preload startup delay!
            if (b128_pc_tier > 0) {
                n12_aic_wait_from_aiv(4u);
                n12_run_ch0_aic_slot_preload<false>(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false, 0u);
            } else {
                n12_aic_wait_from_aiv(0u);
                n12_run_ch0_aic_slot<false>(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false);
            }
            n12_aic_pub_to_aiv(2u);
            n12_run_ch0_aic_slot_preload<false>(p, gp1, b.kq_buf[1], b.uw_buf[1], blk, false, 1u);
            n12_aic_pub_to_aiv(3u);
        } else
#endif
        {
            n12_aic_wait_from_aiv(0u);
            n12_run_ch0_aic_slot(p, gp0, b.kq_buf[0], b.uw_buf[0], blk, false);
            n12_aic_pub_to_aiv(2u);
            n12_aic_wait_from_aiv(1u);
            n12_run_ch0_aic_slot(p, gp1, b.kq_buf[1], b.uw_buf[1], blk, false);
            n12_aic_pub_to_aiv(3u);
        }

#if CCE_MEGA_KDA_TU_ROLE == 2
        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
#if CCE_MEGA_KDA_TU_ROLE == 2
        const bool use_l1res_o_pp128 = is_b128_s6 && (!split_ep) && (o_nt > 0u) && (o_nt <= 256u) &&
            (gp0.group_rows == 384u) && (gp1.group_rows == 384u) &&
            (128ull * static_cast<uint64_t>(o_nt) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
            aic_mxfp8_can_l1b_resident(128u, o_nt, p.P);
        if (use_l1res_o_pp128) {
            const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            // T017: W_o (11.35 MB) is 100% L1-resident across all 6 O0+O1 tiles (preloaded during C0 wait); bypass L2.
            const asc_load_l2_cache_mode w_l2  = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
            const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
            aic_mxfp8_preload_l1b_full<WeightND>(
                to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
            // Continuous 2-group (6-tile) L1-Resident W_o pipeline across O0 + O1 (0 inter-tile/inter-group drain!)
            __gm__ bf16*          out_01[2] = { to_gm_ptr<bf16>(gp0.output), to_gm_ptr<bf16>(gp1.output) };
            __gm__ const fp8*     a_01[2]   = { b.sp_ring[0].ws_yg_fp8,      b.sp_ring[1].ws_yg_fp8 };
            __gm__ const uint8_t* sa_01[2]  = { b.sp_ring[0].ws_yg_scale,    b.sp_ring[1].ws_yg_scale };
            const uint32_t        fid_01[2] = { 2u, 3u };
#if MKDA_ENABLE_SEQ_GATHER
            if (has_sg_dst) {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
            } else {
                aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
            }
#else
            aic_mxfp8_gemm_l1b_resident_groups_pp128(2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
#endif
        } else
#endif
        {
            const uint32_t h0_0 = (gp0.group_rows > 256u) ? dev_ceil_align((gp0.group_rows + 1u) / 2u, FRACTAL_W) : gp0.group_rows;
            const uint32_t h0_1 = (gp1.group_rows > 256u) ? dev_ceil_align((gp1.group_rows + 1u) / 2u, FRACTAL_W) : gp1.group_rows;
            const uint32_t m_max_pad = dev_ceil_align((h0_0 > h0_1) ? h0_0 : h0_1, FRACTAL_W);
            const bool use_l1res_o = is_b128_s6 && (!split_ep) && (o_nt > 0u) && (o_nt <= 256u) &&
                (gp0.group_rows > 1u) && (gp1.group_rows > 1u) && (m_max_pad <= 192u) &&
                (static_cast<uint64_t>(m_max_pad) * static_cast<uint64_t>(o_nt) * 4ull <= 262144ull) &&
                aic_mxfp8_can_l1b_resident(m_max_pad, o_nt, p.P);
            if (use_l1res_o) {
                const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
                const asc_load_l2_cache_mode w_l2  = select_weight_l2_mode<WeightND, true>(p);
                const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
                __cc__ float* l0c0 = l0c_ptr<float>(0ull);
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
                n12_aic_wait_from_aiv(2u);
                bool l0c_busy = false;
                for (uint32_t g_i = 0u; g_i < 2u; ++g_i) {
                    if (g_i == 1u) {
                        n12_aic_wait_from_aiv(3u);
                    }
                    const MegaKdaParams& gp_c = (g_i == 0u) ? gp0 : gp1;
                    const SlotPtrs&      sp_c = b.sp_ring[g_i];
                    __gm__ bf16* out_g = to_gm_ptr<bf16>(gp_c.output);
                    const bool two_p = (gp_c.group_rows > 256u);
                    const uint32_t hr0 = two_p ? dev_ceil_align((gp_c.group_rows + 1u) / 2u, FRACTAL_W) : gp_c.group_rows;
                    const uint32_t np  = two_p ? 2u : 1u;
                    for (uint32_t mp = 0u; mp < np; ++mp) {
                        const uint32_t r_base = (mp == 0u) ? 0u : hr0;
                        const uint32_t hr = (mp == 0u) ? hr0 : (gp_c.group_rows - hr0);
                        const uint32_t mp_pad = dev_ceil_align(hr, FRACTAL_W);
                        aic_mxfp8_gemm_l1b_resident_to_l0c<false>(
                            l0c0,
                            sp_c.ws_yg_fp8   + static_cast<uint64_t>(r_base) * p.P,
                            sp_c.ws_yg_scale + static_cast<uint64_t>(r_base) * (p.P >> 5),
                            hr, mp_pad, o_nt, 0u, p.P, p.P, true, oa_l2, l0c_busy, 0u);
                        pipe_sync<PIPE_M, PIPE_FIX>(0u);
                        asc_copy_l0c2gm(
                            out_g + static_cast<uint64_t>(r_base) * p.H + o_n0, l0c0,
                            static_cast<uint16_t>(o_nt), static_cast<uint16_t>(hr),
                            p.H, static_cast<uint16_t>(mp_pad),
#if MKDA_ENABLE_SEQ_GATHER
                            sg_o_l2,
#else
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
#endif
                            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                            false, true, false, false);
                        pipe_arrive<PIPE_FIX, PIPE_M>(0u);
                        l0c_busy = true;
                    }
                }
                if (l0c_busy) pipe_wait<PIPE_FIX, PIPE_M>(0u);
                pipe_barrier(PIPE_FIX);
            } else {
                n12_aic_wait_from_aiv(2u);
#if MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
#else
                aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
#endif

                if (split_ep) {
                    n12_aic_oproj_epilogue_split<WeightND>(p, b0_1, gp1.B, uniform_2d, b.sp_ring[1], blk, 3u, 4u);
                } else {
                    n12_aic_wait_from_aiv(3u);
#if MKDA_ENABLE_SEQ_GATHER
                    aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);
#else
                    aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);
#endif
                }
            }
        }
#else
        n12_aic_wait_from_aiv(2u);
#if MKDA_ENABLE_SEQ_GATHER
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, !has_sg_dst);
#else
        aic_run_n12_oproj_m384<WeightND>(gp0, b.sp_ring[0], blk, true);
#endif

        if (split_ep) {
            n12_aic_oproj_epilogue_split<WeightND>(p, b0_1, gp1.B, uniform_2d, b.sp_ring[1], blk, 3u, 4u);
        } else {
            n12_aic_wait_from_aiv(3u);
#if MKDA_ENABLE_SEQ_GATHER
            aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, !has_sg_dst);
#else
            aic_run_n12_oproj_m384<WeightND>(gp1, b.sp_ring[1], blk, true);
#endif
        }
#endif
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) { n12_aic_pub_to_aiv(5u); }
#endif
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_src, 0)) {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, gp0.B);
            n12_aiv_pub_to_aic(5u, 11);
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, b0_1, gp1.B);
            n12_aiv_pub_to_aic(6u, 12);
        }
#endif
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

#if CCE_MEGA_KDA_TU_ROLE == 2
        if (is_b128_s6) {
            const MegaKdaParams gp_all_b128 = slice_n12_group_params(p, 0u, p.B, uniform_2d);
            // 1. Unsplit PC(128) with contiguous-head seq-major streaming -> pub(4) so AIC starts CH0(0) H_a preload during StageA(gp0)!
            if (n12_b128_pc_tier(p) > 0) {
                vec::aiv_precommit_replay_g1(rub, gp_all_b128, 0u, p.N, aiv_id, num_aiv, true, false);
                n12_aiv_pub_to_aic(4u, 10);
            }
            n12_aiv_wait_from_aic(0u, 2);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp0, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
                b.kq_buf[0], b.am_buf[0], gp0.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(0u, 3);

            n12_aiv_wait_from_aic(1u, 4);
            vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
                rub, gp1, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
                b.kq_buf[1], b.am_buf[1], gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(1u, 5);

            // 2. Full C0 (288B burst_sc, 0 cache-line contention!) -> continuous 3-tile O0!
            n12_aiv_wait_from_aic(2u, 6);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp0, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
                b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, gp0.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(2u, 7);

            // 3. Full C1 (288B burst_sc) 100% hidden behind continuous 3-tile O0!
            n12_aiv_wait_from_aic(3u, 8);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp1, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);
#if MKDA_ENABLE_SEQ_GATHER
            if (__builtin_expect(has_sg_dst, 0)) {
                n12_aiv_wait_from_aic(5u, 13);
                vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
            }
#endif
            return;
        }
#endif

        const MegaKdaParams gp_all = slice_n12_group_params(p, 0u, p.B, uniform_2d);
#if CCE_MEGA_KDA_TU_ROLE == 2
        bool need_pc = false;
        if (is_b128_s6) {
            if (p.replayssm_enabled != 0u) {
                for (uint32_t bb = 0u; bb < p.B; ++bb) {
                    if (vec::load_num_acc(p, bb) > 0 &&
                        vec::is_valid_slot(vec::load_ssm_slot(p, bb, bb), p.pad_slot_id) &&
                        vec::is_valid_slot(vec::load_ring_slot(p, bb), p.pad_slot_id)) {
                        need_pc = true;
                        break;
                    }
                }
            }
        } else {
            need_pc = vec::aiv_has_replay_acc_ge(gp_all, 1u);
        }
        if (need_pc) {
            vec::aiv_precommit_replay_g1(rub, gp_all, 0u, p.N, aiv_id, num_aiv, true, true);
        }
#else
        if (vec::aiv_has_replay_acc_ge(gp_all, 1u)) {
            vec::aiv_precommit_replay_g1(rub, gp_all, 0u, p.N, aiv_id, num_aiv, true, true);
        }
#endif

        n12_aiv_wait_from_aic(0u, 2);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp0, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], gp0.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(0u, 3);

        n12_aiv_wait_from_aic(1u, 4);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, true>(
            rub, gp1, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], gp1.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(1u, 5);

        n12_aiv_wait_from_aic(2u, 6);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp0, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, gp0.B, 0u, p.N, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(2u, 7);

        n12_aiv_wait_from_aic(3u, 8);
        if (split_ep) {
            n12_aiv_stage_cd_epilogue_split(
                rub, p, b0_1, gp1.B, uniform_2d, b.sp_ring[1], b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                aiv_id, num_aiv, 3u, 9, 4u, 10);
        } else {
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp1, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
                b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, gp1.B, 0u, p.N, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(3u, 9);
        }
#if MKDA_ENABLE_SEQ_GATHER
        if (__builtin_expect(has_sg_dst, 0)) {
            n12_aiv_wait_from_aic(5u, 13);
            vec::aiv_seq_gather_bf16_out(p, aiv_id, num_aiv);
        }
#endif
    }
#endif
}

#if MKDA_ENABLE_TP_GEN && defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
#ifndef MKDA_T033_ENABLE_B1
#define MKDA_T033_ENABLE_B1 1
#endif
#ifndef MKDA_T033_ENABLE_B2
#define MKDA_T033_ENABLE_B2 1
#endif
#ifndef MKDA_T033_ENABLE_B3
#define MKDA_T033_ENABLE_B3 1
#endif

// =============================================================================
// T033 Phase B New Execution Topology: TP8 B_local=16 (B=128) S=8 G2x512 Engine
//   - Decoupled 2 Logical Groups (G0, G1 = 64x8 = 512 rows, 768 items each) + 4 Physical M256 Sub-Blocks (SB0..SB3)
//   - B3: 64-AIV local BF16 quant -> 16-AIV 4-subblock AG(SB0..3) || 48-AIV acc<=8 Compact PC (a78 VLOOPV2)
//   - B1: 28-QKV + 4-Aux balanced M512 Q(G0) -> Q(G1) || Cross-Group Early Stage A(G0),
//         1-to-1 Paired CH0(G0) -> CH0(G1) (0 global mid-compute barriers!),
//         384B Contiguous Scale-Burst Stage C(G0/G1), and ONE L1 W_o preload across 8 continuous M128 O-tiles!
//   - B2: Early 4-Stage Sub-Block 2+2+2+2 Tile-Aligned RS (T0..1 | T2..3 | T4..5 | T6..7) overlapped w/ O(T2..T7)!
//   - Zero extra workspace bytes (fits inside existing 7.12 MiB slot region + 39.00 MiB raw_qkv region), zero ABI change!
// =============================================================================
struct N12G2x512Bufs {
    SlotPtrs       sp512[2];
    __gm__ bf16*   raw512[2];
    __gm__ bf16*   v_fb512[2];
    __gm__ bf16*   kq512[2];
    __gm__ float*  uw512[2];
    __gm__ uint8_t* am512[2];
    __gm__ uint8_t* tp_meta_base;
};

static constexpr uint64_t T033_G2X512_LOW_NEED_B  = 7077888ull;   // 4 * 1.50 MiB + 0.75 MiB <= 7,118,848 B (ws_off_raw_qkv)
static constexpr uint64_t T033_G2X512_HIGH_NEED_B = 40206336ull;  // <= 40,894,464 B (ws_off_fa_tmp - ws_off_raw_qkv)

__aicore__ inline N12G2x512Bufs n12_make_g2x512_s8_bufs(const MegaKdaParams& p) {
    N12G2x512Bufs b{};
    __gm__ uint8_t* ws_base = to_gm_ptr<uint8_t>(p.workspace);
    __gm__ uint8_t* reg_b   = ws_base + p.ws_off_raw_qkv;

    constexpr uint64_t MAT512_B  = 512ull * 1536ull * sizeof(bf16);  // 1,572,864 B
    constexpr uint64_t YGFP8_B   = 512ull * 1536ull;                 //   786,432 B
    constexpr uint64_t YGSC_B    = 512ull * 48ull;                   //    24,576 B
    constexpr uint64_t BETA512_B = 512ull * 16ull * sizeof(bf16);    //    16,384 B
    constexpr uint64_t RAW512_B  = 512ull * 4608ull * sizeof(bf16);  // 4,718,592 B
    constexpr uint64_t KQ512_B   = 768ull * cubeh0::KQ2_BYTES;       // 6,291,456 B
    constexpr uint64_t UW512_B   = 768ull * 8192ull;                 // 6,291,456 B
    constexpr uint64_t AM512_B   = 768ull * 1024ull;                 //   786,432 B
    constexpr uint64_t CH0_512_B = KQ512_B + UW512_B + AM512_B;      // 13,369,344 B

    // Low workspace region [0 .. 7,077,888 <= ws_off_raw_qkv):
    b.sp512[0].ws_decay  = reinterpret_cast<__gm__ bf16*>(ws_base + 0ull * MAT512_B);
    b.sp512[0].ws_gate   = reinterpret_cast<__gm__ bf16*>(ws_base + 1ull * MAT512_B);
    b.sp512[1].ws_decay  = reinterpret_cast<__gm__ bf16*>(ws_base + 2ull * MAT512_B);
    b.sp512[1].ws_gate   = reinterpret_cast<__gm__ bf16*>(ws_base + 3ull * MAT512_B);
    b.sp512[0].ws_yg_fp8 = reinterpret_cast<__gm__ fp8*>(ws_base + 4ull * MAT512_B);

    // High workspace region [ws_off_raw_qkv .. +40,206,336 <= ws_off_fa_tmp):
    uint64_t cur = 0ull;
    b.raw512[0] = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += RAW512_B;
    b.raw512[1] = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += RAW512_B;

    b.sp512[0].ws_beta     = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += BETA512_B;
    b.sp512[1].ws_beta     = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += BETA512_B;
    b.sp512[0].ws_yg_scale = reg_b + cur;                                 cur += YGSC_B;
    b.sp512[1].ws_yg_fp8   = reinterpret_cast<__gm__ fp8*>(reg_b + cur);  cur += YGFP8_B;
    b.sp512[1].ws_yg_scale = reg_b + cur;                                 cur += YGSC_B;

    b.v_fb512[0] = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += MAT512_B;
    b.v_fb512[1] = reinterpret_cast<__gm__ bf16*>(reg_b + cur); cur += MAT512_B;

    for (uint32_t s = 0u; s < 2u; ++s) {
        b.kq512[s] = reinterpret_cast<__gm__ bf16*>(reg_b + cur);
        b.uw512[s] = reinterpret_cast<__gm__ float*>(reg_b + cur + KQ512_B);
        b.am512[s] = reg_b + cur + KQ512_B + UW512_B;
        cur += CH0_512_B;
    }
    b.tp_meta_base = reg_b + cur;  // 16 KB [40,189,952 .. 40,206,336)
    return b;
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_tp_prefetch_g2x512_qkv_aux(
    const MegaKdaParams& gp,
    uint32_t blk,
    bool warm_aux_l2,
    bool pure_aux4 = false
) {
    if ASC_IS_AIC {
        const asc_load_l2_cache_mode w_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        if (blk < 28u) {
            const uint32_t wn0 = pure_aux4
                ? ((blk < 8u) ? (blk * 176u) : (1408u + (blk - 8u) * 160u))
                : (blk * 160u);
            const uint32_t nt = (pure_aux4 && (blk < 8u)) ? 176u : 160u;
            __gm__ const fp8*     w_qkv  = to_gm_ptr<const fp8>(gp.w_qkv);
            __gm__ const uint8_t* sw_qkv = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
            const uint64_t b512 = static_cast<uint64_t>(nt) * 512ull;
            constexpr uint64_t a256 = 256ull * 256ull;
            __cbuf__ fp8*  b0_l1 = l1_ptr<fp8>(0ull);
            __cbuf__ e8m0* sb_l1 = l1_ptr<e8m0>(2ull * b512 + 2ull * a256);
            aic_mxfp8_load_w_data_only<WeightND, true>(
                b0_l1, w_qkv, wn0, nt, nt, 4608u, 0u, 512u, 7168u, w_l2);
            aic_mxfp8_load_scale_dn2nz(
                sb_l1, sw_qkv, wn0, nt, 0u, 7168u, 7168u, w_l2);
        } else if (!pure_aux4 && blk >= 30u) {
            // blk 30..31 run QKV(SB_even) tail [4480..4608) (nt=64 each) immediately on SB_even while waiting SB_odd!
            const uint32_t wn0 = 4480u + (blk - 30u) * 64u;
            constexpr uint32_t nt = 64u;
            __gm__ const fp8*     w_qkv  = to_gm_ptr<const fp8>(gp.w_qkv);
            __gm__ const uint8_t* sw_qkv = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
            constexpr uint64_t b512 = static_cast<uint64_t>(nt) * 512ull;
            constexpr uint64_t a256 = 256ull * 256ull;
            __cbuf__ fp8*  b0_l1 = l1_ptr<fp8>(0ull);
            __cbuf__ e8m0* sb_l1 = l1_ptr<e8m0>(2ull * b512 + 2ull * a256);
            aic_mxfp8_load_w_data_only<WeightND, true>(
                b0_l1, w_qkv, wn0, nt, nt, 4608u, 0u, 512u, 7168u, w_l2);
            aic_mxfp8_load_scale_dn2nz(
                sb_l1, sw_qkv, wn0, nt, 0u, 7168u, 7168u, w_l2);
        } else if (warm_aux_l2) {
            __cbuf__ uint8_t* s0 = l1_ptr<uint8_t>(0ull);
            __cbuf__ uint8_t* s1 = l1_ptr<uint8_t>(65536ull);
            if (blk == 28u) {
                __gm__ uint8_t* p_fa  = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(to_gm_ptr<const fp8>(gp.w_fa)));
                __gm__ uint8_t* p_sfa = const_cast<__gm__ uint8_t*>(to_gm_ptr<const uint8_t>(gp.w_fa_scale));
                for (uint32_t c = 0u; c < 14u; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_fa + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
                asc_copy_gm2l1_align(s0, p_sfa, 1u, 28672u, 0u, 0u, false, w_l2, 28672ull, 28672u);
            } else {
                __gm__ uint8_t* p_ga  = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(to_gm_ptr<const fp8>(gp.w_gate_a)));
                __gm__ uint8_t* p_sga = const_cast<__gm__ uint8_t*>(to_gm_ptr<const uint8_t>(gp.w_gate_a_scale));
                for (uint32_t c = 0u; c < 14u; ++c) {
                    asc_copy_gm2l1_align((c & 1u) ? s1 : s0, p_ga + static_cast<uint64_t>(c) * 65536ull,
                                         1u, 65536u, 0u, 0u, false, w_l2, 65536ull, 65536u);
                }
                asc_copy_gm2l1_align(s0, p_sga, 1u, 28672u, 0u, 0u, false, w_l2, 28672ull, 28672u);
            }
        }
    }
}

// 28x160 QKV + 4x(Aux + 64 QKV tail) Balanced All-32-Core M512 Group Engine:
//   - Eliminates nt=176 stragglers (all 28 QKV cores run uniform nt=160 = 10 fractals -> [0..4480))!
//   - blk 28..29 run Aux(SB_even) -> wait SB_odd -> QKV(SB_odd) tail [4480..4608) (nt=64 each)
//   - blk 30..31 run QKV(SB_even) tail [4480..4608) (nt=64 each, hidden while waiting SB_odd!) -> Aux(SB_odd)
template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_n12_qkv_aux_g2x512_tp(
    const MegaKdaParams& gp,
    __gm__ const fp8* x_grp_fp8,
    __gm__ const uint8_t* x_grp_sc,
    const SlotPtrs& sp512,
    __gm__ bf16* raw512_bf16,
    uint32_t blk,
    bool use_l2_flag_odd,
    __gm__ const uint64_t* odd_flag_ptr,
    uint32_t odd_wait_fid,
    bool evict_w_on_odd,
    bool w0_sb_preloaded,
    bool aux_prewarmed,
    bool pure_aux4 = false
) {
    if ASC_IS_AIC {
        constexpr uint32_t total_qkv_n   = 4608u;
        constexpr uint32_t w_qkv_total_n = 4608u;
        __gm__ const fp8*     w_qkv  = to_gm_ptr<const fp8>(gp.w_qkv);
        __gm__ const uint8_t* sw_qkv = to_gm_ptr<const uint8_t>(gp.w_qkv_scale);
        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
        __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
        const asc_load_l2_cache_mode a_l2    = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_keep  = select_weight_l2_mode<WeightND, true>(gp);
        const asc_load_l2_cache_mode w_odd   = evict_w_on_odd ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : w_keep;

        if (blk < 28u) {
            const uint32_t wn0 = pure_aux4
                ? ((blk < 8u) ? (blk * 176u) : (1408u + (blk - 8u) * 160u))
                : (blk * 160u);
            const uint32_t nt = (pure_aux4 && (blk < 8u)) ? 176u : 160u;

            // Sub-block even (rows 0..255)
            aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
                l0c0, l0c1,
                x_grp_fp8, x_grp_sc, w_qkv, sw_qkv,
                128u, 128u, wn0, nt, w_qkv_total_n,
                0u, gp.H, gp.H, true, a_l2, w_keep, false, 0u,
                w0_sb_preloaded, 0u, 7u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw512_bf16 + wn0, l0c0,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2gm(
                raw512_bf16 + 128ull * total_qkv_n + wn0, l0c1,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(0u);

            // Wait sub-block odd (rows 256..511)
            if (use_l2_flag_odd) {
                aic_wait_l2_flag_eq1(odd_flag_ptr);
            } else {
                n12_aic_wait_from_aiv(odd_wait_fid);
            }

            // Sub-block odd (rows 256..511)
            aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
                l0c0, l0c1,
                x_grp_fp8 + 256ull * gp.H,
                x_grp_sc  + 256ull * (gp.H >> 5),
                w_qkv, sw_qkv,
                128u, 128u, wn0, nt, w_qkv_total_n,
                0u, gp.H, gp.H, true, a_l2, w_odd, true, 0u,
                false, 0u, 7u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw512_bf16 + 256ull * total_qkv_n + wn0, l0c0,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2gm(
                raw512_bf16 + 384ull * total_qkv_n + wn0, l0c1,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_FIX);
        } else if (blk < 30u) {
            // blk 28..29: Aux(SB_even: rows 0..255) -> wait SB_odd -> QKV(SB_odd) tail [4480..4608) (nt=64)!
            const uint32_t r_base = (blk - 28u) * 128u;
            const asc_load_l2_cache_mode aux_w_l2 =
                evict_w_on_odd ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : w_keep;
            aic_run_triple_aux_m128_mxfp8<WeightND>(
                gp,
                x_grp_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                x_grp_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                sp512.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
                sp512.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                sp512.ws_gate  + static_cast<uint64_t>(r_base) * gp.P,
                a_l2, aux_w_l2,
                aux_prewarmed, 0u, 7u);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            if (pure_aux4) {
                pipe_barrier(PIPE_FIX);
                return;
            }
            if (use_l2_flag_odd) {
                aic_wait_l2_flag_eq1(odd_flag_ptr);
            } else {
                n12_aic_wait_from_aiv(odd_wait_fid);
            }
            const uint32_t wn0 = 4480u + (blk - 28u) * 64u;
            constexpr uint32_t nt = 64u;
            aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
                l0c0, l0c1,
                x_grp_fp8 + 256ull * gp.H,
                x_grp_sc  + 256ull * (gp.H >> 5),
                w_qkv, sw_qkv,
                128u, 128u, wn0, nt, w_qkv_total_n,
                0u, gp.H, gp.H, true, a_l2, w_odd, false, 0u,
                false, 0u, 7u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);
            asc_copy_l0c2gm(
                raw512_bf16 + 256ull * total_qkv_n + wn0, l0c0,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            asc_copy_l0c2gm(
                raw512_bf16 + 384ull * total_qkv_n + wn0, l0c1,
                static_cast<uint16_t>(nt), 128u,
                total_qkv_n, 128u,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_FIX);
        } else {
            // blk 30..31: QKV(SB_even) tail [4480..4608) (only when !pure_aux4!) -> wait SB_odd -> Aux(SB_odd)!
            if (!pure_aux4) {
                const uint32_t wn0 = 4480u + (blk - 30u) * 64u;
                constexpr uint32_t nt = 64u;
                aic_mxfp8_gemm_dual_m192_asym512_to_l0c<WeightND>(
                    l0c0, l0c1,
                    x_grp_fp8, x_grp_sc, w_qkv, sw_qkv,
                    128u, 128u, wn0, nt, w_qkv_total_n,
                    0u, gp.H, gp.H, true, a_l2, w_keep, false, 0u,
                    w0_sb_preloaded, 0u, 7u);
                pipe_sync<PIPE_M, PIPE_FIX>(0u);
                asc_copy_l0c2gm(
                    raw512_bf16 + wn0, l0c0,
                    static_cast<uint16_t>(nt), 128u,
                    total_qkv_n, 128u,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                asc_copy_l0c2gm(
                    raw512_bf16 + 128ull * total_qkv_n + wn0, l0c1,
                    static_cast<uint16_t>(nt), 128u,
                    total_qkv_n, 128u,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                pipe_sync<PIPE_FIX, PIPE_M>(0u);
            }
            if (use_l2_flag_odd) {
                aic_wait_l2_flag_eq1(odd_flag_ptr);
            } else {
                n12_aic_wait_from_aiv(odd_wait_fid);
            }
            const uint32_t r_base = (blk - 28u) * 128u;
            const asc_load_l2_cache_mode aux_w_l2 =
                evict_w_on_odd ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : w_keep;
            aic_run_triple_aux_m128_mxfp8<WeightND>(
                gp,
                x_grp_fp8 + static_cast<uint64_t>(r_base) * gp.H,
                x_grp_sc  + static_cast<uint64_t>(r_base) * (gp.H >> 5),
                sp512.ws_beta  + static_cast<uint64_t>(r_base) * gp.N_pad,
                sp512.ws_decay + static_cast<uint64_t>(r_base) * gp.P,
                sp512.ws_gate  + static_cast<uint64_t>(r_base) * gp.P,
                a_l2, aux_w_l2,
                false, 0u, 7u);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);
            pipe_barrier(PIPE_FIX);
        }
    }
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void run_n12_g2x512_s8_tp_direct(
    const MegaKdaParams& p,
    const N12G2x512Bufs& b,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv
#if MKDA_T033_DIAG
    , uint64_t t_entry_tick = 0ull
#endif
) {
    __gm__ uint8_t* tp_meta_base = b.tp_meta_base;
#if MKDA_T033_DIAG
    __gm__ uint64_t* diag_ts = nullptr;
    uint32_t diag_slot = 32u + aiv_id;
    if ASC_IS_AIC {
        diag_slot = blk;
    }
    const uint64_t diag_flags = t033_diag_load_flags(p, diag_slot, diag_ts);
    if (diag_ts != nullptr) {
        diag_ts[0] = t_entry_tick;
    }
    if ((diag_flags & T033_DIAG_CALIB_SYNC) != 0ull) {
        if ASC_IS_AIV {
            vec::aiv_tp_g4_calib_sync(p, diag_ts, aiv_id);
        }
        t033_ts_flush(diag_ts);
        return;
    }
#endif
    uint32_t tp_uniform_acc = 0u;
    uint32_t tp_act_sum     = 0u;
    const int32_t tp_pc_tier = n12_b128_pc_tier_tp_s8(p, &tp_uniform_acc, &tp_act_sum);
    const bool tp_can_qkv_opt = (p.qkv_n_total == p.N) && (p.qkv_head_offset == 0u) &&
                                (p.N_pad == 16u) && (p.gate_rank == HEAD_DIM) &&
                                ((p.gate_a_is_nd != 0u) == WeightND);
    const bool tp_can_compact_pc = (p.rec_state_is_bf16 == 1u) &&
                                   (p.replayssm_track_indices == nullptr) &&
                                   (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
#if MKDA_T033_ENABLE_B3
    const bool use_conc_ag_pc = tp_can_compact_pc && (tp_pc_tier == 1);
#else
    const bool use_conc_ag_pc = false;
#endif
    MegaKdaParams gp;

    if ASC_IS_AIC {
        gp = p;
        gp.B          = 64u;
        gp.group_b    = 64u;
        gp.group_rows = 512u;
        gp.num_groups = 1u;
        gp.num_slots  = 1u;
        gp.hidden_2d_rows         = 0u;
        gp.hidden_is_prequant_fp8 = 1u;
        __gm__ const fp8*     x_base  = reinterpret_cast<__gm__ const fp8*>(get_x_fp8_ptr(p));
        __gm__ const uint8_t* sc_base = reinterpret_cast<__gm__ const uint8_t*>(get_x_scale_ptr(p));

        if (tp_can_qkv_opt) {
            aic_tp_prefetch_g2x512_qkv_aux<WeightND>(gp, blk, !use_conc_ag_pc, use_conc_ag_pc);
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 1u);
#endif

        // Wait SB0 ready -> run Q(G0 = SB0 + SB1, 512 rows):
        //   - !use_conc_ag_pc (a0): 28x160 QKV + 4x(Aux+64)
        //   - use_conc_ag_pc (a1..a8): 8x176 + 20x160 QKV (0 AG AIVs!) + 4x Aux-only (8 AG AIVs on blk 28..31!)
        if (use_conc_ag_pc) {
            if (blk == 28u) { AscendC::CrossCoreWaitFlag<4, PIPE_S>(5u); }
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            asc_sync_inter_arrive(PIPE_MTE2, 12);
            asc_sync_inter_wait(PIPE_S, 12);
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        } else {
            n12_aic_wait_from_aiv(5u);
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 2u);
#endif
        aic_run_n12_qkv_aux_g2x512_tp<WeightND>(
            gp, x_base, sc_base, b.sp512[0], b.raw512[0], blk,
            use_conc_ag_pc, reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12288ull), 6u,
            false, tp_can_qkv_opt, tp_can_qkv_opt && (!use_conc_ag_pc), use_conc_ag_pc);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 3u);
#endif
        n12_aic_pub_to_aiv(0u);

        // Wait SB2 ready -> run Q(G1 = SB2 + SB3, 512 rows, evict W_qkv on SB3) || AIV runs Stage A(G0)!
        if (use_conc_ag_pc) {
            aic_wait_l2_flag_eq1(reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12352ull));
        } else {
            n12_aic_wait_from_aiv(7u);
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 4u);
#endif
        aic_run_n12_qkv_aux_g2x512_tp<WeightND>(
            gp, x_base + 512ull * p.H, sc_base + 512ull * (p.H >> 5), b.sp512[1], b.raw512[1], blk,
            use_conc_ag_pc, reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12416ull), 11u,
            true, false, false, use_conc_ag_pc);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 5u);
#endif
        n12_aic_pub_to_aiv(1u);

        // Slim scalar D-cache invalidation for 512B permuted ssm_state_indices (DSB_DDR keeps PIPE_FIX overlapped!)
        if (p.ssm_state_indices != nullptr) {
            gm_dcache_invalidate_range(tp_meta_base + 1024ull, 512ull);
            dsb(mem_dsb_t::DSB_DDR);
        }
        gp.idx_i64_mask = p.idx_i64_mask & ~MKDA_I64_SSM_IDX;
        __gm__ const int32_t* ssm_ilv =
            (p.ssm_state_indices != nullptr) ? reinterpret_cast<__gm__ const int32_t*>(tp_meta_base + 1024ull) : nullptr;

        // 1-to-1 Paired CH0(G0: B=64) (0 global barrier!)
        gp.ssm_state_indices = ssm_ilv;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 128u : 0u;
        if (tp_pc_tier > 0) {
            n12_aic_wait_from_aiv(4u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 6u);
#endif
            n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq512[0], b.uw512[0], blk, false, 0u, true);
        } else {
            n12_aic_wait_from_aiv(0u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 6u);
#endif
            n12_run_ch0_aic_slot<false>(gp, gp, b.kq512[0], b.uw512[0], blk, false, true);
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 7u);
#endif
        n12_aic_pub_to_aiv(2u);

        // 1-to-1 Paired CH0(G1: B=64) || Stage C(G0: 384B burst_sc)
        gp.ssm_state_indices = (ssm_ilv != nullptr) ? (ssm_ilv + 64u) : nullptr;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 64u : 0u;
        n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq512[1], b.uw512[1], blk, false, 1u, true);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 8u);
#endif
#if MKDA_T033_ENABLE_B2
        // Global AIC sync after CH0(G1) so aiv 0..47 (blk 0..23) safely read all 64 seqs of G1!
        // Hidden inside the ~5 us slack before Stage C(G0) finishes!
        pipe_barrier(PIPE_FIX);
        asc_sync_inter_arrive(PIPE_FIX, 11);
        asc_sync_inter_wait(PIPE_S, 11);
        if (blk < 24u) {
            aic_notify_2aiv<PIPE_S>(3u);
        }
#else
        n12_aic_pub_to_aiv(3u);
#endif

        // ONE L1 W_o preload -> ALL 8 continuous M128 O-tiles (T0..T3 from G0 + T4..T7 from G1)
        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2  = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
        __gm__ bf16* out_base = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, true));

        aic_mxfp8_preload_l1b_full<WeightND>(
            to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
            o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 9u);
#endif

#if MKDA_T033_ENABLE_B2
        // Shot 4 (cand_s4d): 4xM256 (TilesPerGroup=2) single-W_o O_proj:
        //   G0_SB0(T0..T1, wait 2u) -> pub O_T1(8u) to AIV 48..55 ->
        //   G0_SB1(T2..T3, no wait) -> pub O_T3(9u) to AIV 56..63 ->
        //   G1_SB2(T4..T5, sub-wait 3u from AIV 0..31) ->
        //   G1_SB3(T6..T7, sub-wait 12u from AIV 32..47) -> end-sync pub O_T7(11u) to AIV 0..7!
        __gm__ bf16* out_4[4] = {
            out_base,
            out_base + 256ull * p.H,
            out_base + 512ull * p.H,
            out_base + 768ull * p.H
        };
        __gm__ const fp8* a_4[4] = {
            b.sp512[0].ws_yg_fp8,
            b.sp512[0].ws_yg_fp8 + 256ull * p.P,
            b.sp512[1].ws_yg_fp8,
            b.sp512[1].ws_yg_fp8 + 256ull * p.P
        };
        __gm__ const uint8_t* sa_4[4] = {
            b.sp512[0].ws_yg_scale,
            b.sp512[0].ws_yg_scale + 256ull * (p.P >> 5),
            b.sp512[1].ws_yg_scale,
            b.sp512[1].ws_yg_scale + 256ull * (p.P >> 5)
        };
        const uint32_t fid_4[4] = { 2u, 0xFFFFFFFFu, 3u, 12u };
        uint32_t pub_8[8] = {
            0xFFFFFFFFu, 8u,
            0xFFFFFFFFu, 9u,
            0xFFFFFFFFu, 0xFFFFFFFFu,
            0xFFFFFFFFu, 0xFFFFFFFFu
        };
        constexpr uint32_t sync_mask = (1u << 1) | (1u << 3);
        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 2u, true>(
            4u, out_4, a_4, sa_4, fid_4, o_n0, o_nt, p.H, p.P, oa_l2,
            pub_8, sync_mask, 0xFFFFFFFFu, blk
#if MKDA_T033_DIAG
            , (diag_ts != nullptr) ? (diag_ts + 10u) : nullptr
#endif
            , sync_mask);
#else
        __gm__ bf16*          out_01[2] = { out_base, out_base + 512ull * p.H };
        __gm__ const fp8*     a_01[2]   = { b.sp512[0].ws_yg_fp8,   b.sp512[1].ws_yg_fp8 };
        __gm__ const uint8_t* sa_01[2]  = { b.sp512[0].ws_yg_scale, b.sp512[1].ws_yg_scale };
        const uint32_t        fid_01[2] = { 2u, 3u };
        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 4u>(
            2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2
#if MKDA_T033_DIAG
            , nullptr, 0u, 0xFFFFFFFFu, blk, (diag_ts != nullptr) ? (diag_ts + 10u) : nullptr, 0u
#endif
        );
#endif

        // Global AIC end-sync after T7 -> wake AIV 0..7 for final RS barrier (fid=11u)!
        pipe_barrier(PIPE_FIX);
        asc_sync_inter_arrive(PIPE_FIX, 15);
        asc_sync_inter_wait(PIPE_S, 15);
        if (blk < 4u) {
            aic_notify_2aiv<PIPE_S>(11u);
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 18u);
        t033_ts_flush(diag_ts);
#endif
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        if (use_conc_ag_pc) {
            const bool conc_prequant_bf16 = ((p.seq_gather_flags & MKDA_SG_SRC_IS_BF16) != 0u);
            // Shot 1 (cand_s4a): 100% BIU-isolated 8-AG-on-Aux4 / 56-PC-on-QKV28 placement:
            //   - ag_wid 0..7  = aiv_id 56..63 (strictly on Aux-only blk 28..31; ag_wid==0 on blk 28!)
            //   - pc_wid 0..55 = aiv_id 0..55  (ZERO AG AIVs on ALL 28 QKV cores blk 0..27 + 16.7% more PC AIVs!)
            const bool is_ag_worker = (aiv_id >= 56u);
            const uint32_t ag_wid   = aiv_id - 56u;
            const uint32_t pc_wid   = aiv_id;
            if (is_ag_worker) {
                icache_preload_fn<6u>(&vec::aiv_tp_g2x512_conc_ag8);
            } else {
                icache_preload_fn<6u>(&vec::aiv_precommit_replay_tp_compact);
            }
            if (conc_prequant_bf16) {
                vec::aiv_tp_g2x512_quant_local_bf16_all64(p, tp_meta_base, aiv_id, num_aiv);
            }
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 1u);
#endif
            // Balance 8-AIV 4-subblock AG (~60 us) + tail PC against 56-AIV PC (exact 15/16 balance on a8, 31/32 on a1..a6!):
            const uint32_t split_num = (tp_act_sum >= 800u) ? 15u : 31u;
            const uint32_t split_den = (tp_act_sum >= 800u) ? 16u : 32u;
            if (is_ag_worker) {
                vec::aiv_tp_g2x512_conc_ag8(p, tp_meta_base, ag_wid, conc_prequant_bf16
#if MKDA_T033_DIAG
                    , diag_ts
#endif
                );
#if MKDA_T033_DIAG
                t033_ts_mark(diag_ts, 3u);
#endif
                vec::aiv_precommit_replay_tp_compact(rub, p, ag_wid, 8u, split_num, split_den, true, tp_uniform_acc);
            } else {
                vec::aiv_precommit_replay_tp_compact(rub, p, pc_wid, 56u, split_num, split_den, false, tp_uniform_acc);
            }
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 2u);
#endif
            n12_aiv_pub_to_aic(4u, 10);
            if (aiv_id < 17u) {
                __ubuf__ uint64_t* ub_z = ub_ptr<uint64_t>(256ull);
                ub_z[0] = 0ull;
                asc_ub_dcci_single(ub_z);
                asc_sync();
                pipe_sync<PIPE_S, PIPE_MTE3>(2u);
                asc_copy_ub2gm_align(
                    tp_meta_base + 8192ull + static_cast<uint64_t>(aiv_id) * 64ull,
                    reinterpret_cast<__ubuf__ uint8_t*>(ub_z),
                    1u, 64u, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 64ull, 64ull);
                pipe_barrier(PIPE_MTE3);
            }
            tp_invalidate_meta_tight(tp_meta_base, p);
            gp = p;
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        } else {
            vec::aiv_tp_g4_prep_and_ag0(p, tp_meta_base, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(5u, 0);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 20u);
#endif

            vec::aiv_tp_g4_ag_group(p, 1u, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(6u, 1);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 21u);
#endif

            vec::aiv_tp_g4_ag_group(p, 2u, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(7u, 2);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 22u);
#endif

            vec::aiv_tp_g4_ag_group(p, 3u, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(11u, 3);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 23u);
            t033_ts_mark(diag_ts, 3u);
#endif

            tp_invalidate_meta_tight(tp_meta_base, p);
            gp = p;
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
            if (tp_pc_tier > 0) {
                if (tp_pc_tier == 1 && tp_can_compact_pc) {
                    vec::aiv_precommit_replay_tp_compact(rub, p, aiv_id, num_aiv, 0u, 0u, false, tp_uniform_acc);
                } else {
                    tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 128u, true, true);
                    vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                }
                n12_aiv_pub_to_aic(4u, 10);
            }
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 2u);
#endif
        }
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 4u);
#endif

        // B1 Cross-Group Early Consumption: Stage A(G0: 64 seqs) runs IN PARALLEL with AIC Q(G1)!
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 64u, true, true);
        icache_preload_fn<6u>(&vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>);
        n12_aiv_wait_from_aic(0u, 4);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 5u);
#endif
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp512[0].ws_decay, b.sp512[0].ws_beta, b.raw512[0], b.v_fb512[0],
            b.kq512[0], b.am512[0], 64u, 0u, p.N, aiv_id, num_aiv);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(0u);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 6u);
#endif

        // Stage A(G1: 64 seqs) runs IN PARALLEL with AIC CH0(G0)!
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
        n12_aiv_wait_from_aic(1u, 5);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 7u);
#endif
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp512[1].ws_decay, b.sp512[1].ws_beta, b.raw512[1], b.v_fb512[1],
            b.kq512[1], b.am512[1], 64u, 0u, p.N, aiv_id, num_aiv);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(1u);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 8u);
#endif

        // Stage C(G0: 64 seqs, 384B contiguous scale burst) runs IN PARALLEL with AIC CH0(G1)!
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 64u, true, true);
        icache_preload_fn<4u>(&vec::aiv_run_v17_stage_cd_replay_impl<false, false, true, false>);
        aiv_wait_aic<PIPE_S>(2u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 9u);
#endif
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp512[0].ws_gate, b.v_fb512[0], b.uw512[0], b.am512[0],
            b.sp512[0].ws_yg_fp8, b.sp512[0].ws_yg_scale, 64u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true);
#if MKDA_T033_ENABLE_B2
        if (aiv_id < 9u) {
            // Drain ALL pipes (PIPE_V/PIPE_MTE3 -> PIPE_S) BEFORE writing ub_z @ 256B (state_buf[0] s=1)!
            pipe_barrier(PIPE_ALL);
            __ubuf__ uint64_t* ub_z = ub_ptr<uint64_t>(256ull);
            ub_z[0] = 0ull;
            asc_ub_dcci_single(ub_z);
            asc_sync();
            pipe_sync<PIPE_S, PIPE_MTE3>(2u);
            asc_copy_ub2gm_align(
                tp_meta_base + 8192ull + static_cast<uint64_t>(aiv_id) * 64ull,
                reinterpret_cast<__ubuf__ uint8_t*>(ub_z),
                1u, 64u, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 64ull, 64ull);
            pipe_barrier(PIPE_MTE3);
        }
#endif
        n12_aiv_pub_to_aic(2u, 7);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 10u);
#endif

#if MKDA_T033_ENABLE_B2
        // Shot 4 (cand_s4d): 32/16/16 Pipelined Epilogue — Break Stage C(G1) -> RS serialization & O_T7 floor!
        if (aiv_id < 32u) {
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
            aiv_wait_aic<PIPE_S>(3u);
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 11u);
#endif
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp512[1].ws_gate, b.v_fb512[1], b.uw512[1], b.am512[1],
                b.sp512[1].ws_yg_fp8, b.sp512[1].ws_yg_scale, 64u, 0u, p.N, aiv_id, 64u, 0u, 0u, true);
            pipe_barrier(PIPE_MTE3);
            aiv_notify_aic<PIPE_MTE3>(3u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 12u);
#endif
        } else if (aiv_id < 48u) {
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
            aiv_wait_aic<PIPE_S>(3u);
            pipe_sync<PIPE_S, PIPE_MTE2>(0u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 11u);
#endif
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp512[1].ws_gate, b.v_fb512[1], b.uw512[1], b.am512[1],
                b.sp512[1].ws_yg_fp8, b.sp512[1].ws_yg_scale, 64u, 0u, p.N, aiv_id, 64u, 0u, 0u, true);
            vec::aiv_run_v17_stage_cd_replay<false, false, true>(
                rub, gp, b.sp512[1].ws_gate, b.v_fb512[1], b.uw512[1], b.am512[1],
                b.sp512[1].ws_yg_fp8, b.sp512[1].ws_yg_scale, 64u, 0u, p.N, aiv_id + 16u, 64u, 0u, 0u, true);
            pipe_barrier(PIPE_MTE3);
            aiv_notify_aic<PIPE_MTE3>(12u);
#if MKDA_T033_DIAG
            t033_ts_mark(diag_ts, 12u);
#endif
        }
        // Note: pass (aiv_id & 7u) so aiv 0, 48, 56 ALL initialize ub_sig[0] = cur_epoch!
        vec::aiv_tp_rc4_preload_ctrl(p, tp_meta_base, aiv_id & 7u);
        icache_preload_fn<4u>(&vec::aiv_tp_g2x512_s8_rs_early32);
        vec::aiv_tp_g2x512_s8_rs_early32(p, tp_meta_base, aiv_id, num_aiv
#if MKDA_T033_DIAG
            , diag_ts
#endif
        );
#else
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
        aiv_wait_aic<PIPE_S>(3u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 11u);
#endif
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp512[1].ws_gate, b.v_fb512[1], b.uw512[1], b.am512[1],
            b.sp512[1].ws_yg_fp8, b.sp512[1].ws_yg_scale, 64u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true);
        n12_aiv_pub_to_aic(3u, 9);
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 12u);
#endif

        vec::aiv_tp_rc4_preload_ctrl(p, tp_meta_base, aiv_id);
        icache_preload_fn<4u>(&vec::aiv_tp_g2x512_s8_rs_4stg<false>);
        vec::aiv_tp_g2x512_s8_rs_4stg<false>(p, aiv_id, num_aiv
#if MKDA_T033_DIAG
            , diag_ts
#endif
        );
#endif
#if MKDA_T033_DIAG
        t033_ts_mark(diag_ts, 17u);
        t033_ts_flush(diag_ts);
#endif
    }
}

#endif

#if MKDA_ENABLE_TP_GEN && defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
// =============================================================================
// T032-M2b-2 Dedicated TP8 B_local=16 (B=128) S=8 (M=1024, G=4x32 gr=256) Engine:
//   - Staggered AG0 -> Q0..Q3 (4x m256_tp, W_qkv L2-pinned) || (AG1..3 + Wave-D6 PC(128) acc<=8)
//   - 2-Slot L2-Hot CubeH0 (384 items/group = 4 chunks/AIC, 100% H_0 preload!) + StageA/CD (rc4_remap_b32)
//   - O0 (2 tiles T0..T1) + ONE L1-Resident W_o preload across O1+O2+O3 (6 tiles T2..T7) || 3-Stage 8-Tile RS!
//   Compiled ONLY in mxfp8_lr_{nz,nd}_n12_tp_gen so *_n12_tp (B=128 S=6) stays +0 insns!
// =============================================================================
template <bool WeightND>
static __aicore__ __attribute__((noinline)) void run_n12_g4_s8_tp_direct(
    const MegaKdaParams& p,
    const N12Ch0Bufs& b,
    uint32_t blk,
    uint32_t aiv_id,
    uint32_t num_aiv
) {
    // Place 16 KB rank-interleaved metadata right after b.am_buf[1] in the 15 MiB unused CH0 tail (0 extra WS!)
    __gm__ uint8_t* tp_meta_base = b.am_buf[1] + 384ull * 1024ull;
    uint32_t tp_uniform_acc = 0u;
    const int32_t tp_pc_tier = n12_b128_pc_tier_tp(p, &tp_uniform_acc);
    const bool has_pc = (tp_pc_tier > 0);
    const bool tp_can_compact_pc = (tp_pc_tier == 1 || tp_pc_tier == 2) &&
                                   (p.rec_state_is_bf16 == 1u) &&
                                   (p.replayssm_track_indices == nullptr) &&
                                   (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
    const bool tp_can_qkv_opt = (p.qkv_n_total == p.N) && (p.qkv_head_offset == 0u) &&
                                (p.N_pad <= 16u) && (p.gate_rank == HEAD_DIM) &&
                                ((p.gate_a_is_nd != 0u) == WeightND);
    const bool use_conc_g4 = has_pc && tp_can_compact_pc && (p.tp_world_size == 8u) && (num_aiv == 64u);
    MegaKdaParams gp;

    if ASC_IS_AIC {
        gp = p;
        gp.B          = 32u;
        gp.group_b    = 32u;
        gp.group_rows = 256u;
        gp.num_groups = 1u;
        gp.num_slots  = 1u;
        gp.hidden_2d_rows         = 0u;
        gp.hidden_is_prequant_fp8 = 1u;
        __gm__ const uint8_t* x_base  = reinterpret_cast<__gm__ const uint8_t*>(get_x_fp8_ptr(p));
        __gm__ const uint8_t* sc_base = reinterpret_cast<__gm__ const uint8_t*>(get_x_scale_ptr(p));
        gp.hidden       = x_base;
        gp.hidden_scale = sc_base;

        if (tp_can_qkv_opt) {
            aic_tp_prefetch_qkv_aux_weights<WeightND, true>(gp, blk, 4);
        }
        // T032-RC13-S3-v2 Topo-B + 16/48 Concurrent HCCS||PC:
        //   Half 1: Q0, Q1 || [16-AIV AG1 + 48-AIV PC01(64)] -> CH0(0), CH0(1) -> O0+O1 [T0..T3]
        //   Half 2: Q2, Q3 || [16-AIV AG3+RS(T0..T3) + 48-AIV PC23(64)] -> CH0(2), CH0(3) -> O2+O3 [T4..T7] || RS(T4..T7)
        n12_aic_wait_from_aiv(9u);
        aic_run_n12_qkv_aux_m256_tp<WeightND>(
            gp, b.sp_ring[0], b.raw_buf[0], blk, true, true, false, true, false,
            tp_can_qkv_opt, tp_can_qkv_opt, 0u, 7u);
        n12_aic_pub_to_aiv(0u);

        gp.hidden       = x_base  + 256ull * p.H;
        gp.hidden_scale = sc_base + 256ull * (p.H >> 5);
        if (use_conc_g4) {
            aic_wait_l2_flag_eq1(reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12288ull));
        } else {
            n12_aic_wait_from_aiv(10u);
        }
        aic_run_n12_qkv_aux_m256_tp<WeightND>(gp, b.sp_ring[1], b.raw_buf[1], blk, true, true, true, false, true);
        n12_aic_pub_to_aiv(1u);

        // Invalidate permuted ssm_state_indices (512 B) once before CubeH0(0..3)
        if (p.ssm_state_indices != nullptr) {
            gm_dcache_invalidate_range(tp_meta_base + 1024ull, 512ull);
            dsb(mem_dsb_t::DSB_DDR);
        }
        gp.idx_i64_mask = p.idx_i64_mask & ~MKDA_I64_SSM_IDX;
        __gm__ const int32_t* ssm_ilv =
            (p.ssm_state_indices != nullptr) ? reinterpret_cast<__gm__ const int32_t*>(tp_meta_base + 1024ull) : nullptr;

        // CH0(0) — 1-to-1 Paired AIC blk <-> AIV {2*blk, 2*blk+1}
        gp.ssm_state_indices = ssm_ilv;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 128u : 0u;
        if (has_pc) {
            n12_aic_wait_from_aiv(8u);  // PC01 (Groups 0, 1) globally committed
            n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, 0u, true);
        } else {
            n12_aic_wait_from_aiv(0u);
            n12_run_ch0_aic_slot<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, true);
        }
        n12_aic_pub_to_aiv(4u);

        // CH0(1) — 1-to-1 Paired
        gp.ssm_state_indices = (ssm_ilv != nullptr) ? (ssm_ilv + 32u) : nullptr;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 96u : 0u;
        n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[1], b.uw_buf[1], blk, false, 1u, true);
        n12_aic_pub_to_aiv(5u);

        const uint32_t total_o_nf = p.H / FRACTAL_W;
        const uint32_t o_f0 = (total_o_nf * blk) / p.num_cores;
        const uint32_t o_f1 = (total_o_nf * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0 = o_f0 * FRACTAL_W;
        const uint32_t o_nt = (o_f1 - o_f0) * FRACTAL_W;
        const asc_load_l2_cache_mode oa_l2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2  = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
        const uint32_t wo_wk_full = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
        __gm__ bf16* out_base = reinterpret_cast<__gm__ bf16*>(get_out_ptr(p, true));

        // O0 + O1 (ONE L1 W_o preload -> 4 continuous M128 tiles T0..T3 -> wakes AIV Half-1 RS!)
        aic_mxfp8_preload_l1b_full<WeightND>(
            to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
            o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
        __gm__ bf16*          out_01[2] = { out_base, out_base + 256ull * p.H };
        __gm__ const fp8*     a_01[2]   = { b.sp_ring[0].ws_yg_fp8,   b.sp_ring[1].ws_yg_fp8 };
        __gm__ const uint8_t* sa_01[2]  = { b.sp_ring[0].ws_yg_scale, b.sp_ring[1].ws_yg_scale };
        const uint32_t        fid_01[2] = { 2u, 4u };
        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 2u>(
            2u, out_01, a_01, sa_01, fid_01, o_n0, o_nt, p.H, p.P, oa_l2);
        n12_aic_pub_to_aiv(8u);  // Zero AIC inter-core barrier; AIV n12_aiv_wait_from_aic(8u) syncs all 32 AICs!

        // Half-2 Frontend: Q2 + Q3 (66 us compute window hides 16-AIV AG3+RS(T0..T3) || 48-AIV PC23!)
        gp.hidden       = x_base  + 512ull * p.H;
        gp.hidden_scale = sc_base + 512ull * (p.H >> 5);
        n12_aic_wait_from_aiv(11u);
        aic_run_n12_qkv_aux_m256_tp<WeightND>(gp, b.sp_ring[2], b.raw_buf[2], blk, true, true, false, true, false);
        n12_aic_pub_to_aiv(2u);

        gp.hidden       = x_base  + 768ull * p.H;
        gp.hidden_scale = sc_base + 768ull * (p.H >> 5);
        if (use_conc_g4) {
            aic_wait_l2_flag_eq1(reinterpret_cast<__gm__ const uint64_t*>(tp_meta_base + 12352ull));
        } else {
            n12_aic_wait_from_aiv(12u);
        }
        aic_run_n12_qkv_aux_m256_tp<WeightND>(gp, b.sp_ring[3], b.raw_buf[3], blk, true, true, true, false, true);
        n12_aic_pub_to_aiv(3u);

        // CH0(2) — 1-to-1 Paired (wait PC23 globally committed on fid=13u, then preload L2-hot H_a(gp2) during A2!)
        gp.ssm_state_indices = (ssm_ilv != nullptr) ? (ssm_ilv + 64u) : nullptr;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 64u : 0u;
        if (has_pc) {
            n12_aic_wait_from_aiv(13u);
            n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, 3u, true);
        } else {
            n12_aic_wait_from_aiv(3u);
            n12_run_ch0_aic_slot<false>(gp, gp, b.kq_buf[0], b.uw_buf[0], blk, false, true);
        }
        n12_aic_pub_to_aiv(6u);

        // CH0(3) — 1-to-1 Paired (PC23 already committed!)
        gp.ssm_state_indices = (ssm_ilv != nullptr) ? (ssm_ilv + 96u) : nullptr;
        gp.ssm_idx_len       = (ssm_ilv != nullptr) ? 32u : 0u;
        n12_run_ch0_aic_slot_preload<false>(gp, gp, b.kq_buf[1], b.uw_buf[1], blk, false, 5u, true);
        n12_aic_pub_to_aiv(7u);

        // O2 + O3 (ONE L1 W_o preload -> 4 continuous M128 tiles T4..T7 overlapped with 2-stage Half-2 RS!)
        aic_mxfp8_preload_l1b_full<WeightND>(
            to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
            o_n0, o_nt, o_nt, p.H, 0u, p.P, wo_wk_full, p.w_o_k_offset, w_l2);
        __gm__ bf16*          out_23[2] = { out_base + 512ull * p.H, out_base + 768ull * p.H };
        __gm__ const fp8*     a_23[2]   = { b.sp_ring[2].ws_yg_fp8,   b.sp_ring[3].ws_yg_fp8 };
        __gm__ const uint8_t* sa_23[2]  = { b.sp_ring[2].ws_yg_scale, b.sp_ring[3].ws_yg_scale };
        const uint32_t        fid_23[2] = { 6u, 7u };
        uint32_t              pub_4[4]  = { 0xFFFFFFFFu, 9u, 0xFFFFFFFFu, 0xFFFFFFFFu };
        aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 2u>(
            2u, out_23, a_23, sa_23, fid_23, o_n0, o_nt, p.H, p.P, oa_l2,
            pub_4, (1u << 1), 1u, blk);

        // Global AIC end-sync after T7 -> wake AIV 0..7 for final barrier (fid=10u)!
        pipe_barrier(PIPE_FIX);
        asc_sync_inter_arrive(PIPE_FIX, 15);
        asc_sync_inter_wait(PIPE_S, 15);
        if (blk < 4u) {
            aic_notify_2aiv<PIPE_S>(10u);
        }
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_tp_g4_prep_and_ag0(p, tp_meta_base, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(9u, 0);

        tp_invalidate_meta_tight(tp_meta_base, p);
        gp = p;
        if (use_conc_g4) {
            // Concurrent Half-1: 16 AIVs pull AG1 -> wake Q1 + finish 3/16 PC01 || 48 AIVs run 13/16 PC01!
            icache_preload_fn<5u>(&vec::aiv_precommit_replay_tp_compact);
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 64u, true, true);
            if (aiv_id < 16u) {
                const uint64_t cur_ep = (*ub_ptr<uint64_t>(64ull)) + 1ull;
                vec::aiv_tp_g4_ag_group<false>(p, 1u, aiv_id, 16u);
                vec::aiv_tp_g4_sub16_pub_flag(tp_meta_base, 12288ull, (cur_ep << 2) | 1ull, aiv_id);
                vec::aiv_precommit_replay_tp_compact(rub, gp, aiv_id, 16u, 13u, 16u, true, tp_uniform_acc);
            } else {
                vec::aiv_precommit_replay_tp_compact(rub, gp, aiv_id - 16u, 48u, 13u, 16u, false, tp_uniform_acc);
            }
            n12_aiv_pub_to_aic(8u, 4);
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
        } else {
            vec::aiv_tp_g4_ag_group<false>(p, 1u, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(10u, 1);
            vec::aiv_load_norm_gamma(rub.norm_gamma, p);
            if (has_pc) {
                tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 64u, true, true);
                vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                n12_aiv_pub_to_aic(8u, 4);
            }
        }

        // Stage A0 (1-to-1 paired with AIC blk)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 32u, true, true);
        gp.B = 32u; gp.group_b = 32u; gp.group_rows = 256u;
        icache_preload_fn<6u>(&vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>);
        n12_aiv_wait_from_aic(0u, 5);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp_ring[0].ws_decay, b.sp_ring[0].ws_beta, b.raw_buf[0], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, false, true);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(0u);

        // Stage A1 (1-to-1 paired)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 32u, 32u, true, true);
        n12_aiv_wait_from_aic(1u, 7);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp_ring[1].ws_decay, b.sp_ring[1].ws_beta, b.raw_buf[1], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, false, true);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(1u);

        // Stage C0 (1-to-1 wait on CH0(0), global pub for O0!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 0u, 32u, true, true);
        icache_preload_fn<4u>(&vec::aiv_run_v17_stage_cd_replay_impl<false, false, true, false>);
        aiv_wait_aic<PIPE_S>(4u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp_ring[0].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[0].ws_yg_fp8, b.sp_ring[0].ws_yg_scale, 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true, true);
        n12_aiv_pub_to_aic(2u, 10);

        // Stage C1 (1-to-1 wait on CH0(1), global pub for O1!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 32u, 32u, true, true);
        aiv_wait_aic<PIPE_S>(5u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp_ring[1].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
            b.sp_ring[1].ws_yg_fp8, b.sp_ring[1].ws_yg_scale, 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true, true);
        n12_aiv_pub_to_aic(4u, 14);

        // Reload TP ctrl -> pull AG2 (hidden behind O1!) -> wait O0+O1!
        vec::aiv_tp_rc4_preload_ctrl(p, tp_meta_base, aiv_id);
        vec::aiv_tp_g4_ag_group<true>(p, 2u, aiv_id, num_aiv);
        n12_aiv_pub_to_aic(11u, 2);

        n12_aiv_wait_from_aic(8u, 11);
        if (use_conc_g4) {
            // Concurrent Half-2: 16 AIVs run my_sig(+64) + AG3 -> wake Q3 + RS(T0..T3) + 1/16 PC23 || 48 AIVs run 15/16 PC23!
            tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
            if (aiv_id < 16u) {
                const uint64_t cur_ep = *ub_ptr<uint64_t>(64ull);  // ub_ctrl[8] == cur_epoch!
                vec::aiv_tp_g4_sig_half1(p, aiv_id);
                vec::aiv_tp_g4_ag_group<true>(p, 3u, aiv_id, 16u);
                vec::aiv_tp_g4_sub16_pub_flag(tp_meta_base, 12352ull, (cur_ep << 2) | 2ull, aiv_id);
                vec::aiv_tp_g4_s8_rs_half1<true>(p, tp_meta_base, aiv_id, 16u);
                vec::aiv_precommit_replay_tp_compact(rub, gp, aiv_id, 16u, 15u, 16u, true, tp_uniform_acc);
            } else {
                vec::aiv_precommit_replay_tp_compact(rub, gp, aiv_id - 16u, 48u, 15u, 16u, false, tp_uniform_acc);
            }
            n12_aiv_pub_to_aic(13u, 8);
        } else {
            vec::aiv_tp_g4_sig_half1(p, aiv_id);
            vec::aiv_tp_g4_ag_group<true>(p, 3u, aiv_id, num_aiv);
            n12_aiv_pub_to_aic(12u, 3);
            vec::aiv_tp_g4_s8_rs_half1<false>(p, tp_meta_base, aiv_id, num_aiv);
            if (has_pc) {
                tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 64u, true, true);
                vec::aiv_precommit_replay_g1(rub, gp, 0u, p.N, aiv_id, num_aiv, true, false);
                n12_aiv_pub_to_aic(13u, 8);
            }
        }

        // Reload norm_gamma into rub after RS_half1/PC23!
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

        // Stage A2 (reuses slot 0, 1-to-1 paired!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 32u, true, true);
        gp.B = 32u; gp.group_b = 32u; gp.group_rows = 256u;
        n12_aiv_wait_from_aic(2u, 12);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp_ring[2].ws_decay, b.sp_ring[2].ws_beta, b.raw_buf[2], b.v_fb[0],
            b.kq_buf[0], b.am_buf[0], 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, false, true);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(3u);

        // Stage A3 (reuses slot 1, 1-to-1 paired!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 96u, 32u, true, true);
        gp.B = 32u; gp.group_b = 32u; gp.group_rows = 256u;
        n12_aiv_wait_from_aic(3u, 15);
        vec::aiv_run_cubeh0_stage_a_split2_fused<false, false>(
            rub, gp, b.sp_ring[3].ws_decay, b.sp_ring[3].ws_beta, b.raw_buf[3], b.v_fb[1],
            b.kq_buf[1], b.am_buf[1], 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, false, true);
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(5u);

        // Stage C2 (1-to-1 wait on CH0(2), global pub for O2!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 64u, 32u, true, true);
        aiv_wait_aic<PIPE_S>(6u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp_ring[2].ws_gate, b.v_fb[0], b.uw_buf[0], b.am_buf[0],
            b.sp_ring[2].ws_yg_fp8, b.sp_ring[2].ws_yg_scale, 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true, true);
        n12_aiv_pub_to_aic(6u, 4);

        // Stage C3 (1-to-1 wait on CH0(3), global pub for O3!)
        tp_retarget_gp_ilv(gp, p, tp_meta_base, 96u, 32u, true, true);
        aiv_wait_aic<PIPE_S>(7u);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        vec::aiv_run_v17_stage_cd_replay<false, false, true>(
            rub, gp, b.sp_ring[3].ws_gate, b.v_fb[1], b.uw_buf[1], b.am_buf[1],
            b.sp_ring[3].ws_yg_fp8, b.sp_ring[3].ws_yg_scale, 32u, 0u, p.N, aiv_id, num_aiv, 0u, 0u, true, true);
        n12_aiv_pub_to_aic(7u, 6);

        // Overlapped 2-Stage Half-2 RS (T4+T5 on 56 AIVs || O3 barrier -> T6+T7 on 64 AIVs!)
        vec::aiv_tp_rc4_preload_ctrl(p, tp_meta_base, aiv_id);
        icache_preload_fn<4u>(&vec::aiv_tp_g4_s8_rs_half2);
        vec::aiv_tp_g4_s8_rs_half2(p, aiv_id, num_aiv);
    }
}
#endif

template <bool HasExtGate, bool WeightND, bool HasLowRankGate>
static __aicore__ __attribute__((noinline)) void run_n12_m384_mg_streamed(
    const MegaKdaParams& p,
    uint32_t blk,
    uint32_t sub,
    bool uniform_2d,
    uint32_t& sync_epoch,
    bool skip_prep_x
#if MKDA_ENABLE_SEQ_GATHER
    , bool* did_sg_dst_out = nullptr
#endif
) {
    const uint32_t num_aiv = p.num_cores * 2u;
    const uint32_t aiv_id  = blk * 2u + sub;
    const uint32_t G       = p.num_groups;
    if (G == 0u) return;

    const bool ragged_2d = (p.hidden_2d_rows != 0u) && (!uniform_2d);
    if ((!skip_prep_x) && (ragged_2d || p.hidden_is_prequant_fp8 == 0u)) {
        if ASC_IS_AIV {
            vec::aiv_prepare_hidden_mxfp8<false>(p, aiv_id, num_aiv, nullptr, 0u, uniform_2d);
        }
        global_sync_all(sync_epoch);
    }

    if constexpr (HasLowRankGate && !HasExtGate) {
        const uint64_t raw_slot_b = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
        const uint64_t mat_b      = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
        const uint64_t beta_b     = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
        const uint64_t yg_b       = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P) +
                                    dm_align512_u64(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));
        constexpr uint64_t N12_CH0_SLOT_B = 768ull * (cubeh0::KQ2_BYTES + 6144ull + 1024ull);
        const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * N12_CH0_SLOT_B;
        const bool ch0_ws_ok = (p.ws_off_fa_tmp > p.ws_off_raw_qkv) &&
                               ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= need_bytes);
        const bool use_n12_ch0_zbaic =
            ch0_ws_ok && ((G == 4u) || (G == 2u)) && (p.num_slots >= 2u) && (p.N == 12u) &&
            (p.group_b <= 64u) && (p.S >= 2u) && (p.S <= 6u) &&
            (p.replayssm_enabled != 0u) && (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
            (p.replayssm_track_indices == nullptr) && (p.replayssm_rawv != nullptr) && (p.replayssm_beta != nullptr) &&
            (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f);
        if (use_n12_ch0_zbaic) {
            const N12Ch0Bufs bufs = n12_make_ch0_bufs(p);
            if (G == 4u) {
                if (!vec::aiv_has_replay_acc_ge(p, 1u)) {
                    run_n12_g4_2ch0_zbaic<WeightND>(p, bufs, blk, aiv_id, num_aiv, uniform_2d);
                } else {
                    run_n12_g4_4ch0_zbaic<WeightND>(p, bufs, blk, aiv_id, num_aiv, uniform_2d);
                }
            } else {
                run_n12_g2_2ch0_zbaic<WeightND>(p, bufs, blk, aiv_id, num_aiv, uniform_2d);
            }
#if MKDA_ENABLE_TP
            if (did_sg_dst_out != nullptr) *did_sg_dst_out = (p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr);
#elif MKDA_ENABLE_SEQ_GATHER
            if (did_sg_dst_out != nullptr) *did_sg_dst_out = (p.seq_gather_dst != nullptr);
#endif
            return;
        }
    }

#if MKDA_ENABLE_SEQ_GATHER
    if (__builtin_expect((!skip_prep_x) && (p.seq_gather_src != nullptr), 0)) {
        if ASC_IS_AIV {
            vec::aiv_seq_gather_mxfp8_x(p, aiv_id, num_aiv, 0u, p.B);
        }
        global_sync_all(sync_epoch);
    }
#endif

    const SlotPtrs sp_arr[2] = {
        get_slot_ptrs(p, 0u),
        get_slot_ptrs(p, (p.num_slots > 1u) ? 1u : 0u)
    };
    const uint64_t raw_slot_bytes = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
    __gm__ uint8_t* reg_b = to_gm_ptr<uint8_t>(p.workspace) + p.ws_off_raw_qkv;
    __gm__ bf16* raw_buf[2] = {
        reinterpret_cast<__gm__ bf16*>(reg_b),
        reinterpret_cast<__gm__ bf16*>(reg_b + ((p.num_slots > 1u) ? raw_slot_bytes : 0ull))
    };

    // P2: G==1 (e.g. N=12 B=43..64 S=6, L2-resident <=81 MB working set) 100% 2-BF16 CubeH0 fast path!
    if ((G == 1u) && (p.replayssm_enabled != 0u) && (p.rec_state_is_bf16 != 0u) &&
        (p.S >= 2u) && (p.S <= 6u) && (p.group_b <= 64u) &&
        (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f) &&
        (p.replayssm_rawv != nullptr) && (p.replayssm_beta != nullptr)) {
        const MegaKdaParams gp0 = slice_n12_group_params(p, 0u, p.B, uniform_2d);
        const uint64_t avail_raw_all =
            (p.ws_off_fa_tmp > p.ws_off_raw_qkv) ? (p.ws_off_fa_tmp - p.ws_off_raw_qkv) : 0ull;
        const uint64_t xkq_bytes = dm_align512_u64(static_cast<uint64_t>(p.group_b) * p.N * cubeh0::KQ2_BYTES);
        const uint64_t uw_bytes  = dm_align512_u64(static_cast<uint64_t>(p.group_b) * p.N * (2ull * p.S * HEAD_DIM * sizeof(float)));
        const uint64_t am_bytes  = dm_align512_u64(static_cast<uint64_t>(p.group_b) * p.N * (128ull * sizeof(float)));
        if (raw_slot_bytes + xkq_bytes + uw_bytes + am_bytes <= avail_raw_all) {
            bool all_ring_ok = true;
            bool has_any_acc = false;
            const bool same_ring_ptr = (gp0.replayssm_ring_indices == nullptr) ||
                                       (gp0.replayssm_ring_indices == gp0.ssm_state_indices);
            if (same_ring_ptr && (gp0.rec_pool_size <= gp0.ring_pool_size)) {
                has_any_acc = vec::aiv_has_replay_acc_ge(gp0, 1u);
            } else {
                for (uint32_t b = 0u; b < gp0.B; ++b) {
                    if (!has_any_acc && (vec::load_num_acc(gp0, b) >= 1)) has_any_acc = true;
                    if (all_ring_ok && (uniform_2d || (vec::batch_eff_steps(gp0, b) != 0u))) {
                        const int32_t ss = vec::load_ssm_slot(gp0, b, b);
                        if (vec::is_valid_slot(ss, gp0.pad_slot_id)) {
                            const int32_t rs = vec::load_ring_slot(gp0, b);
                            if (!vec::is_valid_slot(rs, gp0.pad_slot_id)) all_ring_ok = false;
                        }
                    }
                }
            }
            if (all_ring_ok) {
                run_n12_m384_cubeh0_g1<HasExtGate, WeightND, HasLowRankGate>(
                    p, gp0, sp_arr[0], raw_buf[0], reg_b, raw_slot_bytes,
                    xkq_bytes, uw_bytes, has_any_acc, blk, aiv_id, num_aiv, sync_epoch);
                return;
            }
        }
    }

    // =========================================================================
    // Cross-Group Zero-Barrier Async Ping-Pong Pipeline (ZBAIC + ZERO global_sync_all!)
    //   - AIC executes ZERO inter-core FFTS barriers across QKV & O_proj!
    //   - 2-core L1-Fused Beta+Fa+Fb & Ga+Gb kills 1-core straggler (~34 us -> ~12 us)!
    //   - Uniform a3: Prologue Precommit(0) hidden behind QKV(0), g>=1 uses 1-pass inline Phase-R (1x H_0 I/O)!
    //   - Mixed a: per-group Precommit(allow_b_rot=true) + n12_aiv_only_sync breaks gcd(64,B) lockup!
    //   - Epilogue (g_last): 2-chunk Head-Split O_proj overlaps K=[0..768) with AIV h=[6..12) (~5 us tail)!
    // =========================================================================
    const bool any_replay_acc = (p.replayssm_enabled != 0u) && vec::aiv_has_replay_acc_ge(p, 1u);
    const bool any_mixed      = any_replay_acc && vec::aiv_has_mixed_replay_acc(p);
    const bool aiv_heavy      = any_replay_acc || (p.replayssm_enabled == 0u);
    const bool use_zbaic      = !aiv_heavy;  // AIC-bound a0: ZBAIC (-30 us!); AIV-bound a3/mix/SchB: AIC-side sync (0 barriers on AIV!)
    const N12GroupPlan pl     = make_n12_group_plan(p, any_replay_acc, any_mixed);
    const uint32_t G_eff = pl.G_eff;
    const bool use_explicit_plan = (G_eff <= 15u) && (pl.bc[0] > 0u);
    uint32_t b0_last = 0u, bc_last = 0u;
    n12_get_bounds(p, pl, use_explicit_plan, G_eff - 1u, b0_last, bc_last);
    const bool split_epilogue = (G_eff >= 2u) && (bc_last * p.S >= 2u) && (bc_last * p.S <= 256u) && (p.N == 12u);

    if ASC_IS_AIC {
#if CCE_MEGA_KDA_TU_ROLE == 2
        const uint32_t total_o_nf_mg = p.H / FRACTAL_W;
        const uint32_t o_f0_mg = (total_o_nf_mg * blk) / p.num_cores;
        const uint32_t o_f1_mg = (total_o_nf_mg * (blk + 1u)) / p.num_cores;
        const uint32_t o_n0_mg = o_f0_mg * FRACTAL_W;
        const uint32_t o_nt_mg = (o_f1_mg - o_f0_mg) * FRACTAL_W;
        const bool can_l1res_o_mg = (o_nt_mg > 0u) && (o_nt_mg <= 256u) &&
            (128ull * static_cast<uint64_t>(o_nt_mg) * 4ull <= CubeMem::L0C_SLOT_BYTES) &&
            aic_mxfp8_can_l1b_resident(128u, o_nt_mg, p.P);
        const asc_load_l2_cache_mode oa_l2_mg = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
        const asc_load_l2_cache_mode w_l2_mg  = select_weight_l2_mode<WeightND, true>(p);
        const uint32_t wo_wk_full_mg = (p.w_o_k_stride != 0u) ? p.w_o_k_stride : p.P;
#endif
        // 1. Prologue: fire QKV+Aux(0) -> publish(0)
        {
            uint32_t b0_0 = 0u, bc_0 = 0u;
            n12_get_bounds(p, pl, use_explicit_plan, 0u, b0_0, bc_0);
            const MegaKdaParams gp0 = slice_n12_group_params(p, b0_0, bc_0, uniform_2d);
#if CCE_MEGA_KDA_TU_ROLE == 2
            const bool d1_0 = (gp0.group_rows == 384u);
            aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp0, sp_arr[0], raw_buf[0], blk, d1_0, d1_0);
#else
            aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp0, sp_arr[0], raw_buf[0], blk);
#endif
            if (use_zbaic) aic_publish_panel_zbaic(0u);
            else           aic_publish_panel_to_aiv(0u, true);
        }
        // 2. Immediately fire QKV+Aux(1) into free slot 1 -> publish(1) (ZERO wait for AIV!)
        if (G_eff >= 2u) {
            uint32_t b0_1 = 0u, bc_1 = 0u;
            n12_get_bounds(p, pl, use_explicit_plan, 1u, b0_1, bc_1);
            const MegaKdaParams gp1 = slice_n12_group_params(p, b0_1, bc_1, uniform_2d);
#if CCE_MEGA_KDA_TU_ROLE == 2
            const bool d1_1 = (gp1.group_rows == 384u);
            aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp1, sp_arr[1], raw_buf[1], blk, d1_1, d1_1);
#else
            aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp1, sp_arr[1], raw_buf[1], blk);
#endif
            if (use_zbaic) aic_publish_panel_zbaic(1u);
            else           aic_publish_panel_to_aiv(1u, true);
        }
        // 3. Steady state: for k = 0 .. G_eff - 2: wait yg(k) -> O_proj(k) -> [QKV+Aux(k+2) -> publish(k+2)]
        for (uint32_t k = 0u; k + 1u < G_eff; ++k) {
            const uint32_t sl = k & 1u;
            uint32_t b0_k = 0u, bc_k = 0u;
            n12_get_bounds(p, pl, use_explicit_plan, k, b0_k, bc_k);
            const MegaKdaParams gp_k = slice_n12_group_params(p, b0_k, bc_k, uniform_2d);

#if CCE_MEGA_KDA_TU_ROLE == 2
            if (can_l1res_o_mg && (gp_k.group_rows == 384u)) {
                // Preload L1 W_o while waiting for AIV yg(k), then 3 unbroken M=128 tiles!
                aic_mxfp8_preload_l1b_full<WeightND>(
                    to_gm_ptr<const fp8>(p.w_o), to_gm_ptr<const uint8_t>(p.w_o_scale),
                    o_n0_mg, o_nt_mg, o_nt_mg, p.H, 0u, p.P, wo_wk_full_mg, p.w_o_k_offset, w_l2_mg);
                if (use_zbaic) aic_wait_oproj_chunk_zbaic(k & 3u);
                else           aic_wait_oproj_chunk_from_aiv(k & 3u, true);
                __gm__ bf16*          out_k[1] = { to_gm_ptr<bf16>(gp_k.output) };
                __gm__ const fp8*     a_k[1]   = { sp_arr[sl].ws_yg_fp8 };
                __gm__ const uint8_t* sa_k[1]  = { sp_arr[sl].ws_yg_scale };
#if MKDA_ENABLE_TP
                if ((p.tp_world_size <= 1u) && (p.seq_gather_dst != nullptr)) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(1u, out_k, a_k, sa_k, nullptr, o_n0_mg, o_nt_mg, p.H, p.P, oa_l2_mg);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(1u, out_k, a_k, sa_k, nullptr, o_n0_mg, o_nt_mg, p.H, p.P, oa_l2_mg);
                }
#elif MKDA_ENABLE_SEQ_GATHER
                if (p.seq_gather_dst != nullptr) {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NORMAL_LAST_VICTIM>(1u, out_k, a_k, sa_k, nullptr, o_n0_mg, o_nt_mg, p.H, p.P, oa_l2_mg);
                } else {
                    aic_mxfp8_gemm_l1b_resident_groups_pp128<asc_store_l2_cache_mode::NOTALLOC_CLEAN>(1u, out_k, a_k, sa_k, nullptr, o_n0_mg, o_nt_mg, p.H, p.P, oa_l2_mg);
                }
#else
                aic_mxfp8_gemm_l1b_resident_groups_pp128(1u, out_k, a_k, sa_k, nullptr, o_n0_mg, o_nt_mg, p.H, p.P, oa_l2_mg);
#endif
            } else
#endif
            {
                if (use_zbaic) aic_wait_oproj_chunk_zbaic(k & 3u);
                else           aic_wait_oproj_chunk_from_aiv(k & 3u, true);
#if MKDA_ENABLE_TP
                aic_run_n12_oproj_m384<WeightND>(gp_k, sp_arr[sl], blk, (p.tp_world_size > 1u) || (p.seq_gather_dst == nullptr));
#elif MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp_k, sp_arr[sl], blk, (p.seq_gather_dst == nullptr));
#else
                aic_run_n12_oproj_m384<WeightND>(gp_k, sp_arr[sl], blk);
#endif
            }

            if (k + 2u < G_eff) {
                pipe_barrier(PIPE_ALL);
                uint32_t b0_n = 0u, bc_n = 0u;
                n12_get_bounds(p, pl, use_explicit_plan, k + 2u, b0_n, bc_n);
                const MegaKdaParams gp_n = slice_n12_group_params(p, b0_n, bc_n, uniform_2d);
#if CCE_MEGA_KDA_TU_ROLE == 2
                const bool d1_n = (gp_n.group_rows == 384u);
                aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp_n, sp_arr[sl], raw_buf[sl], blk, d1_n, d1_n);
#else
                aic_run_n12_qkv_aux_m384<WeightND, HasLowRankGate>(gp_n, sp_arr[sl], raw_buf[sl], blk);
#endif
                if (use_zbaic) aic_publish_panel_zbaic((k + 2u) & 3u);
                else           aic_publish_panel_to_aiv((k + 2u) & 3u, true);
            }
        }
        // 4. Epilogue (k_last = G_eff - 1): 2-chunk Head-Split O_proj overlaps K=[0..768) with AIV h=[6..12)!
        {
            const uint32_t k_last = G_eff - 1u;
            const uint32_t sl = k_last & 1u;
            const MegaKdaParams gp_l = slice_n12_group_params(p, b0_last, bc_last, uniform_2d);
            if (split_epilogue) {
                if (use_zbaic) aic_wait_oproj_chunk_zbaic(k_last & 3u);
                else           aic_wait_oproj_chunk_from_aiv(k_last & 3u, true);
                aic_run_n12_oproj_chunk_m384<WeightND>(gp_l, sp_arr[sl], blk, 0u, 6u * HEAD_DIM, true, false);
                if (use_zbaic) aic_wait_oproj_chunk_zbaic((k_last + 1u) & 3u);
                else           aic_wait_oproj_chunk_from_aiv((k_last + 1u) & 3u, true);
                aic_run_n12_oproj_chunk_m384<WeightND>(gp_l, sp_arr[sl], blk, 6u * HEAD_DIM, 6u * HEAD_DIM, false, true);
            } else {
                if (use_zbaic) aic_wait_oproj_chunk_zbaic(k_last & 3u);
                else           aic_wait_oproj_chunk_from_aiv(k_last & 3u, true);
#if MKDA_ENABLE_TP
                aic_run_n12_oproj_m384<WeightND>(gp_l, sp_arr[sl], blk, (p.tp_world_size > 1u) || (p.seq_gather_dst == nullptr));
#elif MKDA_ENABLE_SEQ_GATHER
                aic_run_n12_oproj_m384<WeightND>(gp_l, sp_arr[sl], blk, (p.seq_gather_dst == nullptr));
#else
                aic_run_n12_oproj_m384<WeightND>(gp_l, sp_arr[sl], blk);
#endif
            }
        }
    } else {
        __ubuf__ RecurrentUBPlan& rub = *ub_ptr<RecurrentUBPlan>(0ull);
        vec::aiv_load_norm_gamma(rub.norm_gamma, p);

        MegaKdaParams p_schb = p;
        p_schb.hidden_2d_rows = 0u;
        if (uniform_2d
#if MKDA_ENABLE_SEQ_GATHER
            && (p.seq_gather_src == nullptr)
#endif
#if MKDA_ENABLE_TP
            && (p.tp_world_size <= 1u)
#endif
        ) {
            p_schb.query_start_loc   = nullptr;
            p_schb.query_start_loc_b = 0u;
        }

        uint32_t aiv_sync_ep = 0u;

        // Prologue overlap (ONLY g=0!): hidden behind AIC QKV(0) -> FREE Precommit(0) with ZERO AIV idle!
        bool precom_g0 = false;
        if (any_replay_acc) {
            uint32_t b0_0 = 0u, bc_0 = 0u;
            n12_get_bounds(p, pl, use_explicit_plan, 0u, b0_0, bc_0);
            const MegaKdaParams gp0 = slice_n12_group_params(p, b0_0, bc_0, uniform_2d);
            if (vec::aiv_has_replay_acc_ge(gp0, 1u)) {
                const bool mix0 = vec::aiv_has_mixed_replay_acc(gp0);
                vec::aiv_precommit_replay_g1(rub, gp0, 0u, p.N, aiv_id, num_aiv, mix0);
                if (mix0) n12_aiv_only_sync(aiv_sync_ep);
                precom_g0 = true;
            }
        }

        for (uint32_t g = 0u; g < G_eff; ++g) {
            const uint32_t sl = g & 1u;
            uint32_t b0_c = 0u, bc_c = 0u;
            n12_get_bounds(p, pl, use_explicit_plan, g, b0_c, bc_c);
            const MegaKdaParams gp_c = slice_n12_group_params(p, b0_c, bc_c, uniform_2d);
            const bool is_split_last = split_epilogue && (g + 1u == G_eff);

            if (!is_split_last) {
                bool did_pc = (g == 0u) ? precom_g0 : false;
                if (any_replay_acc && (!did_pc) && vec::aiv_has_replay_acc_ge(gp_c, 1u) &&
                    vec::aiv_has_mixed_replay_acc(gp_c)) {
                    vec::aiv_precommit_replay_g1(rub, gp_c, 0u, p.N, aiv_id, num_aiv, true);
                    n12_aiv_only_sync(aiv_sync_ep);
                    did_pc = true;
                }
                if (use_zbaic) aiv_wait_panel_zbaic(g & 3u);
                else           aiv_wait_panel_from_aic(g & 3u, true);
                if (p.replayssm_enabled != 0u) {
                    n12_aiv_run_rec_seg<HasExtGate>(
                        rub, gp_c, sp_arr[sl], did_pc, 0u, p.N, aiv_id, num_aiv, raw_buf[sl]);
                } else {
                    vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                        rub, p_schb, sp_arr[sl].ws_q, sp_arr[sl].ws_k, sp_arr[sl].ws_v,
                        sp_arr[sl].ws_decay, sp_arr[sl].ws_beta, sp_arr[sl].ws_gate,
                        b0_c, bc_c, 0u, p.N * bc_c, aiv_id, num_aiv, true,
                        nullptr, sp_arr[sl].ws_yg_fp8, sp_arr[sl].ws_yg_scale,
                        raw_buf[sl], 0u, p.N);
                }
                if (use_zbaic) aiv_notify_oproj_chunk_zbaic(g & 3u);
                else           aiv_notify_oproj_chunk_to_aic(g & 3u);
            } else {
                // Split Epilogue: Chunk 0 (h=[0..6)) -> notify AIC -> Chunk 1 (h=[6..12)) -> notify AIC!
                const bool mix_c = any_replay_acc && vec::aiv_has_replay_acc_ge(gp_c, 1u) &&
                                   vec::aiv_has_mixed_replay_acc(gp_c);
                if (mix_c) {
                    vec::aiv_precommit_replay_g1(rub, gp_c, 0u, 6u, aiv_id, num_aiv, true);
                    n12_aiv_only_sync(aiv_sync_ep);
                }
                if (use_zbaic) aiv_wait_panel_zbaic(g & 3u);
                else           aiv_wait_panel_from_aic(g & 3u, true);
                if (p.replayssm_enabled != 0u) {
                    n12_aiv_run_rec_seg<HasExtGate>(
                        rub, gp_c, sp_arr[sl], mix_c, 0u, 6u, aiv_id, num_aiv, raw_buf[sl]);
                } else {
                    vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                        rub, p_schb, sp_arr[sl].ws_q, sp_arr[sl].ws_k, sp_arr[sl].ws_v,
                        sp_arr[sl].ws_decay, sp_arr[sl].ws_beta, sp_arr[sl].ws_gate,
                        b0_c, bc_c, 0u, 6u * bc_c, aiv_id, num_aiv, true,
                        nullptr, sp_arr[sl].ws_yg_fp8, sp_arr[sl].ws_yg_scale,
                        raw_buf[sl], 0u, p.N);
                }
                if (use_zbaic) aiv_notify_oproj_chunk_zbaic(g & 3u);
                else           aiv_notify_oproj_chunk_to_aic(g & 3u);

                if (mix_c) {
                    vec::aiv_precommit_replay_g1(rub, gp_c, 6u, 12u, aiv_id, num_aiv, true);
                    n12_aiv_only_sync(aiv_sync_ep);
                }
                if (p.replayssm_enabled != 0u) {
                    n12_aiv_run_rec_seg<HasExtGate>(
                        rub, gp_c, sp_arr[sl], mix_c, 6u, 12u, aiv_id, num_aiv, raw_buf[sl]);
                } else {
                    vec::aiv_run_recurrent_range<HasExtGate, true, false, true, true>(
                        rub, p_schb, sp_arr[sl].ws_q, sp_arr[sl].ws_k, sp_arr[sl].ws_v,
                        sp_arr[sl].ws_decay, sp_arr[sl].ws_beta, sp_arr[sl].ws_gate,
                        b0_c, bc_c, 6u * bc_c, 12u * bc_c, aiv_id, num_aiv, true,
                        nullptr, sp_arr[sl].ws_yg_fp8, sp_arr[sl].ws_yg_scale,
                        raw_buf[sl], 0u, p.N);
                }
                if (use_zbaic) aiv_notify_oproj_chunk_zbaic((g + 1u) & 3u);
                else           aiv_notify_oproj_chunk_to_aic((g + 1u) & 3u);
            }
        }
    }
}

// =============================================================================
// Dedicated 14-TU-Isolated Entrypoint: MegaKDA v6.3 TP8 (N=12) M<=384 Streaming
//   - Lives exclusively in TU_ROLE==2 (mxfp8_{lr,ext1}_{nz,nd}_dm.o) as its own __global__ ELF!
//   - Zero ELF / I-cache shift on N=96 mega_kda_stream_g1_dual_m_kernel, TU_ROLE==1, or BF16!
//   - Covers N=12 G>=2 (e.g. B=128/256 S=6) Dual-M FusedConv + Tapered Prologue/Epilogue
//     AND N=12 G==1 M in [256..384] S>=2 (e.g. B=43..64 S=6) 100% 2-BF16 CubeH0!
// =============================================================================
template <bool HasExtGate, bool WeightND = false, bool HasLowRankGate = false>
__global__ __mix__(1, 2) void mega_kda_n12_mg_kernel(const MegaKdaParams p) {
    AscendC::InitSocState();
#if MKDA_T033_DIAG
    const uint64_t t033_entry_tick = static_cast<uint64_t>(get_sys_cnt());
#endif
    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;

    uint32_t sub = 0u;
    if ASC_IS_AIV {
        sub = get_subblockid();
    }
    uint32_t sync_epoch = 0u;
#if MKDA_ENABLE_TP && defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    bool defer_aiv_dcci = false;
#endif

    if ASC_IS_AIC {
#if MKDA_ENABLE_TP
        icache_preload<8u>();
#endif
        gm_dcache_invalidate_aic_dual_m(p);
        if (p.replayssm_enabled != 0u && p.replayssm_ring_indices != nullptr &&
            p.replayssm_ring_indices != p.ssm_state_indices) {
            const uint64_t ring_elem = ((p.idx_i64_mask & MKDA_I64_RING_IDX) != 0u) ? 8ull : 4ull;
            const uint64_t ring_n    = (p.ring_idx_len > p.B) ? static_cast<uint64_t>(p.ring_idx_len) : static_cast<uint64_t>(p.B);
            gm_dcache_invalidate_range(p.replayssm_ring_indices, ring_n * ring_elem);
            asc_sync();
        }
#if MKDA_ENABLE_TP
        tp_aic_invalidate_sym(p);
#else
        icache_preload<8u>();
#endif
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
    } else {
#if MKDA_ENABLE_TP
        // v6.6-RC10: Exact-fit L1I/L2 preload BEFORE dcache invalidation overlaps cold .text fetch
        // with prologue work with zero AIC/BIU bus contention.
        icache_preload<4u>();
#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
        if constexpr (HasLowRankGate && !HasExtGate) {
            icache_preload_fn<2u>(&n12_b128_pc_tier_tp_aiv_ub);
#if MKDA_ENABLE_TP_GEN
            if (p.S == 8u && p.B == 128u) {
#if MKDA_T033_ENABLE_B1
                icache_preload_fn<8u>(&run_n12_g2x512_s8_tp_direct<WeightND>);
                icache_preload_fn<6u>(&vec::aiv_tp_g2x512_quant_local_bf16_all64);
#else
                icache_preload_fn<8u>(&run_n12_g4_s8_tp_direct<WeightND>);
                icache_preload_fn<8u>(&vec::aiv_tp_g4_prep_and_ag0);
#endif
            } else if (p.S == 8u && p.B == 64u) {
                icache_preload_fn<8u>(&run_n12_g2_2ch0_zbaic<WeightND, 2u>);
                icache_preload_fn<8u>(&vec::aiv_tp_g2_prep_and_ag0);
            } else {
                icache_preload_fn<8u>(&run_n12_g2_2ch0_zbaic<WeightND, 1u>);
                icache_preload_fn<8u>(&vec::aiv_tp_g2_prep_and_ag0);
            }
#else
            icache_preload_fn<8u>(&run_n12_g2_2ch0_zbaic<WeightND>);
            icache_preload_fn<8u>(&vec::aiv_tp_g2_prep_and_ag0);
#endif
            defer_aiv_dcci = tp_can_defer_aiv_dcci(p);
        }
        if (!defer_aiv_dcci) {
            if (p.tp_world_size > 1u) {
                gm_dcache_invalidate_aiv_tp(p);
            } else {
                gm_dcache_invalidate();
            }
        }
#else
        if (p.tp_world_size > 1u) {
            gm_dcache_invalidate_aiv_tp(p);
        } else {
            gm_dcache_invalidate();
        }
#endif
#else
        gm_dcache_invalidate();
        icache_preload<8u>();
#endif
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
    }

    if (p.num_groups == 0u || p.m_tile_seqs == 0u || p.B == 0u || p.S == 0u) return;
#if MKDA_ENABLE_TP
    const bool uniform_2d = (p.tp_world_size > 1u || p.seq_gather_src != nullptr) ? true : is_dense_uniform_2d(p);
    bool tp_g2_direct = false;
#if MKDA_ENABLE_TP_GEN && defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    if constexpr (HasLowRankGate && !HasExtGate) {
        if ((p.tp_world_size == 8u) && (p.tp_b_local == 16u) && (p.tp_b_out_local == 16u) &&
            (p.seq_gather_src == nullptr) && (p.seq_gather_dst == nullptr) &&
            uniform_2d && (p.hidden_is_prequant_fp8 != 0u) && (p.num_groups == 4u) &&
            (p.num_slots >= 2u) && (p.N == 12u) && (p.B == 128u) && (p.group_b == 32u) && (p.S == 8u) &&
            (p.P == 1536u) && (p.H == 7168u) && (p.num_cores == 32u) &&
            (p.replayssm_enabled != 0u) && (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
            (p.replayssm_track_indices == nullptr) && (p.replayssm_rawv != nullptr) &&
            (p.replayssm_beta != nullptr) && (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f)) {
            const uint64_t raw_slot_b = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
            const uint64_t mat_b      = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
            const uint64_t beta_b     = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
            const uint64_t yg_b       = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P) +
                                        dm_align512_u64(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));
            constexpr uint64_t CH0_S8_SLOT_B = 384ull * (cubeh0::KQ2_BYTES + 8192ull + 1024ull);
            const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * CH0_S8_SLOT_B + 16384ull;
#if MKDA_T033_ENABLE_B1
            if ((p.N_pad == 16u) &&
                (p.ws_off_raw_qkv >= T033_G2X512_LOW_NEED_B) &&
                (p.ws_off_fa_tmp > p.ws_off_raw_qkv) &&
                ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= T033_G2X512_HIGH_NEED_B)) {
                const N12G2x512Bufs g2_bufs = n12_make_g2x512_s8_bufs(p);
#if MKDA_T033_DIAG
                run_n12_g2x512_s8_tp_direct<WeightND>(p, g2_bufs, blk, blk * 2u + sub, p.num_cores * 2u, t033_entry_tick);
#else
                run_n12_g2x512_s8_tp_direct<WeightND>(p, g2_bufs, blk, blk * 2u + sub, p.num_cores * 2u);
#endif
                return;
            }
#endif
            if ((p.ws_off_fa_tmp > p.ws_off_raw_qkv) && ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= need_bytes)) {
                const N12Ch0Bufs bufs = n12_make_ch0_bufs(p);
                run_n12_g4_s8_tp_direct<WeightND>(p, bufs, blk, blk * 2u + sub, p.num_cores * 2u);
                return;
            }
        }
    }
#endif
#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    if constexpr (HasLowRankGate && !HasExtGate) {
        if ((p.tp_world_size > 1u) && (p.tp_b_out_local <= 64u) && uniform_2d &&
            (p.hidden_is_prequant_fp8 != 0u) && (p.num_groups == 2u) &&
            (p.num_slots >= 2u) && (p.N == 12u) && (p.group_b <= 64u) &&
#if MKDA_ENABLE_TP_GEN
            (p.S >= 2u) && ((p.S <= 6u) || ((p.S == 8u) && (p.group_b <= 32u))) &&
#else
            (p.S >= 2u) && (p.S <= 6u) &&
#endif
            (p.replayssm_enabled != 0u) &&
            (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
            (p.replayssm_track_indices == nullptr) && (p.replayssm_rawv != nullptr) &&
            (p.replayssm_beta != nullptr) && (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f)) {
            const uint64_t raw_slot_b = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
            const uint64_t mat_b      = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
            const uint64_t beta_b     = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
            const uint64_t yg_b       = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P) +
                                        dm_align512_u64(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));
            constexpr uint64_t N12_CH0_SLOT_B = 768ull * (cubeh0::KQ2_BYTES + 6144ull + 1024ull);
            const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * N12_CH0_SLOT_B;
            if ((p.ws_off_fa_tmp > p.ws_off_raw_qkv) && ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= need_bytes)) {
                tp_g2_direct = true;
            }
        }
    }
#endif
    if ((p.tp_world_size > 1u) && (!tp_g2_direct)) {
        if ASC_IS_AIV {
            vec::aiv_tp_allgather_mxfp8_x(p, blk * 2u + sub, p.num_cores * 2u);
        }
        global_sync_all(sync_epoch);
    }
#elif MKDA_ENABLE_SEQ_GATHER
    const bool uniform_2d = (p.seq_gather_src != nullptr) ? true : is_dense_uniform_2d(p);
#else
    const bool uniform_2d = is_dense_uniform_2d(p);
#endif
#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    if constexpr (HasLowRankGate && !HasExtGate) {
        if (uniform_2d && (p.hidden_is_prequant_fp8 != 0u) && (p.num_groups == 2u) &&
            (p.num_slots >= 2u) && (p.N == 12u) && (p.group_b <= 64u) &&
#if MKDA_ENABLE_TP_GEN
            (p.S >= 2u) && ((p.S <= 6u) || ((p.S == 8u) && (p.group_b <= 32u))) &&
#else
            (p.S >= 2u) && (p.S <= 6u) &&
#endif
            (p.replayssm_enabled != 0u) &&
            (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
            (p.replayssm_track_indices == nullptr) && (p.replayssm_rawv != nullptr) &&
            (p.replayssm_beta != nullptr) && (p.lower_bound >= -6.0f) && (p.lower_bound <= 0.0f)) {
            const uint64_t raw_slot_b = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * 3ull * p.P * sizeof(bf16));
            const uint64_t mat_b      = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P * sizeof(bf16));
            const uint64_t beta_b     = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.N_pad * sizeof(bf16));
            const uint64_t yg_b       = dm_align512_u64(static_cast<uint64_t>(p.group_rows) * p.P) +
                                        dm_align512_u64(static_cast<uint64_t>(p.group_rows) * (p.P >> 5));
            constexpr uint64_t N12_CH0_SLOT_B = 768ull * (cubeh0::KQ2_BYTES + 6144ull + 1024ull);
            const uint64_t need_bytes = 4ull * raw_slot_b + 2ull * mat_b + 2ull * beta_b + 2ull * yg_b + 2ull * N12_CH0_SLOT_B;
            if ((p.ws_off_fa_tmp > p.ws_off_raw_qkv) && ((p.ws_off_fa_tmp - p.ws_off_raw_qkv) >= need_bytes)) {
                const N12Ch0Bufs bufs = n12_make_ch0_bufs(p);
#if MKDA_ENABLE_TP_GEN
                if (p.tp_world_size == 8u && p.B == 64u && p.S == 8u) {
                    run_n12_g2_2ch0_zbaic<WeightND, 2u>(p, bufs, blk, blk * 2u + sub, p.num_cores * 2u, true, defer_aiv_dcci);
                } else {
                    run_n12_g2_2ch0_zbaic<WeightND, 1u>(p, bufs, blk, blk * 2u + sub, p.num_cores * 2u, true, defer_aiv_dcci);
                }
#elif MKDA_ENABLE_TP
                run_n12_g2_2ch0_zbaic<WeightND>(p, bufs, blk, blk * 2u + sub, p.num_cores * 2u, true, defer_aiv_dcci);
#else
                run_n12_g2_2ch0_zbaic<WeightND>(p, bufs, blk, blk * 2u + sub, p.num_cores * 2u, true);
#endif
#if MKDA_ENABLE_TP
                if ((p.tp_world_size > 1u) && (!tp_g2_direct)) {
                    global_sync_all(sync_epoch);
                    if ASC_IS_AIV {
                        vec::aiv_tp_reducescatter_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
                    }
                }
#endif
                return;
            }
        }
    }
#endif
#if MKDA_ENABLE_TP
    bool did_sg_dst = false;
    run_n12_m384_mg_streamed<HasExtGate, WeightND, HasLowRankGate>(
        p, blk, sub, uniform_2d, sync_epoch, (p.tp_world_size > 1u), &did_sg_dst);
    if (p.tp_world_size > 1u) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_tp_reducescatter_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
        }
        return;
    }
    if (__builtin_expect((!did_sg_dst) && (p.seq_gather_dst != nullptr), 0)) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_seq_gather_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
        }
        return;
    }
#elif MKDA_ENABLE_SEQ_GATHER
    bool did_sg_dst = false;
    run_n12_m384_mg_streamed<HasExtGate, WeightND, HasLowRankGate>(
        p, blk, sub, uniform_2d, sync_epoch, false, &did_sg_dst);
    if (__builtin_expect((!did_sg_dst) && (p.seq_gather_dst != nullptr), 0)) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_seq_gather_bf16_out(p, blk * 2u + sub, p.num_cores * 2u);
        }
        return;
    }
#else
    run_n12_m384_mg_streamed<HasExtGate, WeightND, HasLowRankGate>(
        p, blk, sub, uniform_2d, sync_epoch, false);
#endif
    if (p.hidden_2d_rows != 0u && (!uniform_2d)) {
        global_sync_all(sync_epoch);
        if ASC_IS_AIV {
            vec::aiv_unpack_bsh_to_ragged_2d(p, blk * 2u + sub, p.num_cores * 2u);
        }
    }
}
#endif  // CCE_MEGA_KDA_TU_ROLE != 1

#ifdef CCE_MEGA_KDA_DEFINE_COMMIT_KERNEL
// Companion Standalone Multi-Layer Commit/Flush Kernel (commit_kda_replayssm)
//   Replays accepted [0..accept_lens[b]-1] across [num_layers, B, N] in-place into checkpoint_state.
__global__ __mix__(1, 2) void commit_kda_replayssm_cce_kernel(const CommitReplaySsmParams p) {
    AscendC::InitSocState();
    const uint32_t blk = get_block_idx();
    if (blk >= p.num_cores) return;

    gm_dcache_invalidate();
    if ASC_IS_AIV {
        const uint32_t sub = get_subblockid();
        const uint32_t aiv_id = blk * 2u + sub;
        const uint32_t num_aiv = p.num_cores * 2u;
        icache_preload<8u>();
        asc_set_gm2ub_loop_size(1ul, 1ul);
        asc_set_ub2gm_loop_size(1ul, 1ul);
        asc_set_ctrl(1ull << 49);
        __ubuf__ CommitReplayUBPlan& ub = *ub_ptr<CommitReplayUBPlan>(0ull);
        vec::aiv_run_commit_replayssm(ub, p, aiv_id, num_aiv);
    }
}
#endif

aclError launch_mega_kda_cce_ext0_nz(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_ext1_nz(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_ext0_nd(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_ext1_nd(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_lr_nz(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_lr_nd(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_mxfp8_ext1_nz(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_mxfp8_ext1_nd(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_mxfp8_lr_nz(const MegaKdaParams& params, aclrtStream stream);
aclError launch_mega_kda_cce_mxfp8_lr_nd(const MegaKdaParams& params, aclrtStream stream);
aclError launch_commit_kda_replayssm_cce(const CommitReplaySsmParams& params, aclrtStream stream);

}  // namespace megakda
