#pragma once

#include <cstdint>

#include "mega_kda_memory.h"
#include "mega_kda_params.h"
#include "mega_kda_sync.h"
#include "mega_kda_hw_guards.h"

namespace megakda {

// =============================================================================
// AIC Cube GEMM Primitives for Ascend 950 (dav-3510)
//   - Compile-time <bool WeightND> supports BOTH:
//       * WeightND == true  : Native ND BF16 weights W[N_total, K_full] converted
//                             on-the-fly via hardware asc_copy_gm2l1_nd2nz -> L1 NZ!
//                             ZERO npu_format_cast, ZERO NZ shadow weight memory!
//       * WeightND == false : FRACTAL_NZ weights W[K/16, N_pad/16, 16(n), 16(k)]
//   - ND activations A[M, K] converted on-the-fly via asc_copy_gm2l1_nd2nz
//   - L0A Nz [K/16, M/16, 16(m), 16(k)], L0B Zn [K/16, N/16, 16(n), 16(k)]
//   - FixPipe hardware FP32->BF16 + Nz->ND directly to GM (Beta, Decay, Z, O_proj),
//     FP32->BF16 Nz directly to L1 (Fa), and FP32 Nz->ND split-M directly to 2 AIV UBs (QKV)!
// =============================================================================

template <bool WeightND>
__aicore__ inline void aic_load_a_nd2nz(
    __cbuf__ bf16* dst_l1,
    __gm__ const bf16* src_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t k_tile,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    if constexpr (WeightND) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }
    asc_copy_gm2l1_nd2nz(
        dst_l1,
        const_cast<__gm__ bf16*>(src_gm),
        static_cast<uint64_t>(k_full) * sizeof(bf16),
        l2_mode,
        static_cast<uint16_t>(m_valid),
        k_tile,
        0ull,
        false);
}

__aicore__ inline void aic_load_w_nz(
    __cbuf__ bf16* dst_l1,
    __gm__ const bf16* w_gm,
    uint32_t n0,
    uint32_t k0,
    uint32_t n_tile,
    uint32_t k_tile,
    uint32_t n_pad_total,
    asc_load_l2_cache_mode l2_mode
) {
    const uint64_t elem_off =
        static_cast<uint64_t>(k0) * static_cast<uint64_t>(n_pad_total) +
        static_cast<uint64_t>(n0) * static_cast<uint64_t>(FRACTAL_W);
    __gm__ bf16* src = const_cast<__gm__ bf16*>(w_gm + elem_off);
    const uint32_t k_fracs = k_tile / FRACTAL_W;
    const uint32_t burst_len_bytes = n_tile * FRACTAL_W * sizeof(bf16);
    if (n_tile == n_pad_total) {
        const uint32_t total_bytes = k_fracs * burst_len_bytes;
        asc_copy_gm2l1_align(
            dst_l1, src, 1u, total_bytes,
            0u, 0u, false, l2_mode,
            static_cast<uint64_t>(total_bytes), total_bytes);
    } else {
        asc_copy_gm2l1_align(
            dst_l1, src, k_fracs, burst_len_bytes,
            0u, 0u, false, l2_mode,
            static_cast<uint64_t>(n_pad_total) * FRACTAL_W * sizeof(bf16),
            burst_len_bytes);
    }
}

template <bool WeightND>
__aicore__ inline void aic_load_w_tile(
    __cbuf__ bf16* dst_l1,
    __gm__ const bf16* w_gm,
    uint32_t n0,
    uint32_t k0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t k_tile,
    uint32_t n_pad_total,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    if constexpr (WeightND) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
        __gm__ const bf16* src =
            w_gm + static_cast<uint64_t>(n0) * static_cast<uint64_t>(k_full) + static_cast<uint64_t>(k0);
        asc_copy_gm2l1_nd2nz(
            dst_l1,
            const_cast<__gm__ bf16*>(src),
            static_cast<uint64_t>(k_full) * sizeof(bf16),
            l2_mode,
            static_cast<uint16_t>(n_valid),
            k_tile,
            0ull,
            false);
    } else {
        (void)n_valid;
        (void)k_full;
        aic_load_w_nz(dst_l1, w_gm, n0, k0, n_pad_tile, k_tile, n_pad_total, l2_mode);
    }
}

template <bool WeightND, bool AIsNZ>
__aicore__ inline void aic_load_a_gemm(
    __cbuf__ bf16* dst_l1,
    __gm__ const bf16* a_gm_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t k_off,
    uint32_t k_tile,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    if constexpr (AIsNZ) {
        const uint32_t bytes = m_pad * k_tile * static_cast<uint32_t>(sizeof(bf16));
        asc_copy_gm2l1_align(
            dst_l1,
            const_cast<__gm__ bf16*>(a_gm_row_base + static_cast<uint64_t>(k_off) * m_pad),
            1u, bytes, 0u, 0u, false, l2_mode,
            static_cast<uint64_t>(bytes), bytes);
    } else {
        aic_load_a_nd2nz<WeightND>(dst_l1, a_gm_row_base + k_off, m_valid, m_pad, k_tile, k_full, l2_mode);
    }
}

template <bool WeightND, bool AIsNZ>
__aicore__ inline void aic_load_w_gemm(
    __cbuf__ bf16* dst_l1,
    __gm__ const bf16* w_gm,
    uint32_t n0,
    uint32_t k0,
    uint32_t n_tile,
    uint32_t k_tile,
    uint32_t n_pad_total,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    if constexpr (WeightND && AIsNZ) {
        // asc_set_gm2l1_nz_para(1, 1, n_tile, 0) hoisted once before the K-loop!
        __gm__ const bf16* src =
            w_gm + static_cast<uint64_t>(n0) * static_cast<uint64_t>(k_full) + static_cast<uint64_t>(k0);
        asc_copy_gm2l1_nd2nz(
            dst_l1, const_cast<__gm__ bf16*>(src),
            static_cast<uint64_t>(k_full) * sizeof(bf16), l2_mode,
            static_cast<uint16_t>(n_tile), k_tile, 0ull, false);
    } else {
        aic_load_w_tile<WeightND>(dst_l1, w_gm, n0, k0, n_tile, n_tile, k_tile, n_pad_total, k_full, l2_mode);
    }
}

// General double-buffered GEMM tile accumulating into L0C:
//   C_l0c[m_pad, n_tile] = (c_init ? 0 : C_l0c) + A[m_valid, k_start:k_start+k_len] @ W[n0:n0+n_tile, k_start:k_start+k_len]^T
// Constraints:
//   - m_pad = ceil_align(m_valid, 16) <= 128
//   - n_tile in {128, 256, 384} (all M <= 128 via 512 KB double-buffered KC=256 L1!)
//   - k_len % 16 == 0, k_start % 16 == 0
//   - Dual-engine MTE2 ordering (WFirst = true): issues HBM weight fetch BEFORE L2 A load
//     on the disjoint MTE2 sub-engine (gm2l1_align vs gm2l1_nd2nz), reaching 3.13 TB/s on standard FRACTAL_NZ
//     and +10 us on Full-ND with pre-NZ A! Defaults to false so small-N L2-resident (TP16) and large-M G>=2
//     callers preserve exact A->W scheduling with zero regression.
//   - All MTE2/MTE1/M events are cleanly drained before returning; PIPE_M -> PIPE_FIX is left to caller.
template <bool WeightND, bool WFirst = false, bool AIsNZ = false, bool AllowKC384 = false>
__aicore__ inline void aic_gemm_tile_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const bf16* a_gm_row_base,
    __gm__ const bf16* w_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u
) {
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    const bool mode_384 = (n_tile > 256u);
    const uint32_t KS = mode_384 ? 32u : ((n_tile > 128u) ? 64u : 128u);
    // Dynamic Max KC inside 512 KB double-buffered L1 when AllowKC384=true:
    //   - WeightND==false (FRACTAL_NZ): full dynamic KC in [256..512] aligned to KS
    //     (B=16 O_proj: 384, QKV P3: 512; B=8 O_proj: 448, QKV: 288-320; B=2 O_proj: 512, QKV: 320 -> 3.59 TB/s!).
    //   - WeightND==true  (Full-ND): exact compile-time KC=384 for O_proj (n_tile<=224, m_pad<=64, k_len>=768)
    //     with fixed CubeMem offsets (preserving full ND bandwidth with 0 nd2nz cliff!).
    uint32_t KC = 256u;
    const bool nd_kc_big = WeightND && AllowKC384 && (!mode_384) && (n_tile <= 224u) && (m_pad <= 64u) && (k_len >= 768u);
    if constexpr (AllowKC384) {
        if constexpr (!WeightND) {
            if (k_len >= 512u) {
                uint32_t kc_dyn = (131072u / (m_pad + n_tile)) & ~(KS - 1u);
                if (kc_dyn > 512u) kc_dyn = 512u;
                if (kc_dyn > k_len) kc_dyn = k_len & ~(KS - 1u);
                if (kc_dyn >= 256u) KC = kc_dyn;
            }
        } else if (nd_kc_big) {
            KC = 384u;
        }
    }

    __cbuf__ bf16* a_l1[2];
    __cbuf__ bf16* b_l1[2];
    if constexpr (AllowKC384 && !WeightND) {
        const uint64_t dyn_a_slot = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(KC) * sizeof(bf16);
        const uint64_t dyn_b_slot = static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(KC) * sizeof(bf16);
        const uint64_t dyn_b_off0 = 2ull * dyn_a_slot;
        a_l1[0] = l1_ptr<bf16>(0ull);
        a_l1[1] = l1_ptr<bf16>(dyn_a_slot);
        b_l1[0] = l1_ptr<bf16>(dyn_b_off0);
        b_l1[1] = l1_ptr<bf16>(dyn_b_off0 + dyn_b_slot);
    } else {
        a_l1[0] = l1_ptr<bf16>(nd_kc_big ? 0ull : (mode_384 ? CubeMem::GEMM384_A_L1_OFF_0 : CubeMem::GEMM_A_L1_OFF_0));
        a_l1[1] = l1_ptr<bf16>(nd_kc_big ? 49152ull : (mode_384 ? CubeMem::GEMM384_A_L1_OFF_1 : CubeMem::GEMM_A_L1_OFF_1));
        b_l1[0] = l1_ptr<bf16>(nd_kc_big ? 98304ull : (mode_384 ? CubeMem::GEMM384_B_L1_OFF_0 : CubeMem::GEMM_B_L1_OFF_0));
        b_l1[1] = l1_ptr<bf16>(nd_kc_big ? 270336ull : (mode_384 ? CubeMem::GEMM384_B_L1_OFF_1 : CubeMem::GEMM_B_L1_OFF_1));
    }
    __ca__ bf16* l0a[2] = {
        l0a_ptr<bf16>(0ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES),
    };
    __cb__ bf16* l0b[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    const uint32_t m_fracs = m_pad / FRACTAL_W;
    const uint32_t n_fracs = n_tile / FRACTAL_W;
    const uint32_t k_iters = (AllowKC384 && !WeightND) ? dev_ceil_div(k_len, KC)
                           : (nd_kc_big ? dev_ceil_div(k_len, 384u) : ((k_len + 255u) >> 8));

    if constexpr (WeightND && AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_tile), 0u);
    } else if constexpr (!WeightND && !AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }

    // Prologue: prefetch k_iter = 0 into L1 slot 0
    {
        const uint32_t kc0 = (k_len < KC) ? k_len : KC;
        if constexpr (WFirst) {
            aic_load_w_gemm<WeightND, AIsNZ>(b_l1[0], w_gm, n0, k_start, n_tile, kc0, n_pad_total, wk_full, w_l2_mode);
            aic_load_a_gemm<WeightND, AIsNZ>(a_l1[0], a_gm_row_base, m_valid, m_pad, k_start, kc0, k_full, a_l2_mode);
        } else {
            aic_load_a_gemm<WeightND, AIsNZ>(a_l1[0], a_gm_row_base, m_valid, m_pad, k_start, kc0, k_full, a_l2_mode);
            aic_load_w_gemm<WeightND, AIsNZ>(b_l1[0], w_gm, n0, k_start, n_tile, kc0, n_pad_total, wk_full, w_l2_mode);
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off = k_start + ki * KC;
        const uint32_t rem_k = k_len - ki * KC;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            const uint32_t k_nxt = k_off + KC;
            const uint32_t rem_nxt = k_len - (ki + 1u) * KC;
            const uint32_t kc_nxt = (rem_nxt < KC) ? rem_nxt : KC;
            if constexpr (WFirst) {
                aic_load_w_gemm<WeightND, AIsNZ>(b_l1[nxt_l1], w_gm, n0, k_nxt, n_tile, kc_nxt, n_pad_total, wk_full, w_l2_mode);
                aic_load_a_gemm<WeightND, AIsNZ>(a_l1[nxt_l1], a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
            } else {
                aic_load_a_gemm<WeightND, AIsNZ>(a_l1[nxt_l1], a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                aic_load_w_gemm<WeightND, AIsNZ>(b_l1[nxt_l1], w_gm, n0, k_nxt, n_tile, kc_nxt, n_pad_total, wk_full, w_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint32_t ks_len = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint32_t ks_fracs = ks_len / FRACTAL_W;
            const uint32_t ks_f_start = ks_off / FRACTAL_W;
            const uint32_t cur_l0 = l0_step & 1u;

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            asc_copy_l12l0a(
                l0a[cur_l0], a_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
            asc_copy_l12l0b(
                l0b[cur_l0], b_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(n_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            if (l0_step == 0u && wait_l0c_free) {
                pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
            }

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            asc_mmad(
                l0c_dst, l0a[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m_pad),
                static_cast<uint16_t>(ks_len),
                static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE,
                true,
                false,
                c_init && (l0_step == 0u));
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    // Drain last 1-2 M -> MTE1 flags and ensure all MTE1 reads of L1 complete before next tile's MTE2!
    if (l0_step >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    }
    if (l0_step >= 2u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
}

// =============================================================================
// Weight-Stationary Dual-M GEMM (M_batch = 2, N_tile in {128, 256}, KC = 256, KS = 64):
//   Loads each W[n0:n0+n_tile, k:k+KC] tile ONCE into L1 & L0B and multiplies
//   TWO M-tiles (a0_gm -> l0c_dst0, a1_gm -> l0c_dst1), cutting W MTE2/ND2NZ
//   and L1->L0B traffic by 2.0x with 100% double-buffered L1/L0A/L0B!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_gemm_dual_m_to_l0c(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __gm__ const bf16* a0_gm_row_base,
    __gm__ const bf16* a1_gm_row_base,
    __gm__ const bf16* w_gm,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t n0,
    uint32_t n_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u
) {
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    constexpr uint32_t KC = 256u;
    constexpr uint32_t KS = 64u;

    __cbuf__ bf16* b_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM2_B_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM2_B_L1_OFF_1),
    };
    __cbuf__ bf16* a0_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM2_A0_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM2_A0_L1_OFF_1),
    };
    __cbuf__ bf16* a1_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM2_A1_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM2_A1_L1_OFF_1),
    };
    __ca__ bf16* l0a_0[2] = {
        l0a_ptr<bf16>(0ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES),
    };
    __ca__ bf16* l0a_1[2] = {
        l0a_ptr<bf16>(16384ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES + 16384ull),
    };
    __cb__ bf16* l0b[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    const uint32_t m0_fracs = m0_pad / FRACTAL_W;
    const uint32_t m1_fracs = m1_pad / FRACTAL_W;
    const uint32_t n_fracs  = n_tile / FRACTAL_W;
    const uint32_t k_iters  = dev_ceil_div(k_len, KC);
    const bool same_m_pad   = (m0_pad == m1_pad);

    if constexpr (!WeightND) {
        if (same_m_pad) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m0_pad), 0u);
        }
    }

    // Prologue: prefetch k_iter = 0 into L1 slot 0
    {
        const uint32_t kc0 = (k_len < KC) ? k_len : KC;
        if constexpr (!WeightND) {
            if (!same_m_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m0_pad), 0u);
        }
        aic_load_a_nd2nz<WeightND>(a0_l1[0], a0_gm_row_base + k_start, m0_valid, m0_pad, kc0, k_full, a_l2_mode);
        if constexpr (!WeightND) {
            if (!same_m_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m1_pad), 0u);
        }
        aic_load_a_nd2nz<WeightND>(a1_l1[0], a1_gm_row_base + k_start, m1_valid, m1_pad, kc0, k_full, a_l2_mode);
        aic_load_w_tile<WeightND>(b_l1[0], w_gm, n0, k_start, n_tile, n_tile, kc0, n_pad_total, wk_full, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off = k_start + ki * KC;
        const uint32_t rem_k = k_len - ki * KC;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            const uint32_t k_nxt = k_off + KC;
            const uint32_t rem_nxt = k_len - (ki + 1u) * KC;
            const uint32_t kc_nxt = (rem_nxt < KC) ? rem_nxt : KC;
            if constexpr (!WeightND) {
                if (!same_m_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m0_pad), 0u);
            }
            aic_load_a_nd2nz<WeightND>(a0_l1[nxt_l1], a0_gm_row_base + k_nxt, m0_valid, m0_pad, kc_nxt, k_full, a_l2_mode);
            if constexpr (!WeightND) {
                if (!same_m_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m1_pad), 0u);
            }
            aic_load_a_nd2nz<WeightND>(a1_l1[nxt_l1], a1_gm_row_base + k_nxt, m1_valid, m1_pad, kc_nxt, k_full, a_l2_mode);
            aic_load_w_tile<WeightND>(b_l1[nxt_l1], w_gm, n0, k_nxt, n_tile, n_tile, kc_nxt, n_pad_total, wk_full, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint32_t ks_len = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint32_t ks_fracs = ks_len / FRACTAL_W;
            const uint32_t ks_f_start = ks_off / FRACTAL_W;
            const uint32_t cur_l0 = l0_step & 1u;

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            asc_copy_l12l0a(
                l0a_0[cur_l0], a0_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m0_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m0_fracs), static_cast<uint16_t>(m0_fracs));
            asc_copy_l12l0a(
                l0a_1[cur_l0], a1_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m1_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m1_fracs), static_cast<uint16_t>(m1_fracs));
            asc_copy_l12l0b(
                l0b[cur_l0], b_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(n_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            if (l0_step == 0u && wait_l0c_free) {
                pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
            }

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            const bool init_now = c_init && (l0_step == 0u);
            asc_mmad(
                l0c_dst0, l0a_0[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m0_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            asc_mmad(
                l0c_dst1, l0a_1[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m1_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    if (l0_step >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    }
    if (l0_step >= 2u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
}

// =============================================================================
// Weight-Stationary Quad-M GEMM (M_batch = 4, N_tile = 128, KC = 256, KS = 64):
//   Loads each W[n0:n0+128, k:k+KC] tile ONCE into L1 and multiplies ALL FOUR
//   M-tiles (M up to 512!) into 4 x 64 KB L0C accumulators (256 KB exact),
//   cutting W_qkv / W_z MTE2/ND2NZ traffic by 4.0x on TP16 mb=8..32!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_gemm_quad_m_to_l0c(
    __cc__ float* const l0c_dst[4],
    __gm__ const bf16* const a_gm_rows[4],
    __gm__ const bf16* w_gm,
    const uint32_t m_valid[4],
    const uint32_t m_pad[4],
    uint32_t n0,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u
) {
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    constexpr uint32_t KC = 256u;
    constexpr uint32_t KS = 64u;
    constexpr uint32_t N_TILE = HEAD_DIM;  // 128
    constexpr uint32_t N_FRACS = N_TILE / FRACTAL_W;  // 8

    __cbuf__ bf16* b_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM4_B_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM4_B_L1_OFF_1),
    };
    __cbuf__ bf16* a0_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM4_A0_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM4_A0_L1_OFF_1),
    };
    __cbuf__ bf16* a1_l1[2] = {
        l1_ptr<bf16>(CubeMem::MM4_A1_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::MM4_A1_L1_OFF_1),
    };
    __ca__ bf16* l0a_0[2] = {
        l0a_ptr<bf16>(0ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES),
    };
    __ca__ bf16* l0a_1[2] = {
        l0a_ptr<bf16>(16384ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES + 16384ull),
    };
    __cb__ bf16* l0b[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    const uint32_t k_iters = dev_ceil_div(k_len, KC);
    const uint32_t total_steps = 2u * k_iters;
    const bool all_same_pad =
        (m_pad[0] == m_pad[1]) && (m_pad[0] == m_pad[2]) && (m_pad[0] == m_pad[3]);

    if constexpr (!WeightND) {
        if (all_same_pad) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad[0]), 0u);
        }
    }

    // Prologue (s = 0: ki = 0, sub = 0): prefetch b_l1[0] and a_pair[0]
    {
        const uint32_t kc0 = (k_len < KC) ? k_len : KC;
        aic_load_w_tile<WeightND>(b_l1[0], w_gm, n0, k_start, N_TILE, N_TILE, kc0, n_pad_total, k_full, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        if constexpr (!WeightND) {
            if (!all_same_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad[0]), 0u);
        }
        aic_load_a_nd2nz<WeightND>(a0_l1[0], a_gm_rows[0] + k_start, m_valid[0], m_pad[0], kc0, k_full, a_l2_mode);
        if constexpr (!WeightND) {
            if (!all_same_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad[1]), 0u);
        }
        aic_load_a_nd2nz<WeightND>(a1_l1[0], a_gm_rows[1] + k_start, m_valid[1], m_pad[1], kc0, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t s = 0u; s < total_steps; ++s) {
        const uint32_t ki = s >> 1u;
        const uint32_t sub = s & 1u;
        const uint32_t cur_a = s & 1u;
        const uint32_t nxt_a = cur_a ^ 1u;
        const uint32_t cur_b = ki & 1u;
        const uint32_t nxt_b = cur_b ^ 1u;
        const uint32_t rem_k = k_len - ki * KC;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (s + 1u < total_steps) {
            const uint32_t nxt_ki  = (s + 1u) >> 1u;
            const uint32_t nxt_sub = (s + 1u) & 1u;
            const uint32_t k_nxt   = k_start + nxt_ki * KC;
            const uint32_t rem_nxt = k_len - nxt_ki * KC;
            const uint32_t kc_nxt  = (rem_nxt < KC) ? rem_nxt : KC;

            if (nxt_sub == 0u) {
                if (nxt_ki >= 2u) {
                    pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + nxt_b);
                }
                aic_load_w_tile<WeightND>(b_l1[nxt_b], w_gm, n0, k_nxt, N_TILE, N_TILE, kc_nxt, n_pad_total, k_full, w_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + nxt_b);
            }
            if (s >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_a);
            }
            const uint32_t ni0 = nxt_sub * 2u;
            const uint32_t ni1 = ni0 + 1u;
            if constexpr (!WeightND) {
                if (!all_same_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad[ni0]), 0u);
            }
            aic_load_a_nd2nz<WeightND>(a0_l1[nxt_a], a_gm_rows[ni0] + k_nxt, m_valid[ni0], m_pad[ni0], kc_nxt, k_full, a_l2_mode);
            if constexpr (!WeightND) {
                if (!all_same_pad) asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad[ni1]), 0u);
            }
            aic_load_a_nd2nz<WeightND>(a1_l1[nxt_a], a_gm_rows[ni1] + k_nxt, m_valid[ni1], m_pad[ni1], kc_nxt, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_a);
        }

        if (sub == 0u) {
            pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u + cur_b);
        }
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_a);

        const uint32_t i0 = sub * 2u;
        const uint32_t i1 = i0 + 1u;
        const uint32_t m0_fracs = m_pad[i0] / FRACTAL_W;
        const uint32_t m1_fracs = m_pad[i1] / FRACTAL_W;
        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);

        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint32_t ks_len = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint32_t ks_fracs = ks_len / FRACTAL_W;
            const uint32_t ks_f_start = ks_off / FRACTAL_W;
            const uint32_t cur_l0 = l0_step & 1u;

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            asc_copy_l12l0a(
                l0a_0[cur_l0], a0_l1[cur_a],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m0_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m0_fracs), static_cast<uint16_t>(m0_fracs));
            asc_copy_l12l0a(
                l0a_1[cur_l0], a1_l1[cur_a],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m1_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m1_fracs), static_cast<uint16_t>(m1_fracs));
            asc_copy_l12l0b(
                l0b[cur_l0], b_l1[cur_b],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(N_FRACS), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(N_FRACS), static_cast<uint16_t>(N_FRACS));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            const bool init_now = c_init && (ki == 0u) && (ks_i == 0u);
            asc_mmad(
                l0c_dst[i0], l0a_0[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m_pad[i0]), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(N_TILE),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            asc_mmad(
                l0c_dst[i1], l0a_1[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m_pad[i1]), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(N_TILE),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }

        if (s + 2u < total_steps) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_a);
        }
        if (sub == 1u && (ki + 2u < k_iters)) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + cur_b);
        }
    }

    if (l0_step >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    }
    if (l0_step >= 2u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
}

// =============================================================================
// L1-Resident Weight GEMM for TP16 O_proj (P <= 768, N_tile = 256):
//   Assumes W[n0:n0+256, 0:P] is ALREADY loaded at CubeMem::OPROJ_RES_W_OFF!
//   Streams A[m_valid, 0:P] double-buffered in OPROJ_RES_A_OFF_{0,1} (KC = 256)
//   and multiplies against L1-resident W with ZERO W reloads across all M-tiles!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_gemm_tile_l1_w_resident(
    __cc__ float* l0c_dst,
    __gm__ const bf16* a_gm_row_base,
    __cbuf__ const bf16* w_l1_resident,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n_tile,
    uint32_t k_len,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode
) {
    constexpr uint32_t KC = 256u;
    constexpr uint32_t KS = 64u;

    __cbuf__ bf16* a_l1[2] = {
        l1_ptr<bf16>(CubeMem::OPROJ_RES_A_OFF_0),
        l1_ptr<bf16>(CubeMem::OPROJ_RES_A_OFF_1),
    };
    __ca__ bf16* l0a[2] = {
        l0a_ptr<bf16>(0ull),
        l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES),
    };
    __cb__ bf16* l0b[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    const uint32_t m_fracs = m_pad / FRACTAL_W;
    const uint32_t n_fracs = n_tile / FRACTAL_W;
    const uint32_t k_iters = dev_ceil_div(k_len, KC);

    if constexpr (!WeightND) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }

    {
        const uint32_t kc0 = (k_len < KC) ? k_len : KC;
        aic_load_a_nd2nz<WeightND>(a_l1[0], a_gm_row_base, m_valid, m_pad, kc0, k_len, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off = ki * KC;
        const uint32_t rem_k = k_len - k_off;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            const uint32_t k_nxt = k_off + KC;
            const uint32_t rem_nxt = k_len - k_nxt;
            const uint32_t kc_nxt = (rem_nxt < KC) ? rem_nxt : KC;
            aic_load_a_nd2nz<WeightND>(a_l1[nxt_l1], a_gm_row_base + k_nxt, m_valid, m_pad, kc_nxt, k_len, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);

        __cbuf__ bf16* w_chunk_l1 = const_cast<__cbuf__ bf16*>(w_l1_resident) +
                                    static_cast<uint64_t>(k_off) * n_tile;
        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint32_t ks_len = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint32_t ks_fracs = ks_len / FRACTAL_W;
            const uint32_t ks_f_start = ks_off / FRACTAL_W;
            const uint32_t cur_l0 = l0_step & 1u;

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            asc_copy_l12l0a(
                l0a[cur_l0], a_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
            asc_copy_l12l0b(
                l0b[cur_l0], w_chunk_l1,
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(n_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            if (l0_step == 0u && wait_l0c_free) {
                pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
            }

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            asc_mmad(
                l0c_dst, l0a[cur_l0], l0b[cur_l0],
                static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE, true, false, c_init && (l0_step == 0u));
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    if (l0_step >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    }
    if (l0_step >= 2u) {
        pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
}

// =============================================================================
// Fused Pure-AIC Auxiliary Engine:
//   1. Single K-walk over hidden[m_tile, 0..H-1] computing BOTH:
//        - L0C_FA   [m_pad, 128]   = hidden @ W_fa^T
//        - L0C_BETA [m_pad, N_pad] = hidden @ W_beta^T
//   2. FixPipe L0C_BETA -> GM ws_beta (BF16 ND, hardware F322BF16)
//      FixPipe L0C_FA   -> L1 fa_res  (BF16 NZ, hardware F322BF16, ZERO GM roundtrip!)
//   3. Load fa_res [m_pad, 128] ONCE into L0A, stream W_fb [256, 128] through L1->L0B,
//      FixPipe L0C_FB -> GM ws_decay (BF16 ND, hardware F322BF16)!
//   100% Pure-AIC: ZERO AIV cycles, ZERO UB footprint!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_run_beta_only_bf16(
    const MegaKdaParams& p,
    __gm__ const bf16* hidden_row_base,
    __gm__ bf16* ws_beta_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __gm__ const bf16* w_beta_gm = to_gm_ptr<const bf16>(p.w_beta);
    aic_gemm_tile_to_l0c<WeightND, !WeightND, false>(
        l0c0, hidden_row_base, w_beta_gm,
        m_valid, m_pad, p.w_beta_head_offset, p.N_pad, p.w_beta_n_pad_total,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_beta_row_base, l0c0,
        static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
        p.N_pad, static_cast<uint16_t>(m_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

template <bool WeightND, bool SaveFaTmp = false, bool RunBeta = true>
__aicore__ inline void aic_run_fused_aux_tile(
    const MegaKdaParams& p,
    __gm__ const bf16* hidden_row_base,
    __gm__ bf16* ws_beta_row_base,
    __gm__ bf16* ws_decay_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t fb_heads_end = 0u,
    __gm__ bf16* ws_fa_tmp_gm = nullptr,
    uint32_t preload_mode = 0u,
    uint32_t a_nz_m_stride = 0u,
    uint32_t kc_opt_flags = 0u
) {
    const uint32_t KC = 256u;
    const uint32_t KS = 64u;
    const uint32_t m_fracs = m_pad / FRACTAL_W;
    const uint32_t fa_fracs = HEAD_DIM / FRACTAL_W;  // 8
    const uint32_t beta_fracs = p.N_pad / FRACTAL_W; // 1..6 (supports N_pad <= 96)
    const uint32_t k_iters = dev_ceil_div(p.H, KC);

    __gm__ const bf16* w_fa_gm   = to_gm_ptr<const bf16>(p.w_fa);
    __gm__ const bf16* w_beta_gm = to_gm_ptr<const bf16>(p.w_beta);
    __gm__ const bf16* w_fb_gm   = to_gm_ptr<const bf16>(p.w_fb);

    __cbuf__ bf16* a_l1[2]   = { l1_ptr<bf16>(CubeMem::AUX_A_L1_OFF_0),   l1_ptr<bf16>(CubeMem::AUX_A_L1_OFF_1) };
    __cbuf__ bf16* wfa_l1[2] = { l1_ptr<bf16>(CubeMem::AUX_WFA_L1_OFF_0), l1_ptr<bf16>(CubeMem::AUX_WFA_L1_OFF_1) };
    __cbuf__ bf16* wb_l1[2]  = { l1_ptr<bf16>(CubeMem::AUX_WB_L1_OFF_0),  l1_ptr<bf16>(CubeMem::AUX_WB_L1_OFF_1) };
    __cbuf__ bf16* fa_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    __cbuf__ bf16* wfb_l1[2] = { l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_0), l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_1) };

    __ca__ bf16* l0a[2]      = { l0a_ptr<bf16>(0ull), l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES) };
    // Inside each 32 KB L0B slot: [0..16KB) = W_fa (KS=64, N=128 -> 16 KB), [16..28KB) = W_beta (KS=64, N_pad<=96 -> <=12 KB)
    __cb__ bf16* l0b_fa[2]   = { l0b_ptr<bf16>(0ull), l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES) };
    __cb__ bf16* l0b_beta[2] = { l0b_ptr<bf16>(16384ull), l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES + 16384ull) };

    __cc__ float* l0c_fa   = l0c_ptr<float>(CubeMem::AUX_L0C_FA_OFF);
    __cc__ float* l0c_beta = l0c_ptr<float>(CubeMem::AUX_L0C_BETA_OFF);

    if constexpr (!WeightND) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }

    // Stage 1: Fused single K-walk for Fa [m, 128] (and Beta [m, N_pad] when RunBeta=true)
    {
        const uint32_t kc0 = (p.H < KC) ? p.H : KC;
        aic_load_a_nd2nz<WeightND>(a_l1[0], hidden_row_base, m_valid, m_pad, kc0, p.H, a_l2_mode);
        aic_load_w_tile<WeightND>(wfa_l1[0], w_fa_gm, 0u, 0u, HEAD_DIM, HEAD_DIM, kc0, HEAD_DIM, p.H, w_l2_mode);
        if constexpr (RunBeta) {
            aic_load_w_tile<WeightND>(wb_l1[0], w_beta_gm, p.w_beta_head_offset, 0u, p.N, p.N_pad, kc0, p.w_beta_n_pad_total, p.H, w_l2_mode);
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off = ki * KC;
        const uint32_t rem_k = p.H - k_off;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            const uint32_t k_nxt = k_off + KC;
            const uint32_t rem_nxt = p.H - k_nxt;
            const uint32_t kc_nxt = (rem_nxt < KC) ? rem_nxt : KC;
            aic_load_a_nd2nz<WeightND>(a_l1[nxt_l1], hidden_row_base + k_nxt, m_valid, m_pad, kc_nxt, p.H, a_l2_mode);
            aic_load_w_tile<WeightND>(wfa_l1[nxt_l1], w_fa_gm, 0u, k_nxt, HEAD_DIM, HEAD_DIM, kc_nxt, HEAD_DIM, p.H, w_l2_mode);
            if constexpr (RunBeta) {
                aic_load_w_tile<WeightND>(wb_l1[nxt_l1], w_beta_gm, p.w_beta_head_offset, k_nxt, p.N, p.N_pad, kc_nxt, p.w_beta_n_pad_total, p.H, w_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint32_t ks_len = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint32_t ks_fracs = ks_len / FRACTAL_W;
            const uint32_t ks_f_start = ks_off / FRACTAL_W;
            const uint32_t cur_l0 = l0_step & 1u;

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            asc_copy_l12l0a(
                l0a[cur_l0], a_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
            asc_copy_l12l0b(
                l0b_fa[cur_l0], wfa_l1[cur_l1],
                0u, static_cast<uint16_t>(ks_f_start),
                static_cast<uint8_t>(fa_fracs), static_cast<uint8_t>(ks_fracs),
                static_cast<int16_t>(fa_fracs), static_cast<uint16_t>(fa_fracs));
            if constexpr (RunBeta) {
                asc_copy_l12l0b(
                    l0b_beta[cur_l0], wb_l1[cur_l1],
                    0u, static_cast<uint16_t>(ks_f_start),
                    static_cast<uint8_t>(beta_fracs), static_cast<uint8_t>(ks_fracs),
                    static_cast<int16_t>(beta_fracs), static_cast<uint16_t>(beta_fracs));
            }
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            const bool init_c = (l0_step == 0u);
            asc_mmad(
                l0c_fa, l0a[cur_l0], l0b_fa[cur_l0],
                static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(HEAD_DIM),
                asc_unit_flag_mode::DISABLE, true, false, init_c);
            if constexpr (RunBeta) {
                asc_mmad(
                    l0c_beta, l0a[cur_l0], l0b_beta[cur_l0],
                    static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(p.N_pad),
                    asc_unit_flag_mode::DISABLE, true, false, init_c);
            }
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);

    // Stage 2: FixPipe Beta -> GM (BF16 ND, if RunBeta) AND Fa -> L1 (BF16 NZ, zero GM!)
    pipe_sync<PIPE_M, PIPE_FIX>(0u);

    if constexpr (RunBeta) {
        asc_copy_l0c2gm(
            ws_beta_row_base, l0c_beta,
            static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
            p.N_pad, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
    }

    asc_copy_l0c2l1(
        fa_res_l1, l0c_fa,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
        m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, false, false, false);

    if constexpr (SaveFaTmp) {
        asc_copy_l0c2gm(
            ws_fa_tmp_gm, l0c_fa,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
            HEAD_DIM, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
    }

    // Prefetch first W_fb chunk while FixPipe completes!
    const uint32_t fb_n = (SaveFaTmp && fb_heads_end > 0u && fb_heads_end < p.N) ? fb_heads_end : p.N;
    const uint32_t fb_chunks = dev_ceil_div(fb_n, 2u);
    const uint32_t w_fb_total_n = p.w_fb_n_total * HEAD_DIM;
    {
        const uint32_t n_ch0 = ((fb_n >= 2u) ? 2u : 1u) * HEAD_DIM;
        aic_load_w_tile<WeightND>(wfb_l1[0], w_fb_gm, p.w_fb_head_offset * HEAD_DIM, 0u, n_ch0, n_ch0, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);

    // Stage 3: Load Fa [m_pad, 128] ONCE into L0A[0] (<= 32 KB), stream W_fb -> L0B -> ws_decay
    __ca__ bf16* l0a_fa_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* l0a_fa_hi = l0a_fa_lo + static_cast<uint64_t>(m_pad) * 64ull;
    asc_copy_l12l0a(
        l0a_fa_lo, fa_res_l1,
        0u, 0u,
        static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(fa_fracs),
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);

    __cc__ float* l0c_fb[2] = {
        l0c_ptr<float>(0ull),
        l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES),
    };
    __cb__ bf16* l0b_fb[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    for (uint32_t ci = 0u; ci < fb_chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const uint32_t h0 = ci * 2u;
        const uint32_t h_cnt = ((fb_n - h0) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;
        const uint32_t n_ch_fracs = n_ch / FRACTAL_W;

        if (ci + 1u < fb_chunks) {
            if (ci >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_slot);
            }
            const uint32_t h_nxt = (ci + 1u) * 2u;
            const uint32_t n_nxt = (((fb_n - h_nxt) >= 2u) ? 2u : 1u) * HEAD_DIM;
            aic_load_w_tile<WeightND>(wfb_l1[nxt_slot], w_fb_gm, (p.w_fb_head_offset + h_nxt) * HEAD_DIM, 0u, n_nxt, n_nxt, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_slot);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_slot);
        if (ci >= 2u) {
            pipe_wait<PIPE_FIX, PIPE_M>(cur_slot);
        }

        // Split K=128 into two KS=64 steps so L0B [64, 256] = 32 KB fits double-buffered!
        asc_copy_l12l0b(
            l0b_fb[0], wfb_l1[cur_slot],
            0u, 0u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        asc_copy_l12l0b(
            l0b_fb[1], wfb_l1[cur_slot],
            0u, 4u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_sync<PIPE_MTE1, PIPE_M>(0u);

        asc_mmad(
            l0c_fb[cur_slot], l0a_fa_lo, l0b_fb[0],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        asc_mmad(
            l0c_fb[cur_slot], l0a_fa_hi, l0b_fb[1],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);

        pipe_sync<PIPE_M, PIPE_MTE1>(0u);
        if (ci + 2u < fb_chunks) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_slot);
        }

        pipe_sync<PIPE_M, PIPE_FIX>(cur_slot);
        asc_copy_l0c2gm(
            ws_decay_row_base + h0 * HEAD_DIM, l0c_fb[cur_slot],
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 2u < fb_chunks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(cur_slot);
        }
    }

    // Drain final FixPipe & MTE1 before returning so L0C and L1 are completely free
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

// =============================================================================
// Distributed Per-Panel Fb Projection across ALL num_cores (HP-Stream Middle Stages):
//   Reads tiny L2-cached ws_fa_tmp [m_valid, 128] BF16 (<= 32 KB) ONCE into L0A and
//   computes Decay heads [h0 .. h0 + panel_n) evenly across ALL 28/32 AIC cores (~1 head/core = ~1.5 us!).
//   Exact KS=64x2 accumulation -> 0.00e+00 bit-exact with aic_run_fused_aux_tile!
// =============================================================================
template <bool WeightND>
__aicore__ inline void aic_run_fb_panel_parallel(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t fb_cores,
    asc_load_l2_cache_mode w_l2_mode
) {
    if (blk >= fb_cores || panel_n == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / fb_cores;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / fb_cores;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint32_t m_fracs = m_pad / FRACTAL_W;
    constexpr uint32_t fa_fracs = HEAD_DIM / FRACTAL_W;  // 8
    const uint32_t fb_chunks = dev_ceil_div(my_hn, 2u);

    __gm__ const bf16* w_fb_gm = to_gm_ptr<const bf16>(p.w_fb);
    __cbuf__ bf16* fa_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    __cbuf__ bf16* wfb_l1[2] = {
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_1),
    };

    // Load tiny L2-cached ws_fa_tmp [m_valid, 128] ND -> L1 NZ + prefetch first W_fb chunk
    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    asc_copy_gm2l1_nd2nz(
        fa_res_l1,
        const_cast<__gm__ bf16*>(ws_fa_tmp_gm),
        static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint16_t>(m_valid),
        HEAD_DIM,
        0ull,
        false);
    const uint32_t w_fb_total_n = p.w_fb_n_total * HEAD_DIM;
    {
        const uint32_t n_ch0 = ((my_hn >= 2u) ? 2u : 1u) * HEAD_DIM;
        aic_load_w_tile<WeightND>(wfb_l1[0], w_fb_gm, (p.w_fb_head_offset + my_h0) * HEAD_DIM, 0u, n_ch0, n_ch0, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    __ca__ bf16* l0a_fa_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* l0a_fa_hi = l0a_fa_lo + static_cast<uint64_t>(m_pad) * 64ull;
    asc_copy_l12l0a(
        l0a_fa_lo, fa_res_l1,
        0u, 0u,
        static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(fa_fracs),
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);

    __cc__ float* l0c_fb[2] = {
        l0c_ptr<float>(0ull),
        l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES),
    };
    __cb__ bf16* l0b_fb[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    for (uint32_t ci = 0u; ci < fb_chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const uint32_t ch_h = my_h0 + ci * 2u;
        const uint32_t h_cnt = ((my_h1 - ch_h) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;
        const uint32_t n_ch_fracs = n_ch / FRACTAL_W;

        if (ci + 1u < fb_chunks) {
            if (ci >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_slot);
            }
            const uint32_t h_nxt = my_h0 + (ci + 1u) * 2u;
            const uint32_t n_nxt = (((my_h1 - h_nxt) >= 2u) ? 2u : 1u) * HEAD_DIM;
            aic_load_w_tile<WeightND>(wfb_l1[nxt_slot], w_fb_gm, (p.w_fb_head_offset + h_nxt) * HEAD_DIM, 0u, n_nxt, n_nxt, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_slot);
        }

        if (ci >= 1u) {
            pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_slot);
        }
        if (ci >= 2u) {
            pipe_wait<PIPE_FIX, PIPE_M>(cur_slot);
        }

        asc_copy_l12l0b(
            l0b_fb[0], wfb_l1[cur_slot],
            0u, 0u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        asc_copy_l12l0b(
            l0b_fb[1], wfb_l1[cur_slot],
            0u, 4u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_sync<PIPE_MTE1, PIPE_M>(0u);

        asc_mmad(
            l0c_fb[cur_slot], l0a_fa_lo, l0b_fb[0],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        asc_mmad(
            l0c_fb[cur_slot], l0a_fa_hi, l0b_fb[1],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);

        pipe_sync<PIPE_M, PIPE_MTE1>(0u);
        if (ci + 2u < fb_chunks) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_slot);
        }

        pipe_sync<PIPE_M, PIPE_FIX>(cur_slot);
        asc_copy_l0c2gm(
            ws_decay_row_base + ch_h * HEAD_DIM, l0c_fb[cur_slot],
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 2u < fb_chunks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(cur_slot);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

// =============================================================================
// Fused 2-Stage Low-Rank Output Gate (BF16 -> BF16):
//   Stage 1: ga   [m_valid, r] = F322BF16(hidden [m_valid, H] @ w_gate_a [r, H]^T)
//   Stage 2: gate [m_valid, P] = F322BF16(ga     [m_valid, r] @ w_gate_b [P, r]^T)
// Supports:
//   - Fast L0A-resident path when r == HEAD_DIM (128): zero GM roundtrip for P0 / single-tile,
//     double-buffered 2-head W_gate_b streaming (identical schedule to Fb!).
//   - General path for ANY r >= 16, r % 16 == 0 (e.g. 64, 192, 256, 512).
//   - Per-tensor weight format (gate_a_is_nd, gate_b_is_nd) so NZ main weights + ND gate_a/b work!
// =============================================================================
// Fast 4-stage hardware-pipelined [m_valid, 128] @ [128, panel_n*128]^T -> BF16 (1h/step):
//   - L0A: full [m_pad, 128] BF16 resident (24 KB @ M=96, 48 KB @ M=192 <= 64 KB) — ZERO reloads!
//   - L1 : 6-slot x 32 KB W ring at [0..192 KB) (disjoint from AUX_FA_RES_L1_OFF=352 KB & a_l1=256 KB!)
//   - L0B: 2 x 32 KB true ping-pong (1 single 8x8 asc_copy_l12l0b per head!)
//   - L0C: 2 x 128 KB true ping-pong (48 KB @ M=96, 96 KB @ M=192 <= 128 KB!)
//   - Hardware unit_flag=ENABLE_UPDATE: ZERO PIPE_M<->PIPE_FIX sync, ZERO PIPE_M->PIPE_MTE1 stall!
template <bool WeightND, bool AInL1>
__aicore__ inline void aic_run_proj128_fast_impl(
    __gm__ const bf16* a_gm,
    __gm__ const bf16* w_gm,
    __gm__ bf16* dst_gm,
    uint32_t w_head_offset,
    uint32_t w_n_total,
    uint32_t dst_stride_p,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t num_c,
    asc_load_l2_cache_mode w_l2_mode,
    uint64_t a_l1_off_override = CubeMem::AUX_FA_RES_L1_OFF
) {
    if (blk >= num_c || panel_n == 0u || m_valid == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / num_c;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / num_c;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad / FRACTAL_W);
    constexpr uint8_t k_fracs = HEAD_DIM / FRACTAL_W;  // 8
    constexpr uint32_t L1_SLOTS = 6u;
    constexpr uint64_t W_SLOT_B = HEAD_DIM * HEAD_DIM * sizeof(bf16);  // 32 KB
    const uint32_t w_total_n = w_n_total * HEAD_DIM;

    __cbuf__ bf16* a_l1 = AInL1 ? l1_ptr<bf16>(a_l1_off_override) : l1_ptr<bf16>(256ull * 1024ull);
    __ca__ bf16*   l0a  = l0a_ptr<bf16>(0ull);
    __cb__ bf16*   l0b[2] = { l0b_ptr<bf16>(0ull), l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES) };
    __cc__ float*  l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };

    if constexpr (!AInL1) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
        asc_copy_gm2l1_nd2nz(
            a_l1, const_cast<__gm__ bf16*>(a_gm),
            static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint16_t>(m_valid), HEAD_DIM, 0ull, false);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(7u);
    }

    // Prefill up to L1_SLOTS (6) heads of W into L1 [0..192 KB) overlapped with L1->L0A!
    if constexpr (WeightND) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(HEAD_DIM), 0u);
    }
    const uint32_t prefill = (my_hn < L1_SLOTS) ? my_hn : L1_SLOTS;
    for (uint32_t k = 0u; k < prefill; ++k) {
        __cbuf__ bf16* w_dst = l1_ptr<bf16>(static_cast<uint64_t>(k) * W_SLOT_B);
        const uint32_t n0 = (w_head_offset + my_h0 + k) * HEAD_DIM;
        if constexpr (WeightND) {
            asc_copy_gm2l1_nd2nz(
                w_dst, const_cast<__gm__ bf16*>(w_gm + static_cast<uint64_t>(n0) * HEAD_DIM),
                static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16), w_l2_mode,
                HEAD_DIM, HEAD_DIM, 0ull, false);
        } else {
            aic_load_w_nz(w_dst, w_gm, n0, 0u, HEAD_DIM, HEAD_DIM, w_total_n, w_l2_mode);
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(k);
    }

    if constexpr (!AInL1) {
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(7u);
    }
    asc_copy_l12l0a(
        l0a, a_l1, 0u, 0u, m_fracs, k_fracs,
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);

    for (uint32_t hi = 0u; hi < my_hn; ++hi) {
        const uint32_t s = hi % L1_SLOTS;
        const uint32_t cur_l0 = hi & 1u;
        __cbuf__ bf16* w_cur = l1_ptr<bf16>(static_cast<uint64_t>(s) * W_SLOT_B);

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(s);
        if (hi >= 2u) {
            pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
        }
        asc_copy_l12l0b(
            l0b[cur_l0], w_cur, 0u, 0u, k_fracs, k_fracs,
            static_cast<int16_t>(k_fracs), k_fracs);
        pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

        if (hi + L1_SLOTS < my_hn) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(s);
            pipe_wait<PIPE_MTE1, PIPE_MTE2>(s);
            const uint32_t n_nxt = (w_head_offset + my_h0 + hi + L1_SLOTS) * HEAD_DIM;
            if constexpr (WeightND) {
                asc_copy_gm2l1_nd2nz(
                    w_cur, const_cast<__gm__ bf16*>(w_gm + static_cast<uint64_t>(n_nxt) * HEAD_DIM),
                    static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16), w_l2_mode,
                    HEAD_DIM, HEAD_DIM, 0ull, false);
            } else {
                aic_load_w_nz(w_cur, w_gm, n_nxt, 0u, HEAD_DIM, HEAD_DIM, w_total_n, w_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(s);
        }

        pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
        asc_mmad(
            l0c[cur_l0], l0a, l0b[cur_l0],
            static_cast<uint16_t>(m_pad), HEAD_DIM, HEAD_DIM,
            asc_unit_flag_mode::ENABLE_UPDATE, true, false, true);
        if (hi + 2u < my_hn) {
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
        }
        asc_copy_l0c2gm(
            dst_gm + static_cast<uint64_t>(my_h0 + hi) * HEAD_DIM,
            l0c[cur_l0],
            HEAD_DIM, static_cast<uint16_t>(m_valid),
            dst_stride_p, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::ENABLE_UPDATE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_sync<PIPE_M, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
    pipe_barrier(PIPE_FIX);
}

template <bool GateBND, bool GaInL1, bool FastProj128 = false>
__aicore__ inline void aic_run_lowrank_gb_128_impl(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t gb_cores,
    asc_load_l2_cache_mode w_l2_mode,
    bool single_l0c0 = false
) {
    if constexpr (FastProj128) {
        if ((!single_l0c0) && m_pad > 96u && m_pad <= 192u) {
            aic_run_proj128_fast_impl<GateBND, GaInL1>(
                ws_ga_tmp_gm, to_gm_ptr<const bf16>(p.w_gate_b), ws_gate_row_base,
                p.w_gate_b_head_offset, p.w_gate_b_n_total, p.P,
                h0, panel_n, m_valid, m_pad, blk, gb_cores, w_l2_mode);
            return;
        }
    }
    if (blk >= gb_cores || panel_n == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / gb_cores;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / gb_cores;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint32_t m_fracs = m_pad / FRACTAL_W;
    constexpr uint32_t ga_fracs = HEAD_DIM / FRACTAL_W;  // 8
    const uint32_t gb_chunks = dev_ceil_div(my_hn, 2u);

    __gm__ const bf16* w_gb_gm = to_gm_ptr<const bf16>(p.w_gate_b);
    __cbuf__ bf16* ga_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    __cbuf__ bf16* wgb_l1[2] = {
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_1),
    };

    if constexpr (!GaInL1) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
        asc_copy_gm2l1_nd2nz(
            ga_res_l1,
            const_cast<__gm__ bf16*>(ws_ga_tmp_gm),
            static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint16_t>(m_valid),
            HEAD_DIM,
            0ull,
            false);
    }
    const uint32_t w_gb_total_n = p.w_gate_b_n_total * HEAD_DIM;
    {
        const uint32_t n_ch0 = ((my_hn >= 2u) ? 2u : 1u) * HEAD_DIM;
        aic_load_w_tile<GateBND>(
            wgb_l1[0], w_gb_gm, (p.w_gate_b_head_offset + my_h0) * HEAD_DIM, 0u, n_ch0, n_ch0, HEAD_DIM, w_gb_total_n, HEAD_DIM, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    __ca__ bf16* l0a_ga_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* l0a_ga_hi = l0a_ga_lo + static_cast<uint64_t>(m_pad) * 64ull;
    if constexpr (!GaInL1) {
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    }
    asc_copy_l12l0a(
        l0a_ga_lo, ga_res_l1,
        0u, 0u,
        static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(ga_fracs),
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);
    if constexpr (GaInL1) {
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    __cc__ float* l0c_gb[2] = {
        l0c_ptr<float>(0ull),
        l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES),
    };
    __cb__ bf16* l0b_gb[2] = {
        l0b_ptr<bf16>(0ull),
        l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES),
    };

    for (uint32_t ci = 0u; ci < gb_chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const uint32_t l0c_slot = single_l0c0 ? 0u : cur_slot;
        const uint32_t ch_h = my_h0 + ci * 2u;
        const uint32_t h_cnt = ((my_h1 - ch_h) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;
        const uint32_t n_ch_fracs = n_ch / FRACTAL_W;

        if (ci + 1u < gb_chunks) {
            if (ci >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_slot);
            }
            const uint32_t h_nxt = my_h0 + (ci + 1u) * 2u;
            const uint32_t n_nxt = (((my_h1 - h_nxt) >= 2u) ? 2u : 1u) * HEAD_DIM;
            aic_load_w_tile<GateBND>(
                wgb_l1[nxt_slot], w_gb_gm, (p.w_gate_b_head_offset + h_nxt) * HEAD_DIM, 0u, n_nxt, n_nxt, HEAD_DIM, w_gb_total_n, HEAD_DIM, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_slot);
        }

        if (ci >= 1u) {
            pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_slot);
        }
        if (single_l0c0 ? (ci >= 1u) : (ci >= 2u)) {
            pipe_wait<PIPE_FIX, PIPE_M>(l0c_slot);
        }

        if (ci >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(0u);
        asc_copy_l12l0b(
            l0b_gb[0], wgb_l1[cur_slot],
            0u, 0u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_arrive<PIPE_MTE1, PIPE_M>(0u);
        if (ci >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(1u);
        asc_copy_l12l0b(
            l0b_gb[1], wgb_l1[cur_slot],
            0u, 4u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_arrive<PIPE_MTE1, PIPE_M>(1u);
        if (ci + 2u < gb_chunks) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_slot);
        }

        pipe_wait<PIPE_MTE1, PIPE_M>(0u);
        asc_mmad(
            l0c_gb[l0c_slot], l0a_ga_lo, l0b_gb[0],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        pipe_arrive<PIPE_M, PIPE_MTE1>(0u);
        pipe_wait<PIPE_MTE1, PIPE_M>(1u);
        asc_mmad(
            l0c_gb[l0c_slot], l0a_ga_hi, l0b_gb[1],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);
        pipe_arrive<PIPE_M, PIPE_MTE1>(1u);

        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
        asc_copy_l0c2gm(
            ws_gate_row_base + ch_h * HEAD_DIM, l0c_gb[l0c_slot],
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (single_l0c0 ? (ci + 1u < gb_chunks) : (ci + 2u < gb_chunks)) {
            pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
        }
    }

    if (gb_chunks >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>(0u);
        pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

template <bool GateBND>
__aicore__ inline void aic_run_lowrank_gb_general_impl(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t gb_cores,
    asc_load_l2_cache_mode w_l2_mode
) {
    if (blk >= gb_cores || panel_n == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / gb_cores;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / gb_cores;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint32_t gb_chunks = dev_ceil_div(my_hn, 2u);
    __gm__ const bf16* w_gb_gm = to_gm_ptr<const bf16>(p.w_gate_b);
    __cc__ float* l0c[2] = {
        l0c_ptr<float>(0ull),
        l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES),
    };

    for (uint32_t ci = 0u; ci < gb_chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t ch_h = my_h0 + ci * 2u;
        const uint32_t h_cnt = ((my_h1 - ch_h) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;

        aic_gemm_tile_to_l0c<GateBND, !GateBND, false>(
            l0c[cur_slot], ws_ga_tmp_gm, w_gb_gm,
            m_valid, m_pad, (p.w_gate_b_head_offset + ch_h) * HEAD_DIM, n_ch, p.w_gate_b_n_total * HEAD_DIM,
            0u, p.gate_rank, p.gate_rank,
            true, (ci >= 2u), cur_slot,
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, w_l2_mode);
        pipe_sync<PIPE_M, PIPE_FIX>(cur_slot);
        asc_copy_l0c2gm(
            ws_gate_row_base + ch_h * HEAD_DIM, l0c[cur_slot],
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 2u < gb_chunks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(cur_slot);
        }
    }
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

template <bool FastProj128 = false>
__aicore__ inline void aic_run_lowrank_gate_b_panel(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t gb_cores,
    asc_load_l2_cache_mode w_l2_mode,
    bool single_l0c0 = false
) {
    if (p.gate_rank == HEAD_DIM) {
        if (p.gate_b_is_nd != 0u) {
            aic_run_lowrank_gb_128_impl<true, false, FastProj128>(
                p, ws_ga_tmp_gm, ws_gate_row_base, h0, panel_n, m_valid, m_pad, blk, gb_cores, w_l2_mode, single_l0c0);
        } else {
            aic_run_lowrank_gb_128_impl<false, false, FastProj128>(
                p, ws_ga_tmp_gm, ws_gate_row_base, h0, panel_n, m_valid, m_pad, blk, gb_cores, w_l2_mode, single_l0c0);
        }
    } else {
        if (p.gate_b_is_nd != 0u) {
            aic_run_lowrank_gb_general_impl<true>(
                p, ws_ga_tmp_gm, ws_gate_row_base, h0, panel_n, m_valid, m_pad, blk, gb_cores, w_l2_mode);
        } else {
            aic_run_lowrank_gb_general_impl<false>(
                p, ws_ga_tmp_gm, ws_gate_row_base, h0, panel_n, m_valid, m_pad, blk, gb_cores, w_l2_mode);
        }
    }
}

template <bool SaveGaTmp = false>
__aicore__ inline void aic_run_lowrank_gate_tile(
    const MegaKdaParams& p,
    __gm__ const bf16* hidden_row_base,
    __gm__ bf16* ws_gate_row_base,
    __gm__ bf16* ws_ga_tmp_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t gb_heads_end = 0u
) {
    const uint32_t gb_n = (SaveGaTmp && gb_heads_end > 0u && gb_heads_end < p.N) ? gb_heads_end : p.N;
    __gm__ const bf16* w_ga_gm = to_gm_ptr<const bf16>(p.w_gate_a);

    if (p.gate_rank == HEAD_DIM) {
        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
        __cbuf__ bf16* ga_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
        if (p.gate_a_is_nd != 0u) {
            aic_gemm_tile_to_l0c<true, false, false>(
                l0c0, hidden_row_base, w_ga_gm,
                m_valid, m_pad, 0u, HEAD_DIM, HEAD_DIM,
                0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode);
        } else {
            aic_gemm_tile_to_l0c<false, true, false>(
                l0c0, hidden_row_base, w_ga_gm,
                m_valid, m_pad, 0u, HEAD_DIM, HEAD_DIM,
                0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(0u);

        asc_copy_l0c2l1(
            ga_res_l1, l0c0,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
            m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, false, false, false);
        if constexpr (SaveGaTmp) {
            asc_copy_l0c2gm(
                ws_ga_tmp_gm, l0c0,
                static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
                HEAD_DIM, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16,
                asc_relu_pre_mode::NONE,
                false, true, false, false);
        }
        pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);

        if (p.gate_b_is_nd != 0u) {
            aic_run_lowrank_gb_128_impl<true, true>(
                p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
        } else {
            aic_run_lowrank_gb_128_impl<false, true>(
                p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
        }
        return;
    }

    // General path for arbitrary gate_rank (multiple of 16, e.g. 16/32/64/192/256/512)
    __cc__ float* l0c[2] = {
        l0c_ptr<float>(0ull),
        l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES),
    };
    const uint32_t r_chunks = dev_ceil_div(p.gate_rank, 256u);
    for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
        const uint32_t rn0 = ci * 256u;
        const uint32_t rn_t = ((p.gate_rank - rn0) >= 256u) ? 256u : (p.gate_rank - rn0);
        const uint32_t slot = ci & 1u;
        if (p.gate_a_is_nd != 0u) {
            aic_gemm_tile_to_l0c<true, false, false>(
                l0c[slot], hidden_row_base, w_ga_gm,
                m_valid, m_pad, rn0, rn_t, p.gate_rank,
                0u, p.H, p.H, true, (ci >= 2u), slot, a_l2_mode, w_l2_mode);
        } else {
            aic_gemm_tile_to_l0c<false, true, false>(
                l0c[slot], hidden_row_base, w_ga_gm,
                m_valid, m_pad, rn0, rn_t, p.gate_rank,
                0u, p.H, p.H, true, (ci >= 2u), slot, a_l2_mode, w_l2_mode);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(slot);
        asc_copy_l0c2gm(
            ws_ga_tmp_gm + rn0, l0c[slot],
            static_cast<uint16_t>(rn_t), static_cast<uint16_t>(m_valid),
            p.gate_rank, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 2u < r_chunks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(slot);
        }
    }
    pipe_barrier(PIPE_ALL);
    aic_run_lowrank_gate_b_panel(
        p, ws_ga_tmp_gm, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
}

// =============================================================================
// MegaKDA v6.0 MXFP8 (W8A8) Cube GEMM Primitives (Ascend 950 dav-3510)
//   - fp8_e4m3fn_t (1B/elem, C0=32, 16x32=512B fractal) + fp8_e8m0_t scale (1B/32 elems)
//   - Supports BOTH native ND (WeightND=true) and FRACTAL_NZ (WeightND=false) FP8 weights
//   - Scale layout in GM is standard ND [Rows, K/32] uint8 (bit-identical to [Rows, K/64, 2] e8m0)
//   - Hardware GM->L1 dn2nz<uint16_t> converts scales directly to MX_A_ZZ / MX_B_NN in 1 DMA!
//   - Verified bit-exact (0.00e+00 vs torch_npu.npu_quant_matmul, ND == NZ 0.00e+00, 0 spills!)
// =============================================================================

template <bool WeightND, bool SetNzPara = true>
__aicore__ inline void aic_mxfp8_load_w_data_only(
    __cbuf__ fp8* b_dst,
    __gm__ const fp8* w_gm,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t w_k_off,
    uint32_t kc,
    uint32_t w_k_full,
    asc_load_l2_cache_mode w_l2_mode
) {
    if constexpr (WeightND) {
        if constexpr (SetNzPara) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
        }
        asc_copy_gm2l1_nd2nz(
            b_dst,
            const_cast<__gm__ fp8*>(w_gm + static_cast<uint64_t>(n0) * w_k_full + w_k_off),
            static_cast<uint64_t>(w_k_full),
            w_l2_mode,
            static_cast<uint16_t>(n_valid),
            kc,
            0ull,
            false);
    } else {
        // FRACTAL_NZ for 1-byte FP8: [w_k_full/32, n_pad_total/16, 16_N, 32_K]
        const uint64_t elem_off =
            static_cast<uint64_t>(w_k_off) * static_cast<uint64_t>(n_pad_total) +
            static_cast<uint64_t>(n0) * 32ull;
        const uint32_t k_fracs = kc >> 5;
        const uint32_t burst_len = n_pad_tile * 32u;
        if (n_pad_tile == n_pad_total) {
            const uint32_t tot = k_fracs * burst_len;
            asc_copy_gm2l1_align(
                reinterpret_cast<__cbuf__ uint8_t*>(b_dst),
                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(w_gm + elem_off)),
                1u, tot, 0u, 0u, false, w_l2_mode,
                static_cast<uint64_t>(tot), tot);
        } else {
            asc_copy_gm2l1_align(
                reinterpret_cast<__cbuf__ uint8_t*>(b_dst),
                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(w_gm + elem_off)),
                k_fracs, burst_len, 0u, 0u, false, w_l2_mode,
                static_cast<uint64_t>(n_pad_total) * 32ull, burst_len);
        }
    }
}

__aicore__ inline void aic_mxfp8_load_scale_dn2nz(
    __cbuf__ e8m0* s_dst,
    __gm__ const uint8_t* s_gm,
    uint32_t row0,
    uint32_t row_valid,
    uint32_t k_off,
    uint32_t kc,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    const uint32_t k_scale_full = k_full >> 5;
    const uint16_t k_pairs = static_cast<uint16_t>(kc >> 6);
    asc_set_gm2l1_nz_para(1u, 1u, k_pairs, 0u);
    asc_copy_gm2l1_dn2nz(
        reinterpret_cast<__cbuf__ uint16_t*>(s_dst),
        reinterpret_cast<__gm__ uint16_t*>(const_cast<__gm__ uint8_t*>(
            s_gm + static_cast<uint64_t>(row0) * k_scale_full + (k_off >> 5))),
        static_cast<uint64_t>(k_scale_full),
        l2_mode,
        k_pairs,
        row_valid,
        0ull,
        false);
}

template <bool WeightND>
__aicore__ inline void aic_mxfp8_load_w_slot(
    __cbuf__ fp8* b_dst,
    __cbuf__ e8m0* sb_dst,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t w_k_off,
    uint32_t kc,
    uint32_t w_k_full,
    asc_load_l2_cache_mode w_l2_mode
) {
    aic_mxfp8_load_w_data_only<WeightND, true>(
        b_dst, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_off, kc, w_k_full, w_l2_mode);
    aic_mxfp8_load_scale_dn2nz(sb_dst, sw_gm, n0, n_valid, w_k_off, kc, w_k_full, w_l2_mode);
}

template <bool SetNzPara = true, bool AIsNZ = false>
__aicore__ inline void aic_mxfp8_load_a_data_only(
    __cbuf__ fp8* a_dst,
    __gm__ const fp8* a_gm_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t k_off,
    uint32_t kc,
    uint32_t k_full,
    asc_load_l2_cache_mode a_l2_mode,
    uint32_t a_nz_m_stride = 0u
) {
    if constexpr (AIsNZ) {
        // Pre-packed FP8 FRACTAL_NZ [k_full/32, nz_m_stride, 32] -> gm2l1_align on disjoint MTE2 engine!
        (void)m_valid;
        (void)k_full;
        if (a_nz_m_stride == 0u || a_nz_m_stride == m_pad) {
            const uint32_t bytes = m_pad * kc;
            asc_copy_gm2l1_align(
                reinterpret_cast<__cbuf__ uint8_t*>(a_dst),
                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(
                    a_gm_row_base + static_cast<uint64_t>(k_off) * static_cast<uint64_t>(m_pad))),
                1u, bytes, 0u, 0u, false, a_l2_mode,
                static_cast<uint64_t>(bytes), bytes);
        } else {
            const uint32_t k_fracs = kc >> 5;
            const uint32_t burst_b = m_pad * 32u;
            asc_copy_gm2l1_align(
                reinterpret_cast<__cbuf__ uint8_t*>(a_dst),
                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ fp8*>(
                    a_gm_row_base + static_cast<uint64_t>(k_off) * static_cast<uint64_t>(a_nz_m_stride))),
                k_fracs, burst_b, 0u, 0u, false, a_l2_mode,
                static_cast<uint64_t>(a_nz_m_stride) * 32ull, burst_b);
        }
    } else {
        if constexpr (SetNzPara) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
        }
        asc_copy_gm2l1_nd2nz(
            a_dst,
            const_cast<__gm__ fp8*>(a_gm_row_base + k_off),
            static_cast<uint64_t>(k_full),
            a_l2_mode,
            static_cast<uint16_t>(m_valid),
            kc,
            0ull,
            false);
    }
}

template <bool AIsNZ = false>
__aicore__ inline void aic_mxfp8_load_a_slot(
    __cbuf__ fp8* a_dst,
    __cbuf__ e8m0* sa_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t k_off,
    uint32_t kc,
    uint32_t k_full,
    asc_load_l2_cache_mode a_l2_mode
) {
    aic_mxfp8_load_a_data_only<true, AIsNZ>(a_dst, a_gm_row_base, m_valid, m_pad, k_off, kc, k_full, a_l2_mode);
    aic_mxfp8_load_scale_dn2nz(sa_dst, sa_gm_row_base, 0u, m_valid, k_off, kc, k_full, a_l2_mode);
}

struct Mxfp8L1Plan {
    bool preload_scales;
    bool hybrid_sb_only;
    bool asym_kc512;
    bool split_sw;
    uint32_t KC;
    uint32_t kc0;
    uint32_t k_iters;
    __cbuf__ fp8*  a0;
    __cbuf__ fp8*  a1;
    __cbuf__ fp8*  a2;
    __cbuf__ fp8*  b0;
    __cbuf__ fp8*  b1;
    __cbuf__ e8m0* sa0;
    __cbuf__ e8m0* sa1;
    __cbuf__ e8m0* sb0;  // sb_first when split_sw, else sb_full / slot 0
    __cbuf__ e8m0* sb1;  // sb_rest  when split_sw, else sb_full / slot 1
};

template <bool WeightND>
__aicore__ inline Mxfp8L1Plan aic_mxfp8_build_l1_plan(
    uint32_t m_pad,
    uint32_t n_pad_tile,
    uint32_t k_len,
    bool allow_hybrid_kc512 = false,
    uint64_t l1_cap_override = 0ull,
    bool sb_is_persistent = false,
    bool split_sa_buf = false,
    uint32_t kc_opt_flags = 0u
) {
    Mxfp8L1Plan plan{};
    const bool mode_384 = (n_pad_tile > 256u);
    const uint64_t l1_cap = (l1_cap_override != 0ull) ? l1_cap_override : CubeMem::L1_CAPACITY;
    const uint64_t sa_full_bytes =
        ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull) +
        (split_sa_buf ? 512ull : 0ull);
    const uint64_t sb_full_budget = sb_is_persistent
        ? 0ull
        : (((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull) + 512ull);
    const bool preload_scales = sb_is_persistent
        ? ((k_len >= 64u) && (k_len <= 12288u) &&
           (sa_full_bytes + 2ull * static_cast<uint64_t>(m_pad + n_pad_tile) * 64ull <= l1_cap))
        : ((k_len >= 64u) && (k_len <= 12288u) && ((sa_full_bytes + sb_full_budget) <= 147456ull) &&
           (sa_full_bytes + sb_full_budget + 2ull * static_cast<uint64_t>(m_pad + n_pad_tile) * 64ull <= l1_cap));
    plan.preload_scales = preload_scales;
    plan.hybrid_sb_only = false;
    plan.asym_kc512 = false;

    if (preload_scales) {
        const uint64_t rem_l1 = l1_cap - sa_full_bytes - sb_full_budget;
        const uint64_t row_sum = static_cast<uint64_t>(m_pad + n_pad_tile);
        const uint64_t kc_raw = rem_l1 / (2ull * row_sum);
        uint32_t kc_dyn;
        if constexpr (WeightND) {
            // Strict power-of-2 ND nd2nz law ({1024, 512, 256, 128}) via G2 single-source guard:
            kc_dyn = select_nd_pow2_kc<1024u, false>(kc_raw);
        } else if (n_pad_tile <= 256u && m_pad <= 256u) {
            // KS >= 128: align KC to 128 so exact_ks is true on EVERY full ki without shrinking MTE2 bursts!
            kc_dyn = static_cast<uint32_t>((kc_raw >= 128ull) ? (kc_raw & ~127ull) : (kc_raw & ~63ull));
        } else {
            // KS = 64: align KC to 64 (full L1 burst); odd ks_steps handled by 1-step phase align in KS loop!
            kc_dyn = static_cast<uint32_t>(kc_raw & ~63ull);
        }
        if (kc_dyn > 1024u) kc_dyn = 1024u;
        if (kc_dyn > k_len) kc_dyn = k_len;
        if (kc_dyn < 64u) kc_dyn = 64u;

        // Asymmetric Double-Buffered KC_B=512 + KC_A=256 + 100% Preloaded SA+SB (3-slot A ring, WeightND TU_ROLE!=1 ONLY)!
        if constexpr (WeightND && (CCE_MEGA_KDA_TU_ROLE != 1)) {
            MKDA_ASSERT_VALID_ND_KC(512u);
            MKDA_ASSERT_VALID_ND_KC(256u);
            if (((kc_opt_flags & 1u) != 0u) && (!sb_is_persistent) && (!split_sa_buf) &&
                (kc_dyn < 512u) && (k_len >= 512u) && ((k_len & 511u) == 0u) &&
                (n_pad_tile <= 256u) && (m_pad <= 256u)) {
                const uint64_t a256 = static_cast<uint64_t>(m_pad) * 256ull;
                const uint64_t b512 = static_cast<uint64_t>(n_pad_tile) * 512ull;
                const bool want_3a = ((kc_opt_flags & 4u) != 0u) && (k_len >= 1024u) &&
                    (3ull * a256 + 2ull * b512 + sa_full_bytes + sb_full_budget <= l1_cap);
                const uint64_t a_tot = want_3a ? (3ull * a256) : (2ull * a256);
                const uint64_t sc_base_as = a_tot + 2ull * b512;
                if (sc_base_as + sa_full_bytes + sb_full_budget <= l1_cap) {
                    plan.preload_scales = true;
                    plan.hybrid_sb_only = false;
                    plan.asym_kc512     = true;
                    plan.split_sw       = false;
                    plan.KC             = 512u;
                    plan.kc0            = 512u;
                    plan.k_iters        = k_len >> 9;
                    plan.a0  = l1_ptr<fp8>(0ull);
                    plan.a1  = l1_ptr<fp8>(a256);
                    plan.a2  = want_3a ? l1_ptr<fp8>(2ull * a256) : nullptr;
                    plan.b0  = l1_ptr<fp8>(a_tot);
                    plan.b1  = l1_ptr<fp8>(a_tot + b512);
                    plan.sa0 = l1_ptr<e8m0>(sc_base_as);
                    plan.sa1 = plan.sa0;
                    plan.sb0 = l1_ptr<e8m0>(sc_base_as + sa_full_bytes);
                    plan.sb1 = plan.sb0;
                    return plan;
                }
            }
        }
        (void)kc_opt_flags;

        // Optional Hybrid-KC512 for large-M (M>128, n_tile<=256): preload full SB + stream tiny 3KB SA per ki!
        if (allow_hybrid_kc512 && (m_pad > 128u) && (n_pad_tile <= 256u) &&
            (k_len >= 512u) && (kc_dyn < 512u)) {
            const uint64_t a512 = static_cast<uint64_t>(m_pad) * 512ull;
            const uint64_t b512 = static_cast<uint64_t>(n_pad_tile) * 512ull;
            const uint64_t sa512 = ((static_cast<uint64_t>(m_pad) * 16ull + 511ull) & ~511ull);
            const uint64_t sc_base512 = 2ull * (a512 + b512);
            if (sc_base512 + 2ull * sa512 + sb_full_budget <= CubeMem::L1_CAPACITY) {
                plan.preload_scales = false;
                plan.hybrid_sb_only = true;
                plan.split_sw = false;
                plan.KC = 512u;
                plan.kc0 = 512u;
                plan.k_iters = dev_ceil_div(k_len, 512u);
                plan.a0  = l1_ptr<fp8>(0ull);
                plan.a1  = l1_ptr<fp8>(a512);
                plan.b0  = l1_ptr<fp8>(2ull * a512);
                plan.b1  = l1_ptr<fp8>(2ull * a512 + b512);
                plan.sa0 = l1_ptr<e8m0>(sc_base512);
                plan.sa1 = l1_ptr<e8m0>(sc_base512 + sa512);
                plan.sb0 = l1_ptr<e8m0>(sc_base512 + 2ull * sa512);
                plan.sb1 = plan.sb0;
                return plan;
            }
        }

        plan.KC = kc_dyn;
        plan.kc0 = (k_len < kc_dyn) ? k_len : kc_dyn;
        plan.k_iters = dev_ceil_div(k_len, kc_dyn);
        // Disable split_sw: loading sb_rest inside ki=0 stalls ki=1 behind dn2nz (+3..5 us on small-B O_proj)!
        plan.split_sw = false;

        const uint64_t a_slot_bytes = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(kc_dyn);
        const uint64_t b_slot_bytes = static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(kc_dyn);
        const uint64_t sc_base = 2ull * (a_slot_bytes + b_slot_bytes);
        const uint64_t sb_first_bytes =
            ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(plan.kc0 >> 5) + 511ull) & ~511ull);
        plan.a0  = l1_ptr<fp8>(0ull);
        plan.a1  = l1_ptr<fp8>(a_slot_bytes);
        plan.b0  = l1_ptr<fp8>(2ull * a_slot_bytes);
        plan.b1  = l1_ptr<fp8>(2ull * a_slot_bytes + b_slot_bytes);
        plan.sa0 = l1_ptr<e8m0>(sc_base);
        plan.sa1 = plan.sa0;
        plan.sb0 = l1_ptr<e8m0>(sc_base + sa_full_bytes);
        plan.sb1 = plan.split_sw ? l1_ptr<e8m0>(sc_base + sa_full_bytes + sb_first_bytes) : plan.sb0;
    } else if (n_pad_tile > 384u || m_pad > 128u) {
        const uint64_t row_sum = static_cast<uint64_t>(m_pad + n_pad_tile);
        const uint64_t kc_raw = (l1_cap > 16384ull) ? ((l1_cap - 16384ull) / (2ull * row_sum)) : 64ull;
        uint32_t kc_dyn;
        if constexpr (WeightND) {
            kc_dyn = select_nd_pow2_kc<512u, true>(kc_raw);
        } else if (n_pad_tile <= 256u && m_pad <= 256u) {
            kc_dyn = static_cast<uint32_t>((kc_raw >= 128ull) ? (kc_raw & ~127ull) : (kc_raw & ~63ull));
        } else {
            kc_dyn = static_cast<uint32_t>(kc_raw & ~63ull);
        }
        if (kc_dyn > 512u) kc_dyn = 512u;
        if (kc_dyn > k_len) kc_dyn = k_len;
        if (kc_dyn < 64u) kc_dyn = 64u;
        // Exact L1 capacity guard (critical for large M <= 384 where 2*(sa+sb) can reach 16-20 KB!)
        while (kc_dyn > 64u) {
            const uint64_t a_b  = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(kc_dyn);
            const uint64_t b_b  = static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(kc_dyn);
            const uint64_t sa_b = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(kc_dyn >> 5) + 511ull) & ~511ull);
            const uint64_t sb_b = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(kc_dyn >> 5) + 511ull) & ~511ull);
            if (2ull * (a_b + b_b) + 2ull * (sa_b + sb_b) <= l1_cap) break;
            if constexpr (WeightND) {
                kc_dyn >>= 1;
            } else {
                kc_dyn -= 64u;
            }
        }
        plan.KC = kc_dyn;
        plan.kc0 = (k_len < plan.KC) ? k_len : plan.KC;
        plan.k_iters = dev_ceil_div(k_len, plan.KC);
        plan.split_sw = false;
        const uint64_t a_slot_bytes  = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(plan.KC);
        const uint64_t b_slot_bytes  = static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(plan.KC);
        const uint64_t sa_slot_bytes = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(plan.KC >> 5) + 511ull) & ~511ull);
        const uint64_t sb_slot_bytes = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(plan.KC >> 5) + 511ull) & ~511ull);
        const uint64_t sc_base = 2ull * (a_slot_bytes + b_slot_bytes);
        plan.a0  = l1_ptr<fp8>(0ull);
        plan.a1  = l1_ptr<fp8>(a_slot_bytes);
        plan.b0  = l1_ptr<fp8>(2ull * a_slot_bytes);
        plan.b1  = l1_ptr<fp8>(2ull * a_slot_bytes + b_slot_bytes);
        plan.sa0 = l1_ptr<e8m0>(sc_base);
        plan.sa1 = l1_ptr<e8m0>(sc_base + sa_slot_bytes);
        plan.sb0 = l1_ptr<e8m0>(sc_base + 2ull * sa_slot_bytes);
        plan.sb1 = l1_ptr<e8m0>(sc_base + 2ull * sa_slot_bytes + sb_slot_bytes);
    } else {
        plan.KC = mode_384 ? 448u : 512u;
        plan.kc0 = (k_len < plan.KC) ? k_len : plan.KC;
        plan.k_iters = dev_ceil_div(k_len, plan.KC);
        plan.split_sw = false;
        plan.a0  = l1_ptr<fp8>(mode_384 ? CubeMem::MX384_A_L1_OFF_0 : CubeMem::MX_A_L1_OFF_0);
        plan.a1  = l1_ptr<fp8>(mode_384 ? CubeMem::MX384_A_L1_OFF_1 : CubeMem::MX_A_L1_OFF_1);
        plan.b0  = l1_ptr<fp8>(mode_384 ? CubeMem::MX384_B_L1_OFF_0 : CubeMem::MX_B_L1_OFF_0);
        plan.b1  = l1_ptr<fp8>(mode_384 ? CubeMem::MX384_B_L1_OFF_1 : CubeMem::MX_B_L1_OFF_1);
        plan.sa0 = l1_ptr<e8m0>(mode_384 ? CubeMem::MX384_SA_L1_OFF_0 : CubeMem::MX_SA_L1_OFF_0);
        plan.sa1 = l1_ptr<e8m0>(mode_384 ? CubeMem::MX384_SA_L1_OFF_1 : CubeMem::MX_SA_L1_OFF_1);
        plan.sb0 = l1_ptr<e8m0>(mode_384 ? CubeMem::MX384_SB_L1_OFF_0 : CubeMem::MX_SB_L1_OFF_0);
        plan.sb1 = l1_ptr<e8m0>(mode_384 ? CubeMem::MX384_SB_L1_OFF_1 : CubeMem::MX_SB_L1_OFF_1);
    }
    return plan;
}

// Asynchronous W0 + SW0 preload helper issued BEFORE aiv_publish_to_all_aic so AIC overlaps
// P0's first ~8.3 MB HBM weight burst with AIV BF16->MXFP8 activation quantization!
template <bool WeightND>
__aicore__ inline void aic_mxfp8_preload_w0_only(
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    asc_load_l2_cache_mode w_l2_mode,
    bool allow_hybrid_kc512 = false,
    bool skip_sw = false,
    uint64_t l1_cap_override = 0ull,
    bool split_sa_buf = false,
    uint32_t kc_opt_flags = 0u
) {
    const Mxfp8L1Plan plan = aic_mxfp8_build_l1_plan<WeightND>(m_pad, n_pad_tile, k_len, allow_hybrid_kc512, l1_cap_override, skip_sw, split_sa_buf, kc_opt_flags);
    aic_mxfp8_load_w_data_only<WeightND, true>(
        plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, plan.kc0, w_k_full, w_l2_mode);
    if (!skip_sw) {
        const uint32_t sw0_k = ((plan.preload_scales || plan.hybrid_sb_only) && !plan.split_sw) ? k_len : plan.kc0;
        aic_mxfp8_load_scale_dn2nz(
            plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, sw0_k, w_k_full, w_l2_mode);
    }
}

// Full ki=0 preload (B0 + SB0 + SA0 + A0 [+ A1/A2 for asym_kc512]) into L1 while previous panel drains PIPE_FIX + barrier (M192)
template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_mxfp8_preload_ki0_full(
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    bool allow_hybrid_kc512 = false,
    uint32_t kc_opt_flags = 0u,
    bool skip_sa = false
) {
    const Mxfp8L1Plan plan = aic_mxfp8_build_l1_plan<WeightND>(m_pad, n_pad_tile, k_len, allow_hybrid_kc512, 0ull, false, false, kc_opt_flags);
    const uint32_t sw0_k = ((plan.preload_scales || plan.hybrid_sb_only) && !plan.split_sw) ? k_len : plan.kc0;
    const uint32_t sa0_k = plan.preload_scales ? k_len : plan.kc0;
    aic_mxfp8_load_w_data_only<WeightND, true>(
        plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, plan.kc0, w_k_full, w_l2_mode);
    aic_mxfp8_load_scale_dn2nz(
        plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, sw0_k, w_k_full, w_l2_mode);
    if (!(skip_sa && plan.preload_scales)) {
        aic_mxfp8_load_scale_dn2nz(
            plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, sa0_k, k_full, a_l2_mode);
    }
    if constexpr (WeightND && (CCE_MEGA_KDA_TU_ROLE != 1)) {
        if (plan.asym_kc512) {
            aic_mxfp8_load_a_data_only<true, AIsNZ>(
                plan.a0, a_gm_row_base, m_valid, m_pad, k_start, 256u, k_full, a_l2_mode);
            aic_mxfp8_load_a_data_only<false, AIsNZ>(
                plan.a1, a_gm_row_base, m_valid, m_pad, k_start + 256u, 256u, k_full, a_l2_mode);
            if (plan.a2 != nullptr && plan.k_iters >= 2u) {
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    plan.a2, a_gm_row_base, m_valid, m_pad, k_start + 512u, 256u, k_full, a_l2_mode);
            }
            if constexpr (AIsNZ) {
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
            }
            return;
        }
    }
    aic_mxfp8_load_a_data_only<true, AIsNZ>(
        plan.a0, a_gm_row_base, m_valid, m_pad, k_start, plan.kc0, k_full, a_l2_mode);
    if constexpr (WeightND && AIsNZ) {
        if (plan.preload_scales && !plan.split_sw) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
        }
    }
}

#if CCE_MEGA_KDA_TU_ROLE != 1
template <uint32_t L0Slot, bool WaitM, bool InitC>
__aicore__ inline void aic_mxfp8_ks_step_asym(
    __cc__ float* l0c_dst,
    __cbuf__ fp8* a_cur,
    __cbuf__ e8m0* sa_cur,
    __cbuf__ fp8* b_cur,
    __cbuf__ e8m0* sb_cur,
    uint32_t m_pad,
    uint32_t n_pad_tile,
    uint8_t m_fracs,
    uint8_t n_fracs,
    uint16_t ks_f0_a,
    uint16_t ks_f0_b,
    uint16_t ks_p0_a,
    uint16_t ks_p0_b,
    uint16_t sc_a_stride,
    uint16_t sc_b_stride
) {
    constexpr uint64_t L0A_OFF = static_cast<uint64_t>(L0Slot) * CubeMem::L0A_SLOT_BYTES;
    constexpr uint64_t L0B_OFF = static_cast<uint64_t>(L0Slot) * CubeMem::L0B_SLOT_BYTES;
    __ca__ fp8* l0a_p = l0a_ptr<fp8>(L0A_OFF);
    __cb__ fp8* l0b_p = l0b_ptr<fp8>(L0B_OFF);

    if constexpr (WaitM) {
        pipe_wait<PIPE_M, PIPE_MTE1>(L0Slot);
    }
    asc_copy_l12l0a(
        l0a_p, a_cur, 0u, ks_f0_a, m_fracs, 4u,
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    asc_copy_l12l0a_mx(
        L0A_OFF >> 4, sa_cur, 0u, ks_p0_a, m_fracs, 2u,
        sc_a_stride, 2u);
    asc_copy_l12l0b(
        l0b_p, b_cur, 0u, ks_f0_b, n_fracs, 4u,
        static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
    asc_copy_l12l0b_mx(
        L0B_OFF >> 4, sb_cur, 0u, ks_p0_b, n_fracs, 2u,
        sc_b_stride, 2u);
    pipe_arrive<PIPE_MTE1, PIPE_M>(L0Slot);

    pipe_wait<PIPE_MTE1, PIPE_M>(L0Slot);
    asc_mmad_mx(
        l0c_dst, l0a_p, l0b_p,
        static_cast<uint16_t>(m_pad), 128u, static_cast<uint16_t>(n_pad_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    pipe_arrive<PIPE_M, PIPE_MTE1>(L0Slot);
}

// Dedicated out-of-line Asymmetric Double-Buffered KC_B=512 + KC_A=256 (3-Slot A Ring) MXFP8 GEMM:
//   - Kept strictly out-of-line in TU_ROLE!=1 so B<=8 and all NZ .o files stay 100% ICache-lean!
//   - Only called when WeightND && !HasZbaicSplit && plan.asym_kc512 (B=32 M=192 WeightND).
template <bool WeightND, bool AIsNZ>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_asym_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    const Mxfp8L1Plan& plan,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    uint32_t wk_full,
    uint32_t w_k_offset,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t preload_mode
) {
    if ASC_IS_AIC {
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);
    const uint32_t k_iters = plan.k_iters;
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    if (plan.a2 != nullptr && k_iters >= 2u) {
        // 3-Slot A Ring (a0, a1, a2): b_nxt NEVER stalls behind MTE1->MTE2(A), 100% Dual-Engine overlap!
        if (preload_mode == 2u) {
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(4u);
        } else {
            if (preload_mode == 0u) {
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, 512u, wk_full, w_l2_mode);
                aic_mxfp8_load_scale_dn2nz(
                    plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, k_len, wk_full, w_l2_mode);
            }
            aic_mxfp8_load_scale_dn2nz(
                plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, k_len, k_full, a_l2_mode);
            aic_mxfp8_load_a_data_only<true, AIsNZ>(
                plan.a0, a_gm_row_base, m_valid, m_pad, k_start, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
            aic_mxfp8_load_a_data_only<false, AIsNZ>(
                plan.a1, a_gm_row_base, m_valid, m_pad, k_start + 256u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
            aic_mxfp8_load_a_data_only<false, AIsNZ>(
                plan.a2, a_gm_row_base, m_valid, m_pad, k_start + 512u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(4u);
            if constexpr (WeightND && AIsNZ) {
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
            }
        }
        if (wait_l0c_free) {
            pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
        }

        uint32_t s0 = 0u, s1 = 1u, s2 = 2u;
        for (uint32_t ki = 0u; ki < k_iters; ++ki) {
            const uint32_t cur_l1 = ki & 1u;
            const uint32_t nxt_l1 = cur_l1 ^ 1u;
            const uint32_t k_rel  = ki * 512u;
            const uint32_t k_off  = k_start + k_rel;
            const uint16_t p0_base = static_cast<uint16_t>(k_rel >> 6);
            __cbuf__ fp8* b_cur = (cur_l1 == 0u) ? plan.b0 : plan.b1;
            __cbuf__ fp8* a_s0  = (s0 == 0u) ? plan.a0 : ((s0 == 1u) ? plan.a1 : plan.a2);
            __cbuf__ fp8* a_s1  = (s1 == 0u) ? plan.a0 : ((s1 == 1u) ? plan.a1 : plan.a2);
            __cbuf__ fp8* a_s2  = (s2 == 0u) ? plan.a0 : ((s2 == 1u) ? plan.a1 : plan.a2);

            if (ki + 1u < k_iters) {
                if (ki >= 1u) {
                    pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
                }
                __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? plan.b0 : plan.b1;
                aic_mxfp8_load_w_data_only<WeightND, (!AIsNZ)>(
                    b_nxt, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_off + 512u, 512u, wk_full, w_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
                if (ki >= 1u) {
                    pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s2);
                    aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                        a_s2, a_gm_row_base, m_valid, m_pad, k_off + 512u, 256u, k_full, a_l2_mode);
                    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s2);
                }
            }

            pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
            pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u + s0);
            if (ki == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_asym<0u, false, true>(
                        l0c_dst, a_s0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                        0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_ks_step_asym<0u, false, false>(
                        l0c_dst, a_s0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                        0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
                }
                aic_mxfp8_ks_step_asym<1u, false, false>(
                    l0c_dst, a_s0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    4u, 4u, static_cast<uint16_t>(p0_base + 2u), static_cast<uint16_t>(p0_base + 2u), full_k_pairs, full_k_pairs);
            } else {
                aic_mxfp8_ks_step_asym<0u, true, false>(
                    l0c_dst, a_s0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
                aic_mxfp8_ks_step_asym<1u, true, false>(
                    l0c_dst, a_s0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    4u, 4u, static_cast<uint16_t>(p0_base + 2u), static_cast<uint16_t>(p0_base + 2u), full_k_pairs, full_k_pairs);
            }
            if (ki + 1u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                    a_s0, a_gm_row_base, m_valid, m_pad, k_off + 768u, 256u, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s0);
            }

            pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u + s1);
            aic_mxfp8_ks_step_asym<0u, true, false>(
                l0c_dst, a_s1, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                0u, 8u, static_cast<uint16_t>(p0_base + 4u), static_cast<uint16_t>(p0_base + 4u), full_k_pairs, full_k_pairs);
            aic_mxfp8_ks_step_asym<1u, true, false>(
                l0c_dst, a_s1, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                4u, 12u, static_cast<uint16_t>(p0_base + 6u), static_cast<uint16_t>(p0_base + 6u), full_k_pairs, full_k_pairs);
            if (ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + s1);
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }
            const uint32_t old_s0 = s0;
            s0 = s2; s2 = s1; s1 = old_s0;
        }
        pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
        pipe_wait<PIPE_M, PIPE_MTE1>(1u);
        pipe_wait<PIPE_M, PIPE_MTE1>(0u);
        return;
    }
    if (preload_mode == 2u) {
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
    } else {
        if (preload_mode == 0u) {
            aic_mxfp8_load_w_data_only<WeightND, true>(
                plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, 512u, wk_full, w_l2_mode);
            aic_mxfp8_load_scale_dn2nz(
                plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, k_len, wk_full, w_l2_mode);
        }
        aic_mxfp8_load_scale_dn2nz(
            plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, k_len, k_full, a_l2_mode);
        aic_mxfp8_load_a_data_only<true, AIsNZ>(
            plan.a0, a_gm_row_base, m_valid, m_pad, k_start, 256u, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        aic_mxfp8_load_a_data_only<false, AIsNZ>(
            plan.a1, a_gm_row_base, m_valid, m_pad, k_start + 256u, 256u, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
        if constexpr (WeightND && AIsNZ) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
        }
    }
    if (wait_l0c_free) {
        pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
    }

    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_rel  = ki * 512u;
        const uint32_t k_off  = k_start + k_rel;
        const uint16_t p0_base = static_cast<uint16_t>(k_rel >> 6);
        __cbuf__ fp8* b_cur = (cur_l1 == 0u) ? plan.b0 : plan.b1;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? plan.b0 : plan.b1;
            aic_mxfp8_load_w_data_only<WeightND, (!AIsNZ)>(
                b_nxt, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_off + 512u, 512u, wk_full, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u);
        if (ki == 0u) {
            if (c_init) {
                aic_mxfp8_ks_step_asym<0u, false, true>(
                    l0c_dst, plan.a0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
            } else {
                aic_mxfp8_ks_step_asym<0u, false, false>(
                    l0c_dst, plan.a0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
            }
            aic_mxfp8_ks_step_asym<1u, false, false>(
                l0c_dst, plan.a0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                4u, 4u, static_cast<uint16_t>(p0_base + 2u), static_cast<uint16_t>(p0_base + 2u), full_k_pairs, full_k_pairs);
        } else {
            aic_mxfp8_ks_step_asym<0u, true, false>(
                l0c_dst, plan.a0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                0u, 0u, p0_base, p0_base, full_k_pairs, full_k_pairs);
            aic_mxfp8_ks_step_asym<1u, true, false>(
                l0c_dst, plan.a0, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                4u, 4u, static_cast<uint16_t>(p0_base + 2u), static_cast<uint16_t>(p0_base + 2u), full_k_pairs, full_k_pairs);
        }
        if (ki + 1u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u);
            pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u);
            aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                plan.a0, a_gm_row_base, m_valid, m_pad, k_off + 512u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(3u);
        aic_mxfp8_ks_step_asym<0u, true, false>(
            l0c_dst, plan.a1, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
            0u, 8u, static_cast<uint16_t>(p0_base + 4u), static_cast<uint16_t>(p0_base + 4u), full_k_pairs, full_k_pairs);
        aic_mxfp8_ks_step_asym<1u, true, false>(
            l0c_dst, plan.a1, plan.sa0, b_cur, plan.sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
            4u, 12u, static_cast<uint16_t>(p0_base + 6u), static_cast<uint16_t>(p0_base + 6u), full_k_pairs, full_k_pairs);
        if (ki + 1u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(3u);
            pipe_wait<PIPE_MTE1, PIPE_MTE2>(3u);
            aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                plan.a1, a_gm_row_base, m_valid, m_pad, k_off + 768u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
        }
        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
}

// Preload b0 (k_base, 512) + persistent sb_full [k_base..k_base+k_tot) at exact L1 offsets of aic_mxfp8_oproj_stream_m192_w3
// (call after asc_sync_inter_arrive of CH_0 / CH_c to hide 100% of sb_full + b0 behind inter-AIC barrier!).
template <bool WeightND>
__aicore__ inline void aic_mxfp8_oproj_stream_m192_w3_preload(
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_base,
    uint32_t k_tot,
    uint32_t wk_full,
    uint32_t w_k_offset,
    asc_load_l2_cache_mode w_l2_mode
) {
    if ASC_IS_AIC {
    if (k_tot == 0u || n_pad_tile == 0u) return;
    if constexpr (WeightND) {
        const uint64_t a256 = static_cast<uint64_t>(m_pad) * 256ull;
        const uint64_t b512 = static_cast<uint64_t>(n_pad_tile) * 512ull;
        __cbuf__ fp8*  b0      = l1_ptr<fp8>(3ull * a256);
        __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(3ull * a256 + 2ull * b512);
        aic_mxfp8_load_w_data_only<true, true>(
            b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
            w_k_offset + k_base, 512u, wk_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb_full, sw_gm, n0, n_pad_tile, w_k_offset + k_base, k_tot, wk_full, w_l2_mode);
    } else {
        const uint64_t a512 = static_cast<uint64_t>(m_pad) * 512ull;
        const uint64_t b512 = static_cast<uint64_t>(n_pad_tile) * 512ull;
        __cbuf__ fp8*  b0      = l1_ptr<fp8>(2ull * a512);
        __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(2ull * (a512 + b512));
        aic_mxfp8_load_w_data_only<false, true>(
            b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
            w_k_offset + k_base, 512u, wk_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb_full, sw_gm, n0, n_pad_tile, w_k_offset + k_base, k_tot, wk_full, w_l2_mode);
    }
    }
}

// Wave-3 Zero-Drain Single-Stream Continuous M=192 O_proj across contiguous [k_base, k_base+k_tot):
//   - WeightND=true : Flat 3-Slot A Ring (KC_B=512 / KC_A=256) + persistent sb_full + 2-slot chunk sa[0..1]
//                     -> ZERO PIPE_MTE1 chunk-boundary drains & ZERO dn2nz in K-loop!
//                     L1 @ M=192, n<=224, k_tot<=12288, max_ck<=4608 (36h): 144 + 224 + 84 + 54 = 506 KB <= 512 KB!
//   - Executes exact sequential KS=128 MMAD order -> NZ == ND = 0.00e+00 bit-exact!
template <bool WeightND, bool AIsNZ = false>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_oproj_stream_m192_w3(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_base,
    uint32_t k_tot,
    uint32_t k_full,
    const uint32_t o_k_end[4],
    const uint32_t o_cid[4],
    uint32_t num_chunks,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u,
    uint32_t w_k_offset = 0u,
    bool w0_sb_preloaded = false
) {
    if ASC_IS_AIC {
    if (num_chunks == 0u || k_tot == 0u || n_pad_tile == 0u) return;
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);
    const uint16_t sc_b_stride = static_cast<uint16_t>(k_tot >> 6);
    const uint32_t k_iters = k_tot >> 9;
    if (k_iters == 0u) return;

    uint32_t c_start[4] = {0u, 0u, 0u, 0u};
    uint16_t c_sa_str[4] = {0u, 0u, 0u, 0u};
    uint32_t max_ck_len = 0u;
    uint32_t prev_end = k_base;
    for (uint32_t ci = 0u; ci < num_chunks; ++ci) {
        c_start[ci] = prev_end;
        const uint32_t cl = o_k_end[ci] - prev_end;
        c_sa_str[ci] = static_cast<uint16_t>(cl >> 6);
        if (cl > max_ck_len) max_ck_len = cl;
        prev_end = o_k_end[ci];
    }

    if constexpr (WeightND) {
        const uint64_t a256 = static_cast<uint64_t>(m_pad) * 256ull;
        const uint64_t b512 = static_cast<uint64_t>(n_pad_tile) * 512ull;
        const uint64_t sb_off = 3ull * a256 + 2ull * b512;
        const uint64_t sb_bytes = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_tot >> 5) + 511ull) & ~511ull);
        const uint64_t sa_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(max_ck_len >> 5) + 511ull) & ~511ull);
        __cbuf__ fp8*  a0 = l1_ptr<fp8>(0ull);
        __cbuf__ fp8*  a1 = l1_ptr<fp8>(a256);
        __cbuf__ fp8*  a2 = l1_ptr<fp8>(2ull * a256);
        __cbuf__ fp8*  b0 = l1_ptr<fp8>(3ull * a256);
        __cbuf__ fp8*  b1 = l1_ptr<fp8>(3ull * a256 + b512);
        __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(sb_off);
        __cbuf__ e8m0* sa0 = l1_ptr<e8m0>(sb_off + sb_bytes);
        __cbuf__ e8m0* sa1 = l1_ptr<e8m0>(sb_off + sb_bytes + sa_cap);

        if (!w0_sb_preloaded) {
            aic_mxfp8_load_w_data_only<true, true>(
                b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
                w_k_offset + k_base, 512u, wk_full, w_l2_mode);
            aic_mxfp8_load_scale_dn2nz(
                sb_full, sw_gm, n0, n_pad_tile, w_k_offset + k_base, k_tot, wk_full, w_l2_mode);
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

        aic_wait_oproj_chunk_from_aiv(o_cid[0], true);
        aic_mxfp8_load_scale_dn2nz(sa0, sa_gm_row_base, 0u, m_valid, k_base, o_k_end[0] - k_base, k_full, a_l2_mode);
        aic_mxfp8_load_a_data_only<true, AIsNZ>(a0, a_gm_row_base, m_valid, m_pad, k_base, 256u, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        aic_mxfp8_load_a_data_only<false, AIsNZ>(a1, a_gm_row_base, m_valid, m_pad, k_base + 256u, 256u, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
        if (k_iters >= 2u) {
            aic_mxfp8_load_a_data_only<false, AIsNZ>(a2, a_gm_row_base, m_valid, m_pad, k_base + 512u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(4u);
        }
        if constexpr (AIsNZ) {
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
        }

        uint32_t s0 = 0u, s1 = 1u, s2 = 2u;
        uint32_t cur_c = 0u, pref_c = 0u;
        for (uint32_t ki = 0u; ki < k_iters; ++ki) {
            const uint32_t cur_l1 = ki & 1u;
            const uint32_t nxt_l1 = cur_l1 ^ 1u;
            const uint32_t k_off  = k_base + (ki << 9);
            if (cur_c + 1u < num_chunks && k_off >= o_k_end[cur_c]) {
                ++cur_c;
            }
            const uint16_t a_p0     = static_cast<uint16_t>((k_off - c_start[cur_c]) >> 6);
            const uint16_t b_p0     = static_cast<uint16_t>(ki << 3);
            const uint16_t sc_a_str = c_sa_str[cur_c];
            __cbuf__ e8m0* sa_cur   = ((cur_c & 1u) == 0u) ? sa0 : sa1;
            __cbuf__ fp8*  b_cur    = (cur_l1 == 0u) ? b0 : b1;
            __cbuf__ fp8*  a_s0     = (s0 == 0u) ? a0 : ((s0 == 1u) ? a1 : a2);
            __cbuf__ fp8*  a_s1     = (s1 == 0u) ? a0 : ((s1 == 1u) ? a1 : a2);
            __cbuf__ fp8*  a_s2     = (s2 == 0u) ? a0 : ((s2 == 1u) ? a1 : a2);

            const uint32_t k_nxt_a = k_off + 512u;
            const bool has_nxt = (ki + 1u < k_iters);
            const bool cross_c = has_nxt && (pref_c + 1u < num_chunks) && (k_nxt_a >= o_k_end[pref_c]);

            if (has_nxt) {
                if (ki >= 1u) {
                    pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
                }
                __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? b0 : b1;
                aic_mxfp8_load_w_data_only<true, (!AIsNZ)>(
                    b_nxt, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
                    w_k_offset + k_nxt_a, 512u, wk_full, w_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);

                if (ki >= 1u && !cross_c) {
                    pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s2);
                    aic_mxfp8_load_a_data_only<true, AIsNZ>(
                        a_s2, a_gm_row_base, m_valid, m_pad, k_nxt_a, 256u, k_full, a_l2_mode);
                    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s2);
                }
            }

            pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
            pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u + s0);
            if (ki == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_asym<0u, false, true>(
                        l0c_dst, a_s0, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                        0u, 0u, a_p0, b_p0, sc_a_str, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_asym<0u, false, false>(
                        l0c_dst, a_s0, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                        0u, 0u, a_p0, b_p0, sc_a_str, sc_b_stride);
                }
                aic_mxfp8_ks_step_asym<1u, false, false>(
                    l0c_dst, a_s0, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                    4u, 4u, static_cast<uint16_t>(a_p0 + 2u), static_cast<uint16_t>(b_p0 + 2u), sc_a_str, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_asym<0u, true, false>(
                    l0c_dst, a_s0, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                    0u, 0u, a_p0, b_p0, sc_a_str, sc_b_stride);
                aic_mxfp8_ks_step_asym<1u, true, false>(
                    l0c_dst, a_s0, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                    4u, 4u, static_cast<uint16_t>(a_p0 + 2u), static_cast<uint16_t>(b_p0 + 2u), sc_a_str, sc_b_stride);
            }
            if (has_nxt && !cross_c) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                aic_mxfp8_load_a_data_only<true, AIsNZ>(
                    a_s0, a_gm_row_base, m_valid, m_pad, k_off + 768u, 256u, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s0);
            }

            pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u + s1);
            aic_mxfp8_ks_step_asym<0u, true, false>(
                l0c_dst, a_s1, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                0u, 8u, static_cast<uint16_t>(a_p0 + 4u), static_cast<uint16_t>(b_p0 + 4u), sc_a_str, sc_b_stride);
            aic_mxfp8_ks_step_asym<1u, true, false>(
                l0c_dst, a_s1, sa_cur, b_cur, sb_full, m_pad, n_pad_tile, m_fracs, n_fracs,
                4u, 12u, static_cast<uint16_t>(a_p0 + 6u), static_cast<uint16_t>(b_p0 + 6u), sc_a_str, sc_b_stride);

            if (ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + s1);
            }
            if (cross_c) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                ++pref_c;
                __cbuf__ e8m0* sa_p = ((pref_c & 1u) == 0u) ? sa0 : sa1;
                aic_wait_oproj_chunk_from_aiv(o_cid[pref_c], true);
                aic_mxfp8_load_scale_dn2nz(
                    sa_p, sa_gm_row_base, 0u, m_valid,
                    c_start[pref_c], o_k_end[pref_c] - c_start[pref_c], k_full, a_l2_mode);
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s2);
                aic_mxfp8_load_a_data_only<true, AIsNZ>(
                    a_s2, a_gm_row_base, m_valid, m_pad, k_nxt_a, 256u, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s2);
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + s0);
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    a_s0, a_gm_row_base, m_valid, m_pad, k_off + 768u, 256u, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u + s0);
                if constexpr (AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                }
            }
            const uint32_t old_s0 = s0;
            s0 = s2; s2 = s1; s1 = old_s0;
        }
        pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
        pipe_wait<PIPE_M, PIPE_MTE1>(1u);
        pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
    }
}
#endif

template <uint32_t L0Slot, bool WaitM, bool InitC, bool EarlyL1Free = false>
__aicore__ inline void aic_mxfp8_ks_step_fixed(
    __cc__ float* l0c_dst,
    __cbuf__ fp8* a_cur,
    __cbuf__ e8m0* sa_cur,
    __cbuf__ fp8* b_cur,
    __cbuf__ e8m0* sb_cur,
    uint32_t m_pad,
    uint32_t n_pad_tile,
    uint8_t m_fracs,
    uint8_t n_fracs,
    uint16_t ks_len,
    uint8_t ks_fracs,
    uint8_t ks_pairs,
    uint16_t ks_f0,
    uint16_t ks_p0_a,
    uint16_t ks_p0_b,
    uint16_t sc_a_stride,
    uint16_t sc_b_stride,
    uint32_t early_l1_ev = 0u
) {
    constexpr uint64_t L0A_OFF = static_cast<uint64_t>(L0Slot) * CubeMem::L0A_SLOT_BYTES;
    constexpr uint64_t L0B_OFF = static_cast<uint64_t>(L0Slot) * CubeMem::L0B_SLOT_BYTES;
    __ca__ fp8* l0a_p = l0a_ptr<fp8>(L0A_OFF);
    __cb__ fp8* l0b_p = l0b_ptr<fp8>(L0B_OFF);

    if constexpr (WaitM) {
        pipe_wait<PIPE_M, PIPE_MTE1>(L0Slot);
    }
    asc_copy_l12l0a(
        l0a_p, a_cur, 0u, ks_f0, m_fracs, ks_fracs,
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    asc_copy_l12l0a_mx(
        L0A_OFF >> 4, sa_cur, 0u, ks_p0_a, m_fracs, ks_pairs,
        sc_a_stride, static_cast<uint16_t>(ks_pairs));
    asc_copy_l12l0b(
        l0b_p, b_cur, 0u, ks_f0, n_fracs, ks_fracs,
        static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
    asc_copy_l12l0b_mx(
        L0B_OFF >> 4, sb_cur, 0u, ks_p0_b, n_fracs, ks_pairs,
        sc_b_stride, static_cast<uint16_t>(ks_pairs));
    pipe_arrive<PIPE_MTE1, PIPE_M>(L0Slot);
    if constexpr (EarlyL1Free) {
        pipe_arrive<PIPE_MTE1, PIPE_MTE2>(early_l1_ev);
    }

    pipe_wait<PIPE_MTE1, PIPE_M>(L0Slot);
    asc_mmad_mx(
        l0c_dst, l0a_p, l0b_p,
        static_cast<uint16_t>(m_pad), ks_len, static_cast<uint16_t>(n_pad_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    pipe_arrive<PIPE_M, PIPE_MTE1>(L0Slot);
}

// General double-buffered MXFP8 GEMM tile accumulating into L0C:
//   v6.2 Zero-Stack-Spill + Split-SW Prologue Overlap + 2x-Unrolled Constant-Slot KS Loop!
//   1) Eliminates all local L1/L0 pointer arrays (0 stack loads in hot ks-loop, -65% scalar ops!).
//   2) Splits SW preload into sb_first (kc0, ~6 KB in Prologue) + sb_rest (overlapped with ki=0!),
//      hiding 80 KB of dn2nz startup latency on every GEMM launch.
//   3) Supports W0Preloaded=true when Prologue W0+SW0 was already issued behind AIV BF16->MXFP8 quant!
template <bool WeightND, bool AIsNZ = false, bool HasZbaicSplit = false>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_tile_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u,
    uint32_t w_k_offset = 0u,
    uint32_t preload_mode = 0u,
    bool allow_hybrid_kc512 = false,
    __cbuf__ e8m0* sb_persist = nullptr,
    uint16_t sb_persist_stride = 0u,
    uint16_t sb_persist_k_pair0 = 0u,
    uint64_t l1_cap_override = 0ull,
    uint32_t zbaic_split_k = 0u,
    bool zbaic_wait_c0 = false,
    uint32_t kc_opt_flags = 0u,
    uint32_t a_nz_m_stride = 0u
) {
    if ASC_IS_AIC {
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
#if CCE_MEGA_KDA_TU_ROLE != 1
    const uint32_t eff_kc_opt   = kc_opt_flags;
    const uint32_t eff_a_nz_str = a_nz_m_stride;
    const uint32_t KS = (n_pad_tile > 256u || m_pad > 256u) ? 64u : (((n_pad_tile > 128u || m_pad > 128u) || ((eff_kc_opt & 8u) != 0u)) ? 128u : 256u);
#else
    (void)kc_opt_flags;
    (void)a_nz_m_stride;
    constexpr uint32_t eff_kc_opt   = 0u;
    constexpr uint32_t eff_a_nz_str = 0u;
    const uint32_t KS = (n_pad_tile > 256u) ? 64u : ((n_pad_tile > 128u || m_pad > 128u) ? 128u : 256u);
#endif
    const bool has_sb_persist = (sb_persist != nullptr);
    const Mxfp8L1Plan plan = aic_mxfp8_build_l1_plan<WeightND>(m_pad, n_pad_tile, k_len, allow_hybrid_kc512, l1_cap_override, has_sb_persist, HasZbaicSplit, eff_kc_opt);

    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);
    const uint32_t KC = plan.KC;
    const uint32_t kc0 = plan.kc0;
    const uint32_t k_iters = plan.k_iters;
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    const uint16_t kc0_pairs = static_cast<uint16_t>(kc0 >> 6);
    const uint16_t rest_k_pairs = static_cast<uint16_t>((k_len - kc0) >> 6);
    const bool sb_pre = plan.preload_scales || plan.hybrid_sb_only;

#if CCE_MEGA_KDA_TU_ROLE != 1
    // Out-of-line fast path: Asymmetric Double-Buffered KC_B=512 + KC_A=256 (3-Slot A Ring) on WeightND B=32!
    if constexpr (WeightND && !HasZbaicSplit) {
        if (plan.asym_kc512) {
            aic_mxfp8_gemm_asym_to_l0c<WeightND, AIsNZ>(
                l0c_dst, a_gm_row_base, sa_gm_row_base, w_gm, sw_gm, plan,
                m_valid, m_pad, n0, n_valid, n_pad_tile, n_pad_total,
                k_start, k_len, k_full, wk_full, w_k_offset,
                c_init, wait_l0c_free, l0c_ev, a_l2_mode, w_l2_mode, preload_mode);
            return;
        }
    }
#endif

    // Compile-time specialized Single-Stream O_proj ZBAIC split parameters (ZERO overhead when HasZbaicSplit==false!)
    const uint32_t split_ki = HasZbaicSplit ? (zbaic_split_k / KC) : 0u;
    const uint32_t split_k_aligned = HasZbaicSplit ? (split_ki * KC) : 0u;
    const uint64_t sa0_split_bytes = HasZbaicSplit
        ? ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(split_k_aligned >> 5) + 511ull) & ~511ull)
        : 0ull;
    __cbuf__ e8m0* sa1_split_ptr = HasZbaicSplit
        ? reinterpret_cast<__cbuf__ e8m0*>(reinterpret_cast<__cbuf__ uint8_t*>(plan.sa0) + sa0_split_bytes)
        : plan.sa0;
    const uint16_t sa0_split_pairs = HasZbaicSplit ? static_cast<uint16_t>(split_k_aligned >> 6) : full_k_pairs;
    const uint16_t sa1_split_pairs = HasZbaicSplit ? static_cast<uint16_t>((k_len - split_k_aligned) >> 6) : full_k_pairs;

    // Prologue: prefetch k_iter = 0 (preload_mode: 0=none, 1=w0+sb0 preloaded, 2=full b0+sb0+sa0+a0 preloaded!)
    if (preload_mode == 2u) {
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    } else if (plan.preload_scales) {
        if (preload_mode == 0u) {
            aic_mxfp8_load_w_data_only<WeightND, true>(
                plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
            if (!has_sb_persist) {
                const uint32_t sw0_k = plan.split_sw ? kc0 : k_len;
                aic_mxfp8_load_scale_dn2nz(
                    plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, sw0_k, wk_full, w_l2_mode);
            }
        }
        if constexpr (HasZbaicSplit) {
            if (zbaic_wait_c0) {
                aic_wait_oproj_chunk_zbaic(0u);
            }
            aic_mxfp8_load_scale_dn2nz(
                plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, split_k_aligned, k_full, a_l2_mode);
        } else {
            aic_mxfp8_load_scale_dn2nz(
                plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, k_len, k_full, a_l2_mode);
        }
        aic_mxfp8_load_a_data_only<true, AIsNZ>(
            plan.a0, a_gm_row_base, m_valid, m_pad, k_start, kc0, k_full, a_l2_mode, eff_a_nz_str);
        if constexpr (WeightND && AIsNZ) {
            if (!plan.split_sw) {
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
            }
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    } else if (plan.hybrid_sb_only) {
        if (preload_mode == 0u) {
            aic_mxfp8_load_w_data_only<WeightND, true>(
                plan.b0, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
            aic_mxfp8_load_scale_dn2nz(
                plan.sb0, sw_gm, n0, n_valid, w_k_offset + k_start, k_len, wk_full, w_l2_mode);
        }
        aic_mxfp8_load_scale_dn2nz(
            plan.sa0, sa_gm_row_base, 0u, m_valid, k_start, kc0, k_full, a_l2_mode);
        aic_mxfp8_load_a_data_only<true, AIsNZ>(
            plan.a0, a_gm_row_base, m_valid, m_pad, k_start, kc0, k_full, a_l2_mode, eff_a_nz_str);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    } else {
        if (preload_mode == 0u) {
            aic_mxfp8_load_w_slot<WeightND>(
                plan.b0, plan.sb0, w_gm, sw_gm,
                n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
        }
        aic_mxfp8_load_a_slot<AIsNZ>(
            plan.a0, plan.sa0, a_gm_row_base, sa_gm_row_base,
            m_valid, m_pad, k_start, kc0, k_full, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    // Hoist L0C free wait ONCE before the K-loop (only gates PIPE_M; MTE2/MTE1 continue freely!)
    if (wait_l0c_free) {
        pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
    }

    const uint8_t ks_fracs_c = static_cast<uint8_t>(KS >> 5);
    const uint8_t ks_pairs_c = static_cast<uint8_t>(KS >> 6);
    const uint16_t ks_len_c  = static_cast<uint16_t>(KS);

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_rel  = ki * KC;
        const uint32_t k_off  = k_start + k_rel;
        const uint32_t rem_k  = k_len - k_rel;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            const uint32_t k_nxt   = k_off + KC;
            const uint32_t rem_nxt = k_len - (ki + 1u) * KC;
            const uint32_t kc_nxt  = (rem_nxt < KC) ? rem_nxt : KC;
            __cbuf__ fp8* a_nxt = (nxt_l1 == 0u) ? plan.a0 : plan.a1;
            __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? plan.b0 : plan.b1;
            if (plan.preload_scales) {
                if (ki == 0u && plan.split_sw) {
                    // Load remaining SW [kc0..k_len) overlapped with ki == 0 Cube/MTE1!
                    aic_mxfp8_load_w_data_only<WeightND, true>(
                        b_nxt, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                    aic_mxfp8_load_scale_dn2nz(
                        plan.sb1, sw_gm, n0, n_valid, w_k_offset + k_start + kc0, k_len - kc0, wk_full, w_l2_mode);
                    if constexpr (WeightND && AIsNZ) {
                        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                    }
                    // MUST set SetNzPara=true after sb1's dn2nz so A's nd2nz restores MTE2_NZ_PARA=m_pad on NZ!
                    aic_mxfp8_load_a_data_only<true, AIsNZ>(
                        a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                } else {
                    aic_mxfp8_load_w_data_only<WeightND, (!AIsNZ)>(
                        b_nxt, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                    if constexpr (HasZbaicSplit) {
                        if (ki + 1u == split_ki) {
                            // Overlap W_o(k_nxt) HBM fetch behind ZBAIC chunk-1 wait, then load SA1 + A_o!
                            aic_wait_oproj_chunk_zbaic(1u);
                            aic_mxfp8_load_scale_dn2nz(
                                sa1_split_ptr, sa_gm_row_base, 0u, m_valid,
                                k_start + split_k_aligned, k_len - split_k_aligned, k_full, a_l2_mode);
                            if constexpr (WeightND && AIsNZ) {
                                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                            }
                            aic_mxfp8_load_a_data_only<true, AIsNZ>(
                                a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                        } else {
                            aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                                a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                        }
                    } else {
                        aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                            a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode, eff_a_nz_str);
                    }
                }
            } else if (plan.hybrid_sb_only) {
                __cbuf__ e8m0* sa_nxt = (nxt_l1 == 0u) ? plan.sa0 : plan.sa1;
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    b_nxt, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                aic_mxfp8_load_scale_dn2nz(
                    sa_nxt, sa_gm_row_base, 0u, m_valid, k_nxt, kc_nxt, k_full, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
            } else {
                __cbuf__ e8m0* sa_nxt = (nxt_l1 == 0u) ? plan.sa0 : plan.sa1;
                __cbuf__ e8m0* sb_nxt = (nxt_l1 == 0u) ? plan.sb0 : plan.sb1;
                aic_mxfp8_load_w_slot<WeightND>(
                    b_nxt, sb_nxt, w_gm, sw_gm,
                    n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                aic_mxfp8_load_a_slot<AIsNZ>(
                    a_nxt, sa_nxt, a_gm_row_base, sa_gm_row_base,
                    m_valid, m_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8*  a_cur  = (cur_l1 == 0u) ? plan.a0 : plan.a1;
        __cbuf__ fp8*  b_cur  = (cur_l1 == 0u) ? plan.b0 : plan.b1;
        __cbuf__ e8m0* sa_cur = HasZbaicSplit
            ? ((ki >= split_ki) ? sa1_split_ptr : plan.sa0)
            : (plan.preload_scales ? plan.sa0 : ((cur_l1 == 0u) ? plan.sa0 : plan.sa1));
        __cbuf__ e8m0* sb_cur = has_sb_persist
            ? sb_persist
            : (sb_pre
                ? ((plan.split_sw && ki >= 1u) ? plan.sb1 : plan.sb0)
                : ((cur_l1 == 0u) ? plan.sb0 : plan.sb1));
        const uint16_t sc_a_stride = HasZbaicSplit
            ? ((ki >= split_ki) ? sa1_split_pairs : sa0_split_pairs)
            : (plan.preload_scales ? full_k_pairs : static_cast<uint16_t>(kc_cur >> 6));
        const uint16_t sc_b_stride = has_sb_persist
            ? sb_persist_stride
            : (sb_pre
                ? (plan.split_sw ? ((ki == 0u) ? kc0_pairs : rest_k_pairs) : full_k_pairs)
                : static_cast<uint16_t>(kc_cur >> 6));
        const uint16_t a_p0_base = HasZbaicSplit
            ? static_cast<uint16_t>((ki >= split_ki) ? ((k_rel - split_k_aligned) >> 6) : (k_rel >> 6))
            : (plan.preload_scales ? static_cast<uint16_t>(k_rel >> 6) : 0u);
        const uint16_t b_p0_base = has_sb_persist
            ? static_cast<uint16_t>(sb_persist_k_pair0 + (k_rel >> 6))
            : (sb_pre
                ? (plan.split_sw ? ((ki == 0u) ? 0u : static_cast<uint16_t>((k_rel - kc0) >> 6))
                                 : static_cast<uint16_t>(k_rel >> 6))
                : 0u);

        if constexpr (CCE_MEGA_KDA_TU_ROLE != 1) {
        if (kc_cur == 384u && KS == 128u) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 8u, static_cast<uint16_t>(a_p0_base + 4u),
                    static_cast<uint16_t>(b_p0_base + 4u), sc_a_stride, sc_b_stride);
            } else if ((l0_step & 1u) == 0u) {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 8u, static_cast<uint16_t>(a_p0_base + 4u),
                    static_cast<uint16_t>(b_p0_base + 4u), sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 8u, static_cast<uint16_t>(a_p0_base + 4u),
                    static_cast<uint16_t>(b_p0_base + 4u), sc_a_stride, sc_b_stride);
            }
            l0_step += 3u;
            if (ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }
            continue;
        } else if (kc_cur == 512u && KS == 128u && ((l0_step & 1u) == 0u)) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                128u, 4u, 2u, 8u, static_cast<uint16_t>(a_p0_base + 4u),
                static_cast<uint16_t>(b_p0_base + 4u), sc_a_stride, sc_b_stride);
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 12u, static_cast<uint16_t>(a_p0_base + 6u),
                    static_cast<uint16_t>(b_p0_base + 6u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 12u, static_cast<uint16_t>(a_p0_base + 6u),
                    static_cast<uint16_t>(b_p0_base + 6u), sc_a_stride, sc_b_stride);
            }
            l0_step += 4u;
#else
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                128u, 4u, 2u, 12u, static_cast<uint16_t>(a_p0_base + 6u),
                static_cast<uint16_t>(b_p0_base + 6u), sc_a_stride, sc_b_stride);
            l0_step += 4u;
            if (ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }
#endif
            continue;
        } else if (kc_cur == 256u && KS == 128u && ((l0_step & 1u) == 0u)) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
#if CCE_MEGA_KDA_TU_ROLE == 2
                if (ki + 2u < k_iters) {
                    aic_mxfp8_ks_step_fixed<1u, false, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride, cur_l1);
                } else {
                    aic_mxfp8_ks_step_fixed<1u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                }
#else
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
#endif
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
#if CCE_MEGA_KDA_TU_ROLE == 2
                if (ki + 2u < k_iters) {
                    aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride, cur_l1);
                } else {
                    aic_mxfp8_ks_step_fixed<1u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                }
#else
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
#endif
            }
            l0_step += 2u;
#if CCE_MEGA_KDA_TU_ROLE != 2
            if (ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }
#endif
            continue;
        }
#if CCE_MEGA_KDA_TU_ROLE != 1
        else if (WeightND && kc_cur == 256u && KS == 64u && ((l0_step & 1u) == 0u)) {
            // 4x-unrolled constant-slot fast path for KC=256, KS=64 with EarlyL1Free
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 2u, static_cast<uint16_t>(a_p0_base + 1u),
                    static_cast<uint16_t>(b_p0_base + 1u), sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 2u, static_cast<uint16_t>(a_p0_base + 1u),
                    static_cast<uint16_t>(b_p0_base + 1u), sc_a_stride, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                64u, 2u, 1u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 6u, static_cast<uint16_t>(a_p0_base + 3u),
                    static_cast<uint16_t>(b_p0_base + 3u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 6u, static_cast<uint16_t>(a_p0_base + 3u),
                    static_cast<uint16_t>(b_p0_base + 3u), sc_a_stride, sc_b_stride);
            }
            l0_step += 4u;
            continue;
        }
#endif
        }
#if CCE_MEGA_KDA_TU_ROLE == 1
        if (kc_cur == 512u && KS == 128u && ((l0_step & 1u) == 0u)) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                    static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                128u, 4u, 2u, 8u, static_cast<uint16_t>(a_p0_base + 4u),
                static_cast<uint16_t>(b_p0_base + 4u), sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 12u, static_cast<uint16_t>(a_p0_base + 6u),
                    static_cast<uint16_t>(b_p0_base + 6u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 12u, static_cast<uint16_t>(a_p0_base + 6u),
                    static_cast<uint16_t>(b_p0_base + 6u), sc_a_stride, sc_b_stride);
            }
            l0_step += 4u;
            continue;
        } else if (kc_cur == 256u && KS == 128u && ((l0_step & 1u) == 0u)) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                if (ki + 2u < k_iters) {
                    aic_mxfp8_ks_step_fixed<1u, false, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride, cur_l1);
                } else {
                    aic_mxfp8_ks_step_fixed<1u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                }
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    128u, 4u, 2u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                if (ki + 2u < k_iters) {
                    aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride, cur_l1);
                } else {
                    aic_mxfp8_ks_step_fixed<1u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        128u, 4u, 2u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                        static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
                }
            }
            l0_step += 2u;
            continue;
        } else if (WeightND && kc_cur == 256u && KS == 64u && ((l0_step & 1u) == 0u)) {
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 2u, static_cast<uint16_t>(a_p0_base + 1u),
                    static_cast<uint16_t>(b_p0_base + 1u), sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 2u, static_cast<uint16_t>(a_p0_base + 1u),
                    static_cast<uint16_t>(b_p0_base + 1u), sc_a_stride, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                64u, 2u, 1u, 4u, static_cast<uint16_t>(a_p0_base + 2u),
                static_cast<uint16_t>(b_p0_base + 2u), sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 6u, static_cast<uint16_t>(a_p0_base + 3u),
                    static_cast<uint16_t>(b_p0_base + 3u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    64u, 2u, 1u, 6u, static_cast<uint16_t>(a_p0_base + 3u),
                    static_cast<uint16_t>(b_p0_base + 3u), sc_a_stride, sc_b_stride);
            }
            l0_step += 4u;
            continue;
        }
#endif

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        const bool exact_ks = ((kc_cur & (KS - 1u)) == 0u);
        uint32_t ks_i = 0u;

        // Fast 2x-unrolled register-only path (0 stack loads, compile-time L0 slots 0/1, 0 inner branches!)
        // Handles BOTH even and odd ks_steps across consecutive ki without shrinking KC!
        if (exact_ks) {
            if (l0_step == 0u && ks_steps >= 2u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                }
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    ks_len_c, ks_fracs_c, ks_pairs_c,
                    ks_fracs_c, static_cast<uint16_t>(a_p0_base + ks_pairs_c),
                    static_cast<uint16_t>(b_p0_base + ks_pairs_c), sc_a_stride, sc_b_stride);
                ks_i = 2u;
                l0_step = 2u;
            } else if (l0_step >= 2u && ((l0_step & 1u) != 0u) && ks_steps >= 1u) {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                    ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride);
                ks_i = 1u;
                l0_step += 1u;
            }
            if (l0_step >= 2u && ((l0_step & 1u) == 0u)) {
                uint16_t f0 = static_cast<uint16_t>(ks_i * ks_fracs_c);
                uint16_t pa = static_cast<uint16_t>(a_p0_base + ks_i * ks_pairs_c);
                uint16_t pb = static_cast<uint16_t>(b_p0_base + ks_i * ks_pairs_c);
#if 1
                bool early_l1_done = false;
                for (; ks_i + 1u < ks_steps; ks_i += 2u) {
                    aic_mxfp8_ks_step_fixed<0u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    if ((ks_i + 2u == ks_steps) && (ki + 2u < k_iters)) {
                        aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                            l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                            ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride, cur_l1);
                        early_l1_done = true;
                    } else {
                        aic_mxfp8_ks_step_fixed<1u, true, false>(
                            l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                            ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    }
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    l0_step += 2u;
                }
                if (ks_i < ks_steps) {
                    if (ki + 2u < k_iters) {
                        aic_mxfp8_ks_step_fixed<0u, true, false, true>(
                            l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                            ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride, cur_l1);
                        early_l1_done = true;
                    } else {
                        aic_mxfp8_ks_step_fixed<0u, true, false>(
                            l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                            ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    }
                    ks_i += 1u;
                    l0_step += 1u;
                }
                if (early_l1_done) {
                    continue;
                }
#else
                for (; ks_i + 1u < ks_steps; ks_i += 2u) {
                    aic_mxfp8_ks_step_fixed<0u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    aic_mxfp8_ks_step_fixed<1u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    l0_step += 2u;
                }
                if (ks_i < ks_steps) {
                    aic_mxfp8_ks_step_fixed<0u, true, false>(
                        l0c_dst, a_cur, sa_cur, b_cur, sb_cur, m_pad, n_pad_tile, m_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride);
                    ks_i += 1u;
                    l0_step += 1u;
                }
#endif
            }
        }

        // Tail / non-aligned KS fallback (executes at most 0-1 times on aligned shapes!)
        for (; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off   = ks_i * KS;
            const uint32_t ks_len   = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint8_t  ks_fracs = static_cast<uint8_t>(ks_len >> 5);
            const uint16_t ks_f0    = static_cast<uint16_t>(ks_off >> 5);
            const uint16_t ks_p0_a  = static_cast<uint16_t>(a_p0_base + (ks_off >> 6));
            const uint16_t ks_p0_b  = static_cast<uint16_t>(b_p0_base + (ks_off >> 6));
            const uint8_t  ks_pairs = static_cast<uint8_t>(ks_len >> 6);
            const uint32_t cur_l0   = l0_step & 1u;
            const uint64_t l0a_off  = static_cast<uint64_t>(cur_l0) * CubeMem::L0A_SLOT_BYTES;
            const uint64_t l0b_off  = static_cast<uint64_t>(cur_l0) * CubeMem::L0B_SLOT_BYTES;
            __ca__ fp8* l0a_p = l0a_ptr<fp8>(l0a_off);
            __cb__ fp8* l0b_p = l0b_ptr<fp8>(l0b_off);

            if (l0_step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }
            asc_copy_l12l0a(
                l0a_p, a_cur, 0u, ks_f0, m_fracs, ks_fracs,
                static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
            asc_copy_l12l0a_mx(
                l0a_off >> 4, sa_cur, 0u, ks_p0_a, m_fracs, ks_pairs,
                sc_a_stride, static_cast<uint16_t>(ks_pairs));
            asc_copy_l12l0b(
                l0b_p, b_cur, 0u, ks_f0, n_fracs, ks_fracs,
                static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
            asc_copy_l12l0b_mx(
                l0b_off >> 4, sb_cur, 0u, ks_p0_b, n_fracs, ks_pairs,
                sc_b_stride, static_cast<uint16_t>(ks_pairs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            asc_mmad_mx(
                l0c_dst, l0a_p, l0b_p,
                static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_pad_tile),
                asc_unit_flag_mode::DISABLE, true, false, c_init && (l0_step == 0u));
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }
        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
}

// Weight-Stationary Dual-M MXFP8 GEMM (M_batch = 2, n_tile <= 256, KS = 128):
//   v6.2 Preload-Scales + 2x-Unrolled Constant-Slot Double-Buffered L0A(0+1)/L0B!
//   Loads W + ScaleW ONCE into L1 & L0B and multiplies TWO M-tiles (a0 -> l0c_dst0, a1 -> l0c_dst1).
//   Constraints: m0_pad <= 128, m1_pad <= 128, n_tile <= 256, k_len % 64 == 0, k_start % 64 == 0.
// Single-Call Full-M (incl. M=192!) 100% L1-Resident Weight Preload + GEMM for Epilogue:
//   Preloads ALL 100% of W_o(P_last) + SW_o(P_last) into L1 SRAM asynchronously while
//   waiting for AIV -> ZERO HBM weight reads in Epilogue (supports KC=512/256/128, KS=128)!
// =============================================================================
__aicore__ inline bool aic_mxfp8_can_l1b_resident(
    uint32_t m_pad,
    uint32_t n_pad_tile,
    uint32_t k_len
) {
    if (k_len == 0u || (k_len & 127u) != 0u || n_pad_tile == 0u || n_pad_tile > 256u || m_pad > 256u) return false;
    const uint64_t b_bytes  = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(n_pad_tile) + 511ull) & ~511ull);
    const uint64_t sb_bytes = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa_bytes = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t a2_bytes = 2ull * static_cast<uint64_t>(m_pad) * 128ull;
    return (b_bytes + sb_bytes + sa_bytes + a2_bytes) <= CubeMem::L1_CAPACITY;
}

template <bool AIsNZ = false>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_l1b_resident_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n_pad_tile,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    bool wait_l0c_free = false,
    uint32_t l0c_ev = 0u
) {
    if ASC_IS_AIC {
    const uint64_t b_bytes  = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(n_pad_tile) + 511ull) & ~511ull);
    const uint64_t sb_bytes = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa_bytes = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t fixed_l1 = b_bytes + sb_bytes + sa_bytes;
    const bool use_kc512 = ((k_len & 511u) == 0u) &&
        (fixed_l1 + 2ull * static_cast<uint64_t>(m_pad) * 512ull <= CubeMem::L1_CAPACITY);
    const bool use_kc256 = (!use_kc512) && ((k_len & 255u) == 0u) &&
        (fixed_l1 + 2ull * static_cast<uint64_t>(m_pad) * 256ull <= CubeMem::L1_CAPACITY);
    const uint32_t kc_cur = use_kc512 ? 512u : (use_kc256 ? 256u : 128u);
    const uint64_t a_slot = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(kc_cur);

    __cbuf__ fp8*  b_full  = l1_ptr<fp8>(0ull);
    __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(b_bytes);
    __cbuf__ e8m0* sa_full = l1_ptr<e8m0>(b_bytes + sb_bytes);
    __cbuf__ fp8*  a0      = l1_ptr<fp8>(fixed_l1);
    __cbuf__ fp8*  a1      = l1_ptr<fp8>(fixed_l1 + a_slot);

    const uint8_t  m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t  n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    const uint32_t sub_steps = kc_cur >> 7;  // 4, 2, or 1
    const uint32_t k_iters   = (k_len >> 7) / sub_steps;

    // Load SA (full k_len) + A0 (kc_cur cols); PIPE_MTE2 FIFO guarantees preloaded b_full & sb_full landed!
    aic_mxfp8_load_scale_dn2nz(sa_full, sa_gm_row_base, 0u, m_valid, k_start, k_len, k_full, a_l2_mode);
    aic_mxfp8_load_a_data_only<(!AIsNZ), AIsNZ>(a0, a_gm_row_base, m_valid, m_pad, k_start, kc_cur, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    if (wait_l0c_free) {
        pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur = ki & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt);
            __cbuf__ fp8* a_nxt = (nxt == 0u) ? a0 : a1;
            const uint32_t k_nxt = k_start + (ki + 1u) * kc_cur;
            aic_mxfp8_load_a_data_only<false, AIsNZ>(a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, kc_cur, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt);
        }
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur);
        __cbuf__ fp8* a_cur = (cur == 0u) ? a0 : a1;

        if (sub_steps >= 2u) {
            for (uint32_t j = 0u; j < sub_steps; j += 2u) {
                const uint32_t ks0 = ki * sub_steps + j;
                const uint32_t ks1 = ks0 + 1u;
                __cbuf__ fp8* b_s0 = b_full + static_cast<uint64_t>(ks0) * 128ull * static_cast<uint64_t>(n_pad_tile);
                __cbuf__ fp8* b_s1 = b_s0 + 128ull * static_cast<uint64_t>(n_pad_tile);
                __cbuf__ fp8* a_s0 = a_cur + static_cast<uint64_t>(j) * 128ull * static_cast<uint64_t>(m_pad);
                __cbuf__ fp8* a_s1 = a_s0 + 128ull * static_cast<uint64_t>(m_pad);
                const uint16_t p0 = static_cast<uint16_t>(ks0 << 1);
                const uint16_t p1 = static_cast<uint16_t>(ks1 << 1);
                if (l0_step == 0u) {
                    if (c_init) {
                        aic_mxfp8_ks_step_fixed<0u, false, true>(
                            l0c_dst, a_s0, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                            m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                    } else {
                        aic_mxfp8_ks_step_fixed<0u, false, false>(
                            l0c_dst, a_s0, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                            m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                    }
                    aic_mxfp8_ks_step_fixed<1u, false, false>(
                        l0c_dst, a_s1, sa_full, b_s1, sb_full, m_pad, n_pad_tile,
                        m_fracs, n_fracs, 128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, true, false>(
                        l0c_dst, a_s0, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                        m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                    aic_mxfp8_ks_step_fixed<1u, true, false>(
                        l0c_dst, a_s1, sa_full, b_s1, sb_full, m_pad, n_pad_tile,
                        m_fracs, n_fracs, 128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
                }
                l0_step += 2u;
            }
        } else {
            __cbuf__ fp8* b_s0 = b_full + static_cast<uint64_t>(ki) * 128ull * static_cast<uint64_t>(n_pad_tile);
            const uint16_t p0 = static_cast<uint16_t>(ki << 1);
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_ks_step_fixed<0u, false, true>(
                        l0c_dst, a_cur, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                        m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_ks_step_fixed<0u, false, false>(
                        l0c_dst, a_cur, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                        m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                }
            } else if (l0_step == 1u) {
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_cur, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
            } else if ((l0_step & 1u) == 0u) {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_cur, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_full, b_s0, sb_full, m_pad, n_pad_tile,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
            }
            l0_step += 1u;
        }
        if (ki + 2u < k_iters) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur);
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
}

#if CCE_MEGA_KDA_TU_ROLE == 2
// Continuous Multi-Group x 3-Tile M=128 L1-Resident W_o Ping-Pong GEMM (KC=512, k_len=1536, n_pad_tile<=224):
//   - Double-buffers SA[2] (12 KB) + A[2] (128 KB) alongside full L1-resident W_o (346.5 KB) = 486.5 KB <= 512 KB!
//   - Zero PIPE_MTE2/MTE1/M drain between M=128 tiles AND across consecutive groups (O0->O1 on B=128, O1->O2->O3 on B=256)!
//   - Issues group-boundary wait_fids[nxt_g] AFTER launching ki=2 MMAD+FixPipe so O_{g-1} compute is NEVER stalled!
#if MKDA_ENABLE_TP_GEN
template <asc_store_l2_cache_mode OutL2 = asc_store_l2_cache_mode::NOTALLOC_CLEAN, uint32_t TilesPerGroup = 3u, bool SubGrpO8 = false>
#elif MKDA_ENABLE_SEQ_GATHER
template <asc_store_l2_cache_mode OutL2 = asc_store_l2_cache_mode::NOTALLOC_CLEAN>
#endif
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_l1b_resident_groups_pp128(
    uint32_t num_groups,
    __gm__ bf16* const* out_g,
    __gm__ const fp8* const* a_g,
    __gm__ const uint8_t* const* sa_g,
    const uint32_t* wait_fids,
    uint32_t o_n0,
    uint32_t o_nt,
    uint32_t H_out,
    uint32_t k_len,
    asc_load_l2_cache_mode a_l2_mode
#if MKDA_ENABLE_TP
    , const uint32_t* pub_fids = nullptr
    , uint32_t tile_pub_mask = 0u
    , uint32_t mid_sync_tile = 0xFFFFFFFFu
    , uint32_t aic_blk = 0u
#if MKDA_T033_DIAG
    , __gm__ uint64_t* diag_tile_ts = nullptr
#endif
#if MKDA_ENABLE_TP_GEN
    , uint32_t global_sync_mask = 0u
#endif
#endif
) {
    if ASC_IS_AIC {
    if (num_groups == 0u) return;
    constexpr uint32_t M_TILE = 128u;
    constexpr uint32_t KC     = 512u;
    MKDA_ASSERT_VALID_ND_KC(KC);
    const uint32_t k_iters    = k_len >> 9;   // 3 for P=1536
#if MKDA_ENABLE_TP_GEN
    const uint32_t num_tiles  = num_groups * TilesPerGroup;
#else
    const uint32_t num_tiles  = num_groups * 3u;
#endif
    const uint32_t total_gi   = num_tiles * k_iters;
    const uint64_t b_bytes    = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(o_nt) + 511ull) & ~511ull);
    const uint64_t sb_bytes   = ((static_cast<uint64_t>(o_nt) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa_bytes   = ((static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    constexpr uint64_t A_SLOT = static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(KC);  // 64 KB

    __cbuf__ fp8*  b_full  = l1_ptr<fp8>(0ull);
    __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(b_bytes);
    __cbuf__ e8m0* sa0     = l1_ptr<e8m0>(b_bytes + sb_bytes);
    __cbuf__ e8m0* sa1     = l1_ptr<e8m0>(b_bytes + sb_bytes + sa_bytes);
    __cbuf__ fp8*  a0      = l1_ptr<fp8>(b_bytes + sb_bytes + 2ull * sa_bytes);
    __cbuf__ fp8*  a1      = l1_ptr<fp8>(b_bytes + sb_bytes + 2ull * sa_bytes + A_SLOT);
    __cc__ float* l0c_buf[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };

    const uint8_t  m_fracs      = static_cast<uint8_t>(M_TILE >> 4);
    const uint8_t  n_fracs      = static_cast<uint8_t>(o_nt >> 4);
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    const uint64_t a_tile_elems = static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(k_len);
    const uint64_t sa_tile_elems = static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(k_len >> 5);

    // Wait group 0 ready (overlaps with L1 W_o preload!) -> load SA(g0, t0) + A(g0, t0, ki=0)
    if (wait_fids != nullptr) {
        aic_wait_2aiv<PIPE_S>(wait_fids[0]);
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    }
    aic_mxfp8_load_scale_dn2nz(sa0, sa_g[0], 0u, M_TILE, 0u, k_len, k_len, a_l2_mode);
    aic_mxfp8_load_a_data_only<true, false>(a0, a_g[0], M_TILE, M_TILE, 0u, KC, k_len, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    bool l0c_busy0 = false;
    bool l0c_busy1 = false;
    uint32_t l0_step = 0u;
    uint32_t g_idx = 0u;
    uint32_t lt = 0u;
    uint32_t ti = 0u;
    uint32_t ki = 0u;
#if MKDA_ENABLE_TP_GEN
    int64_t mid_inter_id = 14;
#endif

    for (uint32_t gi = 0u; gi < total_gi; ++gi) {
        const uint32_t cur_a  = gi & 1u;
        const uint32_t nxt_a  = cur_a ^ 1u;
        const uint32_t cur_sa = ti & 1u;
        const bool has_next   = (gi + 1u < total_gi);
        const bool tile_end   = (ki + 1u == k_iters);
#if MKDA_ENABLE_TP_GEN
        const bool grp_cross  = has_next && tile_end && (lt == (TilesPerGroup - 1u));
#else
        const bool grp_cross  = has_next && tile_end && (lt == 2u);
#endif

        if (has_next && !grp_cross) {
            const uint32_t nxt_ki = tile_end ? 0u : (ki + 1u);
            const uint32_t nxt_lt = tile_end ? (lt + 1u) : lt;
            const uint32_t nxt_ti = tile_end ? (ti + 1u) : ti;
            if (gi >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_a);
            __cbuf__ fp8* a_nxt = (nxt_a == 0u) ? a0 : a1;
            if (nxt_ki == 0u) {
                const uint32_t nxt_sa = nxt_ti & 1u;
                if (nxt_ti >= 2u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + nxt_sa);
                __cbuf__ e8m0* sa_nxt = (nxt_sa == 0u) ? sa0 : sa1;
                aic_mxfp8_load_scale_dn2nz(
                    sa_nxt, sa_g[g_idx] + static_cast<uint64_t>(nxt_lt) * sa_tile_elems,
                    0u, M_TILE, 0u, k_len, k_len, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, false>(
                    a_nxt, a_g[g_idx] + static_cast<uint64_t>(nxt_lt) * a_tile_elems,
                    M_TILE, M_TILE, 0u, KC, k_len, a_l2_mode);
            } else {
                aic_mxfp8_load_a_data_only<false, false>(
                    a_nxt, a_g[g_idx] + static_cast<uint64_t>(nxt_lt) * a_tile_elems,
                    M_TILE, M_TILE, nxt_ki * KC, KC, k_len, a_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_a);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_a);
        __cbuf__ fp8*  a_cur  = (cur_a == 0u)  ? a0  : a1;
        __cbuf__ e8m0* sa_cur = (cur_sa == 0u) ? sa0 : sa1;
        const uint32_t l0c_slot = ti & 1u;
        __cc__ float*  l0c_dst  = l0c_buf[l0c_slot];
        if (ki == 0u) {
            if ((l0c_slot == 0u) ? l0c_busy0 : l0c_busy1) {
                pipe_wait<PIPE_FIX, PIPE_M>(l0c_slot);
            }
        }

        for (uint32_t j = 0u; j < 4u; j += 2u) {
            const uint32_t ks0 = (ki << 2) + j;
            const uint32_t ks1 = ks0 + 1u;
            __cbuf__ fp8* b_s0 = b_full + static_cast<uint64_t>(ks0) * 128ull * static_cast<uint64_t>(o_nt);
            __cbuf__ fp8* b_s1 = b_s0 + 128ull * static_cast<uint64_t>(o_nt);
            __cbuf__ fp8* a_s0 = a_cur + static_cast<uint64_t>(j) * 128ull * static_cast<uint64_t>(M_TILE);
            __cbuf__ fp8* a_s1 = a_s0 + 128ull * static_cast<uint64_t>(M_TILE);
            const uint16_t p0 = static_cast<uint16_t>(ks0 << 1);
            const uint16_t p1 = static_cast<uint16_t>(ks1 << 1);
            const bool init_first = (ki == 0u && j == 0u);
            if (l0_step == 0u) {
                aic_mxfp8_ks_step_fixed<0u, false, true>(
                    l0c_dst, a_s0, sa_cur, b_s0, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                aic_mxfp8_ks_step_fixed<1u, false, false>(
                    l0c_dst, a_s1, sa_cur, b_s1, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
            } else if (init_first) {
                aic_mxfp8_ks_step_fixed<0u, true, true>(
                    l0c_dst, a_s0, sa_cur, b_s0, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_s1, sa_cur, b_s1, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
            } else {
                aic_mxfp8_ks_step_fixed<0u, true, false>(
                    l0c_dst, a_s0, sa_cur, b_s0, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_s1, sa_cur, b_s1, sb_full, M_TILE, o_nt,
                    m_fracs, n_fracs, 128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
            }
            l0_step += 2u;
        }
        if (gi + 2u < total_gi) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_a);

        if (tile_end) {
            if (ti + 2u < num_tiles) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(2u + cur_sa);
            pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
            asc_copy_l0c2gm(
                out_g[g_idx] + static_cast<uint64_t>(lt) * static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(H_out) + o_n0,
                l0c_dst, static_cast<uint16_t>(o_nt), M_TILE,
                H_out, M_TILE,
#if MKDA_ENABLE_SEQ_GATHER
                OutL2,
#else
                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
#endif
                asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
                false, true, false, false);
            pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
            if (l0c_slot == 0u) l0c_busy0 = true; else l0c_busy1 = true;

#if MKDA_ENABLE_TP
            if (tile_pub_mask != 0u) {
                if (((tile_pub_mask >> ti) & 1u) != 0u && pub_fids != nullptr && pub_fids[ti] != 0xFFFFFFFFu) {
#if MKDA_ENABLE_TP_GEN
                    if (ti == mid_sync_tile || ((global_sync_mask >> ti) & 1u) != 0u) {
                        const int64_t use_inter = (global_sync_mask != 0u) ? mid_inter_id : 14;
                        if (global_sync_mask != 0u) {
                            mid_inter_id = (mid_inter_id == 14) ? 13 : 14;
                        }
                        pipe_barrier(PIPE_FIX);
                        asc_sync_inter_arrive(PIPE_FIX, use_inter);
                        asc_sync_inter_wait(PIPE_S, use_inter);
                        if constexpr (SubGrpO8) {
                            if (ti == 1u) {
                                if (aic_blk >= 24u && aic_blk < 28u) {
                                    aic_notify_2aiv<PIPE_S>(pub_fids[ti]);
                                }
                            } else if (ti == 3u) {
                                if (aic_blk >= 28u) {
                                    aic_notify_2aiv<PIPE_S>(pub_fids[ti]);
                                }
                            } else if (aic_blk < 4u) {
                                aic_notify_2aiv<PIPE_S>(pub_fids[ti]);
                            }
                        } else if (aic_blk < 4u) {
                            aic_notify_2aiv<PIPE_S>(pub_fids[ti]);
                        }
                    } else
#else
                    if (ti == mid_sync_tile) {
                        pipe_barrier(PIPE_FIX);
                        asc_sync_inter_arrive(PIPE_FIX, 14);
                        asc_sync_inter_wait(PIPE_S, 14);
                        if (aic_blk < 4u) {
                            aic_notify_2aiv<PIPE_S>(pub_fids[ti]);
                        }
                    } else
#endif
                    {
                        aic_notify_2aiv<PIPE_FIX>(pub_fids[ti]);
                    }
                }
            } else if (grp_cross && pub_fids != nullptr && pub_fids[g_idx] != 0xFFFFFFFFu) {
                // Signal AIV that group g_idx's 3 FIXPIPE stores are complete (ordered on PIPE_FIX, 0 AIC stall!)
                // Issued BEFORE waiting on wait_fids[nxt_g] to guarantee zero circular dependency with AIV!
                aic_notify_2aiv<PIPE_FIX>(pub_fids[g_idx]);
            }
#if MKDA_T033_DIAG
            if (diag_tile_ts != nullptr) {
                diag_tile_ts[ti] = static_cast<uint64_t>(get_sys_cnt());
            }
#endif
#endif
            if (grp_cross) {
                const uint32_t nxt_g  = g_idx + 1u;
                const uint32_t nxt_ti = ti + 1u;
                const uint32_t nxt_sa = nxt_ti & 1u;
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_a);
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(2u + nxt_sa);
#if MKDA_ENABLE_TP_GEN
                if constexpr (SubGrpO8) {
                    const uint32_t wf = wait_fids[nxt_g];
                    if (wf == 3u) {
                        if (aic_blk < 16u) {
                            aic_wait_2aiv<PIPE_S>(3u);
                        }
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                        asc_sync_inter_arrive(PIPE_MTE2, 12);
                        asc_sync_inter_wait(PIPE_S, 12);
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                    } else if (wf == 12u) {
                        if (aic_blk >= 16u && aic_blk < 24u) {
                            aic_wait_2aiv<PIPE_S>(12u);
                        }
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                        asc_sync_inter_arrive(PIPE_MTE2, 10);
                        asc_sync_inter_wait(PIPE_S, 10);
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                    } else if (wf != 0xFFFFFFFFu) {
                        aic_wait_2aiv<PIPE_S>(wf);
                        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                    }
                } else
#endif
                {
                    aic_wait_2aiv<PIPE_S>(wait_fids[nxt_g]);
                    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                __cbuf__ e8m0* sa_nxt = (nxt_sa == 0u) ? sa0 : sa1;
                __cbuf__ fp8*  a_nxt  = (nxt_a == 0u)  ? a0  : a1;
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_g[nxt_g], 0u, M_TILE, 0u, k_len, k_len, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, false>(a_nxt, a_g[nxt_g], M_TILE, M_TILE, 0u, KC, k_len, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_a);
                g_idx = nxt_g;
                lt = 0u;
            } else {
                lt += 1u;
            }
            ti += 1u;
            ki = 0u;
        } else {
            ki += 1u;
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    if (l0c_busy0) pipe_wait<PIPE_FIX, PIPE_M>(0u);
    if (l0c_busy1) pipe_wait<PIPE_FIX, PIPE_M>(1u);
    pipe_barrier(PIPE_FIX);
#if MKDA_ENABLE_TP
    if (tile_pub_mask == 0u && pub_fids != nullptr && pub_fids[num_groups - 1u] != 0xFFFFFFFFu) {
        aic_notify_2aiv<PIPE_FIX>(pub_fids[num_groups - 1u]);
    }
#endif
    }
}
#endif  // CCE_MEGA_KDA_TU_ROLE == 2


template <bool WeightND>
__aicore__ inline void aic_mxfp8_preload_streamo_w0(
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_full,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    asc_load_l2_cache_mode w_l2_mode
) {
    constexpr uint32_t KC = 512u;
    const uint64_t a_slot = static_cast<uint64_t>(m_pad) * KC;
    const uint64_t b_slot = static_cast<uint64_t>(n_pad_tile) * KC;
    const uint64_t sa_chunk_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_full >> 5) + 511ull) & ~511ull);
    __cbuf__ fp8*  b0  = l1_ptr<fp8>(2ull * a_slot);
    __cbuf__ e8m0* sb0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot + sa_chunk_cap));
    aic_mxfp8_load_w_data_only<WeightND, true>(
        b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total, w_k_offset, KC, w_k_full, w_l2_mode);
    aic_mxfp8_load_scale_dn2nz(
        sb0, sw_gm, n0, n_pad_tile, w_k_offset, k_full, w_k_full, w_l2_mode);
}

template <bool WeightND = false, bool AIsNZ = false>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_oproj_streamed_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_full,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    uint32_t chunk1_k,
    uint32_t chunk2_k,
    uint32_t chunk3_k,
    bool c0_wait_zbaic,
    bool use_zbaic_chunks,
    bool wait_before_mmad,
    bool tight_sync,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    bool w0_preloaded
) {
    if ASC_IS_AIC {
    constexpr uint32_t KC = 512u;
    constexpr uint16_t KS_LEN = 128u;
    constexpr uint8_t  KS_FRACS = 4u;
    constexpr uint8_t  KS_PAIRS = 2u;
    const uint16_t sc_b_stride = static_cast<uint16_t>(k_full >> 6);
    const uint32_t k_iters = k_full / KC;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);

    const uint64_t a_slot  = static_cast<uint64_t>(m_pad) * KC;
    const uint64_t b_slot  = static_cast<uint64_t>(n_pad_tile) * KC;
    const uint64_t sa_chunk_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_full >> 5) + 511ull) & ~511ull);
    __cbuf__ fp8*  a0  = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  a1  = l1_ptr<fp8>(a_slot);
    __cbuf__ fp8*  b0  = l1_ptr<fp8>(2ull * a_slot);
    __cbuf__ fp8*  b1  = l1_ptr<fp8>(2ull * a_slot + b_slot);
    __cbuf__ e8m0* sa0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot));
    __cbuf__ e8m0* sa1 = l1_ptr<e8m0>(2ull * (a_slot + b_slot) + sa_chunk_cap);
    __cbuf__ e8m0* sb0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot + sa_chunk_cap));

    const uint32_t c0_end_k = (chunk1_k < k_full) ? chunk1_k : k_full;
    const uint32_t c1_end_k = (chunk2_k < k_full) ? chunk2_k : k_full;
    const uint32_t c2_end_k = (chunk3_k < k_full) ? chunk3_k : k_full;

    if (!w0_preloaded) {
        aic_mxfp8_load_w_data_only<WeightND, true>(
            b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total, w_k_offset, KC, w_k_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb0, sw_gm, n0, n_pad_tile, w_k_offset, k_full, w_k_full, w_l2_mode);
    }
    if (c0_wait_zbaic) {
        // Overlap W_o(0) + SW_o(full) HBM fetch behind ZBAIC chunk-0 wait (0 inter-AIC barrier)!
        aic_wait_oproj_chunk_zbaic(0u);
    }
    aic_mxfp8_load_scale_dn2nz(sa0, sa_gm_row_base, 0u, m_valid, 0u, c0_end_k, k_full, a_l2_mode);
    if constexpr (WeightND && AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
    } else if constexpr (!AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }
    aic_mxfp8_load_a_data_only<false, AIsNZ>(
        a0, a_gm_row_base, m_valid, m_pad, 0u, KC, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    uint32_t cur_sa_slot = 0u;
    uint32_t cur_sa_k0   = 0u;
    uint16_t sc_a_stride = static_cast<uint16_t>(c0_end_k >> 6);

    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_cur  = ki * KC;
        const uint32_t k_nxt  = (ki + 1u) * KC;
        const bool has_nxt    = (ki + 1u < k_iters);
        const bool wait_c1    = has_nxt && (k_nxt == chunk1_k);
        const bool wait_c2    = has_nxt && (k_nxt == chunk2_k);
        const bool wait_c3    = has_nxt && (k_nxt == chunk3_k);
        const bool is_bnd     = wait_c1 || wait_c2 || wait_c3;

        __cbuf__ fp8* a_nxt = (nxt_l1 == 0u) ? a0 : a1;
        __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? b0 : b1;
        __cbuf__ e8m0* sa_cur = (cur_sa_slot == 0u) ? sa0 : sa1;
        __cbuf__ e8m0* sa_nxt = (cur_sa_slot == 0u) ? sa1 : sa0;

        if (has_nxt) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            if ((wait_c2 && (k_cur == chunk1_k)) || (wait_c3 && (k_cur == chunk2_k))) {
                pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
            }
            aic_mxfp8_load_w_data_only<WeightND, (WeightND && !AIsNZ)>(
                b_nxt, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
                w_k_offset + k_nxt, KC, w_k_full, w_l2_mode);
            if (!is_bnd) {
                aic_mxfp8_load_a_data_only<(WeightND && !AIsNZ), AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, KC, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            } else if (wait_before_mmad) {
                const uint32_t cid = wait_c1 ? 1u : (wait_c2 ? 2u : 3u);
                const uint32_t nxt_sa_len = wait_c1 ? (c1_end_k - k_nxt) : (wait_c2 ? (c2_end_k - k_nxt) : (k_full - k_nxt));
                if (use_zbaic_chunks) {
                    aic_wait_oproj_chunk_zbaic(cid);
                } else {
                    aic_wait_oproj_chunk_from_aiv(cid, tight_sync);
                    if (tight_sync) pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_nxt, nxt_sa_len, k_full, a_l2_mode);
                if constexpr (WeightND && AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                } else if constexpr (!AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
                }
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, KC, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            }
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8* a_cur = (cur_l1 == 0u) ? a0 : a1;
        __cbuf__ fp8* b_cur = (cur_l1 == 0u) ? b0 : b1;
        const uint16_t a_p0 = static_cast<uint16_t>((k_cur - cur_sa_k0) >> 6);
        const uint16_t b_p0 = static_cast<uint16_t>(ki * 8u);

#if CCE_MEGA_KDA_TU_ROLE == 1
        if (ki == 0u) {
            aic_mxfp8_ks_step_fixed<0u, false, true>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, false, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, 2u, 2u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, 4u, 4u, sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, sc_a_stride, sc_b_stride);
            }
        } else {
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, a_p0, b_p0, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, static_cast<uint16_t>(a_p0 + 2u),
                static_cast<uint16_t>(b_p0 + 2u), sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, static_cast<uint16_t>(a_p0 + 4u),
                static_cast<uint16_t>(b_p0 + 4u), sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, static_cast<uint16_t>(a_p0 + 6u),
                    static_cast<uint16_t>(b_p0 + 6u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, static_cast<uint16_t>(a_p0 + 6u),
                    static_cast<uint16_t>(b_p0 + 6u), sc_a_stride, sc_b_stride);
            }
        }
#else
        if (ki == 0u) {
            aic_mxfp8_ks_step_fixed<0u, false, true>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, false, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, 2u, 2u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, 4u, 4u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, sc_a_stride, sc_b_stride);
        } else {
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, a_p0, b_p0, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, static_cast<uint16_t>(a_p0 + 2u),
                static_cast<uint16_t>(b_p0 + 2u), sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, static_cast<uint16_t>(a_p0 + 4u),
                static_cast<uint16_t>(b_p0 + 4u), sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 12u, static_cast<uint16_t>(a_p0 + 6u),
                static_cast<uint16_t>(b_p0 + 6u), sc_a_stride, sc_b_stride);
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
#endif

        if (is_bnd) {
            const uint32_t nxt_sa_len = wait_c1 ? (c1_end_k - k_nxt) : (wait_c2 ? (c2_end_k - k_nxt) : (k_full - k_nxt));
            if (!wait_before_mmad) {
                const uint32_t cid = wait_c1 ? 1u : (wait_c2 ? 2u : 3u);
                if (use_zbaic_chunks) {
                    aic_wait_oproj_chunk_zbaic(cid);
                } else {
                    aic_wait_oproj_chunk_from_aiv(cid, tight_sync);
                    if (tight_sync) pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_nxt, nxt_sa_len, k_full, a_l2_mode);
                if constexpr (WeightND && AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                } else if constexpr (!AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
                }
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, KC, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            }
            cur_sa_slot ^= 1u;
            cur_sa_k0   = k_nxt;
            sc_a_stride = static_cast<uint16_t>(nxt_sa_len >> 6);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
}

// Single-Stream Continuous M=192 O_proj (KC=512, KS=128, persistent sb_full=84KB + 3KB ping-pong SA):
//   L1 budget @ M=192, n_pad_tile=224, k_len<=12288:
//     2*(192*512 + 224*512 + 3072) + 86016 = 518,144 B <= 524,288 B (512 KB)!
//   Supports 1..4 chunks (k_start..k_start+k_len, all 512-aligned!), c_init=true/false,
//   and zero-stall CwyS3TailPreload (preloads W_o(k_nxt) BEFORE chunk wait, overlapping PIPE_S wait
//   with cur_l1 MTE1+MAC and b_nxt MTE2!).
template <bool WeightND = false, bool AIsNZ = false, bool ChunkWaitZbaic = true>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_oproj_stream_m192_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    const uint32_t o_k_end[4],
    const uint32_t o_cid[4],
    uint32_t num_chunks,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u,
    uint32_t w_k_offset = 0u
) {
    if ASC_IS_AIC {
    constexpr uint32_t KC = 512u;
    constexpr uint16_t KS_LEN = 128u;
    constexpr uint8_t  KS_FRACS = 4u;
    constexpr uint8_t  KS_PAIRS = 2u;
    constexpr uint16_t SC_A_STRIDE = 8u;  // KC / 64 = 512 / 64
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    const uint16_t sc_b_stride = static_cast<uint16_t>(k_len >> 6);
    const uint32_t k_iters = k_len / KC;
    if (k_iters == 0u || num_chunks == 0u) return;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);

    const uint64_t a_slot  = static_cast<uint64_t>(m_pad) * KC;
    const uint64_t b_slot  = static_cast<uint64_t>(n_pad_tile) * KC;
    const uint64_t sa_slot = ((static_cast<uint64_t>(m_pad) * 16ull + 511ull) & ~511ull);
    __cbuf__ fp8*  a0  = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  a1  = l1_ptr<fp8>(a_slot);
    __cbuf__ fp8*  b0  = l1_ptr<fp8>(2ull * a_slot);
    __cbuf__ fp8*  b1  = l1_ptr<fp8>(2ull * a_slot + b_slot);
    __cbuf__ e8m0* sa0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot));
    __cbuf__ e8m0* sa1 = l1_ptr<e8m0>(2ull * (a_slot + b_slot) + sa_slot);
    __cbuf__ e8m0* sb0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot + sa_slot));

    // Prologue: preload full persistent SB [k_start..k_start+k_len) + W0 BEFORE waiting for chunk 0!
    aic_mxfp8_load_w_data_only<WeightND, true>(
        b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total, w_k_offset + k_start, KC, wk_full, w_l2_mode);
    aic_mxfp8_load_scale_dn2nz(
        sb0, sw_gm, n0, n_pad_tile, w_k_offset + k_start, k_len, wk_full, w_l2_mode);
    if constexpr (ChunkWaitZbaic) {
        aic_wait_oproj_chunk_zbaic(o_cid[0]);
    } else {
        aic_wait_oproj_chunk_from_aiv(o_cid[0], true);
    }
    aic_mxfp8_load_scale_dn2nz(sa0, sa_gm_row_base, 0u, m_valid, k_start, KC, k_full, a_l2_mode);
    aic_mxfp8_load_a_data_only<true, AIsNZ>(a0, a_gm_row_base, m_valid, m_pad, k_start, KC, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    uint32_t pref_c = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_nxt  = k_start + (ki + 1u) * KC;
        const bool has_nxt    = (ki + 1u < k_iters);
        const bool cross_c    = has_nxt && (pref_c + 1u < num_chunks) && (k_nxt >= o_k_end[pref_c]);

        __cbuf__ fp8*  a_nxt  = (nxt_l1 == 0u) ? a0  : a1;
        __cbuf__ fp8*  b_nxt  = (nxt_l1 == 0u) ? b0  : b1;
        __cbuf__ e8m0* sa_nxt = (nxt_l1 == 0u) ? sa0 : sa1;

        if (has_nxt) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            aic_mxfp8_load_w_data_only<WeightND, true>(
                b_nxt, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
                w_k_offset + k_nxt, KC, wk_full, w_l2_mode);
            if (!cross_c) {
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_nxt, KC, k_full, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, AIsNZ>(a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, KC, k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            }
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8*  a_cur  = (cur_l1 == 0u) ? a0  : a1;
        __cbuf__ fp8*  b_cur  = (cur_l1 == 0u) ? b0  : b1;
        __cbuf__ e8m0* sa_cur = (cur_l1 == 0u) ? sa0 : sa1;
        const uint16_t b_p0   = static_cast<uint16_t>(ki * 8u);

        if (ki == 0u) {
            if (c_init) {
                aic_mxfp8_ks_step_fixed<0u, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, SC_A_STRIDE, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, SC_A_STRIDE, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<1u, false, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, 2u, 2u, SC_A_STRIDE, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, 4u, 4u, SC_A_STRIDE, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, SC_A_STRIDE, sc_b_stride);
        } else {
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, b_p0, SC_A_STRIDE, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, 2u, static_cast<uint16_t>(b_p0 + 2u), SC_A_STRIDE, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, 4u, static_cast<uint16_t>(b_p0 + 4u), SC_A_STRIDE, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, static_cast<uint16_t>(b_p0 + 6u), SC_A_STRIDE, sc_b_stride);
        }

        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }

        if (cross_c) {
            // Overlap chunk wait on PIPE_S with cur_l1 MTE1+MAC and b_nxt MTE2!
            pref_c += 1u;
            if constexpr (ChunkWaitZbaic) {
                aic_wait_oproj_chunk_zbaic(o_cid[pref_c]);
            } else {
                aic_wait_oproj_chunk_from_aiv(o_cid[pref_c], true);
            }
            aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_nxt, KC, k_full, a_l2_mode);
            aic_mxfp8_load_a_data_only<true, AIsNZ>(a_nxt, a_gm_row_base, m_valid, m_pad, k_nxt, KC, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
}

template <uint32_t L0Slot, bool WaitM, bool InitC>
__aicore__ inline void aic_mxfp8_dual_m_ks_step_fixed(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __cbuf__ fp8* a0_cur,
    __cbuf__ e8m0* sa0_cur,
    __cbuf__ fp8* a1_cur,
    __cbuf__ e8m0* sa1_cur,
    __cbuf__ fp8* b_cur,
    __cbuf__ e8m0* sb_cur,
    uint32_t m0_pad,
    uint32_t m1_pad,
    uint32_t n_tile,
    uint8_t m0_fracs,
    uint8_t m1_fracs,
    uint8_t n_fracs,
    uint16_t ks_len,
    uint8_t ks_fracs,
    uint8_t ks_pairs,
    uint16_t ks_f0,
    uint16_t ks_p0_a,
    uint16_t ks_p0_b,
    uint16_t sc_a_stride,
    uint16_t sc_b_stride,
    uint16_t m1_start_pos = 0u,
    int16_t a0_src_stride = 0,
    int16_t a1_src_stride = 0
) {
    constexpr uint64_t L0A0_OFF = static_cast<uint64_t>(L0Slot) * CubeMem::L0A_SLOT_BYTES;
    constexpr uint64_t L0A1_OFF = L0A0_OFF + 16384ull;
    constexpr uint64_t L0B_OFF  = static_cast<uint64_t>(L0Slot) * CubeMem::L0B_SLOT_BYTES;
    __ca__ fp8* l0a0_p = l0a_ptr<fp8>(L0A0_OFF);
    __ca__ fp8* l0a1_p = l0a_ptr<fp8>(L0A1_OFF);
    __cb__ fp8* l0b_p  = l0b_ptr<fp8>(L0B_OFF);
    const int16_t st0 = (a0_src_stride > 0) ? a0_src_stride : static_cast<int16_t>(m0_fracs);
    const int16_t st1 = (a1_src_stride > 0) ? a1_src_stride : static_cast<int16_t>(m1_fracs);

    if constexpr (WaitM) {
        pipe_wait<PIPE_M, PIPE_MTE1>(L0Slot);
    }
    asc_copy_l12l0b(
        l0b_p, b_cur, 0u, ks_f0, n_fracs, ks_fracs,
        static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
    asc_copy_l12l0b_mx(
        L0B_OFF >> 4, sb_cur, 0u, ks_p0_b, n_fracs, ks_pairs,
        sc_b_stride, static_cast<uint16_t>(ks_pairs));
    asc_copy_l12l0a(
        l0a0_p, a0_cur, 0u, ks_f0, m0_fracs, ks_fracs,
        st0, static_cast<uint16_t>(m0_fracs));
    asc_copy_l12l0a_mx(
        L0A0_OFF >> 4, sa0_cur, 0u, ks_p0_a, m0_fracs, ks_pairs,
        sc_a_stride, static_cast<uint16_t>(ks_pairs));
    asc_copy_l12l0a(
        l0a1_p, a1_cur, m1_start_pos, ks_f0, m1_fracs, ks_fracs,
        st1, static_cast<uint16_t>(m1_fracs));
    asc_copy_l12l0a_mx(
        L0A1_OFF >> 4, sa1_cur, m1_start_pos, ks_p0_a, m1_fracs, ks_pairs,
        sc_a_stride, static_cast<uint16_t>(ks_pairs));
    pipe_arrive<PIPE_MTE1, PIPE_M>(L0Slot);

    pipe_wait<PIPE_MTE1, PIPE_M>(L0Slot);
    asc_mmad_mx(
        l0c_dst0, l0a0_p, l0b_p,
        static_cast<uint16_t>(m0_pad), ks_len, static_cast<uint16_t>(n_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    asc_mmad_mx(
        l0c_dst1, l0a1_p, l0b_p,
        static_cast<uint16_t>(m1_pad), ks_len, static_cast<uint16_t>(n_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    pipe_arrive<PIPE_M, PIPE_MTE1>(L0Slot);
}

#if CCE_MEGA_KDA_TU_ROLE == 2
// =============================================================================
// Wave-D1 Dual-M (192+192, nt<=160, KC_B=512, KC_A=256, KS=128) MXFP8 GEMM:
//   - Cuts W_qkv read traffic in half (4x -> 2x = 68.2 MB on B=128 S=6 -> -13..-18 us Q0 on a3/a6!)
//   - Eliminates KS=64 & ND KC=256 (14 exact 512-col iters, 0 K-tail!)
//   - L0A[0] (24 KB) = m0, L0A[1] (24 KB) = m1, L0B[0/1] (20 KB) = ping-pong B
//   - L1 = 2*80KB(B512) + 2*96KB(A256 merged 384) + 35KB(SB) + 84KB(SA) = 471 KB <= 512 KB!
// =============================================================================
template <uint32_t BSlot, bool WaitPrev, bool WaitB, bool InitC>
__aicore__ inline void aic_mxfp8_dual_m192_ks_step(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __cbuf__ fp8* a_cur,
    __cbuf__ e8m0* sa_cur,
    __cbuf__ fp8* b_cur,
    __cbuf__ e8m0* sb_cur,
    uint32_t m0_pad,
    uint32_t m1_pad,
    uint32_t n_tile,
    uint8_t m0_fracs,
    uint8_t m1_fracs,
    uint8_t n_fracs,
    uint16_t ks_f0_a,
    uint16_t ks_f0_b,
    uint16_t ks_p0,
    uint16_t sc_stride
) {
    constexpr uint64_t L0A0_OFF = 0ull;
    constexpr uint64_t L0A1_OFF = CubeMem::L0A_SLOT_BYTES;
    constexpr uint64_t L0B_OFF  = static_cast<uint64_t>(BSlot) * CubeMem::L0B_SLOT_BYTES;
    __ca__ fp8* l0a0_p = l0a_ptr<fp8>(L0A0_OFF);
    __ca__ fp8* l0a1_p = l0a_ptr<fp8>(L0A1_OFF);
    __cb__ fp8* l0b_p  = l0b_ptr<fp8>(L0B_OFF);
    const int16_t a_st = static_cast<int16_t>(m0_fracs + m1_fracs);

    if constexpr (WaitPrev) {
        pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
    if constexpr (WaitB) {
        pipe_wait<PIPE_M, PIPE_MTE1>(2u + BSlot);
    }
    asc_copy_l12l0b(
        l0b_p, b_cur, 0u, ks_f0_b, n_fracs, 4u,
        static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
    asc_copy_l12l0b_mx(
        L0B_OFF >> 4, sb_cur, 0u, ks_p0, n_fracs, 2u,
        sc_stride, 2u);
    asc_copy_l12l0a(
        l0a0_p, a_cur, 0u, ks_f0_a, m0_fracs, 4u,
        a_st, static_cast<uint16_t>(m0_fracs));
    asc_copy_l12l0a_mx(
        L0A0_OFF >> 4, sa_cur, 0u, ks_p0, m0_fracs, 2u,
        sc_stride, 2u);
    pipe_arrive<PIPE_MTE1, PIPE_M>(0u);

    if constexpr (WaitPrev) {
        pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    }
    asc_copy_l12l0a(
        l0a1_p, a_cur, static_cast<uint16_t>(m0_fracs), ks_f0_a, m1_fracs, 4u,
        a_st, static_cast<uint16_t>(m1_fracs));
    asc_copy_l12l0a_mx(
        L0A1_OFF >> 4, sa_cur, static_cast<uint16_t>(m0_fracs), ks_p0, m1_fracs, 2u,
        sc_stride, 2u);
    pipe_arrive<PIPE_MTE1, PIPE_M>(1u);

    pipe_wait<PIPE_MTE1, PIPE_M>(0u);
    asc_mmad_mx(
        l0c_dst0, l0a0_p, l0b_p,
        static_cast<uint16_t>(m0_pad), 128u, static_cast<uint16_t>(n_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    pipe_arrive<PIPE_M, PIPE_MTE1>(0u);

    pipe_wait<PIPE_MTE1, PIPE_M>(1u);
    asc_mmad_mx(
        l0c_dst1, l0a1_p, l0b_p,
        static_cast<uint16_t>(m1_pad), 128u, static_cast<uint16_t>(n_tile),
        asc_unit_flag_mode::DISABLE, true, false, InitC);
    pipe_arrive<PIPE_M, PIPE_MTE1>(1u);
    pipe_arrive<PIPE_M, PIPE_MTE1>(2u + BSlot);
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_dual_m192_asym512_to_l0c(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m0_pad,
    uint32_t m1_pad,
    uint32_t n0,
    uint32_t n_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    bool wait_l0c_free = false,
    uint32_t l0c_ev = 0u
#if MKDA_ENABLE_TP
    , bool w0_sb_preloaded = false
    , uint32_t k_wait_iter = 0u
    , uint32_t k_wait_fid = 7u
#endif
) {
    if ASC_IS_AIC {
    MKDA_ASSERT_VALID_ND_KC(512u);
    MKDA_ASSERT_VALID_ND_KC(256u);
    const uint32_t m_tot = m0_pad + m1_pad;
    const uint8_t m0_fracs = static_cast<uint8_t>(m0_pad >> 4);
    const uint8_t m1_fracs = static_cast<uint8_t>(m1_pad >> 4);
    const uint8_t n_fracs  = static_cast<uint8_t>(n_tile >> 4);
    const uint32_t k_iters = k_len >> 9;
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);

    const uint64_t b512 = static_cast<uint64_t>(n_tile) * 512ull;
    const uint64_t a256 = static_cast<uint64_t>(m_tot) * 256ull;
    const uint64_t sb_bytes = ((static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    __cbuf__ fp8*  b0_l1 = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  b1_l1 = l1_ptr<fp8>(b512);
    __cbuf__ fp8*  a0_l1 = l1_ptr<fp8>(2ull * b512);
    __cbuf__ fp8*  a1_l1 = l1_ptr<fp8>(2ull * b512 + a256);
    __cbuf__ e8m0* sb_l1 = l1_ptr<e8m0>(2ull * b512 + 2ull * a256);
    __cbuf__ e8m0* sa_l1 = l1_ptr<e8m0>(2ull * b512 + 2ull * a256 + sb_bytes);

#if MKDA_ENABLE_TP
    if (w0_sb_preloaded) {
        pipe_barrier(PIPE_MTE2);
    } else {
        aic_mxfp8_load_w_data_only<WeightND, true>(
            b0_l1, w_gm, n0, n_tile, n_tile, n_pad_total, k_start, 512u, k_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb_l1, sw_gm, n0, n_tile, k_start, k_len, k_full, w_l2_mode);
    }
#else
    aic_mxfp8_load_w_data_only<WeightND, true>(
        b0_l1, w_gm, n0, n_tile, n_tile, n_pad_total, k_start, 512u, k_full, w_l2_mode);
    aic_mxfp8_load_scale_dn2nz(
        sb_l1, sw_gm, n0, n_tile, k_start, k_len, k_full, w_l2_mode);
#endif
    aic_mxfp8_load_scale_dn2nz(
        sa_l1, sa_gm_row_base, 0u, m_tot, k_start, k_len, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    aic_mxfp8_load_a_data_only<true, false>(
        a0_l1, a_gm_row_base, m_tot, m_tot, k_start, 256u, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
    aic_mxfp8_load_a_data_only<false, false>(
        a1_l1, a_gm_row_base, m_tot, m_tot, k_start + 256u, 256u, k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
    if (wait_l0c_free) {
        pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
    }

    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_b = ki & 1u;
        const uint32_t nxt_b = cur_b ^ 1u;
        const uint32_t k_rel = ki * 512u;
        const uint32_t k_off = k_start + k_rel;
        const uint16_t p0_base = static_cast<uint16_t>(k_rel >> 6);
        __cbuf__ fp8* b_cur = (cur_b == 0u) ? b0_l1 : b1_l1;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_b);
            __cbuf__ fp8* b_nxt = (nxt_b == 0u) ? b0_l1 : b1_l1;
            aic_mxfp8_load_w_data_only<WeightND, true>(
                b_nxt, w_gm, n0, n_tile, n_tile, n_pad_total, k_off + 512u, 512u, k_full, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_b);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_b);
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(2u);
        if (ki == 0u) {
            if (c_init) {
                aic_mxfp8_dual_m192_ks_step<0u, false, false, true>(
                    l0c_dst0, l0c_dst1, a0_l1, sa_l1, b_cur, sb_l1,
                    m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                    0u, 0u, p0_base, full_k_pairs);
            } else {
                aic_mxfp8_dual_m192_ks_step<0u, false, false, false>(
                    l0c_dst0, l0c_dst1, a0_l1, sa_l1, b_cur, sb_l1,
                    m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                    0u, 0u, p0_base, full_k_pairs);
            }
            aic_mxfp8_dual_m192_ks_step<1u, true, false, false>(
                l0c_dst0, l0c_dst1, a0_l1, sa_l1, b_cur, sb_l1,
                m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                4u, 4u, static_cast<uint16_t>(p0_base + 2u), full_k_pairs);
        } else {
            aic_mxfp8_dual_m192_ks_step<0u, true, true, false>(
                l0c_dst0, l0c_dst1, a0_l1, sa_l1, b_cur, sb_l1,
                m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                0u, 0u, p0_base, full_k_pairs);
            aic_mxfp8_dual_m192_ks_step<1u, true, true, false>(
                l0c_dst0, l0c_dst1, a0_l1, sa_l1, b_cur, sb_l1,
                m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                4u, 4u, static_cast<uint16_t>(p0_base + 2u), full_k_pairs);
        }
        if (ki + 1u < k_iters) {
#if MKDA_ENABLE_TP
            if (k_wait_iter != 0u && (ki + 1u == k_wait_iter)) {
                aic_wait_2aiv<PIPE_S>(k_wait_fid);
                pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            }
#endif
            pipe_sync<PIPE_MTE1, PIPE_MTE2>(2u);
            aic_mxfp8_load_a_data_only<WeightND, false>(
                a0_l1, a_gm_row_base, m_tot, m_tot, k_off + 512u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(2u);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(3u);
        aic_mxfp8_dual_m192_ks_step<0u, true, true, false>(
            l0c_dst0, l0c_dst1, a1_l1, sa_l1, b_cur, sb_l1,
            m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
            0u, 8u, static_cast<uint16_t>(p0_base + 4u), full_k_pairs);
        aic_mxfp8_dual_m192_ks_step<1u, true, true, false>(
            l0c_dst0, l0c_dst1, a1_l1, sa_l1, b_cur, sb_l1,
            m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
            4u, 12u, static_cast<uint16_t>(p0_base + 6u), full_k_pairs);
        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_b);
        }
        if (ki + 1u < k_iters) {
            pipe_sync<PIPE_MTE1, PIPE_MTE2>(3u);
            aic_mxfp8_load_a_data_only<false, false>(
                a1_l1, a_gm_row_base, m_tot, m_tot, k_off + 768u, 256u, k_full, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(3u);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(2u);
    pipe_wait<PIPE_M, PIPE_MTE1>(3u);
    }
}
#endif  // CCE_MEGA_KDA_TU_ROLE == 2

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_dual_m_to_l0c(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __gm__ const fp8* a0_gm_row_base,
    __gm__ const uint8_t* sa0_gm_row_base,
    __gm__ const fp8* a1_gm_row_base,
    __gm__ const uint8_t* sa1_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t n0,
    uint32_t n_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    bool wait_l0c_free,
    uint32_t l0c_ev,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t w_k_full = 0u,
    uint32_t w_k_offset = 0u,
    uint32_t n_valid_override = 0u,
    bool a0_nz = false,
    bool a1_nz = false,
    uint32_t gemm_opts = 0u,
    uint64_t* gemm_prof = nullptr
) {
    if ASC_IS_AIC {
    if (gemm_prof != nullptr) { pipe_barrier(PIPE_ALL); gemm_prof[0] = static_cast<uint64_t>(get_sys_cnt()); }
    const uint32_t wk_full = (w_k_full != 0u) ? w_k_full : k_full;
    const uint32_t n_valid = (n_valid_override != 0u) ? n_valid_override : n_tile;
    constexpr uint32_t KS = 128u;
    const uint8_t m0_fracs = static_cast<uint8_t>(m0_pad >> 4);
    const uint8_t m1_fracs = static_cast<uint8_t>(m1_pad >> 4);
    const uint8_t n_fracs  = static_cast<uint8_t>(n_tile >> 4);
    const bool same_m_pad  = (m0_pad == m1_pad);
    const bool force_no_preload  = (gemm_opts & 1u) != 0u;
    const bool force_no_split_sw = (gemm_opts & 2u) != 0u;
    const bool use_merged_a =
        ((gemm_opts & 4u) != 0u) && (!a0_nz) && (!a1_nz) &&
        (m0_valid == m0_pad) && (m1_valid == m1_pad) &&
        (a1_gm_row_base == a0_gm_row_base + static_cast<uint64_t>(m0_valid) * k_full) &&
        (sa1_gm_row_base == sa0_gm_row_base + static_cast<uint64_t>(m0_valid) * (k_full >> 5));
    const uint32_t m_tot_pad = m0_pad + m1_pad;
    const uint16_t m1_start_pos = use_merged_a ? static_cast<uint16_t>(m0_fracs) : 0u;
    const int16_t  a0_src_st    = static_cast<int16_t>(use_merged_a ? (m0_fracs + m1_fracs) : m0_fracs);
    const int16_t  a1_src_st    = static_cast<int16_t>(use_merged_a ? (m0_fracs + m1_fracs) : m1_fracs);

    // Dynamic Preload-Scales + Optional Hybrid KC=512 (SB preloaded, SA per-iter) L1 Plan:
    const uint64_t sb_exact = ((static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sb_full  = force_no_split_sw ? sb_exact : (sb_exact + 512ull);
    const uint64_t sa0_full = ((static_cast<uint64_t>(m0_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa1_full = ((static_cast<uint64_t>(m1_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa_tot_full = use_merged_a
        ? ((static_cast<uint64_t>(m_tot_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull)
        : (sa0_full + sa1_full);
    const uint64_t tot_sc_budget = sb_full + (force_no_split_sw ? 0ull : 1536ull) + sa_tot_full;
    const uint64_t row_sum  = static_cast<uint64_t>(n_tile + m_tot_pad);

    const uint64_t sa_hyb_slot = use_merged_a
        ? ((static_cast<uint64_t>(m_tot_pad) * 16ull + 511ull) & ~511ull)
        : (((static_cast<uint64_t>(m0_pad) * 16ull + 511ull) & ~511ull) +
           ((static_cast<uint64_t>(m1_pad) * 16ull + 511ull) & ~511ull));
    const bool hybrid_kc512 =
        ((gemm_opts & 8u) != 0u) && (!force_no_preload) &&
        (k_len >= 512u) && (k_len <= 12288u) &&
        (2ull * row_sum * 512ull + sb_exact + 2ull * sa_hyb_slot <= CubeMem::L1_CAPACITY);
    const bool preload_scales =
        (!hybrid_kc512) && (!force_no_preload) &&
        (k_len >= 128u) && (k_len <= 12288u) &&
        (tot_sc_budget + 2ull * row_sum * 128ull <= CubeMem::L1_CAPACITY);

    uint32_t KC = 384u;
    bool split_sw = false;
    __cbuf__ fp8*  b0_l1;
    __cbuf__ fp8*  b1_l1;
    __cbuf__ fp8*  a00_l1;
    __cbuf__ fp8*  a01_l1;
    __cbuf__ fp8*  a10_l1;
    __cbuf__ fp8*  a11_l1;
    __cbuf__ e8m0* sb0_l1;
    __cbuf__ e8m0* sb1_l1;
    __cbuf__ e8m0* sa00_l1;
    __cbuf__ e8m0* sa01_l1;
    __cbuf__ e8m0* sa10_l1;
    __cbuf__ e8m0* sa11_l1;

    if (hybrid_kc512) {
        KC = 512u;
        split_sw = false;
        const uint64_t b_slot  = static_cast<uint64_t>(n_tile) * KC;
        const uint64_t a0_slot = static_cast<uint64_t>(m0_pad) * KC;
        const uint64_t a1_slot = static_cast<uint64_t>(m1_pad) * KC;
        const uint64_t off_a00 = 2ull * b_slot;
        const uint64_t sc_base = off_a00 + 2ull * (a0_slot + a1_slot);
        b0_l1 = l1_ptr<fp8>(0ull);
        b1_l1 = l1_ptr<fp8>(b_slot);
        if (use_merged_a) {
            a00_l1 = l1_ptr<fp8>(off_a00);
            a01_l1 = l1_ptr<fp8>(off_a00 + a0_slot + a1_slot);
            a10_l1 = a00_l1;
            a11_l1 = a01_l1;
        } else {
            a00_l1 = l1_ptr<fp8>(off_a00);
            a01_l1 = l1_ptr<fp8>(off_a00 + a0_slot);
            a10_l1 = l1_ptr<fp8>(off_a00 + 2ull * a0_slot);
            a11_l1 = l1_ptr<fp8>(off_a00 + 2ull * a0_slot + a1_slot);
        }
        sb0_l1 = l1_ptr<e8m0>(sc_base);
        sb1_l1 = sb0_l1;
        const uint64_t sa_base = sc_base + sb_exact;
        if (use_merged_a) {
            sa00_l1 = l1_ptr<e8m0>(sa_base);
            sa01_l1 = l1_ptr<e8m0>(sa_base + sa_hyb_slot);
            sa10_l1 = sa00_l1;
            sa11_l1 = sa01_l1;
        } else {
            const uint64_t sa0_s = ((static_cast<uint64_t>(m0_pad) * 16ull + 511ull) & ~511ull);
            const uint64_t sa1_s = ((static_cast<uint64_t>(m1_pad) * 16ull + 511ull) & ~511ull);
            sa00_l1 = l1_ptr<e8m0>(sa_base);
            sa01_l1 = l1_ptr<e8m0>(sa_base + sa0_s);
            sa10_l1 = l1_ptr<e8m0>(sa_base + 2ull * sa0_s);
            sa11_l1 = l1_ptr<e8m0>(sa_base + 2ull * sa0_s + sa1_s);
        }
    } else if (preload_scales) {
        const uint64_t rem_l1 = CubeMem::L1_CAPACITY - tot_sc_budget;
        const uint64_t kc_raw = rem_l1 / (2ull * row_sum);
        uint32_t kc_dyn = static_cast<uint32_t>(kc_raw & ~127ull);
        if (kc_dyn > 1024u) kc_dyn = 1024u;
        if (kc_dyn > k_len) kc_dyn = k_len;
        if (kc_dyn < 128u) kc_dyn = 128u;
        KC = kc_dyn;
        split_sw = (!force_no_split_sw) && (k_len > KC) &&
                   (static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(k_len >> 5) >= 8192ull);

        const uint64_t b_slot  = static_cast<uint64_t>(n_tile) * KC;
        const uint64_t a0_slot = static_cast<uint64_t>(m0_pad) * KC;
        const uint64_t a1_slot = static_cast<uint64_t>(m1_pad) * KC;
        const uint64_t off_a00 = 2ull * b_slot;
        const uint64_t sc_base = off_a00 + 2ull * (a0_slot + a1_slot);
        b0_l1   = l1_ptr<fp8>(0ull);
        b1_l1   = l1_ptr<fp8>(b_slot);
        if (use_merged_a) {
            a00_l1 = l1_ptr<fp8>(off_a00);
            a01_l1 = l1_ptr<fp8>(off_a00 + a0_slot + a1_slot);
            a10_l1 = a00_l1;
            a11_l1 = a01_l1;
        } else {
            const uint64_t off_a10 = off_a00 + 2ull * a0_slot;
            a00_l1  = l1_ptr<fp8>(off_a00);
            a01_l1  = l1_ptr<fp8>(off_a00 + a0_slot);
            a10_l1  = l1_ptr<fp8>(off_a10);
            a11_l1  = l1_ptr<fp8>(off_a10 + a1_slot);
        }
        if (split_sw) {
            const uint64_t sb0_sz = ((static_cast<uint64_t>(n_tile) * static_cast<uint64_t>(KC >> 5) + 511ull) & ~511ull) + 512ull;
            const uint64_t sb1_sz = ((static_cast<uint64_t>(n_tile) * static_cast<uint64_t>((k_len - KC) >> 5) + 511ull) & ~511ull) + 512ull;
            sb0_l1  = l1_ptr<e8m0>(sc_base);
            sb1_l1  = l1_ptr<e8m0>(sc_base + sb0_sz);
            sa00_l1 = l1_ptr<e8m0>(sc_base + sb0_sz + sb1_sz);
            sa01_l1 = sa00_l1;
            sa10_l1 = use_merged_a ? sa00_l1 : l1_ptr<e8m0>(sc_base + sb0_sz + sb1_sz + sa0_full);
            sa11_l1 = sa10_l1;
        } else {
            sb0_l1  = l1_ptr<e8m0>(sc_base);
            sb1_l1  = sb0_l1;
            sa00_l1 = l1_ptr<e8m0>(sc_base + sb_full);
            sa01_l1 = sa00_l1;
            sa10_l1 = use_merged_a ? sa00_l1 : l1_ptr<e8m0>(sc_base + sb_full + sa0_full);
            sa11_l1 = sa10_l1;
        }
    } else {
        // Dynamic non-preload L1 plan: unlocks KC=512 (14 exact iters on K=7168!) with tiny 7 KB scale prologue!
        const uint64_t kc_raw = (CubeMem::L1_CAPACITY - 4096ull) / (2ull * (row_sum + (row_sum >> 5)));
        uint32_t kc_dyn = static_cast<uint32_t>(kc_raw & ~127ull);
        if (kc_dyn > 512u) kc_dyn = 512u;
        if (kc_dyn > k_len) kc_dyn = k_len;
        if (kc_dyn < 128u) kc_dyn = 128u;
        KC = kc_dyn;
        const uint64_t b_slot   = static_cast<uint64_t>(n_tile) * KC;
        const uint64_t a0_slot  = static_cast<uint64_t>(m0_pad) * KC;
        const uint64_t a1_slot  = static_cast<uint64_t>(m1_pad) * KC;
        const uint64_t sb_slot  = ((static_cast<uint64_t>(n_tile) * (KC >> 5) + 511ull) & ~511ull) + 512ull;
        const uint64_t sa0_slot = ((static_cast<uint64_t>(m0_pad) * (KC >> 5) + 511ull) & ~511ull);
        const uint64_t sa1_slot = ((static_cast<uint64_t>(m1_pad) * (KC >> 5) + 511ull) & ~511ull);
        const uint64_t off_a00  = 2ull * b_slot;
        const uint64_t sc_base  = off_a00 + 2ull * (a0_slot + a1_slot);
        b0_l1   = l1_ptr<fp8>(0ull);
        b1_l1   = l1_ptr<fp8>(b_slot);
        if (use_merged_a) {
            a00_l1 = l1_ptr<fp8>(off_a00);
            a01_l1 = l1_ptr<fp8>(off_a00 + a0_slot + a1_slot);
            a10_l1 = a00_l1;
            a11_l1 = a01_l1;
        } else {
            const uint64_t off_a10 = off_a00 + 2ull * a0_slot;
            a00_l1  = l1_ptr<fp8>(off_a00);
            a01_l1  = l1_ptr<fp8>(off_a00 + a0_slot);
            a10_l1  = l1_ptr<fp8>(off_a10);
            a11_l1  = l1_ptr<fp8>(off_a10 + a1_slot);
        }
        sb0_l1  = l1_ptr<e8m0>(sc_base);
        sb1_l1  = l1_ptr<e8m0>(sc_base + sb_slot);
        if (use_merged_a) {
            const uint64_t sat_slot = ((static_cast<uint64_t>(m_tot_pad) * (KC >> 5) + 511ull) & ~511ull);
            sa00_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot);
            sa01_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot + sat_slot);
            sa10_l1 = sa00_l1;
            sa11_l1 = sa01_l1;
        } else {
            sa00_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot);
            sa01_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot + sa0_slot);
            sa10_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot + 2ull * sa0_slot);
            sa11_l1 = l1_ptr<e8m0>(sc_base + 2ull * sb_slot + 2ull * sa0_slot + sa1_slot);
        }
    }

    const uint32_t k_iters = dev_ceil_div(k_len, KC);
    const uint32_t kc0 = (k_len < KC) ? k_len : KC;
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    const uint16_t kc0_pairs    = static_cast<uint16_t>(kc0 >> 6);
    const uint16_t rest_k_pairs = static_cast<uint16_t>((k_len - kc0) >> 6);

    // Prologue: load k_iter = 0
    if (hybrid_kc512) {
        aic_mxfp8_load_w_data_only<WeightND, true>(
            b0_l1, w_gm, n0, n_valid, n_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb0_l1, sw_gm, n0, n_valid, w_k_offset + k_start, k_len, wk_full, w_l2_mode);
        if (use_merged_a) {
            aic_mxfp8_load_scale_dn2nz(sa00_l1, sa0_gm_row_base, 0u, m_tot_pad, k_start, kc0, k_full, a_l2_mode);
            aic_mxfp8_load_a_data_only<true, false>(a00_l1, a0_gm_row_base, m_tot_pad, m_tot_pad, k_start, kc0, k_full, a_l2_mode);
        } else {
            aic_mxfp8_load_scale_dn2nz(sa00_l1, sa0_gm_row_base, 0u, m0_valid, k_start, kc0, k_full, a_l2_mode);
            aic_mxfp8_load_scale_dn2nz(sa10_l1, sa1_gm_row_base, 0u, m1_valid, k_start, kc0, k_full, a_l2_mode);
            if (a0_nz) aic_mxfp8_load_a_data_only<false, true>(a00_l1, a0_gm_row_base, m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            else       aic_mxfp8_load_a_data_only<true, false>(a00_l1, a0_gm_row_base, m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            if (a1_nz) aic_mxfp8_load_a_data_only<false, true>(a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            else if (!a0_nz && same_m_pad) aic_mxfp8_load_a_data_only<false, false>(a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            else       aic_mxfp8_load_a_data_only<true, false>(a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    } else if (preload_scales) {
        const uint32_t sw0_k = split_sw ? kc0 : k_len;
        aic_mxfp8_load_w_data_only<WeightND, true>(
            b0_l1, w_gm, n0, n_valid, n_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb0_l1, sw_gm, n0, n_valid, w_k_offset + k_start, sw0_k, wk_full, w_l2_mode);
        if (use_merged_a) {
            aic_mxfp8_load_scale_dn2nz(
                sa00_l1, sa0_gm_row_base, 0u, m_tot_pad, k_start, k_len, k_full, a_l2_mode);
            aic_mxfp8_load_a_data_only<true, false>(
                a00_l1, a0_gm_row_base, m_tot_pad, m_tot_pad, k_start, kc0, k_full, a_l2_mode);
        } else {
            aic_mxfp8_load_scale_dn2nz(
                sa00_l1, sa0_gm_row_base, 0u, m0_valid, k_start, k_len, k_full, a_l2_mode);
            aic_mxfp8_load_scale_dn2nz(
                sa10_l1, sa1_gm_row_base, 0u, m1_valid, k_start, k_len, k_full, a_l2_mode);
            if (a0_nz) {
                aic_mxfp8_load_a_data_only<false, true>(
                    a00_l1, a0_gm_row_base, m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            } else {
                aic_mxfp8_load_a_data_only<true, false>(
                    a00_l1, a0_gm_row_base, m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            }
            if (a1_nz) {
                aic_mxfp8_load_a_data_only<false, true>(
                    a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            } else if (!a0_nz && same_m_pad) {
                aic_mxfp8_load_a_data_only<false, false>(
                    a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            } else {
                aic_mxfp8_load_a_data_only<true, false>(
                    a10_l1, a1_gm_row_base, m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            }
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    } else {
        aic_mxfp8_load_w_slot<WeightND>(
            b0_l1, sb0_l1, w_gm, sw_gm,
            n0, n_valid, n_tile, n_pad_total, w_k_offset + k_start, kc0, wk_full, w_l2_mode);
        if (use_merged_a) {
            aic_mxfp8_load_a_slot<false>(
                a00_l1, sa00_l1, a0_gm_row_base, sa0_gm_row_base,
                m_tot_pad, m_tot_pad, k_start, kc0, k_full, a_l2_mode);
        } else {
            if (a0_nz) {
                aic_mxfp8_load_a_slot<true>(
                    a00_l1, sa00_l1, a0_gm_row_base, sa0_gm_row_base,
                    m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            } else {
                aic_mxfp8_load_a_slot<false>(
                    a00_l1, sa00_l1, a0_gm_row_base, sa0_gm_row_base,
                    m0_valid, m0_pad, k_start, kc0, k_full, a_l2_mode);
            }
            if (a1_nz) {
                aic_mxfp8_load_a_slot<true>(
                    a10_l1, sa10_l1, a1_gm_row_base, sa1_gm_row_base,
                    m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            } else {
                aic_mxfp8_load_a_slot<false>(
                    a10_l1, sa10_l1, a1_gm_row_base, sa1_gm_row_base,
                    m1_valid, m1_pad, k_start, kc0, k_full, a_l2_mode);
            }
        }
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    if (wait_l0c_free) {
        pipe_wait<PIPE_FIX, PIPE_M>(l0c_ev);
    }
    if (gemm_prof != nullptr) { pipe_barrier(PIPE_ALL); gemm_prof[1] = static_cast<uint64_t>(get_sys_cnt()); }

    constexpr uint8_t ks_fracs_c = static_cast<uint8_t>(KS >> 5);  // 4
    constexpr uint8_t ks_pairs_c = static_cast<uint8_t>(KS >> 6);  // 2
    constexpr uint16_t ks_len_c  = static_cast<uint16_t>(KS);      // 128

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_rel  = ki * KC;
        const uint32_t k_off  = k_start + k_rel;
        const uint32_t rem_k  = k_len - k_rel;
        const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            const uint32_t k_nxt   = k_off + KC;
            const uint32_t rem_nxt = k_len - (ki + 1u) * KC;
            const uint32_t kc_nxt  = (rem_nxt < KC) ? rem_nxt : KC;
            __cbuf__ fp8* b_nxt  = (nxt_l1 == 0u) ? b0_l1  : b1_l1;
            __cbuf__ fp8* a0_nxt = (nxt_l1 == 0u) ? a00_l1 : a01_l1;
            __cbuf__ fp8* a1_nxt = (nxt_l1 == 0u) ? a10_l1 : a11_l1;
            if (hybrid_kc512) {
                __cbuf__ e8m0* sa0_nxt = (nxt_l1 == 0u) ? sa00_l1 : sa01_l1;
                __cbuf__ e8m0* sa1_nxt = (nxt_l1 == 0u) ? sa10_l1 : sa11_l1;
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    b_nxt, w_gm, n0, n_valid, n_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                if (use_merged_a) {
                    aic_mxfp8_load_scale_dn2nz(sa0_nxt, sa0_gm_row_base, 0u, m_tot_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    aic_mxfp8_load_a_data_only<true, false>(a0_nxt, a0_gm_row_base, m_tot_pad, m_tot_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                } else {
                    aic_mxfp8_load_scale_dn2nz(sa0_nxt, sa0_gm_row_base, 0u, m0_valid, k_nxt, kc_nxt, k_full, a_l2_mode);
                    aic_mxfp8_load_scale_dn2nz(sa1_nxt, sa1_gm_row_base, 0u, m1_valid, k_nxt, kc_nxt, k_full, a_l2_mode);
                    if (a0_nz) aic_mxfp8_load_a_data_only<false, true>(a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    else       aic_mxfp8_load_a_data_only<true, false>(a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    if (a1_nz) aic_mxfp8_load_a_data_only<false, true>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    else if (!a0_nz && same_m_pad) aic_mxfp8_load_a_data_only<false, false>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    else       aic_mxfp8_load_a_data_only<true, false>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                }
            } else if (preload_scales) {
                const bool load_sb1 = (ki == 0u && split_sw);
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    b_nxt, w_gm, n0, n_valid, n_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                if (load_sb1) {
                    aic_mxfp8_load_scale_dn2nz(
                        sb1_l1, sw_gm, n0, n_valid, w_k_offset + k_start + kc0, k_len - kc0, wk_full, w_l2_mode);
                }
                if (use_merged_a) {
                    if (WeightND || load_sb1) {
                        aic_mxfp8_load_a_data_only<true, false>(
                            a0_nxt, a0_gm_row_base, m_tot_pad, m_tot_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else {
                        aic_mxfp8_load_a_data_only<false, false>(
                            a0_nxt, a0_gm_row_base, m_tot_pad, m_tot_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    }
                } else {
                    const bool need_a0_para = WeightND || load_sb1 || (!same_m_pad);
                    if (a0_nz) {
                        aic_mxfp8_load_a_data_only<false, true>(
                            a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else if (need_a0_para) {
                        aic_mxfp8_load_a_data_only<true, false>(
                            a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else {
                        aic_mxfp8_load_a_data_only<false, false>(
                            a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    }
                    if (a1_nz) {
                        aic_mxfp8_load_a_data_only<false, true>(
                            a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else if ((!a0_nz && same_m_pad) || (!WeightND && !load_sb1 && a0_nz)) {
                        aic_mxfp8_load_a_data_only<false, false>(
                            a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else {
                        aic_mxfp8_load_a_data_only<true, false>(
                            a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    }
                }
            } else {
                __cbuf__ e8m0* sb_nxt  = (nxt_l1 == 0u) ? sb0_l1  : sb1_l1;
                __cbuf__ e8m0* sa0_nxt = (nxt_l1 == 0u) ? sa00_l1 : sa01_l1;
                __cbuf__ e8m0* sa1_nxt = (nxt_l1 == 0u) ? sa10_l1 : sa11_l1;
                aic_mxfp8_load_w_slot<WeightND>(
                    b_nxt, sb_nxt, w_gm, sw_gm,
                    n0, n_valid, n_tile, n_pad_total, w_k_offset + k_nxt, kc_nxt, wk_full, w_l2_mode);
                if (use_merged_a) {
                    aic_mxfp8_load_a_slot<false>(
                        a0_nxt, sa0_nxt, a0_gm_row_base, sa0_gm_row_base,
                        m_tot_pad, m_tot_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                } else {
                    if (a0_nz) {
                        aic_mxfp8_load_a_slot<true>(
                            a0_nxt, sa0_nxt, a0_gm_row_base, sa0_gm_row_base,
                            m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else {
                        aic_mxfp8_load_a_slot<false>(
                            a0_nxt, sa0_nxt, a0_gm_row_base, sa0_gm_row_base,
                            m0_valid, m0_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    }
                    if (a1_nz) {
                        aic_mxfp8_load_a_slot<true>(
                            a1_nxt, sa1_nxt, a1_gm_row_base, sa1_gm_row_base,
                            m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    } else {
                        aic_mxfp8_load_a_slot<false>(
                            a1_nxt, sa1_nxt, a1_gm_row_base, sa1_gm_row_base,
                            m1_valid, m1_pad, k_nxt, kc_nxt, k_full, a_l2_mode);
                    }
                }
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        if (gemm_prof != nullptr && ki == 1u) { pipe_barrier(PIPE_ALL); gemm_prof[2] = static_cast<uint64_t>(get_sys_cnt()); }
        __cbuf__ fp8*  b_cur   = (cur_l1 == 0u) ? b0_l1   : b1_l1;
        __cbuf__ fp8*  a0_cur  = (cur_l1 == 0u) ? a00_l1  : a01_l1;
        __cbuf__ fp8*  a1_cur  = (cur_l1 == 0u) ? a10_l1  : a11_l1;
        const bool sb_pre = preload_scales || hybrid_kc512;
        __cbuf__ e8m0* sb_cur  = sb_pre
            ? ((split_sw && ki >= 1u) ? sb1_l1 : sb0_l1)
            : ((cur_l1 == 0u) ? sb0_l1 : sb1_l1);
        __cbuf__ e8m0* sa0_cur = preload_scales ? sa00_l1 : ((cur_l1 == 0u) ? sa00_l1 : sa01_l1);
        __cbuf__ e8m0* sa1_cur = preload_scales ? sa10_l1 : ((cur_l1 == 0u) ? sa10_l1 : sa11_l1);
        const uint16_t sc_a_stride = preload_scales ? full_k_pairs : static_cast<uint16_t>(kc_cur >> 6);
        const uint16_t sc_b_stride = sb_pre
            ? (split_sw ? ((ki == 0u) ? kc0_pairs : rest_k_pairs) : full_k_pairs)
            : static_cast<uint16_t>(kc_cur >> 6);
        const uint16_t a_p0_base = preload_scales ? static_cast<uint16_t>(k_rel >> 6) : 0u;
        const uint16_t b_p0_base = sb_pre
            ? (split_sw ? ((ki == 0u) ? 0u : static_cast<uint16_t>((k_rel - kc0) >> 6))
                        : static_cast<uint16_t>(k_rel >> 6))
            : 0u;

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        const bool exact_ks = ((kc_cur & (KS - 1u)) == 0u);
        uint32_t ks_i = 0u;

        // 100% Static Compile-Time L0Slot Unrolled Path (ZERO dynamic pipe_wait even on odd ks_steps=3!)
        if (exact_ks) {
            if (l0_step == 0u && ks_steps >= 2u) {
                if (c_init) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, true>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                        m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride,
                        m1_start_pos, a0_src_st, a1_src_st);
                } else {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                        m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride,
                        m1_start_pos, a0_src_st, a1_src_st);
                }
                aic_mxfp8_dual_m_ks_step_fixed<1u, false, false>(
                    l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                    m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                    ks_len_c, ks_fracs_c, ks_pairs_c, ks_fracs_c,
                    static_cast<uint16_t>(a_p0_base + ks_pairs_c),
                    static_cast<uint16_t>(b_p0_base + ks_pairs_c), sc_a_stride, sc_b_stride,
                    m1_start_pos, a0_src_st, a1_src_st);
                ks_i = 2u;
                l0_step = 2u;
            } else if (l0_step >= 2u && ((l0_step & 1u) != 0u) && ks_steps >= 1u) {
                aic_mxfp8_dual_m_ks_step_fixed<1u, true, false>(
                    l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                    m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                    ks_len_c, ks_fracs_c, ks_pairs_c, 0u, a_p0_base, b_p0_base, sc_a_stride, sc_b_stride,
                    m1_start_pos, a0_src_st, a1_src_st);
                ks_i = 1u;
                l0_step += 1u;
            }
            if (l0_step >= 2u && ((l0_step & 1u) == 0u)) {
                uint16_t f0 = static_cast<uint16_t>(ks_i * ks_fracs_c);
                uint16_t pa = static_cast<uint16_t>(a_p0_base + ks_i * ks_pairs_c);
                uint16_t pb = static_cast<uint16_t>(b_p0_base + ks_i * ks_pairs_c);
                for (; ks_i + 1u < ks_steps; ks_i += 2u) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, true, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                        m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride,
                        m1_start_pos, a0_src_st, a1_src_st);
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    aic_mxfp8_dual_m_ks_step_fixed<1u, true, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                        m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride,
                        m1_start_pos, a0_src_st, a1_src_st);
                    f0 = static_cast<uint16_t>(f0 + ks_fracs_c);
                    pa = static_cast<uint16_t>(pa + ks_pairs_c);
                    pb = static_cast<uint16_t>(pb + ks_pairs_c);
                    l0_step += 2u;
                }
                if (ks_i < ks_steps) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, true, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_cur, a1_cur, sa1_cur, b_cur, sb_cur,
                        m0_pad, m1_pad, n_tile, m0_fracs, m1_fracs, n_fracs,
                        ks_len_c, ks_fracs_c, ks_pairs_c, f0, pa, pb, sc_a_stride, sc_b_stride,
                        m1_start_pos, a0_src_st, a1_src_st);
                    ks_i += 1u;
                    l0_step += 1u;
                }
            }
        }

        for (; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off   = ks_i * KS;
            const uint32_t ks_len   = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint8_t  ks_fracs = static_cast<uint8_t>(ks_len >> 5);
            const uint16_t ks_f0    = static_cast<uint16_t>(ks_off >> 5);
            const uint16_t ks_p0_a  = static_cast<uint16_t>(a_p0_base + (ks_off >> 6));
            const uint16_t ks_p0_b  = static_cast<uint16_t>(b_p0_base + (ks_off >> 6));
            const uint8_t  ks_pairs = static_cast<uint8_t>(ks_len >> 6);
            const uint32_t cur_l0   = l0_step & 1u;
            const uint64_t l0a0_off = static_cast<uint64_t>(cur_l0) * CubeMem::L0A_SLOT_BYTES;
            const uint64_t l0a1_off = l0a0_off + 16384ull;
            const uint64_t l0b_off  = static_cast<uint64_t>(cur_l0) * CubeMem::L0B_SLOT_BYTES;
            __ca__ fp8* l0a0_p = l0a_ptr<fp8>(l0a0_off);
            __ca__ fp8* l0a1_p = l0a_ptr<fp8>(l0a1_off);
            __cb__ fp8* l0b_p  = l0b_ptr<fp8>(l0b_off);

            if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            asc_copy_l12l0b(
                l0b_p, b_cur, 0u, ks_f0, n_fracs, ks_fracs,
                static_cast<int16_t>(n_fracs), static_cast<uint16_t>(n_fracs));
            asc_copy_l12l0b_mx(
                l0b_off >> 4, sb_cur, 0u, ks_p0_b, n_fracs, ks_pairs,
                sc_b_stride, static_cast<uint16_t>(ks_pairs));
            asc_copy_l12l0a(
                l0a0_p, a0_cur, 0u, ks_f0, m0_fracs, ks_fracs,
                a0_src_st, static_cast<uint16_t>(m0_fracs));
            asc_copy_l12l0a_mx(
                l0a0_off >> 4, sa0_cur, 0u, ks_p0_a, m0_fracs, ks_pairs,
                sc_a_stride, static_cast<uint16_t>(ks_pairs));
            asc_copy_l12l0a(
                l0a1_p, a1_cur, m1_start_pos, ks_f0, m1_fracs, ks_fracs,
                a1_src_st, static_cast<uint16_t>(m1_fracs));
            asc_copy_l12l0a_mx(
                l0a1_off >> 4, sa1_cur, m1_start_pos, ks_p0_a, m1_fracs, ks_pairs,
                sc_a_stride, static_cast<uint16_t>(ks_pairs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            const bool init_now = c_init && (l0_step == 0u);
            asc_mmad_mx(
                l0c_dst0, l0a0_p, l0b_p,
                static_cast<uint16_t>(m0_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            asc_mmad_mx(
                l0c_dst1, l0a1_p, l0b_p,
                static_cast<uint16_t>(m1_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(n_tile),
                asc_unit_flag_mode::DISABLE, true, false, init_now);
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }
        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    if (gemm_prof != nullptr) { pipe_barrier(PIPE_ALL); gemm_prof[3] = static_cast<uint64_t>(get_sys_cnt()); }
    }
}

// =============================================================================
// 100% L1-Resident Weight Preload + Dual-M MXFP8 GEMM for Final O_proj Epilogue:
//   Preloads ALL 100% of W_o(P_last) + SW_o(P_last) into L1 SRAM asynchronously
//   while AIC waits for AIV to finish P_last -> ZERO HBM weight reads in Epilogue!
// =============================================================================
__aicore__ inline bool aic_mxfp8_can_dual_m_l1b_resident(
    uint32_t m0_pad,
    uint32_t m1_pad,
    uint32_t n_pad_tile,
    uint32_t k_len
) {
    if (k_len == 0u || (k_len & 127u) != 0u || n_pad_tile == 0u || n_pad_tile > 256u) return false;
    const uint64_t b_bytes   = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(n_pad_tile) + 511ull) & ~511ull);
    const uint64_t sb_bytes  = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull) + 512ull;
    const uint64_t sa0_bytes = ((static_cast<uint64_t>(m0_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa1_bytes = ((static_cast<uint64_t>(m1_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t a2_bytes  = 2ull * static_cast<uint64_t>(m0_pad + m1_pad) * 128ull;
    return (b_bytes + sb_bytes + sa0_bytes + sa1_bytes + a2_bytes) <= CubeMem::L1_CAPACITY;
}

template <bool WeightND>
__aicore__ inline void aic_mxfp8_preload_l1b_full(
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t n0,
    uint32_t n_valid,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    asc_load_l2_cache_mode w_l2_mode
) {
    const uint64_t b_bytes = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(n_pad_tile) + 511ull) & ~511ull);
    __cbuf__ fp8*  b_full  = l1_ptr<fp8>(0ull);
    __cbuf__ e8m0* sb_full = l1_ptr<e8m0>(b_bytes);
#if CCE_MEGA_KDA_TU_ROLE == 2
    if constexpr (WeightND) {
        // Chunk by 512 along K so ND nd2nz always uses full power-of-2 bursts (avoids non-pow2 K=1536 cliff!)
        for (uint32_t ko = 0u; ko < k_len; ko += 512u) {
            const uint32_t kc = ((k_len - ko) < 512u) ? (k_len - ko) : 512u;
            if (ko == 0u) {
                aic_mxfp8_load_w_data_only<true, true>(
                    b_full, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, kc, w_k_full, w_l2_mode);
            } else {
                aic_mxfp8_load_w_data_only<true, false>(
                    b_full + static_cast<uint64_t>(ko) * static_cast<uint64_t>(n_pad_tile),
                    w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start + ko, kc, w_k_full, w_l2_mode);
            }
        }
    } else {
        aic_mxfp8_load_w_data_only<false, true>(
            b_full, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, k_len, w_k_full, w_l2_mode);
    }
#else
    aic_mxfp8_load_w_data_only<WeightND, true>(
        b_full, w_gm, n0, n_valid, n_pad_tile, n_pad_total, w_k_offset + k_start, k_len, w_k_full, w_l2_mode);
#endif
    aic_mxfp8_load_scale_dn2nz(
        sb_full, sw_gm, n0, n_valid, w_k_offset + k_start, k_len, w_k_full, w_l2_mode);
}

static __aicore__ __attribute__((noinline)) void aic_mxfp8_gemm_dual_m_l1b_resident_to_l0c(
    __cc__ float* l0c_dst0,
    __cc__ float* l0c_dst1,
    __gm__ const fp8* a0_gm_row_base,
    __gm__ const uint8_t* sa0_gm_row_base,
    __gm__ const fp8* a1_gm_row_base,
    __gm__ const uint8_t* sa1_gm_row_base,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t n_pad_tile,
    uint32_t k_start,
    uint32_t k_len,
    uint32_t k_full,
    bool c_init,
    asc_load_l2_cache_mode a_l2_mode,
    bool a_is_nz
) {
    if ASC_IS_AIC {
    const uint64_t b_bytes   = ((static_cast<uint64_t>(k_len) * static_cast<uint64_t>(n_pad_tile) + 511ull) & ~511ull);
    const uint64_t sb_bytes  = ((static_cast<uint64_t>(n_pad_tile) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull) + 512ull;
    const uint64_t sa0_bytes = ((static_cast<uint64_t>(m0_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t sa1_bytes = ((static_cast<uint64_t>(m1_pad) * static_cast<uint64_t>(k_len >> 5) + 511ull) & ~511ull);
    const uint64_t fixed_l1  = b_bytes + sb_bytes + sa0_bytes + sa1_bytes;
    const bool use_kc256 = ((k_len & 255u) == 0u) &&
        (fixed_l1 + 2ull * static_cast<uint64_t>(m0_pad + m1_pad) * 256ull <= CubeMem::L1_CAPACITY);
    const uint32_t kc_cur    = use_kc256 ? 256u : 128u;
    const uint64_t a0_slot   = static_cast<uint64_t>(m0_pad) * kc_cur;
    const uint64_t a1_slot   = static_cast<uint64_t>(m1_pad) * kc_cur;

    __cbuf__ fp8*  b_full   = l1_ptr<fp8>(0ull);
    __cbuf__ e8m0* sb_full  = l1_ptr<e8m0>(b_bytes);
    __cbuf__ e8m0* sa0_full = l1_ptr<e8m0>(b_bytes + sb_bytes);
    __cbuf__ e8m0* sa1_full = l1_ptr<e8m0>(b_bytes + sb_bytes + sa0_bytes);
    __cbuf__ fp8*  a00      = l1_ptr<fp8>(fixed_l1);
    __cbuf__ fp8*  a01      = l1_ptr<fp8>(fixed_l1 + a0_slot);
    __cbuf__ fp8*  a10      = l1_ptr<fp8>(fixed_l1 + 2ull * a0_slot);
    __cbuf__ fp8*  a11      = l1_ptr<fp8>(fixed_l1 + 2ull * a0_slot + a1_slot);

    const uint8_t  m0_fracs = static_cast<uint8_t>(m0_pad >> 4);
    const uint8_t  m1_fracs = static_cast<uint8_t>(m1_pad >> 4);
    const uint8_t  n_fracs  = static_cast<uint8_t>(n_pad_tile >> 4);
    const bool same_m_pad   = (m0_pad == m1_pad);
    const uint16_t full_k_pairs = static_cast<uint16_t>(k_len >> 6);
    const uint32_t k_iters  = use_kc256 ? (k_len >> 8) : (k_len >> 7);

    // Load SA0/SA1 + A0[0]/A1[0]; PIPE_MTE2 FIFO guarantees preloaded b_full & sb_full landed!
    aic_mxfp8_load_scale_dn2nz(sa0_full, sa0_gm_row_base, 0u, m0_valid, k_start, k_len, k_full, a_l2_mode);
    aic_mxfp8_load_scale_dn2nz(sa1_full, sa1_gm_row_base, 0u, m1_valid, k_start, k_len, k_full, a_l2_mode);
    if (a_is_nz) {
        aic_mxfp8_load_a_data_only<false, true>(a00, a0_gm_row_base, m0_valid, m0_pad, k_start, kc_cur, k_full, a_l2_mode);
        aic_mxfp8_load_a_data_only<false, true>(a10, a1_gm_row_base, m1_valid, m1_pad, k_start, kc_cur, k_full, a_l2_mode);
    } else {
        aic_mxfp8_load_a_data_only<true, false>(a00, a0_gm_row_base, m0_valid, m0_pad, k_start, kc_cur, k_full, a_l2_mode);
        if (same_m_pad) {
            aic_mxfp8_load_a_data_only<false, false>(a10, a1_gm_row_base, m1_valid, m1_pad, k_start, kc_cur, k_full, a_l2_mode);
        } else {
            aic_mxfp8_load_a_data_only<true, false>(a10, a1_gm_row_base, m1_valid, m1_pad, k_start, kc_cur, k_full, a_l2_mode);
        }
    }
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur = ki & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt);
            __cbuf__ fp8* a0_nxt = (nxt == 0u) ? a00 : a01;
            __cbuf__ fp8* a1_nxt = (nxt == 0u) ? a10 : a11;
            const uint32_t k_nxt = k_start + (ki + 1u) * kc_cur;
            if (a_is_nz) {
                aic_mxfp8_load_a_data_only<false, true>(a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_cur, k_full, a_l2_mode);
                aic_mxfp8_load_a_data_only<false, true>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_cur, k_full, a_l2_mode);
            } else if (same_m_pad) {
                aic_mxfp8_load_a_data_only<false, false>(a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_cur, k_full, a_l2_mode);
                aic_mxfp8_load_a_data_only<false, false>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_cur, k_full, a_l2_mode);
            } else {
                aic_mxfp8_load_a_data_only<true, false>(a0_nxt, a0_gm_row_base, m0_valid, m0_pad, k_nxt, kc_cur, k_full, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, false>(a1_nxt, a1_gm_row_base, m1_valid, m1_pad, k_nxt, kc_cur, k_full, a_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt);
        }
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur);
        __cbuf__ fp8* a0_cur = (cur == 0u) ? a00 : a01;
        __cbuf__ fp8* a1_cur = (cur == 0u) ? a10 : a11;

        if (use_kc256) {
            __cbuf__ fp8* b_sub0 = b_full + static_cast<uint64_t>(ki * 2u) * 128ull * static_cast<uint64_t>(n_pad_tile);
            __cbuf__ fp8* b_sub1 = b_sub0 + 128ull * static_cast<uint64_t>(n_pad_tile);
            const uint16_t p0 = static_cast<uint16_t>((ki * 2u) << 1);
            const uint16_t p1 = static_cast<uint16_t>(p0 + 2u);
            if (l0_step == 0u) {
                if (c_init) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, true>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub0, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub0, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                }
                aic_mxfp8_dual_m_ks_step_fixed<1u, false, false>(
                    l0c_dst0, l0c_dst1, a0_cur + 128ull * m0_pad, sa0_full, a1_cur + 128ull * m1_pad, sa1_full,
                    b_sub1, sb_full, m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                    128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
            } else {
                aic_mxfp8_dual_m_ks_step_fixed<0u, true, false>(
                    l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub0, sb_full,
                    m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                    128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                aic_mxfp8_dual_m_ks_step_fixed<1u, true, false>(
                    l0c_dst0, l0c_dst1, a0_cur + 128ull * m0_pad, sa0_full, a1_cur + 128ull * m1_pad, sa1_full,
                    b_sub1, sb_full, m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                    128u, 4u, 2u, 0u, p1, p1, full_k_pairs, full_k_pairs);
            }
            l0_step += 2u;
        } else {
            __cbuf__ fp8* b_sub = b_full + static_cast<uint64_t>(ki) * 128ull * static_cast<uint64_t>(n_pad_tile);
            const uint16_t p0 = static_cast<uint16_t>(ki << 1);
            if ((l0_step & 1u) == 0u) {
                if (l0_step == 0u && c_init) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, true>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                } else if (l0_step < 2u) {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, false, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_dual_m_ks_step_fixed<0u, true, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                }
            } else {
                if (l0_step < 2u) {
                    aic_mxfp8_dual_m_ks_step_fixed<1u, false, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                } else {
                    aic_mxfp8_dual_m_ks_step_fixed<1u, true, false>(
                        l0c_dst0, l0c_dst1, a0_cur, sa0_full, a1_cur, sa1_full, b_sub, sb_full,
                        m0_pad, m1_pad, n_pad_tile, m0_fracs, m1_fracs, n_fracs,
                        128u, 4u, 2u, 0u, p0, p0, full_k_pairs, full_k_pairs);
                }
            }
            l0_step += 1u;
        }
        if (ki + 2u < k_iters) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur);
        }
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    }
}

// Per-tensor ND/NZ BF16 Fb helper (works with Fa already in L1 OR from ws_fa_tmp in L2)
template <bool FbND, bool FaInL1, bool FastProj128 = false>
__aicore__ inline void aic_run_fb_128_impl(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t fb_cores,
    asc_load_l2_cache_mode w_l2_mode,
    bool single_l0c0 = false
) {
    if constexpr (FastProj128) {
        if ((!single_l0c0) && m_pad > 96u && m_pad <= 192u) {
            aic_run_proj128_fast_impl<FbND, FaInL1>(
                ws_fa_tmp_gm, to_gm_ptr<const bf16>(p.w_fb), ws_decay_row_base,
                p.w_fb_head_offset, p.w_fb_n_total, p.P,
                h0, panel_n, m_valid, m_pad, blk, fb_cores, w_l2_mode);
            return;
        }
    }
    if (blk >= fb_cores || panel_n == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / fb_cores;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / fb_cores;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint32_t m_fracs = m_pad / FRACTAL_W;
    constexpr uint32_t fa_fracs = HEAD_DIM / FRACTAL_W;  // 8
    const uint32_t fb_chunks = dev_ceil_div(my_hn, 2u);

    __gm__ const bf16* w_fb_gm = to_gm_ptr<const bf16>(p.w_fb);
    __cbuf__ bf16* fa_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    __cbuf__ bf16* wfb_l1[2] = {
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_0),
        l1_ptr<bf16>(CubeMem::AUX_WFB_L1_OFF_1),
    };

    if constexpr (!FaInL1) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
        asc_copy_gm2l1_nd2nz(
            fa_res_l1,
            const_cast<__gm__ bf16*>(ws_fa_tmp_gm),
            static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
            static_cast<uint16_t>(m_valid),
            HEAD_DIM,
            0ull,
            false);
    }
    const uint32_t w_fb_total_n = p.w_fb_n_total * HEAD_DIM;
    {
        const uint32_t n_ch0 = ((my_hn >= 2u) ? 2u : 1u) * HEAD_DIM;
        aic_load_w_tile<FbND>(
            wfb_l1[0], w_fb_gm, (p.w_fb_head_offset + my_h0) * HEAD_DIM, 0u,
            n_ch0, n_ch0, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    __ca__ bf16* l0a_fa_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* l0a_fa_hi = l0a_fa_lo + static_cast<uint64_t>(m_pad) * 64ull;
    if constexpr (!FaInL1) {
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    }
    asc_copy_l12l0a(
        l0a_fa_lo, fa_res_l1,
        0u, 0u,
        static_cast<uint8_t>(m_fracs), static_cast<uint8_t>(fa_fracs),
        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);
    if constexpr (FaInL1) {
        pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    __cc__ float* l0c_fb[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
    __cb__ bf16*  l0b_fb[2] = { l0b_ptr<bf16>(0ull),  l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES) };

    for (uint32_t ci = 0u; ci < fb_chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const uint32_t l0c_slot = single_l0c0 ? 0u : cur_slot;
        const uint32_t ch_h = my_h0 + ci * 2u;
        const uint32_t h_cnt = ((my_h1 - ch_h) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;
        const uint32_t n_ch_fracs = n_ch / FRACTAL_W;

        if (ci + 1u < fb_chunks) {
            if (ci >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_slot);
            const uint32_t h_nxt = my_h0 + (ci + 1u) * 2u;
            const uint32_t n_nxt = (((my_h1 - h_nxt) >= 2u) ? 2u : 1u) * HEAD_DIM;
            aic_load_w_tile<FbND>(
                wfb_l1[nxt_slot], w_fb_gm, (p.w_fb_head_offset + h_nxt) * HEAD_DIM, 0u,
                n_nxt, n_nxt, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_slot);
        }

        if (ci >= 1u) pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_slot);
        if (single_l0c0 ? (ci >= 1u) : (ci >= 2u)) pipe_wait<PIPE_FIX, PIPE_M>(l0c_slot);

        if (ci >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(0u);
        asc_copy_l12l0b(
            l0b_fb[0], wfb_l1[cur_slot], 0u, 0u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_arrive<PIPE_MTE1, PIPE_M>(0u);
        if (ci >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(1u);
        asc_copy_l12l0b(
            l0b_fb[1], wfb_l1[cur_slot], 0u, 4u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_arrive<PIPE_MTE1, PIPE_M>(1u);
        if (ci + 2u < fb_chunks) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_slot);

        pipe_wait<PIPE_MTE1, PIPE_M>(0u);
        asc_mmad(
            l0c_fb[l0c_slot], l0a_fa_lo, l0b_fb[0],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        pipe_arrive<PIPE_M, PIPE_MTE1>(0u);
        pipe_wait<PIPE_MTE1, PIPE_M>(1u);
        asc_mmad(
            l0c_fb[l0c_slot], l0a_fa_hi, l0b_fb[1],
            static_cast<uint16_t>(m_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);
        pipe_arrive<PIPE_M, PIPE_MTE1>(1u);

        pipe_sync<PIPE_M, PIPE_FIX>(l0c_slot);
        asc_copy_l0c2gm(
            ws_decay_row_base + ch_h * HEAD_DIM, l0c_fb[l0c_slot],
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m_valid),
            p.P, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (single_l0c0 ? (ci + 1u < fb_chunks) : (ci + 2u < fb_chunks)) pipe_arrive<PIPE_FIX, PIPE_M>(l0c_slot);
    }

    if (fb_chunks >= 1u) {
        pipe_wait<PIPE_M, PIPE_MTE1>(0u);
        pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    }
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

template <bool FastProj128 = false>
__aicore__ inline void aic_run_fb_panel_mxfp8(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_row_base,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t blk,
    uint32_t fb_cores,
    asc_load_l2_cache_mode w_l2_mode,
    bool single_l0c0 = false
) {
    if (p.fb_is_nd != 0u) {
        aic_run_fb_128_impl<true, false, FastProj128>(
            p, ws_fa_tmp_gm, ws_decay_row_base, h0, panel_n, m_valid, m_pad, blk, fb_cores, w_l2_mode, single_l0c0);
    } else {
        aic_run_fb_128_impl<false, false, FastProj128>(
            p, ws_fa_tmp_gm, ws_decay_row_base, h0, panel_n, m_valid, m_pad, blk, fb_cores, w_l2_mode, single_l0c0);
    }
}

template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_run_beta_only_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8_row_base,
    __gm__ const uint8_t* x_sc_row_base,
    __gm__ bf16* ws_beta_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t preload_mode = 0u
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
    __gm__ const uint8_t* sw_beta   = to_gm_ptr<const uint8_t>(p.w_beta_scale);
    aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
        l0c0, x_fp8_row_base, x_sc_row_base, w_beta_gm, sw_beta,
        m_valid, m_pad, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode, 0u, 0u, preload_mode);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_beta_row_base, l0c0,
        static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
        p.N_pad, static_cast<uint16_t>(m_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

// MXFP8 Fused Aux: [optional Beta (MXFP8)] + Fa (MXFP8) -> L1 BF16 (+ optional ws_fa_tmp) -> Fb (BF16 ND/NZ!)
// v6.2 Single-K-Walk Fused Beta+Fa: reads X & SX ONCE into L1/L0A, computes BOTH Fa [m, 128] and
// Beta [m, N_pad<=96] in parallel L0C slots (cuts Core 30 Prologue time ~35%, hiding 100% behind QKV(P0)!).
template <bool WeightND, bool SaveFaTmp = false, bool RunBeta = true, bool AIsNZ = false>
__aicore__ inline void aic_run_fused_aux_tile_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8_row_base,
    __gm__ const uint8_t* x_sc_row_base,
    __gm__ bf16* ws_beta_row_base,
    __gm__ bf16* ws_decay_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t fb_heads_end = 0u,
    __gm__ bf16* ws_fa_tmp_gm = nullptr,
    uint32_t preload_mode = 0u,
    uint32_t a_nz_m_stride = 0u,
    uint32_t kc_opt_flags = 0u
) {
    __gm__ const fp8*     w_fa_gm   = to_gm_ptr<const fp8>(p.w_fa);
    __gm__ const uint8_t* sw_fa     = to_gm_ptr<const uint8_t>(p.w_fa_scale);
    __cc__ float* l0c_fa   = l0c_ptr<float>(CubeMem::AUX_L0C_FA_OFF);
#if CCE_MEGA_KDA_TU_ROLE == 2
    __cc__ float* l0c_beta = (m_pad > 128u) ? l0c_ptr<float>(128ull * 1024ull) : l0c_ptr<float>(CubeMem::AUX_L0C_BETA_OFF);
#else
    __cc__ float* l0c_beta = l0c_ptr<float>(CubeMem::AUX_L0C_BETA_OFF);
#endif

    if constexpr (RunBeta) {
#if CCE_MEGA_KDA_TU_ROLE == 2
        const bool can_fused_aux =
            ((p.N_pad <= 96u && m_pad <= 128u) || (p.N_pad <= 16u && m_pad <= 192u)) &&
            (p.H >= 64u) && (p.H <= 8192u);
#else
        const bool can_fused_aux = (p.N_pad <= 96u && m_pad <= 128u && p.H >= 64u && p.H <= 8192u);
#endif
        if (can_fused_aux) {
            const uint32_t KC = (m_pad <= 32u && p.H >= 768u) ? (WeightND ? 512u : 896u) : 512u;
            constexpr uint32_t KS = 128u;
            const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
            constexpr uint8_t fa_fracs = static_cast<uint8_t>(HEAD_DIM >> 4);  // 8
            const uint8_t beta_fracs = static_cast<uint8_t>(p.N_pad >> 4);    // 1..6
            const uint32_t k_iters = dev_ceil_div(p.H, KC);
            const uint16_t full_k_pairs = static_cast<uint16_t>(p.H >> 6);

            __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
            __gm__ const uint8_t* sw_beta   = to_gm_ptr<const uint8_t>(p.w_beta_scale);

            const uint64_t a_slot   = static_cast<uint64_t>(m_pad) * KC;
            const uint64_t wfa_slot = static_cast<uint64_t>(HEAD_DIM) * KC;
            const uint64_t wb_slot  = static_cast<uint64_t>(p.N_pad) * KC;
            const uint64_t sc_base  = 2ull * (a_slot + wfa_slot + wb_slot);
            const uint64_t sa_bytes =
                ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);
            const uint64_t swfa_bytes =
                ((static_cast<uint64_t>(HEAD_DIM) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);

            __cbuf__ fp8*  a0   = l1_ptr<fp8>(0ull);
            __cbuf__ fp8*  a1   = l1_ptr<fp8>(a_slot);
            __cbuf__ fp8*  wfa0 = l1_ptr<fp8>(2ull * a_slot);
            __cbuf__ fp8*  wfa1 = l1_ptr<fp8>(2ull * a_slot + wfa_slot);
            __cbuf__ fp8*  wb0  = l1_ptr<fp8>(2ull * a_slot + 2ull * wfa_slot);
            __cbuf__ fp8*  wb1  = l1_ptr<fp8>(2ull * a_slot + 2ull * wfa_slot + wb_slot);
            __cbuf__ e8m0* sa0  = l1_ptr<e8m0>(sc_base);
            __cbuf__ e8m0* swfa = l1_ptr<e8m0>(sc_base + sa_bytes);
            __cbuf__ e8m0* swb  = l1_ptr<e8m0>(sc_base + sa_bytes + swfa_bytes);

            // Prologue: preload full-K scales + k_iter=0 (A, W_fa, W_beta)
            {
                const uint32_t kc0 = (p.H < KC) ? p.H : KC;
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    wfa0, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, kc0, p.H, w_l2_mode);
                aic_mxfp8_load_w_data_only<WeightND, true>(
                    wb0, w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, 0u, kc0, p.H, w_l2_mode);
                aic_mxfp8_load_scale_dn2nz(swfa, sw_fa, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
                aic_mxfp8_load_scale_dn2nz(swb, sw_beta, p.w_beta_head_offset, p.N, 0u, p.H, p.H, w_l2_mode);
                aic_mxfp8_load_scale_dn2nz(sa0, x_sc_row_base, 0u, m_valid, 0u, p.H, p.H, a_l2_mode);
                aic_mxfp8_load_a_data_only<true, AIsNZ>(
                    a0, x_fp8_row_base, m_valid, m_pad, 0u, kc0, p.H, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
            }

            uint32_t l0_step = 0u;
            for (uint32_t ki = 0u; ki < k_iters; ++ki) {
                const uint32_t cur_l1 = ki & 1u;
                const uint32_t nxt_l1 = cur_l1 ^ 1u;
                const uint32_t k_off  = ki * KC;
                const uint32_t rem_k  = p.H - k_off;
                const uint32_t kc_cur = (rem_k < KC) ? rem_k : KC;

                if (ki + 1u < k_iters) {
                    if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
                    const uint32_t k_nxt   = k_off + KC;
                    const uint32_t rem_nxt = p.H - k_nxt;
                    const uint32_t kc_nxt  = (rem_nxt < KC) ? rem_nxt : KC;
                    __cbuf__ fp8* a_nxt   = (nxt_l1 == 0u) ? a0   : a1;
                    __cbuf__ fp8* wfa_nxt = (nxt_l1 == 0u) ? wfa0 : wfa1;
                    __cbuf__ fp8* wb_nxt  = (nxt_l1 == 0u) ? wb0  : wb1;
                    aic_mxfp8_load_w_data_only<WeightND, true>(
                        wfa_nxt, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, kc_nxt, p.H, w_l2_mode);
                    aic_mxfp8_load_w_data_only<WeightND, true>(
                        wb_nxt, w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, k_nxt, kc_nxt, p.H, w_l2_mode);
                    aic_mxfp8_load_a_data_only<true, AIsNZ>(
                        a_nxt, x_fp8_row_base, m_valid, m_pad, k_nxt, kc_nxt, p.H, a_l2_mode);
                    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
                }

                pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
                __cbuf__ fp8* a_cur   = (cur_l1 == 0u) ? a0   : a1;
                __cbuf__ fp8* wfa_cur = (cur_l1 == 0u) ? wfa0 : wfa1;
                __cbuf__ fp8* wb_cur  = (cur_l1 == 0u) ? wb0  : wb1;

                const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
                for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
                    const uint32_t ks_off   = ks_i * KS;
                    const uint32_t ks_len   = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
                    const uint8_t  ks_fracs = static_cast<uint8_t>(ks_len >> 5);
                    const uint16_t ks_f0    = static_cast<uint16_t>(ks_off >> 5);
                    const uint16_t ks_p0    = static_cast<uint16_t>((k_off + ks_off) >> 6);
                    const uint8_t  ks_pairs = static_cast<uint8_t>(ks_len >> 6);
                    const uint32_t cur_l0   = l0_step & 1u;
                    const uint64_t l0a_off  = static_cast<uint64_t>(cur_l0) * CubeMem::L0A_SLOT_BYTES;
                    const uint64_t l0b_fa_off = static_cast<uint64_t>(cur_l0) * CubeMem::L0B_SLOT_BYTES;
                    const uint64_t l0b_b_off  = l0b_fa_off + 16384ull;  // [0..16KB)=W_fa(128x128), [16..28KB)=W_beta(<=96x128)
                    __ca__ fp8* l0a_p    = l0a_ptr<fp8>(l0a_off);
                    __cb__ fp8* l0b_fa_p = l0b_ptr<fp8>(l0b_fa_off);
                    __cb__ fp8* l0b_b_p  = l0b_ptr<fp8>(l0b_b_off);

                    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
                    asc_copy_l12l0a(
                        l0a_p, a_cur, 0u, ks_f0, m_fracs, ks_fracs,
                        static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
                    asc_copy_l12l0a_mx(
                        l0a_off >> 4, sa0, 0u, ks_p0, m_fracs, ks_pairs,
                        full_k_pairs, static_cast<uint16_t>(ks_pairs));
                    asc_copy_l12l0b(
                        l0b_fa_p, wfa_cur, 0u, ks_f0, fa_fracs, ks_fracs,
                        static_cast<int16_t>(fa_fracs), static_cast<uint16_t>(fa_fracs));
                    asc_copy_l12l0b_mx(
                        l0b_fa_off >> 4, swfa, 0u, ks_p0, fa_fracs, ks_pairs,
                        full_k_pairs, static_cast<uint16_t>(ks_pairs));
                    asc_copy_l12l0b(
                        l0b_b_p, wb_cur, 0u, ks_f0, beta_fracs, ks_fracs,
                        static_cast<int16_t>(beta_fracs), static_cast<uint16_t>(beta_fracs));
                    asc_copy_l12l0b_mx(
                        l0b_b_off >> 4, swb, 0u, ks_p0, beta_fracs, ks_pairs,
                        full_k_pairs, static_cast<uint16_t>(ks_pairs));
                    pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

                    pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
                    const bool init_c = (l0_step == 0u);
                    asc_mmad_mx(
                        l0c_fa, l0a_p, l0b_fa_p,
                        static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(HEAD_DIM),
                        asc_unit_flag_mode::DISABLE, true, false, init_c);
                    asc_mmad_mx(
                        l0c_beta, l0a_p, l0b_b_p,
                        static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(p.N_pad),
                        asc_unit_flag_mode::DISABLE, true, false, init_c);
                    pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                    l0_step += 1u;
                }
                if (ki + 2u < k_iters) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }

            pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
            if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
            if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
            pipe_sync<PIPE_M, PIPE_FIX>(0u);

            asc_copy_l0c2gm(
                ws_beta_row_base, l0c_beta,
                static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
                p.N_pad, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16,
                asc_relu_pre_mode::NONE,
                false, true, false, false);
            __cbuf__ bf16* fa_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
            asc_copy_l0c2l1(
                fa_res_l1, l0c_fa,
                static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
                m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16,
                asc_relu_pre_mode::NONE,
                false, false, false, false);
            if constexpr (SaveFaTmp) {
                asc_copy_l0c2gm(
                    ws_fa_tmp_gm, l0c_fa,
                    static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
                    HEAD_DIM, static_cast<uint16_t>(m_pad),
                    asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                    asc_unit_flag_mode::DISABLE,
                    asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            }
            pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
            pipe_sync<PIPE_FIX, PIPE_M>(0u);

            const uint32_t fb_n = (SaveFaTmp && fb_heads_end > 0u && fb_heads_end < p.N) ? fb_heads_end : p.N;
#if CCE_MEGA_KDA_TU_ROLE == 2
            if (p.fb_is_nd != 0u) {
                aic_run_fb_128_impl<true, true, true>(
                    p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
            } else {
                aic_run_fb_128_impl<false, true, true>(
                    p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
            }
#else
            if (p.fb_is_nd != 0u) {
                aic_run_fb_128_impl<true, true>(
                    p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
            } else {
                aic_run_fb_128_impl<false, true>(
                    p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
            }
#endif
            return;
        }

        // General fallback (N_pad > 96 or H > 8192): sequential Beta -> Fa
        __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
        __gm__ const uint8_t* sw_beta   = to_gm_ptr<const uint8_t>(p.w_beta_scale);
        aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
            l0c_fa, x_fp8_row_base, x_sc_row_base, w_beta_gm, sw_beta,
            m_valid, m_pad, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total,
            0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode);
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            ws_beta_row_base, l0c_fa,
            static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
            p.N_pad, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }

    // 2. Fa = (X, SX) @ (W_fa, SW_fa)^T -> FixPipe BF16 to fa_res_l1 (+ ws_fa_tmp if SaveFaTmp)
    aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
        l0c_fa, x_fp8_row_base, x_sc_row_base, w_fa_gm, sw_fa,
        m_valid, m_pad, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode,
        0u, 0u, preload_mode, false, nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags, a_nz_m_stride);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);

    __cbuf__ bf16* fa_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    asc_copy_l0c2l1(
        fa_res_l1, l0c_fa,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
        m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, false, false, false);
    if constexpr (SaveFaTmp) {
        asc_copy_l0c2gm(
            ws_fa_tmp_gm, l0c_fa,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
            HEAD_DIM, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
    }
    pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);

    // 3. Fb (BF16 ND or FRACTAL_NZ) reading resident fa_res_l1 -> ws_decay
    const uint32_t fb_n = (SaveFaTmp && fb_heads_end > 0u && fb_heads_end < p.N) ? fb_heads_end : p.N;
    if (p.fb_is_nd != 0u) {
        aic_run_fb_128_impl<true, true>(
            p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
    } else {
        aic_run_fb_128_impl<false, true>(
            p, nullptr, ws_decay_row_base, 0u, fb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
    }
}

#if CCE_MEGA_KDA_TU_ROLE == 2
// =============================================================================
// Wave-D1 Triple-Fused Aux (M=128): Single-K-Walk (Beta + Fa + Ga) -> L1-Fused (Fb + Gb)
//   - Allows 3 Aux cores (C29, C30, C31 @ M=128 each = 384 exact!) to handle ALL Aux for M=384,
//     freeing 29 full QKV cores (27x10f + 2x9f = 288f exact, 100% Dual-M 192+192, 0f QKV steal!)
//   - L1 (KC=512, KS=128): 2*(128+128+128+16)*512 = 400 KB + 87.5 KB full-K scales = 487.5 KB <= 512 KB!
//   - L0C: Fa [0..64K) + Ga [64K..128K) + Beta [128K..136K) = 136 KB <= 256 KB!
//   - L1-resident Fa [352..384K) & Ga [384..416K) feed Fb & Gb directly via 6-slot unit_flag ring (0 GM roundtrip!)
// =============================================================================
static __aicore__ inline void aic_mxfp8_load_scale_dn2nz_nopara(
    __cbuf__ e8m0* s_dst,
    __gm__ const uint8_t* s_gm,
    uint32_t row0,
    uint32_t row_valid,
    uint32_t k_off,
    uint32_t kc,
    uint32_t k_full,
    asc_load_l2_cache_mode l2_mode
) {
    const uint32_t k_scale_full = k_full >> 5;
    const uint16_t k_pairs = static_cast<uint16_t>(kc >> 6);
    asc_copy_gm2l1_dn2nz(
        reinterpret_cast<__cbuf__ uint16_t*>(s_dst),
        reinterpret_cast<__gm__ uint16_t*>(const_cast<__gm__ uint8_t*>(
            s_gm + static_cast<uint64_t>(row0) * k_scale_full + (k_off >> 5))),
        static_cast<uint64_t>(k_scale_full),
        l2_mode,
        k_pairs,
        row_valid,
        0ull,
        false);
}

template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_triple_aux_m128_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8_row_base,
    __gm__ const uint8_t* x_sc_row_base,
    __gm__ bf16* ws_beta_row_base,
    __gm__ bf16* ws_decay_row_base,
    __gm__ bf16* ws_gate_row_base,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode
#if MKDA_ENABLE_TP
    , bool aux_prewarmed = false
    , uint32_t k_wait_iter = 0u
    , uint32_t k_wait_fid = 7u
#endif
) {
    if ASC_IS_AIC {
#if MKDA_ENABLE_TP
    if (aux_prewarmed) {
        pipe_barrier(PIPE_MTE2);
    }
#endif
    constexpr uint32_t M_TILE = 128u;
    constexpr uint32_t KC     = 512u;
    MKDA_ASSERT_VALID_ND_KC(KC);
    constexpr uint32_t KS     = 128u;
    constexpr uint8_t  M_FRACS  = static_cast<uint8_t>(M_TILE >> 4);    // 8
    constexpr uint8_t  FA_FRACS = static_cast<uint8_t>(HEAD_DIM >> 4);  // 8
    const uint8_t  beta_fracs   = static_cast<uint8_t>(p.N_pad >> 4);   // 1
    const uint32_t k_iters      = p.H >> 9;
    const uint16_t full_k_pairs = static_cast<uint16_t>(p.H >> 6);

    __gm__ const fp8*     w_fa_gm   = to_gm_ptr<const fp8>(p.w_fa);
    __gm__ const uint8_t* sw_fa_gm  = to_gm_ptr<const uint8_t>(p.w_fa_scale);
    __gm__ const fp8*     w_ga_gm   = to_gm_ptr<const fp8>(p.w_gate_a);
    __gm__ const uint8_t* sw_ga_gm  = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);
    __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
    __gm__ const uint8_t* sw_b_gm   = to_gm_ptr<const uint8_t>(p.w_beta_scale);

    __cc__ float* l0c_fa   = l0c_ptr<float>(0ull);
    __cc__ float* l0c_ga   = l0c_ptr<float>(65536ull);
    __cc__ float* l0c_beta = l0c_ptr<float>(131072ull);

    constexpr uint64_t A_SLOT   = static_cast<uint64_t>(M_TILE) * KC;    // 64 KB
    constexpr uint64_t WFA_SLOT = static_cast<uint64_t>(HEAD_DIM) * KC;  // 64 KB
    constexpr uint64_t WGA_SLOT = static_cast<uint64_t>(HEAD_DIM) * KC;  // 64 KB
    const uint64_t wb_slot      = static_cast<uint64_t>(p.N_pad) * KC;   //  8 KB
    const uint64_t sc_base      = 2ull * (A_SLOT + WFA_SLOT + WGA_SLOT + wb_slot);
    const uint64_t sa_bytes     = ((static_cast<uint64_t>(M_TILE) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);
    const uint64_t sw128_bytes  = ((static_cast<uint64_t>(HEAD_DIM) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);

    __cbuf__ fp8*  a0   = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  a1   = l1_ptr<fp8>(A_SLOT);
    __cbuf__ fp8*  wfa0 = l1_ptr<fp8>(2ull * A_SLOT);
    __cbuf__ fp8*  wfa1 = l1_ptr<fp8>(2ull * A_SLOT + WFA_SLOT);
    __cbuf__ fp8*  wga0 = l1_ptr<fp8>(2ull * A_SLOT + 2ull * WFA_SLOT);
    __cbuf__ fp8*  wga1 = l1_ptr<fp8>(2ull * A_SLOT + 2ull * WFA_SLOT + WGA_SLOT);
    __cbuf__ fp8*  wb0  = l1_ptr<fp8>(2ull * A_SLOT + 2ull * WFA_SLOT + 2ull * WGA_SLOT);
    __cbuf__ fp8*  wb1  = l1_ptr<fp8>(2ull * A_SLOT + 2ull * WFA_SLOT + 2ull * WGA_SLOT + wb_slot);
    __cbuf__ e8m0* sa0  = l1_ptr<e8m0>(sc_base);
    __cbuf__ e8m0* swfa = l1_ptr<e8m0>(sc_base + sa_bytes);
    __cbuf__ e8m0* swga = l1_ptr<e8m0>(sc_base + sa_bytes + sw128_bytes);
    __cbuf__ e8m0* swb  = l1_ptr<e8m0>(sc_base + sa_bytes + 2ull * sw128_bytes);

    // Prologue: full-K scales + ki=0 (W_fa, W_ga, W_beta, A)
    if constexpr (WeightND) {
        static_assert(M_TILE == HEAD_DIM, "ND Aux SPR coalescing assumes M_TILE == HEAD_DIM");
        // Group all 4 full-K scale DN2NZ loads (shared full_k_pairs -> 1 MOV_SPR_XN instead of 4),
        // then all 3 x 128-row ND2NZ loads (wfa0, wga0, a0 -> 1 MOV_SPR_XN instead of 3),
        // and finish on wb0 (p.N_pad -> 1 MOV_SPR_XN) so even ki=0 starts with MTE2_NZ_PARA == p.N_pad.
        aic_mxfp8_load_scale_dn2nz(swfa, sw_fa_gm, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz_nopara(swga, sw_ga_gm, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz_nopara(swb,  sw_b_gm,  p.w_beta_head_offset, p.N, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz_nopara(sa0,  x_sc_row_base, 0u, M_TILE, 0u, p.H, p.H, a_l2_mode);
        aic_mxfp8_load_w_data_only<true, true>(wfa0, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, KC, p.H, w_l2_mode);
        aic_mxfp8_load_w_data_only<true, false>(wga0, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, KC, p.H, w_l2_mode);
        aic_mxfp8_load_a_data_only<false, false>(a0, x_fp8_row_base, M_TILE, M_TILE, 0u, KC, p.H, a_l2_mode);
        aic_mxfp8_load_w_data_only<true, true>(wb0,  w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, 0u, KC, p.H, w_l2_mode);
    } else {
        aic_mxfp8_load_w_data_only<WeightND, true>(wfa0, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, KC, p.H, w_l2_mode);
        aic_mxfp8_load_w_data_only<WeightND, true>(wga0, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, KC, p.H, w_l2_mode);
        aic_mxfp8_load_w_data_only<WeightND, true>(wb0,  w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, 0u, KC, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(swfa, sw_fa_gm, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(swga, sw_ga_gm, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(swb,  sw_b_gm,  p.w_beta_head_offset, p.N, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(sa0,  x_sc_row_base, 0u, M_TILE, 0u, p.H, p.H, a_l2_mode);
        aic_mxfp8_load_a_data_only<true, false>(a0, x_fp8_row_base, M_TILE, M_TILE, 0u, KC, p.H, a_l2_mode);
    }
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    constexpr uint64_t L0B_FA_OFF = 0ull;
    constexpr uint64_t L0B_B_OFF  = 16384ull;
    constexpr uint64_t L0B_GA_OFF = CubeMem::L0B_SLOT_BYTES;
    __cb__ fp8* l0b_fa_p = l0b_ptr<fp8>(L0B_FA_OFF);
    __cb__ fp8* l0b_b_p  = l0b_ptr<fp8>(L0B_B_OFF);
    __cb__ fp8* l0b_ga_p = l0b_ptr<fp8>(L0B_GA_OFF);

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off  = ki * KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
#if MKDA_ENABLE_TP
            if (k_wait_iter != 0u && (ki + 1u == k_wait_iter)) {
                aic_wait_2aiv<PIPE_S>(k_wait_fid);
                pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            }
#endif
            const uint32_t k_nxt = k_off + KC;
            if constexpr (WeightND) {
                // Alternate wb <-> {wfa, wga, a} by iteration parity so each K-step emits
                // only 1 MOV_SPR_XN (MTE2_NZ_PARA) instead of 4, letting all 3 x 64 KB DMAs overlap!
                if (cur_l1 == 0u) {
                    // Even ki (nxt_l1 == 1): MTE2_NZ_PARA is already p.N_pad from Prologue / prev odd ki
                    aic_mxfp8_load_w_data_only<true, false>(wb1,  w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, k_nxt, KC, p.H, w_l2_mode);
                    aic_mxfp8_load_w_data_only<true, true>(wfa1, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                    aic_mxfp8_load_w_data_only<true, false>(wga1, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                    aic_mxfp8_load_a_data_only<false, false>(a1, x_fp8_row_base, M_TILE, M_TILE, k_nxt, KC, p.H, a_l2_mode);
                } else {
                    // Odd ki (nxt_l1 == 0): MTE2_NZ_PARA is already HEAD_DIM (128) from prev even ki
                    aic_mxfp8_load_w_data_only<true, false>(wfa0, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                    aic_mxfp8_load_w_data_only<true, false>(wga0, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                    aic_mxfp8_load_a_data_only<false, false>(a0, x_fp8_row_base, M_TILE, M_TILE, k_nxt, KC, p.H, a_l2_mode);
                    aic_mxfp8_load_w_data_only<true, true>(wb0,  w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, k_nxt, KC, p.H, w_l2_mode);
                }
            } else {
                __cbuf__ fp8* a_nxt   = (nxt_l1 == 0u) ? a0   : a1;
                __cbuf__ fp8* wfa_nxt = (nxt_l1 == 0u) ? wfa0 : wfa1;
                __cbuf__ fp8* wga_nxt = (nxt_l1 == 0u) ? wga0 : wga1;
                __cbuf__ fp8* wb_nxt  = (nxt_l1 == 0u) ? wb0  : wb1;
                aic_mxfp8_load_w_data_only<WeightND, true>(wfa_nxt, w_fa_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                aic_mxfp8_load_w_data_only<WeightND, true>(wga_nxt, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, KC, p.H, w_l2_mode);
                aic_mxfp8_load_w_data_only<WeightND, true>(wb_nxt,  w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, k_nxt, KC, p.H, w_l2_mode);
                aic_mxfp8_load_a_data_only<WeightND, false>(a_nxt, x_fp8_row_base, M_TILE, M_TILE, k_nxt, KC, p.H, a_l2_mode);
            }
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8* a_cur   = (cur_l1 == 0u) ? a0   : a1;
        __cbuf__ fp8* wfa_cur = (cur_l1 == 0u) ? wfa0 : wfa1;
        __cbuf__ fp8* wga_cur = (cur_l1 == 0u) ? wga0 : wga1;
        __cbuf__ fp8* wb_cur  = (cur_l1 == 0u) ? wb0  : wb1;

        for (uint32_t ks_i = 0u; ks_i < 4u; ++ks_i) {
            const uint32_t ks_off = ks_i * KS;
            const uint16_t ks_f0  = static_cast<uint16_t>(ks_off >> 5);
            const uint16_t ks_p0  = static_cast<uint16_t>((k_off + ks_off) >> 6);
            const uint32_t cur_l0 = l0_step & 1u;
            const uint64_t l0a_off = static_cast<uint64_t>(cur_l0) * CubeMem::L0A_SLOT_BYTES;
            __ca__ fp8* l0a_p = l0a_ptr<fp8>(l0a_off);
            const bool init_c = (l0_step == 0u);

            if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(2u);
            asc_copy_l12l0a(l0a_p, a_cur, 0u, ks_f0, M_FRACS, 4u, static_cast<int16_t>(M_FRACS), static_cast<uint16_t>(M_FRACS));
            asc_copy_l12l0a_mx(l0a_off >> 4, sa0, 0u, ks_p0, M_FRACS, 2u, full_k_pairs, 2u);
            asc_copy_l12l0b(l0b_fa_p, wfa_cur, 0u, ks_f0, FA_FRACS, 4u, static_cast<int16_t>(FA_FRACS), static_cast<uint16_t>(FA_FRACS));
            asc_copy_l12l0b_mx(L0B_FA_OFF >> 4, swfa, 0u, ks_p0, FA_FRACS, 2u, full_k_pairs, 2u);
            asc_copy_l12l0b(l0b_b_p, wb_cur, 0u, ks_f0, beta_fracs, 4u, static_cast<int16_t>(beta_fracs), static_cast<uint16_t>(beta_fracs));
            asc_copy_l12l0b_mx(L0B_B_OFF >> 4, swb, 0u, ks_p0, beta_fracs, 2u, full_k_pairs, 2u);
            pipe_arrive<PIPE_MTE1, PIPE_M>(2u);

            if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>(3u);
            asc_copy_l12l0b(l0b_ga_p, wga_cur, 0u, ks_f0, FA_FRACS, 4u, static_cast<int16_t>(FA_FRACS), static_cast<uint16_t>(FA_FRACS));
            asc_copy_l12l0b_mx(L0B_GA_OFF >> 4, swga, 0u, ks_p0, FA_FRACS, 2u, full_k_pairs, 2u);
            pipe_arrive<PIPE_MTE1, PIPE_M>(3u);

            pipe_wait<PIPE_MTE1, PIPE_M>(2u);
            asc_mmad_mx(l0c_fa, l0a_p, l0b_fa_p, M_TILE, KS, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, init_c);
            asc_mmad_mx(l0c_beta, l0a_p, l0b_b_p, M_TILE, KS, static_cast<uint16_t>(p.N_pad), asc_unit_flag_mode::DISABLE, true, false, init_c);
            pipe_arrive<PIPE_M, PIPE_MTE1>(2u);

            pipe_wait<PIPE_MTE1, PIPE_M>(3u);
            asc_mmad_mx(l0c_ga, l0a_p, l0b_ga_p, M_TILE, KS, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, init_c);
            pipe_arrive<PIPE_M, PIPE_MTE1>(3u);
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }
        if (ki + 2u < k_iters) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(2u);
    pipe_wait<PIPE_M, PIPE_MTE1>(3u);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);

    // FixPipe: Beta -> GM, Fa -> L1 [352..384 KB), Ga -> L1 [384..416 KB) (ZERO GM roundtrip!)
    asc_copy_l0c2gm(
        ws_beta_row_base, l0c_beta,
        static_cast<uint16_t>(p.N_pad), M_TILE, p.N_pad, M_TILE,
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    constexpr uint64_t GA_RES_L1_OFF = CubeMem::AUX_FA_RES_L1_OFF + 32768ull;
    asc_copy_l0c2l1(
        l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF), l0c_fa,
        HEAD_DIM, M_TILE, M_TILE * FRACTAL_W, M_TILE,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, false, false, false);
    asc_copy_l0c2l1(
        l1_ptr<bf16>(GA_RES_L1_OFF), l0c_ga,
        HEAD_DIM, M_TILE, M_TILE * FRACTAL_W, M_TILE,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, false, false, false);
    pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);

    // L1-Fused Fb (6-slot W ring [0..192 KB) + hardware unit_flag, reading Fa at 352 KB)
    if (p.fb_is_nd != 0u) {
        aic_run_proj128_fast_impl<true, true>(
            nullptr, to_gm_ptr<const bf16>(p.w_fb), ws_decay_row_base,
            p.w_fb_head_offset, p.w_fb_n_total, p.P,
            0u, p.N, M_TILE, M_TILE, 0u, 1u, w_l2_mode, CubeMem::AUX_FA_RES_L1_OFF);
    } else {
        aic_run_proj128_fast_impl<false, true>(
            nullptr, to_gm_ptr<const bf16>(p.w_fb), ws_decay_row_base,
            p.w_fb_head_offset, p.w_fb_n_total, p.P,
            0u, p.N, M_TILE, M_TILE, 0u, 1u, w_l2_mode, CubeMem::AUX_FA_RES_L1_OFF);
    }
    // L1-Fused Gb (6-slot W ring [0..192 KB) + hardware unit_flag, reading Ga at 384 KB)
    if (p.gate_b_is_nd != 0u) {
        aic_run_proj128_fast_impl<true, true>(
            nullptr, to_gm_ptr<const bf16>(p.w_gate_b), ws_gate_row_base,
            p.w_gate_b_head_offset, p.w_gate_b_n_total, p.P,
            0u, p.N, M_TILE, M_TILE, 0u, 1u, w_l2_mode, GA_RES_L1_OFF);
    } else {
        aic_run_proj128_fast_impl<false, true>(
            nullptr, to_gm_ptr<const bf16>(p.w_gate_b), ws_gate_row_base,
            p.w_gate_b_head_offset, p.w_gate_b_n_total, p.P,
            0u, p.N, M_TILE, M_TILE, 0u, 1u, w_l2_mode, GA_RES_L1_OFF);
    }
    }
}
#endif  // CCE_MEGA_KDA_TU_ROLE == 2

// Self-contained K-slice ZBAIC StreamO helper for M8-V6 (supports k_start, c_init, wait_c0_id,
// a_k_full_override, and early PIPE_MTE1->PIPE_MTE2 release; zero conflict with feat/v6.3 StreamO!)

template <bool WeightND = false, bool AIsNZ = false>
static __aicore__ __attribute__((noinline)) void aic_mxfp8_oproj_slice_zbaic_to_l0c(
    __cc__ float* l0c_dst,
    __gm__ const fp8* a_gm_row_base,
    __gm__ const uint8_t* sa_gm_row_base,
    __gm__ const fp8* w_gm,
    __gm__ const uint8_t* sw_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    uint32_t n0,
    uint32_t n_pad_tile,
    uint32_t n_pad_total,
    uint32_t k_full,
    uint32_t w_k_full,
    uint32_t w_k_offset,
    uint32_t chunk1_k,
    uint32_t chunk2_k,
    uint32_t c1_id,
    uint32_t c2_id,
    bool c1_use_zbaic,
    bool c2_use_zbaic,
    bool wait_before_mmad,
    bool tight_sync,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    bool w0_preloaded,
    uint32_t a_k_full_override = 0u,
    uint32_t k_start = 0u,
    bool c_init = true,
    int32_t wait_c0_id = -1,
    bool c0_use_zbaic = true
) {
    if ASC_IS_AIC {
    constexpr uint32_t KC = 512u;
    constexpr uint16_t KS_LEN = 128u;
    constexpr uint8_t  KS_FRACS = 4u;
    constexpr uint8_t  KS_PAIRS = 2u;
    const uint32_t a_k_full = (a_k_full_override != 0u) ? a_k_full_override : k_full;
    const uint16_t sc_b_stride = static_cast<uint16_t>(k_full >> 6);
    const uint32_t k_iters = k_full / KC;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    const uint8_t n_fracs = static_cast<uint8_t>(n_pad_tile >> 4);

    const uint64_t a_slot  = static_cast<uint64_t>(m_pad) * KC;
    const uint64_t b_slot  = static_cast<uint64_t>(n_pad_tile) * KC;
    // Full-k_full sa_chunk_cap supports arbitrary 2-chunk or 3-chunk splits up to 96h (L1=487 KB <= 512 KB @ m_pad<=96, nt<=224)!
    const uint64_t sa_chunk_cap = ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_full >> 5) + 511ull) & ~511ull);
    __cbuf__ fp8*  a0  = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  a1  = l1_ptr<fp8>(a_slot);
    __cbuf__ fp8*  b0  = l1_ptr<fp8>(2ull * a_slot);
    __cbuf__ fp8*  b1  = l1_ptr<fp8>(2ull * a_slot + b_slot);
    __cbuf__ e8m0* sa0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot));
    __cbuf__ e8m0* sa1 = l1_ptr<e8m0>(2ull * (a_slot + b_slot) + sa_chunk_cap);
    __cbuf__ e8m0* sb0 = l1_ptr<e8m0>(2ull * (a_slot + b_slot + sa_chunk_cap));

    const uint32_t c0_end_k = (chunk1_k < k_full) ? chunk1_k : ((chunk2_k < k_full) ? chunk2_k : k_full);
    const uint32_t c1_end_k = (chunk2_k < k_full) ? chunk2_k : k_full;

    if (!w0_preloaded) {
        aic_mxfp8_load_w_data_only<WeightND, true>(
            b0, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total, w_k_offset, KC, w_k_full, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(
            sb0, sw_gm, n0, n_pad_tile, w_k_offset, k_full, w_k_full, w_l2_mode);
    }
    if (wait_c0_id >= 0) {
        if (c0_use_zbaic) {
            aic_wait_oproj_chunk_zbaic(static_cast<uint32_t>(wait_c0_id));
        } else {
            aic_wait_oproj_chunk_from_aiv(static_cast<uint32_t>(wait_c0_id), tight_sync);
            if (tight_sync) pipe_sync<PIPE_S, PIPE_MTE2>(0u);
        }
    }
    aic_mxfp8_load_scale_dn2nz(sa0, sa_gm_row_base, 0u, m_valid, k_start, c0_end_k, a_k_full, a_l2_mode);
    if constexpr (WeightND && AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
    } else if constexpr (!AIsNZ) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    }
    aic_mxfp8_load_a_data_only<false, AIsNZ>(
        a0, a_gm_row_base, m_valid, m_pad, k_start, KC, a_k_full, a_l2_mode);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);

    uint32_t cur_sa_slot = 0u;
    uint32_t cur_sa_k0   = 0u;
    uint16_t sc_a_stride = static_cast<uint16_t>(c0_end_k >> 6);

    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_cur  = ki * KC;
        const uint32_t k_nxt  = (ki + 1u) * KC;
        const bool has_nxt    = (ki + 1u < k_iters);
        const bool wait_c1    = has_nxt && (k_nxt == chunk1_k);
        const bool wait_c2    = has_nxt && (k_nxt == chunk2_k);
        const bool is_bnd     = wait_c1 || wait_c2;

        __cbuf__ fp8* a_nxt = (nxt_l1 == 0u) ? a0 : a1;
        __cbuf__ fp8* b_nxt = (nxt_l1 == 0u) ? b0 : b1;
        __cbuf__ e8m0* sa_cur = (cur_sa_slot == 0u) ? sa0 : sa1;
        __cbuf__ e8m0* sa_nxt = (cur_sa_slot == 0u) ? sa1 : sa0;

        if (has_nxt) {
            if (ki >= 1u) {
                pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            }
            aic_mxfp8_load_w_data_only<WeightND, (WeightND && !AIsNZ)>(
                b_nxt, w_gm, n0, n_pad_tile, n_pad_tile, n_pad_total,
                w_k_offset + k_nxt, KC, w_k_full, w_l2_mode);
            if (!is_bnd) {
                aic_mxfp8_load_a_data_only<(WeightND && !AIsNZ), AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_start + k_nxt, KC, a_k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            } else if (wait_before_mmad) {
                const uint32_t cid = wait_c1 ? c1_id : c2_id;
                const bool use_zb  = wait_c1 ? c1_use_zbaic : c2_use_zbaic;
                const uint32_t nxt_sa_len = wait_c1 ? (c1_end_k - k_nxt) : (k_full - k_nxt);
                if (use_zb) {
                    aic_wait_oproj_chunk_zbaic(cid);
                } else {
                    aic_wait_oproj_chunk_from_aiv(cid, tight_sync);
                    if (tight_sync) pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_start + k_nxt, nxt_sa_len, a_k_full, a_l2_mode);
                if constexpr (WeightND && AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                } else if constexpr (!AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
                }
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_start + k_nxt, KC, a_k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            }
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8* a_cur = (cur_l1 == 0u) ? a0 : a1;
        __cbuf__ fp8* b_cur = (cur_l1 == 0u) ? b0 : b1;
        const uint16_t a_p0 = static_cast<uint16_t>((k_cur - cur_sa_k0) >> 6);
        const uint16_t b_p0 = static_cast<uint16_t>(ki * 8u);

        if (ki == 0u) {
            if (c_init) {
                aic_mxfp8_ks_step_fixed<0u, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, sc_a_stride, sc_b_stride);
            } else {
                aic_mxfp8_ks_step_fixed<0u, false, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 0u, 0u, 0u, sc_a_stride, sc_b_stride);
            }
            aic_mxfp8_ks_step_fixed<1u, false, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, 2u, 2u, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, 4u, 4u, sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, 6u, 6u, sc_a_stride, sc_b_stride);
            }
        } else {
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 0u, a_p0, b_p0, sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<1u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 4u, static_cast<uint16_t>(a_p0 + 2u),
                static_cast<uint16_t>(b_p0 + 2u), sc_a_stride, sc_b_stride);
            aic_mxfp8_ks_step_fixed<0u, true, false>(
                l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                KS_LEN, KS_FRACS, KS_PAIRS, 8u, static_cast<uint16_t>(a_p0 + 4u),
                static_cast<uint16_t>(b_p0 + 4u), sc_a_stride, sc_b_stride);
            if (ki + 2u < k_iters) {
                aic_mxfp8_ks_step_fixed<1u, true, false, true>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, static_cast<uint16_t>(a_p0 + 6u),
                    static_cast<uint16_t>(b_p0 + 6u), sc_a_stride, sc_b_stride, cur_l1);
            } else {
                aic_mxfp8_ks_step_fixed<1u, true, false>(
                    l0c_dst, a_cur, sa_cur, b_cur, sb0, m_pad, n_pad_tile, m_fracs, n_fracs,
                    KS_LEN, KS_FRACS, KS_PAIRS, 12u, static_cast<uint16_t>(a_p0 + 6u),
                    static_cast<uint16_t>(b_p0 + 6u), sc_a_stride, sc_b_stride);
            }
        }

        if (is_bnd) {
            const uint32_t nxt_sa_len = wait_c1 ? (c1_end_k - k_nxt) : (k_full - k_nxt);
            if (!wait_before_mmad) {
                const uint32_t cid = wait_c1 ? c1_id : c2_id;
                const bool use_zb  = wait_c1 ? c1_use_zbaic : c2_use_zbaic;
                if (use_zb) {
                    aic_wait_oproj_chunk_zbaic(cid);
                } else {
                    aic_wait_oproj_chunk_from_aiv(cid, tight_sync);
                    if (tight_sync) pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                aic_mxfp8_load_scale_dn2nz(sa_nxt, sa_gm_row_base, 0u, m_valid, k_start + k_nxt, nxt_sa_len, a_k_full, a_l2_mode);
                if constexpr (WeightND && AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(n_pad_tile), 0u);
                } else if constexpr (!AIsNZ) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
                }
                aic_mxfp8_load_a_data_only<false, AIsNZ>(
                    a_nxt, a_gm_row_base, m_valid, m_pad, k_start + k_nxt, KC, a_k_full, a_l2_mode);
                pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
            }
            cur_sa_slot ^= 1u;
            cur_sa_k0   = k_nxt;
            sc_a_stride = static_cast<uint16_t>(nxt_sa_len >> 6);
        }
    }

    // Release L1 to next stage's MTE2 immediately after final L1->L0 read (before draining final 2 MMADs!)
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_wait<PIPE_M, PIPE_MTE1>(1u);
    pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    }
}


template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_run_lowrank_gate_beta_tile_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8_row_base,
    __gm__ const uint8_t* x_sc_row_base,
    __gm__ bf16* ws_beta_row_base,
    __gm__ bf16* ws_gate_row_base,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t gb_heads_end = 0u
) {
    const uint32_t gb_n = (gb_heads_end > 0u && gb_heads_end < p.N) ? gb_heads_end : p.N;
    __gm__ const fp8*     w_ga_gm   = to_gm_ptr<const fp8>(p.w_gate_a);
    __gm__ const uint8_t* sw_ga     = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);
    __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
    __gm__ const uint8_t* sw_beta   = to_gm_ptr<const uint8_t>(p.w_beta_scale);
    __cc__ float* l0c_ga   = l0c_ptr<float>(CubeMem::AUX_L0C_FA_OFF);
    __cc__ float* l0c_beta = l0c_ptr<float>(CubeMem::AUX_L0C_BETA_OFF);

    constexpr uint32_t KC = 512u;
    constexpr uint32_t KS = 128u;
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad >> 4);
    constexpr uint8_t ga_fracs = static_cast<uint8_t>(HEAD_DIM >> 4);
    const uint8_t beta_fracs = static_cast<uint8_t>(p.N_pad >> 4);
    const uint32_t k_iters = dev_ceil_div(p.H, KC);
    const uint16_t full_k_pairs = static_cast<uint16_t>(p.H >> 6);

    const uint64_t a_slot   = static_cast<uint64_t>(m_pad) * KC;
    const uint64_t wga_slot = static_cast<uint64_t>(HEAD_DIM) * KC;
    const uint64_t wb_slot  = static_cast<uint64_t>(p.N_pad) * KC;
    const uint64_t sc_base  = 2ull * (a_slot + wga_slot + wb_slot);
    const uint64_t sa_bytes =
        ((static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);
    const uint64_t swga_bytes =
        ((static_cast<uint64_t>(HEAD_DIM) * static_cast<uint64_t>(p.H >> 5) + 511ull) & ~511ull);

    __cbuf__ fp8*  a0   = l1_ptr<fp8>(0ull);
    __cbuf__ fp8*  a1   = l1_ptr<fp8>(a_slot);
    __cbuf__ fp8*  wga0 = l1_ptr<fp8>(2ull * a_slot);
    __cbuf__ fp8*  wga1 = l1_ptr<fp8>(2ull * a_slot + wga_slot);
    __cbuf__ fp8*  wb0  = l1_ptr<fp8>(2ull * a_slot + 2ull * wga_slot);
    __cbuf__ fp8*  wb1  = l1_ptr<fp8>(2ull * a_slot + 2ull * wga_slot + wb_slot);
    __cbuf__ e8m0* sa0  = l1_ptr<e8m0>(sc_base);
    __cbuf__ e8m0* swga = l1_ptr<e8m0>(sc_base + sa_bytes);
    __cbuf__ e8m0* swb  = l1_ptr<e8m0>(sc_base + sa_bytes + swga_bytes);

    {
        const uint32_t kc0 = (p.H < KC) ? p.H : KC;
        aic_mxfp8_load_w_data_only<WeightND, true>(
            wga0, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, 0u, kc0, p.H, w_l2_mode);
        aic_mxfp8_load_w_data_only<WeightND, true>(
            wb0, w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, 0u, kc0, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(swga, sw_ga, 0u, HEAD_DIM, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(swb, sw_beta, p.w_beta_head_offset, p.N, 0u, p.H, p.H, w_l2_mode);
        aic_mxfp8_load_scale_dn2nz(sa0, x_sc_row_base, 0u, m_valid, 0u, p.H, p.H, a_l2_mode);
        aic_mxfp8_load_a_data_only<true, AIsNZ>(
            a0, x_fp8_row_base, m_valid, m_pad, 0u, kc0, p.H, a_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    uint32_t l0_step = 0u;
    for (uint32_t ki = 0u; ki < k_iters; ++ki) {
        const uint32_t cur_l1 = ki & 1u;
        const uint32_t nxt_l1 = cur_l1 ^ 1u;
        const uint32_t k_off  = ki * KC;
        const uint32_t kc_cur = ((p.H - k_off) < KC) ? (p.H - k_off) : KC;

        if (ki + 1u < k_iters) {
            if (ki >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_l1);
            const uint32_t k_nxt  = k_off + KC;
            const uint32_t kc_nxt = ((p.H - k_nxt) < KC) ? (p.H - k_nxt) : KC;
            __cbuf__ fp8* a_nxt   = (nxt_l1 == 0u) ? a0   : a1;
            __cbuf__ fp8* wga_nxt = (nxt_l1 == 0u) ? wga0 : wga1;
            __cbuf__ fp8* wb_nxt  = (nxt_l1 == 0u) ? wb0  : wb1;
            aic_mxfp8_load_w_data_only<WeightND, WeightND>(
                wga_nxt, w_ga_gm, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM, k_nxt, kc_nxt, p.H, w_l2_mode);
            aic_mxfp8_load_w_data_only<WeightND, WeightND>(
                wb_nxt, w_beta_gm, p.w_beta_head_offset, p.N, p.N_pad, p.w_beta_n_pad_total, k_nxt, kc_nxt, p.H, w_l2_mode);
            aic_mxfp8_load_a_data_only<WeightND, AIsNZ>(
                a_nxt, x_fp8_row_base, m_valid, m_pad, k_nxt, kc_nxt, p.H, a_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_l1);
        }

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_l1);
        __cbuf__ fp8* a_cur   = (cur_l1 == 0u) ? a0   : a1;
        __cbuf__ fp8* wga_cur = (cur_l1 == 0u) ? wga0 : wga1;
        __cbuf__ fp8* wb_cur  = (cur_l1 == 0u) ? wb0  : wb1;

        const uint32_t ks_steps = dev_ceil_div(kc_cur, KS);
        for (uint32_t ks_i = 0u; ks_i < ks_steps; ++ks_i) {
            const uint32_t ks_off   = ks_i * KS;
            const uint32_t ks_len   = ((kc_cur - ks_off) < KS) ? (kc_cur - ks_off) : KS;
            const uint8_t  ks_fracs = static_cast<uint8_t>(ks_len >> 5);
            const uint16_t ks_f0    = static_cast<uint16_t>(ks_off >> 5);
            const uint16_t ks_p0    = static_cast<uint16_t>((k_off + ks_off) >> 6);
            const uint8_t  ks_pairs = static_cast<uint8_t>(ks_len >> 6);
            const uint32_t cur_l0   = l0_step & 1u;
            const uint64_t l0a_off  = static_cast<uint64_t>(cur_l0) * CubeMem::L0A_SLOT_BYTES;
            const uint64_t l0b_ga_off = static_cast<uint64_t>(cur_l0) * CubeMem::L0B_SLOT_BYTES;
            const uint64_t l0b_b_off  = l0b_ga_off + 16384ull;
            __ca__ fp8* l0a_p    = l0a_ptr<fp8>(l0a_off);
            __cb__ fp8* l0b_ga_p = l0b_ptr<fp8>(l0b_ga_off);
            __cb__ fp8* l0b_b_p  = l0b_ptr<fp8>(l0b_b_off);

            if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            asc_copy_l12l0a(
                l0a_p, a_cur, 0u, ks_f0, m_fracs, ks_fracs,
                static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
            asc_copy_l12l0a_mx(
                l0a_off >> 4, sa0, 0u, ks_p0, m_fracs, ks_pairs,
                full_k_pairs, static_cast<uint16_t>(ks_pairs));
            asc_copy_l12l0b(
                l0b_ga_p, wga_cur, 0u, ks_f0, ga_fracs, ks_fracs,
                static_cast<int16_t>(ga_fracs), static_cast<uint16_t>(ga_fracs));
            asc_copy_l12l0b_mx(
                l0b_ga_off >> 4, swga, 0u, ks_p0, ga_fracs, ks_pairs,
                full_k_pairs, static_cast<uint16_t>(ks_pairs));
            asc_copy_l12l0b(
                l0b_b_p, wb_cur, 0u, ks_f0, beta_fracs, ks_fracs,
                static_cast<int16_t>(beta_fracs), static_cast<uint16_t>(beta_fracs));
            asc_copy_l12l0b_mx(
                l0b_b_off >> 4, swb, 0u, ks_p0, beta_fracs, ks_pairs,
                full_k_pairs, static_cast<uint16_t>(ks_pairs));
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);
            if (ks_i + 1u == ks_steps && ki + 2u < k_iters) {
                pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_l1);
            }

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);
            const bool init_c = (l0_step == 0u);
            asc_mmad_mx(
                l0c_ga, l0a_p, l0b_ga_p,
                static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(HEAD_DIM),
                asc_unit_flag_mode::DISABLE, true, false, init_c);
            asc_mmad_mx(
                l0c_beta, l0a_p, l0b_b_p,
                static_cast<uint16_t>(m_pad), static_cast<uint16_t>(ks_len), static_cast<uint16_t>(p.N_pad),
                asc_unit_flag_mode::DISABLE, true, false, init_c);
            pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
            l0_step += 1u;
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    if (l0_step >= 1u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 1u) & 1u);
    if (l0_step >= 2u) pipe_wait<PIPE_M, PIPE_MTE1>((l0_step - 2u) & 1u);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);

    asc_copy_l0c2gm(
        ws_beta_row_base, l0c_beta,
        static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m_valid),
        p.N_pad, static_cast<uint16_t>(m_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, true, false, false);
    __cbuf__ bf16* ga_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
    asc_copy_l0c2l1(
        ga_res_l1, l0c_ga,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
        m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
        asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NONE,
        false, false, false, false);
    pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);

    if (p.gate_b_is_nd != 0u) {
        aic_run_lowrank_gb_128_impl<true, true>(
            p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
    } else {
        aic_run_lowrank_gb_128_impl<false, true>(
            p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
    }
}
// Fused 1-head Fb + 1-head Gb pair for 32-core P2 (m_pad <= 128, r == HEAD_DIM == 128):
//   Places l0c_fb/l0c_gb at the top of L0C ([160..256 KB] for m_pad=96, 100% disjoint from
//   l0c0 [0..150 KB] up to 25f!) so P2 QKV MTE2/MTE1/MMAD overlaps Fb+Gb FixPipe with zero blocking FIX barrier!
template <bool FbND, bool GbND>
__aicore__ inline void aic_run_fb_gb_1h_pair(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_decay_row_base,
    __gm__ bf16* ws_gate_row_base,
    uint32_t my_h,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode w_l2_mode
) {
    const uint8_t m_fracs = static_cast<uint8_t>(m_pad / FRACTAL_W);
    constexpr uint8_t k_fracs = static_cast<uint8_t>(HEAD_DIM / FRACTAL_W);  // 8

    __cbuf__ bf16* fa_l1  = l1_ptr<bf16>(0ull);
    __cbuf__ bf16* ga_l1  = l1_ptr<bf16>(32768ull);
    __cbuf__ bf16* wfb_l1 = l1_ptr<bf16>(65536ull);
    __cbuf__ bf16* wgb_l1 = l1_ptr<bf16>(98304ull);

    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m_pad), 0u);
    asc_copy_gm2l1_nd2nz(
        fa_l1, const_cast<__gm__ bf16*>(ws_fa_tmp_gm),
        static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint16_t>(m_valid), HEAD_DIM, 0ull, false);
    asc_copy_gm2l1_nd2nz(
        ga_l1, const_cast<__gm__ bf16*>(ws_ga_tmp_gm),
        static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint16_t>(m_valid), HEAD_DIM, 0ull, false);

    __gm__ const bf16* w_fb_gm = to_gm_ptr<const bf16>(p.w_fb);
    __gm__ const bf16* w_gb_gm = to_gm_ptr<const bf16>(p.w_gate_b);
    const uint32_t w_fb_total_n = p.w_fb_n_total * HEAD_DIM;
    const uint32_t w_gb_total_n = p.w_gate_b_n_total * HEAD_DIM;
    aic_load_w_tile<FbND>(
        wfb_l1, w_fb_gm, (p.w_fb_head_offset + my_h) * HEAD_DIM, 0u,
        HEAD_DIM, HEAD_DIM, HEAD_DIM, w_fb_total_n, HEAD_DIM, w_l2_mode);
    aic_load_w_tile<GbND>(
        wgb_l1, w_gb_gm, (p.w_gate_b_head_offset + my_h) * HEAD_DIM, 0u,
        HEAD_DIM, HEAD_DIM, HEAD_DIM, w_gb_total_n, HEAD_DIM, w_l2_mode);
    pipe_sync<PIPE_MTE2, PIPE_MTE1>(0u);

    __ca__ bf16* fa_l0a_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* fa_l0a_hi = fa_l0a_lo + static_cast<uint64_t>(m_pad) * 64ull;
    __ca__ bf16* ga_l0a_lo = l0a_ptr<bf16>(CubeMem::L0A_SLOT_BYTES);
    __ca__ bf16* ga_l0a_hi = ga_l0a_lo + static_cast<uint64_t>(m_pad) * 64ull;
    __cb__ bf16* wfb_l0b_lo = l0b_ptr<bf16>(0ull);
    __cb__ bf16* wfb_l0b_hi = l0b_ptr<bf16>(16384ull);
    __cb__ bf16* wgb_l0b_lo = l0b_ptr<bf16>(32768ull);
    __cb__ bf16* wgb_l0b_hi = l0b_ptr<bf16>(49152ull);

    asc_copy_l12l0a(fa_l0a_lo, fa_l1, 0u, 0u, m_fracs, k_fracs, static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    asc_copy_l12l0a(ga_l0a_lo, ga_l1, 0u, 0u, m_fracs, k_fracs, static_cast<int16_t>(m_fracs), static_cast<uint16_t>(m_fracs));
    asc_copy_l12l0b(wfb_l0b_lo, wfb_l1, 0u, 0u, 8u, 4u, 8, 8u);
    asc_copy_l12l0b(wfb_l0b_hi, wfb_l1, 0u, 4u, 8u, 4u, 8, 8u);
    asc_copy_l12l0b(wgb_l0b_lo, wgb_l1, 0u, 0u, 8u, 4u, 8, 8u);
    asc_copy_l12l0b(wgb_l0b_hi, wgb_l1, 0u, 4u, 8u, 4u, 8, 8u);
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);
    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);

    const uint64_t fb_l0c_bytes = static_cast<uint64_t>(m_pad) * HEAD_DIM * sizeof(float);
    const uint64_t l0c_pair_base = (262144ull >= 2ull * fb_l0c_bytes) ? (262144ull - 2ull * fb_l0c_bytes) : 0ull;
    const bool upper_l0c_ok = (l0c_pair_base >= 155648ull);  // >= 152 KB > 25f*16*96*4 (150 KB) -> 0B overlap with l0c0!
    __cc__ float* l0c_fb = l0c_ptr<float>(upper_l0c_ok ? l0c_pair_base : 0ull);
    __cc__ float* l0c_gb = l0c_ptr<float>(upper_l0c_ok ? (l0c_pair_base + fb_l0c_bytes) : CubeMem::L0C_SLOT_BYTES);

    asc_mmad(l0c_fb, fa_l0a_lo, wfb_l0b_lo, static_cast<uint16_t>(m_pad), 64u, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, true);
    asc_mmad(l0c_fb, fa_l0a_hi, wfb_l0b_hi, static_cast<uint16_t>(m_pad), 64u, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, false);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_decay_row_base + my_h * HEAD_DIM, l0c_fb,
        HEAD_DIM, static_cast<uint16_t>(m_valid),
        p.P, static_cast<uint16_t>(m_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);

    asc_mmad(l0c_gb, ga_l0a_lo, wgb_l0b_lo, static_cast<uint16_t>(m_pad), 64u, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, true);
    asc_mmad(l0c_gb, ga_l0a_hi, wgb_l0b_hi, static_cast<uint16_t>(m_pad), 64u, HEAD_DIM, asc_unit_flag_mode::DISABLE, true, false, false);
    pipe_sync<PIPE_M, PIPE_FIX>(1u);
    asc_copy_l0c2gm(
        ws_gate_row_base + my_h * HEAD_DIM, l0c_gb,
        HEAD_DIM, static_cast<uint16_t>(m_valid),
        p.P, static_cast<uint16_t>(m_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);

    pipe_sync<PIPE_M, PIPE_MTE1>(0u);
    if (!upper_l0c_ok) {
        pipe_barrier(PIPE_FIX);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

// MXFP8 Fused 2-Stage Low-Rank Output Gate:
//   Stage 1: Ga [m_valid, r] = F322BF16((X, SX) @ (W_gate_a, SW_gate_a)^T)  [MXFP8, ND or NZ]
//   Stage 2: Gate [m_valid, P] = F322BF16(Ga @ W_gate_b^T)                  [BF16, ND or NZ]
template <bool SaveGaTmp = false, bool AIsNZ = false, bool FastProj128 = false>
__aicore__ inline void aic_run_lowrank_gate_tile_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8_row_base,
    __gm__ const uint8_t* x_sc_row_base,
    __gm__ bf16* ws_gate_row_base,
    __gm__ bf16* ws_ga_tmp_gm,
    uint32_t m_valid,
    uint32_t m_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t gb_heads_end = 0u,
    uint32_t preload_mode = 0u,
    uint32_t a_nz_m_stride = 0u,
    uint32_t kc_opt_flags = 0u
) {
    const uint32_t gb_n = (SaveGaTmp && gb_heads_end > 0u && gb_heads_end < p.N) ? gb_heads_end : p.N;
    __gm__ const fp8*     w_ga_gm = to_gm_ptr<const fp8>(p.w_gate_a);
    __gm__ const uint8_t* sw_ga   = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);

    if (p.gate_rank == HEAD_DIM) {
        __cc__ float* l0c0 = l0c_ptr<float>(0ull);
        __cbuf__ bf16* ga_res_l1 = l1_ptr<bf16>(CubeMem::AUX_FA_RES_L1_OFF);
        if (p.gate_a_is_nd != 0u) {
            aic_mxfp8_gemm_tile_to_l0c<true, AIsNZ>(
                l0c0, x_fp8_row_base, x_sc_row_base, w_ga_gm, sw_ga,
                m_valid, m_pad, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
                0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode,
                0u, 0u, preload_mode, false, nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags, a_nz_m_stride);
        } else {
            aic_mxfp8_gemm_tile_to_l0c<false, AIsNZ>(
                l0c0, x_fp8_row_base, x_sc_row_base, w_ga_gm, sw_ga,
                m_valid, m_pad, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
                0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode,
                0u, 0u, preload_mode, false, nullptr, 0u, 0u, 0ull, 0u, false, kc_opt_flags, a_nz_m_stride);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(0u);

        asc_copy_l0c2l1(
            ga_res_l1, l0c0,
            static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_pad),
            m_pad * FRACTAL_W, static_cast<uint16_t>(m_pad),
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, false, false, false);
        if constexpr (SaveGaTmp) {
            asc_copy_l0c2gm(
                ws_ga_tmp_gm, l0c0,
                static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m_valid),
                HEAD_DIM, static_cast<uint16_t>(m_pad),
                asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                asc_unit_flag_mode::DISABLE,
                asc_quant_mode::F322BF16,
                asc_relu_pre_mode::NONE,
                false, true, false, false);
        }
        pipe_sync<PIPE_FIX, PIPE_MTE1>(0u);
        pipe_sync<PIPE_FIX, PIPE_M>(0u);

        if (p.gate_b_is_nd != 0u) {
            aic_run_lowrank_gb_128_impl<true, true, FastProj128>(
                p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
        } else {
            aic_run_lowrank_gb_128_impl<false, true, FastProj128>(
                p, nullptr, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
        }
        return;
    }

    // General path for arbitrary gate_rank (multiple of 16)
    __cc__ float* l0c[2] = { l0c_ptr<float>(0ull), l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES) };
    const uint32_t r_chunks = dev_ceil_div(p.gate_rank, 256u);
    for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
        const uint32_t rn0 = ci * 256u;
        const uint32_t rn_t = ((p.gate_rank - rn0) >= 256u) ? 256u : (p.gate_rank - rn0);
        const uint32_t slot = ci & 1u;
        if (p.gate_a_is_nd != 0u) {
            aic_mxfp8_gemm_tile_to_l0c<true, AIsNZ>(
                l0c[slot], x_fp8_row_base, x_sc_row_base, w_ga_gm, sw_ga,
                m_valid, m_pad, rn0, rn_t, rn_t, p.gate_rank,
                0u, p.H, p.H, true, (ci >= 2u), slot, a_l2_mode, w_l2_mode);
        } else {
            aic_mxfp8_gemm_tile_to_l0c<false, AIsNZ>(
                l0c[slot], x_fp8_row_base, x_sc_row_base, w_ga_gm, sw_ga,
                m_valid, m_pad, rn0, rn_t, rn_t, p.gate_rank,
                0u, p.H, p.H, true, (ci >= 2u), slot, a_l2_mode, w_l2_mode);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(slot);
        asc_copy_l0c2gm(
            ws_ga_tmp_gm + rn0, l0c[slot],
            static_cast<uint16_t>(rn_t), static_cast<uint16_t>(m_valid),
            p.gate_rank, static_cast<uint16_t>(m_pad),
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            asc_unit_flag_mode::DISABLE,
            asc_quant_mode::F322BF16,
            asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 2u < r_chunks) {
            pipe_arrive<PIPE_FIX, PIPE_M>(slot);
        }
    }
    pipe_barrier(PIPE_ALL);
    aic_run_lowrank_gate_b_panel(
        p, ws_ga_tmp_gm, ws_gate_row_base, 0u, gb_n, m_valid, m_pad, 0u, 1u, w_l2_mode);
}

// =============================================================================
// Dual-M MXFP8 Aux / LowRankGate Helpers for G == 1 Dual-M Head-Panel Streaming
//   Weight-Stationary Dual-M BF16 K=128 Projection (loads W once into L1/L0B,
//   keeps both m0 & m1 activations hot in L0A[0..64KB) -> 2x faster Fb & Gb!)
// =============================================================================
template <bool WeightND>
static __aicore__ __attribute__((noinline)) void aic_run_proj128_dual_m_impl(
    __gm__ const bf16* a_gm,
    __gm__ const bf16* w_gm,
    __gm__ bf16* dst_gm,
    uint32_t w_head_offset,
    uint32_t w_n_total,
    uint32_t dst_stride_p,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t blk,
    uint32_t num_c,
    asc_load_l2_cache_mode w_l2_mode
) {
    if (blk >= num_c || panel_n == 0u) return;
    const uint32_t my_h0 = h0 + (panel_n * blk) / num_c;
    const uint32_t my_h1 = h0 + (panel_n * (blk + 1u)) / num_c;
    if (my_h0 >= my_h1) return;

    const uint32_t my_hn = my_h1 - my_h0;
    const uint32_t m0_fracs = m0_pad / FRACTAL_W;
    const uint32_t m1_fracs = m1_pad / FRACTAL_W;
    constexpr uint32_t k_fracs = HEAD_DIM / FRACTAL_W;  // 8
    const uint32_t chunks = dev_ceil_div(my_hn, 2u);
    const uint32_t w_total_n = w_n_total * HEAD_DIM;

    __cbuf__ bf16* a0_l1  = l1_ptr<bf16>(0ull);
    __cbuf__ bf16* a1_l1  = l1_ptr<bf16>(32768ull);
    __cbuf__ bf16* w_l1[2] = { l1_ptr<bf16>(65536ull), l1_ptr<bf16>(131072ull) };

    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m0_pad), 0u);
    asc_copy_gm2l1_nd2nz(
        a0_l1, const_cast<__gm__ bf16*>(a_gm),
        static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint16_t>(m0_valid), HEAD_DIM, 0ull, false);
    if (m1_pad != m0_pad) {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(m1_pad), 0u);
    }
    asc_copy_gm2l1_nd2nz(
        a1_l1, const_cast<__gm__ bf16*>(a_gm + static_cast<uint64_t>(m0_valid) * HEAD_DIM),
        static_cast<uint64_t>(HEAD_DIM) * sizeof(bf16),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        static_cast<uint16_t>(m1_valid), HEAD_DIM, 0ull, false);
    {
        const uint32_t n_ch0 = ((my_hn >= 2u) ? 2u : 1u) * HEAD_DIM;
        aic_load_w_tile<WeightND>(
            w_l1[0], w_gm, (w_head_offset + my_h0) * HEAD_DIM, 0u,
            n_ch0, n_ch0, HEAD_DIM, w_total_n, HEAD_DIM, w_l2_mode);
        pipe_arrive<PIPE_MTE2, PIPE_MTE1>(0u);
    }

    __ca__ bf16* l0a_m0_lo = l0a_ptr<bf16>(0ull);
    __ca__ bf16* l0a_m0_hi = l0a_m0_lo + static_cast<uint64_t>(m0_pad) * 64ull;
    const uint64_t l0a_m1_off = static_cast<uint64_t>(m0_pad) * HEAD_DIM * sizeof(bf16);
    __ca__ bf16* l0a_m1_lo = l0a_ptr<bf16>(l0a_m1_off);
    __ca__ bf16* l0a_m1_hi = l0a_m1_lo + static_cast<uint64_t>(m1_pad) * 64ull;

    pipe_wait<PIPE_MTE2, PIPE_MTE1>(0u);
    asc_copy_l12l0a(
        l0a_m0_lo, a0_l1, 0u, 0u,
        static_cast<uint8_t>(m0_fracs), static_cast<uint8_t>(k_fracs),
        static_cast<int16_t>(m0_fracs), static_cast<uint16_t>(m0_fracs));
    asc_copy_l12l0a(
        l0a_m1_lo, a1_l1, 0u, 0u,
        static_cast<uint8_t>(m1_fracs), static_cast<uint8_t>(k_fracs),
        static_cast<int16_t>(m1_fracs), static_cast<uint16_t>(m1_fracs));
    pipe_sync<PIPE_MTE1, PIPE_M>(0u);

    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    __cb__ bf16*  l0b[2] = { l0b_ptr<bf16>(0ull), l0b_ptr<bf16>(CubeMem::L0B_SLOT_BYTES) };
    __gm__ bf16*  dst_m1 = dst_gm + static_cast<uint64_t>(m0_valid) * dst_stride_p;

    for (uint32_t ci = 0u; ci < chunks; ++ci) {
        const uint32_t cur_slot = ci & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const uint32_t ch_h = my_h0 + ci * 2u;
        const uint32_t h_cnt = ((my_h1 - ch_h) >= 2u) ? 2u : 1u;
        const uint32_t n_ch = h_cnt * HEAD_DIM;
        const uint32_t n_ch_fracs = n_ch / FRACTAL_W;

        if (ci + 1u < chunks) {
            if (ci >= 1u) pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt_slot);
            const uint32_t h_nxt = my_h0 + (ci + 1u) * 2u;
            const uint32_t n_nxt = (((my_h1 - h_nxt) >= 2u) ? 2u : 1u) * HEAD_DIM;
            aic_load_w_tile<WeightND>(
                w_l1[nxt_slot], w_gm, (w_head_offset + h_nxt) * HEAD_DIM, 0u,
                n_nxt, n_nxt, HEAD_DIM, w_total_n, HEAD_DIM, w_l2_mode);
            pipe_arrive<PIPE_MTE2, PIPE_MTE1>(nxt_slot);
        }

        if (ci >= 1u) pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur_slot);
        if (ci >= 1u) pipe_wait<PIPE_FIX, PIPE_M>(0u);

        asc_copy_l12l0b(
            l0b[0], w_l1[cur_slot], 0u, 0u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        asc_copy_l12l0b(
            l0b[1], w_l1[cur_slot], 0u, 4u,
            static_cast<uint8_t>(n_ch_fracs), 4u,
            static_cast<int16_t>(n_ch_fracs), static_cast<uint16_t>(n_ch_fracs));
        pipe_sync<PIPE_MTE1, PIPE_M>(0u);

        asc_mmad(
            l0c0, l0a_m0_lo, l0b[0],
            static_cast<uint16_t>(m0_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        asc_mmad(
            l0c0, l0a_m0_hi, l0b[1],
            static_cast<uint16_t>(m0_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);
        asc_mmad(
            l0c1, l0a_m1_lo, l0b[0],
            static_cast<uint16_t>(m1_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, true);
        asc_mmad(
            l0c1, l0a_m1_hi, l0b[1],
            static_cast<uint16_t>(m1_pad), 64u, static_cast<uint16_t>(n_ch),
            asc_unit_flag_mode::DISABLE, true, false, false);

        pipe_sync<PIPE_M, PIPE_MTE1>(0u);
        if (ci + 2u < chunks) pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur_slot);

        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            dst_gm + ch_h * HEAD_DIM, l0c0,
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m0_valid),
            dst_stride_p, static_cast<uint16_t>(m0_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        asc_copy_l0c2gm(
            dst_m1 + ch_h * HEAD_DIM, l0c1,
            static_cast<uint16_t>(n_ch), static_cast<uint16_t>(m1_valid),
            dst_stride_p, static_cast<uint16_t>(m1_pad),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        if (ci + 1u < chunks) pipe_arrive<PIPE_FIX, PIPE_M>(0u);
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

__aicore__ inline void aic_run_fb_panel_dual_m_mxfp8(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_gm,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t blk,
    uint32_t fb_cores,
    asc_load_l2_cache_mode w_l2_mode
) {
    const uint32_t m_tot = m0_valid + m1_valid;
    const uint32_t m_tot_pad = dev_ceil_align(m_tot, FRACTAL_W);
    if (m_tot_pad <= 192u) {
        aic_run_fb_panel_mxfp8<true>(p, ws_fa_tmp_gm, ws_decay_gm, h0, panel_n, m_tot, m_tot_pad, blk, fb_cores, w_l2_mode);
        return;
    }
    __gm__ const bf16* w_fb_gm = to_gm_ptr<const bf16>(p.w_fb);
    if (p.fb_is_nd != 0u) {
        aic_run_proj128_dual_m_impl<true>(
            ws_fa_tmp_gm, w_fb_gm, ws_decay_gm, p.w_fb_head_offset, p.w_fb_n_total, p.P,
            h0, panel_n, m0_valid, m0_pad, m1_valid, m1_pad, blk, fb_cores, w_l2_mode);
    } else {
        aic_run_proj128_dual_m_impl<false>(
            ws_fa_tmp_gm, w_fb_gm, ws_decay_gm, p.w_fb_head_offset, p.w_fb_n_total, p.P,
            h0, panel_n, m0_valid, m0_pad, m1_valid, m1_pad, blk, fb_cores, w_l2_mode);
    }
}

__aicore__ inline void aic_run_gb_panel_dual_m(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_gm,
    uint32_t h0,
    uint32_t panel_n,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t blk,
    uint32_t gb_cores,
    asc_load_l2_cache_mode w_l2_mode
) {
    if (p.gate_rank == HEAD_DIM) {
        const uint32_t m_tot = m0_valid + m1_valid;
        const uint32_t m_tot_pad = dev_ceil_align(m_tot, FRACTAL_W);
        if (m_tot_pad <= 192u) {
            aic_run_lowrank_gate_b_panel<true>(
                p, ws_ga_tmp_gm, ws_gate_gm, h0, panel_n, m_tot, m_tot_pad, blk, gb_cores, w_l2_mode);
            return;
        }
        __gm__ const bf16* w_gb_gm = to_gm_ptr<const bf16>(p.w_gate_b);
        if (p.gate_b_is_nd != 0u) {
            aic_run_proj128_dual_m_impl<true>(
                ws_ga_tmp_gm, w_gb_gm, ws_gate_gm, p.w_gate_b_head_offset, p.w_gate_b_n_total, p.P,
                h0, panel_n, m0_valid, m0_pad, m1_valid, m1_pad, blk, gb_cores, w_l2_mode);
        } else {
            aic_run_proj128_dual_m_impl<false>(
                ws_ga_tmp_gm, w_gb_gm, ws_gate_gm, p.w_gate_b_head_offset, p.w_gate_b_n_total, p.P,
                h0, panel_n, m0_valid, m0_pad, m1_valid, m1_pad, blk, gb_cores, w_l2_mode);
        }
        return;
    }
    aic_run_lowrank_gate_b_panel(
        p, ws_ga_tmp_gm, ws_gate_gm, h0, panel_n, m0_valid, m0_pad, blk, gb_cores, w_l2_mode);
    aic_run_lowrank_gate_b_panel(
        p, ws_ga_tmp_gm + static_cast<uint64_t>(m0_valid) * p.gate_rank,
        ws_gate_gm + static_cast<uint64_t>(m0_valid) * p.P,
        h0, panel_n, m1_valid, m1_pad, blk, gb_cores, w_l2_mode);
}

template <bool WeightND>
__aicore__ inline void aic_run_beta_dual_m_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x0_fp8,
    __gm__ const uint8_t* x0_sc,
    __gm__ const fp8* x1_fp8,
    __gm__ const uint8_t* x1_sc,
    __gm__ bf16* ws_beta_gm,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    __gm__ const fp8*     w_beta_gm = to_gm_ptr<const fp8>(p.w_beta);
    __gm__ const uint8_t* sw_beta   = to_gm_ptr<const uint8_t>(p.w_beta_scale);
    aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
        l0c0, l0c1,
        x0_fp8, x0_sc, x1_fp8, x1_sc, w_beta_gm, sw_beta,
        m0_valid, m0_pad, m1_valid, m1_pad,
        p.w_beta_head_offset, p.N_pad, p.w_beta_n_pad_total,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode, 0u, 0u, p.N);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_beta_gm, l0c0,
        static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m0_valid),
        p.N_pad, static_cast<uint16_t>(m0_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    asc_copy_l0c2gm(
        ws_beta_gm + static_cast<uint64_t>(m0_valid) * p.N_pad, l0c1,
        static_cast<uint16_t>(p.N_pad), static_cast<uint16_t>(m1_valid),
        p.N_pad, static_cast<uint16_t>(m1_pad),
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_FIX);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
}

template <bool WeightND>
__aicore__ inline void aic_run_fa_and_fb_dual_m_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x0_fp8,
    __gm__ const uint8_t* x0_sc,
    __gm__ const fp8* x1_fp8,
    __gm__ const uint8_t* x1_sc,
    __gm__ bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_gm,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t fb_heads_end,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    __gm__ const fp8*     w_fa_gm = to_gm_ptr<const fp8>(p.w_fa);
    __gm__ const uint8_t* sw_fa   = to_gm_ptr<const uint8_t>(p.w_fa_scale);
    aic_mxfp8_gemm_dual_m_to_l0c<WeightND>(
        l0c0, l0c1,
        x0_fp8, x0_sc, x1_fp8, x1_sc, w_fa_gm, sw_fa,
        m0_valid, m0_pad, m1_valid, m1_pad,
        0u, HEAD_DIM, HEAD_DIM,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_fa_tmp_gm, l0c0,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m0_valid),
        HEAD_DIM, static_cast<uint16_t>(m0_pad),
        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    asc_copy_l0c2gm(
        ws_fa_tmp_gm + static_cast<uint64_t>(m0_valid) * HEAD_DIM, l0c1,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(m1_valid),
        HEAD_DIM, static_cast<uint16_t>(m1_pad),
        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_ALL);
    if (fb_heads_end > 0u) {
        aic_run_fb_panel_dual_m_mxfp8(
            p, ws_fa_tmp_gm, ws_decay_gm, 0u, fb_heads_end,
            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2_mode);
    }
}

__aicore__ inline void aic_run_ga_and_gb_dual_m_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x0_fp8,
    __gm__ const uint8_t* x0_sc,
    __gm__ const fp8* x1_fp8,
    __gm__ const uint8_t* x1_sc,
    __gm__ bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_gm,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t gb_heads_end,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __cc__ float* l0c1 = l0c_ptr<float>(CubeMem::L0C_SLOT_BYTES);
    __gm__ const fp8*     w_ga_gm = to_gm_ptr<const fp8>(p.w_gate_a);
    __gm__ const uint8_t* sw_ga   = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);
    const uint32_t r_chunks = dev_ceil_div(p.gate_rank, 256u);
    bool l0c_busy = false;
    for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
        const uint32_t rn0  = ci * 256u;
        const uint32_t rn_t = ((p.gate_rank - rn0) >= 256u) ? 256u : (p.gate_rank - rn0);
        if (p.gate_a_is_nd != 0u) {
            aic_mxfp8_gemm_dual_m_to_l0c<true>(
                l0c0, l0c1,
                x0_fp8, x0_sc, x1_fp8, x1_sc, w_ga_gm, sw_ga,
                m0_valid, m0_pad, m1_valid, m1_pad,
                rn0, rn_t, p.gate_rank,
                0u, p.H, p.H, true, l0c_busy, 0u, a_l2_mode, w_l2_mode);
        } else {
            aic_mxfp8_gemm_dual_m_to_l0c<false>(
                l0c0, l0c1,
                x0_fp8, x0_sc, x1_fp8, x1_sc, w_ga_gm, sw_ga,
                m0_valid, m0_pad, m1_valid, m1_pad,
                rn0, rn_t, p.gate_rank,
                0u, p.H, p.H, true, l0c_busy, 0u, a_l2_mode, w_l2_mode);
        }
        pipe_sync<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(
            ws_ga_tmp_gm + rn0, l0c0,
            static_cast<uint16_t>(rn_t), static_cast<uint16_t>(m0_valid),
            p.gate_rank, static_cast<uint16_t>(m0_pad),
            asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
            asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
            false, true, false, false);
        asc_copy_l0c2gm(
            ws_ga_tmp_gm + static_cast<uint64_t>(m0_valid) * p.gate_rank + rn0, l0c1,
            static_cast<uint16_t>(rn_t), static_cast<uint16_t>(m1_valid),
            p.gate_rank, static_cast<uint16_t>(m1_pad),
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
    if (gb_heads_end > 0u) {
        aic_run_gb_panel_dual_m(
            p, ws_ga_tmp_gm, ws_gate_gm, 0u, gb_heads_end,
            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2_mode);
    }
}


// Native Single-Call Full-M (M <= 256) Fa+Fb and Ga+Gb (full L0A/L0B double buffering, ~2x faster than Dual-M!)
template <bool WeightND, bool AIsNZ = false>
__aicore__ inline void aic_run_fa_and_fb_m192_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8,
    __gm__ const uint8_t* x_sc,
    __gm__ bf16* ws_fa_tmp_gm,
    __gm__ bf16* ws_decay_gm,
    uint32_t rows_g,
    uint32_t m_pad_full,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t fb_heads_end,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t preload_mode = 0u
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    aic_mxfp8_gemm_tile_to_l0c<WeightND, AIsNZ>(
        l0c0, x_fp8, x_sc,
        to_gm_ptr<const fp8>(p.w_fa), to_gm_ptr<const uint8_t>(p.w_fa_scale),
        rows_g, m_pad_full, 0u, HEAD_DIM, HEAD_DIM, HEAD_DIM,
        0u, p.H, p.H, true, false, 0u, a_l2_mode, w_l2_mode, 0u, 0u, preload_mode);
    pipe_sync<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2gm(
        ws_fa_tmp_gm, l0c0,
        static_cast<uint16_t>(HEAD_DIM), static_cast<uint16_t>(rows_g),
        HEAD_DIM, static_cast<uint16_t>(m_pad_full),
        asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE,
        false, true, false, false);
    pipe_barrier(PIPE_ALL);
    if (fb_heads_end > 0u) {
        aic_run_fb_panel_dual_m_mxfp8(
            p, ws_fa_tmp_gm, ws_decay_gm, 0u, fb_heads_end,
            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2_mode);
    }
}

template <bool AIsNZ = false>
__aicore__ inline void aic_run_ga_and_gb_m192_mxfp8(
    const MegaKdaParams& p,
    __gm__ const fp8* x_fp8,
    __gm__ const uint8_t* x_sc,
    __gm__ bf16* ws_ga_tmp_gm,
    __gm__ bf16* ws_gate_gm,
    uint32_t rows_g,
    uint32_t m_pad_full,
    uint32_t m0_valid,
    uint32_t m0_pad,
    uint32_t m1_valid,
    uint32_t m1_pad,
    uint32_t gb_heads_end,
    asc_load_l2_cache_mode a_l2_mode,
    asc_load_l2_cache_mode w_l2_mode,
    uint32_t preload_mode = 0u
) {
    __cc__ float* l0c0 = l0c_ptr<float>(0ull);
    __gm__ const fp8*     w_ga_gm = to_gm_ptr<const fp8>(p.w_gate_a);
    __gm__ const uint8_t* sw_ga   = to_gm_ptr<const uint8_t>(p.w_gate_a_scale);
    const uint32_t max_r_chunk = (m_pad_full > 256u) ? 128u : 256u;
    const uint32_t r_chunks = dev_ceil_div(p.gate_rank, max_r_chunk);
    bool l0c_busy = false;
    for (uint32_t ci = 0u; ci < r_chunks; ++ci) {
        const uint32_t rn0  = ci * max_r_chunk;
        const uint32_t rn_t = ((p.gate_rank - rn0) >= max_r_chunk) ? max_r_chunk : (p.gate_rank - rn0);
        const uint32_t ci_pl = (ci == 0u) ? preload_mode : 0u;
        if (p.gate_a_is_nd != 0u) {
            aic_mxfp8_gemm_tile_to_l0c<true, AIsNZ>(
                l0c0, x_fp8, x_sc, w_ga_gm, sw_ga,
                rows_g, m_pad_full, rn0, rn_t, rn_t, p.gate_rank,
                0u, p.H, p.H, true, l0c_busy, 0u, a_l2_mode, w_l2_mode, 0u, 0u, ci_pl);
        } else {
            aic_mxfp8_gemm_tile_to_l0c<false, AIsNZ>(
                l0c0, x_fp8, x_sc, w_ga_gm, sw_ga,
                rows_g, m_pad_full, rn0, rn_t, rn_t, p.gate_rank,
                0u, p.H, p.H, true, l0c_busy, 0u, a_l2_mode, w_l2_mode, 0u, 0u, ci_pl);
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
    if (gb_heads_end > 0u) {
        aic_run_gb_panel_dual_m(
            p, ws_ga_tmp_gm, ws_gate_gm, 0u, gb_heads_end,
            m0_valid, m0_pad, m1_valid, m1_pad, 0u, 1u, w_l2_mode);
    }
}

// =============================================================================
// Phase-2 Roofline Breakthrough: AIC Cube Chunkwise H_0 @ [K_eff, Q_eff]^T
//   G=2, L1_SLOTS=6 (480 KB <= 512 KB), L0C_SLOTS=8 (64 KB), DIAG_STEP=7 Swizzle,
//   Asymmetric L2 Cache (H_0=NOTALLOC_CLEAN on cold / NORM_FV on L2-hot PartPC,
//   UW=NORMAL_FIRST_VICTIM), Hi+Lo BF16 -> Full FP32 (100% Golden PASS, 0 spills!).
// =============================================================================
__aicore__ inline int32_t aic_load_idx_elem(
    MKDA_GM const void* ptr, uint32_t i, uint32_t mask, uint32_t bit
) {
    if ((mask & bit) != 0u) {
        return static_cast<int32_t>(to_gm_ptr<const int64_t>(ptr)[i]);
    }
    return to_gm_ptr<const int32_t>(ptr)[i];
}

__aicore__ inline uint32_t aic_batch_eff_steps(const MegaKdaParams& p, uint32_t b) {
    if (p.query_start_loc == nullptr) return p.S;
    if (b >= p.query_start_loc_b) return 0u;
    const int32_t s0 = aic_load_idx_elem(p.query_start_loc, b, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
    const int32_t s1 = aic_load_idx_elem(p.query_start_loc, b + 1u, p.idx_i64_mask, MKDA_I64_QSTART_LOC);
    const int32_t len = s1 - s0;
    if (len <= 0) return 0u;
    const uint32_t ulen = static_cast<uint32_t>(len);
    return (ulen < p.S) ? ulen : p.S;
}

__aicore__ inline int32_t aic_load_ssm_slot(const MegaKdaParams& p, uint32_t b) {
    if (aic_batch_eff_steps(p, b) == 0u || b >= p.ssm_idx_len) return p.pad_slot_id;
    const int32_t slot = aic_load_idx_elem(p.ssm_state_indices, b, p.idx_i64_mask, MKDA_I64_SSM_IDX);
    return (slot >= 0 && slot > p.pad_slot_id && static_cast<uint32_t>(slot) < p.rec_pool_size)
               ? slot : p.pad_slot_id;
}

template <uint32_t G, uint32_t DIAG_STEP>
__aicore__ inline void aic_cube_h0_decode_diag(
    uint32_t k, uint32_t blk, uint32_t num_cores, uint32_t B, uint32_t c,
    uint32_t& b_out, uint32_t& hl0_out, uint32_t& cnt_out
) {
    const uint32_t cid   = blk + k * num_cores;
    const uint32_t hc    = cid / B;
    const uint32_t b_raw = cid - hc * B;
    b_out   = (b_raw + hc * DIAG_STEP) % B;
    hl0_out = hc * G;
    const uint32_t rem = c - hl0_out;
    cnt_out = (rem < G) ? rem : G;
}

template <bool H0L2Hot, bool H0L2Lv = false>
__aicore__ inline void aic_cube_h0_issue_burst_mte2(
    const MegaKdaParams& p,
    __cbuf__ bf16* h0_dst,
    __cbuf__ bf16* a_dst,
    __gm__ const bf16* rec_st_gm,
    __gm__ const bf16* ws_xkq,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t b,
    uint64_t safe_slot,
    uint32_t hl0,
    uint32_t cnt,
    uint32_t slot_ev,
    uint32_t& cur_nz_cnt
) {
    constexpr uint64_t x_item_elems = 32ull * HEAD_DIM;

    const asc_load_l2_cache_mode h0_l2 =
        H0L2Lv
            ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
            : ((H0L2Hot || ((p.runtime_flags & MKDA_FLAG_STATE_L2_NORMAL) != 0u))
                ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
                : asc_load_l2_cache_mode::NOTALLOC_CLEAN);

    // 1. Tall fused cnt x 32 KB H_0 burst in ONE nd2nz (3.44 TB/s cold HBM / 4.09 TB/s L2-hot!)
    if (cur_nz_cnt != cnt) {
        cur_nz_cnt = cnt;
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
    }
    asc_copy_gm2l1_nd2nz(
        h0_dst,
        const_cast<__gm__ bf16*>(rec_st_gm + safe_slot * p.stride_rec_slot +
                                 static_cast<uint64_t>(panel_h0 + hl0) * (HEAD_DIM * HEAD_DIM)),
        HEAD_DIM * sizeof(bf16), h0_l2,
        static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);

    // 2. RC-5a + scna: Single fused contiguous (b, h) FRACTAL_NZ Hi+Lo [cnt * 8 KB] gm2l1_align
    //    NOTALLOC_CLEAN hits L2 and drops dead single-consumer scratch lines cleanly (-2..-3 us)!
    const uint64_t x_base = static_cast<uint64_t>(b * panel_n + hl0) * x_item_elems;
    const uint32_t x_bytes = cnt * static_cast<uint32_t>(x_item_elems * sizeof(bf16));
    asc_copy_gm2l1_align(
        a_dst,
        const_cast<__gm__ bf16*>(ws_xkq + x_base),
        1u, x_bytes, 0u, 0u, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
        static_cast<uint64_t>(x_bytes), x_bytes);
    pipe_arrive<PIPE_MTE2, PIPE_MTE1>(slot_ev);
}

template <uint32_t G = 2u, uint32_t L1_SLOTS = 6u, uint32_t DIAG_STEP = 7u, bool H0L2Hot = false, uint64_t L0CBaseBytes = 0ull, bool H0L2Lv = false, bool IsFp16 = false>
static __aicore__ __attribute__((noinline)) void aic_run_cube_h0_panel_impl(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_xkq,
    __gm__ float* ws_uw,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t blk,
    uint32_t num_cores
) {
    if ASC_IS_AIC {
    if (blk >= num_cores || p.B == 0u || panel_n == 0u) return;

    const uint32_t cpb = (panel_n + G - 1u) / G;
    const uint32_t total_chunks = p.B * cpb;
    if (blk >= total_chunks) return;
    const uint32_t my_chunks = (total_chunks - 1u - blk) / num_cores + 1u;

    // RC-5b: Hoist ssm_slot[B] & eff_s[B] into small on-chip LUT (eliminates GM scalar reads in hot loop!)
    uint64_t slot_lut[64];
    uint16_t eff2_lut[64];
    const bool use_lut = (p.B <= 64u);
    if (use_lut) {
        for (uint32_t bi_i = 0u; bi_i < p.B; ++bi_i) {
            const int32_t ss = aic_load_ssm_slot(p, bi_i);
            const bool vb = (ss > p.pad_slot_id);
            slot_lut[bi_i] = vb ? static_cast<uint64_t>(ss) : 0ull;
            eff2_lut[bi_i] = vb ? static_cast<uint16_t>(2u * aic_batch_eff_steps(p, bi_i)) : 0u;
        }
    }

    uint32_t my_items = 0u;
    if (panel_n % G == 0u) {
        my_items = my_chunks * G;
    } else {
        for (uint32_t k = 0u; k < my_chunks; ++k) {
            uint32_t b, hl0, cnt;
            aic_cube_h0_decode_diag<G, DIAG_STEP>(k, blk, num_cores, p.B, panel_n, b, hl0, cnt);
            my_items += cnt;
        }
    }

    __gm__ const bf16* rec_st_gm = to_gm_ptr<const bf16>(p.recurrent_state);
    const uint64_t uw_item_elems = static_cast<uint64_t>(2u * p.S) * HEAD_DIM;

    constexpr uint64_t H0_SLOT_B       = static_cast<uint64_t>(G) * HEAD_DIM * HEAD_DIM * sizeof(bf16);
    constexpr uint64_t A_L1_ITEM_ELEMS = 32ull * HEAD_DIM;
    constexpr uint64_t A_SLOT_B        = static_cast<uint64_t>(G) * A_L1_ITEM_ELEMS * sizeof(bf16);
    constexpr uint64_t A_L1_BASE       = static_cast<uint64_t>(L1_SLOTS) * H0_SLOT_B;
    constexpr uint32_t L0C_SLOTS       = 8u;

    uint32_t cur_nz_cnt = 0u;
    const uint32_t prefill = (my_chunks < L1_SLOTS) ? my_chunks : L1_SLOTS;
    for (uint32_t k = 0u; k < prefill; ++k) {
        uint32_t b, hl0, cnt;
        aic_cube_h0_decode_diag<G, DIAG_STEP>(k, blk, num_cores, p.B, panel_n, b, hl0, cnt);
        const uint64_t safe_slot = use_lut ? slot_lut[b] :
            ((aic_load_ssm_slot(p, b) > p.pad_slot_id) ? static_cast<uint64_t>(aic_load_ssm_slot(p, b)) : 0ull);
        aic_cube_h0_issue_burst_mte2<H0L2Hot, H0L2Lv>(
            p,
            l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
            l1_ptr<bf16>(A_L1_BASE + static_cast<uint64_t>(k) * A_SLOT_B),
            rec_st_gm, ws_xkq, panel_h0, panel_n, b, safe_slot, hl0, cnt, k, cur_nz_cnt);
    }

    uint32_t step = 0u;
    for (uint32_t bi = 0u; bi < my_chunks; ++bi) {
        const uint32_t s = bi % L1_SLOTS;
        uint32_t b, hl0, cnt;
        aic_cube_h0_decode_diag<G, DIAG_STEP>(bi, blk, num_cores, p.B, panel_n, b, hl0, cnt);
        const uint16_t eff2 = use_lut ? eff2_lut[b] :
            ((aic_load_ssm_slot(p, b) > p.pad_slot_id) ? static_cast<uint16_t>(2u * aic_batch_eff_steps(p, b)) : 0u);

        __cbuf__ bf16* h0_slot = l1_ptr<bf16>(static_cast<uint64_t>(s) * H0_SLOT_B);
        __cbuf__ bf16* a_slot  = l1_ptr<bf16>(A_L1_BASE + static_cast<uint64_t>(s) * A_SLOT_B);

        pipe_wait<PIPE_MTE2, PIPE_MTE1>(s);

        // Single batched L1->L0A load for ALL cnt items' Hi+Lo FRACTAL_NZ KQ2 (cnt*16 fracs = 16 KB <= 32 KB slot!)
        const uint32_t cur_l0a_slot = bi & 1u;
        __ca__ bf16* l0a_burst = l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0a_slot) << 15);
        if (bi >= 2u) {
            pipe_wait<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
        }
        asc_copy_l12l0a(l0a_burst, a_slot, 0u, 0u, 1u, static_cast<uint8_t>(cnt * 16u), 1, 1u);

        for (uint32_t g = 0u; g < cnt; ++g) {
            const uint32_t cur_l0 = step & 1u;
            const uint32_t cur_c  = step & (L0C_SLOTS - 1u);
            if (step >= 2u) {
                pipe_wait<PIPE_M, PIPE_MTE1>(cur_l0);
            }

            __ca__ bf16* l0a_hi = l0a_burst + static_cast<uint64_t>(g) * 4096ull;
            __ca__ bf16* l0a_lo = l0a_hi + 2048ull;
            __cb__ bf16* l0b    = l0b_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);

            asc_copy_l12l0b(
                l0b, h0_slot,
                static_cast<uint16_t>(g * 8u), 0u, 8u, 8u,
                static_cast<int16_t>(cnt * 8u), 8u);
            pipe_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

            pipe_wait<PIPE_MTE1, PIPE_M>(cur_l0);

            __cc__ float* l0c_cur = l0c_ptr<float>(L0CBaseBytes + (static_cast<uint64_t>(cur_c) << 13));
            if (eff2 > 0u) {
                // Zero-compromise 2-BF16 / 2-FP16 Hi+Lo L0C accumulation with native hardware unit_flag
                // (ENABLE_KEEP -> ENABLE_UPDATE): compile-time IsFp16 split keeps BF16 PIPE_M loop 100% branch-free!
                if constexpr (IsFp16) {
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(l0a_hi),
                        reinterpret_cast<__cb__ half*>(l0b),
                        FRACTAL_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(l0a_lo),
                        reinterpret_cast<__cb__ half*>(l0b),
                        FRACTAL_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                } else {
                    asc_mmad(
                        l0c_cur, l0a_hi, l0b,
                        FRACTAL_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur, l0a_lo, l0b,
                        FRACTAL_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                }

                if (step + 2u < my_items) {
                    pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                }
                if ((g + 1u == cnt) && (bi + 2u < my_chunks)) {
                    pipe_arrive<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }

                const uint32_t item_g = (hl0 + g) * p.B + b;
                asc_copy_l0c2gm(
                    ws_uw + static_cast<uint64_t>(item_g) * uw_item_elems,
                    l0c_cur,
                    HEAD_DIM, eff2,
                    HEAD_DIM, FRACTAL_W,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    asc_unit_flag_mode::ENABLE_UPDATE,
                    asc_quant_mode::NoQuant,
                    asc_relu_pre_mode::NONE,
                    false, true, false, false);
            } else {
                if (step + 2u < my_items) {
                    pipe_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                }
                if ((g + 1u == cnt) && (bi + 2u < my_chunks)) {
                    pipe_arrive<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
            }
            step += 1u;
        }

        if (bi + L1_SLOTS < my_chunks) {
            pipe_arrive<PIPE_MTE1, PIPE_MTE2>(s);
            pipe_wait<PIPE_MTE1, PIPE_MTE2>(s);
            uint32_t nb, nhl0, ncnt;
            aic_cube_h0_decode_diag<G, DIAG_STEP>(bi + L1_SLOTS, blk, num_cores, p.B, panel_n, nb, nhl0, ncnt);
            const uint64_t n_slot = use_lut ? slot_lut[nb] :
                ((aic_load_ssm_slot(p, nb) > p.pad_slot_id) ? static_cast<uint64_t>(aic_load_ssm_slot(p, nb)) : 0ull);
            aic_cube_h0_issue_burst_mte2<H0L2Hot, H0L2Lv>(p, h0_slot, a_slot, rec_st_gm, ws_xkq, panel_h0, panel_n, nb, n_slot, nhl0, ncnt, s, cur_nz_cnt);
        }
    }

    pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
    pipe_sync<PIPE_M, PIPE_MTE1>(0u);
    pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

template <uint32_t G = 2u, uint32_t L1_SLOTS = 6u, uint32_t DIAG_STEP = 7u, bool H0L2Hot = false, uint64_t L0CBaseBytes = 0ull, bool H0L2Lv = false>
__aicore__ inline void aic_run_cube_h0_panel(
    const MegaKdaParams& p,
    __gm__ const bf16* ws_xkq,
    __gm__ float* ws_uw,
    uint32_t panel_h0,
    uint32_t panel_n,
    uint32_t blk,
    uint32_t num_cores
) {
    if (__builtin_expect(p.rec_state_is_bf16 == 2u, 0)) {
        aic_run_cube_h0_panel_impl<G, L1_SLOTS, DIAG_STEP, H0L2Hot, L0CBaseBytes, H0L2Lv, true>(
            p, ws_xkq, ws_uw, panel_h0, panel_n, blk, num_cores);
    } else {
        aic_run_cube_h0_panel_impl<G, L1_SLOTS, DIAG_STEP, H0L2Hot, L0CBaseBytes, H0L2Lv, false>(
            p, ws_xkq, ws_uw, panel_h0, panel_n, blk, num_cores);
    }
}

}  // namespace megakda
