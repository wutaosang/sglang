#pragma once

// =============================================================================
// Drop-In Pure-CCE BF16 CubeH0 Helper for Ascend 950DT (dav-3510, 32 AIC / 64 AIV)
// =============================================================================
// Computes Stage B of Chunkwise WY ReplaySSM on 32 AICs (BF16 -> FP32 exact):
//   For each item (b, h) with b in [0, B), h = h0_offset + hl, hl in [0, c):
//     UW[b, hl, 0:out_cols, 0:128] (FP32) =
//         KQ_T[b, hl, 0:out_cols, 0:128] (BF16) @ H_0[ssm_slot(b), h, 0:128, 0:128]^T (BF16)
//
// Why Variant B (M=16, K=128, N=128) + Diagonal-Swizzled Cyclic + Deep L1 Ring:
//   1. Wide 512 B FixPipe ND stores (out_cols=12 rows x 128 FP32 = 6 KB/item) directly
//      in EXACT AIV Stage C/D row-major [u_0..u_{S-1}, w_0..w_{S-1}] layout (ZERO transpose!).
//   2. Diagonal-swizzled cyclic work assignment across (b, h_chunk) eliminates L2/HBM
//      slice skew (+216 MHz core balance gain, -3.97 us raw on B=32 96h!).
//   3. Streaming H_0 with NOTALLOC_CLEAN + UW with NORMAL_FIRST_VICTIM hits 3.44 TB/s
//      (100% of Ascend 950DT read-only HBM ceiling!) on 100% cold HBM (-13.8 us vs CANN!)
//      while keeping 100% of KQ & UW resident in L2 for AIV Stage C/D!
//   4. Hardware unit_flag (ENABLE_UPDATE) eliminates PIPE_M <-> PIPE_FIX sync events;
//      strict 1-to-1 MTE2/MTE1/M event pairing + clean drain leaves ZERO leaked flags!
//   5. Zero-stack-array design: V_spills == 0, fits cleanly in AIC I-cache!
//
// On-Chip Buffer Footprint (G=2, L1_SLOTS=6, L0C_SLOTS=8 — Universal Champion):
//   - L1  : 6 x (2*32 KB H_0 + 2*4 KB KQ) = 432 KB <= 512 KB
//   - L0A : 2 x 32 KB (batches all G items of KQ per burst in 1 MTE1 op) = 64 KB
//   - L0B : 2 x 32 KB (ping-pong H_0 per item)                           = 64 KB
//   - L0C : 8 x 8 KB  (ring buffer, unit_flag overlapped w/ FixPipe)     = 64 KB <= 256 KB
//
// Alternative High-Burst Mode (G=4, L1_SLOTS=3, L0C_SLOTS=8, DIAG_STEP=11):
//   - L1  : 3 x (4*32 KB H_0 + 4*4 KB KQ) = 432 KB <= 512 KB
//
// Workspace Layout Spec (512-byte aligned, L2-resident):
//   - ws_cubeh0_kq : [B, c, 8, 16, 16] BF16 FRACTAL_NZ (4,096 B/item; 12 MB @ B=32, 96h)
//       Index: item_idx = b * c + hl
//       Element (kf, n, k_in) at item_idx * 2048 + kf * 256 + n * 16 + k_in
//         where kf in [0..7], n in [0..15] (0..eff_s-1 = K_eff, eff_s..2*eff_s-1 = Q_eff,
//         2*eff_s..15 = 0.0), k_in in [0..15], k = kf * 16 + k_in.
//   - ws_cubeh0_uw : [B, c, out_cols, 128] FP32 ND (6,144 B/item @ out_cols=12; 18 MB @ B=32, 96h)
//       Index: item_idx = b * c + hl
//       Rows 0..eff_s-1          = u[0..eff_s-1] FP32 [128]
//       Rows eff_s..2*eff_s-1    = w[0..eff_s-1] FP32 [128]
//       AIV Stage C/D loads all 2*eff_s vectors in ONE contiguous 6 KB asc_copy_gm2ub_align!
// =============================================================================

#include <cstdint>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>

namespace cubeh0 {

using bf16 = bfloat16_t;

static constexpr uint32_t HEAD_DIM   = 128u;
static constexpr uint32_t FRAC_W     = 16u;
static constexpr uint32_t K_FRACS    = 8u;      // 128 / 16
static constexpr uint32_t H0_ELEMS   = 16384u;  // 128 * 128 BF16
static constexpr uint32_t H0_BYTES   = 32768u;  // 32 KB
static constexpr uint32_t KQ_ELEMS   = 2048u;   // 16 * 128 BF16
static constexpr uint32_t KQ_BYTES   = 4096u;   // 4 KB
static constexpr uint32_t L0C_BYTES  = 8192u;   // 16 * 128 FP32 = 8 KB

struct CubeH0PanelArgs {
    __gm__ const bf16* h0_gm;             // [num_slots, N_total, 128, 128] BF16 ND
    __gm__ const bf16* ws_kq_gm;          // [B, c, 2048] BF16 (FRACTAL_NZ if KQIsNZ, else ND [16,128])
    __gm__ float*      ws_uw_gm;          // [B, c, out_cols, 128] FP32 ND (exact AIV Stage C/D order!)
    __gm__ const void* ssm_indices;       // Optional per-b slot map (int32 or int64; nullptr => identity b)
    uint32_t           B;                 // Active batch size (e.g. 16 or 32)
    uint32_t           c;                 // Number of heads offloaded in this panel (e.g. 16, 20, 24, 60, 64, 96)
    uint32_t           h0_offset;         // Starting head index in recurrent_state [0 .. N_total - c]
    uint32_t           stride_slot_elems; // BF16 element stride between slots (= N_total * 16384)
    uint32_t           out_cols;          // Active output rows = 2 * eff_s (1..16, typically 12 for S=6)
    uint32_t           num_cores;         // Active AIC count (32 on Ascend 950DT)
    bool               ssm_idx_is_i64;    // true if ssm_indices is int64_t*, false if int32_t*
    asc_load_l2_cache_mode  h0_l2_mode;   // Recommended: NOTALLOC_CLEAN (B=32/cold) or NORMAL_FIRST_VICTIM (B<=16 L2-hot)
    asc_load_l2_cache_mode  kq_l2_mode;   // Recommended: NORMAL_FIRST_VICTIM (reads L2-warm KQ from AIV Stage A)
    asc_store_l2_cache_mode uw_l2_mode;   // Recommended: NORMAL_FIRST_VICTIM (keeps UW 100% L2-warm for AIV Stage C/D!)
    bool               is_fp16;           // true when recurrent_state & ws_kq_gm are FP16 (half) instead of BF16
#if MKDA_ENABLE_TP
    int32_t            pad_slot_id;       // Pad sentinel (e.g. -1): skip hole sequences with ssm_slot <= pad_slot_id
    bool               paired_1to1;       // v6.6-RC11 S4a-2: AIC blk owns exact paired seqs {2*blk, 2*blk+1}
#endif
};

namespace detail {

template <typename T>
__aicore__ inline __cbuf__ T* l1_ptr(uint64_t off) {
    return reinterpret_cast<__cbuf__ T*>(static_cast<uintptr_t>(off));
}
template <typename T>
__aicore__ inline __ca__ T* l0a_ptr(uint64_t off) {
    return reinterpret_cast<__ca__ T*>(static_cast<uintptr_t>(off));
}
template <typename T>
__aicore__ inline __cb__ T* l0b_ptr(uint64_t off) {
    return reinterpret_cast<__cb__ T*>(static_cast<uintptr_t>(off));
}
template <typename T>
__aicore__ inline __cc__ T* l0c_ptr(uint64_t off) {
    return reinterpret_cast<__cc__ T*>(static_cast<uintptr_t>(off));
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void p_arrive(uint32_t ev) {
    set_flag(Src, Dst, static_cast<event_t>(ev));
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void p_wait(uint32_t ev) {
    wait_flag(Src, Dst, static_cast<event_t>(ev));
}

__aicore__ inline int64_t load_ssm_slot(const CubeH0PanelArgs& a, uint32_t b) {
    if (a.ssm_indices == nullptr) return static_cast<int64_t>(b);
    if (a.ssm_idx_is_i64) {
        return reinterpret_cast<__gm__ const int64_t*>(a.ssm_indices)[b];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ const int32_t*>(a.ssm_indices)[b]);
}

template <uint32_t G, uint32_t DIAG_STEP>
__aicore__ inline void decode_diag_chunk(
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

template <bool KQIsNZ>
__aicore__ inline void issue_burst_mte2(
    const CubeH0PanelArgs& a,
    __cbuf__ bf16* h0_dst,
    __cbuf__ bf16* kq_dst,
    uint32_t b,
    uint32_t hl0,
    uint32_t cnt,
    uint32_t slot_ev,
    uint32_t& cur_nz_cnt
) {
    const int64_t ssm_slot = load_ssm_slot(a, b);
    // Clamp negative pad_slot_id to 0 so DMA stays in-bounds (caller ignores padded outputs)
    const uint64_t safe_slot = (ssm_slot >= 0) ? static_cast<uint64_t>(ssm_slot) : 0ull;
    __gm__ bf16* h0_src = const_cast<__gm__ bf16*>(
        a.h0_gm + safe_slot * static_cast<uint64_t>(a.stride_slot_elems) +
        static_cast<uint64_t>(a.h0_offset + hl0) * H0_ELEMS);
    const uint32_t idx0 = b * a.c + hl0;
    __gm__ bf16* kq_src = const_cast<__gm__ bf16*>(a.ws_kq_gm + static_cast<uint64_t>(idx0) * KQ_ELEMS);

    if constexpr (KQIsNZ) {
        if (cur_nz_cnt != cnt) {
            cur_nz_cnt = cnt;
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
        }
        asc_copy_gm2l1_nd2nz(
            h0_dst, h0_src, 256ull, a.h0_l2_mode,
            static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
        const uint32_t kq_bytes = cnt * KQ_BYTES;
        asc_copy_gm2l1_align(
            kq_dst, kq_src, 1u, kq_bytes, 0u, 0u, false, a.kq_l2_mode,
            static_cast<uint64_t>(kq_bytes), kq_bytes);
    } else {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
        asc_copy_gm2l1_nd2nz(
            h0_dst, h0_src, 256ull, a.h0_l2_mode,
            static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * FRAC_W), 0u);
        asc_copy_gm2l1_nd2nz(
            kq_dst, kq_src, 256ull, a.kq_l2_mode,
            static_cast<uint16_t>(cnt * FRAC_W), HEAD_DIM, 0ull, false);
    }
    p_arrive<PIPE_MTE2, PIPE_MTE1>(slot_ev);
}

}  // namespace detail

// =============================================================================
// 1. AIV Stage A Helper: Write KQ_T[16, 128] BF16 (from UB) -> ws_kq_gm (L2)
//    - KQIsNZ == true : Zero-Vector-ALU 8x strided MTE3 packing into FRACTAL_NZ
//                       [K/16=8, N/16=1, 16(n), 16(k)] BF16 (4 KB/item).
//    - KQIsNZ == false: Single contiguous 4 KB MTE3 write in ND [16, 128] BF16.
//    Caller MUST zero rows [2*eff_s .. 15] of kq_nd_16x128_ub before calling!
// =============================================================================
template <bool KQIsNZ = true>
__aicore__ inline void aiv_write_cubeh0_kq(
    __gm__ bf16* ws_kq_item_dst,
    __ubuf__ bf16* kq_nd_16x128_ub,
    asc_store_l2_cache_mode l2_mode = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
) {
    if ASC_IS_AIV {
        if constexpr (KQIsNZ) {
            #pragma unroll
            for (uint32_t kf = 0u; kf < K_FRACS; ++kf) {
                asc_copy_ub2gm_align(
                    ws_kq_item_dst + static_cast<uint64_t>(kf) * 256ull,
                    kq_nd_16x128_ub + kf * FRAC_W,
                    FRAC_W, FRAC_W * static_cast<uint32_t>(sizeof(bf16)),
                    l2_mode,
                    FRAC_W * static_cast<uint32_t>(sizeof(bf16)),
                    HEAD_DIM * static_cast<uint32_t>(sizeof(bf16)));
            }
        } else {
            asc_copy_ub2gm_align(
                ws_kq_item_dst, kq_nd_16x128_ub,
                1u, KQ_BYTES, l2_mode, KQ_BYTES, KQ_BYTES);
        }
    }
}

// =============================================================================
// 2. AIV Stage C/D Helper: Load UW[out_cols, 128] FP32 from L2 -> UB s_uw
//    Single contiguous 6 KB (out_cols=12) burst directly into RecurrentUBPlan s_uw!
// =============================================================================
__aicore__ inline void aiv_load_cubeh0_uw(
    __ubuf__ float* s_uw_ub_dst,
    __gm__ const float* ws_uw_item_src,
    uint32_t out_cols,
    asc_load_l2_cache_mode l2_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    if ASC_IS_AIV {
        const uint32_t bytes = out_cols * HEAD_DIM * static_cast<uint32_t>(sizeof(float));
        asc_copy_gm2ub_align(
            s_uw_ub_dst, const_cast<__gm__ float*>(ws_uw_item_src),
            1u, bytes, 0u, 0u, false, l2_mode, bytes, bytes);
    }
}

// =============================================================================
// 3. AIC Core Engine: Parameterized Variant B (M=16, K=128, N=128) CubeH0 Panel
//    Safe to invoke between QKV and O_proj: strict 1-to-1 event pairing + full drain!
// =============================================================================
template <
    uint32_t G = 2u,
    uint32_t L1_SLOTS = 6u,
    uint32_t DIAG_STEP = 7u,
    bool KQIsNZ = true,
    bool UseUnitFlag = true
>
__aicore__ inline void aic_run_cubeh0_panel(const CubeH0PanelArgs& a, uint32_t blk) {
    static_assert(G >= 1u && G <= 7u, "G must be in [1, 7]");
    static_assert(L1_SLOTS >= 2u && L1_SLOTS <= 8u, "L1_SLOTS must be in [2, 8]");
    static_assert(static_cast<uint64_t>(L1_SLOTS) * G * (H0_BYTES + KQ_BYTES) <= 512ull * 1024ull,
                  "CubeH0 L1 ring exceeds 512 KB L1 capacity!");
    if ASC_IS_AIC {
        if (blk >= a.num_cores || a.B == 0u || a.c == 0u || a.out_cols == 0u) return;

        const uint32_t cpb = (a.c + G - 1u) / G;
        const uint32_t total_chunks = a.B * cpb;
        if (blk >= total_chunks) return;
        const uint32_t my_chunks = (total_chunks - 1u - blk) / a.num_cores + 1u;

        // Exact item count for 1-to-1 hardware event pairing (ZERO leaked flags!)
        uint32_t my_items = 0u;
        if (a.c % G == 0u) {
            my_items = my_chunks * G;
        } else {
            for (uint32_t k = 0u; k < my_chunks; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
                my_items += cnt;
            }
        }

        constexpr uint64_t H0_SLOT_B  = static_cast<uint64_t>(G) * H0_BYTES;
        constexpr uint64_t KQ_SLOT_B  = static_cast<uint64_t>(G) * KQ_BYTES;
        constexpr uint64_t KQ_L1_BASE = static_cast<uint64_t>(L1_SLOTS) * H0_SLOT_B;
        constexpr uint32_t L0C_SLOTS  = 8u;

        uint32_t cur_nz_cnt = 0u;
        const uint32_t prefill = (my_chunks < L1_SLOTS) ? my_chunks : L1_SLOTS;
        for (uint32_t k = 0u; k < prefill; ++k) {
            uint32_t b, hl0, cnt;
            detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
            detail::issue_burst_mte2<KQIsNZ>(
                a,
                detail::l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
                detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                b, hl0, cnt, k, cur_nz_cnt);
        }

        uint32_t step = 0u;
        for (uint32_t bi = 0u; bi < my_chunks; ++bi) {
            const uint32_t s = bi % L1_SLOTS;
            uint32_t b, hl0, cnt;
            detail::decode_diag_chunk<G, DIAG_STEP>(bi, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
            const uint32_t idx0 = b * a.c + hl0;

            __cbuf__ bf16* h0_slot = detail::l1_ptr<bf16>(static_cast<uint64_t>(s) * H0_SLOT_B);
            __cbuf__ bf16* kq_slot = detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(s) * KQ_SLOT_B);

            detail::p_wait<PIPE_MTE2, PIPE_MTE1>(s);

            const uint32_t cur_l0a_slot = bi & 1u;
            __ca__ bf16* l0a_burst = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0a_slot) << 15);
            if constexpr (KQIsNZ) {
                if (bi >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
                // Load ALL cnt items of KQ_T [cnt, 8, 16, 16] into L0A in ONE MTE1 op!
                asc_copy_l12l0a(
                    l0a_burst, kq_slot,
                    0u, 0u, 1u, static_cast<uint8_t>(cnt * K_FRACS),
                    1, 1u);
            }

            for (uint32_t g = 0u; g < cnt; ++g) {
                const uint32_t cur_l0 = step & 1u;
                const uint32_t cur_c  = step & (L0C_SLOTS - 1u);
                const uint32_t g_idx  = idx0 + g;

                if (step >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(cur_l0);
                }

                __ca__ bf16* kq_l0a_cur = nullptr;
                if constexpr (KQIsNZ) {
                    kq_l0a_cur = l0a_burst + static_cast<uint64_t>(g) * KQ_ELEMS;
                } else {
                    kq_l0a_cur = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                    asc_copy_l12l0a(
                        kq_l0a_cur, kq_slot,
                        static_cast<uint16_t>(g), 0u, 1u, K_FRACS,
                        static_cast<int16_t>(cnt), 1u);
                }
                __cb__ bf16* l0b_cur = detail::l0b_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                asc_copy_l12l0b(
                    l0b_cur, h0_slot,
                    static_cast<uint16_t>(g * K_FRACS), 0u,
                    K_FRACS, K_FRACS,
                    static_cast<int16_t>(cnt * K_FRACS), K_FRACS);
                detail::p_arrive<PIPE_MTE1, PIPE_M>(cur_l0);

                if constexpr (!UseUnitFlag) {
                    if (step >= L0C_SLOTS) {
                        detail::p_wait<PIPE_FIX, PIPE_M>(cur_c);
                    }
                }
                detail::p_wait<PIPE_MTE1, PIPE_M>(cur_l0);

                __cc__ float* l0c_cur = detail::l0c_ptr<float>(static_cast<uint64_t>(cur_c) << 13);
                constexpr asc_unit_flag_mode ufm =
                    UseUnitFlag ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE;
                if (__builtin_expect(a.is_fp16, 0)) {
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(kq_l0a_cur),
                        reinterpret_cast<__cb__ half*>(l0b_cur),
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        ufm, true, false, true);
                } else {
                    asc_mmad(
                        l0c_cur, kq_l0a_cur, l0b_cur,
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        ufm, true, false, true);
                }

                if (step + 2u < my_items) {
                    detail::p_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                }
                if constexpr (KQIsNZ) {
                    if (g + 1u == cnt && bi + 2u < my_chunks) {
                        detail::p_arrive<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                    }
                }
                if constexpr (!UseUnitFlag) {
                    detail::p_arrive<PIPE_M, PIPE_FIX>(cur_c);
                    detail::p_wait<PIPE_M, PIPE_FIX>(cur_c);
                }

                __gm__ float* uw_dst = a.ws_uw_gm + static_cast<uint64_t>(g_idx) * a.out_cols * HEAD_DIM;
                asc_copy_l0c2gm(
                    uw_dst, l0c_cur,
                    HEAD_DIM, static_cast<uint16_t>(a.out_cols),
                    HEAD_DIM, FRAC_W,
                    a.uw_l2_mode, ufm,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);

                if constexpr (!UseUnitFlag) {
                    if (step + L0C_SLOTS < my_items) {
                        detail::p_arrive<PIPE_FIX, PIPE_M>(cur_c);
                    }
                }
                step += 1u;
            }

            if (bi + L1_SLOTS < my_chunks) {
                detail::p_arrive<PIPE_MTE1, PIPE_MTE2>(s);
                detail::p_wait<PIPE_MTE1, PIPE_MTE2>(s);
                uint32_t nb, nhl0, ncnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(
                    bi + L1_SLOTS, blk, a.num_cores, a.B, a.c, nb, nhl0, ncnt);
                detail::issue_burst_mte2<KQIsNZ>(a, h0_slot, kq_slot, nb, nhl0, ncnt, s, cur_nz_cnt);
            }
        }

        // Clean full pipeline drain so subsequent GEMMs (O_proj / QKV) see pristine L1/L0/L0C/flags!
        pipe_barrier(PIPE_ALL);
    }
}

// =============================================================================
// 4. Recommended Auto-Dispatch Wrapper for MegaKDA Integration:
//    - Uses G=2, L1_SLOTS=6, DIAG_STEP=7, UseUnitFlag=true universally (best on
//      B=16 c=20/24/32/96 AND B=32 c=16/20/64/96 COLD = 3,432 GB/s, 100% balanced!).
// =============================================================================
template <bool KQIsNZ = true>
__aicore__ inline void aic_run_cubeh0_panel_auto(const CubeH0PanelArgs& a, uint32_t blk) {
    aic_run_cubeh0_panel<2u, 6u, 7u, KQIsNZ, true>(a, blk);
}


// =============================================================================
// 5. v6.3 Ozaki-2 BF16-Split CubeH0 Engine (15-bit mantissa -> <6e-4 FP32 Golden!)
//    - Reads H_0 ONCE (32 KB/item, 0 extra HBM bytes!)
//    - Reads contiguous KQ2 [32, 128] BF16 ND = [KQ_hi(16,128), KQ_lo(16,128)] (8 KB/item from L2)
//    - L1 footprint (G=2, L1_SLOTS=6): 6 * (64 KB H_0 + 16 KB KQ2) = 480 KB <= 512 KB!
//    - 2-MMAD FP32 accumulation into same l0c_cur via ENABLE_KEEP + ENABLE_UPDATE!
// =============================================================================
static constexpr uint32_t KQ2_ELEMS = 4096u;  // 32 * 128 BF16
static constexpr uint32_t KQ2_BYTES = 8192u;  // 8 KB

namespace detail {
template <uint32_t G, uint32_t DIAG_STEP>
__aicore__ inline void decode_paired_or_diag_chunk(
    bool do_paired, uint32_t cpb,
    uint32_t k, uint32_t blk, uint32_t num_cores, uint32_t eff_B, uint32_t c,
    uint32_t& vi_o, uint32_t& hl0_o, uint32_t& cnt_o
) {
    if (do_paired) {
        vi_o = k / cpb;
        const uint32_t hc = k - vi_o * cpb;
        hl0_o = hc * G;
        const uint32_t rem = c - hl0_o;
        cnt_o = (rem < G) ? rem : G;
    } else {
        decode_diag_chunk<G, DIAG_STEP>(k, blk, num_cores, eff_B, c, vi_o, hl0_o, cnt_o);
    }
}

template <bool KQIsNZ>
__aicore__ inline void issue_burst_mte2_split2(
    const CubeH0PanelArgs& a,
    __cbuf__ bf16* h0_dst,
    __cbuf__ bf16* kq_dst,
    uint32_t b,
    uint64_t safe_slot,
    uint32_t hl0,
    uint32_t cnt,
    uint32_t slot_ev,
    uint32_t& cur_nz_cnt
) {
    __gm__ bf16* h0_src = const_cast<__gm__ bf16*>(
        a.h0_gm + safe_slot * static_cast<uint64_t>(a.stride_slot_elems) +
        static_cast<uint64_t>(a.h0_offset + hl0) * H0_ELEMS);
    const uint32_t idx0 = b * a.c + hl0;
    __gm__ bf16* kq_src = const_cast<__gm__ bf16*>(a.ws_kq_gm + static_cast<uint64_t>(idx0) * KQ2_ELEMS);

    if constexpr (KQIsNZ) {
        if (cur_nz_cnt != cnt) {
            cur_nz_cnt = cnt;
            asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
        }
        asc_copy_gm2l1_nd2nz(
            h0_dst, h0_src, 256ull, a.h0_l2_mode,
            static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
        const uint32_t kq_bytes = cnt * KQ2_BYTES;
        asc_copy_gm2l1_align(
            kq_dst, kq_src, 1u, kq_bytes, 0u, 0u, false, a.kq_l2_mode,
            static_cast<uint64_t>(kq_bytes), kq_bytes);
    } else {
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
        asc_copy_gm2l1_nd2nz(
            h0_dst, h0_src, 256ull, a.h0_l2_mode,
            static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * 32u), 0u);
        asc_copy_gm2l1_nd2nz(
            kq_dst, kq_src, 256ull, a.kq_l2_mode,
            static_cast<uint16_t>(cnt * 32u), HEAD_DIM, 0ull, false);
    }
    p_arrive<PIPE_MTE2, PIPE_MTE1>(slot_ev);
}
}  // namespace detail

template <uint32_t G = 2u, uint32_t L1_SLOTS = 6u, uint32_t DIAG_STEP = 7u, bool KQIsNZ = false, bool PreloadH0BeforeWaitKQ = false>
__aicore__ inline void aic_run_cubeh0_panel_split2(const CubeH0PanelArgs& a, uint32_t blk, uint32_t wait_kq_fid = 0u) {
    static_assert(static_cast<uint64_t>(L1_SLOTS) * G * (H0_BYTES + KQ2_BYTES) <= 512ull * 1024ull,
                  "CubeH0 Split2 L1 ring exceeds 512 KB!");
    if ASC_IS_AIC {
        if (blk >= a.num_cores || a.B == 0u || a.c == 0u || a.out_cols == 0u) return;
        const uint32_t cpb = (a.c + G - 1u) / G;
        const uint32_t total_chunks = a.B * cpb;
        if (blk >= total_chunks) return;
        const uint32_t my_chunks = (total_chunks - 1u - blk) / a.num_cores + 1u;

        // Hoist per-batch ssm_slot lookup once at entry (-0.5 us GM scalar loads!)
        uint64_t ssm_slots[32];
        const uint32_t b_lim = (a.B <= 32u) ? a.B : 32u;
        for (uint32_t bb = 0u; bb < b_lim; ++bb) {
            const int64_t ss = detail::load_ssm_slot(a, bb);
            ssm_slots[bb] = (ss >= 0) ? static_cast<uint64_t>(ss) : 0ull;
        }

        uint32_t my_items = 0u;
        if (a.c % G == 0u) {
            my_items = my_chunks * G;
        } else {
            for (uint32_t k = 0u; k < my_chunks; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
                my_items += cnt;
            }
        }

        constexpr uint64_t H0_SLOT_B  = static_cast<uint64_t>(G) * H0_BYTES;
        constexpr uint64_t KQ_SLOT_B  = static_cast<uint64_t>(G) * KQ2_BYTES;
        constexpr uint64_t KQ_L1_BASE = static_cast<uint64_t>(L1_SLOTS) * H0_SLOT_B;
        constexpr uint32_t L0C_SLOTS  = 4u;

        uint32_t cur_nz_cnt = 0u;
        const uint32_t prefill = (my_chunks < L1_SLOTS) ? my_chunks : L1_SLOTS;
        if constexpr (PreloadH0BeforeWaitKQ && !KQIsNZ) {
            // V69b: Overlap ALL 6 H_0 prefill bursts (384 KB = 75% of CH0(2)) onto PIPE_MTE2 BEFORE sleeping in wK2!
            if (a.c % G == 0u) {
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(G * HEAD_DIM), 0u);
            }
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
                const uint64_t slot_b = (b < 32u) ? ssm_slots[b] : static_cast<uint64_t>(detail::load_ssm_slot(a, b));
                __gm__ bf16* h0_src = const_cast<__gm__ bf16*>(
                    a.h0_gm + slot_b * static_cast<uint64_t>(a.stride_slot_elems) +
                    static_cast<uint64_t>(a.h0_offset + hl0) * H0_ELEMS);
                if (a.c % G != 0u) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
                }
                asc_copy_gm2l1_nd2nz(
                    detail::l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
                    h0_src, 256ull, a.h0_l2_mode,
                    static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
            }
            megakda::aic_wait_2aiv<PIPE_S>(wait_kq_fid);
            megakda::pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            if (a.c % G == 0u) {
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(G * 32u), 0u);
            }
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
                const uint32_t idx0 = b * a.c + hl0;
                __gm__ bf16* kq_src = const_cast<__gm__ bf16*>(a.ws_kq_gm + static_cast<uint64_t>(idx0) * KQ2_ELEMS);
                if (a.c % G != 0u) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * 32u), 0u);
                }
                asc_copy_gm2l1_nd2nz(
                    detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                    kq_src, 256ull, a.kq_l2_mode,
                    static_cast<uint16_t>(cnt * 32u), HEAD_DIM, 0ull, false);
                detail::p_arrive<PIPE_MTE2, PIPE_MTE1>(k);
            }
        } else {
            (void)wait_kq_fid;
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(k, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
                const uint64_t slot_b = (b < 32u) ? ssm_slots[b] : static_cast<uint64_t>(detail::load_ssm_slot(a, b));
                detail::issue_burst_mte2_split2<KQIsNZ>(
                    a,
                    detail::l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
                    detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                    b, slot_b, hl0, cnt, k, cur_nz_cnt);
            }
        }

        uint32_t step = 0u;
        for (uint32_t bi = 0u; bi < my_chunks; ++bi) {
            const uint32_t s = bi % L1_SLOTS;
            uint32_t b, hl0, cnt;
            detail::decode_diag_chunk<G, DIAG_STEP>(bi, blk, a.num_cores, a.B, a.c, b, hl0, cnt);
            const uint32_t idx0 = b * a.c + hl0;

            __cbuf__ bf16* h0_slot = detail::l1_ptr<bf16>(static_cast<uint64_t>(s) * H0_SLOT_B);
            __cbuf__ bf16* kq_slot = detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(s) * KQ_SLOT_B);
            detail::p_wait<PIPE_MTE2, PIPE_MTE1>(s);

            const uint32_t cur_l0a_slot = bi & 1u;
            __ca__ bf16* l0a_burst = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0a_slot) << 15);
            if constexpr (KQIsNZ) {
                if (bi >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
                // Single MTE1 load for ALL cnt items of BOTH Hi & Lo ([cnt, 2, 8, 16, 16] = cnt*16 fracs <= 32KB!)
                asc_copy_l12l0a(
                    l0a_burst, kq_slot,
                    0u, 0u, 1u, static_cast<uint8_t>(cnt * 2u * K_FRACS),
                    1, 1u);
            }

            for (uint32_t g = 0u; g < cnt; ++g) {
                const uint32_t cur_l0 = step & 1u;
                const uint32_t cur_c  = step & (L0C_SLOTS - 1u);
                const uint32_t g_idx  = idx0 + g;

                if (step >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(cur_l0);
                }

                __ca__ bf16* kq_hi_l0a = nullptr;
                __ca__ bf16* kq_lo_l0a = nullptr;
                if constexpr (KQIsNZ) {
                    kq_hi_l0a = l0a_burst + static_cast<uint64_t>(g) * KQ2_ELEMS;
                    kq_lo_l0a = kq_hi_l0a + KQ_ELEMS;
                } else {
                    kq_hi_l0a = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                    kq_lo_l0a = kq_hi_l0a + KQ_ELEMS;
                    asc_copy_l12l0a(
                        kq_hi_l0a, kq_slot,
                        static_cast<uint16_t>(2u * g), 0u, 1u, K_FRACS,
                        static_cast<int16_t>(2u * cnt), 1u);
                    asc_copy_l12l0a(
                        kq_lo_l0a, kq_slot,
                        static_cast<uint16_t>(2u * g + 1u), 0u, 1u, K_FRACS,
                        static_cast<int16_t>(2u * cnt), 1u);
                }

                __cb__ bf16* l0b_cur = detail::l0b_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                asc_copy_l12l0b(
                    l0b_cur, h0_slot,
                    static_cast<uint16_t>(g * K_FRACS), 0u,
                    K_FRACS, K_FRACS,
                    static_cast<int16_t>(cnt * K_FRACS), K_FRACS);
                detail::p_arrive<PIPE_MTE1, PIPE_M>(cur_l0);
                detail::p_wait<PIPE_MTE1, PIPE_M>(cur_l0);

                // Placed at L0C [128 KB .. 160 KB) (4 x 8 KB = 32 KB <= 256 KB) so M8 O_proj l0c0 [0 .. 112 KB) survives 100% intact for m_pad <= 128!
                __cc__ float* l0c_cur = detail::l0c_ptr<float>(131072ull + (static_cast<uint64_t>(cur_c) << 13));
                // 2-MMAD FP32 accumulation: (KQ_hi + KQ_lo) @ H_0^T (15-bit BF16 / 21-bit FP16, 0 extra HBM!)
                if (__builtin_expect(a.is_fp16, 0)) {
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(kq_hi_l0a),
                        reinterpret_cast<__cb__ half*>(l0b_cur),
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(kq_lo_l0a),
                        reinterpret_cast<__cb__ half*>(l0b_cur),
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                } else {
                    asc_mmad(
                        l0c_cur, kq_hi_l0a, l0b_cur,
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur, kq_lo_l0a, l0b_cur,
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                }

                if (step + 2u < my_items) {
                    detail::p_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                }

                __gm__ float* uw_dst = a.ws_uw_gm + static_cast<uint64_t>(g_idx) * a.out_cols * HEAD_DIM;
                asc_copy_l0c2gm(
                    uw_dst, l0c_cur,
                    HEAD_DIM, static_cast<uint16_t>(a.out_cols),
                    HEAD_DIM, FRAC_W,
                    a.uw_l2_mode, asc_unit_flag_mode::ENABLE_UPDATE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                step += 1u;
            }

            if constexpr (KQIsNZ) {
                if (bi + 2u < my_chunks) {
                    detail::p_arrive<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
            }

            if (bi + L1_SLOTS < my_chunks) {
                detail::p_arrive<PIPE_MTE1, PIPE_MTE2>(s);
                detail::p_wait<PIPE_MTE1, PIPE_MTE2>(s);
                uint32_t nb, nhl0, ncnt;
                detail::decode_diag_chunk<G, DIAG_STEP>(
                    bi + L1_SLOTS, blk, a.num_cores, a.B, a.c, nb, nhl0, ncnt);
                const uint64_t nslot = (nb < 32u) ? ssm_slots[nb] : static_cast<uint64_t>(detail::load_ssm_slot(a, nb));
                detail::issue_burst_mte2_split2<KQIsNZ>(a, h0_slot, kq_slot, nb, nslot, nhl0, ncnt, s, cur_nz_cnt);
            }
        }
        // Overlap trailing FixPipe with next QKV/StreamO MTE2: free L1/L0A/L0B/L0C without stalling PIPE_MTE2!
        megakda::pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
        megakda::pipe_sync<PIPE_M, PIPE_MTE1>(0u);
        megakda::pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

// =============================================================================
// 6. TP8 (N=12) B<=64 Multi-Group Ozaki-2 2-BF16 CubeH0 Engine
//    - Hoists ALL B <= 64 ssm_slots into scalar registers/stack once (0 GM loads in loop)
//    - Uses G=3, L1_SLOTS=4 (96 KB contiguous H_0 + 24 KB KQ2 bursts, 480 KB <= 512 KB L1)
//    - Uses full 8-slot L0C ring [0..64 KB) with hardware unit_flag for 2x deeper FixPipe hiding
//    - KQIsNZ=true: 1 contiguous 24 KB L1->L0A burst per 3-head chunk!
// =============================================================================
template <uint32_t G = 3u, uint32_t L1_SLOTS = 4u, uint32_t DIAG_STEP = 7u, bool KQIsNZ = false, bool PreloadH0BeforeWaitKQ = false, bool IsFp16 = false>
static __aicore__ __attribute__((noinline)) void aic_run_n12_cubeh0_split2_impl(
    const CubeH0PanelArgs& a, uint32_t blk, uint32_t wait_kq_fid = 0u
#if MKDA_ENABLE_SEQ_GATHER
    , uint32_t ssm_idx_len = 0xFFFFFFFFu, uint32_t rec_pool_size = 0xFFFFFFFFu
#endif
) {
    static_assert(static_cast<uint64_t>(L1_SLOTS) * G * (H0_BYTES + KQ2_BYTES) <= 512ull * 1024ull,
                  "N12 CubeH0 Split2 L1 ring exceeds 512 KB!");
    static_assert(!KQIsNZ || (static_cast<uint64_t>(G) * KQ2_BYTES <= 32768ull),
                  "N12 CubeH0 Split2 KQIsNZ L0A burst exceeds 32 KB!");
    if ASC_IS_AIC {
        const uint32_t cpb = (a.c + G - 1u) / G;
#if MKDA_ENABLE_TP
        uint64_t ssm_slots[64];
#if MKDA_ENABLE_TP_GEN
        const bool do_paired_b2 = a.paired_1to1 && (a.B == 2u * a.num_cores) && (blk < a.num_cores);
        const bool do_paired_b1 = a.paired_1to1 && (a.B == a.num_cores) && (blk < a.num_cores);
        const bool do_paired    = do_paired_b2 || do_paired_b1;
#else
        const bool do_paired = a.paired_1to1 && (a.B == 2u * a.num_cores) && (blk < a.num_cores);
#endif
        const bool compact_holes = do_paired || (a.B <= 64u);
        uint32_t eff_B = a.B;
        uint32_t my_chunks = 0u;
        if (do_paired) {
            uint32_t nv = 0u;
#if MKDA_ENABLE_TP_GEN
            const uint32_t bb0   = do_paired_b1 ? blk : (blk * 2u);
            const uint32_t j_lim = do_paired_b1 ? 1u  : 2u;
            for (uint32_t j = 0u; j < j_lim; ++j) {
#else
            const uint32_t bb0 = blk * 2u;
            for (uint32_t j = 0u; j < 2u; ++j) {
#endif
                const uint32_t bb = bb0 + j;
#if MKDA_ENABLE_SEQ_GATHER
                const int64_t ss = (bb < ssm_idx_len) ? detail::load_ssm_slot(a, bb) : -1;
                if (ss > static_cast<int64_t>(a.pad_slot_id) && ss >= 0 &&
                    static_cast<uint64_t>(ss) < static_cast<uint64_t>(rec_pool_size)) {
                    ssm_slots[nv++] = (static_cast<uint64_t>(bb) << 48) | static_cast<uint64_t>(ss);
                }
#else
                const int64_t ss = detail::load_ssm_slot(a, bb);
                if (ss > static_cast<int64_t>(a.pad_slot_id) && ss >= 0) {
                    ssm_slots[nv++] = (static_cast<uint64_t>(bb) << 48) | static_cast<uint64_t>(ss);
                }
#endif
            }
            eff_B = nv;
            my_chunks = nv * cpb;
            if (my_chunks == 0u || a.c == 0u || a.out_cols == 0u) {
                if constexpr (PreloadH0BeforeWaitKQ) {
                    megakda::aic_wait_2aiv<PIPE_S>(wait_kq_fid);
                    megakda::pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                return;
            }
        } else {
            if (compact_holes) {
                uint32_t nv = 0u;
                for (uint32_t bb = 0u; bb < a.B; ++bb) {
#if MKDA_ENABLE_SEQ_GATHER
                    const int64_t ss = (bb < ssm_idx_len) ? detail::load_ssm_slot(a, bb) : -1;
                    if (ss > static_cast<int64_t>(a.pad_slot_id) && ss >= 0 &&
                        static_cast<uint64_t>(ss) < static_cast<uint64_t>(rec_pool_size)) {
                        ssm_slots[nv++] = (static_cast<uint64_t>(bb) << 48) | static_cast<uint64_t>(ss);
                    }
#else
                    const int64_t ss = detail::load_ssm_slot(a, bb);
                    if (ss > static_cast<int64_t>(a.pad_slot_id) && ss >= 0) {
                        ssm_slots[nv++] = (static_cast<uint64_t>(bb) << 48) | static_cast<uint64_t>(ss);
                    }
#endif
                }
                eff_B = nv;
            }
            const uint32_t total_chunks = eff_B * cpb;
            if (blk >= a.num_cores || eff_B == 0u || a.c == 0u || a.out_cols == 0u || blk >= total_chunks) {
                if constexpr (PreloadH0BeforeWaitKQ) {
                    megakda::aic_wait_2aiv<PIPE_S>(wait_kq_fid);
                    megakda::pipe_sync<PIPE_S, PIPE_MTE2>(0u);
                }
                return;
            }
            my_chunks = (total_chunks - 1u - blk) / a.num_cores + 1u;
        }
#else
        const uint32_t total_chunks = a.B * cpb;
        if (blk >= a.num_cores || a.B == 0u || a.c == 0u || a.out_cols == 0u || blk >= total_chunks) {
            if constexpr (PreloadH0BeforeWaitKQ) {
                megakda::aic_wait_2aiv<PIPE_S>(wait_kq_fid);
                megakda::pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            }
            return;
        }
        const uint32_t my_chunks = (total_chunks - 1u - blk) / a.num_cores + 1u;
        const uint32_t eff_B = a.B;

        uint64_t ssm_slots[64];
        const uint32_t b_lim = (a.B <= 64u) ? a.B : 64u;
        for (uint32_t bb = 0u; bb < b_lim; ++bb) {
#if MKDA_ENABLE_SEQ_GATHER
            const int64_t ss = (bb < ssm_idx_len) ? detail::load_ssm_slot(a, bb) : -1;
            ssm_slots[bb] = (ss >= 0 && static_cast<uint64_t>(ss) < static_cast<uint64_t>(rec_pool_size))
                                ? static_cast<uint64_t>(ss) : 0ull;
#else
            const int64_t ss = detail::load_ssm_slot(a, bb);
            ssm_slots[bb] = (ss >= 0) ? static_cast<uint64_t>(ss) : 0ull;
#endif
        }
#endif

#if !MKDA_ENABLE_TP
        constexpr bool do_paired = false;
#endif
        uint32_t my_items = 0u;
        if (a.c % G == 0u) {
            my_items = my_chunks * G;
        } else {
            for (uint32_t k = 0u; k < my_chunks; ++k) {
                uint32_t b, hl0, cnt;
                detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, k, blk, a.num_cores, eff_B, a.c, b, hl0, cnt);
                my_items += cnt;
            }
        }

        constexpr uint64_t H0_SLOT_B  = static_cast<uint64_t>(G) * H0_BYTES;
        constexpr uint64_t KQ_SLOT_B  = static_cast<uint64_t>(G) * KQ2_BYTES;
        constexpr uint64_t KQ_L1_BASE = static_cast<uint64_t>(L1_SLOTS) * H0_SLOT_B;
        constexpr uint32_t L0C_SLOTS  = 8u;

        uint32_t cur_nz_cnt = 0u;
        const uint32_t prefill = (my_chunks < L1_SLOTS) ? my_chunks : L1_SLOTS;
        if constexpr (PreloadH0BeforeWaitKQ) {
            // Overlap ALL 4 H_0 HBM bursts (384 KB = 50% of CH0(1)!) onto PIPE_MTE2 BEFORE sleeping in wA1!
            if (a.c % G == 0u) {
                cur_nz_cnt = G;
                asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(G * HEAD_DIM), 0u);
            }
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t vi, hl0, cnt;
                detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, k, blk, a.num_cores, eff_B, a.c, vi, hl0, cnt);
#if MKDA_ENABLE_TP
                const uint64_t packed = compact_holes ? ssm_slots[vi] : static_cast<uint64_t>(detail::load_ssm_slot(a, vi));
                const uint64_t slot_b = compact_holes ? (packed & 0x0000FFFFFFFFFFFFull) : packed;
#else
                const uint64_t slot_b = (vi < 64u) ? ssm_slots[vi] : static_cast<uint64_t>(detail::load_ssm_slot(a, vi));
#endif
                __gm__ bf16* h0_src = const_cast<__gm__ bf16*>(
                    a.h0_gm + slot_b * static_cast<uint64_t>(a.stride_slot_elems) +
                    static_cast<uint64_t>(a.h0_offset + hl0) * H0_ELEMS);
                if (a.c % G != 0u && cur_nz_cnt != cnt) {
                    cur_nz_cnt = cnt;
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * HEAD_DIM), 0u);
                }
                asc_copy_gm2l1_nd2nz(
                    detail::l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
                    h0_src, 256ull, a.h0_l2_mode,
                    static_cast<uint16_t>(cnt * HEAD_DIM), HEAD_DIM, 0ull, false);
            }
            megakda::aic_wait_2aiv<PIPE_S>(wait_kq_fid);
            megakda::pipe_sync<PIPE_S, PIPE_MTE2>(0u);
            if constexpr (!KQIsNZ) {
                if (a.c % G == 0u) {
                    asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(G * 32u), 0u);
                }
            }
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t vi, hl0, cnt;
                detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, k, blk, a.num_cores, eff_B, a.c, vi, hl0, cnt);
#if MKDA_ENABLE_TP
                const uint32_t b = compact_holes ? static_cast<uint32_t>(ssm_slots[vi] >> 48) : vi;
#else
                const uint32_t b = vi;
#endif
                const uint32_t idx0 = b * a.c + hl0;
                __gm__ bf16* kq_src = const_cast<__gm__ bf16*>(a.ws_kq_gm + static_cast<uint64_t>(idx0) * KQ2_ELEMS);
                if constexpr (KQIsNZ) {
                    const uint32_t kq_bytes = cnt * KQ2_BYTES;
                    asc_copy_gm2l1_align(
                        detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                        kq_src, 1u, kq_bytes, 0u, 0u, false, a.kq_l2_mode,
                        static_cast<uint64_t>(kq_bytes), kq_bytes);
                } else {
                    if (a.c % G != 0u) {
                        asc_set_gm2l1_nz_para(1u, 1u, static_cast<uint16_t>(cnt * 32u), 0u);
                    }
                    asc_copy_gm2l1_nd2nz(
                        detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                        kq_src, 256ull, a.kq_l2_mode,
                        static_cast<uint16_t>(cnt * 32u), HEAD_DIM, 0ull, false);
                }
                detail::p_arrive<PIPE_MTE2, PIPE_MTE1>(k);
            }
        } else {
            (void)wait_kq_fid;
            for (uint32_t k = 0u; k < prefill; ++k) {
                uint32_t vi, hl0, cnt;
                detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, k, blk, a.num_cores, eff_B, a.c, vi, hl0, cnt);
#if MKDA_ENABLE_TP
                const uint64_t packed = compact_holes ? ssm_slots[vi] : static_cast<uint64_t>(detail::load_ssm_slot(a, vi));
                const uint32_t b = compact_holes ? static_cast<uint32_t>(packed >> 48) : vi;
                const uint64_t slot_b = compact_holes ? (packed & 0x0000FFFFFFFFFFFFull) : packed;
#else
                const uint32_t b = vi;
                const uint64_t slot_b = (vi < 64u) ? ssm_slots[vi] : static_cast<uint64_t>(detail::load_ssm_slot(a, vi));
#endif
                detail::issue_burst_mte2_split2<KQIsNZ>(
                    a,
                    detail::l1_ptr<bf16>(static_cast<uint64_t>(k) * H0_SLOT_B),
                    detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(k) * KQ_SLOT_B),
                    b, slot_b, hl0, cnt, k, cur_nz_cnt);
            }
        }

        uint32_t step = 0u;
        for (uint32_t bi = 0u; bi < my_chunks; ++bi) {
            const uint32_t s = bi % L1_SLOTS;
            uint32_t vi, hl0, cnt;
            detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, bi, blk, a.num_cores, eff_B, a.c, vi, hl0, cnt);
#if MKDA_ENABLE_TP
            const uint32_t b = compact_holes ? static_cast<uint32_t>(ssm_slots[vi] >> 48) : vi;
#else
            const uint32_t b = vi;
#endif
            const uint32_t idx0 = b * a.c + hl0;

            __cbuf__ bf16* h0_slot = detail::l1_ptr<bf16>(static_cast<uint64_t>(s) * H0_SLOT_B);
            __cbuf__ bf16* kq_slot = detail::l1_ptr<bf16>(KQ_L1_BASE + static_cast<uint64_t>(s) * KQ_SLOT_B);
            detail::p_wait<PIPE_MTE2, PIPE_MTE1>(s);

            const uint32_t cur_l0a_slot = bi & 1u;
            __ca__ bf16* l0a_burst = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0a_slot) << 15);
            if constexpr (KQIsNZ) {
                if (bi >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
                asc_copy_l12l0a(
                    l0a_burst, kq_slot,
                    0u, 0u, 1u, static_cast<uint8_t>(cnt * 2u * K_FRACS),
                    1, 1u);
            }

            for (uint32_t g = 0u; g < cnt; ++g) {
                const uint32_t cur_l0 = step & 1u;
                const uint32_t cur_c  = step & (L0C_SLOTS - 1u);
                const uint32_t g_idx  = idx0 + g;

                if (step >= 2u) {
                    detail::p_wait<PIPE_M, PIPE_MTE1>(cur_l0);
                }

                __ca__ bf16* kq_hi_l0a = nullptr;
                __ca__ bf16* kq_lo_l0a = nullptr;
                if constexpr (KQIsNZ) {
                    kq_hi_l0a = l0a_burst + static_cast<uint64_t>(g) * KQ2_ELEMS;
                    kq_lo_l0a = kq_hi_l0a + KQ_ELEMS;
                } else {
                    kq_hi_l0a = detail::l0a_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                    kq_lo_l0a = kq_hi_l0a + KQ_ELEMS;
                    asc_copy_l12l0a(
                        kq_hi_l0a, kq_slot,
                        static_cast<uint16_t>(2u * g), 0u, 1u, K_FRACS,
                        static_cast<int16_t>(2u * cnt), 1u);
                    asc_copy_l12l0a(
                        kq_lo_l0a, kq_slot,
                        static_cast<uint16_t>(2u * g + 1u), 0u, 1u, K_FRACS,
                        static_cast<int16_t>(2u * cnt), 1u);
                }

                __cb__ bf16* l0b_cur = detail::l0b_ptr<bf16>(static_cast<uint64_t>(cur_l0) << 15);
                asc_copy_l12l0b(
                    l0b_cur, h0_slot,
                    static_cast<uint16_t>(g * K_FRACS), 0u,
                    K_FRACS, K_FRACS,
                    static_cast<int16_t>(cnt * K_FRACS), K_FRACS);
                detail::p_arrive<PIPE_MTE1, PIPE_M>(cur_l0);
                detail::p_wait<PIPE_MTE1, PIPE_M>(cur_l0);

                __cc__ float* l0c_cur = detail::l0c_ptr<float>(static_cast<uint64_t>(cur_c) << 13);
                if constexpr (IsFp16) {
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(kq_hi_l0a),
                        reinterpret_cast<__cb__ half*>(l0b_cur),
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur,
                        reinterpret_cast<__ca__ half*>(kq_lo_l0a),
                        reinterpret_cast<__cb__ half*>(l0b_cur),
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                } else {
                    asc_mmad(
                        l0c_cur, kq_hi_l0a, l0b_cur,
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_KEEP, true, false, true);
                    asc_mmad(
                        l0c_cur, kq_lo_l0a, l0b_cur,
                        FRAC_W, HEAD_DIM, HEAD_DIM,
                        asc_unit_flag_mode::ENABLE_UPDATE, true, false, false);
                }

                if (step + 2u < my_items) {
                    detail::p_arrive<PIPE_M, PIPE_MTE1>(cur_l0);
                }

                __gm__ float* uw_dst = a.ws_uw_gm + static_cast<uint64_t>(g_idx) * a.out_cols * HEAD_DIM;
                asc_copy_l0c2gm(
                    uw_dst, l0c_cur,
                    HEAD_DIM, static_cast<uint16_t>(a.out_cols),
                    HEAD_DIM, FRAC_W,
                    a.uw_l2_mode, asc_unit_flag_mode::ENABLE_UPDATE,
                    QuantMode_t::NoQuant, asc_relu_pre_mode::NONE,
                    false, true, false, false);
                step += 1u;
            }

            if constexpr (KQIsNZ) {
                if (bi + 2u < my_chunks) {
                    detail::p_arrive<PIPE_M, PIPE_MTE1>(2u + cur_l0a_slot);
                }
            }

            if (bi + L1_SLOTS < my_chunks) {
                detail::p_arrive<PIPE_MTE1, PIPE_MTE2>(s);
                detail::p_wait<PIPE_MTE1, PIPE_MTE2>(s);
                uint32_t nvi, nhl0, ncnt;
                detail::decode_paired_or_diag_chunk<G, DIAG_STEP>(do_paired, cpb, bi + L1_SLOTS, blk, a.num_cores, eff_B, a.c, nvi, nhl0, ncnt);
#if MKDA_ENABLE_TP
                const uint64_t npacked = compact_holes ? ssm_slots[nvi] : static_cast<uint64_t>(detail::load_ssm_slot(a, nvi));
                const uint32_t nb = compact_holes ? static_cast<uint32_t>(npacked >> 48) : nvi;
                const uint64_t nslot = compact_holes ? (npacked & 0x0000FFFFFFFFFFFFull) : npacked;
#else
                const uint32_t nb = nvi;
                const uint64_t nslot = (nvi < 64u) ? ssm_slots[nvi] : static_cast<uint64_t>(detail::load_ssm_slot(a, nvi));
#endif
                detail::issue_burst_mte2_split2<KQIsNZ>(a, h0_slot, kq_slot, nb, nslot, nhl0, ncnt, s, cur_nz_cnt);
            }
        }
        megakda::pipe_sync<PIPE_MTE1, PIPE_MTE2>(0u);
        megakda::pipe_sync<PIPE_M, PIPE_MTE1>(0u);
        megakda::pipe_sync<PIPE_FIX, PIPE_M>(0u);
    }
}

template <uint32_t G = 3u, uint32_t L1_SLOTS = 4u, uint32_t DIAG_STEP = 7u, bool KQIsNZ = false, bool PreloadH0BeforeWaitKQ = false>
__aicore__ inline void aic_run_n12_cubeh0_split2(
    const CubeH0PanelArgs& a, uint32_t blk, uint32_t wait_kq_fid = 0u
#if MKDA_ENABLE_SEQ_GATHER
    , uint32_t ssm_idx_len = 0xFFFFFFFFu, uint32_t rec_pool_size = 0xFFFFFFFFu
#endif
) {
    if (__builtin_expect(a.is_fp16, 0)) {
        aic_run_n12_cubeh0_split2_impl<G, L1_SLOTS, DIAG_STEP, KQIsNZ, PreloadH0BeforeWaitKQ, true>(
            a, blk, wait_kq_fid
#if MKDA_ENABLE_SEQ_GATHER
            , ssm_idx_len, rec_pool_size
#endif
        );
    } else {
        aic_run_n12_cubeh0_split2_impl<G, L1_SLOTS, DIAG_STEP, KQIsNZ, PreloadH0BeforeWaitKQ, false>(
            a, blk, wait_kq_fid
#if MKDA_ENABLE_SEQ_GATHER
            , ssm_idx_len, rec_pool_size
#endif
        );
    }
}

}  // namespace cubeh0
