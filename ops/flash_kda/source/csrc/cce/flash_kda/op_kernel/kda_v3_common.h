#pragma once

// =============================================================================
// kda_v3_common.h - Zero-Stall Persistent & LLC-Windowed Split Orchestration
//                   Helpers for FlashKDA-Ascend v13 (0-ULP Equivalent to v9/v12).
//
// Core Orchestration Advances:
//   1. Continuous AIC WY -> Recurrence Chain (aic_wy_and_recurrence_chunk):
//      - Hides Q_dec(c) @ S_T(c) behind AIV inv16(c);
//      - Preloads A_qk (8 KB) + K_res^T (16 KB) in parallel w/ FixPipe(V_new -> L1);
//      - Streams ΔS -> UB & O -> GM asynchronously on PIPE_FIX without blocking
//        next chunk's Gram(c+1) MMAD (disjoint L0C regions [0..32KB] vs [128..224KB])!
//   2. PIPE_V || PIPE_MTE3 Overlapped inv16 + Early Post-ws_peer MTE2 Prefetch:
//      - Overlaps inv16 solve 100% w/ UB->L1 panels & overlaps ws_peer w/ HBM prefetch!
//   3. Lossless 0-ULP FP32 Window State Carry for LLC-Windowed 128K/150K/1M Split.
// =============================================================================

#include <cstdint>

#include "config.h"
#include "memory_plan.h"
#include "params.h"
#include "platform.h"
#include "vf_ops.h"

namespace kda_ascend {
namespace v3 {

__aicore__ inline void wait_mte3_v_if(bool &pending, uint32_t ev)
{
    if (pending) {
        kda_pipe_wait<PIPE_MTE3, PIPE_V>(ev);
        pending = false;
    }
}

__aicore__ inline void arrive_mte3_v(bool &pending, uint32_t ev)
{
    kda_pipe_arrive<PIPE_MTE3, PIPE_V>(ev);
    pending = true;
}

__aicore__ inline void aiv_init_pre_l1_zeros_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t sub,
                                                   bool &ev1_pending)
{
    wait_mte3_v_if(ev1_pending, 1u);
    zero_bf16_buf_vf(ub.pack_nz_stage, 4096u);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);

    const uint64_t pre_base = offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(sub) * sizeof(L1PrecomputeScratch);
    const uint64_t bdiag_base = pre_base + offsetof(L1PrecomputeScratch, b_diag64);
    const uint64_t t21_base = pre_base + offsetof(L1PrecomputeScratch, t21_pad64);

    asc_copy_ub2l1(l1_offset_ptr<bf16>(bdiag_base), ub.pack_nz_stage, KDA_CHUNK * KDA_CHUNK * sizeof(bf16));
    asc_copy_ub2l1(l1_offset_ptr<bf16>(t21_base), ub.pack_nz_stage, 2u, KDA_CHUNK_HALF, 0u, KDA_CHUNK_HALF);

    arrive_mte3_v(ev1_pending, 1u);
}

__aicore__ inline KDA_DEV_GM float *get_core_norm_sq_gm(const KdaAscendParams &params, uint32_t blk, uint32_t buf_slot,
                                                        uint32_t sub)
{
    KDA_DEV_GM uint8_t *ws_core = params.workspace + KdaWorkspaceOffsets::CORE_EXCHANGE_OFFSET +
                                  static_cast<uint64_t>(blk) * KdaWorkspaceOffsets::CORE_EXCHANGE_BYTES;
    return reinterpret_cast<KDA_DEV_GM float *>(ws_core + KdaWorkspaceOffsets::CORE_NORM_SQ_OFFSET) +
           static_cast<uint64_t>(buf_slot) * (4u * KDA_CHUNK) + static_cast<uint64_t>(sub) * (2u * KDA_CHUNK);
}

// =============================================================================
// Paged state_indices + has_initial_state + envelope-strided pool helpers
// Defined in config.h so Recurrent / Fused / Split kernels share one source.
// =============================================================================
using kda_ascend::ChainStateInfo;
using kda_ascend::resolve_chain_state_info;
using kda_ascend::resolve_state_out_slot;
using kda_ascend::state_slot_elem_offset;

// =============================================================================
// Decoupled State Load & Finish Init (Double-Buffered L1.s_t[st_slot])
// + Lossless 0-ULP FP32 Carry State Helpers for LLC-Windowed Long Context
// =============================================================================
template <bool HasStateIn, bool StateFP32>
__aicore__ inline void aiv_state_issue_load(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                            int32_t state_slot, bool load_init_state, uint32_t head, uint32_t v_start,
                                            uint32_t v_slice, uint32_t sub)
{
    if constexpr (HasStateIn) {
        if (!load_init_state || state_slot < 0) {
            return;
        }
        const uint32_t k_off = sub * KDA_D_HALF;
        const int64_t base_elem = state_slot_elem_offset(params, state_slot, head, v_start, k_off, false);
        if constexpr (StateFP32) {
            KDA_DEV_GM const float *src = reinterpret_cast<KDA_DEV_GM const float *>(params.initial_state) + base_elem;
            asc_copy_gm2ub_align(ub.state_init_stage_fp32, unconst_gm(src), v_slice, KDA_D_HALF * sizeof(float), 0u, 0u,
                                 false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, KDA_D * sizeof(float),
                                 KDA_D_HALF * sizeof(float));
        } else {
            KDA_DEV_GM const bf16 *src = reinterpret_cast<KDA_DEV_GM const bf16 *>(params.initial_state) + base_elem;
            asc_copy_gm2ub_align(ub.rec_pair_nz, unconst_gm(src), v_slice, KDA_D_HALF * sizeof(bf16), 0u, 0u, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, KDA_D * sizeof(bf16),
                                 KDA_D_HALF * sizeof(bf16));
        }
        kda_pipe_arrive<PIPE_MTE2, PIPE_V>(2u);
    } else {
        (void)ub;
        (void)params;
        (void)state_slot;
        (void)load_init_state;
        (void)head;
        (void)v_start;
        (void)v_slice;
        (void)sub;
    }
}

__aicore__ inline void aiv_carry_state_issue_load_fp32(__ubuf__ UnifiedBufferMemoryPlan &ub,
                                                       KDA_DEV_GM const float *carry_gm_base, uint32_t local_chain,
                                                       uint32_t v_start, uint32_t v_slice, uint32_t sub)
{
    const int64_t base_elem = static_cast<int64_t>(local_chain) * KDA_D * KDA_D +
                              static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(sub * KDA_D_HALF);
    asc_copy_gm2ub_align(ub.state_init_stage_fp32, unconst_gm(carry_gm_base + base_elem), v_slice,
                         KDA_D_HALF * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                         KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
    kda_pipe_arrive<PIPE_MTE2, PIPE_V>(2u);
}

__aicore__ inline void aiv_carry_state_finish_init_fp32(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t v_slice,
                                                        uint32_t sub, bool signal_state_ready, bool &ev_st_pending,
                                                        uint32_t st_ev = 1u, uint32_t st_slot = 0u)
{
    wait_mte3_v_if(ev_st_pending, st_ev);
    kda_pipe_wait<PIPE_MTE2, PIPE_V>(2u);
    state_nd2nz_init_vf(ub.h_fp32, ub.h_bf16, ub.work_32x32, ub.state_init_stage_fp32, v_slice, true, false);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    const uint64_t st_base = offsetof(L1MemoryPlan, s_t) +
                             static_cast<uint64_t>(st_slot) * (KDA_D * KDA_D * sizeof(bf16)) +
                             static_cast<uint64_t>(sub) * (KDA_D_HALF * FRACTAL_W * sizeof(bf16));
    asc_copy_ub2l1(l1_offset_ptr<bf16>(st_base), ub.h_bf16, v_slice / FRACTAL_W,
                   (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u, 0u, (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u);
    if (signal_state_ready) {
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_STATE_READY + st_slot);
    }
    arrive_mte3_v(ev_st_pending, st_ev);
}

// Outlined unified NZ->ND store helper for OutputH variants: takes only raw UB/GM pointers
// and scalar flags (zero stack-pointer escapes) so the caller's hot loop keeps full register
// allocation, while keeping Fused _mix_aiv well under the 16 KB I-cache budget with S95=0.
__attribute__((noinline)) __aicore__ static void aiv_nz2nd_store_gm_impl(__ubuf__ const float *h_fp32_nz,
                                                                         __ubuf__ float *stage_fp32,
                                                                         __ubuf__ float *tmp_1024,
                                                                         KDA_DEV_GM void *dst_gm, uint32_t v_slice,
                                                                         bool to_bf16, bool l2_normal)
{
    state_nz2nd_unified_vf(stage_fp32, tmp_1024, h_fp32_nz, v_slice, to_bf16);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    const asc_store_l2_cache_mode mode =
        l2_normal ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
    if (!to_bf16) {
        asc_copy_ub2gm_align(reinterpret_cast<KDA_DEV_GM float *>(dst_gm), stage_fp32, v_slice,
                             KDA_D_HALF * sizeof(float), mode, KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
    } else {
        asc_copy_ub2gm_align(reinterpret_cast<KDA_DEV_GM bf16 *>(dst_gm), reinterpret_cast<__ubuf__ bf16 *>(stage_fp32),
                             v_slice, KDA_D_HALF * sizeof(bf16), mode, KDA_D * sizeof(bf16), KDA_D_HALF * sizeof(bf16));
    }
}

template <bool UseUnifiedStore = false>
__aicore__ inline void aiv_carry_state_store_fp32_async(__ubuf__ UnifiedBufferMemoryPlan &ub,
                                                        KDA_DEV_GM float *carry_gm_base, uint32_t local_chain,
                                                        uint32_t v_start, uint32_t v_slice, uint32_t sub,
                                                        bool &store_pending)
{
    const int64_t base_elem = static_cast<int64_t>(local_chain) * KDA_D * KDA_D +
                              static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(sub * KDA_D_HALF);
    wait_mte3_v_if(store_pending, 0u);
    if constexpr (UseUnifiedStore) {
        aiv_nz2nd_store_gm_impl(ub.h_fp32, ub.rec_io_fp32, ub.work_32x32, carry_gm_base + base_elem, v_slice, false,
                                true);
        arrive_mte3_v(store_pending, 0u);
        return;
    }
    state_nz2nd_store_vf(ub.rec_io_fp32, nullptr, ub.work_32x32, ub.h_fp32, v_slice, true);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2gm_align(carry_gm_base + base_elem, ub.rec_io_fp32, v_slice, KDA_D_HALF * sizeof(float),
                         asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, KDA_D * sizeof(float),
                         KDA_D_HALF * sizeof(float));
    arrive_mte3_v(store_pending, 0u);
}

template <bool HasStateIn, bool StateFP32>
__aicore__ inline void aiv_state_finish_init(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t v_slice, uint32_t sub,
                                             bool signal_state_ready, bool &ev_st_pending, uint32_t st_ev = 1u,
                                             uint32_t st_slot = 0u, bool load_init_state = true)
{
    wait_mte3_v_if(ev_st_pending, st_ev);
    __ubuf__ const void *src_ub = nullptr;
    if constexpr (HasStateIn) {
        if (load_init_state) {
            kda_pipe_wait<PIPE_MTE2, PIPE_V>(2u);
            src_ub = StateFP32 ? static_cast<__ubuf__ const void *>(ub.state_init_stage_fp32)
                               : static_cast<__ubuf__ const void *>(ub.rec_pair_nz);
        }
    }
    state_nd2nz_init_templated_vf<HasStateIn, StateFP32>(ub.h_fp32, ub.h_bf16, ub.work_32x32, src_ub, v_slice,
                                                         !load_init_state);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    const uint64_t st_base = offsetof(L1MemoryPlan, s_t) +
                             static_cast<uint64_t>(st_slot) * (KDA_D * KDA_D * sizeof(bf16)) +
                             static_cast<uint64_t>(sub) * (KDA_D_HALF * FRACTAL_W * sizeof(bf16));
    asc_copy_ub2l1(l1_offset_ptr<bf16>(st_base), ub.h_bf16, v_slice / FRACTAL_W,
                   (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u, 0u, (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u);
    if (signal_state_ready) {
        AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_STATE_READY + st_slot);
    }
    arrive_mte3_v(ev_st_pending, st_ev);
}

template <bool HasStateIn, bool StateFP32>
__aicore__ inline void aiv_state_init(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                      int32_t state_slot, bool load_init_state, uint32_t head, uint32_t v_start,
                                      uint32_t v_slice, uint32_t sub)
{
    bool ev1_pending = false;
    aiv_state_issue_load<HasStateIn, StateFP32>(ub, params, state_slot, load_init_state, head, v_start, v_slice, sub);
    aiv_state_finish_init<HasStateIn, StateFP32>(ub, v_slice, sub, false, ev1_pending, 1u, 0u, load_init_state);
    wait_mte3_v_if(ev1_pending, 1u);
}

template <bool HasStateOut, bool StateFP32, bool UseUnifiedStore = false>
__aicore__ inline void aiv_state_store_async(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                             int32_t state_slot, uint32_t head, uint32_t v_start, uint32_t v_slice,
                                             uint32_t sub, bool &store_pending, uint32_t seq_idx = 0u,
                                             bool emit_track_end = false)
{
    if constexpr (!HasStateOut) {
        (void)seq_idx;
        (void)emit_track_end;
        return;
    }
    const bool do_final = (state_slot >= 0) && (params.final_state != nullptr);
    const bool do_track = UseUnifiedStore && emit_track_end && (params.track_state != nullptr);
    if (!do_final && !do_track) return;
    const uint32_t k_off = sub * KDA_D_HALF;
    const asc_store_l2_cache_mode st_store_mode = ((params.runtime_flags & KDA_FLAG_STATE_L2_NORMAL) != 0u)
                                                      ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM
                                                      : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
    if constexpr (UseUnifiedStore) {
        const bool st_l2_normal = (params.runtime_flags & KDA_FLAG_STATE_L2_NORMAL) != 0u;
        if (do_track) {
            const int64_t tr_elem = (static_cast<int64_t>(seq_idx) * params.H + static_cast<int64_t>(head)) *
                                        (static_cast<int64_t>(KDA_D) * KDA_D) +
                                    static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(k_off);
            wait_mte3_v_if(store_pending, 0u);
            aiv_nz2nd_store_gm_impl(ub.h_fp32, ub.rec_io_fp32, ub.work_32x32, params.track_state + tr_elem, v_slice,
                                    false, st_l2_normal);
            arrive_mte3_v(store_pending, 0u);
        }
        if (do_final) {
            const int64_t base_elem = state_slot_elem_offset(params, state_slot, head, v_start, k_off, true);
            KDA_DEV_GM void *dst_ptr = StateFP32
                                           ? static_cast<KDA_DEV_GM void *>(
                                                 reinterpret_cast<KDA_DEV_GM float *>(params.final_state) + base_elem)
                                           : static_cast<KDA_DEV_GM void *>(
                                                 reinterpret_cast<KDA_DEV_GM bf16 *>(params.final_state) + base_elem);
            wait_mte3_v_if(store_pending, 0u);
            aiv_nz2nd_store_gm_impl(ub.h_fp32, ub.rec_io_fp32, ub.work_32x32, dst_ptr, v_slice, !StateFP32,
                                    st_l2_normal);
            arrive_mte3_v(store_pending, 0u);
        }
    } else if constexpr (StateFP32) {
        wait_mte3_v_if(store_pending, 0u);
        const int64_t base_elem = state_slot_elem_offset(params, state_slot, head, v_start, k_off, true);
        state_nz2nd_store_vf(ub.rec_io_fp32, nullptr, ub.work_32x32, ub.h_fp32, v_slice, true);
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
        KDA_DEV_GM float *dst = reinterpret_cast<KDA_DEV_GM float *>(params.final_state) + base_elem;
        asc_copy_ub2gm_align(dst, ub.rec_io_fp32, v_slice, KDA_D_HALF * sizeof(float), st_store_mode,
                             KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
        arrive_mte3_v(store_pending, 0u);
    } else {
        wait_mte3_v_if(store_pending, 0u);
        const int64_t base_elem = state_slot_elem_offset(params, state_slot, head, v_start, k_off, true);
        __ubuf__ bf16 *stage_bf16 = reinterpret_cast<__ubuf__ bf16 *>(ub.rec_io_fp32);
        state_nz2nd_store_vf(stage_bf16, ub.state_init_stage_fp32, ub.work_32x32, ub.h_fp32, v_slice, false);
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
        KDA_DEV_GM bf16 *dst = reinterpret_cast<KDA_DEV_GM bf16 *>(params.final_state) + base_elem;
        asc_copy_ub2gm_align(dst, stage_bf16, v_slice, KDA_D_HALF * sizeof(bf16), st_store_mode, KDA_D * sizeof(bf16),
                             KDA_D_HALF * sizeof(bf16));
        arrive_mte3_v(store_pending, 0u);
    }
}

// Asynchronous emitter for per-chunk entering states (output_h: BF16 or FP32) and/or
// single-point FP32 boundary snapshot (track_state[seq_idx] when c_global == track_c).
// Delegates VF + DMA to the single outlined aiv_nz2nd_store_gm_impl helper.
__aicore__ inline void aiv_emit_chunk_state_async(__ubuf__ UnifiedBufferMemoryPlan &ub, __ubuf__ float *stage_fp32,
                                                  const KdaAscendParams &params, int64_t seq_chunk_base,
                                                  int32_t track_c, uint32_t seq_idx, uint32_t head, uint32_t c_global,
                                                  uint32_t v_start, uint32_t v_slice, uint32_t sub, bool &dma_pending,
                                                  uint32_t dma_ev, bool allow_output_h = true)
{
    const bool do_output_h = allow_output_h && (params.output_h != nullptr);
    const bool do_track = (params.track_state != nullptr) && (static_cast<int32_t>(c_global) == track_c);
    if (!do_output_h && !do_track) {
        return;
    }

    const uint32_t k_off = sub * KDA_D_HALF;
    const int64_t head_elems = static_cast<int64_t>(KDA_D) * KDA_D;
    const int64_t tile_off = static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(k_off);
    if (do_track) {
        const int64_t tr_elem =
            (static_cast<int64_t>(seq_idx) * params.H + static_cast<int64_t>(head)) * head_elems + tile_off;
        const bool tr_l2_normal = (params.runtime_flags & KDA_FLAG_STATE_L2_NORMAL) != 0u;
        wait_mte3_v_if(dma_pending, dma_ev);
        aiv_nz2nd_store_gm_impl(ub.h_fp32, stage_fp32, ub.work_32x32, params.track_state + tr_elem, v_slice, false,
                                tr_l2_normal);
        arrive_mte3_v(dma_pending, dma_ev);
    }
    if (do_output_h) {
        const bool out_h_fp32 = (params.runtime_flags & KDA_FLAG_OUTPUT_H_FP32) != 0u;
        const int64_t h_elem =
            ((seq_chunk_base + static_cast<int64_t>(c_global)) * params.H + static_cast<int64_t>(head)) * head_elems +
            tile_off;
        KDA_DEV_GM void *h_dst =
            out_h_fp32 ? static_cast<KDA_DEV_GM void *>(reinterpret_cast<KDA_DEV_GM float *>(params.output_h) + h_elem)
                       : static_cast<KDA_DEV_GM void *>(reinterpret_cast<KDA_DEV_GM bf16 *>(params.output_h) + h_elem);
        wait_mte3_v_if(dma_pending, dma_ev);
        aiv_nz2nd_store_gm_impl(ub.h_fp32, stage_fp32, ub.work_32x32, h_dst, v_slice, !out_h_fp32, false);
        arrive_mte3_v(dma_pending, dma_ev);
    }
}

template <bool HasStateOut, bool StateFP32>
__aicore__ inline void aiv_state_store(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                       int32_t state_slot, uint32_t head, uint32_t v_start, uint32_t v_slice,
                                       uint32_t sub)
{
    bool store_pending = false;
    aiv_state_store_async<HasStateOut, StateFP32>(ub, params, state_slot, head, v_start, v_slice, sub, store_pending);
    wait_mte3_v_if(store_pending, 0u);
}

// Outlined ND-only passthrough/zero-init helper for empty sequences (seq_len == 0):
// enforces strict PIPE_MTE3 -> PIPE_MTE2 ordering before reading into UB and drains
// PIPE_MTE3 before returning so multi-chain same-core execution cannot race on ub.rec_io_fp32.
// Also supports emitting track_state[seq_idx] (FP32) when track_chunk_idx[seq_idx] == 0.
__attribute__((noinline)) __aicore__ static void aiv_empty_seq_passthrough_impl(
    __ubuf__ float *rec_io_fp32, __ubuf__ bf16 *bf16_stage, KDA_DEV_GM const void *src_gm,
    KDA_DEV_GM void *dst_final_gm, KDA_DEV_GM float *dst_track_gm, uint32_t v_slice, bool state_fp32, bool l2_normal)
{
    const asc_store_l2_cache_mode st_store_mode =
        l2_normal ? asc_store_l2_cache_mode::NORMAL_LAST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
    kda_pipe_sync<PIPE_MTE3, PIPE_MTE2>(0);
    if (src_gm != nullptr) {
        if (state_fp32) {
            asc_copy_gm2ub_align(rec_io_fp32, unconst_gm(static_cast<KDA_DEV_GM const float *>(src_gm)), v_slice,
                                 KDA_D_HALF * sizeof(float), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
            kda_pipe_sync<PIPE_MTE2, PIPE_MTE3>(0);
            if (dst_final_gm != nullptr) {
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM float *>(dst_final_gm), rec_io_fp32, v_slice,
                                     KDA_D_HALF * sizeof(float), st_store_mode, KDA_D * sizeof(float),
                                     KDA_D_HALF * sizeof(float));
            }
            if (dst_track_gm != nullptr) {
                asc_copy_ub2gm_align(dst_track_gm, rec_io_fp32, v_slice, KDA_D_HALF * sizeof(float), st_store_mode,
                                     KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
            }
        } else {
            asc_copy_gm2ub_align(bf16_stage, unconst_gm(static_cast<KDA_DEV_GM const bf16 *>(src_gm)), v_slice,
                                 KDA_D_HALF * sizeof(bf16), 0u, 0u, false, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 KDA_D * sizeof(bf16), KDA_D_HALF * sizeof(bf16));
            if (dst_final_gm != nullptr) {
                kda_pipe_sync<PIPE_MTE2, PIPE_MTE3>(0);
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM bf16 *>(dst_final_gm), bf16_stage, v_slice,
                                     KDA_D_HALF * sizeof(bf16), st_store_mode, KDA_D * sizeof(bf16),
                                     KDA_D_HALF * sizeof(bf16));
            }
            if (dst_track_gm != nullptr) {
                kda_pipe_sync<PIPE_MTE2, PIPE_V>(0);
                cvt_bf16_to_fp32_contig_vf(rec_io_fp32, bf16_stage, v_slice * KDA_D_HALF);
                kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
                asc_copy_ub2gm_align(dst_track_gm, rec_io_fp32, v_slice, KDA_D_HALF * sizeof(float), st_store_mode,
                                     KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
            }
        }
    } else {
        zero_bf16_buf_vf(reinterpret_cast<__ubuf__ bf16 *>(rec_io_fp32), v_slice * KDA_D_HALF * 2u);
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
        if (dst_final_gm != nullptr) {
            if (state_fp32) {
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM float *>(dst_final_gm), rec_io_fp32, v_slice,
                                     KDA_D_HALF * sizeof(float), st_store_mode, KDA_D * sizeof(float),
                                     KDA_D_HALF * sizeof(float));
            } else {
                asc_copy_ub2gm_align(static_cast<KDA_DEV_GM bf16 *>(dst_final_gm),
                                     reinterpret_cast<__ubuf__ bf16 *>(rec_io_fp32), v_slice, KDA_D_HALF * sizeof(bf16),
                                     st_store_mode, KDA_D * sizeof(bf16), KDA_D_HALF * sizeof(bf16));
            }
        }
        if (dst_track_gm != nullptr) {
            asc_copy_ub2gm_align(dst_track_gm, rec_io_fp32, v_slice, KDA_D_HALF * sizeof(float), st_store_mode,
                                 KDA_D * sizeof(float), KDA_D_HALF * sizeof(float));
        }
    }
    kda_pipe_sync<PIPE_MTE3, PIPE_V>(0);
    kda_pipe_sync<PIPE_MTE3, PIPE_MTE2>(0);
}

// ND-only passthrough/zero-init for empty sequences (seq_len == 0): avoids any
// nd2nz/nz2nd VF emission and becomes a zero-DMA no-op for in-place state pools.
template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool OutputH = false>
__aicore__ inline void aiv_empty_seq_state_passthrough(__ubuf__ UnifiedBufferMemoryPlan &ub,
                                                       const KdaAscendParams &params, uint32_t seq_idx, uint32_t head,
                                                       uint32_t v_start, uint32_t v_slice, uint32_t sub,
                                                       bool &store_pending)
{
    if constexpr (!HasStateOut && !OutputH) {
        (void)ub;
        (void)params;
        (void)seq_idx;
        (void)head;
        (void)v_start;
        (void)v_slice;
        (void)sub;
        (void)store_pending;
        return;
    }
    const ChainStateInfo st_info = resolve_chain_state_info(params, seq_idx);
    const int32_t out_slot = resolve_state_out_slot(params, seq_idx);
    bool do_final = HasStateOut && (out_slot >= 0) && (params.final_state != nullptr);
    const bool do_track = OutputH && (params.track_state != nullptr) && (resolve_track_chunk_idx(params, seq_idx) == 0);
    if constexpr (HasStateIn) {
        if (do_final && st_info.load_init && params.initial_state != nullptr &&
            params.initial_state == params.final_state && st_info.slot == out_slot &&
            (((params.runtime_flags & KDA_FLAG_STRIDED_STATE) == 0u) ||
             (params.init_state_slot_stride == params.final_state_slot_stride))) {
            do_final = false;
        }
    }
    if (!do_final && !do_track) return;
    wait_mte3_v_if(store_pending, 0u);
    const uint32_t k_off = sub * KDA_D_HALF;
    bool copy_in = false;
    if constexpr (HasStateIn) {
        copy_in = st_info.load_init && (st_info.slot >= 0) && (params.initial_state != nullptr);
    }
    KDA_DEV_GM const void *src_gm = nullptr;
    if (copy_in) {
        const int64_t src_elem = state_slot_elem_offset(params, st_info.slot, head, v_start, k_off, false);
        src_gm = StateFP32 ? static_cast<KDA_DEV_GM const void *>(
                                 reinterpret_cast<KDA_DEV_GM const float *>(params.initial_state) + src_elem)
                           : static_cast<KDA_DEV_GM const void *>(
                                 reinterpret_cast<KDA_DEV_GM const bf16 *>(params.initial_state) + src_elem);
    }
    KDA_DEV_GM void *dst_final_gm = nullptr;
    if (do_final) {
        const int64_t dst_elem = state_slot_elem_offset(params, out_slot, head, v_start, k_off, true);
        dst_final_gm =
            StateFP32
                ? static_cast<KDA_DEV_GM void *>(reinterpret_cast<KDA_DEV_GM float *>(params.final_state) + dst_elem)
                : static_cast<KDA_DEV_GM void *>(reinterpret_cast<KDA_DEV_GM bf16 *>(params.final_state) + dst_elem);
    }
    KDA_DEV_GM float *dst_track_gm = nullptr;
    if (do_track) {
        const int64_t tr_elem = (static_cast<int64_t>(seq_idx) * params.H + static_cast<int64_t>(head)) *
                                    (static_cast<int64_t>(KDA_D) * KDA_D) +
                                static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(k_off);
        dst_track_gm = params.track_state + tr_elem;
    }
    const bool st_l2_normal = (params.runtime_flags & KDA_FLAG_STATE_L2_NORMAL) != 0u;
    aiv_empty_seq_passthrough_impl(ub.rec_io_fp32, reinterpret_cast<__ubuf__ bf16 *>(ub.state_init_stage_fp32), src_gm,
                                   dst_final_gm, dst_track_gm, v_slice, StateFP32, st_l2_normal);
}

// =============================================================================
// Precompute GM -> UB Load (Q, K, G, V, Beta) for one C=64 chunk
// =============================================================================
__aicore__ inline void aiv_load_chunk_inputs(
    __ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params, uint32_t dma_slot, int64_t bos_t0,
    uint32_t head, uint32_t actual_len, uint32_t sub,
    asc_load_l2_cache_mode qkgv_mode = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, uint32_t dma_phase = 0u)
{
    if (actual_len > 0u) {
        const int64_t qkgv_off = (bos_t0 * static_cast<int64_t>(params.H) + static_cast<int64_t>(head)) * KDA_D +
                                 static_cast<int64_t>(sub * KDA_D_HALF);
        const uint32_t row_stride_b = static_cast<uint32_t>(params.H) * KDA_D * sizeof(bf16);
        const uint32_t half_row_b = KDA_D_HALF * sizeof(bf16);
#pragma clang loop unroll(disable)
        for (uint32_t k_idx = 0u; k_idx < 4u; ++k_idx) {
            const uint32_t sel = (dma_phase + k_idx) & 3u;
            auto src_base = (sel == 0u) ? params.q : (sel == 1u) ? params.k : (sel == 2u) ? params.g : params.v;
            auto dst_p = (sel == 0u)   ? ub.q_in[dma_slot]
                         : (sel == 1u) ? ub.k_in[dma_slot]
                         : (sel == 2u) ? ub.g_in[dma_slot]
                                       : ub.v_in[dma_slot];
            asc_copy_gm2ub_align(dst_p, unconst_gm(src_base + qkgv_off), actual_len, half_row_b, 0u, 0u, false,
                                 qkgv_mode, row_stride_b, half_row_b);
        }
        const uint32_t beta_off = dma_slot * 2048u;
        if (can_dma_beta(bos_t0, params.H, actual_len)) {
            asc_copy_gm2ub(ub.beta_stage + beta_off, unconst_gm(params.beta + bos_t0 * static_cast<int64_t>(params.H)),
                           KDA_CHUNK * static_cast<uint32_t>(params.H) * sizeof(bf16));
        } else {
            const int64_t beta_gm_off = bos_t0 * static_cast<int64_t>(params.H) + static_cast<int64_t>(head);
            asc_copy_gm2ub_align(ub.beta_stage + beta_off, unconst_gm(params.beta + beta_gm_off), actual_len,
                                 static_cast<uint32_t>(sizeof(bf16)), 0u, 0u, false,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 static_cast<uint64_t>(params.H) * sizeof(bf16), 32u);
        }
    }
}

__aicore__ inline void fire_gram_mmad_one(__cc__ float *l0c_dst, uint32_t rb, uint32_t cb, uint64_t a_off,
                                          uint64_t b_off, uint32_t m_elems)
{
    const uint64_t c_off =
        static_cast<uint64_t>(cb) * (KDA_CHUNK * FRACTAL_W) + static_cast<uint64_t>(rb) * FRACTAL_ELEMS;
    asc_mmad(l0c_dst + c_off, l0a_offset_ptr<bf16>(a_off), l0b_offset_ptr<bf16>(b_off), m_elems, KDA_D, FRACTAL_W, 0u,
             true, false, true);
}

__aicore__ inline void aic_run_gram_and_emit_ub(uint32_t pre_slot, __cc__ float *l0c_akk, __cc__ float *l0c_aqk)
{
    const uint64_t pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    __cbuf__ bf16 *l1_qm = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, q_main));
    __cbuf__ bf16 *l1_km = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, k_main));
    __cbuf__ bf16 *l1_kim = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, k_inv_main));
    __cbuf__ bf16 *l1_qbl = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, q_bl));
    __cbuf__ bf16 *l1_kbl = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, k_bl));
    __cbuf__ bf16 *l1_kibl = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, k_inv_bl));

    // Phase 1: Load K_main, K_inv_main, K_bl, K_inv_bl -> L0A/L0B so A_kk can fire early
    for (uint32_t b = 0u; b < 4u; ++b) {
        asc_copy_l12l0a(l0a_offset_ptr<bf16>(static_cast<uint64_t>(b) * 4096ull), l1_km, b, 0u, 1u, 8u, 4u, 1u);
        asc_copy_l12l0b(l0b_offset_ptr<bf16>(static_cast<uint64_t>(b) * 4096ull), l1_kim, b, 0u, 1u, 8u, 4u, 1u);
    }
    asc_copy_l12l0a(l0a_offset_ptr<bf16>(32768ull), l1_kbl, 0u, 0u, 2u, 8u, 2u, 2u);
    for (uint32_t cb = 0u; cb < 2u; ++cb) {
        asc_copy_l12l0b(l0b_offset_ptr<bf16>(16384ull + static_cast<uint64_t>(cb) * 4096ull), l1_kibl, cb, 0u, 1u, 8u,
                        2u, 1u);
    }
    kda_pipe_arrive<PIPE_MTE1, PIPE_M>(0u);

    // Phase 2: Load Q_main, Q_bl into disjoint L0A slots while A_kk MMAD runs on PIPE_M
    for (uint32_t b = 0u; b < 4u; ++b) {
        asc_copy_l12l0a(l0a_offset_ptr<bf16>(16384ull + static_cast<uint64_t>(b) * 4096ull), l1_qm, b, 0u, 1u, 8u, 4u,
                        1u);
    }
    asc_copy_l12l0a(l0a_offset_ptr<bf16>(40960ull), l1_qbl, 0u, 0u, 2u, 8u, 2u, 2u);
    kda_pipe_arrive<PIPE_MTE1, PIPE_M>(1u);

    // Fire A_kk MMAD -> L0C -> UB and immediately wake AIV inv16!
    kda_pipe_wait<PIPE_MTE1, PIPE_M>(0u);
    for (uint32_t b = 0u; b < 4u; ++b) {
        fire_gram_mmad_one(l0c_akk, b, b, b * 4096ull, b * 4096ull, FRACTAL_W);
    }
    fire_gram_mmad_one(l0c_akk, 1u, 0u, 1u * 4096ull, 0ull, FRACTAL_W);
    fire_gram_mmad_one(l0c_akk, 3u, 2u, 3u * 4096ull, 2u * 4096ull, FRACTAL_W);
    for (uint32_t cb = 0u; cb < 2u; ++cb) {
        fire_gram_mmad_one(l0c_akk, 2u, cb, 32768ull, 16384ull + cb * 4096ull, KDA_CHUNK_HALF);
    }
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);

    asc_copy_l0c2ub(ub_offset_ptr<float>(offsetof(UnifiedBufferMemoryPlan, gram_akk_fp32)), l0c_akk, KDA_CHUNK,
                    KDA_CHUNK, KDA_CHUNK_HALF * FRACTAL_W, KDA_CHUNK, 1u, false, 0u, 0u, 0u, 0u, false, false, 0u, 0u,
                    0u, 0u, 0u, 0u, 0u, 0u);
    cross_core_set_flag_2aiv<PIPE_FIX>(CrossCoreFlags::AIC_GRAM_READY + pre_slot);
    // Guarantee prior chunk's async O/ws_u_init/ws_negw FixPipe and l0c_akk FixPipe have drained
    // (hides 100% behind A_qk MMAD below!)
    kda_pipe_arrive<PIPE_FIX, PIPE_M>(0u);

    // Fire A_qk MMAD -> L0C -> UB in parallel with AIV inv16!
    kda_pipe_wait<PIPE_MTE1, PIPE_M>(1u);
    for (uint32_t b = 0u; b < 4u; ++b) {
        fire_gram_mmad_one(l0c_aqk, b, b, 16384ull + b * 4096ull, b * 4096ull, FRACTAL_W);
    }
    fire_gram_mmad_one(l0c_aqk, 1u, 0u, 16384ull + 1u * 4096ull, 0ull, FRACTAL_W);
    fire_gram_mmad_one(l0c_aqk, 3u, 2u, 16384ull + 3u * 4096ull, 2u * 4096ull, FRACTAL_W);
    for (uint32_t cb = 0u; cb < 2u; ++cb) {
        fire_gram_mmad_one(l0c_aqk, 2u, cb, 40960ull, 16384ull + cb * 4096ull, KDA_CHUNK_HALF);
    }
    kda_pipe_sync<PIPE_M, PIPE_FIX>(1);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2ub(ub_offset_ptr<float>(offsetof(UnifiedBufferMemoryPlan, gram_aqk_fp32)), l0c_aqk, KDA_CHUNK,
                    KDA_CHUNK, KDA_CHUNK_HALF * FRACTAL_W, KDA_CHUNK, 1u, false, 0u, 0u, 0u, 0u, false, false, 0u, 0u,
                    0u, 0u, 0u, 0u, 0u, 0u);
    cross_core_set_flag_2aiv<PIPE_FIX>(CrossCoreFlags::AIC_AQK_UB_READY + pre_slot);
    kda_pipe_wait<PIPE_FIX, PIPE_M>(0u);
}

// =============================================================================
// AIC 16->32 Merge + 1-Barrier M=64 Block-Diagonal WY Solver (for Split K1)
// =============================================================================
template <bool ToGMOverlap = false>
__aicore__ inline void aic_wy_chunk_blockdiag(uint32_t pre_slot, uint32_t v_frac_start, uint32_t v_slice)
{
    const uint32_t v_fractals = v_slice / FRACTAL_W;
    __ca__ bf16 *l0a0 = l0a_offset_ptr<bf16>(0);
    __ca__ bf16 *l0a_bbot = l0a_offset_ptr<bf16>(8192ull);
    __ca__ bf16 *l0a1 = l0a_offset_ptr<bf16>(L0MemoryOffsets::L0A_PING_BYTES);

    __cb__ bf16 *l0b_vb = l0b_offset_ptr<bf16>(0);
    __cb__ bf16 *l0b_nkb = l0b_offset_ptr<bf16>(16384ull);
    __cb__ bf16 *l0b_nl21 = l0b_offset_ptr<bf16>(32768ull);
    __cb__ bf16 *l0b_utop = l0b_offset_ptr<bf16>(36864ull);
    __cb__ bf16 *l0b_wtop = l0b_offset_ptr<bf16>(45056ull);

    __cc__ float *l0c_tmp = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_INV_TMP_OFF);
    __cc__ float *l0c_uinit = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_UINIT_OFFSET);
    __cc__ float *l0c_negw = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_NEGW_OFFSET);

    const uint64_t pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    __cbuf__ bf16 *l1_bdiag = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, b_diag64));
    __cbuf__ bf16 *l1_nl21 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_l21));
    __cbuf__ bf16 *l1_nld16 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_l_diag16));
    __cbuf__ bf16 *l1_t16 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, tmp_16x2));
    __cbuf__ bf16 *l1_t21p = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, t21_pad64));
    __cbuf__ bf16 *l1_utop = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, upre_top));
    __cbuf__ bf16 *l1_wtop = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, negw_top));
    __cbuf__ bf16 *l1_vbeta = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, v_beta));
    __cbuf__ bf16 *l1_nkb = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_k_beta));

    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_INV_READY + pre_slot);

    asc_copy_l12l0a(l0a0, l1_bdiag, 1u, 1u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0a(l0a0 + FRACTAL_ELEMS, l1_bdiag, 3u, 3u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0b_transpose(l0b_vb, l1_nld16, 0u, 0u, 1u, 1u, 1u, 1u);
    asc_copy_l12l0b_transpose(l0b_vb + FRACTAL_ELEMS, l1_nld16 + FRACTAL_ELEMS, 0u, 0u, 1u, 1u, 1u, 1u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a0, l0b_vb, FRACTAL_W, FRACTAL_W, FRACTAL_W, 0u, true, false, true);
    asc_mmad(l0c_tmp + FRACTAL_ELEMS, l0a0 + FRACTAL_ELEMS, l0b_vb + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W, 0u,
             true, false, true);
    asc_copy_l12l0b_transpose(l0b_nl21, l1_bdiag, 0u, 0u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0b_transpose(l0b_nl21 + FRACTAL_ELEMS, l1_bdiag, 2u, 2u, 1u, 1u, 4u, 1u);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_t16, l0c_tmp, FRACTAL_W, FRACTAL_W, FRACTAL_W * FRACTAL_W, FRACTAL_W,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    asc_copy_l0c2l1(l1_t16 + FRACTAL_ELEMS, l0c_tmp + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W * FRACTAL_W,
                    FRACTAL_W, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                    false, false, false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    asc_copy_l12l0a(l0a1, l1_t16, 0u, 0u, 1u, 1u, 1u, 1u);
    asc_copy_l12l0a(l0a1 + FRACTAL_ELEMS, l1_t16 + FRACTAL_ELEMS, 0u, 0u, 1u, 1u, 1u, 1u);
    asc_copy_l12l0b_transpose(l0b_vb, l1_vbeta, 0u, v_frac_start, 4u, v_fractals, 4u, v_fractals);
    asc_copy_l12l0b_transpose(l0b_nkb, l1_nkb, 0u, 0u, 4u, 8u, 4u, 8u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a1, l0b_nl21, FRACTAL_W, FRACTAL_W, FRACTAL_W, 0u, true, false, true);
    asc_mmad(l0c_tmp + FRACTAL_ELEMS, l0a1 + FRACTAL_ELEMS, l0b_nl21 + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W,
             0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_bdiag + FRACTAL_ELEMS, l0c_tmp, FRACTAL_W, FRACTAL_W, KDA_CHUNK * FRACTAL_W, FRACTAL_W,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    asc_copy_l0c2l1(l1_bdiag + 2u * KDA_CHUNK * FRACTAL_W + 3u * FRACTAL_ELEMS, l0c_tmp + FRACTAL_ELEMS, FRACTAL_W,
                    FRACTAL_W, KDA_CHUNK * FRACTAL_W, FRACTAL_W, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, false, false, false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    asc_copy_l12l0a(l0a_bbot, l1_bdiag, 2u, 2u, 2u, 2u, 4u, 2u);
    asc_copy_l12l0b_transpose(l0b_nl21, l1_nl21, 0u, 0u, 2u, 2u, 2u, 2u);
    asc_copy_l12l0a(l0a0, l1_bdiag, 0u, 0u, 4u, 4u, 4u, 4u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a_bbot, l0b_nl21, KDA_CHUNK_HALF, KDA_CHUNK_HALF, KDA_CHUNK_HALF, 0u, true, false, true);
    asc_mmad(l0c_uinit, l0a0, l0b_vb, KDA_CHUNK, KDA_CHUNK, v_slice, 0u, true, false, true);
    asc_mmad(l0c_negw, l0a0, l0b_nkb, KDA_CHUNK, KDA_CHUNK, KDA_D, 0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_t21p + KDA_CHUNK_HALF * FRACTAL_W, l0c_tmp, KDA_CHUNK_HALF, KDA_CHUNK_HALF,
                    KDA_CHUNK * FRACTAL_W, KDA_CHUNK_HALF, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, false, false, false);
    asc_copy_l0c2l1(l1_utop, l0c_uinit, static_cast<uint16_t>(v_slice), KDA_CHUNK_HALF, KDA_CHUNK_HALF * FRACTAL_W,
                    KDA_CHUNK, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                    false, false, false);
    asc_copy_l0c2l1(l1_wtop, l0c_negw, KDA_D, KDA_CHUNK_HALF, KDA_CHUNK_HALF * FRACTAL_W, KDA_CHUNK,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    asc_copy_l12l0a(l0a1, l1_t21p, 0u, 0u, 4u, 2u, 4u, 4u);
    asc_copy_l12l0b_transpose(l0b_utop, l1_utop, 0u, 0u, 2u, v_fractals, 2u, v_fractals);
    asc_copy_l12l0b_transpose(l0b_wtop, l1_wtop, 0u, 0u, 2u, 8u, 2u, 8u);
    cross_core_set_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIC_PRE_L1_DONE + pre_slot);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    if constexpr (ToGMOverlap) {
        asc_mmad(l0c_uinit, l0a1, l0b_utop, KDA_CHUNK, KDA_CHUNK_HALF, v_slice, 0u, true, false, false);
        kda_pipe_arrive<PIPE_M, PIPE_FIX>(0u);
        asc_mmad(l0c_negw, l0a1, l0b_wtop, KDA_CHUNK, KDA_CHUNK_HALF, KDA_D,
                 static_cast<uint8_t>(asc_unit_flag_mode::ENABLE_UPDATE), true, false, false);
        kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);
    } else {
        asc_mmad(l0c_uinit, l0a1, l0b_utop, KDA_CHUNK, KDA_CHUNK_HALF, v_slice, 0u, true, false, false);
        asc_mmad(l0c_negw, l0a1, l0b_wtop, KDA_CHUNK, KDA_CHUNK_HALF, KDA_D, 0u, true, false, false);
        kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
        kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);
    }
}

__aicore__ inline void aiv_push_inv16_and_l_off_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t dma_slot,
                                                      uint32_t pre_slot, uint32_t sub, bool &ev1_pending)
{
    const uint64_t l1_pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    const uint64_t bdiag_base = l1_pre_base + offsetof(L1PrecomputeScratch, b_diag64);

    k1_inv16_solve_only_vf(ub, dma_slot, sub);
    wait_mte3_v_if(ev1_pending, 1u);
    k1_inv16_pack_vf(ub, dma_slot, sub);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);

    if (sub == 0u) {
        asc_copy_ub2l1(l1_offset_ptr<bf16>(bdiag_base), ub.pack_nz_stage + 0u, 16u, 1u, 3u, 0u);
        asc_copy_ub2l1(l1_offset_ptr<bf16>(bdiag_base + (1ull * 1024ull + 16ull * 16ull) * sizeof(bf16)),
                       ub.pack_nz_stage + 32u, 16u, 1u, 3u, 0u);
        asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_l_diag16)),
                       ub.pack_nz_stage + 1024u, 512u);
    } else {
        asc_copy_ub2l1(l1_offset_ptr<bf16>(bdiag_base + (2ull * 1024ull + 32ull * 16ull) * sizeof(bf16)),
                       ub.pack_nz_stage + 0u, 16u, 1u, 3u, 0u);
        asc_copy_ub2l1(l1_offset_ptr<bf16>(bdiag_base + (3ull * 1024ull + 48ull * 16ull) * sizeof(bf16)),
                       ub.pack_nz_stage + 32u, 16u, 1u, 3u, 0u);
        asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_l_diag16) + 512ull),
                       ub.pack_nz_stage + 1024u, 512u);
        asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_l21)),
                       ub.pack_nz_stage + 1280u, KDA_CHUNK_HALF * KDA_CHUNK_HALF * sizeof(bf16));
    }
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_INV_READY + pre_slot);
    arrive_mte3_v(ev1_pending, 1u);
}

// =============================================================================
// Shared AIC Precompute Step for Split Stage 1
//   Disjoint-L0C PIPE_FIX overlap: ws_u_init/ws_negw [32..96 KB] stream L0C->GM
//   in parallel with next chunk's Gram(i+1) MTE1 + MMAD [0..32 KB]!
// =============================================================================
template <bool ToGM>
__aicore__ inline void
aic_precompute_chunk(uint32_t pre_slot, uint32_t l1_slot_idx, uint32_t u_slot_idx, KDA_DEV_GM bf16 *ws_aqk_gm,
                     KDA_DEV_GM bf16 *ws_u_init_gm, KDA_DEV_GM bf16 *ws_negw_gm,
                     asc_store_l2_cache_mode ws_store_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN)
{
    (void)u_slot_idx;
    (void)ws_aqk_gm;
    __cc__ float *l0c_akk = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_AKK_OFFSET);
    __cc__ float *l0c_aqk = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_AQK_OFFSET);
    __cc__ float *l0c_uinit = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_UINIT_OFFSET);
    __cc__ float *l0c_negw = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_NEGW_OFFSET);

    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_PRE_IN_READY + pre_slot);
    aic_run_gram_and_emit_ub(pre_slot, l0c_akk, l0c_aqk);

    aic_wy_chunk_blockdiag<ToGM>(pre_slot, 0u, KDA_D);

    if constexpr (ToGM) {
        (void)l1_slot_idx;
        kda_pipe_wait<PIPE_M, PIPE_FIX>(0u);
        asc_copy_l0c2gm(ws_u_init_gm, l0c_uinit, KDA_D, KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK, ws_store_mode,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false,
                        false, false);
        asc_copy_l0c2gm(ws_negw_gm, l0c_negw, KDA_D, KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK, ws_store_mode,
                        asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                        false, false, false);
    } else {
        __ubuf__ float *ub_uinit = ub_offset_ptr<float>(offsetof(UnifiedBufferMemoryPlan, u_init_fp32));
        asc_copy_l0c2ub(ub_uinit, l0c_uinit, KDA_D, KDA_CHUNK, KDA_CHUNK_HALF * FRACTAL_W, KDA_CHUNK, 1u, false, 0u, 0u,
                        0u, 0u, false, false, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        cross_core_set_flag_2aiv<PIPE_FIX>(CrossCoreFlags::AIC_UINIT_READY_BASE);
        const uint64_t l1_negw_off = offsetof(L1MemoryPlan, slots) +
                                     static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot) +
                                     offsetof(L1RecurrenceSlot, neg_w);
        asc_copy_l0c2l1(l1_offset_ptr<bf16>(l1_negw_off), l0c_negw, KDA_D, KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK,
                        asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false,
                        false, false);
        kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
        kda_pipe_sync<PIPE_FIX, PIPE_M>(0);
    }
}

__aicore__ inline void aiv_run_beta_and_l2norm_partial(__ubuf__ UnifiedBufferMemoryPlan &ub,
                                                       const KdaAscendParams &params, uint32_t dma_slot, int64_t bos_t0,
                                                       uint32_t head, uint32_t actual_len)
{
    const bool beta_preact = (params.runtime_flags & KDA_FLAG_BETA_PREACTIVATED) != 0u;
    const bool skip_l2norm = (params.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
    const bool fast_1d = can_dma_beta(bos_t0, params.H, actual_len);
    const int32_t beta_stride = fast_1d ? params.H : 16;
    const int32_t beta_head = fast_1d ? static_cast<int32_t>(head) : 0;
    k1_beta_and_l2norm_partial_vf(ub, dma_slot, actual_len, beta_stride, beta_head, beta_preact, skip_l2norm);
}

__aicore__ inline void aiv_push_gram_l1_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t dma_slot,
                                              uint32_t pre_slot, uint32_t actual_len, float output_scale, uint32_t sub,
                                              bool wait_pre_l1_done, bool &ev1_pending, bool skip_l2norm = false)
{
    wait_mte3_v_if(ev1_pending, 1u);
    k1_norm_and_pack_gram_qk_vf(ub, dma_slot, actual_len, output_scale, skip_l2norm);

    if (wait_pre_l1_done) {
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + pre_slot);
    }

    const uint64_t l1_pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    const uint64_t sub_half_off = static_cast<uint64_t>(sub) * (KDA_CHUNK * KDA_D_HALF * sizeof(bf16));
    const uint64_t bl_sub_off = static_cast<uint64_t>(sub) * (KDA_CHUNK_HALF * KDA_D_HALF * sizeof(bf16));
    __ubuf__ bf16 *main_pair = u_init_pair_nz_ptr(ub);
    __ubuf__ bf16 *inv_pair = pair_b_nz_ptr(ub);
    __ubuf__ bf16 *bl_pair = ub.pack_nz_stage;

    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, q_main) + sub_half_off), main_pair,
                   4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_main) + sub_half_off),
                   main_pair + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, q_bl) + bl_sub_off), bl_pair, 4u,
                   KDA_CHUNK_HALF, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_bl) + bl_sub_off),
                   bl_pair + 4u * KDA_NZ_STRIDE32 * FRACTAL_W, 4u, KDA_CHUNK_HALF, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_inv_main) + sub_half_off),
                   inv_pair, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_inv_bl) + bl_sub_off),
                   inv_pair + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK_HALF, KDA_NZ_STRIDE64 - KDA_CHUNK_HALF,
                   0u);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_PRE_IN_READY + pre_slot);
    arrive_mte3_v(ev1_pending, 1u);
}

// =============================================================================
// Pipelined Stage 1 AIV Helpers (for Split K1)
// =============================================================================
__aicore__ inline void aiv_k1_phase_a_l2norm_gate(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                                  uint32_t blk, uint32_t dma_slot, uint32_t dt_slot, int64_t bos_t0,
                                                  uint32_t head, uint32_t actual_len, float a_log, uint32_t sub,
                                                  KDA_DEV_GM float *ws_gt_gm, asc_store_l2_cache_mode ws_store_mode)
{
    const bool gate_preact = (params.runtime_flags & KDA_FLAG_GATE_PREACTIVATED) != 0u;
    const bool skip_l2norm = (params.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
    aiv_run_beta_and_l2norm_partial(ub, params, dma_slot, bos_t0, head, actual_len);

    if (!skip_l2norm) {
        KDA_DEV_GM float *ws_own = get_core_norm_sq_gm(params, blk, dma_slot, sub);
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
        kda_pipe_sync<PIPE_V, PIPE_MTE2>(2);
        asc_copy_ub2gm_align(ws_own, ub.qk_norm_sq, 1u, 2u * KDA_CHUNK * sizeof(float),
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0u, 0u);
        asc_sync_subblock_arrive(PIPE_MTE3, SubblockBarriers::L2NORM_EXCHANGE);
    }

    k1_gate_cumsum_vf(ub, dma_slot, dt_slot, actual_len, a_log, params.lower_bound, gate_preact);

    if (!skip_l2norm) {
        KDA_DEV_GM float *ws_peer = get_core_norm_sq_gm(params, blk, dma_slot, 1u - sub);
        asc_sync_subblock_wait(PIPE_MTE2, SubblockBarriers::L2NORM_EXCHANGE);
        asc_copy_gm2ub_align(ub.qk_norm_peer, ws_peer, 2u * KDA_CHUNK * sizeof(float));
    }
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2gm_align(ws_gt_gm + sub * KDA_D_HALF, ub.g_total_exp[dma_slot], 1u, KDA_D_HALF * sizeof(float),
                         ws_store_mode, 0u, 0u);
    if (!skip_l2norm) {
        kda_pipe_arrive<PIPE_MTE2, PIPE_V>(3u);
    }
}

__aicore__ inline void aiv_k1_phase_b(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t dma_slot, uint32_t pre_slot,
                                      uint32_t actual_len, float output_scale, uint32_t sub, bool release_dma_slot,
                                      bool &ev1_pending, bool &ev2_pending, bool &ev3_pending,
                                      KDA_DEV_GM bf16 *ws_aqk_gm, KDA_DEV_GM bf16 *ws_qdec_gm,
                                      KDA_DEV_GM bf16 *ws_krest_gm, asc_store_l2_cache_mode ws_store_mode)
{
    const uint64_t l1_pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    const uint64_t sub_half_off = static_cast<uint64_t>(sub) * (KDA_CHUNK * KDA_D_HALF * sizeof(bf16));

    wait_mte3_v_if(ev3_pending, 3u);
    k1_pack_wy_vf(ub, dma_slot, actual_len, output_scale);
    if (release_dma_slot) {
        kda_pipe_arrive<PIPE_V, PIPE_MTE2>(dma_slot);
    }
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_k_beta) + sub_half_off),
                   ub.wy_pair_nz, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, v_beta) + sub_half_off),
                   ub.wy_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2gm_align(ws_qdec_gm + sub * (KDA_CHUNK * KDA_D_HALF), ub.rec_pair_nz, 4u,
                         KDA_CHUNK * FRACTAL_W * sizeof(bf16), ws_store_mode, KDA_CHUNK * FRACTAL_W * sizeof(bf16),
                         KDA_NZ_STRIDE64 * FRACTAL_W * sizeof(bf16));
    asc_copy_ub2gm_align(ws_krest_gm + sub * (KDA_CHUNK * KDA_D_HALF),
                         ub.rec_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK * FRACTAL_W * sizeof(bf16),
                         ws_store_mode, KDA_CHUNK * FRACTAL_W * sizeof(bf16),
                         KDA_NZ_STRIDE64 * FRACTAL_W * sizeof(bf16));
    arrive_mte3_v(ev3_pending, 3u);

    AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_GRAM_READY + pre_slot);
    aiv_push_inv16_and_l_off_async(ub, dma_slot, pre_slot, sub, ev1_pending);

    wait_mte3_v_if(ev2_pending, 2u);
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_AQK_UB_READY + pre_slot);
    k1_tril_aqk_half_vf(ub, ub.aqk_nz_stage, sub);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2gm_align(ws_aqk_gm + sub * (KDA_CHUNK_HALF * FRACTAL_W), ub.aqk_nz_stage, 4u,
                         KDA_CHUNK_HALF * FRACTAL_W * sizeof(bf16), ws_store_mode, KDA_CHUNK * FRACTAL_W * sizeof(bf16),
                         KDA_CHUNK_HALF * FRACTAL_W * sizeof(bf16));
    arrive_mte3_v(ev2_pending, 2u);
}

// =============================================================================
// Redesigned Fused Persistent Kernel Helpers (Exact Diagram Orchestration!)
// =============================================================================
__aicore__ inline void aic_gram_chunk(uint32_t pre_slot)
{
    __cc__ float *l0c_akk = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_AKK_OFFSET);
    __cc__ float *l0c_aqk = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_AQK_OFFSET);

    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_PRE_IN_READY + pre_slot);
    aic_run_gram_and_emit_ub(pre_slot, l0c_akk, l0c_aqk);
}

// Continuous Bubble-Free AIC Chain: WY(c) -> Q_dec@S_T || FixPipe(-W) -> (-W)@S_T -> A_qk@V_new & K_res^T@V_new!
__aicore__ inline void
aic_wy_and_recurrence_chunk(uint32_t pre_slot, uint32_t l1_slot_idx, uint32_t st_slot, uint32_t v_frac_start,
                            uint32_t v_slice, uint32_t actual_len, KDA_DEV_GM bf16 *out_gm_ptr, uint32_t out_row_stride,
                            asc_store_l2_cache_mode out_store_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN)
{
    const uint32_t v_fractals = v_slice / FRACTAL_W;
    __ca__ bf16 *l0a0 = l0a_offset_ptr<bf16>(0);
    __ca__ bf16 *l0a_bbot = l0a_offset_ptr<bf16>(8192ull);
    __ca__ bf16 *l0a1 = l0a_offset_ptr<bf16>(L0MemoryOffsets::L0A_PING_BYTES);

    __cb__ bf16 *l0b0 = l0b_offset_ptr<bf16>(0);
    __cb__ bf16 *l0b_vb = l0b_offset_ptr<bf16>(0);
    __cb__ bf16 *l0b_nkb = l0b_offset_ptr<bf16>(16384ull);
    __cb__ bf16 *l0b1 = l0b_offset_ptr<bf16>(L0MemoryOffsets::L0B_PING_BYTES);
    __cb__ bf16 *l0b_nl21 = l0b_offset_ptr<bf16>(32768ull);
    __cb__ bf16 *l0b_utop = l0b_offset_ptr<bf16>(36864ull);
    __cb__ bf16 *l0b_wtop = l0b_offset_ptr<bf16>(45056ull);
    __cb__ bf16 *l0b_nld16 = l0b_offset_ptr<bf16>(53248ull);

    __cc__ float *l0c_tmp = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_INV_TMP_OFF);
    __cc__ float *l0c_uinit = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_UINIT_OFFSET);
    __cc__ float *l0c_negw = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_NEGW_OFFSET);
    __cc__ float *l0c_o = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_O_OFFSET);
    __cc__ float *l0c_dst = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_DST_OFFSET);

    const uint64_t pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    __cbuf__ bf16 *l1_bdiag = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, b_diag64));
    __cbuf__ bf16 *l1_nl21 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_l21));
    __cbuf__ bf16 *l1_nld16 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_l_diag16));
    __cbuf__ bf16 *l1_t16 = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, tmp_16x2));
    __cbuf__ bf16 *l1_t21p = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, t21_pad64));
    __cbuf__ bf16 *l1_utop = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, upre_top));
    __cbuf__ bf16 *l1_wtop = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, negw_top));
    __cbuf__ bf16 *l1_vbeta = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, v_beta));
    __cbuf__ bf16 *l1_nkb = l1_offset_ptr<bf16>(pre_base + offsetof(L1PrecomputeScratch, neg_k_beta));

    const uint64_t slot_base =
        offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot);
    __cbuf__ bf16 *l1_aqk = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, a_qk));
    __cbuf__ bf16 *l1_qdec = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, q_dec));
    __cbuf__ bf16 *l1_krest = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, k_res_t));
    __cbuf__ bf16 *l1_negw = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, neg_w));
    __cbuf__ bf16 *l1_st = l1_offset_ptr<bf16>(offsetof(L1MemoryPlan, s_t) +
                                               static_cast<uint64_t>(st_slot) * (KDA_D * KDA_D * sizeof(bf16)));
    __cbuf__ bf16 *l1_vnew = l1_offset_ptr<bf16>(offsetof(L1MemoryPlan, v_new));

    // 0. Hide Q_dec(c) @ S_T(c) -> l0c_o BEHIND AIV inv16(c)!
    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_STATE_READY + st_slot);
    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_REC_IN_READY + l1_slot_idx);
    asc_copy_l12l0b_transpose(l0b0, l1_st, 0u, 0u, 8u, v_fractals, 8u, v_fractals);
    asc_copy_l12l0a(l0a0, l1_qdec, 0u, 0u, 4u, 8u, 4u, 4u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);
    asc_mmad(l0c_o, l0a0, l0b0, KDA_CHUNK, KDA_D, v_slice, 0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    if (v_slice == KDA_D) {
        asc_copy_l12l0b_transpose(l0b_vb, l1_vbeta, 0u, v_frac_start, 4u, v_fractals, 4u, v_fractals);
        asc_copy_l12l0b_transpose(l0b_nkb, l1_nkb, 0u, 0u, 4u, 8u, 4u, 8u);
    }
    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_INV_READY + pre_slot);

    // WY Step 1 (16 -> 32 part A)
    asc_copy_l12l0a(l0a0, l1_bdiag, 1u, 1u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0a(l0a0 + FRACTAL_ELEMS, l1_bdiag, 3u, 3u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0b_transpose(l0b_nld16, l1_nld16, 0u, 0u, 1u, 1u, 1u, 1u);
    asc_copy_l12l0b_transpose(l0b_nld16 + FRACTAL_ELEMS, l1_nld16 + FRACTAL_ELEMS, 0u, 0u, 1u, 1u, 1u, 1u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a0, l0b_nld16, FRACTAL_W, FRACTAL_W, FRACTAL_W, 0u, true, false, true);
    asc_mmad(l0c_tmp + FRACTAL_ELEMS, l0a0 + FRACTAL_ELEMS, l0b_nld16 + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W,
             0u, true, false, true);
    asc_copy_l12l0b_transpose(l0b_nl21, l1_bdiag, 0u, 0u, 1u, 1u, 4u, 1u);
    asc_copy_l12l0b_transpose(l0b_nl21 + FRACTAL_ELEMS, l1_bdiag, 2u, 2u, 1u, 1u, 4u, 1u);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_t16, l0c_tmp, FRACTAL_W, FRACTAL_W, FRACTAL_W * FRACTAL_W, FRACTAL_W,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    asc_copy_l0c2l1(l1_t16 + FRACTAL_ELEMS, l0c_tmp + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W * FRACTAL_W,
                    FRACTAL_W, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                    false, false, false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    // WY Step 2 (16 -> 32 part B) + Preload V_beta & -K_beta (for v_slice != KDA_D)
    asc_copy_l12l0a(l0a1, l1_t16, 0u, 0u, 1u, 1u, 1u, 1u);
    asc_copy_l12l0a(l0a1 + FRACTAL_ELEMS, l1_t16 + FRACTAL_ELEMS, 0u, 0u, 1u, 1u, 1u, 1u);
    if (v_slice != KDA_D) {
        asc_copy_l12l0b_transpose(l0b_vb, l1_vbeta, 0u, v_frac_start, 4u, v_fractals, 4u, v_fractals);
        asc_copy_l12l0b_transpose(l0b_nkb, l1_nkb, 0u, 0u, 4u, 8u, 4u, 8u);
    }
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a1, l0b_nl21, FRACTAL_W, FRACTAL_W, FRACTAL_W, 0u, true, false, true);
    asc_mmad(l0c_tmp + FRACTAL_ELEMS, l0a1 + FRACTAL_ELEMS, l0b_nl21 + FRACTAL_ELEMS, FRACTAL_W, FRACTAL_W, FRACTAL_W,
             0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_bdiag + FRACTAL_ELEMS, l0c_tmp, FRACTAL_W, FRACTAL_W, KDA_CHUNK * FRACTAL_W, FRACTAL_W,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    asc_copy_l0c2l1(l1_bdiag + 2u * KDA_CHUNK * FRACTAL_W + 3u * FRACTAL_ELEMS, l0c_tmp + FRACTAL_ELEMS, FRACTAL_W,
                    FRACTAL_W, KDA_CHUNK * FRACTAL_W, FRACTAL_W, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, false, false, false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    // WY Wave 1 (32 -> 64)
    asc_copy_l12l0a(l0a_bbot, l1_bdiag, 2u, 2u, 2u, 2u, 4u, 2u);
    asc_copy_l12l0b_transpose(l0b_nl21, l1_nl21, 0u, 0u, 2u, 2u, 2u, 2u);
    asc_copy_l12l0a(l0a0, l1_bdiag, 0u, 0u, 4u, 4u, 4u, 4u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_tmp, l0a_bbot, l0b_nl21, KDA_CHUNK_HALF, KDA_CHUNK_HALF, KDA_CHUNK_HALF, 0u, true, false, true);
    asc_mmad(l0c_uinit, l0a0, l0b_vb, KDA_CHUNK, KDA_CHUNK, v_slice, 0u, true, false, true);
    asc_mmad(l0c_negw, l0a0, l0b_nkb, KDA_CHUNK, KDA_CHUNK, KDA_D, 0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    asc_copy_l0c2l1(l1_t21p + KDA_CHUNK_HALF * FRACTAL_W, l0c_tmp, KDA_CHUNK_HALF, KDA_CHUNK_HALF,
                    KDA_CHUNK * FRACTAL_W, KDA_CHUNK_HALF, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, false, false, false);
    asc_copy_l0c2l1(l1_utop, l0c_uinit, static_cast<uint16_t>(v_slice), KDA_CHUNK_HALF, KDA_CHUNK_HALF * FRACTAL_W,
                    KDA_CHUNK, asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                    false, false, false);
    asc_copy_l0c2l1(l1_wtop, l0c_negw, KDA_D, KDA_CHUNK_HALF, KDA_CHUNK_HALF * FRACTAL_W, KDA_CHUNK,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    // WY Wave 2 + Concurrent Reload of S_T[st_slot] into disjoint l0b0 [0..32KB]!
    asc_copy_l12l0a(l0a1, l1_t21p, 0u, 0u, 4u, 2u, 4u, 4u);
    asc_copy_l12l0b_transpose(l0b_utop, l1_utop, 0u, 0u, 2u, v_fractals, 2u, v_fractals);
    asc_copy_l12l0b_transpose(l0b_wtop, l1_wtop, 0u, 0u, 2u, 8u, 2u, 8u);
    cross_core_set_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIC_PRE_L1_DONE + pre_slot);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    // Zero-bubble WY Wave 2 -> (-W)@S_T: compute -W FIRST (UnitFlag streams -W->L1),
    // overlap U_pre MMAD w/ FixPipe(-W->L1), MTE1(S_T->l0b0), and MTE1(-W->free l0a0)!
    asc_mmad(l0c_negw, l0a1, l0b_wtop, KDA_CHUNK, KDA_CHUNK_HALF, KDA_D,
             static_cast<uint8_t>(asc_unit_flag_mode::ENABLE_UPDATE), true, false, false);
    asc_copy_l0c2l1(l1_negw, l0c_negw, KDA_D, KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK,
                    asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false,
                    false, false);
    asc_mmad(l0c_uinit, l0a1, l0b_utop, KDA_CHUNK, KDA_CHUNK_HALF, v_slice, 0u, true, false, false);
    kda_pipe_arrive<PIPE_M, PIPE_MTE1>(0u);

    asc_copy_l12l0b_transpose(l0b0, l1_st, 0u, 0u, 8u, v_fractals, 8u, v_fractals);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    asc_copy_l12l0a(l0a0, l1_negw, 0u, 0u, 4u, 8u, 4u, 4u);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    // (-W) @ S_T + U_pre -> V_new! (UnitFlag streams V_new->L1 while MTE1 preloads K_res^T into free l0a1!)
    asc_mmad(l0c_uinit, l0a0, l0b0, KDA_CHUNK, KDA_D, v_slice, static_cast<uint8_t>(asc_unit_flag_mode::ENABLE_UPDATE),
             true, false, false);
    asc_copy_l0c2l1(l1_vnew, l0c_uinit, static_cast<uint16_t>(v_slice), KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK,
                    asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false,
                    false, false);
    kda_pipe_wait<PIPE_M, PIPE_MTE1>(0u);
    asc_copy_l12l0a_transpose(l0a1, l1_krest, 0u, 0u, 4u, 8u, 4, 8u);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(1u);
    cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_AQK_READY + l1_slot_idx);
    asc_copy_l12l0a(l0a0, l1_aqk, 0u, 0u, 4u, 4u, 4u, 4u);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    asc_copy_l12l0b_transpose(l0b1, l1_vnew, 0u, 0u, 4u, v_fractals, 4u, v_fractals);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    // Recurrence Wave 2: run ΔS = K_res^T @ V_new FIRST and immediately stream ΔS -> UB
    // (waking AIV StateUpdate early) IN PARALLEL w/ O += A_qk @ V_new MMAD!
    asc_mmad(l0c_dst, l0a1, l0b1, KDA_D, KDA_CHUNK, v_slice, 0u, true, false, true);
    kda_pipe_arrive<PIPE_M, PIPE_FIX>(0u);
    asc_mmad(l0c_o, l0a0, l0b1, KDA_CHUNK, KDA_CHUNK, v_slice, 0u, true, false, false);
    kda_pipe_arrive<PIPE_M, PIPE_FIX>(1u);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);

    kda_pipe_wait<PIPE_M, PIPE_FIX>(0u);
    asc_copy_l0c2ub(ub_offset_ptr<float>(offsetof(UnifiedBufferMemoryPlan, rec_io_fp32)), l0c_dst, v_slice, KDA_D,
                    KDA_D_HALF * FRACTAL_W, KDA_D, 1u, false, 0u, 0u, 0u, 0u, false, false, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                    0u);
    cross_core_set_flag_2aiv<PIPE_FIX>(CrossCoreFlags::AIC_DST_READY);

    kda_pipe_wait<PIPE_M, PIPE_FIX>(1u);
    if (actual_len > 0u) {
        asc_copy_l0c2gm(out_gm_ptr, l0c_o, static_cast<uint16_t>(v_slice), static_cast<uint16_t>(actual_len),
                        out_row_stride, KDA_CHUNK, out_store_mode, asc_unit_flag_mode::DISABLE,
                        asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
    }
}

__aicore__ inline void aiv_push_tril_aqk_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t l1_slot_idx, uint32_t sub,
                                               bool &ev2_pending)
{
    const uint64_t slot_base =
        offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot);
    wait_mte3_v_if(ev2_pending, 2u);
    AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_AQK_UB_READY + l1_slot_idx);
    k1_tril_aqk_half_vf(ub, ub.aqk_nz_stage, sub);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, a_qk) +
                                       static_cast<uint64_t>(sub) * (KDA_CHUNK_HALF * FRACTAL_W * sizeof(bf16))),
                   ub.aqk_nz_stage, 4u, (KDA_CHUNK_HALF * FRACTAL_W * sizeof(bf16)) / 32u, 0u,
                   (KDA_CHUNK_HALF * FRACTAL_W * sizeof(bf16)) / 32u);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_AQK_READY + l1_slot_idx);
    arrive_mte3_v(ev2_pending, 2u);
}

__aicore__ inline void aiv_fused_l2norm_gate_and_prefetch(
    __ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params, uint32_t blk, uint32_t dma_slot,
    int64_t bos_t0, uint32_t head, uint32_t actual_len, float a_log, uint32_t sub, bool do_prefetch, bool wait_pf_slot,
    uint32_t pf_slot, int64_t pf_bos_t0, uint32_t pf_len, asc_load_l2_cache_mode qkgv_mode, uint32_t dma_phase = 0u)
{
    const bool gate_preact = (params.runtime_flags & KDA_FLAG_GATE_PREACTIVATED) != 0u;
    const bool skip_l2norm = (params.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
    aiv_run_beta_and_l2norm_partial(ub, params, dma_slot, bos_t0, head, actual_len);

    if (!skip_l2norm) {
        KDA_DEV_GM float *ws_own = get_core_norm_sq_gm(params, blk, dma_slot, sub);
        kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
        kda_pipe_sync<PIPE_V, PIPE_MTE2>(2);
        asc_copy_ub2gm_align(ws_own, ub.qk_norm_sq, 1u, 2u * KDA_CHUNK * sizeof(float),
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0u, 0u);
        asc_sync_subblock_arrive(PIPE_MTE3, SubblockBarriers::L2NORM_EXCHANGE);
    }

    k1_gate_cumsum_vf(ub, dma_slot, 0u, actual_len, a_log, params.lower_bound, gate_preact);

    if (!skip_l2norm) {
        KDA_DEV_GM float *ws_peer = get_core_norm_sq_gm(params, blk, dma_slot, 1u - sub);
        asc_sync_subblock_wait(PIPE_MTE2, SubblockBarriers::L2NORM_EXCHANGE);
        asc_copy_gm2ub_align(ub.qk_norm_peer, ws_peer, 2u * KDA_CHUNK * sizeof(float));
        kda_pipe_arrive<PIPE_MTE2, PIPE_V>(3u);
    }

    if (do_prefetch) {
        if (wait_pf_slot) {
            kda_pipe_wait<PIPE_V, PIPE_MTE2>(pf_slot);
        }
        aiv_load_chunk_inputs(ub, params, pf_slot, pf_bos_t0, head, pf_len, sub, qkgv_mode, dma_phase);
        kda_pipe_arrive<PIPE_MTE2, PIPE_V>(pf_slot);
    }
    if (!skip_l2norm) {
        kda_pipe_wait<PIPE_MTE2, PIPE_V>(3u);
    }
}

__aicore__ inline void aiv_fused_pack_all_l1_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t dma_slot,
                                                   uint32_t pre_slot, uint32_t l1_slot_idx, uint32_t actual_len,
                                                   float output_scale, uint32_t sub, bool wait_pre_l1_done,
                                                   bool release_dma_slot, bool &ev1_pending, bool &ev3_pending,
                                                   bool skip_l2norm = false)
{
    wait_mte3_v_if(ev1_pending, 1u);
    wait_mte3_v_if(ev3_pending, 3u);

    k1_fused_pack_all_vf(ub, dma_slot, actual_len, output_scale, skip_l2norm);
    if (release_dma_slot) {
        kda_pipe_arrive<PIPE_V, PIPE_MTE2>(dma_slot);
    }

    if (wait_pre_l1_done) {
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + pre_slot);
    }

    const uint64_t l1_pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    const uint64_t slot_base =
        offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot);
    const uint64_t sub_half_off = static_cast<uint64_t>(sub) * (KDA_CHUNK * KDA_D_HALF * sizeof(bf16));
    const uint64_t bl_sub_off = static_cast<uint64_t>(sub) * (KDA_CHUNK_HALF * KDA_D_HALF * sizeof(bf16));

    __ubuf__ bf16 *main_pair = u_init_pair_nz_ptr(ub);
    __ubuf__ bf16 *inv_pair = pair_b_nz_ptr(ub);
    __ubuf__ bf16 *bl_pair = ub.pack_nz_stage;

    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, q_main) + sub_half_off), main_pair,
                   4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_main) + sub_half_off),
                   main_pair + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, q_bl) + bl_sub_off), bl_pair, 4u,
                   KDA_CHUNK_HALF, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_bl) + bl_sub_off),
                   bl_pair + 4u * KDA_NZ_STRIDE32 * FRACTAL_W, 4u, KDA_CHUNK_HALF, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_inv_main) + sub_half_off),
                   inv_pair, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, k_inv_bl) + bl_sub_off),
                   inv_pair + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK_HALF, KDA_NZ_STRIDE64 - KDA_CHUNK_HALF,
                   0u);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_PRE_IN_READY + pre_slot);

    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_k_beta) + sub_half_off),
                   ub.wy_pair_nz, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, v_beta) + sub_half_off),
                   ub.wy_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, q_dec) + sub_half_off), ub.rec_pair_nz,
                   4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, k_res_t) + sub_half_off),
                   ub.rec_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    arrive_mte3_v(ev1_pending, 1u);
}

__aicore__ inline void aiv_fused_phase1_wy_rec(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t dma_slot,
                                               uint32_t pre_slot, uint32_t l1_slot_idx, uint32_t actual_len,
                                               float output_scale, uint32_t sub, bool release_dma_slot,
                                               bool &ev3_pending)
{
    const uint64_t l1_pre_base =
        offsetof(L1MemoryPlan, pre) + static_cast<uint64_t>(pre_slot) * sizeof(L1PrecomputeScratch);
    const uint64_t sub_half_off = static_cast<uint64_t>(sub) * (KDA_CHUNK * KDA_D_HALF * sizeof(bf16));
    const uint64_t slot_base =
        offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot);

    wait_mte3_v_if(ev3_pending, 3u);
    k1_pack_wy_vf(ub, dma_slot, actual_len, output_scale);
    if (release_dma_slot) {
        kda_pipe_arrive<PIPE_V, PIPE_MTE2>(dma_slot);
    }

    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, neg_k_beta) + sub_half_off),
                   ub.wy_pair_nz, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(l1_pre_base + offsetof(L1PrecomputeScratch, v_beta) + sub_half_off),
                   ub.wy_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, q_dec) + sub_half_off), ub.rec_pair_nz,
                   4u, KDA_CHUNK, 1u, 0u);
    asc_copy_ub2l1(l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, k_res_t) + sub_half_off),
                   ub.rec_pair_nz + 4u * KDA_NZ_STRIDE64 * FRACTAL_W, 4u, KDA_CHUNK, 1u, 0u);
    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_REC_IN_READY + l1_slot_idx);
    arrive_mte3_v(ev3_pending, 3u);
}

}  // namespace v3
}  // namespace kda_ascend
