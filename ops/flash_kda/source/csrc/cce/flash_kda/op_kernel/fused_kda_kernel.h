#pragma once

#include <cstdint>

#include "config.h"
#include "kda_v3_common.h"
#include "memory_plan.h"
#include "params.h"
#include "platform.h"
#include "vf_ops.h"

namespace kda_ascend {
namespace fused {

// =============================================================================
// Redesigned Fused Persistent Kernel:
//   1. True Diagram 1C2V Orchestration (zero Cube bubbles, double-buffered L1 s_t[2])
//   2. Lean VarlenJobCache<IsVarlen, false> + 16B KdaChainJobDesc register ABI
//   3. McNaughton Preemptive Time-Sliced execution (FusedSliceArgs) across K
//      windows with 0-ULP FP32 state carry (~6 MB max workspace) to eliminate
//      multi-wave quantization & phase-lockstep jitter on 28 and 32 AICs!
// =============================================================================
struct FusedSliceArgs {
    uint32_t job_offset;
    uint32_t round_slice_offset;
    uint32_t active_round_tasks;
    uint32_t num_slices;
    uint32_t slice_chunks;
    uint32_t qkgv_notalloc;
    uint64_t carry_offset;
};

template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, uint32_t S_V = 1, bool OutputH = false>
__global__ __mix__(1, 2) void flash_kda_fused_kernel(const KdaAscendParams params,
                                                     KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t num_jobs,
                                                     uint32_t grid_dim, const FusedSliceArgs slice)
{
    AscendC::InitSocState();

    const uint32_t blk = get_block_idx();
    if (blk >= grid_dim) return;

    constexpr uint32_t BASE_V_SLICE = KDA_D / S_V;
    static_assert(BASE_V_SLICE >= FRACTAL_W && (BASE_V_SLICE % FRACTAL_W) == 0);

    constexpr bool CAN_PREEMPT_OR_HYBRID = (S_V == 1u);
    const bool is_preemptive = CAN_PREEMPT_OR_HYBRID && (slice.num_slices > 1u);
    if (is_preemptive && blk >= slice.active_round_tasks) return;

    // Hybrid tail-wave V-slicing for non-sliced multi-wave Fixed or single-seq Varlen batches (S_V == 1):
    const bool use_hybrid_tail =
        CAN_PREEMPT_OR_HYBRID && (!is_preemptive) && (!IsVarlen || params.N == 1) && (num_jobs > grid_dim);
    const uint32_t full_waves = use_hybrid_tail ? (num_jobs / grid_dim) : 0u;
    const uint32_t full_jobs = full_waves * grid_dim;
    const uint32_t rem_jobs = use_hybrid_tail ? (num_jobs - full_jobs) : 0u;
    const uint32_t approx_t_chunks =
        (params.t_seq_tiles > 0u)
            ? params.t_seq_tiles
            : ((params.N > 0) ? static_cast<uint32_t>(((params.T_total / params.N) + KDA_CHUNK - 1) / KDA_CHUNK) : 0u);
    const uint32_t tail_sv = (rem_jobs > 0u && static_cast<uint64_t>(rem_jobs) * approx_t_chunks <= 1600ull)
                                 ? compute_sv_dev(rem_jobs, grid_dim)
                                 : 1u;

    const uint32_t total_tasks = num_jobs * S_V;
    if (!is_preemptive && !use_hybrid_tail && blk >= total_tasks) return;

    VarlenJobCache<IsVarlen, false> vcache;
    vcache.init(jobs, params.N, params.H, params.cu_seqlens, 0u, 0xFFFFFFFFu,
                (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u);
    if (!is_preemptive) {
        vcache.init_core_schedule(blk, grid_dim, static_cast<uint32_t>(params.H), S_V, total_tasks);
    }
    const uint32_t n_iters = is_preemptive ? ((slice.active_round_tasks + grid_dim - 1u) / grid_dim)
                                           : (use_hybrid_tail ? (full_waves + ((rem_jobs > 0u) ? 1u : 0u))
                                                              : vcache.num_core_iters(total_tasks, grid_dim));

    const uint32_t T_seq = (!IsVarlen && params.t_seq > 0u)
                               ? params.t_seq
                               : ((params.N > 0) ? static_cast<uint32_t>(params.T_total / params.N) : 0u);
    const float output_scale = params.scale;

    if ASC_IS_AIC {
        kda_icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
        const asc_store_l2_cache_mode out_store_mode = ((params.runtime_flags & KDA_FLAG_OUT_L2_NORMAL) != 0u)
                                                           ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                                                           : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t job_idx = 0u;
            uint32_t v_slice = BASE_V_SLICE;
            uint32_t v_start = 0u;
            uint32_t c_start = 0u;

            if constexpr (CAN_PREEMPT_OR_HYBRID) {
                if (is_preemptive) {
                    const uint32_t local_task = iter * grid_dim + blk;
                    if (local_task >= slice.active_round_tasks) continue;
                    const uint32_t global_slice = slice.round_slice_offset + local_task;
                    job_idx = global_slice % num_jobs;
                    const uint32_t slice_idx = global_slice / num_jobs;
                    c_start = slice_idx * slice.slice_chunks;
                    v_slice = KDA_D;
                    v_start = 0u;
                } else if (use_hybrid_tail) {
                    if (iter < full_waves) {
                        job_idx = iter * grid_dim + blk;
                        v_slice = KDA_D;
                        v_start = 0u;
                    } else {
                        if (blk >= rem_jobs * tail_sv) continue;
                        job_idx = full_jobs + (blk / tail_sv);
                        v_slice = KDA_D / tail_sv;
                        v_start = (blk % tail_sv) * v_slice;
                    }
                } else {
                    const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                    if (task_idx >= total_tasks) continue;
                    job_idx = task_idx / S_V;
                    v_slice = BASE_V_SLICE;
                    v_start = (task_idx % S_V) * BASE_V_SLICE;
                }
            } else {
                const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                if (task_idx >= total_tasks) continue;
                job_idx = task_idx / S_V;
                v_slice = BASE_V_SLICE;
                v_start = (task_idx % S_V) * BASE_V_SLICE;
            }

            const KdaChainJobDesc job = vcache.get_lpt(jobs, slice.job_offset + job_idx, params.H, params.T_total,
                                                       params.N, params.cu_seqlens, T_seq, params.t_seq_tiles);
            const uint32_t full_t_chunks = static_cast<uint32_t>(job.t_tiles);
            const uint32_t t_chunks =
                is_preemptive ? ((full_t_chunks > c_start) ? u_min(slice.slice_chunks, full_t_chunks - c_start) : 0u)
                              : full_t_chunks;
            if (t_chunks == 0u) continue;
            const uint32_t seq_len = vcache.seq_len(job.seq_idx, T_seq, params.cu_seqlens);
            const uint32_t v_frac_start = v_start / FRACTAL_W;

            for (uint32_t c = 0u; c < t_chunks; ++c) {
                const uint32_t slot = c & 1u;
                const uint32_t c_global = c_start + c;
                const uint32_t local_t0 = c_global * KDA_CHUNK;
                const uint32_t actual_len = (seq_len > local_t0) ? u_min(KDA_CHUNK, seq_len - local_t0) : 0u;
                const int64_t bos_t0 = job.bos + static_cast<int64_t>(local_t0);
                KDA_DEV_GM bf16 *out_ptr =
                    params.out +
                    (bos_t0 * static_cast<int64_t>(params.H) + static_cast<int64_t>(job.head_idx)) * KDA_D +
                    static_cast<int64_t>(v_start);

                // 1. Current chunk KK^T, QK^T -> L0C -> UB (AIC_GRAM_READY + slot)
                v3::aic_gram_chunk(slot);

                // 2. Continuous WY(c) + Recurrence(c) chain + Async ΔS->UB & O->GM!
                v3::aic_wy_and_recurrence_chunk(slot, slot, slot, v_frac_start, v_slice, actual_len, out_ptr,
                                                static_cast<uint32_t>(params.H) * KDA_D, out_store_mode);
            }
        }
        kda_sync_all();
        return;
    }

    if ASC_IS_AIV {
        kda_icache_preload<16u>();
        const uint32_t sub = get_subblockid();
        __ubuf__ UnifiedBufferMemoryPlan &ub = *ub_offset_ptr<UnifiedBufferMemoryPlan>(0);
        KDA_DEV_GM float *carry_gm_base = reinterpret_cast<KDA_DEV_GM float *>(params.workspace + slice.carry_offset);

        bool l1_zeros_ready = false;
        bool pre_in_flight[2] = {false, false};
        bool first_chain = true;
        bool store_pending = false;
        int32_t cached_head = -1;
        float cached_a_log = 0.0f;

        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t job_idx = 0u;
            uint32_t cur_sv = S_V;
            uint32_t v_slice = BASE_V_SLICE;
            uint32_t v_start = 0u;
            uint32_t c_start = 0u;
            uint32_t slice_idx = 0u;

            if constexpr (CAN_PREEMPT_OR_HYBRID) {
                if (is_preemptive) {
                    const uint32_t local_task = iter * grid_dim + blk;
                    if (local_task >= slice.active_round_tasks) continue;
                    const uint32_t global_slice = slice.round_slice_offset + local_task;
                    job_idx = global_slice % num_jobs;
                    slice_idx = global_slice / num_jobs;
                    c_start = slice_idx * slice.slice_chunks;
                    cur_sv = 1u;
                    v_slice = KDA_D;
                    v_start = 0u;
                } else if (use_hybrid_tail) {
                    if (iter < full_waves) {
                        job_idx = iter * grid_dim + blk;
                        cur_sv = 1u;
                        v_slice = KDA_D;
                        v_start = 0u;
                    } else {
                        if (blk >= rem_jobs * tail_sv) continue;
                        job_idx = full_jobs + (blk / tail_sv);
                        cur_sv = tail_sv;
                        v_slice = KDA_D / tail_sv;
                        v_start = (blk % tail_sv) * v_slice;
                    }
                } else {
                    const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                    if (task_idx >= total_tasks) continue;
                    job_idx = task_idx / S_V;
                    cur_sv = S_V;
                    v_slice = BASE_V_SLICE;
                    v_start = (task_idx % S_V) * BASE_V_SLICE;
                }
            } else {
                const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                if (task_idx >= total_tasks) continue;
                job_idx = task_idx / S_V;
                cur_sv = S_V;
                v_slice = BASE_V_SLICE;
                v_start = (task_idx % S_V) * BASE_V_SLICE;
            }

            const KdaChainJobDesc job = vcache.get_lpt(jobs, slice.job_offset + job_idx, params.H, params.T_total,
                                                       params.N, params.cu_seqlens, T_seq, params.t_seq_tiles);
            const uint32_t full_t_chunks = static_cast<uint32_t>(job.t_tiles);
            const uint32_t t_chunks =
                is_preemptive ? ((full_t_chunks > c_start) ? u_min(slice.slice_chunks, full_t_chunks - c_start) : 0u)
                              : full_t_chunks;
            const uint32_t head = static_cast<uint32_t>(job.head_idx);
            const uint32_t seq_idx = static_cast<uint32_t>(job.seq_idx);

            if (!first_chain) {
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(0);
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(1);
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(2);
            }
            first_chain = false;

            if (t_chunks == 0u) {
                if (!is_preemptive || (full_t_chunks == 0u && slice_idx == 0u)) {
                    v3::aiv_empty_seq_state_passthrough<HasStateIn, HasStateOut, StateFP32, OutputH>(
                        ub, params, seq_idx, head, v_start, v_slice, sub, store_pending);
                }
                continue;
            }

            const bool use_carry_in = CAN_PREEMPT_OR_HYBRID && is_preemptive && (c_start > 0u);
            const bool chain_continues = CAN_PREEMPT_OR_HYBRID && is_preemptive && (c_start + t_chunks < full_t_chunks);

            // Read-once Q/K/G/V cache policy for cur_sv == 1 (tunable via qkgv_notalloc);
            // retain in LLC when cur_sv > 1 so sibling V-slices hit!
            const asc_load_l2_cache_mode qkgv_mode =
                (cur_sv == 1u) ? (slice.qkgv_notalloc ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                                      : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM)
                               : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;

            const uint32_t full_seq_len = vcache.seq_len(job.seq_idx, T_seq, params.cu_seqlens);
            const uint32_t tok_start = c_start * KDA_CHUNK;
            const uint32_t seq_len = (full_seq_len > tok_start) ? (full_seq_len - tok_start) : 0u;
            const uint32_t len0 = u_min(KDA_CHUNK, seq_len);
            const int64_t bos0 = job.bos + static_cast<int64_t>(tok_start);
            const uint32_t v_frac = v_slice / FRACTAL_W;
            const uint32_t dma_phase = seq_idx + (head >> 2);

            // 1. Prologue: Async initial/carry state (ev 2) + Chunk 0 Q/K/G/V DMA + dt_bias/A_log
            bool load_init_state = true;
            if constexpr (CAN_PREEMPT_OR_HYBRID) {
                if (use_carry_in) {
                    v3::aiv_carry_state_issue_load_fp32(ub, carry_gm_base, job_idx, v_start, v_slice, sub);
                } else {
                    const v3::ChainStateInfo st_in = v3::resolve_chain_state_info(params, seq_idx);
                    load_init_state = st_in.load_init;
                    v3::aiv_state_issue_load<HasStateIn, StateFP32>(ub, params, st_in.slot, st_in.load_init, head,
                                                                    v_start, v_slice, sub);
                }
            } else {
                const v3::ChainStateInfo st_in = v3::resolve_chain_state_info(params, seq_idx);
                load_init_state = st_in.load_init;
                v3::aiv_state_issue_load<HasStateIn, StateFP32>(ub, params, st_in.slot, st_in.load_init, head, v_start,
                                                                v_slice, sub);
            }

            v3::aiv_load_chunk_inputs(ub, params, 0u, bos0, head, len0, sub, qkgv_mode, dma_phase);
            const bool gate_preact = (params.runtime_flags & KDA_FLAG_GATE_PREACTIVATED) != 0u;
            const bool skip_l2norm = (params.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
            if (!gate_preact && static_cast<int32_t>(head) != cached_head) {
                asc_copy_gm2ub_align(ub.dt_bias_ub[0], unconst_gm(params.dt_bias + head * KDA_D + sub * KDA_D_HALF),
                                     KDA_D_HALF * sizeof(float));
                cached_a_log = params.A_log[head];
                cached_head = static_cast<int32_t>(head);
            }
            kda_pipe_arrive<PIPE_MTE2, PIPE_V>(0u);
            const float a_log = cached_a_log;

            bool ev1_pending = false, ev2_pending = false, ev3_pending = false, ev_st_pending = false;
            bool emit_h_pending = false;
            if (!l1_zeros_ready) {
                v3::aiv_init_pre_l1_zeros_async(ub, sub, ev1_pending);
                l1_zeros_ready = true;
            }

            if constexpr (CAN_PREEMPT_OR_HYBRID) {
                if (use_carry_in) {
                    v3::aiv_carry_state_finish_init_fp32(ub, v_slice, sub, true, ev_st_pending, 4u, 0u);
                } else {
                    v3::aiv_state_finish_init<HasStateIn, StateFP32>(ub, v_slice, sub, true, ev_st_pending, 4u, 0u,
                                                                     load_init_state);
                }
            } else {
                v3::aiv_state_finish_init<HasStateIn, StateFP32>(ub, v_slice, sub, true, ev_st_pending, 4u, 0u,
                                                                 load_init_state);
            }

            int64_t seq_chunk_base = 0;
            int32_t track_c = -1;
            if constexpr (OutputH) {
                if (params.output_h != nullptr) {
                    seq_chunk_base = resolve_seq_chunk_base(params, vcache, seq_idx, approx_t_chunks);
                }
                track_c = resolve_track_chunk_idx(params, seq_idx);
            }

            // 2. Prologue Chunk 0: L2Norm+Gate -> Early Prefetch(1) -> GramPack(0) -> WYRecPack(0)
            kda_pipe_wait<PIPE_MTE2, PIPE_V>(0u);
            const bool do_pf1 = (1u < t_chunks);
            const uint32_t len1 = (do_pf1 && seq_len > KDA_CHUNK) ? u_min(KDA_CHUNK, seq_len - KDA_CHUNK) : 0u;
            v3::aiv_fused_l2norm_gate_and_prefetch(ub, params, blk, 0u, bos0, head, len0, a_log, sub, do_pf1, false, 1u,
                                                   bos0 + static_cast<int64_t>(KDA_CHUNK), len1, qkgv_mode, dma_phase);

            v3::aiv_push_gram_l1_async(ub, 0u, 0u, len0, output_scale, sub, pre_in_flight[0], ev1_pending, skip_l2norm);
            pre_in_flight[0] = true;

            v3::aiv_fused_phase1_wy_rec(ub, 0u, 0u, 0u, len0, output_scale, sub, (2u < t_chunks), ev3_pending);
            v3::wait_mte3_v_if(store_pending, 0u);

            // 3. Steady-State Diagram Loop c = 0 .. t_chunks - 1
            for (uint32_t c = 0u; c < t_chunks; ++c) {
                const uint32_t slot = c & 1u;
                const uint32_t nxt_slot = (c + 1u) & 1u;

                // (a) Critical-Path-First: Wait(AIC_GRAM_READY(c)) -> IMMEDIATELY solve inv16(c)!
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_GRAM_READY + slot);
                if constexpr (OutputH) {
                    // Drain prior chunk's output_h/track_state DMA from state_init_stage_fp32
                    // (which aliases g_cumsum_fp32) ONLY when the prior chunk actually emitted one;
                    // avoids stalling inv16 on wy_pair_nz/rec_pair_nz MTE3 when AIC_GRAM_READY fires early.
                    if (emit_h_pending) {
                        v3::wait_mte3_v_if(ev3_pending, 3u);
                        emit_h_pending = false;
                    }
                }
                v3::aiv_push_inv16_and_l_off_async(ub, slot, slot, sub, ev1_pending);

                // (b) Parallel Window (~2.07us while AIC runs WY(c) + Recurrence(c) continuously!):
                v3::aiv_push_tril_aqk_async(ub, slot, sub, ev2_pending);

                if (c + 1u < t_chunks) {
                    const uint32_t nxt_t0 = (c + 1u) * KDA_CHUNK;
                    const uint32_t nxt_len = (seq_len > nxt_t0) ? u_min(KDA_CHUNK, seq_len - nxt_t0) : 0u;
                    const int64_t nxt_bos_t0 = bos0 + static_cast<int64_t>(nxt_t0);
                    const bool do_pf = (c + 2u < t_chunks);
                    const uint32_t pf_t0 = (c + 2u) * KDA_CHUNK;
                    const uint32_t pf_len = (do_pf && seq_len > pf_t0) ? u_min(KDA_CHUNK, seq_len - pf_t0) : 0u;

                    kda_pipe_wait<PIPE_MTE2, PIPE_V>(nxt_slot);
                    v3::aiv_fused_l2norm_gate_and_prefetch(ub, params, blk, nxt_slot, nxt_bos_t0, head, nxt_len, a_log,
                                                           sub, do_pf, true, slot, bos0 + static_cast<int64_t>(pf_t0),
                                                           pf_len, qkgv_mode, dma_phase);

                    v3::aiv_push_gram_l1_async(ub, nxt_slot, nxt_slot, nxt_len, output_scale, sub,
                                               pre_in_flight[nxt_slot], ev1_pending, skip_l2norm);
                    pre_in_flight[nxt_slot] = true;

                    v3::aiv_fused_phase1_wy_rec(ub, nxt_slot, nxt_slot, nxt_slot, nxt_len, output_scale, sub,
                                                (c + 3u < t_chunks), ev3_pending);
                }

                // Hide entering-state (output_h / track_state) VF + UB->GM inside the AIV idle window
                // before AIC_DST_READY using state_init_stage_fp32 ({g_cumsum_fp32, wy_pair_nz}),
                // which is 100% free once ev3_pending drains wy_pair_nz -> L1 and never touches rec_io_fp32!
                if constexpr (OutputH) {
                    const uint32_t c_global = c_start + c;
                    if (params.output_h != nullptr || static_cast<int32_t>(c_global) == track_c) {
                        v3::aiv_emit_chunk_state_async(ub, ub.state_init_stage_fp32, params, seq_chunk_base, track_c,
                                                       seq_idx, head, c_global, v_start, v_slice, sub, ev3_pending, 3u);
                        emit_h_pending = true;
                    }
                }

                // (c) End-of-Chunk StateUpdate(c) -> Double-Buffered L1.s_t[nxt_slot]
                AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_DST_READY);
                if (c + 1u < t_chunks) {
                    v3::wait_mte3_v_if(ev_st_pending, 4u);
                    k2_state_update_st_nz_vf(ub, slot, v_slice);
                    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
                    const uint64_t st_dst = offsetof(L1MemoryPlan, s_t) +
                                            static_cast<uint64_t>(nxt_slot) * (KDA_D * KDA_D * sizeof(bf16)) +
                                            static_cast<uint64_t>(sub) * (KDA_D_HALF * FRACTAL_W * sizeof(bf16));
                    asc_copy_ub2l1(l1_offset_ptr<bf16>(st_dst), ub.h_bf16, v_frac,
                                   (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u, 0u,
                                   (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_STATE_READY + nxt_slot);
                    v3::arrive_mte3_v(ev_st_pending, 4u);
                } else if (chain_continues || HasStateOut) {
                    v3::wait_mte3_v_if(ev_st_pending, 4u);
                    k2_state_update_st_nz_vf(ub, slot, v_slice);
                }
            }

            v3::wait_mte3_v_if(ev1_pending, 1u);
            v3::wait_mte3_v_if(ev2_pending, 2u);
            v3::wait_mte3_v_if(ev3_pending, 3u);
            v3::wait_mte3_v_if(ev_st_pending, 4u);
            if (CAN_PREEMPT_OR_HYBRID && chain_continues) {
                v3::aiv_carry_state_store_fp32_async<OutputH>(ub, carry_gm_base, job_idx, v_start, v_slice, sub,
                                                              store_pending);
            } else if constexpr (HasStateOut) {
                const bool emit_track_end = OutputH && (static_cast<int32_t>(full_t_chunks) == track_c);
                v3::aiv_state_store_async<HasStateOut, StateFP32, OutputH>(
                    ub, params, v3::resolve_state_out_slot(params, seq_idx), head, v_start, v_slice, sub, store_pending,
                    seq_idx, emit_track_end);
            }
        }
        v3::wait_mte3_v_if(store_pending, 0u);
        if (pre_in_flight[0]) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + 0u);
        }
        if (pre_in_flight[1]) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + 1u);
        }
        kda_sync_all();
    }
}

template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, uint32_t S_V, bool OutputH = false>
inline void launch_fused_impl(uint32_t grid_size, const KdaAscendParams &params,
                              KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t num_jobs, const FusedSliceArgs &slice)
{
    fused::flash_kda_fused_kernel<HasStateIn, HasStateOut, StateFP32, IsVarlen, S_V, OutputH>
        <<<grid_size, 0, params.stream>>>(params, jobs, num_jobs, grid_size, slice);
    KDA_ACLRT_CHECK(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}

}  // namespace fused

template <bool HasStateIn = true, bool HasStateOut = true, bool StateFP32 = false, bool IsVarlen = true,
          bool OutputH = false>
inline void launch_fused_kda_ascend(const KdaAscendParams &params, KDA_KERNEL_GM const KdaChainJobDesc *jobs,
                                    uint32_t num_jobs, uint32_t job_offset = 0u)
{
    if (num_jobs == 0) return;
    const uint32_t max_cores = clamp_grid_cores_host(params.num_ai_cores);
    constexpr uint32_t qkgv_notalloc = 1u;

    if (!IsVarlen || params.N == 1) {
        const uint32_t t_seq_tiles =
            (!IsVarlen && params.t_seq_tiles > 0u)
                ? params.t_seq_tiles
                : ((params.N > 0) ? static_cast<uint32_t>(((params.T_total / params.N) + KDA_CHUNK - 1) / KDA_CHUNK)
                                  : 0u);
        if (job_offset == 0u && num_jobs > max_cores && t_seq_tiles >= 32u) {
            const uint32_t k_slices = select_fused_preemptive_slices(
                static_cast<int64_t>(num_jobs), static_cast<int64_t>(t_seq_tiles), static_cast<int32_t>(max_cores));
            if (k_slices > 1u) {
                const uint64_t carry_offset = KdaWorkspaceOffsets::meta_bytes(num_jobs);
                const uint64_t carry_bytes = KdaWorkspaceOffsets::align_up(
                    static_cast<uint64_t>(num_jobs) * KdaWorkspaceOffsets::STATE_CARRY_FP32_BYTES_PER_CHAIN);
                if (params.workspace_bytes == 0ull || carry_offset + carry_bytes <= params.workspace_bytes) {
                    const uint32_t slice_chunks = (t_seq_tiles + k_slices - 1u) / k_slices;
                    const uint32_t k_eff = (t_seq_tiles + slice_chunks - 1u) / slice_chunks;
                    const uint32_t total_slice_tasks = num_jobs * k_eff;
                    const uint32_t waves_per_launch = (num_jobs / max_cores > 0u) ? (num_jobs / max_cores) : 1u;
                    const uint32_t max_batch = waves_per_launch * max_cores;
                    for (uint32_t off = 0u; off < total_slice_tasks; off += max_batch) {
                        const uint32_t rem = total_slice_tasks - off;
                        const uint32_t active = (rem < max_batch) ? rem : max_batch;
                        const uint32_t grid_size = (active < max_cores) ? active : max_cores;
                        fused::FusedSliceArgs sargs{job_offset,   off,           active,      k_eff,
                                                    slice_chunks, qkgv_notalloc, carry_offset};
                        fused::launch_fused_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 1u, OutputH>(
                            grid_size, params, jobs, num_jobs, sargs);
                    }
                    return;
                }
            }
        }
    }

    const uint32_t sv = compute_sv_host(num_jobs, max_cores);
    const uint32_t total_tasks = num_jobs * sv;
    const uint32_t capped_jobs = (num_jobs < max_cores) ? num_jobs : max_cores;
    const uint32_t grid_size = (sv > 1u) ? total_tasks : capped_jobs;
    if (grid_size == 0) return;

    const fused::FusedSliceArgs single_slice{job_offset, 0u, grid_size, 1u, 0u, qkgv_notalloc, 0ull};
    switch (sv) {
        case 1u:
        default:
            fused::launch_fused_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 1u, OutputH>(grid_size, params, jobs,
                                                                                                num_jobs, single_slice);
            break;
        case 2u:
            fused::launch_fused_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 2u, OutputH>(grid_size, params, jobs,
                                                                                                num_jobs, single_slice);
            break;
        case 4u:
            fused::launch_fused_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 4u, OutputH>(grid_size, params, jobs,
                                                                                                num_jobs, single_slice);
            break;
        case 8u:
            fused::launch_fused_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 8u, OutputH>(grid_size, params, jobs,
                                                                                                num_jobs, single_slice);
            break;
    }
}

}  // namespace kda_ascend
