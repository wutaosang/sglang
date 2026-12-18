#pragma once

#include <cstdint>

#include "config.h"
#include "kda_v3_common.h"
#include "memory_plan.h"
#include "params.h"
#include "platform.h"
#include "vf_ops.h"

namespace kda_ascend {
namespace split {

inline constexpr uint32_t compute_sv(uint32_t num_chains, uint32_t max_cores = ASCEND_GRID_SHAPE)
{
    return compute_sv_host(num_chains, max_cores);
}

// LLC-Resident Windowed Ring-Buffer Descriptor (32B, passed by value to Stage 1 & Stage 2):
//   Enables arbitrary 128K / 150K / 1M+ context lengths with < 120 MB LLC-resident
//   workspace and exact 0-ULP lossless FP32 state carry across windows, as well as
//   sub-batch / tail-wave chain slicing (chain_offset .. chain_offset + active_chains).
struct SplitWindowArgs {
    uint32_t chain_offset;       // starting global chain index (0 normally, or full_chains in Hybrid)
    uint32_t active_chains;      // number of chains executed in this window launch
    uint32_t c_win_start;        // starting chunk index along sequence for this window
    uint32_t c_win_chunks;       // max chunks per chain in this window (0xFFFFFFFFu = all remaining)
    uint32_t win_stride_tiles;   // workspace tile stride per chain in this window (Fixed)
    uint32_t total_meta_chains;  // global N * H used to compute KdaWorkspaceOffsets::meta_bytes
    uint64_t carry_offset;       // byte offset in params.workspace to FP32 carry buffer (0 if 1 window)
};

template <bool IsVarlen>
__aicore__ inline KDA_DEV_GM uint8_t *chunk_ws_ptr(const KdaAscendParams &params, const SplitWindowArgs &win,
                                                   const KdaChainJobDesc &job, uint32_t c_local,
                                                   const VarlenJobCache<IsVarlen> &vcache)
{
    const uint64_t meta_bytes = KdaWorkspaceOffsets::meta_bytes(win.total_meta_chains);
    KDA_DEV_GM uint8_t *ws_tiles = params.workspace + meta_bytes;
    uint64_t ws_slot = 0ull;
    if constexpr (!IsVarlen) {
        (void)vcache;
        const uint32_t linear_chain = static_cast<uint32_t>(job.seq_idx) * static_cast<uint32_t>(params.H) +
                                      static_cast<uint32_t>(job.head_idx) - win.chain_offset;
        ws_slot = static_cast<uint64_t>(linear_chain) * static_cast<uint64_t>(win.win_stride_tiles) +
                  static_cast<uint64_t>(c_local);
    } else {
        if (vcache.active) {
            ws_slot = static_cast<uint64_t>(vcache.seq_tile_prefix[job.seq_idx]) +
                      static_cast<uint64_t>(job.head_idx) * static_cast<uint64_t>(vcache.win_tiles[job.seq_idx]) +
                      static_cast<uint64_t>(c_local);
        } else {
            const uint64_t seq_slot = (static_cast<uint64_t>(job.bos) / static_cast<uint64_t>(KDA_CHUNK)) +
                                      static_cast<uint64_t>(job.seq_idx);
            ws_slot = seq_slot * static_cast<uint64_t>(params.H) +
                      static_cast<uint64_t>(job.head_idx) * static_cast<uint64_t>(job.t_tiles) +
                      static_cast<uint64_t>(c_local);
        }
    }
    return ws_tiles + ws_slot * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK;
}

__aicore__ inline uint32_t chain_window_chunks(int32_t full_t_tiles, uint32_t c_win_start, uint32_t c_win_chunks)
{
    if (full_t_tiles <= 0) return 0u;
    const uint32_t utt = static_cast<uint32_t>(full_t_tiles);
    if (utt <= c_win_start) return 0u;
    const uint32_t rem = utt - c_win_start;
    return (rem < c_win_chunks) ? rem : c_win_chunks;
}

template <bool IsVarlen>
__aicore__ inline uint32_t count_total_k1_chunks(KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                                 const SplitWindowArgs &win, const KdaAscendParams &params,
                                                 const VarlenJobCache<IsVarlen> &vcache)
{
    if constexpr (!IsVarlen) {
        (void)chains;
        (void)params;
        (void)vcache;
        return win.active_chains * win.win_stride_tiles;
    } else {
        if (vcache.active) {
            return vcache.total_k1_chunks;
        }
        if (chains != nullptr) {
            uint32_t sum = 0u;
            for (uint32_t i = 0u; i < win.active_chains; ++i) {
                sum += chain_window_chunks(chains[win.chain_offset + i].t_tiles, win.c_win_start, win.c_win_chunks);
            }
            return sum;
        }
        uint32_t seq_tiles_sum = 0u;
        const bool cu_is_i32 = (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u;
        for (int32_t s = 0; s < params.N; ++s) {
            const int64_t len =
                read_cu_offset(params.cu_seqlens, s + 1, cu_is_i32) - read_cu_offset(params.cu_seqlens, s, cu_is_i32);
            if (len > 0) {
                const int32_t tt =
                    static_cast<int32_t>((len + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK));
                seq_tiles_sum += chain_window_chunks(tt, win.c_win_start, win.c_win_chunks);
            }
        }
        return seq_tiles_sum * static_cast<uint32_t>(params.H);
    }
}

template <bool IsVarlen>
struct K1ChunkCursor {
    uint32_t local_chain;
    uint32_t c_local;
    uint32_t cur_win_tiles;
    KdaChainJobDesc job;

    __aicore__ inline void seek(uint32_t global_idx, KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                const SplitWindowArgs &win, const KdaAscendParams &params,
                                const VarlenJobCache<IsVarlen> &vcache)
    {
        if constexpr (!IsVarlen) {
            (void)vcache;
            const uint32_t stride = win.win_stride_tiles;
            local_chain = (stride > 0u) ? (global_idx / stride) : win.active_chains;
            c_local = (stride > 0u) ? (global_idx % stride) : 0u;
            cur_win_tiles = stride;
            if (local_chain < win.active_chains) {
                job = get_chain_job(chains, win.chain_offset + local_chain, params.H, params.T_total, params.N, nullptr,
                                    params.t_seq, params.t_seq_tiles);
            }
        } else {
            if (vcache.active) {
                int32_t lo = 0, hi = vcache.n_seqs - 1, found = vcache.n_seqs;
                while (lo <= hi) {
                    const int32_t mid = (lo + hi) >> 1;
                    if (global_idx < vcache.seq_tile_prefix[mid + 1]) {
                        found = mid;
                        hi = mid - 1;
                    } else {
                        lo = mid + 1;
                    }
                }
                if (found < vcache.n_seqs) {
                    const uint32_t rem = global_idx - vcache.seq_tile_prefix[found];
                    const uint32_t wt = vcache.win_tiles[found];
                    const uint32_t h = (wt > 0u) ? (rem / wt) : 0u;
                    c_local = (wt > 0u) ? (rem % wt) : 0u;
                    cur_win_tiles = wt;
                    local_chain = static_cast<uint32_t>(found) * static_cast<uint32_t>(params.H) + h;
                    job = KdaChainJobDesc{vcache.bos[found], vcache.tiles[found], static_cast<uint16_t>(found),
                                          static_cast<uint16_t>(h)};
                } else {
                    local_chain = win.active_chains;
                    c_local = 0u;
                    cur_win_tiles = 0u;
                }
                return;
            }
            local_chain = 0u;
            uint32_t rem = global_idx;
            const bool cu_is_i32 = (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u;
            while (local_chain < win.active_chains) {
                KdaChainJobDesc cand =
                    get_chain_job(chains, win.chain_offset + local_chain, params.H, params.T_total, params.N,
                                  params.cu_seqlens, params.t_seq, params.t_seq_tiles, cu_is_i32);
                const uint32_t wt = chain_window_chunks(cand.t_tiles, win.c_win_start, win.c_win_chunks);
                if (rem < wt) {
                    job = cand;
                    c_local = rem;
                    cur_win_tiles = wt;
                    return;
                }
                rem -= wt;
                ++local_chain;
            }
            c_local = 0u;
            cur_win_tiles = 0u;
        }
    }

    __aicore__ inline void next(KDA_KERNEL_GM const KdaChainJobDesc *chains, const SplitWindowArgs &win,
                                const KdaAscendParams &params, const VarlenJobCache<IsVarlen> &vcache)
    {
        ++c_local;
        if (c_local < cur_win_tiles) {
            return;
        }
        c_local = 0u;
        ++local_chain;
        while (local_chain < win.active_chains) {
            if constexpr (!IsVarlen) {
                (void)vcache;
                KdaChainJobDesc cand = get_chain_job(chains, win.chain_offset + local_chain, params.H, params.T_total,
                                                     params.N, nullptr, params.t_seq, params.t_seq_tiles);
                if (win.win_stride_tiles > 0u && cand.t_tiles > 0) {
                    job = cand;
                    cur_win_tiles = win.win_stride_tiles;
                    return;
                }
            } else {
                KdaChainJobDesc cand =
                    vcache.get_linear(chains, win.chain_offset + local_chain, params.H, params.T_total, params.N,
                                      params.cu_seqlens, params.t_seq, params.t_seq_tiles);
                const uint32_t wt = vcache.active
                                        ? vcache.win_tiles[cand.seq_idx]
                                        : chain_window_chunks(cand.t_tiles, win.c_win_start, win.c_win_chunks);
                if (wt > 0u) {
                    job = cand;
                    cur_win_tiles = wt;
                    return;
                }
            }
            ++local_chain;
        }
    }
};

template <bool IsVarlen>
__aicore__ inline void stage1_aiv_prefetch(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                           const KdaChainJobDesc &job, uint32_t c_global, uint32_t T_seq,
                                           const VarlenJobCache<IsVarlen> &vcache, uint32_t sub, uint32_t slot,
                                           int32_t &cached_head_slot, float &cached_a_log_slot,
                                           asc_load_l2_cache_mode qkgv_mode)
{
    const uint32_t head = static_cast<uint32_t>(job.head_idx);
    const uint32_t seq_len = vcache.seq_len(job.seq_idx, T_seq, params.cu_seqlens);
    const uint32_t local_t0 = c_global * KDA_CHUNK;
    const uint32_t actual_len = (seq_len > local_t0) ? u_min(KDA_CHUNK, seq_len - local_t0) : 0u;
    const int64_t bos_t0 = job.bos + static_cast<int64_t>(local_t0);
    v3::aiv_load_chunk_inputs(ub, params, slot, bos_t0, head, actual_len, sub, qkgv_mode);
    if (((params.runtime_flags & KDA_FLAG_GATE_PREACTIVATED) == 0u) && static_cast<int32_t>(head) != cached_head_slot) {
        asc_copy_gm2ub_align(ub.dt_bias_ub[slot], unconst_gm(params.dt_bias + head * KDA_D + sub * KDA_D_HALF),
                             KDA_D_HALF * sizeof(float));
        cached_a_log_slot = params.A_log[head];
        cached_head_slot = static_cast<int32_t>(head);
    }
    kda_pipe_arrive<PIPE_MTE2, PIPE_V>(slot);
}

// =============================================================================
// Stage 1 Kernel: Contiguous per-core chunk partitions + Early Post-ws_peer
// Prefetch + PIPE_V||PIPE_MTE3 Overlapped inv16 + LLC Ring-Buffer Window.
// =============================================================================
template <bool IsVarlen>
__global__ __mix__(1, 2) void flash_kda_split_stage1_kernel(const KdaAscendParams params,
                                                            KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                                            const SplitWindowArgs win, uint32_t grid_dim)
{
    AscendC::InitSocState();

    const uint32_t blk = get_block_idx();
    if (blk >= grid_dim) return;

    VarlenJobCache<IsVarlen> vcache;
    vcache.init(chains, params.N, params.H, params.cu_seqlens, win.c_win_start, win.c_win_chunks,
                (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u);

    const uint32_t T_seq = (!IsVarlen && params.t_seq > 0u)
                               ? params.t_seq
                               : ((params.N > 0) ? static_cast<uint32_t>(params.T_total / params.N) : 0u);
    const uint32_t total_k1 = count_total_k1_chunks<IsVarlen>(chains, win, params, vcache);
    const uint32_t base_q = total_k1 / grid_dim;
    const uint32_t rem_q = total_k1 % grid_dim;
    const uint32_t k_begin = blk * base_q + ((blk < rem_q) ? blk : rem_q);
    const uint32_t k_count = base_q + ((blk < rem_q) ? 1u : 0u);
    if (k_count == 0u) {
        kda_sync_all();
        return;
    }

    const float output_scale = params.scale;
    // Whenever total_k1 <= 3200 (covers B1/B2@8K, B4@4K = 3,072 tiles <= 256 MB LLC
    // AND all LLC-Windowed 128K/150K/1M launches <= 1,600 tiles = 113 MB!),
    // allocate Stage 1 outputs directly in 256 MB LLC via NORMAL_FIRST_VICTIM!
    const asc_store_l2_cache_mode ws_store_mode =
        (total_k1 <= 3200u) ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_store_l2_cache_mode::NOTALLOC_CLEAN;

    if ASC_IS_AIC {
        kda_icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
        K1ChunkCursor<IsVarlen> cur_it{};
        cur_it.seek(k_begin, chains, win, params, vcache);
        for (uint32_t i = 0u; i < k_count; ++i) {
            const uint32_t pre_slot = i & 1u;
            KDA_DEV_GM uint8_t *tp = chunk_ws_ptr<IsVarlen>(params, win, cur_it.job, cur_it.c_local, vcache);
            KDA_DEV_GM bf16 *ws_uinit =
                reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_UINIT_OFFSET);
            KDA_DEV_GM bf16 *ws_negw =
                reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_NEGW_OFFSET);
            v3::aic_precompute_chunk<true>(pre_slot, 0u, 0u, nullptr, ws_uinit, ws_negw, ws_store_mode);
            if (i + 1u < k_count) {
                cur_it.next(chains, win, params, vcache);
            }
        }
        kda_sync_all();
        return;
    }

    if ASC_IS_AIV {
        kda_icache_preload<16u>();
        const uint32_t sub = get_subblockid();
        __ubuf__ UnifiedBufferMemoryPlan &ub = *ub_offset_ptr<UnifiedBufferMemoryPlan>(0);

        // Stream Q/K/G/V via NOTALLOC_KEEP when total_k1 >= 3072 or inside multi-window Split
        // so input streaming NEVER evicts LLC-resident ws_tiles!
        const bool large_problem_io = (total_k1 >= 3072u) || (win.carry_offset != 0ull);
        const asc_load_l2_cache_mode qkgv_mode =
            large_problem_io ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;

        int32_t cached_head0 = -1, cached_head1 = -1;
        float cached_a_log0 = 0.0f, cached_a_log1 = 0.0f;
        bool ev1_pending = false, ev2_pending = false, ev3_pending = false;

        K1ChunkCursor<IsVarlen> cur_it{};
        cur_it.seek(k_begin, chains, win, params, vcache);
        stage1_aiv_prefetch<IsVarlen>(ub, params, cur_it.job, win.c_win_start + cur_it.c_local, T_seq, vcache, sub, 0u,
                                      cached_head0, cached_a_log0, qkgv_mode);
        v3::aiv_init_pre_l1_zeros_async(ub, sub, ev1_pending);

        for (uint32_t i = 0u; i < k_count; ++i) {
            const uint32_t cur = i & 1u;
            const uint32_t nxt = (i + 1u) & 1u;
            const KdaChainJobDesc job = cur_it.job;
            const uint32_t c_local = cur_it.c_local;
            const uint32_t c_global = win.c_win_start + c_local;
            const uint32_t head = static_cast<uint32_t>(job.head_idx);
            const uint32_t seq_len = vcache.seq_len(job.seq_idx, T_seq, params.cu_seqlens);
            const uint32_t local_t0 = c_global * KDA_CHUNK;
            const uint32_t actual_len = (seq_len > local_t0) ? u_min(KDA_CHUNK, seq_len - local_t0) : 0u;
            const int64_t bos_t0 = job.bos + static_cast<int64_t>(local_t0);
            const float a_log = (cur == 0u) ? cached_a_log0 : cached_a_log1;

            KDA_DEV_GM uint8_t *tp = chunk_ws_ptr<IsVarlen>(params, win, job, c_local, vcache);
            KDA_DEV_GM bf16 *ws_aqk = reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_AQK_OFFSET);
            KDA_DEV_GM bf16 *ws_qdec =
                reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_QDEC_OFFSET);
            KDA_DEV_GM bf16 *ws_krest =
                reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_KREST_OFFSET);
            KDA_DEV_GM float *ws_gt = reinterpret_cast<KDA_DEV_GM float *>(tp + KdaWorkspaceOffsets::TILE_K1_GT_OFFSET);

            kda_pipe_wait<PIPE_MTE2, PIPE_V>(cur);

            v3::aiv_k1_phase_a_l2norm_gate(ub, params, blk, cur, cur, bos_t0, head, actual_len, a_log, sub, ws_gt,
                                           ws_store_mode);

            if (i + 1u < k_count) {
                cur_it.next(chains, win, params, vcache);
                if (i >= 1u) {
                    kda_pipe_wait<PIPE_V, PIPE_MTE2>(nxt);
                }
                if (nxt == 0u) {
                    stage1_aiv_prefetch<IsVarlen>(ub, params, cur_it.job, win.c_win_start + cur_it.c_local, T_seq,
                                                  vcache, sub, 0u, cached_head0, cached_a_log0, qkgv_mode);
                } else {
                    stage1_aiv_prefetch<IsVarlen>(ub, params, cur_it.job, win.c_win_start + cur_it.c_local, T_seq,
                                                  vcache, sub, 1u, cached_head1, cached_a_log1, qkgv_mode);
                }
            }

            const bool skip_l2norm = (params.runtime_flags & KDA_FLAG_SKIP_QK_L2NORM) != 0u;
            if (!skip_l2norm) {
                kda_pipe_wait<PIPE_MTE2, PIPE_V>(3u);
            }
            v3::aiv_push_gram_l1_async(ub, cur, cur, actual_len, output_scale, sub, (i >= 2u), ev1_pending,
                                       skip_l2norm);

            v3::aiv_k1_phase_b(ub, cur, cur, actual_len, output_scale, sub, (i + 2u < k_count), ev1_pending,
                               ev2_pending, ev3_pending, ws_aqk, ws_qdec, ws_krest, ws_store_mode);
        }

        v3::wait_mte3_v_if(ev1_pending, 1u);
        v3::wait_mte3_v_if(ev2_pending, 2u);
        v3::wait_mte3_v_if(ev3_pending, 3u);
        AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + 0u);
        if (k_count >= 2u) {
            AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(CrossCoreFlags::AIC_PRE_L1_DONE + 1u);
        }
        kda_sync_all();
    }
}

// =============================================================================
// Stage 2 (K2) All-AIC V_new + Hybrid Tail-Wave V-Slicing + Overlapped MTE1/FixPipe
// + 0-ULP FP32 Window State Carry
// =============================================================================
inline constexpr uint64_t S2_L1_U_SLOT0_OFF = offsetof(L1MemoryPlan, pre) + 0ull;
inline constexpr uint64_t S2_L1_U_SLOT1_OFF = offsetof(L1MemoryPlan, pre) + 16384ull;
inline constexpr uint64_t S2_L1_EYE_V_OFF = offsetof(L1MemoryPlan, pre) + 32768ull;
inline constexpr uint32_t S2_L1_EYE_FRACTAL_BYTES = FRACTAL_ELEMS * sizeof(bf16);  // 512 B
static_assert(KDA_CHUNK * FRACTAL_W * sizeof(bf16) <= 16384u);

static __simd_vf__ void s2_make_zero_and_eye16_vf(__ubuf__ bf16 *dst, uint32_t v_frac)
{
    vector_bool m64 = vf::mask_b32(64);
    vector_bool m16 = vf::mask_b16_all();
    vector_float zero_v, one_v;
    asc_duplicate_scalar(zero_v, 0.0f);
    asc_duplicate_scalar(one_v, 1.0f);
    vector_int32_t lane, mask15_v, col16, row4;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask15_v, 15);
    col16 = asc_and(lane, mask15_v, m64);
    asc_shiftright_scalar((vector_uint32_t &)row4, (vector_uint32_t &)lane, 4, m64);

    vector_bf16 zb;
    vf::pack_bf16_128(zb, zero_v, zero_v);
    const uint32_t strip_elems = v_frac * FRACTAL_ELEMS;
    for (uint32_t off = 0u; off < strip_elems; off += NUM_BF16_IN_VEC) {
        asc_storealign(dst + off, zb, m16);
    }

    __ubuf__ bf16 *eye16 = dst + 2048u;
    for (uint32_t k = 0u; k < 4u; k += 2u) {
        vector_int32_t r0, r1;
        vf::add_int_scalar(r0, row4, static_cast<int32_t>(4u * k), m64);
        vf::add_int_scalar(r1, row4, static_cast<int32_t>(4u * (k + 1u)), m64);
        vector_float v0 = asc_select(one_v, zero_v, asc_eq(col16, r0, m64));
        vector_float v1 = asc_select(one_v, zero_v, asc_eq(col16, r1, m64));
        vector_bf16 p;
        vf::pack_bf16_128(p, v0, v1);
        asc_storealign(eye16 + k * (FRACTAL_ELEMS / 4u), p, m16);
    }
    asc_mem_bar(VST_VLD);
}

__aicore__ inline void stage2_aiv_init_eye_async(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t v_frac,
                                                 bool &ev1_pending)
{
    v3::wait_mte3_v_if(ev1_pending, 1u);
    s2_make_zero_and_eye16_vf(ub.pack_nz_stage, v_frac);
    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
    const uint32_t strip_bytes = v_frac * S2_L1_EYE_FRACTAL_BYTES;
    for (uint32_t b = 0u; b < v_frac; ++b) {
        asc_copy_ub2l1(l1_offset_ptr<bf16>(S2_L1_EYE_V_OFF + static_cast<uint64_t>(b) * strip_bytes), ub.pack_nz_stage,
                       strip_bytes);
        asc_copy_ub2l1(
            l1_offset_ptr<bf16>(S2_L1_EYE_V_OFF + static_cast<uint64_t>(b * (v_frac + 1u)) * S2_L1_EYE_FRACTAL_BYTES),
            ub.pack_nz_stage + 2048u, S2_L1_EYE_FRACTAL_BYTES);
    }
    v3::arrive_mte3_v(ev1_pending, 1u);
}

template <bool IsVarlen>
__aicore__ inline void stage2_aic_prefetch(const KdaAscendParams &params, const SplitWindowArgs &win,
                                           const KdaChainJobDesc &job, uint32_t c_local,
                                           const VarlenJobCache<IsVarlen> &vcache, uint32_t v_frac_start,
                                           uint32_t v_frac, uint32_t slot, asc_load_l2_cache_mode bundle_load_mode,
                                           asc_load_l2_cache_mode u_load_mode)
{
    KDA_DEV_GM uint8_t *tp = chunk_ws_ptr<IsVarlen>(params, win, job, c_local, vcache);
    const uint64_t l1_off = offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(slot) * sizeof(L1RecurrenceSlot);
    asc_copy_gm2l1_align(l1_offset_ptr<bf16>(l1_off), reinterpret_cast<KDA_DEV_GM bf16 *>(tp), 1u,
                         static_cast<uint32_t>(KdaWorkspaceOffsets::TILE_K1_AIC_BUNDLE_BYTES), 0u, 0u, false,
                         bundle_load_mode, 0u, 0u);

    KDA_DEV_GM bf16 *ws_u = reinterpret_cast<KDA_DEV_GM bf16 *>(tp + KdaWorkspaceOffsets::TILE_K1_UINIT_OFFSET) +
                            static_cast<uint64_t>(v_frac_start) * (KDA_CHUNK * FRACTAL_W);
    const uint64_t u_slot_off = (slot == 0u) ? S2_L1_U_SLOT0_OFF : S2_L1_U_SLOT1_OFF;
    const uint32_t u_slice_bytes = v_frac * KDA_CHUNK * FRACTAL_W * sizeof(bf16);
    asc_copy_gm2l1_align(l1_offset_ptr<bf16>(u_slot_off), ws_u, 1u, u_slice_bytes, 0u, 0u, false, u_load_mode, 0u, 0u);
    kda_pipe_arrive<PIPE_MTE2, PIPE_MTE1>(slot);
}

template <bool IsVarlen>
__aicore__ inline void stage2_aiv_prefetch(__ubuf__ UnifiedBufferMemoryPlan &ub, const KdaAscendParams &params,
                                           const SplitWindowArgs &win, const KdaChainJobDesc &job, uint32_t c_local,
                                           const VarlenJobCache<IsVarlen> &vcache, uint32_t sub, uint32_t slot)
{
    KDA_DEV_GM uint8_t *tp = chunk_ws_ptr<IsVarlen>(params, win, job, c_local, vcache);
    KDA_DEV_GM float *ws_gt = reinterpret_cast<KDA_DEV_GM float *>(tp + KdaWorkspaceOffsets::TILE_K1_GT_OFFSET) +
                              static_cast<uint64_t>(sub) * KDA_D_HALF;
    asc_copy_gm2ub_align(ub.g_total_exp[slot], ws_gt, KDA_D_HALF * sizeof(float));
    kda_pipe_arrive<PIPE_MTE2, PIPE_V>(slot);
}

__aicore__ inline void
stage2_aic_recurrence_chunk(uint32_t l1_slot_idx, uint32_t v_slice, uint32_t eye_stride_frac, uint32_t actual_len,
                            KDA_DEV_GM bf16 *out_gm_ptr, uint32_t out_row_stride, bool load_eye,
                            asc_store_l2_cache_mode out_store_mode = asc_store_l2_cache_mode::NOTALLOC_CLEAN)
{
    const uint32_t v_fractals = v_slice / FRACTAL_W;
    __ca__ bf16 *l0a0 = l0a_offset_ptr<bf16>(0);
    __ca__ bf16 *l0a1 = l0a_offset_ptr<bf16>(L0MemoryOffsets::L0A_PING_BYTES);
    __cb__ bf16 *l0b0 = l0b_offset_ptr<bf16>(0);
    __cb__ bf16 *l0b1 = l0b_offset_ptr<bf16>(L0MemoryOffsets::L0B_PING_BYTES);
    __cc__ float *l0c_vnew = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_NEGWS_OFFSET);
    __cc__ float *l0c_o = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_O_OFFSET);
    __cc__ float *l0c_dst = l0c_offset_ptr<float>(L0MemoryOffsets::L0C_DST_OFFSET);

    const uint64_t slot_base =
        offsetof(L1MemoryPlan, slots) + static_cast<uint64_t>(l1_slot_idx) * sizeof(L1RecurrenceSlot);
    __cbuf__ bf16 *l1_aqk = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, a_qk));
    __cbuf__ bf16 *l1_qdec = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, q_dec));
    __cbuf__ bf16 *l1_krest = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, k_res_t));
    __cbuf__ bf16 *l1_negw = l1_offset_ptr<bf16>(slot_base + offsetof(L1RecurrenceSlot, neg_w));
    __cbuf__ bf16 *l1_st = l1_offset_ptr<bf16>(offsetof(L1MemoryPlan, s_t));
    __cbuf__ bf16 *l1_vnew = l1_offset_ptr<bf16>(offsetof(L1MemoryPlan, v_new));
    __cbuf__ bf16 *l1_upre = l1_offset_ptr<bf16>((l1_slot_idx == 0u) ? S2_L1_U_SLOT0_OFF : S2_L1_U_SLOT1_OFF);
    __cbuf__ bf16 *l1_eye = l1_offset_ptr<bf16>(S2_L1_EYE_V_OFF);

    if (load_eye) {
        cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_STATE_READY);
    }

    asc_copy_l12l0a(l0a0, l1_upre, 0u, 0u, 4u, v_fractals, 4u, 4u);
    asc_copy_l12l0a(l0a1, l1_negw, 0u, 0u, 4u, 8u, 4u, 4u);
    if (load_eye) {
        asc_copy_l12l0b_transpose(l0b0, l1_eye, 0u, 0u, v_fractals, v_fractals, eye_stride_frac, v_fractals);
    }
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);
    asc_mmad(l0c_vnew, l0a0, l0b0, KDA_CHUNK, v_slice, v_slice, 0u, true, false, true);

    if (!load_eye) {
        cross_core_wait_flag_2aiv<PIPE_MTE1>(CrossCoreFlags::AIV_STATE_READY);
    }
    asc_copy_l12l0b_transpose(l0b1, l1_st, 0u, 0u, 8u, v_fractals, 8u, v_fractals);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);

    asc_mmad(l0c_vnew, l0a1, l0b1, KDA_CHUNK, KDA_D, v_slice, 0u, true, false, false);
    asc_copy_l12l0a(l0a0, l1_qdec, 0u, 0u, 4u, 8u, 4u, 4u);
    kda_pipe_sync<PIPE_M, PIPE_FIX>(0);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    // Overlap FixPipe(V_new -> L1) w/ Q_dec@S_T AND MTE1(A_qk + K_res^T -> L0A)!
    asc_copy_l0c2l1(l1_vnew, l0c_vnew, static_cast<uint16_t>(v_slice), KDA_CHUNK, KDA_CHUNK * FRACTAL_W, KDA_CHUNK,
                    asc_unit_flag_mode::DISABLE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, false, false,
                    false);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);
    asc_mmad(l0c_o, l0a0, l0b1, KDA_CHUNK, KDA_D, v_slice, 0u, true, false, true);
    kda_pipe_sync<PIPE_M, PIPE_MTE1>(0);
    asc_copy_l12l0a(l0a0, l1_aqk, 0u, 0u, 4u, 4u, 4u, 4u);
    asc_copy_l12l0a_transpose(l0a1, l1_krest, 0u, 0u, 4u, 8u, 4, 8u);
    kda_pipe_sync<PIPE_FIX, PIPE_MTE1>(0);
    kda_pipe_sync<PIPE_FIX, PIPE_M>(0);

    asc_copy_l12l0b_transpose(l0b1, l1_vnew, 0u, 0u, 4u, v_fractals, 4u, v_fractals);
    kda_pipe_sync<PIPE_MTE1, PIPE_M>(0);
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

template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, uint32_t S_V, bool OutputH = false>
__global__ __mix__(1, 2) void flash_kda_split_stage2_kernel(const KdaAscendParams params,
                                                            KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                                            const SplitWindowArgs win, uint32_t grid_dim)
{
    AscendC::InitSocState();

    const uint32_t blk = get_block_idx();
    if (blk >= grid_dim) return;

    constexpr uint32_t BASE_V_SLICE = KDA_D / S_V;
    constexpr uint32_t BASE_V_FRAC = BASE_V_SLICE / FRACTAL_W;
    static_assert(BASE_V_SLICE >= FRACTAL_W && (BASE_V_SLICE % FRACTAL_W) == 0);
    static_assert(BASE_V_SLICE * BASE_V_SLICE * sizeof(bf16) <= L0MemoryOffsets::L0B_PING_BYTES);
    static_assert(BASE_V_FRAC * KDA_CHUNK * FRACTAL_W * sizeof(bf16) <= 16384u);

    const uint32_t num_chains = win.active_chains;
    constexpr bool CAN_SPLIT_HYBRID = (!IsVarlen) && (S_V == 1u) && (KDA_OPT_SPLIT_TAIL_SV != 0);
    const bool use_hybrid_tail = CAN_SPLIT_HYBRID && (num_chains > grid_dim);
    const uint32_t full_waves = use_hybrid_tail ? (num_chains / grid_dim) : 0u;
    const uint32_t full_chains = full_waves * grid_dim;
    const uint32_t rem_chains = use_hybrid_tail ? (num_chains - full_chains) : 0u;
    const uint32_t tail_sv = (rem_chains > 0u) ? compute_sv_dev(rem_chains, grid_dim) : 1u;

    const uint32_t total_tasks = num_chains * S_V;
    if (!use_hybrid_tail && blk >= total_tasks) return;

    VarlenJobCache<IsVarlen> vcache;
    vcache.init(chains, params.N, params.H, params.cu_seqlens, win.c_win_start, win.c_win_chunks,
                (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u);
    vcache.init_core_schedule(blk, grid_dim, static_cast<uint32_t>(params.H), S_V, total_tasks);
    const uint32_t n_iters =
        use_hybrid_tail ? (full_waves + ((rem_chains > 0u) ? 1u : 0u)) : vcache.num_core_iters(total_tasks, grid_dim);

    const uint32_t T_seq = (!IsVarlen && params.t_seq > 0u)
                               ? params.t_seq
                               : ((params.N > 0) ? static_cast<uint32_t>(params.T_total / params.N) : 0u);

    if ASC_IS_AIC {
        kda_icache_preload<8u>();
        asc_set_l0c_copy_nz_para(1u, 0u, 0u);
        const asc_store_l2_cache_mode out_store_mode = ((params.runtime_flags & KDA_FLAG_OUT_L2_NORMAL) != 0u)
                                                           ? asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
                                                           : asc_store_l2_cache_mode::NOTALLOC_CLEAN;
        const uint32_t total_k1 = count_total_k1_chunks<IsVarlen>(chains, win, params, vcache);

        bool first_chain = true;
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t chain_idx = 0u;
            uint32_t cur_sv = S_V;
            uint32_t v_slice = BASE_V_SLICE;
            uint32_t v_start = 0u;

            if constexpr (CAN_SPLIT_HYBRID) {
                if (use_hybrid_tail) {
                    if (iter < full_waves) {
                        chain_idx = iter * grid_dim + blk;
                        cur_sv = 1u;
                        v_slice = KDA_D;
                        v_start = 0u;
                    } else {
                        if (blk >= rem_chains * tail_sv) continue;
                        chain_idx = full_chains + (blk / tail_sv);
                        cur_sv = tail_sv;
                        v_slice = KDA_D / tail_sv;
                        v_start = (blk % tail_sv) * v_slice;
                    }
                } else {
                    const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                    if (task_idx >= total_tasks) continue;
                    chain_idx = task_idx / S_V;
                    cur_sv = S_V;
                    v_slice = BASE_V_SLICE;
                    v_start = (task_idx % S_V) * BASE_V_SLICE;
                }
            } else {
                const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                if (task_idx >= total_tasks) continue;
                chain_idx = task_idx / S_V;
                cur_sv = S_V;
                v_slice = BASE_V_SLICE;
                v_start = (task_idx % S_V) * BASE_V_SLICE;
            }

            const uint32_t v_frac = v_slice / FRACTAL_W;
            const uint32_t v_frac_start = v_start / FRACTAL_W;
            const asc_load_l2_cache_mode bundle_load_mode = ((cur_sv == 1u) && (total_k1 > 3200u))
                                                                ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                                                : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            const asc_load_l2_cache_mode u_load_mode =
                (total_k1 > 3200u) ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;

            const KdaChainJobDesc job = vcache.get_lpt(chains, win.chain_offset + chain_idx, params.H, params.T_total,
                                                       params.N, params.cu_seqlens, T_seq, params.t_seq_tiles);
            const uint32_t win_t_chunks = chain_window_chunks(job.t_tiles, win.c_win_start, win.c_win_chunks);
            if (win_t_chunks == 0u) continue;
            if (!first_chain) {
                kda_pipe_sync<PIPE_MTE1, PIPE_MTE2>(0);
                kda_pipe_sync<PIPE_MTE1, PIPE_MTE2>(1);
            }
            first_chain = false;
            const uint32_t seq_len = vcache.seq_len(job.seq_idx, T_seq, params.cu_seqlens);
            const uint32_t head = static_cast<uint32_t>(job.head_idx);

            stage2_aic_prefetch<IsVarlen>(params, win, job, 0u, vcache, v_frac_start, v_frac, 0u, bundle_load_mode,
                                          u_load_mode);

            for (uint32_t c_local = 0; c_local < win_t_chunks; ++c_local) {
                const uint32_t cur = c_local & 1u;
                const uint32_t nxt = (c_local + 1u) & 1u;
                if (c_local + 1u < win_t_chunks) {
                    if (c_local >= 1u) {
                        kda_pipe_wait<PIPE_MTE1, PIPE_MTE2>(nxt);
                    }
                    stage2_aic_prefetch<IsVarlen>(params, win, job, c_local + 1u, vcache, v_frac_start, v_frac, nxt,
                                                  bundle_load_mode, u_load_mode);
                }

                kda_pipe_wait<PIPE_MTE2, PIPE_MTE1>(cur);

                const uint32_t c_global = win.c_win_start + c_local;
                const uint32_t local_t0 = c_global * KDA_CHUNK;
                const uint32_t actual_len = (seq_len > local_t0) ? u_min(KDA_CHUNK, seq_len - local_t0) : 0u;
                const int64_t bos_t0 = job.bos + static_cast<int64_t>(local_t0);
                KDA_DEV_GM bf16 *out_ptr =
                    params.out + (bos_t0 * static_cast<int64_t>(params.H) + static_cast<int64_t>(head)) * KDA_D +
                    static_cast<int64_t>(v_start);

                stage2_aic_recurrence_chunk(cur, v_slice, BASE_V_FRAC, actual_len, out_ptr,
                                            static_cast<uint32_t>(params.H) * KDA_D, (c_local == 0u), out_store_mode);

                if (c_local + 2u < win_t_chunks) {
                    kda_pipe_arrive<PIPE_MTE1, PIPE_MTE2>(cur);
                }
            }
        }
        kda_sync_all();
        return;
    }

    if ASC_IS_AIV {
        kda_icache_preload<16u>();
        const uint32_t sub = get_subblockid();
        __ubuf__ UnifiedBufferMemoryPlan &ub = *ub_offset_ptr<UnifiedBufferMemoryPlan>(0);
        KDA_DEV_GM float *carry_gm_base = reinterpret_cast<KDA_DEV_GM float *>(params.workspace + win.carry_offset);

        // In Split Stage 2, ub.q_in..v_in (64 KB) are completely unused by both AIC and AIV,
        // providing two 32 KB ping-pong staging buffers for zero-stall overlapped output_h DMA.
        static_assert(offsetof(UnifiedBufferMemoryPlan, g_in) - offsetof(UnifiedBufferMemoryPlan, q_in) == 32768u);
        static_assert(sizeof(UnifiedBufferMemoryPlan::q_in) + sizeof(UnifiedBufferMemoryPlan::k_in) == 32768u);
        static_assert(sizeof(UnifiedBufferMemoryPlan::g_in) + sizeof(UnifiedBufferMemoryPlan::v_in) == 32768u);
        __ubuf__ float *h_stage0 = reinterpret_cast<__ubuf__ float *>(ub.q_in);
        __ubuf__ float *h_stage1 = reinterpret_cast<__ubuf__ float *>(ub.g_in);
        const uint32_t fixed_t_seq_tiles =
            (!IsVarlen && params.t_seq_tiles > 0u) ? params.t_seq_tiles : ((T_seq + KDA_CHUNK - 1u) / KDA_CHUNK);

        bool first_chain = true;
        bool eye_ready = false;
        bool store_pending = false;
        bool h_pending[2] = {false, false};
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t chain_idx = 0u;
            uint32_t v_slice = BASE_V_SLICE;
            uint32_t v_start = 0u;

            if constexpr (CAN_SPLIT_HYBRID) {
                if (use_hybrid_tail) {
                    if (iter < full_waves) {
                        chain_idx = iter * grid_dim + blk;
                        v_slice = KDA_D;
                        v_start = 0u;
                    } else {
                        if (blk >= rem_chains * tail_sv) continue;
                        chain_idx = full_chains + (blk / tail_sv);
                        v_slice = KDA_D / tail_sv;
                        v_start = (blk % tail_sv) * v_slice;
                    }
                } else {
                    const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                    if (task_idx >= total_tasks) continue;
                    chain_idx = task_idx / S_V;
                    v_slice = BASE_V_SLICE;
                    v_start = (task_idx % S_V) * BASE_V_SLICE;
                }
            } else {
                const uint32_t task_idx = vcache.core_task_idx(iter, blk, grid_dim);
                if (task_idx >= total_tasks) continue;
                chain_idx = task_idx / S_V;
                v_slice = BASE_V_SLICE;
                v_start = (task_idx % S_V) * BASE_V_SLICE;
            }
            const uint32_t v_frac = v_slice / FRACTAL_W;

            const KdaChainJobDesc job = vcache.get_lpt(chains, win.chain_offset + chain_idx, params.H, params.T_total,
                                                       params.N, params.cu_seqlens, T_seq, params.t_seq_tiles);
            const uint32_t win_t_chunks = chain_window_chunks(job.t_tiles, win.c_win_start, win.c_win_chunks);
            const uint32_t seq_idx = static_cast<uint32_t>(job.seq_idx);
            const uint32_t head = static_cast<uint32_t>(job.head_idx);

            if (win_t_chunks == 0u) {
                if (win.c_win_start == 0u && job.t_tiles <= 0) {
                    if constexpr (HasStateOut || OutputH) {
                        if (!first_chain) {
                            kda_pipe_sync<PIPE_V, PIPE_MTE2>(0);
                            kda_pipe_sync<PIPE_V, PIPE_MTE2>(1);
                            kda_pipe_sync<PIPE_V, PIPE_MTE2>(2);
                        }
                        first_chain = false;
                        v3::aiv_empty_seq_state_passthrough<HasStateIn, HasStateOut, StateFP32, OutputH>(
                            ub, params, seq_idx, head, v_start, v_slice, sub, store_pending);
                    }
                }
                continue;
            }

            if (!first_chain) {
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(0);
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(1);
                kda_pipe_sync<PIPE_V, PIPE_MTE2>(2);
            }
            first_chain = false;

            const uint32_t linear_local_chain = seq_idx * static_cast<uint32_t>(params.H) + head - win.chain_offset;
            const bool use_carry_in = (win.c_win_start > 0u);
            const bool chain_continues = (win.c_win_start + win_t_chunks < static_cast<uint32_t>(job.t_tiles));

            bool load_init_state = true;
            if (use_carry_in) {
                v3::aiv_carry_state_issue_load_fp32(ub, carry_gm_base, linear_local_chain, v_start, v_slice, sub);
            } else {
                const v3::ChainStateInfo st_in = v3::resolve_chain_state_info(params, seq_idx);
                load_init_state = st_in.load_init;
                v3::aiv_state_issue_load<HasStateIn, StateFP32>(ub, params, st_in.slot, st_in.load_init, head, v_start,
                                                                v_slice, sub);
            }
            stage2_aiv_prefetch<IsVarlen>(ub, params, win, job, 0u, vcache, sub, 0u);

            bool ev1_pending = false;
            if (!eye_ready) {
                if (sub == 0u) {
                    stage2_aiv_init_eye_async(ub, BASE_V_FRAC, ev1_pending);
                }
                eye_ready = true;
            }

            if (use_carry_in) {
                v3::aiv_carry_state_finish_init_fp32(ub, v_slice, sub, true, ev1_pending);
            } else {
                v3::aiv_state_finish_init<HasStateIn, StateFP32>(ub, v_slice, sub, true, ev1_pending, 1u, 0u,
                                                                 load_init_state);
            }
            v3::wait_mte3_v_if(store_pending, 0u);

            int64_t seq_chunk_base = 0;
            int32_t track_c = -1;
            if constexpr (OutputH) {
                if (params.output_h != nullptr) {
                    seq_chunk_base = resolve_seq_chunk_base(params, vcache, seq_idx, fixed_t_seq_tiles);
                }
                track_c = resolve_track_chunk_idx(params, seq_idx);
                if (params.output_h != nullptr || static_cast<int32_t>(win.c_win_start) == track_c) {
                    v3::aiv_emit_chunk_state_async(ub, h_stage0, params, seq_chunk_base, track_c, seq_idx, head,
                                                   win.c_win_start, v_start, v_slice, sub, h_pending[0], 2u);
                }
            }

            for (uint32_t c_local = 0; c_local < win_t_chunks; ++c_local) {
                const uint32_t cur = c_local & 1u;
                const uint32_t nxt = (c_local + 1u) & 1u;
                if (c_local + 1u < win_t_chunks) {
                    if (c_local >= 1u) {
                        kda_pipe_wait<PIPE_V, PIPE_MTE2>(nxt);
                    }
                    stage2_aiv_prefetch<IsVarlen>(ub, params, win, job, c_local + 1u, vcache, sub, nxt);
                }

                kda_pipe_wait<PIPE_MTE2, PIPE_V>(cur);

                AscendC::CrossCoreWaitFlag<4, PIPE_V>(CrossCoreFlags::AIC_DST_READY);
                v3::wait_mte3_v_if(ev1_pending, 1u);
                k2_state_update_st_nz_vf(ub, cur, v_slice);
                if (c_local + 1u < win_t_chunks) {
                    kda_pipe_sync<PIPE_V, PIPE_MTE3>(0);
                    asc_copy_ub2l1(
                        l1_offset_ptr<bf16>(offsetof(L1MemoryPlan, s_t) +
                                            static_cast<uint64_t>(sub) * (KDA_D_HALF * FRACTAL_W * sizeof(bf16))),
                        ub.h_bf16, v_frac, (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u, 0u,
                        (KDA_D_HALF * FRACTAL_W * sizeof(bf16)) / 32u);
                    AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CrossCoreFlags::AIV_STATE_READY);
                    v3::arrive_mte3_v(ev1_pending, 1u);
                    if constexpr (OutputH) {
                        const uint32_t c_nxt_global = win.c_win_start + c_local + 1u;
                        if (params.output_h != nullptr || static_cast<int32_t>(c_nxt_global) == track_c) {
                            const uint32_t hs = (c_local + 1u) & 1u;
                            __ubuf__ float *sbuf = (hs == 0u) ? h_stage0 : h_stage1;
                            v3::aiv_emit_chunk_state_async(ub, sbuf, params, seq_chunk_base, track_c, seq_idx, head,
                                                           c_nxt_global, v_start, v_slice, sub, h_pending[hs], 2u + hs);
                        }
                    }
                }

                if (c_local + 2u < win_t_chunks) {
                    kda_pipe_arrive<PIPE_V, PIPE_MTE2>(cur);
                }
            }

            v3::wait_mte3_v_if(ev1_pending, 1u);
            if (chain_continues) {
                v3::aiv_carry_state_store_fp32_async<OutputH>(ub, carry_gm_base, linear_local_chain, v_start, v_slice,
                                                              sub, store_pending);
            } else if constexpr (HasStateOut) {
                const bool emit_track_end = OutputH && (static_cast<int32_t>(job.t_tiles) == track_c);
                v3::aiv_state_store_async<HasStateOut, StateFP32, OutputH>(
                    ub, params, v3::resolve_state_out_slot(params, seq_idx), head, v_start, v_slice, sub, store_pending,
                    seq_idx, emit_track_end);
            }
        }
        v3::wait_mte3_v_if(store_pending, 0u);
        if constexpr (OutputH) {
            v3::wait_mte3_v_if(h_pending[0], 2u);
            v3::wait_mte3_v_if(h_pending[1], 3u);
        }
        kda_sync_all();
    }
}

template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, uint32_t S_V, bool OutputH = false>
inline void launch_split_stage2_impl(uint32_t grid_size, const KdaAscendParams &params,
                                     KDA_KERNEL_GM const KdaChainJobDesc *chains, const SplitWindowArgs &win)
{
    split::flash_kda_split_stage2_kernel<HasStateIn, HasStateOut, StateFP32, IsVarlen, S_V, OutputH>
        <<<grid_size, 0, params.stream>>>(params, chains, win, grid_size);
    KDA_ACLRT_CHECK(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
}

template <bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, bool OutputH = false>
inline void launch_split_window_once(const KdaAscendParams &params, KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                     const SplitWindowArgs &win, uint32_t max_cores, bool run_stage1, bool run_stage2)
{
    if (run_stage1) {
        uint64_t approx_chunks_u64 = 0ull;
        if constexpr (!IsVarlen) {
            approx_chunks_u64 = static_cast<uint64_t>(win.active_chains) * static_cast<uint64_t>(win.win_stride_tiles);
        } else {
            const uint64_t seq_ub = (static_cast<uint64_t>(params.T_total) + KDA_CHUNK - 1ull) / KDA_CHUNK +
                                    static_cast<uint64_t>(params.N);
            const uint64_t capped_ub =
                (seq_ub < static_cast<uint64_t>(win.c_win_chunks) * static_cast<uint64_t>(params.N))
                    ? seq_ub
                    : (static_cast<uint64_t>(win.c_win_chunks) * static_cast<uint64_t>(params.N));
            approx_chunks_u64 = capped_ub * static_cast<uint64_t>(params.H);
        }
        const uint32_t stage1_grid = (approx_chunks_u64 < static_cast<uint64_t>(max_cores))
                                         ? static_cast<uint32_t>(approx_chunks_u64)
                                         : max_cores;
        if (stage1_grid == 0u) return;

        split::flash_kda_split_stage1_kernel<IsVarlen>
            <<<stage1_grid, 0, params.stream>>>(params, chains, win, stage1_grid);
        KDA_ACLRT_CHECK(aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL));
    }

    if (!run_stage2) return;

    const uint32_t sv = split::compute_sv(win.active_chains, max_cores);
    const uint32_t total_stage2 = win.active_chains * sv;
    const uint32_t stage2_grid = (total_stage2 < max_cores) ? total_stage2 : max_cores;
    if (stage2_grid == 0u) return;

    switch (sv) {
        case 1u:
        default:
            split::launch_split_stage2_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 1u, OutputH>(
                stage2_grid, params, chains, win);
            break;
        case 2u:
            split::launch_split_stage2_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 2u, OutputH>(
                stage2_grid, params, chains, win);
            break;
        case 4u:
            split::launch_split_stage2_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 4u, OutputH>(
                stage2_grid, params, chains, win);
            break;
        case 8u:
            split::launch_split_stage2_impl<HasStateIn, HasStateOut, StateFP32, IsVarlen, 8u, OutputH>(
                stage2_grid, params, chains, win);
            break;
    }
}

}  // namespace split

template <bool HasStateIn = true, bool HasStateOut = true, bool StateFP32 = false, bool IsVarlen = true,
          bool OutputH = false>
inline void launch_split_kda_ascend(const KdaAscendParams &params, KDA_KERNEL_GM const KdaChainJobDesc *chains,
                                    uint32_t active_chains, uint32_t chain_offset = 0u)
{
    if (active_chains == 0u) return;
    const uint32_t max_cores = clamp_grid_cores_host(params.num_ai_cores);
    const uint32_t total_meta_chains = static_cast<uint32_t>(params.N) * static_cast<uint32_t>(params.H);
    const uint64_t meta_bytes = KdaWorkspaceOffsets::meta_bytes(total_meta_chains);

    const bool run_stage1 = params.exec_path != static_cast<int32_t>(KdaExecPath::SplitStage2Only);
    const bool run_stage2 = params.exec_path != static_cast<int32_t>(KdaExecPath::SplitStage1Only);

    const bool allow_windowing = run_stage1 && run_stage2;
    // Window ALL SplitVSliced & Auto runs exceeding MAX_SPLIT_WINDOW_TILES (1,600 tiles)
    // into LLC-resident <= 1600-tile windows with exact carry workspace alignment!
    constexpr uint64_t window_trigger_tiles = KdaWorkspaceOffsets::MAX_SPLIT_WINDOW_TILES;
    const uint64_t carry_bytes_needed = KdaWorkspaceOffsets::align_up(
        static_cast<uint64_t>(active_chains) * KdaWorkspaceOffsets::STATE_CARRY_FP32_BYTES_PER_CHAIN);

    if constexpr (!IsVarlen) {
        const uint32_t t_seq_tiles =
            (params.t_seq_tiles > 0u)
                ? params.t_seq_tiles
                : ((params.N > 0 && params.T_total > 0)
                       ? static_cast<uint32_t>(((params.T_total / params.N) + KDA_CHUNK - 1) / KDA_CHUNK)
                       : 0u);
        const uint64_t full_active_tiles = static_cast<uint64_t>(active_chains) * static_cast<uint64_t>(t_seq_tiles);

        uint32_t win_chunks = t_seq_tiles;
        uint64_t carry_offset = 0ull;

        const uint64_t unwindowed_bytes = meta_bytes + full_active_tiles * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK;
        const bool ws_requires_window = (params.workspace_bytes != 0ull) && (unwindowed_bytes > params.workspace_bytes);
        if (allow_windowing && (full_active_tiles > window_trigger_tiles || ws_requires_window)) {
            uint32_t raw_wc = static_cast<uint32_t>(KdaWorkspaceOffsets::MAX_SPLIT_WINDOW_TILES /
                                                    static_cast<uint64_t>(active_chains));
            if (raw_wc >= 8u) {
                raw_wc &= ~7u;
            }
            if (raw_wc == 0u) raw_wc = 1u;

            const uint64_t win_tile_bytes = static_cast<uint64_t>(active_chains) * static_cast<uint64_t>(raw_wc) *
                                            KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK;
            KDA_ASSERT_NPU(params.workspace_bytes == 0ull ||
                               meta_bytes + win_tile_bytes + carry_bytes_needed <= params.workspace_bytes,
                           "Split windowed workspace too small");
            win_chunks = raw_wc;
            carry_offset = meta_bytes + win_tile_bytes;
        } else {
            KDA_ASSERT_NPU(params.workspace_bytes == 0ull || unwindowed_bytes <= params.workspace_bytes,
                           "Split unwindowed workspace too small");
        }

        if (t_seq_tiles == 0u) {
            split::SplitWindowArgs win{chain_offset, active_chains, 0u, 0u, 0u, total_meta_chains, 0ull};
            split::launch_split_window_once<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(
                params, chains, win, max_cores, false, run_stage2);
            return;
        }

        for (uint32_t c0 = 0u; c0 < t_seq_tiles; c0 += win_chunks) {
            const uint32_t rem = t_seq_tiles - c0;
            const uint32_t cur_wc = (rem < win_chunks) ? rem : win_chunks;
            split::SplitWindowArgs win{chain_offset, active_chains,     c0,          cur_wc,
                                       cur_wc,       total_meta_chains, carry_offset};
            split::launch_split_window_once<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(
                params, chains, win, max_cores, run_stage1, run_stage2);
        }
    } else {
        const uint64_t max_seq_tiles_ub = (static_cast<uint64_t>(params.T_total) + KDA_CHUNK - 1ull) / KDA_CHUNK;
        const uint64_t full_varlen_tiles_ub =
            (max_seq_tiles_ub + static_cast<uint64_t>(params.N)) * static_cast<uint64_t>(params.H);
        const uint64_t unwindowed_varlen_bytes =
            meta_bytes + full_varlen_tiles_ub * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK;

        const bool ws_requires_window =
            (params.workspace_bytes != 0ull) && (unwindowed_varlen_bytes > params.workspace_bytes);
        if (!allow_windowing || (full_varlen_tiles_ub <= window_trigger_tiles && !ws_requires_window) ||
            params.N > 64 || chains != nullptr) {
            KDA_ASSERT_NPU(params.workspace_bytes == 0ull || unwindowed_varlen_bytes <= params.workspace_bytes,
                           "Varlen Split workspace too small for unwindowed execution");
            split::SplitWindowArgs win{chain_offset, active_chains, 0u, 0xFFFFFFFFu, 0u, total_meta_chains, 0ull};
            split::launch_split_window_once<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(
                params, chains, win, max_cores, run_stage1, run_stage2);
            return;
        }

        uint32_t win_chunks =
            static_cast<uint32_t>(KdaWorkspaceOffsets::MAX_SPLIT_WINDOW_TILES / static_cast<uint64_t>(active_chains));
        if (win_chunks >= 8u) win_chunks &= ~7u;
        if (win_chunks == 0u) win_chunks = 1u;

        const uint64_t win_tile_bytes = static_cast<uint64_t>(active_chains) * static_cast<uint64_t>(win_chunks) *
                                        KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK;
        KDA_ASSERT_NPU(params.workspace_bytes == 0ull ||
                           meta_bytes + win_tile_bytes + carry_bytes_needed <= params.workspace_bytes,
                       "Varlen Split windowed workspace too small");
        const uint64_t carry_offset = meta_bytes + win_tile_bytes;
        const uint32_t total_seq_ub32 = static_cast<uint32_t>(max_seq_tiles_ub);
        for (uint32_t c0 = 0u; c0 < total_seq_ub32; c0 += win_chunks) {
            const uint32_t rem = total_seq_ub32 - c0;
            const uint32_t cur_wc = (rem < win_chunks) ? rem : win_chunks;
            split::SplitWindowArgs win{chain_offset, active_chains,     c0,          cur_wc,
                                       cur_wc,       total_meta_chains, carry_offset};
            split::launch_split_window_once<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(
                params, chains, win, max_cores, run_stage1, run_stage2);
        }
    }
}

}  // namespace kda_ascend
