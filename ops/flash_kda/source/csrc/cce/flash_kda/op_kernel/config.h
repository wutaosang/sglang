#pragma once

#include <cstdint>
#include <type_traits>
#include "params.h"
#include "platform.h"

namespace kda_ascend {

// Grid helpers for Huawei Ascend 950 (constants defined in params.h)
inline constexpr uint32_t clamp_grid_cores_host(int32_t n)
{
    return (n > 0 && static_cast<uint32_t>(n) <= ASCEND_MAX_CORES) ? static_cast<uint32_t>(n) : ASCEND_GRID_SHAPE;
}

__aicore__ inline uint32_t clamp_grid_cores(int32_t n)
{
    return (n > 0 && static_cast<uint32_t>(n) <= ASCEND_MAX_CORES) ? static_cast<uint32_t>(n) : ASCEND_GRID_SHAPE;
}

// Compute V-slicing factor S_V in {1, 2, 4, 8} maximizing active AI Cores <= max_cores
// while keeping V_SLICE = 128 / S_V >= 16.
inline constexpr uint32_t compute_sv_host(uint32_t num_chains, uint32_t max_cores = ASCEND_GRID_SHAPE)
{
    if (num_chains == 0) return 1;
    uint32_t max_sv = max_cores / num_chains;
    if (max_sv >= 8) return 8;
    if (max_sv >= 4) return 4;
    if (max_sv >= 2) return 2;
    return 1;
}

__aicore__ inline constexpr uint32_t compute_sv_dev(uint32_t num_chains, uint32_t max_cores = ASCEND_GRID_SHAPE)
{
    if (num_chains == 0) return 1;
    uint32_t max_sv = max_cores / num_chains;
    if (max_sv >= 8) return 8;
    if (max_sv >= 4) return 4;
    if (max_sv >= 2) return 2;
    return 1;
}

// Canonical NZ fractal addressing for logical [M, N] (M, N multiples of 16):
// Physical layout is [N / 16][M][16]
__aicore__ inline constexpr uint32_t nz_offset(uint32_t m, uint32_t n, uint32_t M)
{
    return (n / FRACTAL_W) * (M * FRACTAL_W) + m * FRACTAL_W + (n % FRACTAL_W);
}

// Kernel instantiation config
struct KdaKernelConfig {
    bool HAS_STATE_IN;
    bool HAS_STATE_OUT;
    bool STATE_FP32;
    bool IS_VARLEN;
};

__aicore__ inline KdaChainJobDesc load_chain_job(__gm__ const KdaChainJobDesc *jobs, uint32_t idx)
{
    KdaChainJobDesc out{};
    out.seq_idx = jobs[idx].seq_idx;
    out.head_idx = jobs[idx].head_idx;
    out.bos = jobs[idx].bos;
    out.t_tiles = jobs[idx].t_tiles;
    return out;
}

__aicore__ inline int64_t read_cu_offset(KDA_KERNEL_GM const void *cu_seqlens, int32_t idx, bool cu_is_i32 = false)
{
    if (cu_is_i32) {
        return static_cast<int64_t>(reinterpret_cast<KDA_KERNEL_GM const int32_t *>(cu_seqlens)[idx]);
    }
    return reinterpret_cast<KDA_KERNEL_GM const int64_t *>(cu_seqlens)[idx];
}

// Sequence-major Fixed & Varlen linear chain mapping (64-bit bos safe for 150K–1M+ context):
//   In BSND [B, T, H, D], all H heads of sequence `seq_idx` at token `t` sit in
//   one contiguous DRAM page (3 KB for H=12, D=128) and share one 24B beta[b,t,:]
//   cache line, maximizing HBM row-buffer hits and LLC reuse across co-scheduled cores.
__aicore__ inline KdaChainJobDesc get_chain_job(KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t idx, int32_t H,
                                                int64_t T_total, int32_t N,
                                                KDA_KERNEL_GM const void *cu_seqlens = nullptr, uint32_t pre_t_seq = 0u,
                                                uint32_t pre_t_seq_tiles = 0u, bool cu_is_i32 = false)
{
    if (jobs != nullptr) {
        return load_chain_job(jobs, idx);
    }
    const uint16_t seq_idx = static_cast<uint16_t>(idx / static_cast<uint32_t>(H));
    const uint16_t head_idx = static_cast<uint16_t>(idx % static_cast<uint32_t>(H));
    if (cu_seqlens != nullptr) {
        const int64_t bos = read_cu_offset(cu_seqlens, static_cast<int32_t>(seq_idx), cu_is_i32);
        const int64_t eos = read_cu_offset(cu_seqlens, static_cast<int32_t>(seq_idx) + 1, cu_is_i32);
        const int64_t seq_len = eos - bos;
        const int32_t t_tiles =
            static_cast<int32_t>((seq_len + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK));
        return KdaChainJobDesc{bos, t_tiles, seq_idx, head_idx};
    }
    const int64_t t_seq =
        (pre_t_seq > 0u) ? static_cast<int64_t>(pre_t_seq) : ((N > 0) ? (T_total / static_cast<int64_t>(N)) : T_total);
    const int64_t bos = static_cast<int64_t>(seq_idx) * t_seq;
    const int32_t t_tiles =
        (pre_t_seq_tiles > 0u)
            ? static_cast<int32_t>(pre_t_seq_tiles)
            : static_cast<int32_t>((t_seq + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK));
    return KdaChainJobDesc{bos, t_tiles, seq_idx, head_idx};
}

__aicore__ inline uint32_t snake_task_idx(uint32_t wave, uint32_t blk, uint32_t grid_dim)
{
    return wave * grid_dim + (((wave & 1u) == 0u) ? blk : (grid_dim - 1u - blk));
}

// Zero-host-sync LPT chain scheduling fallback for N > 64 or uncached callers.
__aicore__ inline KdaChainJobDesc get_chain_job_lpt(KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t idx, int32_t H,
                                                    int64_t T_total, int32_t N,
                                                    KDA_KERNEL_GM const void *cu_seqlens = nullptr,
                                                    uint32_t pre_t_seq = 0u, uint32_t pre_t_seq_tiles = 0u,
                                                    bool cu_is_i32 = false)
{
    if (jobs != nullptr || cu_seqlens == nullptr || N <= 1 || N > 64) {
        return get_chain_job(jobs, idx, H, T_total, N, cu_seqlens, pre_t_seq, pre_t_seq_tiles, cu_is_i32);
    }
    const uint32_t rank = idx / static_cast<uint32_t>(H);
    const uint16_t head_idx = static_cast<uint16_t>(idx % static_cast<uint32_t>(H));
    int64_t lens[64];
    for (int32_t s = 0; s < N; ++s) {
        lens[s] = read_cu_offset(cu_seqlens, s + 1, cu_is_i32) - read_cu_offset(cu_seqlens, s, cu_is_i32);
    }
    int32_t chosen = 0;
    for (uint32_t r = 0; r <= rank; ++r) {
        int32_t best_s = 0;
        int64_t best_l = -1;
        for (int32_t s = 0; s < N; ++s) {
            if (lens[s] > best_l) {
                best_l = lens[s];
                best_s = s;
            }
        }
        chosen = best_s;
        lens[best_s] = -2;
    }
    const int64_t bos = read_cu_offset(cu_seqlens, chosen, cu_is_i32);
    const int64_t eos = read_cu_offset(cu_seqlens, chosen + 1, cu_is_i32);
    const int64_t seq_len = eos - bos;
    const int32_t t_tiles =
        static_cast<int32_t>((seq_len + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK));
    return KdaChainJobDesc{bos, t_tiles, static_cast<uint16_t>(chosen), head_idx};
}

// Compile-time isolated Varlen metadata & greedy min-load LPT scheduler:
//   - VarlenJobCache<false, ...> is empty and uses host-precomputed t_seq/t_seq_tiles.
//   - VarlenJobCache<true, false> (Fused) omits Stage-1 prefix/window tables to cut scalar stack.
//   - VarlenJobCache<true, true>  (Split) keeps windowed prefix chunk offsets for Stage 1/2.
template <bool IsVarlen, bool NeedWindowPrefix = true>
struct VarlenJobCache;

template <bool NeedWindowPrefix>
struct VarlenJobCache<false, NeedWindowPrefix> {
    __aicore__ inline void init(KDA_KERNEL_GM const KdaChainJobDesc *, int32_t, int32_t, KDA_KERNEL_GM const void *,
                                uint32_t = 0u, uint32_t = 0xFFFFFFFFu, bool = false)
    {}

    __aicore__ inline void init_core_schedule(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t = 0u) {}

    __aicore__ inline uint32_t num_core_iters(uint32_t total_tasks, uint32_t grid_dim) const
    {
        return (grid_dim > 0u) ? ((total_tasks + grid_dim - 1u) / grid_dim) : 0u;
    }

    __aicore__ inline uint32_t core_task_idx(uint32_t iter, uint32_t blk, uint32_t grid_dim) const
    {
        return iter * grid_dim + blk;
    }

    __aicore__ inline KdaChainJobDesc get_lpt(KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t idx, int32_t H,
                                              int64_t T_total, int32_t N, KDA_KERNEL_GM const void *,
                                              uint32_t pre_t_seq = 0u, uint32_t pre_t_seq_tiles = 0u) const
    {
        return get_chain_job(jobs, idx, H, T_total, N, nullptr, pre_t_seq, pre_t_seq_tiles, false);
    }

    __aicore__ inline uint32_t seq_len(int32_t, uint32_t T_seq, KDA_KERNEL_GM const void *) const
    {
        return T_seq;
    }
};

template <bool NeedWindowPrefix>
struct VarlenJobCache<true, NeedWindowPrefix> {
    static constexpr uint32_t MAX_MY_TASKS = 64u;
    struct EmptyTable {};
    using WindowTable = typename std::conditional<NeedWindowPrefix, uint32_t[64], EmptyTable>::type;
    using PrefixTable = typename std::conditional<NeedWindowPrefix, uint32_t[65], EmptyTable>::type;

    bool active;
    bool greedy_active;
    bool cu_i32;
    int32_t n_seqs;
    uint32_t total_k1_chunks;
    uint32_t my_task_count;
    int64_t bos[64];
    uint32_t slen[64];
    int32_t tiles[64];
    WindowTable win_tiles;
    PrefixTable seq_tile_prefix;
    uint8_t lpt_seq[64];
    uint16_t my_tasks[MAX_MY_TASKS];

    __aicore__ inline void init(KDA_KERNEL_GM const KdaChainJobDesc *jobs, int32_t N, int32_t H,
                                KDA_KERNEL_GM const void *cu_seqlens, uint32_t c_win_start = 0u,
                                uint32_t c_win_chunks = 0xFFFFFFFFu, bool cu_is_i32 = false)
    {
        greedy_active = false;
        cu_i32 = cu_is_i32;
        my_task_count = 0u;
        total_k1_chunks = 0u;
        if (jobs != nullptr || cu_seqlens == nullptr || N <= 0 || N > 64) {
            active = false;
            n_seqs = 0;
            return;
        }
        active = true;
        n_seqs = N;
        uint32_t sorted_len[64];
        uint32_t pref = 0u;
        int64_t cur_b = read_cu_offset(cu_seqlens, 0, cu_is_i32);
#pragma clang loop unroll(disable)
        for (int32_t s = 0; s < N; ++s) {
            const int64_t nxt_b = read_cu_offset(cu_seqlens, s + 1, cu_is_i32);
            const int64_t len64 = nxt_b - cur_b;
            const uint32_t len32 = (len64 > 0) ? static_cast<uint32_t>(len64) : 0u;
            bos[s] = cur_b;
            slen[s] = len32;
            const int32_t tt = (len64 > 0) ? static_cast<int32_t>((len64 + static_cast<int64_t>(KDA_CHUNK) - 1) /
                                                                  static_cast<int64_t>(KDA_CHUNK))
                                           : 0;
            tiles[s] = tt;
            if constexpr (NeedWindowPrefix) {
                const uint32_t utt = (tt > 0) ? static_cast<uint32_t>(tt) : 0u;
                const uint32_t wt = (utt > c_win_start)
                                        ? (((utt - c_win_start) < c_win_chunks) ? (utt - c_win_start) : c_win_chunks)
                                        : 0u;
                win_tiles[s] = wt;
                seq_tile_prefix[s] = pref;
                pref += wt * static_cast<uint32_t>(H);
            } else {
                (void)c_win_start;
                (void)c_win_chunks;
            }
            cur_b = nxt_b;

            // Single-pass stable descending insertion sort (O(N) for uniform/sorted batches)
            int32_t pos = s;
            while (pos > 0 && len32 > sorted_len[pos - 1]) {
                sorted_len[pos] = sorted_len[pos - 1];
                lpt_seq[pos] = lpt_seq[pos - 1];
                --pos;
            }
            sorted_len[pos] = len32;
            lpt_seq[pos] = static_cast<uint8_t>(s);
        }
        if constexpr (NeedWindowPrefix) {
            seq_tile_prefix[N] = pref;
            total_k1_chunks = pref;
        }
    }

    // Greedy min-load LPT assignment across active grid_dim cores:
    // For each sequence (sorted descending by chunk count), full waves of grid_dim
    // identical-weight tasks add equal load to every core (O(1) bulk assignment),
    // and only the remainder (tasks_per_seq % grid_dim) runs greedy min-load search.
    // Supports up to grid_dim * MAX_MY_TASKS tasks (e.g. 1,792 on 28 cores -> N<=18 at H=96).
    __aicore__ inline void init_core_schedule(uint32_t blk, uint32_t grid_dim, uint32_t H_u, uint32_t sv, uint32_t = 0u)
    {
        greedy_active = false;
        my_task_count = 0u;
        if (!active || grid_dim == 0u || grid_dim > ASCEND_MAX_CORES) {
            return;
        }
        const uint32_t tasks_per_seq = H_u * sv;
        const uint32_t total_tasks = static_cast<uint32_t>(n_seqs) * tasks_per_seq;
        uint32_t max_tt = 0u;
        uint32_t min_tt = 0u;
        if constexpr (NeedWindowPrefix) {
            max_tt = win_tiles[lpt_seq[0]];
            min_tt = win_tiles[lpt_seq[n_seqs - 1]];
        } else {
            max_tt = static_cast<uint32_t>(tiles[lpt_seq[0]]);
            min_tt = static_cast<uint32_t>(tiles[lpt_seq[n_seqs - 1]]);
        }
        if (total_tasks <= grid_dim || total_tasks > grid_dim * MAX_MY_TASKS || (max_tt - min_tt) <= 2u) {
            return;
        }
        uint32_t core_loads[ASCEND_MAX_CORES];
#pragma clang loop unroll(disable)
        for (uint32_t c = 0u; c < grid_dim; ++c) {
            core_loads[c] = 0u;
        }
        const uint32_t full_rounds = tasks_per_seq / grid_dim;
        const uint32_t rem_tasks = tasks_per_seq % grid_dim;
        uint16_t tmp_tasks[MAX_MY_TASKS];
        uint32_t cnt = 0u;
        bool overflow = false;
        uint32_t task_idx = 0u;
#pragma clang loop unroll(disable)
        for (int32_t r = 0; r < n_seqs; ++r) {
            const uint32_t s = static_cast<uint32_t>(lpt_seq[r]);
            uint32_t w = 0u;
            if constexpr (NeedWindowPrefix) {
                w = win_tiles[s];
            } else {
                w = static_cast<uint32_t>(tiles[s]);
            }
#pragma clang loop unroll(disable)
            for (uint32_t fr = 0u; fr < full_rounds; ++fr) {
                if (cnt < MAX_MY_TASKS) {
                    tmp_tasks[cnt++] = static_cast<uint16_t>(task_idx + fr * grid_dim + blk);
                } else {
                    overflow = true;
                }
            }
            task_idx += full_rounds * grid_dim;
#pragma clang loop unroll(disable)
            for (uint32_t hc = 0u; hc < rem_tasks; ++hc, ++task_idx) {
                uint32_t best_c = 0u;
                uint32_t best_load = core_loads[0];
#pragma clang loop unroll(disable)
                for (uint32_t c = 1u; c < grid_dim; ++c) {
                    if (core_loads[c] < best_load) {
                        best_load = core_loads[c];
                        best_c = c;
                    }
                }
                core_loads[best_c] = best_load + w;
                if (best_c == blk) {
                    if (cnt < MAX_MY_TASKS) {
                        tmp_tasks[cnt++] = static_cast<uint16_t>(task_idx);
                    } else {
                        overflow = true;
                    }
                }
            }
        }
        if (!overflow) {
            greedy_active = true;
            my_task_count = cnt;
#pragma clang loop unroll(disable)
            for (uint32_t i = 0u; i < cnt; ++i) {
                my_tasks[i] = tmp_tasks[i];
            }
        }
    }

    __aicore__ inline uint32_t num_core_iters(uint32_t total_tasks, uint32_t grid_dim) const
    {
        if (greedy_active) {
            return my_task_count;
        }
        return (total_tasks + grid_dim - 1u) / grid_dim;
    }

    __aicore__ inline uint32_t core_task_idx(uint32_t iter, uint32_t blk, uint32_t grid_dim) const
    {
        if (greedy_active) {
            return static_cast<uint32_t>(my_tasks[iter]);
        }
        return snake_task_idx(iter, blk, grid_dim);
    }

    __aicore__ inline KdaChainJobDesc get_lpt(KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t idx, int32_t H,
                                              int64_t T_total, int32_t N, KDA_KERNEL_GM const void *cu_seqlens,
                                              uint32_t pre_t_seq = 0u, uint32_t pre_t_seq_tiles = 0u) const
    {
        if (!active) {
            return get_chain_job(jobs, idx, H, T_total, N, cu_seqlens, pre_t_seq, pre_t_seq_tiles, cu_i32);
        }
        const uint32_t rank = idx / static_cast<uint32_t>(H);
        const uint16_t head_idx = static_cast<uint16_t>(idx % static_cast<uint32_t>(H));
        const uint16_t s = static_cast<uint16_t>(lpt_seq[rank]);
        return KdaChainJobDesc{bos[s], tiles[s], s, head_idx};
    }

    __aicore__ inline KdaChainJobDesc get_linear(KDA_KERNEL_GM const KdaChainJobDesc *jobs, uint32_t idx, int32_t H,
                                                 int64_t T_total, int32_t N, KDA_KERNEL_GM const void *cu_seqlens,
                                                 uint32_t pre_t_seq = 0u, uint32_t pre_t_seq_tiles = 0u) const
    {
        if (!active) {
            return get_chain_job(jobs, idx, H, T_total, N, cu_seqlens, pre_t_seq, pre_t_seq_tiles, cu_i32);
        }
        const uint16_t s = static_cast<uint16_t>(idx / static_cast<uint32_t>(H));
        const uint16_t head_idx = static_cast<uint16_t>(idx % static_cast<uint32_t>(H));
        return KdaChainJobDesc{bos[s], tiles[s], s, head_idx};
    }

    __aicore__ inline uint32_t seq_len(int32_t seq_idx, uint32_t, KDA_KERNEL_GM const void *cu_seqlens) const
    {
        if (active) {
            return slen[seq_idx];
        }
        return static_cast<uint32_t>(read_cu_offset(cu_seqlens, seq_idx + 1, cu_i32) -
                                     read_cu_offset(cu_seqlens, seq_idx, cu_i32));
    }
};

// =============================================================================
// Paged state_indices + has_initial_state + envelope-strided pool helpers
// Shared across Fused / Split / Recurrent kernels.
// =============================================================================
struct ChainStateInfo {
    int32_t slot;
    bool load_init;
};

__aicore__ inline ChainStateInfo resolve_chain_state_info(const KdaAscendParams &params, uint32_t seq_idx)
{
    if (params.initial_state == nullptr) {
        return ChainStateInfo{-1, false};
    }
    const uint32_t pflags =
        params.runtime_flags & (KDA_FLAG_HAS_STATE_INDICES | KDA_FLAG_STATE_IDX_I64 | KDA_FLAG_HAS_INIT_MASK);
    if (pflags == 0u) {
        return ChainStateInfo{static_cast<int32_t>(seq_idx), true};
    }
    int32_t slot = static_cast<int32_t>(seq_idx);
    if ((pflags & KDA_FLAG_HAS_STATE_INDICES) != 0u) {
        if ((pflags & KDA_FLAG_STATE_IDX_I64) != 0u) {
            slot = static_cast<int32_t>(
                reinterpret_cast<KDA_DEV_GM const int64_t *__restrict__>(params.state_indices)[seq_idx]);
        } else {
            slot = reinterpret_cast<KDA_DEV_GM const int32_t *__restrict__>(params.state_indices)[seq_idx];
        }
    }
    if (slot < 0) {
        return ChainStateInfo{-1, false};
    }
    const bool load_init =
        ((pflags & KDA_FLAG_HAS_INIT_MASK) == 0u) ||
        (reinterpret_cast<KDA_DEV_GM const uint8_t *__restrict__>(params.has_initial_state)[seq_idx] != 0u);
    return ChainStateInfo{slot, load_init};
}

__aicore__ inline int32_t resolve_state_out_slot(const KdaAscendParams &params, uint32_t seq_idx)
{
    const uint32_t pflags = params.runtime_flags & (KDA_FLAG_HAS_STATE_INDICES | KDA_FLAG_STATE_IDX_I64);
    if (pflags == 0u) {
        return static_cast<int32_t>(seq_idx);
    }
    if ((pflags & KDA_FLAG_STATE_IDX_I64) != 0u) {
        return static_cast<int32_t>(
            reinterpret_cast<KDA_DEV_GM const int64_t *__restrict__>(params.state_indices)[seq_idx]);
    }
    return reinterpret_cast<KDA_DEV_GM const int32_t *__restrict__>(params.state_indices)[seq_idx];
}

__aicore__ inline int64_t state_slot_elem_offset(const KdaAscendParams &params, int32_t state_slot, uint32_t head,
                                                 uint32_t v_start, uint32_t k_off, bool is_final)
{
    const int64_t slot64 = static_cast<int64_t>(state_slot);
    const int64_t head_elems = static_cast<int64_t>(KDA_D) * KDA_D;
    int64_t slot_base = 0;
    if ((params.runtime_flags & KDA_FLAG_STRIDED_STATE) != 0u) {
        const int64_t stride = is_final ? params.final_state_slot_stride : params.init_state_slot_stride;
        slot_base = slot64 * stride + static_cast<int64_t>(head) * head_elems;
    } else {
        slot_base = (slot64 * params.H + static_cast<int64_t>(head)) * head_elems;
    }
    return slot_base + static_cast<int64_t>(v_start) * KDA_D + static_cast<int64_t>(k_off);
}

template <bool IsVarlen, bool NeedWindowPrefix>
__aicore__ inline int64_t resolve_seq_chunk_base(const KdaAscendParams &params,
                                                 const VarlenJobCache<IsVarlen, NeedWindowPrefix> &vcache,
                                                 uint32_t seq_idx, uint32_t t_seq_tiles)
{
    if constexpr (!IsVarlen) {
        (void)params;
        (void)vcache;
        return static_cast<int64_t>(seq_idx) * static_cast<int64_t>(t_seq_tiles);
    } else {
        if (params.seq_chunk_offsets != nullptr) {
            return params.seq_chunk_offsets[seq_idx];
        }
        int64_t base = 0;
        if (vcache.active) {
#pragma clang loop unroll(disable)
            for (uint32_t s = 0u; s < seq_idx; ++s) {
                base += static_cast<int64_t>(vcache.tiles[s]);
            }
            return base;
        }
        const bool cu_i32 = (params.runtime_flags & KDA_FLAG_CU_SEQLENS_I32) != 0u;
        int64_t cur_b = read_cu_offset(params.cu_seqlens, 0, cu_i32);
#pragma clang loop unroll(disable)
        for (uint32_t s = 0u; s < seq_idx; ++s) {
            const int64_t nxt_b = read_cu_offset(params.cu_seqlens, static_cast<int32_t>(s) + 1, cu_i32);
            const int64_t len64 = nxt_b - cur_b;
            if (len64 > 0) {
                base += (len64 + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK);
            }
            cur_b = nxt_b;
        }
        return base;
    }
}

__aicore__ inline int32_t resolve_track_chunk_idx(const KdaAscendParams &params, uint32_t seq_idx)
{
    if (params.track_state == nullptr || params.track_chunk_idx == nullptr) {
        return -1;
    }
    return params.track_chunk_idx[seq_idx];
}

}  // namespace kda_ascend
