#pragma once

#include <cstdint>

#if defined(FLASH_KDA_IS_BUILD_ON_ASCEND)

#include <acl/acl_base_rt.h>
#if defined(__NPU_DEVICE__) || defined(__NPU_HOST__)
using bf16 = bfloat16_t;
#else
struct bf16 {
    uint16_t bits;
};
#endif

#if defined(__NPU_DEVICE__) || defined(__ASCC_DEVICE__)
#define KDA_GM __gm__
#else
#define KDA_GM
#endif

using kda_stream_t = aclrtStream;

#else

// Fallback host declaration when included by non-NPU translation units.
struct bf16 {
    uint16_t bits;
};
using kda_stream_t = void *;
#define KDA_GM

#endif

enum class KdaExecPath : int32_t {
    Auto = 0,
    Fused = 1,
    SplitVSliced = 2,
    Recurrent = 3,
    SplitStage1Only = 4,  // Split path: run K1 (Stage 1 precompute) only (benchmarking hook)
    SplitStage2Only = 5,  // Split path: run K2 (Stage 2 recurrence) only, reusing K1 workspace (benchmarking hook)
};

struct KdaAscendParams {
    int32_t B;
    int32_t H;
    int32_t D;
    int32_t N;
    int64_t T_total;
    int64_t total_tiles;
    uint64_t workspace_bytes;
    int32_t num_ai_cores;
    uint32_t t_seq;
    uint32_t t_seq_tiles;

    float scale;
    float lower_bound;  // Natural-base lower bound (e.g. -5.0f)

    KDA_GM const bf16 *q;         // [T_total, H, 128]
    KDA_GM const bf16 *k;         // [T_total, H, 128]
    KDA_GM const bf16 *v;         // [T_total, H, 128]
    KDA_GM const bf16 *g;         // [T_total, H, 128]
    KDA_GM const bf16 *beta;      // [T_total, H] (no host transpose needed)
    KDA_GM const float *A_log;    // [H]
    KDA_GM const float *dt_bias;  // [H, 128]

    KDA_GM const void *initial_state;  // [N, H, 128, 128] or strided [pool, ...] (bf16 or float or nullptr)
    KDA_GM void *final_state;          // [N, H, 128, 128] or strided [pool, ...] (bf16 or float or nullptr)
    KDA_GM bf16 *out;                  // [T_total, H, 128]
    KDA_GM const void *cu_seqlens;     // int64_t* (default) or int32_t* (KDA_FLAG_CU_SEQLENS_I32) [N + 1] or nullptr
    KDA_GM uint8_t *workspace;         // Workspace buffer

    int32_t exec_path;       // KdaExecPath
    uint32_t runtime_flags;  // Bitmask: kda_ascend::KDA_FLAG_*
    kda_stream_t stream;

    // Paged / envelope-strided state pool descriptors (zero-initialized to null/0 when unused)
    KDA_GM const void *state_indices;         // int32_t* or int64_t* [N] or nullptr
    KDA_GM const uint8_t *has_initial_state;  // bool/uint8_t* [N] or nullptr
    int64_t init_state_slot_stride;           // dim-0 element stride when KDA_FLAG_STRIDED_STATE
    int64_t final_state_slot_stride;          // dim-0 element stride when KDA_FLAG_STRIDED_STATE

    // Intermediate entering chunk states & single-point tracked boundary snapshot (null when unused)
    KDA_GM void *output_h;                    // [B*NC, H, 128, 128] or [total_chunks, H, 128, 128] bf16 or fp32
    KDA_GM float *track_state;                // [N, H, 128, 128] fp32 single-point snapshot per seq, or nullptr
    KDA_GM const int32_t *track_chunk_idx;    // [N] int32 local chunk index to snapshot (<0 = skip), or nullptr
    KDA_GM const int64_t *seq_chunk_offsets;  // optional [N] int64 varlen chunk base per seq (null => on-device prefix)
};

int64_t get_kda_ascend_workspace_size(int64_t T_total, int64_t H, int64_t N = 1, int32_t num_ai_cores = 32,
                                      int32_t exec_path = 0);

template <int D, bool HasStateIn = true, bool HasStateOut = true, bool StateFP32 = false, bool IsVarlen = true,
          bool OutputH = false>
void launch_kda_ascend(const KdaAscendParams &params);

#undef KDA_GM

namespace kda_ascend {

// Runtime bitflags in KdaAscendParams::runtime_flags
static constexpr uint32_t KDA_FLAG_HAS_STATE_INDICES = 1u << 0;
static constexpr uint32_t KDA_FLAG_STATE_IDX_I64 = 1u << 1;
static constexpr uint32_t KDA_FLAG_HAS_INIT_MASK = 1u << 2;
static constexpr uint32_t KDA_FLAG_STRIDED_STATE = 1u << 3;
static constexpr uint32_t KDA_FLAG_CU_SEQLENS_I32 = 1u << 4;
static constexpr uint32_t KDA_FLAG_OUT_L2_NORMAL = 1u << 5;
static constexpr uint32_t KDA_FLAG_STATE_L2_NORMAL = 1u << 6;
static constexpr uint32_t KDA_FLAG_BETA_PREACTIVATED = 1u << 7;
static constexpr uint32_t KDA_FLAG_GATE_PREACTIVATED = 1u << 8;
static constexpr uint32_t KDA_FLAG_SKIP_QK_L2NORM = 1u << 9;
static constexpr uint32_t KDA_FLAG_OUTPUT_H_FP32 = 1u << 10;

// Hardware specs for Huawei Ascend 950 (dav-3510)
static constexpr uint32_t ASCEND_GRID_SHAPE = 32;
static constexpr uint32_t ASCEND_MAX_CORES = 64;
static constexpr uint32_t NUM_AIV_PER_AIC = 2;

static constexpr uint32_t FRACTAL_H = 16;
static constexpr uint32_t FRACTAL_W = 16;
static constexpr uint32_t FRACTAL_ELEMS = FRACTAL_H * FRACTAL_W;  // 256

static constexpr uint32_t VEC_BYTES = 256;
static constexpr uint32_t NUM_FLOAT_IN_VEC = VEC_BYTES / sizeof(float);  // 64
static constexpr uint32_t NUM_BF16_IN_VEC = VEC_BYTES / sizeof(bf16);    // 128

// KDA problem constants
static constexpr uint32_t KDA_CHUNK = 64;
static constexpr uint32_t KDA_D = 128;
static constexpr uint32_t KDA_D_HALF = KDA_D / 2;          // 64 (exact 1 vector_float)
static constexpr uint32_t KDA_CHUNK_HALF = KDA_CHUNK / 2;  // 32

// Routing threshold
static constexpr int32_t RECURRENT_MAX_T_SEQ = 4;

// Workspace job descriptor for linear / LPT chain scheduling
// (Compact 16B register-return ABI; 64-bit bos safe for ultra-long context > 2B tokens).
struct alignas(16) KdaChainJobDesc {
    int64_t bos;
    int32_t t_tiles;
    uint16_t seq_idx;
    uint16_t head_idx;
};
static_assert(sizeof(KdaChainJobDesc) == 16);

// Workspace layout helpers for FlashKDA v3 (C=64 Pre-Decoupled WY + LLC Ring Window)
struct KdaWorkspaceOffsets {
    static constexpr uint32_t ALIGN_BYTES = 128;

    static constexpr uint64_t align_up(uint64_t x)
    {
        return (x + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    }

    static constexpr uint64_t HEADER_BYTES = 256;
    static constexpr uint64_t CORE_EXCHANGE_OFFSET = 256;
    // 2,304 B = 9 * 256B cache lines: coprime to 8/16/32 L2 slices & 2^k cache sets!
    static constexpr uint64_t CORE_EXCHANGE_BYTES = 2304;
    static constexpr uint64_t CORE_NORM_SQ_OFFSET = 0;
    static constexpr uint64_t CORE_G_TOTAL_OFFSET = 512;

    static constexpr uint64_t meta_bytes(uint64_t n_chains)
    {
        return align_up(4096ull + static_cast<uint64_t>(ASCEND_MAX_CORES) * CORE_EXCHANGE_BYTES +
                        (n_chains > 0 ? n_chains : 1ull) * sizeof(KdaChainJobDesc));
    }

    // Contiguous AIC DMA bundle (loaded into L1 in Stage 2 via a single asc_copy_gm2l1_align)
    static constexpr uint64_t TILE_K1_AQK_BYTES = KDA_CHUNK * KDA_CHUNK * sizeof(bf16);  // 8,192 B
    static constexpr uint64_t TILE_K1_QDEC_BYTES = KDA_CHUNK * KDA_D * sizeof(bf16);     // 16,384 B
    static constexpr uint64_t TILE_K1_KREST_BYTES = KDA_D * KDA_CHUNK * sizeof(bf16);    // 16,384 B
    static constexpr uint64_t TILE_K1_NEGW_BYTES = KDA_CHUNK * KDA_D * sizeof(bf16);     // 16,384 B
    static constexpr uint64_t TILE_K1_AQK_OFFSET = 0;
    static constexpr uint64_t TILE_K1_QDEC_OFFSET = TILE_K1_AQK_OFFSET + TILE_K1_AQK_BYTES;
    static constexpr uint64_t TILE_K1_KREST_OFFSET = TILE_K1_QDEC_OFFSET + TILE_K1_QDEC_BYTES;
    static constexpr uint64_t TILE_K1_NEGW_OFFSET = TILE_K1_KREST_OFFSET + TILE_K1_KREST_BYTES;
    static constexpr uint64_t TILE_K1_AIC_BUNDLE_BYTES =
        TILE_K1_AQK_BYTES + TILE_K1_QDEC_BYTES + TILE_K1_KREST_BYTES + TILE_K1_NEGW_BYTES;  // 57,344 B

    // AIV Stage 2 inputs immediately following AIC bundle
    static constexpr uint64_t TILE_K1_UINIT_BYTES = KDA_CHUNK * KDA_D * sizeof(bf16);          // 16,384 B
    static constexpr uint64_t TILE_K1_GT_BYTES = KDA_D * sizeof(float);                        // 512 B
    static constexpr uint64_t TILE_K1_UINIT_OFFSET = TILE_K1_AIC_BUNDLE_BYTES;                 // 57,344 B
    static constexpr uint64_t TILE_K1_GT_OFFSET = TILE_K1_UINIT_OFFSET + TILE_K1_UINIT_BYTES;  // 73,728 B
    static constexpr uint64_t TILE_K1_BYTES_PER_CHUNK =
        TILE_K1_AIC_BUNDLE_BYTES + TILE_K1_UINIT_BYTES + TILE_K1_GT_BYTES;  // 74,240 B

    // Bounded LLC-resident ring window for long-context Split execution:
    //   1,600 tiles * 74,240 B = 118,784,000 B (~113.3 MB < 50% of 256 MB LLC,
    //   and total workspace < 128 MB so Python _WORKSPACE_CACHE caches & reuses it!).
    static constexpr uint64_t MAX_SPLIT_WINDOW_TILES = 1600ull;
    // Un-windowed K1/K2 benchmark hook ceiling (covers up to B=8, T=8192, H=12 = 12,384 tiles).
    static constexpr uint64_t MAX_UNWINDOWED_BENCH_TILES = 12800ull;
    static constexpr uint64_t STATE_CARRY_FP32_BYTES_PER_CHAIN =
        static_cast<uint64_t>(KDA_D) * KDA_D * sizeof(float);  // 65,536 B
};
static_assert((KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK % 128) == 0);

inline bool prefer_split_prefill(int64_t T_total, int64_t H, int64_t N, int32_t num_ai_cores, bool is_varlen = false)
{
    const int64_t cores = (num_ai_cores > 0 && static_cast<uint32_t>(num_ai_cores) <= ASCEND_MAX_CORES)
                              ? static_cast<int64_t>(num_ai_cores)
                              : static_cast<int64_t>(ASCEND_GRID_SHAPE);
    const int64_t denom_n = (N > 0) ? N : 1;
    const int64_t n_chains = denom_n * H;
    const int64_t approx_k1_chunks =
        ((T_total + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK)) * H;
    if (approx_k1_chunks <= cores) {
        return false;
    }
    if (is_varlen && denom_n > 2) {
        return (denom_n <= 64) && ((n_chains * 2) <= cores);
    }
    return (n_chains * 2) <= cores;
}

// Analytical cost model for McNaughton Preemptive Time-Sliced Persistent Fused:
//   When multi-wave Fixed batches (n_chains > cores) leave tail cores idle, slicing
//   chains across K time windows (carrying exact FP32 [128,128] state across rounds)
//   eliminates wave quantization & phase-lockstep resonance across 28 and 32 AICs!
inline uint32_t select_fused_preemptive_slices(int64_t n_chains, int64_t t_seq_tiles, int32_t num_ai_cores)
{
    const int64_t cores = (num_ai_cores > 0 && static_cast<uint32_t>(num_ai_cores) <= ASCEND_MAX_CORES)
                              ? static_cast<int64_t>(num_ai_cores)
                              : static_cast<int64_t>(ASCEND_GRID_SHAPE);
    if (n_chains <= cores || t_seq_tiles < 32 || (n_chains % cores) == 0) {
        return 1u;
    }

    const int64_t full_waves = n_chains / cores;
    const int64_t rem_chains = n_chains % cores;
    const int64_t base_rounds = full_waves + 1;
    const bool tail_vslice_fast =
        (rem_chains * t_seq_tiles <= 1280) && (rem_chains * 2 <= cores) && (rem_chains * 4 > cores);
    const int64_t tail_chunk_10ns = tail_vslice_fast ? ((t_seq_tiles <= 32) ? 265 : 285) : 305;
    const int64_t base_cost_10ns = full_waves * t_seq_tiles * 305 + t_seq_tiles * tail_chunk_10ns;

    const int64_t extra_round_10ns = (n_chains * t_seq_tiles > 6400) ? 2100 : 500;
    int64_t best_cost_10ns = base_cost_10ns;
    uint32_t best_k = 1u;

    for (uint32_t k = 2u; k <= 7u; ++k) {
        const int64_t k64 = static_cast<int64_t>(k);
        const int64_t w = (t_seq_tiles + k64 - 1) / k64;
        if (w < 16) continue;
        const int64_t k_eff = (t_seq_tiles + w - 1) / w;
        const int64_t total_tasks = n_chains * k_eff;
        const int64_t rounds = (total_tasks + cores - 1) / cores;
        if (rounds > 28 || rounds <= base_rounds) continue;

        int64_t cost_10ns = (rounds - base_rounds) * extra_round_10ns;
        const int64_t last_chunks = t_seq_tiles - (k_eff - 1) * w;
        const int64_t last_slice_start = n_chains * (k_eff - 1);
        for (int64_t r = 0; r < rounds; ++r) {
            const int64_t t_begin = r * cores;
            const int64_t round_max_chunks = (t_begin < last_slice_start) ? w : last_chunks;
            cost_10ns += round_max_chunks * 305;
        }
        if (cost_10ns * 1000 < base_cost_10ns * 970 && cost_10ns < best_cost_10ns) {
            best_cost_10ns = cost_10ns;
            best_k = k;
        }
    }
    return best_k;
}

inline int64_t compute_kda_ascend_workspace_size(int64_t T_total, int64_t H, int64_t N, int32_t num_ai_cores,
                                                 int32_t exec_path)
{
    const int64_t denom_n = (N > 0) ? N : 1;
    const int64_t n_chains = (denom_n * H > 0) ? (denom_n * H) : 1;
    const uint64_t n_chains_u = static_cast<uint64_t>(n_chains);
    const uint64_t meta_bytes = KdaWorkspaceOffsets::meta_bytes(n_chains_u);
    const uint64_t carry_bytes =
        KdaWorkspaceOffsets::align_up(n_chains_u * KdaWorkspaceOffsets::STATE_CARRY_FP32_BYTES_PER_CHAIN);

    const int64_t t_seq_approx = (T_total > 0) ? (T_total / denom_n) : 0;
    const int64_t t_seq_tiles_approx =
        (t_seq_approx > 0) ? ((t_seq_approx + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK))
                           : 0;
    const bool split_pref = prefer_split_prefill(T_total, H, denom_n, num_ai_cores, false);
    const uint32_t fused_slices = select_fused_preemptive_slices(n_chains, t_seq_tiles_approx, num_ai_cores);
    const bool recurrent_fallback_split = (exec_path == static_cast<int32_t>(KdaExecPath::Recurrent)) && split_pref &&
                                          (t_seq_approx > static_cast<int64_t>(RECURRENT_MAX_T_SEQ));

    const uint64_t total_tiles_per_head = static_cast<uint64_t>(
        (T_total + static_cast<int64_t>(KDA_CHUNK) - 1) / static_cast<int64_t>(KDA_CHUNK) + denom_n);
    const uint64_t full_tiles = static_cast<uint64_t>(H > 0 ? H : 1) * total_tiles_per_head;
    const uint64_t min_win_tiles = (KdaWorkspaceOffsets::MAX_SPLIT_WINDOW_TILES > n_chains_u)
                                       ? KdaWorkspaceOffsets::MAX_SPLIT_WINDOW_TILES
                                       : n_chains_u;

    // 1. Standalone K1 / K2 benchmark hooks require un-windowed full tile workspace.
    if (exec_path == static_cast<int32_t>(KdaExecPath::SplitStage1Only) ||
        exec_path == static_cast<int32_t>(KdaExecPath::SplitStage2Only)) {
        return static_cast<int64_t>(meta_bytes + full_tiles * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK);
    }

    // 2. Explicit SplitVSliced (exec_path == 2):
    //    - Up to MAX_UNWINDOWED_BENCH_TILES (or N > 64 where Varlen runs unwindowed), allocate full_tiles + carry.
    //    - Otherwise cap tile allocation at max(MAX_SPLIT_WINDOW_TILES, n_chains) + carry!
    if (exec_path == static_cast<int32_t>(KdaExecPath::SplitVSliced)) {
        const uint64_t alloc_tiles = (denom_n > 64 || full_tiles <= KdaWorkspaceOffsets::MAX_UNWINDOWED_BENCH_TILES)
                                         ? full_tiles
                                         : min_win_tiles;
        return static_cast<int64_t>(meta_bytes + alloc_tiles * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK +
                                    carry_bytes);
    }

    // 3. Explicit Fused (exec_path == 1): allocate lightweight FP32 carry only when sliced (<= 6.2 MB for B<=8).
    if (exec_path == static_cast<int32_t>(KdaExecPath::Fused)) {
        if (fused_slices > 1u) {
            return static_cast<int64_t>(meta_bytes + carry_bytes);
        }
        return static_cast<int64_t>(meta_bytes);
    }

    // 4. Auto (exec_path == 0) or Recurrent fallback:
    if ((exec_path == static_cast<int32_t>(KdaExecPath::Auto) && split_pref) || recurrent_fallback_split) {
        const uint64_t alloc_tiles = (full_tiles <= min_win_tiles) ? full_tiles : min_win_tiles;
        const uint64_t need_carry = (full_tiles > min_win_tiles) ? carry_bytes : 0ull;
        return static_cast<int64_t>(meta_bytes + alloc_tiles * KdaWorkspaceOffsets::TILE_K1_BYTES_PER_CHUNK +
                                    need_carry);
    }

    if ((exec_path == static_cast<int32_t>(KdaExecPath::Auto) ||
         exec_path == static_cast<int32_t>(KdaExecPath::Recurrent)) &&
        fused_slices > 1u) {
        return static_cast<int64_t>(meta_bytes + carry_bytes);
    }

    return static_cast<int64_t>(meta_bytes);
}

}  // namespace kda_ascend
