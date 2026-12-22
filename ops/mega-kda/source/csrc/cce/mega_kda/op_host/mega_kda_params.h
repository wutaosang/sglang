#pragma once

#ifndef CCE_MEGA_KDA_TU_ROLE
#define CCE_MEGA_KDA_TU_ROLE 0
#endif

#include <cstddef>
#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASCC_DEVICE__)
#define MKDA_GM __gm__
#define MKDA_FN __aicore__
#else
#define MKDA_GM
#define MKDA_FN
#endif

namespace megakda {

static constexpr uint32_t HEAD_DIM = 128u;
static constexpr uint32_t HEAD_DIM_HALF = 64u;
static constexpr uint32_t FRACTAL_W = 16u;
static constexpr uint32_t FRACTAL_ELEMS = 256u;
static constexpr uint32_t CONV_K = 4u;
static constexpr uint32_t MAX_CORES = 32u;
static constexpr uint32_t MAX_S = 16u;       // Supports S=1..16 (standard MTP decode S=8)
static constexpr uint32_t MAX_N = 96u;       // Supports N=1..96 (TP16/8/4/2 & DP8/EP64-DP64 TP1=96!)
static constexpr uint32_t VEC_F32 = 64u;     // 256B vector = 64 FP32 lanes
static constexpr uint32_t VEC_BF16 = 128u;   // 256B vector = 128 BF16 lanes

// Single-source host validation contract for KDA decay lower_bound in [-5, 0]
static constexpr double LOWER_BOUND_MIN = -5.0;
static constexpr double LOWER_BOUND_MAX =  0.0;
constexpr bool is_valid_lower_bound(double lb) {
    return (lb >= LOWER_BOUND_MIN) && (lb <= LOWER_BOUND_MAX);
}

enum ConvWeightLayout : uint32_t {
    CONV_LAYOUT_3_N_4_D = 0u,  // [3, N, 4, 128] (inner [4, 128] contiguous; branch stride = conv_branch_stride_elems)
    CONV_LAYOUT_4_3P    = 1u,  // [4, 3*P_conv] contiguous (branch stride = conv_branch_stride_elems)
    CONV_LAYOUT_3_4_D   = 2u,  // [3, 4, 128] head-shared contiguous
    CONV_LAYOUT_3_N_D_4 = 3u,  // Physical [3, N_conv, 128, 4] BF16 (raw [3*P,1,4], [3*P,4], [3,N,128,4], strided [3,N,4,128] (4*P,512,1,4), strided [4,3*P] (1,4))
};

enum GateMode : uint32_t {
    GATE_MODE_FULL_Z      = 0u,  // Internal full [P, H] W_z GEMM
    GATE_MODE_EXT_PRECOMP = 1u,  // External precomputed [B, S, P] BF16 output_gate
    GATE_MODE_LOW_RANK_AB = 2u,  // Fused 2-stage low-rank BF16: ga=hidden@W_ga^T, gate=ga@W_gb^T
};

// Runtime flags
static constexpr uint32_t MKDA_FLAG_L2_WEIGHT_PERSIST  = 1u << 0;
static constexpr uint32_t MKDA_FLAG_STATE_L2_NORMAL    = 1u << 1;
static constexpr uint32_t MKDA_FLAG_DISABLE_BAL28_M1   = 1u << 2;
static constexpr uint32_t MKDA_FLAG_DISABLE_HP_STREAM  = 1u << 3;
static constexpr uint32_t MKDA_FLAG_USE_HP_STREAM      = 1u << 4;
static constexpr uint32_t MKDA_FLAG_USE_HP_STREAM_DUAL_M = 1u << 5;
static constexpr uint32_t MKDA_FLAG_HP_PANELS_SHIFT    = 8u;
static constexpr uint32_t MKDA_FLAG_HP_PANELS_MASK     = 0xFu << MKDA_FLAG_HP_PANELS_SHIFT;

// Index / accepted-token INT64 dtype bitmask flags (zero-copy native int32/int64 on-device!)
static constexpr uint32_t MKDA_I64_CONV_IDX   = 1u << 0;
static constexpr uint32_t MKDA_I64_SSM_IDX    = 1u << 1;
static constexpr uint32_t MKDA_I64_CONV_ACC   = 1u << 2;
static constexpr uint32_t MKDA_I64_NUM_ACC    = 1u << 3;
static constexpr uint32_t MKDA_I64_INIT_IDX   = 1u << 4;
static constexpr uint32_t MKDA_I64_RING_IDX   = 1u << 5;
static constexpr uint32_t MKDA_I64_TRACK_IDX  = 1u << 6;
static constexpr uint32_t MKDA_I64_TRACK_STEP = 1u << 7;
static constexpr uint32_t MKDA_I64_QSTART_LOC = 1u << 8;
static constexpr uint32_t MKDA_I64_SEQ_GATHER_SRC = 1u << 9;
static constexpr uint32_t MKDA_I64_SEQ_GATHER_DST = 1u << 10;

// Sequence-level KDA-TP pre/post gather flags (MegaKdaParams::seq_gather_flags)
static constexpr uint32_t MKDA_SG_SRC_IS_BF16 = 1u << 0;

// Compile-time isolation guard: ALL 18 baseline RC5 TUs compile with MKDA_ENABLE_SEQ_GATHER=0
// (bit-identical .o SHA256 & 448B MegaKdaParams -> guaranteed 0.00 us old-path regression).
// Dedicated *_sg TUs pass -DCCE_MEGA_KDA_ENABLE_SEQ_GATHER=1 (MKDA_ENABLE_TP=0, bit-identical to v6.6-RC1).
// Dedicated *_tp TUs pass -DCCE_MEGA_KDA_ENABLE_SEQ_GATHER=1 -DCCE_MEGA_KDA_ENABLE_TP=1.
// Host C++ sees the full struct whose leading 448B / 512B layouts are byte-for-byte identical.
#if defined(CCE_MEGA_KDA_ENABLE_SEQ_GATHER)
#define MKDA_ENABLE_SEQ_GATHER (CCE_MEGA_KDA_ENABLE_SEQ_GATHER != 0)
#elif defined(CCE_MEGA_KDA_WEIGHT_MXFP8)
#define MKDA_ENABLE_SEQ_GATHER 0
#else
#define MKDA_ENABLE_SEQ_GATHER 1
#endif

#if defined(CCE_MEGA_KDA_ENABLE_TP)
#define MKDA_ENABLE_TP (CCE_MEGA_KDA_ENABLE_TP != 0)
#elif defined(CCE_MEGA_KDA_WEIGHT_MXFP8)
#define MKDA_ENABLE_TP 0
#else
#define MKDA_ENABLE_TP 1
#endif

// Dedicated TP-generalization TU flag (mxfp8_lr_{nz,nd}_n12_tp_gen, T032):
// Isolates non-B128-S6 TP8 fast paths (B=128 S=4, S=8, etc.) in their own lean ELFs
// so the v6.6-RC11 B=128 S=6 n12_tp TU keeps 100% identical SASS and L1I layout.
#if defined(CCE_MEGA_KDA_TP_GEN)
#define MKDA_ENABLE_TP_GEN (CCE_MEGA_KDA_TP_GEN != 0)
#else
#define MKDA_ENABLE_TP_GEN 0
#endif

// Symmetric buffer header magic & layout indices (stored as 16 x uint64 at byte offset 0 of each rank's sym buf):
//   [0]=magic ("KDATPSYM"), [1..2]=off_x_fp8[0..1], [3..4]=off_x_sc[0..1],
//   [5..6]=off_partial[0..1], [7..8]=off_sig[0..1], [9]=max_local_tokens, [10]=hidden_size, [11]=world_size
static constexpr uint64_t KDA_TP_SYM_MAGIC = 0x4B4441545053594DULL;
static constexpr uint32_t KDA_TP_MAX_WORLD = 8u;

#if defined(CCE_MEGA_KDA_T033_DIAG) && (CCE_MEGA_KDA_T033_DIAG == 1)
#define MKDA_T033_DIAG 1
static constexpr uint64_t T033_DIAG_MAGIC      = 0x5430333344494147ULL;
static constexpr uint64_t T033_DIAG_SKIP_AG    = 1ull << 0;
static constexpr uint64_t T033_DIAG_SKIP_PC    = 1ull << 1;
static constexpr uint64_t T033_DIAG_SKIP_RS    = 1ull << 2;
static constexpr uint64_t T033_DIAG_CALIB_SYNC = 1ull << 3;
static constexpr uint64_t T033_DIAG_RECORD_TS  = 1ull << 4;
static constexpr uint64_t T033_DIAG_SAVE_SNAP  = 1ull << 5;
static constexpr uint64_t T033_DIAG_TS_OFF_B   = 4096ull;
static constexpr uint64_t T033_DIAG_TS_STEP_B  = 96ull * 32ull * 8ull;
static constexpr uint64_t T033_DIAG_SNAP_OFF_B = 4ull * 1024ull * 1024ull;
#else
#define MKDA_T033_DIAG 0
#endif

// CommitReplaySsmParams INT64 dtype bitmask flags
static constexpr uint32_t COMMIT_I64_SSM_IDX    = 1u << 0;
static constexpr uint32_t COMMIT_I64_ACCEPT_LEN = 1u << 1;
static constexpr uint32_t COMMIT_I64_RING_IDX   = 1u << 2;
static constexpr uint32_t COMMIT_I64_TRACK_IDX  = 1u << 3;
static constexpr uint32_t COMMIT_I64_TRACK_STEP = 1u << 4;

static constexpr uint32_t MAX_HEAD_PANELS = 6u;

MKDA_FN static inline constexpr uint32_t mkda_gcd(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline constexpr uint32_t mkda_ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static inline constexpr uint32_t mkda_ceil_align(uint32_t a, uint32_t b) {
    return ((a + b - 1u) / b) * b;
}

static inline constexpr uint64_t mkda_align_up_64(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}

// Ultra-compact v4 Workspace Layout (all sub-buffers 512-byte aligned):
//   Per-slot ping-pong buffers (num_slots = 1 for G==1, 2 for G>=2):
//     - ws_q_or_gated : [group_rows, P]     BF16 (written as Q in Frontend, overwritten in-place as y_gated in Recurrent!)
//     - ws_decay      : [group_rows, P]     BF16
//     - ws_beta       : [group_rows, N_pad] BF16 (row stride = N_pad >= 16 => 32B aligned per row)
//   Shared single-slot buffers (ALWAYS 1 copy — read exclusively in Step A, written exclusively in Step B!):
//     - ws_k          : [group_rows, P]     BF16
//     - ws_v          : [group_rows, P]     BF16
//     - ws_gate       : [group_rows, P]     BF16 (ONLY allocated when !has_ext_gate!)
//     - ws_raw_qkv    : [3*N, group_rows, 128] FP32 (ONLY allocated when num_slots > 1!)
struct WorkspaceSlotLayout {
    uint64_t off_q;         // Relative to slot base
    uint64_t off_decay;     // Relative to slot base
    uint64_t off_beta;      // Relative to slot base
    uint64_t slot_bytes;
    uint64_t off_k;         // Relative to workspace base (single shared slot!)
    uint64_t off_v;         // Relative to workspace base (single shared slot!)
    uint64_t off_gate;      // Relative to workspace base (single shared slot, !has_ext_gate only!)
    uint64_t off_raw_qkv;       // Relative to workspace base (FP32 [3*N, group_rows, 128], num_slots > 1 / HP-Stream)
    uint64_t off_fa_tmp;        // Relative to workspace base (BF16 [<=128, 128] = 32 KB for distributed HP-Stream Fb)
    uint64_t off_ga_tmp;        // Relative to workspace base (BF16 [group_rows, gate_rank] for fused low-rank gate)
    uint64_t off_hidden_packed; // Relative to workspace base (BF16 [B*S, H] when 2D ragged pack active)
    uint64_t off_output_packed; // Relative to workspace base (BF16 [B*S, H] when 2D ragged unpack active)
    uint64_t off_gate_packed;   // Relative to workspace base (BF16 [B*S, P] when 2D ragged ext_gate active)
    uint64_t off_x_fp8;         // Relative to workspace base (MXFP8 [B*S, H] fp8_e4m3fn)
    uint64_t off_x_scale;       // Relative to workspace base (MXFP8 [B*S, H/32] uint8 e8m0)
    uint64_t off_yg_fp8;        // Relative to slot base (MXFP8 [group_rows, P] fp8_e4m3fn, per-slot ping-pong!)
    uint64_t off_yg_scale;      // Relative to slot base (MXFP8 [group_rows, P/32] uint8 e8m0, per-slot ping-pong!)
    uint64_t total_bytes;
};

static inline WorkspaceSlotLayout compute_workspace_layout(
    uint32_t group_rows,
    uint32_t N,
    uint32_t num_slots,
    bool has_ext_gate,
    bool need_raw_qkv = false,
    uint32_t gate_rank = 0u,
    uint32_t ragged_rows = 0u,
    uint32_t H = 0u,
    bool ragged_ext_gate = false,
    bool is_mxfp8 = false,
    uint32_t total_rows_for_x = 0u,
    bool need_x_fp8_buf = false,
    bool need_out_packed_buf = false
) {
    const uint32_t P = N * HEAD_DIM;
    const uint32_t N_pad = mkda_ceil_align(N, FRACTAL_W);
    const uint64_t mat_bytes = mkda_align_up_64(static_cast<uint64_t>(group_rows) * P * 2ull, 512ull);
    const uint64_t beta_bytes = mkda_align_up_64(static_cast<uint64_t>(group_rows) * N_pad * 2ull, 512ull);
    const bool has_lowrank_gate = (gate_rank > 0u);

    WorkspaceSlotLayout l{};
    uint64_t slot_cur = 0ull;
    l.off_q     = slot_cur; slot_cur += mat_bytes;
    l.off_decay = slot_cur; slot_cur += mat_bytes;
    l.off_beta  = slot_cur; slot_cur += beta_bytes;
    // When fused low-rank gate is active, Step A writes ws_gate[other] concurrently with AIV reading
    // ws_gate[cur] for G >= 2 -> place ws_gate per-slot inside slot_base for zero-race ping-pong!
    if (has_lowrank_gate) {
        l.off_gate = slot_cur;
        slot_cur += mat_bytes;
    }
    if (is_mxfp8) {
        l.off_yg_fp8   = slot_cur;
        slot_cur += mkda_align_up_64(static_cast<uint64_t>(group_rows) * P, 512ull);
        l.off_yg_scale = slot_cur;
        slot_cur += mkda_align_up_64(static_cast<uint64_t>(group_rows) * (P >> 5), 512ull);
    }
    l.slot_bytes = mkda_align_up_64(slot_cur, 512ull);

    uint64_t cur = l.slot_bytes * static_cast<uint64_t>(num_slots);
    l.off_k = cur; cur += mat_bytes;
    l.off_v = cur; cur += mat_bytes;
    if (!has_ext_gate && !has_lowrank_gate) {
        l.off_gate = cur;
        cur += mat_bytes;
    } else if (has_ext_gate) {
        l.off_gate = 0ull;
    }
    if (num_slots > 1u || need_raw_qkv) {
        l.off_raw_qkv = cur;
        uint64_t raw_qkv_bytes =
            mkda_align_up_64(static_cast<uint64_t>(group_rows) * (3ull * P) * sizeof(float), 512ull);
        if (is_mxfp8 && (N == 12u) && (num_slots == 1u) && (group_rows > 256u) && (group_rows <= 384u)) {
            // TP8 (N=12) G==1 (e.g. B=43..64 S=6) 100% 2-BF16 CubeH0 scratch (1 L2-hot slot:
            //   xkq <= 6.0 MiB + uw <= 4.5 MiB + am <= 0.375 MiB = +10.875 MiB max;
            //   N!=12, BF16, B<=32 S=6, B=128/256 S=6, and B=256 S=1 remain +0 B; zero ABI change!)
            raw_qkv_bytes +=
                mkda_align_up_64(64ull * 12ull * 8192ull, 512ull) +
                mkda_align_up_64(static_cast<uint64_t>(group_rows) * 12ull * 2ull * HEAD_DIM * sizeof(float), 512ull) +
                mkda_align_up_64(64ull * 12ull * 128ull * sizeof(float), 512ull);
        } else if (is_mxfp8 && (N == 12u) && (num_slots > 1u) && (group_rows >= 64u) && (group_rows <= 384u)) {
            // TP8 (N=12) multi-group Phase-Separated QKVx4 + L2-Hot 2-Slot CubeH0 workspace (B_g <= 64 -> <= 768 items/slot):
            //   4x raw + 2x (KQ2: 6 MiB + UW: 4.5 MiB + AM: 0.75 MiB + v_fb) <= 39.43 MiB (<= 41.25 MiB reserved), zero-ABI!
            constexpr uint64_t N12_CH0_SLOT_BYTES = 768ull * (8192ull + 8192ull + 7168ull);
            raw_qkv_bytes += mkda_align_up_64(2ull * N12_CH0_SLOT_BYTES, 512ull);
        }
        cur += raw_qkv_bytes;
        l.off_fa_tmp = cur;
        const uint64_t fa_tmp_rows = (group_rows > 128u) ? static_cast<uint64_t>(group_rows) : 128ull;
        cur += mkda_align_up_64(fa_tmp_rows * HEAD_DIM * 2ull, 512ull);  // 32 KB (<=128r) / 64 KB (<=256r) for HP-Stream Fb
    } else {
        l.off_raw_qkv = 0ull;
        l.off_fa_tmp = 0ull;
    }
    if (has_lowrank_gate) {
        l.off_ga_tmp = cur;
        cur += mkda_align_up_64(static_cast<uint64_t>(group_rows) * static_cast<uint64_t>(gate_rank) * 2ull, 512ull);
    } else {
        l.off_ga_tmp = 0ull;
    }
    if ((ragged_rows > 0u || need_out_packed_buf) && H > 0u) {
        const uint32_t out_rows = (ragged_rows > 0u) ? ragged_rows : total_rows_for_x;
        const uint64_t io_bytes = mkda_align_up_64(static_cast<uint64_t>(out_rows) * H * 2ull, 512ull);
        if (ragged_rows > 0u && !is_mxfp8) {
            l.off_hidden_packed = cur; cur += io_bytes;
        }
        l.off_output_packed = cur; cur += io_bytes;
        if (ragged_rows > 0u && ragged_ext_gate) {
            l.off_gate_packed = cur;
            cur += mkda_align_up_64(static_cast<uint64_t>(ragged_rows) * P * 2ull, 512ull);
        } else {
            l.off_gate_packed = 0ull;
        }
    } else {
        l.off_hidden_packed = 0ull;
        l.off_output_packed = 0ull;
        l.off_gate_packed   = 0ull;
    }
    if (is_mxfp8 && need_x_fp8_buf && H > 0u) {
        const uint64_t x_rows = (total_rows_for_x > 0u) ? static_cast<uint64_t>(total_rows_for_x)
                                                        : static_cast<uint64_t>(group_rows);
        l.off_x_fp8   = cur; cur += mkda_align_up_64(x_rows * H, 512ull);
        l.off_x_scale = cur; cur += mkda_align_up_64(x_rows * (H >> 5), 512ull);
    }
    l.total_bytes = mkda_align_up_64(cur, 512ull);
    return l;
}

// Choose optimal batch-group size (in sequences) and ping-pong slot count
// balancing extreme memory efficiency with weight-bandwidth amortization.
struct GroupSchedule {
    uint32_t group_b;       // Sequences per group
    uint32_t group_rows;    // group_b * S
    uint32_t num_groups;    // ceil_div(B, group_b)
    uint32_t num_slots;     // 1 if num_groups == 1 else 2
    uint32_t m_tile_seqs;   // Sequences per M-tile (m_tile_rows = m_tile_seqs * S <= 128)
    uint32_t m_tile_rows;   // <= 128
};

static inline GroupSchedule plan_group_schedule(
    uint32_t B,
    uint32_t S,
    uint32_t N,
    uint32_t max_group_rows_override = 0u,
    bool is_mxfp8 = false
) {
    GroupSchedule sc{};
    // Each M-tile fits <= 128 rows and keeps every sequence intact within one M-tile.
    sc.m_tile_seqs = (S <= 128u) ? (128u / S) : 1u;
    if (sc.m_tile_seqs == 0u) sc.m_tile_seqs = 1u;
    // Prefer even m_tile_seqs when possible so DUAL_DST_SPLIT_M splits cleanly across 2 AIVs.
    if (sc.m_tile_seqs > 1u && (sc.m_tile_seqs & 1u) != 0u) {
        sc.m_tile_seqs -= 1u;
    }
    sc.m_tile_rows = sc.m_tile_seqs * S;

    const uint32_t total_rows = B * S;
    // Target per-group size for full heterogeneous AIC(QKV+O_proj+Aux+Z) || AIV(Recurrent) overlap:
    //   - TP16 (N=6,  P=768):  target = 512 rows (2 slots 6.0 MB + raw_qkv 4.5 MB = 10.5 MB total! G=2..8 for mb=8..32)
    //                          and for mb=4 (512 rows), split into 2x256 (5.3 MB) so mb=4 ALSO overlaps QKV || Rec!
    //   - TP8  (N=12, P=1536): target = 256 rows (2 slots 6.0 MB + raw_qkv 4.5 MB = 10.5 MB total! G=2..8 for mb=8..32)
    //   - TP4  (N=24, P=3072): target = 256 rows (2 slots 12.0 MB + raw_qkv 9.0 MB = 21.0 MB total! G=2..4 for mb=16..32)
    uint32_t target_rows = 256u;
    if (max_group_rows_override > 0u) {
        target_rows = max_group_rows_override;
    } else if (is_mxfp8 && (N == 12u) && (total_rows > 384u) && (S >= 1u) && (S <= 6u) && (B >= 64u)) {
        // TP8 (N=12) large-batch MXFP8 (e.g. B=128/256 S=6): align group_b=64 so each group has
        //   64*12 = 768 = 12.0 exact 64-AIV waves (0 tail!), group_rows = 64*S <= 384
        //   (B=256 S=6 -> G=4x384, B=128 S=6 -> G=2x384),
        //   and 2-slot ping-pong overlaps AIC(O_proj+QKV) behind AIV(FusedConv+Rec)!
        sc.m_tile_seqs = (S <= 4u) ? 32u : 16u;
        sc.m_tile_rows = sc.m_tile_seqs * S;
        sc.group_b     = 64u;
        sc.group_rows  = sc.group_b * S;
        sc.num_groups  = mkda_ceil_div(B, sc.group_b);
        sc.num_slots   = (sc.num_groups > 1u) ? 2u : 1u;
        return sc;
    } else if (is_mxfp8 && ((N >= 48u) || (N == 12u)) && (B >= 2u) && (total_rows >= 256u) && (total_rows <= 384u)) {
        // Wave C MXFP8 Full-M (M <= 384, e.g. B=41..64 S=6, B=64 S=4, B=128 S=3):
        //   Keep G=1 single-weight-read streaming (eliminates 2.8x-3.0x G=2 double weight-read cliff!).
        //   BF16 (is_mxfp8==false) and M < 256 remain 100% untouched!
        target_rows = 384u;
    } else if (N <= 8u) {
        target_rows = (total_rows == 512u) ? 256u : 512u;
    } else if (N <= 16u) {
        target_rows = 256u;
    } else {
        // TP4 (N=24), TP2 (N=48), & DP8/EP64-DP64 TP1 (N=96):
        //   - total_rows == 256 (e.g. N=96 B=32 S=8, TP4 mb=8): G=2 x 128 rows overlaps QKV(g=1)
        //     behind Rec(g=0) (-114 us / -9.5% on N=96 B=32!).
        //   - total_rows >= 512 (e.g. N=96 B=64 S=8, TP4 mb=16/32): G>=2 x 256 rows Dual-M QKV
        //     amortizes 132-528 MB W_qkv while overlapping Step A & Step B!
        target_rows = (total_rows == 256u) ? 128u : 256u;
    }

    if (total_rows <= target_rows) {
        sc.group_b = B;
        sc.group_rows = total_rows;
        sc.num_groups = 1u;
        sc.num_slots = 1u;
    } else {
        uint32_t target_m_tiles = target_rows / sc.m_tile_rows;
        if (target_m_tiles == 0u) target_m_tiles = 1u;
        sc.group_b = target_m_tiles * sc.m_tile_seqs;
        if (sc.group_b > B) sc.group_b = B;
        sc.group_rows = sc.group_b * S;
        sc.num_groups = mkda_ceil_div(B, sc.group_b);
        sc.num_slots = (sc.num_groups > 1u) ? 2u : 1u;
    }
    return sc;
}

// Single-group (G == 1) Bal28 QKV+Aux -> L2 ws_raw_qkv -> Pure-AIV Conv1D selector
// (shared identically between Host workspace sizing and Device kernel dispatch!).
//   - m_tiles >= 2 && even (N > 32): Bal28 Dual-M reads W_qkv ONCE (2x less HBM traffic)
//   - m_tiles == 1 && N >= 48 && group_rows <= 48 (e.g. EP64-DP64 B=1..4 S=8, B=1..48 S=1):
//     27-core balanced Single-M + 1 hidden Aux core wins -9..-16 us with tiny (<=6.8 MB) L2 ws_raw_qkv!
//   - m_tiles == 1 && group_rows > 48 (B=8..16 S=8): Coop L0C->UB avoids 9-18 MB raw_qkv traffic (-8..-28 us)!
MKDA_FN static inline constexpr bool use_bal28_single_group(
    uint32_t group_m_tiles,
    uint32_t group_rows,
    uint32_t N,
    uint32_t runtime_flags
) {
    if (N <= 32u) return false;
    if (group_m_tiles >= 2u && ((group_m_tiles & 1u) == 0u)) return true;
    if (group_m_tiles == 1u && N >= 48u && group_rows <= 48u &&
        ((runtime_flags & MKDA_FLAG_DISABLE_BAL28_M1) == 0u)) {
        return true;
    }
    return false;
}

// Host-side workspace reservation check for G == 1 Head-Panel Streaming (independent of num_cores/H).
// Reserves the single-group ws_raw_qkv buffer (split internally into 2 ping-pong panel slots of
// <= N/2 heads each, so 2 * max_panel_n <= N ALWAYS fits cleanly inside ws_raw_qkv for any num_cores!).
MKDA_FN static inline constexpr bool use_head_panel_stream_ws(
    uint32_t group_m_tiles,
    uint32_t B,
    uint32_t S,
    uint32_t N,
    uint32_t runtime_flags
) {
    const bool m_ok = (group_m_tiles == 1u) ||
                      ((group_m_tiles >= 2u) && (group_m_tiles <= 4u) && (B >= 2u) && ((B * S) <= 384u));
    return m_ok && ((N >= 48u) || (N == 12u)) && (B >= 1u) && (B * S >= 1u) &&
           ((runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) == 0u);
}

// Dynamic 28-AIC / 32-AIC Wave-Aligned Head-Panel Partition for G == 1, m_tiles == 1, N >= 48:
//   Overlaps AIC QKV(p+1) with AIV [Conv1D(p) -> Recurrent(p)] (zero cross-AIV barrier via self-owned
//   (h,b) dispatch!) and overlaps last-panel QKV + O_proj(0..K-3) -> O_proj(K-2) -> O_proj(K-1)
//   directly in persistent L0C across ALL num_cores (28x256 on 28 AIC, 32x224 on 32 AIC!).
struct HeadPanelPlan {
    uint32_t enabled;
    uint32_t num_panels;
    uint32_t h_off[MAX_HEAD_PANELS + 1u];
    uint32_t max_panel_n;
    uint64_t raw_slot_bytes;
    // v6.3 Declarative Schedule Policy (zero-initialized -> BF16 & legacy callers 100% untouched!):
    uint8_t  use_zbaic;      // Zero-Barrier AIC streaming (shift inter-AIC barriers to AIV)
    uint8_t  use_p0_cal;     // Calibrated 32c P0 QKV (C30=Aux+Q_tail, C31=Gate+KV_tail)
    uint8_t  p0_sq;          // Q tail fractals stolen by Core 30 in P0
    uint8_t  p0_skv;         // K & V tail fractals stolen by Core 31 in P0
    uint8_t  max_o_chunks;   // Max O_proj streaming chunks (0 = default 2/3, 4 = full K=4 4-chunk StreamO)
    uint8_t  use_o_split;    // Single-stream dynamic-KC HasZbaicSplit O_proj (K=2, m_pad<=32)
};

MKDA_FN static inline HeadPanelPlan plan_head_panel_stream(
    uint32_t G,
    uint32_t group_m_tiles,
    uint32_t B,
    uint32_t S,
    uint32_t N,
    uint32_t H,
    uint32_t num_cores,
    uint32_t runtime_flags,
    bool is_mxfp8 = false,
    bool is_nd = false,
    bool raw_bf16 = false,
    bool is_replayssm = false
) {
    HeadPanelPlan hp{};
    hp.enabled = 0u;
    const uint32_t tok = B * S;
    const bool n12_mxfp8_ok = (N == 12u) && is_mxfp8 && (num_cores == 32u) && (B >= 2u) && (tok <= 128u);
    if (G != 1u || group_m_tiles != 1u || ((N < 48u) && (!n12_mxfp8_ok)) || B < 1u || tok < 1u || num_cores < 4u) {
        return hp;
    }
    if ((runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) != 0u) {
        return hp;
    }
    // Require sufficient AIV waves so panel overlap cleanly outweighs cross-stage sync cost:
    //   - N >= 72 (DP96): >= 1 full AIV wave (unlocks B >= 1 on 28/32 AIC, fixes B=1 legacy cliff!)
    //   - 48 <= N < 72 (TP2): >= 6 full AIV waves (B >= 8 on 28/32 AIC; avoids tiny-batch sync tax)
    //   - N == 12 MXFP8 (TP8/DCP): unlocked for B >= 2, tok <= 128 (8+4 K=2 or 4+4+4 K=3 ZBAIC+StreamO!)
    const uint32_t num_aiv = num_cores * 2u;
    const uint32_t min_waves = (N >= 72u) ? 1u : 6u;
    if ((!n12_mxfp8_ok) && (B * N < num_aiv * min_waves)) {
        return hp;
    }
    // Single-L0C balanced O_proj must fit <= 256 cols per core (H <= 7168 on 28 AIC, H <= 8192 on 32 AIC).
    const uint32_t total_o_nf = H / FRACTAL_W;
    const uint32_t max_o_nt = ((total_o_nf + num_cores - 1u) / num_cores) * FRACTAL_W;
    if (max_o_nt > 256u) {
        return hp;
    }

    const uint32_t override_k = (runtime_flags & MKDA_FLAG_HP_PANELS_MASK) >> MKDA_FLAG_HP_PANELS_SHIFT;
    uint32_t target_k = (override_k >= 3u && override_k <= MAX_HEAD_PANELS)
                            ? override_k
                            : ((N >= 72u && (B * N >= num_aiv * 4u)) ? 4u : 3u);
    if (target_k > MAX_HEAD_PANELS) target_k = MAX_HEAD_PANELS;

    // Choose half-tail balanced ideal panel width `ceil(2*N / (2*target_k - 1))` so the final Epilogue
    // panel P_{K-1} is ~half the size of earlier panels (matching O_proj = 1/3 QKV and eliminating Stage K-2
    // spikes & Epilogue tail latency on BOTH 28 AIC and 32 AIC!).
    // Then snap to exact full-AIV-wave multiples `wave_h = num_aiv / gcd(num_aiv, B)` and cap at the
    // branch-isolated 1-pass L0C ceiling `3 * ((num_cores - 1) / 3)` (27 on 28 AIC, 30 on 32 AIC):
    //   - 28 AIC, B=16, N=96: 27 + 27 + 27 + 15 (exact 24 fracs/core 1-pass QKV, zero stragglers!)
    //   - 32 AIC, B=16, N=96: 28 + 28 + 28 + 12 (exact 7+7+7+3 AIV waves, <=23 fracs/core 1-pass, tiny Epilogue!)
    //   - 28 AIC, B=16, N=48: 21 + 21 + 6       (exact 6+6+1.7 waves, <=19 fracs/core 1-pass!)
    //   - 32 AIC, B=16, N=48: 20 + 20 + 8       (exact 5+5+2 AIV waves, <=16 fracs/core 1-pass!)
    const uint32_t wave_h = num_aiv / mkda_gcd(num_aiv, B);
    const uint32_t max_p = N / 2u;
    const uint32_t denom = 2u * target_k - 1u;
    uint32_t ideal_p = (2u * N + denom - 1u) / denom;
    if (ideal_p > max_p) ideal_p = max_p;
    uint32_t panel_n = ideal_p;
    if (wave_h <= max_p) {
        const uint32_t down = (ideal_p / wave_h) * wave_h;
        const uint32_t up   = down + wave_h;
        const uint32_t k_up   = (up > 0u) ? ((N + up - 1u) / up) : 0u;
        const uint32_t k_down = (down > 0u) ? ((N + down - 1u) / down) : 0u;
        const bool exact_k_only = (N < 72u) && (override_k == 0u);
        const bool ok_up   = (up > 0u) && (up <= max_p) &&
                             (exact_k_only ? (k_up == target_k) : (k_up >= 3u && k_up <= MAX_HEAD_PANELS));
        const bool ok_down = (down > 0u) && (down <= max_p) &&
                             (exact_k_only ? (k_down == target_k) : (k_down >= 3u && k_down <= MAX_HEAD_PANELS));
        if (ok_up && ok_down) {
            const uint32_t d_up   = (k_up >= target_k) ? (k_up - target_k) : (target_k - k_up);
            const uint32_t d_down = (k_down >= target_k) ? (k_down - target_k) : (target_k - k_down);
            if (d_down != d_up) {
                panel_n = (d_down < d_up) ? down : up;
            } else {
                panel_n = ((ideal_p - down) < (up - ideal_p)) ? down : up;
            }
        } else if (ok_up) {
            panel_n = up;
        } else if (ok_down) {
            panel_n = down;
        }
    }
    const uint32_t min_br_cores = (num_cores - 1u) / 3u;
    const uint32_t max_1pass_n = min_br_cores * 3u;  // 27 on 28 AIC, 30 on 32 AIC!
    if (override_k == 0u && max_1pass_n >= 8u && panel_n > max_1pass_n &&
        ((N + max_1pass_n - 1u) / max_1pass_n) <= MAX_HEAD_PANELS) {
        panel_n = max_1pass_n;
    }
    if (panel_n > max_p) panel_n = max_p;
    if (panel_n < 1u) panel_n = 1u;

    uint32_t k = 0u;
    uint32_t cur = 0u;
    hp.h_off[0] = 0u;
    hp.max_panel_n = 0u;
    while (cur < N && k < MAX_HEAD_PANELS) {
        uint32_t rem = N - cur;
        uint32_t w = (k + 1u == MAX_HEAD_PANELS || rem <= panel_n) ? rem : panel_n;
        // Avoid an ultra-tiny last panel (< 4 heads) by merging into previous if still <= max_p
        if (rem > panel_n && (rem - panel_n) < 4u && (cur > 0u) && (rem <= max_p)) {
            w = rem;
        }
        cur += w;
        hp.h_off[k + 1u] = cur;
        if (w > hp.max_panel_n) hp.max_panel_n = w;
        k += 1u;
    }
    // v6.2 32-AIC Roofline-Optimal Regime-Adaptive Panel Schedule (N == 96, B*S <= 96, num_cores == 32):
    //   - MXFP8 (NZ & ND!) + BF16 raw_panel (Fused 3-Branch Conv + Chunkwise/BF16-Snapshot Rec):
    //       * B in [2..5]  (B=2,4 S=6): K=2  64 + 32           (2 syncs, 2 O_proj, KC=448 exact, 100% AIC-bound!)
    //       * B in [6..11] (B=8   S=6):
    //           - ReplaySSM:            K=3  40 + 40 + 16      (30c QKV 16+16 nt=256 KS=128 KC=512, 5+5+2 AIV waves!)
    //           - SchB (ReplaySSM=OFF): K=5  16 + 24 + 24 + 24 + 8 (2+3+3+3+1 exact AIV waves, 1-pass QKV, 16 us exposed tail!)
    //       * B >= 12      (B=16  S=6): K=4  24 + 28 + 28 + 16 (6+7+7+4 exact AIV waves, 1:1 AIC||AIV lockstep!)
    //   - MXFP8 Legacy / FP32 raw_panel:
    //       * B >= 12: 16 + 24 + 24 + 24 + 8 (K=5); B in [6..11] ND: 28+28+28+12; else 30+30+30+6
    //   - BF16  B in [2..16] NZ & B in [8..16] ND:  28 + 30 + 30 + 8
    //   - BF16  B in [2..7] ND:                     default 28 + 28 + 28 + 12
    // v6.3 Unified Regime-Adaptive Panel Schedule (N == 96 & TP8/DCP N == 12, tok = B*S <= 128, num_cores == 32):
    //   Buckets by B (matching AIV state-load wave count B*N/64) with expanded tok <= 128 ceiling so:
    //     - S=6 B=1..16 map 1:1 to exact RC4 WRs;
    //     - S=2..5 B=8/16 keep optimal 3/4-panel small-tail schedules (0 exposed tail regression);
    //     - B*S in (96..128] (B=17..20 S=6, B=32 S=4, B=128 S=1) eliminate the policy black hole!
    if (override_k == 0u && n12_mxfp8_ok) {
        if (tok <= 48u) {
            // TP8/DCP N=12 (P=1536, tok<=48: B=2..8 S=6, B=2..48 S=1): 8+4 K=2 (1024+512 %512==0!) + ZBAIC
            hp.h_off[0] = 0u;
            hp.h_off[1] = 8u;
            hp.h_off[2] = 12u;
            hp.max_panel_n = 8u;
            k = 2u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 2u;
        } else {
            // TP8/DCP N=12 (P=1536, tok in 49..128: B=9..20 S=6, B=64/128 S=1): 4+4+4 K=3 (512+512+512) + ZBAIC + StreamO 3ch!
            hp.h_off[0] = 0u;
            hp.h_off[1] = 4u;
            hp.h_off[2] = 8u;
            hp.h_off[3] = 12u;
            hp.max_panel_n = 4u;
            k = 3u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 3u;
        }
    } else if (override_k == 0u && is_mxfp8 && (!is_nd) && raw_bf16 && num_cores == 32u && N == 96u && B >= 1u && tok <= 128u) {
        if (B <= 3u) {
            // NZ B=1..3 (a0/a3/SchB): 56+40 K=2 + ZBAIC + P0_CAL(8,8) + single-stream HasZbaicSplit O_proj
            hp.h_off[0] = 0u;
            hp.h_off[1] = 56u;
            hp.h_off[2] = 96u;
            hp.max_panel_n = 56u;
            k = 2u;
            hp.use_zbaic   = 1u;
            hp.use_p0_cal  = 1u;
            hp.p0_sq       = 8u;
            hp.p0_skv      = 8u;
            hp.use_o_split = 1u;
        } else if (B <= 5u) {
            // NZ B=4..5:
            //   - ReplaySSM: 64+32 K=2 + ZBAIC + P0_CAL(12,10) + HasZbaicSplit O_proj
            //   - SchB:      40+32+24 K=3 + ZBAIC + HasZbaicSplit(72+24, exact 12+4 KC=768!)
            if (is_replayssm) {
                hp.h_off[0] = 0u;
                hp.h_off[1] = 64u;
                hp.h_off[2] = 96u;
                hp.max_panel_n = 64u;
                k = 2u;
                hp.use_zbaic   = 1u;
                hp.use_p0_cal  = 1u;
                hp.p0_sq       = 12u;
                hp.p0_skv      = 10u;
                hp.use_o_split = 1u;
            } else {
                hp.h_off[0] = 0u;
                hp.h_off[1] = 40u;
                hp.h_off[2] = 72u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 40u;
                k = 3u;
                hp.use_zbaic    = 1u;
                hp.max_o_chunks = 2u;
                hp.use_o_split  = 1u;
            }
        } else if (B <= 11u) {
            if (is_replayssm && B <= 8u && tok <= 48u) {
                // v6.3 NZ ReplaySSM B=6..8: 40+32+24 K=3 + HasZbaicSplit!
                hp.h_off[0] = 0u;
                hp.h_off[1] = 40u;
                hp.h_off[2] = 72u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 40u;
                k = 3u;
                hp.use_zbaic    = 1u;
                hp.max_o_chunks = 2u;
                hp.use_o_split  = 1u;
            } else if (is_replayssm) {
                // v6.3 NZ ReplaySSM B=9..11: 32+32+32 K=3 + ZBAIC + StreamO 3ch
                hp.h_off[0] = 0u;
                hp.h_off[1] = 32u;
                hp.h_off[2] = 64u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 32u;
                k = 3u;
                hp.use_zbaic = 1u;
            } else if (B == 7u) {
                // Smooth wave-minimum NZ SchB (BUG-07): 36+36+24 K=3 -> 11 waves + ZBAIC!
                hp.h_off[0] = 0u;
                hp.h_off[1] = 36u;
                hp.h_off[2] = 72u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 36u;
                k = 3u;
                hp.use_zbaic = 1u;
            } else if (B == 10u) {
                // Smooth wave-minimum NZ SchB: 32+32+32 K=3 -> exact 5+5+5=15 waves @ B=10 + ZBAIC!
                hp.h_off[0] = 0u;
                hp.h_off[1] = 32u;
                hp.h_off[2] = 64u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 32u;
                k = 3u;
                hp.use_zbaic = 1u;
            } else {
                // v6.3 NZ SchB B=6,8,9,11: 40+40+16 K=3 + ZBAIC + StreamO 3ch
                hp.h_off[0] = 0u;
                hp.h_off[1] = 40u;
                hp.h_off[2] = 80u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 40u;
                k = 3u;
                hp.use_zbaic = 1u;
            }
        } else if (is_replayssm) {
            // v6.3 NZ ReplaySSM B>=12 (tok<=128): 24+28+28+16 K=4 + ZBAIC + StreamO 3ch
            hp.h_off[0] = 0u;
            hp.h_off[1] = 24u;
            hp.h_off[2] = 52u;
            hp.h_off[3] = 80u;
            hp.h_off[4] = 96u;
            hp.max_panel_n = 28u;
            k = 4u;
            hp.use_zbaic = 1u;
        } else if (tok > 96u) {
            // High-token NZ SchB (B=17..20 S=6, S=4 B=32, S=1 B=97..128): 30+30+30+6 K=4 minimizes exposed tail!
            hp.h_off[0] = 0u;
            hp.h_off[1] = 30u;
            hp.h_off[2] = 60u;
            hp.h_off[3] = 90u;
            hp.h_off[4] = 96u;
            hp.max_panel_n = 30u;
            k = 4u;
        } else {
            // v6.3 NZ SchB B=12..31 (tok<=96): 28+32+28+8 K=4 + ZBAIC + 4-chunk StreamO
            hp.h_off[0] = 0u;
            hp.h_off[1] = 28u;
            hp.h_off[2] = 60u;
            hp.h_off[3] = 88u;
            hp.h_off[4] = 96u;
            hp.max_panel_n = 32u;
            k = 4u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 4u;
        }
    } else if (override_k == 0u && is_mxfp8 && is_nd && raw_bf16 && num_cores == 32u && N == 96u && B >= 1u && tok <= 128u) {
        // v6.3 ND Regime-Adaptive MXFP8 Declarative Policy (1-GEMM C30/31 74.4f Balance + Dual-Engine YgNZ + HasZbaicSplit!):
        if (B <= 3u) {
            // ND B=1..3: 40+32+24 K=3 + ZBAIC + HasZbaicSplit(72+24) + P0_CAL(6,12)
            hp.h_off[0] = 0u;
            hp.h_off[1] = 40u;
            hp.h_off[2] = 72u;
            hp.h_off[3] = 96u;
            hp.max_panel_n = 40u;
            k = 3u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 2u;
            hp.use_o_split  = 1u;
            hp.use_p0_cal   = 1u;
            hp.p0_sq        = 6u;
            hp.p0_skv       = 12u;
        } else if (B <= 5u) {
            // ND B=4..5 (ReplaySSM & SchB): 40+32+24 K=3 + ZBAIC + HasZbaicSplit(72+24) + P0_CAL(6,12)
            hp.h_off[0] = 0u;
            hp.h_off[1] = 40u;
            hp.h_off[2] = 72u;
            hp.h_off[3] = 96u;
            hp.max_panel_n = 40u;
            k = 3u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 2u;
            hp.use_o_split  = 1u;
            hp.use_p0_cal   = 1u;
            hp.p0_sq        = 6u;
            hp.p0_skv       = 12u;
        } else if (B <= 11u) {
            if (is_replayssm && B <= 8u && tok <= 48u) {
                // v6.3 ND ReplaySSM B=6..8: 40+32+24 K=3 + HasZbaicSplit + ZBAIC!
                hp.h_off[0] = 0u;
                hp.h_off[1] = 40u;
                hp.h_off[2] = 72u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 40u;
                k = 3u;
                hp.use_zbaic    = 1u;
                hp.max_o_chunks = 2u;
                hp.use_o_split  = 1u;
            } else if (is_replayssm) {
                hp.h_off[0] = 0u;
                hp.h_off[1] = 28u;
                hp.h_off[2] = 56u;
                hp.h_off[3] = 84u;
                hp.h_off[4] = 96u;
                hp.max_panel_n = 28u;
                k = 4u;
                hp.use_zbaic = 1u;
            } else {
                // ND SchB B=6..11: 40+40+16 K=3 (%4 ND-aligned!) + ZBAIC + StreamO 3ch (cuts 40h->16h tail, zero O0/O1/O2 stall!)
                hp.h_off[0] = 0u;
                hp.h_off[1] = 40u;
                hp.h_off[2] = 80u;
                hp.h_off[3] = 96u;
                hp.max_panel_n = 40u;
                k = 3u;
                hp.use_zbaic    = 1u;
                hp.max_o_chunks = 3u;
            }
        } else if (is_replayssm) {
            // v6.3 ND ReplaySSM B>=12 (tok<=128): 24+24+24+24 K=4 (100% KC=512 ND!) + ZBAIC
            hp.h_off[0] = 0u;
            hp.h_off[1] = 24u;
            hp.h_off[2] = 48u;
            hp.h_off[3] = 72u;
            hp.h_off[4] = 96u;
            hp.max_panel_n = 24u;
            k = 4u;
            hp.use_zbaic = 1u;
        } else if (tok > 96u) {
            // High-token ND SchB (B=17..20 S=6, S=4 B=32, S=1 B=97..128): 28+32+28+8 K=4 (%4 ND!) + ZBAIC + 4-chunk StreamO
            hp.h_off[0] = 0u;
            hp.h_off[1] = 28u;
            hp.h_off[2] = 60u;
            hp.h_off[3] = 88u;
            hp.h_off[4] = 96u;
            hp.max_panel_n = 32u;
            k = 4u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 4u;
        } else {
            // ND SchB B=12..31 (tok<=96): 40+40+16 K=3 + ZBAIC + StreamO 3ch (100% Dual-N KC=512 ND QKV!)
            hp.h_off[0] = 0u;
            hp.h_off[1] = 40u;
            hp.h_off[2] = 80u;
            hp.h_off[3] = 96u;
            hp.max_panel_n = 40u;
            k = 3u;
            hp.use_zbaic    = 1u;
            hp.max_o_chunks = 3u;
        }
    } else if (override_k == 0u && is_mxfp8 && num_cores == 32u && N == 96u && B >= 12u && tok <= 128u) {
        hp.h_off[0] = 0u;
        hp.h_off[1] = 16u;
        hp.h_off[2] = 40u;
        hp.h_off[3] = 64u;
        hp.h_off[4] = 88u;
        hp.h_off[5] = 96u;
        hp.max_panel_n = 24u;
        k = 5u;
    } else if (override_k == 0u && is_mxfp8 && is_nd && num_cores == 32u && N == 96u && B >= 6u && tok <= 128u) {
        hp.h_off[0] = 0u;
        hp.h_off[1] = 28u;
        hp.h_off[2] = 56u;
        hp.h_off[3] = 84u;
        hp.h_off[4] = 96u;
        hp.max_panel_n = 28u;
        k = 4u;
    } else if (override_k == 0u && is_mxfp8 && num_cores == 32u && N == 96u && B >= 1u && tok <= 128u) {
        hp.h_off[0] = 0u;
        hp.h_off[1] = 30u;
        hp.h_off[2] = 60u;
        hp.h_off[3] = 90u;
        hp.h_off[4] = 96u;
        hp.max_panel_n = 30u;
        k = 4u;
    } else if (override_k == 0u && (!is_mxfp8) && num_cores == 32u && N == 96u &&
               ((!is_nd && B >= 2u) || (is_nd && B >= 8u)) && (B * S) <= 96u) {
        hp.h_off[0] = 0u;
        hp.h_off[1] = 28u;
        hp.h_off[2] = 58u;
        hp.h_off[3] = 88u;
        hp.h_off[4] = 96u;
        hp.max_panel_n = 30u;
        k = 4u;
    } else if (override_k == 0u && k == 4u && max_1pass_n <= max_p &&
               N >= 72u && B >= 8u && B <= 20u && (B * S) <= 96u) {
        const uint32_t p0_w = hp.h_off[1];
        const uint32_t mid_w = max_1pass_n;
        if (mid_w > (hp.h_off[2] - hp.h_off[1]) && p0_w + 2u * mid_w < N) {
            const uint32_t new_p0 = (p0_w < 28u && (28u + 2u * mid_w + 8u) <= N) ? 28u : p0_w;
            const uint32_t new_last = N - new_p0 - 2u * mid_w;
            if (new_last >= 6u && new_last < (N - hp.h_off[3]) && ((new_last & 1u) == 0u)) {
                hp.h_off[0] = 0u;
                hp.h_off[1] = new_p0;
                hp.h_off[2] = new_p0 + mid_w;
                hp.h_off[3] = new_p0 + 2u * mid_w;
                hp.h_off[4] = N;
                hp.max_panel_n = (mid_w > new_p0) ? mid_w : new_p0;
            }
        }
    }
    const uint32_t min_k = raw_bf16 ? 2u : 3u;
    const uint32_t max_allowed_p = raw_bf16 ? N : max_p;
    if (k < min_k || hp.max_panel_n > max_allowed_p) {
        return hp;
    }

    const uint64_t rows_g = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
    // Split ws_raw_qkv ([rows_g, 3*N*128] FP32) cleanly into 2 disjoint 512B-aligned panel slots.
    const uint64_t raw_elem_bytes = raw_bf16 ? 2ull : 4ull;
    const uint64_t slot_raw = rows_g * static_cast<uint64_t>(3u * hp.max_panel_n * HEAD_DIM) * raw_elem_bytes;
    hp.raw_slot_bytes = ((slot_raw + 511ull) / 512ull) * 512ull;
    const uint64_t avail_raw = rows_g * static_cast<uint64_t>(3u * N * HEAD_DIM) * sizeof(float);
    const uint64_t avail_raw_bytes = ((avail_raw + 511ull) / 512ull) * 512ull;
    if (hp.raw_slot_bytes * 2ull > avail_raw_bytes) {
        return hp;
    }
    hp.num_panels = k;
    hp.enabled = 1u;
    return hp;
}

// Dual-M (m0 = floor(B/2)*S <= 128, m1 = ceil(B/2)*S <= 128) G == 1 Weight-Stationary
// Head-Panel Streaming planner for large-batch MXFP8 (e.g., B=32, S=6 -> 96 + 96 rows!).
// Reads all 372 MB weights ONCE while overlapping Dual-M QKV + O_proj with AIV Conv+Rec!
MKDA_FN static inline HeadPanelPlan plan_head_panel_stream_dual_m(
    uint32_t G,
    uint32_t group_m_tiles,
    uint32_t B,
    uint32_t S,
    uint32_t N,
    uint32_t H,
    uint32_t num_cores,
    uint32_t runtime_flags,
    bool is_mxfp8 = false,
    bool raw_bf16 = false
) {
    HeadPanelPlan hp{};
    hp.enabled = 0u;
    if (!is_mxfp8 || !raw_bf16 || G != 1u || group_m_tiles < 2u || group_m_tiles > 4u ||
        ((N < 48u) && !((N == 12u) && (num_cores == 32u))) || B < 2u || (B * S) > 384u || num_cores < 8u) {
        return hp;
    }
    if ((runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) != 0u) {
        return hp;
    }
    const uint32_t b0 = B / 2u;
    const uint32_t b1 = B - b0;
    const bool is_m384 = ((b0 * S) > 128u) || ((b1 * S) > 128u) || ((B * S) > 256u);
    if (b0 == 0u || b1 == 0u) {
        return hp;
    }
    if (is_m384 && !(num_cores == 32u && ((N == 96u) || (N == 12u)))) {
        return hp;
    }
    // Dual-M / Full-M persistent L0C O_proj requires max_o_nt <= 256 (m384 splits 224 -> 112+112 when m_pad*o_nt*4 > 256 KB).
    const uint32_t total_o_nf = H / FRACTAL_W;
    const uint32_t max_o_nt = ((total_o_nf + num_cores - 1u) / num_cores) * FRACTAL_W;
    if (max_o_nt > 256u) {
        return hp;
    }

    uint32_t k = 0u;
    if (is_m384 && N == 96u && num_cores == 32u) {
        // Wave C Full-M (M in (256..384], e.g. B=43..64 S=6): 16x6 K=6 (100% %4 ND-aligned!)
        hp.h_off[0] = 0u;
        hp.h_off[1] = 16u;
        hp.h_off[2] = 32u;
        hp.h_off[3] = 48u;
        hp.h_off[4] = 64u;
        hp.h_off[5] = 80u;
        hp.h_off[6] = 96u;
        hp.max_panel_n = 16u;
        k = 6u;
    } else if (N == 96u && num_cores == 32u) {
        // 20+20+20+20+16 K=5: 100% 1-pass Dual-M QKV across all 30 AICs, optimal for a0/a3/SchB!
        hp.h_off[0] = 0u;
        hp.h_off[1] = 20u;
        hp.h_off[2] = 40u;
        hp.h_off[3] = 60u;
        hp.h_off[4] = 80u;
        hp.h_off[5] = 96u;
        hp.max_panel_n = 20u;
        k = 5u;
    } else if (N == 12u && num_cores == 32u) {
        // TP8/DCP N=12 (P=1536) Dual-M (B=21..42 S=6): 4+4+4 K=3 (100% 512-aligned 512+512+512!)
        hp.h_off[0] = 0u;
        hp.h_off[1] = 4u;
        hp.h_off[2] = 8u;
        hp.h_off[3] = 12u;
        hp.max_panel_n = 4u;
        k = 3u;
    } else {
        // Generic balanced 4-panel fallback for other N >= 48 / num_cores >= 8
        const uint32_t max_p = N / 2u;
        uint32_t pn = (N + 3u) / 4u;
        if (pn > max_p) pn = max_p;
        if (pn < 1u) pn = 1u;
        uint32_t cur = 0u;
        hp.h_off[0] = 0u;
        hp.max_panel_n = 0u;
        while (cur < N && k < MAX_HEAD_PANELS) {
            uint32_t rem = N - cur;
            uint32_t w = (k + 1u == MAX_HEAD_PANELS || rem <= pn) ? rem : pn;
            cur += w;
            hp.h_off[k + 1u] = cur;
            if (w > hp.max_panel_n) hp.max_panel_n = w;
            k += 1u;
        }
    }

    if (k < 2u || hp.max_panel_n > N / 2u) {
        return hp;
    }
    const uint64_t rows_g = static_cast<uint64_t>(B) * static_cast<uint64_t>(S);
    const uint64_t raw_elem_bytes = raw_bf16 ? 2ull : 4ull;
    const uint64_t slot_raw = rows_g * static_cast<uint64_t>(3u * hp.max_panel_n * HEAD_DIM) * raw_elem_bytes;
    hp.raw_slot_bytes = ((slot_raw + 511ull) / 512ull) * 512ull;
    const uint64_t avail_raw = rows_g * static_cast<uint64_t>(3u * N * HEAD_DIM) * sizeof(float);
    const uint64_t avail_raw_bytes = ((avail_raw + 511ull) / 512ull) * 512ull;
    if (hp.raw_slot_bytes * 2ull > avail_raw_bytes) {
        return hp;
    }
    hp.num_panels = k;
    hp.enabled = 1u;
    return hp;
}

// Kernel launch parameter block (POD, passed by value to __global__ kernel)
struct MegaKdaParams {
    // Inputs / Outputs (native __gm__ on device pass, plain host ptrs on host pass — identical 8B ABI!)
    MKDA_GM const void* hidden;              // [B, S, H] BF16 ND
    MKDA_GM const void* w_qkv;               // [3*P, H]  BF16 FRACTAL_NZ
    MKDA_GM const void* w_fa;                // [128, H]  BF16 FRACTAL_NZ
    MKDA_GM const void* w_fb;                // [P, 128]  BF16 FRACTAL_NZ
    MKDA_GM const void* w_beta;              // [N, H]    BF16 FRACTAL_NZ (N_pad = ceil_align(N, 16))
    MKDA_GM const void* w_z;                 // [P, H]    BF16 FRACTAL_NZ (nullptr when HasExtGate=true)
    MKDA_GM const void* ext_output_gate;     // [B*S, P]  BF16 ND (non-null when HasExtGate=true)
    MKDA_GM const void* output_norm_weight;  // [128]     FP32
    MKDA_GM const void* w_o;                 // [H, P]    BF16 FRACTAL_NZ
    MKDA_GM const void* conv1d_weight;       // BF16 or FP32 ND (layout = conv_layout, conv_weight_is_fp32)
    MKDA_GM void* conv_state;                // [C, L, 3*P] BF16 in-place
    MKDA_GM void* recurrent_state;           // [R, N, 128, 128] FP32 in-place
    MKDA_GM const void* conv_state_indices;       // [<=B] int32 or int64
    MKDA_GM const void* ssm_state_indices;        // [<=B] or [<=B*S] int32 or int64
    MKDA_GM const void* conv_num_accepted_tokens; // [<=B] int32/int64 or nullptr (default 1)
    MKDA_GM const void* num_accepted_tokens;      // [<=B] int32/int64 or nullptr (default 0 replay / 1 legacy)
    MKDA_GM const void* A_log;               // [N] FP32 or BF16 (a_log_is_bf16)
    MKDA_GM const void* dt_bias;             // [N, 128] FP32 or BF16 (dt_bias_is_bf16)
    MKDA_GM void* output;                    // [B, S, H] BF16 ND
    MKDA_GM void* workspace;                 // Reusable workspace buffer

    // Problem dimensions
    uint32_t B;
    uint32_t S;
    uint32_t H;
    uint32_t N;
    uint32_t P;                      // N * 128
    uint32_t N_pad;                  // ceil_align(N, 16)
    uint32_t conv_state_len;         // L (>= S + 2)
    uint32_t conv_layout;            // ConvWeightLayout
    uint32_t num_cores;              // Active AIC grid dim (1..32)

    // Schedule & workspace offsets
    uint32_t group_b;
    uint32_t group_rows;
    uint32_t num_groups;
    uint32_t num_slots;
    uint32_t m_tile_seqs;
    uint32_t m_tile_rows;
    uint32_t runtime_flags;

    uint64_t ws_off_q;
    uint64_t ws_off_k;
    uint64_t ws_off_v;
    uint64_t ws_off_decay;
    uint64_t ws_off_beta;
    uint64_t ws_off_gate;
    uint64_t ws_slot_bytes;
    uint64_t ws_off_raw_qkv;
    uint64_t ws_off_fa_tmp;

    // Runtime scalars
    float scale;
    float lower_bound;
    float rms_norm_eps;
    int32_t pad_slot_id;             // Null/padding slot threshold (idx <= pad_slot_id skipped; 0 legacy, -1 SGLang ReplaySSM)

    // Optional Standard SGLang MambaPool ReplaySSM fields (all nullptr / 0 when disabled)
    MKDA_GM void*          replayssm_rawv;            // [R_ring, N, L, 128] BF16 (in-place)
    MKDA_GM void*          replayssm_rawk;            // [R_ring, N, L, 128] BF16 (in-place)
    MKDA_GM void*          replayssm_g;               // [R_ring, N, L, 128] FP32 (in-place)
    MKDA_GM void*          replayssm_beta;            // [R_ring, N, L]      FP32 (in-place)
    MKDA_GM const void*    replayssm_ring_indices;    // [<=B] INT32/INT64 (nullptr -> reuse ssm_state_indices)
    MKDA_GM const void*    replayssm_track_indices;   // [<=B] INT32/INT64 (optional Radix extra_buffer track slot)
    MKDA_GM const void*    replayssm_steps_to_track;  // [<=B] INT32/INT64 (optional 0..acc-1 step to snapshot; <0 skip)
    uint32_t               replayssm_cache_len;       // L (power-of-2 / multiple of 8, >= S)
    uint32_t               replayssm_enabled;         // 0 = Legacy Snapshot-All, 1 = Fused Lazy ReplaySSM
    uint32_t               conv_state_is_fp32;        // 0 = BF16 conv_state, 1 = FP32 conv_state, 2 = FP16 conv_state (decoupled!)
    uint32_t               rec_state_is_bf16;         // 0 = FP32 recurrent_state, 1 = BF16 recurrent_state, 2 = FP16 recurrent_state (decoupled!)

    // Outer-dim element strides (support zero-copy strided head-group views, e.g. t[:, h0:h1]!)
    uint64_t               stride_conv_slot;          // elements between slots in conv_state [C, L_conv, 3*P]
    uint64_t               stride_rec_slot;           // elements between slots in recurrent_state [R, N, 128, 128]
    uint64_t               stride_rawv_slot;          // elements between slots in replayssm_rawv [R_ring, N, L, 128]
    uint64_t               stride_rawk_slot;          // elements between slots in replayssm_rawk [R_ring, N, L, 128]
    uint64_t               stride_g_slot;             // elements between slots in replayssm_g    [R_ring, N, L, 128]
    uint64_t               stride_beta_slot;          // elements between slots in replayssm_beta [R_ring, N, L]
    uint64_t               stride_ext_gate_row;       // elements between token rows in ext_output_gate (>= P)

    // Optional Zero-Copy Dual-Pool Legacy initial state & 5D intermediate_ssm output fields
    MKDA_GM const void*    initial_state_source;      // [R_src, N, 128, 128] FP32 or BF16 read-only (== recurrent_state if single-pool)
    MKDA_GM const void*    initial_state_indices;     // [<=B] INT32/INT64 (nullptr in single-pool Legacy mode)
    uint64_t               stride_init_slot;          // elements between slots in initial_state_source
    uint64_t               stride_rec_step;           // elements between step t and t+1 when rec_state_is_5d != 0
    uint32_t               init_state_is_bf16;        // 0 = FP32 initial_state_source, 1 = BF16 initial_state_source, 2 = FP16 initial_state_source
    uint32_t               rec_state_is_5d;           // 0 = 4D [R, N, 128, 128] + [B*S] idx, 1 = 5D [R_int, L>=S, N, 128, 128] + [B] idx

    // Zero-copy BF16 scalar/vector parameter flags & multi-head-group full-weight slicing metadata
    uint32_t               a_log_is_bf16;             // 0 = FP32 A_log, 1 = BF16 A_log
    uint32_t               dt_bias_is_bf16;           // 0 = FP32 dt_bias, 1 = BF16 dt_bias
    uint32_t               norm_weight_is_bf16;       // 0 = FP32 output_norm_weight, 1 = BF16 output_norm_weight
    uint32_t               qkv_n_total;               // Total heads in w_qkv (== N normally, >= head_end for full [3*P_total, H])
    uint32_t               qkv_head_offset;           // Start head in w_qkv (0 normally, head_start for full w_qkv)
    uint32_t               w_fb_n_total;              // Total heads in w_fb (== N normally, >= head_end for full [P_total, 128])
    uint32_t               w_fb_head_offset;          // Start head in w_fb (0 normally, head_start for full w_fb)
    uint32_t               w_z_n_total;               // Total heads in w_z (== N normally, >= head_end for full [P_total, H])
    uint32_t               w_z_head_offset;           // Start head in w_z (0 normally, head_start for full w_z)
    uint32_t               w_beta_n_pad_total;        // Total N_pad in w_beta (== N_pad normally, ceil_align(N_beta, 16) for full NZ w_beta)
    uint32_t               w_beta_head_offset;        // Start head in w_beta (0 normally; ND offsets ptr directly, NZ uses head_start % 16 == 0)
    uint32_t               w_o_k_stride;              // Row element stride of w_o in ND (== P normally, >= P for strided/full [H, P_total])
    uint32_t               conv_head_offset;          // Start head in conv1d_weight (0 normally, head_start for full conv1d_weight)
    uint32_t               conv_weight_is_fp32;       // 0 = BF16 conv1d_weight, 1 = FP32 conv1d_weight
    uint32_t               conv_state_n_total;        // Total heads in conv_state (== N normally, >= head_end for full [C, L, 3*P_total])
    uint32_t               conv_state_head_offset;    // Start head in conv_state (0 normally, head_start for full conv_state)
    uint64_t               conv_branch_stride_elems;  // Elements between Q/K/V branches in conv1d_weight (4*P_conv for 3_N_*; P_conv for 4_3P)

    // Optional Fused 2-Stage Low-Rank Output Gate (ga = hidden @ w_gate_a^T [BF16], gate = ga @ w_gate_b^T [BF16])
    MKDA_GM const void*    w_gate_a;                  // [gate_rank, H] BF16 (ND or FRACTAL_NZ)
    MKDA_GM const void*    w_gate_b;                  // [P_gb, gate_rank] BF16 (ND or FRACTAL_NZ)
    uint64_t               ws_off_ga_tmp;             // Relative to workspace base: BF16 [group_rows, gate_rank]
    uint32_t               gate_rank;                 // r (multiple of 16, e.g. 64/128/256; 0 when disabled)
    uint32_t               gate_a_is_nd;              // 0 = FRACTAL_NZ, 1 = ND
    uint32_t               gate_b_is_nd;              // 0 = FRACTAL_NZ, 1 = ND
    uint32_t               w_gate_b_n_total;          // Total heads in w_gate_b (== N normally, >= head_end for full [P_total, r])
    uint32_t               w_gate_b_head_offset;      // Start head in w_gate_b (0 normally, head_start for full w_gate_b)

    // Stage 2 Fusion: native int32/int64 indices, on-device query_start_loc masking, short-index auto-pad,
    // pool-bounds safety guard, and 2D ragged hidden/output/gate in-kernel pack/unpack
    MKDA_GM const void*    query_start_loc;           // Optional [query_start_loc_b + 1] INT32/INT64
    uint32_t               idx_i64_mask;              // MKDA_I64_* bitmask
    uint32_t               conv_idx_len;              // Length of conv_state_indices (<= B)
    uint32_t               ssm_idx_len;               // Length of ssm_state_indices (<= B or <= B*S)
    uint32_t               init_idx_len;              // Length of initial_state_indices (<= B)
    uint32_t               ring_idx_len;              // Length of replayssm_ring_indices (<= B)
    uint32_t               track_idx_len;             // Length of replayssm_track_indices / steps_to_track (<= B)
    uint32_t               conv_acc_len;              // Length of conv_num_accepted_tokens (0 -> default 1)
    uint32_t               num_acc_len;               // Length of num_accepted_tokens (0 -> default 0/1)
    uint32_t               query_start_loc_b;         // B_loc = len(query_start_loc) - 1 (0 if nullptr)
    uint32_t               conv_pool_size;            // C = conv_state.size(0) (on-device OOB guard)
    uint32_t               rec_pool_size;             // R = recurrent_state.size(0) (on-device OOB guard)
    uint32_t               init_pool_size;            // R_src = initial_state_source.size(0) (on-device OOB guard)
    uint32_t               ring_pool_size;            // R_ring = replayssm_rawv.size(0) (on-device OOB guard)
    uint32_t               hidden_2d_rows;            // T > 0 when 2D ragged pack/unpack active (0 when dense 3D/uniform 2D)
    uint32_t               ext_gate_is_ragged_2d;     // 1 when ext_output_gate is 2D [T, P_g] ragged
    uint64_t               ext_gate_raw_2d_stride;    // Row stride in elements of ext_gate_raw_2d (>= P)
    MKDA_GM const void*    hidden_raw_2d;             // Original [T, H] BF16 or FP8 when hidden_2d_rows > 0
    MKDA_GM void*          output_raw_2d;             // Original [T, H] BF16 when hidden_2d_rows > 0
    MKDA_GM const void*    ext_gate_raw_2d;           // Original [T, P_g] BF16 (already head_offset-shifted) when ext_gate_is_ragged_2d != 0

    // MegaKDA v6.0 MXFP8 (W8A8) weight scales, activation scales, and workspace offsets
    MKDA_GM const void*    w_qkv_scale;               // [3*P_total, H/32] uint8/e8m0
    MKDA_GM const void*    w_fa_scale;                // [128, H/32] uint8/e8m0
    MKDA_GM const void*    w_beta_scale;              // [N_beta_total, H/32] uint8/e8m0
    MKDA_GM const void*    w_o_scale;                 // [H, P_o_total/32] uint8/e8m0
    MKDA_GM const void*    w_gate_a_scale;            // [gate_rank, H/32] uint8/e8m0
    MKDA_GM const void*    hidden_scale;              // [B*S, H/32] uint8/e8m0 (dense pre-quantized, or ws_x_scale ptr!)
    MKDA_GM const void*    hidden_scale_raw_2d;       // Original [T, H/32] uint8/e8m0 when pre-quantized 2D ragged
    uint64_t               ws_off_x_fp8;              // Relative to workspace base: [B*S, H] fp8_e4m3fn
    uint64_t               ws_off_x_scale;            // Relative to workspace base: [B*S, H/32] uint8 e8m0
    uint64_t               ws_off_yg_fp8;             // Relative to slot base: [group_rows, P] fp8_e4m3fn
    uint64_t               ws_off_yg_scale;           // Relative to slot base: [group_rows, P/32] uint8 e8m0
    uint32_t               w_o_k_offset;              // Head-group K-element offset into w_o & w_o_scale (head_start * 128)
    uint32_t               fb_is_nd;                  // Per-tensor BF16 format flag for w_fb in MXFP8 mode (0=NZ, 1=ND)
    uint32_t               hidden_is_prequant_fp8;    // 1 if caller supplied pre-quantized float8_e4m3fn hidden_states + scale
    uint32_t               mx_quant_scale_alg;        // 0 = PyTorch/OCP default floor(log2(amax))-8, 1 = ceil_pow2(amax/448)
#if MKDA_ENABLE_SEQ_GATHER
    // Optional KDA-TP fused sequence-level pre/post gather + pad/zero-mask (appended at end; nullptr/0 when disabled)
    MKDA_GM const void*    seq_gather_src;            // [B] INT32/INT64: src seq idx in hidden_raw_2d (<0 or >=B_in -> zero)
    MKDA_GM const void*    seq_gather_dst;            // [B_out] INT32/INT64: dst seq idx from packed output (<0 or >=B -> zero)
    MKDA_GM const void*    seq_pad_mask;              // Optional [B] BOOL/UINT8: non-zero -> packed[b] = 0
    MKDA_GM const void*    seq_out_zero_mask;         // Optional [B_out] BOOL/UINT8: non-zero -> output_raw_2d[i] = 0
    uint32_t               seq_gather_b_in;           // Input sequence count B_in (hidden_raw_2d has B_in * S rows)
    uint32_t               seq_gather_b_out;          // Output sequence count B_out (output_raw_2d has B_out * S rows)
    uint32_t               seq_gather_flags;          // MKDA_SG_* bitmask
    uint32_t               seq_gather_reserved;       // 8-byte alignment padding
#endif
#if MKDA_ENABLE_TP
    // Optional KDA-TP in-kernel HCCS P2P AllGather + ReduceScatter (appended after seq_gather; nullptr/0/1 when disabled)
    MKDA_GM const void*    tp_peer_sym_ptrs;          // [tp_world_size] INT64 NPU tensor: symmetric buffer base VAs per rank
    MKDA_GM void*          tp_epoch;                  // [1] INT64 NPU tensor: monotonic step counter (0 host sync, NPUGraph-safe)
    uint32_t               tp_rank;                   // Rank index in [0 .. tp_world_size - 1]
    uint32_t               tp_world_size;             // 1 = disabled, 2..8 = in-kernel P2P TP
    uint32_t               tp_b_local;                // Local input sequences per rank (hidden_raw_2d has tp_b_local * S rows)
    uint32_t               tp_b_out_local;            // Local output sequences per rank (output_raw_2d has tp_b_out_local * S rows)
#endif
};

static inline bool should_launch_stream_g1(const MegaKdaParams& p) {
    return (p.runtime_flags & MKDA_FLAG_USE_HP_STREAM) != 0u;
}

static inline bool should_launch_stream_g1_dual_m(const MegaKdaParams& p) {
    return (p.runtime_flags & MKDA_FLAG_USE_HP_STREAM_DUAL_M) != 0u;
}

static inline bool use_m384_multi_group_stream(
    uint32_t G,
    uint32_t group_rows,
    uint32_t B,
    uint32_t S,
    uint32_t N,
    uint32_t H,
    uint32_t num_cores,
    uint32_t runtime_flags,
    bool is_mxfp8,
    bool use_fused_conv,
    bool ragged_ext_gate = false,
    bool is_tp = false
) {
    if (!is_mxfp8 || !use_fused_conv || ragged_ext_gate || G < 2u || N != 12u || num_cores != 32u) {
        return false;
    }
    if ((runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) != 0u) {
        return false;
    }
    const bool ok_tp_s8 = is_tp && (S == 8u) && (group_rows == 256u) &&
                          (((B == 64u) && (G == 2u)) || ((B == 128u) && (G == 4u)));
    if (group_rows == 0u || group_rows > 384u || (!ok_tp_s8 && (B < 65u || S < 2u || S > 6u))) {
        return false;
    }
    const uint32_t total_o_nf = H / FRACTAL_W;
    const uint32_t max_o_nt = ((total_o_nf + num_cores - 1u) / num_cores) * FRACTAL_W;
    return (max_o_nt <= 256u);
}

static inline bool should_launch_m8v44_b16(const MegaKdaParams& p, bool weight_nd) {
    if (!should_launch_stream_g1(p) || should_launch_stream_g1_dual_m(p)) return false;
    if (p.num_groups != 1u || p.m_tile_seqs == 0u || p.num_slots != 1u) return false;
    if (p.rec_state_is_bf16 == 0u || p.conv_state_is_fp32 == 1u) return false;
    if (p.replayssm_enabled == 0u || p.replayssm_rawv == nullptr) return false;
    if (p.ext_gate_is_ragged_2d != 0u) return false;
#if MKDA_ENABLE_SEQ_GATHER
    if (p.seq_gather_src != nullptr || p.seq_gather_dst != nullptr) return false;
#endif
#if MKDA_ENABLE_TP
    if (p.tp_world_size > 1u) return false;
#endif
    const uint64_t rows_g = static_cast<uint64_t>(p.B) * p.S;
    const uint64_t m_pad  = ((rows_g + FRACTAL_W - 1ull) / FRACTAL_W) * FRACTAL_W;
    if (p.B < 12u || p.B > 20u || p.S < 3u || p.S > 6u || m_pad > 128ull) return false;
    if (p.N != 96u || p.N_pad != 96u || p.P != 12288u) return false;
    if (p.num_cores != 32u || p.gate_rank != 128u) return false;
    if (p.qkv_n_total != 96u || p.qkv_head_offset != 0u) return false;
    if (p.gate_a_is_nd != (weight_nd ? 1u : 0u)) return false;
    const uint64_t m8_mat_b = ((rows_g * p.P * 2ull + 511ull) & ~511ull);
    const uint64_t m8_raw_p_b = ((rows_g * 3ull * 32ull * HEAD_DIM * 2ull + 511ull) & ~511ull);
    const uint64_t avail_raw_bytes = ((rows_g * 3ull * p.P * 4ull + 511ull) & ~511ull);
    const uint64_t m8_reg_b = 2ull * m8_mat_b + avail_raw_bytes;
    const uint64_t m8_kq_slot = static_cast<uint64_t>(p.B) * 32ull * 8192ull;
    const uint64_t m8_uw_slot = static_cast<uint64_t>(p.B) * 32ull * (2ull * p.S * HEAD_DIM * 4ull);
    const uint64_t m8_am_slot = static_cast<uint64_t>(p.B) * 32ull * 1024ull;
    // Use m_pad * H (not rows_g * H) because aiv_pack_x_fp8_nd2nz writes m_pad padded rows when rows_g != m_pad!
    const uint64_t x_fp8_nz_bytes = ((m_pad * p.H + 511ull) & ~511ull);
    const uint64_t m8_need_reg =
        m8_raw_p_b + 2ull * (m8_kq_slot + m8_uw_slot + m8_am_slot) + (weight_nd ? x_fp8_nz_bytes : 0ull);
    return (p.ws_off_v == p.ws_off_k + m8_mat_b) &&
           (p.ws_off_raw_qkv == p.ws_off_v + m8_mat_b) &&
           (m8_mat_b >= m8_raw_p_b) &&
           (m8_need_reg <= m8_reg_b);
}

static inline bool should_launch_n12_mg(const MegaKdaParams& p) {
    if (!should_launch_stream_g1_dual_m(p)) return false;
    if (p.num_groups == 0u || p.m_tile_seqs == 0u || p.B == 0u || p.S == 0u) return false;
    if (p.N != 12u || p.num_cores != 32u) return false;
    if (p.ext_gate_is_ragged_2d != 0u) return false;
    if ((p.runtime_flags & MKDA_FLAG_DISABLE_HP_STREAM) != 0u) return false;
    const bool use_fused_conv =
        (p.rec_state_is_bf16 != 0u) && (p.conv_state_is_fp32 != 1u) &&
        ((p.replayssm_enabled != 0u) || (p.init_state_is_bf16 != 0u));
    if (!use_fused_conv) return false;
    if (p.num_groups > 1u && p.S >= 2u) return true;
    const uint32_t rows_g = p.B * p.S;
    const uint32_t m_pad_full = ((rows_g + FRACTAL_W - 1u) / FRACTAL_W) * FRACTAL_W;
    return (p.S >= 2u) && (m_pad_full >= 256u) && (m_pad_full <= 384u);
}

// Companion standalone multi-layer Commit/Flush parameter block (matches SGLang commit_kda_replayssm_spec_all_layers)
struct CommitReplaySsmParams {
    MKDA_GM void*          checkpoint_state;          // [num_layers, R, N, 128, 128] FP32/BF16 (in-place)
    MKDA_GM const void*    replayssm_rawv;            // [num_layers, R_ring, N, L, 128] BF16
    MKDA_GM const void*    replayssm_rawk;            // [num_layers, R_ring, N, L, 128] BF16
    MKDA_GM const void*    replayssm_g;               // [num_layers, R_ring, N, L, 128] FP32
    MKDA_GM const void*    replayssm_beta;            // [num_layers, R_ring, N, L]      FP32
    MKDA_GM const void*    ssm_state_indices;         // [B] INT32/INT64
    MKDA_GM const void*    accept_lens;               // [B] INT32/INT64
    MKDA_GM const void*    ring_indices;              // [B] INT32/INT64 (nullptr -> reuse ssm_state_indices)
    MKDA_GM const void*    track_indices;             // [B] INT32/INT64 (optional Radix extra_buffer track slot)
    MKDA_GM const void*    steps_to_track;            // [B] INT32/INT64 (optional step to snapshot; <0 skip)

    uint64_t stride_state_layer;  // elements between layers in checkpoint_state
    uint64_t stride_state_slot;   // elements between slots in checkpoint_state
    uint64_t stride_rawv_layer;
    uint64_t stride_rawv_slot;
    uint64_t stride_rawk_layer;
    uint64_t stride_rawk_slot;
    uint64_t stride_g_layer;
    uint64_t stride_g_slot;
    uint64_t stride_beta_layer;
    uint64_t stride_beta_slot;

    uint32_t num_layers;
    uint32_t B;
    uint32_t N;
    uint32_t cache_len;           // L (multiple of 8)
    int32_t  null_block_id;       // slots <= null_block_id skipped (default -1)
    uint32_t num_cores;           // AIC grid dim (runs 2*num_cores AIVs)
    uint32_t state_is_bf16;       // 0 = FP32 checkpoint_state, 1 = BF16 checkpoint_state, 2 = FP16 checkpoint_state
    uint32_t idx_i64_mask;        // COMMIT_I64_* bitmask (native int32/int64)
};

}  // namespace megakda
