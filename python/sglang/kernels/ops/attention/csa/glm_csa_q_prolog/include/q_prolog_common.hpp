#pragma once

#include <cstdint>
#include <type_traits>

#include "c_api/asc_simd.h"

namespace q_prolog_dg {

// ============================================================================
// Ascend 950DT (dav-3510) hardware topology & MXFP8 geometry
// Primitives and constants mirror DeepGEMM-Ascend (common.hpp, tile_ptr.hpp,
// ascend/copy.hpp, ascend/sync.hpp).
// ============================================================================

inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;  // 64 Vector Cores
inline constexpr uint32_t kL1SizeBytes = 512 * 1024;
inline constexpr uint32_t kL0ASizeBytes = 64 * 1024;
inline constexpr uint32_t kL0BSizeBytes = 64 * 1024;
inline constexpr uint32_t kL0CSizeBytes = 256 * 1024;
inline constexpr uint32_t kUBSizeBytes = 256 * 1024;
inline constexpr uint32_t kUBUsableBytes = 244 * 1024;

inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kVectorBytes = 256;
inline constexpr uint32_t kVL_b8 = kVectorBytes / sizeof(uint8_t);       // 256 FP8 lanes
inline constexpr uint32_t kVL_b16 = kVectorBytes / sizeof(bfloat16_t);   // 128 BF16 lanes
inline constexpr uint32_t kVL_b32 = kVectorBytes / sizeof(float);        // 64 FP32 lanes

inline constexpr uint32_t kFracMN = 16;          // NZ fractal M/N rows
inline constexpr uint32_t kMxBlockSize = 32;     // MXFP8 group_size = 32
inline constexpr uint32_t kMxSfDivisor = 64;     // 2 adjacent UE8M0 scales packed per uint16/int16
inline constexpr uint32_t kMxSfFractalPairs = 16;  // NZ fractal inner dim: 16 int16 SF pairs = 32B
inline constexpr uint32_t kMxAddrDiv = 16;       // L0 MX scale address divisor
inline constexpr uint32_t kMinFp8SfExp = 105;    // 2^(105-127) = 2^-22 floor (matches DeepGEMM-Ascend)
inline constexpr uint64_t kL2BypassThresholdBytes = 96ULL * 1024ULL * 1024ULL;

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ constexpr auto align_up(T1 a, T2 b) -> decltype(a + b) {
    return ((a + b - 1) / b) * b;
}

template <typename T>
__aicore__ constexpr uint32_t get_frac_k() {
    return 32u / static_cast<uint32_t>(sizeof(T));  // 32 for fp8/u8, 16 for bf16, 8 for fp32
}

// ============================================================================
// Address-space typed buffer handles (aligned with DeepGEMM-Ascend tile_ptr.hpp)
// ============================================================================

template <typename T, typename DstT>
struct cvt_pointee {
    using type = DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__gm__ T*, DstT> {
    using type = __gm__ DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__cbuf__ T*, DstT> {
    using type = __cbuf__ DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__ca__ T*, DstT> {
    using type = __ca__ DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__cb__ T*, DstT> {
    using type = __cb__ DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__cc__ T*, DstT> {
    using type = __cc__ DstT*;
};
template <typename T, typename DstT>
struct cvt_pointee<__ubuf__ T*, DstT> {
    using type = __ubuf__ DstT*;
};

template <typename PtrT, typename ElemT>
struct OperandTile {
    uintptr_t addr;
    uint64_t shape_mn;
    uint64_t shape_k;

    constexpr __aicore__ OperandTile(uint64_t mn, uint64_t k, uintptr_t base = 0)
        : addr(base), shape_mn(mn), shape_k(k) {}

    template <typename DstT = ElemT>
    __aicore__ typename cvt_pointee<PtrT, DstT>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, DstT>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const {
        return shape_mn * shape_k * sizeof(ElemT);
    }

    constexpr __aicore__ uintptr_t offset(uint32_t n) const {
        return addr + static_cast<uintptr_t>(n) * static_cast<uintptr_t>(size_per_stage());
    }

    constexpr __aicore__ OperandTile operator[](uint32_t i) const {
        return OperandTile(shape_mn, shape_k, offset(i));
    }

    constexpr __aicore__ OperandTile as_mad_aligned(uint64_t mn, uint64_t k) const {
        constexpr uint32_t kFracK = get_frac_k<ElemT>();
        return OperandTile(align_up(mn, static_cast<uint64_t>(kFracMN)),
                           align_up(k, static_cast<uint64_t>(kFracK)),
                           addr);
    }
};

template <typename PtrT, typename ElemT>
struct ResultTile {
    uintptr_t addr;
    uint64_t shape_m;
    uint64_t shape_n;

    constexpr __aicore__ ResultTile(uint64_t m, uint64_t n, uintptr_t base = 0)
        : addr(base), shape_m(m), shape_n(n) {}

    template <typename DstT = ElemT>
    __aicore__ typename cvt_pointee<PtrT, DstT>::type ptr() const {
        return reinterpret_cast<typename cvt_pointee<PtrT, DstT>::type>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const {
        return shape_m * shape_n * sizeof(ElemT);
    }

    constexpr __aicore__ uintptr_t offset(uint32_t n) const {
        return addr + static_cast<uintptr_t>(n) * static_cast<uintptr_t>(size_per_stage());
    }

    constexpr __aicore__ ResultTile operator[](uint32_t i) const {
        return ResultTile(shape_m, shape_n, offset(i));
    }

    constexpr __aicore__ ResultTile as_mad_aligned(uint64_t m, uint64_t n) const {
        return ResultTile(align_up(m, static_cast<uint64_t>(kFracMN)),
                          align_up(n, static_cast<uint64_t>(kFracMN)),
                          addr);
    }
};

template <typename T>
using L1Tile = OperandTile<__cbuf__ T*, T>;
template <typename T>
using L0ATile = OperandTile<__ca__ T*, T>;
template <typename T>
using L0BTile = OperandTile<__cb__ T*, T>;
template <typename T>
using L0CTile = ResultTile<__cc__ T*, T>;
template <typename T>
using UBTile = ResultTile<__ubuf__ T*, T>;

// ============================================================================
// Hardware synchronization primitives (exact DeepGEMM-Ascend sync.hpp semantics)
// ============================================================================

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kCount = 1>
__aicore__ __forceinline__ void notify(PipeEvent<kSrc, kDst> ev, uint32_t stage = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kCount; ++i) {
        asc_sync_notify(kSrc, kDst, static_cast<event_t>(ev.base + stage + i));
    }
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kCount = 1>
__aicore__ __forceinline__ void wait(PipeEvent<kSrc, kDst> ev, uint32_t stage = 0) {
#pragma unroll
    for (uint32_t i = 0; i < kCount; ++i) {
        asc_sync_wait(kSrc, kDst, static_cast<event_t>(ev.base + stage + i));
    }
}

__aicore__ __forceinline__ void set_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    asc_sync_intra_arrive(pipe, static_cast<uint8_t>(((subblock_id & 1u) << 4) | (flag_id & 0xfu)));
}

__aicore__ __forceinline__ void wait_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    if ASCEND_IS_AIV {
        asc_sync_intra_wait(pipe, static_cast<uint8_t>(flag_id & 0xfu));
    } else {
        asc_sync_intra_wait(pipe, static_cast<uint8_t>(((subblock_id & 1u) << 4) | (flag_id & 0xfu)));
    }
}

// Intra-block flag map (4-bit flag_id in [0..15]) -- v4 row-pipeline layout:
//   0..3  : Stage 4 L0C->UB epilogue stage ready / free credits (unchanged)
//   4..5  : Stage1->2 row-block READY (double buffer, AIV[PIPE_MTE3] -> AIC[PIPE_MTE2])
//   6..7  : Stage1->2 row-block FREE  (AIC[PIPE_MTE2] -> AIV[PIPE_MTE3] backpressure)
//   8..9  : Stage2->3 row-block READY (AIC[PIPE_FIX] -> AIV[PIPE_MTE2])
//   12    : Stage 1 AIV->AIC whole-stage done (legacy global-barrier path)
//   13    : Stage 2 AIC->AIV z_lora ready (legacy global-barrier path)
//   14    : Stage 3 AIV->AIC ql_fp8/ql_sf ready (both paths: feeds Barrier 3)
//   15    : Stage 4 AIC->AIV q_raw ready (fallback non-fused D path)
//   (v4.1) the Stage 4 epilogue grew to 3 UB stages: READY 0..2, FREE 3..5, so the
//   row-pipeline credits moved up to 6..11.
inline constexpr uint8_t kIntraS12ReadyBase = 6;
inline constexpr uint8_t kIntraS12FreeBase = 8;
inline constexpr uint8_t kIntraS23ReadyBase = 10;
inline constexpr uint8_t kS12PipelineStages = 2;
inline constexpr uint8_t kIntraStage1Done = 12;
inline constexpr uint8_t kIntraStage2Done = 13;
inline constexpr uint8_t kIntraStage3Done = 14;
inline constexpr uint8_t kIntraStage4GmDone = 15;

// v4 (Five-Question audit, P1-1 subset): prefill row-block pipeline activation
// threshold. When num_m_blocks >= this, Stage 2 tiles are distributed
// m-exclusive (AIC c owns m_blk = c, c+32, ...) and the Stage 1/2/3 handshakes
// degrade from whole-stage inter-AIC barriers to per-row-block intra-block
// credit flags.
//
// MEASURED ON-HW (141.61.141.54, CANN 9.3.0, 2026-12-11, template-separated
// instances): the pipeline itself is a NET LOSS on prefill --
//   T=6832:  762 vs 701 us (-8.7%),  T=13648: 1492 vs 1390 us (-7.4%)
// The barrier overlap it buys (~10-15 us) does not pay for the tile-schedule
// change (m-exclusive visit order hurts the x_fp8/w_qa L2 locality vs the
// M-grouped swizzle; A-side reloads fall out of L2 between n-tiles).
// => Default 129 = never (max m_blocks at T=16k is 128). The full mechanism
//    (kernel template + aic_stage2_gemm_pipelined + aiv_*_rowpipe) is kept and
//    verified 13/13 PASS -- flip this constant to 32 to re-enable for A-side
//    L2-locality work (see README "lessons" section).
inline constexpr uint32_t kRowPipelineMinMBlocks = 129;

// v4 (Five-Question audit #1 + #2, decode): AIV idle-core L2 warmup window.
// For decode shapes (shape_m <= this) most AIVs finish Stage 1 long before the
// Stage 2 GEMM drains; they then stream w_qb through their MTE2 into UB as
// discard loads with NORMAL L2 policy, so the Stage 4 wq_b B-side reads hit L2
// instead of HBM. Pure bandwidth play: no data is consumed, no signal is
// exchanged (cannot deadlock), and it overlaps the Stage 2 AIC window.
inline constexpr uint32_t kL2WarmupMaxM = 128;

// Inter-AIC barrier IDs (all 32 AICs participate unconditionally to prevent deadlock)
inline constexpr uint32_t kInterStage1Barrier = 0;
inline constexpr uint32_t kInterStage2Barrier = 1;
inline constexpr uint32_t kInterStage3Barrier = 2;
inline constexpr uint32_t kInterStage4Barrier = 3;

// Balanced 1D row partition across total_cores
struct CoreRowSlice {
    uint32_t row_start;
    uint32_t row_count;
};

__aicore__ __forceinline__ CoreRowSlice partition_rows(uint32_t total_m, uint32_t core_idx, uint32_t num_cores) {
    const uint32_t base = total_m / num_cores;
    const uint32_t rem = total_m % num_cores;
    if (core_idx < rem) {
        return {core_idx * (base + 1u), base + 1u};
    }
    return {rem * (base + 1u) + (core_idx - rem) * base, base};
}

// ============================================================================
// v4 row-pipeline ownership (P1-1): AIC c exclusively owns the m_blk sequence
// {c, c+32, c+64, ...} (BLOCK_M = 128 rows each). The two AIVs of block c
// produce exactly those rows for Stage 1 and consume them again in Stage 3,
// each taking one 64-row half of every m_blk. This makes both handshakes
// intra-block (no inter-AIC barrier) and lets the AIC GEMM run on block t
// while the AIVs quantize block t+1/t+2.
// ============================================================================
inline constexpr uint32_t kS2RowBlockM = 256;   // rows per owned m_blk (= kS2BlockM)
inline constexpr uint32_t kS2RowHalfM = kS2RowBlockM / 2;  // rows per AIV half-block

struct RowBlockSlice {
    uint32_t m_blk;        // owned m-block index
    uint32_t row_start;    // first row of this AIV's half inside the m_blk
    uint32_t rows;         // half-block rows (may be 0 on the tail m_blk)
    uint32_t seq;          // position of m_blk in the owning AIC's sequence
};

// m_blk sequence length owned by AIC core_id (m-exclusive distribution).
__aicore__ __forceinline__ uint32_t owned_mblk_count(uint32_t num_m_blocks, uint32_t core_id) {
    return (num_m_blocks > core_id) ? ceil_div(num_m_blocks - core_id, kNumAICores) : 0u;
}

// Half-block row slice for AIV (2*core_id + sub) on its seq-th owned m_blk.
__aicore__ __forceinline__ RowBlockSlice owned_row_block(
    uint32_t shape_m, uint32_t core_id, uint32_t sub, uint32_t seq) {
    RowBlockSlice rb{};
    rb.m_blk = core_id + seq * kNumAICores;
    const uint32_t half = sub * kS2RowHalfM;
    const uint32_t start = rb.m_blk * kS2RowBlockM + half;
    rb.row_start = (start < shape_m) ? start : shape_m;
    const uint32_t end_limit = (rb.m_blk + 1u) * kS2RowBlockM;
    const uint32_t end = (end_limit < shape_m) ? end_limit : shape_m;
    rb.rows = (rb.row_start < end) ? (end - rb.row_start) : 0u;
    rb.seq = seq;
    return rb;
}

// ============================================================================
// Workspace layout for intermediate buffers between stages 1..4 (GM/L2)
//   - x_fp8  : [T, K_a] float8_e4m3_t (1B/elem)
//   - x_sf   : [T, K_a / 64] int16_t  (K-major packed UE8M0 pairs, 2B/pair)
//   - z_lora : [T, R] bfloat16_t      (2B/elem)
//   - ql_fp8 : [T, R] float8_e4m3_t   (1B/elem)
//   - ql_sf  : [T, R / 64] int16_t    (K-major packed UE8M0 pairs, 2B/pair)
//   - q_raw  : [T, H*D] bfloat16_t    (ONLY allocated/used on generic non-512 fallback!)
// ============================================================================

struct WorkspaceOffsets {
    uint64_t x_fp8_off;
    uint64_t x_sf_off;
    uint64_t z_lora_off;
    uint64_t ql_fp8_off;
    uint64_t ql_sf_off;
    uint64_t q_raw_off;
    uint64_t total_bytes;
};

// Host+device dual-qualified (CANN 9.3 style, cf. utils/std/cmath.h ceil_div):
// called from host workspace query AND from device kernels.
__host__ __aicore__ constexpr uint64_t align_ws_512(uint64_t bytes) {
    return ((bytes + 511ULL) / 512ULL) * 512ULL;
}

__host__ __aicore__ inline WorkspaceOffsets compute_workspace_offsets(
    uint32_t shape_m, uint32_t k_a, uint32_t r_dim, uint32_t n_b, bool need_q_raw_gm) {
    WorkspaceOffsets ws{};
    uint64_t cur = 0;
    ws.x_fp8_off = cur;
    cur += align_ws_512(static_cast<uint64_t>(shape_m) * k_a);
    ws.x_sf_off = cur;
    cur += align_ws_512(static_cast<uint64_t>(shape_m) * (k_a / kMxSfDivisor) * sizeof(int16_t));
    ws.z_lora_off = cur;
    cur += align_ws_512(static_cast<uint64_t>(shape_m) * r_dim * sizeof(bfloat16_t));
    ws.ql_fp8_off = cur;
    cur += align_ws_512(static_cast<uint64_t>(shape_m) * r_dim);
    ws.ql_sf_off = cur;
    cur += align_ws_512(static_cast<uint64_t>(shape_m) * (r_dim / kMxSfDivisor) * sizeof(int16_t));
    ws.q_raw_off = cur;
    if (need_q_raw_gm) {
        cur += align_ws_512(static_cast<uint64_t>(shape_m) * n_b * sizeof(bfloat16_t));
    }
    ws.total_bytes = cur > 0 ? cur : 512ULL;
    return ws;
}

// ============================================================================
// Low-level Cube / MTE copy wrappers (exact Ascend 950 C APIs from DeepGEMM-Ascend)
// ============================================================================

__aicore__ __forceinline__ void set_mte2_nz(
    uint16_t num_batch, uint16_t dst_nz_n_stride, uint16_t dst_nz_c0_stride,
    uint16_t dst_batch_stride_blocks = 0) {
    asc_set_gm2l1_nz_para(static_cast<uint64_t>(num_batch) |
                          (static_cast<uint64_t>(dst_nz_n_stride) << 16) |
                          (static_cast<uint64_t>(dst_nz_c0_stride) << 32) |
                          (static_cast<uint64_t>(dst_batch_stride_blocks) << 48));
}

// GM K-major [MN, K] FP8 -> L1 NZ fractal tile
__aicore__ __forceinline__ void copy_gm_fp8_to_l1(
    L1Tile<float8_e4m3_t> dst,
    __gm__ float8_e4m3_t* src,
    uint64_t src_stride_elems,
    uint32_t actual_mn,
    uint32_t actual_k,
    asc_load_l2_cache_mode l2_ctrl) {
    set_mte2_nz(1, 1, static_cast<uint16_t>(dst.shape_mn), 0);
    asc_copy_gm2l1_nd2nz(dst.ptr(), src, src_stride_elems * sizeof(float8_e4m3_t),
                         l2_ctrl, actual_mn, actual_k, 0, false);
}

// GM pre-packed NZ (fractal) FP8 [k_f][n_f][16][32] -> L1 flat copy, no transform.
__aicore__ __forceinline__ void copy_gm_packed_nz_to_l1(
    L1Tile<float8_e4m3_t> dst, __gm__ float8_e4m3_t* src, uint32_t bytes) {
    // dav-3510 has no plain GM->L1 bulk copy; the Align form is a single burst.
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(dst.ptr()),
                         reinterpret_cast<__gm__ uint8_t*>(src),
                         1u, bytes, 0u, 0u, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         static_cast<uint64_t>(bytes), bytes);
}

// GM K-major [MN, K/64] int16_t (i.e. sglang [MN, K/64, 2] uint8 E8M0) -> L1 MX scale tile
// Uses asc_copy_gm2l1_dn2nz matching DeepGEMM-Ascend copy.hpp:183-190 for Major::K SF!
__aicore__ __forceinline__ void copy_gm_sf_kmajor_to_l1(
    L1Tile<int16_t> dst,
    __gm__ int16_t* src,
    uint64_t src_stride_pairs,
    uint32_t mn_elems,
    uint32_t sf_pairs,
    asc_load_l2_cache_mode l2_ctrl) {
    set_mte2_nz(1, 1, static_cast<uint16_t>(dst.shape_k), 0);
    asc_copy_gm2l1_dn2nz(dst.ptr(), src,
                         src_stride_pairs * sizeof(int16_t),
                         l2_ctrl,
                         sf_pairs,
                         mn_elems,
                         0,
                         false);
}

__aicore__ __forceinline__ void copy_l1_to_l0a_fp8(
    L0ATile<float8_e4m3_t> dst, L1Tile<float8_e4m3_t> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t kFracK = get_frac_k<float8_e4m3_t>();
    asc_copy_l12l0a(dst.ptr(), src.ptr(), mn_idx / kFracMN, k_idx / kFracK,
                    dst.shape_mn / kFracMN, dst.shape_k / kFracK,
                    src.shape_mn / kFracMN, dst.shape_mn / kFracMN);
}

__aicore__ __forceinline__ void copy_l1_to_l0b_fp8(
    L0BTile<float8_e4m3_t> dst, L1Tile<float8_e4m3_t> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t kFracK = get_frac_k<float8_e4m3_t>();
    asc_copy_l12l0b(dst.ptr(), src.ptr(), mn_idx / kFracMN, k_idx / kFracK,
                    dst.shape_mn / kFracMN, dst.shape_k / kFracK,
                    src.shape_mn / kFracMN, dst.shape_mn / kFracMN);
}

__aicore__ __forceinline__ void copy_l1_to_l0a_mx(
    L0ATile<float8_e4m3_t> l0a, L1Tile<int16_t> sf_l1, uint64_t m_idx, uint16_t k_sf_pair_idx) {
    const uint16_t sf_pairs = static_cast<uint16_t>(l0a.shape_k / kMxSfDivisor);
    asc_copy_l12l0a_mx(l0a.addr / kMxAddrDiv, sf_l1.ptr<fp8_e8m0_t>(),
                       m_idx / kFracMN, k_sf_pair_idx,
                       l0a.shape_mn / kFracMN, sf_pairs,
                       sf_l1.shape_k, sf_pairs);
}

__aicore__ __forceinline__ void copy_l1_to_l0b_mx(
    L0BTile<float8_e4m3_t> l0b, L1Tile<int16_t> sf_l1, uint64_t n_idx, uint16_t k_sf_pair_idx) {
    const uint16_t sf_pairs = static_cast<uint16_t>(l0b.shape_k / kMxSfDivisor);
    asc_copy_l12l0b_mx(l0b.addr / kMxAddrDiv, sf_l1.ptr<fp8_e8m0_t>(),
                       n_idx / kFracMN, k_sf_pair_idx,
                       l0b.shape_mn / kFracMN, sf_pairs,
                       sf_l1.shape_k, sf_pairs);
}

__aicore__ __forceinline__ void mad_mx_fp8(
    L0CTile<float> l0c, L0ATile<float8_e4m3_t> l0a, L0BTile<float8_e4m3_t> l0b,
    uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
    asc_unit_flag_mode unit_flag, bool clear_c) {
    asc_mmad_mx(l0c.ptr(), l0a.ptr(), l0b.ptr(), shape_m, shape_k, shape_n,
                unit_flag, true, false, clear_c);
}

__aicore__ __forceinline__ void copy_l0c_to_gm_bf16(
    __gm__ bfloat16_t* dst, L0CTile<float> src,
    uint32_t m_elems, uint32_t n_elems, uint64_t dst_stride_elems,
    asc_store_l2_cache_mode l2_ctrl,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2gm(dst, src.ptr(), n_elems, m_elems, dst_stride_elems, src.shape_m,
                    l2_ctrl, unit_flag, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

__aicore__ __forceinline__ void copy_l0c_to_ub_bf16(
    UBTile<bfloat16_t> dst, L0CTile<float> src,
    uint32_t m_elems, uint32_t n_elems, uint32_t dst_subblock_id,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2ub(dst.ptr(), src.ptr(), n_elems, m_elems, dst.shape_n, src.shape_m,
                    dst_subblock_id, asc_dual_dst_mode::DUAL_DST_DISABLE,
                    unit_flag, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

// L0C -> UB without any dtype conversion. Used by the Stage 4 epilogue: the AIV needs the
// GEMM result in FP32 for the RMS reduction, so the previous F322BF16 hop followed by 8
// bfloat162float instructions (and one extra rounding) was pure overhead.
// CANN 9.3 confirmed on 177.45.28.1: the __ubuf__ float* overload of asc_copy_l0c2ub
// documents QF322F32_PRE as the mode for the float->float conversion (cube_datamove.h
// override PUf32_PCCf32). NoQuant produced garbage on hardware (q cos ~0.01); QF322F32_PRE
// is the identity-quant path -- see the CANN 9.3 adaptation report for the on-hw result.
__aicore__ __forceinline__ void copy_l0c_to_ub_f32(
    UBTile<float> dst, L0CTile<float> src,
    uint32_t m_elems, uint32_t n_elems, uint32_t dst_subblock_id,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2ub(dst.ptr(), src.ptr(), n_elems, m_elems, dst.shape_n, src.shape_m,
                    dst_subblock_id, asc_dual_dst_mode::DUAL_DST_DISABLE,
                    unit_flag, asc_quant_mode::QF322F32_PRE,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

}  // namespace q_prolog_dg
