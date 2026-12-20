#pragma once

#include "q_prolog_common.hpp"
#include "q_prolog_cube.hpp"
#include "q_prolog_mxfp8.hpp"
#include "q_prolog_index.hpp"

namespace q_prolog_dg {

// ============================================================================
// Stage 1 AIV Driver (Row 2): DynamicMxQuant(x [T, K_a] BF16 -> x_fp8 + x_sf)
// Double-buffered GM -> UB -> Vector MXFP8 -> GM across all 64 AIVs.
//
// 2D partitioning for small T (decode): row-wise splitting leaves (kNumAIVs - T)
// AIVs idle when T < kNumAIVs, serializing the quant of the wide K_a columns on
// a few cores. When T < kNumAIVs the K_a columns are additionally sliced across
// AIVs (slice granularity = one 64-column SF pair group): worker w handles
// (row w / S, column-slice w % S), S being the largest pair-aligned slice count
// with T * S <= kNumAIVs. Element math and GM layouts are unchanged.
// ============================================================================

struct Stage1Partition {
    uint32_t row_start;
    uint32_t row_count;
    uint32_t col0;            // first column of this worker's slice
    uint32_t cols;            // slice width in columns (multiple of 64)
    uint32_t total_sf_pairs;  // k_a / 64 = GM row stride of x_sf
};

__aicore__ inline Stage1Partition stage1_partition(uint32_t shape_m, uint32_t k_a, uint32_t aiv_global_id) {
    Stage1Partition p{};
    p.total_sf_pairs = k_a / kMxSfDivisor;
    p.col0 = 0;
    p.cols = k_a;
    uint32_t num_slices = 1;
    if (shape_m < kNumAIVs) {
        const uint32_t max_slices = kNumAIVs / shape_m;
        for (uint32_t cand = (max_slices > p.total_sf_pairs) ? p.total_sf_pairs : max_slices;
             cand >= 2; --cand) {
            if (p.total_sf_pairs % cand == 0) {
                num_slices = cand;
                break;
            }
        }
    }
    if (num_slices == 1) {
        const CoreRowSlice slice = partition_rows(shape_m, aiv_global_id, kNumAIVs);
        p.row_start = slice.row_start;
        p.row_count = slice.row_count;
        return p;
    }
    const uint32_t row = aiv_global_id / num_slices;
    const uint32_t sl = aiv_global_id % num_slices;
    const uint32_t pairs_per_slice = p.total_sf_pairs / num_slices;
    p.row_start = row;
    p.row_count = (row < shape_m) ? 1u : 0u;
    p.col0 = sl * pairs_per_slice * kMxSfDivisor;
    p.cols = pairs_per_slice * kMxSfDivisor;
    return p;
}

__aicore__ inline void aiv_stage1_dynamic_mx_quant(
    __gm__ bfloat16_t* gm_x,
    __gm__ float8_e4m3_t* gm_x_fp8,
    __gm__ int16_t* gm_x_sf,
    uint32_t shape_m,
    uint32_t k_a,
    uint32_t aiv_global_id,
    asc_load_l2_cache_mode l2_load_ctrl,
    asc_store_l2_cache_mode l2_store_ctrl,
    __gm__ bfloat16_t* gm_gamma_q = nullptr,
    uint32_t r_dim = 0) {
    const Stage1Partition part = stage1_partition(shape_m, k_a, aiv_global_id);
    const bool preload_gamma = (gm_gamma_q != nullptr && r_dim != 0);
    if (part.row_count != 0) {

    const uint32_t k_eff = part.cols;
    const uint32_t k_stride_bf16 = align_up(k_eff, 256u);
    const uint32_t k_stride_fp8 = align_up(k_eff, 256u);
    const uint32_t sf_pairs = k_eff / kMxSfDivisor;
    const uint32_t sf_stride_pairs = align_up(sf_pairs, 16u);  // 32B aligned in UB

    const uint32_t bytes_per_row =
        k_stride_bf16 * sizeof(bfloat16_t) +
        k_stride_fp8 * sizeof(float8_e4m3_t) +
        sf_stride_pairs * sizeof(uint16_t);
    uint32_t block_m = (kUBUsableBytes / 2u) / bytes_per_row;
    if (block_m == 0) {
        block_m = 1;
    }
    if (block_m > 16) {
        block_m = 16;
    }

    const uintptr_t x_bytes = static_cast<uintptr_t>(block_m) * k_stride_bf16 * sizeof(bfloat16_t);
    const uintptr_t qx_bytes = static_cast<uintptr_t>(block_m) * k_stride_fp8 * sizeof(float8_e4m3_t);
    const uintptr_t sf_bytes = static_cast<uintptr_t>(block_m) * sf_stride_pairs * sizeof(uint16_t);

    __ubuf__ bfloat16_t* ub_x[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(0),
        reinterpret_cast<__ubuf__ bfloat16_t*>(x_bytes),
    };
    const uintptr_t qx_base = align_up(2u * x_bytes, static_cast<uintptr_t>(256));
    __ubuf__ float8_e4m3_t* ub_qx[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(qx_base),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(qx_base + qx_bytes),
    };
    const uintptr_t sf_base = align_up(qx_base + 2u * qx_bytes, static_cast<uintptr_t>(256));
    __ubuf__ uint16_t* ub_sf[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base),
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base + sf_bytes),
    };

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_mte2_v{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_v_mte2{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_mte3_v{0};

    notify<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    notify<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);

    uint32_t stage = 0;
    for (uint32_t off = 0; off < part.row_count; off += block_m) {
        const uint32_t rows = (off + block_m <= part.row_count) ? block_m : (part.row_count - off);
        const uint32_t row_idx = part.row_start + off;

        wait(ev_v_mte2, stage);
        asc_copy_gm2ub_align(ub_x[stage],
                             gm_x + static_cast<uint64_t>(row_idx) * k_a + part.col0,
                             rows, k_eff * sizeof(bfloat16_t), 0, 0, false, l2_load_ctrl,
                             static_cast<uint64_t>(k_a) * sizeof(bfloat16_t),
                             k_stride_bf16 * sizeof(bfloat16_t));
        notify(ev_mte2_v, stage);

        wait(ev_mte2_v, stage);
        wait(ev_mte3_v, stage);
        vf_dynamic_mx_quant_tile(ub_x[stage], ub_qx[stage], ub_sf[stage],
                                 rows, k_eff, k_stride_bf16, k_stride_fp8, sf_stride_pairs);
        notify(ev_v_mte2, stage);
        notify(ev_v_mte3, stage);

        wait(ev_v_mte3, stage);
        asc_copy_ub2gm_align(gm_x_fp8 + static_cast<uint64_t>(row_idx) * k_a + part.col0,
                             ub_qx[stage], rows, k_eff * sizeof(float8_e4m3_t), l2_store_ctrl,
                             static_cast<uint64_t>(k_a) * sizeof(float8_e4m3_t),
                             k_stride_fp8 * sizeof(float8_e4m3_t));
        asc_copy_ub2gm_align(gm_x_sf + static_cast<uint64_t>(row_idx) * part.total_sf_pairs +
                                 part.col0 / kMxSfDivisor,
                             reinterpret_cast<__ubuf__ int16_t*>(ub_sf[stage]),
                             rows, sf_pairs * sizeof(int16_t), l2_store_ctrl,
                             static_cast<uint64_t>(part.total_sf_pairs) * sizeof(int16_t),
                             sf_stride_pairs * sizeof(int16_t));
        notify(ev_mte3_v, stage);
        stage ^= 1u;
    }

    wait<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    wait<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);

    }  // row_count != 0

    // gamma_q has no dependency on Stage 2. Issue it after the last Stage-1 UB
    // consumer has drained, so it overlaps the AIC GEMM window.
    if (preload_gamma) {
        const uint32_t r_stride_bf16 = align_up(r_dim, 256u);
        auto* ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
        asc_copy_gm2ub_align(ub_gamma, gm_gamma_q, 1, r_dim * sizeof(bfloat16_t), 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                             r_stride_bf16 * sizeof(bfloat16_t));
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_gamma_preload{4};
        notify(ev_gamma_preload);
    }
}

// ============================================================================
// v4 Stage 1 ROW-PIPELINED AIV Driver (P1-1, prefill only: num_m_blocks >=
// kRowPipelineMinMBlocks). AIV (2*core_id + sub) quantizes the half-block row
// slices of the m_blk sequence owned by AIC core_id ({core_id, core_id+32,
// ...}, 128 rows each, this AIV takes the 64-row half at sub*64). Every block
// completion is published to the AIC with READY[buf] (PIPE_MTE3 -- the pipe
// that wrote x_fp8/x_sf to GM); from the 3rd block on, the AIV first waits
// FREE[buf] (AIC's backpressure credit, PIPE_MTE3 gated so the wait lands
// before the MTE3 writes that would overwrite the in-flight block).
// Zero-row tail half-blocks still run the handshake (empty body): the AIC's
// waits are unconditional, so every arrive must be paired.
// ============================================================================
__aicore__ inline void aiv_stage1_quant_rowpipe(
    __gm__ bfloat16_t* gm_x,
    __gm__ float8_e4m3_t* gm_x_fp8,
    __gm__ int16_t* gm_x_sf,
    uint32_t shape_m,
    uint32_t k_a,
    uint32_t core_id,
    uint32_t sub,
    asc_load_l2_cache_mode l2_load_ctrl,
    asc_store_l2_cache_mode l2_store_ctrl) {
    const uint32_t num_m_blocks = ceil_div(shape_m, kS2RowBlockM);
    const uint32_t owned = owned_mblk_count(num_m_blocks, core_id);
    if (owned == 0) {
        return;  // kRowPipelineMinMBlocks >= 32 makes this unreachable
    }

    const uint32_t k_eff = k_a;
    const uint32_t k_stride_bf16 = align_up(k_eff, 256u);
    const uint32_t k_stride_fp8 = align_up(k_eff, 256u);
    const uint32_t sf_pairs = k_eff / kMxSfDivisor;
    const uint32_t sf_stride_pairs = align_up(sf_pairs, 16u);

    const uint32_t bytes_per_row =
        k_stride_bf16 * sizeof(bfloat16_t) +
        k_stride_fp8 * sizeof(float8_e4m3_t) +
        sf_stride_pairs * sizeof(uint16_t);
    uint32_t block_m = (kUBUsableBytes / 2u) / bytes_per_row;
    if (block_m == 0) {
        block_m = 1;
    }
    if (block_m > 16) {
        block_m = 16;
    }

    const uintptr_t x_bytes = static_cast<uintptr_t>(block_m) * k_stride_bf16 * sizeof(bfloat16_t);
    const uintptr_t qx_bytes = static_cast<uintptr_t>(block_m) * k_stride_fp8 * sizeof(float8_e4m3_t);
    const uintptr_t sf_bytes = static_cast<uintptr_t>(block_m) * sf_stride_pairs * sizeof(uint16_t);

    __ubuf__ bfloat16_t* ub_x[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(0),
        reinterpret_cast<__ubuf__ bfloat16_t*>(x_bytes),
    };
    const uintptr_t qx_base = align_up(2u * x_bytes, static_cast<uintptr_t>(256));
    __ubuf__ float8_e4m3_t* ub_qx[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(qx_base),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(qx_base + qx_bytes),
    };
    const uintptr_t sf_base = align_up(qx_base + 2u * qx_bytes, static_cast<uintptr_t>(256));
    __ubuf__ uint16_t* ub_sf[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base),
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base + sf_bytes),
    };

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_mte2_v{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_v_mte2{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_mte3_v{0};

    notify<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    notify<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);

    for (uint32_t seq = 0; seq < owned; ++seq) {
        const RowBlockSlice rb = owned_row_block(shape_m, core_id, sub, seq);
        const uint32_t buf = seq % kS12PipelineStages;

        // Backpressure (from the 3rd block): the AIC has confirmed it fully
        // loaded block seq-2 into L1, so its GM region may be overwritten.
        if (seq >= kS12PipelineStages) {
            wait_intra_block(PIPE_MTE3, static_cast<uint8_t>(sub),
                             static_cast<uint8_t>(kIntraS12FreeBase + buf));
        }

        uint32_t stage = 0;
        for (uint32_t off = 0; off < rb.rows; off += block_m) {
            const uint32_t rows = (off + block_m <= rb.rows) ? block_m : (rb.rows - off);
            const uint32_t row_idx = rb.row_start + off;

            wait(ev_v_mte2, stage);
            asc_copy_gm2ub_align(ub_x[stage],
                                 gm_x + static_cast<uint64_t>(row_idx) * k_a,
                                 rows, k_eff * sizeof(bfloat16_t), 0, 0, false, l2_load_ctrl,
                                 static_cast<uint64_t>(k_a) * sizeof(bfloat16_t),
                                 k_stride_bf16 * sizeof(bfloat16_t));
            notify(ev_mte2_v, stage);

            wait(ev_mte2_v, stage);
            wait(ev_mte3_v, stage);
            vf_dynamic_mx_quant_tile(ub_x[stage], ub_qx[stage], ub_sf[stage],
                                     rows, k_eff, k_stride_bf16, k_stride_fp8, sf_stride_pairs);
            notify(ev_v_mte2, stage);
            notify(ev_v_mte3, stage);

            wait(ev_v_mte3, stage);
            asc_copy_ub2gm_align(gm_x_fp8 + static_cast<uint64_t>(row_idx) * k_a,
                                 ub_qx[stage], rows, k_eff * sizeof(float8_e4m3_t), l2_store_ctrl,
                                 static_cast<uint64_t>(k_a) * sizeof(float8_e4m3_t),
                                 k_stride_fp8 * sizeof(float8_e4m3_t));
            asc_copy_ub2gm_align(gm_x_sf + static_cast<uint64_t>(row_idx) * (k_a / kMxSfDivisor),
                                 reinterpret_cast<__ubuf__ int16_t*>(ub_sf[stage]),
                                 rows, sf_pairs * sizeof(int16_t), l2_store_ctrl,
                                 static_cast<uint64_t>(sf_pairs) * sizeof(int16_t),
                                 sf_stride_pairs * sizeof(int16_t));
            notify(ev_mte3_v, stage);
            stage ^= 1u;
        }

        // Publish this row block to the AIC (PIPE_MTE3: the intra-arrive is a
        // PIPE_MTE3 instruction, so in-order execution certifies every GM write
        // of the block has landed). Unconditional -- also for zero-row tail
        // half-blocks, so the AIC's waits stay paired.
        set_intra_block(PIPE_MTE3, static_cast<uint8_t>(sub),
                        static_cast<uint8_t>(kIntraS12ReadyBase + buf));
    }

    // Terminal drain (once, like the legacy driver): the next stage on this AIV
    // reuses the same event ids on these pipe pairs.
    wait<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    wait<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);
}

// ============================================================================
// Stage 3 AIV Driver (Row 4 + Row 5 FUSED!):
//   z_lora [T, R] BF16 + gamma_q [R] BF16
//     -> (1) q_lora_out [T, R] BF16 (bypass output for GlmCsaIndexer.wq_b)
//     -> (2) ql_fp8 [T, R] FP8_E4M3FN + ql_sf [T, R/64] int16_t (for Stage 4 wq_b)
// ============================================================================

__aicore__ inline void aiv_stage3_fused_qnorm_mxquant(
    __gm__ bfloat16_t* gm_z_lora,
    __gm__ bfloat16_t* gm_gamma_q,
    __gm__ bfloat16_t* gm_q_lora_out,  // may be nullptr if return_q_lora == false
    __gm__ float8_e4m3_t* gm_ql_fp8,
    __gm__ int16_t* gm_ql_sf,
    uint32_t shape_m,
    uint32_t r_dim,
    uint32_t aiv_global_id,
    float eps_lora,
    asc_load_l2_cache_mode l2_load_ctrl,
    asc_store_l2_cache_mode l2_store_ctrl,
    bool gamma_preloaded = false) {
    const CoreRowSlice slice = partition_rows(shape_m, aiv_global_id, kNumAIVs);
    if (slice.row_count == 0) {
        if (gamma_preloaded) {
            constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_gamma_idle{4};
            wait(ev_gamma_idle);
        }
        return;
    }

    const uint32_t r_stride_bf16 = align_up(r_dim, 256u);
    const uint32_t r_stride_fp8 = align_up(r_dim, 256u);
    const uint32_t sf_pairs = r_dim / kMxSfDivisor;
    const uint32_t sf_stride_pairs = align_up(sf_pairs, 16u);

    const uintptr_t gamma_bytes = align_up(static_cast<uintptr_t>(r_stride_bf16) * sizeof(bfloat16_t),
                                           static_cast<uintptr_t>(256));
    const uint32_t bytes_per_row =
        2u * r_stride_bf16 * sizeof(bfloat16_t) +
        r_stride_fp8 * sizeof(float8_e4m3_t) +
        sf_stride_pairs * sizeof(uint16_t);
    uint32_t block_m = ((kUBUsableBytes - static_cast<uint32_t>(gamma_bytes)) / 2u) / bytes_per_row;
    if (block_m == 0) {
        block_m = 1;
    }
    if (block_m > 16) {
        block_m = 16;
    }

    auto* ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    const uintptr_t z_bytes = static_cast<uintptr_t>(block_m) * r_stride_bf16 * sizeof(bfloat16_t);
    const uintptr_t ql_fp8_bytes = static_cast<uintptr_t>(block_m) * r_stride_fp8 * sizeof(float8_e4m3_t);
    const uintptr_t sf_bytes = static_cast<uintptr_t>(block_m) * sf_stride_pairs * sizeof(uint16_t);

    __ubuf__ bfloat16_t* ub_z[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(gamma_bytes),
        reinterpret_cast<__ubuf__ bfloat16_t*>(gamma_bytes + z_bytes),
    };
    const uintptr_t ql_bf16_base = align_up(gamma_bytes + 2u * z_bytes, static_cast<uintptr_t>(256));
    __ubuf__ bfloat16_t* ub_ql_bf16[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(ql_bf16_base),
        reinterpret_cast<__ubuf__ bfloat16_t*>(ql_bf16_base + z_bytes),
    };
    const uintptr_t ql_fp8_base = align_up(ql_bf16_base + 2u * z_bytes, static_cast<uintptr_t>(256));
    __ubuf__ float8_e4m3_t* ub_ql_fp8[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(ql_fp8_base),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(ql_fp8_base + ql_fp8_bytes),
    };
    const uintptr_t sf_base = align_up(ql_fp8_base + 2u * ql_fp8_bytes, static_cast<uintptr_t>(256));
    __ubuf__ uint16_t* ub_ql_sf[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base),
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base + sf_bytes),
    };

    // gamma_q has no dependency on Stage 2; the caller preloaded it during
    // Stage 1 drain. Keep the local-copy fallback for direct users.
    if (!gamma_preloaded) {
        asc_copy_gm2ub_align(ub_gamma, gm_gamma_q, 1, r_dim * sizeof(bfloat16_t), 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                             r_stride_bf16 * sizeof(bfloat16_t));
    }
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_gamma{4};
    if (!gamma_preloaded) {
        notify(ev_gamma);
    }
    wait(ev_gamma);

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_mte2_v{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_v_mte2{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_mte3_v{0};

    notify<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    notify<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);

    uint32_t stage = 0;
    for (uint32_t off = 0; off < slice.row_count; off += block_m) {
        const uint32_t rows = (off + block_m <= slice.row_count) ? block_m : (slice.row_count - off);
        const uint32_t row_idx = slice.row_start + off;

        wait(ev_v_mte2, stage);
        asc_copy_gm2ub_align(ub_z[stage],
                             gm_z_lora + static_cast<uint64_t>(row_idx) * r_dim,
                             rows, r_dim * sizeof(bfloat16_t), 0, 0, false, l2_load_ctrl,
                             static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                             r_stride_bf16 * sizeof(bfloat16_t));
        notify(ev_mte2_v, stage);

        wait(ev_mte2_v, stage);
        wait(ev_mte3_v, stage);
        vf_fused_rmsnorm_dynamic_mx_quant(
            ub_z[stage], ub_gamma, ub_ql_bf16[stage], ub_ql_fp8[stage], ub_ql_sf[stage],
            rows, r_dim, r_stride_bf16, r_stride_fp8, sf_stride_pairs, eps_lora);
        notify(ev_v_mte2, stage);
        notify(ev_v_mte3, stage);

        wait(ev_v_mte3, stage);
        if (gm_q_lora_out != nullptr) {
            asc_copy_ub2gm_align(gm_q_lora_out + static_cast<uint64_t>(row_idx) * r_dim,
                                 ub_ql_bf16[stage], rows, r_dim * sizeof(bfloat16_t),
                                 l2_store_ctrl,
                                 static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                                 r_stride_bf16 * sizeof(bfloat16_t));
        }
        asc_copy_ub2gm_align(gm_ql_fp8 + static_cast<uint64_t>(row_idx) * r_dim,
                             ub_ql_fp8[stage], rows, r_dim * sizeof(float8_e4m3_t),
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(r_dim) * sizeof(float8_e4m3_t),
                             r_stride_fp8 * sizeof(float8_e4m3_t));
        asc_copy_ub2gm_align(gm_ql_sf + static_cast<uint64_t>(row_idx) * sf_pairs,
                             reinterpret_cast<__ubuf__ int16_t*>(ub_ql_sf[stage]),
                             rows, sf_pairs * sizeof(int16_t),
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(sf_pairs) * sizeof(int16_t),
                             sf_stride_pairs * sizeof(int16_t));
        notify(ev_mte3_v, stage);
        stage ^= 1u;
    }

    wait<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    wait<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);
}

// ============================================================================
// v4 Stage 3 ROW-PIPELINED AIV Driver (P1-1, prefill only). Consumes the
// z_lora rows of the m_blk sequence owned by AIC core_id, waiting for the
// AIC's READY2[buf] (PIPE_FIX arrival: z_lora writes of the block landed)
// before each half-block read (gated on PIPE_MTE2, the reading pipe). gamma_q
// is staged here ahead of the first READY2 wait: the copy lands on the MTE2
// queue before the wait, so it overlaps the Stage 2 window (same effect as
// the legacy Stage-1-tail preload).
// Zero-row tail half-blocks still consume READY2 so the AIC's arrives stay
// paired. Emits kIntraStage3Done at the end (feeds the retained Barrier 3).
// ============================================================================
__aicore__ inline void aiv_stage3_rowpipe(
    __gm__ bfloat16_t* gm_z_lora,
    __gm__ bfloat16_t* gm_gamma_q,
    __gm__ bfloat16_t* gm_q_lora_out,
    __gm__ float8_e4m3_t* gm_ql_fp8,
    __gm__ int16_t* gm_ql_sf,
    uint32_t shape_m,
    uint32_t r_dim,
    uint32_t core_id,
    uint32_t sub,
    float eps_lora,
    asc_load_l2_cache_mode l2_load_ctrl,
    asc_store_l2_cache_mode l2_store_ctrl) {
    const uint32_t num_m_blocks = ceil_div(shape_m, kS2RowBlockM);
    const uint32_t owned = owned_mblk_count(num_m_blocks, core_id);
    if (owned == 0) {
        return;
    }

    const uint32_t r_stride_bf16 = align_up(r_dim, 256u);
    const uint32_t r_stride_fp8 = align_up(r_dim, 256u);
    const uint32_t sf_pairs = r_dim / kMxSfDivisor;
    const uint32_t sf_stride_pairs = align_up(sf_pairs, 16u);

    const uintptr_t gamma_bytes = align_up(static_cast<uintptr_t>(r_stride_bf16) * sizeof(bfloat16_t),
                                           static_cast<uintptr_t>(256));
    const uint32_t bytes_per_row =
        2u * r_stride_bf16 * sizeof(bfloat16_t) +
        r_stride_fp8 * sizeof(float8_e4m3_t) +
        sf_stride_pairs * sizeof(uint16_t);
    uint32_t block_m = ((kUBUsableBytes - static_cast<uint32_t>(gamma_bytes)) / 2u) / bytes_per_row;
    if (block_m == 0) {
        block_m = 1;
    }
    if (block_m > 16) {
        block_m = 16;
    }

    auto* ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    const uintptr_t z_bytes = static_cast<uintptr_t>(block_m) * r_stride_bf16 * sizeof(bfloat16_t);
    const uintptr_t ql_fp8_bytes = static_cast<uintptr_t>(block_m) * r_stride_fp8 * sizeof(float8_e4m3_t);
    const uintptr_t sf_bytes = static_cast<uintptr_t>(block_m) * sf_stride_pairs * sizeof(uint16_t);

    __ubuf__ bfloat16_t* ub_z[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(gamma_bytes),
        reinterpret_cast<__ubuf__ bfloat16_t*>(gamma_bytes + z_bytes),
    };
    const uintptr_t ql_bf16_base = align_up(gamma_bytes + 2u * z_bytes, static_cast<uintptr_t>(256));
    __ubuf__ bfloat16_t* ub_ql_bf16[2] = {
        reinterpret_cast<__ubuf__ bfloat16_t*>(ql_bf16_base),
        reinterpret_cast<__ubuf__ bfloat16_t*>(ql_bf16_base + z_bytes),
    };
    const uintptr_t ql_fp8_base = align_up(ql_bf16_base + 2u * z_bytes, static_cast<uintptr_t>(256));
    __ubuf__ float8_e4m3_t* ub_ql_fp8[2] = {
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(ql_fp8_base),
        reinterpret_cast<__ubuf__ float8_e4m3_t*>(ql_fp8_base + ql_fp8_bytes),
    };
    const uintptr_t sf_base = align_up(ql_fp8_base + 2u * ql_fp8_bytes, static_cast<uintptr_t>(256));
    __ubuf__ uint16_t* ub_ql_sf[2] = {
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base),
        reinterpret_cast<__ubuf__ uint16_t*>(sf_base + sf_bytes),
    };

    // gamma ahead of the first READY2 wait: overlaps the remaining Stage 2
    // window (MTE2 queue: gamma copy -> notify -> wait READY2 -> z reads).
    asc_copy_gm2ub_align(ub_gamma, gm_gamma_q, 1, r_dim * sizeof(bfloat16_t), 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                         r_stride_bf16 * sizeof(bfloat16_t));
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_gamma{4};
    notify(ev_gamma);
    wait(ev_gamma);

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_mte2_v{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> ev_v_mte2{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_mte3_v{0};

    notify<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    notify<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);

    for (uint32_t seq = 0; seq < owned; ++seq) {
        const RowBlockSlice rb = owned_row_block(shape_m, core_id, sub, seq);
        const uint32_t buf = seq % kS12PipelineStages;

        // Block-level handoff with the AIC's FIX pipe (Five-Question #5: the
        // signal fires per row block, as early as the z_lora writes land).
        wait_intra_block(PIPE_MTE2, static_cast<uint8_t>(sub),
                         static_cast<uint8_t>(kIntraS23ReadyBase + buf));

        uint32_t stage = 0;
        for (uint32_t off = 0; off < rb.rows; off += block_m) {
            const uint32_t rows = (off + block_m <= rb.rows) ? block_m : (rb.rows - off);
            const uint32_t row_idx = rb.row_start + off;

            wait(ev_v_mte2, stage);
            asc_copy_gm2ub_align(ub_z[stage],
                                 gm_z_lora + static_cast<uint64_t>(row_idx) * r_dim,
                                 rows, r_dim * sizeof(bfloat16_t), 0, 0, false, l2_load_ctrl,
                                 static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                                 r_stride_bf16 * sizeof(bfloat16_t));
            notify(ev_mte2_v, stage);

            wait(ev_mte2_v, stage);
            wait(ev_mte3_v, stage);
            vf_fused_rmsnorm_dynamic_mx_quant(
                ub_z[stage], ub_gamma, ub_ql_bf16[stage], ub_ql_fp8[stage], ub_ql_sf[stage],
                rows, r_dim, r_stride_bf16, r_stride_fp8, sf_stride_pairs, eps_lora);
            notify(ev_v_mte2, stage);
            notify(ev_v_mte3, stage);

            wait(ev_v_mte3, stage);
            if (gm_q_lora_out != nullptr) {
                asc_copy_ub2gm_align(gm_q_lora_out + static_cast<uint64_t>(row_idx) * r_dim,
                                     ub_ql_bf16[stage], rows, r_dim * sizeof(bfloat16_t),
                                     l2_store_ctrl,
                                     static_cast<uint64_t>(r_dim) * sizeof(bfloat16_t),
                                     r_stride_bf16 * sizeof(bfloat16_t));
            }
            asc_copy_ub2gm_align(gm_ql_fp8 + static_cast<uint64_t>(row_idx) * r_dim,
                                 ub_ql_fp8[stage], rows, r_dim * sizeof(float8_e4m3_t),
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 static_cast<uint64_t>(r_dim) * sizeof(float8_e4m3_t),
                                 r_stride_fp8 * sizeof(float8_e4m3_t));
            asc_copy_ub2gm_align(gm_ql_sf + static_cast<uint64_t>(row_idx) * sf_pairs,
                                 reinterpret_cast<__ubuf__ int16_t*>(ub_ql_sf[stage]),
                                 rows, sf_pairs * sizeof(int16_t),
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 static_cast<uint64_t>(sf_pairs) * sizeof(int16_t),
                                 sf_stride_pairs * sizeof(int16_t));
            notify(ev_mte3_v, stage);
            stage ^= 1u;
        }
    }

    wait<PIPE_V, PIPE_MTE2, 2>(ev_v_mte2);
    wait<PIPE_MTE3, PIPE_V, 2>(ev_mte3_v);
}

// ============================================================================
// Generic Stage 4B AIV Driver (Fallback ONLY when head_dim != 512):
//   q_raw [T * H, D] BF16 -> q_out [T * H, D] BF16
// ============================================================================

template <bool kHasGamma>
__aicore__ inline void aiv_stage4_generic_unit_rmsnorm(
    __gm__ bfloat16_t* gm_q_raw,
    __gm__ bfloat16_t* gm_q_out,
    __gm__ bfloat16_t* gm_q_gamma,
    uint32_t total_rows,
    uint32_t head_dim,
    uint32_t aiv_global_id,
    float eps_q,
    asc_store_l2_cache_mode l2_store_ctrl) {
    const CoreRowSlice slice = partition_rows(total_rows, aiv_global_id, kNumAIVs);
    if (slice.row_count == 0) {
        return;
    }

    const uint32_t d_stride = align_up(head_dim, 128u);
    const uintptr_t gamma_bytes = kHasGamma
                                      ? align_up(static_cast<uintptr_t>(d_stride) * sizeof(bfloat16_t),
                                                 static_cast<uintptr_t>(256))
                                      : 0;
    auto* ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
    auto* ub_in = reinterpret_cast<__ubuf__ bfloat16_t*>(gamma_bytes);
    auto* ub_out = reinterpret_cast<__ubuf__ bfloat16_t*>(
        gamma_bytes + align_up(static_cast<uintptr_t>(d_stride) * sizeof(bfloat16_t),
                               static_cast<uintptr_t>(256)));

    if constexpr (kHasGamma) {
        asc_copy_gm2ub_align(ub_gamma, gm_q_gamma, 1, head_dim * sizeof(bfloat16_t), 0, 0, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(head_dim) * sizeof(bfloat16_t),
                             d_stride * sizeof(bfloat16_t));
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_g{4};
        notify(ev_g);
        wait(ev_g);
    }

    constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_mte2_v{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> ev_mte3_mte2{0};

    for (uint32_t off = 0; off < slice.row_count; ++off) {
        const uint64_t r = static_cast<uint64_t>(slice.row_start + off);
        asc_copy_gm2ub_align(ub_in, gm_q_raw + r * head_dim, 1, head_dim * sizeof(bfloat16_t),
                             0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint64_t>(head_dim) * sizeof(bfloat16_t),
                             d_stride * sizeof(bfloat16_t));
        notify(ev_mte2_v);
        wait(ev_mte2_v);
        vf_unit_rmsnorm_generic_row<kHasGamma>(ub_in, ub_out, ub_gamma, head_dim, eps_q);
        notify(ev_v_mte3);
        wait(ev_v_mte3);
        asc_copy_ub2gm_align(gm_q_out + r * head_dim, ub_out, 1, head_dim * sizeof(bfloat16_t),
                             l2_store_ctrl,
                             static_cast<uint64_t>(head_dim) * sizeof(bfloat16_t),
                             d_stride * sizeof(bfloat16_t));
        notify(ev_mte3_mte2);
        wait(ev_mte3_mte2);
    }
}

// ============================================================================
// SINGLE-LAUNCH __global__ __mix__(1, 2) INTERFACE 3 FUSED KERNEL
//   (Row 2-13, ALL 12 PROFILING OPS -> 1 KERNEL LAUNCH!)
//
// ALWAYS launched with grid = kNumAICores (32 AIC + 64 AIV) so hardware
// cross-AIC barriers (asc_sync_inter_arrive/wait) never deadlock even when T=1!
// ============================================================================

template <bool kFusedD512, bool kHasQGamma, bool kBypassL2, bool kRowPipeline, uint32_t kIndexRows>
__global__ __mix__(1, 2) void glm_csa_q_prolog_kernel(
    __gm__ bfloat16_t* gm_x,
    __gm__ float8_e4m3_t* gm_w_qa,
    __gm__ int16_t* gm_w_qa_sf,
    __gm__ bfloat16_t* gm_gamma_q,
    __gm__ float8_e4m3_t* gm_w_qb,
    __gm__ int16_t* gm_w_qb_sf,
    __gm__ bfloat16_t* gm_q_gamma,
    __gm__ bfloat16_t* gm_q_out,
    __gm__ bfloat16_t* gm_q_lora_out,
    __gm__ uint8_t* gm_workspace,
    uint32_t shape_m,
    uint32_t k_a,
    uint32_t r_dim,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps_lora,
    float eps_q,
    bool w_qb_block_major,
    __gm__ bfloat16_t* index_weight,
    __gm__ float8_e4m3_t* index_q,
    __gm__ int16_t* index_sf) {
    asc_init();

    const uint32_t core_id = asc_get_block_idx();
    const uint32_t n_b = num_heads * head_dim;
    const WorkspaceOffsets ws = compute_workspace_offsets(shape_m, k_a, r_dim, n_b, !kFusedD512);

    auto* gm_x_fp8 = reinterpret_cast<__gm__ float8_e4m3_t*>(gm_workspace + ws.x_fp8_off);
    auto* gm_x_sf = reinterpret_cast<__gm__ int16_t*>(gm_workspace + ws.x_sf_off);
    auto* gm_z_lora = reinterpret_cast<__gm__ bfloat16_t*>(gm_workspace + ws.z_lora_off);
    auto* gm_ql_fp8 = reinterpret_cast<__gm__ float8_e4m3_t*>(gm_workspace + ws.ql_fp8_off);
    auto* gm_ql_sf = reinterpret_cast<__gm__ int16_t*>(gm_workspace + ws.ql_sf_off);
    auto* gm_q_raw = reinterpret_cast<__gm__ bfloat16_t*>(gm_workspace + ws.q_raw_off);

    constexpr auto kExtLoadL2 =
        kBypassL2 ? asc_load_l2_cache_mode::NOTALLOC_CLEAN
                  : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kExtStoreL2 =
        kBypassL2 ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                  : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    // Keep cross-stage workspace hot in L2 (128 MiB L2 easily holds decode & prefill ws!)
    constexpr auto kWsLoadL2 = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kWsStoreL2 = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kS4WeightL2 = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;

    if ASCEND_IS_AIC {
        // v4 P1-1 row pipeline: with enough m_blocks every AIC owns an exclusive
        // m_blk column, the whole-grid Barrier 1/2 vanish, and Stage 2 consumes
        // Stage 1 row blocks as they land (see aic_stage2_gemm_pipelined).
        // This is a TEMPLATE parameter, not a runtime branch: keeping both
        // choreographies in one instantiation bloats the kernel body and
        // pushed the legacy GEMM hot loops out of the instruction cache
        // (measured -8% prefill regression, 2026-12-10 A/B on .54).
        if constexpr (kRowPipeline) {
            // ---- Stage 2 (pipelined): wq_a GEMM fed by per-row-block credits ----
            // Includes its own B-side prestage (overlaps the Stage 1 tail).
            aic_stage2_gemm_pipelined(gm_x_fp8, gm_x_sf, gm_w_qa, gm_w_qa_sf, gm_z_lora,
                                      shape_m, r_dim, k_a, core_id,
                                      kWsLoadL2, kWsLoadL2, kWsStoreL2);
        } else {
            // E2: adaptive fine N-tiling for decode shapes (bit-identical results; see
            // stage2_adaptive_block_n). Applies to both the prestage and the GEMM.
            // v4.1: runtime BLOCK_M (256 -> 128 when 256 cannot fill 32 tiles).
            const uint32_t s2_blk_m = stage2_block_m(shape_m, r_dim);
            const uint32_t s2_block_n = stage2_adaptive_block_n(shape_m, r_dim, s2_blk_m);
            // Prestage the B side before the Stage-1 gate: MTE2 pipe ordering keeps
            // the A-side copies gated while weight loads overlap Stage 1.
            const uint32_t s2_prestaged = aic_prestage_stage2_wqa(
                gm_w_qa, gm_w_qa_sf, shape_m, r_dim, k_a, core_id, kWsLoadL2, s2_block_n, s2_blk_m);

            // ---- Barrier 1: wait for ALL 64 AIVs to complete Stage 1 DynamicMxQuant(x) ----
            // dav-3510: pipe waits block EXACTLY the named pipe. Stage-2 reads x_fp8/x_sf via
            // MTE2, so the stage-1 flags must be waited on PIPE_MTE2 (waiting on PIPE_FIX left
            // the MTE2 loads ungated -> race vs. AIV stage-1 GM writes, cf. reports 20261209).
            wait_intra_block(PIPE_MTE2, 0, kIntraStage1Done);
            wait_intra_block(PIPE_MTE2, 1, kIntraStage1Done);
            asc_sync_inter_arrive(PIPE_MTE2, kInterStage1Barrier);
            asc_sync_inter_wait(PIPE_MTE2, kInterStage1Barrier);

            // ---- Stage 2: MXFP8 GEMM #1 (wq_a: x_fp8 @ w_qa^T -> z_lora [T, R]) ----
            aic_mxfp8_gemm_to_gm(gm_x_fp8, gm_x_sf, gm_w_qa, gm_w_qa_sf, gm_z_lora,
                                 shape_m, r_dim, k_a, core_id,
                                 kWsLoadL2, kWsLoadL2, kWsStoreL2, s2_prestaged, s2_block_n, s2_blk_m);

            // ---- Barrier 2: ensure ALL 32 AICs finished writing z_lora before Stage 3 AIV ----
            // (row_pipe path: replaced by the per-row-block READY2 credits)
            asc_sync_inter_arrive(PIPE_FIX, kInterStage2Barrier);
            asc_sync_inter_wait(PIPE_FIX, kInterStage2Barrier);
            set_intra_block(PIPE_FIX, 0, kIntraStage2Done);
            set_intra_block(PIPE_FIX, 1, kIntraStage2Done);
        }

        // v4.1: Stage 4 runtime BLOCK_M (256/128/64 by shape) -- same formula on
        // the AIV side, since the epilogue walks the identical tile sequence.
        const uint32_t s4_blk_m = stage4_block_m(shape_m, num_heads);
        const uint32_t s4_prestaged = kFusedD512
            ? aic_prestage_stage4_wqb(gm_w_qb, gm_w_qb_sf, shape_m, num_heads, r_dim,
                                      core_id, kS4WeightL2, s4_blk_m, w_qb_block_major)
            : 0u;

        // ---- Barrier 3: wait for ALL 64 AIVs to finish Stage 3 (q_norm + DynamicMxQuant) ----
        // Same PIPE_MTE2 gating as Barrier 1: stage-4 consumes ql_fp8/ql_sf via MTE2 loads.
        // Retained on BOTH paths: Stage 4's A-side (ql_fp8) tiles span all 16 heads, so a
        // consuming AIC depends on AIVs of other blocks -> this one boundary stays global.
        wait_intra_block(PIPE_MTE2, 0, kIntraStage3Done);
        wait_intra_block(PIPE_MTE2, 1, kIntraStage3Done);
        asc_sync_inter_arrive(PIPE_MTE2, kInterStage3Barrier);
        asc_sync_inter_wait(PIPE_MTE2, kInterStage3Barrier);

        // ---- Stage 4: MXFP8 GEMM #2 (wq_b) + Fused UnitRmsNorm ----
        if constexpr (kFusedD512) {
            // Fast path (GLM-CSA head_dim == 512): ZERO GM round-trip via L0C -> UB!
            aic_stage4_wqb_fused_d512(gm_ql_fp8, gm_ql_sf, gm_w_qb, gm_w_qb_sf,
                                      shape_m, num_heads, r_dim, core_id,
                                      kWsLoadL2, kS4WeightL2, s4_prestaged, s4_blk_m,
                                      w_qb_block_major);
            if constexpr (kIndexRows != 0) {
                aic_index_q<kIndexRows>(gm_q_lora_out, index_weight, core_id, r_dim, shape_m, kWsLoadL2);
            }
        } else {
            // Generic fallback for head_dim != 512
            const uint32_t s4g_blk_m = stage2_block_m(shape_m, n_b);
            const uint32_t s4g_block_n = stage2_adaptive_block_n(shape_m, n_b, s4g_blk_m);
            aic_mxfp8_gemm_to_gm(gm_ql_fp8, gm_ql_sf, gm_w_qb, gm_w_qb_sf, gm_q_raw,
                                 shape_m, n_b, r_dim, core_id,
                                 kWsLoadL2, kWsLoadL2, kWsStoreL2, 0u, s4g_block_n, s4g_blk_m);
            asc_sync_inter_arrive(PIPE_FIX, kInterStage4Barrier);
            asc_sync_inter_wait(PIPE_FIX, kInterStage4Barrier);
            set_intra_block(PIPE_FIX, 0, kIntraStage4GmDone);
            set_intra_block(PIPE_FIX, 1, kIntraStage4GmDone);
        }
    } else {
        const uint8_t subblock_id = static_cast<uint8_t>(asc_get_sub_block_id());
        const uint32_t aiv_global_id = core_id * 2u + subblock_id;

        if constexpr (kRowPipeline) {
            // ---- v4 P1-1: quantize + normalize the m_blk sequence owned by this
            // block's AIC, synchronized per row block (READY/FREE/READY2).
            aiv_stage1_quant_rowpipe(gm_x, gm_x_fp8, gm_x_sf, shape_m, k_a,
                                     core_id, subblock_id, kExtLoadL2, kWsStoreL2);
            aiv_stage3_rowpipe(gm_z_lora, gm_gamma_q, gm_q_lora_out, gm_ql_fp8, gm_ql_sf,
                               shape_m, r_dim, core_id, subblock_id, eps_lora,
                               kWsLoadL2, kExtStoreL2);
        } else {
            // ---- Stage 1: DynamicMxQuant(x [T, K_a]) -> x_fp8 + x_sf ----
            aiv_stage1_dynamic_mx_quant(gm_x, gm_x_fp8, gm_x_sf,
                                        shape_m, k_a, aiv_global_id,
                                        kExtLoadL2, kWsStoreL2, gm_gamma_q, r_dim);
            set_intra_block(PIPE_MTE3, subblock_id, kIntraStage1Done);

            // ---- Decode idle-core L2 warmup (Five-Question #1 + #2) ----
            // Small-T Stage 1 finishes in ~us while the Stage 2 GEMM keeps the AIC
            // MTE2 busy for ~10us: stream w_qb through the idle AIVs' MTE2 as
            // discard loads (NORMAL policy) so the Stage 4 B-side reads hit L2.
            // No signal is exchanged (deadlock-free); MTE2 in-order keeps it
            // ahead of the Stage 3 z_lora reads behind the Stage-2-done wait.
            // The discard buffer starts AFTER the gamma_q preload slot at UB
            // 0..r_dim*2: overwriting gamma would poison every Stage 3 output
            // (this exact failure was caught by the T<=128 accuracy cases).
            // Regions it does clobber (Stage 3 z/ql staging) are all rewritten
            // later on the same MTE2/V pipes, in order, so the loads are safe.
            if (shape_m <= kL2WarmupMaxM && n_b >= kNumAIVs) {
                // 64 rows (98 KB) per AIV, stride 128: half of w_qb covered while
                // keeping every single transfer inside the Stage 2 window.
                constexpr uint32_t kWarmRows = 64;
                constexpr uintptr_t kWarmUbBase = 4096;  // above the gamma slot (<= 3 KB)
                auto* ub_warm = reinterpret_cast<__ubuf__ uint8_t*>(kWarmUbBase);
                const uint32_t warm_row0 = aiv_global_id * 2u * kWarmRows;
                if (warm_row0 + kWarmRows <= n_b) {
                    asc_copy_gm2ub_align(ub_warm,
                                         reinterpret_cast<__gm__ uint8_t*>(gm_w_qb) +
                                             static_cast<uint64_t>(warm_row0) * r_dim,
                                         kWarmRows, r_dim, 0, 0, false,
                                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         r_dim, r_dim);
                }
            }

            // ---- Wait for Stage 2 AIC wq_a GEMM to finish z_lora ----
            wait_intra_block(PIPE_MTE2, subblock_id, kIntraStage2Done);

            // ---- Stage 3: FUSED q_norm(gamma_q) + q_lora writeout + DynamicMxQuant(q_lora) ----
            aiv_stage3_fused_qnorm_mxquant(gm_z_lora, gm_gamma_q, gm_q_lora_out,
                                           gm_ql_fp8, gm_ql_sf,
                                           shape_m, r_dim, aiv_global_id, eps_lora,
                                           kWsLoadL2, kExtStoreL2, true);
        }
        set_intra_block(PIPE_MTE3, subblock_id, kIntraStage3Done);

        // ---- Stage 4 Epilogue: UnitRmsNorm(q) ----
        if constexpr (kFusedD512) {
            // Direct L0C -> UB fused epilogue (no GM read of Q_raw!)
            aiv_stage4_epilogue_d512<kHasQGamma>(
                gm_q_out, gm_q_gamma, shape_m, num_heads, core_id, subblock_id,
                eps_q, kExtStoreL2, stage4_block_m(shape_m, num_heads));
            if constexpr (kIndexRows != 0) {
                aiv_index_q<kIndexRows>(index_q, index_sf, core_id, subblock_id, shape_m, kExtStoreL2);
            }
        } else {
            wait_intra_block(PIPE_MTE2, subblock_id, kIntraStage4GmDone);
            aiv_stage4_generic_unit_rmsnorm<kHasQGamma>(
                gm_q_raw, gm_q_out, gm_q_gamma, shape_m * num_heads, head_dim,
                aiv_global_id, eps_q, kExtStoreL2);
        }
    }
}

}  // namespace q_prolog_dg
