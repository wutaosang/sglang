#pragma once

#include "q_prolog_common.hpp"
#include "q_prolog_mxfp8.hpp"

namespace q_prolog_dg {

// ============================================================================
// Stage 2 AIC Kernel (Row 3): MXFP8 GEMM #1 (wq_a)
//   z_lora [T, R] (BF16) = QuantMatmul(x_fp8 [T, K_a], w_qa^T [R, K_a],
//                                      x_sf  [T, K_a/64], w_qa_sf [R, K_a/64])
// Both x_sf and w_qa_sf are K-major packed int16_t ([MN, K/64], identical bytes
// to sglang/ModelSlim [MN, K/64, 2] uint8 E8M0!).
//
// Tile geometry (verified within Ascend 950 L1=512KB, L0A/B=64KB, L0C=256KB):
//   BLOCK_M = 128, BLOCK_N = 256, BLOCK_K = 256 (L1 = 198 KB <= 512 KB)
//   MAD_M   =  64, MAD_N   = 256, MAD_K   = 128 (L0A=16KB, L0B=64KB, L0C=128KB)
// ============================================================================

inline constexpr uint32_t kS2BlockM = 256;  // v4.1: 128 -> 256. MTE2 was 81% busy at
                                            // T=6832 (579 us) and the dominant term is the
                                            // per-tile B-side reload: 324 tiles x 1.8 MB =
                                            // 594 MB through MTE2. Doubling BLOCK_M halves
                                            // the m-tile count -> B traffic halves. L1/L0
                                            // budgets re-verified below (396 KB L1).
inline constexpr uint32_t kS2BlockN = 256;
inline constexpr uint32_t kS2BlockK = 256;
inline constexpr uint32_t kS2MadM = 128;  // v4.1: 64 -> 128 (measured: Stage 2 228 -> 216 us at T=6832; halves the per-k_mad L0A loads)
inline constexpr uint32_t kS2MadN = 256;
inline constexpr uint32_t kS2MadK = 128;
inline constexpr uint32_t kS2NumL1Stages = 3;  // 2026-12-10: 2 -> 3 (S2 fix; 324 KB <= 512 KB)
inline constexpr uint32_t kS2NumL0Stages = 2;
inline constexpr uint32_t kS2NumCDStages = 2;  // v4.1: the L0C sub-tile is now 128x256xFP32 = 128 KB, so 2 slots fill the 256 KB L0C
inline constexpr uint32_t kS2SfPairsPerBlock = kS2BlockK / kMxSfDivisor;
static_assert(kMxSfFractalPairs % kS2SfPairsPerBlock == 0, "SF chunk must fill fractal rows");
inline constexpr uint32_t kS2SfKBlocks = kMxSfFractalPairs / kS2SfPairsPerBlock;
inline constexpr uint32_t kS2SfChunkPairs = kS2SfKBlocks * kS2SfPairsPerBlock;
inline constexpr uint32_t kS2NumSfStages = 3;
// L1 layout is sized for the maximum (compile-time) block_n = kS2BlockN; runtime
// fine-N tiles (E2, small T) alias the same bases with smaller shapes.
inline constexpr L1Tile<float8_e4m3_t> kS2L1a(kS2BlockM, kS2BlockK, 0);
inline constexpr L1Tile<float8_e4m3_t> kS2L1b(kS2BlockN, kS2BlockK, kS2L1a.offset(kS2NumL1Stages));
inline constexpr L1Tile<int16_t> kS2L1Sfa(kS2BlockM, kS2SfChunkPairs, kS2L1b.offset(kS2NumL1Stages));
inline constexpr L1Tile<int16_t> kS2L1Sfb(kS2BlockN, kS2SfChunkPairs, kS2L1Sfa.offset(kS2NumSfStages));
static_assert(kS2L1Sfb.offset(kS2NumL1Stages) <= kL1SizeBytes, "Stage 2 L1 overflow");
inline constexpr L0ATile<float8_e4m3_t> kS2L0a(kS2MadM, kS2MadK, 0);
inline constexpr L0BTile<float8_e4m3_t> kS2L0b(kS2MadN, kS2MadK, 0);
inline constexpr L0CTile<float> kS2L0c(kS2MadM, kS2MadN, 0);
static_assert(kS2L0a.offset(kS2NumL0Stages) <= kL0ASizeBytes, "Stage 2 L0A overflow");
static_assert(kS2L0b.offset(kS2NumL0Stages) <= kL0BSizeBytes, "Stage 2 L0B overflow");
static_assert(kS2L0c.offset(kS2NumCDStages) <= kL0CSizeBytes, "Stage 2 L0C overflow");

// v4.1: runtime BLOCK_M for Stage 2. The L1/L0 layout is sized for kS2BlockM =
// 256; tiles may alias it with 128 rows. 256 gives the fewest tiles (least
// B-side MTE2 traffic and per-tile overhead) and is used whenever it still
// spreads >= 32 tiles; otherwise 128 doubles the m-block count so the E2 fine-N
// split starts from more tiles (T=512 regressed 61.7 -> 69 us with forced 256).
__aicore__ inline uint32_t stage2_block_m(uint32_t shape_m, uint32_t shape_n) {
    if (ceil_div(shape_m, kS2BlockM) * ceil_div(shape_n, kS2BlockN) >= kNumAICores) {
        return kS2BlockM;
    }
    return kS2BlockM / 2u;
}

// E2: adaptive fine N-split for decode shapes. With the default 6 n-tiles a
// T <= 128 GEMM leaves (32 - 6*m_blocks) AICs idle while the fixed 11-13 MB of
// weights squeezes through few MTE2 engines. Choose the finest n tiling that
// spreads the tiles over (up to) all 32 AICs: full-K accumulation per tile is
// unchanged, so the results are bit-identical to the coarse tiling.
__aicore__ inline uint32_t stage2_adaptive_block_n(
    uint32_t shape_m, uint32_t shape_n, uint32_t blk_m = kS2BlockM) {
    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    if (num_m_blocks * ceil_div(shape_n, kS2BlockN) >= kNumAICores || num_m_blocks >= 5) {
        return kS2BlockN;
    }
    const uint32_t max_splits = kNumAICores / num_m_blocks;
    for (uint32_t d = (max_splits > 32u) ? 32u : max_splits; d >= 2; --d) {
        if (shape_n % d == 0 && shape_n / d >= 16u && shape_n / d <= kS2BlockN) {
            return shape_n / d;
        }
    }
    return kS2BlockN;
}

__aicore__ __forceinline__ void stage2_swizzle_tile(
    uint32_t tile_idx, uint32_t num_m_blocks, uint32_t num_n_blocks,
    uint32_t& m_blk, uint32_t& n_blk) {
    constexpr uint32_t kSwizzleM = 4;
    const uint32_t group_tiles = kSwizzleM * num_n_blocks;
    const uint32_t group_id = tile_idx / group_tiles;
    const uint32_t first_m = group_id * kSwizzleM;
    const uint32_t group_m = (first_m + kSwizzleM <= num_m_blocks)
                                 ? kSwizzleM : (num_m_blocks - first_m);
    const uint32_t in_group = tile_idx % group_tiles;
    m_blk = first_m + (in_group % group_m);
    n_blk = in_group / group_m;
}

// B-side prestage has no dependency on Stage 1. Only B/SF-B may be issued
// ahead of the stage gate; A/SF-A are the Stage-1 outputs and remain gated.
__aicore__ inline uint32_t aic_prestage_stage2_wqa(
    __gm__ float8_e4m3_t* gm_b, __gm__ int16_t* gm_sfb,
    uint32_t shape_m, uint32_t shape_n, uint32_t shape_k, uint32_t core_id,
    asc_load_l2_cache_mode l2_b_ctrl, uint32_t block_n = kS2BlockN,
    uint32_t blk_m = kS2BlockM) {
    const L1Tile<float8_e4m3_t> l1b(block_n, kS2BlockK, kS2L1b.addr);
    const L1Tile<int16_t> l1_sfb(block_n, kS2SfChunkPairs, kS2L1Sfb.addr);
    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    const uint32_t num_n_blocks = ceil_div(shape_n, block_n);
    const uint32_t num_k_blocks = ceil_div(shape_k, kS2BlockK);
    const uint32_t total_tiles = num_m_blocks * num_n_blocks;
    if (core_id >= total_tiles) return 0;
    uint32_t m_blk = 0, n_blk = 0;
    stage2_swizzle_tile(core_id, num_m_blocks, num_n_blocks, m_blk, n_blk);
    const uint32_t n_base = n_blk * block_n;
    const uint32_t n_actual = (n_base + block_n <= shape_n) ? block_n : (shape_n - n_base);
    const uint32_t sf_k_stride = shape_k / kMxSfDivisor;
    const uint32_t chunk_pairs = (sf_k_stride < kS2SfChunkPairs) ? sf_k_stride : kS2SfChunkPairs;
    uint32_t prestaged = 0;
    for (uint32_t k_blk = 0; k_blk < 2u && k_blk < num_k_blocks; ++k_blk) {
        const uint32_t k_base = k_blk * kS2BlockK;
        const uint32_t k_actual = (k_base + kS2BlockK <= shape_k) ? kS2BlockK : (shape_k - k_base);
        copy_gm_fp8_to_l1(l1b[k_blk], gm_b + static_cast<uint64_t>(n_base) * shape_k + k_base,
                          shape_k, n_actual, k_actual, l2_b_ctrl);
        if (k_blk == 0) {
            copy_gm_sf_kmajor_to_l1(l1_sfb[0], gm_sfb + static_cast<uint64_t>(n_base) * sf_k_stride,
                                    sf_k_stride, n_actual, chunk_pairs, l2_b_ctrl);
        }
        ++prestaged;
    }
    return prestaged;
}

__aicore__ inline void aic_mxfp8_gemm_to_gm(
    __gm__ float8_e4m3_t* gm_a,
    __gm__ int16_t* gm_sfa,
    __gm__ float8_e4m3_t* gm_b,
    __gm__ int16_t* gm_sfb,
    __gm__ bfloat16_t* gm_d,
    uint32_t shape_m,
    uint32_t shape_n,
    uint32_t shape_k,
    uint32_t core_id,
    asc_load_l2_cache_mode l2_a_ctrl,
    asc_load_l2_cache_mode l2_b_ctrl,
    asc_store_l2_cache_mode l2_d_ctrl,
    uint32_t prestaged_kblocks = 0,
    uint32_t block_n = kS2BlockN,
    uint32_t blk_m = kS2BlockM) {
    constexpr uint32_t BLOCK_M = kS2BlockM;  // L1 layout (max); runtime tile rows = blk_m <= BLOCK_M
    constexpr uint32_t BLOCK_K = kS2BlockK;
    constexpr uint32_t MAD_M = kS2MadM;
    constexpr uint32_t MAD_K = kS2MadK;
    constexpr uint32_t kNumL1Stages = kS2NumL1Stages;
    constexpr uint32_t kNumL0Stages = kS2NumL0Stages;
    constexpr uint32_t kNumCDStages = kS2NumCDStages;
    constexpr uint32_t kSfPairsPerBlock = kS2SfPairsPerBlock;
    constexpr uint32_t kSFKBlocks = kS2SfKBlocks;
    constexpr uint32_t kSfChunkPairs = kS2SfChunkPairs;
    constexpr uint32_t kNumSfStages = kS2NumSfStages;
    // Runtime-shaped tiles aliasing the constexpr (max-sized) L1/L0 layout.
    const L1Tile<float8_e4m3_t> l1a(kS2BlockM, BLOCK_K, kS2L1a.addr);
    const L1Tile<float8_e4m3_t> l1b(block_n, BLOCK_K, kS2L1b.addr);
    const L1Tile<int16_t> l1_sfa(kS2BlockM, kSfChunkPairs, kS2L1Sfa.addr);
    const L1Tile<int16_t> l1_sfb(block_n, kSfChunkPairs, kS2L1Sfb.addr);
    const L0ATile<float8_e4m3_t> l0a(kS2MadM, MAD_K, 0);
    const L0BTile<float8_e4m3_t> l0b(block_n, MAD_K, 0);  // S5: 2 slots, cycled per k_mad
    const L0CTile<float> l0c(kS2MadM, block_n, 0);

    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    const uint32_t num_n_blocks = ceil_div(shape_n, block_n);
    const uint32_t num_k_blocks = ceil_div(shape_k, BLOCK_K);
    const uint32_t total_tiles = num_m_blocks * num_n_blocks;
    const uint32_t sf_k_stride = shape_k / kMxSfDivisor;

    // CANN 9.3 API: 0-arg call enables N-direction (row-by-row) L0C fractal generation,
    // required by the asc_copy_l0c2gm/l0c2ub nz2nd row-major readout (DeepGEMM-Ascend style).
    asc_set_mmad_direction_n();

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_mte2_mte1{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_mte1_mte2{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> ev_mte1_m{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> ev_m_mte1{0};
    // S5: B ping-pong cycled per k_mad (not per m_sub -- B does not vary with m_sub).
    // Two slots let MTE1 prefetch the next k_mad's B while the current k_mad's MADs
    // still run; a single slot serialized them and cost prefill ~12%.
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> ev_m_bfree{2};
    // v4.1: L0C slot reuse guard (see the k_blk == 0 wait in the m_sub loop).
    constexpr PipeEvent<PIPE_FIX, PIPE_M> ev_fix_m{0};  // v4.1: one FIX->M credit per L0C slot
    // v4.1: SF owns an event space (DeepGEMM-Ascend kSFEventBase pattern) instead of
    // riding the AB L1 window. An SF chunk is loaded once per kSFKBlocks K-blocks and
    // its L1 slot is released when MTE1 has consumed the chunk, so SF traffic no
    // longer keeps an AB L1-stage credit open across a whole chunk.
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_sf_free{kNumL1Stages};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_sf_ready{kNumL1Stages};

    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
    notify<PIPE_M, PIPE_MTE1, 2>(ev_m_bfree);
    // One L1 arm for the whole grid (no per-tile drain): K=7168 spreads 7 SF chunks
    // over buffers 0,1,2,0,1,2,0, so the next tile's chunk 0 would collide with this
    // tile's chunk 6 (both buffer 0) -- the 3-deep in-flight credit alone cannot
    // certify that. Continuing the chunk->buffer map across tiles (tile_seq below,
    // advanced by each tile's chunk count) makes every consecutive chunk reload land
    // one buffer apart for ANY K, so the in-flight credit (which certifies MTE1 3
    // issues back, while the previous reader of that buffer ended 8+ k_blks back)
    // certifies safety and the MTE2 pipeline stays continuous across tiles.
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);

    uint32_t l1_tiles_issued = 0;
    uint32_t l0_stage = 0;
    uint32_t cd_stage = 0;
    uint32_t b_slot = 0;
    uint32_t cd_fixed[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};  // FIX->M credit outstanding per L0C slot
    // SF chunk counter continued across tiles: consecutive chunk loads (including
    // across tile boundaries) always land one buffer apart mod 3. Advancing by the
    // tile's chunk COUNT (not by 1) keeps this true for every K, not just K=7168.
    const uint32_t num_k_chunks = ceil_div(num_k_blocks, kSFKBlocks);
    uint32_t tile_seq = 0;

    // Swizzled M-grouped 2D tile order improves L2 weight reuse across AICs
    for (uint32_t tile_idx = core_id; tile_idx < total_tiles; tile_idx += kNumAICores) {
        uint32_t m_blk = 0, n_blk = 0;
        stage2_swizzle_tile(tile_idx, num_m_blocks, num_n_blocks, m_blk, n_blk);

        const uint32_t m_base = m_blk * blk_m;
        const uint32_t n_base = n_blk * block_n;
        const uint32_t m_actual = (m_base + blk_m <= shape_m) ? blk_m : (shape_m - m_base);
        const uint32_t n_actual = (n_base + block_n <= shape_n) ? block_n : (shape_n - n_base);
        const uint32_t num_m_sub = ceil_div(m_actual, MAD_M);

        for (uint32_t k_blk = 0; k_blk < num_k_blocks; ++k_blk) {
            const uint32_t k_base = k_blk * BLOCK_K;
            const uint32_t k_actual = (k_base + BLOCK_K <= shape_k) ? BLOCK_K : (shape_k - k_base);
            const uint32_t s = l1_tiles_issued % kNumL1Stages;
            ++l1_tiles_issued;
            const uint32_t k_within_chunk = k_blk % kSFKBlocks;
            const uint32_t sf_s = (k_blk / kSFKBlocks + tile_seq) % kNumSfStages;

            const bool preloaded_bs = (tile_idx == core_id) && (k_blk < prestaged_kblocks);

            wait(ev_mte1_mte2, s);
            copy_gm_fp8_to_l1(l1a[s],
                              gm_a + static_cast<uint64_t>(m_base) * shape_k + k_base,
                              shape_k, m_actual, k_actual, l2_a_ctrl);
            if (!preloaded_bs) {
                copy_gm_fp8_to_l1(l1b[s],
                                  gm_b + static_cast<uint64_t>(n_base) * shape_k + k_base,
                                  shape_k, n_actual, k_actual, l2_b_ctrl);
            }
            if (k_within_chunk == 0) {
                wait(ev_sf_free, sf_s);  // SF slot free (MTE1 released the previous chunk in it)
                // One SF chunk = kSFKBlocks K-blocks -> full 32B NZ fractal rows (16 pairs).
                // Issued inside the SAME MTE2 wait/notify window as the AB tiles: the single
                // ev_mte2_mte1[s] loaded event covers AB + SF transfers. Buffer reuse safety
                // comes from the triple buffer (see kNumSfStages): with the 3-deep AB
                // pipeline this reload's ev_mte1_mte2[s] credit covers MTE1 through
                // k_blk-3, past the last k_blk that read this SF buffer (k_blk-9).
                const uint32_t pair_base = k_base / kMxSfDivisor;
                const uint32_t chunk_pairs = (sf_k_stride - pair_base < kSfChunkPairs)
                                                 ? sf_k_stride - pair_base
                                                 : kSfChunkPairs;
                copy_gm_sf_kmajor_to_l1(l1_sfa[sf_s],
                                        gm_sfa + static_cast<uint64_t>(m_base) * sf_k_stride + pair_base,
                                        sf_k_stride, m_actual, chunk_pairs, l2_a_ctrl);
                if (!preloaded_bs) {
                    copy_gm_sf_kmajor_to_l1(l1_sfb[sf_s],
                                            gm_sfb + static_cast<uint64_t>(n_base) * sf_k_stride + pair_base,
                                            sf_k_stride, n_actual, chunk_pairs, l2_b_ctrl);
                }
            }
            if (k_within_chunk == 0) {
                notify(ev_sf_ready, sf_s);
            }
            notify(ev_mte2_mte1, s);

            wait(ev_mte2_mte1, s);
            if (k_within_chunk == 0) {
                wait(ev_sf_ready, sf_s);  // first L0 MX copy of this chunk needs its SF in L1
            }
            for (uint32_t k_mad = 0; k_mad < k_actual; k_mad += MAD_K) {
                const uint32_t k_len = (k_mad + MAD_K <= k_actual) ? MAD_K : (k_actual - k_mad);
                const bool is_first_k = (k_blk == 0 && k_mad == 0);
                const bool is_last_k = (k_blk == num_k_blocks - 1 && k_mad + MAD_K >= k_actual);

                // S5: B does not vary with m_sub -- load it once per k_mad into
                // l0b[b_slot], ping-ponged so the next k_mad's MTE1 copies overlap
                // this k_mad's MADs. MTE1 in-order execution makes the first A copy's
                // ev_mte1_m notify cover these earlier B copies as well.
                wait(ev_m_bfree, b_slot);
                const auto l0b_t = l0b[b_slot].as_mad_aligned(n_actual, k_len);
                copy_l1_to_l0b_fp8(l0b_t, l1b[s], 0, k_mad);
                copy_l1_to_l0b_mx(l0b_t, l1_sfb[sf_s], 0,
                                  static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                        k_mad / kMxSfDivisor));

                for (uint32_t m_sub = 0; m_sub < num_m_sub; ++m_sub) {
                    const uint32_t m_off = m_sub * MAD_M;
                    const uint32_t m_len = (m_off + MAD_M <= m_actual) ? MAD_M : (m_actual - m_off);
                    const uint32_t cur_l0 = l0_stage;
                    const uint32_t cur_cd = (cd_stage + m_sub) % kNumCDStages;

                    const auto l0a_t = l0a[cur_l0].as_mad_aligned(m_len, k_len);
                    const auto l0c_t = l0c[cur_cd].as_mad_aligned(m_len, n_actual);

                    // v4.1 L0C-slot reuse guard: the first (clearing) MAD of a sub-tile
                    // must wait for the FIX read of the slot's previous content.
                    if (k_blk == 0 && cd_fixed[cur_cd] != 0u) {
                        wait(ev_fix_m, cur_cd);
                        cd_fixed[cur_cd] = 0u;
                    }
                    wait(ev_m_mte1, cur_l0);
                    copy_l1_to_l0a_fp8(l0a_t, l1a[s], m_off, k_mad);
                    copy_l1_to_l0a_mx(l0a_t, l1_sfa[sf_s], m_off,
                                      static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                            k_mad / kMxSfDivisor));
                    notify(ev_mte1_m, cur_l0);

                    wait(ev_mte1_m, cur_l0);
                    mad_mx_fp8(l0c_t, l0a_t, l0b_t, m_len, n_actual, k_len,
                               is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE
                                         : asc_unit_flag_mode::ENABLE_KEEP,
                               is_first_k);
                    notify(ev_m_mte1, cur_l0);

                    if (is_last_k) {
                        copy_l0c_to_gm_bf16(
                            gm_d + static_cast<uint64_t>(m_base + m_off) * shape_n + n_base,
                            l0c_t, m_len, n_actual, shape_n, l2_d_ctrl,
                            asc_unit_flag_mode::ENABLE_UPDATE);
                        // FIX pipe: this slot's L0C read is complete once the copy lands (v4.1 guard).
                        notify(ev_fix_m, cur_cd);
                        cd_fixed[cur_cd] = 1u;
                    }
                    l0_stage ^= 1u;
                }
                // B slot free once the M pipe has executed every m_sub MAD of this k_mad.
                notify(ev_m_bfree, b_slot);
                b_slot ^= 1u;
            }
            notify(ev_mte1_mte2, s);
            if (k_within_chunk == kSFKBlocks - 1u || k_blk == num_k_blocks - 1u) {
                notify(ev_sf_free, sf_s);  // MTE1 has consumed every L0 MX copy of this chunk
            }
        }
        tile_seq += num_k_chunks;
        cd_stage = (cd_stage + num_m_sub) % kNumCDStages;
    }

    // Drain the residual L1 credits (one per stage) so Stage 4, which reuses event
    // ids {0..2} on this pipe pair, cannot pass its first wait on a stale notify.
    wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    wait<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
    // Drain both B slots' residual credits so a later caller of the same event ids
    // (Stage 4 reuses {2,3} on this pipe pair) cannot pass a wait on a stale notify.
    wait<PIPE_M, PIPE_MTE1, 2>(ev_m_bfree);
    // Drain outstanding FIX->M credits so no stale notify survives on these event ids.
    for (uint32_t slot = 0; slot < kNumCDStages; ++slot) {
        if (cd_fixed[slot] != 0u) {
            wait(ev_fix_m, slot);
            cd_fixed[slot] = 0u;
        }
    }
}

// ============================================================================
// v4 Stage 2 ROW-PIPELINED variant (Five-Question audit #1, P1-1).
//
// Tile distribution becomes m-exclusive: AIC c computes EVERY n_blk of the
// m_blk sequence {c, c+32, c+64, ...}. The two AIVs of block c quantize
// exactly those rows (Stage 1) and normalize them again (Stage 3), so the
// whole-stage inter-AIC barriers collapse into per-row-block intra-block
// credits:
//
//   AIV[2c+s] (PIPE_MTE3): quantize half-block rows -> set READY[buf]
//                           (buf = seq % 2; from seq >= 2 the AIV first waits
//                           FREE[buf] -- backpressure so it never overwrites
//                           the GM block the AIC is still loading)
//   AIC c    (PIPE_MTE2):  wait READY[buf] from both subblocks -> GEMM all
//                          n tiles of m_blk -> set FREE[buf] (every A-side
//                          MTE2 of the block has landed in L1) ->
//                          set READY2[buf] (PIPE_FIX: z_lora writes complete)
//   AIV[2c+s] (PIPE_MTE2): Stage 3 waits READY2[buf] -> consumes z_lora rows.
//
// Numerically identical to aic_mxfp8_gemm_to_gm: every tile independently
// accumulates over the full K, only the tile visit order changes.
//
// The B-side prestage (n_blk = 0, first two K-blocks) is issued BEFORE the
// first READY wait (Five-Question #2): the MTE2 pipe ordering keeps the
// A-side copies behind the wait while the weight loads overlap the tail of
// Stage 1. Enabled by the kernel only when num_m_blocks >= kRowPipelineMinMBlocks.
// ============================================================================
__aicore__ inline void aic_stage2_gemm_pipelined(
    __gm__ float8_e4m3_t* gm_a,
    __gm__ int16_t* gm_sfa,
    __gm__ float8_e4m3_t* gm_b,
    __gm__ int16_t* gm_sfb,
    __gm__ bfloat16_t* gm_d,
    uint32_t shape_m,
    uint32_t shape_n,
    uint32_t shape_k,
    uint32_t core_id,
    asc_load_l2_cache_mode l2_a_ctrl,
    asc_load_l2_cache_mode l2_b_ctrl,
    asc_store_l2_cache_mode l2_d_ctrl) {
    constexpr uint32_t BLOCK_M = kS2BlockM;
    constexpr uint32_t block_n = kS2BlockN;
    constexpr uint32_t BLOCK_K = kS2BlockK;
    constexpr uint32_t MAD_M = kS2MadM;
    constexpr uint32_t MAD_K = kS2MadK;
    constexpr uint32_t kNumL1Stages = kS2NumL1Stages;
    constexpr uint32_t kNumL0Stages = kS2NumL0Stages;
    constexpr uint32_t kNumCDStages = kS2NumCDStages;
    constexpr uint32_t kSfPairsPerBlock = kS2SfPairsPerBlock;
    constexpr uint32_t kSFKBlocks = kS2SfKBlocks;
    constexpr uint32_t kSfChunkPairs = kS2SfChunkPairs;
    constexpr uint32_t kNumSfStages = kS2NumSfStages;
    const L1Tile<float8_e4m3_t> l1a(kS2BlockM, BLOCK_K, kS2L1a.addr);
    const L1Tile<float8_e4m3_t> l1b(block_n, BLOCK_K, kS2L1b.addr);
    const L1Tile<int16_t> l1_sfa(kS2BlockM, kSfChunkPairs, kS2L1Sfa.addr);
    const L1Tile<int16_t> l1_sfb(block_n, kSfChunkPairs, kS2L1Sfb.addr);
    const L0ATile<float8_e4m3_t> l0a(kS2MadM, MAD_K, 0);
    const L0BTile<float8_e4m3_t> l0b(block_n, MAD_K, 0);
    const L0CTile<float> l0c(kS2MadM, block_n, 0);

    const uint32_t num_m_blocks = ceil_div(shape_m, BLOCK_M);
    const uint32_t num_n_blocks = ceil_div(shape_n, block_n);
    const uint32_t num_k_blocks = ceil_div(shape_k, BLOCK_K);
    const uint32_t sf_k_stride = shape_k / kMxSfDivisor;

    asc_set_mmad_direction_n();

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_mte2_mte1{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_mte1_mte2{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> ev_mte1_m{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> ev_m_mte1{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> ev_m_bfree{2};
    // v4.1: SF owns an event space (DeepGEMM-Ascend kSFEventBase pattern) instead of
    // riding the AB L1 window. An SF chunk is loaded once per kSFKBlocks K-blocks and
    // its L1 slot is released when MTE1 has consumed the chunk, so SF traffic no
    // longer keeps an AB L1-stage credit open across a whole chunk.
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_sf_free{kNumL1Stages};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_sf_ready{kNumL1Stages};

    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
    notify<PIPE_M, PIPE_MTE1, 2>(ev_m_bfree);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);

    // B-side prestage ahead of the first READY wait (weight loads overlap the
    // tail of Stage 1). Identical semantics to aic_prestage_stage2_wqa for
    // the m-exclusive first tile (m_blk = core_id, n_blk = 0).
    {
        const uint32_t n_base = 0;
        const uint32_t n_actual = (block_n <= shape_n) ? block_n : shape_n;
        const uint32_t chunk_pairs = (sf_k_stride < kSfChunkPairs) ? sf_k_stride : kSfChunkPairs;
        for (uint32_t k_blk = 0; k_blk < 2u && k_blk < num_k_blocks; ++k_blk) {
            const uint32_t k_base = k_blk * BLOCK_K;
            const uint32_t k_actual = (k_base + BLOCK_K <= shape_k) ? BLOCK_K : (shape_k - k_base);
            copy_gm_fp8_to_l1(l1b[k_blk], gm_b + static_cast<uint64_t>(n_base) * shape_k + k_base,
                              shape_k, n_actual, k_actual, l2_b_ctrl);
            if (k_blk == 0) {
                copy_gm_sf_kmajor_to_l1(l1_sfb[0],
                                        gm_sfb + static_cast<uint64_t>(n_base) * sf_k_stride,
                                        sf_k_stride, n_actual, chunk_pairs, l2_b_ctrl);
            }
        }
    }

    uint32_t l1_tiles_issued = 0;
    uint32_t l0_stage = 0;
    uint32_t cd_stage = 0;
    uint32_t b_slot = 0;
    const uint32_t num_k_chunks = ceil_div(num_k_blocks, kSFKBlocks);
    uint32_t tile_seq = 0;

    for (uint32_t seq = 0, m_blk = core_id; m_blk < num_m_blocks;
         m_blk += kNumAICores, ++seq) {
        const uint32_t buf = seq % kS12PipelineStages;
        // ---- P1-1 handshake: per-row-block READY replaces the whole-grid Barrier 1.
        // Waiting on PIPE_MTE2 gates exactly the pipe that reads x_fp8/x_sf.
        wait_intra_block(PIPE_MTE2, 0, kIntraS12ReadyBase + buf);
        wait_intra_block(PIPE_MTE2, 1, kIntraS12ReadyBase + buf);

        const uint32_t m_base = m_blk * BLOCK_M;
        const uint32_t m_actual = (m_base + BLOCK_M <= shape_m) ? BLOCK_M : (shape_m - m_base);

        for (uint32_t n_blk = 0; n_blk < num_n_blocks; ++n_blk) {
            const uint32_t n_base = n_blk * block_n;
            const uint32_t n_actual = (n_base + block_n <= shape_n) ? block_n : (shape_n - n_base);
            const uint32_t num_m_sub = ceil_div(m_actual, MAD_M);

            for (uint32_t k_blk = 0; k_blk < num_k_blocks; ++k_blk) {
                const uint32_t k_base = k_blk * BLOCK_K;
                const uint32_t k_actual = (k_base + BLOCK_K <= shape_k) ? BLOCK_K : (shape_k - k_base);
                const uint32_t s = l1_tiles_issued % kNumL1Stages;
                ++l1_tiles_issued;
                const uint32_t k_within_chunk = k_blk % kSFKBlocks;
                const uint32_t sf_s = (k_blk / kSFKBlocks + tile_seq) % kNumSfStages;

                const bool preloaded_bs = (seq == 0) && (n_blk == 0) && (k_blk < 2u);

                wait(ev_mte1_mte2, s);
                copy_gm_fp8_to_l1(l1a[s],
                                  gm_a + static_cast<uint64_t>(m_base) * shape_k + k_base,
                                  shape_k, m_actual, k_actual, l2_a_ctrl);
                if (!preloaded_bs) {
                    copy_gm_fp8_to_l1(l1b[s],
                                      gm_b + static_cast<uint64_t>(n_base) * shape_k + k_base,
                                      shape_k, n_actual, k_actual, l2_b_ctrl);
                }
                if (k_within_chunk == 0) {
                    wait(ev_sf_free, sf_s);  // SF slot free (MTE1 released the previous chunk in it)
                    const uint32_t pair_base = k_base / kMxSfDivisor;
                    const uint32_t chunk_pairs = (sf_k_stride - pair_base < kSfChunkPairs)
                                                     ? sf_k_stride - pair_base
                                                     : kSfChunkPairs;
                    copy_gm_sf_kmajor_to_l1(l1_sfa[sf_s],
                                            gm_sfa + static_cast<uint64_t>(m_base) * sf_k_stride + pair_base,
                                            sf_k_stride, m_actual, chunk_pairs, l2_a_ctrl);
                    if (!preloaded_bs) {
                        copy_gm_sf_kmajor_to_l1(l1_sfb[sf_s],
                                                gm_sfb + static_cast<uint64_t>(n_base) * sf_k_stride + pair_base,
                                                sf_k_stride, n_actual, chunk_pairs, l2_b_ctrl);
                    }
                }
                if (k_within_chunk == 0) {
                notify(ev_sf_ready, sf_s);
            }
            notify(ev_mte2_mte1, s);

                wait(ev_mte2_mte1, s);
                if (k_within_chunk == 0) {
                    wait(ev_sf_ready, sf_s);  // first L0 MX copy of this chunk needs its SF in L1
                }
                for (uint32_t k_mad = 0; k_mad < k_actual; k_mad += MAD_K) {
                    const uint32_t k_len = (k_mad + MAD_K <= k_actual) ? MAD_K : (k_actual - k_mad);
                    const bool is_first_k = (k_blk == 0 && k_mad == 0);
                    const bool is_last_k = (k_blk == num_k_blocks - 1 && k_mad + MAD_K >= k_actual);

                    wait(ev_m_bfree, b_slot);
                    const auto l0b_t = l0b[b_slot].as_mad_aligned(n_actual, k_len);
                    copy_l1_to_l0b_fp8(l0b_t, l1b[s], 0, k_mad);
                    copy_l1_to_l0b_mx(l0b_t, l1_sfb[sf_s], 0,
                                      static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                            k_mad / kMxSfDivisor));

                    for (uint32_t m_sub = 0; m_sub < num_m_sub; ++m_sub) {
                        const uint32_t m_off = m_sub * MAD_M;
                        const uint32_t m_len = (m_off + MAD_M <= m_actual) ? MAD_M : (m_actual - m_off);
                        const uint32_t cur_l0 = l0_stage;
                        const uint32_t cur_cd = (cd_stage + m_sub) % kNumCDStages;

                        const auto l0a_t = l0a[cur_l0].as_mad_aligned(m_len, k_len);
                        const auto l0c_t = l0c[cur_cd].as_mad_aligned(m_len, n_actual);

                        wait(ev_m_mte1, cur_l0);
                        copy_l1_to_l0a_fp8(l0a_t, l1a[s], m_off, k_mad);
                        copy_l1_to_l0a_mx(l0a_t, l1_sfa[sf_s], m_off,
                                          static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                                k_mad / kMxSfDivisor));
                        notify(ev_mte1_m, cur_l0);

                        wait(ev_mte1_m, cur_l0);
                        mad_mx_fp8(l0c_t, l0a_t, l0b_t, m_len, n_actual, k_len,
                                   is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE
                                             : asc_unit_flag_mode::ENABLE_KEEP,
                                   is_first_k);
                        notify(ev_m_mte1, cur_l0);

                        if (is_last_k) {
                            copy_l0c_to_gm_bf16(
                                gm_d + static_cast<uint64_t>(m_base + m_off) * shape_n + n_base,
                                l0c_t, m_len, n_actual, shape_n, l2_d_ctrl,
                                asc_unit_flag_mode::ENABLE_UPDATE);
                        }
                        l0_stage ^= 1u;
                    }
                    notify(ev_m_bfree, b_slot);
                    b_slot ^= 1u;
                }
                notify(ev_mte1_mte2, s);
            if (k_within_chunk == kSFKBlocks - 1u || k_blk == num_k_blocks - 1u) {
                notify(ev_sf_free, sf_s);  // MTE1 has consumed every L0 MX copy of this chunk
            }
            }
            tile_seq += num_k_chunks;
            cd_stage = (cd_stage + num_m_sub) % kNumCDStages;
        }

        // ---- A side of this row block has fully landed in L1: the GM region is
        // overwritable by the producing AIVs (backpressure credit, PIPE_MTE2 =
        // the pipe that issued the loads, so in-order execution certifies it).
        set_intra_block(PIPE_MTE2, 0, kIntraS12FreeBase + buf);
        set_intra_block(PIPE_MTE2, 1, kIntraS12FreeBase + buf);
        // ---- z_lora FIX writes of this row block are complete: Stage 3 AIVs may
        // start reading their half-block (PIPE_FIX = the pipe that wrote GM).
        set_intra_block(PIPE_FIX, 0, kIntraS23ReadyBase + buf);
        set_intra_block(PIPE_FIX, 1, kIntraS23ReadyBase + buf);
    }

    // Same residual-credit drains as aic_mxfp8_gemm_to_gm: Stage 4 reuses these
    // event ids on the same pipe pairs.
    wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    wait<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
    wait<PIPE_M, PIPE_MTE1, 2>(ev_m_bfree);
}

// ============================================================================
// Stage 4 FAST PATH (head_dim == 512):
//   AIC MXFP8 GEMM #2 (wq_b) DIRECTLY PIPED TO AIV UB via asc_copy_l0c2ub!
// v4.1 (MTE2-bound fix, measured on 141.61.141.54): Stage 4 was MTE2-bound --
// aic_mte2 busy 338 us of the 381 us stage wall-clock at T=6832, while MAC was
// busy only 219 us. With BLOCK_M = 64 every tile reloaded its 0.75 MB w_qb
// block (1712 tiles -> 1348 MB through MTE2). BLOCK_M is now runtime-selected
// (stage4_block_m): 128 when that still yields >= 32 tiles, else 64, so decode
// latency is unchanged while prefill B-side traffic is halved.
//   - BLOCK_N = 512 (= 1 complete Query Head!), BLOCK_K = 256
//   - MAD_M = 32 (sub-tile m_sub -> AIV m_sub & 1), MAD_N = 512, MAD_K = 64
//   - L1: 2 B slots (256 KiB), 3 SF slots (60 KiB), up to 192 KiB for A.
//   - Eliminates ALL [T, H*D] GM write + GM read traffic (224~448 MB saved)!
//   - Overlaps 100% of UnitRmsNorm Vector work behind wq_b Cube execution!
// ============================================================================

inline constexpr uint32_t kStage4BlockM = 128;  // L1 layout size (= max runtime block, see stage4_block_m)
inline constexpr uint32_t kStage4MadM = 32;
inline constexpr uint32_t kStage4HeadDim = 512;
inline constexpr uint32_t kStage4NumEpiStages = 3;
inline constexpr uint8_t kStage4EpiReadyBase = 0;  // flags 0, 1, 2
inline constexpr uint8_t kStage4EpiFreeBase = 3;   // flags 3, 4, 5

// Runtime BLOCK_M for Stage 4: 128 when it still yields >= kNumAICores tiles
// (half as many tiles = half the w_qb B-side MTE2 traffic), else 64 for decode
// shapes, where tiles are head-bound anyway and a fatter tile would only
// lengthen the per-tile critical path.
//
// UPPER BOUND IS 128, not 256: L0C holds kNumCDStages = 4 sub-tiles of 32 rows,
// and every m_sub accumulates in its own slot across ALL K-blocks. A 256-row
// tile has 8 sub-tiles, so sub-tiles 4..7 would wrap onto the slots of 0..3
// and overwrite their partial sums (verified on hardware: q cos ~0.70). To go
// beyond 128 the k-loop must be re-entered per group of 4 sub-tiles, which
// reloads B per group and gives up the traffic saving.
__aicore__ __host__ inline uint32_t stage4_block_m(uint32_t shape_m, uint32_t num_heads) {
    if (((shape_m + 127u) / 128u) * num_heads >= kNumAICores) {
        return 128u;
    }
    return 64u;
}

// Shared UB layout agreed between AIC (copy_l0c_to_ub_bf16) and AIV (vf_unit_rmsnorm_d512):
//   ub_in[2]    : 2 * 32 * 512 * 2B =  64 KiB  [0x00000 .. 0x10000)   (BF16 GEMM result)
//   ub_out[2]   : 2 * 32 * 512 * 2B =  64 KiB  [0x10000 .. 0x20000)
//   ub_gamma    : 512 * 2B          =   1 KiB  [0x20000 .. 0x20400)
//   Total       :                     129 KiB <= 244 KiB usable UB
// P0-2 (FP32 direct L0C->UB) was attempted and is BLOCKED on this stack (CANN 9.3.0 /
// bisheng 15.0.5, dav-3510, on-hw 2026-12-10): the copy side works (copy_l0c_to_ub_f32
// with QF322F32_PRE yields exact FP32 values in UB, verified via contiguous loadalign),
// but every 32-bit non-contiguous UB->VRF primitive needed for the AIV even/odd lane
// pairing (asc_loadalign_deintlv u32/f32, UB-indexed asc_gather f32) reads back all
// zeros on hardware. Keep the BF16 boundary: it also preserves bit-level parity with
// the eager reference chain. See 閹嗗厴閻╂﹢妫堕幎銉ユ啞 P0-2 and the CANN 9.3 adaptation notes.
inline constexpr UBTile<bfloat16_t> kStage4UbIn(kStage4MadM, kStage4HeadDim, 0);
inline constexpr UBTile<bfloat16_t> kStage4UbOut(
    kStage4MadM, kStage4HeadDim, kStage4UbIn.offset(kStage4NumEpiStages));
inline constexpr uintptr_t kStage4UbGammaAddr = kStage4UbOut.offset(kStage4NumEpiStages);
static_assert(kStage4UbGammaAddr + kStage4HeadDim * sizeof(bfloat16_t) <= kUBUsableBytes,
              "Stage 4 fused epilogue UB overflow");

inline constexpr uint32_t kS4BlockN = kStage4HeadDim;
inline constexpr uint32_t kS4BlockK = 256;  // measured cold T=8/48/96/192: 256 beats 128 (e.g. T48 87->84us, T192 156->142us).
inline constexpr uint32_t kS4MadK = 64;
inline constexpr uint32_t kS4NumL1Stages = 2;
inline constexpr uint32_t kS4NumL0Stages = 2;
inline constexpr uint32_t kS4NumCDStages = 4;  // v4.1: use the full L0C (4 x 32x512xFP32 = 256 KB)
inline constexpr uint32_t kS4SfPairsPerBlock = kS4BlockK / kMxSfDivisor;
static_assert(kMxSfFractalPairs % kS4SfPairsPerBlock == 0, "SF chunk must fill fractal rows");
inline constexpr uint32_t kS4SfKBlocks = kMxSfFractalPairs / kS4SfPairsPerBlock;
inline constexpr uint32_t kS4SfChunkPairs = kS4SfKBlocks * kS4SfPairsPerBlock;
inline constexpr uint32_t kS4NumSfStages = 3;
// Keep the prestaged weight ring at a fixed address. The A region can hold
// six 128-row or eight 96-row K blocks, including the entire R=1536 query.
inline constexpr L1Tile<float8_e4m3_t> kS4L1b(kS4BlockN, kS4BlockK);
inline constexpr L1Tile<int16_t> kS4L1Sfa(kStage4BlockM, kS4SfChunkPairs, kS4L1b.offset(kS4NumL1Stages));
inline constexpr L1Tile<int16_t> kS4L1Sfb(kS4BlockN, kS4SfChunkPairs, kS4L1Sfa.offset(kS4NumSfStages));
inline constexpr uintptr_t kS4AStart = kS4L1Sfb.offset(kS4NumSfStages);
inline constexpr uint32_t kS4ABytes = 192 * 1024;
inline constexpr uint32_t kS4DecodeRows = 96;
inline constexpr uint32_t kS4DecodeSlots = kS4ABytes / (kS4DecodeRows * kS4BlockK);
inline constexpr uint32_t kS4FullSlots = kS4ABytes / (kStage4BlockM * kS4BlockK);
static_assert(kS4AStart + kS4ABytes <= kL1SizeBytes, "Stage 4 L1 overflow");
static_assert(kS4FullSlots >= kS4NumL1Stages && kS4DecodeSlots >= kS4NumL1Stages);
static_assert(kS4DecodeRows % kFracMN == 0 && kS4DecodeRows <= kStage4BlockM);
inline constexpr uint32_t kS4MaxSubs = kStage4BlockM / kStage4MadM;
inline constexpr L0ATile<float8_e4m3_t> kS4L0a(kStage4MadM, kS4MadK, 0);
inline constexpr L0BTile<float8_e4m3_t> kS4L0b(kS4BlockN, kS4MadK, 0);
inline constexpr L0CTile<float> kS4L0c(kStage4MadM, kS4BlockN, 0);
static_assert(kS4L0a.offset(kS4NumL0Stages * kS4MaxSubs) <= kL0ASizeBytes, "Stage 4 L0A overflow");
static_assert(kS4L0b.offset(kS4NumL0Stages) <= kL0BSizeBytes, "Stage 4 L0B overflow");
static_assert(kS4L0c.offset(kS4NumCDStages) <= kL0CSizeBytes, "Stage 4 L0C overflow");

// wq_b B/SF-B prestage after Stage 2 drains L1 and before Barrier 3. This
// overlaps the next GEMM's weight loads with the AIV q_norm/quant stage.
__aicore__ inline uint32_t aic_prestage_stage4_wqb(
    __gm__ float8_e4m3_t* gm_b, __gm__ int16_t* gm_sfb,
    uint32_t shape_m, uint32_t num_heads, uint32_t r_dim, uint32_t core_id,
    asc_load_l2_cache_mode l2_b_ctrl, uint32_t blk_m = kStage4BlockM,
    bool b_block_major = false) {
    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    const uint32_t num_k_blocks = ceil_div(r_dim, kS4BlockK);
    const uint32_t total_tiles = num_m_blocks * num_heads;
    const bool m_inner = (num_m_blocks > 1u);
    const uint32_t first_tile = m_inner
        ? static_cast<uint32_t>(static_cast<uint64_t>(core_id) * total_tiles / kNumAICores)
        : core_id;
    if (first_tile >= total_tiles) return 0;
    const uint32_t head_idx = m_inner ? (first_tile / num_m_blocks) : (first_tile % num_heads);
    const uint32_t n_base = head_idx * kS4BlockN;
    const uint32_t sf_k_stride = r_dim / kMxSfDivisor;
    const uint32_t chunk_pairs = (sf_k_stride < kS4SfChunkPairs) ? sf_k_stride : kS4SfChunkPairs;
    uint32_t prestaged = 0;
    // Fill ALL kS4NumL1Stages B buffers while the AIV runs Stage 3: otherwise
    // the last ring slot would only be filled after Barrier 3.
    for (uint32_t k_blk = 0; k_blk < kS4NumL1Stages && k_blk < num_k_blocks; ++k_blk) {
        const uint32_t k_base = k_blk * kS4BlockK;
        const uint32_t k_actual = (k_base + kS4BlockK <= r_dim) ? kS4BlockK : (r_dim - k_base);
        const uint64_t b_off = b_block_major
            ? (static_cast<uint64_t>(head_idx) * num_k_blocks + k_blk) * (kS4BlockN * kS4BlockK)
            : static_cast<uint64_t>(n_base) * r_dim + k_base;
        if (b_block_major) {
            copy_gm_packed_nz_to_l1(kS4L1b[k_blk], gm_b + b_off,
                                    kS4BlockN * kS4BlockK);
        } else {
            copy_gm_fp8_to_l1(kS4L1b[k_blk], gm_b + b_off, r_dim, kS4BlockN, k_actual, l2_b_ctrl);
        }
        if (k_blk == 0) {
            copy_gm_sf_kmajor_to_l1(kS4L1Sfb[0], gm_sfb + static_cast<uint64_t>(n_base) * sf_k_stride,
                                    sf_k_stride, kS4BlockN, chunk_pairs, l2_b_ctrl);
        }
        ++prestaged;
    }
    return prestaged;
}

__aicore__ inline void aic_stage4_wqb_fused_d512(
    __gm__ float8_e4m3_t* gm_ql_fp8,
    __gm__ int16_t* gm_ql_sf,
    __gm__ float8_e4m3_t* gm_w_qb,
    __gm__ int16_t* gm_w_qb_sf,
    uint32_t shape_m,
    uint32_t num_heads,
    uint32_t r_dim,
    uint32_t core_id,
    asc_load_l2_cache_mode l2_a_ctrl,
    asc_load_l2_cache_mode l2_b_ctrl,
    uint32_t prestaged_kblocks = 0,
    uint32_t blk_m = kStage4BlockM,
    bool b_block_major = false) {
    constexpr uint32_t BLOCK_M = kStage4BlockM;  // L1 layout (max); runtime tile rows = blk_m <= BLOCK_M
    constexpr uint32_t BLOCK_N = kS4BlockN;
    constexpr uint32_t BLOCK_K = kS4BlockK;
    constexpr uint32_t MAD_M = kStage4MadM;
    constexpr uint32_t MAD_N = kS4BlockN;
    constexpr uint32_t MAD_K = kS4MadK;
    constexpr uint32_t kNumL1Stages = kS4NumL1Stages;
    constexpr uint32_t kNumL0Stages = kS4NumL0Stages;
    constexpr uint32_t kNumCDStages = kS4NumCDStages;
    constexpr uint32_t kSfPairsPerBlock = kS4SfPairsPerBlock;
    constexpr uint32_t kSFKBlocks = kS4SfKBlocks;
    constexpr uint32_t kSfChunkPairs = kS4SfChunkPairs;
    constexpr uint32_t kNumSfStages = kS4NumSfStages;
    constexpr L1Tile<float8_e4m3_t> l1b = kS4L1b;
    constexpr L1Tile<int16_t> l1_sfa = kS4L1Sfa;
    constexpr L1Tile<int16_t> l1_sfb = kS4L1Sfb;
    constexpr L0ATile<float8_e4m3_t> l0a = kS4L0a;
    constexpr L0BTile<float8_e4m3_t> l0b = kS4L0b;
    constexpr L0CTile<float> l0c = kS4L0c;

    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    const uint32_t num_k_blocks = ceil_div(r_dim, BLOCK_K);
    const uint32_t total_tiles = num_m_blocks * num_heads;
    const uint32_t sf_k_stride = r_dim / kMxSfDivisor;

    // Single M tile: each additional head on this core consumes exactly the
    // same Q-LoRA and scales. Keep both immutable after the first head.
    // Multi-tile prefill and larger ranks retain the two-slot streaming path.
    const bool compact = shape_m <= kS4DecodeRows;
    const uint32_t a_rows = compact ? kS4DecodeRows : kStage4BlockM;
    const L1Tile<float8_e4m3_t> l1a(a_rows, BLOCK_K, kS4AStart);
    const bool keep_q = num_m_blocks == 1 && num_heads > kNumAICores &&
                        num_k_blocks <= (compact ? kS4DecodeSlots : kS4FullSlots) &&
                        num_k_blocks <= kNumSfStages * kSFKBlocks;

    // CANN 9.3 API: 0-arg call enables N-direction (row-by-row) L0C fractal generation,
    // required by the asc_copy_l0c2gm/l0c2ub nz2nd row-major readout (DeepGEMM-Ascend style).
    asc_set_mmad_direction_n();

    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_mte2_mte1{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_mte1_mte2{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> ev_mte1_m{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> ev_m_mte1{0};
    // v4.1: one FIX->M credit per L0C slot (see the L0C-slot reuse guard below).
    constexpr PipeEvent<PIPE_FIX, PIPE_M> ev_fix_m{1};
    // v4.1: SF owns an event space (DeepGEMM-Ascend kSFEventBase pattern) instead of
    // riding the AB L1 window. An SF chunk is loaded once per kSFKBlocks K-blocks and
    // its L1 slot is released when MTE1 has consumed the chunk, so SF traffic no
    // longer keeps an AB L1-stage credit open across a whole chunk.
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> ev_sf_free{kNumL1Stages};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ev_sf_ready{kNumL1Stages};

    notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
    uint32_t cd_fixed[4] = {0u, 0u, 0u, 0u};  // FIX->M credit outstanding per L0C slot

    uint32_t cd_stage = 0;
    uint32_t aiv_step[2] = {0, 0};
    uint32_t l1_tiles_issued = 0;
    uint32_t ab_slot = 0;
    // SF chunk counter continued across tiles (safety argument in Stage 2).
    const uint32_t num_k_chunks = ceil_div(num_k_blocks, kSFKBlocks);
    uint32_t tile_seq = 0;

    // m-inner contiguous chunks ONLY when a core owns >1 m-block: the next m-block
    // then re-reads the same head's w_qb from L2. Single m-block keeps the strided
    // head order (measured ~1.4us faster at T=48/96).
    const bool m_inner = (num_m_blocks > 1u);
    const uint32_t tiles_begin = m_inner
        ? static_cast<uint32_t>(static_cast<uint64_t>(core_id) * total_tiles / kNumAICores)
        : core_id;
    const uint32_t tiles_end = m_inner
        ? static_cast<uint32_t>(static_cast<uint64_t>(core_id + 1) * total_tiles / kNumAICores)
        : total_tiles;
    const uint32_t tiles_step = m_inner ? 1u : kNumAICores;
    for (uint32_t tile_idx = tiles_begin; tile_idx < tiles_end; tile_idx += tiles_step) {
        const uint32_t m_blk = m_inner ? (tile_idx % num_m_blocks) : (tile_idx / num_heads);
        const uint32_t head_idx = m_inner ? (tile_idx / num_m_blocks) : (tile_idx % num_heads);
        const uint32_t m_base = m_blk * blk_m;
        const uint32_t n_base = head_idx * BLOCK_N;
        const uint32_t m_actual = (m_base + blk_m <= shape_m) ? blk_m : (shape_m - m_base);
        const uint32_t num_m_sub = ceil_div(m_actual, MAD_M);
        const bool load_q = !keep_q || tile_idx == tiles_begin;

        for (uint32_t k_blk = 0; k_blk < num_k_blocks; ++k_blk) {
            const uint32_t k_base = k_blk * BLOCK_K;
            const uint32_t k_actual = (k_base + BLOCK_K <= r_dim) ? BLOCK_K : (r_dim - k_base);
            const uint32_t s = l1_tiles_issued % kNumL1Stages;
            ++l1_tiles_issued;
            const uint32_t k_within_chunk = k_blk % kSFKBlocks;
            const uint32_t sf_s = (k_blk / kSFKBlocks + tile_seq) % kNumSfStages;

            const bool preloaded_bs = (tile_idx == tiles_begin) && (k_blk < prestaged_kblocks);

            const auto a_tile = l1a[keep_q ? k_blk : s];
            const auto a_sf = l1_sfa[keep_q ? k_blk / kSFKBlocks : sf_s];
            wait(ev_mte1_mte2, s);
            if (load_q) {
                copy_gm_fp8_to_l1(a_tile,
                                  gm_ql_fp8 + static_cast<uint64_t>(m_base) * r_dim + k_base,
                                  r_dim, m_actual, k_actual, l2_a_ctrl);
            }
            if (!preloaded_bs) {
                const uint64_t b_off = b_block_major
                    ? (static_cast<uint64_t>(head_idx) * num_k_blocks + k_blk) * (BLOCK_N * BLOCK_K)
                    : static_cast<uint64_t>(n_base) * r_dim + k_base;
                if (b_block_major) {
                    copy_gm_packed_nz_to_l1(l1b[s], gm_w_qb + b_off, BLOCK_N * BLOCK_K);
                } else {
                    copy_gm_fp8_to_l1(l1b[s], gm_w_qb + b_off, r_dim, BLOCK_N, k_actual, l2_b_ctrl);
                }
            }
            if (k_within_chunk == 0) {
                wait(ev_sf_free, sf_s);  // SF slot free (MTE1 released the previous chunk in it)
                // One SF chunk = kSFKBlocks K-blocks -> full 32B NZ fractal rows (16 pairs).
                // Issued inside the SAME MTE2 wait/notify window as the AB tiles (see
                // aic_mxfp8_gemm_to_gm for the safety argument).
                const uint32_t pair_base = k_base / kMxSfDivisor;
                const uint32_t chunk_pairs = (sf_k_stride - pair_base < kSfChunkPairs)
                                                 ? sf_k_stride - pair_base
                                                 : kSfChunkPairs;
                if (load_q) {
                    copy_gm_sf_kmajor_to_l1(a_sf,
                                            gm_ql_sf + static_cast<uint64_t>(m_base) * sf_k_stride + pair_base,
                                            sf_k_stride, m_actual, chunk_pairs, l2_a_ctrl);
                }
                if (!preloaded_bs) {
                    copy_gm_sf_kmajor_to_l1(l1_sfb[sf_s],
                                            gm_w_qb_sf + static_cast<uint64_t>(n_base) * sf_k_stride + pair_base,
                                            sf_k_stride, BLOCK_N, chunk_pairs, l2_b_ctrl);
                }
            }
            if (k_within_chunk == 0) {
                notify(ev_sf_ready, sf_s);
            }
            notify(ev_mte2_mte1, s);

            wait(ev_mte2_mte1, s);
            if (k_within_chunk == 0) {
                wait(ev_sf_ready, sf_s);  // first L0 MX copy of this chunk needs its SF in L1
            }
            for (uint32_t k_mad = 0; k_mad < k_actual; k_mad += MAD_K) {
                const uint32_t k_len = (k_mad + MAD_K <= k_actual) ? MAD_K : (k_actual - k_mad);
                const bool is_first_k = (k_blk == 0 && k_mad == 0);
                const bool is_last_k = (k_blk == num_k_blocks - 1 && k_mad + MAD_K >= k_actual);

                // One L0 credit covers B and *all* its M slices. The two
                // groups are disjoint, so MTE1 can fill the next K step
                // while Cube reads this group, even at four M slices.
                wait(ev_m_mte1, ab_slot);
                const uint32_t a_base = ab_slot * kS4MaxSubs;
                const auto l0b_t = l0b[ab_slot].as_mad_aligned(BLOCK_N, k_len);
                copy_l1_to_l0b_fp8(l0b_t, l1b[s], 0, k_mad);
                copy_l1_to_l0b_mx(l0b_t, l1_sfb[sf_s], 0,
                                  static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                        k_mad / kMxSfDivisor));

                for (uint32_t m_sub = 0; m_sub < num_m_sub; ++m_sub) {
                    const uint32_t m_off = m_sub * MAD_M;
                    const uint32_t m_len = (m_off + MAD_M <= m_actual) ? MAD_M : (m_actual - m_off);
                    const auto a = l0a[a_base + m_sub].as_mad_aligned(m_len, k_len);
                    copy_l1_to_l0a_fp8(a, a_tile, m_off, k_mad);
                    copy_l1_to_l0a_mx(a, a_sf, m_off,
                                      static_cast<uint16_t>(k_within_chunk * kSfPairsPerBlock +
                                                            k_mad / kMxSfDivisor));
                }
                notify(ev_mte1_m, ab_slot);
                wait(ev_mte1_m, ab_slot);

                for (uint32_t m_sub = 0; m_sub < num_m_sub; ++m_sub) {
                    const uint32_t m_off = m_sub * MAD_M;
                    const uint32_t m_len = (m_off + MAD_M <= m_actual) ? MAD_M : (m_actual - m_off);
                    const uint32_t cur_cd = (cd_stage + m_sub) % kNumCDStages;

                    const auto l0a_t = l0a[a_base + m_sub].as_mad_aligned(m_len, k_len);
                    const auto l0c_t = l0c[cur_cd].as_mad_aligned(m_len, BLOCK_N);

                    // FIX may still be draining an older head into AIV UB.
                    if (is_first_k && cd_fixed[cur_cd] != 0u) {
                        wait(ev_fix_m, cur_cd);
                        cd_fixed[cur_cd] = 0u;
                    }
                    mad_mx_fp8(l0c_t, l0a_t, l0b_t, m_len, BLOCK_N, k_len,
                               is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE
                                         : asc_unit_flag_mode::ENABLE_KEEP,
                               is_first_k);

                    if (is_last_k) {
                        const uint8_t target_aiv = static_cast<uint8_t>(m_sub & 1u);  // sub-tiles alternate between the two AIVs
                        const uint32_t ub_s = aiv_step[target_aiv] % kStage4NumEpiStages;
                        if (aiv_step[target_aiv] >= kStage4NumEpiStages) {
                            wait_intra_block(PIPE_FIX, target_aiv,
                                             static_cast<uint8_t>(kStage4EpiFreeBase + ub_s));
                        }
                        // Keep the BF16 rounding boundary used by the eager reference.
                        // (FP32 direct variant copy_l0c_to_ub_f32 exists but is blocked by
                        // CANN 9.3.0-beta AIV-side primitive issues -- see the UB layout note.)
                        copy_l0c_to_ub_bf16(kStage4UbIn[ub_s], l0c_t, m_len, BLOCK_N, target_aiv,
                                            asc_unit_flag_mode::ENABLE_UPDATE);
                        // FIX pipe: this slot's L0C read is complete once the copy lands.
                        notify(ev_fix_m, cur_cd);
                        cd_fixed[cur_cd] = 1u;
                        set_intra_block(PIPE_FIX, target_aiv,
                                        static_cast<uint8_t>(kStage4EpiReadyBase + ub_s));
                        ++aiv_step[target_aiv];
                    }
                }
                notify(ev_m_mte1, ab_slot);
                ab_slot ^= 1u;
            }
            notify(ev_mte1_mte2, s);
            if (k_within_chunk == kSFKBlocks - 1u || k_blk == num_k_blocks - 1u) {
                notify(ev_sf_free, sf_s);  // MTE1 has consumed every L0 MX copy of this chunk
            }
        }
        tile_seq += num_k_chunks;
        cd_stage = (cd_stage + num_m_sub) % kNumCDStages;
    }

    // Drain final AIV consumption acknowledgments so intra-block state stays clean
    for (uint8_t aiv = 0; aiv < 2; ++aiv) {
        const uint32_t pending = aiv_step[aiv] < kStage4NumEpiStages ? aiv_step[aiv] : kStage4NumEpiStages;
        for (uint32_t k = 0; k < pending; ++k) {
            const uint32_t ub_s = (aiv_step[aiv] - pending + k) % kStage4NumEpiStages;
            wait_intra_block(PIPE_FIX, aiv, static_cast<uint8_t>(kStage4EpiFreeBase + ub_s));
        }
    }
    // Drain outstanding FIX->M credits so no stale notify survives on these event ids.
    for (uint32_t slot = 0; slot < kNumCDStages; ++slot) {
        if (cd_fixed[slot] != 0u) {
            wait(ev_fix_m, slot);
            cd_fixed[slot] = 0u;
        }
    }

    wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(ev_mte1_mte2);
    wait<PIPE_MTE1, PIPE_MTE2, kNumSfStages>(ev_sf_free);
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(ev_m_mte1);
}

template <bool kHasGamma>
__aicore__ inline void aiv_stage4_epilogue_d512(
    __gm__ bfloat16_t* gm_q_out,
    __gm__ bfloat16_t* gm_q_gamma,
    uint32_t shape_m,
    uint32_t num_heads,
    uint32_t core_id,
    uint8_t subblock_id,
    float eps_q,
    asc_store_l2_cache_mode l2_store_ctrl,
    uint32_t blk_m = kStage4BlockM) {
    const uint32_t num_m_blocks = ceil_div(shape_m, blk_m);
    const uint32_t total_tiles = num_m_blocks * num_heads;

    auto* ub_gamma = reinterpret_cast<__ubuf__ bfloat16_t*>(kStage4UbGammaAddr);
    if constexpr (kHasGamma) {
        asc_copy_gm2ub_align(ub_gamma, gm_q_gamma, 1, kStage4HeadDim * sizeof(bfloat16_t),
                             0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             kStage4HeadDim * sizeof(bfloat16_t),
                             kStage4HeadDim * sizeof(bfloat16_t));
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> ev_gamma{4};
        notify(ev_gamma);
        wait(ev_gamma);
    }

    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ev_v_mte3{0};
    constexpr PipeEvent<PIPE_MTE3, PIPE_V> ev_mte3_v{0};
    const uint64_t gm_row_stride_bytes = static_cast<uint64_t>(num_heads) * kStage4HeadDim * sizeof(bfloat16_t);
    constexpr uint32_t kRowBytes = kStage4HeadDim * sizeof(bfloat16_t);

    uint32_t step = 0;
    const bool m_inner = (num_m_blocks > 1u);
    const uint32_t tiles_begin = m_inner
        ? static_cast<uint32_t>(static_cast<uint64_t>(core_id) * total_tiles / kNumAICores)
        : core_id;
    const uint32_t tiles_end = m_inner
        ? static_cast<uint32_t>(static_cast<uint64_t>(core_id + 1) * total_tiles / kNumAICores)
        : total_tiles;
    const uint32_t tiles_step = m_inner ? 1u : kNumAICores;
    for (uint32_t tile_idx = tiles_begin; tile_idx < tiles_end; tile_idx += tiles_step) {
        const uint32_t m_blk = m_inner ? (tile_idx % num_m_blocks) : (tile_idx / num_heads);
        const uint32_t head_idx = m_inner ? (tile_idx / num_m_blocks) : (tile_idx % num_heads);
        const uint32_t m_base = m_blk * blk_m;
        const uint32_t m_actual = (m_base + blk_m <= shape_m) ? blk_m : (shape_m - m_base);

        // v4.1: a tile now holds ceil(blk_m / 32) sub-tiles; this AIV takes the
        // parity matching its subblock id (the AIC routes m_sub & 1 the same way).
        for (uint32_t sub = subblock_id; sub * kStage4MadM < m_actual; sub += 2u) {
            const uint32_t sub_off = sub * kStage4MadM;
            const uint32_t sub_rows = (sub_off + kStage4MadM <= m_actual) ? kStage4MadM : (m_actual - sub_off);
            const uint32_t ub_s = step % kStage4NumEpiStages;

            // Wait for AIC L0C -> UB completion for this sub-tile
            wait_intra_block(PIPE_V, subblock_id, static_cast<uint8_t>(kStage4EpiReadyBase + ub_s));
            if (step >= kStage4NumEpiStages) {
                wait(ev_mte3_v, ub_s);
            }

            // Single-pass VRF-resident FP32 UnitRmsNorm (with optional q_norm_gamma)
            vf_unit_rmsnorm_d512<kHasGamma>(
                kStage4UbIn[ub_s].ptr(), kStage4UbOut[ub_s].ptr(), ub_gamma, sub_rows, eps_q);

            // Immediately release ub_in[ub_s] back to AIC while MTE3 drains ub_out[ub_s] -> GM
            set_intra_block(PIPE_V, subblock_id, static_cast<uint8_t>(kStage4EpiFreeBase + ub_s));

            notify(ev_v_mte3, ub_s);
            wait(ev_v_mte3, ub_s);
            const uint64_t gm_elem_off =
                (static_cast<uint64_t>(m_base + sub_off) * num_heads + head_idx) * kStage4HeadDim;
            asc_copy_ub2gm_align(gm_q_out + gm_elem_off, kStage4UbOut[ub_s].ptr(),
                                 sub_rows, kRowBytes, l2_store_ctrl,
                                 gm_row_stride_bytes, kRowBytes);
            notify(ev_mte3_v, ub_s);
            ++step;
        }
    }

    const uint32_t pending = step < kStage4NumEpiStages ? step : kStage4NumEpiStages;
    for (uint32_t k = 0; k < pending; ++k) {
        const uint32_t ub_s = (step - pending + k) % kStage4NumEpiStages;
        wait(ev_mte3_v, ub_s);
    }
}

}  // namespace q_prolog_dg
