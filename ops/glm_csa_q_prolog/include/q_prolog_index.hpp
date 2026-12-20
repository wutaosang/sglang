#pragma once

#include "q_prolog_cube.hpp"
#include "q_prolog_mxfp8.hpp"

namespace q_prolog_dg {

// H64, D128. Each mixed block owns two consecutive indexer heads.
// Stage 3 has published normalized BF16 Q-LoRA at the Stage 4 barrier.
// Keep the index projection in L0C/UB through MX32, without a GM dot tile.
inline constexpr UBTile<bfloat16_t> kIndexDot(48, 256, 200 * 1024);
inline constexpr UBTile<float8_e4m3_t> kIndexQ(48, 256, kIndexDot.offset(1));
inline constexpr UBTile<uint16_t> kIndexSF(48, 16, kIndexQ.offset(1));
static_assert(kStage4UbGammaAddr + kStage4HeadDim * sizeof(bfloat16_t) <= kIndexDot.addr);
static_assert(kIndexSF.offset(1) <= kUBUsableBytes);
inline constexpr uint8_t kIndexReady = 6;

// M16 for a draft step, M48/M96 for the teacher and target verify.
// Round only the on-chip tiles. Neither GM loads nor stores include tail rows.
template <uint32_t Rows>
__aicore__ inline void aic_index_q(
    __gm__ bfloat16_t* qr, __gm__ bfloat16_t* weight,
    uint32_t core, uint32_t rank, uint32_t tokens, asc_load_l2_cache_mode cache) {
    static_assert(Rows == 16 || Rows == 48 || Rows == 96);
    constexpr uint32_t splits = Rows == 96 ? 2 : 1;
    constexpr uint32_t m = Rows / splits;
    // Two K256 stages fit in 352 KiB at M96. Double the ND burst
    // length without changing the K64 accumulation or L0B footprint.
    constexpr uint32_t block_k = 256;
    constexpr uint32_t mad_k = 64;
    constexpr L1Tile<bfloat16_t> x(Rows, block_k);
    constexpr L1Tile<bfloat16_t> w(256, block_k, x.offset(2));
    constexpr L0ATile<bfloat16_t> a(m, mad_k);
    constexpr L0BTile<bfloat16_t> b(256, mad_k);
    constexpr L0CTile<float> c(m, 256);
    static_assert(w.offset(2) <= kL1SizeBytes && a.offset(2 * splits) <= kL0ASizeBytes);
    static_assert(b.offset(2) <= kL0BSizeBytes && c.offset(splits) <= kL0CSizeBytes);

    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> free_l1{0};
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> ready_l1{0};
    constexpr PipeEvent<PIPE_M, PIPE_MTE1> free_l0{0};
    constexpr PipeEvent<PIPE_MTE1, PIPE_M> ready_l0{0};
    notify<PIPE_MTE1, PIPE_MTE2, 2>(free_l1);
    notify<PIPE_M, PIPE_MTE1, 2>(free_l0);
    for (uint32_t k = 0; k < rank; k += block_k) {
        const uint32_t width = rank - k < block_k ? rank - k : block_k;
        const uint32_t s = (k / block_k) & 1;
        wait(free_l1, s);
        set_mte2_nz(1, 1, Rows, 0);
        asc_copy_gm2l1_nd2nz(x[s].ptr(), qr + k, rank * sizeof(bfloat16_t),
                             cache, tokens, width, 0, false);
        set_mte2_nz(1, 1, 256, 0);
        asc_copy_gm2l1_nd2nz(w[s].ptr(), weight + core * 256 * rank + k,
                             rank * sizeof(bfloat16_t), cache, 256, width, 0, false);
        notify(ready_l1, s);
        wait(ready_l1, s);
        // The host guarantees R % 128 == 0, including a possible
        // two-MAD tail. Only the L0 slot wraps, never the L1 offset.
        for (uint32_t off = 0; off < width; off += mad_k) {
            const uint32_t t = (off / mad_k) & 1;
            wait(free_l0, t);
            // BF16 NZ coordinates are in 16x16 fractals. Both row halves
            // reuse the same B tile, with independent FP32 accumulators.
            asc_copy_l12l0b(b[t].ptr(), w[s].ptr(), 0, off / 16, 16, 4, 16, 16);
            for (uint32_t v = 0; v < splits; ++v) {
                asc_copy_l12l0a(a[t * splits + v].ptr(), x[s].ptr(), v * (m / 16), off / 16,
                                   m / 16, 4, Rows / 16, m / 16);
            }
            notify(ready_l0, t);
            wait(ready_l0, t);
            const bool last = k + off + mad_k == rank;
            for (uint32_t v = 0; v < splits; ++v) {
                asc_mmad(c[v].ptr(), a[t * splits + v].ptr(), b[t].ptr(), m, mad_k, 256,
                         last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                         true, false, k == 0 && off == 0);
                if (last) {
                    copy_l0c_to_ub_bf16(kIndexDot, c[v], m, 256, v);
                    set_intra_block(PIPE_FIX, v, kIndexReady);
                }
            }
            notify(free_l0, t);
        }
        notify(free_l1, s);
    }
    wait<PIPE_M, PIPE_MTE1, 2>(free_l0);
    wait<PIPE_MTE1, PIPE_MTE2, 2>(free_l1);
}

__simd_vf__ inline void vf_index_q(
    __ubuf__ bfloat16_t* dots, __ubuf__ float8_e4m3_t* out, __ubuf__ uint16_t* scales,
    uint32_t count) {
    for (uint32_t r = 0; r < count; ++r) {
        quantize_256_bf16_to_mxfp8<true>(dots + r * 256, out + r * 256, scales + r * 16, 0);
    }
}

template <uint32_t Rows>
__aicore__ inline void aiv_index_q(
    __gm__ float8_e4m3_t* out, __gm__ int16_t* scales,
    uint32_t core, uint8_t sub, uint32_t tokens, asc_store_l2_cache_mode cache) {
    if (Rows <= 48 && sub != 0) return;
    const uint32_t row = sub * 48;
    const uint32_t count = tokens - row < 48 ? tokens - row : 48;
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> ready{0};
    wait_intra_block(PIPE_V, sub, kIndexReady);
    vf_index_q(kIndexDot.ptr(), kIndexQ.ptr(), kIndexSF.ptr(), count);
    notify(ready);
    wait(ready);
    asc_copy_ub2gm_align(out + row * 8192 + core * 256, kIndexQ.ptr(),
                         count, 256, cache, 8192, 256);
    asc_copy_ub2gm_align(scales + row * 128 + core * 4, kIndexSF.ptr<int16_t>(),
                         count, 8, cache, 256, 32);
}

}  // namespace q_prolog_dg
