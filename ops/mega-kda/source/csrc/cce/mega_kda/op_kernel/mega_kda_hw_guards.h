#pragma once

// =============================================================================
// MegaKDA Single-Source-of-Truth Ascend 950 (dav-3510) Hardware Guards
//
// Consolidates architecture-critical micro-invariants so refactored CCE and
// downstream backends (e.g. TileLang-Ascend T.import_source) share one verified
// definition with zero register-pressure delta and 100% instruction parity:
//   - G1 / G8 : Read-only uniform-2D predicate + cold out-of-line annotation
//   - G2      : ND nd2nz power-of-2 KC law ({128, 256, 512, 1024})
//   - G3      : Explicit PIPE_V -> PIPE_MTE2 transition guard
//   - G5      : Zero-DCCI 64B cache-line range invalidation guard
//   - G6      : 4 zero-V_spills leaf SIMD primitives (VSHL/VAND unpack,
//               zero-VDINTLV packed BF16 store, Ozaki-2 2-BF16 split pack,
//               bit-exact OCP E8M0 dynamic MXFP8 chunk-256 quantizer)
// =============================================================================

#include <cstdint>

#include "mega_kda_params.h"
#include "mega_kda_sync.h"

#ifndef MKDA_COLD_NOINLINE
#define MKDA_COLD_NOINLINE __attribute__((noinline))
#endif

namespace megakda {

// -----------------------------------------------------------------------------
// G2: Ascend 950 ND nd2nz power-of-2 KC bandwidth guard
//     KC outside {128, 256, 512, 1024} hits a 15-25% nd2nz throughput cliff.
// -----------------------------------------------------------------------------
constexpr bool is_valid_nd_kc(uint32_t kc) {
    return (kc == 128u) || (kc == 256u) || (kc == 512u) || (kc == 1024u);
}

#define MKDA_ASSERT_VALID_ND_KC(KC) \
    static_assert(::megakda::is_valid_nd_kc(KC), \
                  "Ascend 950 ND nd2nz requires power-of-2 KC in {128, 256, 512, 1024} (G2)")

template <uint32_t MaxKC, bool Floor64 = false>
__aicore__ __attribute__((always_inline)) inline uint32_t select_nd_pow2_kc(uint64_t kc_raw) {
    MKDA_ASSERT_VALID_ND_KC(MaxKC);
    if constexpr (MaxKC >= 1024u) {
        if (kc_raw >= 1024ull) return 1024u;
    }
    if constexpr (MaxKC >= 512u) {
        if (kc_raw >= 512ull) return 512u;
    }
    if constexpr (MaxKC >= 256u) {
        if (kc_raw >= 256ull) return 256u;
    }
    if constexpr (Floor64) {
        return (kc_raw >= 128ull) ? 128u : 64u;
    } else {
        return static_cast<uint32_t>((kc_raw >= 128ull) ? 128u : (kc_raw & ~63ull));
    }
}

// -----------------------------------------------------------------------------
// G3: Explicit PIPE_V -> PIPE_MTE2 transition guard
//     Prevents non-deterministic UB reuse hazards in mixed a=1 / a>=2 rotation.
// -----------------------------------------------------------------------------
__aicore__ inline void mkda_guard_pipe_v_to_mte2(uint32_t ev = 0u) {
    pipe_sync<PIPE_V, PIPE_MTE2>(ev);
}

// -----------------------------------------------------------------------------
// G5: Zero-DCCI 64B cache-line scalar D-cache invalidation guard
//     Preserves ~2-3 us Zero-DCCI AIC entry speedup with 100% NPUGraph coherence.
// -----------------------------------------------------------------------------
static constexpr uint64_t MKDA_DCACHE_LINE_BYTES = 64ull;

__aicore__ inline void gm_dcache_invalidate_range(__gm__ const void* ptr, uint64_t bytes) {
    if (ptr == nullptr || bytes == 0ull) return;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    const uint64_t start = addr & ~(MKDA_DCACHE_LINE_BYTES - 1ull);
    const uint64_t end = addr + bytes;
    for (uint64_t a = start; a < end; a += MKDA_DCACHE_LINE_BYTES) {
        asc_dcci_single(reinterpret_cast<__gm__ void*>(a));
    }
}

#if MKDA_ENABLE_TP
__aicore__ inline void aic_wait_l2_flag_eq1(__gm__ const uint64_t* flag_ptr) {
    // v6.6-RC11 S2: Use scalar DSB_DDR (not asc_sync()/pipe_barrier(PIPE_ALL)) so polling an
    // L2-hot ready flag NEVER drains in-flight Q0 PIPE_M / PIPE_FIX (~4.6 us stall eliminated!).
    for (;;) {
        asc_dcci_single(const_cast<__gm__ void*>(reinterpret_cast<__gm__ const void*>(flag_ptr)));
        dsb(mem_dsb_t::DSB_DDR);
        if (*reinterpret_cast<volatile __gm__ const uint64_t*>(flag_ptr) == 1ull) break;
    }
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

#if MKDA_T033_DIAG
__aicore__ inline uint64_t t033_diag_load_flags(
    const MegaKdaParams& p,
    uint32_t core_slot,
    __gm__ uint64_t*& out_ts
) {
    out_ts = nullptr;
    if (p.tp_world_size != 8u || p.tp_epoch == nullptr) return 0ull;
    __gm__ uint8_t* ep_u8 = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(p.tp_epoch));
    gm_dcache_invalidate_range(ep_u8, 128ull);
    dsb(mem_dsb_t::DSB_DDR);
    __gm__ const uint64_t* ep64 = reinterpret_cast<__gm__ const uint64_t*>(ep_u8);
    if (ep64[8] != T033_DIAG_MAGIC) return 0ull;
    const uint64_t flags = ep64[9];
    if ((flags & (T033_DIAG_RECORD_TS | T033_DIAG_CALIB_SYNC)) != 0ull) {
        const uint64_t max_steps = ep64[10];
        const uint64_t base_ep   = ep64[11];
        const uint64_t cur_ep0   = ep64[0];
        const uint64_t step_idx  = (cur_ep0 >= base_ep) ? (cur_ep0 - base_ep) : 0ull;
        if (step_idx < max_steps) {
            out_ts = reinterpret_cast<__gm__ uint64_t*>(
                ep_u8 + T033_DIAG_TS_OFF_B + step_idx * T033_DIAG_TS_STEP_B +
                static_cast<uint64_t>(core_slot) * 256ull);
        }
    }
    return flags;
}

__aicore__ inline void t033_ts_mark(__gm__ uint64_t* ts, uint32_t idx) {
    if (ts != nullptr) {
        ts[idx] = static_cast<uint64_t>(get_sys_cnt());
    }
}

__aicore__ inline void t033_ts_flush(__gm__ uint64_t* ts) {
    if (ts != nullptr) {
        gm_dcache_invalidate_range(ts, 256ull);
        dsb(mem_dsb_t::DSB_DDR);
    }
}
#endif
#endif

// -----------------------------------------------------------------------------
// G1 / G8: Read-only 2D Uniform vs Ragged predicate (cold check kept noinline
//          so hot 3D paths avoid scalar loop / I-cache bloat)
// -----------------------------------------------------------------------------
static __aicore__ MKDA_COLD_NOINLINE bool is_dense_uniform_2d_slow(const MegaKdaParams& p) {
    if (p.ext_gate_is_ragged_2d != 0u) return false;
    const uint64_t expected_rows = static_cast<uint64_t>(p.B) * static_cast<uint64_t>(p.S);
    if (static_cast<uint64_t>(p.hidden_2d_rows) != expected_rows) return false;
    if (p.hidden_raw_2d == nullptr || p.output_raw_2d == nullptr) return false;
    if (p.hidden_is_prequant_fp8 != 0u && p.hidden_scale_raw_2d == nullptr) return false;
    if (p.query_start_loc == nullptr || p.query_start_loc_b != p.B) return false;
#if defined(CCE_MEGA_KDA_TU_ROLE) && (CCE_MEGA_KDA_TU_ROLE == 2) && defined(CCE_MEGA_KDA_DM_SCOPE) && (CCE_MEGA_KDA_DM_SCOPE == 3)
    if ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) {
        __gm__ const int64_t* qsl = to_gm_ptr<const int64_t>(p.query_start_loc);
        const uint32_t B = p.B;
        const int64_t S = static_cast<int64_t>(p.S);
        if (qsl[0] != 0 || qsl[B] != static_cast<int64_t>(B) * S) return false;
        uint64_t diff = 0ull;
        uint32_t b = 1u;
        int64_t exp0 = S;
        const int64_t s2 = S * 2;
        const int64_t s3 = S * 3;
        const int64_t s4 = S * 4;
        for (; b + 4u <= B; b += 4u, exp0 += s4) {
            const int64_t v0 = qsl[b];
            const int64_t v1 = qsl[b + 1u];
            const int64_t v2 = qsl[b + 2u];
            const int64_t v3 = qsl[b + 3u];
            diff |= static_cast<uint64_t>(v0 ^ exp0) |
                    static_cast<uint64_t>(v1 ^ (exp0 + S)) |
                    static_cast<uint64_t>(v2 ^ (exp0 + s2)) |
                    static_cast<uint64_t>(v3 ^ (exp0 + s3));
        }
        for (; b < B; ++b, exp0 += S) {
            diff |= static_cast<uint64_t>(qsl[b] ^ exp0);
        }
        return diff == 0ull;
    } else {
        __gm__ const int32_t* qsl = to_gm_ptr<const int32_t>(p.query_start_loc);
        const uint32_t B = p.B;
        const uint32_t S = p.S;
        if (qsl[0] != 0 || qsl[B] != static_cast<int32_t>(B * S)) return false;
        uint64_t diff = 0ull;
        if ((reinterpret_cast<uint64_t>(qsl) & 7ull) == 0ull && expected_rows <= 0x7fffffffULL) {
            __gm__ const uint64_t* qsl64 = reinterpret_cast<__gm__ const uint64_t*>(qsl);
            const uint32_t n_pairs = B >> 1;
            const uint64_t s2 = static_cast<uint64_t>(S * 2u);
            const uint64_t step2 = (s2 << 32) | s2;
            const uint64_t step4 = step2 * 2ull;
            const uint64_t step6 = step2 * 3ull;
            const uint64_t step8 = step2 * 4ull;
            const uint64_t step10 = step2 * 5ull;
            const uint64_t step12 = step2 * 6ull;
            const uint64_t step14 = step2 * 7ull;
            const uint64_t step16 = step2 * 8ull;
            uint64_t exp_p = static_cast<uint64_t>(S) << 32;
            uint32_t i = 0u;
            for (; i + 8u <= n_pairs; i += 8u, exp_p += step16) {
                const uint64_t v0 = qsl64[i];
                const uint64_t v1 = qsl64[i + 1u];
                const uint64_t v2 = qsl64[i + 2u];
                const uint64_t v3 = qsl64[i + 3u];
                const uint64_t v4 = qsl64[i + 4u];
                const uint64_t v5 = qsl64[i + 5u];
                const uint64_t v6 = qsl64[i + 6u];
                const uint64_t v7 = qsl64[i + 7u];
                diff |= (v0 ^ exp_p) |
                        (v1 ^ (exp_p + step2)) |
                        (v2 ^ (exp_p + step4)) |
                        (v3 ^ (exp_p + step6)) |
                        (v4 ^ (exp_p + step8)) |
                        (v5 ^ (exp_p + step10)) |
                        (v6 ^ (exp_p + step12)) |
                        (v7 ^ (exp_p + step14));
            }
            for (; i < n_pairs; ++i, exp_p += step2) {
                diff |= (qsl64[i] ^ exp_p);
            }
            if ((B & 1u) != 0u) {
                diff |= static_cast<uint64_t>(static_cast<uint32_t>(qsl[B - 1u]) ^ ((B - 1u) * S));
            }
        } else {
            uint32_t b = 1u;
            uint32_t exp0 = S;
            for (; b < B; ++b, exp0 += S) {
                diff |= static_cast<uint64_t>(static_cast<uint32_t>(qsl[b]) ^ exp0);
            }
        }
        return diff == 0ull;
    }
#else
    if ((p.idx_i64_mask & MKDA_I64_QSTART_LOC) != 0u) {
        __gm__ const int64_t* qsl = to_gm_ptr<const int64_t>(p.query_start_loc);
        for (uint32_t b = 0u; b <= p.B; ++b) {
            if (qsl[b] != static_cast<int64_t>(b) * static_cast<int64_t>(p.S)) return false;
        }
    } else {
        __gm__ const int32_t* qsl = to_gm_ptr<const int32_t>(p.query_start_loc);
        for (uint32_t b = 0u; b <= p.B; ++b) {
            if (qsl[b] != static_cast<int32_t>(b * p.S)) return false;
        }
    }
    return true;
#endif
}

__aicore__ inline bool is_dense_uniform_2d(const MegaKdaParams& p) {
    if (__builtin_expect(p.hidden_2d_rows == 0u, 1)) return false;
    return is_dense_uniform_2d_slow(p);
}

// -----------------------------------------------------------------------------
// G6: 4 Zero-V_spills Leaf SIMD Primitives (Ascend 950 dav-3510)
// -----------------------------------------------------------------------------
namespace vec {

// G6-1a: Bit-exact zero-VCVTFF BF16-pair -> FP32 (even, odd) unpack via VSHL #16 + VAND 0xFFFF0000.
// Frees CVT pipe from competing with asc_float2e4m3_rn_sat (0.00e+00 bit-exact).
__simd_callee__ inline void unpack_bf16_pair_vshl_vand(
    vector_float& ev,
    vector_float& od,
    const vector_bfloat16_t& packed,
    const vector_uint32_t& hi16_mask,
    const vector_bool& m32
) {
    asc_shiftleft_scalar((vector_uint32_t&)ev, (const vector_uint32_t&)packed, 16, m32);
    asc_and((vector_uint32_t&)od, (const vector_uint32_t&)packed, hi16_mask, m32);
}

// G6-1b: Full BF16[128] -> (FP32[64] lo, FP32[64] hi) zero-VCVTFF unpack via VSHL/VAND + VINTLV.
__simd_callee__ inline void unpack_bf16_vshl(
    vector_float& dst_lo,
    vector_float& dst_hi,
    const vector_bfloat16_t& src,
    const vector_uint32_t& hi16_mask,
    const vector_bool& m32
) {
    vector_float ev, od;
    unpack_bf16_pair_vshl_vand(ev, od, src, hi16_mask, m32);
    asc_intlv(dst_lo, dst_hi, ev, od);
}

// G6-2: Hardware-packed FP32 -> BF16 store via vcvt(PART_EVEN) + vsts(PK_B32):
//   - ZERO VDINTLV / ZERO VOR (50% fewer vector ALU ops)
//   - Avoids adjacent even/odd VReg pair locks so LLVM 4-way software-pipelines VLOOP (0 V_spills).
__simd_callee__ inline void store_bf16_pk(
    __ubuf__ bf16* dst, int32_t elem_off, const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    vector_bf16 bf0, bf1;
    asc_float2bfloat16_rn(bf0, r0, m64);
    asc_float2bfloat16_rn(bf1, r1, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst + elem_off), (vector_uint32_t&)bf0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst + elem_off + 64), (vector_uint32_t&)bf1, m64);
}

__simd_callee__ inline void store_bf16_128(
    __ubuf__ bf16* dst, int32_t elem_off, const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    store_bf16_pk(dst, elem_off, r0, r1, m64);
}

// G6-3: Ozaki-2 BF16-Split pack: r -> hi = bf16(r), lo = bf16(r - float(hi)) (15-bit mantissa, 0 UB roundtrip).
__simd_callee__ inline void store_bf16_split2(
    __ubuf__ bf16* dst_hi, __ubuf__ bf16* dst_lo, int32_t elem_off,
    const vector_float& r0, const vector_float& r1, const vector_bool& m64
) {
    vector_bf16 bf0, bf1;
    asc_float2bfloat16_rn(bf0, r0, m64);
    asc_float2bfloat16_rn(bf1, r1, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_hi + elem_off), (vector_uint32_t&)bf0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_hi + elem_off + 64), (vector_uint32_t&)bf1, m64);
    vector_float hi0, hi1, lo0, lo1;
    asc_shiftleft_scalar((vector_uint32_t&)hi0, (vector_uint32_t&)bf0, 16, m64);
    asc_shiftleft_scalar((vector_uint32_t&)hi1, (vector_uint32_t&)bf1, 16, m64);
    asc_sub(lo0, r0, hi0, m64);
    asc_sub(lo1, r1, hi1, m64);
    asc_float2bfloat16_rn(bf0, lo0, m64);
    asc_float2bfloat16_rn(bf1, lo1, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_lo + elem_off), (vector_uint32_t&)bf0, m64);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t*>(dst_lo + elem_off + 64), (vector_uint32_t&)bf1, m64);
}

// G6-4: Bit-exact (0-byte mismatch vs npu_dynamic_mx_quant) BF16 -> fp8_e4m3fn + OCP E8M0 chunk-256 quantizer.
//   - scale_alg == 0: PyTorch/OCP default (floor(log2(amax)) - 8, exp <= 8 -> scale=0, y=0)
//   - scale_alg == 1: ceil_pow2(amax / 448.0) (mantissa > 0x60 rounds exp up by 1)
template <bool ScatterYgScales = false>
static __simd_vf__ void quant_bf16_to_mxfp8_chunk256_vf(
    __ubuf__ fp8* dst_fp8,
    __ubuf__ uint8_t* dst_scale,
    __ubuf__ const bf16* src_bf16,
    __ubuf__ uint16_t* rec_ub,   // 32B-aligned scratch (>= n_chunks_256 * 32B)
    uint32_t n_chunks_256,
    uint32_t scale_alg,
    __ubuf__ uint32_t* dst_sc_32b = nullptr,
    uint32_t s_scatter = 0u
) {
    const vector_bool m16   = asc_create_mask_b16(PAT_ALL);
    const vector_bool m32   = asc_create_mask_b32(PAT_ALL);
    const vector_bool m_vl8 = asc_create_mask_b16(PAT_VL8);

    vector_uint16_t v_exp_mask, v_abs_mask, v_mant_mask, v_0, v_1, v_8, v_255, v_262;
    asc_duplicate_scalar(v_exp_mask, static_cast<uint16_t>(0x7F80u));
    asc_duplicate_scalar(v_abs_mask, static_cast<uint16_t>(0x7FFFu));
    asc_duplicate_scalar(v_mant_mask, static_cast<uint16_t>(0x007Fu));
    asc_duplicate_scalar(v_0, static_cast<uint16_t>(0u));
    asc_duplicate_scalar(v_1, static_cast<uint16_t>(1u));
    asc_duplicate_scalar(v_8, static_cast<uint16_t>(8u));
    asc_duplicate_scalar(v_255, static_cast<uint16_t>(255u));
    asc_duplicate_scalar(v_262, static_cast<uint16_t>(262u));

    __ubuf__ uint16_t* src_u16 = reinterpret_cast<__ubuf__ uint16_t*>(const_cast<__ubuf__ bf16*>(src_bf16));
    __ubuf__ uint8_t* sc_ptr = dst_scale;
    vector_store_unalign stu;

    // Pass 1: Compute per-32-elem E8M0 scale & BF16 pow2 reciprocal across all chunks (0 per-chunk VST_VLD!)
    for (uint32_t c = 0u; c < n_chunks_256; ++c) {
        const uint32_t off = c * 256u;
        vector_uint16_t u0, u1;
        asc_loadalign_deintlv(u0, u1, src_u16 + off);

        vector_uint16_t exp_u16;
        if (scale_alg == 0u) {
            vector_uint16_t e0 = asc_and(u0, v_exp_mask, m16);
            vector_uint16_t e1 = asc_and(u1, v_exp_mask, m16);
            vector_uint16_t em = asc_max(e0, e1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(em, m16);
            exp_u16 = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
        } else {
            vector_uint16_t a0 = asc_and(u0, v_abs_mask, m16);
            vector_uint16_t a1 = asc_and(u1, v_abs_mask, m16);
            vector_uint16_t am = asc_max(a0, a1, m16);
            vector_uint16_t blk = asc_reduce_max_datablock(am, m16);
            vector_uint16_t e_raw = asc_shiftright_scalar(blk, static_cast<uint16_t>(7u), m16);
            vector_uint16_t mant = asc_and(blk, v_mant_mask, m16);
            vector_bool gt60 = asc_gt_scalar(mant, static_cast<uint16_t>(0x60u), m16);
            vector_uint16_t e_inc = asc_add(e_raw, v_1, m16);
            vector_bool not_inf = asc_lt_scalar(e_raw, static_cast<uint16_t>(254u), m16);
            vector_bool do_inc = asc_and(gt60, not_inf, m16);
            exp_u16 = asc_select(e_inc, e_raw, do_inc);
        }

        vector_bool is_inf = asc_eq_scalar(exp_u16, static_cast<uint16_t>(255u), m16);
        vector_uint16_t exp_clamped = asc_max_scalar(exp_u16, static_cast<uint16_t>(8u), m16);
        vector_uint16_t sc_u16 = asc_sub(exp_clamped, v_8, m16);
        sc_u16 = asc_select(v_255, sc_u16, is_inf);

        vector_uint8_t sc_u8, sc_hi_dum;
        asc_deintlv(sc_u8, sc_hi_dum, (vector_uint8_t&)sc_u16, (vector_uint8_t&)sc_u16);
        asc_storeunalign_postupdate(sc_ptr, stu, sc_u8, 8u);

        vector_uint16_t rec_exp = asc_sub(v_262, exp_clamped, m16);
        vector_uint16_t rec_u16 = asc_shiftleft_scalar(rec_exp, static_cast<uint16_t>(7u), m16);
        vector_bool is_zero = asc_eq_scalar(exp_clamped, static_cast<uint16_t>(8u), m16);
        rec_u16 = asc_select(v_0, rec_u16, is_zero);
        rec_u16 = asc_select(v_0, rec_u16, is_inf);

        asc_storealign(rec_ub + c * 16u, rec_u16, m_vl8);
    }
    asc_storeunalign_post(sc_ptr, stu, 0);
    asc_mem_bar(VST_VLD);

    // Pass 2: Scale by exact BF16 pow2 reciprocal & cast RN+SAT -> FP8 E4M3FN
    // Safe both out-of-place and in-place (c*256 + 256 <= c*512 for c >= 1; c == 0 loads before storing!)
    for (uint32_t c = 0u; c < n_chunks_256; ++c) {
        const uint32_t off = c * 256u;
        vector_uint16_t u0, u1;
        asc_loadalign_deintlv(u0, u1, src_u16 + off);
        vector_bfloat16_t rec_brc;
        asc_loadalign_brc_elem2datablock(rec_brc, reinterpret_cast<__ubuf__ bf16*>(rec_ub + c * 16u));

        vector_bfloat16_t s0, s1;
        asc_mul(s0, (vector_bfloat16_t&)u0, rec_brc, m16);
        asc_mul(s1, (vector_bfloat16_t&)u1, rec_brc, m16);

        vector_bfloat16_t b_lo, b_hi;
        asc_intlv(b_lo, b_hi, s0, s1);

        vector_uint32_t v_hi16;
        asc_duplicate_scalar(v_hi16, static_cast<uint32_t>(0xFFFF0000u));
        {
            vector_float ev, od, v0, v1;
            unpack_bf16_pair_vshl_vand(ev, od, b_lo, v_hi16, m32);
            asc_intlv(v0, v1, ev, od);
            vector_fp8_e4m3fn_t q0, q1;
            asc_float2e4m3_rn_sat(q0, v0, m32,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q1, v1, m32,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + off), (vector_uint32_t&)q0, m32);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + off + 64u), (vector_uint32_t&)q1, m32);
        }
        {
            vector_float ev, od, v2, v3;
            unpack_bf16_pair_vshl_vand(ev, od, b_hi, v_hi16, m32);
            asc_intlv(v2, v3, ev, od);
            vector_fp8_e4m3fn_t q2, q3;
            asc_float2e4m3_rn_sat(q2, v2, m32,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_float2e4m3_rn_sat(q3, v3, m32,
                std::integral_constant<asc_position_quarter_mode, asc_position_quarter_mode::DISPERSE_FIRST_QUARTER>{});
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + off + 128u), (vector_uint32_t&)q2, m32);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_fp8 + off + 192u), (vector_uint32_t&)q3, m32);
        }
    }
    if constexpr (ScatterYgScales) {
        if (s_scatter > 8u) {
            asc_mem_bar(VLD_VST);
        }
        __ubuf__ const uint32_t* src_packed_u32 = reinterpret_cast<__ubuf__ const uint32_t*>(dst_scale);
        vector_uint32_t vs0;
        asc_loadalign_brc_elem2datablock(vs0, const_cast<__ubuf__ uint32_t*>(src_packed_u32));
        asc_storealign(dst_sc_32b, vs0, m32);
        if (s_scatter > 8u) {
            vector_uint32_t vs1;
            asc_loadalign_brc_elem2datablock(vs1, const_cast<__ubuf__ uint32_t*>(src_packed_u32 + 8u));
            asc_storealign(dst_sc_32b + 64u, vs1, m32);
        }
    }
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// G9 · dav-3510 (Ascend 950) 8-Byte VF Fetch / VLOOP Alignment Invariant
// =============================================================================
// bisheng 15.0.5 defaults to 4-byte alignment for `.vector.thread` VFs, whereas
// dav-3510's AIV vector fetch/dual-issue engine is 8-byte aligned. Unrelated
// scalar or VF edits upstream of hot VFs (e.g., `rec_chunk_phase_v_vf`,
// `rec_schb_m0_turbo_vf`, `rec_replay_chunk_a3_bf16_vf`) can flip `entry % 8` /
// `VLOOP % 8` between 0 and 4 and cause +/-15..51 us `aiv_vec_time` swings on
// B=16/B=32 despite 0 SASS instruction diffs inside the VF.
//   - Avoid `-mllvm -align-all-blocks=3` (inserts +24..28 executed SNOPs inside
//     hot fall-through loops, costing +15..24 us on B=32 S=6).
//   - Avoid blanket `-mllvm -align-all-functions=3 -mllvm -align-all-nofallthru-blocks=3`
//     (only aligns scalar jump targets, randomizing VLOOP % 8 inside VFs and
//     regressing B=16 SchB +38..+40 us and B=16 S2/S3/S5 a3 +15..+51 us).
//   - Until bisheng adds per-VF / per-VLOOP 8-byte alignment, always audit hot
//     VF `entry % 8` / `vloop % 8`, `V_spills == 0`, and full-matrix CLEAN msprof
//     before landing any device-side refactor.

}  // namespace vec

}  // namespace megakda
