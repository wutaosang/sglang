#pragma once

// =============================================================================
// vf_ops.h - Pure 256B SIMD Vector (VF / AIV) micro-kernels for FlashKDA.
//
// Precision & Architecture Guarantees (0-ULP Equivalent to v9/v12):
//   1. Single-gather strided BF16->FP32 beta extraction: replaces 12-vector
//      unpack + 3 KB UB store + VST_VLD barrier with 1 aligned 32-bit gather
//      + odd/even 16-bit lane select (0-ULP identical to v9/v12).
//   2. Full VLOOP-unrolled Gram + WY + Recurrence packing (<= 15 VRegs,
//      [S95]==0, VLOOP=98 intact, 0-ULP identical to v9/v12).
//   3. Decoupled 3-stage sequential ascending-column FP32 FMA inv16 solver
//      (k1_inv16_solve_only_vf + PIPE_MTE3 overlap + k1_inv16_pack_vf): preserves
//      full VLOOP=39 compiler unrolling while overlapping inv16 solve 100% with
//      prior PIPE_MTE3 UB->L1 panel transfers (0-ULP identical to v9/v12).
//   4. Zero-VGATHER 4-stage butterfly state transpose (ND <-> NZ) & state update.
// =============================================================================

#include <cstdint>

#include "config.h"
#include "memory_plan.h"
#include "params.h"
#include "platform.h"

#ifndef KDA_OPT_SPLIT_TAIL_SV
#define KDA_OPT_SPLIT_TAIL_SV 1
#endif

namespace kda_ascend {

namespace vf {

__simd_callee__ inline vector_bool mask_b32(uint32_t lanes)
{
    if (lanes >= 64) return asc_create_mask_b32(PAT_ALL);
    if (lanes >= 32) return asc_create_mask_b32(PAT_VL32);
    if (lanes >= 16) return asc_create_mask_b32(PAT_VL16);
    return asc_create_mask_b32(PAT_ALLF);
}

__simd_callee__ inline vector_bool mask_b16_all()
{
    return asc_create_mask_b16(PAT_ALL);
}

__simd_callee__ inline vector_bool mask_b16_v16()
{
    return asc_create_mask_b16(PAT_VL16);
}

__simd_callee__ inline void add_int_scalar(vector_int32_t &dst, const vector_int32_t &src, int32_t val,
                                           const vector_bool &m)
{
    vector_int32_t s_v;
    asc_duplicate_scalar(s_v, val);
    asc_add(dst, src, s_v, m);
}

__simd_callee__ inline void unpack_bf16_64(vector_float &dst, __ubuf__ const bf16 *ptr, int64_t elem_off)
{
    asc_loadalign_unpack((vector_bf16 &)dst, const_cast<__ubuf__ bf16 *>(ptr), static_cast<int32_t>(elem_off));
    asc_shiftleft_scalar((vector_uint32_t &)dst, (vector_uint32_t &)dst, 16, mask_b32(64));
}

__simd_callee__ inline void pack_bf16_64(vector_bf16 &out, const vector_float &f)
{
    vector_float zero;
    asc_duplicate_scalar(zero, 0.0f);
    vector_float ev, od;
    asc_deintlv(ev, od, f, zero);
    vector_bf16 bf_ev, bf_od;
    asc_float2bfloat16_rn(bf_ev, ev, mask_b16_all());
    asc_float2bfloat16_rn_v2(bf_od, od, mask_b16_all());
    asc_or((vector_uint16_t &)out, (vector_uint16_t &)bf_ev, (vector_uint16_t &)bf_od, mask_b16_all());
}

__simd_callee__ inline void pack_bf16_128(vector_bf16 &out, const vector_float &r0, const vector_float &r1)
{
    vector_float ev, od;
    asc_deintlv(ev, od, r0, r1);
    vector_bf16 bf_ev, bf_od;
    asc_float2bfloat16_rn(bf_ev, ev, mask_b16_all());
    asc_float2bfloat16_rn_v2(bf_od, od, mask_b16_all());
    asc_or((vector_uint16_t &)out, (vector_uint16_t &)bf_ev, (vector_uint16_t &)bf_od, mask_b16_all());
}

__simd_callee__ inline void store_bf16_64(__ubuf__ bf16 *dst, int64_t elem_off, const vector_float &f)
{
    vector_bf16 out;
    pack_bf16_64(out, f);
    asc_storealign(dst + elem_off, out, asc_create_mask_b16(PAT_ALL));
}

__simd_callee__ inline void sigmoid_v64(vector_float &dst, const vector_float &a)
{
    vector_bool m = mask_b32(64);
    vector_float neg, e, one;
    asc_neg(neg, a, m);
    asc_exp(e, neg, m);
    asc_duplicate_scalar(one, 1.0f);
    asc_add_scalar(e, e, 1.0f, m);
    asc_div(dst, one, e, m);
}

__simd_callee__ inline void build_strided_head_idx(vector_int32_t &idx, const vector_int32_t &lane, int32_t base_off,
                                                   uint32_t hu, const vector_bool &m64)
{
    asc_duplicate_scalar(idx, base_off);
    if (hu == 12u) {
        vector_int32_t s3, s2;
        asc_shiftleft_scalar((vector_uint32_t &)s3, (vector_uint32_t &)lane, 3, m64);
        asc_shiftleft_scalar((vector_uint32_t &)s2, (vector_uint32_t &)lane, 2, m64);
        asc_add(idx, idx, s3, m64);
        asc_add(idx, idx, s2, m64);
    } else if (hu == 16u) {
        vector_int32_t s4;
        asc_shiftleft_scalar((vector_uint32_t &)s4, (vector_uint32_t &)lane, 4, m64);
        asc_add(idx, idx, s4, m64);
    } else {
        for (uint32_t bit = 0; bit < 8; ++bit) {
            if ((hu >> bit) & 1u) {
                vector_int32_t shifted;
                asc_shiftleft_scalar((vector_uint32_t &)shifted, (vector_uint32_t &)lane, static_cast<int32_t>(bit),
                                     m64);
                asc_add(idx, idx, shifted, m64);
            }
        }
    }
}

// Single-gather BF16->FP32 strided beta extractor (0-ULP identical to v9, zero unpack loop!):
//   Each bf16 at element index `e = base_off + t * H` sits in 32-bit word `w = e >> 1`
//   (bits [15:0] when `e` is even, bits [31:16] when `e` is odd).
__simd_callee__ inline void extract_beta_act_direct(__ubuf__ float *dst_beta_act, __ubuf__ const bf16 *beta_src_bf16,
                                                    int32_t base_off, uint32_t hu, uint32_t actual_len,
                                                    const vector_bool &m64, bool beta_preact)
{
    vector_int32_t lane, elem_idx;
    asc_arange(lane, 0);
    build_strided_head_idx(elem_idx, lane, base_off, hu, m64);

    vector_bool valid_m = m64;
    if (actual_len < KDA_CHUNK) {
        valid_m = asc_lt_scalar(lane, static_cast<int32_t>(actual_len), m64);
        vector_float zero_f;
        asc_duplicate_scalar(zero_f, 0.0f);
        vector_float clamped_f = asc_select(reinterpret_cast<const vector_float &>(elem_idx), zero_f, valid_m);
        elem_idx = reinterpret_cast<const vector_int32_t &>(clamped_f);
    }

    vector_int32_t word_idx, one_i, odd_bits;
    asc_shiftright_scalar((vector_uint32_t &)word_idx, (vector_uint32_t &)elem_idx, 1, m64);
    asc_duplicate_scalar(one_i, 1);
    odd_bits = asc_and(elem_idx, one_i, m64);
    vector_bool is_odd = asc_eq_scalar(odd_bits, 1, m64);

    vector_float raw_w = asc_gather(reinterpret_cast<__ubuf__ float *>(const_cast<__ubuf__ bf16 *>(beta_src_bf16)),
                                    (vector_uint32_t &)word_idx, m64);

    vector_float even_f, odd_f;
    asc_shiftleft_scalar((vector_uint32_t &)even_f, (vector_uint32_t &)raw_w, 16, m64);
    vector_uint32_t hi_mask;
    asc_duplicate_scalar(hi_mask, 0xFFFF0000u);
    asc_and((vector_uint32_t &)odd_f, (vector_uint32_t &)raw_w, hi_mask, m64);

    vector_float raw_b = asc_select(odd_f, even_f, is_odd);
    vector_float b_act;
    if (beta_preact) {
        b_act = raw_b;
    } else {
        sigmoid_v64(b_act, raw_b);
    }
    if (actual_len < KDA_CHUNK) {
        vector_float zf;
        asc_duplicate_scalar(zf, 0.0f);
        b_act = asc_select(b_act, zf, valid_m);
    }
    asc_storealign(dst_beta_act, b_act, m64);
}

__simd_callee__ inline void cvt_fp32_to_bf16_contig(__ubuf__ bf16 *dst, __ubuf__ const float *src, uint32_t n_elems)
{
    vector_bool m16 = mask_b16_all();
    uint32_t chunks = n_elems / (2 * NUM_FLOAT_IN_VEC);
    for (uint32_t c = 0; c < chunks; ++c) {
        int32_t off = static_cast<int32_t>(c * 2 * NUM_FLOAT_IN_VEC);
        vector_float f_lo, f_hi;
        asc_loadalign(f_lo, const_cast<__ubuf__ float *>(src), off);
        asc_loadalign(f_hi, const_cast<__ubuf__ float *>(src), off + static_cast<int32_t>(NUM_FLOAT_IN_VEC));
        vector_bf16 out;
        pack_bf16_128(out, f_lo, f_hi);
        asc_storealign(dst + off, out, m16);
    }
}

static __simd_vf__ void zero_bf16_buf_body(__ubuf__ bf16 *dst, uint32_t n_elems)
{
    vector_float zf;
    asc_duplicate_scalar(zf, 0.0f);
    vector_bf16 zb;
    pack_bf16_128(zb, zf, zf);
    vector_bool m16 = mask_b16_all();
    for (uint32_t off = 0u; off < n_elems; off += NUM_BF16_IN_VEC) {
        asc_storealign(dst + off, zb, m16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void cvt_bf16_to_fp32_contig_body(__ubuf__ float *dst_fp32, __ubuf__ const bf16 *src_bf16,
                                                     uint32_t n_elems)
{
    vector_bool m64 = mask_b32(64);
    for (uint32_t off = 0u; off < n_elems; off += NUM_FLOAT_IN_VEC) {
        vector_float f;
        unpack_bf16_64(f, src_bf16, static_cast<int64_t>(off));
        asc_storealign(dst_fp32 + off, f, m64);
    }
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// 1. Zero-VGATHER 4-Stage Butterfly State Transpose (S_T [V_SLICE/16][64][16])
// =============================================================================
static __simd_vf__ void state_nd2nz_zero_body(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz, uint32_t v_slice)
{
    vector_float z;
    asc_duplicate_scalar(z, 0.0f);
    vector_bf16 zb;
    pack_bf16_128(zb, z, z);
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    const uint32_t total = (v_slice / FRACTAL_W) * KDA_D_HALF * FRACTAL_W;
    for (uint32_t off = 0u; off < total; off += 2u * NUM_FLOAT_IN_VEC) {
        asc_storealign(h_fp32_nz + off, z, m64);
        asc_storealign(h_fp32_nz + off + NUM_FLOAT_IN_VEC, z, m64);
        asc_storealign(h_bf16_nz + off, zb, m16);
    }
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline void butterfly_nd2nz_pass_b_and_pack(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz,
                                                            __ubuf__ float *tmp_1024, int64_t dst_base,
                                                            const vector_bool &m64, const vector_bool &m16)
{
    for (uint32_t q = 0u; q < 4u; ++q) {
        const int32_t q_off = static_cast<int32_t>(q * 256u);
        vector_float v0, v1, v2, v3, w0_e, w1_e, w0_o, w1_o;
        asc_loadalign(v0, tmp_1024, q_off + 0);
        asc_loadalign(v1, tmp_1024, q_off + 64);
        asc_loadalign(v2, tmp_1024, q_off + 128);
        asc_loadalign(v3, tmp_1024, q_off + 192);
        asc_intlv(w0_e, w1_e, v0, v2);
        asc_intlv(w0_o, w1_o, v1, v3);
        asc_intlv(v0, v1, w0_e, w0_o);
        asc_intlv(v2, v3, w1_e, w1_o);

        const int64_t out_off = dst_base + static_cast<int64_t>(q * 256u);
        asc_storealign(h_fp32_nz + out_off + 0, v0, m64);
        asc_storealign(h_fp32_nz + out_off + 64, v1, m64);
        asc_storealign(h_fp32_nz + out_off + 128, v2, m64);
        asc_storealign(h_fp32_nz + out_off + 192, v3, m64);

        vector_bf16 p01, p23;
        pack_bf16_128(p01, v0, v1);
        pack_bf16_128(p23, v2, v3);
        asc_storealign(h_bf16_nz + out_off + 0, p01, m16);
        asc_storealign(h_bf16_nz + out_off + 128, p23, m16);
    }
}

static __simd_vf__ void state_nd2nz_bf16_body(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz,
                                              __ubuf__ float *tmp_1024, __ubuf__ bf16 *src_bf16, uint32_t v_slice,
                                              uint32_t zero_init = 0u)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    if (zero_init != 0u) {
        vector_float z;
        asc_duplicate_scalar(z, 0.0f);
        vector_bf16 zb;
        pack_bf16_128(zb, z, z);
        const uint32_t total = (v_slice / FRACTAL_W) * KDA_D_HALF * FRACTAL_W;
        for (uint32_t off = 0u; off < total; off += 2u * NUM_FLOAT_IN_VEC) {
            asc_storealign(h_fp32_nz + off, z, m64);
            asc_storealign(h_fp32_nz + off + NUM_FLOAT_IN_VEC, z, m64);
            asc_storealign(h_bf16_nz + off, zb, m16);
        }
        asc_mem_bar(VST_VLD);
        return;
    }

    for (uint32_t vf_idx = 0u; vf_idx < v_slice / FRACTAL_W; ++vf_idx) {
        const int64_t src_base = static_cast<int64_t>(vf_idx * FRACTAL_W) * KDA_D_HALF;
        for (uint32_t r = 0u; r < 4u; ++r) {
            vector_float r0, r4, r8, r12, u_lo_a, u_hi_a, u_lo_b, u_hi_b;
            unpack_bf16_64(r0, src_bf16, src_base + static_cast<int64_t>(r + 0u) * KDA_D_HALF);
            unpack_bf16_64(r4, src_bf16, src_base + static_cast<int64_t>(r + 4u) * KDA_D_HALF);
            unpack_bf16_64(r8, src_bf16, src_base + static_cast<int64_t>(r + 8u) * KDA_D_HALF);
            unpack_bf16_64(r12, src_bf16, src_base + static_cast<int64_t>(r + 12u) * KDA_D_HALF);
            asc_intlv(u_lo_a, u_hi_a, r0, r8);
            asc_intlv(u_lo_b, u_hi_b, r4, r12);
            asc_intlv(r0, r4, u_lo_a, u_lo_b);
            asc_intlv(r8, r12, u_hi_a, u_hi_b);
            asc_storealign(tmp_1024 + 0 * 256 + static_cast<int32_t>(r * 64u), r0, m64);
            asc_storealign(tmp_1024 + 1 * 256 + static_cast<int32_t>(r * 64u), r4, m64);
            asc_storealign(tmp_1024 + 2 * 256 + static_cast<int32_t>(r * 64u), r8, m64);
            asc_storealign(tmp_1024 + 3 * 256 + static_cast<int32_t>(r * 64u), r12, m64);
        }
        asc_mem_bar(VST_VLD);
        butterfly_nd2nz_pass_b_and_pack(h_fp32_nz, h_bf16_nz, tmp_1024,
                                        static_cast<int64_t>(vf_idx) * (KDA_D_HALF * FRACTAL_W), m64, m16);
        asc_mem_bar(VST_VLD);
    }
}

static __simd_vf__ void state_nd2nz_fp32_body(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz,
                                              __ubuf__ float *tmp_1024, __ubuf__ float *src_fp32, uint32_t v_slice,
                                              uint32_t zero_init = 0u)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    if (zero_init != 0u) {
        vector_float z;
        asc_duplicate_scalar(z, 0.0f);
        vector_bf16 zb;
        pack_bf16_128(zb, z, z);
        const uint32_t total = (v_slice / FRACTAL_W) * KDA_D_HALF * FRACTAL_W;
        for (uint32_t off = 0u; off < total; off += 2u * NUM_FLOAT_IN_VEC) {
            asc_storealign(h_fp32_nz + off, z, m64);
            asc_storealign(h_fp32_nz + off + NUM_FLOAT_IN_VEC, z, m64);
            asc_storealign(h_bf16_nz + off, zb, m16);
        }
        asc_mem_bar(VST_VLD);
        return;
    }

    for (uint32_t vf_idx = 0u; vf_idx < v_slice / FRACTAL_W; ++vf_idx) {
        const int32_t src_base = static_cast<int32_t>(vf_idx * FRACTAL_W * KDA_D_HALF);
        for (uint32_t r = 0u; r < 4u; ++r) {
            vector_float r0, r4, r8, r12, u_lo_a, u_hi_a, u_lo_b, u_hi_b;
            asc_loadalign(r0, src_fp32, src_base + static_cast<int32_t>((r + 0u) * KDA_D_HALF));
            asc_loadalign(r4, src_fp32, src_base + static_cast<int32_t>((r + 4u) * KDA_D_HALF));
            asc_loadalign(r8, src_fp32, src_base + static_cast<int32_t>((r + 8u) * KDA_D_HALF));
            asc_loadalign(r12, src_fp32, src_base + static_cast<int32_t>((r + 12u) * KDA_D_HALF));
            asc_intlv(u_lo_a, u_hi_a, r0, r8);
            asc_intlv(u_lo_b, u_hi_b, r4, r12);
            asc_intlv(r0, r4, u_lo_a, u_lo_b);
            asc_intlv(r8, r12, u_hi_a, u_hi_b);
            asc_storealign(tmp_1024 + 0 * 256 + static_cast<int32_t>(r * 64u), r0, m64);
            asc_storealign(tmp_1024 + 1 * 256 + static_cast<int32_t>(r * 64u), r4, m64);
            asc_storealign(tmp_1024 + 2 * 256 + static_cast<int32_t>(r * 64u), r8, m64);
            asc_storealign(tmp_1024 + 3 * 256 + static_cast<int32_t>(r * 64u), r12, m64);
        }
        asc_mem_bar(VST_VLD);
        butterfly_nd2nz_pass_b_and_pack(h_fp32_nz, h_bf16_nz, tmp_1024,
                                        static_cast<int64_t>(vf_idx) * (KDA_D_HALF * FRACTAL_W), m64, m16);
        asc_mem_bar(VST_VLD);
    }
}

static __simd_vf__ void state_fp32_to_bf16_nz_body(__ubuf__ bf16 *dst_bf16_nz, __ubuf__ float *src_fp32_nz,
                                                   uint32_t v_slice)
{
    cvt_fp32_to_bf16_contig(dst_bf16_nz, src_fp32_nz, (v_slice / FRACTAL_W) * KDA_D_HALF * FRACTAL_W);
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline void butterfly_nz2nd_fp32_tile_to(__ubuf__ float *dst_nd, int64_t dst_base,
                                                         __ubuf__ float *tmp_1024, __ubuf__ float *h_fp32_nz,
                                                         uint32_t vf_idx, const vector_bool &m64)
{
    const int32_t src_base = static_cast<int32_t>(vf_idx * (KDA_D_HALF * FRACTAL_W));
    for (uint32_t q = 0u; q < 4u; ++q) {
        const int32_t in_off = src_base + static_cast<int32_t>(q * 256u);
        vector_float c0, c1, c2, c3, w0_e, w0_o, w1_e, w1_o;
        asc_loadalign(c0, h_fp32_nz, in_off + 0);
        asc_loadalign(c1, h_fp32_nz, in_off + 64);
        asc_loadalign(c2, h_fp32_nz, in_off + 128);
        asc_loadalign(c3, h_fp32_nz, in_off + 192);
        asc_deintlv(w0_e, w0_o, c0, c1);
        asc_deintlv(w1_e, w1_o, c2, c3);
        asc_deintlv(c0, c2, w0_e, w1_e);
        asc_deintlv(c1, c3, w0_o, w1_o);
        asc_storealign(tmp_1024 + 0 * 256 + static_cast<int32_t>(q * 64u), c0, m64);
        asc_storealign(tmp_1024 + 1 * 256 + static_cast<int32_t>(q * 64u), c1, m64);
        asc_storealign(tmp_1024 + 2 * 256 + static_cast<int32_t>(q * 64u), c2, m64);
        asc_storealign(tmp_1024 + 3 * 256 + static_cast<int32_t>(q * 64u), c3, m64);
    }
    asc_mem_bar(VST_VLD);

    for (uint32_t r = 0u; r < 4u; ++r) {
        const int32_t r_off = static_cast<int32_t>(r * 256u);
        vector_float vq0, vq1, vq2, vq3, u_lo_a, u_lo_b, u_hi_a, u_hi_b;
        asc_loadalign(vq0, tmp_1024, r_off + 0);
        asc_loadalign(vq1, tmp_1024, r_off + 64);
        asc_loadalign(vq2, tmp_1024, r_off + 128);
        asc_loadalign(vq3, tmp_1024, r_off + 192);
        asc_deintlv(u_lo_a, u_lo_b, vq0, vq1);
        asc_deintlv(u_hi_a, u_hi_b, vq2, vq3);
        asc_deintlv(vq0, vq2, u_lo_a, u_hi_a);
        asc_deintlv(vq1, vq3, u_lo_b, u_hi_b);
        asc_storealign(dst_nd + dst_base + static_cast<int64_t>(r + 0u) * KDA_D_HALF, vq0, m64);
        asc_storealign(dst_nd + dst_base + static_cast<int64_t>(r + 4u) * KDA_D_HALF, vq1, m64);
        asc_storealign(dst_nd + dst_base + static_cast<int64_t>(r + 8u) * KDA_D_HALF, vq2, m64);
        asc_storealign(dst_nd + dst_base + static_cast<int64_t>(r + 12u) * KDA_D_HALF, vq3, m64);
    }
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline void butterfly_nz2nd_fp32_tile(__ubuf__ float *dst_nd, __ubuf__ float *tmp_1024,
                                                      __ubuf__ float *h_fp32_nz, uint32_t vf_idx,
                                                      const vector_bool &m64)
{
    butterfly_nz2nd_fp32_tile_to(dst_nd, static_cast<int64_t>(vf_idx * FRACTAL_W) * KDA_D_HALF, tmp_1024, h_fp32_nz,
                                 vf_idx, m64);
}

static __simd_vf__ void state_nz2nd_fp32_body(__ubuf__ float *dst_nd, __ubuf__ float *tmp_1024,
                                              __ubuf__ float *h_fp32_nz, uint32_t v_slice)
{
    vector_bool m64 = mask_b32(64);
    for (uint32_t vf_idx = 0u; vf_idx < v_slice / FRACTAL_W; ++vf_idx) {
        butterfly_nz2nd_fp32_tile(dst_nd, tmp_1024, h_fp32_nz, vf_idx, m64);
    }
}

static __simd_vf__ void state_nz2nd_bf16_body(__ubuf__ bf16 *dst_nd, __ubuf__ float *scratch_fp32,
                                              __ubuf__ float *tmp_1024, __ubuf__ float *h_fp32_nz, uint32_t v_slice)
{
    vector_bool m64 = mask_b32(64);
    for (uint32_t vf_idx = 0u; vf_idx < v_slice / FRACTAL_W; ++vf_idx) {
        butterfly_nz2nd_fp32_tile(scratch_fp32, tmp_1024, h_fp32_nz, vf_idx, m64);
    }
    cvt_fp32_to_bf16_contig(dst_nd, scratch_fp32, v_slice * KDA_D_HALF);
    asc_mem_bar(VST_VLD);
}

// Self-contained NZ->ND converter for OutputH variants: uses only a single 32 KB staging buffer
// (never aliases state_init_stage_fp32 / wy_pair_nz). When to_bf16 != 0, stages each 4 KB FP32
// tile at dst_fp32_32k + 4096 [16..20 KB) and packs BF16 into [0..16 KB) with explicit VLD_VST.
static __simd_vf__ void state_nz2nd_unified_body(__ubuf__ float *dst_fp32_32k, __ubuf__ float *tmp_1024,
                                                 __ubuf__ float *h_fp32_nz, uint32_t v_slice, uint32_t to_bf16)
{
    vector_bool m64 = mask_b32(64);
    __ubuf__ bf16 *dst_bf16 = reinterpret_cast<__ubuf__ bf16 *>(dst_fp32_32k);
    for (uint32_t vf_idx = 0u; vf_idx < v_slice / FRACTAL_W; ++vf_idx) {
        const int64_t tile_off = static_cast<int64_t>(vf_idx * FRACTAL_W) * KDA_D_HALF;
        const int64_t dst_off = (to_bf16 != 0u) ? 4096 : tile_off;
        butterfly_nz2nd_fp32_tile_to(dst_fp32_32k, dst_off, tmp_1024, h_fp32_nz, vf_idx, m64);
        if (to_bf16 != 0u) {
            cvt_fp32_to_bf16_contig(dst_bf16 + tile_off, dst_fp32_32k + 4096, FRACTAL_W * KDA_D_HALF);
            asc_mem_bar(VLD_VST);
        }
    }
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// 2. K-Split Branch-Free Precompute Kernels
// =============================================================================
static __simd_vf__ void k1_beta_and_l2norm_partial_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot_flags,
                                                        uint32_t actual_len, int32_t H, int32_t head_or_neg1)
{
    vector_bool m64 = mask_b32(64);
    const uint32_t slot = slot_flags & 1u;
    const bool beta_preact = (slot_flags & 2u) != 0u;
    const bool skip_l2norm = (slot_flags & 4u) != 0u;
    if (head_or_neg1 >= 0) {
        const uint32_t hu = static_cast<uint32_t>(H);
        const uint32_t beta_off = slot * 2048u;
        extract_beta_act_direct(ub.beta_act[slot], ub.beta_stage + beta_off, head_or_neg1, hu, actual_len, m64,
                                beta_preact);
    }

    if (actual_len == KDA_CHUNK) {
        if (!skip_l2norm) {
            for (uint32_t t = 0; t < KDA_CHUNK; t += 4u) {
                const int64_t r0 = static_cast<int64_t>((t + 0u) * KDA_D_HALF);
                const int64_t r1 = static_cast<int64_t>((t + 1u) * KDA_D_HALF);
                const int64_t r2 = static_cast<int64_t>((t + 2u) * KDA_D_HALF);
                const int64_t r3 = static_cast<int64_t>((t + 3u) * KDA_D_HALF);
                vector_float q0, q1, q2, q3, k0, k1, k2, k3;
                unpack_bf16_64(q0, ub.q_in[slot], r0);
                unpack_bf16_64(q1, ub.q_in[slot], r1);
                unpack_bf16_64(q2, ub.q_in[slot], r2);
                unpack_bf16_64(q3, ub.q_in[slot], r3);
                unpack_bf16_64(k0, ub.k_in[slot], r0);
                unpack_bf16_64(k1, ub.k_in[slot], r1);
                unpack_bf16_64(k2, ub.k_in[slot], r2);
                unpack_bf16_64(k3, ub.k_in[slot], r3);
                asc_mul(q0, q0, q0, m64);
                asc_mul(q1, q1, q1, m64);
                asc_mul(q2, q2, q2, m64);
                asc_mul(q3, q3, q3, m64);
                asc_mul(k0, k0, k0, m64);
                asc_mul(k1, k1, k1, m64);
                asc_mul(k2, k2, k2, m64);
                asc_mul(k3, k3, k3, m64);
                asc_reduce_sum(q0, q0, m64);
                asc_reduce_sum(q1, q1, m64);
                asc_reduce_sum(q2, q2, m64);
                asc_reduce_sum(q3, q3, m64);
                asc_reduce_sum(k0, k0, m64);
                asc_reduce_sum(k1, k1, m64);
                asc_reduce_sum(k2, k2, m64);
                asc_reduce_sum(k3, k3, m64);
                asc_storealign_1st(ub.qk_norm_sq + t + 0u, q0);
                asc_storealign_1st(ub.qk_norm_sq + t + 1u, q1);
                asc_storealign_1st(ub.qk_norm_sq + t + 2u, q2);
                asc_storealign_1st(ub.qk_norm_sq + t + 3u, q3);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t + 0u, k0);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t + 1u, k1);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t + 2u, k2);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t + 3u, k3);
            }
        }
    } else {
        if (!skip_l2norm) {
            for (uint32_t t = 0; t < actual_len; ++t) {
                const int64_t r0 = static_cast<int64_t>(t * KDA_D_HALF);
                vector_float q, k;
                unpack_bf16_64(q, ub.q_in[slot], r0);
                unpack_bf16_64(k, ub.k_in[slot], r0);
                asc_mul(q, q, q, m64);
                asc_mul(k, k, k, m64);
                asc_reduce_sum(q, q, m64);
                asc_reduce_sum(k, k, m64);
                asc_storealign_1st(ub.qk_norm_sq + t, q);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t, k);
            }
        }
        vector_float zf;
        asc_duplicate_scalar(zf, 0.0f);
        vector_bf16 zb;
        pack_bf16_128(zb, zf, zf);
        vector_bool m16_64 = asc_create_mask_b16(PAT_VL64);
        for (uint32_t t = actual_len; t < KDA_CHUNK; ++t) {
            const int64_t r0 = static_cast<int64_t>(t * KDA_D_HALF);
            asc_storealign(ub.q_in[slot] + r0, zb, m16_64);
            asc_storealign(ub.k_in[slot] + r0, zb, m16_64);
            asc_storealign(ub.g_in[slot] + r0, zb, m16_64);
            asc_storealign(ub.v_in[slot] + r0, zb, m16_64);
            if (!skip_l2norm) {
                asc_storealign_1st(ub.qk_norm_sq + t, zf);
                asc_storealign_1st(ub.qk_norm_sq + KDA_CHUNK + t, zf);
            }
        }
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_gate_cumsum_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot_and_dt,
                                            uint32_t actual_len, float neg_a_exp, float gate_scale)
{
    vector_bool m64 = mask_b32(64);
    const uint32_t slot = slot_and_dt & 1u;
    const uint32_t dt_slot = (slot_and_dt >> 1u) & 1u;
    const bool gate_preact = (slot_and_dt & 4u) != 0u;

    vector_float cum_g;
    asc_duplicate_scalar(cum_g, 0.0f);

    if (gate_preact) {
        if (actual_len == KDA_CHUNK) {
            for (uint32_t t = 0; t < KDA_CHUNK; t += 4u) {
                const int64_t r0 = static_cast<int64_t>((t + 0u) * KDA_D_HALF);
                const int64_t r1 = static_cast<int64_t>((t + 1u) * KDA_D_HALF);
                const int64_t r2 = static_cast<int64_t>((t + 2u) * KDA_D_HALF);
                const int64_t r3 = static_cast<int64_t>((t + 3u) * KDA_D_HALF);
                vector_float g0, g1, g2, g3;
                unpack_bf16_64(g0, ub.g_in[slot], r0);
                unpack_bf16_64(g1, ub.g_in[slot], r1);
                unpack_bf16_64(g2, ub.g_in[slot], r2);
                unpack_bf16_64(g3, ub.g_in[slot], r3);
                asc_add(cum_g, cum_g, g0, m64);
                asc_storealign(ub.g_cumsum_fp32 + r0, cum_g, m64);
                asc_add(cum_g, cum_g, g1, m64);
                asc_storealign(ub.g_cumsum_fp32 + r1, cum_g, m64);
                asc_add(cum_g, cum_g, g2, m64);
                asc_storealign(ub.g_cumsum_fp32 + r2, cum_g, m64);
                asc_add(cum_g, cum_g, g3, m64);
                asc_storealign(ub.g_cumsum_fp32 + r3, cum_g, m64);
            }
        } else {
            for (uint32_t t = 0; t < actual_len; ++t) {
                const int64_t row_off = static_cast<int64_t>(t * KDA_D_HALF);
                vector_float g;
                unpack_bf16_64(g, ub.g_in[slot], row_off);
                asc_add(cum_g, cum_g, g, m64);
                asc_storealign(ub.g_cumsum_fp32 + row_off, cum_g, m64);
            }
            for (uint32_t t = actual_len; t < KDA_CHUNK; ++t) {
                asc_storealign(ub.g_cumsum_fp32 + static_cast<int64_t>(t * KDA_D_HALF), cum_g, m64);
            }
        }
    } else {
        vector_float dt_b, lb_v;
        asc_loadalign(dt_b, ub.dt_bias_ub[dt_slot], 0);
        asc_duplicate_scalar(lb_v, gate_scale);

        if (actual_len == KDA_CHUNK) {
            for (uint32_t t = 0; t < KDA_CHUNK; t += 4u) {
                const int64_t r0 = static_cast<int64_t>((t + 0u) * KDA_D_HALF);
                const int64_t r1 = static_cast<int64_t>((t + 1u) * KDA_D_HALF);
                const int64_t r2 = static_cast<int64_t>((t + 2u) * KDA_D_HALF);
                const int64_t r3 = static_cast<int64_t>((t + 3u) * KDA_D_HALF);
                vector_float g0, g1, g2, g3;
                unpack_bf16_64(g0, ub.g_in[slot], r0);
                unpack_bf16_64(g1, ub.g_in[slot], r1);
                unpack_bf16_64(g2, ub.g_in[slot], r2);
                unpack_bf16_64(g3, ub.g_in[slot], r3);
                asc_add(g0, g0, dt_b, m64);
                asc_add(g1, g1, dt_b, m64);
                asc_add(g2, g2, dt_b, m64);
                asc_add(g3, g3, dt_b, m64);
                asc_mul_scalar(g0, g0, neg_a_exp, m64);
                asc_mul_scalar(g1, g1, neg_a_exp, m64);
                asc_mul_scalar(g2, g2, neg_a_exp, m64);
                asc_mul_scalar(g3, g3, neg_a_exp, m64);
                asc_exp(g0, g0, m64);
                asc_exp(g1, g1, m64);
                asc_exp(g2, g2, m64);
                asc_exp(g3, g3, m64);
                asc_add_scalar(g0, g0, 1.0f, m64);
                asc_add_scalar(g1, g1, 1.0f, m64);
                asc_add_scalar(g2, g2, 1.0f, m64);
                asc_add_scalar(g3, g3, 1.0f, m64);
                asc_div(g0, lb_v, g0, m64);
                asc_div(g1, lb_v, g1, m64);
                asc_div(g2, lb_v, g2, m64);
                asc_div(g3, lb_v, g3, m64);

                asc_add(cum_g, cum_g, g0, m64);
                asc_storealign(ub.g_cumsum_fp32 + r0, cum_g, m64);
                asc_add(cum_g, cum_g, g1, m64);
                asc_storealign(ub.g_cumsum_fp32 + r1, cum_g, m64);
                asc_add(cum_g, cum_g, g2, m64);
                asc_storealign(ub.g_cumsum_fp32 + r2, cum_g, m64);
                asc_add(cum_g, cum_g, g3, m64);
                asc_storealign(ub.g_cumsum_fp32 + r3, cum_g, m64);
            }
        } else {
            for (uint32_t t = 0; t < actual_len; ++t) {
                const int64_t row_off = static_cast<int64_t>(t * KDA_D_HALF);
                vector_float g;
                unpack_bf16_64(g, ub.g_in[slot], row_off);
                asc_add(g, g, dt_b, m64);
                asc_mul_scalar(g, g, neg_a_exp, m64);
                asc_exp(g, g, m64);
                asc_add_scalar(g, g, 1.0f, m64);
                asc_div(g, lb_v, g, m64);
                asc_add(cum_g, cum_g, g, m64);
                asc_storealign(ub.g_cumsum_fp32 + row_off, cum_g, m64);
            }
            for (uint32_t t = actual_len; t < KDA_CHUNK; ++t) {
                asc_storealign(ub.g_cumsum_fp32 + static_cast<int64_t>(t * KDA_D_HALF), cum_g, m64);
            }
        }
    }

    vector_float gt_exp;
    asc_exp(gt_exp, cum_g, m64);
    asc_storealign(ub.g_total_exp[slot], gt_exp, m64);
    asc_mem_bar(VST_VLD);
}

__simd_callee__ inline void load_midpoint_anchor(vector_float &g_mid, __ubuf__ const float *g_cumsum, uint32_t r_a,
                                                 uint32_t r_b, uint32_t max_r)
{
    vector_bool m64 = mask_b32(64);
    const uint32_t ra = (r_a < max_r) ? r_a : max_r;
    const uint32_t rb = (r_b < max_r) ? r_b : max_r;
    vector_float ga, gb;
    asc_loadalign(ga, const_cast<__ubuf__ float *>(g_cumsum), static_cast<int32_t>(ra * KDA_D_HALF));
    asc_loadalign(gb, const_cast<__ubuf__ float *>(g_cumsum), static_cast<int32_t>(rb * KDA_D_HALF));
    asc_add(g_mid, ga, gb, m64);
    asc_mul_scalar(g_mid, g_mid, 0.5f, m64);
}

__simd_callee__ inline void compute_qk_norm_inv(__ubuf__ UnifiedBufferMemoryPlan &ub, const vector_bool &m64,
                                                bool skip_l2norm, float output_scale = 1.0f)
{
    vector_float ones, q_scale;
    asc_duplicate_scalar(ones, 1.0f);
    asc_duplicate_scalar(q_scale, output_scale);
    if (skip_l2norm) {
        asc_storealign(ub.q_norm_inv, q_scale, m64);
        asc_storealign(ub.k_norm_inv, ones, m64);
        asc_mem_bar(VST_VLD);
        return;
    }
    vector_float q_own, k_own, q_peer, k_peer;
    asc_loadalign(q_own, ub.qk_norm_sq, 0);
    asc_loadalign(k_own, ub.qk_norm_sq, static_cast<int32_t>(KDA_CHUNK));
    asc_loadalign(q_peer, ub.qk_norm_peer, 0);
    asc_loadalign(k_peer, ub.qk_norm_peer, static_cast<int32_t>(KDA_CHUNK));
    asc_add(q_own, q_own, q_peer, m64);
    asc_add(k_own, k_own, k_peer, m64);
    asc_add_scalar(q_own, q_own, 1e-6f, m64);
    asc_add_scalar(k_own, k_own, 1e-6f, m64);
    asc_sqrt(q_own, q_own, m64);
    asc_sqrt(k_own, k_own, m64);
    asc_div(q_own, q_scale, q_own, m64);
    asc_div(k_own, ones, k_own, m64);
    asc_storealign(ub.q_norm_inv, q_own, m64);
    asc_storealign(ub.k_norm_inv, k_own, m64);
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_norm_and_pack_gram_qk_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot_flags,
                                                      uint32_t actual_len, float output_scale)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    const uint32_t slot = slot_flags & 1u;
    const bool skip_l2norm = (slot_flags & 2u) != 0u;

    compute_qk_norm_inv(ub, m64, skip_l2norm, output_scale);

    __ubuf__ bf16 *main_pair = reinterpret_cast<__ubuf__ bf16 *>(ub.u_init_fp32);
    __ubuf__ bf16 *inv_pair = ub.inv_pair_nz;
    __ubuf__ bf16 *bl_pair = ub.pack_nz_stage;

    const uint32_t max_r = (actual_len > 0u) ? (actual_len - 1u) : 0u;
    vector_float g_ref0, g_ref1, g_ref_mid;
    load_midpoint_anchor(g_ref0, ub.g_cumsum_fp32, 15u, 16u, max_r);
    load_midpoint_anchor(g_ref1, ub.g_cumsum_fp32, 47u, 48u, max_r);
    load_midpoint_anchor(g_ref_mid, ub.g_cumsum_fp32, 31u, 32u, max_r);

    {
        vector_float c_mid_0;
        asc_sub(c_mid_0, g_ref_mid, g_ref0, m64);
        asc_exp(c_mid_0, c_mid_0, m64);

        for (uint32_t t = 0; t < KDA_CHUNK_HALF; t += 2u) {
            const int32_t off0 = static_cast<int32_t>((t + 0u) * KDA_D_HALF);
            const int32_t off1 = static_cast<int32_t>((t + 1u) * KDA_D_HALF);
            vector_float d0_a, d1_a, d0_b, d1_b, q0, k0, t0, t1;

            asc_loadalign(t0, ub.g_cumsum_fp32, off0);
            asc_loadalign(t1, ub.g_cumsum_fp32, off1);
            asc_sub(d0_a, t0, g_ref0, m64);
            asc_sub(d1_a, g_ref0, t0, m64);
            asc_sub(d0_b, t1, g_ref0, m64);
            asc_sub(d1_b, g_ref0, t1, m64);
            asc_exp(d0_a, d0_a, m64);
            asc_exp(d1_a, d1_a, m64);
            asc_exp(d0_b, d0_b, m64);
            asc_exp(d1_b, d1_b, m64);

            unpack_bf16_64(q0, ub.q_in[slot], off0);
            unpack_bf16_64(k0, ub.k_in[slot], off0);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t + 0u));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t + 0u));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);

            asc_mul(t0, q0, d0_a, m64);
            asc_mul(t1, k0, d0_a, m64);
            vector_bf16 b_pair;
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(main_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(d0_a, d1_a, c_mid_0, m64);
            asc_mul(t0, k0, d1_a, m64);
            asc_mul(t1, k0, d0_a, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(inv_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            unpack_bf16_64(q0, ub.q_in[slot], off1);
            unpack_bf16_64(k0, ub.k_in[slot], off1);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t + 1u));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t + 1u));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);

            asc_mul(t0, q0, d0_b, m64);
            asc_mul(t1, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(main_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(d0_b, d1_b, c_mid_0, m64);
            asc_mul(t0, k0, d1_b, m64);
            asc_mul(t1, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(inv_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);
        }
    }

    {
        vector_float zero, c_1_mid;
        asc_duplicate_scalar(zero, 0.0f);
        asc_sub(c_1_mid, g_ref1, g_ref_mid, m64);
        asc_exp(c_1_mid, c_1_mid, m64);

        for (uint32_t r = 0; r < KDA_CHUNK_HALF; r += 2u) {
            const uint32_t t_a = KDA_CHUNK_HALF + r;
            const uint32_t t_b = t_a + 1u;
            const int32_t off0 = static_cast<int32_t>(t_a * KDA_D_HALF);
            const int32_t off1 = static_cast<int32_t>(t_b * KDA_D_HALF);
            vector_float d0_a, d1_a, d0_b, d1_b, q0, k0, t0, t1;

            asc_loadalign(t0, ub.g_cumsum_fp32, off0);
            asc_loadalign(t1, ub.g_cumsum_fp32, off1);
            asc_sub(d0_a, t0, g_ref1, m64);
            asc_sub(d1_a, g_ref1, t0, m64);
            asc_sub(d0_b, t1, g_ref1, m64);
            asc_sub(d1_b, g_ref1, t1, m64);
            asc_exp(d0_a, d0_a, m64);
            asc_exp(d1_a, d1_a, m64);
            asc_exp(d0_b, d0_b, m64);
            asc_exp(d1_b, d1_b, m64);

            unpack_bf16_64(q0, ub.q_in[slot], off0);
            unpack_bf16_64(k0, ub.k_in[slot], off0);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t_a));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t_a));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);

            asc_mul(t0, q0, d0_a, m64);
            asc_mul(t1, k0, d0_a, m64);
            vector_bf16 b_pair;
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(main_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_a, m64);
            pack_bf16_128(b_pair, t0, zero);
            asc_storealign(inv_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(d0_a, d0_a, c_1_mid, m64);
            asc_mul(t0, q0, d0_a, m64);
            asc_mul(t1, k0, d0_a, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(bl_pair + (r + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE32, 0u, m16);

            unpack_bf16_64(q0, ub.q_in[slot], off1);
            unpack_bf16_64(k0, ub.k_in[slot], off1);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t_b));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t_b));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);

            asc_mul(t0, q0, d0_b, m64);
            asc_mul(t1, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(main_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_b, m64);
            pack_bf16_128(b_pair, t0, zero);
            asc_storealign(inv_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(d0_b, d0_b, c_1_mid, m64);
            asc_mul(t0, q0, d0_b, m64);
            asc_mul(t1, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(bl_pair + (r + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE32, 0u, m16);
        }
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_pack_wy_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t actual_len,
                                        float output_scale)
{
    (void)output_scale;
    __ubuf__ bf16 *wy_pair = ub.wy_pair_nz;
    __ubuf__ bf16 *rec_pair = ub.rec_pair_nz;
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    vector_float g_total;
    const uint32_t total_row = (actual_len > 0u) ? (actual_len - 1u) : 0u;
    asc_loadalign(g_total, ub.g_cumsum_fp32, static_cast<int32_t>(total_row * KDA_D_HALF));

    for (uint32_t t = 0; t < KDA_CHUNK; t += 2u) {
        const int32_t off0 = static_cast<int32_t>((t + 0u) * KDA_D_HALF);
        const int32_t off1 = static_cast<int32_t>((t + 1u) * KDA_D_HALF);
        vector_float dec0, res0, dec1, res1, q0, k0, v0, b0;

        asc_loadalign(dec0, ub.g_cumsum_fp32, off0);
        asc_loadalign(dec1, ub.g_cumsum_fp32, off1);
        asc_sub(res0, g_total, dec0, m64);
        asc_sub(res1, g_total, dec1, m64);
        asc_exp(dec0, dec0, m64);
        asc_exp(res0, res0, m64);
        asc_exp(dec1, dec1, m64);
        asc_exp(res1, res1, m64);

        unpack_bf16_64(q0, ub.q_in[slot], off0);
        unpack_bf16_64(k0, ub.k_in[slot], off0);
        asc_loadalign_brc_elem(v0, ub.q_norm_inv, static_cast<int32_t>(t + 0u));
        asc_loadalign_brc_elem(b0, ub.k_norm_inv, static_cast<int32_t>(t + 0u));
        asc_mul(q0, q0, v0, m64);
        asc_mul(k0, k0, b0, m64);
        unpack_bf16_64(v0, ub.v_in[slot], off0);
        asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t + 0u));

        asc_mul(v0, v0, b0, m64);
        asc_mul(b0, b0, dec0, m64);
        asc_mul(b0, k0, b0, m64);
        asc_neg(b0, b0, m64);
        vector_bf16 b_pair;
        pack_bf16_128(b_pair, b0, v0);
        asc_storealign(wy_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

        asc_mul(q0, q0, dec0, m64);
        asc_mul(k0, k0, res0, m64);
        pack_bf16_128(b_pair, q0, k0);
        asc_storealign(rec_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

        unpack_bf16_64(q0, ub.q_in[slot], off1);
        unpack_bf16_64(k0, ub.k_in[slot], off1);
        asc_loadalign_brc_elem(v0, ub.q_norm_inv, static_cast<int32_t>(t + 1u));
        asc_loadalign_brc_elem(b0, ub.k_norm_inv, static_cast<int32_t>(t + 1u));
        asc_mul(q0, q0, v0, m64);
        asc_mul(k0, k0, b0, m64);
        unpack_bf16_64(v0, ub.v_in[slot], off1);
        asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t + 1u));

        asc_mul(v0, v0, b0, m64);
        asc_mul(b0, b0, dec1, m64);
        asc_mul(b0, k0, b0, m64);
        asc_neg(b0, b0, m64);
        pack_bf16_128(b_pair, b0, v0);
        asc_storealign(wy_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

        asc_mul(q0, q0, dec1, m64);
        asc_mul(k0, k0, res1, m64);
        pack_bf16_128(b_pair, q0, k0);
        asc_storealign(rec_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_fused_pack_all_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot_flags,
                                               uint32_t actual_len, float output_scale)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    const uint32_t slot = slot_flags & 1u;
    const bool skip_l2norm = (slot_flags & 2u) != 0u;

    compute_qk_norm_inv(ub, m64, skip_l2norm, output_scale);

    __ubuf__ bf16 *main_pair = reinterpret_cast<__ubuf__ bf16 *>(ub.u_init_fp32);
    __ubuf__ bf16 *inv_pair = ub.inv_pair_nz;
    __ubuf__ bf16 *bl_pair = ub.pack_nz_stage;
    __ubuf__ bf16 *wy_pair = ub.wy_pair_nz;
    __ubuf__ bf16 *rec_pair = ub.rec_pair_nz;

    const uint32_t max_r = (actual_len > 0u) ? (actual_len - 1u) : 0u;
    vector_float g_ref0, g_ref1, g_ref_mid, g_total;
    load_midpoint_anchor(g_ref0, ub.g_cumsum_fp32, 15u, 16u, max_r);
    load_midpoint_anchor(g_ref1, ub.g_cumsum_fp32, 47u, 48u, max_r);
    load_midpoint_anchor(g_ref_mid, ub.g_cumsum_fp32, 31u, 32u, max_r);
    asc_loadalign(g_total, ub.g_cumsum_fp32, static_cast<int32_t>(max_r * KDA_D_HALF));

    {
        vector_float c_mid_0, c_ref0, c_tot_mid;
        asc_sub(c_mid_0, g_ref_mid, g_ref0, m64);
        asc_exp(c_mid_0, c_mid_0, m64);
        asc_exp(c_ref0, g_ref0, m64);
        asc_sub(c_tot_mid, g_total, g_ref_mid, m64);
        asc_exp(c_tot_mid, c_tot_mid, m64);

        for (uint32_t t = 0u; t < KDA_CHUNK_HALF; t += 2u) {
            const int32_t off0 = static_cast<int32_t>((t + 0u) * KDA_D_HALF);
            const int32_t off1 = static_cast<int32_t>((t + 1u) * KDA_D_HALF);
            vector_float d0_a, d1_a, d0_b, d1_b, dec, res, q0, k0, v0, b0, t0, t1;

            asc_loadalign(t0, ub.g_cumsum_fp32, off0);
            asc_loadalign(t1, ub.g_cumsum_fp32, off1);
            asc_sub(d0_a, t0, g_ref0, m64);
            asc_sub(d1_a, g_ref0, t0, m64);
            asc_sub(d0_b, t1, g_ref0, m64);
            asc_sub(d1_b, g_ref0, t1, m64);
            asc_exp(d0_a, d0_a, m64);
            asc_exp(d1_a, d1_a, m64);
            asc_exp(d0_b, d0_b, m64);
            asc_exp(d1_b, d1_b, m64);

            // Row 0 (while 4 VEXPs complete)
            unpack_bf16_64(q0, ub.q_in[slot], off0);
            unpack_bf16_64(k0, ub.k_in[slot], off0);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t + 0u));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t + 0u));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);
            unpack_bf16_64(v0, ub.v_in[slot], off0);
            asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t + 0u));

            asc_mul(dec, d0_a, c_ref0, m64);
            asc_mul(t1, d1_a, c_mid_0, m64);
            asc_mul(res, t1, c_tot_mid, m64);

            asc_mul(t0, q0, d0_a, m64);
            asc_mul(d0_a, k0, d0_a, m64);
            vector_bf16 b_pair;
            pack_bf16_128(b_pair, t0, d0_a);
            asc_storealign(main_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_a, m64);
            asc_mul(t1, k0, t1, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(inv_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(v0, v0, b0, m64);
            asc_mul(b0, b0, dec, m64);
            asc_mul(b0, k0, b0, m64);
            asc_neg(b0, b0, m64);
            pack_bf16_128(b_pair, b0, v0);
            asc_storealign(wy_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, dec, m64);
            asc_mul(t1, k0, res, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(rec_pair + (t + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            // Row 1
            unpack_bf16_64(q0, ub.q_in[slot], off1);
            unpack_bf16_64(k0, ub.k_in[slot], off1);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t + 1u));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t + 1u));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);
            unpack_bf16_64(v0, ub.v_in[slot], off1);
            asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t + 1u));

            asc_mul(dec, d0_b, c_ref0, m64);
            asc_mul(t1, d1_b, c_mid_0, m64);
            asc_mul(res, t1, c_tot_mid, m64);

            asc_mul(t0, q0, d0_b, m64);
            asc_mul(d0_b, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, d0_b);
            asc_storealign(main_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_b, m64);
            asc_mul(t1, k0, t1, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(inv_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(v0, v0, b0, m64);
            asc_mul(b0, b0, dec, m64);
            asc_mul(b0, k0, b0, m64);
            asc_neg(b0, b0, m64);
            pack_bf16_128(b_pair, b0, v0);
            asc_storealign(wy_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, dec, m64);
            asc_mul(t1, k0, res, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(rec_pair + (t + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);
        }
    }

    {
        vector_float zero, c_1_mid, c_ref_mid, c_tot_1;
        asc_duplicate_scalar(zero, 0.0f);
        asc_sub(c_1_mid, g_ref1, g_ref_mid, m64);
        asc_exp(c_1_mid, c_1_mid, m64);
        asc_exp(c_ref_mid, g_ref_mid, m64);
        asc_sub(c_tot_1, g_total, g_ref1, m64);
        asc_exp(c_tot_1, c_tot_1, m64);

        for (uint32_t r = 0u; r < KDA_CHUNK_HALF; r += 2u) {
            const uint32_t t_a = KDA_CHUNK_HALF + r;
            const uint32_t t_b = t_a + 1u;
            const int32_t off0 = static_cast<int32_t>(t_a * KDA_D_HALF);
            const int32_t off1 = static_cast<int32_t>(t_b * KDA_D_HALF);
            vector_float d0_a, d1_a, d0_b, d1_b, dec, res, q0, k0, v0, b0, t0, t1;

            asc_loadalign(t0, ub.g_cumsum_fp32, off0);
            asc_loadalign(t1, ub.g_cumsum_fp32, off1);
            asc_sub(d0_a, t0, g_ref1, m64);
            asc_sub(d1_a, g_ref1, t0, m64);
            asc_sub(d0_b, t1, g_ref1, m64);
            asc_sub(d1_b, g_ref1, t1, m64);
            asc_exp(d0_a, d0_a, m64);
            asc_exp(d1_a, d1_a, m64);
            asc_exp(d0_b, d0_b, m64);
            asc_exp(d1_b, d1_b, m64);

            // Row 0
            unpack_bf16_64(q0, ub.q_in[slot], off0);
            unpack_bf16_64(k0, ub.k_in[slot], off0);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t_a));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t_a));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);
            unpack_bf16_64(v0, ub.v_in[slot], off0);
            asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t_a));

            asc_mul(t1, d0_a, c_1_mid, m64);
            asc_mul(dec, t1, c_ref_mid, m64);
            asc_mul(res, d1_a, c_tot_1, m64);

            asc_mul(t0, q0, d0_a, m64);
            asc_mul(d0_a, k0, d0_a, m64);
            vector_bf16 b_pair;
            pack_bf16_128(b_pair, t0, d0_a);
            asc_storealign(main_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_a, m64);
            pack_bf16_128(b_pair, t0, zero);
            asc_storealign(inv_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, t1, m64);
            asc_mul(t1, k0, t1, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(bl_pair + (r + 0u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE32, 0u, m16);

            asc_mul(v0, v0, b0, m64);
            asc_mul(b0, b0, dec, m64);
            asc_mul(b0, k0, b0, m64);
            asc_neg(b0, b0, m64);
            pack_bf16_128(b_pair, b0, v0);
            asc_storealign(wy_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, dec, m64);
            asc_mul(t1, k0, res, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(rec_pair + t_a * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            // Row 1
            unpack_bf16_64(q0, ub.q_in[slot], off1);
            unpack_bf16_64(k0, ub.k_in[slot], off1);
            asc_loadalign_brc_elem(t0, ub.q_norm_inv, static_cast<int32_t>(t_b));
            asc_loadalign_brc_elem(t1, ub.k_norm_inv, static_cast<int32_t>(t_b));
            asc_mul(q0, q0, t0, m64);
            asc_mul(k0, k0, t1, m64);
            unpack_bf16_64(v0, ub.v_in[slot], off1);
            asc_loadalign_brc_elem(b0, ub.beta_act[slot], static_cast<int32_t>(t_b));

            asc_mul(t1, d0_b, c_1_mid, m64);
            asc_mul(dec, t1, c_ref_mid, m64);
            asc_mul(res, d1_b, c_tot_1, m64);

            asc_mul(t0, q0, d0_b, m64);
            asc_mul(d0_b, k0, d0_b, m64);
            pack_bf16_128(b_pair, t0, d0_b);
            asc_storealign(main_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, k0, d1_b, m64);
            pack_bf16_128(b_pair, t0, zero);
            asc_storealign(inv_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, t1, m64);
            asc_mul(t1, k0, t1, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(bl_pair + (r + 1u) * FRACTAL_W, b_pair, KDA_NZ_STRIDE32, 0u, m16);

            asc_mul(v0, v0, b0, m64);
            asc_mul(b0, b0, dec, m64);
            asc_mul(b0, k0, b0, m64);
            asc_neg(b0, b0, m64);
            pack_bf16_128(b_pair, b0, v0);
            asc_storealign(wy_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);

            asc_mul(t0, q0, dec, m64);
            asc_mul(t1, k0, res, m64);
            pack_bf16_128(b_pair, t0, t1);
            asc_storealign(rec_pair + t_b * FRACTAL_W, b_pair, KDA_NZ_STRIDE64, 0u, m16);
        }
    }
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// 3. v9/v12-Bitwise-Identical Sequential FP32 FMA Dual-16x16 Solver (1-Cycle BRC)
// =============================================================================
__simd_callee__ inline void pack_dual_coeff_rows4(__ubuf__ float *dual_coeff, uint32_t row_base,
                                                  const vector_float &val_t, const vector_float &val_b,
                                                  const vector_bool &m64)
{
    vector_float tb0, tb1, p0, p1, q0, q1;
    asc_intlv(tb0, tb1, val_t, val_b);

    asc_intlv(p0, p1, tb0, tb0);
    asc_intlv(q0, q1, p0, p0);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 0u) * 128u + 0u), q0, m64);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 0u) * 128u + 64u), q1, m64);
    asc_intlv(q0, q1, p1, p1);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 1u) * 128u + 0u), q0, m64);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 1u) * 128u + 64u), q1, m64);

    asc_intlv(p0, p1, tb1, tb1);
    asc_intlv(q0, q1, p0, p0);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 2u) * 128u + 0u), q0, m64);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 2u) * 128u + 64u), q1, m64);
    asc_intlv(q0, q1, p1, p1);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 3u) * 128u + 0u), q0, m64);
    asc_storealign(dual_coeff + static_cast<int32_t>((row_base + 3u) * 128u + 64u), q1, m64);
}

template <uint32_t R_BASE>
__simd_callee__ inline void solve_dual_rows4(__ubuf__ float *dual_coeff, __ubuf__ float *out,
                                             const vector_int32_t &col16, const vector_bool &active_m,
                                             const vector_float &zero_v, const vector_float &one_v,
                                             const vector_bool &m64)
{
    vector_float d0 = asc_select(one_v, zero_v, asc_eq_scalar(col16, static_cast<int32_t>(R_BASE + 0u), active_m));
    vector_float d1 = asc_select(one_v, zero_v, asc_eq_scalar(col16, static_cast<int32_t>(R_BASE + 1u), active_m));
    vector_float d2 = asc_select(one_v, zero_v, asc_eq_scalar(col16, static_cast<int32_t>(R_BASE + 2u), active_m));
    vector_float d3 = asc_select(one_v, zero_v, asc_eq_scalar(col16, static_cast<int32_t>(R_BASE + 3u), active_m));

    if constexpr (R_BASE > 0u) {
#pragma unroll
        for (uint32_t c = 0u; c < R_BASE; ++c) {
            vector_float bc, a0, a1, a2, a3;
            asc_loadalign(bc, out, static_cast<int32_t>(c * 64u));
            asc_loadalign_brc_elem2datablock(a0, dual_coeff, static_cast<int32_t>(((R_BASE + 0u) * 16u + c) * 8u));
            asc_loadalign_brc_elem2datablock(a1, dual_coeff, static_cast<int32_t>(((R_BASE + 1u) * 16u + c) * 8u));
            asc_loadalign_brc_elem2datablock(a2, dual_coeff, static_cast<int32_t>(((R_BASE + 2u) * 16u + c) * 8u));
            asc_loadalign_brc_elem2datablock(a3, dual_coeff, static_cast<int32_t>(((R_BASE + 3u) * 16u + c) * 8u));
            d0 = asc_fma(a0, bc, d0, active_m);
            d1 = asc_fma(a1, bc, d1, active_m);
            d2 = asc_fma(a2, bc, d2, active_m);
            d3 = asc_fma(a3, bc, d3, active_m);
        }
    }

    {
        vector_float a1, a2, a3;
        asc_loadalign_brc_elem2datablock(a1, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 1u) * 16u + (R_BASE + 0u)) * 8u));
        asc_loadalign_brc_elem2datablock(a2, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 2u) * 16u + (R_BASE + 0u)) * 8u));
        asc_loadalign_brc_elem2datablock(a3, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 3u) * 16u + (R_BASE + 0u)) * 8u));
        d1 = asc_fma(a1, d0, d1, active_m);
        d2 = asc_fma(a2, d0, d2, active_m);
        d3 = asc_fma(a3, d0, d3, active_m);

        asc_loadalign_brc_elem2datablock(a2, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 2u) * 16u + (R_BASE + 1u)) * 8u));
        asc_loadalign_brc_elem2datablock(a3, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 3u) * 16u + (R_BASE + 1u)) * 8u));
        d2 = asc_fma(a2, d1, d2, active_m);
        d3 = asc_fma(a3, d1, d3, active_m);

        asc_loadalign_brc_elem2datablock(a3, dual_coeff,
                                         static_cast<int32_t>(((R_BASE + 3u) * 16u + (R_BASE + 2u)) * 8u));
        d3 = asc_fma(a3, d2, d3, active_m);
    }

    asc_storealign(out + static_cast<int32_t>((R_BASE + 0u) * 64u), d0, m64);
    asc_storealign(out + static_cast<int32_t>((R_BASE + 1u) * 64u), d1, m64);
    asc_storealign(out + static_cast<int32_t>((R_BASE + 2u) * 64u), d2, m64);
    asc_storealign(out + static_cast<int32_t>((R_BASE + 3u) * 64u), d3, m64);
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_inv16_setup_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t sub)
{
    vector_bool m64 = mask_b32(64);

    vector_int32_t lane, mask15_v, four_v;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask15_v, 15);
    asc_duplicate_scalar(four_v, 4);
    vector_int32_t col16 = asc_and(lane, mask15_v, m64);
    vector_int32_t row4;
    asc_shiftright_scalar((vector_uint32_t &)row4, (vector_uint32_t &)lane, 4, m64);

    vector_float zero_v;
    asc_duplicate_scalar(zero_v, 0.0f);

    __ubuf__ float *dual_coeff = ub.g_cumsum_fp32;
    __ubuf__ float *beta_dup = ub.g_cumsum_fp32 + 2048;
    {
        vector_float b_raw, bd0, bd1;
        asc_loadalign(b_raw, ub.beta_act[slot], 0);
        asc_neg(b_raw, b_raw, m64);
        asc_intlv(bd0, bd1, b_raw, b_raw);
        asc_storealign(beta_dup + 0, bd0, m64);
        asc_storealign(beta_dup + 64, bd1, m64);
        asc_mem_bar(VST_VLD);
    }
    __ubuf__ float *neg_loff_fp32 = reinterpret_cast<__ubuf__ float *>(ub.vf_scratch);

    const uint32_t cf0 = sub * 2u;
    const uint32_t cf1 = cf0 + 1u;
    const uint32_t beta_sub_off = sub * 64u;
    vector_int32_t r_local = row4;
    for (uint32_t g2 = 0u; g2 < 4u; g2 += 2u) {
        const uint32_t g0 = g2;
        vector_bool is_lower0 = asc_gt(r_local, col16, m64);
        vector_float b_top0, b_bot0;
        asc_loadalign_brc_elem2datablock(b_top0, beta_dup, static_cast<int32_t>(beta_sub_off + g0 * 8u));
        asc_loadalign_brc_elem2datablock(b_bot0, beta_dup, static_cast<int32_t>(beta_sub_off + 32u + g0 * 8u));

        vector_float raw_t0, raw_b0, raw_o0;
        asc_loadalign(raw_t0, ub.gram_akk_fp32, static_cast<int32_t>(cf0 * 512u + g0 * 64u));
        asc_loadalign(raw_b0, ub.gram_akk_fp32, static_cast<int32_t>(cf1 * 512u + (4u + g0) * 64u));
        asc_loadalign(raw_o0, ub.gram_akk_fp32, static_cast<int32_t>(cf0 * 512u + (4u + g0) * 64u));

        vector_float val_t0, val_b0, neg_o0;
        asc_mul(val_t0, asc_select(raw_t0, zero_v, is_lower0), b_top0, m64);
        asc_mul(val_b0, asc_select(raw_b0, zero_v, is_lower0), b_bot0, m64);
        asc_mul(neg_o0, raw_o0, b_bot0, m64);
        pack_dual_coeff_rows4(dual_coeff, g0 * 4u, val_t0, val_b0, m64);
        asc_storealign(neg_loff_fp32 + static_cast<int32_t>(g0 * 64u), neg_o0, m64);
        asc_add(r_local, r_local, four_v, m64);

        const uint32_t g1 = g2 + 1u;
        vector_bool is_lower1 = asc_gt(r_local, col16, m64);
        vector_float b_top1, b_bot1;
        asc_loadalign_brc_elem2datablock(b_top1, beta_dup, static_cast<int32_t>(beta_sub_off + g1 * 8u));
        asc_loadalign_brc_elem2datablock(b_bot1, beta_dup, static_cast<int32_t>(beta_sub_off + 32u + g1 * 8u));

        vector_float raw_t1, raw_b1, raw_o1;
        asc_loadalign(raw_t1, ub.gram_akk_fp32, static_cast<int32_t>(cf0 * 512u + g1 * 64u));
        asc_loadalign(raw_b1, ub.gram_akk_fp32, static_cast<int32_t>(cf1 * 512u + (4u + g1) * 64u));
        asc_loadalign(raw_o1, ub.gram_akk_fp32, static_cast<int32_t>(cf0 * 512u + (4u + g1) * 64u));

        vector_float val_t1, val_b1, neg_o1;
        asc_mul(val_t1, asc_select(raw_t1, zero_v, is_lower1), b_top1, m64);
        asc_mul(val_b1, asc_select(raw_b1, zero_v, is_lower1), b_bot1, m64);
        asc_mul(neg_o1, raw_o1, b_bot1, m64);
        pack_dual_coeff_rows4(dual_coeff, g1 * 4u, val_t1, val_b1, m64);
        asc_storealign(neg_loff_fp32 + static_cast<int32_t>(g1 * 64u), neg_o1, m64);
        asc_add(r_local, r_local, four_v, m64);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_inv16_dual_solve_body(__ubuf__ float *dual_coeff, __ubuf__ float *out)
{
    vector_bool m64 = mask_b32(64);

    vector_int32_t lane, mask15_v, bit16_v;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask15_v, 15);
    asc_duplicate_scalar(bit16_v, 16);
    vector_int32_t col16 = asc_and(lane, mask15_v, m64);
    vector_int32_t odd16 = asc_and(lane, bit16_v, m64);
    vector_bool active_m = asc_eq_scalar(odd16, 0, m64);

    vector_float zero_v, one_v;
    asc_duplicate_scalar(zero_v, 0.0f);
    asc_duplicate_scalar(one_v, 1.0f);

    solve_dual_rows4<0u>(dual_coeff, out, col16, active_m, zero_v, one_v, m64);
    solve_dual_rows4<4u>(dual_coeff, out, col16, active_m, zero_v, one_v, m64);
    solve_dual_rows4<8u>(dual_coeff, out, col16, active_m, zero_v, one_v, m64);
    solve_dual_rows4<12u>(dual_coeff, out, col16, active_m, zero_v, one_v, m64);
}

static __simd_vf__ void k1_inv16_pack_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t sub)
{
    (void)slot;
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    __ubuf__ const float *neg_loff_fp32 = reinterpret_cast<__ubuf__ const float *>(ub.vf_scratch);

    cvt_fp32_to_bf16_contig(ub.pack_nz_stage + 0u, ub.work_32x32, 1024u);
    cvt_fp32_to_bf16_contig(ub.pack_nz_stage + 1024u, neg_loff_fp32, 256u);

    if (sub == 1u) {
        __ubuf__ float *beta_dup = ub.g_cumsum_fp32 + 2048;
        for (uint32_t lc = 0; lc < 2; ++lc) {
            for (uint32_t g = 0; g < 8; g += 2) {
                vector_float raw0, raw1, b0, b1;
                asc_loadalign(raw0, ub.gram_akk_fp32, static_cast<int32_t>(lc * 512u + g * 64u));
                asc_loadalign_brc_elem2datablock(b0, beta_dup, static_cast<int32_t>(64u + g * 8u));
                asc_loadalign(raw1, ub.gram_akk_fp32, static_cast<int32_t>(lc * 512u + (g + 1u) * 64u));
                asc_loadalign_brc_elem2datablock(b1, beta_dup, static_cast<int32_t>(64u + (g + 1u) * 8u));

                vector_float v0, v1;
                asc_mul(v0, raw0, b0, m64);
                asc_mul(v1, raw1, b1, m64);
                vector_bf16 p;
                pack_bf16_128(p, v0, v1);
                asc_storealign(ub.pack_nz_stage + 1280u + lc * 512u + g * 64u, p, m16);
            }
        }
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k1_tril_aqk_half_body(__ubuf__ UnifiedBufferMemoryPlan &ub, __ubuf__ bf16 *dst, uint32_t sub)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    vector_int32_t lane, mask15_v, four_v;
    asc_arange(lane, 0);
    asc_duplicate_scalar(mask15_v, 15);
    asc_duplicate_scalar(four_v, 4);
    vector_int32_t col16 = asc_and(lane, mask15_v, m64);
    vector_int32_t row4;
    asc_shiftright_scalar((vector_uint32_t &)row4, (vector_uint32_t &)lane, 4, m64);
    vector_float zero_v;
    asc_duplicate_scalar(zero_v, 0.0f);

    if (sub == 0u) {
        for (uint32_t cf = 0; cf < 2; ++cf) {
            vector_int32_t col32;
            add_int_scalar(col32, col16, static_cast<int32_t>(cf * 16u), m64);
            vector_int32_t rg0 = row4;
            for (uint32_t g = 0; g < 8; g += 2) {
                vector_float r0, r1;
                asc_loadalign(r0, ub.gram_aqk_fp32, static_cast<int32_t>(cf * 512u + g * 64u));
                vector_bool m0 = asc_ge(rg0, col32, m64);
                r0 = asc_select(r0, zero_v, m0);
                asc_add(rg0, rg0, four_v, m64);

                asc_loadalign(r1, ub.gram_aqk_fp32, static_cast<int32_t>(cf * 512u + (g + 1u) * 64u));
                vector_bool m1 = asc_ge(rg0, col32, m64);
                r1 = asc_select(r1, zero_v, m1);
                asc_add(rg0, rg0, four_v, m64);

                vector_bf16 p;
                pack_bf16_128(p, r0, r1);
                asc_storealign(dst + cf * 512u + g * 64u, p, m16);
            }
        }
        vector_bf16 z_bf;
        pack_bf16_128(z_bf, zero_v, zero_v);
        for (uint32_t off = 1024; off < 2048; off += 128) {
            asc_storealign(dst + off, z_bf, m16);
        }
    } else {
        cvt_fp32_to_bf16_contig(dst, ub.gram_aqk_fp32, 1024);
        for (uint32_t lc = 0; lc < 2; ++lc) {
            uint32_t cf = 2u + lc;
            vector_int32_t col32;
            add_int_scalar(col32, col16, static_cast<int32_t>(lc * 16u), m64);
            vector_int32_t rg0 = row4;
            for (uint32_t g = 0; g < 8; g += 2) {
                vector_float r0, r1;
                asc_loadalign(r0, ub.gram_aqk_fp32, static_cast<int32_t>(cf * 512u + g * 64u));
                vector_bool m0 = asc_ge(rg0, col32, m64);
                r0 = asc_select(r0, zero_v, m0);
                asc_add(rg0, rg0, four_v, m64);

                asc_loadalign(r1, ub.gram_aqk_fp32, static_cast<int32_t>(cf * 512u + (g + 1u) * 64u));
                vector_bool m1 = asc_ge(rg0, col32, m64);
                r1 = asc_select(r1, zero_v, m1);
                asc_add(rg0, rg0, four_v, m64);

                vector_bf16 p;
                pack_bf16_128(p, r0, r1);
                asc_storealign(dst + cf * 512u + g * 64u, p, m16);
            }
        }
    }
    asc_mem_bar(VST_VLD);
}

// =============================================================================
// 4. Recurrence V_new & Zero-VGATHER State Update VF Kernels
// =============================================================================
static __simd_vf__ void k2_vnew_fused_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t u_slot, uint32_t v_frac_start,
                                           uint32_t v_slice)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    __ubuf__ float *u_src = ub.u_init_fp32 + static_cast<int64_t>(v_frac_start) * (KDA_CHUNK_HALF * FRACTAL_W);
    (void)u_slot;
    const uint32_t elems = (v_slice / FRACTAL_W) * KDA_CHUNK_HALF * FRACTAL_W;
    for (uint32_t off = 0; off < elems; off += 128) {
        vector_float u0, w0, u1, w1, r0, r1;
        asc_loadalign(u0, u_src, static_cast<int32_t>(off));
        asc_loadalign(w0, ub.rec_io_fp32, static_cast<int32_t>(off));
        asc_loadalign(u1, u_src, static_cast<int64_t>(off + 64u));
        asc_loadalign(w1, ub.rec_io_fp32, static_cast<int32_t>(off + 64u));
        asc_add(r0, u0, w0, m64);
        asc_add(r1, u1, w1, m64);
        vector_bf16 p;
        pack_bf16_128(p, r0, r1);
        asc_storealign(ub.pack_nz_stage + off, p, m16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k2_vnew_split_body(__ubuf__ UnifiedBufferMemoryPlan &ub, __ubuf__ const bf16 *u_bf16,
                                           uint32_t v_slice)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();
    const uint32_t elems = (v_slice / FRACTAL_W) * KDA_CHUNK_HALF * FRACTAL_W;
    for (uint32_t off = 0; off < elems; off += 128) {
        vector_float u0, u1, w0, w1, r0, r1;
        unpack_bf16_64(u0, u_bf16, static_cast<int64_t>(off));
        unpack_bf16_64(u1, u_bf16, static_cast<int64_t>(off + 64u));
        asc_loadalign(w0, ub.rec_io_fp32, static_cast<int32_t>(off));
        asc_loadalign(w1, ub.rec_io_fp32, static_cast<int32_t>(off + 64u));
        asc_add(r0, u0, w0, m64);
        asc_add(r1, u1, w1, m64);
        vector_bf16 p;
        pack_bf16_128(p, r0, r1);
        asc_storealign(ub.pack_nz_stage + off, p, m16);
    }
    asc_mem_bar(VST_VLD);
}

static __simd_vf__ void k2_state_update_st_nz_body(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t gt_slot,
                                                   uint32_t v_slice)
{
    vector_bool m64 = mask_b32(64);
    vector_bool m16 = mask_b16_all();

    __ubuf__ float *gt_dup = reinterpret_cast<__ubuf__ float *>(ub.vf_scratch);
    {
        vector_float gt_raw, gd0, gd1;
        asc_loadalign(gt_raw, ub.g_total_exp[gt_slot], 0);
        asc_intlv(gd0, gd1, gt_raw, gt_raw);
        asc_storealign(gt_dup + 0, gd0, m64);
        asc_storealign(gt_dup + 64, gd1, m64);
        asc_mem_bar(VST_VLD);
    }

    for (uint32_t k0 = 0; k0 < KDA_D_HALF; k0 += 8) {
        vector_float gt0, gt1;
        asc_loadalign_brc_elem2datablock(gt0, gt_dup, static_cast<int32_t>(k0 * 2u));
        asc_loadalign_brc_elem2datablock(gt1, gt_dup, static_cast<int32_t>((k0 + 4u) * 2u));

        for (uint32_t vf = 0; vf < v_slice / FRACTAL_W; ++vf) {
            int64_t off0 = static_cast<int64_t>(vf) * (KDA_D_HALF * FRACTAL_W) + static_cast<int64_t>(k0) * FRACTAL_W;
            int64_t off1 = off0 + 64;
            vector_float h0, d0, r0, h1, d1, r1;
            asc_loadalign(h0, ub.h_fp32, static_cast<int32_t>(off0));
            asc_loadalign(d0, ub.rec_io_fp32, static_cast<int32_t>(off0));
            asc_loadalign(h1, ub.h_fp32, static_cast<int32_t>(off1));
            asc_loadalign(d1, ub.rec_io_fp32, static_cast<int32_t>(off1));
            r0 = asc_fma(h0, gt0, d0, m64);
            r1 = asc_fma(h1, gt1, d1, m64);
            asc_storealign(ub.h_fp32 + off0, r0, m64);
            asc_storealign(ub.h_fp32 + off1, r1, m64);

            vector_bf16 p;
            pack_bf16_128(p, r0, r1);
            asc_storealign(ub.h_bf16 + off0, p, m16);
        }
    }
    asc_mem_bar(VST_VLD);
}

}  // namespace vf

// =============================================================================
// Public __aicore__ wrappers
// =============================================================================

__aicore__ inline void zero_bf16_buf_vf(__ubuf__ bf16 *dst, uint32_t n_elems)
{
    vf::zero_bf16_buf_body(dst, n_elems);
}

__aicore__ inline void cvt_bf16_to_fp32_contig_vf(__ubuf__ float *dst_fp32, __ubuf__ const bf16 *src_bf16,
                                                  uint32_t n_elems)
{
    vf::cvt_bf16_to_fp32_contig_body(dst_fp32, src_bf16, n_elems);
}

__aicore__ inline void state_nd2nz_init_vf(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz,
                                           __ubuf__ float *tmp_1024, __ubuf__ const void *src_nd_ub, uint32_t v_slice,
                                           bool is_fp32_in, bool zero_init)
{
    if (zero_init) {
        vf::state_nd2nz_zero_body(h_fp32_nz, h_bf16_nz, v_slice);
        return;
    }
    if (!is_fp32_in) {
        vf::state_nd2nz_bf16_body(h_fp32_nz, h_bf16_nz, tmp_1024,
                                  const_cast<__ubuf__ bf16 *>(static_cast<__ubuf__ const bf16 *>(src_nd_ub)), v_slice,
                                  0u);
    } else {
        vf::state_nd2nz_fp32_body(h_fp32_nz, h_bf16_nz, tmp_1024,
                                  const_cast<__ubuf__ float *>(static_cast<__ubuf__ const float *>(src_nd_ub)), v_slice,
                                  0u);
    }
}

template <bool HasStateIn, bool StateFP32>
__aicore__ inline void state_nd2nz_init_templated_vf(__ubuf__ float *h_fp32_nz, __ubuf__ bf16 *h_bf16_nz,
                                                     __ubuf__ float *tmp_1024, __ubuf__ const void *src_nd_ub,
                                                     uint32_t v_slice, bool zero_init)
{
    if constexpr (!HasStateIn) {
        (void)tmp_1024;
        (void)src_nd_ub;
        (void)zero_init;
        vf::state_nd2nz_zero_body(h_fp32_nz, h_bf16_nz, v_slice);
    } else if constexpr (StateFP32) {
        vf::state_nd2nz_fp32_body(h_fp32_nz, h_bf16_nz, tmp_1024,
                                  const_cast<__ubuf__ float *>(static_cast<__ubuf__ const float *>(src_nd_ub)), v_slice,
                                  zero_init ? 1u : 0u);
    } else {
        vf::state_nd2nz_bf16_body(h_fp32_nz, h_bf16_nz, tmp_1024,
                                  const_cast<__ubuf__ bf16 *>(static_cast<__ubuf__ const bf16 *>(src_nd_ub)), v_slice,
                                  zero_init ? 1u : 0u);
    }
}

__aicore__ inline void state_fp32_to_bf16_nz_vf(__ubuf__ bf16 *dst_bf16_nz, __ubuf__ const float *src_fp32_nz,
                                                uint32_t v_slice)
{
    vf::state_fp32_to_bf16_nz_body(dst_bf16_nz, const_cast<__ubuf__ float *>(src_fp32_nz), v_slice);
}

__aicore__ inline void state_nz2nd_store_vf(__ubuf__ void *dst_nd_ub, __ubuf__ float *scratch_fp32,
                                            __ubuf__ float *tmp_1024, __ubuf__ const float *h_fp32_nz, uint32_t v_slice,
                                            bool is_fp32_out)
{
    if (is_fp32_out) {
        vf::state_nz2nd_fp32_body(static_cast<__ubuf__ float *>(dst_nd_ub), tmp_1024,
                                  const_cast<__ubuf__ float *>(h_fp32_nz), v_slice);
    } else {
        vf::state_nz2nd_bf16_body(static_cast<__ubuf__ bf16 *>(dst_nd_ub), scratch_fp32, tmp_1024,
                                  const_cast<__ubuf__ float *>(h_fp32_nz), v_slice);
    }
}

__aicore__ inline void state_nz2nd_unified_vf(__ubuf__ float *dst_fp32_32k, __ubuf__ float *tmp_1024,
                                              __ubuf__ const float *h_fp32_nz, uint32_t v_slice, bool to_bf16)
{
    vf::state_nz2nd_unified_body(dst_fp32_32k, tmp_1024, const_cast<__ubuf__ float *>(h_fp32_nz), v_slice,
                                 to_bf16 ? 1u : 0u);
}

__aicore__ inline void k1_beta_and_l2norm_partial_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot,
                                                     uint32_t actual_len, int32_t H, int32_t head_or_neg1,
                                                     bool beta_preact = false, bool skip_l2norm = false)
{
    const uint32_t slot_flags = (slot & 1u) | (beta_preact ? 2u : 0u) | (skip_l2norm ? 4u : 0u);
    vf::k1_beta_and_l2norm_partial_body(ub, slot_flags, actual_len, H, head_or_neg1);
}

__aicore__ inline bool can_dma_beta(int64_t bos_t0, int32_t H, uint32_t actual_len)
{
    // beta_stage holds 4,096 bf16 split into 2 x 2,048 bf16 ping-pong slots;
    // contiguous 1D DMA fits when H <= 32 (64 * 32 = 2,048 bf16/slot) and 32B aligned.
    // All other cases (H > 32 such as H = 48/64/96/128, unaligned bos_t0, or partial tail
    // chunks) use 2D strided GM->UB DMA (lenBurst=2B, srcStride=H*2B, dstStride=32B -> 16 bf16/row)
    // and extract with stride 16, base_off 0 inside k1_beta_and_l2norm_partial_vf.
    return (actual_len == KDA_CHUNK) && (H > 0) && (H <= 32) && (((bos_t0 * static_cast<int64_t>(H)) & 15) == 0);
}

__aicore__ inline void k1_gate_cumsum_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t dt_slot,
                                         uint32_t actual_len, float a_log, float gate_scale, bool gate_preact = false)
{
    const uint32_t flags = (slot & 1u) | ((dt_slot & 1u) << 1u) | (gate_preact ? 4u : 0u);
    vf::k1_gate_cumsum_body(ub, flags, actual_len, gate_preact ? 0.0f : -kda_expf(a_log), gate_scale);
}

__aicore__ inline void k1_norm_and_pack_gram_qk_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot,
                                                   uint32_t actual_len, float output_scale, bool skip_l2norm = false)
{
    vf::k1_norm_and_pack_gram_qk_body(ub, (slot & 1u) | (skip_l2norm ? 2u : 0u), actual_len, output_scale);
}

__aicore__ inline void k1_pack_wy_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t actual_len,
                                     float output_scale)
{
    vf::k1_pack_wy_body(ub, slot, actual_len, output_scale);
}

__aicore__ inline void k1_fused_pack_all_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t actual_len,
                                            float output_scale, bool skip_l2norm = false)
{
    vf::k1_fused_pack_all_body(ub, (slot & 1u) | (skip_l2norm ? 2u : 0u), actual_len, output_scale);
}

__aicore__ inline void k1_inv16_solve_only_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t sub)
{
    vf::k1_inv16_setup_body(ub, slot, sub);
    vf::k1_inv16_dual_solve_body(ub.g_cumsum_fp32, ub.work_32x32);
}

__aicore__ inline void k1_inv16_pack_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot, uint32_t sub)
{
    vf::k1_inv16_pack_body(ub, slot, sub);
}

__aicore__ inline void k1_tril_aqk_half_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, __ubuf__ bf16 *dst, uint32_t sub)
{
    vf::k1_tril_aqk_half_body(ub, dst, sub);
}

__aicore__ inline void k2_vnew_fused_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t u_slot, uint32_t v_frac_start,
                                        uint32_t v_slice)
{
    vf::k2_vnew_fused_body(ub, u_slot, v_frac_start, v_slice);
}

__aicore__ inline void k2_vnew_split_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t u_slot, uint32_t v_slice)
{
    vf::k2_vnew_split_body(ub, u_init_split_bf16_ptr(ub, u_slot), v_slice);
}

__aicore__ inline void k2_state_update_st_nz_vf(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t gt_slot,
                                                uint32_t v_slice)
{
    vf::k2_state_update_st_nz_body(ub, gt_slot, v_slice);
}

}  // namespace kda_ascend
