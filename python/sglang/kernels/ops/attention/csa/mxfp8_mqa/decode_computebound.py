"""Compute-Bound Paged Decode kernel (``mqa_decode_computebound_kernel``) for Q in [3, 8] on Ascend 950.

Architecture (Ascend 950 v7 white-box compute-bound optimal):
- Supports compute-bound decode MTP/query counts ``q_per_req`` in ``[3, 8]`` with full 64 KiB
  L0A residency (``Q * 64 * 128 B <= 64 KiB``, zero MTE1 Q reloads in the K sweep).
- Visible-aware Flat 1D persistent tile scheduler: scans device ``Visible`` in scalar registers
  at kernel entry to compute ``total_active = sum(min(tiles, ceildiv(end_r, 256)))`` and evenly
  partitions ONLY non-empty tiles across all ``grid`` AI cores (max imbalance <= 1 active tile).
  100% ACLGraph-compatible (zero D2H sync) and immune to oversized static ``width``,
  ``visible == 0`` pad requests, and heterogeneous request lengths.
- 4-stage decoupled L1 K prefetch ring (``_K_STAGES = 4, _K_PREFETCH = 3``, 6 pages / 96 KiB
  in flight ahead of Cube) hiding cold-HBM latency spikes behind MAC/FixPipe.
- Exact M-block decomposition ``q_per_req = 4*n4 + 2*has_m128 + has_m64`` with ZERO dummy-row
  FLOP waste on odd ``q_per_req`` (3, 5, 7):
    * M256 blocks (4 Q rows): 2 steps of 2xN64 (M-split dual_copy).
    * M128 block (2 Q rows): 1 step of 4xN64 (M-split dual_copy).
    * M64 tail (1 Q row, odd Q=3,5,7): 1 step of 2xN128 (N-split ``dual_dst_ctl=2``, 2x256B
      contiguous MTE3 writes, strict UB BANK 0/1 isolation).
- Adaptive 2xAIV ``CacheSF`` offload (``offload_sf = q_per_req <= 4``): on transitional ``Q=3, 4``
  where AIV is >50% idle and cold-HBM ``MTE2`` competes with ``MAC``, offloads ``CacheSF``
  (128x4B) to 2xAIV (``vld2 + 2x vsstb + asc_copy_ub2l1``); on ``Q=5..8`` keeps AIC ``K+SF``
  where 4-stage prefetch already hides ``MTE2`` 100% behind ``MAC/FIX``.
- Native BF16 (+ ``weight_scale``) AND effective FP32 weights (``fused=True/False``).
- Strict UB BANK-0 / BANK-1 partitioning: ``dots=(2, 128, 128)`` fp32 (512B row stride) +
  512B-aligned ``wb=(4, 64)`` + bank-duplicated ``wf=(2*rows_aiv, 64)`` fp32.
"""
from functools import lru_cache

import torch
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

COMPUTEBOUND_MIN_Q = 3
COMPUTEBOUND_MAX_Q = 8
_K_STAGES = 4
_K_PREFETCH = 3
_SF_PREFETCH = 2
_VSSTB_STRIDE_64B = 2 << 16


def program(grid, q_per_req=6, fused=True, row_bytes=144, qs_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if type(q_per_req) is not int or not (COMPUTEBOUND_MIN_Q <= q_per_req <= COMPUTEBOUND_MAX_Q):
        raise ValueError(
            f'decode_computebound requires q_per_req in [{COMPUTEBOUND_MIN_Q}, {COMPUTEBOUND_MAX_Q}]'
        )
    if type(fused) is not bool:
        raise ValueError('fused must be a bool')
    if row_bytes not in (132, 144):
        raise ValueError('row_bytes must be 144 (compressor r2.4) or 132')

    nrows, npages = T.dynamic('nrows'), T.dynamic('npages')
    reqs, table_width = T.dynamic('reqs'), T.dynamic('table_width')
    out_width = T.dynamic('out_width')
    table_stride, pitch = T.dynamic('table_stride'), T.dynamic('pitch')
    row_u16 = row_bytes // 2
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'
    qs_shape = (nrows * 64, 2) if qs_row_major else (2, nrows * 64)

    n4 = q_per_req // 4
    rem = q_per_req % 4
    has_m128 = (rem // 2) == 1
    has_m64 = (rem % 2) == 1
    offload_sf = q_per_req <= 4
    rows_aiv = 2 * n4 + (1 if has_m128 else 0) + (1 if has_m64 else 0)
    c_m = 256 if n4 > 0 else 128
    # Exact <= 256 KiB L0C budget:
    # Even Q (4,6,8): c=(4,256,64) [256 KiB]
    # Q=3 (n4=0,m128,m64): c=(4,128,64) [128 KiB] + c64=(4,64,128) [128 KiB] = 256 KiB
    # Q=5,7 (n4=1,m64): c=(3,256,64) [192 KiB] + c64=(2,64,128) [64 KiB] = 256 KiB
    c_slots = 3 if (has_m64 and n4 > 0) else 4
    c64_slots = 2 if (has_m64 and n4 > 0) else 4
    wf_m128_base = 4 * n4
    wf_m64_base = 4 * n4 + (2 if has_m128 else 0)

    @T.macro
    def load_k_tile(slot_l1, request, tile_idx, end, Table, CacheK, CacheSF, b, sb):
        logical = 2 * tile_idx
        T.ascend_wait_flag('MTE1_MTE2', slot_l1)
        for half in T.unroll(2):
            if (logical + half) * 128 < end:
                page = Table[request, logical + half]
                T.copy(
                    CacheK[page, :, :],
                    b[T.floormod(slot_l1, _K_STAGES), half * 128 : (half + 1) * 128, :],
                )
                if not offload_sf:
                    T.copy(
                        CacheSF[page, :, :],
                        sb[T.floormod(slot_l1, _K_STAGES), half * 128 : (half + 1) * 128, :],
                    )
        T.ascend_set_flag('MTE2_MTE1', slot_l1)

    @T.macro
    def aiv_load_sf(slot_l1, sid, request, tile_idx, end, Table, CacheSF, sf_in, sf_out, sb):
        logical = 2 * tile_idx + sid
        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE2', 12 + slot_l1)
        if logical * 128 < end:
            page = Table[request, logical]
            T.ascend_wait_flag('V_MTE2', 3)
            T.copy(CacheSF[page, :, :], sf_in[:, :])
            T.ascend_set_flag('MTE2_V', 3)
            T.ascend_wait_flag('MTE2_V', 3)
            T.ascend_wait_flag('MTE3_V', 3)
            with T.SimdVF():
                m16 = S.pset(16)
                v_even, v_odd = S.vld2(sf_in[0, 0], dist='DINTLV_B16')
                S.vsstb(v_even, sf_out[0, 0, 0], _VSSTB_STRIDE_64B, m16)
                S.vsstb(v_odd, sf_out[0, 1, 0], _VSSTB_STRIDE_64B, m16)
            T.ascend_set_flag('V_MTE2', 3)
            T.ascend_set_flag('V_MTE3', 3)
            T.ascend_wait_flag('V_MTE3', 3)
            T.ascend_nd2nz_post_copy(
                sb[T.floormod(slot_l1, _K_STAGES), sid * 128, 0],
                sf_out[0, 0, 0],
                16,
                16,
                src_pitch=16,
                dst_pitch=16,
                dtype='float16',
            )
            T.ascend_set_flag('MTE3_V', 3)
            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + slot_l1)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + slot_l1)

    @T.macro
    def consume_m256_const(bslot_c, wf_base_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r00 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r10 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r01 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r11 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w0 = S.vld(wf[wf_base_c + bslot_c, h], 'BRC_B32')
                w1 = S.vld(wf[wf_base_c + 2 + bslot_c, h], 'BRC_B32')
                S.vmula(r00, S.vrelu(S.vld(dots[0, h, col_off]), mask), w0, mask)
                S.vmula(r10, S.vrelu(S.vld(dots[0, 64 + h, col_off]), mask), w1, mask)
                S.vmula(r01, S.vrelu(S.vld(dots[1, h, col_off]), mask), w0, mask)
                S.vmula(r11, S.vrelu(S.vld(dots[1, 64 + h, col_off]), mask), w1, mask)
            S.vsts(result[bslot_c, 0], r00, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r01, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 128], r10, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 192], r11, mask, 'NORM_B32')

    @T.macro
    def consume_m128_const(bslot_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r2 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r3 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w = S.vld(wf[wf_m128_base + bslot_c, h], 'BRC_B32')
                S.vmula(r0, S.vrelu(S.vld(dots[0, h, col_off]), mask), w, mask)
                S.vmula(r1, S.vrelu(S.vld(dots[0, 64 + h, col_off]), mask), w, mask)
                S.vmula(r2, S.vrelu(S.vld(dots[1, h, col_off]), mask), w, mask)
                S.vmula(r3, S.vrelu(S.vld(dots[1, 64 + h, col_off]), mask), w, mask)
            S.vsts(result[bslot_c, 0], r0, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r1, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 128], r2, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 192], r3, mask, 'NORM_B32')

    @T.macro
    def consume_m64_const(bslot_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w = S.vld(wf[wf_m64_base + bslot_c, h], 'BRC_B32')
                S.vmula(r0, S.vrelu(S.vld(dots[0, h, col_off]), mask), w, mask)
                S.vmula(r1, S.vrelu(S.vld(dots[1, h, col_off]), mask), w, mask)
            S.vsts(result[bslot_c, 0], r0, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r1, mask, 'NORM_B32')

    @T.macro
    def vec_step_m256(slot, row_base, wf_base_c, sid, col_h, l0, l1, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if (col_h < l0) | (col_h < l1):
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_m256_const(0, wf_base_c, dots, wf, result)
            else:
                consume_m256_const(1, wf_base_c, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            if col_h < l0:
                n0 = T.min(128, l0 - col_h)
                T.copy(result[T.floormod(slot, 2), 0:n0], Y[row_base + 2 * sid + 0, col_h : col_h + n0])
            if col_h < l1:
                n1 = T.min(128, l1 - col_h)
                T.copy(result[T.floormod(slot, 2), 128 : 128 + n1], Y[row_base + 2 * sid + 1, col_h : col_h + n1])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.macro
    def vec_step_m128(slot, row_m128, sid, col, l2, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if col < l2:
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_m128_const(0, dots, wf, result)
            else:
                consume_m128_const(1, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            n2 = T.min(256, l2 - col)
            T.copy(result[T.floormod(slot, 2), 0:n2], Y[row_m128 + sid, col : col + n2])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.macro
    def vec_step_m64(slot, row_m64, sid, col, lm, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if col + 64 * sid < lm:
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_m64_const(0, dots, wf, result)
            else:
                consume_m64_const(1, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            c0 = col + 64 * sid
            n0 = T.min(64, lm - c0)
            T.copy(result[T.floormod(slot, 2), 0:n0], Y[row_m64, c0 : c0 + n0])
            c1 = col + 128 + 64 * sid
            if c1 < lm:
                n1 = T.min(64, lm - c1)
                T.copy(result[T.floormod(slot, 2), 64 : 64 + n1], Y[row_m64, c1 : c1 + n1])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.prim_func
    def mqa_decode_computebound_kernel(
        Q: T.Tensor((nrows * 64, 128), dtype),
        CacheK: T.StridedTensor((npages, 128, 128), (128 * row_bytes, row_bytes, 1), dtype),
        CacheSF: T.StridedTensor((npages, 128, 2), (128 * row_u16, row_u16, 1), 'uint16'),
        QS: T.Tensor(qs_shape, 'uint16'),
        Table: T.StridedTensor((reqs, table_width), (table_stride, 1), 'int32'),
        Requests: T.Tensor((nrows,), 'int32'),
        Visible: T.Tensor((nrows,), 'int32'),
        W: T.Tensor((nrows, 64), wtype),
        Y: T.StridedTensor((nrows, out_width), (pitch, 1), 'float32'),
        weight_scale: T.float32,
        tiles: T.int32,
    ):
        T.annotate_pass_configs({'tl.enable_auto_schedule': False})
        with T.MixedKernel(grid, sids=2) as (core, sid):
            # 128 KiB UB: BANK 0 (cols 0:64) vs BANK 1 (cols 64:128), 512 B row stride
            dots = T.alloc_shared((2, 128, 128), 'float32')
            sb = T.alloc_l1((_K_STAGES, 256, 2), 'uint16')
            with T.Cube():
                if n4 > 0:
                    a_m256 = T.alloc_l1((n4, 256, 128), dtype)
                    sa_m256 = T.alloc_l1((n4, 256, 2), 'uint16')
                    la_m256 = T.alloc_l0a((n4, 256, 128), dtype)
                    lsa_m256 = T.alloc_l0a_sf(la_m256)
                if has_m128:
                    a_m128 = T.alloc_l1((128, 128), dtype)
                    sa_m128 = T.alloc_l1((128, 2), 'uint16')
                    la_m128 = T.alloc_l0a((128, 128), dtype)
                    lsa_m128 = T.alloc_l0a_sf(la_m128)
                if has_m64:
                    a_m64 = T.alloc_l1((64, 128), dtype)
                    sa_m64 = T.alloc_l1((64, 2), 'uint16')
                    la_m64 = T.alloc_l0a((64, 128), dtype)
                    lsa_m64 = T.alloc_l0a_sf(la_m64)

                b = T.alloc_l1((_K_STAGES, 256, 128), dtype)
                if has_m64:
                    lb = T.alloc_l0b((4, 64, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    lb64 = T.alloc_l0b((2, 128, 128), dtype)
                    lsb64 = T.alloc_l0b_sf(lb64)
                    c = T.alloc_l0c((c_slots, c_m, 64), 'float32')
                    c64 = T.alloc_l0c((c64_slots, 64, 128), 'float32')
                else:
                    lb = T.alloc_l0b((2, 4, 64, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((4, c_m, 64), 'float32')

                kprod = T.alloc_var('int32', init=0)
                kcons = T.alloc_var('int32', init=0)
                l0b_step = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                cstep = T.alloc_var('int32', init=0)
                end_v = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)

                for r_scan in T.serial(reqs):
                    row_s = r_scan * q_per_req
                    end_v = Visible[row_s]
                    for qi in T.unroll(1, q_per_req):
                        end_v = T.max(end_v, Visible[row_s + qi])
                    total_active = total_active + T.min(tiles, T.ceildiv(T.max(0, end_v), 256))
                t_start = T.truncdiv(core * total_active, grid)
                t_end = T.truncdiv((core + 1) * total_active, grid)

                T.ascend_set_flag('MTE1_MTE2', 4)
                T.ascend_set_flag('M_MTE1', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_set_flag('MTE1_MTE2', s)
                    if offload_sf:
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + s)
                        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + s)
                for s in T.unroll(2):
                    T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(c_slots):
                    T.ascend_set_flag('FIX_M', s)
                if has_m64:
                    for s in T.unroll(c64_slots):
                        T.ascend_set_flag('FIX_M', 4 + s)

                for r_idx in T.serial(reqs):
                    row = r_idx * q_per_req
                    end_v = Visible[row]
                    for qi in T.unroll(1, q_per_req):
                        end_v = T.max(end_v, Visible[row + qi])
                    end = end_v
                    rt = T.min(tiles, T.ceildiv(T.max(0, end), 256))
                    first = T.max(0, t_start - prefix)
                    stop = T.min(rt, t_end - prefix)
                    prefix = prefix + rt
                    count = stop - first
                    if count > 0:
                        request = Requests[row]
                        T.ascend_wait_flag('MTE1_MTE2', 4)
                        if n4 > 0:
                            for g in T.unroll(n4):
                                qoff = (row + 4 * g) * 64
                                T.copy(Q[qoff : qoff + 256, :], a_m256[g, :, :])
                                if qs_row_major:
                                    T.copy(QS[qoff : qoff + 256, :], sa_m256[g, :, :])
                                else:
                                    T.copy(QS[:, qoff : qoff + 256], sa_m256[g, :, :], transpose=True)
                        if has_m128:
                            qoff1 = (row + 4 * n4) * 64
                            T.copy(Q[qoff1 : qoff1 + 128, :], a_m128[:, :])
                            if qs_row_major:
                                T.copy(QS[qoff1 : qoff1 + 128, :], sa_m128[:, :])
                            else:
                                T.copy(QS[:, qoff1 : qoff1 + 128], sa_m128[:, :], transpose=True)
                        if has_m64:
                            qoff2 = (row + 4 * n4 + (2 if has_m128 else 0)) * 64
                            T.copy(Q[qoff2 : qoff2 + 64, :], a_m64[:, :])
                            if qs_row_major:
                                T.copy(QS[qoff2 : qoff2 + 64, :], sa_m64[:, :])
                            else:
                                T.copy(QS[:, qoff2 : qoff2 + 64], sa_m64[:, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', 4)
                        T.ascend_wait_flag('MTE2_MTE1', 4)
                        T.ascend_wait_flag('M_MTE1', 4)
                        if n4 > 0:
                            for g in T.unroll(n4):
                                T.copy(a_m256[g, :, :], la_m256[g, :, :])
                                T.copy(sa_m256[g, :, :], lsa_m256[g, :, :])
                        if has_m128:
                            T.copy(a_m128[:, :], la_m128[:, :])
                            T.copy(sa_m128[:, :], lsa_m128[:, :])
                        if has_m64:
                            T.copy(a_m64[:, :], la_m64[:, :])
                            T.copy(sa_m64[:, :], lsa_m64[:, :])
                        T.ascend_set_flag('MTE1_MTE2', 4)
                        T.ascend_set_flag('MTE1_M', 4)
                        T.ascend_wait_flag('MTE1_M', 4)

                        for pre in T.serial(T.min(_K_PREFETCH, count)):
                            kp = kprod % _K_STAGES; kprod = kprod + 1
                            load_k_tile(kp, request, first + pre, end, Table, CacheK, CacheSF, b, sb)

                        for it in T.serial(count):
                            kc = kcons % _K_STAGES; kcons = kcons + 1
                            T.ascend_wait_flag('MTE2_MTE1', kc)
                            if offload_sf:
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 8 + kc)
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 24 + kc)
                            if has_m64:
                                T.ascend_wait_flag('M_MTE1', 0)
                                for ch in T.unroll(4):
                                    T.copy(b[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :], lb[ch, :, :])
                                    T.copy(sb[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :], lsb[ch, :, :])
                                T.ascend_set_flag('MTE1_M', 0)
                                T.ascend_wait_flag('M_MTE1', 1)
                                for half in T.unroll(2):
                                    T.copy(b[T.floormod(kc, _K_STAGES), half * 128 : half * 128 + 128, :], lb64[half, :, :])
                                    T.copy(sb[T.floormod(kc, _K_STAGES), half * 128 : half * 128 + 128, :], lsb64[half, :, :])
                                T.ascend_set_flag('MTE1_MTE2', kc)
                                if offload_sf:
                                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + kc)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + kc)
                                T.ascend_set_flag('MTE1_M', 1)
                            else:
                                ks = l0b_step % 2; l0b_step = l0b_step + 1
                                T.ascend_wait_flag('M_MTE1', ks)
                                for ch in T.unroll(4):
                                    T.copy(
                                        b[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :],
                                        lb[T.floormod(ks, 2), ch, :, :],
                                    )
                                    T.copy(
                                        sb[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :],
                                        lsb[T.floormod(ks, 2), ch, :, :],
                                    )
                                T.ascend_set_flag('MTE1_MTE2', kc)
                                if offload_sf:
                                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + kc)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + kc)
                                T.ascend_set_flag('MTE1_M', ks)
                                T.ascend_wait_flag('MTE1_M', ks)

                            if it + _K_PREFETCH < count:
                                kp = kprod % _K_STAGES; kprod = kprod + 1
                                load_k_tile(kp, request, first + it + _K_PREFETCH, end, Table, CacheK, CacheSF, b, sb)

                            if has_m64:
                                T.ascend_wait_flag('MTE1_M', 0)
                                if n4 > 0:
                                    for g in T.unroll(n4):
                                        for half in T.unroll(2):
                                            slot = pstep % 2; pstep = pstep + 1
                                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                                            for sub in T.unroll(2):
                                                ch = half * 2 + sub
                                                u = cstep % c_slots; cstep = cstep + 1
                                                T.ascend_wait_flag('FIX_M', u)
                                                T.gemm_blockscaled(
                                                    la_m256[g, :, :], lb[ch, :, :], c[T.floormod(u, c_slots), :, :],
                                                    lsa_m256[g, :, :], lsb[ch, :, :],
                                                    transpose_B=True, clear_accum=True,
                                                )
                                                T.ascend_set_flag('M_FIX', u)
                                                T.ascend_wait_flag('M_FIX', u)
                                                T.dual_copy(
                                                    c[T.floormod(u, c_slots), :, :],
                                                    dots[sub, :, T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64],
                                                )
                                                T.ascend_set_flag('FIX_M', u)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot)
                                if has_m128:
                                    slot_c = pstep % 2; pstep = pstep + 1
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot_c)
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot_c)
                                    for ch in T.unroll(4):
                                        u = cstep % c_slots; cstep = cstep + 1
                                        T.ascend_wait_flag('FIX_M', u)
                                        T.gemm_blockscaled(
                                            la_m128[:, :], lb[ch, :, :], c[T.floormod(u, c_slots), 0:128, :],
                                            lsa_m128[:, :], lsb[ch, :, :],
                                            transpose_B=True, clear_accum=True,
                                        )
                                        T.ascend_set_flag('M_FIX', u)
                                        T.ascend_wait_flag('M_FIX', u)
                                        T.dual_copy(
                                            c[T.floormod(u, c_slots), 0:128, :],
                                            dots[
                                                ch // 2,
                                                (ch % 2) * 64 : (ch % 2) * 64 + 64,
                                                T.floormod(slot_c, 2) * 64 : T.floormod(slot_c, 2) * 64 + 64,
                                            ],
                                        )
                                        T.ascend_set_flag('FIX_M', u)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot_c)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot_c)
                                T.ascend_set_flag('M_MTE1', 0)

                                T.ascend_wait_flag('MTE1_M', 1)
                                slot_m = pstep % 2; pstep = pstep + 1
                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot_m)
                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot_m)
                                for half in T.unroll(2):
                                    u64 = (it % 2) * 2 + half if c64_slots == 4 else half
                                    T.ascend_wait_flag('FIX_M', 4 + u64)
                                    T.gemm_blockscaled(
                                        la_m64[:, :], lb64[half, :, :], c64[T.floormod(u64, c64_slots), :, :],
                                        lsa_m64[:, :], lsb64[half, :, :],
                                        transpose_B=True, clear_accum=True,
                                    )
                                    T.ascend_set_flag('M_FIX', 4 + u64)
                                    T.ascend_wait_flag('M_FIX', 4 + u64)
                                    T.copy(
                                        c64[T.floormod(u64, c64_slots), :, :],
                                        dots[half, 0:64, T.floormod(slot_m, 2) * 64 : T.floormod(slot_m, 2) * 64 + 64],
                                        annotations={'dual_dst_ctl': 2},
                                    )
                                    T.ascend_set_flag('FIX_M', 4 + u64)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot_m)
                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot_m)
                                T.ascend_set_flag('M_MTE1', 1)
                            else:
                                if n4 > 0:
                                    for g in T.unroll(n4):
                                        for half in T.unroll(2):
                                            slot = pstep % 2; pstep = pstep + 1
                                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                                            for sub in T.unroll(2):
                                                ch = half * 2 + sub
                                                T.ascend_wait_flag('FIX_M', ch)
                                                T.gemm_blockscaled(
                                                    la_m256[g, :, :], lb[T.floormod(ks, 2), ch, :, :], c[ch, :, :],
                                                    lsa_m256[g, :, :], lsb[T.floormod(ks, 2), ch, :, :],
                                                    transpose_B=True, clear_accum=True,
                                                )
                                                T.ascend_set_flag('M_FIX', ch)
                                                T.ascend_wait_flag('M_FIX', ch)
                                                T.dual_copy(
                                                    c[ch, :, :],
                                                    dots[sub, :, T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64],
                                                )
                                                T.ascend_set_flag('FIX_M', ch)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot)
                                if has_m128:
                                    slot_c = pstep % 2; pstep = pstep + 1
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot_c)
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot_c)
                                    for ch in T.unroll(4):
                                        T.ascend_wait_flag('FIX_M', ch)
                                        T.gemm_blockscaled(
                                            la_m128[:, :], lb[T.floormod(ks, 2), ch, :, :], c[ch, 0:128, :],
                                            lsa_m128[:, :], lsb[T.floormod(ks, 2), ch, :, :],
                                            transpose_B=True, clear_accum=True,
                                        )
                                        T.ascend_set_flag('M_FIX', ch)
                                        T.ascend_wait_flag('M_FIX', ch)
                                        T.dual_copy(
                                            c[ch, 0:128, :],
                                            dots[
                                                ch // 2,
                                                (ch % 2) * 64 : (ch % 2) * 64 + 64,
                                                T.floormod(slot_c, 2) * 64 : T.floormod(slot_c, 2) * 64 + 64,
                                            ],
                                        )
                                        T.ascend_set_flag('FIX_M', ch)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot_c)
                                    T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot_c)
                                T.ascend_set_flag('M_MTE1', ks)
                        T.ascend_set_flag('M_MTE1', 4)

                T.ascend_wait_flag('M_MTE1', 4)
                T.ascend_wait_flag('MTE1_MTE2', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_wait_flag('MTE1_MTE2', s)
                for s in T.unroll(2):
                    T.ascend_wait_flag('M_MTE1', s)
                for s in T.unroll(c_slots):
                    T.ascend_wait_flag('FIX_M', s)
                if has_m64:
                    for s in T.unroll(c64_slots):
                        T.ascend_wait_flag('FIX_M', 4 + s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + s)
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + s)

            with T.Vector():
                wb = T.alloc_shared((4, 64), wtype)
                wf = T.alloc_shared((2 * rows_aiv, 64), 'float32')
                result = T.alloc_shared((2, 256), 'float32')
                if offload_sf:
                    sf_in = T.alloc_shared((128, 2), 'uint16')
                    sf_out = T.alloc_shared((8, 2, 16), 'uint16')
                    sf_prod = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                end_v = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)
                for r_scan in T.serial(reqs):
                    row_s = r_scan * q_per_req
                    end_v = Visible[row_s]
                    for qi in T.unroll(1, q_per_req):
                        end_v = T.max(end_v, Visible[row_s + qi])
                    total_active = total_active + T.min(tiles, T.ceildiv(T.max(0, end_v), 256))
                t_start = T.truncdiv(core * total_active, grid)
                t_end = T.truncdiv((core + 1) * total_active, grid)
                T.ascend_set_flag('V_MTE2', 2)
                if offload_sf:
                    T.ascend_set_flag('V_MTE2', 3)
                    T.ascend_set_flag('MTE3_V', 3)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + s)
                    T.ascend_set_flag('MTE3_V', s)

                for r_idx in T.serial(reqs):
                    row = r_idx * q_per_req
                    end_v = Visible[row]
                    for qi in T.unroll(1, q_per_req):
                        end_v = T.max(end_v, Visible[row + qi])
                    end = end_v
                    rt = T.min(tiles, T.ceildiv(T.max(0, end), 256))
                    first = T.max(0, t_start - prefix)
                    stop = T.min(rt, t_end - prefix)
                    prefix = prefix + rt
                    count = stop - first
                    if count > 0:
                        request = Requests[row]
                        if n4 >= 1:
                            l0_0 = Visible[row + 2 * sid + 0]
                            l1_0 = Visible[row + 2 * sid + 1]
                        if n4 >= 2:
                            l0_1 = Visible[row + 4 + 2 * sid + 0]
                            l1_1 = Visible[row + 4 + 2 * sid + 1]
                        if has_m128:
                            l_m128 = Visible[row + 4 * n4 + sid]
                        if has_m64:
                            l_m64 = Visible[row + 4 * n4 + (2 if has_m128 else 0)]

                        T.ascend_wait_flag('V_MTE2', 2)
                        if n4 > 0:
                            for g in T.unroll(n4):
                                T.copy(W[row + 4 * g + 2 * sid + 0, :], wb[2 * g + 0, :])
                                T.copy(W[row + 4 * g + 2 * sid + 1, :], wb[2 * g + 1, :])
                        if has_m128:
                            T.copy(W[row + 4 * n4 + sid, :], wb[2 * n4, :])
                        if has_m64:
                            T.copy(
                                W[row + 4 * n4 + (2 if has_m128 else 0), :],
                                wb[2 * n4 + (1 if has_m128 else 0), :],
                            )
                        T.ascend_set_flag('MTE2_V', 2)
                        T.ascend_wait_flag('MTE2_V', 2)
                        with T.SimdVF():
                            mask = S.pset(32)
                            for idx in T.unroll(rows_aiv):
                                if fused:
                                    w = S.vmuls(S.vcvt(S.vld(wb[idx, 0], 'UNPK_B16'), 'float32'), weight_scale, mask)
                                else:
                                    w = S.vld(wb[idx, 0])
                                S.vsts(wf[2 * idx + 0, 0], w, mask, 'NORM_B32')
                                S.vsts(wf[2 * idx + 1, 0], w, mask, 'NORM_B32')
                        T.ascend_pipe_barrier('PIPE_V')

                        if offload_sf:
                            for pre in T.serial(T.min(_SF_PREFETCH, count)):
                                kp = sf_prod % _K_STAGES; sf_prod = sf_prod + 1
                                aiv_load_sf(kp, sid, request, first + pre, end, Table, CacheSF, sf_in, sf_out, sb)

                        for it in T.serial(count):
                            if offload_sf:
                                if it + _SF_PREFETCH < count:
                                    kp = sf_prod % _K_STAGES; sf_prod = sf_prod + 1
                                    aiv_load_sf(kp, sid, request, first + it + _SF_PREFETCH, end, Table, CacheSF, sf_in, sf_out, sb)
                            col = (first + it) * 256
                            if n4 >= 1:
                                for half in T.unroll(2):
                                    slot = pstep % 2; pstep = pstep + 1
                                    vec_step_m256(slot, row, 0, sid, col + half * 128, l0_0, l1_0, dots, wf, result, Y)
                            if n4 >= 2:
                                for half in T.unroll(2):
                                    slot = pstep % 2; pstep = pstep + 1
                                    vec_step_m256(slot, row + 4, 4, sid, col + half * 128, l0_1, l1_1, dots, wf, result, Y)
                            if has_m128:
                                slot_c = pstep % 2; pstep = pstep + 1
                                vec_step_m128(slot_c, row + 4 * n4, sid, col, l_m128, dots, wf, result, Y)
                            if has_m64:
                                slot_m = pstep % 2; pstep = pstep + 1
                                vec_step_m64(slot_m, row + 4 * n4 + (2 if has_m128 else 0), sid, col, l_m64, dots, wf, result, Y)
                        T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                if offload_sf:
                    T.ascend_wait_flag('V_MTE2', 3)
                    T.ascend_wait_flag('MTE3_V', 3)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
                if offload_sf:
                    for s in T.unroll(_K_STAGES):
                        T.ascend_cross_core_wait_flag(4, 'PIPE_MTE2', 12 + s)
    return mqa_decode_computebound_kernel


@lru_cache(maxsize=64)
def compiled(grid, q_per_req=6, fused=True, row_bytes=144, qs_row_major=True):
    """Compile one dynamic program per (grid, q_per_req, fused, row_bytes, qs_row_major)."""
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            program(grid, q_per_req, fused, row_bytes, qs_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )


def launch(
    q, cache, qs, table, requests, visible, weights, out, weight_scale=None,
    *, width, grid, qs_row_major=None,
):
    """Lean standalone launch for compute-bound decode (Q in [3, 8])."""
    if cache.ndim == 4:
        npages, row_bytes = cache.shape[0], cache.shape[3]
    elif cache.ndim == 3:
        npages, row_bytes = cache.shape[0], cache.shape[2]
    else:
        raise ValueError('cache must be [pages,128,1,144|132] or [pages,128,144|132] uint8')
    if row_bytes != 132 and row_bytes != 144:
        raise ValueError('cache row stride must be 144 or 132')
    batch = table.shape[0]
    rows = weights.shape[0]
    if rows == 0 or width == 0 or batch == 0:
        return out
    if rows % batch != 0:
        raise ValueError('decode requires rows to be an exact multiple of batch')
    q_per_req = rows // batch
    if not (COMPUTEBOUND_MIN_Q <= q_per_req <= COMPUTEBOUND_MAX_Q):
        raise ValueError(
            f'decode_computebound requires q_per_req in [{COMPUTEBOUND_MIN_Q}, {COMPUTEBOUND_MAX_Q}], got {q_per_req}'
        )
    if weights.dtype == torch.bfloat16:
        if weight_scale is None or type(weight_scale) is bool:
            raise ValueError('BF16 weights require a finite host weight_scale')
        fused, factor = True, float(weight_scale)
    elif weights.dtype == torch.float32:
        fused, factor = False, 1.0
    else:
        raise ValueError(f'weights must be bfloat16 or float32, got {weights.dtype}')
    if qs_row_major is None:
        qs_row_major = qs.shape == (rows * 64, 2)
    cache_k = cache.view(torch.float8_e4m3fn).as_strided(
        (npages, 128, 128), (128 * row_bytes, row_bytes, 1)
    )
    cache_sf = cache.view(torch.uint16).as_strided(
        (npages, 128, 2), (64 * row_bytes, row_bytes >> 1, 1), (cache.storage_offset() >> 1) + 64
    )
    tiles = (width + 255) >> 8
    compiled(grid, q_per_req, fused, row_bytes, qs_row_major)(
        q, cache_k, cache_sf, qs, table, requests, visible, weights, out,
        factor, tiles,
    )
    return out
