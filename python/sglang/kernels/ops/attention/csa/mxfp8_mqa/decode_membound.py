"""Memory-Bound Paged Decode kernel (``mqa_decode_membound_kernel``) for Q in {1, 2} on Ascend 950.

Architecture (Ascend 950 v7 white-box memory-bound optimal):
- Targets memory-bound decode query counts ``q_per_req in (1, 2)`` directly reading
  compressor P128 rows ``[pages, 128, 1, 144|132]`` uint8 without gather or workspace.
- Flat 1D persistent tile scheduler: evenly partitions ``reqs * tiles`` across all ``grid``
  AI cores (max imbalance <= 1 tile on any ``grid`` such as 28/32 and any ``batch``).
- Deep 4-stage decoupled L1 K prefetch ring (``_K_STAGES = 4, _K_PREFETCH = 3``, 6 pages /
  96 KiB in flight ahead of Cube) utilizing idle L1 capacity (512 KiB) to hide HBM latency.
- 2xAIV ``CacheSF`` offload (BW-1): ``AIC MTE2`` reads ONLY ``CacheK`` (``NORMAL_FV`` pulls
  the shared 512B L2 cache line containing both ``CacheK`` and ``CacheSF``); ``AIV0`` and
  ``AIV1`` each read 1 page of ``CacheSF`` (128x4B) from L2 strictly behind ``AIC``
  (``_SF_PREFETCH = 2 < _K_PREFETCH = 3``), pack 512B ``kSF`` in 3 SIMD instructions
  (``vld2(DINTLV_B16) + 2x vsstb``), and push directly to L1 ``sb`` via ``asc_copy_ub2l1``
  (``T.ascend_nd2nz_post_copy``), eliminating the 36% ``AIC MTE2 DN2NZ`` bottleneck.
- Native BF16 (+ ``weight_scale``) AND effective FP32 weights (``fused=True/False``).
- Exact per-Q dual-AIV split with zero wasted Cube FLOPs and strict UB BANK 0/1 isolation:
    * ``Q = 1`` (M=64): ``2 x N128`` L0B, 4-slot L0C ``(4,64,128)``, N-split FixPipe
      (``dual_dst_ctl=2``) into ``dots=(2,64,128)``, 2x256B contiguous MTE3 writes per AIV.
    * ``Q = 2`` (M=128): ``4 x N64`` L0B, 4-slot L0C ``(4,128,64)``, M-split FixPipe
      (``dual_dst_ctl=1``) into ``dots=(2,128,128)``, 1x1KiB contiguous MTE3 write per AIV.
"""
from functools import lru_cache

import torch
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

MEMBOUND_MIN_Q = 1
MEMBOUND_MAX_Q = 2
_K_STAGES = 4
_K_PREFETCH = 3
_SF_PREFETCH = 2
_VSSTB_STRIDE_64B = 2 << 16  # block_stride = 2 x 32B = 64B, repeat_stride = 0


def program(grid, q_per_req=1, fused=True, row_bytes=144, qs_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if q_per_req not in (1, 2):
        raise ValueError('decode_membound requires q_per_req in (1, 2)')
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
    q_m = q_per_req * 64

    @T.macro
    def load_k_only(slot_l1, request, tile_idx, end, Table, CacheK, b):
        logical = 2 * tile_idx
        T.ascend_wait_flag('MTE1_MTE2', slot_l1)
        for half in T.unroll(2):
            if (logical + half) * 128 < end:
                page = Table[request, logical + half]
                T.copy(
                    CacheK[page, :, :],
                    b[T.floormod(slot_l1, _K_STAGES), half * 128 : (half + 1) * 128, :],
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
    def consume_q1_const(bslot_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w = S.vld(wf[bslot_c, h], 'BRC_B32')
                S.vmula(r0, S.vrelu(S.vld(dots[0, h, col_off]), mask), w, mask)
                S.vmula(r1, S.vrelu(S.vld(dots[1, h, col_off]), mask), w, mask)
            S.vsts(result[bslot_c, 0], r0, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r1, mask, 'NORM_B32')

    @T.macro
    def consume_q2_const(bslot_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r2 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r3 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w = S.vld(wf[bslot_c, h], 'BRC_B32')
                S.vmula(r0, S.vrelu(S.vld(dots[0, h, col_off]), mask), w, mask)
                S.vmula(r1, S.vrelu(S.vld(dots[0, 64 + h, col_off]), mask), w, mask)
                S.vmula(r2, S.vrelu(S.vld(dots[1, h, col_off]), mask), w, mask)
                S.vmula(r3, S.vrelu(S.vld(dots[1, 64 + h, col_off]), mask), w, mask)
            S.vsts(result[bslot_c, 0], r0, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r1, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 128], r2, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 192], r3, mask, 'NORM_B32')

    @T.macro
    def vec_step_q1(slot, row, sid, col, l0, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if col + 64 * sid < l0:
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_q1_const(0, dots, wf, result)
            else:
                consume_q1_const(1, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            c0 = col + 64 * sid
            n0 = T.min(64, l0 - c0)
            T.copy(result[T.floormod(slot, 2), 0:n0], Y[row, c0 : c0 + n0])
            c1 = col + 128 + 64 * sid
            if c1 < l0:
                n1 = T.min(64, l0 - c1)
                T.copy(result[T.floormod(slot, 2), 64 : 64 + n1], Y[row, c1 : c1 + n1])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.macro
    def vec_step_q2(slot, row, sid, col, l0, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if col < l0:
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_q2_const(0, dots, wf, result)
            else:
                consume_q2_const(1, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            n0 = T.min(256, l0 - col)
            T.copy(result[T.floormod(slot, 2), 0:n0], Y[row + sid, col : col + n0])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.prim_func
    def mqa_decode_membound_kernel(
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
            # Strict BANK 0 (cols 0:64) vs BANK 1 (cols 64:128), 512B row stride
            dots = T.alloc_shared((2, q_m, 128), 'float32')
            # L1 kSF ring written by 2xAIV (asc_copy_ub2l1) and read by AIC MTE1
            sb = T.alloc_l1((_K_STAGES, 256, 2), 'uint16')
            total_tiles = reqs * tiles
            t_start = T.truncdiv(core * total_tiles, grid)
            t_end = T.truncdiv((core + 1) * total_tiles, grid)
            r_first = T.truncdiv(t_start, tiles)
            r_last = T.if_then_else(t_start < t_end, T.truncdiv(t_end - 1, tiles), r_first - 1)
            with T.Cube():
                a = T.alloc_l1((q_m, 128), dtype)
                sa = T.alloc_l1((q_m, 2), 'uint16')
                la = T.alloc_l0a((q_m, 128), dtype)
                lsa = T.alloc_l0a_sf(la)
                b = T.alloc_l1((_K_STAGES, 256, 128), dtype)
                if q_per_req == 1:
                    lb = T.alloc_l0b((2, 2, 128, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((4, 64, 128), 'float32')
                else:
                    lb = T.alloc_l0b((2, 4, 64, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((4, 128, 64), 'float32')

                kprod = T.alloc_var('int32', init=0)
                kcons = T.alloc_var('int32', init=0)
                l0b_step = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)

                T.ascend_set_flag('MTE1_MTE2', 4)
                T.ascend_set_flag('M_MTE1', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_set_flag('MTE1_MTE2', s)
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + s)
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + s)
                for s in T.unroll(2):
                    T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_set_flag('FIX_M', s)

                for r_idx in T.serial(r_first, r_last + 1):
                    row = r_idx * q_per_req
                    first = T.max(0, t_start - r_idx * tiles)
                    stop = T.min(tiles, t_end - r_idx * tiles)
                    request = Requests[row]
                    if q_per_req == 1:
                        end = Visible[row]
                    else:
                        end = T.max(Visible[row], Visible[row + 1])
                    count = T.max(0, T.min(stop, T.ceildiv(end, 256)) - first)
                    if count > 0:
                        T.ascend_wait_flag('MTE1_MTE2', 4)
                        qoff = row * 64
                        T.copy(Q[qoff : qoff + q_m, :], a[:, :])
                        if qs_row_major:
                            T.copy(QS[qoff : qoff + q_m, :], sa[:, :])
                        else:
                            T.copy(QS[:, qoff : qoff + q_m], sa[:, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', 4)
                        T.ascend_wait_flag('MTE2_MTE1', 4)
                        T.ascend_wait_flag('M_MTE1', 4)
                        T.copy(a[:, :], la[:, :])
                        T.copy(sa[:, :], lsa[:, :])
                        T.ascend_set_flag('MTE1_MTE2', 4)
                        T.ascend_set_flag('MTE1_M', 4)
                        T.ascend_wait_flag('MTE1_M', 4)

                        for pre in T.serial(T.min(_K_PREFETCH, count)):
                            kp = kprod % _K_STAGES; kprod = kprod + 1
                            load_k_only(kp, request, first + pre, end, Table, CacheK, b)

                        for it in T.serial(count):
                            kc = kcons % _K_STAGES; kcons = kcons + 1
                            ks = l0b_step % 2; l0b_step = l0b_step + 1
                            T.ascend_wait_flag('MTE2_MTE1', kc)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 8 + kc)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 24 + kc)
                            T.ascend_wait_flag('M_MTE1', ks)
                            if q_per_req == 1:
                                for half in T.unroll(2):
                                    T.copy(
                                        b[T.floormod(kc, _K_STAGES), half * 128 : half * 128 + 128, :],
                                        lb[T.floormod(ks, 2), half, :, :],
                                    )
                                    T.copy(
                                        sb[T.floormod(kc, _K_STAGES), half * 128 : half * 128 + 128, :],
                                        lsb[T.floormod(ks, 2), half, :, :],
                                    )
                            else:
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
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + kc)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + kc)
                            T.ascend_set_flag('MTE1_M', ks)
                            T.ascend_wait_flag('MTE1_M', ks)

                            if it + _K_PREFETCH < count:
                                kp = kprod % _K_STAGES; kprod = kprod + 1
                                load_k_only(kp, request, first + it + _K_PREFETCH, end, Table, CacheK, b)

                            slot = pstep % 2; pstep = pstep + 1
                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                            if q_per_req == 1:
                                for half in T.unroll(2):
                                    u = ks * 2 + half
                                    T.ascend_wait_flag('FIX_M', u)
                                    T.gemm_blockscaled(
                                        la[:, :], lb[T.floormod(ks, 2), half, :, :], c[T.floormod(ks, 2) * 2 + half, :, :],
                                        lsa[:, :], lsb[T.floormod(ks, 2), half, :, :],
                                        transpose_B=True, clear_accum=True,
                                    )
                                    T.ascend_set_flag('M_FIX', u)
                                    T.ascend_wait_flag('M_FIX', u)
                                    T.copy(
                                        c[T.floormod(ks, 2) * 2 + half, :, :],
                                        dots[half, :, T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64],
                                        annotations={'dual_dst_ctl': 2},
                                    )
                                    T.ascend_set_flag('FIX_M', u)
                            else:
                                for ch in T.unroll(4):
                                    T.ascend_wait_flag('FIX_M', ch)
                                    T.gemm_blockscaled(
                                        la[:, :], lb[T.floormod(ks, 2), ch, :, :], c[ch, :, :],
                                        lsa[:, :], lsb[T.floormod(ks, 2), ch, :, :],
                                        transpose_B=True, clear_accum=True,
                                    )
                                    T.ascend_set_flag('M_FIX', ch)
                                    T.ascend_wait_flag('M_FIX', ch)
                                    T.dual_copy(
                                        c[ch, :, :],
                                        dots[
                                            ch // 2,
                                            (ch % 2) * 64 : (ch % 2) * 64 + 64,
                                            T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64,
                                        ],
                                    )
                                    T.ascend_set_flag('FIX_M', ch)
                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot)
                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot)
                            T.ascend_set_flag('M_MTE1', ks)
                        T.ascend_set_flag('M_MTE1', 4)

                T.ascend_wait_flag('M_MTE1', 4)
                T.ascend_wait_flag('MTE1_MTE2', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_wait_flag('MTE1_MTE2', s)
                for s in T.unroll(2):
                    T.ascend_wait_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_wait_flag('FIX_M', s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + s)
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + s)

            with T.Vector():
                # 512B-aligned wb (4x64) + bank-duplicated wf (2x64: row 0 -> BANK 0, row 1 -> BANK 1)
                wb = T.alloc_shared((4, 64), wtype)
                wf = T.alloc_shared((2, 64), 'float32')
                result = T.alloc_shared((2, 256), 'float32')
                sf_in = T.alloc_shared((128, 2), 'uint16')
                sf_out = T.alloc_shared((8, 2, 16), 'uint16')
                sf_prod = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                T.ascend_set_flag('V_MTE2', 2)
                T.ascend_set_flag('V_MTE2', 3)
                T.ascend_set_flag('MTE3_V', 3)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + s)
                    T.ascend_set_flag('MTE3_V', s)
                for r_idx in T.serial(r_first, r_last + 1):
                    row = r_idx * q_per_req
                    first = T.max(0, t_start - r_idx * tiles)
                    stop = T.min(tiles, t_end - r_idx * tiles)
                    request = Requests[row]
                    if q_per_req == 1:
                        end = Visible[row]
                        l0 = end
                    else:
                        end = T.max(Visible[row], Visible[row + 1])
                        l0 = Visible[row + sid]
                    count = T.max(0, T.min(stop, T.ceildiv(end, 256)) - first)
                    if count > 0:
                        T.ascend_wait_flag('V_MTE2', 2)
                        if q_per_req == 1:
                            T.copy(W[row, :], wb[0, :])
                        else:
                            T.copy(W[row + sid, :], wb[0, :])
                        T.ascend_set_flag('MTE2_V', 2)
                        T.ascend_wait_flag('MTE2_V', 2)
                        with T.SimdVF():
                            mask = S.pset(32)
                            if fused:
                                w = S.vmuls(S.vcvt(S.vld(wb[0, 0], 'UNPK_B16'), 'float32'), weight_scale, mask)
                            else:
                                w = S.vld(wb[0, 0])
                            S.vsts(wf[0, 0], w, mask, 'NORM_B32')
                            S.vsts(wf[1, 0], w, mask, 'NORM_B32')
                        T.ascend_pipe_barrier('PIPE_V')

                        for pre in T.serial(T.min(_SF_PREFETCH, count)):
                            kp = sf_prod % _K_STAGES; sf_prod = sf_prod + 1
                            aiv_load_sf(kp, sid, request, first + pre, end, Table, CacheSF, sf_in, sf_out, sb)

                        for it in T.serial(count):
                            if it + _SF_PREFETCH < count:
                                kp = sf_prod % _K_STAGES; sf_prod = sf_prod + 1
                                aiv_load_sf(kp, sid, request, first + it + _SF_PREFETCH, end, Table, CacheSF, sf_in, sf_out, sb)
                            col = (first + it) * 256
                            slot = pstep % 2; pstep = pstep + 1
                            if q_per_req == 1:
                                vec_step_q1(slot, row, sid, col, l0, dots, wf, result, Y)
                            else:
                                vec_step_q2(slot, row, sid, col, l0, dots, wf, result, Y)
                        T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 3)
                T.ascend_wait_flag('MTE3_V', 3)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
                for s in T.unroll(_K_STAGES):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE2', 12 + s)
    return mqa_decode_membound_kernel


@lru_cache(maxsize=64)
def compiled(grid, q_per_req=1, fused=True, row_bytes=144, qs_row_major=True):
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
    """Lean standalone launch for memory-bound decode (Q in {1, 2})."""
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
    if q_per_req not in (1, 2):
        raise ValueError(f'decode_membound requires q_per_req in (1, 2), got {q_per_req}')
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
