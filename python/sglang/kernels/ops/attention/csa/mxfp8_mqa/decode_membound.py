"""Memory-Bound Paged Decode kernel (``mqa_decode_membound_kernel``) for Q in {1, 2} on Ascend 950.

Architecture (Ascend 950 v8 BW-4 white-box memory-bound optimal, TileLang 0.1.16+):
- Targets memory-bound decode query counts ``q_per_req in (1, 2)`` directly reading
  compressor P128 rows ``[pages, 128, 1, 144|132]`` uint8 without gather or workspace.
- Visible-aware Flat 1D persistent tile scheduler: scans device ``Visible`` in scalar registers
  at kernel entry to compute ``total_active = sum(min(tiles, ceildiv(end_r, 256)))`` and evenly
  partitions ONLY non-empty tiles across all ``grid`` AI cores (max imbalance <= 1 active tile).
  100% ACLGraph-compatible (zero D2H sync) and immune to oversized static ``width``,
  ``visible == 0`` pad requests, and heterogeneous request lengths.
- BW-4 AIC fused ``ND2NZ`` + ``l12ub`` + zero-``vgather2`` ``vdintlv`` SF pipeline:
    * ``AIC MTE2`` reads BOTH ``CacheK`` (128B) and ``CacheSF`` (4B, plus optional 12B pad)
      in ONE contiguous ``ND2NZ`` load into a deep 7-stage L1 ring
      ``b_ext = (7, 2, 128, 192)`` (``_B_STAGES = 7, _K_PREFETCH = 6``, 336 KiB L1).
      ``CacheSF`` lands deterministically in C0-group 4 (``b_ext[slot, half, 0, 128]``,
      byte offset 16384, stride 32B per row).
    * ``AIC PIPE_MTE1`` pushes only C0-group 4 (4 KiB/page) directly from L1 to each AIV's
      4-slot UB ring ``sf_c0 = (4, 128, 8) uint32`` via ``asc_copy_l12ub`` (``_SF_PREFETCH = 3``),
      eliminating ALL ``AIV MTE2`` HBM/L2 cache-line reads (``vmte2 ~ 0.9 us`` vs ``255 us``
      in BW-1) and cutting L2-to-core bus contention in half.
    * Each AIV extracts all 128 ``uint32`` scale factors with ZERO ``vgather2`` UB-subbank
      stalls using continuous ``8x S.vld2(DINTLV_B32) + 6x S.vdintlv``, packs 512B ``kSF``
      via ``S.vld2(DINTLV_B16) + 2x S.vsstb``, and pushes to L1 ``sb = (4, 256, 2)`` via
      ``T.ascend_nd2nz_post_copy`` (keyword API).
- ``Y`` writeback uses ``l2_cache_ctrl='NOTALLOC_PW'`` to avoid L2 write-allocate pollution
  of streaming ``CacheK`` reads.
- Native BF16 (+ ``weight_scale``) AND effective FP32 weights (``fused=True/False``), plus
  both row-major ``(rows*64, 2)`` and planar ``(2, rows*64)`` Q scale layouts.
- Exact per-Q dual-AIV split with zero wasted Cube FLOPs and strict UB BANK 0/1 isolation:
    * ``Q = 1`` (M=64): ``2 x N128`` L0B, 4-slot L0C ``(4,64,128)``, N-split FixPipe
      (``dual_dst_ctl=2``) into ``dots=(2,64,128)``, 2x256B contiguous MTE3 writes per AIV.
    * ``Q = 2`` (M=128): ``4 x N64`` L0B, 4-slot L0C ``(4,128,64)``, M-split FixPipe
      (``dual_copy``) into ``dots=(2,128,128)``, 1x1KiB contiguous MTE3 write per AIV.
"""
from functools import lru_cache

import torch
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.language.builtin import access_ptr

MEMBOUND_MIN_Q = 1
MEMBOUND_MAX_Q = 2
_B_STAGES = 7
_K_PREFETCH = 6
_SB_STAGES = 4
_SF_PREFETCH = 3
_Q_FLAG = 7
_VSSTB_STRIDE_64B = 2 << 16  # block_stride = 2 x 32B = 64B, repeat_stride = 0


def _l12ub(dst_elem, src_elem, sid_val, nburst, burst_len, src_gap, dst_gap):
    """Cube PIPE_MTE1 push from L1 (cbuf) -> AIV[sid_val] UB."""
    dst_ptr = access_ptr(dst_elem, 'w')
    src_ptr = access_ptr(src_elem, 'r')
    return T.call_extern(
        'void',
        'asc_copy_l12ub',
        dst_ptr,
        src_ptr,
        T.int32(sid_val),
        T.uint16(nburst),
        T.uint16(burst_len),
        T.uint16(src_gap),
        T.uint16(dst_gap),
    )


def _sf_ready_flag(slot_4):
    # Disjoint from dots flags (0, 1, 4, 5) and sb flags (8..15): uses {2, 3, 6, 7}.
    return T.if_then_else(slot_4 < 2, 2 + slot_4, 4 + slot_4)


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
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'
    qs_shape = (nrows * 64, 2) if qs_row_major else (2, nrows * 64)
    q_m = q_per_req * 64

    @T.macro
    def load_page_fused(slot_b, request, tile_idx, end, Table, CacheFull, b_ext):
        logical = 2 * tile_idx
        T.ascend_wait_flag('MTE1_MTE2', slot_b)
        for half in T.unroll(2):
            if (logical + half) * 128 < end:
                page = Table[request, logical + half]
                T.copy(
                    CacheFull[page, :, :],
                    b_ext[T.floormod(slot_b, _B_STAGES), half, :, :row_bytes],
                )
        T.ascend_set_flag('MTE2_MTE1', slot_b)

    @T.macro
    def push_sf_l12ub(slot_b, slot_4, tile_idx, end, b_ext, sf_c0):
        logical = 2 * tile_idx
        T.ascend_wait_flag('MTE2_MTE1', slot_b)
        if logical * 128 < end:
            T.evaluate(
                _l12ub(
                    sf_c0[T.floormod(slot_4, _SB_STAGES), 0, 0],
                    b_ext[T.floormod(slot_b, _B_STAGES), 0, 0, 128],
                    0, 1, 128, 0, 0,
                )
            )
        if (logical + 1) * 128 < end:
            T.evaluate(
                _l12ub(
                    sf_c0[T.floormod(slot_4, _SB_STAGES), 0, 0],
                    b_ext[T.floormod(slot_b, _B_STAGES), 1, 0, 128],
                    1, 1, 128, 0, 0,
                )
            )
        fid = _sf_ready_flag(slot_4)
        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', fid)
        T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 16 + fid)

    @T.macro
    def aiv_pack_sf(slot_4, sid, tile_idx, end, sf_c0, sf_in, sf_in_u32, sf_out, sb):
        logical = 2 * tile_idx + sid
        fid = _sf_ready_flag(slot_4)
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', fid)
        if logical * 128 < end:
            ks = T.floormod(slot_4, 2)
            T.ascend_wait_flag('MTE3_V', 4 + ks)
            with T.SimdVF():
                m32 = S.pset(32)
                a0, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 0, 0], dist='DINTLV_B32')
                a1, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 16, 0], dist='DINTLV_B32')
                a2, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 32, 0], dist='DINTLV_B32')
                a3, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 48, 0], dist='DINTLV_B32')
                a4, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 64, 0], dist='DINTLV_B32')
                a5, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 80, 0], dist='DINTLV_B32')
                a6, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 96, 0], dist='DINTLV_B32')
                a7, _ = S.vld2(sf_c0[T.floormod(slot_4, _SB_STAGES), 112, 0], dist='DINTLV_B32')
                b0, _ = S.vdintlv(a0, a1)
                b1, _ = S.vdintlv(a2, a3)
                b2, _ = S.vdintlv(a4, a5)
                b3, _ = S.vdintlv(a6, a7)
                c0, _ = S.vdintlv(b0, b1)
                c1, _ = S.vdintlv(b2, b3)
                S.vsts(sf_in_u32[0], c0, m32, 'NORM_B32')
                S.vsts(sf_in_u32[64], c1, m32, 'NORM_B32')
            T.ascend_pipe_barrier('PIPE_V')
            with T.SimdVF():
                m16 = S.pset(16)
                v_even, v_odd = S.vld2(sf_in[0, 0], dist='DINTLV_B16')
                S.vsstb(v_even, sf_out[T.floormod(ks, 2), 0, 0, 0], _VSSTB_STRIDE_64B, m16)
                S.vsstb(v_odd, sf_out[T.floormod(ks, 2), 0, 1, 0], _VSSTB_STRIDE_64B, m16)
            T.ascend_set_flag('V_MTE3', 4 + ks)
            T.ascend_wait_flag('V_MTE3', 4 + ks)
            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 12 + slot_4)
            T.ascend_nd2nz_post_copy(
                sb[T.floormod(slot_4, _SB_STAGES), sid * 128, 0],
                sf_out[T.floormod(ks, 2), 0, 0, 0],
                16,
                16,
                src_pitch=16,
                dst_pitch=16,
                dtype='float16',
            )
            T.ascend_set_flag('MTE3_V', 4 + ks)
            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + slot_4)
        else:
            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 12 + slot_4)
            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 8 + slot_4)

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
            T.copy(
                result[T.floormod(slot, 2), 0:n0],
                Y[row, c0 : c0 + n0],
                l2_cache_ctrl='NOTALLOC_PW',
            )
            c1 = col + 128 + 64 * sid
            if c1 < l0:
                n1 = T.min(64, l0 - c1)
                T.copy(
                    result[T.floormod(slot, 2), 64 : 64 + n1],
                    Y[row, c1 : c1 + n1],
                    l2_cache_ctrl='NOTALLOC_PW',
                )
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
            T.copy(
                result[T.floormod(slot, 2), 0:n0],
                Y[row + sid, col : col + n0],
                l2_cache_ctrl='NOTALLOC_PW',
            )
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

    @T.prim_func
    def mqa_decode_membound_kernel(
        Q: T.Tensor((nrows * 64, 128), dtype),
        CacheFull: T.Tensor((npages, 128, row_bytes), dtype),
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
            # 4-slot UB ring receiving C0-group 4 (128 x 32B) from AIC PIPE_MTE1 l12ub
            sf_c0 = T.alloc_shared((_SB_STAGES, 128, 8), 'uint32')
            # L1 kSF ring written by 2xAIV (ub2l1) and read by AIC MTE1
            sb = T.alloc_l1((_SB_STAGES, 256, 2), 'uint16')
            with T.Cube():
                a = T.alloc_l1((q_m, 128), dtype)
                sa = T.alloc_l1((q_m, 2), 'uint16')
                la = T.alloc_l0a((q_m, 128), dtype)
                lsa = T.alloc_l0a_sf(la)
                # Width 192 = 3 x 64 satisfies MX FP8 K-tail alignment; C0-group 4 at col 128 holds SF
                b_ext = T.alloc_l1((_B_STAGES, 2, 128, 192), dtype)
                if q_per_req == 1:
                    lb = T.alloc_l0b((2, 2, 128, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((4, 64, 128), 'float32')
                else:
                    lb = T.alloc_l0b((2, 4, 64, 128), dtype)
                    lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((4, 128, 64), 'float32')

                b_prod = T.alloc_var('int32', init=0)
                b_sf = T.alloc_var('int32', init=0)
                sb_sf = T.alloc_var('int32', init=0)
                b_cons = T.alloc_var('int32', init=0)
                sb_cons = T.alloc_var('int32', init=0)
                l0b_step = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)

                for r_scan in T.serial(reqs):
                    row_s = r_scan * q_per_req
                    end_s = Visible[row_s] if q_per_req == 1 else T.max(Visible[row_s], Visible[row_s + 1])
                    total_active = total_active + T.min(tiles, T.ceildiv(T.max(0, end_s), 256))
                t_start = T.truncdiv(core * total_active, grid)
                t_end = T.truncdiv((core + 1) * total_active, grid)

                T.ascend_set_flag('MTE1_MTE2', _Q_FLAG)
                T.ascend_set_flag('M_MTE1', _Q_FLAG)
                for s in T.unroll(_B_STAGES):
                    T.ascend_set_flag('MTE1_MTE2', s)
                for s in T.unroll(_SB_STAGES):
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + s)
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + s)
                for s in T.unroll(2):
                    T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_set_flag('FIX_M', s)

                for r_idx in T.serial(reqs):
                    row = r_idx * q_per_req
                    if q_per_req == 1:
                        end = Visible[row]
                    else:
                        end = T.max(Visible[row], Visible[row + 1])
                    rt = T.min(tiles, T.ceildiv(T.max(0, end), 256))
                    first = T.max(0, t_start - prefix)
                    stop = T.min(rt, t_end - prefix)
                    prefix = prefix + rt
                    count = stop - first
                    if count > 0:
                        request = Requests[row]
                        T.ascend_wait_flag('MTE1_MTE2', _Q_FLAG)
                        qoff = row * 64
                        T.copy(Q[qoff : qoff + q_m, :], a[:, :])
                        if qs_row_major:
                            T.copy(QS[qoff : qoff + q_m, :], sa[:, :])
                        else:
                            T.copy(QS[:, qoff : qoff + q_m], sa[:, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', _Q_FLAG)
                        T.ascend_wait_flag('MTE2_MTE1', _Q_FLAG)
                        T.ascend_wait_flag('M_MTE1', _Q_FLAG)
                        T.copy(a[:, :], la[:, :])
                        T.copy(sa[:, :], lsa[:, :])
                        T.ascend_set_flag('MTE1_MTE2', _Q_FLAG)
                        T.ascend_set_flag('MTE1_M', _Q_FLAG)
                        T.ascend_wait_flag('MTE1_M', _Q_FLAG)

                        for pre in T.serial(T.min(_K_PREFETCH, count)):
                            bp = T.floormod(b_prod, _B_STAGES); b_prod = b_prod + 1
                            load_page_fused(bp, request, first + pre, end, Table, CacheFull, b_ext)
                        for pre in T.serial(T.min(_SF_PREFETCH, count)):
                            bs = T.floormod(b_sf, _B_STAGES); b_sf = b_sf + 1
                            s4 = T.floormod(sb_sf, _SB_STAGES); sb_sf = sb_sf + 1
                            push_sf_l12ub(bs, s4, first + pre, end, b_ext, sf_c0)

                        for it in T.serial(count):
                            bc = T.floormod(b_cons, _B_STAGES); b_cons = b_cons + 1
                            sc = T.floormod(sb_cons, _SB_STAGES); sb_cons = sb_cons + 1
                            ks = T.floormod(l0b_step, 2); l0b_step = l0b_step + 1
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 8 + sc)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 24 + sc)
                            T.ascend_wait_flag('M_MTE1', ks)
                            if q_per_req == 1:
                                for half in T.unroll(2):
                                    T.copy(
                                        b_ext[T.floormod(bc, _B_STAGES), half, :, :128],
                                        lb[T.floormod(ks, 2), half, :, :],
                                    )
                                    T.copy(
                                        sb[T.floormod(sc, _SB_STAGES), half * 128 : half * 128 + 128, :],
                                        lsb[T.floormod(ks, 2), half, :, :],
                                    )
                            else:
                                for ch in T.unroll(4):
                                    T.copy(
                                        b_ext[
                                            T.floormod(bc, _B_STAGES),
                                            ch // 2,
                                            (ch % 2) * 64 : (ch % 2) * 64 + 64,
                                            :128,
                                        ],
                                        lb[T.floormod(ks, 2), ch, :, :],
                                    )
                                    T.copy(
                                        sb[T.floormod(sc, _SB_STAGES), ch * 64 : ch * 64 + 64, :],
                                        lsb[T.floormod(ks, 2), ch, :, :],
                                    )
                            T.ascend_set_flag('MTE1_MTE2', bc)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 12 + sc)
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 28 + sc)
                            T.ascend_set_flag('MTE1_M', ks)
                            T.ascend_wait_flag('MTE1_M', ks)

                            if it + _K_PREFETCH < count:
                                bp = T.floormod(b_prod, _B_STAGES); b_prod = b_prod + 1
                                load_page_fused(bp, request, first + it + _K_PREFETCH, end, Table, CacheFull, b_ext)
                            if it + _SF_PREFETCH < count:
                                bs = T.floormod(b_sf, _B_STAGES); b_sf = b_sf + 1
                                s4 = T.floormod(sb_sf, _SB_STAGES); sb_sf = sb_sf + 1
                                push_sf_l12ub(bs, s4, first + it + _SF_PREFETCH, end, b_ext, sf_c0)

                            slot = T.floormod(pstep, 2); pstep = pstep + 1
                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                            if q_per_req == 1:
                                for half in T.unroll(2):
                                    u = ks * 2 + half
                                    T.ascend_wait_flag('FIX_M', u)
                                    T.gemm_blockscaled(
                                        la[:, :],
                                        lb[T.floormod(ks, 2), half, :, :],
                                        c[T.floormod(ks, 2) * 2 + half, :, :],
                                        lsa[:, :],
                                        lsb[T.floormod(ks, 2), half, :, :],
                                        transpose_B=True,
                                        clear_accum=True,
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
                                        la[:, :],
                                        lb[T.floormod(ks, 2), ch, :, :],
                                        c[ch, :, :],
                                        lsa[:, :],
                                        lsb[T.floormod(ks, 2), ch, :, :],
                                        transpose_B=True,
                                        clear_accum=True,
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
                        T.ascend_set_flag('M_MTE1', _Q_FLAG)

                T.ascend_wait_flag('M_MTE1', _Q_FLAG)
                T.ascend_wait_flag('MTE1_MTE2', _Q_FLAG)
                for s in T.unroll(_B_STAGES):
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
                sf_in_u32 = T.view(sf_in, shape=(128,), dtype='uint32')
                sf_out = T.alloc_shared((2, 8, 2, 16), 'uint16')
                sf_prod = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)
                for r_scan in T.serial(reqs):
                    row_s = r_scan * q_per_req
                    end_s = Visible[row_s] if q_per_req == 1 else T.max(Visible[row_s], Visible[row_s + 1])
                    total_active = total_active + T.min(tiles, T.ceildiv(T.max(0, end_s), 256))
                t_start = T.truncdiv(core * total_active, grid)
                t_end = T.truncdiv((core + 1) * total_active, grid)
                T.ascend_set_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + s)
                    T.ascend_set_flag('MTE3_V', s)
                    T.ascend_set_flag('MTE3_V', 4 + s)
                for r_idx in T.serial(reqs):
                    row = r_idx * q_per_req
                    if q_per_req == 1:
                        end = Visible[row]
                        l0 = end
                    else:
                        end = T.max(Visible[row], Visible[row + 1])
                        l0 = Visible[row + sid]
                    rt = T.min(tiles, T.ceildiv(T.max(0, end), 256))
                    first = T.max(0, t_start - prefix)
                    stop = T.min(rt, t_end - prefix)
                    prefix = prefix + rt
                    count = stop - first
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
                            s4 = T.floormod(sf_prod, _SB_STAGES); sf_prod = sf_prod + 1
                            aiv_pack_sf(s4, sid, first + pre, end, sf_c0, sf_in, sf_in_u32, sf_out, sb)

                        for it in T.serial(count):
                            if it + _SF_PREFETCH < count:
                                s4 = T.floormod(sf_prod, _SB_STAGES); sf_prod = sf_prod + 1
                                aiv_pack_sf(s4, sid, first + it + _SF_PREFETCH, end, sf_c0, sf_in, sf_in_u32, sf_out, sb)
                            col = (first + it) * 256
                            slot = T.floormod(pstep, 2); pstep = pstep + 1
                            if q_per_req == 1:
                                vec_step_q1(slot, row, sid, col, l0, dots, wf, result, Y)
                            else:
                                vec_step_q2(slot, row, sid, col, l0, dots, wf, result, Y)
                        T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
                    T.ascend_wait_flag('MTE3_V', 4 + s)
                for s in T.unroll(_SB_STAGES):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 12 + s)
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
    cache_full = cache.view(torch.float8_e4m3fn).view(npages, 128, row_bytes)
    tiles = (width + 255) >> 8
    compiled(grid, q_per_req, fused, row_bytes, qs_row_major)(
        q, cache_full, qs, table, requests, visible, weights, out,
        factor, tiles,
    )
    return out
