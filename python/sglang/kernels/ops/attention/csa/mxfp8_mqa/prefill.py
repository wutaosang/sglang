"""Unified Paged Prefill kernel (``mqa_prefill_kernel``) for Ascend 950.

Architecture (Ascend 950 white-box optimal):
- 8 Q rows (2 x M256) reside in full 64 KiB L0A across the K sweep (halving MTE2/MTE1 K traffic),
  paired with zigzag core-to-group scheduling for balanced causal load across arbitrary AI core counts.
- M=256 x N=64 (3 chunks = 192 keys/iter), 4-slot L0C ring (256 KiB, unit_flag=0) so MMAD_MX and
  dual_copy(cutM) run back-to-back without M_FIX/FIX_M stalls.
- Strict hardware UB BANK-0 / BANK-1 partitioning:
    * dots = (3, 128, 128) fp32 (row stride = 512 B): p=0 writes/reads cols [0:64] (100% BANK 0),
      p=1 writes/reads cols [64:128] (100% BANK 1) -> zero 1R1W bank conflict between FixPipe and AIV.
    * wf/wb = (4, 64) fp32 bank-interleaved: rows 0,2 reside in BANK 0 (p=0), rows 1,3 in BANK 1 (p=1).
- Coalesced 128-row paged MTE2 load (2-phase cycle across 3 P128 pages, 64-row aligned offsets)
  for direct 132B / 144B compressor cache reads, supporting both BF16 (+ weight_scale) and FP32 weights.
"""
from functools import lru_cache

import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def program(grid, fused=True, row_bytes=144, qs_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if type(fused) is not bool:
        raise ValueError('fused must be a bool')
    if row_bytes not in (132, 144):
        raise ValueError('row_bytes must be 144 (compressor r2.4) or 132')
    tile_n = 192
    nrows = T.dynamic('nrows')
    groups8 = (nrows + 7) // 8
    nwaves = (groups8 + grid - 1) // grid
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'
    qs_shape = (nrows * 64, 2) if qs_row_major else (2, nrows * 64)

    @T.macro
    def load_paged_192(req, it, n, ks, Table, CacheK, CacheSF, b, sb):
        # 192 keys/iter = 2-phase cycle across 3 P128 pages (384 keys), all 64-row aligned.
        base_p = (it // 2) * 3
        if it % 2 == 0:
            p0 = Table[req, base_p]
            n0 = T.min(128, n)
            T.copy(CacheK[p0, 0:n0, :], b[T.floormod(ks, 2), 0:n0, :])
            T.copy(CacheSF[p0, 0:n0, :], sb[T.floormod(ks, 2), 0:n0, :])
            if n > 128:
                p1 = Table[req, base_p + 1]
                n1 = n - 128
                T.copy(CacheK[p1, 0:n1, :], b[T.floormod(ks, 2), 128 : 128 + n1, :])
                T.copy(CacheSF[p1, 0:n1, :], sb[T.floormod(ks, 2), 128 : 128 + n1, :])
        else:
            p1 = Table[req, base_p + 1]
            n0 = T.min(64, n)
            T.copy(CacheK[p1, 64 : 64 + n0, :], b[T.floormod(ks, 2), 0:n0, :])
            T.copy(CacheSF[p1, 64 : 64 + n0, :], sb[T.floormod(ks, 2), 0:n0, :])
            if n > 64:
                p2 = Table[req, base_p + 2]
                n1 = n - 64
                T.copy(CacheK[p2, 0:n1, :], b[T.floormod(ks, 2), 64 : 64 + n1, :])
                T.copy(CacheSF[p2, 0:n1, :], sb[T.floormod(ks, 2), 64 : 64 + n1, :])

    @T.macro
    def consume_bp(n_active, bslot, dots, wf, wb, result):
        # Both dots[..., bslot*64 : bslot*64+64] and wf/wb[bslot], wf/wb[2+bslot]
        # lie strictly in hardware UB BANK[bslot] (100% isolated from FixPipe writing BANK[1-bslot]).
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot * 64
            r00 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r10 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if n_active > 64:
                r01 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                r11 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if n_active > 128:
                r02 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                r12 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w0 = S.vld(wf[bslot, h], 'BRC_B32') if fused else S.vld(wb[bslot, h], 'BRC_B32')
                w1 = S.vld(wf[2 + bslot, h], 'BRC_B32') if fused else S.vld(wb[2 + bslot, h], 'BRC_B32')
                S.vmula(r00, S.vrelu(S.vld(dots[0, h, col_off]), mask), w0, mask)
                S.vmula(r10, S.vrelu(S.vld(dots[0, 64 + h, col_off]), mask), w1, mask)
                if n_active > 64:
                    S.vmula(r01, S.vrelu(S.vld(dots[1, h, col_off]), mask), w0, mask)
                    S.vmula(r11, S.vrelu(S.vld(dots[1, 64 + h, col_off]), mask), w1, mask)
                if n_active > 128:
                    S.vmula(r02, S.vrelu(S.vld(dots[2, h, col_off]), mask), w0, mask)
                    S.vmula(r12, S.vrelu(S.vld(dots[2, 64 + h, col_off]), mask), w1, mask)
            S.vsts(result[bslot, 0, 0], r00, mask, 'NORM_B32')
            S.vsts(result[bslot, 1, 0], r10, mask, 'NORM_B32')
            if n_active > 64:
                S.vsts(result[bslot, 0, 64], r01, mask, 'NORM_B32')
                S.vsts(result[bslot, 1, 64], r11, mask, 'NORM_B32')
            if n_active > 128:
                S.vsts(result[bslot, 0, 128], r02, mask, 'NORM_B32')
                S.vsts(result[bslot, 1, 128], r12, mask, 'NORM_B32')

    @T.macro
    def store_y(row, p, sid, sweep, same, col, v00, v01, v10, v11, result, Y):
        T.ascend_set_flag('V_MTE3', p)
        T.ascend_wait_flag('V_MTE3', p)
        for qr in T.unroll(2):
            wr = row + 4 * p + 2 * sid + qr
            if (wr < nrows) & (same | (4 * p + 2 * sid + qr == sweep)):
                mine = T.if_then_else(
                    p == 0,
                    T.if_then_else(qr == 0, v00, v01),
                    T.if_then_else(qr == 0, v10, v11),
                )
                if col < mine:
                    nw = T.min(tile_n, mine - col)
                    T.copy(result[p, qr, :nw], Y[wr, col : col + nw])
        T.ascend_set_flag('MTE3_V', p)

    @T.macro
    def vec_step(n, row, p, sid, sweep, same, col, v00, v01, v10, v11, dots, wf, wb, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + p)
        T.ascend_wait_flag('MTE3_V', p)
        if n > 128:
            consume_bp(192, p, dots, wf, wb, result)
        elif n > 64:
            consume_bp(128, p, dots, wf, wb, result)
        else:
            consume_bp(64, p, dots, wf, wb, result)
        # Release BANK[p] in dots back to Cube immediately after SimdVF finishes reading.
        T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + p)
        store_y(row, p, sid, sweep, same, col, v00, v01, v10, v11, result, Y)

    npages = T.dynamic('npages')
    nreq, table_width = T.dynamic('nreq'), T.dynamic('table_width')
    table_stride = T.dynamic('table_stride')
    out_width, pitch = T.dynamic('out_width'), T.dynamic('pitch')
    row_u16 = row_bytes // 2

    @T.prim_func
    def mqa_prefill_kernel(
        Q: T.Tensor((nrows * 64, 128), dtype),
        CacheK: T.StridedTensor((npages, 128, 128), (128 * row_bytes, row_bytes, 1), dtype),
        CacheSF: T.StridedTensor((npages, 128, 2), (128 * row_u16, row_u16, 1), 'uint16'),
        QS: T.Tensor(qs_shape, 'uint16'),
        Table: T.StridedTensor((nreq, table_width), (table_stride, 1), 'int32'),
        Requests: T.Tensor((nrows,), 'int32'),
        Visible: T.Tensor((nrows,), 'int32'),
        W: T.Tensor((nrows, 64), wtype),
        Y: T.StridedTensor((nrows, out_width), (pitch, 1), 'float32'),
        weight_scale: T.float32,
    ):
        T.annotate_pass_configs({'tl.enable_auto_schedule': False})
        with T.MixedKernel(grid, sids=2) as (core, sid):
            dots = T.alloc_shared((3, 128, 128), 'float32')
            with T.Cube():
                a = T.alloc_l1((2, 256, 128), dtype); sa = T.alloc_l1((2, 256, 2), 'uint16')
                la = T.alloc_l0a((2, 256, 128), dtype); lsa = T.alloc_l0a_sf(la)
                b = T.alloc_l1((2, 192, 128), dtype); sb = T.alloc_l1((2, 192, 2), 'uint16')
                lb = T.alloc_l0b((2, 3, 64, 128), dtype); lsb = T.alloc_l0b_sf(lb)
                c = T.alloc_l0c((4, 256, 64), 'float32')
                ccur = T.alloc_var('int32', init=0)
                ks_step = T.alloc_var('int32', init=0)
                T.ascend_set_flag('M_MTE1', 2); T.ascend_set_flag('MTE1_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_set_flag('MTE1_MTE2', s); T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_set_flag('FIX_M', s)
                for w_idx in T.serial(nwaves):
                    g = w_idx * grid + T.if_then_else(w_idx % 2 == 0, core, grid - 1 - core)
                    if g < groups8:
                        row = 8 * g
                        r1 = T.min(row + 1, nrows - 1); r2 = T.min(row + 2, nrows - 1); r3 = T.min(row + 3, nrows - 1)
                        r4 = T.min(row + 4, nrows - 1); r5 = T.min(row + 5, nrows - 1); r6 = T.min(row + 6, nrows - 1); r7 = T.min(row + 7, nrows - 1)
                        rq0 = Requests[row]
                        same = (rq0 == Requests[r1]) & (rq0 == Requests[r2]) & (rq0 == Requests[r3]) & (rq0 == Requests[r4]) & (rq0 == Requests[r5]) & (rq0 == Requests[r6]) & (rq0 == Requests[r7])
                        hi_vis = T.max(
                            T.max(T.max(Visible[row], Visible[r1]), T.max(Visible[r2], Visible[r3])),
                            T.max(T.max(Visible[r4], Visible[r5]), T.max(Visible[r6], Visible[r7])),
                        )
                        T.ascend_wait_flag('MTE1_MTE2', 2)
                        for p in T.unroll(2):
                            qr = T.min(row + 4 * p, nrows - 1); m = T.min(4, nrows - qr) * 64
                            T.copy(Q[qr * 64 : qr * 64 + m, :], a[p, :m, :])
                            if qs_row_major:
                                T.copy(QS[qr * 64 : qr * 64 + m, :], sa[p, :m, :])
                            else:
                                T.copy(QS[:, qr * 64 : qr * 64 + m], sa[p, :m, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', 2); T.ascend_wait_flag('MTE2_MTE1', 2)
                        T.ascend_wait_flag('M_MTE1', 2)
                        for p in T.unroll(2):
                            T.copy(a[p, :, :], la[p, :, :]); T.copy(sa[p, :, :], lsa[p, :, :])
                        T.ascend_set_flag('MTE1_MTE2', 2); T.ascend_set_flag('MTE1_M', 2); T.ascend_wait_flag('MTE1_M', 2)
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            req = T.if_then_else(same, rq0, Requests[row + sweep])
                            length = T.if_then_else(same, hi_vis, Visible[row + sweep])
                            for it in T.serial(T.ceildiv(length, tile_n)):
                                ks = ks_step % 2; ks_step = ks_step + 1
                                col = it * tile_n; n = T.min(tile_n, length - col)
                                T.ascend_wait_flag('MTE1_MTE2', ks)
                                load_paged_192(req, it, n, ks, Table, CacheK, CacheSF, b, sb)
                                T.ascend_set_flag('MTE2_MTE1', ks); T.ascend_wait_flag('MTE2_MTE1', ks)
                                T.ascend_wait_flag('M_MTE1', ks)
                                for ch in T.unroll(3):
                                    if ch * 64 < n:
                                        T.copy(
                                            b[T.floormod(ks, 2), ch * 64 : ch * 64 + 64, :],
                                            lb[T.floormod(ks, 2), ch, :, :],
                                        )
                                        T.copy(
                                            sb[T.floormod(ks, 2), ch * 64 : ch * 64 + 64, :],
                                            lsb[T.floormod(ks, 2), ch, :, :],
                                        )
                                T.ascend_set_flag('MTE1_MTE2', ks); T.ascend_set_flag('MTE1_M', ks); T.ascend_wait_flag('MTE1_M', ks)
                                for p in T.unroll(2):
                                    if (row + 4 * p < nrows) & (same | (p == sweep // 4)):
                                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + p)
                                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + p)
                                        for ch in T.unroll(3):
                                            if ch * 64 < n:
                                                u = T.max(0, T.min(3, ccur))
                                                T.ascend_wait_flag('FIX_M', u)
                                                T.gemm_blockscaled(
                                                    la[p, :, :], lb[T.floormod(ks, 2), ch, :, :], c[T.floormod(u, 4), :, :],
                                                    lsa[p, :, :], lsb[T.floormod(ks, 2), ch, :, :],
                                                    transpose_B=True, clear_accum=True,
                                                )
                                                T.ascend_set_flag('M_FIX', u); T.ascend_wait_flag('M_FIX', u)
                                                T.dual_copy(c[T.floormod(u, 4), :, :], dots[ch, :, p * 64 : p * 64 + 64])
                                                T.ascend_set_flag('FIX_M', u)
                                                ccur = T.if_then_else(ccur == 3, 0, ccur + 1)
                                        T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + p)
                                        T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + p)
                                T.ascend_set_flag('M_MTE1', ks)
                        T.ascend_set_flag('M_MTE1', 2)
                T.ascend_wait_flag('M_MTE1', 2); T.ascend_wait_flag('MTE1_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE1_MTE2', s); T.ascend_wait_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_wait_flag('FIX_M', s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + s); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + s)
            with T.Vector():
                # Bank-interleaved (4,64): rows 0,2 -> BANK 0 (p=0); rows 1,3 -> BANK 1 (p=1).
                wb = T.alloc_shared((4, 64), wtype)
                wf = T.alloc_shared((4, 64), 'float32')
                result = T.alloc_shared((2, 2, tile_n), 'float32')
                T.ascend_set_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + s); T.ascend_set_flag('MTE3_V', s)
                for w_idx in T.serial(nwaves):
                    g = w_idx * grid + T.if_then_else(w_idx % 2 == 0, core, grid - 1 - core)
                    if g < groups8:
                        row = 8 * g
                        r1 = T.min(row + 1, nrows - 1); r2 = T.min(row + 2, nrows - 1); r3 = T.min(row + 3, nrows - 1)
                        r4 = T.min(row + 4, nrows - 1); r5 = T.min(row + 5, nrows - 1); r6 = T.min(row + 6, nrows - 1); r7 = T.min(row + 7, nrows - 1)
                        rq0 = Requests[row]
                        same = (rq0 == Requests[r1]) & (rq0 == Requests[r2]) & (rq0 == Requests[r3]) & (rq0 == Requests[r4]) & (rq0 == Requests[r5]) & (rq0 == Requests[r6]) & (rq0 == Requests[r7])
                        hi_vis = T.max(
                            T.max(T.max(Visible[row], Visible[r1]), T.max(Visible[r2], Visible[r3])),
                            T.max(T.max(Visible[r4], Visible[r5]), T.max(Visible[r6], Visible[r7])),
                        )
                        v00 = Visible[T.min(row + 2 * sid + 0, nrows - 1)]
                        v01 = Visible[T.min(row + 2 * sid + 1, nrows - 1)]
                        v10 = Visible[T.min(row + 4 + 2 * sid + 0, nrows - 1)]
                        v11 = Visible[T.min(row + 4 + 2 * sid + 1, nrows - 1)]
                        T.ascend_wait_flag('V_MTE2', 2)
                        for p in T.unroll(2):
                            for qr in T.unroll(2):
                                T.copy(W[T.min(row + 4 * p + 2 * sid + qr, nrows - 1), :], wb[2 * qr + p, :])
                        T.ascend_set_flag('MTE2_V', 2); T.ascend_wait_flag('MTE2_V', 2)
                        if fused:
                            with T.SimdVF():
                                mask = S.pset(32)
                                for idx in T.unroll(4):
                                    w = S.vcvt(S.vld(wb[idx, 0], 'UNPK_B16'), 'float32')
                                    S.vsts(wf[idx, 0], S.vmuls(w, weight_scale, mask), mask, 'NORM_B32')
                            T.ascend_pipe_barrier('PIPE_V')
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            length = T.if_then_else(same, hi_vis, Visible[row + sweep])
                            for it in T.serial(T.ceildiv(length, tile_n)):
                                col = it * tile_n; n = T.min(tile_n, length - col)
                                for p in T.unroll(2):
                                    if (row + 4 * p < nrows) & (same | (p == sweep // 4)):
                                        vec_step(n, row, p, sid, sweep, same, col, v00, v01, v10, v11, dots, wf, wb, result, Y)
                        T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
    return mqa_prefill_kernel


@lru_cache(maxsize=32)
def compiled(grid, fused=True, row_bytes=144, qs_row_major=True):
    """Compile one dynamic paged prefill kernel per (grid, fused, row_bytes, qs_row_major)."""
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            program(grid, fused, row_bytes, qs_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )
