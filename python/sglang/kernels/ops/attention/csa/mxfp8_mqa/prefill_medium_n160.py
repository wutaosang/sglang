"""Unified Prefill kernel: 8-Q L0A K-reuse, double-buffered L1 K, 3-slot M128xN160 L0C ring, and zigzag scheduling.

Two independent N160 MX/FIX issues per query pair (3-slot L0C ring, 240 KiB); 8 Q rows (4 x M128)
reside in the full 64 KiB L0A across the K sweep (halving GM->L1 MTE2 and L1->L0B MTE1 traffic),
paired with zigzag core-to-group assignment for balanced causal work across arbitrary AI core counts.

Supports both contiguous K/KS and direct P128 paged compressor cache (144B/132B rows,
2-phase 32B-aligned cross-page MTE2 load), plus native row-major [N, 2] or planar [2, N] scales.
"""
from functools import lru_cache

import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def _build_program(grid, fused, *, paged=False, row_bytes=144, qs_row_major=True, ks_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if paged and row_bytes not in (132, 144):
        raise ValueError('row_bytes must be 144 (compressor r2.4) or 132')
    nrows = T.dynamic('nrows')
    groups8 = (nrows + 7) // 8
    nwaves = (groups8 + grid - 1) // grid
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'
    qs_shape = (nrows * 64, 2) if qs_row_major else (2, nrows * 64)

    @T.macro
    def pack_k(n, b, sb, lb, lsb, ks, h):
        T.copy(b[ks, h, :n, :], lb[h, :n, :])
        T.copy(sb[ks, h, :n, :], lsb[h, :n, :])

    @T.macro
    def pack_dispatch(rem, b, sb, lb, lsb, ks, h):
        if rem > 128: pack_k(160, b, sb, lb, lsb, ks, h)
        elif rem > 96: pack_k(128, b, sb, lb, lsb, ks, h)
        elif rem > 64: pack_k(96, b, sb, lb, lsb, ks, h)
        elif rem > 32: pack_k(64, b, sb, lb, lsb, ks, h)
        else: pack_k(32, b, sb, lb, lsb, ks, h)

    @T.macro
    def issue(n, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots):
        u = T.max(0, T.min(2, cursor))
        T.ascend_wait_flag('FIX_M', u)
        T.gemm_blockscaled(
            la[p_global, :, :],
            lb[half, :n, :],
            c[u, :, :n],
            lsa[p_global, :, :],
            lsb[half, :, :],
            transpose_B=True,
            clear_accum=True,
        )
        T.ascend_set_flag('M_FIX', u)
        T.ascend_wait_flag('M_FIX', u)
        if half == 0:
            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 6 + p_local)
            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 22 + p_local)
        T.dual_copy(c[u, :, :n], dots[p_local, :, half * 160 : half * 160 + n])
        T.ascend_set_flag('FIX_M', u)
        if final:
            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 4 + p_local)
            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 20 + p_local)

    @T.macro
    def issue_dispatch(rem, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots):
        if rem > 128: issue(160, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots)
        elif rem > 96: issue(128, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots)
        elif rem > 64: issue(96, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots)
        elif rem > 32: issue(64, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots)
        else: issue(32, half, p_local, p_global, final, cursor, la, lb, c, lsa, lsb, dots)

    @T.macro
    def consume(width, p_local, p_global, dots, wf, wb, result):
        with T.SimdVF():
            mask = S.pset(32)
            if width % 64 == 32:
                i = T.reinterpret('uint32x64', S.vci(0, 'int32'))
                idx = S.vshls(S.vand(i, S.vdup(T.uint32(3), 'uint32', mask), mask), 5, mask)
            if width > 0:
                r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if width > 64:
                r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if width > 128:
                r2 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if width > 192:
                r3 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            if width > 256:
                r4 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w = S.vld(wf[p_global, h], 'BRC_B32') if fused else S.vld(wb[p_global, h], 'BRC_B32')
                if width > 0:
                    if width == 32:
                        S.vmula(r0, S.vrelu(S.vgatherb(dots[p_local, h, 0], idx, mask), mask), w, mask)
                    else:
                        S.vmula(r0, S.vrelu(S.vld(dots[p_local, h, 0]), mask), w, mask)
                if width > 64:
                    if width == 96:
                        S.vmula(r1, S.vrelu(S.vgatherb(dots[p_local, h, 64], idx, mask), mask), w, mask)
                    else:
                        S.vmula(r1, S.vrelu(S.vld(dots[p_local, h, 64]), mask), w, mask)
                if width > 128:
                    if width == 160:
                        S.vmula(r2, S.vrelu(S.vgatherb(dots[p_local, h, 128], idx, mask), mask), w, mask)
                    else:
                        S.vmula(r2, S.vrelu(S.vld(dots[p_local, h, 128]), mask), w, mask)
                if width > 192:
                    if width == 224:
                        S.vmula(r3, S.vrelu(S.vgatherb(dots[p_local, h, 192], idx, mask), mask), w, mask)
                    else:
                        S.vmula(r3, S.vrelu(S.vld(dots[p_local, h, 192]), mask), w, mask)
                if width > 256:
                    if width == 288:
                        S.vmula(r4, S.vrelu(S.vgatherb(dots[p_local, h, 256], idx, mask), mask), w, mask)
                    else:
                        S.vmula(r4, S.vrelu(S.vld(dots[p_local, h, 256]), mask), w, mask)
            if width > 0:
                S.vsts(result[p_local, 0], r0, mask, 'NORM_B32')
            if width > 64:
                S.vsts(result[p_local, 64], r1, mask, 'NORM_B32')
            if width > 128:
                S.vsts(result[p_local, 128], r2, mask, 'NORM_B32')
            if width > 192:
                S.vsts(result[p_local, 192], r3, mask, 'NORM_B32')
            if width > 256:
                S.vsts(result[p_local, 256], r4, mask, 'NORM_B32')

    @T.macro
    def vf_dispatch(rem, p_local, p_global, dots, wf, wb, result):
        if rem > 288: consume(320, p_local, p_global, dots, wf, wb, result)
        elif rem > 256: consume(288, p_local, p_global, dots, wf, wb, result)
        elif rem > 224: consume(256, p_local, p_global, dots, wf, wb, result)
        elif rem > 192: consume(224, p_local, p_global, dots, wf, wb, result)
        elif rem > 160: consume(192, p_local, p_global, dots, wf, wb, result)
        elif rem > 128: consume(160, p_local, p_global, dots, wf, wb, result)
        elif rem > 96: consume(128, p_local, p_global, dots, wf, wb, result)
        elif rem > 64: consume(96, p_local, p_global, dots, wf, wb, result)
        elif rem > 32: consume(64, p_local, p_global, dots, wf, wb, result)
        else: consume(32, p_local, p_global, dots, wf, wb, result)

    if not paged:
        nkeys, pitch = T.dynamic('nkeys'), T.dynamic('pitch')
        ks_shape = (nkeys, 2) if ks_row_major else (2, nkeys)

        @T.prim_func
        def mqa_prefill_medium_d3_n160(
            Q: T.Tensor((nrows * 64, 128), dtype),
            K: T.Tensor((nkeys, 128), dtype),
            QS: T.Tensor(qs_shape, 'uint16'),
            KS: T.Tensor(ks_shape, 'uint16'),
            W: T.Tensor((nrows, 64), wtype),
            Starts: T.Tensor((nrows,), 'int32'),
            Ends: T.Tensor((nrows,), 'int32'),
            Y: T.Tensor((nrows, pitch), 'float32'),
            weight_scale: T.float32,
        ):
            with T.MixedKernel(grid, sids=2) as (core, sid):
                dots = T.alloc_shared((2, 64, 320), 'float32')
                with T.Cube():
                    a = T.alloc_l1((4, 128, 128), dtype); sa = T.alloc_l1((4, 128, 2), 'uint16')
                    la = T.alloc_l0a((4, 128, 128), dtype); lsa = T.alloc_l0a_sf(la)
                    b = T.alloc_l1((2, 2, 160, 128), dtype); sb = T.alloc_l1((2, 2, 160, 2), 'uint16')
                    lb = T.alloc_l0b((2, 160, 128), dtype); lsb = T.alloc_l0b_sf(lb)
                    c = T.alloc_l0c((3, 128, 160), 'float32'); cursor = T.alloc_var('int32', init=0)
                    T.ascend_set_flag('M_MTE1', 2); T.ascend_set_flag('MTE1_MTE2', 2)
                    for s in T.unroll(2):
                        T.ascend_set_flag('MTE1_MTE2', s); T.ascend_set_flag('M_MTE1', s)
                    for s in T.unroll(3):
                        T.ascend_set_flag('FIX_M', s)
                    for w_idx in T.serial(nwaves):
                        g = w_idx * grid + T.if_then_else(w_idx % 2 == 0, core, grid - 1 - core)
                        if g < groups8:
                            row = 8 * g
                            r1 = T.min(row + 1, nrows - 1); r2 = T.min(row + 2, nrows - 1); r3 = T.min(row + 3, nrows - 1)
                            r4 = T.min(row + 4, nrows - 1); r5 = T.min(row + 5, nrows - 1); r6 = T.min(row + 6, nrows - 1); r7 = T.min(row + 7, nrows - 1)
                            b0 = Starts[row]
                            same = (b0 == Starts[r1]) & (b0 == Starts[r2]) & (b0 == Starts[r3]) & (b0 == Starts[r4]) & (b0 == Starts[r5]) & (b0 == Starts[r6]) & (b0 == Starts[r7])
                            hi = T.max(
                                T.max(T.max(Ends[row], Ends[r1]), T.max(Ends[r2], Ends[r3])),
                                T.max(T.max(Ends[r4], Ends[r5]), T.max(Ends[r6], Ends[r7])),
                            )
                            T.ascend_wait_flag('MTE1_MTE2', 2)
                            for p in T.unroll(4):
                                qr = T.min(row + 2 * p, nrows - 1); m = T.min(2, nrows - qr) * 64
                                T.copy(Q[qr * 64 : qr * 64 + m, :], a[p, :m, :])
                                if qs_row_major:
                                    T.copy(QS[qr * 64 : qr * 64 + m, :], sa[p, :m, :])
                                else:
                                    T.copy(QS[:, qr * 64 : qr * 64 + m], sa[p, :m, :], transpose=True)
                            T.ascend_set_flag('MTE2_MTE1', 2); T.ascend_wait_flag('MTE2_MTE1', 2)
                            T.ascend_wait_flag('M_MTE1', 2)
                            for p in T.unroll(4):
                                T.copy(a[p, :, :], la[p, :, :]); T.copy(sa[p, :, :], lsa[p, :, :])
                            T.ascend_set_flag('MTE1_MTE2', 2); T.ascend_set_flag('MTE1_M', 2); T.ascend_wait_flag('MTE1_M', 2)
                            for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                                begin = T.if_then_else(same, b0, Starts[row + sweep])
                                end = T.if_then_else(same, hi, Ends[row + sweep])
                                length = end - begin
                                for it in T.serial(T.ceildiv(length, 320)):
                                    ks = it % 2; col = it * 320; n = T.min(320, length - col)
                                    T.ascend_wait_flag('MTE1_MTE2', ks)
                                    for half in T.unroll(2):
                                        if half * 160 < n:
                                            off = begin + col + half * 160; nh = T.min(160, n - half * 160)
                                            T.copy(K[off : off + nh, :], b[ks, half, :nh, :])
                                            if ks_row_major:
                                                T.copy(KS[off : off + nh, :], sb[ks, half, :nh, :])
                                            else:
                                                T.copy(KS[:, off : off + nh], sb[ks, half, :nh, :], transpose=True)
                                    T.ascend_set_flag('MTE2_MTE1', ks); T.ascend_wait_flag('MTE2_MTE1', ks)
                                    for half in T.unroll(2):
                                        if half * 160 < n:
                                            T.ascend_wait_flag('M_MTE1', half)
                                            pack_dispatch(n - half * 160, b, sb, lb, lsb, ks, half)
                                            T.ascend_set_flag('MTE1_M', half)
                                    T.ascend_set_flag('MTE1_MTE2', ks)
                                    for half in T.unroll(2):
                                        if half * 160 < n:
                                            T.ascend_wait_flag('MTE1_M', half)
                                    for pair in T.unroll(2):
                                        if (row + 4 * pair < nrows) & (same | (pair == sweep // 4)):
                                            for half in T.unroll(2):
                                                if half * 160 < n:
                                                    for pl in T.unroll(2):
                                                        pg = 2 * pair + pl
                                                        if (row + 2 * pg < nrows) & (same | (pg == sweep // 2)):
                                                            final = (half == 1) | (n <= 160)
                                                            issue_dispatch(n - half * 160, half, pl, pg, final, cursor, la, lb, c, lsa, lsb, dots)
                                                            cursor = T.if_then_else(cursor == 2, 0, cursor + 1)
                                    for half in T.unroll(2):
                                        if half * 160 < n:
                                            T.ascend_set_flag('M_MTE1', half)
                            T.ascend_set_flag('M_MTE1', 2)
                    T.ascend_wait_flag('M_MTE1', 2); T.ascend_wait_flag('MTE1_MTE2', 2)
                    for s in T.unroll(2):
                        T.ascend_wait_flag('MTE1_MTE2', s); T.ascend_wait_flag('M_MTE1', s)
                    for s in T.unroll(3):
                        T.ascend_wait_flag('FIX_M', s)
                    for s in T.unroll(2):
                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 6 + s); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 22 + s)
                with T.Vector():
                    wb = T.alloc_shared((4, 64), wtype); wf = T.alloc_shared((4, 64), 'float32'); result = T.alloc_shared((2, 320), 'float32')
                    T.ascend_set_flag('V_MTE2', 2)
                    for s in T.unroll(2):
                        T.ascend_cross_core_set_flag(4, 'PIPE_V', 6 + s); T.ascend_set_flag('MTE3_V', s)
                    for w_idx in T.serial(nwaves):
                        g = w_idx * grid + T.if_then_else(w_idx % 2 == 0, core, grid - 1 - core)
                        if g < groups8:
                            row = 8 * g
                            r1 = T.min(row + 1, nrows - 1); r2 = T.min(row + 2, nrows - 1); r3 = T.min(row + 3, nrows - 1)
                            r4 = T.min(row + 4, nrows - 1); r5 = T.min(row + 5, nrows - 1); r6 = T.min(row + 6, nrows - 1); r7 = T.min(row + 7, nrows - 1)
                            b0 = Starts[row]
                            same = (b0 == Starts[r1]) & (b0 == Starts[r2]) & (b0 == Starts[r3]) & (b0 == Starts[r4]) & (b0 == Starts[r5]) & (b0 == Starts[r6]) & (b0 == Starts[r7])
                            hi = T.max(
                                T.max(T.max(Ends[row], Ends[r1]), T.max(Ends[r2], Ends[r3])),
                                T.max(T.max(Ends[r4], Ends[r5]), T.max(Ends[r6], Ends[r7])),
                            )
                            T.ascend_wait_flag('V_MTE2', 2)
                            for pg in T.unroll(4):
                                T.copy(W[T.min(row + 2 * pg + sid, nrows - 1), :], wb[pg, :])
                            T.ascend_set_flag('MTE2_V', 2); T.ascend_wait_flag('MTE2_V', 2)
                            if fused:
                                with T.SimdVF():
                                    mask = S.pset(32)
                                    for pg in T.unroll(4):
                                        w = S.vcvt(S.vld(wb[pg, 0], 'UNPK_B16'), 'float32')
                                        S.vsts(wf[pg, 0], S.vmuls(w, weight_scale, mask), mask, 'NORM_B32')
                                T.ascend_pipe_barrier('PIPE_V')
                            for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                                begin = T.if_then_else(same, b0, Starts[row + sweep])
                                end = T.if_then_else(same, hi, Ends[row + sweep])
                                length = end - begin
                                for it in T.serial(T.ceildiv(length, 320)):
                                    col = it * 320
                                    for pair in T.unroll(2):
                                        if (row + 4 * pair < nrows) & (same | (pair == sweep // 4)):
                                            for pl in T.unroll(2):
                                                pg = 2 * pair + pl
                                                if (row + 2 * pg < nrows) & (same | (pg == sweep // 2)):
                                                    T.ascend_cross_core_wait_flag(4, 'PIPE_V', 4 + pl)
                                                    wr = row + 2 * pg + sid
                                                    if (wr < nrows) & (same | (2 * pg + sid == sweep)):
                                                        mine = Ends[wr] - Starts[wr]
                                                        if col < mine:
                                                            T.ascend_wait_flag('MTE3_V', pl)
                                                            vf_dispatch(length - col, pl, pg, dots, wf, wb, result)
                                                            T.ascend_set_flag('V_MTE3', pl); T.ascend_wait_flag('V_MTE3', pl)
                                                            nw = T.min(320, mine - col); T.copy(result[pl, :nw], Y[wr, col : col + nw]); T.ascend_set_flag('MTE3_V', pl)
                                                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 6 + pl)
                            T.ascend_set_flag('V_MTE2', 2)
                    T.ascend_wait_flag('V_MTE2', 2)
                    for s in T.unroll(2):
                        T.ascend_wait_flag('MTE3_V', s)
        return mqa_prefill_medium_d3_n160

    npages = T.dynamic('npages')
    nreq, table_width = T.dynamic('nreq'), T.dynamic('table_width')
    table_stride = T.dynamic('table_stride')
    out_width, pitch = T.dynamic('out_width'), T.dynamic('pitch')
    row_u16 = row_bytes // 2

    @T.prim_func
    def mqa_prefill_medium_d3_n160_paged(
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
        with T.MixedKernel(grid, sids=2) as (core, sid):
            dots = T.alloc_shared((2, 64, 320), 'float32')
            with T.Cube():
                a = T.alloc_l1((4, 128, 128), dtype); sa = T.alloc_l1((4, 128, 2), 'uint16')
                la = T.alloc_l0a((4, 128, 128), dtype); lsa = T.alloc_l0a_sf(la)
                b = T.alloc_l1((2, 2, 160, 128), dtype); sb = T.alloc_l1((2, 2, 160, 2), 'uint16')
                lb = T.alloc_l0b((2, 160, 128), dtype); lsb = T.alloc_l0b_sf(lb)
                c = T.alloc_l0c((3, 128, 160), 'float32'); cursor = T.alloc_var('int32', init=0)
                T.ascend_set_flag('M_MTE1', 2); T.ascend_set_flag('MTE1_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_set_flag('MTE1_MTE2', s); T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(3):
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
                        for p in T.unroll(4):
                            qr = T.min(row + 2 * p, nrows - 1); m = T.min(2, nrows - qr) * 64
                            T.copy(Q[qr * 64 : qr * 64 + m, :], a[p, :m, :])
                            if qs_row_major:
                                T.copy(QS[qr * 64 : qr * 64 + m, :], sa[p, :m, :])
                            else:
                                T.copy(QS[:, qr * 64 : qr * 64 + m], sa[p, :m, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', 2); T.ascend_wait_flag('MTE2_MTE1', 2)
                        T.ascend_wait_flag('M_MTE1', 2)
                        for p in T.unroll(4):
                            T.copy(a[p, :, :], la[p, :, :]); T.copy(sa[p, :, :], lsa[p, :, :])
                        T.ascend_set_flag('MTE1_MTE2', 2); T.ascend_set_flag('MTE1_M', 2); T.ascend_wait_flag('MTE1_M', 2)
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            req = T.if_then_else(same, rq0, Requests[row + sweep])
                            length = T.if_then_else(same, hi_vis, Visible[row + sweep])
                            for it in T.serial(T.ceildiv(length, 320)):
                                ks = it % 2; col = it * 320; n = T.min(320, length - col)
                                # 320 % 128 == 64 -> 2-phase cycle across 5 P128 pages (640 keys).
                                # All page slice offsets and lengths are multiples of 32 rows.
                                phase = it % 2
                                base_p = (it // 2) * 5
                                T.ascend_wait_flag('MTE1_MTE2', ks)
                                nh0 = T.min(160, n)
                                if phase == 0:
                                    p0 = Table[req, base_p]; n0a = T.min(128, nh0)
                                    T.copy(CacheK[p0, 0:n0a, :], b[ks, 0, 0:n0a, :])
                                    T.copy(CacheSF[p0, 0:n0a, :], sb[ks, 0, 0:n0a, :])
                                    if nh0 > 128:
                                        p1 = Table[req, base_p + 1]; n0b = nh0 - 128
                                        T.copy(CacheK[p1, 0:n0b, :], b[ks, 0, 128 : 128 + n0b, :])
                                        T.copy(CacheSF[p1, 0:n0b, :], sb[ks, 0, 128 : 128 + n0b, :])
                                else:
                                    p2 = Table[req, base_p + 2]; n0a = T.min(64, nh0)
                                    T.copy(CacheK[p2, 64 : 64 + n0a, :], b[ks, 0, 0:n0a, :])
                                    T.copy(CacheSF[p2, 64 : 64 + n0a, :], sb[ks, 0, 0:n0a, :])
                                    if nh0 > 64:
                                        p3 = Table[req, base_p + 3]; n0b = nh0 - 64
                                        T.copy(CacheK[p3, 0:n0b, :], b[ks, 0, 64 : 64 + n0b, :])
                                        T.copy(CacheSF[p3, 0:n0b, :], sb[ks, 0, 64 : 64 + n0b, :])
                                if 160 < n:
                                    nh1 = n - 160
                                    if phase == 0:
                                        p1b = Table[req, base_p + 1]; n1a = T.min(96, nh1)
                                        T.copy(CacheK[p1b, 32 : 32 + n1a, :], b[ks, 1, 0:n1a, :])
                                        T.copy(CacheSF[p1b, 32 : 32 + n1a, :], sb[ks, 1, 0:n1a, :])
                                        if nh1 > 96:
                                            p2b = Table[req, base_p + 2]; n1b = nh1 - 96
                                            T.copy(CacheK[p2b, 0:n1b, :], b[ks, 1, 96 : 96 + n1b, :])
                                            T.copy(CacheSF[p2b, 0:n1b, :], sb[ks, 1, 96 : 96 + n1b, :])
                                    else:
                                        p3b = Table[req, base_p + 3]; n1a = T.min(32, nh1)
                                        T.copy(CacheK[p3b, 96 : 96 + n1a, :], b[ks, 1, 0:n1a, :])
                                        T.copy(CacheSF[p3b, 96 : 96 + n1a, :], sb[ks, 1, 0:n1a, :])
                                        if nh1 > 32:
                                            p4 = Table[req, base_p + 4]; n1b = nh1 - 32
                                            T.copy(CacheK[p4, 0:n1b, :], b[ks, 1, 32 : 32 + n1b, :])
                                            T.copy(CacheSF[p4, 0:n1b, :], sb[ks, 1, 32 : 32 + n1b, :])
                                T.ascend_set_flag('MTE2_MTE1', ks); T.ascend_wait_flag('MTE2_MTE1', ks)
                                for half in T.unroll(2):
                                    if half * 160 < n:
                                        T.ascend_wait_flag('M_MTE1', half)
                                        pack_dispatch(n - half * 160, b, sb, lb, lsb, ks, half)
                                        T.ascend_set_flag('MTE1_M', half)
                                T.ascend_set_flag('MTE1_MTE2', ks)
                                for half in T.unroll(2):
                                    if half * 160 < n:
                                        T.ascend_wait_flag('MTE1_M', half)
                                for pair in T.unroll(2):
                                    if (row + 4 * pair < nrows) & (same | (pair == sweep // 4)):
                                        for half in T.unroll(2):
                                            if half * 160 < n:
                                                for pl in T.unroll(2):
                                                    pg = 2 * pair + pl
                                                    if (row + 2 * pg < nrows) & (same | (pg == sweep // 2)):
                                                        final = (half == 1) | (n <= 160)
                                                        issue_dispatch(n - half * 160, half, pl, pg, final, cursor, la, lb, c, lsa, lsb, dots)
                                                        cursor = T.if_then_else(cursor == 2, 0, cursor + 1)
                                for half in T.unroll(2):
                                    if half * 160 < n:
                                        T.ascend_set_flag('M_MTE1', half)
                        T.ascend_set_flag('M_MTE1', 2)
                T.ascend_wait_flag('M_MTE1', 2); T.ascend_wait_flag('MTE1_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE1_MTE2', s); T.ascend_wait_flag('M_MTE1', s)
                for s in T.unroll(3):
                    T.ascend_wait_flag('FIX_M', s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 6 + s); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 22 + s)
            with T.Vector():
                wb = T.alloc_shared((4, 64), wtype); wf = T.alloc_shared((4, 64), 'float32'); result = T.alloc_shared((2, 320), 'float32')
                T.ascend_set_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 6 + s); T.ascend_set_flag('MTE3_V', s)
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
                        T.ascend_wait_flag('V_MTE2', 2)
                        for pg in T.unroll(4):
                            T.copy(W[T.min(row + 2 * pg + sid, nrows - 1), :], wb[pg, :])
                        T.ascend_set_flag('MTE2_V', 2); T.ascend_wait_flag('MTE2_V', 2)
                        if fused:
                            with T.SimdVF():
                                mask = S.pset(32)
                                for pg in T.unroll(4):
                                    w = S.vcvt(S.vld(wb[pg, 0], 'UNPK_B16'), 'float32')
                                    S.vsts(wf[pg, 0], S.vmuls(w, weight_scale, mask), mask, 'NORM_B32')
                            T.ascend_pipe_barrier('PIPE_V')
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            length = T.if_then_else(same, hi_vis, Visible[row + sweep])
                            for it in T.serial(T.ceildiv(length, 320)):
                                col = it * 320
                                for pair in T.unroll(2):
                                    if (row + 4 * pair < nrows) & (same | (pair == sweep // 4)):
                                        for pl in T.unroll(2):
                                            pg = 2 * pair + pl
                                            if (row + 2 * pg < nrows) & (same | (pg == sweep // 2)):
                                                T.ascend_cross_core_wait_flag(4, 'PIPE_V', 4 + pl)
                                                wr = row + 2 * pg + sid
                                                if (wr < nrows) & (same | (2 * pg + sid == sweep)):
                                                    mine = Visible[wr]
                                                    if col < mine:
                                                        T.ascend_wait_flag('MTE3_V', pl)
                                                        vf_dispatch(length - col, pl, pg, dots, wf, wb, result)
                                                        T.ascend_set_flag('V_MTE3', pl); T.ascend_wait_flag('V_MTE3', pl)
                                                        nw = T.min(320, mine - col); T.copy(result[pl, :nw], Y[wr, col : col + nw]); T.ascend_set_flag('MTE3_V', pl)
                                                T.ascend_cross_core_set_flag(4, 'PIPE_V', 6 + pl)
                        T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
    return mqa_prefill_medium_d3_n160_paged


def dynamic_program(grid, fused, qs_row_major=True, ks_row_major=True):
    return _build_program(grid, fused, paged=False, qs_row_major=qs_row_major, ks_row_major=ks_row_major)


def paged_dynamic_program(grid, fused, row_bytes=144, qs_row_major=True):
    return _build_program(grid, fused, paged=True, row_bytes=row_bytes, qs_row_major=qs_row_major)


@lru_cache(maxsize=32)
def compiled_dynamic(grid, fused, qs_row_major=True, ks_row_major=True):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            dynamic_program(grid, fused, qs_row_major, ks_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )


@lru_cache(maxsize=32)
def compiled_paged_dynamic(grid, fused, row_bytes=144, qs_row_major=True):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            paged_dynamic_program(grid, fused, row_bytes, qs_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )
