"""Dynamic contiguous Q6 decode. One BF16-weight binary per grid size for every launch.

Caller owns the device metadata invariant: all six rows per request have the
same start, and 0 <= start <= end <= nkeys, with end-start <= width. Only
visible columns are written. Pitch may exceed width; no padded tail is
required after the last output row. Storage must be ordinary ND on one NPU.
"""
from functools import lru_cache

import torch
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def program(grid, qs_row_major=True, ks_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    nrows, nkeys, span = T.dynamic('nrows'), T.dynamic('nkeys'), T.dynamic('span')
    reqs = nrows // 6
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16'
    qs_shape = (nrows*64, 2) if qs_row_major else (2, nrows*64)
    ks_shape = (nkeys, 2) if ks_row_major else (2, nkeys)

    @T.prim_func
    def mqa_decode_dynamic_contiguous(Q: T.Tensor((nrows*64, 128), dtype), K: T.Tensor((nkeys, 128), dtype),
                               QS: T.Tensor(qs_shape, 'uint16'), KS: T.Tensor(ks_shape, 'uint16'),
                               W: T.Tensor((nrows, 64), wtype), Starts: T.Tensor((nrows,), 'int32'),
                               Ends: T.Tensor((nrows,), 'int32'), Y: T.Tensor((span,), 'float32'),
                               weight_scale: T.float32, pitch: T.int32, tiles: T.int32, bands: T.int32):
        with T.MixedKernel(grid, sids=2) as (core, sid):
            dots = T.alloc_shared((2, 64, 256), 'float32')
            with T.Cube():
                a = T.alloc_l1((3, 128, 128), dtype); sa = T.alloc_l1((3, 128, 2), 'uint16')
                la = T.alloc_l0a((3, 128, 128), dtype); lsa = T.alloc_l0a_sf(la)
                b = T.alloc_l1((2, 256, 128), dtype); sb = T.alloc_l1((2, 256, 2), 'uint16')
                lb = T.alloc_l0b((2, 256, 128), dtype); lsb = T.alloc_l0b_sf(lb)
                c = T.alloc_l0c((2, 128, 256), 'float32')
                T.ascend_set_flag('MTE1_MTE2', 2); T.ascend_set_flag('M_MTE1', 2)
                for s in T.unroll(2):
                    T.ascend_set_flag('MTE1_MTE2', s); T.ascend_set_flag('M_MTE1', s); T.ascend_set_flag('FIX_M', s)
                for job in T.serial(core, reqs*bands, grid):
                    row = T.truncdiv(job, bands)*6; band = T.truncmod(job, bands)
                    first = T.truncdiv(band*tiles, bands); stop = T.truncdiv((band+1)*tiles, bands)
                    start = Starts[row]
                    end = T.max(T.max(Ends[row], Ends[row+1]), T.max(T.max(Ends[row+2], Ends[row+3]), T.max(Ends[row+4], Ends[row+5])))
                    length = end - start
                    count = T.max(0, T.min(stop, T.ceildiv(length, 256)) - first)
                    T.ascend_wait_flag('MTE1_MTE2', 2)
                    for p in T.unroll(3):
                        qoff = (row + 2*p)*64
                        T.copy(Q[qoff:qoff+128, :], a[p, :, :])
                        if qs_row_major:
                            T.copy(QS[qoff:qoff+128, :], sa[p, :, :])
                        else:
                            T.copy(QS[:, qoff:qoff+128], sa[p, :, :], transpose=True)
                    T.ascend_set_flag('MTE2_MTE1', 2); T.ascend_wait_flag('MTE2_MTE1', 2)
                    T.ascend_wait_flag('M_MTE1', 2)
                    for p in T.unroll(3):
                        T.copy(a[p, :, :], la[p, :, :]); T.copy(sa[p, :, :], lsa[p, :, :])
                    T.ascend_set_flag('MTE1_MTE2', 2); T.ascend_set_flag('MTE1_M', 2); T.ascend_wait_flag('MTE1_M', 2)
                    for it in T.serial(count):
                        kslot = it % 2; col = (first+it)*256; n = T.min(256, length-col); off = start+col
                        T.ascend_wait_flag('MTE1_MTE2', kslot)
                        T.copy(K[off:off+n, :], b[kslot, :n, :])
                        if ks_row_major:
                            T.copy(KS[off:off+n, :], sb[kslot, :n, :])
                        else:
                            T.copy(KS[:, off:off+n], sb[kslot, :n, :], transpose=True)
                        T.ascend_set_flag('MTE2_MTE1', kslot); T.ascend_wait_flag('MTE2_MTE1', kslot)
                        T.ascend_wait_flag('M_MTE1', kslot)
                        T.copy(b[kslot, :, :], lb[kslot, :, :]); T.copy(sb[kslot, :, :], lsb[kslot, :, :])
                        T.ascend_set_flag('MTE1_MTE2', kslot); T.ascend_set_flag('MTE1_M', kslot); T.ascend_wait_flag('MTE1_M', kslot)
                        for p in T.unroll(3):
                            slot = (it+p) % 2
                            T.ascend_wait_flag('FIX_M', slot)
                            T.gemm_blockscaled(la[p, :, :], lb[kslot, :, :], c[slot, :, :], lsa[p, :, :], lsb[kslot, :, :], transpose_B=True, clear_accum=True)
                            T.ascend_set_flag('M_FIX', slot); T.ascend_wait_flag('M_FIX', slot)
                            # Both vector subcores must have released this score slot.
                            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 6+slot); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 22+slot)
                            T.dual_copy(c[slot, :, :], dots[slot, :, :]); T.ascend_set_flag('FIX_M', slot)
                            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 4+slot); T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 20+slot)
                        T.ascend_set_flag('M_MTE1', kslot)
                    T.ascend_set_flag('M_MTE1', 2)
                T.ascend_wait_flag('M_MTE1', 2); T.ascend_wait_flag('MTE1_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE1_MTE2', s); T.ascend_wait_flag('M_MTE1', s); T.ascend_wait_flag('FIX_M', s)
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 6+s); T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 22+s)
            with T.Vector():
                wb = T.alloc_shared((3, 64), wtype); wf = T.alloc_shared((3, 64), 'float32')
                result = T.alloc_shared((2, 256), 'float32')
                T.ascend_set_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 6+s); T.ascend_set_flag('MTE3_V', s)
                for job in T.serial(core, reqs*bands, grid):
                    row = T.truncdiv(job, bands)*6; band = T.truncmod(job, bands)
                    first = T.truncdiv(band*tiles, bands); stop = T.truncdiv((band+1)*tiles, bands)
                    start = Starts[row]
                    end = T.max(T.max(Ends[row], Ends[row+1]), T.max(T.max(Ends[row+2], Ends[row+3]), T.max(Ends[row+4], Ends[row+5])))
                    count = T.max(0, T.min(stop, T.ceildiv(end-start, 256)) - first)
                    l0 = Ends[row+sid]-start; l1 = Ends[row+2+sid]-start; l2 = Ends[row+4+sid]-start
                    T.ascend_wait_flag('V_MTE2', 2)
                    for p in T.unroll(3):
                        T.copy(W[row+2*p+sid, :], wb[p, :])
                    T.ascend_set_flag('MTE2_V', 2); T.ascend_wait_flag('MTE2_V', 2)
                    with T.SimdVF():
                        mask = S.pset(32)
                        for p in T.unroll(3):
                            w = S.vcvt(S.vld(wb[p, 0], 'UNPK_B16'), 'float32')
                            S.vsts(wf[p, 0], S.vmuls(w, weight_scale, mask), mask, 'NORM_B32')
                    T.ascend_pipe_barrier('PIPE_V')
                    for it in T.serial(count):
                        col = (first+it)*256
                        for p in T.unroll(3):
                            slot = (it+p) % 2
                            mine = T.if_then_else(p==0, l0, T.if_then_else(p==1, l1, l2))
                            T.ascend_cross_core_wait_flag(4, 'PIPE_V', 4+slot)
                            if col < mine:
                                T.ascend_wait_flag('MTE3_V', slot)
                                with T.SimdVF():
                                    mask = S.pset(32)
                                    r0 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                                    r1 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                                    r2 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                                    r3 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
                                    for h in T.serial(64):
                                        w = S.vld(wf[p, h], 'BRC_B32')
                                        S.vmula(r0, S.vrelu(S.vld(dots[slot, h, 0]), mask), w, mask)
                                        S.vmula(r1, S.vrelu(S.vld(dots[slot, h, 64]), mask), w, mask)
                                        S.vmula(r2, S.vrelu(S.vld(dots[slot, h, 128]), mask), w, mask)
                                        S.vmula(r3, S.vrelu(S.vld(dots[slot, h, 192]), mask), w, mask)
                                    S.vsts(result[slot, 0], r0, mask, 'NORM_B32'); S.vsts(result[slot, 64], r1, mask, 'NORM_B32')
                                    S.vsts(result[slot, 128], r2, mask, 'NORM_B32'); S.vsts(result[slot, 192], r3, mask, 'NORM_B32')
                                T.ascend_set_flag('V_MTE3', slot); T.ascend_wait_flag('V_MTE3', slot)
                                n = T.min(256, mine-col)
                                base = (row+2*p+sid)*pitch + col
                                T.copy(result[slot, :n], Y[base:base+n]); T.ascend_set_flag('MTE3_V', slot)
                            # An empty row still consumes the forward token and returns its credit.
                            T.ascend_cross_core_set_flag(4, 'PIPE_V', 6+slot)
                    T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
    return mqa_decode_dynamic_contiguous


@lru_cache(maxsize=32)
def compiled(grid, qs_row_major=True, ks_row_major=True):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            program(grid, qs_row_major, ks_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )


def launch(Q, K, QS, KS, W, Starts, Ends, Y, weight_scale, *, width, grid, qs_row_major=None, ks_row_major=None):
    """Lean standalone launch into ``Y`` without reading a device scalar or making a tensor copy.

    ``QS`` may be contiguous row-major ``[nrows*64, 2]`` (zero-copy via MTE2 dn2nz)
    or planar ``[2, nrows*64]`` (zero-copy via MTE2 nd2nz); similarly for ``KS``.
    """
    nrows, nkeys = W.shape[0], K.shape[0]
    if nrows == 0 or width == 0 or nkeys == 0:
        return Y
    if qs_row_major is None:
        qs_row_major = QS.shape == (nrows * 64, 2)
    if ks_row_major is None:
        ks_row_major = KS.shape == (nkeys, 2)
    pitch = Y.stride(0)
    span = (nrows - 1) * pitch + width
    # as_strided retains the original storage offset; unlike reshape(-1), it
    # never materializes a cropped, non-contiguous Y. No padding is written.
    out = Y.as_strided((span,), (1,))
    reqs = nrows // 6
    tiles = (width + 255) >> 8
    bands = min(tiles, (grid + reqs - 1) // reqs)
    return compiled(grid, qs_row_major, ks_row_major)(
        Q, K, QS, KS, W, Starts, Ends, out, float(weight_scale), pitch, tiles, bands
    )
