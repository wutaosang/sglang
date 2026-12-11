"""Dynamic Q6 paged scorer directly reading compressor P128 rows (144B or 132B).

Each physical page holds 128 compressed tokens; each token row stores
``[128B E4M3FN payload | 4B UE8M0 scales | (12B zero pad for 144B)]``.
MTE2 directly loads strided 128x128 payload (ND->NZ) and 128x2 uint16 scales
(DN->NZ) into L1 without a separate gather kernel or global workspace.
"""
from functools import lru_cache

import torch
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def program(grid, row_bytes=144, qs_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if row_bytes not in (132, 144):
        raise ValueError('row_bytes must be 144 (compressor r2.4) or 132')
    nrows, npages = T.dynamic('nrows'), T.dynamic('npages')
    reqs, table_width = T.dynamic('reqs'), T.dynamic('table_width')
    out_width = T.dynamic('out_width')
    table_stride, pitch = T.dynamic('table_stride'), T.dynamic('pitch')
    row_u16 = row_bytes // 2
    dtype, wtype = 'float8_e4m3fn', 'bfloat16'
    qs_shape = (nrows*64, 2) if qs_row_major else (2, nrows*64)

    @T.prim_func
    def mqa_decode_dynamic_paged(
        Q: T.Tensor((nrows*64, 128), dtype),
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
        band_shift: T.int32,
    ):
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
                for job in T.serial(core, reqs << band_shift, grid):
                    row = (job >> band_shift)*6; band = job & ((1 << band_shift)-1)
                    first = (band*tiles) >> band_shift; stop = ((band+1)*tiles) >> band_shift
                    request = Requests[row]
                    end = T.max(T.max(Visible[row], Visible[row+1]), T.max(T.max(Visible[row+2], Visible[row+3]), T.max(Visible[row+4], Visible[row+5])))
                    length = end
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
                        kslot = it % 2; logical = 2*(first+it)
                        T.ascend_wait_flag('MTE1_MTE2', kslot)
                        for half in T.unroll(2):
                            # Never index an absent second page. Unused N lanes cannot affect live columns.
                            if (logical+half)*128 < length:
                                page = Table[request, logical+half]
                                T.copy(CacheK[page, :, :], b[kslot, half*128:(half+1)*128, :])
                                T.copy(CacheSF[page, :, :], sb[kslot, half*128:(half+1)*128, :])
                        T.ascend_set_flag('MTE2_MTE1', kslot); T.ascend_wait_flag('MTE2_MTE1', kslot)
                        T.ascend_wait_flag('M_MTE1', kslot)
                        T.copy(b[kslot, :, :], lb[kslot, :, :])
                        T.copy(sb[kslot, :, :], lsb[kslot, :, :])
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
                for job in T.serial(core, reqs << band_shift, grid):
                    row = (job >> band_shift)*6; band = job & ((1 << band_shift)-1)
                    first = (band*tiles) >> band_shift; stop = ((band+1)*tiles) >> band_shift
                    end = T.max(T.max(Visible[row], Visible[row+1]), T.max(T.max(Visible[row+2], Visible[row+3]), T.max(Visible[row+4], Visible[row+5])))
                    count = T.max(0, T.min(stop, T.ceildiv(end, 256)) - first)
                    l0 = Visible[row+sid]; l1 = Visible[row+2+sid]; l2 = Visible[row+4+sid]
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
                                T.copy(result[slot, :n], Y[row+2*p+sid, col:col+n]); T.ascend_set_flag('MTE3_V', slot)
                            # An empty row still consumes the forward token and returns its credit.
                            T.ascend_cross_core_set_flag(4, 'PIPE_V', 6+slot)
                    T.ascend_set_flag('V_MTE2', 2)
                T.ascend_wait_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE3_V', s)
    return mqa_decode_dynamic_paged


@lru_cache(maxsize=32)
def compiled(grid, row_bytes=144, qs_row_major=True):
    """Compile one dynamic program per (grid, row_bytes, qs_row_major)."""
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(
            program(grid, row_bytes, qs_row_major),
            target=target,
            pass_configs={'tl.enable_auto_schedule': False},
        )


def launch(q, cache, qs, table, requests, visible, weights, out, weight_scale, *, width, grid, qs_row_major=None):
    """Lean standalone launch into ``out``; lengths and physical page IDs remain device-resident.

    ``cache`` is contiguous uint8 of shape ``[pages, 128, 1, row_bytes]`` or
    ``[pages, 128, row_bytes]`` with ``row_bytes in (132, 144)``.
    ``qs`` may be contiguous row-major ``[rows*64, 2]`` or planar ``[2, rows*64]``.
    """
    if cache.ndim == 4:
        npages, row_bytes = cache.shape[0], cache.shape[3]
    elif cache.ndim == 3:
        npages, row_bytes = cache.shape[0], cache.shape[2]
    else:
        raise ValueError('cache must be [pages,128,1,144|132] or [pages,128,144|132] uint8')
    if row_bytes != 132 and row_bytes != 144:
        raise ValueError('cache row stride must be 144 or 132')
    batch = table.shape[0]
    rows = 6 * batch
    if rows == 0 or width == 0:
        return out
    if qs_row_major is None:
        qs_row_major = qs.shape == (rows * 64, 2)
    cache_k = cache.view(torch.float8_e4m3fn).as_strided(
        (npages, 128, 128), (128 * row_bytes, row_bytes, 1)
    )
    cache_sf = cache.view(torch.uint16).as_strided(
        (npages, 128, 2), (64 * row_bytes, row_bytes >> 1, 1), (cache.storage_offset() >> 1) + 64
    )
    tiles = (width + 255) >> 8
    band_shift = (min(tiles, (grid + batch - 1) // batch) - 1).bit_length()
    compiled(grid, row_bytes, qs_row_major)(
        q, cache_k, cache_sf, qs, table, requests, visible, weights, out,
        float(weight_scale), tiles, band_shift,
    )
    return out
