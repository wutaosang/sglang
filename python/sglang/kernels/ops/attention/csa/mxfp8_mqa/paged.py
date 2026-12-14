"""TileLang 132B-row Ascend-layout unpack. Run on every paged-score launch.

Each key page holds 128 blocks, each block a packed ``[128B e4m3 payload |
4B E8M0 scales]`` row (132B = 33 int32 words).  This unpacks a page into the
``key [slots,32] int32`` payload words and ``sf [2,slots] uint16`` scale planes
the score kernel consumes.
"""

from functools import lru_cache

import tilelang
from tilelang import tvm
import tilelang.ascend.language as T


def paged_gather(nreq, npages, width, nq, grid):
    if min(nreq,npages,width,nq,grid) < 1:
        raise ValueError('empty inputs use the empty-score fast path')
    return _program(nreq, npages, width, nq, grid)


def dynamic_program(grid):
    if grid not in (8,16,28,32):
        raise ValueError('unsupported grid')
    return _program(T.dynamic('nreq'), T.dynamic('npages'), T.dynamic('table_width'),
                    T.dynamic('nq'), grid)


def _program(nreq, npages, width, nq, grid):
    slots = nreq * width * 128

    @T.prim_func
    def paged_unpack_mx128(
        fused: T.Tensor((npages,4224),'int32'), pages: T.Tensor((nreq,width),'int32'),
        requests: T.Tensor((nq,),'int32'), visible: T.Tensor((nq,),'int32'),
        key: T.Tensor((slots,32),'int32'), sf: T.Tensor((2,slots),'uint16'),
        starts: T.Tensor((nq,),'int32'), ends: T.Tensor((nq,),'int32'),
    ):
        with T.Kernel(grid) as bx:
            page = T.alloc_shared((4224,), 'int32')
            payload = T.alloc_shared((128,32),'int32')
            scales = T.alloc_shared((2,128),'uint16')
            for it in T.serial((nreq*width+grid-1)//grid):
                lp = it*grid + bx
                if lp < nreq*width:
                    p = pages[lp//width,lp%width]
                    if p >= 0 and p < npages:
                        T.copy(fused[p,0:4224],page)
                        with T.SimtVF(threads=256):
                            # 132B row layout: block r occupies int32 words
                            # [r*33, r*33+33) (132B = 33 int32, 132 % 4 == 0).
                            # Words [r*33, r*33+32) are the 128B e4m3 payload
                            # (d = w*4 + byte, little-endian -> one int32 word is
                            # 4 payload bytes); word r*33+32 is the 4 E8M0 scale
                            # bytes packed as one int32 (c0,c1,c2,c3 low->high).
                            for j in T.Parallel(128*32):
                                r = j//32
                                w = j%32
                                payload[r,w] = page[r*33 + w]
                            for j in T.Parallel(256):
                                group = j//128
                                r = j%128
                                sfw = T.Cast('uint32',page[r*33 + 32])
                                # word0 = c0|c1<<8 (low 16), word1 = c2|c3<<8 (high 16)
                                scales[group,r] = T.Cast('uint16',
                                    sfw >> T.Cast('uint32', group*16))
                        T.copy(payload,key[lp*128:(lp+1)*128,:])
                        T.copy(scales[0,:],sf[0,lp*128:(lp+1)*128])
                        T.copy(scales[1,:],sf[1,lp*128:(lp+1)*128])
            # Launching the consumer separately on this stream supplies the global
            # barrier. Per-row lengths are never replaced by the last query's end.
            for it in T.serial((nq+grid*128-1)//(grid*128)):
                with T.SimtVF(threads=128):
                    for t in T.Parallel(128):
                        i=(it*grid+bx)*128+t
                        if i<nq:
                            base=requests[i]*(width*128)
                            starts[i]=base
                            ends[i]=base+visible[i]
    return paged_unpack_mx128


@lru_cache(None)
def compiled(nreq,npages,table_width,nq,grid):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(paged_gather(nreq,npages,table_width,nq,grid),target=target)


@tilelang.jit(target='ascend')
def compiled_dynamic(grid):
    return dynamic_program(grid)
