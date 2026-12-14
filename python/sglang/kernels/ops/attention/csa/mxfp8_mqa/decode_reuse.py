"""Q6-specific TileLang score: a resident MX K tile serves all six query rows.

Required dispatch invariant: each consecutive six queries belong to one request
and share Starts. Ends remain independent per query. No assumption on the
ordering of the six Ends (same-buffer mutations are supported).
"""
from functools import lru_cache
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def program(nrows,nkeys,width,grid,fused):
    if min(nrows,nkeys,width)<=0 or nrows%6!=0 or grid not in (8,16,32):
        raise ValueError('decode_reuse requires nonempty Q6 request groups, grid 8/16/32')
    tiles=(width+127)//128
    reqs=nrows//6
    dtype='float8_e4m3fn'
    wtype='bfloat16' if fused else 'float32'

    @T.prim_func
    def mqa_decode_reuse_q6(Q:T.Tensor((nrows*64,128),dtype),K:T.Tensor((nkeys,128),dtype),
                            QS:T.Tensor((2,nrows*64),'uint16'),KS:T.Tensor((2,nkeys),'uint16'),
                            W:T.Tensor((nrows,64),wtype),Starts:T.Tensor((nrows,),'int32'),Ends:T.Tensor((nrows,),'int32'),
                            Y:T.Tensor((nrows,tiles*128),'float32'),weight_scale:T.float32):
        with T.MixedKernel(grid,sids=2) as (core,sid):
            dots=T.alloc_shared((64,64),'float32')
            with T.Cube():
                a=T.alloc_l1((64,128),dtype); b=T.alloc_l1((128,128),dtype)
                sa=T.alloc_l1((64,2),'uint16'); sb=T.alloc_l1((128,2),'uint16')
                la=T.alloc_l0a((64,128),dtype); lb=T.alloc_l0b((128,128),dtype)
                lsa=T.alloc_l0a_sf(la,sf_shape=(64,2)); lsb=T.alloc_l0b_sf(lb,sf_shape=(128,2))
                c=T.alloc_l0c((64,128),'float32')
                for tile in T.serial(core,reqs*tiles,grid):
                    base=(tile//tiles)*6; col=(tile%tiles)*128; start=Starts[base]
                    last=T.max(T.max(T.max(Ends[base],Ends[base+1]),T.max(Ends[base+2],Ends[base+3])),T.max(Ends[base+4],Ends[base+5]))
                    if col<last-start:
                        n=T.min(128,last-start-col)
                        T.copy(K[start+col:start+col+n,:],b[0:n,:])
                        T.copy(KS[:,start+col:start+col+n],sb[0:n,:],transpose=True)
                        T.ascend_set_flag('MTE2_MTE1',0); T.ascend_wait_flag('MTE2_MTE1',0)
                        T.copy(b,lb); T.copy(sb,lsb)
                        for j in T.serial(6):
                            row=base+j
                            if col<Ends[row]-start:
                                T.copy(Q[row*64:row*64+64,:],a)
                                T.copy(QS[:,row*64:row*64+64],sa,transpose=True)
                                T.ascend_set_flag('MTE2_MTE1',0); T.ascend_wait_flag('MTE2_MTE1',0)
                                T.copy(a,la); T.copy(sa,lsa)
                                T.ascend_set_flag('MTE1_M',0); T.ascend_wait_flag('MTE1_M',0)
                                T.gemm_blockscaled(la,lb,c,lsa,lsb,transpose_B=True,clear_accum=True)
                                T.ascend_set_flag('M_FIX',0); T.ascend_wait_flag('M_FIX',0)
                                T.dual_copy(c,dots)
                                T.ascend_cross_core_set_flag(4,'PIPE_FIX',4); T.ascend_cross_core_set_flag(4,'PIPE_FIX',20)
                                T.ascend_cross_core_wait_flag(4,'PIPE_S',5); T.ascend_cross_core_wait_flag(4,'PIPE_S',21)
            with T.Vector():
                wb=T.alloc_shared((64,),wtype); wf=T.alloc_shared((64,),'float32'); result=T.alloc_shared((64,),'float32')
                for tile in T.serial(core,reqs*tiles,grid):
                    base=(tile//tiles)*6; col=(tile%tiles)*128; start=Starts[base]
                    for j in T.serial(6):
                        row=base+j
                        if col<Ends[row]-start:
                            T.copy(W[row,:],wb)
                            T.ascend_set_flag('MTE2_V',0); T.ascend_wait_flag('MTE2_V',0)
                            if fused:
                                with T.SimdVF():
                                    mask=S.pset(32,'PAT_ALL')
                                    w=S.vcvt(S.vld(wb[0],'UNPK_B16'),'float32')
                                    S.vsts(wf[0],S.vmuls(w,weight_scale,mask),mask,'NORM_B32')
                                T.ascend_pipe_barrier('PIPE_V')
                            T.ascend_cross_core_wait_flag(4,'PIPE_S',4)
                            with T.SimdVF():
                                mask=S.pset(32); acc=T.alloc_var('float32x64',init=S.vdup(T.float32(0),'float32',mask))
                                for h in T.serial(64):
                                    w=S.vld(wf[h],'BRC_B32') if fused else S.vld(wb[h],'BRC_B32')
                                    S.vmula(acc,S.vrelu(S.vld(dots[h,0]),mask),w,mask)
                                S.vsts(result[0],acc,mask,'NORM_B32')
                            T.ascend_set_flag('V_MTE3',0); T.ascend_wait_flag('V_MTE3',0)
                            T.copy(result[:],Y[row,col+sid*64:col+sid*64+64])
                            T.ascend_pipe_barrier('PIPE_ALL')
                            T.ascend_cross_core_set_flag(4,'PIPE_MTE3',5)
    return mqa_decode_reuse_q6


@lru_cache(maxsize=48)
def compiled_runtime(nrows,nkeys,width,grid,fused):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(program(nrows,nkeys,width,grid,fused),target=target,pass_configs={'tl.enable_auto_schedule':False})


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--grid',type=int,default=16)
    p.add_argument('--fused',action='store_true')
    a=p.parse_args()
    with tvm.transform.PassContext(config={'tl.enable_auto_schedule':False}):
        artifact=tilelang.lower(program(a.batch*6,a.batch*65536,65536,a.grid,a.fused),target='ascend')
    a.out.write_text(artifact.kernel_source)
