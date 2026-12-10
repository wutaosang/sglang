"""One TileLang mixed kernel: MXFP8 QK -> exact FP32 weight transform -> FP32 logits."""
from functools import lru_cache
from pathlib import Path

import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def program(nrows, nkeys, width, grid, fused):
    if min(nrows,nkeys,width)<=0 or grid not in (8,16,32):
        raise ValueError('empty shapes must bypass launch; unsupported grid')
    tiles=(width+127)//128
    dtype='float8_e4m3fn'
    wtype='bfloat16' if fused else 'float32'

    @T.prim_func
    def mqa_mx_score(Q:T.Tensor((nrows*64,128),dtype), K:T.Tensor((nkeys,128),dtype),
                     QS:T.Tensor((2,nrows*64),'uint16'), KS:T.Tensor((2,nkeys),'uint16'),
                     W:T.Tensor((nrows,64),wtype), Starts:T.Tensor((nrows,),'int32'), Ends:T.Tensor((nrows,),'int32'),
                     Y:T.Tensor((nrows,tiles*128),'float32'), weight_scale:T.float32):
        with T.MixedKernel(grid,sids=2) as (core,sid):
            dots=T.alloc_shared((64,64),'float32')
            with T.Cube():
                a=T.alloc_l1((64,128),dtype); b=T.alloc_l1((128,128),dtype)
                sa=T.alloc_l1((64,2),'uint16'); sb=T.alloc_l1((128,2),'uint16')
                la=T.alloc_l0a((64,128),dtype); lb=T.alloc_l0b((128,128),dtype)
                lsa=T.alloc_l0a_sf(la,sf_shape=(64,2)); lsb=T.alloc_l0b_sf(lb,sf_shape=(128,2))
                c=T.alloc_l0c((64,128),'float32')
                for tile in T.serial(core,nrows*tiles,grid):
                    row=tile//tiles; col=(tile%tiles)*128; begin=Starts[row]; length=Ends[row]-begin
                    if col<length:
                        n=T.min(128,length-col)
                        T.copy(Q[row*64:row*64+64,:],a)
                        T.copy(QS[:,row*64:row*64+64],sa,transpose=True)
                        T.copy(K[begin+col:begin+col+n,:],b[0:n,:])
                        T.copy(KS[:,begin+col:begin+col+n],sb[0:n,:],transpose=True)
                        T.ascend_set_flag('MTE2_MTE1',0); T.ascend_wait_flag('MTE2_MTE1',0)
                        T.copy(a,la); T.copy(b,lb); T.copy(sa,lsa); T.copy(sb,lsb)
                        T.ascend_set_flag('MTE1_M',0); T.ascend_wait_flag('MTE1_M',0)
                        T.gemm_blockscaled(la,lb,c,lsa,lsb,transpose_B=True,clear_accum=True)
                        T.ascend_set_flag('M_FIX',0); T.ascend_wait_flag('M_FIX',0)
                        T.dual_copy(c,dots)
                        T.ascend_cross_core_set_flag(4,'PIPE_FIX',4); T.ascend_cross_core_set_flag(4,'PIPE_FIX',20)
                        T.ascend_cross_core_wait_flag(4,'PIPE_S',5); T.ascend_cross_core_wait_flag(4,'PIPE_S',21)
            with T.Vector():
                wb=T.alloc_shared((64,),wtype); wf=T.alloc_shared((64,),'float32'); result=T.alloc_shared((64,),'float32')
                for tile in T.serial(core,nrows*tiles,grid):
                    row=tile//tiles; col=(tile%tiles)*128; length=Ends[row]-Starts[row]
                    if col<length:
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
    return mqa_mx_score


@lru_cache(maxsize=48)
def compiled_runtime(nrows,nkeys,width,grid,fused):
    with tvm.target.Target('ascend') as target:
        return tilelang.compile(program(nrows,nkeys,width,grid,fused),target=target,pass_configs={'tl.enable_auto_schedule':False})


compiled = compiled_runtime


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--rows',type=int,default=6); p.add_argument('--keys',type=int,default=128)
    p.add_argument('--width',type=int,default=128); p.add_argument('--grid',type=int,default=16)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--fp32-weights',action='store_true')
    p.add_argument('--lower-only',action='store_true',help='emit untouched device source without an installed device runtime'); a=p.parse_args()
    args=(a.rows,a.keys,a.width,a.grid,not a.fp32_weights)
    if a.lower_only:
        with tvm.transform.PassContext(config={'tl.enable_auto_schedule':False}):
            lowered=tilelang.lower(program(*args),target='ascend',enable_device_compile=False)
        a.out.write_text(lowered.kernel_source)
    else:
        jit=compiled(*args); a.out.write_text(jit.get_kernel_source())
