"""Bound each independently issued half to N64 or N128; reduce and publish one logical tile."""
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def dynamic_program(grid, fused):
    if grid not in (8, 16, 28, 32):
        raise ValueError('unsupported grid')
    nrows, nkeys, pitch = T.dynamic('nrows'), T.dynamic('nkeys'), T.dynamic('pitch')
    groups = (nrows+3)//4
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'

    @T.macro
    def issue(width,half,p,hi,u,la,lb,c,lsa,lsb,dots):
        T.ascend_wait_flag('FIX_M',u)
        T.gemm_blockscaled(la[p,:,:],lb[hi,:width,:],c[u,:,:width],lsa[p,:,:],lsb[hi,:width,:],transpose_B=True,clear_accum=True)
        T.ascend_set_flag('M_FIX',u); T.ascend_wait_flag('M_FIX',u)
        if half==0:
            T.ascend_cross_core_wait_flag(4,'PIPE_FIX',6+p); T.ascend_cross_core_wait_flag(4,'PIPE_FIX',22+p)
        T.dual_copy(c[u,:,:width],dots[u,:,:width]); T.ascend_set_flag('FIX_M',u)

    @T.macro
    def consume(width,p,dots,wf,wb,result):
        with T.SimdVF():
            mask=S.pset(32)
            if width>=64:
                r0=T.alloc_var('float32x64',init=S.vdup(T.float32(0),'float32',mask))
            if width>=128:
                r1=T.alloc_var('float32x64',init=S.vdup(T.float32(0),'float32',mask))
            if width>=192:
                r2=T.alloc_var('float32x64',init=S.vdup(T.float32(0),'float32',mask))
            if width>=256:
                r3=T.alloc_var('float32x64',init=S.vdup(T.float32(0),'float32',mask))
            for h in T.serial(64):
                w=S.vld(wf[p,h],'BRC_B32') if fused else S.vld(wb[p,h],'BRC_B32')
                if width>=64:
                    S.vmula(r0,S.vrelu(S.vld(dots[2*p+0,h,0]),mask),w,mask)
                if width>=128:
                    S.vmula(r1,S.vrelu(S.vld(dots[2*p+0,h,64]),mask),w,mask)
                if width>=192:
                    S.vmula(r2,S.vrelu(S.vld(dots[2*p+1,h,0]),mask),w,mask)
                if width>=256:
                    S.vmula(r3,S.vrelu(S.vld(dots[2*p+1,h,64]),mask),w,mask)
            if width>=64:
                S.vsts(result[p,0],r0,mask,'NORM_B32')
            if width>=128:
                S.vsts(result[p,64],r1,mask,'NORM_B32')
            if width>=192:
                S.vsts(result[p,128],r2,mask,'NORM_B32')
            if width>=256:
                S.vsts(result[p,192],r3,mask,'NORM_B32')

    @T.prim_func
    def mqa_prefill_short_paired_bands(Q:T.Tensor((nrows*64,128),dtype), K:T.Tensor((nkeys,128),dtype),
                         QS:T.Tensor((2,nrows*64),'uint16'), KS:T.Tensor((2,nkeys),'uint16'),
                         W:T.Tensor((nrows,64),wtype), Starts:T.Tensor((nrows,),'int32'),
                         Ends:T.Tensor((nrows,),'int32'), Y:T.Tensor((nrows,pitch),'float32'),
                         weight_scale:T.float32):
        with T.MixedKernel(grid,sids=2) as (core,sid):
            dots=T.alloc_shared((4,64,128),'float32')
            with T.Cube():
                a=T.alloc_l1((2,128,128),dtype); sa=T.alloc_l1((2,128,2),'uint16')
                la=T.alloc_l0a((2,128,128),dtype); lsa=T.alloc_l0a_sf(la)
                b=T.alloc_l1((4,128,128),dtype); sb=T.alloc_l1((4,128,2),'uint16')
                lb=T.alloc_l0b((4,128,128),dtype); lsb=T.alloc_l0b_sf(lb)
                c=T.alloc_l0c((4,128,128),'float32')
                T.ascend_set_flag('M_MTE1',2); T.ascend_set_flag('MTE1_MTE2',2)
                for s in T.unroll(2):
                    T.ascend_set_flag('MTE1_MTE2',s); T.ascend_set_flag('M_MTE1',s)
                for s in T.unroll(4): T.ascend_set_flag('FIX_M',s)
                for g in T.serial(core,groups,grid):
                    row=4*g; r1=T.min(row+1,nrows-1); r2=T.min(row+2,nrows-1); r3=T.min(row+3,nrows-1)
                    b0=Starts[row]; b1=Starts[r1]; b2=Starts[r2]; b3=Starts[r3]
                    same=(b0==b1)&(b0==b2)&(b0==b3)
                    hi=T.max(T.max(Ends[row],Ends[r1]),T.max(Ends[r2],Ends[r3]))
                    # Seed/drain Q as one generation. No L0A slot can be
                    # overwritten before the last MMAD for this group.
                    T.ascend_wait_flag('MTE1_MTE2',2)
                    for p in T.unroll(2):
                        qr=T.min(row+2*p,nrows-1); m=T.min(2,nrows-qr)*64
                        T.copy(Q[qr*64:qr*64+m,:],a[p,:m,:]); T.copy(QS[:,qr*64:qr*64+m],sa[p,:m,:],transpose=True)
                    T.ascend_set_flag('MTE2_MTE1',2); T.ascend_wait_flag('MTE2_MTE1',2)
                    T.ascend_wait_flag('M_MTE1',2)
                    for p in T.unroll(2):
                        T.copy(a[p,:,:],la[p,:,:]); T.copy(sa[p,:,:],lsa[p,:,:])
                    T.ascend_set_flag('MTE1_MTE2',2); T.ascend_set_flag('MTE1_M',2); T.ascend_wait_flag('MTE1_M',2)
                    for sweep in T.serial(T.if_then_else(same,1,T.min(4,nrows-row))):
                        begin=T.if_then_else(same,b0,Starts[row+sweep]); end=T.if_then_else(same,hi,Ends[row+sweep]); length=end-begin
                        for it in T.serial(T.ceildiv(length,256)):
                            kslot=it%2; col=it*256; n=T.min(256,length-col)
                            T.ascend_wait_flag('MTE1_MTE2',kslot)
                            for half in T.unroll(2):
                                if half*128<n:
                                    hi=2*kslot+half; off=begin+col+half*128; nh=T.min(n-half*128,128)
                                    T.copy(K[off:off+nh,:],b[hi,:nh,:]); T.copy(KS[:,off:off+nh],sb[hi,:nh,:],transpose=True)
                            T.ascend_set_flag('MTE2_MTE1',kslot); T.ascend_wait_flag('MTE2_MTE1',kslot)
                            T.ascend_wait_flag('M_MTE1',kslot)
                            for half in T.unroll(2):
                                if half*128<n:
                                    hi=2*kslot+half
                                    if n-half*128>64:
                                        T.copy(b[hi,:,:],lb[hi,:,:]); T.copy(sb[hi,:,:],lsb[hi,:,:])
                                    else:
                                        T.copy(b[hi,:64,:],lb[hi,:64,:]); T.copy(sb[hi,:64,:],lsb[hi,:64,:])
                            T.ascend_set_flag('MTE1_MTE2',kslot); T.ascend_set_flag('MTE1_M',kslot); T.ascend_wait_flag('MTE1_M',kslot)
                            for p in T.unroll(2):
                                if (row+2*p<nrows) & (same | (p==sweep//2)):
                                    for half in T.unroll(2):
                                        if half*128<n:
                                            u=2*p+half; hi=2*kslot+half
                                            if n-half*128>64: issue(128,half,p,hi,u,la,lb,c,lsa,lsb,dots)
                                            else: issue(64,half,p,hi,u,la,lb,c,lsa,lsb,dots)
                                    T.ascend_cross_core_set_flag(4,'PIPE_FIX',4+p); T.ascend_cross_core_set_flag(4,'PIPE_FIX',20+p)
                            T.ascend_set_flag('M_MTE1',kslot)
                    T.ascend_set_flag('M_MTE1',2)
                T.ascend_wait_flag('M_MTE1',2); T.ascend_wait_flag('MTE1_MTE2',2)
                for s in T.unroll(2):
                    T.ascend_wait_flag('MTE1_MTE2',s); T.ascend_wait_flag('M_MTE1',s)
                for s in T.unroll(4): T.ascend_wait_flag('FIX_M',s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4,'PIPE_FIX',6+s); T.ascend_cross_core_wait_flag(4,'PIPE_FIX',22+s)
            with T.Vector():
                wb=T.alloc_shared((2,64),wtype); wf=T.alloc_shared((2,64),'float32'); result=T.alloc_shared((2,256),'float32')
                T.ascend_set_flag('V_MTE2',2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4,'PIPE_V',6+s); T.ascend_set_flag('MTE3_V',s)
                for g in T.serial(core,groups,grid):
                    row=4*g; r1=T.min(row+1,nrows-1); r2=T.min(row+2,nrows-1); r3=T.min(row+3,nrows-1)
                    b0=Starts[row]; b1=Starts[r1]; b2=Starts[r2]; b3=Starts[r3]
                    same=(b0==b1)&(b0==b2)&(b0==b3)
                    hi=T.max(T.max(Ends[row],Ends[r1]),T.max(Ends[r2],Ends[r3]))
                    wr0=T.min(row+sid,nrows-1); wr1=T.min(row+2+sid,nrows-1)
                    len0=Ends[wr0]-Starts[wr0]; len1=Ends[wr1]-Starts[wr1]
                    T.ascend_wait_flag('V_MTE2',2)
                    for p in T.unroll(2):
                        T.copy(W[T.min(row+p*2+sid,nrows-1),:],wb[p,:])
                    T.ascend_set_flag('MTE2_V',2); T.ascend_wait_flag('MTE2_V',2)
                    if fused:
                        with T.SimdVF():
                            mask=S.pset(32)
                            for p in T.unroll(2):
                                w=S.vcvt(S.vld(wb[p,0],'UNPK_B16'),'float32')
                                S.vsts(wf[p,0],S.vmuls(w,weight_scale,mask),mask,'NORM_B32')
                        T.ascend_pipe_barrier('PIPE_V')
                    for sweep in T.serial(T.if_then_else(same,1,T.min(4,nrows-row))):
                        begin=T.if_then_else(same,b0,Starts[row+sweep]); end=T.if_then_else(same,hi,Ends[row+sweep]); length=end-begin
                        for it in T.serial(T.ceildiv(length,256)):
                            col=it*256
                            for p in T.unroll(2):
                                if (row+2*p<nrows) & (same | (p==sweep//2)):
                                    T.ascend_cross_core_wait_flag(4,'PIPE_V',4+p)
                                    mine=T.if_then_else(p==0,len0,len1)
                                    if (row+2*p+sid<nrows) & (same | (2*p+sid==sweep)) & (col<mine):
                                        T.ascend_wait_flag('MTE3_V',p)
                                        if length-col>192: consume(256,p,dots,wf,wb,result)
                                        elif length-col>128: consume(192,p,dots,wf,wb,result)
                                        elif length-col>64: consume(128,p,dots,wf,wb,result)
                                        else: consume(64,p,dots,wf,wb,result)
                                        T.ascend_set_flag('V_MTE3',p); T.ascend_wait_flag('V_MTE3',p)
                                        n=T.min(256,mine-col); T.copy(result[p,:n],Y[row+2*p+sid,col:col+n]); T.ascend_set_flag('MTE3_V',p)
                                    T.ascend_cross_core_set_flag(4,'PIPE_V',6+p)
                    T.ascend_set_flag('V_MTE2',2)
                T.ascend_wait_flag('V_MTE2',2)
                for s in T.unroll(2): T.ascend_wait_flag('MTE3_V',s)
    return mqa_prefill_short_paired_bands


@tilelang.jit(target='ascend', pass_configs={'tl.enable_auto_schedule':False})
def compiled_dynamic(grid, fused):
    return dynamic_program(grid, fused)
