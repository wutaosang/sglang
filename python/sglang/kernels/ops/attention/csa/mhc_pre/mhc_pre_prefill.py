"""Optimized Prefill TileLang kernel (v4) for the GLM-5.x iHC post + mHC pre + RMSNorm boundary.

Written for Ascend 950 (dav-3510) with H = 7168, 4 residual streams, 24 output routes, fp32 fn
[24, 4*H], post multiplier 2.0, soft-clamp limit 50000, and 20 Sinkhorn rounds. Used by
``mhc_pre.mhc_post_pre_full`` automatically when the token count meets
``SGLANG_GLM_MHC_TL_MIN_TOKENS`` (default 384); Decode and non-matching layers stay on the general
``mhc_pre_kernel`` in ``mhc_pre.py``.

Key optimizations over the general kernel (manual schedule, ``TL_ENABLE_AUTO_SCHEDULE=False``):
  - Wave-split execution overlapping Cube (AIC) GEMM of wave w with Vector (AIV) stage A of wave w+1.
  - 4-step pipelined stage A with half-row in-place residual update and deferred soft-clamp check.
  - 4/8-row interleaved 16-lane Sinkhorn chains to hide latency.
"""

import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.transform import PassConfigKey

H, R = 7168, 4
K = R * H
NOUT = 24  # 4 pre, 4 post, 16 comb
LIMIT = 50000.0  # layer_soft_clamp_limit
NB = 48  # B rows: 24 high + 24 low halves of phi
NC = H // 128  # chunks of 128 bf16 elements per route
ITERS = 20
TH = 3000.0  # below this |h|, bf16(LIMIT * tanh(w / LIMIT)) is w bit for bit
SLOT = 64  # one 256 B vector store slot

H2 = H // 2  # elements of a route in one half of a row
NC2 = NC // 2  # 128-element chunks of a route in one half
CP = 14  # chunks of a route in one piece of the slow path (4 pieces per row)
READY = [7, 6, 5, 4]  # AIV 0 -> its AIC: the wave's h is in GM (intra block flags)
DONE = [0, 1, 2, 3]  # AIC -> its AIVs: the wave's G is in GM
BAR_A = [6, 9, 10, 4]  # all AIVs: the wave's stage A is stored
BAR_D = [5, 3, 2, 1]  # all AIVs: every AIC has signalled DONE


@T.macro
def sigmoid(v):
    """1 / (1 + exp(-v)), precise exp and exact division."""
    one = T.simd.vdup(T.float32(1.0), "float32")
    den = T.simd.vadds(T.simd.vexp(T.simd.vneg(v), precision="ftz_false"), T.float32(1.0))
    return T.simd.vdiv(one, den, precision="exact")


@T.macro
def y_pass(hin_ub, rms_ub, gam_ub, Yub, pat_ub):
    """Yub = bf16(fp32(hin) * rms * fp32(gamma)); hin_ub holds the bf16 values of the sum pre*h."""
    with T.SimdVF():
        m_even = T.simd.vcmps(T.simd.vld(pat_ub[0]), T.float32(0.5), op="lt")
        rv = T.simd.vld(rms_ub[0], dist="BRC_B32")
        for c in T.serial(NC):
            hv = T.simd.vld(hin_ub[c * 128])
            gv = T.simd.vld(gam_ub[c * 128])
            f0 = T.simd.vmul(T.simd.vmul(T.simd.vcvt(hv, "float32", part=0), rv), T.simd.vcvt(gv, "float32", part=0))
            f1 = T.simd.vmul(T.simd.vmul(T.simd.vcvt(hv, "float32", part=1), rv), T.simd.vcvt(gv, "float32", part=1))
            n0 = T.simd.vcvt(f0, "bfloat16", part=0)
            n1 = T.simd.vcvt(f1, "bfloat16", part=1)
            T.simd.vsts(Yub[c * 128], T.simd.vsel(n0, n1, m_even))


@T.macro
def load_stage(HOUT, PHI2, x1, w1, st, m0, vm, kt, tk, blayout):
    """L1 stage st <- the A rows [m0, m0+vm) and B, K chunk kt (one GM->L1 pair of the pipeline)."""
    T.copy(HOUT[m0 : m0 + vm, kt * tk : (kt + 1) * tk], x1[st, 0:vm, :], l2_cache_ctrl="NORMAL_FV")
    if blayout == 0:
        T.copy(PHI2[0:NB, kt * tk : (kt + 1) * tk], w1[st, :, :], l2_cache_ctrl="NORMAL_FV")
    else:
        T.copy(PHI2[kt, 0:NB, 0:tk], w1[st, :, :], l2_cache_ctrl="NORMAL_FV")
    T.ascend_set_flag("MTE2_MTE1", st)


@T.macro
def clamp_route_h(RESub, Hub, post_ub, sq_r, mx, pr, c, roff, hoff, x0, x1, m_even, slow, acc):
    """Route at offset roff of the 128-element chunk c of a half row: h = bf16(res + post * x),
    the tanh form where slow; the squares of the bf16 values go into sq_r when acc (RESub and Hub
    may be the same buffer: each chunk is read before it is written)."""
    rv = T.simd.vld(RESub[roff + c * 128])
    w = T.simd.alloc_local((2,), "float32")  # vaxpy needs an lvalue register
    w[0] = T.simd.vcvt(rv, "float32", part=0)
    w[1] = T.simd.vcvt(rv, "float32", part=1)
    p = post_ub[pr]
    T.simd.vaxpy(w[0], x0, p)
    T.simd.vaxpy(w[1], x1, p)
    if mx is not None:
        mx[0] = T.simd.vmax(mx[0], T.simd.vabs(w[0]))
        mx[1] = T.simd.vmax(mx[1], T.simd.vabs(w[1]))
    if slow:
        lim = T.simd.vdup(T.float32(LIMIT), "float32")
        one = T.simd.vdup(T.float32(1.0), "float32")
        z0 = T.simd.vdiv(T.simd.vcvt(T.simd.vcvt(w[0], "bfloat16", part=0), "float32", part=0), lim, precision="exact")
        z1 = T.simd.vdiv(T.simd.vcvt(T.simd.vcvt(w[1], "bfloat16", part=0), "float32", part=0), lim, precision="exact")
        e0 = T.simd.vmins(T.simd.vexp(T.simd.vadd(z0, z0), precision="ftz_false"), T.float32(1.0e30))
        e1 = T.simd.vmins(T.simd.vexp(T.simd.vadd(z1, z1), precision="ftz_false"), T.float32(1.0e30))
        h0 = T.simd.vmul(T.simd.vdiv(T.simd.vsub(e0, one), T.simd.vadd(e0, one), precision="exact"), lim)
        h1 = T.simd.vmul(T.simd.vdiv(T.simd.vsub(e1, one), T.simd.vadd(e1, one), precision="exact"), lim)
        w[0] = T.simd.vsel(w[0], h0, T.simd.vcmps(T.simd.vabs(w[0]), T.float32(TH), op="lt"))
        w[1] = T.simd.vsel(w[1], h1, T.simd.vcmps(T.simd.vabs(w[1]), T.float32(TH), op="lt"))
    n0 = T.simd.vcvt(w[0], "bfloat16", part=0)
    n1 = T.simd.vcvt(w[1], "bfloat16", part=1)
    T.simd.vsts(Hub[hoff + c * 128], T.simd.vsel(n0, n1, m_even))
    if acc:
        f0 = T.simd.vcvt(n0, "float32", part=0)
        f1 = T.simd.vcvt(n1, "float32", part=1)
        T.simd.vmula(sq_r[0], f0, f0)
        T.simd.vmula(sq_r[1], f1, f1)


@T.macro
def zero2():
    s = T.simd.alloc_local((2,), "float32")
    s[0] = T.simd.vdup(T.float32(0.0), "float32")
    s[1] = T.simd.vdup(T.float32(0.0), "float32")
    return s


@T.macro
def rms_from(th, eps_ub, inv_n):
    """rms = 1 / sqrt(lane 0 of th * inv_n + eps), on every lane."""
    b = T.simd.vdupv(th)
    return T.simd.vdiv(
        T.simd.vdup(T.float32(1.0), "float32"),
        T.simd.vsqrt(
            T.simd.vadd(T.simd.vmuls(b, T.float32(inv_n)), T.simd.vld(eps_ub[0], dist="BRC_B32")),
            precision="ftz_false",
        ),
        precision="exact",
    )


@T.macro
def total_rms(th, sumsq_ub, rms_ub, eps_ub, inv_n, moff):
    """Store row sum-of-squares to sumsq_ub[SLOT] and rms to rms_ub[moff]."""
    tot = T.simd.vadd(th, T.simd.vdupv(T.simd.vld(sumsq_ub[0])))
    T.simd.vsts(sumsq_ub[SLOT], tot)
    T.simd.vsts(rms_ub[moff], rms_from(tot, eps_ub, inv_n))


@T.macro
def clamp_half(RESub, Xub, Hub, post_ub, pat_ub, sumsq_ub, rms_ub, eps_ub, half, poff, roff, xoff, moff):
    """Half 0 / 1 of one row (NC2 chunks of every route)."""
    with T.SimdVF():
        m_even = T.simd.vcmps(T.simd.vld(pat_ub[0]), T.float32(0.5), op="lt")
        s = [zero2() for _ in range(R)]
        mx = zero2()
        for c in T.serial(NC2):
            xv = T.simd.vld(Xub[xoff + c * 128])
            x0 = T.simd.vcvt(xv, "float32", part=0)
            x1 = T.simd.vcvt(xv, "float32", part=1)
            for r in [0, 1, 2, 3]:
                clamp_route_h(
                    RESub, Hub, post_ub, s[r], mx, poff + r, c, roff + r * H2, roff + r * H2, x0, x1, m_even, False, True
                )
        t = [T.simd.vadd(T.simd.vcadd(s[r][0]), T.simd.vcadd(s[r][1])) for r in range(R)]
        th = T.simd.vadd(T.simd.vadd(t[0], t[1]), T.simd.vadd(t[2], t[3]))
        mh = T.simd.vcmax(T.simd.vmax(mx[0], mx[1]))
        if half == 0:
            T.simd.vsts(sumsq_ub[0], th)
            T.simd.vsts(sumsq_ub[6 * SLOT], mh)
        else:
            total_rms(th, sumsq_ub, rms_ub, eps_ub, 1.0 / K, moff)
            T.simd.vsts(sumsq_ub[7 * SLOT], T.simd.vmax(mh, T.simd.vdupv(T.simd.vld(sumsq_ub[6 * SLOT]))))


@T.macro
def slow_path(t, RES, X, POST, HOUT, RMSW, post_ub, pat_ub, hin_ub, gam_ub, sumsq_ub, srms_ub, eps_ub):
    """The tanh path for a row whose fast result was clamped."""
    T.copy(POST[t, 0:R], post_ub[32 : 32 + R])
    for p in [0, 1, 2, 3]:  # 4 pieces of every route: H // (CP * 128)
        c0 = p * CP * 128
        if p > 0:
            T.ascend_set_flag("MTE3_MTE2", 7)
            T.ascend_wait_flag("MTE3_MTE2", 7)
        for r in [0, 1, 2, 3]:
            T.copy(RES[t, r * H + c0 : r * H + c0 + CP * 128], hin_ub[r * CP * 128 : (r + 1) * CP * 128])
        T.copy(X[t, c0 : c0 + CP * 128], gam_ub[0 : CP * 128])
        T.ascend_set_flag("MTE2_S", 7)
        T.ascend_wait_flag("MTE2_S", 7)
        with T.SimdVF():
            m_even = T.simd.vcmps(T.simd.vld(pat_ub[0]), T.float32(0.5), op="lt")
            s = [zero2() for _ in range(R)]
            for c in T.serial(CP):
                xv = T.simd.vld(gam_ub[c * 128])
                x0 = T.simd.vcvt(xv, "float32", part=0)
                x1 = T.simd.vcvt(xv, "float32", part=1)
                for r in [0, 1, 2, 3]:
                    clamp_route_h(
                        hin_ub, hin_ub, post_ub, s[r], None, 32 + r, c, r * CP * 128, r * CP * 128, x0, x1, m_even, True, True
                    )
            for r in [0, 1, 2, 3]:
                ps = T.simd.vadd(T.simd.vcadd(s[r][0]), T.simd.vcadd(s[r][1]))
                if p == 0:
                    T.simd.vsts(sumsq_ub[(2 + r) * SLOT], ps)
                else:
                    T.simd.vsts(sumsq_ub[(2 + r) * SLOT], T.simd.vadd(T.simd.vld(sumsq_ub[(2 + r) * SLOT]), ps))
        T.ascend_set_flag("V_MTE3", 7)
        T.ascend_wait_flag("V_MTE3", 7)
        for r in [0, 1, 2, 3]:
            T.copy(hin_ub[r * CP * 128 : (r + 1) * CP * 128], HOUT[t, r * H + c0 : r * H + c0 + CP * 128])
    with T.SimdVF():
        tot = T.simd.vadd(
            T.simd.vadd(T.simd.vld(sumsq_ub[2 * SLOT]), T.simd.vld(sumsq_ub[3 * SLOT])),
            T.simd.vadd(T.simd.vld(sumsq_ub[4 * SLOT]), T.simd.vld(sumsq_ub[5 * SLOT])),
        )
        T.simd.vsts(srms_ub[0], rms_from(tot, eps_ub, 1.0 / K))
    T.ascend_set_flag("V_MTE3", 7)
    T.ascend_wait_flag("V_MTE3", 7)
    T.copy(srms_ub[0:8], RMSW[t, 0:8])
    T.ascend_set_flag("MTE3_S", 7)
    T.ascend_wait_flag("MTE3_S", 7)


@T.macro
def load_half(SRC, DST, t, off, half):
    for r in [0, 1, 2, 3]:
        T.copy(SRC[t, r * H + half * H2 : r * H + (half + 1) * H2], DST[off + r * H2 : off + (r + 1) * H2])


@T.macro
def load_step(RES, X, POST, res_ub, x_ub, post_ub, t, half, b):
    for r in [0, 1, 2, 3]:
        T.copy(
            RES[t, r * H + half * H2 : r * H + (half + 1) * H2],
            res_ub[b * (K // 2) + r * H2 : b * (K // 2) + (r + 1) * H2],
        )
    T.copy(X[t, half * H2 : (half + 1) * H2], x_ub[b * H2 : (b + 1) * H2])
    T.copy(POST[t, 0:R], post_ub[b * 8 : b * 8 + R])  # 32 B per slot: MTE2 requires 32 B aligned UB address
    T.ascend_set_flag("MTE2_S", b)


@T.macro
def stage_a_wave(
    lo, rows, RES, X, POST, HOUT, RMSW, res_ub, x_ub, post_ub, pat_ub, sumsq_ub, rms_ub, eps_ub, hin_ub, gam_ub, srms_ub, sid, D
):
    t0 = lo + sid
    nsteps = 2 * rows
    for b in [0, 1, 2, 3][:D]:
        if b < nsteps:
            load_step(RES, X, POST, res_ub, x_ub, post_ub, t0 + 2 * (b // 2), b % 2, b)
    for cyc in T.serial((nsteps + D - 1) // D):
        for b in [0, 1, 2, 3][:D]:
            q = cyc * D + b
            if q < nsteps:
                i = (D // 2) * cyc + b // 2
                half = b % 2
                t = t0 + 2 * i
                T.ascend_wait_flag("MTE2_S", b)
                clamp_half(
                    res_ub, x_ub, res_ub, post_ub, pat_ub, sumsq_ub, rms_ub, eps_ub, half, b * 8, b * (K // 2), b * H2, b * SLOT
                )
                if half == 1:
                    T.ascend_set_flag("V_S", 1)
                if half == 0:
                    if i > 0:
                        T.ascend_wait_flag("V_S", 1)
                        if sumsq_ub[7 * SLOT] >= T.float32(TH):
                            slow_path(
                                t - 2, RES, X, POST, HOUT, RMSW, post_ub, pat_ub, hin_ub, gam_ub, sumsq_ub, srms_ub, eps_ub
                            )
                T.ascend_set_flag("V_MTE3", b)
                T.ascend_wait_flag("V_MTE3", b)
                for r in [0, 1, 2, 3]:
                    T.copy(
                        res_ub[b * (K // 2) + r * H2 : b * (K // 2) + (r + 1) * H2],
                        HOUT[t, r * H + half * H2 : r * H + (half + 1) * H2],
                    )
                if half == 1:
                    T.copy(rms_ub[b * SLOT : b * SLOT + 8], RMSW[t, 0:8])
                T.ascend_set_flag("MTE3_MTE2", b)
                T.ascend_wait_flag("MTE3_MTE2", b)
                if q + D < nsteps:
                    load_step(RES, X, POST, res_ub, x_ub, post_ub, t + 2 * (D // 2), half, b)
    if rows > 0:
        T.ascend_wait_flag("V_S", 1)
        if sumsq_ub[7 * SLOT] >= T.float32(TH):
            slow_path(
                t0 + 2 * (rows - 1), RES, X, POST, HOUT, RMSW, post_ub, pat_ub, hin_ub, gam_ub, sumsq_ub, srms_ub, eps_ub
            )
        T.ascend_set_flag("MTE3_S", 0)
        T.ascend_wait_flag("MTE3_S", 0)


@T.macro
def sinkhorn_rows(g_ub, rmsb_ub, alpha_ub, base_ub, eps_ub, idx_ub, pre_ub, pn_ub, cb_ub, nb, sv):
    """Gates + Sinkhorn for nb rows interleaved in one SimdVF."""
    with T.SimdVF():
        ir1 = T.simd.vld(idx_ub[0 * SLOT])
        ir2 = T.simd.vld(idx_ub[1 * SLOT])
        ir3 = T.simd.vld(idx_ub[2 * SLOT])
        ic1 = T.simd.vld(idx_ub[3 * SLOT])
        ic2 = T.simd.vld(idx_ub[4 * SLOT])
        ic3 = T.simd.vld(idx_ub[5 * SLOT])
        ie8 = T.simd.vld(idx_ub[6 * SLOT])
        ie4 = T.simd.vld(idx_ub[7 * SLOT])
        ib1 = T.simd.vld(idx_ub[8 * SLOT])
        ib2 = T.simd.vld(idx_ub[9 * SLOT])
        ib3 = T.simd.vld(idx_ub[10 * SLOT])
        ib0 = T.simd.vld(idx_ub[11 * SLOT])
        hc = T.simd.vld(eps_ub[4], dist="BRC_B32")
        al = T.simd.vld(alpha_ub[0])
        base = T.simd.vld(base_ub[0])
        cs = T.simd.alloc_local((2 * nb,), "float32")
        for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
            acc = T.simd.alloc_local((1,), "float32")
            acc[0] = T.simd.vadd(T.simd.vld(g_ub[(r * sv) * NB]), T.simd.vld(g_ub[(r * sv) * NB + 24]))
            for q in T.serial(sv - 1):
                acc[0] = T.simd.vadd(
                    acc[0],
                    T.simd.vadd(T.simd.vld(g_ub[(r * sv + q + 1) * NB]), T.simd.vld(g_ub[(r * sv + q + 1) * NB + 24])),
                )
            m = T.simd.vmul(acc[0], T.simd.vld(rmsb_ub[r * 8], dist="BRC_B32"))
            pre = T.simd.vadd(sigmoid(T.simd.vadd(T.simd.vmul(m, T.simd.vselr(al, ib0)), base)), hc)
            T.simd.vsts(pre_ub[r * SLOT], pre)
            pn = T.simd.vmuls(sigmoid(T.simd.vadd(T.simd.vmul(m, T.simd.vselr(al, ib1)), base)), T.float32(2.0))
            T.simd.vsts(pn_ub[r * SLOT], T.simd.vselr(pn, ie4))
            cs[2 * r] = T.simd.vselr(T.simd.vadd(T.simd.vmul(m, T.simd.vselr(al, ib2)), base), ie8)
        for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
            mr = T.simd.vmax(
                T.simd.vmax(cs[2 * r], T.simd.vselr(cs[2 * r], ir1)),
                T.simd.vmax(T.simd.vselr(cs[2 * r], ir2), T.simd.vselr(cs[2 * r], ir3)),
            )
            e = T.simd.vexp(T.simd.vsub(cs[2 * r], mr), precision="ftz_false")
            cs[2 * r + 1] = T.simd.vadd(
                T.simd.vadd(T.simd.vadd(e, T.simd.vselr(e, ir1)), T.simd.vselr(e, ir2)), T.simd.vselr(e, ir3)
            )
            cs[2 * r] = T.simd.vadd(T.simd.vdiv(e, cs[2 * r + 1], precision="exact"), hc)
        for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
            cs[2 * r + 1] = T.simd.vadd(
                T.simd.vadd(T.simd.vadd(cs[2 * r], T.simd.vselr(cs[2 * r], ic1)), T.simd.vselr(cs[2 * r], ic2)),
                T.simd.vselr(cs[2 * r], ic3),
            )
            cs[2 * r] = T.simd.vdiv(cs[2 * r], T.simd.vadd(cs[2 * r + 1], hc), precision="exact")
        for it in T.serial(ITERS - 1):
            for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
                cs[2 * r + 1] = T.simd.vadd(
                    T.simd.vadd(T.simd.vadd(cs[2 * r], T.simd.vselr(cs[2 * r], ir1)), T.simd.vselr(cs[2 * r], ir2)),
                    T.simd.vselr(cs[2 * r], ir3),
                )
                cs[2 * r] = T.simd.vdiv(cs[2 * r], T.simd.vadd(cs[2 * r + 1], hc), precision="exact")
                cs[2 * r + 1] = T.simd.vadd(
                    T.simd.vadd(T.simd.vadd(cs[2 * r], T.simd.vselr(cs[2 * r], ic1)), T.simd.vselr(cs[2 * r], ic2)),
                    T.simd.vselr(cs[2 * r], ic3),
                )
                cs[2 * r] = T.simd.vdiv(cs[2 * r], T.simd.vadd(cs[2 * r + 1], hc), precision="exact")
        for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
            T.simd.vsts(cb_ub[r * SLOT], cs[2 * r])


@T.macro
def hin_chunk_h(RESub, hin_ub, ps, sq, roff, hoff, m_even):
    hv = T.simd.vld(RESub[roff])
    a = T.simd.alloc_local((2,), "float32")
    a[0] = T.simd.vmul(T.simd.vcvt(hv, "float32", part=0), ps[0])
    a[1] = T.simd.vmul(T.simd.vcvt(hv, "float32", part=1), ps[0])
    for r in [1, 2, 3]:
        hv = T.simd.vld(RESub[roff + r * H2])
        T.simd.vmula(a[0], T.simd.vcvt(hv, "float32", part=0), ps[r])
        T.simd.vmula(a[1], T.simd.vcvt(hv, "float32", part=1), ps[r])
    n0 = T.simd.vcvt(a[0], "bfloat16", part=0)
    n1 = T.simd.vcvt(a[1], "bfloat16", part=1)
    T.simd.vsts(hin_ub[hoff], T.simd.vsel(n0, n1, m_even))
    f0 = T.simd.vcvt(n0, "float32", part=0)
    f1 = T.simd.vcvt(n1, "float32", part=1)
    T.simd.vmula(sq[0], f0, f0)
    T.simd.vmula(sq[1], f1, f1)


@T.macro
def hin_half(RESub, hin_ub, pre_ub, sumsq_ub, rms_ub, eps_ub, pat_ub, rb, half):
    boff = half * (K // 2)
    with T.SimdVF():
        m_even = T.simd.vcmps(T.simd.vld(pat_ub[0]), T.float32(0.5), op="lt")
        ps = [T.simd.vld(pre_ub[rb * SLOT + r], dist="BRC_B32") for r in range(R)]
        sa = zero2()
        sb = zero2()
        for c2 in T.serial(NC2 // 2):
            hin_chunk_h(RESub, hin_ub, ps, sa, boff + c2 * 256, half * H2 + c2 * 256, m_even)
            hin_chunk_h(RESub, hin_ub, ps, sb, boff + c2 * 256 + 128, half * H2 + c2 * 256 + 128, m_even)
        ta = T.simd.vadd(T.simd.vcadd(sa[0]), T.simd.vcadd(sa[1]))
        tb = T.simd.vadd(T.simd.vcadd(sb[0]), T.simd.vcadd(sb[1]))
        th = T.simd.vadd(ta, tb)
        if half == 0:
            T.simd.vsts(sumsq_ub[0], th)
        else:
            total_rms(th, sumsq_ub, rms_ub, eps_ub, 1.0 / H, 0)


@T.macro
def stage_d_wave(
    lo, rows, G, HOUT, RMSW, Y, POSTN, COMB, GAMMA, res_ub, x_ub, hin_ub, gam_ub, g_ub, rmsb_ub,
    alpha_ub, base_ub, eps_ub, idx_ub, pat_ub, pre_ub, pn_ub, cb_ub, sumsq_ub, rms_ub, sid, nb, sv, sp, tm, TT,
):
    T.copy(GAMMA[0:H], gam_ub)
    t0 = lo + sid
    for half in [0, 1]:
        load_half(HOUT, res_ub, t0, half * (K // 2), half)
    T.ascend_set_flag("MTE2_S", 2)
    T.ascend_set_flag("MTE2_S", 3)
    for i in T.serial(rows):
        t = t0 + 2 * i
        tn = t + 2
        if i % nb == 0:
            if i > 0:
                T.ascend_set_flag("MTE3_S", 4)
                T.ascend_wait_flag("MTE3_S", 4)
            for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
                tr = T.min(t + 2 * r, TT - 1)
                for q in T.serial(sv):
                    T.copy(G[(tr // tm * sp + q) * tm + tr % tm, 0:NB], g_ub[(r * sv + q) * NB : (r * sv + q + 1) * NB])
                T.copy(RMSW[tr, 0:8], rmsb_ub[r * 8 : r * 8 + 8])
            T.ascend_set_flag("MTE2_S", 4)
            T.ascend_wait_flag("MTE2_S", 4)
            sinkhorn_rows(g_ub, rmsb_ub, alpha_ub, base_ub, eps_ub, idx_ub, pre_ub, pn_ub, cb_ub, nb, sv)
            T.ascend_set_flag("V_MTE3", 4)
            T.ascend_wait_flag("V_MTE3", 4)
            for r in [0, 1, 2, 3, 4, 5, 6, 7][:nb]:
                if i + r < rows:
                    T.copy(pn_ub[r * SLOT : r * SLOT + R], POSTN[t + 2 * r, 0:R])
                    T.copy(cb_ub[r * SLOT : r * SLOT + 16], COMB[t + 2 * r, 0:16])
        for half in [0, 1]:
            T.ascend_wait_flag("MTE2_S", 2 + half)
            hin_half(res_ub, hin_ub, pre_ub, sumsq_ub, rms_ub, eps_ub, pat_ub, i % nb, half)
            T.ascend_set_flag("V_MTE2", 2 + half)
            T.ascend_wait_flag("V_MTE2", 2 + half)
            if i + 1 < rows:
                load_half(HOUT, res_ub, tn, half * (K // 2), half)
                T.ascend_set_flag("MTE2_S", 2 + half)
        if i > 0:
            T.ascend_set_flag("MTE3_S", 2)
            T.ascend_wait_flag("MTE3_S", 2)
        y_pass(hin_ub, rms_ub, gam_ub, x_ub, pat_ub)
        T.ascend_set_flag("V_MTE3", 2)
        T.ascend_wait_flag("V_MTE3", 2)
        T.copy(x_ub[0:H], Y[t, 0:H])
    if rows > 0:
        T.ascend_set_flag("MTE3_S", 2)
        T.ascend_wait_flag("MTE3_S", 2)


# Fixed (sp=4, nb=4) avoids compiling 5 separate (sp, nb) variants across prefill lengths
# while staying within ~1-5% of dynamic selection from T=384 to T=8192 (and faster at T=1536).
_PREFILL_SP = 4
_PREFILL_NB = 4


def build(ng=32, tm=64, tk=512, stages=2, blayout=0, sp=_PREFILL_SP, waves=2, nb=_PREFILL_NB, depth=4):
    assert waves in (1, 2, 3, 4) and nb in (4, 8) and depth in (2, 4), (waves, nb, depth)
    T_total = T.dynamic("T_total")
    T_pad = T.dynamic("T_pad")
    nk = K // tk
    cp = -(-nk // sp)
    sv = min(sp, -(-nk // cp))

    @T.prim_func
    def prefill_kernel(
        X: T.Tensor((T_total, H), "bfloat16"),
        RES: T.Tensor((T_total, K), "bfloat16"),
        POST: T.Tensor((T_total, R), "float32"),
        PHI2: T.Tensor((NB, K) if blayout == 0 else (nk, NB, tk), "bfloat16"),
        G: T.Tensor((T_pad, NB), "float32"),
        RMSW: T.Tensor((T_pad, 8), "float32"),
        IDX: T.Tensor((12 * SLOT,), "int32"),
        PAT: T.Tensor((128,), "bfloat16"),
        ALPHA: T.Tensor((3,), "float32"),
        BASE: T.Tensor((NOUT,), "float32"),
        GAMMA: T.Tensor((H,), "bfloat16"),
        HOUT: T.Tensor((T_total, K), "bfloat16"),
        Y: T.Tensor((T_total, H), "bfloat16"),
        POSTN: T.Tensor((T_total, R), "float32"),
        COMB: T.Tensor((T_total, 16), "float32"),
        NORM_EPS: T.float32,
        HC_EPS: T.float32,
    ):
        with T.MixedKernel(ng, sids=2) as (bx, sid):
            nt = T.ceildiv(T_total, tm)
            tsw = T.ceildiv(nt, waves)
            nw = T.min(waves, nt)
            rpg_w = T.ceildiv(tsw * tm, ng)
            with T.Cube():
                x1 = T.alloc_l1((stages, tm, tk), "bfloat16")
                w1 = T.alloc_l1((stages, NB, tk), "bfloat16")
                l0c = T.alloc_l0c((tm, NB), "float32")
                for w in [0, 1, 2, 3][:waves]:
                    j0 = w * tsw * sp
                    j1 = T.min(nt, (w + 1) * tsw) * sp
                    it0 = T.max(T.ceildiv(j0 - bx, ng), 0)
                    cnt = T.max(T.ceildiv(j1 - bx, ng) - it0, 0)
                    if w < nw:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", READY[w])
                        for it in T.serial(cnt):
                            job = bx + (it0 + it) * ng
                            m0 = job // sp * tm
                            vm = T.min(tm, T_total - m0)
                            c0 = job % sp * cp
                            c1 = T.min(nk, c0 + cp)
                            if c0 < c1:
                                for p in T.serial(stages):
                                    if c0 + p < c1:
                                        load_stage(HOUT, PHI2, x1, w1, p, m0, vm, c0 + p, tk, blayout)
                                for kk in T.serial(c1 - c0):
                                    kt = c0 + kk
                                    st_ = kk % stages
                                    T.ascend_wait_flag("MTE2_MTE1", st_)
                                    last = kt == c1 - 1
                                    T.gemm(
                                        x1[st_, :, :], w1[st_, :, :], l0c, transpose_B=True,
                                        clear_accum=(kk == 0), unit_flag_ctrl=3 if last else 2,
                                    )
                                    T.ascend_set_flag("MTE1_MTE2", st_)
                                    T.ascend_wait_flag("MTE1_MTE2", st_)
                                    nxt = kt + stages
                                    if nxt < c1:
                                        load_stage(HOUT, PHI2, x1, w1, st_, m0, vm, nxt, tk, blayout)
                                T.copy(
                                    l0c[0:tm, 0:NB], G[job * tm : (job + 1) * tm, 0:NB],
                                    unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV",
                                )
                                T.ascend_set_flag("FIX_M", 0)
                                T.ascend_wait_flag("FIX_M", 0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", DONE[w])
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", DONE[w] + 16)
            with T.Vector():
                res_ub = T.alloc_shared((depth * K // 2,), "bfloat16")
                x_ub = T.alloc_shared((depth * H2,), "bfloat16")
                hin_ub = T.alloc_shared((H,), "bfloat16")
                gam_ub = T.alloc_shared((H,), "bfloat16")
                idx_ub = T.alloc_shared((12 * SLOT,), "int32")
                pat_ub = T.alloc_shared((128,), "bfloat16")
                alpha_ub = T.alloc_shared((SLOT,), "float32")
                base_ub = T.alloc_shared((SLOT,), "float32")
                eps_ub = T.alloc_shared((SLOT,), "float32")
                post_ub = T.alloc_shared((SLOT,), "float32")
                g_ub = T.alloc_shared((nb * sv * NB,), "float32")
                rmsb_ub = T.alloc_shared((nb * 8,), "float32")
                sumsq_ub = T.alloc_shared((8 * SLOT,), "float32")
                rms_ub = T.alloc_shared((depth * SLOT,), "float32")
                srms_ub = T.alloc_shared((SLOT,), "float32")
                pre_ub = T.alloc_shared((nb * SLOT,), "float32")
                pn_ub = T.alloc_shared((nb * SLOT,), "float32")
                cb_ub = T.alloc_shared((nb * SLOT,), "float32")
                T.copy(IDX[0 : 12 * SLOT], idx_ub)
                T.copy(PAT[0:128], pat_ub)
                T.fill(alpha_ub, 0.0)
                T.fill(base_ub, 0.0)
                T.copy(BASE[0:NOUT], base_ub[0:NOUT])
                alpha_ub[0] = ALPHA[0]
                alpha_ub[1] = ALPHA[1]
                alpha_ub[2] = ALPHA[2]
                eps_ub[0] = NORM_EPS
                eps_ub[4] = HC_EPS
                T.ascend_pipe_barrier("PIPE_ALL")
                for w in [0, 1, 2, 3][:waves]:
                    if w < nw:
                        lo = w * tsw * tm + bx * rpg_w
                        n = T.max(T.min(rpg_w, T_total - lo), 0)
                        rows_a = (n + 1 - sid) // 2
                        if rows_a > 0:
                            stage_a_wave(
                                lo, rows_a, RES, X, POST, HOUT, RMSW, res_ub, x_ub, post_ub,
                                pat_ub, sumsq_ub, rms_ub, eps_ub, hin_ub, gam_ub, srms_ub, sid, depth,
                            )
                        T.ascend_sync_inter_arrive("PIPE_MTE3", BAR_A[w])
                        T.ascend_sync_inter_wait("PIPE_MTE3", BAR_A[w])
                        if sid == 0:
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", READY[w])
                for w in [0, 1, 2, 3][:waves]:
                    if w < nw:
                        lo = w * tsw * tm + bx * rpg_w
                        n = T.max(T.min(rpg_w, T_total - lo), 0)
                        rows_d = (n + 1 - sid) // 2
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", DONE[w])
                        T.ascend_sync_inter_arrive("PIPE_MTE2", BAR_D[w])
                        T.ascend_sync_inter_wait("PIPE_MTE2", BAR_D[w])
                        if rows_d > 0:
                            stage_d_wave(
                                lo, rows_d, G, HOUT, RMSW, Y, POSTN, COMB, GAMMA, res_ub, x_ub,
                                hin_ub, gam_ub, g_ub, rmsb_ub, alpha_ub, base_ub, eps_ub, idx_ub, pat_ub,
                                pre_ub, pn_ub, cb_ub, sumsq_ub, rms_ub, sid, nb, sv, sp, tm, T_total,
                            )

    return prefill_kernel


_kernels = {}
_cache = {}
SLOTS = 128  # enough to hold all 78 GLM-5.x layers without thrashing
_phi_slots = {}
_layout_slots = {}


def _key(t):
    try:
        version = t._version
    except RuntimeError:
        version = None
    return (t.data_ptr(), tuple(t.shape), version, t.device)


def split_phi(phi):
    """[48, K] bf16: rows 0..23 high part of HF32-rounded phi, 24..47 low part."""
    key = _key(phi)
    hit = _phi_slots.get(key)
    if hit is not None:
        return hit[1]
    sb = phi.view(torch.int32) & 0x80000000
    bits = phi.view(torch.int32) & 0x7FFFFFFF
    hf = (sb | ((bits + 0x0FFF + ((bits >> 13) & 1)) & 0xFFFFE000)).view(torch.float32)
    hi = hf.to(torch.bfloat16)
    lo = (hf - hi.float()).to(torch.bfloat16)
    out = torch.cat((hi, lo)).contiguous()
    if len(_phi_slots) >= SLOTS:
        _phi_slots.clear()
    _phi_slots[key] = (phi, out)
    return out


def phi_layout(phi2, tk, blayout):
    if blayout == 0:
        return phi2
    key = _key(phi2) + (tk,)
    hit = _layout_slots.get(key)
    if hit is None:
        if len(_layout_slots) >= SLOTS:
            _layout_slots.clear()
        hit = (phi2, phi2.view(NB, K // tk, tk).permute(1, 0, 2).contiguous())
        _layout_slots[key] = hit
    return hit[1]


def index_table(device):
    key = ("idx", device)
    if key not in _cache:
        lane = torch.arange(SLOT, dtype=torch.int32)
        idx = torch.empty(12, SLOT, dtype=torch.int32)
        for k in range(3):
            idx[k] = (lane & ~3) | ((lane + k + 1) & 3)
            idx[3 + k] = ((((lane >> 2) + k + 1) & 3) << 2) | (lane & 3)
        idx[6] = (lane + 8) & 63
        idx[7] = (lane + 4) & 63
        for k in range(3):
            idx[8 + k] = k + 1
        idx[11] = 0
        _cache[key] = (
            idx.view(-1).to(device),
            torch.tensor([0.0, 1.0] * 64, dtype=torch.bfloat16, device=device),
        )
    return _cache[key]


def _extras(phi, tokens, tm, tk, blayout, sp, device):
    idx, pat = index_table(device)
    rows = -(-tokens // tm) * sp * tm
    # Allocate per call (stream-ordered) so concurrent streams and NPU graph
    # capture never share mutable workspace buffers.
    g = torch.empty((rows, NB), dtype=torch.float32, device=device)
    rmsw = torch.empty((rows, 8), dtype=torch.float32, device=device)
    return phi_layout(split_phi(phi), tk, blayout), g, rmsw, idx, pat


def compile_kernel(prim_func, name=f"v4_s{_PREFILL_SP}_b{_PREFILL_NB}", auto=False):
    prim_func = prim_func.with_attr("global_symbol", "mhc_tl_" + name)
    t0 = time.time()
    k = tilelang.compile(
        prim_func, out_idx=None, target="ascend", pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto}
    )
    print(f"[mhc_pre_prefill:{name}] compiled in {time.time() - t0:.0f}s", flush=True)
    return k


def _get_kernel(sp=_PREFILL_SP, nb=_PREFILL_NB, ng=32, tm=64, tk=512, stages=2, blayout=0, waves=2, depth=4):
    key = (ng, tm, tk, stages, blayout, sp, waves, nb, depth)
    if key not in _kernels:
        _kernels[key] = compile_kernel(
            build(ng=ng, tm=tm, tk=tk, stages=stages, blayout=blayout, sp=sp, waves=waves, nb=nb, depth=depth),
            name=f"v4_s{sp}_b{nb}",
            auto=False,
        )
    return _kernels[key]


def fused(x, res3, post, phi, alpha, base, gamma, norm_eps=1e-5, hc_eps=1e-6):
    """Run the optimized prefill v4 kernel; returns (h, y_norm, post_next, comb)."""
    tokens = x.shape[0]
    device = x.device
    h = torch.empty(tokens, K, dtype=torch.bfloat16, device=device)
    y = torch.empty(tokens, H, dtype=torch.bfloat16, device=device)
    post_next = torch.empty(tokens, R, dtype=torch.float32, device=device)
    comb = torch.empty(tokens, 16, dtype=torch.float32, device=device)
    ng, tm, tk, blayout, waves = 32, 64, 512, 0, 2
    ex = _extras(phi, tokens, tm, tk, blayout, _PREFILL_SP, device)
    _get_kernel(_PREFILL_SP, _PREFILL_NB, ng=ng, tm=tm, tk=tk, blayout=blayout, waves=waves)(
        x, res3.view(tokens, K), post, *ex, alpha, base, gamma, h, y, post_next, comb, float(norm_eps), float(hc_eps)
    )
    return h, y, post_next, comb


_gamma_bf16 = {}  # _key(weight) -> (weight, bf16 copy)


def try_fused(
    x, residual, post_mix, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
    hc_post_mult_value, clamp, sinkhorn_eps, sinkhorn_iters, rmsnorm_weight, rmsnorm_eps,
):
    """Run v4 and return the 6-slot ``mhc_post_pre_full`` tuple, or ``None`` if ineligible."""
    tokens, hidden = x.shape
    fp, bf = torch.float32, torch.bfloat16
    device = x.device
    if (
        tokens < 1
        or hidden != H
        or device.type != "npu"
        or rmsnorm_weight is None
        or x.dtype != bf or not x.is_contiguous() or x.data_ptr() % 32
        or residual.device != device or residual.dtype != bf
        or tuple(residual.shape) != (tokens, R, H) or not residual.is_contiguous() or residual.data_ptr() % 32
        or post_mix.device != device or post_mix.dtype != fp
        or tuple(post_mix.shape) != (tokens, R) or not post_mix.is_contiguous() or post_mix.data_ptr() % 32
        or fn.device != device or fn.ndim != 2 or tuple(fn.shape) != (NOUT, K)
        or fn.dtype != fp or not fn.is_contiguous() or fn.data_ptr() % 32
        or hc_scale.device != device or hc_scale.dtype != fp or hc_scale.ndim != 1 or hc_scale.numel() < 3
        or hc_base.device != device or hc_base.dtype != fp or hc_base.ndim != 1 or hc_base.numel() < NOUT
        or rmsnorm_weight.device != device or rmsnorm_weight.ndim != 1
        or rmsnorm_weight.numel() != H or rmsnorm_weight.dtype not in (bf, fp)
        or (float(hc_post_mult_value), float(clamp), int(sinkhorn_iters)) != (2.0, LIMIT, ITERS)
        or float(sinkhorn_eps) != float(hc_pre_eps)
        or float(rms_eps) != float(rmsnorm_eps)
    ):
        return None
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, residual, post_mix, fn, hc_scale, hc_base, rmsnorm_weight)
    ):
        return None
    gamma = rmsnorm_weight
    if gamma.dtype != bf:
        key = _key(gamma)
        hit = _gamma_bf16.get(key)
        if hit is None or hit[0] is not gamma:
            if len(_gamma_bf16) >= SLOTS:
                _gamma_bf16.clear()
            hit = (gamma, gamma.detach().to(bf).contiguous())
            _gamma_bf16[key] = hit
        gamma = hit[1]
    elif not gamma.is_contiguous():
        gamma = gamma.contiguous()
    with torch.npu.device(device):
        new_residual, y_normed, post, comb = fused(
            x, residual, post_mix, fn.detach(), hc_scale.detach()[:3].contiguous(),
            hc_base.detach()[:NOUT].contiguous(), gamma,
            norm_eps=float(rmsnorm_eps), hc_eps=float(hc_pre_eps),
        )
    return new_residual.view(tokens, R, hidden), None, post, comb.view(tokens, R, R), None, y_normed
