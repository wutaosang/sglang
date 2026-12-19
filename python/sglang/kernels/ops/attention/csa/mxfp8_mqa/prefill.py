"""Unified Paged Prefill kernel (``mqa_prefill_kernel``) for Ascend 950.

Architecture (Ascend 950 white-box optimal, P0-P2):
- Visible-aware Flat 1D Split-N active-tile persistent scheduler across
  ``(group8, distinct_req, tile_256)``: eliminates tail-wave idle cores, multi-request
  causal zigzag imbalance, and heterogeneous-length stragglers (zero D2H sync,
  100% ACLGraph-compatible).
- Distinct-request deduplicated sweeps: within each 8-row group, each distinct request ID
  is scanned at most once using its maximum visible length across matching rows.
- 8 Q rows (2 x M256) reside in full 64 KiB L0A while processing consecutive tiles of a
  group, paired with 4-stage decoupled L1 K prefetch ring (``_K_STAGES = 4, _K_PREFETCH = 3``)
  of full P128 pages (``tile_n = 256``, zero half-page splitting) and 2-stage L0B +
  4-slot L0C ring (256 KiB).
- Strict hardware UB BANK-0 / BANK-1 partitioning:
    * dots = (2, 128, 128) fp32 (128 KiB UB, row stride = 512 B): slot 0 uses cols [0:64]
      (100% BANK 0), slot 1 uses cols [64:128] (100% BANK 1).
    * wf = (8, 64) fp32 bank-duplicated + result = (2, 256) fp32 for 512 B-aligned MTE3 writes.
- Pre-folded per-row effective visible bounds (``l0_0..l1_1``) fold both ``wr < nrows`` and
  ``rq == req_var`` outside the inner tile loop for minimal branch overhead.
"""
from functools import lru_cache

import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

_K_STAGES = 4
_K_PREFETCH = 3


def program(grid, fused=True, row_bytes=144, qs_row_major=True):
    if type(grid) is not int or grid < 1:
        raise ValueError('grid must be a positive integer')
    if type(fused) is not bool:
        raise ValueError('fused must be a bool')
    if row_bytes not in (132, 144):
        raise ValueError('row_bytes must be 144 (compressor r2.4) or 132')
    tile_n = 256
    nrows = T.dynamic('nrows')
    groups8 = (nrows + 7) // 8
    nwaves = (groups8 + grid - 1) // grid
    use_flat = groups8 <= 8 * grid
    dtype = 'float8_e4m3fn'
    wtype = 'bfloat16' if fused else 'float32'
    qs_shape = (nrows * 64, 2) if qs_row_major else (2, nrows * 64)

    @T.macro
    def load_k_tile(slot_l1, request, tile_idx, end, Table, CacheK, CacheSF, b, sb):
        logical = 2 * tile_idx
        T.ascend_wait_flag('MTE1_MTE2', slot_l1)
        for half in T.unroll(2):
            if (logical + half) * 128 < end:
                page = Table[request, logical + half]
                T.copy(
                    CacheK[page, :, :],
                    b[T.floormod(slot_l1, _K_STAGES), half * 128 : (half + 1) * 128, :],
                )
                T.copy(
                    CacheSF[page, :, :],
                    sb[T.floormod(slot_l1, _K_STAGES), half * 128 : (half + 1) * 128, :],
                )
        T.ascend_set_flag('MTE2_MTE1', slot_l1)

    @T.macro
    def consume_m256_const(bslot_c, wf_base_c, dots, wf, result):
        with T.SimdVF():
            mask = S.pset(32)
            col_off = bslot_c * 64
            r00 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r10 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r01 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            r11 = T.alloc_var('float32x64', init=S.vdup(T.float32(0), 'float32', mask))
            for h in T.serial(64):
                w0 = S.vld(wf[wf_base_c + bslot_c, h], 'BRC_B32')
                w1 = S.vld(wf[wf_base_c + 2 + bslot_c, h], 'BRC_B32')
                S.vmula(r00, S.vrelu(S.vld(dots[0, h, col_off]), mask), w0, mask)
                S.vmula(r10, S.vrelu(S.vld(dots[0, 64 + h, col_off]), mask), w1, mask)
                S.vmula(r01, S.vrelu(S.vld(dots[1, h, col_off]), mask), w0, mask)
                S.vmula(r11, S.vrelu(S.vld(dots[1, 64 + h, col_off]), mask), w1, mask)
            S.vsts(result[bslot_c, 0], r00, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 64], r01, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 128], r10, mask, 'NORM_B32')
            S.vsts(result[bslot_c, 192], r11, mask, 'NORM_B32')

    @T.macro
    def vec_step_m256(slot, row_base, wf_base_c, sid, col_h, l0, l1, dots, wf, result, Y):
        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 0 + slot)
        if (col_h < l0) | (col_h < l1):
            T.ascend_wait_flag('MTE3_V', slot)
            if slot == 0:
                consume_m256_const(0, wf_base_c, dots, wf, result)
            else:
                consume_m256_const(1, wf_base_c, dots, wf, result)
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)
            T.ascend_set_flag('V_MTE3', slot)
            T.ascend_wait_flag('V_MTE3', slot)
            if col_h < l0:
                n0 = T.min(128, l0 - col_h)
                T.copy(result[T.floormod(slot, 2), 0:n0], Y[row_base + 2 * sid + 0, col_h : col_h + n0])
            if col_h < l1:
                n1 = T.min(128, l1 - col_h)
                T.copy(result[T.floormod(slot, 2), 128 : 128 + n1], Y[row_base + 2 * sid + 1, col_h : col_h + n1])
            T.ascend_set_flag('MTE3_V', slot)
        else:
            T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + slot)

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
            # 128 KiB UB: BANK 0 (cols 0:64) vs BANK 1 (cols 64:128), 512 B row stride
            dots = T.alloc_shared((2, 128, 128), 'float32')
            with T.Cube():
                a = T.alloc_l1((2, 256, 128), dtype)
                sa = T.alloc_l1((2, 256, 2), 'uint16')
                la = T.alloc_l0a((2, 256, 128), dtype)
                lsa = T.alloc_l0a_sf(la)
                b = T.alloc_l1((_K_STAGES, 256, 128), dtype)
                sb = T.alloc_l1((_K_STAGES, 256, 2), 'uint16')
                lb = T.alloc_l0b((2, 4, 64, 128), dtype)
                lsb = T.alloc_l0b_sf(lb)
                c = T.alloc_l0c((4, 256, 64), 'float32')

                kprod = T.alloc_var('int32', init=0)
                kcons = T.alloc_var('int32', init=0)
                l0b_step = T.alloc_var('int32', init=0)
                pstep = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)
                req_var = T.alloc_var('int32', init=0)
                len_var = T.alloc_var('int32', init=0)
                hit0_var = T.alloc_var('int32', init=0)
                hit1_var = T.alloc_var('int32', init=0)
                seen_var = T.alloc_var('int32', init=0)
                q_loaded = T.alloc_var('int32', init=0)
                t_start = T.alloc_var('int32', init=0)
                t_end = T.alloc_var('int32', init=0)
                first_var = T.alloc_var('int32', init=0)
                stop_var = T.alloc_var('int32', init=0)
                count_var = T.alloc_var('int32', init=0)

                # Pass 1: count active 256-key tiles when Split-N balancing matters (groups8 <= 8 * grid).
                if use_flat:
                    for g_scan in T.serial(groups8):
                        row_s = 8 * g_scan
                        r1s = T.min(row_s + 1, nrows - 1)
                        r2s = T.min(row_s + 2, nrows - 1)
                        r3s = T.min(row_s + 3, nrows - 1)
                        r4s = T.min(row_s + 4, nrows - 1)
                        r5s = T.min(row_s + 5, nrows - 1)
                        r6s = T.min(row_s + 6, nrows - 1)
                        r7s = T.min(row_s + 7, nrows - 1)
                        rq0s = Requests[row_s]
                        same_s = (
                            (rq0s == Requests[r1s])
                            & (rq0s == Requests[r2s])
                            & (rq0s == Requests[r3s])
                            & (rq0s == Requests[r4s])
                            & (rq0s == Requests[r5s])
                            & (rq0s == Requests[r6s])
                            & (rq0s == Requests[r7s])
                        )
                        if same_s:
                            hi_s = T.max(
                                T.max(T.max(Visible[row_s], Visible[r1s]), T.max(Visible[r2s], Visible[r3s])),
                                T.max(T.max(Visible[r4s], Visible[r5s]), T.max(Visible[r6s], Visible[r7s])),
                            )
                            total_active = total_active + T.ceildiv(T.max(0, hi_s), tile_n)
                        else:
                            for sw_s in T.serial(T.min(8, nrows - row_s)):
                                req_var = Requests[row_s + sw_s]
                                seen_var = 0
                                for k in T.serial(sw_s):
                                    if Requests[row_s + k] == req_var:
                                        seen_var = 1
                                if seen_var == 0:
                                    len_var = 0
                                    for k in T.serial(T.min(8, nrows - row_s)):
                                        if Requests[row_s + k] == req_var:
                                            if Visible[row_s + k] > len_var:
                                                len_var = Visible[row_s + k]
                                    total_active = total_active + T.ceildiv(T.max(0, len_var), tile_n)

                    t_start = T.truncdiv(core * total_active, grid)
                    t_end = T.truncdiv((core + 1) * total_active, grid)

                T.ascend_set_flag('M_MTE1', 4)
                T.ascend_set_flag('MTE1_MTE2', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_set_flag('MTE1_MTE2', s)
                for s in T.unroll(2):
                    T.ascend_set_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_set_flag('FIX_M', s)

                # Pass 2: Flat-1D Split-N [t_start, t_end) for groups8 <= 8*grid, zigzag otherwise.
                for step in T.serial(T.if_then_else(use_flat, groups8, nwaves)):
                    g = T.if_then_else(
                        use_flat,
                        step,
                        step * grid + T.if_then_else(step % 2 == 0, core, grid - 1 - core),
                    )
                    active_g = T.if_then_else(
                        use_flat,
                        T.if_then_else(prefix < t_end, 1, 0),
                        T.if_then_else(g < groups8, 1, 0),
                    )
                    if active_g != 0:
                        row = 8 * g
                        r1 = T.min(row + 1, nrows - 1)
                        r2 = T.min(row + 2, nrows - 1)
                        r3 = T.min(row + 3, nrows - 1)
                        r4 = T.min(row + 4, nrows - 1)
                        r5 = T.min(row + 5, nrows - 1)
                        r6 = T.min(row + 6, nrows - 1)
                        r7 = T.min(row + 7, nrows - 1)
                        rq0 = Requests[row]
                        same = (
                            (rq0 == Requests[r1])
                            & (rq0 == Requests[r2])
                            & (rq0 == Requests[r3])
                            & (rq0 == Requests[r4])
                            & (rq0 == Requests[r5])
                            & (rq0 == Requests[r6])
                            & (rq0 == Requests[r7])
                        )
                        hi_vis = T.max(
                            T.max(T.max(Visible[row], Visible[r1]), T.max(Visible[r2], Visible[r3])),
                            T.max(T.max(Visible[r4], Visible[r5]), T.max(Visible[r6], Visible[r7])),
                        )
                        q_loaded = 0
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            if same:
                                req_var = rq0
                                len_var = hi_vis
                                hit0_var = 1
                                hit1_var = T.if_then_else(row + 4 < nrows, 1, 0)
                            else:
                                req_var = Requests[row + sweep]
                                seen_var = 0
                                for k in T.serial(sweep):
                                    if Requests[row + k] == req_var:
                                        seen_var = 1
                                len_var = 0
                                hit0_var = 0
                                hit1_var = 0
                                if seen_var == 0:
                                    for k in T.serial(T.min(8, nrows - row)):
                                        if Requests[row + k] == req_var:
                                            if Visible[row + k] > len_var:
                                                len_var = Visible[row + k]
                                            if k < 4:
                                                hit0_var = 1
                                            else:
                                                hit1_var = 1
                            rt = T.ceildiv(T.max(0, len_var), tile_n)
                            if use_flat:
                                first_var = T.max(0, t_start - prefix)
                                stop_var = T.min(rt, t_end - prefix)
                                prefix = prefix + rt
                                count_var = stop_var - first_var
                            else:
                                first_var = 0
                                count_var = rt
                            if count_var > 0:
                                if q_loaded == 0:
                                    T.ascend_wait_flag('MTE1_MTE2', 4)
                                    for p in T.unroll(2):
                                        qr = T.min(row + 4 * p, nrows - 1)
                                        m = T.min(4, nrows - qr) * 64
                                        T.copy(Q[qr * 64 : qr * 64 + m, :], a[p, :m, :])
                                        if qs_row_major:
                                            T.copy(QS[qr * 64 : qr * 64 + m, :], sa[p, :m, :])
                                        else:
                                            T.copy(QS[:, qr * 64 : qr * 64 + m], sa[p, :m, :], transpose=True)
                                    T.ascend_set_flag('MTE2_MTE1', 4)
                                    T.ascend_wait_flag('MTE2_MTE1', 4)
                                    T.ascend_wait_flag('M_MTE1', 4)
                                    for p in T.unroll(2):
                                        T.copy(a[p, :, :], la[p, :, :])
                                        T.copy(sa[p, :, :], lsa[p, :, :])
                                    T.ascend_set_flag('MTE1_MTE2', 4)
                                    T.ascend_set_flag('MTE1_M', 4)
                                    T.ascend_wait_flag('MTE1_M', 4)
                                    q_loaded = 1

                                for pre in T.serial(T.min(_K_PREFETCH, count_var)):
                                    kp = kprod % _K_STAGES
                                    kprod = kprod + 1
                                    load_k_tile(kp, req_var, first_var + pre, len_var, Table, CacheK, CacheSF, b, sb)

                                for it in T.serial(count_var):
                                    kc = kcons % _K_STAGES
                                    kcons = kcons + 1
                                    ks = l0b_step % 2
                                    l0b_step = l0b_step + 1
                                    T.ascend_wait_flag('MTE2_MTE1', kc)
                                    T.ascend_wait_flag('M_MTE1', ks)
                                    for ch in T.unroll(4):
                                        T.copy(
                                            b[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :],
                                            lb[T.floormod(ks, 2), ch, :, :],
                                        )
                                        T.copy(
                                            sb[T.floormod(kc, _K_STAGES), ch * 64 : ch * 64 + 64, :],
                                            lsb[T.floormod(ks, 2), ch, :, :],
                                        )
                                    T.ascend_set_flag('MTE1_MTE2', kc)
                                    T.ascend_set_flag('MTE1_M', ks)
                                    T.ascend_wait_flag('MTE1_M', ks)

                                    if it + _K_PREFETCH < count_var:
                                        kp = kprod % _K_STAGES
                                        kprod = kprod + 1
                                        load_k_tile(
                                            kp, req_var, first_var + it + _K_PREFETCH, len_var,
                                            Table, CacheK, CacheSF, b, sb,
                                        )

                                    col = (first_var + it) * tile_n
                                    if hit0_var != 0:
                                        for half in T.unroll(2):
                                            if col + half * 128 < len_var:
                                                slot = pstep % 2
                                                pstep = pstep + 1
                                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                                                for sub in T.unroll(2):
                                                    ch = half * 2 + sub
                                                    T.ascend_wait_flag('FIX_M', ch)
                                                    T.gemm_blockscaled(
                                                        la[0, :, :], lb[T.floormod(ks, 2), ch, :, :], c[ch, :, :],
                                                        lsa[0, :, :], lsb[T.floormod(ks, 2), ch, :, :],
                                                        transpose_B=True, clear_accum=True,
                                                    )
                                                    T.ascend_set_flag('M_FIX', ch)
                                                    T.ascend_wait_flag('M_FIX', ch)
                                                    T.dual_copy(
                                                        c[ch, :, :],
                                                        dots[sub, :, T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64],
                                                    )
                                                    T.ascend_set_flag('FIX_M', ch)
                                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot)
                                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot)
                                    if hit1_var != 0:
                                        for half in T.unroll(2):
                                            if col + half * 128 < len_var:
                                                slot = pstep % 2
                                                pstep = pstep + 1
                                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + slot)
                                                T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + slot)
                                                for sub in T.unroll(2):
                                                    ch = half * 2 + sub
                                                    T.ascend_wait_flag('FIX_M', ch)
                                                    T.gemm_blockscaled(
                                                        la[1, :, :], lb[T.floormod(ks, 2), ch, :, :], c[ch, :, :],
                                                        lsa[1, :, :], lsb[T.floormod(ks, 2), ch, :, :],
                                                        transpose_B=True, clear_accum=True,
                                                    )
                                                    T.ascend_set_flag('M_FIX', ch)
                                                    T.ascend_wait_flag('M_FIX', ch)
                                                    T.dual_copy(
                                                        c[ch, :, :],
                                                        dots[sub, :, T.floormod(slot, 2) * 64 : T.floormod(slot, 2) * 64 + 64],
                                                    )
                                                    T.ascend_set_flag('FIX_M', ch)
                                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0 + slot)
                                                T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 16 + slot)
                                    T.ascend_set_flag('M_MTE1', ks)
                        if q_loaded != 0:
                            T.ascend_set_flag('M_MTE1', 4)

                T.ascend_wait_flag('M_MTE1', 4)
                T.ascend_wait_flag('MTE1_MTE2', 4)
                for s in T.unroll(_K_STAGES):
                    T.ascend_wait_flag('MTE1_MTE2', s)
                for s in T.unroll(2):
                    T.ascend_wait_flag('M_MTE1', s)
                for s in T.unroll(4):
                    T.ascend_wait_flag('FIX_M', s)
                for s in T.unroll(2):
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + s)
                    T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 20 + s)

            with T.Vector():
                wb = T.alloc_shared((4, 64), wtype)
                wf = T.alloc_shared((8, 64), 'float32')
                result = T.alloc_shared((2, 256), 'float32')

                pstep = T.alloc_var('int32', init=0)
                total_active = T.alloc_var('int32', init=0)
                prefix = T.alloc_var('int32', init=0)
                req_var = T.alloc_var('int32', init=0)
                len_var = T.alloc_var('int32', init=0)
                hit0_var = T.alloc_var('int32', init=0)
                hit1_var = T.alloc_var('int32', init=0)
                seen_var = T.alloc_var('int32', init=0)
                q_loaded = T.alloc_var('int32', init=0)
                v00 = T.alloc_var('int32', init=0)
                v01 = T.alloc_var('int32', init=0)
                v10 = T.alloc_var('int32', init=0)
                v11 = T.alloc_var('int32', init=0)
                rq_v00 = T.alloc_var('int32', init=0)
                rq_v01 = T.alloc_var('int32', init=0)
                rq_v10 = T.alloc_var('int32', init=0)
                rq_v11 = T.alloc_var('int32', init=0)
                l0_0 = T.alloc_var('int32', init=0)
                l1_0 = T.alloc_var('int32', init=0)
                l0_1 = T.alloc_var('int32', init=0)
                l1_1 = T.alloc_var('int32', init=0)
                t_start = T.alloc_var('int32', init=0)
                t_end = T.alloc_var('int32', init=0)
                first_var = T.alloc_var('int32', init=0)
                stop_var = T.alloc_var('int32', init=0)
                count_var = T.alloc_var('int32', init=0)

                # Pass 1: count active 256-key tiles (must match Cube exactly).
                if use_flat:
                    for g_scan in T.serial(groups8):
                        row_s = 8 * g_scan
                        r1s = T.min(row_s + 1, nrows - 1)
                        r2s = T.min(row_s + 2, nrows - 1)
                        r3s = T.min(row_s + 3, nrows - 1)
                        r4s = T.min(row_s + 4, nrows - 1)
                        r5s = T.min(row_s + 5, nrows - 1)
                        r6s = T.min(row_s + 6, nrows - 1)
                        r7s = T.min(row_s + 7, nrows - 1)
                        rq0s = Requests[row_s]
                        same_s = (
                            (rq0s == Requests[r1s])
                            & (rq0s == Requests[r2s])
                            & (rq0s == Requests[r3s])
                            & (rq0s == Requests[r4s])
                            & (rq0s == Requests[r5s])
                            & (rq0s == Requests[r6s])
                            & (rq0s == Requests[r7s])
                        )
                        if same_s:
                            hi_s = T.max(
                                T.max(T.max(Visible[row_s], Visible[r1s]), T.max(Visible[r2s], Visible[r3s])),
                                T.max(T.max(Visible[r4s], Visible[r5s]), T.max(Visible[r6s], Visible[r7s])),
                            )
                            total_active = total_active + T.ceildiv(T.max(0, hi_s), tile_n)
                        else:
                            for sw_s in T.serial(T.min(8, nrows - row_s)):
                                req_var = Requests[row_s + sw_s]
                                seen_var = 0
                                for k in T.serial(sw_s):
                                    if Requests[row_s + k] == req_var:
                                        seen_var = 1
                                if seen_var == 0:
                                    len_var = 0
                                    for k in T.serial(T.min(8, nrows - row_s)):
                                        if Requests[row_s + k] == req_var:
                                            if Visible[row_s + k] > len_var:
                                                len_var = Visible[row_s + k]
                                    total_active = total_active + T.ceildiv(T.max(0, len_var), tile_n)

                    t_start = T.truncdiv(core * total_active, grid)
                    t_end = T.truncdiv((core + 1) * total_active, grid)

                T.ascend_set_flag('V_MTE2', 2)
                for s in T.unroll(2):
                    T.ascend_cross_core_set_flag(4, 'PIPE_V', 4 + s)
                    T.ascend_set_flag('MTE3_V', s)

                # Pass 2: Flat-1D Split-N [t_start, t_end) for groups8 <= 8*grid, zigzag otherwise.
                for step in T.serial(T.if_then_else(use_flat, groups8, nwaves)):
                    g = T.if_then_else(
                        use_flat,
                        step,
                        step * grid + T.if_then_else(step % 2 == 0, core, grid - 1 - core),
                    )
                    active_g = T.if_then_else(
                        use_flat,
                        T.if_then_else(prefix < t_end, 1, 0),
                        T.if_then_else(g < groups8, 1, 0),
                    )
                    if active_g != 0:
                        row = 8 * g
                        r1 = T.min(row + 1, nrows - 1)
                        r2 = T.min(row + 2, nrows - 1)
                        r3 = T.min(row + 3, nrows - 1)
                        r4 = T.min(row + 4, nrows - 1)
                        r5 = T.min(row + 5, nrows - 1)
                        r6 = T.min(row + 6, nrows - 1)
                        r7 = T.min(row + 7, nrows - 1)
                        rq0 = Requests[row]
                        same = (
                            (rq0 == Requests[r1])
                            & (rq0 == Requests[r2])
                            & (rq0 == Requests[r3])
                            & (rq0 == Requests[r4])
                            & (rq0 == Requests[r5])
                            & (rq0 == Requests[r6])
                            & (rq0 == Requests[r7])
                        )
                        hi_vis = T.max(
                            T.max(T.max(Visible[row], Visible[r1]), T.max(Visible[r2], Visible[r3])),
                            T.max(T.max(Visible[r4], Visible[r5]), T.max(Visible[r6], Visible[r7])),
                        )
                        q_loaded = 0
                        for sweep in T.serial(T.if_then_else(same, 1, T.min(8, nrows - row))):
                            if same:
                                req_var = rq0
                                len_var = hi_vis
                                hit0_var = 1
                                hit1_var = T.if_then_else(row + 4 < nrows, 1, 0)
                            else:
                                req_var = Requests[row + sweep]
                                seen_var = 0
                                for k in T.serial(sweep):
                                    if Requests[row + k] == req_var:
                                        seen_var = 1
                                len_var = 0
                                hit0_var = 0
                                hit1_var = 0
                                if seen_var == 0:
                                    for k in T.serial(T.min(8, nrows - row)):
                                        if Requests[row + k] == req_var:
                                            if Visible[row + k] > len_var:
                                                len_var = Visible[row + k]
                                            if k < 4:
                                                hit0_var = 1
                                            else:
                                                hit1_var = 1
                            rt = T.ceildiv(T.max(0, len_var), tile_n)
                            if use_flat:
                                first_var = T.max(0, t_start - prefix)
                                stop_var = T.min(rt, t_end - prefix)
                                prefix = prefix + rt
                                count_var = stop_var - first_var
                            else:
                                first_var = 0
                                count_var = rt
                            if count_var > 0:
                                if q_loaded == 0:
                                    v00 = Visible[T.min(row + 2 * sid + 0, nrows - 1)]
                                    v01 = Visible[T.min(row + 2 * sid + 1, nrows - 1)]
                                    v10 = Visible[T.min(row + 4 + 2 * sid + 0, nrows - 1)]
                                    v11 = Visible[T.min(row + 4 + 2 * sid + 1, nrows - 1)]
                                    rq_v00 = Requests[T.min(row + 2 * sid + 0, nrows - 1)]
                                    rq_v01 = Requests[T.min(row + 2 * sid + 1, nrows - 1)]
                                    rq_v10 = Requests[T.min(row + 4 + 2 * sid + 0, nrows - 1)]
                                    rq_v11 = Requests[T.min(row + 4 + 2 * sid + 1, nrows - 1)]
                                    T.ascend_wait_flag('V_MTE2', 2)
                                    for p in T.unroll(2):
                                        for qr in T.unroll(2):
                                            T.copy(
                                                W[T.min(row + 4 * p + 2 * sid + qr, nrows - 1), :],
                                                wb[2 * p + qr, :],
                                            )
                                    T.ascend_set_flag('MTE2_V', 2)
                                    T.ascend_wait_flag('MTE2_V', 2)
                                    with T.SimdVF():
                                        mask = S.pset(32)
                                        for idx in T.unroll(4):
                                            if fused:
                                                w = S.vmuls(
                                                    S.vcvt(S.vld(wb[idx, 0], 'UNPK_B16'), 'float32'),
                                                    weight_scale,
                                                    mask,
                                                )
                                            else:
                                                w = S.vld(wb[idx, 0])
                                            S.vsts(wf[2 * idx + 0, 0], w, mask, 'NORM_B32')
                                            S.vsts(wf[2 * idx + 1, 0], w, mask, 'NORM_B32')
                                    T.ascend_pipe_barrier('PIPE_V')
                                    q_loaded = 1

                                # Fold wr < nrows and request match into scalar bounds once per sweep.
                                l0_0 = T.if_then_else(
                                    (row + 2 * sid + 0 < nrows) & (same | (rq_v00 == req_var)),
                                    v00,
                                    0,
                                )
                                l1_0 = T.if_then_else(
                                    (row + 2 * sid + 1 < nrows) & (same | (rq_v01 == req_var)),
                                    v01,
                                    0,
                                )
                                l0_1 = T.if_then_else(
                                    (row + 4 + 2 * sid + 0 < nrows) & (same | (rq_v10 == req_var)),
                                    v10,
                                    0,
                                )
                                l1_1 = T.if_then_else(
                                    (row + 4 + 2 * sid + 1 < nrows) & (same | (rq_v11 == req_var)),
                                    v11,
                                    0,
                                )

                                for it in T.serial(count_var):
                                    col = (first_var + it) * tile_n
                                    if hit0_var != 0:
                                        for half in T.unroll(2):
                                            if col + half * 128 < len_var:
                                                slot = pstep % 2
                                                pstep = pstep + 1
                                                vec_step_m256(
                                                    slot, row, 0, sid, col + half * 128,
                                                    l0_0, l1_0, dots, wf, result, Y,
                                                )
                                    if hit1_var != 0:
                                        for half in T.unroll(2):
                                            if col + half * 128 < len_var:
                                                slot = pstep % 2
                                                pstep = pstep + 1
                                                vec_step_m256(
                                                    slot, row + 4, 4, sid, col + half * 128,
                                                    l0_1, l1_1, dots, wf, result, Y,
                                                )
                        if q_loaded != 0:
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
