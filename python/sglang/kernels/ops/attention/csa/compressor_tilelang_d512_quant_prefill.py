"""CSA Compressor for D_c=512, tiled into eight 256-column projections per M tile."""

from functools import lru_cache

import torch
import torch.nn.functional as F
import torch_npu  # registers the NPU device with PyTorch
import tilelang
from tilelang.transform import PassConfigKey
import tilelang.ascend.language as T


def build_compressor(tokens, batch, pages, table_cols, tiles, comp_rows, use_kv_full, want_raw):
    """Build the BF16 fresh-prefill kernel for H=7196 and D_c=512."""
    H, D_c, block_size, num_cores, dtype = 7196, 512, 128, 32, "bfloat16"

    R = 2
    TILE_M = 256
    HALF_M = 128
    TILE_N = 256
    TILE_K = 192
    H_PAD = ((H + 63) // 64) * 64
    K_FULL = H_PAD // TILE_K
    TAIL_K = H_PAD % TILE_K
    L1_STAGES = 2
    INV_D = 1.0 / float(D_c)
    P2_ROWS = 16

    task_count = tiles * 8
    p2_count = tiles * 16
    state_rows = pages * block_size
    out_rows = max(comp_rows, 1)
    raw_rows = tokens if want_raw else 1

    @T.macro
    def load_rows(state, table, tile, batch, pos, dst, count):
        offset = T.alloc_var("int32", init=pos % block_size)
        first = T.alloc_var("int32", init=T.min(count, block_size - offset))
        block = table[batch, pos // block_size]
        src = block * block_size + offset
        T.copy(state[src : src + first, :], tile[dst : dst + first, :])
        if first < count:
            tail = count - first
            next_block = table[batch, (pos + first) // block_size]
            src2 = next_block * block_size
            T.copy(state[src2 : src2 + tail, :], tile[dst + first : dst + first + tail, :])

    @T.macro
    def pool_group(history, hrow, current, row, pool, g):
        with T.SimdVF():
            mask = T.simd.pset(32)
            for lane in T.Unroll(D_c // 64, explicit=True):
                col = lane * 64
                s0 = T.simd.vld(history[hrow, 2 * D_c + col])
                s1 = T.simd.vld(history[hrow + 1, 2 * D_c + col])
                s2 = T.simd.vld(current[row, 3 * D_c + col])
                s3 = T.simd.vld(current[row + 1, 3 * D_c + col])
                high = T.simd.vmax(T.simd.vmax(s0, s1, mask), T.simd.vmax(s2, s3, mask), mask)
                e0, e1 = T.simd.vexpdif(s0, high), T.simd.vexpdif(s1, high)
                e2, e3 = T.simd.vexpdif(s2, high), T.simd.vexpdif(s3, high)
                k0 = T.simd.vld(history[hrow, col])
                k1 = T.simd.vld(history[hrow + 1, col])
                k2 = T.simd.vld(current[row, D_c + col])
                k3 = T.simd.vld(current[row + 1, D_c + col])
                a = T.simd.vadd(T.simd.vmul(e0, k0, mask), T.simd.vmul(e1, k1, mask), mask)
                b = T.simd.vadd(T.simd.vmul(e2, k2, mask), T.simd.vmul(e3, k3, mask), mask)
                den = T.simd.vadd(T.simd.vadd(e0, e1, mask), T.simd.vadd(e2, e3, mask), mask)
                value = T.simd.vdiv(T.simd.vadd(a, b, mask), den, mask, precision="ftz_true")
                T.simd.vsts(pool[g, col], T.simd.vcvt(T.simd.vcvt(value, "bfloat16"), "float32"), mask)

    @T.macro
    def normalize(src, offset, weights, out, count, eps):
        with T.SimdVF():
            mask = T.simd.pset(32)
            one = T.simd.vdup(T.float32(1.0), "float32")
            for r in T.serial(count):
                x0 = T.simd.vld(src[r, offset + 0])
                x1 = T.simd.vld(src[r, offset + 64])
                x2 = T.simd.vld(src[r, offset + 128])
                x3 = T.simd.vld(src[r, offset + 192])
                x4 = T.simd.vld(src[r, offset + 256])
                x5 = T.simd.vld(src[r, offset + 320])
                x6 = T.simd.vld(src[r, offset + 384])
                x7 = T.simd.vld(src[r, offset + 448])
                ss0 = T.simd.vadd(T.simd.vmul(x0, x0, mask), T.simd.vmul(x1, x1, mask), mask)
                ss1 = T.simd.vadd(T.simd.vmul(x2, x2, mask), T.simd.vmul(x3, x3, mask), mask)
                ss2 = T.simd.vadd(T.simd.vmul(x4, x4, mask), T.simd.vmul(x5, x5, mask), mask)
                ss3 = T.simd.vadd(T.simd.vmul(x6, x6, mask), T.simd.vmul(x7, x7, mask), mask)
                sumsq = T.simd.vcadd(T.simd.vadd(T.simd.vadd(ss0, ss1, mask), T.simd.vadd(ss2, ss3, mask), mask), mask)
                mean = T.simd.vmuls(T.simd.vdupv(sumsq, mask), T.float32(INV_D), mask)
                inv = T.simd.vdiv(one, T.simd.vsqrt(T.simd.vadds(mean, eps, mask), mask), mask, precision="ftz_true")
                T.simd.vsts(out[r, 0], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x0, inv, mask), T.simd.vld(weights[0]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 64], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x1, inv, mask), T.simd.vld(weights[64]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 128], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x2, inv, mask), T.simd.vld(weights[128]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 192], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x3, inv, mask), T.simd.vld(weights[192]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 256], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x4, inv, mask), T.simd.vld(weights[256]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 320], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x5, inv, mask), T.simd.vld(weights[320]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 384], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x6, inv, mask), T.simd.vld(weights[384]), mask), "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 448], T.simd.vcvt(T.simd.vmul(T.simd.vmul(x7, inv, mask), T.simd.vld(weights[448]), mask), "bfloat16"), mask, dist="PK_B32")

    @T.macro
    def load_k(X, W_kv, W_gate, x_l1, w_l1, row, col, branch, slot):
        T.ascend_wait_flag("MTE1_MTE2", slot)
        T.copy(X[row : row + TILE_M, col : col + TILE_K], x_l1[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
        tile = (branch % 4) * TILE_N
        if branch < 4:
            T.copy(W_kv[tile : tile + TILE_N, col : col + TILE_K], w_l1[slot, :, :], l2_cache_ctrl="NORMAL_PERS")
        else:
            T.copy(W_gate[tile : tile + TILE_N, col : col + TILE_K], w_l1[slot, :, :], l2_cache_ctrl="NORMAL_PERS")
        T.ascend_set_flag("MTE2_MTE1", slot)

    @T.prim_func
    def main(
        X: T.Tensor((tokens + TILE_M, H_PAD), dtype),
        W_kv: T.Tensor((2 * D_c, H_PAD), dtype),
        W_gate: T.Tensor((2 * D_c, H_PAD), dtype),
        APE: T.Tensor((R, 2 * D_c), "float32"),
        NORM_W: T.Tensor((D_c,), "float32"),
        STATE_CACHE: T.Tensor((state_rows, 4 * D_c), "float32"),
        STATE_BLOCK_TABLE: T.Tensor((batch, table_cols), "int32"),
        CU_SEQLENS: T.Tensor((batch + 1,), "int32"),
        START_POS: T.Tensor((batch,), "int32"),
        TASK_META: T.Tensor((task_count, 4), "int32"),  # [b, m_out, valid_rows, n_branch]
        P2_META: T.Tensor((p2_count, 5), "int32"),       # [b, m_out, valid_rows, cmp_out_base, is_first]
        EPS: T.float32,
        CMP_KV: T.Tensor((out_rows, D_c), dtype),
        KV_RAW: T.Tensor((raw_rows, D_c), dtype),
    ):
        with T.MixedKernel(num_cores, sids=2) as (bx, sid):
            x_l1 = T.alloc_l1((L1_STAGES, TILE_M, TILE_K), dtype)
            w_l1 = T.alloc_l1((L1_STAGES, TILE_N, TILE_K), dtype)
            x_l1_tail = T.alloc_l1((TILE_M, TAIL_K), dtype)
            w_l1_tail = T.alloc_l1((TILE_N, TAIL_K), dtype)
            la = T.alloc_l0a((2, TILE_M, 64), dtype)
            lb = T.alloc_l0b((2, TILE_N, 64), dtype)
            l0c = T.alloc_l0c((TILE_M, TILE_N), "float32")  # 256KB

            ub_in = T.alloc_shared((HALF_M, TILE_N), "float32")
            ub_p2 = T.view(ub_in, (P2_ROWS, 4 * D_c), dtype="float32")
            ub_prev = T.alloc_shared((2, 4 * D_c), "float32")
            ub_pool = T.alloc_shared((P2_ROWS // R, D_c), "float32")
            ub_raw_out = T.alloc_shared((P2_ROWS, D_c), dtype)
            ub_cmp_out = T.alloc_shared((P2_ROWS // R, D_c), dtype)
            ub_ape = T.alloc_shared((R, 2 * D_c), "float32")
            ub_norm = T.alloc_shared((D_c,), "float32")

            with T.Cube():
                # Each M tile owns eight consecutive tasks. The upper four compute gates.
                if not use_kv_full or bx % 8 >= 4:
                    for block in T.Unroll(2, explicit=True):
                        T.ascend_set_flag("M_MTE1", block)
                    for s in T.Unroll(L1_STAGES):
                        T.ascend_set_flag("MTE1_MTE2", s)
                    T.ascend_set_flag("MTE1_MTE2", 2)
                    T.ascend_set_flag("FIX_M", 0)
                    for local_iter in T.serial(T.ceildiv(task_count, num_cores)):
                        task_idx = bx + local_iter * num_cores
                        if task_idx < task_count:
                            b = TASK_META[task_idx, 0]
                            m_out = TASK_META[task_idx, 1]
                            n_branch = TASK_META[task_idx, 3]
                            m_load = CU_SEQLENS[b] + m_out
                            if local_iter == 0:
                                for pf in T.Unroll(1, explicit=True):
                                    load_k(X, W_kv, W_gate, x_l1, w_l1, m_load, pf * TILE_K, n_branch, pf)
                            next_task = task_idx + num_cores
                            next_row = T.alloc_var("int32", init=0)
                            next_branch = T.alloc_var("int32", init=0)
                            if next_task < task_count:
                                next_row = CU_SEQLENS[TASK_META[next_task, 0]] + TASK_META[next_task, 1]
                                next_branch = TASK_META[next_task, 3]
                            for kt in T.serial(K_FULL):
                                slot = (local_iter * K_FULL + kt) % L1_STAGES
                                future = kt + 1
                                pf_slot = (local_iter * K_FULL + future) % L1_STAGES
                                if future < K_FULL:
                                    load_k(X, W_kv, W_gate, x_l1, w_l1, m_load, future * TILE_K, n_branch, pf_slot)
                                if future == K_FULL:
                                    T.ascend_wait_flag("MTE1_MTE2", 2)
                                    T.copy(X[m_load : m_load + TILE_M, K_FULL * TILE_K : H_PAD], x_l1_tail, l2_cache_ctrl="NOTALLOC_KEEP")
                                    tile = (n_branch % 4) * TILE_N
                                    if n_branch < 4:
                                        T.copy(W_kv[tile : tile + TILE_N, K_FULL * TILE_K : H_PAD], w_l1_tail, l2_cache_ctrl="NORMAL_PERS")
                                    else:
                                        T.copy(W_gate[tile : tile + TILE_N, K_FULL * TILE_K : H_PAD], w_l1_tail, l2_cache_ctrl="NORMAL_PERS")
                                    T.ascend_set_flag("MTE2_MTE1", 2)
                                if future >= K_FULL:
                                    if next_task < task_count:
                                        load_k(X, W_kv, W_gate, x_l1, w_l1, next_row, (future-K_FULL)*TILE_K, next_branch, pf_slot)
                                T.ascend_wait_flag("MTE2_MTE1", slot)
                                if kt == 0:
                                    T.ascend_wait_flag("FIX_M", 0)
                                for lane in T.Unroll(3, explicit=True):
                                    ls = (kt * 3 + lane) % 2
                                    T.ascend_wait_flag("M_MTE1", ls)
                                    T.copy(x_l1[slot, :, lane * 64 : (lane + 1) * 64], la[ls, :, :])
                                    T.copy(w_l1[slot, :, lane * 64 : (lane + 1) * 64], lb[ls, :, :])
                                    T.ascend_set_flag("MTE1_M", ls)
                                    T.ascend_wait_flag("MTE1_M", ls)
                                    T.gemm(la[ls, :, :], lb[ls, :, :], l0c, transpose_B=True, clear_accum=(kt == 0 and lane == 0), unit_flag_ctrl=2)
                                    T.ascend_set_flag("M_MTE1", ls)
                                T.ascend_set_flag("MTE1_MTE2", slot)
                            T.ascend_wait_flag("MTE2_MTE1", 2)
                            for lane in T.Unroll(2, explicit=True):
                                ls = (K_FULL * 3 + lane) % 2
                                T.ascend_wait_flag("M_MTE1", ls)
                                T.copy(x_l1_tail[:, lane * 64 : (lane + 1) * 64], la[ls, :, :])
                                T.copy(w_l1_tail[:, lane * 64 : (lane + 1) * 64], lb[ls, :, :])
                                T.ascend_set_flag("MTE1_M", ls)
                                T.ascend_wait_flag("MTE1_M", ls)
                                if lane == 1:
                                    T.gemm(la[ls, :, :], lb[ls, :, :], l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                                else:
                                    T.gemm(la[ls, :, :], lb[ls, :, :], l0c, transpose_B=True, clear_accum=False, unit_flag_ctrl=2)
                                T.ascend_set_flag("M_MTE1", ls)
                            T.ascend_set_flag("MTE1_MTE2", 2)
                            if local_iter > 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                            T.dual_copy(l0c, ub_in, unit_flag_ctrl=3)
                            T.ascend_set_flag("FIX_M", 0)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
                    if T.ceildiv(task_count, num_cores) > 0:
                        if bx < task_count:
                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 1)
                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 17)
                    T.ascend_wait_flag("FIX_M", 0)
                    for s in T.Unroll(L1_STAGES):
                        T.ascend_wait_flag("MTE1_MTE2", s)
                    T.ascend_wait_flag("MTE1_MTE2", 2)

                    for block in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag("M_MTE1", block)

            with T.Vector():
                T.copy(APE, ub_ape)
                T.copy(NORM_W, ub_norm)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                for wave in T.serial(T.ceildiv(task_count, num_cores)):
                    task = bx + wave * num_cores
                    if task < task_count and (not use_kv_full or bx % 8 >= 4):
                        b = TASK_META[task, 0]
                        branch = TASK_META[task, 3]
                        column = branch * TILE_N
                        row = TASK_META[task, 1] + sid * HALF_M
                        count = T.max(0, T.min(HALF_M, TASK_META[task, 2] - sid * HALF_M))
                        pos = START_POS[b] + row
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 0)
                        if count > 0:
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                for r in T.serial(count):
                                    for c in T.Unroll(TILE_N // 64, explicit=True):
                                        off = c * 64
                                        rounded = T.simd.vcvt(T.simd.vcvt(T.simd.vld(ub_in[r, off]), "bfloat16"), "float32")
                                        if branch >= 4:
                                            score = T.simd.vadd(rounded, T.simd.vld(ub_ape[(pos + r) % 2, (branch % 4) * TILE_N + off]), mask)
                                            T.simd.vsts(ub_in[r, off], score, mask)
                                        else:
                                            T.simd.vsts(ub_in[r, off], rounded, mask)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            within = pos % block_size
                            first = T.min(count, block_size - within)
                            block = STATE_BLOCK_TABLE[b, pos // block_size]
                            if block != 0:
                                start = block * block_size + within
                                T.copy(ub_in[:first, :], STATE_CACHE[start:start + first, column:column + TILE_N], l2_cache_ctrl="NORMAL_FV")
                            if first < count:
                                other = STATE_BLOCK_TABLE[b, (pos + first) // block_size]
                                if other != 0:
                                    start2 = other * block_size
                                    T.copy(ub_in[first:count, :], STATE_CACHE[start2:start2 + count - first, column:column + TILE_N], l2_cache_ctrl="NORMAL_FV")

                    # All 64 AIVs publish and wait before reading any other channel tile.
                    T.ascend_pipe_barrier("PIPE_MTE3")
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 8)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 8)
                    part = wave * num_cores * 2 + bx * 2 + sid
                    if part < p2_count:
                        if P2_META[part, 2] > 0:
                            b = P2_META[part, 0]
                            row = P2_META[part, 1]
                            count = P2_META[part, 2]
                            base = P2_META[part, 3]
                            pos = START_POS[b] + row
                            load_rows(STATE_CACHE, STATE_BLOCK_TABLE, ub_p2, b, pos, 0, count)
                            if pos >= 2:
                                load_rows(STATE_CACHE, STATE_BLOCK_TABLE, ub_prev, b, pos - 2, 0, 2)
                            T.ascend_set_flag("MTE2_V", 1)
                            T.ascend_wait_flag("MTE2_V", 1)
                            if pos < 2:
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    zero = T.simd.vdup(T.float32(0.0), "float32")
                                    neg = T.simd.vdup(T.float32(-1e30), "float32")
                                    for rr in T.Unroll(2, explicit=True):
                                        for c in T.Unroll(2 * D_c // 64, explicit=True):
                                            T.simd.vsts(ub_prev[rr, c * 64], zero, mask)
                                            T.simd.vsts(ub_prev[rr, 2 * D_c + c * 64], neg, mask)
                                T.ascend_pipe_barrier("PIPE_V")
                            groups = count // R
                            if groups > 0:
                                pool_group(ub_prev, 0, ub_p2, 0, ub_pool, 0)
                                for g in T.serial(1, groups):
                                    pool_group(ub_p2, R * g - R, ub_p2, R * g, ub_pool, g)
                                T.ascend_pipe_barrier("PIPE_V")
                                normalize(ub_pool, 0, ub_norm, ub_cmp_out, groups, EPS)
                            if want_raw:
                                normalize(ub_p2, D_c, ub_norm, ub_raw_out, count, EPS)
                            T.ascend_set_flag("V_MTE3", 1)
                            T.ascend_wait_flag("V_MTE3", 1)
                            if want_raw:
                                raw = CU_SEQLENS[b] + row
                                T.copy(ub_raw_out[:count, :], KV_RAW[raw:raw + count, :], l2_cache_ctrl="NOTALLOC_CI")
                            if groups > 0:
                                T.copy(ub_cmp_out[:groups, :], CMP_KV[base:base + groups, :], l2_cache_ctrl="NOTALLOC_CI")
                            T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_wait_flag("MTE3_V", 1)
                    if task < task_count and (not use_kv_full or bx % 8 >= 4):
                        T.ascend_cross_core_set_flag(4, "PIPE_V", 1)

    return main


def _compiled(device, tokens, batch, pages, cols, tiles, comp_rows, use_kv_full, want_raw):
    program = build_compressor(tokens, batch, pages, cols, tiles, comp_rows, use_kv_full, want_raw)
    return tilelang.compile(program, target="ascend",
                            pass_configs={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False})


def _metadata(lengths, device):
    # Each 256-row tile contributes eight projection tasks and sixteen 16-row
    # pooling tasks. Keep empty pooling slots so every wave reads its own tiles.
    tasks, parts, table, first_pages = [], [], [], []
    page_count = 1  # physical page zero is reserved
    columns = max((n + 127) // 128 for n in lengths)
    comp_base = 0
    for b, length in enumerate(lengths):
        pages = (length + 127) // 128
        first_pages.append(page_count)
        table.append(list(range(page_count, page_count + pages)) + [0] * (columns - pages))
        page_count += pages
        for row in range(0, length, 256):
            valid = min(256, length - row)
            tasks.extend([b, row, valid, branch] for branch in range(8))
            for offset in range(0, 256, 16):
                start = row + offset
                parts.append([b, start, max(0, min(16, length - start)),
                              comp_base + start // 2, int(start == 0)])
        comp_base += length // 2

    def tensor(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    return tensor(tasks), tensor(parts), tensor(table), first_pages, page_count


@torch.no_grad()
def csa_tilelang(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    w_wkv: torch.Tensor,
    w_wgate: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
    kv_full: torch.Tensor | None = None,
    want_raw: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return packed BF16 (kv_comp, kv_raw) for independent sequences starting at zero.

    x is [T,7196] and the two projection weights are [1024,7196], all BF16.
    cu_seqlens contains B+1 packed offsets on CPU or the input NPU.
    ape is [2,1024] and norm_w is [512], both used in FP32.
    kv_full, if supplied, is the precomputed [T,1024] KV projection before RMSNorm.
    It is rounded to BF16 and replaces the KV GEMM. The gate GEMM still uses x.
    kv_comp is [sum(length // 2),512]. kv_raw is [T,512] when requested, else None.
    Temporary cache pages and metadata belong to this call. No history is imported.
    """
    tokens, hidden = x.shape
    device = x.device

    ends = cu_seqlens.tolist()
    lengths = [end - start for start, end in zip(ends, ends[1:])]
    comp_rows = sum(n // 2 for n in lengths)
    if not tokens or (not comp_rows and not want_raw):
        return x.new_empty((0, 512)), x.new_empty((tokens, 512)) if want_raw else None

    with torch.npu.device(device):
        tasks, parts, table, first_pages, pages = _metadata(lengths, device)
        state = torch.empty((pages * 128, 2048), device=device, dtype=torch.float32)
        padded_gate = F.pad(w_wgate, (0, 7232 - hidden)).contiguous()
        if kv_full is None:
            padded_kv = F.pad(w_wkv, (0, 7232 - hidden)).contiguous()
        else:
            # Each sequence owns contiguous physical pages. Stage the supplied KV in
            # the same state columns as the fused projection and skip those Cube tasks.
            projected = kv_full.to(torch.bfloat16)
            for i, length in enumerate(lengths):
                if length:
                    row = first_pages[i] * 128
                    state[row:row + length, :1024].copy_(projected[ends[i]:ends[i + 1]])
            padded_kv = padded_gate  # unused weight argument in this specialization

        padded_x = F.pad(x, (0, 7232 - hidden, 0, 256)).contiguous()
        cmp_out = x.new_empty((max(comp_rows, 1), 512))
        raw_out = x.new_empty((tokens if want_raw else 1, 512))
        starts = torch.zeros(len(lengths), device=device, dtype=torch.int32)
        kernel = _compiled(device, tokens, len(lengths), pages, table.shape[1],
                           tasks.shape[0] // 8, comp_rows, kv_full is not None, want_raw)
        kernel(padded_x, padded_kv, padded_gate, ape.float().contiguous(), norm_w.float().contiguous(),
               state, table, cu_seqlens.to(device=device, dtype=torch.int32).contiguous(),
               starts, tasks, parts, float(norm_eps), cmp_out, raw_out)
        return cmp_out[:comp_rows], raw_out if want_raw else None
