"""BF16 and MXFP8 compressor decode for Ascend 950DT 9582. Build and invoke with build_kernel()."""

import os

from functools import lru_cache

import torch
import torch_npu  # noqa: F401 -- registers the NPU device.
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

F32, BF16, I32 = "float32", "bfloat16", "int32"
MAX_FIXED_Q = 8


@T.macro
def load_history_row(Ring, rows, slot, start, age, ring_rows, dim):
    pos = start - (3 - age)
    if pos >= 0:
        T.copy(
            Ring[slot, pos % ring_rows, :], rows[age, :]
        )
    else:
        T.fill(rows[age, : 2 * dim], 0.0)
        T.fill(rows[age, 2 * dim :], -float("inf"))


@T.macro
def pool_overlap_and_normalize(cached, bias, value, gamma, output, dim, eps, first):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        acc = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
        for chunk in T.serial(dim // 64):
            c = chunk * 64
            logits = S.alloc_local((4,), F32)
            for j in T.unroll(4):
                logits[j] = S.vadd(
                    S.vld(cached[first + j, (2 + j // 2) * dim + c], "NORM"),
                    S.vld(bias[j % 2, (j // 2) * dim + c], "NORM"),
                    mask,
                )
            maximum = S.vmax(S.vmax(logits[0], logits[1], mask), S.vmax(logits[2], logits[3], mask), mask)
            for j in T.unroll(4):
                logits[j] = S.vexp(S.vsub(logits[j], maximum, mask), mask)
            # Add in temporal order. Reassociation can flip BF16 rounding before MXFP8 packing.
            denom = S.vadd(logits[0], logits[1], mask)
            denom = S.vadd(S.vadd(denom, logits[2], mask), logits[3], mask)
            inv = S.vdiv(S.vdup(T.float32(1), F32, mask), denom, mask)
            total = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
            for j in T.unroll(4):
                total = S.vadd(
                    total,
                    S.vmul(
                        S.vld(cached[first + j, (j // 2) * dim + c], "NORM"),
                        S.vmul(logits[j], inv, mask),
                        mask,
                    ),
                    mask,
                )
            acc = S.vadd(acc, S.vmul(total, total, mask), mask)
            S.vsts(value[c], total, mask, "NORM_B32")
        S.mem_bar("VST_VLD")
        sq = S.vdupv(S.vcadd(acc, mask), mask, pos="POS_LOWEST")
        mean = S.vmuls(sq, T.float32(1.0 / dim), mask)
        rms = S.vsqrt(S.vadds(mean, T.float32(eps), mask), mask, precision="ftz_false")
        scale = S.vdiv(S.vdup(T.float32(1), F32, mask), rms, mask)
        for chunk in T.serial(dim // 64):
            c = chunk * 64
            y = S.vmul(
                S.vmul(S.vld(value[c], "NORM"), scale, mask),
                S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask),
                mask,
            )
            S.vsts(output[c], S.vcvt(y, BF16, mask), mask, "PK_B32")


@T.macro
def encode_vector_row(src, data, scales, src_offset, scale_offset, dim):
    # A 256-byte load covers four contiguous groups of 32 BF16 values.
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        lanes = T.reinterpret("uint32x64", S.vci(0, T.int32))
        one = S.pset(32, "PAT_VL1")
        for chunk in T.serial(dim // 128):
            raw = S.vld(src[src_offset + 128 * chunk])
            even = S.vcvt(raw, T.float32, part=0)
            odd = S.vcvt(raw, T.float32, part=1)
            maxima16 = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
            left, right = S.vdintlv(maxima16, maxima16)
            maxima = S.vmax(left, right)
            sf = S.vmuls(S.vmaxs(maxima, 1e-4), 1.0 / 448.0)
            bits = T.reinterpret("uint32x64", sf)
            # Ceiling of log2(sf), biased by 127 for UE8M0.
            exponent = S.vshrs(S.vadds(bits, T.uint32(0x007FFFFF)), T.uint32(23))
            inverse = T.reinterpret("float32x64", S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23))
            inv = S.vselr(inverse, S.vshrs(lanes, 4))
            q0 = S.vcvt(S.vmul(even, inv), T.float8_e4m3fn, part=0)
            q1 = S.vcvt(S.vmul(odd, inv), T.float8_e4m3fn, part=1)
            packed = S.vor(T.reinterpret("uint32x64", q0), T.reinterpret("uint32x64", q1))
            keep = S.vcmps(S.vselr(maxima, S.vshrs(lanes, 4)), 0.0, op="gt")
            packed = S.vsel(packed, S.vdup(0, T.uint32), keep)
            S.vsts(data[128 * chunk], T.reinterpret("uint8x256", packed), full, dist="PK_B32", extent=128)
            # The four low exponent bytes belong to this 128-element vector.
            word = T.reinterpret("uint32x64", S.vpack(S.vpack(exponent)))
            S.vsts(
                T.view(scales, (scale_offset // 4 + dim // 128,), "uint32")[scale_offset // 4 + chunk],
                word, one, "ONEPT_B32",
            )


@T.macro
def encode_row(src, dest, dim, stride):
    encode_vector_row(src, dest, dest, 0, dim, dim)


def _scale_words(scale, dtype):
    if scale.storage_offset() % 2:
        scale = scale.clone()
    return scale.view(dtype)


@lru_cache(maxsize=16)
def build_kernel(
    max_reqs,
    hidden,
    dim,
    slots,
    capacity=None,
    cache_rows=None,
    eps=1e-6,
    *,
    max_T=None,
    max_q_len=None,
    weight_dtype=0,
    quant_mode=0,
    want_raw=None,
):
    """Set max_q_len=q and T=B*q to specialize a fixed Decode/MTP length from 1 to 8."""
    if weight_dtype not in (0, 1) or quant_mode not in (0, 1):
        raise ValueError("invalid quantization mode")
    if want_raw not in (None, 0):
        raise ValueError("decode only writes raw KV to the ring; use want_raw=0 or omit it")
    mx = bool(weight_dtype)
    packed = bool(quant_mode)
    operand = "float8_e4m3fn" if mx else BF16
    cache_type = "uint8" if packed else BF16
    stride = dim + dim // 32 if packed else dim
    if (
        dim not in (128, 512)
        or hidden != 7168
        or cache_rows is None
        or cache_rows < 0
        or cache_rows % 128 != 0
        or (capacity is not None and capacity < 3)
        or (max_q_len is not None and (max_q_len < 1 or (capacity is not None and max_q_len > capacity - 2)))
    ):
        raise ValueError("expected H=7168, D=128/512, capacity >= 3 and q <= capacity-2")
    wide = dim == 512

    @lru_cache(maxsize=16)
    def schedule(batch, total, width, dest_width, bound, online, ring_rows, has_ape, has_used):
        # Each segment is at most bound. Equality proves fixed strides without reading Cu.
        uniform = bound <= MAX_FIXED_Q and total == batch * bound
        # Keep the whole request in UB through q=8, including ragged TND batches.
        tile_q = bound if bound <= MAX_FIXED_Q else 6
        tiles = (bound + tile_q - 1) // tile_q
        idx_count = 3 * tile_q
        fast_batch = uniform and batch in (1, 2, 4, 8, 16, 32)
        online_fixed = fast_batch and wide and online
        # These two q=6 shapes were faster with separate reads in both paired sweeps.
        gather_k = online_fixed and not (tile_q == 6 and batch in (1, 4))
        single_token = gather_k and tile_q == 1
        bf16_fixed = fast_batch and not wide and not mx and not packed
        dual_vector = online_fixed or (wide and batch == 32 and uniform and mx and packed and not online)

        # Encode complete 128-element stripes. Preserve the measured q=6 small-batch split.
        q6 = uniform and tile_q == 6
        vectors = total * hidden // 128
        workers = 48 if q6 and batch <= 2 else next(n for n in range(64, 0, -1) if vectors % n == 0)
        # With one token, four 1792-element stripes avoid tiny concurrent scale writes.
        if online_fixed and total == 1:
            workers = 4
        # Cap activation scratch when 32 requests of eight rows share the UB with reduction.
        stripes_per_worker = 2 if total == 256 and online_fixed else 1
        stripe = total * hidden // (workers * stripes_per_worker)
        source_type = BF16 if online else operand
        m_rows = (total + 15) // 16 * 16
        n_col = dim // 2
        candidate_tiles = q6 and (dim, batch) in (
            (128, 8),
            (128, 16),
            (128, 32),
            (512, 1),
            (512, 8),
            (512, 16),
            (512, 32),
        )
        tile_rows = 32 if m_rows % 32 == 0 else 16
        k_l1 = 128 if wide else 256
        if candidate_tiles:
            tile_rows = 64 if m_rows % 64 == 0 else m_rows
            k_l1 = 128
        if wide and packed and not mx and q6 and batch == 32:
            tile_rows = 192
        mx_tile_k = 128
        if online_fixed or (wide and packed and mx and not online and uniform and batch in (16, 32)):
            tile_rows = m_rows
            mx_tile_k = 256
        if bf16_fixed:
            tile_rows = m_rows
            k_l1 = 448 if m_rows <= 16 else 256 if m_rows <= 64 else 128
        l0_k = k_l1 // 2
        k_slice = hidden // 4
        k_iters = k_slice // k_l1

        # A 256 x 1792 FP8 weight slice fits next to both activation buffers through M=64.
        # Larger batches stream the remaining tiles after the initial weight prefetch.
        resident = online_fixed and m_rows <= 64
        prefetched_tiles = k_slice // mx_tile_k if resident else 3 if m_rows <= 128 else 2
        prefetched_cols = prefetched_tiles * mx_tile_k

        @T.macro
        def read_history(Ring, Bias, Gamma, rows, bias, gamma, slot, start):
            if has_ape:
                T.copy(Bias, bias)
            else:
                T.fill(bias, 0.0)
            T.copy(Gamma, gamma)
            # Constant ages keep position arithmetic as start - 3, - 2, - 1 even at INT32_MAX.
            load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 0, ring_rows, dim)
            load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 1, ring_rows, dim)
            load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 2, ring_rows, dim)

        @T.macro
        def write_compressed(rows, bias, value, gamma, out, encoded, Cache, z, r):
            if z >= 0:
                pool_overlap_and_normalize(rows, bias, value, gamma, out, dim, eps, r)
                if packed:
                    encode_row(out, encoded, dim, stride)
                    T.copy(encoded, Cache[z, :])
                else:
                    T.copy(out, Cache[z, :])

        @T.macro
        def run(
            X,
            SX,
            SWK,
            SWG,
            XQ,
            XS,
            Wkv,
            Wgate,
            Gamma,
            Bias,
            Cu,
            Starts,
            Used,
            Ids,
            Dest,
            Ring,
            Cache,
            Work,
            Window,
            Idx,
        ):
            with T.MixedKernel(32) as (shard, sub):
                n_grp = shard % 8
                k_id = shard // 8
                k0 = k_id * k_slice
                col = n_grp * n_col

                if online:
                    if online_fixed:
                        # The NZ copy is contiguous across K tiles. Index a whole tile in GEMM
                        # so the generated L1 pointer advances with k.
                        sb_all = T.alloc_l1((n_col, k_slice // 64), "uint16")
                        prefetched = T.alloc_l1((prefetched_tiles, n_col, mx_tile_k), operand)
                        nw = col % (2 * dim)
                        if n_grp < 4:
                            T.copy(SWK[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb_all)
                            T.copy(
                                Wkv[nw : nw + n_col, k0 : k0 + prefetched_cols],
                                T.view(prefetched, (n_col, prefetched_cols), operand),
                            )
                        else:
                            T.copy(SWG[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb_all)
                            T.copy(
                                Wgate[nw : nw + n_col, k0 : k0 + prefetched_cols],
                                T.view(prefetched, (n_col, prefetched_cols), operand),
                            )
                        buf = T.alloc_shared((stripe,), BF16)
                        codes = T.alloc_shared((stripe,), "uint8")
                        scales = T.alloc_shared((stripe // 32,), "uint8")
                        lane = shard * 2 + sub
                        if lane < workers:
                            for part in T.unroll(stripes_per_worker):
                                off = (part * workers + lane) * stripe
                                T.copy(T.view(X, (total * hidden,), BF16)[off : off + stripe], buf)
                                encode_vector_row(buf, codes, scales, 0, 0, stripe)
                                T.copy(codes, T.view(XQ, (total * hidden,), "uint8")[off : off + stripe])
                                T.copy(
                                    scales,
                                    T.view(XS, (total * hidden // 32,), "uint8")[off // 32 : (off + stripe) // 32],
                                )
                    elif sub == 0:
                        buf = T.alloc_shared((hidden,), BF16)
                        codes = T.alloc_shared((hidden,), "uint8")
                        scales = T.alloc_shared((hidden // 32,), "uint8")
                        for g in T.serial((total + 31) // 32):
                            row = g * 32 + shard
                            if row < total:
                                T.copy(X[row, :], buf)
                                encode_vector_row(buf, codes, scales, 0, 0, hidden)
                                T.copy(codes, XQ[row, :])
                                T.copy(scales, XS[row, :])
                    # Every Cube needs stripes from other cores. Publish both data and scales.
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                    T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                    if sub == 0:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
                    T.ascend_set_flag("MTE1_MTE2", 7)
                    T.ascend_wait_flag("MTE1_MTE2", 7)
                if online_fixed:
                    ax = T.alloc_l1((tile_rows, mx_tile_k), operand)
                    sa_all = T.alloc_l1((tile_rows, k_slice // 64), "uint16")
                    dot = T.alloc_l0c((tile_rows, n_col), F32)
                    T.copy(
                        T.view(XS, (total, hidden // 64), "uint16")[:, k0 // 64 : (k0 + k_slice) // 64],
                        sa_all[:total, :],
                    )
                    if resident:
                        T.annotate_buffer_versions({ax: 2})
                    else:
                        bw = T.alloc_l1((n_col, mx_tile_k), operand)
                        T.annotate_buffer_versions({ax: 2, bw: 2})
                    for k in T.Pipelined(
                        k_slice // mx_tile_k, num_stages=2, annotations={"enable_offset": True}
                    ):
                        with T.Stage(0):
                            begin = k0 + k * mx_tile_k
                            T.copy(
                                T.view(XQ, (total, hidden), operand)[:, begin : begin + mx_tile_k],
                                ax[:total, :],
                            )
                            if not resident and k >= prefetched_tiles:
                                if n_grp < 4:
                                    T.copy(Wkv[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                                else:
                                    T.copy(Wgate[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                        with T.Stage(1):
                            sf = k * (mx_tile_k // 64)
                            if resident or k < prefetched_tiles:
                                T.gemm_blockscaled(
                                    ax, prefetched[k, :, :], dot,
                                    sa_all[:, sf : sf + mx_tile_k // 64], sb_all[:, sf : sf + mx_tile_k // 64],
                                    transpose_B=True, clear_accum=(k == 0),
                                )
                            else:
                                T.gemm_blockscaled(
                                    ax, bw, dot,
                                    sa_all[:, sf : sf + mx_tile_k // 64], sb_all[:, sf : sf + mx_tile_k // 64],
                                    transpose_B=True, clear_accum=(k == 0),
                                )
                    T.copy(dot, Work[n_grp, k_id, :, :])
                elif mx:
                    ax = T.alloc_l1((tile_rows, mx_tile_k), operand)
                    bw = T.alloc_l1((n_col, mx_tile_k), operand)
                    sa = T.alloc_l1((tile_rows, mx_tile_k // 64), "uint16")
                    sb = T.alloc_l1((n_col, mx_tile_k // 64), "uint16")
                    dot = T.alloc_l0c((tile_rows, n_col), F32)
                    T.annotate_buffer_versions({ax: 2, bw: 2, sa: 2, sb: 2})
                    for m in T.serial(m_rows // tile_rows):
                        for k in T.Pipelined(
                            k_slice // mx_tile_k, num_stages=2, annotations={"enable_offset": True}
                        ):
                            with T.Stage(0):
                                begin = k0 + k * mx_tile_k
                                live = T.min(tile_rows, total - m * tile_rows)
                                if online:
                                    T.copy(
                                        T.view(XQ, (total, hidden), operand)[
                                            m * tile_rows : m * tile_rows + live, begin : begin + mx_tile_k
                                        ],
                                        ax[:live, :],
                                    )
                                    T.copy(
                                        T.view(XS, (total, hidden // 64), "uint16")[
                                            m * tile_rows : m * tile_rows + live,
                                            begin // 64 : begin // 64 + mx_tile_k // 64,
                                        ],
                                        sa[:live, :],
                                    )
                                else:
                                    T.copy(
                                        X[m * tile_rows : m * tile_rows + live, begin : begin + mx_tile_k],
                                        ax[:live, :],
                                    )
                                    T.copy(
                                        SX[
                                            m * tile_rows : m * tile_rows + live,
                                            begin // 64 : begin // 64 + mx_tile_k // 64,
                                        ],
                                        sa[:live, :],
                                    )
                                nw = col % (2 * dim)
                                if n_grp < 4:
                                    T.copy(Wkv[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                                    T.copy(
                                        SWK[nw : nw + n_col, begin // 64 : begin // 64 + mx_tile_k // 64], sb
                                    )
                                else:
                                    T.copy(Wgate[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                                    T.copy(
                                        SWG[nw : nw + n_col, begin // 64 : begin // 64 + mx_tile_k // 64], sb
                                    )
                            with T.Stage(1):
                                T.gemm_blockscaled(
                                    ax, bw, dot, sa, sb, transpose_B=True, clear_accum=(k == 0)
                                )
                        T.copy(dot, Work[n_grp, k_id, m * tile_rows : (m + 1) * tile_rows, :])
                else:
                    x_l1 = T.alloc_l1((tile_rows, k_l1), BF16)
                    w_l1 = T.alloc_l1((n_col, k_l1), BF16)
                    x_l0 = T.alloc_l0a((tile_rows, l0_k), BF16)
                    w_l0 = T.alloc_l0b((n_col, l0_k), BF16)
                    acc = T.alloc_l0c((tile_rows, n_col), F32)
                    T.annotate_buffer_versions({x_l1: 2, w_l1: 2, x_l0: 2, w_l0: 2})
                    for m in T.serial(m_rows // tile_rows):
                        for kt in T.Pipelined(k_iters, num_stages=2, annotations={"enable_offset": True}):
                            with T.Stage(0):
                                live = T.min(tile_rows, total - m * tile_rows)
                                T.copy(
                                    X[
                                        m * tile_rows : m * tile_rows + live,
                                        k0 + kt * k_l1 : k0 + (kt + 1) * k_l1,
                                    ],
                                    x_l1[:live, :],
                                )
                                if n_grp < 4:
                                    T.copy(
                                        Wkv[col : col + n_col, k0 + kt * k_l1 : k0 + (kt + 1) * k_l1], w_l1
                                    )
                                else:
                                    T.copy(
                                        Wgate[
                                            col - 2 * dim : col - 2 * dim + n_col,
                                            k0 + kt * k_l1 : k0 + (kt + 1) * k_l1,
                                        ],
                                        w_l1,
                                    )
                            with T.Stage(1):
                                for sk in T.Pipelined(2, num_stages=2):
                                    T.copy(w_l1[:, sk * l0_k : (sk + 1) * l0_k], w_l0)
                                    T.copy(x_l1[:, sk * l0_k : (sk + 1) * l0_k], x_l0)
                                    T.gemm(
                                        x_l0,
                                        w_l0,
                                        acc,
                                        transpose_B=True,
                                        clear_accum=(kt == 0) & (sk == 0),
                                        unit_flag_ctrl=T.Select((kt == k_iters - 1) & (sk == 1), 3, 2),
                                    )
                        if bf16_fixed:
                            # Each Cube writes a disjoint slice. One DMA then gathers all four partials per row.
                            T.copy(
                                acc,
                                T.view(Work, (m_rows, 8, 4, n_col), F32)[:, n_grp, k_id, :],
                                unit_flag_ctrl=3,
                            )
                        else:
                            T.copy(
                                acc, Work[n_grp, k_id, m * tile_rows : (m + 1) * tile_rows, :], unit_flag_ctrl=3
                            )
                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)

                if dual_vector:
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                rows = T.alloc_shared((3 + tile_q, 4 * dim), F32)
                if bf16_fixed:
                    all_parts = T.alloc_shared((tile_q, 8, 4, n_col), F32)
                else:
                    parts = T.alloc_shared((4, tile_q, n_col), F32)
                if single_token:
                    partials = T.alloc_shared((8, 4, 1, n_col), F32)
                bias = T.alloc_shared((2, 2 * dim), F32)
                gamma = T.alloc_shared((dim,), BF16)
                value = T.alloc_shared((dim,), F32)
                out = T.alloc_shared((dim,), BF16)
                raw_tile = T.alloc_shared((tile_q, dim), BF16)
                encoded = T.alloc_shared((stride,), cache_type)

                if sub == 0:
                    # Each active core owns one request. Fetch its history while Cube runs.
                    # Every core, including padding, must still consume the workspace-ready flag.
                    if gather_k and shard < batch:
                        old_slot = Ids[shard]
                        if old_slot >= 0:
                            read_history(Ring, Bias, Gamma, rows, bias, gamma, old_slot, Starts[shard])
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                    T.ascend_set_flag("V_MTE2", 7)
                    T.ascend_wait_flag("V_MTE2", 7)
                    for request_group in T.serial((batch + 31) // 32):
                        b = request_group * 32 + shard
                        if b < batch:
                            begin = b * tile_q if uniform else Cu[b]
                            length = tile_q if uniform else Cu[b + 1] - begin
                            valid_length = Used[b] if has_used else length
                            slot = Ids[b]
                            start = Starts[b]
                            if slot >= 0 and length > 0:
                                if not gather_k:
                                    read_history(Ring, Bias, Gamma, rows, bias, gamma, slot, start)
                                # History must be in UB before the last candidate can overwrite its oldest row.
                                for tile in T.serial(tiles):
                                    offset = tile * tile_q
                                    valid_tile = T.max(0, T.min(tile_q, valid_length - offset))
                                    tile_len = T.max(0, T.min(tile_q, length - offset))
                                    if tiles > 1 and tile > 0:
                                        for age in T.unroll(3):
                                            T.copy(rows[tile_q + age, :], rows[age, :])
                                    if bf16_fixed:
                                        T.copy(
                                            T.view(Work, (m_rows, 8, 4, n_col), F32)[b * tile_q : (b + 1) * tile_q, :, :, :],
                                            all_parts,
                                        )
                                        with T.SimdVF():
                                            mask = S.pset(32, "PAT_ALL")
                                            for ng in T.serial(8):
                                                for r in T.unroll(tile_q):
                                                    lo = S.vadd(
                                                        S.vld(all_parts[r, ng, 0, 0], "NORM"),
                                                        S.vld(all_parts[r, ng, 1, 0], "NORM"), mask,
                                                    )
                                                    hi = S.vadd(
                                                        S.vld(all_parts[r, ng, 2, 0], "NORM"),
                                                        S.vld(all_parts[r, ng, 3, 0], "NORM"), mask,
                                                    )
                                                    S.vsts(
                                                        rows[3 + r, ng * n_col], S.vadd(lo, hi, mask), mask, "NORM_B32"
                                                    )
                                    elif single_token:
                                        # The whole split-K row fits in 32 KiB. Gather it with one DMA.
                                        T.copy(Work[:, :, b : b + 1, :], partials)
                                        with T.SimdVF():
                                            mask = S.pset(32, "PAT_ALL")
                                            for ng in T.serial(8):
                                                for chunk in T.unroll(n_col // 64):
                                                    c = chunk * 64
                                                    lo = S.vadd(
                                                        S.vld(partials[ng, 0, 0, c], "NORM"),
                                                        S.vld(partials[ng, 1, 0, c], "NORM"), mask,
                                                    )
                                                    hi = S.vadd(
                                                        S.vld(partials[ng, 2, 0, c], "NORM"),
                                                        S.vld(partials[ng, 3, 0, c], "NORM"), mask,
                                                    )
                                                    S.vsts(rows[3, ng * n_col + c], S.vadd(lo, hi, mask), mask, "NORM_B32")
                                    else:
                                        for ng in T.Pipelined(8, num_stages=2):
                                            if gather_k:
                                                # Read the four K partitions with one strided DMA.
                                                T.copy(Work[ng, :, b * tile_q : (b + 1) * tile_q, :], parts)
                                            elif uniform:
                                                for ki in T.unroll(4):
                                                    T.copy(Work[ng, ki, b * tile_q : (b + 1) * tile_q, :], parts[ki, :, :])
                                            else:
                                                for ki in T.unroll(4):
                                                    for r in T.serial(valid_tile):
                                                        T.copy(
                                                            Work[ng, ki, begin + offset + r, :], parts[ki, r, :]
                                                        )
                                            with T.SimdVF():
                                                mask = S.pset(32, "PAT_ALL")
                                                for r in T.unroll(tile_q):
                                                    for chunk in T.unroll(n_col // 64):
                                                        c = chunk * 64
                                                        lo = S.vadd(
                                                            S.vld(parts[0, r, c], "NORM"),
                                                            S.vld(parts[1, r, c], "NORM"),
                                                            mask,
                                                        )
                                                        hi = S.vadd(
                                                            S.vld(parts[2, r, c], "NORM"),
                                                            S.vld(parts[3, r, c], "NORM"),
                                                            mask,
                                                        )
                                                        projection = S.vadd(lo, hi, mask)
                                                        S.vsts(
                                                            rows[3 + r, ng * n_col + c],
                                                            projection,
                                                            mask,
                                                            "NORM_B32",
                                                        )
                                    if uniform:
                                        # Guard a possible single close explicitly. A zero-trip loop with
                                        # upper bound one can otherwise lower to an unconditional store.
                                        if dest_width > 0:
                                            if tile_q <= 2:
                                                first_close = 1 - start % 2
                                                if first_close < valid_tile:
                                                    write_compressed(
                                                        rows, bias, value, gamma, out, encoded,
                                                        Cache, Dest[b, 0], 0 if tile_q == 1 else first_close,
                                                    )
                                            else:
                                                for ci in T.serial((valid_tile + start % 2) // 2):
                                                    r = 2 * ci + 1 - start % 2
                                                    write_compressed(
                                                        rows, bias, value, gamma, out, encoded,
                                                        Cache, Dest[b, ci], r,
                                                    )
                                        # C >= q + 2, so the valid prefix wraps at most once.
                                        head = start % ring_rows
                                        before = T.min(valid_tile, ring_rows - head)
                                        if before > 0:
                                            T.copy(
                                                rows[3 : 3 + before, :],
                                                Ring[0 if slots == 1 else slot, head : head + before, :],
                                            )
                                        if valid_tile > before:
                                            T.copy(
                                                rows[3 + before : 3 + valid_tile, :],
                                                Ring[0 if slots == 1 else slot, : valid_tile - before, :],
                                            )
                                    else:
                                        for r in T.serial(valid_tile):
                                            p = start + offset + r
                                            if p % 2 == 1:
                                                z = Dest[b, p // 2 - start // 2]
                                                write_compressed(
                                                    rows, bias, value, gamma, out, encoded, Cache, z, r
                                                )
                                        for r in T.serial(valid_tile):
                                            T.copy(
                                                rows[3 + r, :],
                                                Ring[
                                                    0 if slots == 1 else slot, (start + offset + r) % ring_rows, :
                                                ],
                                            )
                                    if wide and not dual_vector:
                                        with T.SimdVF():
                                            mask = S.pset(32, "PAT_ALL")
                                            for r in T.unroll(tile_q):
                                                acc_sq = T.alloc_var(
                                                    "float32x64", init=S.vdup(T.float32(0), F32, mask)
                                                )
                                                for chunk in T.serial(dim // 64):
                                                    x = S.vld(rows[3 + r, dim + chunk * 64], "NORM")
                                                    acc_sq = S.vadd(acc_sq, S.vmul(x, x, mask), mask)
                                                sq = S.vdupv(S.vcadd(acc_sq, mask), mask, pos="POS_LOWEST")
                                                denom = S.vsqrt(
                                                    S.vadds(
                                                        S.vmuls(sq, T.float32(1.0 / dim), mask),
                                                        T.float32(eps),
                                                        mask,
                                                    ),
                                                    mask,
                                                )
                                                scale = S.vdiv(S.vdup(T.float32(1), F32, mask), denom, mask)
                                                for chunk in T.serial(dim // 64):
                                                    c = chunk * 64
                                                    x = S.vld(rows[3 + r, dim + c], "NORM")
                                                    gain = S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask)
                                                    y = S.vmul(S.vmul(x, scale, mask), gain, mask)
                                                    S.vsts(
                                                        raw_tile[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32"
                                                    )
                                        for r in T.serial(tile_len):
                                            if r < valid_tile:
                                                T.copy(raw_tile[r, :], Window[b, (start + offset + r) % max(width, 1), :])
                                            else:
                                                T.fill(out, 0.0)
                                                T.copy(out, Window[b, (start + offset + r) % max(width, 1), :])
                    if wide and shard == 0 and not dual_vector:
                        for b_idx in T.serial(batch):
                            s0 = T.int64(Starts[b_idx])
                            length = Cu[b_idx + 1] - Cu[b_idx]
                            valid_length = Used[b_idx] if has_used else length
                            for r in T.serial(length):
                                pos = s0 + r
                                first = T.max(0, 2 * ((pos + 1) // 2 - 1))
                                for j in T.unroll(3):
                                    Idx[Cu[b_idx] + r, j] = T.if_then_else(
                                        Ids[b_idx] >= 0 and r < valid_length and first + j <= pos,
                                        (first + j) % max(width, 1),
                                        -1,
                                    )

                if dual_vector:
                    if sub == 1 and shard < batch:
                        local_idx = T.alloc_shared((idx_count,), I32)
                        start_idx = T.int64(Starts[shard])
                        valid_length_idx = Used[shard] if has_used else tile_q
                        valid_slot = Ids[shard] >= 0
                        for r in T.unroll(tile_q):
                            pos_idx = start_idx + r
                            first_idx = T.max(0, 2 * ((pos_idx + 1) // 2 - 1))
                            for j in T.unroll(3):
                                local_idx[3 * r + j] = T.if_then_else(
                                    valid_slot and r < valid_length_idx and first_idx + j <= pos_idx,
                                    (first_idx + j) % max(width, 1),
                                    -1,
                                )
                        T.copy(local_idx, T.view(Idx, (total * 3,), I32)[idx_count * shard : idx_count * (shard + 1)])
                    # All subcores must consume the token, even when the batch is smaller than the grid.
                    if sub == 1:
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                        T.ascend_set_flag("V_MTE2", 7)
                        T.ascend_wait_flag("V_MTE2", 7)
                    if sub == 1 and shard < batch:
                        b = shard
                        slot = Ids[b]
                        start = T.int64(Starts[b])
                        length = tile_q
                        valid_length = Used[b] if has_used else length
                        if slot >= 0:
                            T.copy(Gamma, gamma)
                            for ng in T.serial(2, 4):
                                if gather_k:
                                    T.copy(Work[ng, :, b * tile_q : (b + 1) * tile_q, :], parts)
                                else:
                                    for ki in T.unroll(4):
                                        T.copy(Work[ng, ki, b * tile_q : (b + 1) * tile_q, :], parts[ki, :, :])
                                with T.SimdVF():
                                    mask = S.pset(32, "PAT_ALL")
                                    for r in T.unroll(tile_q):
                                        for chunk in T.unroll(n_col // 64):
                                            c = chunk * 64
                                            lo = S.vadd(
                                                S.vld(parts[0, r, c], "NORM"),
                                                S.vld(parts[1, r, c], "NORM"),
                                                mask,
                                            )
                                            hi = S.vadd(
                                                S.vld(parts[2, r, c], "NORM"),
                                                S.vld(parts[3, r, c], "NORM"),
                                                mask,
                                            )
                                            projection = S.vadd(lo, hi, mask)
                                            S.vsts(rows[3 + r, ng * n_col + c], projection, mask, "NORM_B32")
                            with T.SimdVF():
                                mask = S.pset(32, "PAT_ALL")
                                for r in T.unroll(tile_q):
                                    acc_sq = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
                                    for chunk in T.serial(dim // 64):
                                        x = S.vld(rows[3 + r, dim + chunk * 64], "NORM")
                                        acc_sq = S.vadd(acc_sq, S.vmul(x, x, mask), mask)
                                    sq = S.vdupv(S.vcadd(acc_sq, mask), mask, pos="POS_LOWEST")
                                    denom = S.vsqrt(
                                        S.vadds(
                                            S.vmuls(sq, T.float32(1.0 / dim), mask), T.float32(eps), mask
                                        ),
                                        mask,
                                    )
                                    scale = S.vdiv(S.vdup(T.float32(1), F32, mask), denom, mask)
                                    for chunk in T.serial(dim // 64):
                                        c = chunk * 64
                                        x = S.vld(rows[3 + r, dim + c], "NORM")
                                        gain = S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask)
                                        y = S.vmul(S.vmul(x, scale, mask), gain, mask)
                                        S.vsts(raw_tile[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32")
                            for r in T.serial(length):
                                if r < valid_length:
                                    T.copy(raw_tile[r, :], Window[b, (start + r) % max(width, 1), :])
                                else:
                                    T.fill(out, 0.0)
                                    T.copy(out, Window[b, (start + r) % max(width, 1), :])

        if mx and wide:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                SX: T.Tensor((total, hidden // 64), "uint16"),
                SWK: T.Tensor((2 * dim, hidden // 64), "uint16"),
                SWG: T.Tensor((2 * dim, hidden // 64), "uint16"),
                XQ: T.Tensor((total, hidden), "uint8"),
                XS: T.Tensor((total, hidden // 32), "uint8"),
                Gamma: T.Tensor((dim,), BF16),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 4, m_rows, n_col), F32),
                Window: T.Tensor((batch, width, dim), BF16),
                Idx: T.Tensor((total, 3), I32),
            ):
                run(
                    X,
                    SX,
                    SWK,
                    SWG,
                    XQ,
                    XS,
                    Wkv,
                    Wgate,
                    Gamma,
                    Bias,
                    Cu,
                    Starts,
                    Used,
                    Ids,
                    Dest,
                    Ring,
                    Cache,
                    Work,
                    Window,
                    Idx,
                )
        elif mx:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                SX: T.Tensor((total, hidden // 64), "uint16"),
                SWK: T.Tensor((2 * dim, hidden // 64), "uint16"),
                SWG: T.Tensor((2 * dim, hidden // 64), "uint16"),
                XQ: T.Tensor((total, hidden), "uint8"),
                XS: T.Tensor((total, hidden // 32), "uint8"),
                Gamma: T.Tensor((dim,), BF16),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 4, m_rows, n_col), F32),
            ):
                run(
                    X,
                    SX,
                    SWK,
                    SWG,
                    XQ,
                    XS,
                    Wkv,
                    Wgate,
                    Gamma,
                    Bias,
                    Cu,
                    Starts,
                    Used,
                    Ids,
                    Dest,
                    Ring,
                    Cache,
                    Work,
                    Cache,
                    Ids,
                )
        elif wide:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                Gamma: T.Tensor((dim,), BF16),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 4, m_rows, n_col), F32),
                Window: T.Tensor((batch, width, dim), BF16),
                Idx: T.Tensor((total, 3), I32),
            ):
                run(
                    X,
                    Cu,
                    Cu,
                    Cu,
                    Cu,
                    Cu,
                    Wkv,
                    Wgate,
                    Gamma,
                    Bias,
                    Cu,
                    Starts,
                    Used,
                    Ids,
                    Dest,
                    Ring,
                    Cache,
                    Work,
                    Window,
                    Idx,
                )
        else:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                Gamma: T.Tensor((dim,), BF16),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 4, m_rows, n_col), F32),
            ):
                run(
                    X,
                    Cu,
                    Cu,
                    Cu,
                    Cu,
                    Cu,
                    Wkv,
                    Wgate,
                    Gamma,
                    Bias,
                    Cu,
                    Starts,
                    Used,
                    Ids,
                    Dest,
                    Ring,
                    Cache,
                    Work,
                    Cache,
                    Ids,
                )

        with tvm.target.Target("ascend") as target:
            return tilelang.compile(compressor_decode, target=target, execution_backend="cython")

    def launch(
        x,
        cu_seqlens,
        start_pos,
        *,
        wkv,
        wgate,
        ape=None,
        norm_w,
        state_cache,
        state_indices,
        slot,
        comp_offsets,
        comp_cache,
        seqused=None,
        x_scale=None,
        wkv_scale=None,
        wgate_scale=None,
        kv_raw=None,
        kv_fun_ring_cache=None,
        raw_idx=None,
    ):
        def check_tensor(tensor, shape, dtype):
            if (
                tuple(tensor.shape) != tuple(shape)
                or tensor.dtype != dtype
                or tensor.device != x.device
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"expected contiguous {dtype} tensor of shape {shape} on {x.device}")

        if state_cache.ndim != 3 or state_cache.shape[1] < 3:
            raise ValueError("state_cache must have shape [slots,C,4D] with C >= 3")
        ring_rows = state_cache.shape[1]
        q_limit = ring_rows - 2
        if capacity is not None and capacity != ring_rows:
            raise ValueError("capacity hint disagrees with state_cache")
        if start_pos.ndim != 1 or x.ndim != 2 or slot.ndim != 2:
            raise ValueError("expected start_pos[B], x[T,H], slot[B,N]")
        b = len(start_pos)
        t = len(x)
        check_tensor(cu_seqlens, (b + 1,), torch.int32)
        check_tensor(start_pos, (b,), torch.int32)
        check_tensor(comp_offsets, (b,), torch.int32)
        check_tensor(state_indices, (b,), torch.int32)
        if seqused is not None:
            check_tensor(seqused, (b,), torch.int32)
        # Metadata values stay on device. The caller guarantees valid, disjoint slots.
        bound = min(t, q_limit, max_q_len if max_q_len is not None else q_limit)
        if (b > max_reqs or (max_T is not None and t > max_T)
                or slot.shape[0] != b or t > b * bound):
            raise ValueError("invalid packed geometry")
        if kv_raw is not None:
            raise ValueError("decode writes only the raw ring; omit kv_raw")
        if (raw_idx is not None) != wide:
            raise ValueError("raw_idx is required exactly for D=512 decode")

        wd = torch.float8_e4m3fn if mx else torch.bfloat16
        cd = torch.uint8 if packed else torch.bfloat16
        online = mx and x.dtype == torch.bfloat16
        if mx:
            for sf in (wkv_scale, wgate_scale):
                if sf is None:
                    raise ValueError("missing weight scale")
                check_tensor(sf, (2 * dim, hidden // 32), torch.uint8)
        elif any(sf is not None for sf in (wkv_scale, wgate_scale)):
            raise ValueError("unexpected weight scale")
        if mx and not online:
            if x_scale is None:
                raise ValueError("missing activation scale")
            check_tensor(x_scale, (t, hidden // 32), torch.uint8)
        elif x_scale is not None:
            raise ValueError("unexpected activation scale")
        has_ape = ape is not None
        if has_ape:
            check_tensor(ape, (2, 2 * dim), torch.float32)
        for tensor, shape, dtype in (
            (x, (t, hidden), torch.bfloat16 if online else wd),
            (wkv, (2 * dim, hidden), wd),
            (wgate, (2 * dim, hidden), wd),
            (norm_w, (dim,), torch.bfloat16),
            (slot, (b, slot.shape[1]), torch.int32),
            (state_cache, (slots, ring_rows, 4 * dim), torch.float32),
            (comp_cache, (cache_rows // 128, 128, 1, stride), cd),
        ):
            check_tensor(tensor, shape, dtype)
        if not wide and kv_fun_ring_cache is not None:
            raise ValueError("raw buffers require D=512")
        width = 0
        if wide:
            if kv_fun_ring_cache is None or kv_fun_ring_cache.ndim != 3:
                raise ValueError("decode requires kv_fun_ring_cache[B,W,D]")
            width = kv_fun_ring_cache.shape[1]
            check_tensor(kv_fun_ring_cache, (b, width, dim), torch.bfloat16)
            check_tensor(raw_idx, (t, 3), torch.int32)
            if width < 1:
                raise ValueError("raw ring width must be positive")
        if not t:
            return
        work = torch.empty((8, 4, (t + 15) // 16 * 16, dim // 2), device=x.device, dtype=torch.float32)
        fn = schedule(
            b,
            t,
            width,
            slot.shape[1],
            bound,
            online,
            ring_rows,
            has_ape,
            seqused is not None,
        )
        scale_args = ()
        if mx:
            xs = torch.empty((t, hidden // 32), device=x.device, dtype=torch.uint8) if online else x_scale
            xq = torch.empty_like(x, dtype=torch.uint8) if online else x.view(torch.uint8)
            scale_args = (
                _scale_words(xs, torch.uint16),
                _scale_words(wkv_scale, torch.uint16),
                _scale_words(wgate_scale, torch.uint16),
                xq,
                xs,
            )
        fn(
            x,
            wkv,
            wgate,
            *scale_args,
            norm_w,
            ape if has_ape else torch.empty((2, 2 * dim), device=x.device, dtype=torch.float32),
            cu_seqlens,
            start_pos,
            seqused if seqused is not None else state_indices,
            state_indices,
            # PyTorch defaults to stride (1, 1) for [B, 0]. TileLang expects (0, 1).
            slot if slot.shape[1] else slot.as_strided((b, 0), (0, 1)),
            state_cache,
            comp_cache.view(cache_rows, stride),
            work,
            *((kv_fun_ring_cache, raw_idx) if wide else ()),
        )

    return launch


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a BF16 and MXFP8 compressor decode on NPU.")
    parser.add_argument("--dim", type=int, choices=(128, 512), default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--q-seqlen", type=int, default=6)
    args = parser.parse_args()
    batch, dim, q = args.batch, args.dim, args.q_seqlen
    if q < 1:
        parser.error("--q-seqlen must be positive")
    if batch < 1:
        parser.error("--batch must be positive")
    device = torch.device("npu:0")

    def zeros(shape, dtype):
        return torch.zeros(shape, device=device, dtype=dtype)

    total = batch * q
    pages = max(1, (batch * (q // 2) + 127) // 128)
    ids = torch.arange(batch, device=device, dtype=torch.int32)
    bounds = torch.arange(batch + 1, device=device, dtype=torch.int32) * q
    counts = torch.full_like(ids, q // 2)
    stride = max(1, q // 2)
    dest = torch.arange(batch * stride, device=device, dtype=torch.int32).reshape(batch, stride)
    extras = {}
    if dim == 512:
        extras["kv_fun_ring_cache"] = zeros((batch, 2 + q, dim), torch.bfloat16)
        extras["raw_idx"] = zeros((total, 3), torch.int32)
    fn = build_kernel(batch, 7168, dim, batch, cache_rows=pages * 128)
    fn(
        zeros((total, 7168), torch.bfloat16),
        bounds,
        torch.zeros_like(ids),
        wkv=zeros((2 * dim, 7168), torch.bfloat16),
        wgate=zeros((2 * dim, 7168), torch.bfloat16),
        norm_w=torch.ones(dim, device=device, dtype=torch.bfloat16),
        ape=zeros((2, 2 * dim), torch.float32),
        state_indices=ids,
        slot=dest,
        comp_offsets=counts,
        state_cache=zeros((batch, q + 2, 4 * dim), torch.float32),
        comp_cache=zeros((pages, 128, 1, dim), torch.bfloat16),
        **extras,
    )
    torch.npu.synchronize()
    print(f"Completed compressor decode D={dim}, B={batch}, q={q}")
