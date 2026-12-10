"""BF16 and MXFP8 compressor decode for Ascend 950DT 9582. Build and invoke with build_kernel()."""

from functools import lru_cache

import torch
import torch_npu  # noqa: F401 -- registers the NPU device.
import tilelang
from tilelang import tvm
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

F32, BF16, I32 = "float32", "bfloat16", "int32"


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
def pool_overlap_and_normalize(cached, bias, value, gamma, scratch, output, dim, eps, first):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        one = S.pset(32, "PAT_VL1")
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
            denom = S.vadd(S.vadd(logits[0], logits[1], mask), S.vadd(logits[2], logits[3], mask), mask)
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
        S.vsts(scratch[0], S.vcadd(acc, mask), one, "ONEPT_B32")
        S.mem_bar("VST_VLD")
        mean = S.vmuls(S.vld(scratch[0], "BRC_B32"), T.float32(1.0 / dim), mask)
        scale = S.vdiv(
            S.vdup(T.float32(1), F32, mask), S.vsqrt(S.vadds(mean, T.float32(eps), mask), mask), mask
        )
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
        for block in T.serial((dim + 2047) // 2048):
            scale_bytes = T.alloc_var("uint32x64", init=S.vdup(0, T.uint32, full))
            for local in T.serial(T.min(16, dim // 128 - 16 * block)):
                chunk = block * 16 + local
                raw = S.vld(src[src_offset + 128 * chunk])
                even = S.vcvt(raw, T.float32, part=0)
                odd = S.vcvt(raw, T.float32, part=1)
                maxima16 = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
                left, right = S.vdintlv(maxima16, maxima16)
                maxima = S.vmax(left, right)
                sf = S.vmuls(S.vmaxs(maxima, 1e-4), 1.0 / 448.0)
                bits = T.reinterpret("uint32x64", sf)
                exponent = S.vadds(S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1)
                inverse = T.reinterpret("float32x64", S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23))
                inv = S.vselr(inverse, S.vshrs(lanes, 4))
                q0 = S.vcvt(S.vmul(even, inv), T.float8_e4m3fn, part=0)
                q1 = S.vcvt(S.vmul(odd, inv), T.float8_e4m3fn, part=1)
                packed = S.vor(T.reinterpret("uint32x64", q0), T.reinterpret("uint32x64", q1))
                keep = S.vcmps(S.vselr(maxima, S.vshrs(lanes, 4)), 0.0, op="gt")
                packed = S.vsel(packed, S.vdup(0, T.uint32), keep)
                S.vsts(data[128 * chunk], T.reinterpret("uint8x256", packed), full, dist="PK_B32", extent=128)
                selected = S.vselr(exponent, S.vand(lanes, S.vdup(3, T.uint32)))
                scale_bytes = S.vsel(selected, scale_bytes, S.vcmps(S.vshrs(lanes, 2), local, op="eq"))
            active = S.vcmps(lanes, T.min(64, dim // 32 - block * 64), op="lt")
            S.vsts(
                scales[scale_offset + 64 * block],
                T.reinterpret("uint8x256", scale_bytes),
                active,
                dist="PK4_B32",
                extent=min(64, dim // 32),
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
    want_raw=0,
):
    """Return a launcher that specializes on TND geometry and the input ring capacity."""
    if weight_dtype not in (0, 1) or quant_mode not in (0, 1):
        raise ValueError("invalid quantization mode")
    if want_raw not in (0, 1) or (want_raw and dim != 512):
        raise ValueError("want_raw must be 0 or 1 and requires D=512 when enabled")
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

    @lru_cache(maxsize=8)
    def schedule(batch, total, width, dest_width, full_segments, online, ring_rows, tiles, has_ape, has_used):
        dual_vector = wide and batch == 32 and full_segments and mx and packed and not online
        source_type = BF16 if online else operand
        m_rows = (total + 15) // 16 * 16
        n_col = dim // 2
        candidate_tiles = full_segments and (dim, batch) in (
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
        if wide and packed and not mx and full_segments and batch == 32 and total == 192:
            tile_rows = 192
        mx_tile_k = 128
        if wide and packed and mx and not online and full_segments and batch in (16, 32):
            tile_rows = m_rows
            mx_tile_k = 256
        l0_k = k_l1 // 2
        k_slice = hidden // 4
        k_iters = k_slice // k_l1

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
            Raw,
            Window,
            Idx,
        ):
            with T.MixedKernel(32) as (shard, sub):
                n_grp = shard % 8
                k_id = shard // 8
                k0 = k_id * k_slice
                col = n_grp * n_col

                if online:
                    # Each block owns whole input rows. Publish data and scale DMA before Cube reads.
                    if sub == 0:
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
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                    T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                    if sub == 0:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
                    T.ascend_set_flag("MTE1_MTE2", 7)
                    T.ascend_wait_flag("MTE1_MTE2", 7)
                if mx:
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
                        T.copy(
                            acc, Work[n_grp, k_id, m * tile_rows : (m + 1) * tile_rows, :], unit_flag_ctrl=3
                        )
                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)

                if dual_vector:
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                rows = T.alloc_shared((9, 4 * dim), F32)
                parts = T.alloc_shared((4, 6, n_col), F32)
                bias = T.alloc_shared((2, 2 * dim), F32)
                gamma = T.alloc_shared((dim,), BF16)
                value = T.alloc_shared((dim,), F32)
                scratch = T.alloc_shared((56,), F32)
                out = T.alloc_shared((dim,), BF16)
                raw_six = T.alloc_shared((6, dim), BF16)
                encoded = T.alloc_shared((stride,), cache_type)

                if sub == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                    T.ascend_set_flag("V_MTE2", 7)
                    T.ascend_wait_flag("V_MTE2", 7)
                    for request_group in T.serial((batch + 31) // 32):
                        b = request_group * 32 + shard
                        if b < batch:
                            begin = Cu[b]
                            length = Cu[b + 1] - begin
                            valid_length = Used[b] if has_used else length
                            slot = Ids[b]
                            start = Starts[b]
                            if slot >= 0 and length > 0:
                                if has_ape:
                                    T.copy(Bias, bias)
                                else:
                                    T.fill(bias, 0.0)
                                T.copy(Gamma, gamma)
                                load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 0, ring_rows, dim)
                                load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 1, ring_rows, dim)
                                load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 2, ring_rows, dim)
                                # The UB holds three history rows followed by up to six new projections.
                                for tile in T.serial(tiles):
                                    offset = tile * 6
                                    valid_tile = T.max(0, T.min(6, valid_length - offset))
                                    tile_len = T.max(0, T.min(6, length - offset))
                                    if tile > 0:
                                        for age in T.unroll(3):
                                            T.copy(rows[6 + age, :], rows[age, :])
                                    for ng in T.Pipelined(8, num_stages=2):
                                        for ki in T.unroll(4):
                                            if full_segments:
                                                T.copy(Work[ng, ki, b * 6 : b * 6 + 6, :], parts[ki, :, :])
                                            else:
                                                for r in T.serial(valid_tile):
                                                    T.copy(
                                                        Work[ng, ki, begin + offset + r, :], parts[ki, r, :]
                                                    )
                                        with T.SimdVF():
                                            mask = S.pset(32, "PAT_ALL")
                                            for r in T.unroll(6):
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
                                    for r in T.serial(valid_tile):
                                        p = start + offset + r
                                        if p % 2 == 1:
                                            z = Dest[b, p // 2 - start // 2]
                                            if z >= 0:
                                                pool_overlap_and_normalize(
                                                    rows, bias, value, gamma, scratch, out, dim, eps, r
                                                )
                                                if packed:
                                                    encode_row(out, encoded, dim, stride)
                                                    T.copy(encoded, Cache[z, :])
                                                else:
                                                    T.copy(out, Cache[z, :])
                                    # Save every valid candidate so the next call can resume at any accepted prefix.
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
                                            for r in T.unroll(6):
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
                                                        raw_six[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32"
                                                    )
                                        for r in T.serial(tile_len):
                                            if r < valid_tile:
                                                if want_raw:
                                                    T.copy(raw_six[r, :], Raw[begin + offset + r, :])
                                                if packed:
                                                    encode_vector_row(
                                                        T.view(raw_six, (6 * dim,), BF16),
                                                        encoded,
                                                        encoded,
                                                        r * dim,
                                                        dim,
                                                        dim,
                                                    )
                                                    T.copy(encoded, Window[b, (start + offset + r) % max(width, 1), :])
                                                else:
                                                    T.copy(raw_six[r, :], Window[b, (start + offset + r) % max(width, 1), :])
                                            else:
                                                if want_raw:
                                                    T.fill(out, 0.0)
                                                    T.copy(out, Raw[begin + offset + r, :])
                                                if packed:
                                                    T.fill(T.view(encoded, (stride // 4,), I32), 0)
                                                    T.copy(encoded, Window[b, (start + offset + r) % max(width, 1), :])
                                                else:
                                                    T.fill(out, 0.0)
                                                    T.copy(out, Window[b, (start + offset + r) % max(width, 1), :])
                            elif want_raw and not dual_vector:
                                T.fill(out, 0.0)
                                for r in T.serial(length):
                                    T.copy(out, Raw[begin + r, :])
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
                    if sub == 1:
                        local_idx = T.alloc_shared((18,), I32)
                        start_idx = T.int64(Starts[shard])
                        valid_length_idx = Used[shard] if has_used else 6
                        valid_slot = Ids[shard] >= 0
                        for r in T.unroll(6):
                            pos_idx = start_idx + r
                            first_idx = T.max(0, 2 * ((pos_idx + 1) // 2 - 1))
                            for j in T.unroll(3):
                                local_idx[3 * r + j] = T.if_then_else(
                                    valid_slot and r < valid_length_idx and first_idx + j <= pos_idx,
                                    (first_idx + j) % max(width, 1),
                                    -1,
                                )
                        T.copy(local_idx, T.view(Idx, (total * 3,), I32)[18 * shard : 18 * (shard + 1)])
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                        T.ascend_set_flag("V_MTE2", 7)
                        T.ascend_wait_flag("V_MTE2", 7)
                        b = shard
                        slot = Ids[b]
                        start = Starts[b]
                        length = 6
                        valid_length = Used[b] if has_used else length
                        begin = 6 * b
                        if slot >= 0:
                            T.copy(Gamma, gamma)
                            for ng in T.serial(2, 4):
                                for ki in T.unroll(4):
                                    if full_segments:
                                        T.copy(Work[ng, ki, b * 6 : b * 6 + 6, :], parts[ki, :, :])
                                    else:
                                        for r in T.serial(valid_length):
                                            T.copy(Work[ng, ki, begin + r, :], parts[ki, r, :])
                                with T.SimdVF():
                                    mask = S.pset(32, "PAT_ALL")
                                    for r in T.unroll(6):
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
                                for r in T.unroll(6):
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
                                        S.vsts(raw_six[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32")
                            for r in T.serial(length):
                                if r < valid_length:
                                    if want_raw:
                                        T.copy(raw_six[r, :], Raw[begin + r, :])
                                    if packed:
                                        encode_vector_row(
                                            T.view(raw_six, (6 * dim,), BF16),
                                            encoded,
                                            encoded,
                                            r * dim,
                                            dim,
                                            dim,
                                        )
                                        T.copy(encoded, Window[b, (start + r) % max(width, 1), :])
                                    else:
                                        T.copy(raw_six[r, :], Window[b, (start + r) % max(width, 1), :])
                                else:
                                    if want_raw:
                                        T.fill(out, 0.0)
                                        T.copy(out, Raw[begin + r, :])
                                    if packed:
                                        T.fill(T.view(encoded, (stride // 4,), I32), 0)
                                        T.copy(encoded, Window[b, (start + r) % max(width, 1), :])
                                    else:
                                        T.fill(out, 0.0)
                                        T.copy(out, Window[b, (start + r) % max(width, 1), :])
                        elif want_raw:
                            # In the dual-vector schedule subcore 1 owns every Raw row, including pad requests.
                            T.fill(out, 0.0)
                            for r in T.unroll(6):
                                T.copy(out, Raw[begin + r, :])

        if mx and want_raw:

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
                Raw: T.Tensor((total, dim), BF16),
                Window: T.Tensor((batch, width, stride), cache_type),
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
                    Raw,
                    Window,
                    Idx,
                )
        elif mx and wide:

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
                Window: T.Tensor((batch, width, stride), cache_type),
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
                    Cache,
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
                    Cache,
                    Ids,
                )
        elif want_raw:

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
                Raw: T.Tensor((total, dim), BF16),
                Window: T.Tensor((batch, width, stride), cache_type),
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
                    Raw,
                    Window,
                    Idx,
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
                Window: T.Tensor((batch, width, stride), cache_type),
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
                    Cache,
                    Window,
                    Idx,
                )
        elif True:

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
        capturing = torch.npu.is_current_stream_capturing()
        if b > max_reqs or (max_T is not None and t > max_T) or slot.shape[0] != b:
            raise ValueError("invalid packed geometry")
        if not capturing:
            bounds = cu_seqlens.tolist()
            lengths = [j - i for i, j in zip(bounds, bounds[1:])]
            counts = lengths if seqused is None else seqused.tolist()
            ids = state_indices.tolist()
            starts = start_pos.tolist()
            if (
                len(lengths) != b
                or sum(lengths) != t
                or not bounds
                or bounds[0] != 0
                or (max_q_len is not None and max(lengths, default=0) > max_q_len)
                or any(not 0 <= u <= n <= q_limit for u, n in zip(counts, lengths))
            ):
                raise ValueError("invalid packed geometry")
            last_position = torch.iinfo(torch.int32).max
            if any(s < 0 or s + n - 1 > last_position for s, n, i in zip(starts, lengths, ids) if i >= 0):
                raise ValueError("active token positions must fit nonnegative INT32")
            live = [i for i in ids if i >= 0]
            if len(set(live)) != len(live) or any(i >= slots for i in live):
                raise ValueError("invalid persistent slots")
            expected = [(s + u) // 2 - s // 2 if i >= 0 else 0 for s, u, i in zip(starts, counts, ids)]
            if (
                comp_offsets.tolist() != expected
                or max(expected, default=0) > slot.shape[1]
            ):
                raise ValueError("invalid compression counts")
        if not wide and any(a is not None for a in (kv_raw, kv_fun_ring_cache, raw_idx)):
            raise ValueError("raw buffers require D=512")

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
        if not capturing:
            destinations = [v for row, count in zip(slot.tolist(), expected) for v in row[:count]]
            valid = [v for v in destinations if v >= 0]
            if any(v < -1 or v >= cache_rows for v in destinations) or len(set(valid)) != len(valid):
                raise ValueError("invalid physical destination or request start")
        width = 0
        if wide:
            if (
                (bool(want_raw) != (kv_raw is not None))
                or any(a is None for a in (kv_fun_ring_cache, raw_idx))
            ):
                raise ValueError("D=512 requires kv_fun_ring_cache and raw_idx, and kv_raw exactly when want_raw=1")
            if kv_fun_ring_cache.ndim != 3:
                raise ValueError("expected kv_fun_ring_cache[B,W,stride]")
            width = kv_fun_ring_cache.shape[1]
            if want_raw:
                check_tensor(kv_raw, (t, dim), torch.bfloat16)
            check_tensor(kv_fun_ring_cache, (b, width, stride), cd)
            check_tensor(raw_idx, (t, 3), torch.int32)
            if not capturing:
                for request_slot, length, start in zip(ids, lengths, starts):
                    if request_slot < 0 or length == 0:
                        continue
                    history = min(2, start)
                    if history + length > width:
                        raise ValueError("raw window does not cover history")
        if not t:
            return
        # Preserve ring slots and overlap parity while leaving room for INT32 lookahead.
        if not capturing and any(i >= 0 and s + n + 2 > last_position for i, s, n in zip(ids, starts, lengths)):
            from math import lcm
            period = lcm(2, ring_rows, max(width, 1))
            shifts = [
                max(0, (s - 3) // period) * period if i >= 0 and s + n + 2 > last_position else 0
                for i, s, n in zip(ids, starts, lengths)
            ]
            start_pos = torch.tensor(
                [s - shift for s, shift in zip(starts, shifts)], dtype=torch.int32, device=x.device
            )
        work = torch.empty((8, 4, (t + 15) // 16 * 16, dim // 2), device=x.device, dtype=torch.float32)
        if capturing:
            # Only specialize on six rows when the input shapes guarantee it on every replay.
            bound = min(t, q_limit, max_q_len if max_q_len is not None else q_limit)
            full_segments = t == 6 * b and bound == 6
            tiles = (bound + 5) // 6
        else:
            full_segments = all(n == 6 for n in lengths)
            tiles = (max(lengths) + 5) // 6
        fn = schedule(
            b,
            t,
            width,
            slot.shape[1],
            full_segments,
            online,
            ring_rows,
            tiles,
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
            slot,
            state_cache,
            comp_cache.view(cache_rows, stride),
            work,
            *((kv_raw,) if want_raw else ()),
            *((kv_fun_ring_cache, raw_idx) if wide else ()),
        )

    return launch


# if __name__ == "__main__":
#     import argparse

#     parser = argparse.ArgumentParser(description="Run a BF16 and MXFP8 compressor decode on NPU.")
#     parser.add_argument("--dim", type=int, choices=(128, 512), default=512)
#     parser.add_argument("--batch", type=int, default=1)
#     parser.add_argument("--q-seqlen", type=int, default=6)
#     args = parser.parse_args()
#     batch, dim, q = args.batch, args.dim, args.q_seqlen
#     if q < 1:
#         parser.error("--q-seqlen must be positive")
#     if batch < 1:
#         parser.error("--batch must be positive")
#     device = torch.device("npu:0")

#     def zeros(shape, dtype):
#         return torch.zeros(shape, device=device, dtype=dtype)

#     total = batch * q
#     pages = max(1, (batch * (q // 2) + 127) // 128)
#     ids = torch.arange(batch, device=device, dtype=torch.int32)
#     bounds = torch.arange(batch + 1, device=device, dtype=torch.int32) * q
#     counts = torch.full_like(ids, q // 2)
#     stride = max(1, q // 2)
#     dest = torch.arange(batch * stride, device=device, dtype=torch.int32).reshape(batch, stride)
#     extras = {}
#     if dim == 512:
#         extras = dict(
#             kv_raw=zeros((total, dim), torch.bfloat16),
#             kv_fun_ring_cache=zeros((batch, 2 + q, dim), torch.bfloat16),
#             raw_idx=zeros((total, 3), torch.int32),
#         )
#     fn = build_kernel(batch, 7168, dim, batch, cache_rows=pages * 128, want_raw=int(dim == 512))
#     fn(
#         zeros((total, 7168), torch.bfloat16),
#         bounds,
#         torch.zeros_like(ids),
#         wkv=zeros((2 * dim, 7168), torch.bfloat16),
#         wgate=zeros((2 * dim, 7168), torch.bfloat16),
#         norm_w=torch.ones(dim, device=device, dtype=torch.bfloat16),
#         ape=zeros((2, 2 * dim), torch.float32),
#         state_indices=ids,
#         slot=dest,
#         comp_offsets=counts,
#         state_cache=zeros((batch, q + 2, 4 * dim), torch.float32),
#         comp_cache=zeros((pages, 128, 1, dim), torch.bfloat16),
#         **extras,
#     )
#     torch.npu.synchronize()
#     print(f"Completed compressor decode D={dim}, B={batch}, q={q}")
