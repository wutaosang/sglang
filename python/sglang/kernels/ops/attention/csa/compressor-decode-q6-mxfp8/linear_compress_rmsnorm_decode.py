"""BF16 and MXFP8 compressor decode for Ascend 950DT 9582. Build and invoke with build_kernel()."""

import logging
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
def zero_raw(out, dim):
    with T.SimdVF():
        mask = S.pset(16, "PAT_ALL")
        z = S.vdup(0, T.uint16, mask)
        for c in T.serial(dim // 128):
            S.vsts(T.view(out, (dim,), "uint16")[c * 128], z, mask, "NORM_B16")


@T.macro
def load_history_row(Ring, rows, slot, start, age, ring_rows, dim):
    pos = start - (3 - age)
    if pos >= 0:
        T.copy(
            Ring[slot, pos % ring_rows, :], rows[age, :]
        )
    else:
        with T.SimdVF():
            mask = S.pset(32, "PAT_ALL")
            z = S.vdup(T.float32(0), F32, mask)
            skip = S.vdup(-T.infinity(F32), F32, mask)
            for c in T.serial(dim // 32):
                S.vsts(rows[age, c * 64], z, mask, "NORM_B32")
                S.vsts(rows[age, 2 * dim + c * 64], skip, mask, "NORM_B32")


@T.macro
def pool_row(cached, bias, value, gamma, output, dim, eps, first, norm_fp32, mask, out_offset):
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
        S.vsts(value[out_offset + c], total, mask, "NORM_B32")
    S.mem_bar("VST_VLD")
    sq = S.vdupv(S.vcadd(acc, mask), mask, pos="POS_LOWEST")
    mean = S.vmuls(sq, T.float32(1.0 / dim), mask)
    rms = S.vsqrt(S.vadds(mean, T.float32(eps), mask), mask, precision="ftz_false")
    scale = S.vdiv(S.vdup(T.float32(1), F32, mask), rms, mask)
    for chunk in T.serial(dim // 64):
        c = chunk * 64
        y = S.vmul(
            S.vmul(S.vld(value[out_offset + c], "NORM"), scale, mask),
            S.vld(gamma[c]) if norm_fp32 else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask),
            mask,
        )
        S.vsts(output[out_offset + c], S.vcvt(y, BF16, mask), mask, "PK_B32")


@T.macro
def pool_overlap_and_normalize(cached, bias, value, gamma, output, dim, eps, first, norm_fp32):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        pool_row(cached, bias, value, gamma, output, dim, eps, first, norm_fp32, mask, 0)


@T.macro
def encode_vector_row(src, data, scales, src_offset, scale_offset, dim, bf16_amax):
    # A 256-byte load covers four contiguous groups of 32 BF16 values.
    with T.SimdVF():
        full = S.pset(32, "PAT_ALL")
        lanes = T.reinterpret("uint32x64", S.vci(0, T.int32))
        one = S.pset(32, "PAT_VL1")
        for chunk in T.serial(dim // 128):
            raw = S.vld(src[src_offset + 128 * chunk])
            even = S.vcvt(raw, T.float32, part=0)
            odd = S.vcvt(raw, T.float32, part=1)
            if bf16_amax:
                # Positive BF16 bit patterns sort as uint16. Combine two 16-lane maxima.
                magnitude = S.vand(T.reinterpret("uint16x128", raw), S.vdup(0x7FFF, T.uint16))
                pairs = T.reinterpret("bfloat16x128", S.vcgmax(magnitude))
                maxima = S.vmax(S.vcvt(pairs, F32, part=0), S.vcvt(pairs, F32, part=1))
                # 448 = 1.75 * 2^8. The biased exponent needs a carry only when the
                # 7-bit BF16 fraction exceeds 96. Adding 31 gives exactly that carry.
                bits = T.reinterpret("uint32x64", S.vmaxs(maxima, 1e-4))
                delta = S.vdup((8 << 23) - (31 << 16), T.uint32)
                exponent = S.vshrs(S.vsub(bits, delta), T.uint32(23))
            else:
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
def encode_stripe(src, data, scales, src_offset, scale_offset, dim, bf16_amax):
    # The DINTLV load pairs consecutive samples. After pairwise max, one
    # 16-lane reduction on the paired magnitudes covers all eight K32 groups.
    with T.SimdVF():
        all32 = S.pset(32, "PAT_ALL")
        low = S.pset(32, "PAT_VL1")
        abs_mask = S.vdup(0x7FFF, T.uint16)
        lanes = T.reinterpret("uint32x64", S.vci(0, T.int32))
        select = S.vshrs(lanes, T.uint32(3))
        for chunk in T.serial(dim // 256):
            even, odd = S.vld2(src[src_offset + 256 * chunk], dist="DINTLV_B16")
            m0 = S.vand(T.reinterpret("uint16x128", even), abs_mask)
            m1 = S.vand(T.reinterpret("uint16x128", odd), abs_mask)
            peak = S.vcgmax(S.vmax(m0, m1))
            # A zero group always emits positive zeros. Preserve signed zeros in other groups.
            keep = S.vcmps(S.vselr(S.vunpack(peak, part=0), select), T.uint32(0), op="gt")
            exp16 = S.vshrs(
                S.vsub(S.vmaxs(peak, T.uint16(0x38D2)), S.vdup(993, T.uint16)), T.uint16(7)
            )
            words = T.reinterpret("uint32x64", S.vpack(exp16))
            S.vsts(T.view(scales, (dim // 4 // 32,), "uint32")[chunk * 2],
                   words, low, "ONEPT_B32")
            S.vsts(T.view(scales, (dim // 4 // 32,), "uint32")[chunk * 2 + 1],
                   S.vselr(words, S.vdup(1, T.uint32)), low, "ONEPT_B32")
            exponent = S.vunpack(exp16, part=0)
            inv32 = S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23)
            inv = T.reinterpret("float32x64", S.vselr(inv32, select))
            q0 = S.vcvt(S.vmul(S.vcvt(even, T.float32, part=0), inv), T.float8_e4m3fn, part=0)
            q1 = S.vcvt(S.vmul(S.vcvt(odd, T.float32, part=0), inv), T.float8_e4m3fn, part=1)
            q2 = S.vcvt(S.vmul(S.vcvt(even, T.float32, part=1), inv), T.float8_e4m3fn, part=2)
            q3 = S.vcvt(S.vmul(S.vcvt(odd, T.float32, part=1), inv), T.float8_e4m3fn, part=3)
            pair0 = S.vor(T.reinterpret("uint32x64", q0), T.reinterpret("uint32x64", q1))
            pair1 = S.vor(T.reinterpret("uint32x64", q2), T.reinterpret("uint32x64", q3))
            S.vsts(T.view(data, (dim // 4,), "uint32")[64 * chunk],
                   S.vsel(S.vor(pair0, pair1), S.vdup(0, T.uint32), keep), all32, "NORM_B32")


@T.macro
def pool_paired_bf(cached, bias, value, gamma, output, dim, eps, first, norm_fp32, mask, out_offset):
    pooled = S.alloc_local((2,), F32)
    acc = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
    for chunk in T.unroll(2):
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
            logits[j] = S.vexpdif(logits[j], maximum, mask)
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
        pooled[chunk] = total
    sq = S.vdupv(S.vcadd(acc, mask), mask, pos="POS_LOWEST")
    mean = S.vmuls(sq, T.float32(1.0 / dim), mask)
    rms = S.vsqrt(S.vadds(mean, T.float32(eps), mask), mask, precision="ftz_false")
    scale = S.vdiv(S.vdup(T.float32(1), F32, mask), rms, mask)
    for chunk in T.unroll(2):
        c = chunk * 64
        y = S.vmul(
            S.vmul(pooled[chunk], scale, mask),
            S.vld(gamma[c]) if norm_fp32 else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask),
            mask,
        )
        S.vsts(output[out_offset + c], S.vcvt(y, BF16, mask), mask, "PK_B32")


@T.macro
def normalize_paired_mx(cached, bias, value, gamma, output, dim, eps, first, norm_fp32):
    with T.SimdVF():
        mask = S.pset(32, "PAT_ALL")
        acc = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
        for ii in T.serial(8 // 2):
            for jj in T.unroll(2):
                chunk = ii * 2 + jj
                c = chunk * 64
                logits = S.alloc_local((4,), F32)
                for j in T.unroll(4):
                    logits[j] = S.vadd(
                        S.vld(cached[first + j, (2 + j // 2) * dim + c], "NORM"),
                        S.vld(bias[j % 2, (j // 2) * dim + c], "NORM"),
                        mask,
                    )
                maximum = S.vmax(
                    S.vmax(logits[0], logits[1], mask), S.vmax(logits[2], logits[3], mask), mask
                )
                for j in T.unroll(4):
                    logits[j] = S.vexpdif(logits[j], maximum, mask)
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
                S.vld(gamma[c]) if norm_fp32 else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask),
                mask,
            )
            S.vsts(output[c], S.vcvt(y, BF16, mask), mask, "PK_B32")


@T.macro
def encode_row(src, dest, dim, bf16_amax):
    encode_vector_row(src, dest, dest, 0, dim, dim, bf16_amax)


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
    fuse_weights=False,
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

    def use_mx_pairs(batch, bound):
        # One-token microbatches use the original single-row schedule.
        if bound == 1 and batch <= 8:
            return False
        return batch in (1, 2, 4, 8, 16, 32) and 1 <= bound <= MAX_FIXED_Q

    @lru_cache(maxsize=16)
    def schedule(batch, total, width, dest_width, bound, online, ring_rows, has_ape, has_used, norm_fp32, fuse_weights):
        norm_dtype = F32 if norm_fp32 else BF16
        # Each segment is at most bound. Equality proves fixed strides without reading Cu.
        uniform = bound <= MAX_FIXED_Q and total == batch * bound
        # Keep the whole request in UB through q=8, including ragged TND batches.
        tile_q = bound if bound <= MAX_FIXED_Q else 6
        tiles = (bound + tile_q - 1) // tile_q
        idx_count = 3 * tile_q
        large_q6 = uniform and tile_q == 6 and batch in (64, 128, 256) and (
            (wide and online and packed) or (not wide and not mx and not packed)
        )
        mx_stream = large_q6 and wide
        tiled_x = mx_stream and batch == 256
        bf_stream = large_q6 and not wide
        fast_batch = uniform and batch in (1, 2, 4, 8, 16, 32)
        online_fixed = fast_batch and wide and online
        # Cube sees the full T x H input. Plan its quantization from the shape,
        # independently of the request boundaries in Cu, which can change on replay.
        fast_cube = wide and online and tiles == 1 and 0 < total <= 256
        aligned_x = total <= 16 or (total <= 128 and total % 16 == 0) or total % 32 == 0
        fixed_x = online_fixed or (fast_cube and packed and aligned_x)
        dense_mx = fixed_x and packed
        fast_segment = fast_cube and not fixed_x
        online_mx = online_fixed and packed
        bf16_fixed = (fast_batch or large_q6) and not wide and not mx and not packed
        # Give later closes to spare vector cores. Normally team 0 also owns
        # the state ring. For split_updates, team i owns rows 2*i and 2*i+1.
        parallel_pool = (online_mx or bf16_fixed) and batch < 32 and tile_q >= 3
        closes = (tile_q + 1) // 2
        teams = min(32 // batch, closes) if parallel_pool else 1
        turns = (closes + teams - 1) // teams
        gather_k = online_mx or (online_fixed and not (tile_q == 6 and batch in (1, 4)))
        batch_closes = not wide and not mx and not packed and batch == 32 and tile_q >= 3 and tiles == 1
        pool_size = closes * dim if batch_closes else dim
        single_step = bf16_fixed and tile_q == 1
        prefetch_history = batch <= 32 and tiles == 1
        # Gather complete sets of four K partials. At q=8 a two-group buffer
        # takes 64 KiB. Use one group when the activation stripes also grow.
        grouped = mx_stream or online_mx or (gather_k and tile_q == 1)
        groups = max(2, 8 // tile_q) if grouped and not (tile_q == 8 and batch >= 8) else 1
        # The paired schedule pipelines 24 KiB per group. The first transfer
        # consumes the panel-ready signal even for a padded request.
        if mx_stream:
            groups = 1
        # One strided copy per group, even when Cu changes on replay.
        variable_groups = tiles == 1 and not fast_batch and tile_q >= 2 and batch <= 32 and (
            (wide and online and packed) or (not wide and not mx and not packed)
        )
        if variable_groups:
            grouped = True
            groups = (2 if tile_q < 8 else 1) if wide else 4
        split_updates = online_mx and batch <= 8 and tile_q >= 6
        span = 5 if split_updates else tile_q
        if split_updates:
            groups = 2
        dual_vector = wide and batch <= 32 and tiles == 1
        # At full occupancy the raw subcore already has KV[1]. For even q
        # the final four-token window is within this request at either parity.
        last_to_raw = online_mx and tile_q in (6, 8) and batch == 32 and has_ape and dest_width >= closes

        # Keep 32-element scale groups intact. At T=2 each worker emits 32 scale bytes.
        q6 = uniform and tile_q == 6
        split_x = fast_segment or (dense_mx and total >= 3)
        if split_x:
            # Each of the four Cube K partitions gets the same number of whole-row stripes.
            workers = 4 * max(n for n in range(1, 17) if total % n == 0)
        elif dense_mx and total == 2:
            workers = 14
        elif fixed_x and total == 1:
            workers = 4
        else:
            vectors = total * hidden // 128
            workers = 48 if q6 and batch <= 2 else next(n for n in range(64, 0, -1) if vectors % n == 0)
        # Aligned stripes use a three-stage load/quantize/store pipeline at large T.
        # Otherwise 16 lanes per K slice clip the last pair to the live input rows.
        row_group = 2
        stream_x = dense_mx and (total == 96 or total >= 160)
        if stream_x:
            stripes_per_worker = total // 16 // (4 if total % 64 == 0 else 2)
        else:
            stripes_per_worker = 2 if online_fixed and total == 256 else 1
        stripe = total * hidden // (workers * stripes_per_worker)
        source_type = BF16 if online else operand
        m_rows = (total + 15) // 16 * 16
        # The large BF16 batches use 2 M x 4 N x 4 K instead of 1 x 8 x 4.
        # Keep the four 1792-wide partials and their FP32 reduction order.
        split_m = bf16_fixed and ((batch == 32 and tile_q >= 5) or large_q6)
        n_groups = 4 if split_m else 8
        n_col = 4 * dim // n_groups
        # In the B16/Q6 indexer each Cube reuses its 96 x 1792 K slice
        # for the auxiliary per-head weights. Keep the original K traversal.
        resident_x = fuse_weights or (not wide and not mx and m_rows <= 64)
        # Linear gathers use the original 8 N groups. A split-M grid needs
        # the 4-group view with twice as many columns per group.
        linear_work = bf16_fixed and tile_q >= 7 and not split_m
        # Read each weight panel once when M fits in L0C. Keep the tiled fallback for larger TND inputs.
        tile_rows = m_rows if m_rows <= 256 else (32 if m_rows % 32 == 0 else 16)
        # The two BF16 M groups own even and odd panels respectively.
        if large_q6:
            tile_rows = 256 if tiled_x else 192
        elif split_m:
            tile_rows = m_rows // 2
        k_l1 = 448 if resident_x and not fuse_weights else 128
        # The 192-row panels use K=256. At M=256, halve K to fit in L1.
        # Both schedules still accumulate in the same 128-column order.
        mx_tile_k = 256 if m_rows <= 256 or (mx_stream and not tiled_x) else 128
        mx_inner = 128
        bf_stages = 3 if bf_stream else 2
        l0_k = k_l1 // 2
        k_slice = hidden // 4
        if fuse_weights and (
            k_slice % l0_k or 2 * (tile_rows + 96) * l0_k * 2 > 64 * 1024
        ):
            raise ValueError("D128 head projection requires aligned K and <=64 KiB L0A")
        k_iters = k_slice // k_l1
        panels = total // tile_rows
        k_tiles = k_slice // mx_tile_k

        # M=32 uses 1024 + 768. M=16,48,64 use 1024 + 512 + 256. Keep four 1792-wide
        # K slices, their accumulation order and the final pairwise FP32 reduction.
        staged = (dense_mx or fast_segment) and m_rows <= 64
        lead = 1024
        early_panel = m_rows <= 32
        second = k_slice - lead if m_rows == 32 else 512
        end = lead + second
        tail = k_slice - end
        resident = fast_cube and m_rows <= 64
        if staged:
            prefetched_tiles = lead // mx_tile_k
        elif resident:
            prefetched_tiles = k_slice // mx_tile_k
        else:
            prefetched_tiles = 3 if m_rows <= 128 else 2
        prefetched_cols = prefetched_tiles * mx_tile_k
        x_groups = 4 if split_x or mx_stream else 1
        x_pitch = hidden // x_groups
        stripe_rows = stripe // k_slice

        paired_mx = online_mx and use_mx_pairs(batch, bound)
        x_rows = (total + 2) // 3 * 3 if paired_mx else total
        lanes_per_slice = max(n for n in range(1, 17) if total % n == 0) if paired_mx else 1
        part_rows = total // lanes_per_slice
        gather_rows = min(2, tile_q)
        contiguous_slices = total % 12 == 0

        # Once all 64 vector subcores are occupied, gather the full local
        # interval. Smaller grids use two-row gathers for each closed pair.
        mx_dense_read = batch == 32 or (batch == 16 and tile_q > 6)
        mx_stream_weights = batch == 32 and tile_q > 4
        reuse_clear = mx_stream_weights or (batch == 16 and tile_q == 8)
        prefix_k = 768 if tile_q <= 6 else 384 if tile_q == 7 else 0
        pair_k = 128 if mx_stream_weights else 256
        gate_head = 0 if mx_dense_read else 512
        active_pool = 5 if batch == 16 else tile_q
        zero_chunks = m_rows // 8 + 4 if mx_dense_read else m_rows

        paired_bf = bf16_fixed and batch <= 32 and (batch < 32 or tile_q <= 7)
        bf_stream_weights = batch == 32 and tile_q > 4
        pair_stages = 3 if m_rows <= 96 else 2
        # Enclose both parities and the two state rows owned by this close.
        span0, span1 = min(tile_q, 2), min(tile_q, 4)
        span2, span3 = max(1, min(tile_q - 1, 5)), max(1, tile_q - 3)

        @T.macro
        def load_weight_panel(wkv, wgate, group, row, column, count, dst):
            if group < 4:
                T.copy(wkv[row : row + n_col, column : column + count], dst[:, :count])
            else:
                T.copy(wgate[row : row + n_col, column : column + count], dst[:, :count])

        @T.macro
        def read_history(Ring, Bias, rows, bias, slot, start, owner):
            if has_ape:
                T.copy(Bias, bias)
            else:
                with T.SimdVF():
                    mask = S.pset(32, "PAT_ALL")
                    z = S.vdup(T.float32(0), F32, mask)
                    for j in T.unroll(2):
                        for c in T.serial(dim // 32):
                            S.vsts(bias[j, c * 64], z, mask, "NORM_B32")
            # Later closes need at most start - 1. Only the owner reads start - 3,
            # which can alias the last candidate at the minimum capacity C = q + 2.
            if owner:
                load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 0, ring_rows, dim)
                load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 1, ring_rows, dim)
            load_history_row(Ring, rows, 0 if slots == 1 else slot, start, 2, ring_rows, dim)

        @T.macro
        def reduce_row(partials, rows, group_base, ng, r, mask, origin):
            for chunk in T.unroll(n_col // 64):
                c = chunk * 64
                lo = S.vadd(
                    S.vld(partials[ng, 0, r, c], "NORM"),
                    S.vld(partials[ng, 1, r, c], "NORM"), mask,
                )
                hi = S.vadd(
                    S.vld(partials[ng, 2, r, c], "NORM"),
                    S.vld(partials[ng, 3, r, c], "NORM"), mask,
                )
                col0 = (group_base + ng) * n_col + c
                S.vsts(rows[3 + origin + r, col0], S.vadd(lo, hi, mask), mask, "NORM_B32")

        @T.macro
        def reduce_groups(partials, rows, group_base, origin):
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for ng in T.unroll(groups):
                    # Bound the instruction footprint at the longer fixed lengths.
                    if span <= 4:
                        for r in T.unroll(span):
                            reduce_row(partials, rows, group_base, ng, r, mask, origin)
                    else:
                        for r in T.serial(span):
                            reduce_row(partials, rows, group_base, ng, r, mask, origin)

        @T.macro
        def reduce_panel(Work, rows, partials, begin):
            # load_panel_group already fetched group 0. Double-buffer the remaining
            # groups without changing the pairwise FP32 reduction within each one.
            reduce_groups(partials, rows, 0, 0)
            pending = T.alloc_shared((1, 4, tile_q, n_col), F32)
            T.annotate_buffer_versions({pending: 2})
            for gi in T.Pipelined(1, n_groups, num_stages=2, annotations={"enable_offset": True}):
                with T.Stage(0):
                    T.copy(Work[gi : gi + 1, :, begin : begin + tile_q, :], pending)
                with T.Stage(1):
                    reduce_groups(pending, rows, gi, 0)

        @T.macro
        def write_compressed(rows, bias, value, gamma, out, encoded, Cache, z, r):
            if z >= 0:
                pool_overlap_and_normalize(rows, bias, value, gamma, out, dim, eps, r, norm_fp32)
                if packed:
                    encode_row(out, encoded, dim, online_mx)
                    T.copy(encoded, Cache[z, :])
                else:
                    T.copy(out, Cache[z, :])

        @T.macro
        def write_batch(rows, bias, value, gamma, out, Cache, Dest, b, start, valid):
            # Each core owns a request. Amortize the SIMD call over its closed blocks.
            count = (valid + start % 2) // 2
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for ci in T.serial(count):
                    first = 2 * ci + 1 - start % 2
                    pool_row(rows, bias, value, gamma, out, dim, eps, first, norm_fp32, mask, ci * dim)
            for ci in T.unroll(min(closes, dest_width)):
                if ci < count:
                    z = Dest[b, ci]
                    if z >= 0:
                        T.copy(out[ci * dim : (ci + 1) * dim], Cache[z, :])

        @T.macro
        def load_bf16_weight(Wkv, Wgate, n_grp, col, start, dst):
            if n_grp < n_groups // 2:
                T.copy(Wkv[col : col + n_col, start : start + k_l1], dst)
            else:
                T.copy(Wgate[col - 2 * dim : col - 2 * dim + n_col, start : start + k_l1], dst)

        @T.macro
        def emit_indices(shard, Starts, Cu, Used, Ids, Idx):
            index_tile = T.alloc_shared((idx_count,), I32)
            for batch_group in T.serial((batch + 31) // 32):
                b_idx = batch_group * 32 + shard
                if b_idx < batch:
                    s0 = T.int64(Starts[b_idx])
                    b0 = b_idx * tile_q if uniform else Cu[b_idx]
                    seg = tile_q if uniform else Cu[b_idx + 1] - b0
                    nvalid = Used[b_idx] if has_used else seg
                    active = Ids[b_idx] >= 0
                    for it in T.serial(tiles):
                        offset_idx = it * tile_q
                        if offset_idx < seg:
                            nidx = T.min(tile_q, seg - offset_idx)
                            for r in T.unroll(tile_q):
                                pos = s0 + offset_idx + r
                                first = T.max(0, 2 * ((pos + 1) // 2 - 1))
                                for j in T.unroll(3):
                                    index_tile[3 * r + j] = T.if_then_else(
                                        active and offset_idx + r < nvalid and first + j <= pos,
                                        (first + j) % max(width, 1),
                                        -1,
                                    )
                            output_idx = 3 * (b0 + offset_idx)
                            T.copy(
                                index_tile[: 3 * nidx],
                                T.view(Idx, (total * 3,), I32)[output_idx : output_idx + 3 * nidx],
                            )

        @T.macro
        def load_panel_group(Work, dst, b, ready):
            with T.PerCoreTask():
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", ready)
                if bf_stream:
                    T.copy(
                        T.view(Work, (m_rows, n_groups, 4, n_col), F32)[
                            b * tile_q : (b + 1) * tile_q, :, :, :
                        ],
                        T.view(dst, (tile_q, n_groups, 4, n_col), F32),
                    )
                else:
                    T.copy(Work[:groups, :, b * tile_q : (b + 1) * tile_q, :], dst)

        @T.macro
        def bf16_panel(X, Wkv, Wgate, Work, x_l1, w_l1, x_l0, w_l0, acc, n_grp, k_id, k0, col, m):
            for kt in T.Pipelined(k_iters, num_stages=bf_stages, annotations={"enable_offset": True}):
                with T.Stage(0):
                    if not resident_x:
                        live = T.min(tile_rows, total - m * tile_rows)
                        T.copy(
                            X[
                                m * tile_rows : m * tile_rows + live,
                                k0 + kt * k_l1 : k0 + (kt + 1) * k_l1,
                            ],
                            x_l1[:live, :],
                        )
                    # With resident X the pipeline has only one weight DMA per step.
                    # The streamed path groups the two alternative weight sources.
                    if resident_x and bf16_fixed:
                        load_bf16_weight(Wkv, Wgate, n_grp, col, k0 + kt * k_l1, w_l1)
                    else:
                        with T.PerCoreTask():
                            load_bf16_weight(Wkv, Wgate, n_grp, col, k0 + kt * k_l1, w_l1)
                with T.Stage(1):
                    for sk in T.Pipelined(2, num_stages=2):
                        T.copy(w_l1[:, sk * l0_k : (sk + 1) * l0_k], w_l0)
                        xk = (kt * k_l1 if resident_x else 0) + sk * l0_k
                        T.copy(x_l1[:, xk : xk + l0_k], x_l0)
                        T.gemm(
                            x_l0,
                            w_l0,
                            acc,
                            transpose_B=True,
                            clear_accum=(kt == 0) & (sk == 0),
                            unit_flag_ctrl=T.Select((kt == k_iters - 1) & (sk == 1), 3, 2),
                        )
            if bf16_fixed and not linear_work:
                # Each Cube writes a disjoint slice. One DMA then gathers all four partials per row.
                T.copy(
                    acc,
                    T.view(Work, (m_rows, n_groups, 4, n_col), F32)[
                        m * tile_rows : (m + 1) * tile_rows, n_grp, k_id, :
                    ],
                    unit_flag_ctrl=3,
                )
            else:
                T.copy(
                    acc, Work[n_grp, k_id, m * tile_rows : (m + 1) * tile_rows, :], unit_flag_ctrl=3
                )

        @T.macro
        def load_ape_only(Bias, bias):
            if has_ape:
                T.copy(Bias, bias)
            else:
                with T.SimdVF():
                    mask = S.pset(32, "PAT_ALL")
                    z = S.vdup(T.float32(0), F32, mask)
                    for j in T.unroll(2):
                        for c in T.serial(dim // 32):
                            S.vsts(bias[j, c * 64], z, mask, "NORM_B32")

        @T.macro
        def add_segment(x, rows, group, offset, nrows):
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for vc in T.serial(8):
                    g = vc // 4
                    c = (vc % 4) * 64
                    for r in T.unroll(nrows):
                        t = S.vadd(S.vld(x[r, 0, g, c]), S.vld(x[r, 1, g, c]), mask)
                        S.vsts(rows[3 + offset + r, group * 256 + vc * 64], t, mask, "NORM_B32")


        @T.macro
        def write_paired_mx(rows, bias, value, gamma, out, encoded, Cache, z, r):
            if z >= 0:
                normalize_paired_mx(rows, bias, value, gamma, out, dim, eps, r, norm_fp32)
                encode_row(out, encoded, dim, True)
                T.copy(encoded, Cache[z, :])


        @T.macro
        def write_paired_bf(rows, bias, value, gamma, out, encoded, Cache, z, r):
            if z >= 0:
                with T.SimdVF():
                    mask = S.pset(32, "PAT_ALL")
                    pool_paired_bf(rows, bias, value, gamma, out, dim, eps, r, norm_fp32, mask, 0)
                T.copy(out, Cache[z, :])

        @T.macro
        def short_stage(Work, rows, buf, b, panel, k0row, num):
            r0 = b * tile_q + k0row
            T.copy(T.view(Work, (2, m_rows, 4, 4, 64), F32)[panel, r0 : r0 + num, :, :, :], buf[:num, :, :, :])
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for r in T.unroll(num):
                    for g in T.serial(4):
                        ab = S.vadd(S.vld(buf[r, g, 0, 0]), S.vld(buf[r, g, 1, 0]), mask)
                        cd = S.vadd(S.vld(buf[r, g, 2, 0]), S.vld(buf[r, g, 3, 0]), mask)
                        S.vsts(
                            rows[3 + k0row + r, panel * 256 + g * 64], S.vadd(ab, cd, mask), mask, "NORM_B32"
                        )

        @T.macro
        def run_mx_pairs(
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
            # MXFP8, D=512. Two projection handoffs, one device launch.
            with T.MixedKernel(32) as (shard, sub):
                n_grp = shard % 8
                k_id = (shard // 8 + n_grp) % 4
                k0 = k_id * k_slice
                T.assume_no_conflict(Work)
                T.assume_no_conflict(XQ)
                T.assume_no_conflict(XS)
                # Each Cube computes 128 KV columns and the corresponding Gate
                # columns. The same 1792 quantized input columns feed both.
                hcol = n_grp * 128
                skv = T.alloc_l1((128, k_slice // 64), "uint16")
                sgate = T.alloc_l1((128, k_slice // 64), "uint16")
                if mx_stream_weights:
                    if prefix_k:
                        lead_w = T.alloc_l1((128, prefix_k), operand)
                        panel_b = T.alloc_l1((128, 128), operand)
                        with T.PerCoreTask():
                            T.copy(Wkv[hcol : hcol + 128, k0 : k0 + prefix_k], lead_w)
                    else:
                        panel_b = T.alloc_l1((128, 128), operand)
                else:
                    wfirst = T.alloc_l1((128, 768), operand)
                    wback = T.alloc_l1((128, 1024), operand)
                    if not mx_dense_read:
                        wnext = T.alloc_l1((128, 512), operand)
                    with T.PerCoreTask():
                        T.copy(Wkv[hcol : hcol + 128, k0 : k0 + 768], wfirst)
                with T.PerCoreTask():
                    T.copy(SWK[hcol : hcol + 128, k0 // 64 : (k0 + k_slice) // 64], skv)
                with T.PerCoreTask():
                    T.copy(SWG[hcol : hcol + 128, k0 // 64 : (k0 + k_slice) // 64], sgate)
                if not mx_stream_weights:
                    with T.PerCoreTask():
                        T.copy(Wkv[hcol : hcol + 128, k0 + 768 : k0 + k_slice], wback)
                    if not mx_dense_read:
                        with T.PerCoreTask():
                            T.copy(Wgate[hcol : hcol + 128, k0 : k0 + 512], wnext)

                # Four K slices have independent producer groups. Idle producers
                # still clear their share of Work and participate in both barriers.
                lane = shard * 2 + sub
                vr = lane % lanes_per_slice * part_rows
                vg = lane // lanes_per_slice
                vs = vg * k_slice
                bf0 = T.alloc_shared((part_rows * 768,), BF16)
                qc0 = T.alloc_shared((part_rows * 768,), "uint8")
                qs0 = T.alloc_shared((part_rows * 24,), "uint8")
                if reuse_clear:
                    # Clear partials before the history read. Reuse the first rows
                    # here so that the FP32 norm weights also fit at M=128.
                    rows = T.alloc_shared((tile_q + 3, 4 * dim), F32)
                if mx_stream_weights:
                    # At B=32, the activation tail has exactly the size of hi_part.
                    hi_part = T.alloc_shared((tile_q, 2, 2, 256), F32)
                    bf1 = T.view(hi_part, (part_rows * 1024,), BF16)
                else:
                    bf1 = T.alloc_shared((part_rows * 1024,), BF16)
                qc1 = T.alloc_shared((part_rows * 1024,), "uint8")
                qs1 = T.alloc_shared((part_rows * 32,), "uint8")
                if lane < 4 * lanes_per_slice:
                    T.copy(X[vr : vr + part_rows, vs : vs + 768], T.view(bf0, (part_rows, 768), BF16))
                    T.copy(X[vr : vr + part_rows, vs + 768 : vs + 1792], T.view(bf1, (part_rows, 1024), BF16))
                if reuse_clear:
                    fill_zero = T.view(rows, ((tile_q + 3) * 4 * dim,), F32)
                else:
                    fill_zero = T.alloc_shared((m_rows * 64,), F32)
                with T.SimdVF():
                    m = S.pset(32, "PAT_ALL")
                    z = S.vdup(T.float32(0), F32)
                    for i in T.serial(zero_chunks):
                        S.vsts(fill_zero[i * 64], z, m, "NORM_B32")
                if reuse_clear:
                    T.copy(T.view(rows, ((tile_q + 3) * 8, 256), F32, strides=(32, 1))[: m_rows // 4, :],
                           T.view(Work, (64, m_rows // 4, 256), F32)[lane, :, :])
                elif mx_dense_read:
                    T.copy(T.view(fill_zero, (m_rows // 4, 256), F32, strides=(32, 1)),
                           T.view(Work, (64, m_rows // 4, 256), F32)[lane, :, :])
                else:
                    T.copy(fill_zero, T.view(Work, (64, m_rows * 64), F32)[lane, :])
                if lane < 4 * lanes_per_slice:
                    encode_stripe(bf0, qc0, qs0, 0, 0, part_rows * 768, True)
                    out0 = vg * total * k_slice + vr * 768 if contiguous_slices else (vg * total + vr) * 768
                    T.copy(qc0, T.view(XQ, (x_rows * hidden,), "uint8")[out0 : out0 + part_rows * 768], l2_cache_ctrl="NORMAL_FV")
                    T.copy(qs0, T.view(XS, (x_rows * hidden // 32,), "uint8")[out0 // 32 : out0 // 32 + part_rows * 24], l2_cache_ctrl="NORMAL_FV")
                T.ascend_sync_inter_arrive("PIPE_MTE3", 4)
                T.ascend_sync_inter_wait("PIPE_MTE3", 4)
                if sub == 0:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 13)
                if lane < 4 * lanes_per_slice:
                    encode_stripe(bf1, qc1, qs1, 0, 0, part_rows * 1024, True)
                    out1 = vg * total * k_slice + 768 * total + vr * 1024 if contiguous_slices else ((vg + 3) * total + vr) * 1024
                    T.copy(qc1, T.view(XQ, (x_rows * hidden,), "uint8")[out1 : out1 + part_rows * 1024], l2_cache_ctrl="NORMAL_FV")
                    T.copy(qs1, T.view(XS, (x_rows * hidden // 32,), "uint8")[out1 // 32 : out1 // 32 + part_rows * 32], l2_cache_ctrl="NORMAL_FV")
                T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                if sub == 0:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)

                # Adjacent K slices add into one FP32 slot. Each of the two slots
                # has exactly two writers. Publish KV before its Gate counterpart.
                sx = T.alloc_l1((tile_rows, 12), "uint16")
                stail = T.alloc_l1((tile_rows, 16), "uint16")
                xr = T.alloc_l1((tile_rows, 768), operand)
                xt = T.alloc_l1((tile_rows, 1024), operand)
                la = T.alloc_l0a((tile_rows, pair_k), operand)
                lb = T.alloc_l0b((128, pair_k), operand)
                lsa = T.alloc_l0a_sf(la)
                lsb = T.alloc_l0b_sf(lb)
                if mx_stream_weights:
                    T.annotate_buffer_versions({la: 2, lb: 2, panel_b: 2})
                else:
                    T.annotate_buffer_versions({la: 2, lb: 2})
                kvdot = T.alloc_l0c((tile_rows, 128), F32)
                gdot = T.alloc_l0c((tile_rows, 128), F32)
                # A 768-wide panel does not generally divide a whole K slice.
                # For nonintegral boundaries, all four heads precede the four tails.
                head_row = k_id * total * k_slice // 768 if contiguous_slices else k_id * total
                tail_row = (k_id * total * k_slice + 768 * total) // 1024 if contiguous_slices else (k_id + 3) * total
                with T.PerCoreTask():
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 13)
                    T.copy(T.view(XS, (x_rows * hidden // 768, 12), "uint16")[head_row : head_row + total, :], sx[:total, :])
                T.copy(T.view(XQ, (x_rows * hidden // 768, 768), operand)[head_row : head_row + total, :], xr[:total, :])
                with T.PerCoreTask():
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7)
                    T.copy(T.view(XS, (x_rows * hidden // 1024, 16), "uint16")[tail_row : tail_row + total, :], stail[:total, :])
                T.copy(T.view(XQ, (x_rows * hidden // 1024, 1024), operand)[tail_row : tail_row + total, :], xt[:total, :])
                if mx_stream_weights:
                    if prefix_k:
                        for i in T.Pipelined(prefix_k // 128, num_stages=2):
                            T.copy(xr[:, i * 128 : (i + 1) * 128], la)
                            T.copy(lead_w[:, i * 128 : (i + 1) * 128], lb)
                            T.copy(sx[:, i * 2 : (i + 1) * 2], lsa)
                            T.copy(skv[:, i * 2 : (i + 1) * 2], lsb)
                            T.gemm_blockscaled(la, lb, kvdot, lsa, lsb, transpose_B=True, clear_accum=i == 0, unit_flag_ctrl=2)
                        if prefix_k == 384:
                            for i in T.Pipelined(3, num_stages=2):
                                T.copy(Wkv[hcol : hcol + 128, k0 + 384 + i * 128 : k0 + 384 + (i + 1) * 128], panel_b)
                                T.copy(xr[:, 384 + i * 128 : 384 + (i + 1) * 128], la)
                                T.copy(panel_b, lb)
                                T.copy(sx[:, 6 + i * 2 : 6 + (i + 1) * 2], lsa)
                                T.copy(skv[:, 6 + i * 2 : 6 + (i + 1) * 2], lsb)
                                T.gemm_blockscaled(
                                    la, lb, kvdot, lsa, lsb, transpose_B=True, clear_accum=False,
                                    unit_flag_ctrl=2,
                                )
                    else:
                        for i in T.Pipelined(6, num_stages=2):
                            T.copy(Wkv[hcol : hcol + 128, k0 + 0 + i * 128 : k0 + 0 + (i + 1) * 128], panel_b)
                            T.copy(xr[:, 0 + i * 128 : 0 + (i + 1) * 128], la)
                            T.copy(panel_b, lb)
                            T.copy(sx[:, 0 + i * 2 : 0 + (i + 1) * 2], lsa)
                            T.copy(skv[:, 0 + i * 2 : 0 + (i + 1) * 2], lsb)
                            T.gemm_blockscaled(
                                la, lb, kvdot, lsa, lsb, transpose_B=True, clear_accum=i == 0,
                                unit_flag_ctrl=2,
                            )
                    for i in T.Pipelined(8, num_stages=2):
                        T.copy(Wkv[hcol : hcol + 128, k0 + 768 + i * 128 : k0 + 768 + (i + 1) * 128], panel_b)
                        T.copy(xt[:, 0 + i * 128 : 0 + (i + 1) * 128], la)
                        T.copy(panel_b, lb)
                        T.copy(stail[:, 0 + i * 2 : 0 + (i + 1) * 2], lsa)
                        T.copy(skv[:, 12 + i * 2 : 12 + (i + 1) * 2], lsb)
                        T.gemm_blockscaled(
                            la, lb, kvdot, lsa, lsb, transpose_B=True, clear_accum=False,
                            unit_flag_ctrl=T.Select(i == 7, 3, 2),
                        )
                else:
                    for i in T.Pipelined(3, num_stages=2):
                        sf0 = 0 + i * 4
                        T.copy(xr[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                        T.copy(wfirst[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                        T.copy(sx[:, sf0 : sf0 + 4], lsa)
                        T.copy(skv[:, sf0 : sf0 + 4], lsb)
                        T.gemm_blockscaled(
                            la, lb, kvdot, lsa, lsb, transpose_B=True, clear_accum=i == 0, unit_flag_ctrl=2
                        )
                    T.copy(Wgate[hcol : hcol + 128, k0 + gate_head : k0 + gate_head + 768], wfirst)
                    for i in T.Pipelined(4, num_stages=2):
                        sf0 = 12 + i * 4
                        T.copy(xt[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                        T.copy(wback[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                        T.copy(stail[:, sf0 - 12 : sf0 - 12 + 4], lsa)
                        T.copy(skv[:, sf0 : sf0 + 4], lsb)
                        T.gemm_blockscaled(
                            la,
                            lb,
                            kvdot,
                            lsa,
                            lsb,
                            transpose_B=True,
                            clear_accum=False,
                            unit_flag_ctrl=T.Select(i == 3, 3, 2),
                        )
                    T.copy(Wgate[hcol : hcol + 128, k0 + gate_head + 768 : k0 + k_slice], wback[:, :1024 - gate_head])
                sl = (n_grp % 2) * 128
                T.set_atomic("add", "float32")
                T.copy(
                    kvdot,
                    T.view(Work, (4, m_rows, 2, 2, 256), F32)[
                        n_grp // 4 + 0, :, k_id // 2, (n_grp // 2) % 2, sl : sl + 128
                    ],
                    unit_flag_ctrl=3,
                )
                T.set_atomic_none()
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                if mx_stream_weights:
                    for i in T.Pipelined(6, num_stages=2):
                        T.copy(Wgate[hcol : hcol + 128, k0 + 0 + i * 128 : k0 + 0 + (i + 1) * 128], panel_b)
                        T.copy(xr[:, 0 + i * 128 : 0 + (i + 1) * 128], la)
                        T.copy(panel_b, lb)
                        T.copy(sx[:, 0 + i * 2 : 0 + (i + 1) * 2], lsa)
                        T.copy(sgate[:, 0 + i * 2 : 0 + (i + 1) * 2], lsb)
                        T.gemm_blockscaled(
                            la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=i == 0,
                            unit_flag_ctrl=2,
                        )
                    for i in T.Pipelined(8, num_stages=2):
                        T.copy(Wgate[hcol : hcol + 128, k0 + 768 + i * 128 : k0 + 768 + (i + 1) * 128], panel_b)
                        T.copy(xt[:, 0 + i * 128 : 0 + (i + 1) * 128], la)
                        T.copy(panel_b, lb)
                        T.copy(stail[:, 0 + i * 2 : 0 + (i + 1) * 2], lsa)
                        T.copy(sgate[:, 12 + i * 2 : 12 + (i + 1) * 2], lsb)
                        T.gemm_blockscaled(
                            la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=False,
                            unit_flag_ctrl=T.Select(i == 7, 3, 2),
                        )
                else:
                    if mx_dense_read:
                        for i in T.Pipelined(3, num_stages=2):
                            T.copy(xr[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                            T.copy(wfirst[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                            T.copy(sx[:, 0 + i * 4 : 0 + (i + 1) * 4], lsa)
                            T.copy(sgate[:, 0 + i * 4 : 0 + (i + 1) * 4], lsb)
                            T.gemm_blockscaled(
                                la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=i == 0,
                                unit_flag_ctrl=2,
                            )
                        for i in T.Pipelined(4, num_stages=2):
                            T.copy(xt[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                            T.copy(wback[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                            T.copy(stail[:, 0 + i * 4 : 0 + (i + 1) * 4], lsa)
                            T.copy(sgate[:, 12 + i * 4 : 12 + (i + 1) * 4], lsb)
                            T.gemm_blockscaled(
                                la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=False,
                                unit_flag_ctrl=T.Select(i == 3, 3, 2),
                            )
                    else:
                        for i in T.Pipelined(2, num_stages=2):
                            sf0 = 0 + i * 4
                            T.copy(xr[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                            T.copy(wnext[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                            T.copy(sx[:, sf0 : sf0 + 4], lsa)
                            T.copy(sgate[:, sf0 : sf0 + 4], lsb)
                            T.gemm_blockscaled(
                                la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=i == 0, unit_flag_ctrl=2
                            )
                        for i in T.Pipelined(1, num_stages=2):
                            sf0 = 8 + i * 4
                            T.copy(xr[:, 512 + i * 256 : 512 + (i + 1) * 256], la)
                            T.copy(wfirst[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                            T.copy(sx[:, sf0 : sf0 + 4], lsa)
                            T.copy(sgate[:, sf0 : sf0 + 4], lsb)
                            T.gemm_blockscaled(
                                la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=False, unit_flag_ctrl=2
                            )
                        for i in T.Pipelined(2, num_stages=2):
                            sf0 = 12 + i * 4
                            T.copy(xt[:, 0 + i * 256 : 0 + (i + 1) * 256], la)
                            T.copy(wfirst[:, 256 + i * 256 : 256 + (i + 1) * 256], lb)
                            T.copy(stail[:, sf0 - 12 : sf0 - 12 + 4], lsa)
                            T.copy(sgate[:, sf0 : sf0 + 4], lsb)
                            T.gemm_blockscaled(
                                la, lb, gdot, lsa, lsb, transpose_B=True, clear_accum=False, unit_flag_ctrl=2
                            )
                        for i in T.Pipelined(2, num_stages=2):
                            sf0 = 20 + i * 4
                            T.copy(xt[:, 512 + i * 256 : 512 + (i + 1) * 256], la)
                            T.copy(wback[:, 0 + i * 256 : 0 + (i + 1) * 256], lb)
                            T.copy(stail[:, sf0 - 12 : sf0 - 12 + 4], lsa)
                            T.copy(sgate[:, sf0 : sf0 + 4], lsb)
                            T.gemm_blockscaled(
                                la,
                                lb,
                                gdot,
                                lsa,
                                lsb,
                                transpose_B=True,
                                clear_accum=False,
                                unit_flag_ctrl=T.Select(i == 1, 3, 2),
                            )
                T.set_atomic("add", "float32")
                T.copy(
                    gdot,
                    T.view(Work, (4, m_rows, 2, 2, 256), F32)[
                        n_grp // 4 + 2, :, k_id // 2, (n_grp // 2) % 2, sl : sl + 128
                    ],
                    unit_flag_ctrl=3,
                )
                T.set_atomic_none()
                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 12)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 28)

                if not reuse_clear:
                    rows = T.alloc_shared((tile_q + 3, 4 * dim), F32)
                bias = T.alloc_shared((2, 2 * dim), F32)
                gamma = T.alloc_shared((dim,), norm_dtype)
                value = T.alloc_shared((dim,), F32)
                out = T.alloc_shared((dim,), BF16)
                raw_tile = T.alloc_shared((tile_q, dim), BF16)
                encoded = T.alloc_shared((stride,), cache_type)
                T.assume_no_conflict(Cache)
                b = shard % batch
                m0 = b * tile_q
                slot = Ids[b]
                start = Starts[b]
                valid_length = Used[b] if has_used else tile_q
                if sub == 1:
                    emit_indices(shard, Starts, Cu, Used, Ids, Idx)
                # At C=q+2 the final write aliases start-3. The same AIC owns
                # the reader (subcore 0) and writer (subcore 1) of that slot.
                ci = shard // batch + (32 // batch - 1) * sub
                if mx_dense_read:
                    if slot >= 0:
                        if sub == 0:
                            read_history(Ring, Bias, rows, bias, slot, start, shard < batch)
                        elif batch == 16:
                            load_ape_only(Bias, bias)
                else:
                    if slot >= 0 and (sub == 0 or shard >= batch) and ci < closes:
                        if ci < 2:
                            read_history(Ring, Bias, rows, bias, slot, start, shard < batch)
                        else:
                            load_ape_only(Bias, bias)
                T.assume_no_conflict(Ring)
                lo_part = T.alloc_shared((tile_q, 2, 2, 256), F32)
                if not mx_stream_weights:
                    hi_part = T.alloc_shared((tile_q, 2, 2, 256), F32)
                if sub == 0:
                    with T.PerCoreTask():
                        T.copy(Gamma[:256], gamma[:256])
                        T.ascend_cross_core_set_flag(1, "PIPE_MTE2", 11)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 9)
                        # Local delivery precedes the all-AIV barrier protecting shared FP32 pairs.
                        T.ascend_sync_inter_arrive("PIPE_MTE2", 5)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 5)
                else:
                    with T.PerCoreTask():
                        T.copy(Gamma, gamma)
                        T.ascend_cross_core_set_flag(1, "PIPE_MTE2", 11)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 10)
                        # Local delivery precedes the all-AIV barrier protecting shared FP32 pairs.
                        T.ascend_sync_inter_arrive("PIPE_MTE2", 5)
                        T.ascend_sync_inter_wait("PIPE_MTE2", 5)
                if sub == 1 and shard < batch:
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[0, m0 : m0 + tile_q, :, :, :],
                        lo_part[:tile_q, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[1, m0 : m0 + tile_q, :, :, :],
                        hi_part[:tile_q, :, :, :],
                    )
                    add_segment(lo_part, rows, 0, 0, tile_q)

                elif mx_dense_read:
                    first_t = T.if_then_else(shard < batch, 0, T.if_then_else(sub == 0, 0, 1))
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[0, m0 + first_t : m0 + first_t + active_pool, :, :, :],
                        lo_part[:active_pool, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[1, m0 + first_t : m0 + first_t + active_pool, :, :, :],
                        hi_part[:active_pool, :, :, :],
                    )
                    add_segment(lo_part, rows, 0, first_t, active_pool)
                    add_segment(hi_part, rows, 2, first_t, active_pool)
                elif (sub == 0 or shard >= batch) and ci < closes:
                    low = T.max(0, ci * 2 - 2 - start % 2)
                    high = T.min(tile_q - gather_rows, T.max(0, ci * 2 - start % 2))
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[0, m0 + low : m0 + low + gather_rows, :, :, :],
                        lo_part[:gather_rows, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[1, m0 + high : m0 + high + gather_rows, :, :, :],
                        hi_part[:gather_rows, :, :, :],
                    )
                    add_segment(lo_part, rows, 0, low, gather_rows)
                    add_segment(hi_part, rows, 2, high, gather_rows)
                if sub == 1 and shard < batch and slot >= 0:
                    with T.SimdVF():
                        mask = S.pset(32, "PAT_ALL")
                        for r in T.serial(tile_q):
                            acc_sq = T.alloc_var("float32x64", init=S.vdup(T.float32(0), F32, mask))
                            for chunk in T.serial(dim // 64):
                                x = S.vadd(
                                    S.vld(hi_part[r, 0, chunk // 4, (chunk % 4) * 64]),
                                    S.vld(hi_part[r, 1, chunk // 4, (chunk % 4) * 64]),
                                    mask,
                                )
                                S.vsts(rows[3 + r, dim + chunk * 64], x, mask, "NORM_B32")
                                acc_sq = S.vadd(acc_sq, S.vmul(x, x, mask), mask)
                            sq = S.vdupv(S.vcadd(acc_sq, mask), mask, pos="POS_LOWEST")
                            denom = S.vsqrt(
                                S.vadds(S.vmuls(sq, T.float32(1.0 / dim), mask), T.float32(eps), mask),
                                mask,
                            )
                            scale = S.vdiv(S.vdup(T.float32(1), F32, mask), denom, mask)
                            for chunk in T.serial(dim // 64):
                                c = chunk * 64
                                x = S.vadd(
                                    S.vld(hi_part[r, 0, chunk // 4, (chunk % 4) * 64]),
                                    S.vld(hi_part[r, 1, chunk // 4, (chunk % 4) * 64]),
                                    mask,
                                )
                                gain = (
                                    S.vld(gamma[c])
                                    if norm_fp32
                                    else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask)
                                )
                                y = S.vmul(S.vmul(x, scale, mask), gain, mask)
                                S.vsts(raw_tile[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32")
                    if valid_length == tile_q and width >= tile_q:
                        head0 = T.int64(start) % max(width, 1)
                        n0 = T.min(T.int64(tile_q), width - head0)
                        T.copy(raw_tile[:n0, :], Window[b, head0 : head0 + n0, :])
                        if n0 < tile_q:
                            T.copy(raw_tile[n0:, :], Window[b, : tile_q - n0, :])
                    else:
                        for r in T.serial(tile_q):
                            if r < valid_length:
                                T.copy(raw_tile[r, :], Window[b, (T.int64(start) + r) % max(width, 1), :])
                            else:
                                zero_raw(out, dim)
                                T.copy(out, Window[b, (T.int64(start) + r) % max(width, 1), :])

                if sub == 0:
                    with T.PerCoreTask():
                        T.copy(Gamma[256:], gamma[256:])
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 12)
                else:
                    with T.PerCoreTask():
                        T.copy(Gamma[:16], gamma[:16])
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 12)
                if sub == 1 and shard < batch:
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[2, m0 : m0 + tile_q, :, :, :],
                        lo_part[:tile_q, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[3, m0 : m0 + tile_q, :, :, :],
                        hi_part[:tile_q, :, :, :],
                    )
                    add_segment(lo_part, rows, 4, 0, tile_q)
                    add_segment(hi_part, rows, 6, 0, tile_q)
                elif mx_dense_read:
                    first_t = T.if_then_else(shard < batch, 0, T.if_then_else(sub == 0, 0, 1))
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[2, m0 + first_t : m0 + first_t + active_pool, :, :, :],
                        lo_part[:active_pool, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[3, m0 + first_t : m0 + first_t + active_pool, :, :, :],
                        hi_part[:active_pool, :, :, :],
                    )
                    add_segment(lo_part, rows, 4, first_t, active_pool)
                    add_segment(hi_part, rows, 6, first_t, active_pool)
                elif (sub == 0 or shard >= batch) and ci < closes:
                    low = T.max(0, ci * 2 - 2 - start % 2)
                    high = T.min(tile_q - gather_rows, T.max(0, ci * 2 - start % 2))
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[2, m0 + low : m0 + low + gather_rows, :, :, :],
                        lo_part[:gather_rows, :, :, :],
                    )
                    T.copy(
                        T.view(Work, (4, m_rows, 2, 2, 256), F32)[3, m0 + high : m0 + high + gather_rows, :, :, :],
                        hi_part[:gather_rows, :, :, :],
                    )
                    add_segment(lo_part, rows, 4, low, gather_rows)
                    add_segment(hi_part, rows, 6, high, gather_rows)
                T.ascend_cross_core_wait_flag(1, "PIPE_MTE3", 11)
                if sub == 1 and shard < batch and slot >= 0:
                    # C >= q + 2, so the valid prefix wraps at most once.
                    head = start % ring_rows
                    before = T.min(valid_length, ring_rows - head)
                    if before > 0:
                        T.copy(
                            rows[3 : 3 + before, :],
                            Ring[0 if slots == 1 else slot, head : head + before, :],
                        )
                    if valid_length > before:
                        T.copy(
                            rows[3 + before : 3 + valid_length, :],
                            Ring[0 if slots == 1 else slot, : valid_length - before, :],
                        )
                # A zero-width slot tensor has no addressable elements. Drop
                # page writes at specialization time, before index lowering.
                if dest_width > 0:
                    if mx_dense_read:
                        if slot >= 0:
                            # For B=16, three dedicated workers handle closes 0..2 and
                            # the Raw worker also owns close 3. B=32 pools on subcore 0.
                            if batch == 16:
                                ci = T.if_then_else(sub == 1 and shard < batch, 3, shard // batch + sub)
                                r = 2 * ci + 1 - start % 2
                                if r < valid_length and ci < dest_width:
                                    write_paired_mx(rows, bias, value, gamma, out, encoded, Cache, Dest[b, ci], r)
                            elif sub == 0:
                                for j in T.serial(closes):
                                    ci = j
                                    r = 2 * ci + 1 - start % 2
                                    if r < valid_length and ci < dest_width:
                                        write_paired_mx(rows, bias, value, gamma, out, encoded, Cache, Dest[b, ci], r)
                    else:
                        if ((sub == 0 or shard >= batch) and ci < closes) and slot >= 0:
                            r = 2 * ci + 1 - start % 2
                            if r < valid_length and ci < dest_width:
                                write_paired_mx(rows, bias, value, gamma, out, encoded, Cache, Dest[b, ci], r)

        @T.macro
        def reduce_bf_panel(Work, rows, buf, b, role, panel):
            if bf_stream_weights:
                if role == 0:
                    short_stage(Work, rows, buf, b, panel, 0, 4)
                else:
                    short_stage(Work, rows, buf, b, panel, 1, tile_q - 1)
            elif role == 0:
                short_stage(Work, rows, buf, b, panel, 0, span0)
            elif role == 1 and closes > 1:
                short_stage(Work, rows, buf, b, panel, 0, span1)
            elif role == 2 and closes > 2:
                short_stage(Work, rows, buf, b, panel, 1, span2)
            elif role == 3 and closes > 3:
                short_stage(Work, rows, buf, b, panel, 3, span3)

        @T.macro
        def run_bf_pairs(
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
            # D=128. The first and the last pair of the request share one AIC.
            # Only the two paired subcores can alias start-3 at minimum capacity.
            with T.MixedKernel(32) as (shard, sub):
                T.assume_no_conflict(Work)
                # Initialize the FP32 pairs before FixPipe feeds them. Adjacent
                # shards have the same destination, with exactly two contributions.
                zv = T.alloc_shared((m_rows * 32,), F32)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    z = S.vdup(T.float32(0), F32)
                    for zi in T.serial(m_rows // 16 + 4):
                        S.vsts(zv[zi * 64], z, full, "NORM_B32")
                lane = shard * 2 + sub
                T.copy(T.view(zv, (m_rows // 8, 256), F32, strides=(32, 1)),
                       T.view(Work, (64, m_rows // 8, 256), F32)[lane, :, :])
                T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                if sub == 0:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)

                # Four N groups across eight 896-column K shards. The second
                # projection reuses the same inputs. Publish KV as soon as it lands.
                gn = shard % 4
                kn = shard // 4
                posn = gn * 64
                posk = kn * 896
                T.set_mmad_direction("m")
                if bf_stream_weights:
                    xa = T.alloc_l0a((m_rows, 64), BF16)
                    wb = T.alloc_l0b((64, 64), BF16)
                    p = T.alloc_l0c((m_rows, 64), F32)
                    q = T.alloc_l0c((m_rows, 64), F32)
                    x0 = T.alloc_l1((m_rows, 384), BF16)
                    x1 = T.alloc_l1((m_rows, 512), BF16)
                    w0 = T.alloc_l1((64, 384), BF16)
                    buf = T.alloc_l1((64, 64), BF16)
                    T.annotate_buffer_versions({xa: 2, wb: 2, buf: 2})
                    with T.PerCoreTask():
                        T.copy(X[:, posk : posk + 384], x0)
                    with T.PerCoreTask():
                        T.copy(Wkv[posn : posn + 64, posk : posk + 384], w0)
                    with T.PerCoreTask():
                        T.copy(X[:, posk + 384 : posk + 896], x1)
                    for it in T.Pipelined(6, num_stages=2):
                        T.copy(w0[:, it * 64 : (it + 1) * 64], wb)
                        T.copy(x0[:, it * 64 : (it + 1) * 64], xa)
                        T.gemm(xa, wb, p, transpose_B=True, clear_accum=it == 0, unit_flag_ctrl=2)
                    for it in T.Pipelined(8, num_stages=2):
                        T.copy(Wkv[posn : posn + 64, posk + 384 + it * 64 : posk + 384 + (it + 1) * 64], buf)
                        T.copy(buf, wb)
                        T.copy(x1[:, it * 64 : (it + 1) * 64], xa)
                        T.gemm(xa, wb, p, transpose_B=True, clear_accum=False, unit_flag_ctrl=T.Select(it == 7, 3, 2))
                else:
                    xa = T.alloc_l0a((m_rows, 112), BF16)
                    wb = T.alloc_l0b((64, 112), BF16)
                    T.annotate_buffer_versions({xa: pair_stages, wb: pair_stages})
                    p = T.alloc_l0c((m_rows, 64), F32)
                    q = T.alloc_l0c((m_rows, 64), F32)
                    x0 = T.alloc_l1((m_rows, 448), BF16)
                    x1 = T.alloc_l1((m_rows, 448), BF16)
                    v0 = T.alloc_l1((64, 448), BF16)
                    v1 = T.alloc_l1((64, 448), BF16)
                    g0 = T.alloc_l1((64, 448), BF16)
                    g1 = T.alloc_l1((64, 448), BF16)
                    with T.PerCoreTask():
                        T.copy(X[:, posk + 0 : posk + 448], x0[:total, :])
                    with T.PerCoreTask():
                        T.copy(Wkv[posn : posn + 64, posk + 0 : posk + 448], v0)
                    with T.PerCoreTask():
                        T.copy(X[:, posk + 448 : posk + 896], x1[:total, :])
                    with T.PerCoreTask():
                        T.copy(Wkv[posn : posn + 64, posk + 448 : posk + 896], v1)
                    with T.PerCoreTask():
                        T.copy(Wgate[posn : posn + 64, posk + 0 : posk + 448], g0)
                    for it in T.Pipelined(4, num_stages=pair_stages):
                        T.copy(v0[:, 0 + it * 112 : 0 + (it + 1) * 112], wb)
                        T.copy(x0[:, 0 + it * 112 : 0 + (it + 1) * 112], xa)
                        T.gemm(xa, wb, p, transpose_B=True, clear_accum=it == 0, unit_flag_ctrl=2)
                    with T.PerCoreTask():
                        T.copy(Wgate[posn : posn + 64, posk + 448 : posk + 896], g1)
                    for it in T.Pipelined(4, num_stages=pair_stages):
                        T.copy(v1[:, 0 + it * 112 : 0 + (it + 1) * 112], wb)
                        T.copy(x1[:, 0 + it * 112 : 0 + (it + 1) * 112], xa)
                        T.gemm(
                            xa, wb, p, transpose_B=True, clear_accum=False, unit_flag_ctrl=T.Select(it == 3, 3, 2)
                        )
                T.set_atomic("add", "float32")
                with T.PerCoreTask():
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 7)
                    T.copy(p, T.view(Work, (2, m_rows, 4, 4, 64), F32)[0, :, gn, kn // 2, :], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_LV")
                T.set_atomic_none()
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 13)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 29)
                if bf_stream_weights:
                    with T.PerCoreTask():
                        T.copy(Wgate[posn : posn + 64, posk : posk + 384], w0)
                    for it in T.Pipelined(6, num_stages=2):
                        T.copy(w0[:, it * 64 : (it + 1) * 64], wb)
                        T.copy(x0[:, it * 64 : (it + 1) * 64], xa)
                        T.gemm(xa, wb, q, transpose_B=True, clear_accum=it == 0, unit_flag_ctrl=2)
                    for it in T.Pipelined(8, num_stages=2):
                        T.copy(Wgate[posn : posn + 64, posk + 384 + it * 64 : posk + 384 + (it + 1) * 64], buf)
                        T.copy(buf, wb)
                        T.copy(x1[:, it * 64 : (it + 1) * 64], xa)
                        T.gemm(xa, wb, q, transpose_B=True, clear_accum=False, unit_flag_ctrl=T.Select(it == 7, 3, 2))
                else:
                    for it in T.Pipelined(4, num_stages=pair_stages):
                        T.copy(g0[:, 0 + it * 112 : 0 + (it + 1) * 112], wb)
                        T.copy(x0[:, 0 + it * 112 : 0 + (it + 1) * 112], xa)
                        T.gemm(xa, wb, q, transpose_B=True, clear_accum=it == 0, unit_flag_ctrl=2)
                    for it in T.Pipelined(4, num_stages=pair_stages):
                        T.copy(g1[:, 0 + it * 112 : 0 + (it + 1) * 112], wb)
                        T.copy(x1[:, 0 + it * 112 : 0 + (it + 1) * 112], xa)
                        T.gemm(
                            xa, wb, q, transpose_B=True, clear_accum=False, unit_flag_ctrl=T.Select(it == 3, 3, 2)
                        )
                T.set_atomic("add", "float32")
                T.copy(q, T.view(Work, (2, m_rows, 4, 4, 64), F32)[1, :, gn, kn // 2, :], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_LV")
                T.set_atomic_none()
                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 25)

                rows = T.alloc_shared((3 + tile_q, 4 * dim), F32)
                bias = T.alloc_shared((2, 2 * dim), F32)
                gamma = T.alloc_shared((dim,), norm_dtype)
                value = T.alloc_shared((dim,), F32)
                out = T.alloc_shared((dim,), BF16)
                encoded = T.alloc_shared((stride,), cache_type)
                # The barriers below include idle lanes. Map the first and last
                # roles to the two subcores that protect their shared history.
                T.assume_no_conflict(Cache)
                T.assume_no_conflict(Ring)
                if bf_stream_weights:
                    role = sub
                else:
                    team = shard // batch
                    if closes == 3:
                        role = (team // 2) * 4 + team % 2 + 2 * sub
                    elif closes == 4:
                        role = (team // 2) * 4 + T.if_then_else(sub == 0, team % 2, 3 - team % 2)
                    else:
                        role = team * 2 + sub
                b = shard % batch
                slot = Ids[b]
                start = Starts[b]
                # Keep both subcores' store bounds data-dependent on the TND
                # segment even when no valid-length vector is supplied.
                if bf_stream_weights:
                    valid = Used[b] if has_used else Cu[b + 1] - Cu[b]
                else:
                    valid = Used[b] if has_used else tile_q
                if slot >= 0 and role < closes:
                    if bf_stream_weights and sub == 1:
                        load_ape_only(Bias, bias)
                    else:
                        read_history(Ring, Bias, rows, bias, slot, start, role == 0)
                # Both AIVs signal on MTE2 and wait on MTE3 before updating the ring.
                bs0 = T.alloc_shared((tile_q, 4, 4, 64), F32)
                with T.PerCoreTask():
                    T.copy(Gamma[0:64], gamma[0:64])
                    T.ascend_cross_core_set_flag(1, "PIPE_MTE2", 11)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 13)
                    # Local delivery precedes the all-AIV barrier protecting shared FP32 pairs.
                    T.ascend_sync_inter_arrive("PIPE_MTE2", 5)
                    T.ascend_sync_inter_wait("PIPE_MTE2", 5)
                reduce_bf_panel(Work, rows, bs0, b, role, 0)
                with T.PerCoreTask():
                    T.copy(Gamma[64:128], gamma[64:128])
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 9)
                reduce_bf_panel(Work, rows, bs0, b, role, 1)
                T.ascend_cross_core_wait_flag(1, "PIPE_MTE3", 11)
                if bf_stream_weights:
                    if slot >= 0 and sub * 4 < valid:
                        offset = sub * 4
                        count = T.min(4, valid - offset)
                        head = (start + offset) % ring_rows
                        front = T.min(ring_rows - head, count)
                        T.copy(rows[3 + offset : 3 + offset + front, :], Ring[0 if slots == 1 else slot, head : head + front, :])
                        if front < count:
                            T.copy(rows[3 + offset + front : 3 + offset + count, :], Ring[0 if slots == 1 else slot, : count - front, :])
                        if dest_width > 0:
                            for i in T.unroll(2):
                                ci = sub * 2 + i
                                r = 2 * ci + 1 - start % 2
                                if r < valid and ci < dest_width:
                                    write_paired_bf(rows, bias, value, gamma, out, encoded, Cache, Dest[b, ci], r)
                else:
                    if slot >= 0 and role < closes:
                        for tt in T.unroll(2):
                            pos = role * 2 + tt
                            if pos < valid:
                                T.copy(
                                    rows[3 + pos, :], Ring[0 if slots == 1 else slot, (start + pos) % ring_rows, :], l2_cache_ctrl="NORMAL_FV"
                                )
                    if dest_width > 0:
                        if slot >= 0 and role < closes:
                            close = role * 2 + 1 - start % 2
                            if close < valid and role < dest_width:
                                write_paired_bf(rows, bias, value, gamma, out, encoded, Cache, Dest[b, role], close)

        @T.macro
        def project_heads(x_l1, HeadW, Partial, group, k_id, k0):
            # Groups 0..3 own 16 heads each. Four K shards contribute
            # independently before the compressor's existing FIX barrier.
            # Match the compressor's K=64 L0 panels. Budget both ping-pong
            # pairs even when TileLang doesn't reuse the preceding bf16_panel
            # allocation: 2 * (96*64 + 96*64) * 2 B = 48 KiB in L0A.
            panel = T.alloc_l1((16, l0_k), BF16)
            a = T.alloc_l0a((96, l0_k), BF16)
            b = T.alloc_l0b((16, l0_k), BF16)
            dot = T.alloc_l0c((96, 16), F32)
            T.annotate_buffer_versions({panel: 2, a: 2, b: 2})
            offset = group * 16
            for j in T.Pipelined(k_slice // l0_k, num_stages=2):
                k = j * l0_k
                T.copy(HeadW[offset : offset + 16, k0 + k : k0 + k + l0_k], panel)
                T.copy(x_l1[:, k : k + l0_k], a)
                T.copy(panel, b)
                T.gemm(a, b, dot, transpose_B=True, clear_accum=(j == 0))
            T.copy(dot, Partial[k_id, :, offset : offset + 16])

        @T.macro
        def reduce_heads(Partial, Heads, shard):
            parts = T.alloc_shared((4, 3, 64), F32)
            heads = T.alloc_shared((3, 64), BF16)
            T.copy(Partial[:, shard * 3 : shard * 3 + 3, :], parts)
            with T.SimdVF():
                mask = S.pset(32, "PAT_ALL")
                for r in T.unroll(3):
                    left = S.vadd(S.vld(parts[0, r, 0]), S.vld(parts[1, r, 0]), mask)
                    right = S.vadd(S.vld(parts[2, r, 0]), S.vld(parts[3, r, 0]), mask)
                    value = S.vadd(left, right, mask)
                    S.vsts(heads[r, 0], S.vcvt(value, BF16, mask), mask, "PK_B32")
            T.copy(heads, Heads[shard * 3 : shard * 3 + 3, :])

        @T.macro
        def run_generic(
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
                n_grp = shard % n_groups
                # For the largest M tiles, distribute adjacent cores across the four K slices.
                k_id = (shard // 8 + n_grp) % 4 if (dense_mx or fast_segment) and total >= 80 else shard // 8
                if split_m:
                    k_id = (shard // n_groups) % 4
                k0 = k_id * k_slice
                col = n_grp * n_col

                if last_to_raw:
                    # Active page rows are distinct, including the one owned by subcore 1.
                    T.assume_no_conflict(Cache)
                T.assume_no_conflict(Work)
                T.assume_no_conflict(XQ)
                T.assume_no_conflict(XS)
                if fuse_weights:
                    T.assume_no_conflict(SWK)
                if online:
                    if fast_cube:
                        # The contiguous NZ layout also permits full K tiles to be read separately.
                        sb_all = T.alloc_l1((n_col, k_slice // 64), "uint16")
                        prefetched = T.alloc_l1((prefetched_tiles, n_col, mx_tile_k), operand)
                        nw = col % (2 * dim)
                        with T.PerCoreTask():
                            if n_grp < 4:
                                T.copy(SWK[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb_all)
                            else:
                                T.copy(SWG[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb_all)
                        with T.PerCoreTask():
                            if n_grp < 4:
                                T.copy(Wkv[nw : nw + n_col, k0 : k0 + prefetched_cols], T.view(prefetched, (n_col, prefetched_cols), operand))
                            else:
                                T.copy(Wgate[nw : nw + n_col, k0 : k0 + prefetched_cols], T.view(prefetched, (n_col, prefetched_cols), operand))
                    if fixed_x:
                        buf = T.alloc_shared((stripe,), BF16)
                        codes = T.alloc_shared((stripe,), "uint8")
                        scales = T.alloc_shared((stripe // 32,), "uint8")
                        if stream_x:
                            T.annotate_buffer_versions({buf: 2, codes: 2, scales: 2})
                            lane = shard * 2 + sub
                            for part in T.Pipelined(stripes_per_worker, num_stages=3, annotations={"enable_offset": True}):
                                with T.Stage(0):
                                    index = lane * stripes_per_worker + part
                                    first = (index * stripe_rows) % total
                                    left = (index * stripe_rows) // total * k_slice
                                    T.copy(
                                        X[first : first + stripe_rows, left : left + k_slice],
                                        T.view(buf, (stripe_rows, k_slice), BF16),
                                    )
                                with T.Stage(1):
                                    encode_vector_row(buf, codes, scales, 0, 0, stripe, dense_mx)
                                with T.Stage(2):
                                    off = (lane * stripes_per_worker + part) * stripe
                                    T.copy(codes, T.view(XQ, (total * hidden,), "uint8")[off : off + stripe])
                                    T.copy(
                                        scales,
                                        T.view(XS, (total * hidden // 32,), "uint8")[off // 32 : (off + stripe) // 32],
                                    )
                        else:
                            lane = shard * 2 + sub
                            if lane < workers:
                                for part in T.unroll(stripes_per_worker):
                                    index = part * workers + lane
                                    off = index * stripe
                                    if split_x:
                                        # X is unchanged. Only XQ and XS are K-major in this specialization.
                                        first = (index * stripe_rows) % total
                                        left = (index * stripe_rows) // total * k_slice
                                        T.copy(
                                            X[first : first + stripe_rows, left : left + k_slice],
                                            T.view(buf, (stripe_rows, k_slice), BF16),
                                        )
                                    else:
                                        T.copy(T.view(X, (total * hidden,), BF16)[off : off + stripe], buf)
                                    encode_vector_row(buf, codes, scales, 0, 0, stripe, dense_mx)
                                    T.copy(codes, T.view(XQ, (total * hidden,), "uint8")[off : off + stripe])
                                    T.copy(
                                        scales,
                                        T.view(XS, (total * hidden // 32,), "uint8")[off // 32 : (off + stripe) // 32],
                                    )
                    elif fast_segment:
                        buf = T.alloc_shared((k_slice * row_group,), BF16)
                        codes = T.alloc_shared((k_slice * row_group,), "uint8")
                        scales = T.alloc_shared((k_slice * row_group // 32,), "uint8")
                        lane = shard * 2 + sub
                        offset_x = (lane // 16) * k_slice
                        T.annotate_buffer_versions({buf: 2, codes: 2, scales: 2})
                        for g in T.Pipelined(
                            (total + 16 * row_group - 1) // (16 * row_group),
                            num_stages=3,
                            annotations={"enable_offset": True},
                        ):
                            row = (g * 16 + lane % 16) * row_group
                            if row < total:
                                live = T.min(row_group, total - row)
                                T.copy(
                                    X[row : row + live, offset_x : offset_x + k_slice],
                                    T.view(buf, (row_group, k_slice), BF16)[:live, :],
                                )
                                encode_vector_row(buf, codes, scales, 0, 0, k_slice * row_group, True)
                                pos = (lane // 16) * total + row
                                T.copy(
                                    T.view(codes, (row_group, k_slice), "uint8")[:live, :],
                                    T.view(XQ, (4 * total, k_slice), "uint8")[pos : pos + live, :],
                                )
                                T.copy(
                                    T.view(scales, (row_group, k_slice // 32), "uint8")[:live, :],
                                    T.view(XS, (4 * total, k_slice // 32), "uint8")[pos : pos + live, :],
                                )
                    elif mx_stream:
                        buf = T.alloc_shared((hidden,), BF16)
                        codes = T.alloc_shared((hidden,), "uint8")
                        scales = T.alloc_shared((hidden // 32,), "uint8")
                        T.annotate_buffer_versions({buf: 2, codes: 2, scales: 2})
                        # Each group of 16 workers covers one K slice. A worker handles
                        # 12 or 16 rows per panel, four at a time. At K=256 both
                        # the data and scales can be written as contiguous rows.
                        lane = shard * 2 + sub
                        slice_id = lane // 16
                        lane_row = (lane % 16) * (tile_rows // 16)
                        for qpart in T.serial(total // tile_rows):
                            for g in T.Pipelined(tile_rows // 64, num_stages=3, annotations={"enable_offset": True}):
                                row = qpart * tile_rows + lane_row + g * 4
                                left = slice_id * k_slice
                                T.copy(X[row : row + 4, left : left + k_slice], T.view(buf, (4, k_slice), BF16))
                                encode_vector_row(buf, codes, scales, 0, 0, hidden, True)
                                dst = slice_id * total + row
                                if tiled_x:
                                    panel = slice_id * panels + qpart
                                    for rr in T.unroll(4):
                                        T.copy(
                                            T.view(codes, (4, k_tiles, mx_tile_k), "uint8")[rr, :, :],
                                            T.view(XQ, (4 * panels, k_tiles, tile_rows, mx_tile_k), "uint8")[
                                                panel, :, lane_row + g * 4 + rr, :
                                            ],
                                        )
                                else:
                                    T.copy(
                                        T.view(codes, (4, k_slice), "uint8"),
                                        T.view(XQ, (4 * total, k_slice), "uint8")[dst : dst + 4, :],
                                    )
                                T.copy(
                                    T.view(scales, (4, k_slice // 32), "uint8"),
                                    T.view(XS, (4 * total, k_slice // 32), "uint8")[dst : dst + 4, :],
                                )
                            T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                            T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                            if sub == 0:
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                    elif sub == 0:
                        buf = T.alloc_shared((hidden,), BF16)
                        codes = T.alloc_shared((hidden,), "uint8")
                        scales = T.alloc_shared((hidden // 32,), "uint8")
                        for g in T.serial((total + 31) // 32):
                            row = g * 32 + shard
                            if row < total:
                                T.copy(X[row, :], buf)
                                encode_vector_row(buf, codes, scales, 0, 0, hidden, False)
                                T.copy(codes, XQ[row, :])
                                T.copy(scales, XS[row, :])
                    if not mx_stream:
                        # Every Cube needs stripes from other cores. Publish both data and scales.
                        T.ascend_sync_inter_arrive("PIPE_MTE3", 6)
                        T.ascend_sync_inter_wait("PIPE_MTE3", 6)
                        if sub == 0:
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
                        T.ascend_set_flag("MTE1_MTE2", 7)
                        T.ascend_wait_flag("MTE1_MTE2", 7)
                if fast_cube:
                    sa_all = T.alloc_l1((tile_rows, k_slice // 64), "uint16")
                    dot = T.alloc_l0c((tile_rows, n_col), F32)
                    xg = k_id if split_x else 0
                    xk = 0 if split_x else k0
                    T.copy(
                        T.view(XS, (x_groups, total, x_pitch // 64), "uint16")[
                            xg, :, xk // 64 : (xk + k_slice) // 64
                        ],
                        sa_all[:total, :],
                    )
                    if staged:
                        w0 = T.view(prefetched, (n_col, lead), operand)
                        x0 = T.alloc_l1((tile_rows, lead), operand)
                        w1 = T.alloc_l1((n_col, second), operand)
                        # At M=32 the second activation panel reuses the first one's L1 region.
                        if tile_rows == 32:
                            x1 = x0
                        else:
                            x1 = T.alloc_l1((tile_rows, second), operand)
                        T.copy(
                            T.view(XQ, (x_groups, total, x_pitch), operand)[xg, :, xk : xk + lead],
                            x0[:total, :],
                        )
                        if early_panel:
                            load_weight_panel(Wkv, Wgate, n_grp, nw, k0 + lead, second, w1)
                        T.gemm_blockscaled(
                            x0, w0, dot, sa_all[:, : lead // 64], sb_all[:, : lead // 64],
                            transpose_B=True, clear_accum=True,
                        )
                        T.copy(
                            T.view(XQ, (x_groups, total, x_pitch), operand)[xg, :, xk + lead : xk + end],
                            x1[:total, :second],
                        )
                        if not early_panel:
                            load_weight_panel(Wkv, Wgate, n_grp, nw, k0 + lead, second, w1)
                        T.gemm_blockscaled(
                            x1[:, :second], w1, dot, sa_all[:, lead // 64 : end // 64],
                            sb_all[:, lead // 64 : end // 64], transpose_B=True, clear_accum=False,
                        )
                        if tail:
                            # At M=48/64 both buffers for the first panel are now available again.
                            T.copy(
                                T.view(XQ, (x_groups, total, x_pitch), operand)[xg, :, xk + end : xk + k_slice],
                                x0[:total, :tail],
                            )
                            load_weight_panel(Wkv, Wgate, n_grp, nw, k0 + end, tail, w0)
                            T.gemm_blockscaled(
                                x0[:, :tail], w0[:, :tail], dot, sa_all[:, end // 64 :], sb_all[:, end // 64 :],
                                transpose_B=True, clear_accum=False,
                            )
                    else:
                        ax = T.alloc_l1((tile_rows, mx_tile_k), operand)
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
                                start_k = xk + k * mx_tile_k
                                T.copy(
                                    T.view(XQ, (x_groups, total, x_pitch), operand)[
                                        xg, :, start_k : start_k + mx_tile_k
                                    ],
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
                elif mx_stream:
                    ax = T.alloc_l1((tile_rows, mx_tile_k), operand)
                    bw = T.alloc_l1((n_col, mx_tile_k), operand)
                    sa = T.alloc_l1((tile_rows, k_slice // 64), "uint16")
                    sb = T.alloc_l1((n_col, k_slice // 64), "uint16")
                    dot = T.alloc_l0c((tile_rows, n_col), F32)
                    la = T.alloc_l0a((tile_rows, mx_inner), operand)
                    lb = T.alloc_l0b((n_col, mx_inner), operand)
                    lsa = T.alloc_l0a_sf(la)
                    lsb = T.alloc_l0b_sf(lb)
                    T.annotate_buffer_versions({ax: 2, la: 2, lb: 2})
                    nw = col % (2 * dim)
                    if n_grp < 4:
                        T.copy(SWK[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb)
                    else:
                        T.copy(SWG[nw : nw + n_col, k0 // 64 : (k0 + k_slice) // 64], sb)
                    # Keep 5/7 or 12/14 weight tiles in L1 and stream the final two.
                    cached_k_tiles = k_tiles - 2
                    resident_w = T.alloc_l1((cached_k_tiles, n_col, mx_tile_k), operand)
                    with T.PerCoreTask():
                        load_weight_panel(
                            Wkv, Wgate, n_grp, nw, k0, cached_k_tiles * mx_tile_k,
                            T.view(resident_w, (n_col, cached_k_tiles * mx_tile_k), operand),
                        )
                    x_base = k_id * total
                    for m in T.serial(m_rows // tile_rows):
                        row0 = x_base + m * tile_rows
                        with T.PerCoreTask():
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 7)
                            T.copy(
                                T.view(XS, (x_groups * total, x_pitch // 64), "uint16")[
                                    row0 : row0 + tile_rows, :
                                ],
                                sa,
                            )
                        for k in T.Pipelined(k_slice // mx_tile_k, num_stages=2, annotations={"enable_offset": True}):
                            with T.Stage(0):
                                begin = k0 + k * mx_tile_k
                                if tiled_x:
                                    T.copy(
                                        T.view(XQ, (4 * panels, k_tiles, tile_rows, mx_tile_k), operand)[
                                            k_id * panels + m, k, :, :
                                        ],
                                        ax,
                                    )
                                else:
                                    x_begin = k * mx_tile_k
                                    T.copy(
                                        T.view(XQ, (x_groups * total, x_pitch), operand)[
                                            row0 : row0 + tile_rows, x_begin : x_begin + mx_tile_k
                                        ],
                                        ax,
                                    )
                                if k >= cached_k_tiles:
                                    if n_grp < 4:
                                        T.copy(Wkv[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                                    else:
                                        T.copy(Wgate[nw : nw + n_col, begin : begin + mx_tile_k], bw)
                            with T.Stage(1):
                                for inner_k in T.Pipelined(mx_tile_k // mx_inner, num_stages=2):
                                    lo = inner_k * mx_inner
                                    sf = (k * mx_tile_k + lo) // 64
                                    T.copy(ax[:, lo : lo + mx_inner], la)
                                    if k < cached_k_tiles:
                                        T.copy(resident_w[k, :, lo : lo + mx_inner], lb)
                                    else:
                                        T.copy(bw[:, lo : lo + mx_inner], lb)
                                    T.copy(sa[:, sf : sf + mx_inner // 64], lsa)
                                    T.copy(sb[:, sf : sf + mx_inner // 64], lsb)
                                    T.gemm_blockscaled(
                                        la, lb, dot, lsa, lsb, transpose_B=True, clear_accum=(k == 0) & (inner_k == 0),
                                        unit_flag_ctrl=T.Select(
                                            (k + 1 == k_slice // mx_tile_k) & (inner_k + 1 == mx_tile_k // mx_inner),
                                            3, 2,
                                        ),
                                    )
                        T.copy(dot, Work[n_grp, k_id, m * tile_rows : (m + 1) * tile_rows, :], unit_flag_ctrl=3)
                        T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                        T.ascend_sync_inter_wait("PIPE_FIX", 8)
                        # Subcores 0 and 1 take turns processing 32 complete requests.
                        # A 192-row panel releases one group. Three 256-row panels
                        # release 1, 1 and 2 groups. Don't publish a partial request.
                        if tile_rows == 192:
                            if m % 2 == 0:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                            else:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                        else:
                            if m % 3 != 1:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                            if m % 3 != 0:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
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
                    x_l1 = T.alloc_l1((tile_rows, k_slice if resident_x else k_l1), BF16)
                    w_l1 = T.alloc_l1((n_col, k_l1), BF16)
                    x_l0 = T.alloc_l0a((tile_rows, l0_k), BF16)
                    w_l0 = T.alloc_l0b((n_col, l0_k), BF16)
                    acc = T.alloc_l0c((tile_rows, n_col), F32)
                    if resident_x:
                        # Keep this K slice resident along with three weight panels.
                        T.annotate_buffer_versions({w_l1: 3, x_l0: 2, w_l0: 2})
                        T.copy(X[:, k0 : k0 + k_slice], x_l1[:total, :])
                    else:
                        T.annotate_buffer_versions(
                            {x_l1: bf_stages, w_l1: bf_stages, x_l0: 2, w_l0: 2}
                        )
                    if resident_x:
                        bf16_panel(X, Wkv, Wgate, Work, x_l1, w_l1, x_l0, w_l0, acc, n_grp, k_id, k0, col, 0)
                        if fuse_weights and n_grp < 4:
                            # Narrow BF16 has no MX scale operands. The fused
                            # signature binds SX/SWK/SWG to W/partials/result.
                            project_heads(x_l1, SX, SWK, n_grp, k_id, k0)
                    else:
                        # Keep the streamed panels in their own loop so history DMA can precede the wait.
                        for mi in T.serial(m_rows // (2 * tile_rows) if split_m else m_rows // tile_rows):
                            m = 2 * mi + shard // 16 if split_m else mi
                            bf16_panel(X, Wkv, Wgate, Work, x_l1, w_l1, x_l0, w_l0, acc, n_grp, k_id, k0, col, m)
                            if bf_stream:
                                # Two interleaved 192-row panels cover 64 requests.
                                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                if not large_q6:
                    T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                    T.ascend_sync_inter_wait("PIPE_FIX", 8)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)

                    if dual_vector:
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 26)
                rows = T.alloc_shared((3 + tile_q, 4 * dim), F32)
                if bf16_fixed:
                    all_parts = T.alloc_shared((tile_q * n_groups * 4, n_col), F32)
                else:
                    parts = T.alloc_shared((4, tile_q, n_col), F32)
                if grouped:
                    partials = T.alloc_shared((groups, 4, span, n_col), F32)
                bias = T.alloc_shared((2, 2 * dim), F32)
                gamma = T.alloc_shared((dim,), norm_dtype)
                value = T.alloc_shared((pool_size,), F32)
                out = T.alloc_shared((pool_size,), BF16)
                raw_tile = T.alloc_shared((tile_q, dim), BF16)
                encoded = T.alloc_shared((stride,), cache_type)

                # Subcore 1 receives the second group. Build its indices before
                # the first wait so they do not extend the final projection panel.
                if mx_stream and sub == 1:
                    emit_indices(shard, Starts, Cu, Used, Ids, Idx)
                if sub == 0 or large_q6:
                    # Small batches can prefetch history while the projection runs.
                    # Every subcore must consume the ready flag, even for pad rows.
                    if prefetch_history and shard < batch * teams:
                        req = shard % batch if parallel_pool else shard
                        old_slot = Ids[req]
                        # A single even token cannot close a block and needs no history.
                        if old_slot >= 0 and (not single_step or Starts[req] % 2 == 1):
                            read_history(
                                Ring, Bias, rows, bias, old_slot, Starts[req],
                                not parallel_pool or shard < batch,
                            )
                    if split_updates:
                        # The last candidate may reuse (start - 3) % C. Publish
                        # only after team 0 has fetched that old projection.
                        T.ascend_set_flag("MTE2_V", 7)
                        T.ascend_wait_flag("MTE2_V", 7)
                        T.ascend_sync_inter_arrive("PIPE_V", 11)
                        T.ascend_sync_inter_wait("PIPE_V", 11)
                    if large_q6:
                        T.copy(Gamma, gamma)
                    else:
                        # Wait on the load pipe itself so no Work DMA can pass the signal.
                        with T.PerCoreTask():
                            T.copy(Gamma, gamma)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 9)
                    if fuse_weights:
                        reduce_heads(SWK, SWG, shard)
                    for request_group in T.serial(batch // 64 if large_q6 else (batch + 31) // 32):
                        if large_q6:
                            # Live state slots and nonnegative destinations are disjoint
                            # by contract. History is read before updating the same slot.
                            T.assume_no_conflict(Cache)
                            T.assume_no_conflict(Ring)
                            T.assume_no_conflict(Work)
                            if mx_stream:
                                T.assume_no_conflict(Window)
                                b = request_group * 64 + sub * 32 + shard
                            else:
                                b = request_group * 64 + shard * 2 + sub
                        else:
                            b = shard % batch if parallel_pool else request_group * 32 + shard
                        # Keep the first Work DMA and its wait together, even for pad rows.
                        if large_q6:
                            if sub == 0:
                                load_panel_group(Work, all_parts if bf_stream else partials, b, 9)
                            else:
                                load_panel_group(Work, all_parts if bf_stream else partials, b, 10)
                        if (parallel_pool and shard < teams * batch) or (not parallel_pool and b < batch):
                            begin = b * tile_q if uniform else Cu[b]
                            length = tile_q if uniform else Cu[b + 1] - begin
                            valid_length = Used[b] if has_used else length
                            slot = Ids[b]
                            start = Starts[b]
                            if slot >= 0 and length > 0:
                                if not prefetch_history:
                                    read_history(Ring, Bias, rows, bias, slot, start, True)
                                # History must be in UB before the last candidate can overwrite its oldest row.
                                for tile in T.serial(tiles):
                                    offset = tile * tile_q
                                    valid_tile = T.max(0, T.min(tile_q, valid_length - offset))
                                    tile_len = T.max(0, T.min(tile_q, length - offset))
                                    if tiles > 1 and tile > 0:
                                        for age in T.unroll(3):
                                            T.copy(rows[tile_q + age, :], rows[age, :])
                                    if bf16_fixed:
                                        if linear_work:
                                            T.copy(
                                                Work[:, :, b * tile_q : (b + 1) * tile_q, :],
                                                T.view(all_parts, (n_groups, 4, tile_q, n_col), F32),
                                            )
                                        elif not bf_stream:
                                            T.copy(
                                                T.view(Work, (m_rows, n_groups, 4, n_col), F32)[
                                                    b * tile_q : (b + 1) * tile_q, :, :, :
                                                ],
                                                T.view(all_parts, (tile_q, n_groups, 4, n_col), F32),
                                            )
                                        with T.SimdVF():
                                            mask = S.pset(32, "PAT_ALL")
                                            for vec in T.serial(4 * dim // 64):
                                                ng = vec // (n_col // 64)
                                                c = (vec % (n_col // 64)) * 64
                                                for r in T.unroll(tile_q):
                                                    first = ng * 4 * tile_q + r if linear_work else (r * n_groups + ng) * 4
                                                    step = tile_q if linear_work else 1
                                                    lo = S.vadd(
                                                        S.vld(all_parts[first, c], "NORM"),
                                                        S.vld(all_parts[first + step, c], "NORM"), mask,
                                                    )
                                                    hi = S.vadd(
                                                        S.vld(all_parts[first + 2 * step, c], "NORM"),
                                                        S.vld(all_parts[first + 3 * step, c], "NORM"), mask,
                                                    )
                                                    S.vsts(
                                                        rows[3 + r, vec * 64], S.vadd(lo, hi, mask), mask, "NORM_B32"
                                                    )
                                    elif grouped:
                                        if mx_stream:
                                            reduce_panel(Work, rows, partials, begin)
                                        elif tile_q == 1:
                                            T.copy(Work[:, :, b : b + 1, :], partials)
                                            reduce_groups(partials, rows, 0, 0)
                                        else:
                                            # A close at 2*i or 2*i+1 needs five rows across both parities.
                                            origin = (
                                                T.max(0, T.min(tile_q - span, 2 * (shard // batch) - 3))
                                                if split_updates else 0
                                            )
                                            live = length if variable_groups else span
                                            p0 = b * tile_q + origin
                                            for gi in T.Pipelined(8 // groups, num_stages=2):
                                                if variable_groups:
                                                    T.copy(
                                                        T.view(Work, (n_groups * 4, m_rows, n_col), F32)[
                                                            gi * groups * 4 : (gi + 1) * groups * 4,
                                                            begin + origin : begin + origin + live, :
                                                        ],
                                                        T.view(partials, (groups * 4, span, n_col), F32)[:, :live, :],
                                                    )
                                                else:
                                                    T.copy(
                                                        Work[gi * groups : (gi + 1) * groups, :, p0 : p0 + span, :],
                                                        partials,
                                                    )
                                                reduce_groups(partials, rows, gi * groups, origin)
                                    else:
                                        for ng in T.Pipelined(8, num_stages=2):
                                            if gather_k:
                                                # Read the four K partitions with one strided DMA.
                                                T.copy(Work[ng, :, b * tile_q : (b + 1) * tile_q, :], parts)
                                            elif uniform:
                                                for ki in T.unroll(4):
                                                    T.copy(Work[ng, ki, b * tile_q : (b + 1) * tile_q, :], parts[ki, :, :])
                                            else:
                                                if tile_len > 0:
                                                    T.copy(
                                                        Work[ng, :, begin + offset : begin + offset + tile_len, :],
                                                        parts[:, :tile_len, :],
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
                                    if tiles == 1:
                                        # The old state is already in UB. Commit only the valid prefix.
                                        if single_step and valid_tile > 0:
                                            T.copy(rows[3, :], Ring[0 if slots == 1 else slot, start % ring_rows, :])
                                        if split_updates:
                                            for j in T.unroll(2):
                                                pos = 2 * (shard // batch) + j
                                                if pos < valid_tile:
                                                    T.copy(
                                                        rows[3 + pos, :],
                                                        Ring[0 if slots == 1 else slot, (start + pos) % ring_rows, :],
                                                    )
                                        # Guard a possible single close explicitly. A zero-trip loop with
                                        # upper bound one can otherwise lower to an unconditional store.
                                        if batch_closes and dest_width > 0:
                                            write_batch(rows, bias, value, gamma, out, Cache, Dest, b, start, valid_tile)
                                        if not batch_closes and dest_width > 0:
                                            if tile_q <= 2:
                                                first_close = 1 - start % 2
                                                if first_close < valid_tile:
                                                    write_compressed(
                                                        rows, bias, value, gamma, out, encoded,
                                                        Cache, Dest[b, 0], 0 if tile_q == 1 else first_close,
                                                    )
                                            elif parallel_pool:
                                                # Each (request, close) has one owner, even with a short prefix.
                                                for turn in T.unroll(turns):
                                                    ci = shard // batch + turn * teams
                                                    r = 2 * ci + 1 - start % 2
                                                    if r < valid_tile:
                                                        write_compressed(
                                                            rows, bias, value, gamma, out, encoded,
                                                            Cache, Dest[b, ci], r,
                                                        )
                                            else:
                                                local_count = (valid_tile + start % 2) // 2
                                                owned = T.min(closes - 1, local_count) if last_to_raw else local_count
                                                for ci in T.serial(owned):
                                                    r = 2 * ci + 1 - start % 2
                                                    write_compressed(
                                                        rows, bias, value, gamma, out, encoded,
                                                        Cache, Dest[b, ci], r,
                                                    )
                                        if not single_step and not split_updates and (not parallel_pool or shard < batch):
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
                                                    gain = S.vld(gamma[c]) if norm_fp32 else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask)
                                                    y = S.vmul(S.vmul(x, scale, mask), gain, mask)
                                                    S.vsts(
                                                        raw_tile[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32"
                                                    )
                                        for r in T.serial(tile_len):
                                            if r < valid_tile:
                                                T.copy(raw_tile[r, :], Window[b, (T.int64(start) + offset + r) % max(width, 1), :])
                                            else:
                                                zero_raw(out, dim)
                                                T.copy(out, Window[b, (T.int64(start) + offset + r) % max(width, 1), :])

                if wide and not mx_stream and sub == 1:
                    emit_indices(shard, Starts, Cu, Used, Ids, Idx)
                if dual_vector:
                    # All subcores must consume the token, even when the batch is smaller than the grid.
                    if sub == 1:
                        if split_updates:
                            T.ascend_set_flag("MTE2_V", 7)
                            T.ascend_wait_flag("MTE2_V", 7)
                            T.ascend_sync_inter_arrive("PIPE_V", 11)
                            T.ascend_sync_inter_wait("PIPE_V", 11)
                        if last_to_raw:
                            T.copy(Bias, bias)
                        with T.PerCoreTask():
                            T.copy(Gamma, gamma)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 10)
                    if sub == 1 and shard < batch:
                        b = shard
                        slot = Ids[b]
                        start = T.int64(Starts[b])
                        raw_start = b * tile_q if uniform else Cu[b]
                        length = tile_q if uniform else Cu[b + 1] - raw_start
                        valid_length = Used[b] if has_used else length
                        if slot >= 0 and length > 0:
                            for ng in T.serial(2, 4):
                                T.copy(Work[ng, :, raw_start : raw_start + length, :], parts[:, :length, :])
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
                            if last_to_raw:
                                close = 2 * (closes - 1) + 1 - Starts[b] % 2
                                if close < valid_length:
                                    z = Dest[b, closes - 1]
                                    if z >= 0:
                                        # Gather only front KV, front gate and back gate.
                                        # The back KV has already been reduced for raw RMSNorm.
                                        side = T.alloc_shared((8, 2, n_col), F32)
                                        for i in T.Pipelined(3, num_stages=2):
                                            first = T.if_then_else(i < 2, close - 3, close - 1)
                                            pair = T.if_then_else(i == 0, 0, i + 1)
                                            T.copy(
                                                T.view(Work, (32, m_rows, n_col), F32)[
                                                    pair * 8 : pair * 8 + 8, raw_start + first : raw_start + first + 2, :
                                                ],
                                                side[:, :2, :],
                                            )
                                            with T.SimdVF():
                                                mask = S.pset(32, "PAT_ALL")
                                                for ng in T.unroll(2):
                                                    for r in T.unroll(2):
                                                        for c in T.unroll(4):
                                                            block = ng * 4
                                                            a0 = S.vld(side[block, r, 64 * c])
                                                            a1 = S.vld(side[block + 1, r, 64 * c])
                                                            a2 = S.vld(side[block + 2, r, 64 * c])
                                                            a3 = S.vld(side[block + 3, r, 64 * c])
                                                            y = S.vadd(S.vadd(a0, a1, mask), S.vadd(a2, a3, mask), mask)
                                                            S.vsts(
                                                                rows[3 + first + r, pair * dim + ng * n_col + 64 * c],
                                                                y, mask, "NORM_B32",
                                                            )
                                        write_compressed(
                                            rows, bias, value, gamma, out, encoded, Cache, z, close,
                                        )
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
                                        gain = S.vld(gamma[c]) if norm_fp32 else S.vcvt(S.vld(gamma[c], "UNPK_B16"), F32, mask)
                                        y = S.vmul(S.vmul(x, scale, mask), gain, mask)
                                        S.vsts(raw_tile[r, c], S.vcvt(y, BF16, mask), mask, "PK_B32")
                            for r in T.serial(length):
                                if r < valid_length:
                                    T.copy(raw_tile[r, :], Window[b, (start + r) % max(width, 1), :])
                                else:
                                    zero_raw(out, dim)
                                    T.copy(out, Window[b, (start + r) % max(width, 1), :])

        # Dispatch on static extents only. Used, slot ids and starts remain
        # runtime inputs so graph replay works with partial acceptance.
        run = run_mx_pairs if paired_mx else run_bf_pairs if paired_bf else run_generic

        if mx and wide:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                SX: T.Tensor((x_rows, hidden // 64), "uint16"),
                SWK: T.Tensor((2 * dim, hidden // 64), "uint16"),
                SWG: T.Tensor((2 * dim, hidden // 64), "uint16"),
                XQ: T.Tensor((x_rows, hidden), "uint8"),
                XS: T.Tensor((x_rows, hidden // 32), "uint8"),
                Gamma: T.Tensor((dim,), norm_dtype),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 2 if paired_mx else 4, m_rows, n_col), F32),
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
                Gamma: T.Tensor((dim,), norm_dtype),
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
                Gamma: T.Tensor((dim,), norm_dtype),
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
        elif fuse_weights:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((96, hidden), BF16),
                Wkv: T.Tensor((256, hidden), BF16),
                Wgate: T.Tensor((256, hidden), BF16),
                Gamma: T.Tensor((128,), norm_dtype),
                Bias: T.Tensor((2, 256), F32),
                Cu: T.Tensor((17,), I32),
                Starts: T.Tensor((16,), I32),
                Used: T.Tensor((16,), I32),
                Ids: T.Tensor((16,), I32),
                Dest: T.Tensor((16, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 512), F32),
                Cache: T.Tensor((cache_rows, 132), cache_type),
                Work: T.Tensor((8, 4, 96, 64), F32),
                HeadW: T.Tensor((64, hidden), BF16),
                Partial: T.Tensor((4, 96, 64), F32),
                Heads: T.Tensor((96, 64), BF16),
            ):
                run_generic(
                    X, HeadW, Partial, Heads, Cu, Cu, Wkv, Wgate, Gamma, Bias,
                    Cu, Starts, Used, Ids, Dest, Ring, Cache, Work, Cache, Ids,
                )
        else:

            @T.prim_func
            def compressor_decode(
                X: T.Tensor((total, hidden), source_type),
                Wkv: T.Tensor((2 * dim, hidden), operand),
                Wgate: T.Tensor((2 * dim, hidden), operand),
                Gamma: T.Tensor((dim,), norm_dtype),
                Bias: T.Tensor((2, 2 * dim), F32),
                Cu: T.Tensor((batch + 1,), I32),
                Starts: T.Tensor((batch,), I32),
                Used: T.Tensor((batch,), I32),
                Ids: T.Tensor((batch,), I32),
                Dest: T.Tensor((batch, dest_width), I32),
                Ring: T.Tensor((slots, ring_rows, 4 * dim), F32),
                Cache: T.Tensor((cache_rows, stride), cache_type),
                Work: T.Tensor((8, 4, m_rows, dim // 2), F32),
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

    @lru_cache(maxsize=16)
    def resolve_schedule(*args):
        # Only retry compilation. Never run a second compressor after a
        # launch, which would advance the same live ring twice.
        if fuse_weights:
            try:
                op = schedule(*args, True)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "CSA D128 fused weights build failed, using separate GEMM: %s", exc
                )
            else:
                logging.getLogger(__name__).info("CSA D128 fused weights enabled")
                return op, True
        return schedule(*args, False), False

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
        head_weight=None,
        head_out=None,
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
        norm_fp32 = norm_w.dtype == torch.float32
        has_ape = ape is not None
        if has_ape:
            check_tensor(ape, (2, 2 * dim), torch.float32)
        for tensor, shape, dtype in (
            (x, (t, hidden), torch.bfloat16 if online else wd),
            (wkv, (2 * dim, hidden), wd),
            (wgate, (2 * dim, hidden), wd),
            (norm_w, (dim,), torch.float32 if norm_fp32 else torch.bfloat16),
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
        head_args = ()
        if fuse_weights:
            if wide or mx or not packed or (b, t, bound) != (16, 96, 6):
                raise ValueError("Fused CSA heads require packed BF16 D128 B16 Q6")
            check_tensor(head_weight, (64, hidden), torch.bfloat16)
            check_tensor(head_out, (96, 64), torch.bfloat16)
        pairs = wide and online and packed and t == b * bound and use_mx_pairs(b, bound)
        work = torch.empty(
            (8, 2 if pairs else 4, (t + 15) // 16 * 16, dim // 2),
            device=x.device,
            dtype=torch.float32,
        )
        fn, fused = resolve_schedule(
            b,
            t,
            width,
            slot.shape[1],
            bound,
            online,
            ring_rows,
            has_ape,
            seqused is not None,
            norm_fp32,
        )
        if fused:
            head_args = (head_weight, x.new_empty((4, 96, 64), dtype=torch.float32), head_out)
        elif fuse_weights:
            torch.mm(x, head_weight.T, out=head_out)
        scale_args = ()
        if mx:
            # One or two unused rows at the end keep both scratch views integral.
            x_rows = (t + 2) // 3 * 3 if pairs else t
            xs = torch.empty((x_rows, hidden // 32), device=x.device, dtype=torch.uint8) if online else x_scale
            xq = torch.empty((x_rows, hidden), device=x.device, dtype=torch.uint8) if online else x.view(torch.uint8)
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
            *((kv_fun_ring_cache, raw_idx) if wide else head_args),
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
