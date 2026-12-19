"""Ascend 950 TileLang Indexer Wq_b + MXFP8, fixed T96, H64, D128.

Each of 32 mixed blocks owns two consecutive heads. One 96-row GEMM per
head reads every weight once. The two AIVs each quantize 48 rows in UB
while the Cube proceeds to the next head. No intermediate Q in GM.
"""

from functools import lru_cache

import torch


def _program(k):
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    # 384 KiB at K=2048 plus 64 KiB for weight ping-pong. Stream larger
    # ranks through two 128-wide L1 panels instead of growing the allocation.
    resident = k <= 2048
    x_width = k if resident else 256

    @T.macro
    def quantize(dots, packed, scale_words, head):
        with T.SimdVF():
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            lanes = T.reinterpret("uint32x64", S.vci(0, T.int32))
            group = S.vshrs(lanes, T.uint32(4))
            signless = S.vdup(0x7FFF, T.uint16)
            delta = S.vdup((8 << 23) - (31 << 16), T.uint32)
            for r in T.serial(48):
                # Match the BF16 rounding point of the Triton projection.
                left = S.vcvt(
                    S.vld(dots[head, r, 0]),
                    "bfloat16",
                    full,
                    round="ROUND_R",
                    sat=True,
                    part=0,
                )
                right = S.vcvt(
                    S.vld(dots[head, r, 64]),
                    "bfloat16",
                    full,
                    round="ROUND_R",
                    sat=True,
                    part=0,
                )
                raw, _ = S.vdintlv(left, right)
                # Two 16-lane maxima per MX32 group. Clamp before unsigned
                # subtraction so zero and tiny groups have exponent code 0.
                magnitude = S.vand(T.reinterpret("uint16x128", raw), signless)
                pairs = T.reinterpret("bfloat16x128", S.vcgmax(magnitude))
                peak = S.vmax(
                    S.vcvt(pairs, T.float32, part=0), S.vcvt(pairs, T.float32, part=1)
                )
                bits = T.reinterpret("uint32x64", peak)
                code = S.vshrs(S.vsub(S.vmax(bits, delta), delta), T.uint32(23))
                word = T.reinterpret("uint32x64", S.vpack(S.vpack(code)))
                S.vsts(scale_words[r, head], word, one, "ONEPT_B32")
                # 2**(127-code) is representable for all finite BF16 groups.
                inverse = T.reinterpret(
                    "float32x64", S.vshls(S.vsub(S.vdup(254, T.uint32), code), 23)
                )
                inv = S.vselr(inverse, group)
                even = S.vmul(S.vcvt(raw, T.float32, part=0), inv)
                odd = S.vmul(S.vcvt(raw, T.float32, part=1), inv)
                q0 = S.vcvt(even, T.float8_e4m3fn, part=0)
                q1 = S.vcvt(odd, T.float8_e4m3fn, part=1)
                joined = S.vor(
                    T.reinterpret("uint32x64", q0), T.reinterpret("uint32x64", q1)
                )
                keep = S.vcmps(S.vselr(peak, group), 0.0, op="gt")
                out = S.vsel(joined, S.vdup(0, T.uint32), keep)
                S.vsts(
                    packed[head, r, 0],
                    T.reinterpret("uint8x256", out),
                    full,
                    dist="PK_B32",
                    extent=128,
                )

    @T.prim_func
    def glm_project_q_mx_t96(
        X: T.Tensor((96, k), "bfloat16"),
        W: T.Tensor((8192, k), "bfloat16"),
        Q: T.Tensor((96, 8192), "uint8"),
        Scale: T.Tensor((96, 256), "uint8"),
    ):
        T.annotate_pass_configs({"tl.enable_auto_schedule": False})
        with T.MixedKernel(32, sids=2) as (core, sid):
            dots = T.alloc_shared((2, 48, 128), "float32")
            with T.Cube():
                x = T.alloc_l1((96, x_width), "bfloat16")
                w = T.alloc_l1((2, 128, 128), "bfloat16")
                # Explicit K64 slots use 24 KiB L0A, 32 KiB L0B and 96 KiB L0C.
                a = T.alloc_l0a((2, 96, 64), "bfloat16")
                b = T.alloc_l0b((2, 128, 64), "bfloat16")
                c = T.alloc_l0c((2, 96, 128), "float32")
                for s in T.unroll(2):
                    T.ascend_set_flag("MTE1_MTE2", s)
                    T.ascend_set_flag("M_MTE1", s)
                if resident:
                    T.copy(X, x, l2_cache_ctrl="normal_fv")
                for h in T.unroll(2):
                    col = core * 256 + h * 128
                    for j in T.serial(k // 128):
                        slot = T.floormod(j, 2)
                        xk = j * 128 if resident else slot * 128
                        T.ascend_wait_flag("MTE1_MTE2", slot)
                        if not resident:
                            T.copy(
                                X[:, j * 128 : j * 128 + 128],
                                x[:, xk : xk + 128],
                                l2_cache_ctrl="normal_fv",
                            )
                        T.copy(
                            W[col : col + 128, j * 128 : j * 128 + 128],
                            w[slot, :, :],
                            l2_cache_ctrl="notalloc_clean",
                        )
                        T.ascend_set_flag("MTE2_MTE1", slot)
                        T.ascend_wait_flag("MTE2_MTE1", slot)
                        for s in T.unroll(2):
                            T.ascend_wait_flag("M_MTE1", s)
                            T.copy(x[:, xk + s * 64 : xk + s * 64 + 64], a[s, :, :])
                            T.copy(w[slot, :, s * 64 : s * 64 + 64], b[s, :, :])
                            if s == 1:
                                T.ascend_set_flag("MTE1_MTE2", slot)
                            T.ascend_set_flag("MTE1_M", s)
                            T.ascend_wait_flag("MTE1_M", s)
                            T.gemm(
                                a[s, :, :],
                                b[s, :, :],
                                c[h, :, :],
                                transpose_B=True,
                                clear_accum=(j == 0) & (s == 0),
                            )
                            T.ascend_set_flag("M_MTE1", s)
                    # Unique L0C and UB slots per head. No consumer-to-producer
                    # barrier is needed since neither slot is ever overwritten.
                    T.ascend_set_flag("M_FIX", h)
                    T.ascend_wait_flag("M_FIX", h)
                    T.dual_copy(c[h, :, :], dots[h, :, :])
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", h)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + h)
                for s in T.unroll(2):
                    T.ascend_wait_flag("MTE1_MTE2", s)
                    T.ascend_wait_flag("M_MTE1", s)
            with T.Vector():
                packed = T.alloc_shared((2, 48, 128), "uint8")
                # Each local scale row starts on a DMA block boundary.
                sf = T.alloc_shared((48, 32), "uint8")
                words = T.view(sf, (48, 8), "uint32")
                row = sid * 48
                for h in T.unroll(2):
                    col = core * 256 + h * 128
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", h)
                    quantize(dots, packed, words, h)
                    T.ascend_set_flag("V_MTE3", h)
                    T.ascend_wait_flag("V_MTE3", h)
                    T.copy(packed[h, :, :], Q[row : row + 48, col : col + 128])
                T.copy(sf[:, :8], Scale[row : row + 48, core * 8 : core * 8 + 8])

    return glm_project_q_mx_t96


@lru_cache(maxsize=16)
def compiled(k):
    """Compile only. Keep launch errors outside the server's build fallback."""
    if k <= 0 or k % 128:
        raise ValueError(f"Expected positive K divisible by 128, got {k}")
    import tilelang
    from tilelang import tvm

    with tvm.target.Target("ascend") as target:
        return tilelang.compile(
            _program(k),
            target=target,
            out_idx=None,
            pass_configs={
                "tl.enable_auto_schedule": False,
                "tl.disable_shared_memory_reuse": True,
            },
        )


def launch(kernel, qr, weight):
    """Called after the Indexer checks BF16 ND shapes and device placement."""
    q = qr.new_empty((96, 8192), dtype=torch.uint8)
    scales = qr.new_empty((96, 256), dtype=torch.uint8)
    kernel(qr, weight, q, scales)
    return q.view(torch.float8_e4m3fn).view(96, 64, 128), scales.view(6144, 4)
