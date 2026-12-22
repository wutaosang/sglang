"""Standalone GLM-5 iHC Post + mHC Pre + RMSNorm for Ascend 950DT.

This file contains the GLM adapter and its TileLang kernel. It can also be
installed as glm_mhc_ops.py to keep the model's existing import path.
The model checks fused_boundary_enabled() and mhc_post_pre_full_available().
Enabled by default; set SGLANG_GLM_MHC_FUSED_BOUNDARY=0 to disable. The adapter defaults to
16384 tokens, configurable with SGLANG_GLM_MHC_FUSED_MAX_TOKENS.

Use mhc_post_pre_full(**kwargs) for the 14-argument model API. Only the
new_residual, post, comb and y_normed slots are valid with RMSNorm enabled.
Use _mhc_post_pre_full_impl for direct six-output testing and custom write
flags. Its token count is dynamic and independent of the model's limit.

The backend requires PyTorch, torch_npu, CANN and Ascend TileLang. All
inputs to the kernel must be contiguous, aligned to 32 bytes and on the
same NPU. Four residual streams, T >= 0, H a multiple of 128 in [128, 65536].
    x [T,H], residual [T,4,H]                         BF16
    post_mix [T,4] or [T,4,1]                        FP32
    fn [>=24,4*H]                                    FP32 or BF16
    hc_scale [3], hc_base [24]                       FP32
    rmsnorm_weight [H] (optional)                     BF16 or FP32

Use pack_fn(fn) once for fixed weights and reuse the result across lengths.

Matching GLM-5.x prefill calls (H = 7168, fp32 fn [24, 4*H], a norm weight,
and tokens >= SGLANG_GLM_MHC_TL_MIN_TOKENS, default 384) automatically run the
optimized TileLang v4 kernel in ``mhc_pre_prefill.py``. Decode (small token
counts), ``initial=True`` stack-entry calls, and every other layer keep the
general kernel.
"""

import os
from functools import lru_cache
from math import isfinite

import torch

__all__ = [
    "fused_boundary_enabled",
    "boundary_max_tokens",
    "mhc_tl_min_tokens",
    "mhc_post_pre_full_available",
    "mhc_post_pre_full",
    "pack_fn",
    "pack_fn96",
]

HC_MULT = 4


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def fused_boundary_enabled() -> bool:
    """Return the model's boundary flag on NPU. The default is on."""
    on_npu = hasattr(torch, "npu") and torch.npu.is_available()
    return on_npu and _env_flag("SGLANG_GLM_MHC_FUSED_BOUNDARY", True)


def boundary_max_tokens() -> int:
    raw = os.environ.get("SGLANG_GLM_MHC_FUSED_MAX_TOKENS", "16384")
    try:
        return int(raw)
    except ValueError:
        return 16384


@lru_cache(maxsize=1)
def mhc_tl_min_tokens() -> int:
    """The token count from which the mhc_tl backend takes a matching layer;
    below it the general kernel is faster. SGLANG_GLM_MHC_TL_MIN_TOKENS,
    default 384."""
    try:
        return max(int(os.environ.get("SGLANG_GLM_MHC_TL_MIN_TOKENS", "384")), 1)
    except ValueError:
        return 384


@lru_cache(maxsize=1)
def _load_full_op():
    """Check NPU availability before importing the optional TileLang backend."""
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return None, "not an NPU build"
    try:
        _tilelang_backend()
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        return None, f"failed to initialize TileLang for Ascend: {exc}"
    return _mhc_post_pre_full_impl, None


def mhc_post_pre_full_available() -> tuple[bool, str]:
    """Check backend availability independently of the model's opt-in flag."""
    op, reason = _load_full_op()
    return op is not None, reason or ""


def _check_common(
    x: torch.Tensor,
    residual: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
) -> str | None:
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return "the fused boundary needs bf16 activations"
    if hidden_size % 128 != 0:
        return f"hidden_size must be a multiple of 128, got {hidden_size}"
    limit = boundary_max_tokens()
    if num_tokens > limit:
        return (
            f"{num_tokens} tokens exceeds the fused boundary cap "
            f"({limit}, SGLANG_GLM_MHC_FUSED_MAX_TOKENS)"
        )
    return None


def mhc_post_pre_full(
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    post_mix: torch.Tensor | None,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float = 2.0,
    post_soft_clamp_limit: float | None = None,
    sinkhorn_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    rmsnorm_weight: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
):
    """Fuse the previous FFN update with the next attention read and norm.

    x is [T, H] BF16, residual is [T, 4, H] or [T, 4*H] BF16 and post_mix
    is [T, 4] or [T, 4, 1] FP32. Unpack the result as
    (new_residual, _, post, comb, _, y_normed). The model skips pre and
    layer_input stores, so their slots must be ignored. Without RMSNorm
    weights y_normed is None. Pass both residual and post_mix as None for
    stack entry, where the four residual streams are copies of x.
    """
    op, reason = _load_full_op()
    if op is None:
        raise RuntimeError(f"mhc_post_pre_full unavailable: {reason}")
    if x.ndim != 2:
        raise ValueError("x must have shape [T, H]")
    num_tokens, hidden_size = x.shape
    # With no previous stage, X is the embedding and every route starts
    # from X. Keep the same launch ABI, but compile out all R and P reads.
    initial = residual is None and post_mix is None
    if initial:
        residual = x
        post_mix = x.new_empty((num_tokens, HC_MULT), dtype=torch.float32)
    elif residual is None or post_mix is None:
        raise ValueError("residual and post_mix must be supplied together")
    problem = _check_common(x, residual, num_tokens, hidden_size)
    if problem is not None:
        raise ValueError(problem)
    if not initial and residual.dim() == 2:
        if residual.shape != (num_tokens, HC_MULT * hidden_size):
            raise ValueError("flat residual must have shape [T, 4*H]")
        residual = residual.reshape(num_tokens, HC_MULT, hidden_size)
    if post_mix.dim() == 3:
        if post_mix.shape[0] != num_tokens or post_mix.numel() != num_tokens * HC_MULT:
            raise ValueError("post_mix must contain four gates per token")
        post_mix = post_mix.reshape(num_tokens, HC_MULT)

    # Preserve the six return slots, skipping the two unused output stores.
    clamp = 0.0 if post_soft_clamp_limit is None else float(post_soft_clamp_limit)
    x, residual, post_mix = x.contiguous(), residual.contiguous(), post_mix.contiguous()
    if not initial and num_tokens >= mhc_tl_min_tokens():
        from .mhc_pre_prefill import try_fused

        fused = try_fused(
            x, residual, post_mix, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_post_mult_value,
            clamp, sinkhorn_eps, sinkhorn_iters, rmsnorm_weight, rmsnorm_eps)
        if fused is not None:
            return fused
    return op(
        x=x,
        residual=residual,
        post_mix=post_mix,
        fn=fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        rms_eps=float(rms_eps),
        hc_pre_eps=float(hc_pre_eps),
        hc_post_mult_value=float(hc_post_mult_value),
        post_soft_clamp_limit=clamp,
        sinkhorn_eps=float(sinkhorn_eps),
        sinkhorn_iters=int(sinkhorn_iters),
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=float(rmsnorm_eps),
        rmsnorm_scale=None,
        write_layer_input=False,
        write_pre=False,
        initial=initial,
    )


# One 950DT wave can process 32 Cube groups of 16 rows each.
_WAVE = 32 * 16


def _block_h(h):
    # Bound the per-row reduction buffer to eight 64-lane vectors.
    if not 0 < h <= 65536 or h % 128:
        raise ValueError("H must be a multiple of 128 in [128, 65536]")
    return 256 if h % 256 == 0 else 128


def _scratch_size(padded, splits):
    # Each split stores 32 projection slots plus one RMS value per row.
    # Both views of Workspace must include only whole rows (32 and 8 floats).
    return (padded * splits * 33 + 31) // 32 * 32 if splits > 1 else 16


def pack_fn(fn: torch.Tensor) -> torch.Tensor:
    """Snapshot fixed projection weights for reuse across all token counts.

    Call once at model load, then pass the returned tensor as fn. Repack after
    any weight update. Standard [>=24, 4*H] weights can also be used directly.
    The packed axes are H tile, projection output, and route-major K.
    """
    if fn.ndim != 2 or fn.shape[0] < 24 or fn.shape[1] % 512 or fn.shape[1] == 0:
        raise ValueError("Expected fn [>=24, 4*H] with H a positive multiple of 128")
    if fn.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 fn")
    if fn.requires_grad and torch.is_grad_enabled():
        raise ValueError("pack_fn is forward-only")
    h = fn.shape[1] // 4
    b = _block_h(h)
    tiles = fn[:24].float().reshape(24, 4, h // b, b)
    return tiles.permute(2, 0, 1, 3).clone(memory_format=torch.contiguous_format).view(h // b, 24, 4 * b)


pack_fn96 = pack_fn  # Keep the original model-loading API.


# Schedule selection, JIT cache and PyTorch entry point.
def _schedule(n, h):
    groups = (n + 15) // 16
    tiles = h // _block_h(h)
    # A split-K barrier must fit one wave, including the partial final group.
    default = next(
        (s for s in (14, 7, 4, 2) if groups * s <= 32 and tiles % s == 0 and tiles >= 2 * s),
        1,
    )
    splits = int(os.environ.get("MHC_TL_SPLITS", default))
    if splits < 1 or tiles % splits or (splits > 1 and groups * splits > 32):
        raise ValueError(f"Illegal MHC_TL_SPLITS={splits} for T={n}: split tasks must fit one wave")
    mode = os.environ.get("MHC_TL_HF32", "1")
    if mode not in ("0", "1"):
        raise ValueError("MHC_TL_HF32 must be 0 or 1")
    return splits, mode == "1"


def _launch_plan(n, h):
    """Return the row span and optional split count for an independent tail grid."""
    # Bound every flattened R / Mid index to signed 32 bits.
    chunk = ((2**31 - 1) // (4 * h)) // 16 * 16
    if n > chunk:
        return chunk, None
    # 32 Cube groups x 16 rows. With at most half a wave left, the tail
    # fits at least two K splits. Never mix partial-grid and full-grid barriers.
    tail = n % _WAVE
    if n > _WAVE and 0 < tail <= _WAVE // 2 and "MHC_TL_SPLITS" not in os.environ:
        splits = _schedule(tail, h)[0]
        if splits > 1:
            return n - tail, splits
    return n, None


@lru_cache(maxsize=128)
def compile_kernel(*specialization):
    tilelang, make_kernel = _tilelang_backend()
    return tilelang.compile(make_kernel(*specialization), target="ascend", execution_backend="tvm_ffi")


def _check(t, name, shape, dtypes, device):
    if t.shape != shape or t.dtype not in dtypes or t.device != device:
        raise ValueError(f"{name} requires shape {shape}, dtype in {dtypes}, device {device}")
    if not t.is_contiguous() or t.data_ptr() % 32:
        raise ValueError(f"{name} requires contiguous, 32-byte aligned storage")
    if t.requires_grad and torch.is_grad_enabled():
        raise ValueError("mhc_post_pre_full is forward-only")


def _mhc_post_pre_full_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float = 2.0,
    post_soft_clamp_limit: float | None = None,
    sinkhorn_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    rmsnorm_weight: torch.Tensor | None = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_scale: float | None = None,
    write_layer_input: bool = True,
    write_pre: bool = True,
    initial: bool = False,
):
    """Return (new_residual, pre, post, comb, layer_input, y_normed).

    Ignore the corresponding returned buffers when a write flag is disabled.
    Wide slices can reuse layer_input as scratch. Without RMSNorm, y_normed is None.
    """
    if x.ndim != 2:
        raise ValueError("x must be [T, H]")
    n, h = x.shape
    b = _block_h(h)
    device = x.device
    packed = fn.ndim == 3
    if (not packed and (fn.ndim != 2 or fn.shape[0] < 24)) or hc_scale.ndim != 1 or hc_scale.numel() < 3:
        raise ValueError("Expected fn [>=24, 4*H] and hc_scale [>=3]")
    if hc_base.ndim != 1 or hc_base.numel() < 24:
        raise ValueError("Expected hc_base [>=24]")
    bf, fp = torch.bfloat16, torch.float32
    _check(x, "x", (n, h), (bf,), device)
    _check(residual, "residual", (n, h) if initial else (n, 4, h), (bf,), device)
    _check(post_mix, "post_mix", (n, 4, 1) if post_mix.ndim == 3 else (n, 4), (fp,), device)
    fn_shape = (h // b, 24, 4 * b) if packed else (fn.shape[0], 4 * h)
    _check(fn, "fn", fn_shape, (fp,) if packed else (fp, bf), device)
    _check(hc_scale, "hc_scale", (hc_scale.numel(),), (fp,), device)
    _check(hc_base, "hc_base", (hc_base.numel(),), (fp,), device)
    norm = rmsnorm_weight is not None
    if norm:
        _check(rmsnorm_weight, "rmsnorm_weight", (h,), (bf, fp), device)
    clamp = float(post_soft_clamp_limit) if post_soft_clamp_limit is not None else 0.0
    scale = float(rmsnorm_scale) if rmsnorm_scale is not None else 1.0
    if not all(isfinite(v) and v >= 0 for v in (rms_eps, hc_pre_eps, sinkhorn_eps, rmsnorm_eps)):
        raise ValueError("Epsilon parameters must be finite and non-negative")
    if not all(isfinite(v) for v in (hc_post_mult_value, clamp, scale)):
        raise ValueError("Multiplier, clamp limit and RMSNorm scale must be finite")
    if sinkhorn_iters < 0 or int(sinkhorn_iters) != sinkhorn_iters:
        raise ValueError("sinkhorn_iters must be a non-negative integer")
    if n and device.type != "npu":
        raise ValueError("mhc_post_pre_full requires an Ascend NPU")

    # Only output storage is rounded up. Slicing the resulting prefix is a view.
    padded = (n + 15) // 16 * 16
    mid = residual.new_empty((padded, 4, h))
    pre = post_mix.new_empty((padded, 4))
    post = post_mix.new_empty((padded, 4))
    comb = post_mix.new_empty((padded, 4, 4))
    layer = x.new_empty((padded, h))
    y = x.new_empty((padded, h))
    if n:
        splits, hf32 = _schedule(n, h)
        span, tail_splits = _launch_plan(n, h)
        with torch.npu.device(device):
            options = (
                hf32, norm and rmsnorm_weight.dtype == fp, norm,
                bool(write_pre), bool(write_layer_input), float(rms_eps), float(hc_pre_eps),
                float(hc_post_mult_value), max(0.0, clamp), float(sinkhorn_eps),
                int(sinkhorn_iters), float(rmsnorm_eps), scale, packed, h,
            )
            # Both layouts use symbolic T. Full 16-row groups never need row clamping.
            # Index-limited chunks can share the masked layout with their last chunk.
            full_rows = (span if tail_splits is not None else n) % 16 == 0
            kernel = compile_kernel(splits, *options, full_rows, initial)
            workspace = post_mix.new_empty((_scratch_size(padded, splits),))
            weights = fn if packed or (fn.shape[0] == 24 and fn.dtype == fp) else fn[:24].float()
            scale_vec = hc_scale if hc_scale.numel() == 3 else hc_scale[:3]
            bias_vec = hc_base if hc_base.numel() == 24 else hc_base[:24]
            gamma = rmsnorm_weight if norm else x.new_empty((h,))
            if n == span:
                kernel(
                    x, residual.view(-1, h), post_mix.view(-1, 4), weights, scale_vec, bias_vec, gamma,
                    mid.view(-1, h), pre, post, comb.view(-1, 16), layer, y, workspace,
                )
            else:
                # A whole-wave prefix is a multiple of 512. Keep the original
                # unsplit reduction order for very large, index-limited chunks.
                if tail_splits is not None:
                    tail = compile_kernel(tail_splits, *options, (n - span) % 16 == 0, initial)
                    tail_ws = post_mix.new_empty((_scratch_size(padded - span, tail_splits),))
                else:
                    tail, tail_ws = kernel, workspace
                for start in range(0, n, span):
                    # Slicing clamps to the real input size and padded output size respectively.
                    rows = slice(start, start + span)
                    launch, scratch = (tail, tail_ws) if start else (kernel, workspace)
                    launch(
                        x[rows], residual[rows].view(-1, h), post_mix[rows].view(-1, 4),
                        weights, scale_vec, bias_vec, gamma, mid[rows].view(-1, h),
                        pre[rows], post[rows], comb[rows].view(-1, 16), layer[rows], y[rows], scratch,
                    )
    if n != padded:
        mid, pre, post, comb, layer, y = (t[:n] for t in (mid, pre, post, comb, layer, y))
    return mid, pre, post, comb, layer, y if norm else None


@lru_cache(maxsize=1)
def _tilelang_backend():
    """Load TileLang and bind its macros once, only when the backend is used."""
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.layout import make_ascend_compact_nz_layout

    # Register-only iHC Post with the two BF16 rounding points of the CCE kernel.
    @T.macro
    def post_value(vx, vr, mix, limit):
        # Round the separate FP32 multiply and add to BF16 before soft-clamping.
        residual = T.simd.vadd(vr, T.simd.vmul(mix, vx))
        mask = T.simd.pset(32)
        rounded = T.simd.vcvt(residual, "bfloat16", mask)
        if limit > 0.0:
            inv = T.float32(1.0) / T.float32(limit)
            z = T.simd.vmuls(T.simd.vcvt(rounded, "float32"), inv)
            magnitude = T.simd.vabs(z)
            decay = T.simd.vexp(T.simd.vmuls(magnitude, -2.0))
            one = T.simd.vdup(1.0, "float32")
            ratio = T.simd.vdiv(T.simd.vsub(one, decay), T.simd.vadd(one, decay), precision="ftz_true")
            sign_restored = T.simd.vsel(T.simd.vmuls(ratio, -1.0), ratio, T.simd.vcmps(z, 0.0))
            # Use the small-argument branch to avoid cancellation in 1 - exp.
            value = T.simd.vsel(z, sign_restored, T.simd.vcmps(magnitude, 1e-3))
            rounded = T.simd.vcvt(T.simd.vmuls(value, T.float32(limit)), "bfloat16", mask)
        return rounded


    # Ascend SIMD gates and register-resident 4×4 Sinkhorn for paired tokens.
    @T.macro
    def _rotation(lane, width, step):
        block = T.simd.vand(lane, T.simd.vdup(-width, "int32"))
        offset = T.simd.vand(T.simd.vadds(lane, step), T.simd.vdup(width - 1, "int32"))
        return T.simd.vor(block, offset)


    @T.macro
    def _sum4(x, i1, i2, i3):
        # Keep the CCE lane-relative addition order. Each shuffle reads the original x.
        partial = T.simd.vadd(x, T.simd.vselr(x, i1))
        triple = T.simd.vadd(partial, T.simd.vselr(x, i2))
        return T.simd.vadd(triple, T.simd.vselr(x, i3))


    @T.macro
    def _sinkhorn(logits, lane, eps, iters):
        r1 = _rotation(lane, 4, 1)
        r2 = T.simd.vxor(lane, T.simd.vdup(2, "int32"))
        r3 = _rotation(lane, 4, 3)
        c1 = _rotation(lane, 16, 4)
        c2 = T.simd.vxor(lane, T.simd.vdup(8, "int32"))
        c3 = _rotation(lane, 16, 12)
        mx1 = T.simd.vmax(logits, T.simd.vselr(logits, r1))
        mx2 = T.simd.vmax(mx1, T.simd.vselr(logits, r2))
        mx = T.simd.vmax(mx2, T.simd.vselr(logits, r3))
        e = T.simd.vexp(T.simd.vsub(logits, mx))
        # Only the first softmax adds eps *after* division.
        prob = T.simd.vadds(T.simd.vdiv(e, _sum4(e, r1, r2, r3), precision="ftz_true"), eps)
        x = T.simd.alloc_var("float32")
        x = T.simd.vdiv(prob, T.simd.vadds(_sum4(prob, c1, c2, c3), eps), precision="ftz_true")
        if iters > 1:
            for _ in T.serial(iters - 1):
                x = T.simd.vdiv(x, T.simd.vadds(_sum4(x, r1, r2, r3), eps), precision="ftz_true")
                x = T.simd.vdiv(x, T.simd.vadds(_sum4(x, c1, c2, c3), eps), precision="ftz_true")
        return x


    @T.macro
    def _pair(part, inv, pre, post, row, scale, bias, pre_idx, post_idx, comb_idx, hc_pre_eps, mult):
        # Each vector holds two rows padded to 32 columns. Load both in one transaction.
        half = T.simd.pset(32, "PAT_VL32")
        eight = T.simd.pset(32, "PAT_VL8")
        ir = T.simd.vsel(T.simd.vld(inv[row], "BRC_B32"), T.simd.vld(inv[row + 1], "BRC_B32"), half)
        mixes = T.simd.vmul(T.simd.vld(part[row, 0]), ir)
        z = T.simd.vadd(T.simd.vmul(mixes, scale), bias)
        one = T.simd.vdup(1.0, "float32")
        sig = T.simd.vdiv(one, T.simd.vadd(one, T.simd.vexp(T.simd.vneg(z))), precision="ftz_true")
        pre_pair = T.simd.vadds(T.simd.vselr(sig, pre_idx), hc_pre_eps)
        post_pair = T.simd.vmuls(T.simd.vselr(sig, post_idx), mult)
        T.simd.vsts(pre[row, 0], pre_pair, eight, extent=8)
        T.simd.vsts(post[row, 0], post_pair, eight, extent=8)
        return T.simd.vselr(z, comb_idx)


    @T.macro
    def gates(part, scales, bases, pre, post, comb, inv, rows, hc_pre_eps, mult, eps, iters, defer_comb):
        """Consume FP32 UB tensors for 2, 4 or 8 tokens and write three dense UB outputs."""
        with T.SimdVF():
            lane = T.simd.vci(0, "int32")
            col = T.simd.vand(lane, T.simd.vdup(31, "int32"))
            s0 = T.simd.vld(scales[0], "BRC_B32")
            s1 = T.simd.vld(scales[1], "BRC_B32")
            s2 = T.simd.vld(scales[2], "BRC_B32")
            gate_scale = T.simd.vsel(s0, s1, T.simd.vcmps(col, 4))
            scale = T.simd.vsel(gate_scale, s2, T.simd.vcmps(col, 8))
            # UNPK reads only 32 floats into even lanes. Reuse this padded register
            # to duplicate the biases without a 64-element load from bases[32].
            unpacked = T.simd.vld(bases[0], "UNPK_B32")
            bias = T.simd.vselr(unpacked, T.simd.vshls(col, 1))
            # Compress the two sets of four gates into one aligned 32-byte store.
            pre_idx = T.simd.vor(
                T.simd.vand(lane, T.simd.vdup(3, "int32")), T.simd.vshls(T.simd.vand(lane, T.simd.vdup(4, "int32")), 3)
            )
            post_idx = T.simd.vadds(pre_idx, 4)
            # Gather lanes [8..23,40..55] twice, so either half can hold the pair.
            comb_idx = T.simd.vadds(
                T.simd.vor(
                    T.simd.vand(lane, T.simd.vdup(15, "int32")),
                    T.simd.vshls(T.simd.vand(lane, T.simd.vdup(16, "int32")), 1),
                ),
                8,
            )
            half = T.simd.pset(32, "PAT_VL32")
            for g in T.serial((rows + 3) // 4):
                lo = _pair(part, inv, pre, post, g * 4, scale, bias, pre_idx, post_idx, comb_idx, hc_pre_eps, mult)
                if rows == 2:
                    # Both halves contain valid logits. Suppress the duplicate on store.
                    out = _sinkhorn(lo, lane, eps, iters)
                    T.simd.vsts(comb[0, 0], out, half, extent=32)
                else:
                    hi = _pair(part, inv, pre, post, g * 4 + 2, scale, bias, pre_idx, post_idx, comb_idx, hc_pre_eps, mult)
                    if defer_comb:
                        T.simd.vsts(comb[g * 4, 0], T.simd.vsel(lo, hi, half))
                    else:
                        out = _sinkhorn(T.simd.vsel(lo, hi, half), lane, eps, iters)
                        T.simd.vsts(comb[g * 4, 0], out)


    # Fused iHC Post, 24-output projection, Sinkhorn and RMSNorm on Ascend 950.
    @T.macro
    def _load_bf16(buf, idx):
        return T.simd.vcvt(T.simd.vld(buf[idx], "UNPK_B16"), "float32")


    @T.macro
    def _broadcast(buf, idx):
        return T.simd.vld(buf[idx], "BRC_B32")


    @T.macro
    def _inv_rms(total, elements, epsilon):
        mean = T.simd.vmuls(total, 1.0 / elements)
        denom = T.simd.vsqrt(T.simd.vadds(mean, epsilon))
        return T.simd.vdiv(T.simd.vdup(1.0, "float32"), denom, precision="ftz_true")


    @T.macro
    def _sum_squares(sq, i, active, steps):
        # Reduce the final (possibly partial) vector, then all complete vectors.
        last = (steps - 1) // 64
        if steps <= 64:
            total = T.simd.vcadd(T.simd.vld(sq[i, 0]), active)
        else:
            total = T.simd.alloc_var("float32")
            total = T.simd.vcadd(T.simd.vld(sq[i, last * 64]), active)
            for j in T.unroll(last):
                total = T.simd.vadd(total, T.simd.vcadd(T.simd.vld(sq[i, j * 64])))
        return total


    def make_kernel(splits, hf32, gamma_fp32, norm, write_pre, write_layer_input,
                    rms_eps, hc_pre_eps, mult, clamp, eps, iters, norm_eps, norm_scale, packed, H, full_rows, initial=False):
        # The two vector cores populate the halves of a 16-row cube tile.
        rows, b = 8, _block_h(H)
        tokens = T.dynamic("tokens")
        residual_rows = tokens if initial else tokens * 4
        n = tokens if full_rows else T.ceildiv(tokens, 16) * 16
        steps = H // b // splits
        width = steps * b
        # Budget 112 KiB for the BF16 layer slice, leaving room for the other UB buffers.
        stream_layer = rows * width * 2 > 112 * 1024
        last_lanes = (steps - 1) % 64 + 1
        tasks = n // 16 * splits
        single_wave = splits > 1
        grid = tasks if single_wave else 32
        resident = steps <= 7
        # Overlap the next two loads when all tiles fit and there is a third tile.
        pipeline = resident and steps >= 3
        # Only the first two split owners need to form the eight Sinkhorn outputs.
        defer_comb = splits >= 2
        # When a spare split is available, move the gate output stores out of the
        # path to PreApply. The first two splits are occupied by Sinkhorn.
        defer_gates = splits > rows // 4
        fn_shape = (H // b, 24, 4 * b) if packed else (24, 4 * H)
        # Three input slots let the producer fetch k+2 during Post[k].
        stages = 3 if pipeline else 2
        gamma_type = "float32" if gamma_fp32 else "bfloat16"
        scratch_shape = (_scratch_size(n, splits),)
        keep, store, cache = "NOTALLOC_KEEP", "NOTALLOC_CI", "NORMAL_LV"
        mid_hint = store if resident else cache
        mode = "nearest_even" if hf32 else None

        @T.macro
        def body(X, R, P, F, Sc, Base, G, Mid, Pre, Post, Comb, Layer, Y, Workspace, row, split):
            hbase = split * width
            pm = T.alloc_shared((rows, 4), "float32")
            scales = T.alloc_shared((8,), "float32")
            bases = T.alloc_shared((32,), "float32")
            sq = T.alloc_shared((rows, (steps + 63) // 64 * 64), "float32")
            part = T.alloc_shared((rows, 32), "float32")
            pre = T.alloc_shared((rows, 4), "float32")
            post = T.alloc_shared((rows, 4), "float32")
            comb = T.alloc_shared((rows, 16), "float32")
            inv = T.alloc_shared((rows,), "float32")
            cache_r = T.alloc_shared(((steps if resident else 1) * rows * 4, b), "bfloat16")
            if pipeline:
                T.annotate_manual_multi_buffer({cache_r: steps})
            if full_rows:
                if not initial:
                    T.copy(P[row, 0], pm)
            else:
                # Every AIV joins the handshakes, even if its part of the last group is empty.
                src = T.min(row, (tokens - 1) // rows * rows)
                count = T.min(rows, tokens - src)
                if not initial:
                    T.copy(P[src:src + count, :], pm[:count, :])
            T.copy(Sc, scales[:3])
            T.copy(Base, bases[:24])
            T.set_hf32_mode(mode)
            acc = T.alloc_l0c((16, 32), "float32")

            # Form the exact BF16 residual consumed by both the projection and PreApply.
            for k in T.Pipelined(steps, num_stages=stages, annotations={'enable_offset': True}):
                x = T.alloc_shared((rows, b), "bfloat16")
                nz = T.alloc_shared((rows + 1, 4 * b), "float32")
                if pipeline:
                    r = cache_r
                    first = k * rows * 4
                    T.annotate_buffer_versions({x: stages, nz: 2})
                else:
                    r = T.alloc_shared((rows * 4, b), "bfloat16")
                    first = 0
                    T.annotate_buffer_versions({x: 2, r: 2})
                T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
                col = hbase + k * b
                if full_rows:
                    if not initial:
                        T.copy(R[row * 4, col], r[first:first + rows * 4, :], l2_cache_ctrl=keep)
                    T.copy(X[row, col], x, l2_cache_ctrl=keep)
                else:
                    if not initial:
                        T.copy(R[src * 4:(src + count) * 4, col:col + b], r[first:first + count * 4, :], l2_cache_ctrl=keep)
                    T.copy(X[src:src + count, col:col + b], x[:count, :], l2_cache_ctrl=keep)
                with T.SimdVF():
                    for ii in T.serial(rows):
                        if full_rows:
                            i = ii
                            read_i = ii
                        else:
                            # Read the last valid row after its padding copies, since Post updates r in place.
                            i = rows - 1 - ii
                            read_i = T.min(i, count - 1)
                        total = T.simd.alloc_var("float32")
                        total = T.simd.vdup(0.0, "float32")
                        mix_regs = T.simd.alloc_local(4, "float32")
                        if not initial:
                            for route in T.unroll(4):
                                mix_regs[route] = _broadcast(pm, (read_i, route))
                        for j in T.serial(b // 64):
                            vx = _load_bf16(x, (read_i, j * 64))
                            for route in T.unroll(4):
                                if initial:
                                    zbf = T.simd.vcvt(vx, "bfloat16")
                                else:
                                    vr = _load_bf16(r, (first + read_i * 4 + route, j * 64))
                                    zbf = post_value(vx, vr, mix_regs[route], clamp)
                                val = T.simd.vcvt(zbf, "float32")
                                T.simd.vmula(total, val, val)
                                T.simd.vsts(r[first + i * 4 + route, j * 64], zbf, dist="PK_B32")
                                if resident and not pipeline:
                                    T.simd.vsts(cache_r[(k * rows + i) * 4 + route, j * 64], zbf, dist="PK_B32")
                                T.simd.vsstb(val, nz[i, route * b + j * 64], (rows + 1) << 16)
                        T.simd.vsts(sq[i, k], T.simd.vcadd(total), dist="ONEPT_B32")
                T.copy(r[first:first + rows * 4, :], Mid[row * 4, col], l2_cache_ctrl=mid_hint)
                a_l1 = T.alloc_l1((16, 4 * b), "float32")
                if packed:
                    # One contiguous 24 x 1024 slab with the same K order as a_l1.
                    f_l1 = T.alloc_l1((32, 4 * b), "float32")
                    T.copy(F[split * steps + k, :, :], f_l1[:24, :], l2_cache_ctrl=cache)
                else:
                    planes = T.alloc_l1((4, 32, b), "float32")
                    routes = T.StridedTensor((4, 24, H), (H, 4*H, 1), "float32", data=F.data)
                    T.copy(routes[:, :, col:col+b], planes[:, :24, :], l2_cache_ctrl=cache)
                    f_l1 = T.reshape(planes, (32, 4*b))
                T.dual_copy(nz[:rows, :], a_l1)
                T.gemm(a_l1, f_l1, acc, transpose_B=True, clear_accum=k == 0)
            T.dual_copy(acc, part)
            with T.SimdVF():
                active = T.simd.vcmps(T.simd.vci(0, "int32"), last_lanes, op="lt")
                for i in T.serial(rows):
                    sum_sq = _sum_squares(sq, i, active, steps)
                    T.simd.vsts(part[i, 24], sum_sq, dist="ONEPT_B32")

            if splits > 1:
                # Reduce 24 projection outputs and the residual sum of squares together.
                ws = T.reshape(Workspace, (scratch_shape[0] // 32, 32))
                all_parts = T.alloc_shared((splits * rows, 32), "float32")
                with T.PerCoreTask():
                    T.copy(part, ws[row * splits + split * rows, 0], l2_cache_ctrl=cache)
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                with T.PerCoreTask():
                    T.ascend_sync_inter_wait("PIPE_MTE2", 0)
                    T.copy(ws[row * splits, 0], all_parts)
                with T.SimdVF():
                    for i in T.serial(rows // 2):
                        partial = T.simd.alloc_var("float32")
                        partial = T.simd.vld(all_parts[i * 2, 0])
                        for s in T.serial(1, splits):
                            partial = T.simd.vadd(partial, T.simd.vld(all_parts[s * rows + i * 2, 0]))
                        T.simd.vsts(part[i * 2, 0], partial)
            with T.SimdVF():
                for i in T.serial(rows):
                    sums = _broadcast(part, (i, 24))
                    T.simd.vsts(inv[i], _inv_rms(sums, 4 * H, rms_eps), dist="ONEPT_B32")
            gates(part, scales, bases, pre, post, comb, inv, rows, hc_pre_eps, mult, eps, iters, defer_comb)
            if not defer_gates:
                if split == 0:
                    if write_pre:
                        T.copy(pre, Pre[row, 0], l2_cache_ctrl=store)
                    T.copy(post, Post[row, 0], l2_cache_ctrl=store)
                    if not defer_comb:
                        T.copy(comb, Comb[row, 0], l2_cache_ctrl=store)

            # Phase 2. Retain the rounded layer input until the final RMS is known.
            if not stream_layer:
                layer = T.alloc_shared((rows, width), "bfloat16")
            for k in T.Pipelined(steps, num_stages=2):
                if stream_layer:
                    partial_layer = T.alloc_shared((rows, b), "bfloat16")
                if resident:
                    tile = cache_r
                    first = k * rows * 4
                else:
                    first = 0
                    tile = T.alloc_shared((rows * 4, b), "bfloat16")
                    T.copy(Mid[row * 4, hbase + k * b], tile, l2_cache_ctrl=keep)
                with T.SimdVF():
                    for i in T.serial(rows):
                        ss = T.simd.alloc_var("float32")
                        ss = T.simd.vdup(0.0, "float32")
                        pre_regs = T.simd.alloc_local(4, "float32")
                        for route in T.unroll(4):
                            pre_regs[route] = _broadcast(pre, (i, route))
                        for j in T.serial(b // 64):
                            a = T.simd.vmul(pre_regs[0], _load_bf16(tile, (first + i * 4, j * 64)))
                            c = T.simd.vmul(pre_regs[1], _load_bf16(tile, (first + i * 4 + 1, j * 64)))
                            d = T.simd.vmul(pre_regs[2], _load_bf16(tile, (first + i * 4 + 2, j * 64)))
                            e = T.simd.vmul(pre_regs[3], _load_bf16(tile, (first + i * 4 + 3, j * 64)))
                            li = T.simd.vcvt(T.simd.vadd(T.simd.vadd(T.simd.vadd(a, c), d), e), "bfloat16")
                            if stream_layer:
                                T.simd.vsts(partial_layer[i, j * 64], li, dist="PK_B32")
                            else:
                                T.simd.vsts(layer[i, k * b + j * 64], li, dist="PK_B32")
                            f = T.simd.vcvt(li, "float32")
                            T.simd.vmula(ss, f, f)
                        T.simd.vsts(sq[i, k], T.simd.vcadd(ss), dist="ONEPT_B32")
                if stream_layer and (write_layer_input or norm):
                    # Use the allocated output for scratch when the slice exceeds UB.
                    T.copy(partial_layer, Layer[row, hbase + k * b], l2_cache_ctrl=cache)
            if splits > 1:
                # The last RMS needs only one float per row. Use a separate
                # scratch range so earlier readers cannot race with these stores.
                ws_rms = T.reshape(Workspace, (scratch_shape[0] // rows, rows))
                rms_part = T.alloc_shared((1, rows), "float32")
                rms_all = T.alloc_shared((splits, rows), "float32")
                with T.SimdVF():
                    active = T.simd.vcmps(T.simd.vci(0, "int32"), last_lanes, op="lt")
                    for i in T.serial(rows):
                        v = _sum_squares(sq, i, active, steps)
                        T.simd.vsts(rms_part[0, i], v, dist="ONEPT_B32")
                offset = (n * 32 + row) // rows * splits
                with T.PerCoreTask():
                    T.copy(rms_part, ws_rms[offset + split, 0], l2_cache_ctrl=cache)
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 1)
                # All splits have the same logits after the first reduction.
                # Two owners each normalize and write four disjoint rows while
                # the second exchange is in flight. Every split still joins it.
                if defer_comb:
                    if split < rows // 4:
                        with T.SimdVF():
                            lane = T.simd.vci(0, "int32")
                            logits = T.simd.vld(comb[split * 4, 0])
                            T.simd.vsts(comb[split * 4, 0], _sinkhorn(logits, lane, eps, iters))
                        T.copy(comb[split * 4:split * 4 + 4, :], Comb[row + split * 4, 0], l2_cache_ctrl=store)
                if defer_gates:
                    if split == rows // 4:
                        if write_pre:
                            T.copy(pre, Pre[row, 0], l2_cache_ctrl=store)
                        T.copy(post, Post[row, 0], l2_cache_ctrl=store)
                with T.PerCoreTask():
                    T.ascend_sync_inter_wait("PIPE_MTE2", 1)
                    T.copy(ws_rms[offset, 0], rms_all)
            with T.SimdVF():
                for i in T.serial(rows):
                    if splits > 1:
                        ss = T.simd.alloc_var("float32")
                        ss = _broadcast(rms_all, (0, i))
                        for s in T.serial(1, splits):
                            ss = T.simd.vadd(ss, _broadcast(rms_all, (s, i)))
                    else:
                        active = T.simd.vcmps(T.simd.vci(0, "int32"), last_lanes, op="lt")
                        ss = T.simd.vdupv(_sum_squares(sq, i, active, steps))
                    T.simd.vsts(inv[i], _inv_rms(ss, H, norm_eps), dist="ONEPT_B32")

            if write_layer_input and not stream_layer:
                T.copy(layer, Layer[row, hbase], l2_cache_ctrl=store)
            if norm:
                for k in T.Pipelined(steps, num_stages=stages):
                    gamma = T.alloc_shared((b,), gamma_type)
                    out = T.alloc_shared((rows, b), "bfloat16")
                    if pipeline:
                        T.annotate_buffer_versions({gamma: stages, out: stages})
                    col = hbase + k * b
                    T.copy(G[col : col + b], gamma, l2_cache_ctrl=cache)
                    if stream_layer:
                        layer_tile = T.alloc_shared((rows, b), "bfloat16")
                        T.copy(Layer[row, col], layer_tile, l2_cache_ctrl=keep)
                    with T.SimdVF():
                        if not stream_layer:
                            weights = T.simd.alloc_local(b // 64, "float32")
                            for j in T.unroll(b // 64):
                                if gamma_fp32:
                                    weights[j] = T.simd.vld(gamma[j * 64])
                                else:
                                    weights[j] = _load_bf16(gamma, (j * 64,))
                            for i in T.serial(rows):
                                inv_i = _broadcast(inv, (i,))
                                for j in T.unroll(b // 64):
                                    xf = _load_bf16(layer, (i, k * b + j * 64))
                                    yy = T.simd.vmul(T.simd.vmul(xf, inv_i), weights[j])
                                    if norm_scale == 1.0:
                                        bf = T.simd.vcvt(yy, "bfloat16")
                                    else:
                                        bf = T.simd.vcvt(T.simd.vmuls(yy, norm_scale), "bfloat16")
                                    T.simd.vsts(out[i, j * 64], bf, dist="PK_B32")
                        else:
                            for i, j in T.grid(rows, b // 64):
                                xf = _load_bf16(layer_tile, (i, j * 64))
                                if gamma_fp32:
                                    g = T.simd.vld(gamma[j * 64])
                                else:
                                    g = _load_bf16(gamma, (j * 64,))
                                yy = T.simd.vmul(T.simd.vmul(xf, _broadcast(inv, (i,))), g)
                                bf = T.simd.vcvt(T.simd.vmuls(yy, norm_scale), "bfloat16")
                                T.simd.vsts(out[i, j * 64], bf, dist="PK_B32")
                    T.copy(out, Y[row, col], l2_cache_ctrl=store)

        @T.prim_func
        def mhc_pre(
            X: T.Tensor((tokens, H), "bfloat16"),
            R: T.Tensor((residual_rows, H), "bfloat16"),
            P: T.Tensor((tokens, 4), "float32"),
            F: T.Tensor(fn_shape, "float32"),
            Sc: T.Tensor((3,), "float32"),
            Base: T.Tensor((24,), "float32"),
            G: T.Tensor((H,), gamma_type),
            Mid: T.Tensor((n * 4, H), "bfloat16"),
            Pre: T.Tensor((n, 4), "float32"),
            Post: T.Tensor((n, 4), "float32"),
            Comb: T.Tensor((n, 16), "float32"),
            Layer: T.Tensor((n, H), "bfloat16"),
            Y: T.Tensor((n, H), "bfloat16"),
            Workspace: T.Tensor(scratch_shape, "float32"),
        ):
            with T.MixedKernel(grid) as (bx, sid):
                if single_wave:
                    body(X, R, P, F, Sc, Base, G, Mid, Pre, Post, Comb, Layer, Y, Workspace,
                         bx // splits * 16 + sid * rows, bx % splits)
                else:
                    for task in T.Persistent([tasks], grid, bx, group_size=1):
                        body(X, R, P, F, Sc, Base, G, Mid, Pre, Post, Comb, Layer, Y, Workspace,
                             task * 16 + sid * rows, 0)
        return mhc_pre

    return tilelang, make_kernel
