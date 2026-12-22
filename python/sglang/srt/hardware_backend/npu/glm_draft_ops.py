"""Ascend GLM kernels for the terminal stream reduction and NEXTN router."""

import torch
import triton
import triton.language as tl


@triton.jit
def _post_contract(
    X,
    Residual,
    Post,
    Out,
    H: tl.constexpr,
    N: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    if Post is not None:
        x = tl.load(X + row * H + col, mask, 0).to(tl.float32)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(N):
        stream = row * N + i
        value = tl.load(Residual + stream * H + col, mask, 0).to(tl.float32)
        if Post is not None:
            gate = tl.load(Post + stream)
            # The reference materializes BF16 before the optional clamp.
            value = (
                (value + gate * x)
                .to(tl.bfloat16, fp_downcast_rounding="rtne")
                .to(tl.float32)
            )
        if LIMIT > 0:
            # Stable tanh without a CUDA-specific libdevice dependency.
            z = tl.abs(value) / LIMIT
            e = tl.exp(-2.0 * z)
            mag = LIMIT * (1.0 - e) / (1.0 + e)
            clipped = tl.where(value < 0, -mag, mag)
            clipped = tl.where(z < 0.0001, value, clipped)
            value = clipped.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        acc += value
    out = (acc / N).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Out + row * H + col, out, mask)


def post_contract(x, residual, post, n, limit):
    """With post=None, residual already contains the native mHC post output."""
    rows, hidden = x.shape
    if (
        not rows
        or n not in (2, 4, 8)
        or x.dtype != torch.bfloat16
        or residual.dtype != x.dtype
        or residual.numel() != rows * n * hidden
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or (limit is not None and limit <= 0)
        or (
            post is not None
            and (
                post.dtype != torch.float32
                or not post.is_contiguous()
                or post.numel() != rows * n
            )
        )
    ):
        return None
    block = 1024
    out = torch.empty_like(x)
    _post_contract[(rows, triton.cdiv(hidden, block))](
        x, residual, post, out, hidden, n, float(limit or 0), block
    )
    return out


@triton.jit
def _teacher_rows(
    Requests,
    Accepted,
    Bound,
    Mask,
    T: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = t // WIDTH
    live = tl.load(Requests + r, t < T, 0) > 0
    count = tl.load(Accepted + r, t < T, 0)
    keep = live & (t % WIDTH < count)
    if Bound is not None:
        keep = keep & (t < tl.load(Bound))
    tl.store(Mask + t, keep, t < T)


def teacher_rows(batch, tokens, bound):
    """Build MegaGate's flat mask for accepted rows in a fixed-width tree."""
    reqs = batch.req_pool_indices
    accepted = batch.spec_info.num_accept_tokens
    bs = batch.batch_size
    if (
        any(
            t.device != reqs.device or not t.is_contiguous()
            for t in (accepted, reqs, bound)
            if t is not None
        )
        or min(reqs.numel(), accepted.numel()) < bs
    ):
        return None
    mask = torch.empty(tokens, device=reqs.device, dtype=torch.bool)
    block = 128
    _teacher_rows[(triton.cdiv(tokens, block),)](
        reqs, accepted, bound, mask, tokens, tokens // bs, block
    )
    return mask
