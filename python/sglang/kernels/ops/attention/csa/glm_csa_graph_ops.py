"""Optional fixed-width Ascend CSA graph kernels. No host reads during replay."""

import logging
import os
from functools import lru_cache, partial

import torch
import triton
import triton.language as tl


def enabled(feature):
    """Individual switches take precedence over the opt-in preset."""
    preset = os.getenv("SGLANG_GLM_CSA_GRAPH_OPT", "0")
    # Keep the extra D128 Cube projection explicit until its L0 allocation
    # has been validated on the installed Ascend compiler and runtime.
    default = feature != "FUSE_D128_WEIGHTS" and (
        preset == "2" or (preset == "1" and feature != "FUSE_SCORE_TOPK")
    )
    return os.getenv("SGLANG_GLM_CSA_" + feature, str(int(default))) == "1"


@triton.jit
def _clean_topk(Ids, Visible, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    end = tl.load(Visible + row)
    ptr = Ids + row * K + lane
    idx = tl.load(ptr, lane < K, -1)
    tl.store(ptr, tl.where(idx >= end, -1, idx), lane < K)


def clean_topk_(ids, visible):
    """Hide DeepSelect's dummy column even for an entirely empty graph."""
    rows, k = ids.shape
    if not ids.is_contiguous():
        return ids.masked_fill_(ids >= visible[:, None], -1).contiguous()
    block = min(1024, triton.next_power_of_2(k))
    _clean_topk[(rows, triton.cdiv(k, block))](ids, visible, k, block)
    return ids


class CsaVerifyVariants:
    """The host upper bound must include every draft position, not just the root."""

    capture_labels = ("csa_all", "csa_ranked")

    def __init__(self, ratio, k, dn):
        self.limit = ratio * (k + 1) - 1
        self.dn = dn

    def select(self, forward_batch):
        # NEXTN sets max_seq_len_host to the *final* KV upper bound. The CPU
        # mirror instead holds the prefix lengths before target verification.
        bound = getattr(forward_batch, "max_seq_len_host", None)
        if not isinstance(bound, int) or bound <= 0:
            bound = None
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel():
            bound = max(bound or 0, int(lengths.max()) + self.dn)
        if bound is not None and 0 < bound <= self.limit:
            return "csa_all"
        return "csa_ranked"


@triton.jit
def _all_visible(Visible, Ids, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    end = tl.load(Visible + row)
    tl.store(Ids + row * K + col, tl.where(col < end, col, -1), col < K)


def all_visible(visible, k):
    """Generate once inside the short target graph, after metadata refresh."""
    ids = visible.new_empty((visible.numel(), k))
    block = min(1024, triton.next_power_of_2(k))
    _all_visible[(visible.numel(), triton.cdiv(k, block))](visible, ids, k, block)
    return ids


@triton.jit
def _project_q_mx(
    Qr,
    Weight,
    Q,
    Scales,
    K: tl.constexpr,
    N: tl.constexpr,
    M_TILE: tl.constexpr,
    N_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
):
    # Each output tile owns complete MX groups. Keep the BF16 checkpoint
    # rounding boundary before the max reduction, just like the separate ops.
    m = tl.program_id(0) * M_TILE + tl.arange(0, M_TILE)
    n = tl.program_id(1) * N_TILE + tl.arange(0, N_TILE)
    acc = tl.zeros((M_TILE, N_TILE), tl.float32)
    for j in range(K // K_TILE):
        k = j * K_TILE + tl.arange(0, K_TILE)
        x = tl.load(Qr + m[:, None] * K + k[None, :])
        w = tl.load(Weight + n[:, None] * K + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    blocks = tl.reshape(
        acc.to(tl.bfloat16).to(tl.float32), (M_TILE * (N_TILE // 32), 32)
    )
    amax = tl.max(tl.abs(blocks), 1)
    # ceil(log2(amax / 448)) + 127 on BF16. 448 = 1.75 * 2^8;
    # adding 31 BF16 mantissa units carries iff the fraction exceeds .75.
    bits = amax.to(tl.int32, bitcast=True)
    code = tl.maximum(0, ((bits >> 16) + 31) // 128 - 8)
    # Dividing by the scale avoids overflowing the reciprocal for code zero.
    scale = tl.exp2(code.to(tl.float32) - 127.0)
    values = tl.where(amax[:, None] == 0.0, 0.0, blocks / scale[:, None])
    values = tl.reshape(values, (M_TILE, N_TILE))
    tl.store(Q + m[:, None] * N + n[None, :], values.to(tl.float8e4nv))
    group = tl.program_id(1) * (N_TILE // 32) + tl.arange(0, N_TILE // 32)
    tl.store(
        Scales + m[:, None] * (N // 32) + group[None, :],
        tl.reshape(code, (M_TILE, N_TILE // 32)).to(tl.uint8),
    )


def project_q_mx(qr, weight):
    """No padding or reformatting in the T96 graph. Caller checks layout."""
    rows, k = qr.shape
    n = weight.shape[0]
    q = qr.new_empty((rows, n), dtype=torch.float8_e4m3fn)
    scales = qr.new_empty((rows, n // 32), dtype=torch.uint8)
    _project_q_mx[(rows // 32, n // 128)](qr, weight, q, scales, k, n, 32, 128, 128)
    return q.view(rows, n // 128, 128), scales.view(-1, 4)


@lru_cache(maxsize=16)
def _tilelang_project_q(k):
    # Resolve only during warmup/capture. Cache a failed build too so that
    # every layer in a graph uses the same implementation for this K.
    try:
        from . import glm_csa_project_q_tilelang as tl_q

        kernel = tl_q.compiled(k)
    except Exception:
        logging.getLogger(__name__).exception(
            "CSA Indexer TileLang Wq_b build failed for K=%d, using Triton", k
        )
        return None
    return partial(tl_q.launch, kernel)


def index_q_impl():
    """One explicit backend choice overrides the preset and legacy boolean."""
    impl = os.getenv("SGLANG_GLM_CSA_INDEX_Q_IMPL")
    if impl is None:
        return "triton" if enabled("FUSE_INDEX_Q") else "off"
    if impl not in ("off", "triton", "tilelang"):
        raise ValueError(f"Unknown SGLANG_GLM_CSA_INDEX_Q_IMPL={impl!r}")
    return impl


def tilelang_index_q_kernel(k):
    """Return a TileLang launcher or None to use the existing Triton path."""
    return _tilelang_project_q(k) if index_q_impl() == "tilelang" else None


def is_nd(*tensors):
    """NZ tensors can report contiguous strides but cannot be read as ND."""
    import torch_npu

    get_format = getattr(torch_npu, "get_npu_format", None)
    return get_format is not None and all(int(get_format(t)) in (0, 2) for t in tensors)


@triton.jit
def _score_select(
    Q,
    QScale,
    Weights,
    Cache,
    Table,
    Requests,
    Visible,
    Out,
    factor,
    table_stride,
    K: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    # Each program owns one causal query. Merge K new scores at a time,
    # never materializing [T, context/ratio] or reading invisible pages.
    row = tl.program_id(0)
    req = tl.load(Requests + row)
    end = tl.load(Visible + row)
    heads = tl.arange(0, 64)
    dim = tl.arange(0, 32)
    col = tl.arange(0, 128)
    lanes = tl.arange(0, K)
    weights = tl.load(Weights + row * 64 + heads).to(tl.float32) * factor
    best = tl.full((K,), 0, tl.int64)
    for start in range(0, end, K):
        scores = tl.full((K,), 0.0, tl.float32)
        for j in range(tl.minimum(K // 128, tl.cdiv(end - start, 128))):
            page = tl.load(Table + req * table_stride + start // 128 + j)
            base = (page.to(tl.int64) * 128 + col) * ROW_BYTES
            dots = tl.full((64, 128), 0.0, tl.float32)
            for group in tl.static_range(4):
                # E4M3 -> FP16 is exact. Apply each pair of UE8M0
                # exponents in FP32 before combining the four partials.
                q = tl.load(
                    Q + (row * 64 + heads[:, None]) * 128 + group * 32 + dim[None, :]
                )
                k = tl.load(Cache + base[:, None] + group * 32 + dim[None, :])
                kf = k.to(tl.float8e4nv, bitcast=True).to(tl.float16)
                qs = tl.load(QScale + (row * 64 + heads) * 4 + group).to(tl.int32)
                ks = tl.load(Cache + base + 128 + group).to(tl.int32)
                scale = tl.exp2((qs[:, None] + ks[None, :] - 254).to(tl.float32))
                dots += tl.dot(q.to(tl.float16), tl.trans(kf)) * scale
            score = tl.sum(tl.maximum(dots, 0.0) * weights[:, None], 0)
            repeated = tl.reshape(
                tl.broadcast_to(score[None, :], (K // 128, 128)), (K,)
            )
            scores = tl.where(lanes // 128 == j, repeated, scores)

        # Lexicographic order by FP32 score then lower relative block id.
        # The low 24 bits are reserved for ids. Key 0 denotes padding.
        ids = start + lanes
        bits = scores.to(tl.uint32, bitcast=True)
        ordered = tl.where(
            (bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits | 0x80000000
        )
        keys = (ordered.to(tl.int64) << 24) | (0xFFFFFF - ids).to(tl.int64)
        keys = tl.where(ids < end, keys, 0)
        best = tl.topk(tl.cat(best, keys, can_reorder=True), K)
    result = tl.where(best > 0, 0xFFFFFF - (best & 0xFFFFFF), -1)
    tl.store(Out + row * K + lanes, result.to(tl.int32))


def can_score_select(cache, table, indexer):
    return (
        enabled("FUSE_SCORE_TOPK")
        and os.getenv("AVOID_NAN", "0") != "1"
        and hasattr(tl, "topk")
        and indexer.index_topk in (128, 256, 512, 1024, 2048)
        and (indexer.n_heads, indexer.head_dim) == (64, 128)
        and cache.dtype == torch.uint8
        and cache.shape[1:] in ((128, 1, 132), (128, 1, 144))
        and cache.is_contiguous()
        and table.stride(1) == 1
        and indexer.index_topk <= table.shape[1] * 128 <= 1 << 24
    )


def score_select(q, q_scale, weights, cache, table, requests, visible, factor, k):
    out = torch.empty((q.shape[0], k), dtype=torch.int32, device=q.device)
    _score_select[(q.shape[0],)](
        q,
        q_scale,
        weights,
        cache,
        table,
        requests,
        visible,
        out,
        factor,
        table.stride(0),
        k,
        cache.shape[-1],
    )
    return out
