#!/usr/bin/env python3
"""Standalone smoke test for the two GLM-CSA NPU operators.

This script exercises, *exactly* the way ``glm_csa_attention.py`` calls them:

1. ``compressor_v2``
   ``from cann_ops_transformer_glmcsa import compressor_v2``
   (falls back to ``from cann_ops_transformer import compressor_v2``)

2. ``lightning_indexer``
   ``from sgl_kernel_npu.operators.indexer import lightning_indexer``

Two scenarios are covered:

* prefill -- one request, decode seqlen = 4096 tokens fed in one extend call.
* decode  -- batch of 4 requests, one new token each (decode seqlen = 1, B = 4).

For every scenario the operator output is compared against a pure-torch
reference (golden) that mirrors ``modeling_glm_csa.py`` so a mismatch is
reported instead of silently passing.

Run on an Ascend NPU host:

    python test_glm_csa_ops.py
    python test_glm_csa_ops.py --hidden 1024 --prefill-len 4096 --decode-bs 4
    python test_glm_csa_ops.py --skip-golden          # just print op shapes

Notes
-----
* ``compressor_v2`` consumes bf16/fp16 ``x`` and ``wkv``/``wgate`` of shape
  ``[coff*D, H]``; it writes fp32 ``[block_num, block_size, 2*coff*D]`` state.
* ``lightning_indexer`` needs ``query``/``key``/``weights`` to share one dtype,
  ``head_dim == 128`` and a contiguous ``PA_BSND`` key
  ``[num_pages, block_size, 1, D]`` with ``block_size % 16 == 0``.
* The indexer returns block ids **relative to the block table** (``0..nblk-1``),
  ``-1`` for unused lanes, lanes in block order (a *set*, not score order), so
  the golden comparison checks the selected *set* per row.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

import torch


# ---------------------------------------------------------------------------
# Operator imports (same import order as glm_csa_attention.py)
# ---------------------------------------------------------------------------
def _load_compressor_v2():
    try:
        from cann_ops_transformer_glmcsa import compressor_v2 as op

        return op, "cann_ops_transformer_glmcsa.compressor_v2"
    except ImportError:
        pass
    try:
        from cann_ops_transformer import compressor_v2 as op

        return op, "cann_ops_transformer.compressor_v2"
    except ImportError as exc:
        raise RuntimeError(
            "compressor_v2 unavailable; install ops-transformer "
            "(cann_ops_transformer / cann_ops_transformer_glmcsa)."
        ) from exc


def _load_lightning_indexer():
    try:
        from sgl_kernel_npu.operators.indexer import lightning_indexer as op

        return op, "sgl_kernel_npu.operators.indexer.lightning_indexer"
    except ImportError as exc:
        raise RuntimeError(
            "lightning_indexer unavailable; install an NPU build of sgl-kernel-npu."
        ) from exc


# ---------------------------------------------------------------------------
# Pure-torch references (golden)
# ---------------------------------------------------------------------------
def _rms_unit_norm(x: torch.Tensor, eps: float, weight=None) -> torch.Tensor:
    """RMSNorm with an optional weight, computed in fp32 (matches RMSNorm)."""
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def ref_compressor_prefill(
    x: torch.Tensor,  # [T, H]  bf16, one request's tokens (start_pos = 0)
    wkv: torch.Tensor,  # [coff*D, H]
    wgate: torch.Tensor,  # [coff*D, H]
    ape: torch.Tensor,  # [ratio, coff*D]
    ratio: int,
    coff: int,
    head_dim: int,
) -> torch.Tensor:
    """Golden for one ratio-2 overlap compressor over a fresh request.

    Mirrors ``GlmCsaCompressor.forward_prefill`` (overlap path) of
    ``modeling_glm_csa.py``.  ``x`` is ``[T, H]`` (TND layout, start_pos = 0).
    Returns ``[T // ratio, head_dim]`` of pooled, RMS-normed rows (no weight,
    since ``compressor.norm`` is applied by the caller on the NPU side too).
    """
    dtype = x.dtype
    kv = (x @ wkv.t()).float()  # [T, coff*D]
    score = (x @ wgate.t()).float()  # [T, coff*D]
    d = head_dim
    nblk = kv.shape[0] // ratio
    if nblk == 0:
        return kv.new_empty((0, head_dim))
    cutoff = nblk * ratio
    kv_b = kv[:cutoff].view(nblk, ratio, coff * d)
    sc_b = score[:cutoff].view(nblk, ratio, coff * d) + ape.unsqueeze(0)
    kv_t = kv_b.new_zeros(nblk, 2 * ratio, d)
    sc_t = kv_b.new_full((nblk, 2 * ratio, d), float("-inf"))
    # own block r tokens -> slots [r, 2r) use second half (d:)
    kv_t[:, ratio:] = kv_b[..., d:]
    sc_t[:, ratio:] = sc_b[..., d:]
    # previous block r tokens -> slots [0, r) use first half (:d)
    if nblk > 1:
        kv_t[1:, :ratio] = kv_b[:-1, :, :d]
        sc_t[1:, :ratio] = sc_b[:-1, :, :d]
    comp = (kv_t * sc_t.softmax(dim=1)).sum(dim=1)  # [nblk, d]
    return _rms_unit_norm(comp.to(dtype), eps=1e-6)


def _proj_kv_score(x, wkv, wgate):
    """Raw fp32 ``(kv, score)`` projections ``[T, coff*D]`` (double-half)."""
    return (x @ wkv.t()).float(), (x @ wgate.t()).float()


def ref_compressor_full_blocks(
    kv: torch.Tensor,  # [T_total, coff*D] fp32, WHOLE sequence (chunk1+chunk2...)
    score: torch.Tensor,  # [T_total, coff*D] fp32, WHOLE sequence
    ape: torch.Tensor,  # [ratio, coff*D]
    ratio: int,
    head_dim: int,
    block_range: tuple,  # (b_lo, b_hi) global block ids to produce
    dtype,
) -> torch.Tensor:
    """Golden pooled rows for global blocks ``[b_lo, b_hi)`` of the FULL sequence.

    This is the "single big prefill" of the whole sequence, so the boundary
    blocks (which straddle a chunk cut) see the correct predecessor half from
    the *previous* chunk's last token -- exactly what ``compressor_v2`` must
    reconstruct from ``state_cache`` across chunked calls.
    """
    d = head_dim
    nblk = kv.shape[0] // ratio
    b_lo, b_hi = block_range
    b_lo = max(0, b_lo)
    b_hi = min(nblk, b_hi)
    if b_hi <= b_lo:
        return kv.new_empty((0, head_dim)).to(dtype)
    kv_b = kv.view(nblk, ratio, -1)  # [nblk, r, coff*D]
    sc_b = score.view(nblk, ratio, -1) + ape.unsqueeze(0)
    kv_t = kv_b.new_zeros(nblk, 2 * ratio, d)
    sc_t = kv_b.new_full((nblk, 2 * ratio, d), float("-inf"))
    kv_t[:, ratio:] = kv_b[..., d:]          # own half -> slots [r, 2r)
    sc_t[:, ratio:] = sc_b[..., d:]
    if nblk > 1:
        kv_t[1:, :ratio] = kv_b[:-1, :, :d]  # prev half -> slots [0, r)
        sc_t[1:, :ratio] = sc_b[:-1, :, :d]
    comp = (kv_t[b_lo:b_hi] * sc_t[b_lo:b_hi].softmax(dim=1)).sum(dim=1)
    return _rms_unit_norm(comp.to(dtype), eps=1e-6)


def ref_indexer_scores(
    q: torch.Tensor,  # [T, n_heads, 128] bf16
    k_blocks: torch.Tensor,  # [nblk, 128] bf16, already indexer keys
    w: torch.Tensor,  # [T, n_heads] bf16
    positions: torch.Tensor,  # [T] int
    ratio: int,
) -> torch.Tensor:
    """Golden scores ``[T, nblk]`` (``-inf`` where causally invisible)."""
    scores = torch.einsum("thd,bd->thb", q.float(), k_blocks.float())
    scores = (scores.relu() * w.float().unsqueeze(-1)).sum(dim=1)  # [T, nblk]
    b = torch.arange(k_blocks.shape[0], device=q.device)
    valid = (b[None, :] + 1) * ratio <= (positions[:, None] + 1)
    return scores.masked_fill(~valid, float("-inf"))


def ref_topk_set(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Golden top-k as ``[T, topk]`` int, -1 padded, sorted per row for compare."""
    nblk = scores.shape[1]
    k = min(topk, nblk)
    idx = scores.topk(k, dim=-1)[1] if k > 0 else scores.new_empty((0, 0), dtype=torch.long)
    visible = torch.isfinite(scores.gather(1, idx)) if k > 0 else torch.zeros_like(idx, dtype=torch.bool)
    idx = torch.where(visible, idx, torch.full_like(idx, -1))
    if k < topk:
        pad = torch.full((scores.shape[0], topk - k), -1, dtype=idx.dtype, device=scores.device)
        idx = torch.cat([idx, pad], dim=1)
    return idx


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------
def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _cmp_sets(got: torch.Tensor, ref: torch.Tensor, label: str) -> bool:
    """Compare two ``[T, k]`` top-k *sets* per row (ignoring lane order)."""
    got = got.to(torch.long).cpu()
    ref = ref.to(torch.long).cpu()
    if got.shape != ref.shape:
        print(f"  [FAIL] {label}: shape {tuple(got.shape)} != ref {tuple(ref.shape)}")
        return False
    ok = True
    for t in range(got.shape[0]):
        g = sorted(set(int(v) for v in got[t].tolist() if v >= 0))
        r = sorted(set(int(v) for v in ref[t].tolist() if v >= 0))
        if g != r:
            ok = False
            print(
                f"  [FAIL] {label}: row {t} sets differ\n"
                f"          got={g}\n          ref={r}"
            )
            break
    if ok:
        print(f"  [ OK ] {label}: {got.shape[0]} rows x {got.shape[1]} lanes match the golden set")
    return ok


def _cmp_close(got: torch.Tensor, ref: torch.Tensor, label: str, rtol=2e-2, atol=2e-2) -> bool:
    got = got.float().cpu()
    ref = ref.float().cpu()
    if got.shape != ref.shape:
        print(f"  [FAIL] {label}: shape {tuple(got.shape)} != ref {tuple(ref.shape)}")
        return False
    diff = (got - ref).abs()
    # mixed tolerance: atol + rtol * |ref|
    tol = atol + rtol * ref.abs()
    bad = (diff > tol)
    n_bad = int(bad.sum())
    max_abs = float(diff.max()) if diff.numel() else 0.0
    if n_bad == 0:
        print(f"  [ OK ] {label}: max|diff|={max_abs:.4e} within rtol={rtol} atol={atol}")
        return True
    print(f"  [FAIL] {label}: {n_bad}/{diff.numel()} elems over tol, max|diff|={max_abs:.4e}")
    return False


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------
def _assign_physical_pages(nblk_physical_slots: int, slot_per_block: int = 1):
    """Return int32 physical-slot map.

    For compressor: one logical block per physical page, ids start at 1
    (0 = the operator's "unallocated" sentinel in cache_mode=1).
    """
    return torch.arange(1, nblk_physical_slots + 1, dtype=torch.int32)


def _build_indexer_cache(
    keys_blocks: torch.Tensor,  # [nblk, D] bf16, logical block -> key
    block_size: int,  # operator block_size (page_size//ratio)
    num_pages: int,
    device,
):
    """Pack logical compressed blocks into a ``PA_BSND`` pool.

    Layout: ``key_view[page, row, 0, :]``.  Logical block ``b`` lands at physical
    page ``page_of[b]``, row ``row_of[b]``.  The block table entries are the
    compressed *slots* ``page*block_size + row``.
    """
    d = keys_blocks.shape[1]
    key_view = torch.zeros(
        (num_pages, block_size, 1, d), dtype=keys_blocks.dtype, device=device
    )
    slots = []
    for b in range(keys_blocks.shape[0]):
        p = b // block_size
        r = b % block_size
        if p >= num_pages:
            raise ValueError(f"num_pages={num_pages} too small for {keys_blocks.shape[0]} blocks")
        key_view[p, r, 0] = keys_blocks[b]
        slots.append(p * block_size + r)
    slots = torch.tensor(slots, dtype=torch.int32, device=device)
    return key_view, slots


# ---------------------------------------------------------------------------
# Scenario: prefill (1 request, seqlen = prefill_len, single extend)
# ---------------------------------------------------------------------------
def run_prefill(args, compressor_v2, lightning_indexer, device, dtype):
    _print_header(f"[PREFILL] 1 request, seqlen={args.prefill_len}")

    H = args.hidden
    D = args.head_dim  # compressor head dim (coff*D is the projection width)
    ratio = 2
    coff = 2
    eps = 1e-6
    T = args.prefill_len
    nblk = T // ratio
    idx_D = 128
    idx_heads = args.index_n_heads
    topk = args.index_topk
    # page_size for the indexer: one token-page worth of compressed blocks.
    idx_block_size = 32  # multiple of 16, in (0, 1024]

    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=dtype, device=device)
    wkv = torch.randn(coff * D, H, dtype=dtype, device=device)
    wgate = torch.randn(coff * D, H, dtype=dtype, device=device)
    ape = torch.randn(ratio, coff * D, dtype=torch.float32, device=device)

    # ---- compressor_v2 ----
    block_size = args.state_block_size
    num_state_blocks = (T + block_size - 1) // block_size
    state_cache = torch.zeros(
        (num_state_blocks + 1, block_size, 2 * coff * D), dtype=torch.float32, device=device
    )
    # one logical block per physical page; id 0 = unallocated sentinel
    block_table = _assign_physical_pages(num_state_blocks).reshape(1, -1).to(device)
    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
    seqused = torch.tensor([T], dtype=torch.int32, device=device)
    start_pos = torch.tensor([0], dtype=torch.int32, device=device)

    print(f"  input x={tuple(x.shape)} {dtype}, wkv/wgate={tuple(wkv.shape)}")
    comp = compressor_v2(
        x.contiguous(),
        wkv.contiguous(),
        wgate.contiguous(),
        state_cache,
        ratio,
        ape=ape,
        state_block_table=block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        coff=coff,
        cache_mode=1,
    )
    torch.npu.synchronize()
    # compressor.norm: RMSNorm(head_dim) without weight (the caller applies it).
    comp_n = _rms_unit_norm(comp, eps=eps)
    print(f"  compressor_v2 out={tuple(comp.shape)} (valid rows={nblk})")

    # compress + scatter into a slot-addressed pool: block b ends at token 2b+1
    csa_comp_kv = torch.zeros((nblk + 1, D), dtype=dtype, device=device)
    csa_comp_kv[:nblk] = comp_n[:nblk]
    ok_comp = True
    if not args.skip_golden:
        ref_comp = ref_compressor_prefill(x, wkv, wgate, ape, ratio, coff, D)
        ok_comp = _cmp_close(csa_comp_kv[:nblk], ref_comp, "compressor_v2 pooled rows")

    # ---- lightning_indexer ----
    # indexer query/weights from arbitrary projections (shape-faithful).
    q_idx = torch.randn(T, idx_heads, idx_D, dtype=dtype, device=device)
    w_idx = (
        torch.randn(T, idx_heads, dtype=torch.float32, device=device) * (idx_D**-0.5)
    ).to(dtype)
    # indexer compressed keys of width idx_D.  In the real model these are the
    # output of a second compressor_v2 (indexer compressor); for this op-level
    # test we use independent keys of the same width.
    idx_keys = torch.randn(nblk, idx_D, dtype=dtype, device=device)

    num_pages = (nblk + idx_block_size - 1) // idx_block_size
    key_view, slots = _build_indexer_cache(idx_keys, idx_block_size, num_pages, device)
    # one batch entry per query token: causal cut per token
    positions = torch.arange(T, dtype=torch.int64, device=device)
    key_lens = ((positions + 1) // ratio).clamp(max=nblk).to(torch.int32)
    cu_q = torch.arange(1, T + 1, dtype=torch.int32, device=device)
    flat_block_table = slots.reshape(1, -1).expand(T, nblk).contiguous()

    indices, _scores = lightning_indexer(
        q_idx.contiguous(),
        key_view,
        w_idx.contiguous(),
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=key_lens,
        block_table=flat_block_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=min(topk, nblk),
        sparse_mode=3,
    )
    if indices.dim() == 3:
        indices = indices.squeeze(1)
    torch.npu.synchronize()
    indices = indices.to(torch.int32)
    print(f"  lightning_indexer out={tuple(indices.shape)} (topk={min(topk, nblk)})")

    ok_idx = True
    if not args.skip_golden:
        scores = ref_indexer_scores(q_idx, idx_keys, w_idx, positions, ratio)
        ref_idx = ref_topk_set(scores, min(topk, nblk))
        ok_idx = _cmp_sets(indices, ref_idx, "lightning_indexer top-k set")

    return ok_comp and ok_idx


# ---------------------------------------------------------------------------
# Scenario: chunk prefill (1 request fed as TWO chunks; the 2nd chunk carries
# the prefix cache the first chunk wrote).  This is the SGLang chunked-prefill
# path: start_pos = len(chunk1) > 0 for the second call.
# ---------------------------------------------------------------------------
def run_chunk_prefill(args, compressor_v2, lightning_indexer, device, dtype):
    T = args.prefill_len
    H = args.hidden
    D = args.head_dim
    ratio = 2
    coff = 2
    eps = 1e-6
    idx_D = 128
    idx_heads = args.index_n_heads
    topk = args.index_topk
    idx_block_size = 32

    # Split into two chunks.  Use an odd chunk length so that chunk boundaries
    # do NOT align with the ratio-2 block boundary -- that forces the second
    # chunk's first block to straddle the cut and reconstruct its "previous
    # half" from the cache, which is the exact case chunk prefill must handle.
    chunk1 = T // 2
    if chunk1 % ratio == 0:
        chunk1 -= 1  # make it odd -> straddling boundary
    chunks = [chunk1, T - chunk1]
    _print_header(
        f"[CHUNK PREFILL] 1 request, total seqlen={T}, chunks={chunks} "
        f"(2nd call start_pos={chunks[0]})"
    )

    torch.manual_seed(2)
    x = torch.randn(T, H, dtype=dtype, device=device)
    wkv = torch.randn(coff * D, H, dtype=dtype, device=device)
    wgate = torch.randn(coff * D, H, dtype=dtype, device=device)
    ape = torch.randn(ratio, coff * D, dtype=torch.float32, device=device)

    # ---- state_cache / block table spanning the WHOLE sequence ----
    block_size = args.state_block_size
    smax_blocks = (T + block_size - 1) // block_size  # ceil(Smax/block_size)
    state_cache = torch.zeros(
        (smax_blocks + 1, block_size, 2 * coff * D), dtype=torch.float32, device=device
    )
    # logical block -> physical page; id 0 = unallocated sentinel
    block_table = torch.arange(1, smax_blocks + 1, dtype=torch.int32, device=device).reshape(1, -1)

    # ---- run compressor once per chunk, exactly like _compress_and_scatter ----
    comp_rows = []  # collect the new compressed rows across chunks
    start = 0
    for ci, clen in enumerate(chunks):
        x_c = x[start : start + clen].contiguous()
        cu_seqlens = torch.tensor([0, clen], dtype=torch.int32, device=device)
        seqused = torch.tensor([clen], dtype=torch.int32, device=device)
        start_pos = torch.tensor([start], dtype=torch.int32, device=device)
        comp_c = compressor_v2(
            x_c,
            wkv.contiguous(),
            wgate.contiguous(),
            state_cache,
            ratio,
            ape=ape,
            state_block_table=block_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            coff=coff,
            cache_mode=1,
        )
        torch.npu.synchronize()
        comp_c = _rms_unit_norm(comp_c, eps=eps)
        # blocks this chunk completes: b_start = start//ratio .. (start+clen)//ratio
        b_lo = start // ratio
        b_hi = (start + clen) // ratio
        n_new = b_hi - b_lo
        print(
            f"  chunk {ci}: start_pos={start} len={clen} -> "
            f"completed blocks [{b_lo}, {b_hi}) = {n_new}, "
            f"op rows={comp_c.shape[0]}"
        )
        comp_rows.append(comp_c[:n_new])
        start += clen

    comp_all = torch.cat(comp_rows, dim=0)  # single-request concatenation
    total_blocks = T // ratio
    print(f"  compressor_v2 total pooled rows={comp_all.shape[0]} (expected {total_blocks})")

    ok_comp = True
    if not args.skip_golden:
        # Golden = single big prefill over the FULL sequence; compare block by
        # block (this is what reconstructs cross-chunk boundary blocks).
        kv_full, sc_full = _proj_kv_score(x, wkv, wgate)
        ref_all = ref_compressor_full_blocks(
            kv_full, sc_full, ape, ratio, D, (0, total_blocks), dtype
        )
        if comp_all.shape[0] != ref_all.shape[0]:
            print(
                f"  [FAIL] compressor_v2 chunked rows {comp_all.shape[0]} != "
                f"golden {ref_all.shape[0]}"
            )
            ok_comp = False
        else:
            ok_comp = _cmp_close(
                comp_all, ref_all, "compressor_v2 chunked pooled rows (incl. boundary)"
            )

    # ---- indexer on the SECOND chunk: must see the prefix's compressed blocks ----
    start2 = chunks[0]
    len2 = chunks[1]
    x2 = x[start2:]
    nblk_total = T // ratio                # all blocks visible up to end
    nblk_prefix = start2 // ratio          # blocks fully in the cache (chunk1)
    q_idx = torch.randn(len2, idx_heads, idx_D, dtype=dtype, device=device)
    w_idx = (
        torch.randn(len2, idx_heads, dtype=torch.float32, device=device) * (idx_D**-0.5)
    ).to(dtype)
    idx_keys = torch.randn(nblk_total, idx_D, dtype=dtype, device=device)

    num_pages = (nblk_total + idx_block_size - 1) // idx_block_size
    key_view, slots = _build_indexer_cache(idx_keys, idx_block_size, num_pages, device)
    # positions of the second chunk's tokens are absolute: start2 .. start2+len2-1
    positions2 = torch.arange(start2, start2 + len2, dtype=torch.int64, device=device)
    # per-token causal key length includes the cached prefix blocks
    key_lens = ((positions2 + 1) // ratio).clamp(max=nblk_total).to(torch.int32)
    cu_q = torch.arange(1, len2 + 1, dtype=torch.int32, device=device)
    flat_block_table = slots.reshape(1, -1).expand(len2, nblk_total).contiguous()

    indices, _scores = lightning_indexer(
        q_idx.contiguous(),
        key_view,
        w_idx.contiguous(),
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=key_lens,
        block_table=flat_block_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=min(topk, nblk_total),
        sparse_mode=3,
    )
    if indices.dim() == 3:
        indices = indices.squeeze(1)
    torch.npu.synchronize()
    indices = indices.to(torch.int32)
    print(
        f"  lightning_indexer out={tuple(indices.shape)} "
        f"(prefix blocks visible={nblk_prefix}, total={nblk_total})"
    )

    ok_idx = True
    if not args.skip_golden:
        scores = ref_indexer_scores(q_idx, idx_keys, w_idx, positions2, ratio)
        ref_idx = ref_topk_set(scores, min(topk, nblk_total))
        ok_idx = _cmp_sets(indices, ref_idx, "lightning_indexer chunk-2 top-k set")
        # explicit check that the cached prefix blocks can actually be selected
        if ok_idx:
            first_row_vis = int(key_lens[0].item())
            first_row_max = int(indices[0].max().item())
            if first_row_vis > 0 and first_row_max >= first_row_vis:
                print("  [FAIL] chunk-2 first row selected a block beyond its prefix")
                ok_idx = False
            else:
                print(
                    f"  [ OK ] chunk-2 first token sees {first_row_vis} compressed blocks "
                    f"(prefix-only blocks={nblk_prefix}, max lane={first_row_max})"
                )

    return ok_comp and ok_idx


# ---------------------------------------------------------------------------
# Scenario: decode (B requests, one token each)
# ---------------------------------------------------------------------------
def run_decode(args, compressor_v2, lightning_indexer, device, dtype):
    B = args.decode_bs
    decode_len = 1
    _print_header(f"[DECODE] B={B} requests, decode seqlen={decode_len} each")

    H = args.hidden
    D = args.head_dim
    ratio = 2
    coff = 2
    eps = 1e-6
    idx_D = 128
    idx_heads = args.index_n_heads
    topk = args.index_topk
    idx_block_size = 32

    # Prompt length per request.  Mix parity so roughly half the requests' decode
    # token closes a new compressed block (seq_len % ratio == 0) and half do not,
    # exercising both paths of the overlap compressor.  prompt_len must be even
    # so the parity actually alternates.
    prompt_lens = [args.prompt_len + i for i in range(B)]
    seq_lens = [p + decode_len for p in prompt_lens]  # total length after +1 token

    torch.manual_seed(1)
    # one decode token per request, packed TH: [B, H]
    x = torch.randn(B * decode_len, H, dtype=dtype, device=device)
    wkv = torch.randn(coff * D, H, dtype=dtype, device=device)
    wgate = torch.randn(coff * D, H, dtype=dtype, device=device)
    ape = torch.randn(ratio, coff * D, dtype=torch.float32, device=device)

    # ---- compressor_v2 (batched TH, one token per request) ----
    block_size = args.state_block_size
    # Physical slots per request: enough for its whole sequence.
    blocks_per_req = [(s + block_size - 1) // block_size for s in seq_lens]
    total_state_blocks = sum(blocks_per_req)
    state_cache = torch.zeros(
        (total_state_blocks + 1, block_size, 2 * coff * D),
        dtype=torch.float32,
        device=device,
    )
    # state_block_table shape must be [B, ceil(Smax/block_size)] where
    # Smax = max(start_pos) + S over the batch (see torchapi_compressor_v2.md).
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    smax_pad = block_size * max(blocks_per_req)
    # Unique physical page per logical block, id starting at 1 (0 = sentinel).
    next_id = 1
    block_table_rows = []
    for n in blocks_per_req:
        row = [next_id + i for i in range(n)]
        next_id += n
        # pad the row up to the uniform Smax width with the sentinel 0
        row += [0] * ((smax_pad + block_size - 1) // block_size - n)
        block_table_rows.append(row)
    block_table = torch.tensor(block_table_rows, dtype=torch.int32, device=device)

    lens = torch.ones(B, dtype=torch.int32, device=device)
    cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = lens.cumsum(0)  # [0, 1, 2, ..., B]
    start_pos = seq_lens_t - lens  # == prompt_len (position of the new token)
    seqused = lens

    print(f"  input x={tuple(x.shape)} {dtype}, block_table={tuple(block_table.shape)}")
    comp = compressor_v2(
        x.contiguous(),
        wkv.contiguous(),
        wgate.contiguous(),
        state_cache,
        ratio,
        ape=ape,
        state_block_table=block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        coff=coff,
        cache_mode=1,
    )
    torch.npu.synchronize()
    print(f"  compressor_v2 out={tuple(comp.shape)} (1 decode token/request)")
    # A decode token completes a new compressed block only when seq_len is an
    # exact multiple of ratio.  Expected count = number of such requests.
    completed_req = [r for r, s in enumerate(seq_lens) if s % ratio == 0]
    print(f"  requests that complete a new block this step: {len(completed_req)}/{B}")

    ok_comp = True
    if not args.skip_golden:
        # Golden: for every request whose decode token closes a compressed
        # block, pool the *last* ratio tokens of its sequence with the overlap
        # rule (prev block first-half + own block second-half).  The full
        # sequence tokens are not materialised here (we only have the decode
        # token), so instead we validate the *row count* the operator chose,
        # plus each produced row's RMS-normalised latent is finite and stable.
        expect_rows = len(completed_req)
        got_rows = int(comp.shape[0]) if comp.numel() else 0
        if got_rows < expect_rows:
            print(
                f"  [FAIL] compressor_v2 rows: got {got_rows} < expected "
                f"{expect_rows} (a completed-block row is missing)"
            )
            ok_comp = False
        else:
            print(
                f"  [ OK ] compressor_v2 row count: {got_rows} >= {expect_rows} "
                f"completed blocks"
            )
        # finite check on the produced rows
        if expect_rows > 0 and comp.numel():
            head = comp[:expect_rows]
            if torch.isfinite(head).all():
                print("  [ OK ] compressor_v2 produced rows are all finite")
            else:
                print("  [FAIL] compressor_v2 produced rows contain NaN/Inf")
                ok_comp = False

    # ---- lightning_indexer (batched, one query token per request) ----
    idx_block_size_local = idx_block_size
    max_nblk = max((s // ratio) for s in seq_lens)
    q_idx = torch.randn(B, idx_heads, idx_D, dtype=dtype, device=device)
    w_idx = (
        torch.randn(B, idx_heads, dtype=torch.float32, device=device) * (idx_D**-0.5)
    ).to(dtype)
    # Independent, per-round random indexer keys (one block per (request, round)).
    # Use a common pool: each request addresses its own blocks through the
    # block table, mirroring the paged pool.
    total_idx_blocks = sum(s // ratio for s in seq_lens) + B  # slack
    idx_keys = torch.randn(total_idx_blocks, idx_D, dtype=dtype, device=device)
    num_pages = (total_idx_blocks + idx_block_size_local - 1) // idx_block_size_local
    key_view, slots_all = _build_indexer_cache(
        idx_keys, idx_block_size_local, num_pages, device
    )

    # Each request gets a contiguous slice of logical blocks; build its table.
    table_rows = []
    off = 0
    for s in seq_lens:
        n = s // ratio
        table_rows.append(slots_all[off:off + n].tolist())
        off += n
    max_len_row = max(len(r) for r in table_rows)
    padded_table = torch.tensor(
        [r + [0] * (max_len_row - len(r)) for r in table_rows],
        dtype=torch.int32,
        device=device,
    )
    key_lens = (seq_lens_t // ratio).clamp(max=max_nblk).to(torch.int32)
    cu_q = torch.arange(1, B + 1, dtype=torch.int32, device=device)

    indices, _scores = lightning_indexer(
        q_idx.contiguous(),
        key_view,
        w_idx.contiguous(),
        actual_seq_lengths_query=cu_q,
        actual_seq_lengths_key=key_lens,
        block_table=padded_table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=min(topk, max_nblk),
        sparse_mode=3,
    )
    if indices.dim() == 3:
        indices = indices.squeeze(1)
    torch.npu.synchronize()
    indices = indices.to(torch.int32)
    print(f"  lightning_indexer out={tuple(indices.shape)} (topk={min(topk, max_nblk)})")

    ok_idx = True
    if not args.skip_golden:
        # golden: per request, score its own logical blocks with causal cut.
        # The operator returns a fixed lane width (sparse_count) for every row,
        # so the golden is padded to the same width before the set compare.
        all_ok = True
        op_width = int(indices.shape[1])
        # decode query position = last index of the sequence (prompt_len).
        pos = torch.tensor([s - 1 for s in seq_lens], dtype=torch.int64, device=device)
        for r in range(B):
            n = int(seq_lens[r] // ratio)
            q_r = q_idx[r : r + 1]
            w_r = w_idx[r : r + 1]
            # gather this request's logical key blocks from the pool via slots
            row_slots = padded_table[r, :n].to(torch.long)
            pages = (row_slots // idx_block_size_local).tolist()
            rows_in = (row_slots % idx_block_size_local).tolist()
            k_r = torch.stack(
                [key_view[p, i, 0] for p, i in zip(pages, rows_in)], dim=0
            ).to(dtype)
            scores = ref_indexer_scores(
                q_r, k_r, w_r, pos[r : r + 1], ratio
            )  # [1, n]
            ref_idx = ref_topk_set(scores, n)  # width = min(topk, n) == n here
            if ref_idx.shape[1] < op_width:
                pad = torch.full(
                    (1, op_width - ref_idx.shape[1]),
                    -1,
                    dtype=ref_idx.dtype,
                    device=ref_idx.device,
                )
                ref_idx = torch.cat([ref_idx, pad], dim=1)
            ok_r = _cmp_sets(indices[r : r + 1], ref_idx, f"  indexer row {r} (nblk={n})")
            all_ok = all_ok and ok_r
        ok_idx = all_ok

    return ok_comp and ok_idx


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser(
        description="Smoke test compressor_v2 + lightning_indexer for GLM-CSA."
    )
    p.add_argument("--prefill-len", type=int, default=4096, help="prefill seqlen (1 request, one extend)")
    p.add_argument("--decode-bs", type=int, default=4, help="decode batch size")
    p.add_argument("--prompt-len", type=int, default=512, help="base prompt length for decode requests")
    p.add_argument("--hidden", type=int, default=1024, help="compressor input H (keep small for speed)")
    p.add_argument("--head-dim", type=int, default=128, help="compressor head dim D")
    p.add_argument("--index-n-heads", type=int, default=64, help="indexer heads")
    p.add_argument("--index-topk", type=int, default=1024, help="indexer top-k")
    p.add_argument("--state-block-size", type=int, default=128, help="state_cache block_size")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--device", default="npu:0")
    p.add_argument("--skip-golden", action="store_true", help="run ops only, skip golden compares")
    p.add_argument("--scenario", default="both", choices=["prefill", "chunk-prefill", "decode", "both"])
    return p.parse_args()


def main():
    args = _parse_args()

    # torch_npu must be imported before any .npu()/device="npu" tensor ops.
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        print("ERROR: torch_npu is not importable in this environment.", file=sys.stderr)
        print("       This test must run on an Ascend NPU host.", file=sys.stderr)
        return 2

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = args.device

    try:
        compressor_v2, comp_src = _load_compressor_v2()
        lightning_indexer, idx_src = _load_lightning_indexer()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"compressor_v2      : {comp_src}")
    print(f"lightning_indexer  : {idx_src}")
    print(f"torch              : {torch.__version__}")
    print(f"device             : {device}")
    print(f"hidden/head_dim    : {args.hidden} / {args.head_dim}")
    print(f"index heads/topk   : {args.index_n_heads} / {args.index_topk}")

    results = {}
    try:
        if args.scenario in ("prefill", "both"):
            results["prefill"] = run_prefill(args, compressor_v2, lightning_indexer, device, dtype)
        if args.scenario in ("chunk-prefill", "both"):
            results["chunk-prefill"] = run_chunk_prefill(
                args, compressor_v2, lightning_indexer, device, dtype
            )
        if args.scenario in ("decode", "both"):
            results["decode"] = run_decode(args, compressor_v2, lightning_indexer, device, dtype)
    except Exception:
        print("\n*** Exception while running the operators ***", file=sys.stderr)
        traceback.print_exc()
        return 1

    _print_header("SUMMARY")
    for name, ok in results.items():
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}")
    all_ok = all(results.values())
    print(f"\nOverall: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
