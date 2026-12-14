# coding=utf-8
"""torch_native implementation of the CSA ``compress`` operator.

Mirrors the AscendC ``compressor_v2`` Python contract (ring / ``cache_mode=2``),
see ops-transformer ``attention/compressor/tests/pytest/test_compressor_ring.py``::

    compressor_v2(
        x,                  # [B, S, H]  or TND [T, H]
        wkv,                # [2*coff*D, H]
        wgate,              # [2*coff*D, H]
        state,              # in/out [blocks, block_size, 4*coff*D] fp32 ring
        ratio,
        *,
        ape,                # [ratio, 2D] fp32
        state_block_table,  # cache_mode=1: [B, pages];  cache_mode=2: [B]
        cu_seqlens=None,    # TND boundaries [B+1] int32
        seqused=None,       # [B] int32
        start_pos=None,     # [B] int32
        coff=1,
        cache_mode=1,
    ) -> cmp_kv             # [M_t, D]

Chosen parameterisation (``coff == 2``, what the tests use)
----------------------------------------------------------

* ``wkv`` / ``wgate`` project ``4*D`` per token.
* The overlap pool reads token ``t`` with a window ``[prev_first_D | own_2D]``
  where ``own_2D`` is the **active (trailing) 2D** of the projection and
  ``prev_first_D`` is the first ``D`` of **token ``t-1``'s** active 2D — the
  same rule the ``coff == 1`` golden applies, so a request that starts at a
  block boundary and a request resumed mid-block produce identical windows.
* ``ape`` is ``[ratio, 2*D]`` and is added once per block to the active score
  window (it is not a per-token bias, so it must not reach the next block's
  "previous first half").
* ``state`` row = ``[ kv(2*coff*D) | score(2*coff*D) ]`` in fp32, pre-ape.
  The previous token's first D therefore lives at ``[D:2D]`` (kv) and
  ``[2*coff*D + D : 2*coff*D + 2D]`` (score).

Ring rules (``cache_mode=2``)
-----------------------------

* row for position ``p`` is ``p % block_size``; ``state_block_table[b]`` is a
  single physical block id per request;
* **read before write**: state writes of a request happen after its blocks are
  compressed, and blocks compressed in this call are chained from the
  in-register projections (never re-read from a row about to be overwritten);
* only the trailing ``min(S, block_size)`` tokens are persisted;
* a cached-prefix request (``start_pos % ratio != 0``) takes the previous
  block's first-D from the ring; on a cold ring the fill is kv ``0`` and
  score ``-inf`` (never a large negative for kv).

Output layout: ``cmp_kv`` rows are in **compressed (request-major) order**,
``cumsum(n_blocks)`` per request; ``meta`` carries the global block ids.

Run:  python torch_native_compress.py
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:  # reuse the repo helpers when the package is importable
    from sglang.kernels.ops.attention.csa.glm_csa_mxfp8 import (
        mx_dequant_rows,
        mx_quant_rows,
        mx_row_width,
    )
except Exception:  # pragma: no cover - standalone execution
    from glm_csa_mxfp8 import (  # type: ignore
        mx_dequant_rows,
        mx_quant_rows,
        mx_row_width,
    )


# ---------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------

def rms_norm_native(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, fp32 compute, cast back to input dtype."""
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(dtype)


def active(t: torch.Tensor, width: int) -> torch.Tensor:
    """Trailing ``width`` of the last dim (the active coff half / 2D window)."""
    if t.shape[-1] <= width:
        return t
    return t[..., t.shape[-1] - width:]


# ---------------------------------------------------------------------------
# TND / ring helpers
# ---------------------------------------------------------------------------

def seq_used(b: int, s: int, seqused, cu_seqlens) -> int:
    """Per-request token count, matching ``get_seq_used_by_batch``."""
    if seqused is not None:
        return int(seqused[b])
    if cu_seqlens is not None:
        return int(cu_seqlens[b + 1]) - int(cu_seqlens[b])
    return s


def ring_rows(positions: torch.Tensor, block_size: int) -> torch.Tensor:
    return positions.to(torch.long) % block_size


def ring_read(state, block, positions, *, block_size, d_start, d_end):
    """``state[block, p % block_size, d_start:d_end]`` for each ``p``."""
    return state[block, ring_rows(positions, block_size), d_start:d_end]


def ring_write(state, block, positions, values, *, block_size):
    """Scatter ``values`` into ``state[block, p % block_size]`` in place."""
    rows = ring_rows(positions, block_size)
    state[block, rows] = values
    mask = torch.zeros(block_size, dtype=torch.bool)
    mask[rows] = True
    return mask


# ---------------------------------------------------------------------------
# native operator
# ---------------------------------------------------------------------------

@torch.no_grad()
def compress_native_v2(
    x: torch.Tensor,                 # [B, S, H] or TND [T, H]
    wkv: torch.Tensor,               # [2*coff*D, H]
    wgate: torch.Tensor,             # [2*coff*D, H]
    state: torch.Tensor,             # in/out [blocks, block_size, 4*coff*D] fp32
    ratio: int,
    *,
    ape: torch.Tensor | None = None,         # [ratio, 2D]
    state_block_table: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seqused: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    coff: int = 1,
    cache_mode: int = 1,
    # ---- optional comp-cache store ----
    comp_cache: torch.Tensor | None = None,  # [nb, page_size, 1, row]
    page_size: int = 1,
    slot: torch.Tensor | None = None,        # [B, max_blocks] physical slots
    quant_mode: int = 0,
    mx_block: int = 32,
    # ---- optional raw outputs ----
    want_raw: bool = False,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    kv_ring: torch.Tensor | None = None,     # [B, 2R-1, D]
) -> tuple[torch.Tensor, torch.Tensor | None, tuple]:
    """Ring-buffer compressing operator (``cache_mode=2``) in torch.

    Returns ``(cmp_kv, kv_raw, meta)``:

    * ``cmp_kv`` : ``[M_t, D]`` rows in compressed (request-major) order.
    * ``kv_raw`` : ``[T, D]`` RMS-normalised raw KV when ``want_raw``.
    * ``meta``   : ``(n_blocks [B], global_block_ids [M_t], seen_ape [ratio])``.

    In-place side effects:

    * ``state``      -- pre-ape ``[kv | score]`` ring rows, trailing window;
    * ``comp_cache`` -- compressed rows at ``slot[b, j]`` (MXFP8-packed when
      ``quant_mode == 1``; the cache must then be ``uint8``);
    * ``kv_ring``    -- last ``2R-1`` normalised raw rows per request.
    """
    if cache_mode != 2:
        raise NotImplementedError("only cache_mode=2 (ring) is implemented")
    if state_block_table is None:
        raise ValueError("ring mode needs state_block_table")

    dev = x.device
    tnd = cu_seqlens is not None
    if tnd:
        B = int(cu_seqlens.numel()) - 1
        S = 0
    else:
        B, S, _ = x.shape
    T = int(x.reshape(-1, x.shape[-1]).shape[0])

    kn = int(wkv.shape[0])                 # 2*coff*D
    assert kn % (2 * coff) == 0, (kn, coff)
    two_d = kn // coff                     # active window width (2D)
    d_c = two_d // 2                       # D
    one = kn // 2                          # scope of one [kv | score] copy
    block_size = int(state.shape[1])
    w_half = 2 * one                       # width of the kv (or score) part
    assert state.shape[-1] == 2 * w_half, (state.shape, w_half)
    assert kn <= w_half, "wkv must fit in one [kv|score] copy"

    if start_pos is None:
        start_pos = torch.zeros(B, dtype=torch.int32, device=dev)

    # ---- projections: fp32 accumulate (state is fp32) ----
    flat = x.reshape(T, -1)
    kv_full = F.linear(flat, wkv.to(flat.dtype)).float()      # [T, 2*coff*D]
    gate_full = F.linear(flat, wgate.to(flat.dtype)).float()  # [T, 2*coff*D]

    # Previous token's first D of the active kv / score half (token stream).
    # token t uses token t-1's active-kv[0:D] and (ape-shifted) active-score[0:D].
    prev_k = torch.zeros(T, d_c, device=dev)
    prev_k[1:] = kv_full[:-1, kn - two_d : kn - two_d + d_c]
    prev_s = torch.full((T, d_c), float("-inf"), device=dev)
    if ape is not None:
        ape_v = ape.float()
    else:
        ape_v = torch.zeros(ratio, two_d, device=dev)
    sc_own = active(gate_full, two_d)
    blk_of_tok = torch.arange(T, device=dev) // ratio
    ape_of_tok = ape_v[blk_of_tok % ratio]
    prev_s[1:] = (sc_own + ape_of_tok)[:-1, :d_c]

    # ---- raw path (per token) ----
    kv_raw = None
    if want_raw:
        raw = active(kv_full, d_c)
        if norm_w is not None:
            kv_raw = rms_norm_native(raw.to(x.dtype), norm_w, norm_eps)
        else:
            kv_raw = raw.to(x.dtype)

    comps: list[torch.Tensor] = []
    gids: list[torch.Tensor] = []
    n_blocks_out = torch.zeros(B, dtype=torch.long, device=dev)
    seen_ape = torch.zeros(ratio, dtype=torch.bool, device=dev)

    for b in range(B):
        sp = int(start_pos[b])
        n = seq_used(b, S, seqused, cu_seqlens)
        base = int(cu_seqlens[b]) if tnd else b * S
        block = int(state_block_table[b])
        if n <= 0:
            continue

        seq_end = sp + n
        # Only ratio-complete blocks produce output; a trailing partial is
        # context for a later call but is never fractionally compressed.
        win_start = ((sp + ratio - 1) // ratio) * ratio
        win_end = (seq_end // ratio) * ratio
        nb = max(win_end // ratio - win_start // ratio, 0)

        # ================= (1) compute (reads history first) =================
        if nb > 0:
            span = nb * ratio
            off = win_start - sp
            g0 = base + off
            have_prev = g0 > 0
            s0 = w_half + (one - d_c)

            kv_own = active(kv_full[g0 : g0 + span], two_d).reshape(nb, ratio, two_d)
            sc_own_b = sc_own[g0 : g0 + span].reshape(nb, ratio, two_d)

            pk = prev_k[g0 : g0 + span].reshape(nb, ratio, d_c)
            ps = prev_s[g0 : g0 + span].reshape(nb, ratio, d_c)

            # Cold start (no previous token at all) / resumed request: the
            # previous first-D of the window's first block comes from the ring.
            if not have_prev:
                pass
            else:
                hp = torch.tensor([g0 - 1], dtype=torch.long, device=dev)
                rk = ring_read(state, block, hp, block_size=block_size,
                               d_start=one - d_c, d_end=one)
                rs = ring_read(state, block, hp, block_size=block_size,
                               d_start=s0, d_end=s0 + d_c)
                pk[0, 0] = rk.reshape(d_c)
                ps[0, 0] = rs.reshape(d_c)

            # [prev(D) | own(2D)] per token, softmax over the 2R rows.
            v = torch.cat([pk, kv_own], dim=2)
            s = torch.cat([ps, sc_own_b], dim=2)
            w_pool = s.softmax(dim=1)
            comp = (v * w_pool).sum(dim=1).to(x.dtype)     # [nb, D+2D]
            comp = active(comp, d_c)
            if norm_w is not None:
                comp = rms_norm_native(comp, norm_w, norm_eps)

            first = win_start // ratio
            ids = torch.arange(first, first + nb, device=dev)
            comps.append(comp)
            gids.append(ids)
            seen_ape[ids % ratio] = True
            n_blocks_out[b] = nb

            # ================= (2) WRITE comp cache at slot =================
            if comp_cache is not None and slot is not None:
                valid = slot[b] >= 0
                if valid.any():
                    srow = slot[b][valid].to(torch.long)
                    payload = comp[valid]
                    if quant_mode == 1:
                        payload = mx_quant_rows(payload, mx_block)
                    assert payload.shape[-1] == comp_cache.shape[-1], (
                        payload.shape, comp_cache.shape,
                    )
                    comp_cache[srow // page_size, srow % page_size, 0] = payload

        # ================= (3) WRITE state ring (after reading) =============
        save_start = max(sp, seq_end - block_size)
        if save_start < seq_end:
            w_pos = torch.arange(save_start, seq_end, dtype=torch.long, device=dev)
            lo, hi = save_start - sp, seq_end - sp
            # Row = [ kv(coff*2D) | score(coff*2D) ] (pre-ape score).
            row = torch.cat(
                [kv_full[base + lo : base + hi], gate_full[base + lo : base + hi]],
                dim=-1,
            )
            ring_write(state, block, w_pos, row, block_size=block_size)

    # ================= (4) raw ring refresh =================
    if want_raw and kv_ring is not None and kv_raw is not None:
        _refresh_raw_ring(
            kv_raw, kv_ring, ratio, start_pos, cu_seqlens, seqused, S,
            quant_mode=quant_mode, mx_block=mx_block,
        )

    kv_comp = torch.cat(comps, dim=0) if comps else x.new_zeros((0, d_c))
    gid = torch.cat(gids, dim=0) if gids else torch.zeros(0, dtype=torch.long)
    return kv_comp, kv_raw, (n_blocks_out, gid, seen_ape)


def _refresh_raw_ring(
    kv_raw, kv_ring, ratio, start_pos, cu_seqlens, seqused, S,
    *, quant_mode, mx_block,
):
    """Persist the last ``2R-1`` normalised raw rows per request."""
    tnd = cu_seqlens is not None
    width = 2 * ratio - 1
    for b in range(kv_ring.shape[0]):
        n = seq_used(b, S, seqused, cu_seqlens)
        if n <= 0:
            continue
        base = int(cu_seqlens[b]) if tnd else b * S
        count = min(n, width)
        tail = kv_raw[base + n - count : base + n]
        if quant_mode == 1:
            tail = mx_quant_rows(tail, mx_block)
        kv_ring[b, width - count : width] = tail


# ---------------------------------------------------------------------------
# independent reference (batch form, fresh ring, no cache)
# ---------------------------------------------------------------------------

def compress_reference(
    x: torch.Tensor,            # [B, S, H] or TND [T, H]
    cu_seqlens: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
    ratio: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Per-sequence ``(cmp_kv [M_b, D], kv_raw [T, D])`` for a fresh ring.

    Straightforward re-derivation (no cache): builds the full per-token
    ``[prev_D | own_2D]`` windows and pools them per ratio block.
    """
    d_c = int(norm_w.shape[0])
    two_d = 2 * d_c
    kn = int(wkv.shape[0])
    flat = x.reshape(-1, x.shape[-1])
    T = int(flat.shape[0])
    kv_full = F.linear(flat, wkv).float()
    gate_full = F.linear(flat, wgate).float()
    sc_own = active(gate_full, two_d)
    kv_raw = rms_norm_native(active(kv_full, d_c), norm_w, norm_eps).to(x.dtype)

    blk_of_tok = torch.arange(T) // ratio
    sc_own = sc_own + ape.float()[blk_of_tok % ratio]
    prev_k = torch.zeros(T, d_c)
    prev_k[1:] = active(kv_full, two_d)[:-1, :d_c]
    prev_s = torch.full((T, d_c), float("-inf"))
    prev_s[1:] = sc_own[:-1, :d_c]

    cu = cu_seqlens.to(torch.long).tolist()
    outs = []
    seen = [False] * ratio
    for b in range(len(cu) - 1):
        s0, s1 = cu[b], cu[b + 1]
        nb = (s1 - s0) // ratio
        if nb == 0:
            outs.append(flat.new_zeros((0, d_c)))
            continue
        cutoff = s0 + nb * ratio
        first = s0 // ratio
        v = torch.cat([prev_k[s0:cutoff], active(kv_full[s0:cutoff], two_d)], -1)
        s = torch.cat([prev_s[s0:cutoff], sc_own[s0:cutoff]], -1)
        v = v.view(nb, ratio, d_c + two_d)
        s = s.view(nb, ratio, d_c + two_d)
        comp = (v * s.softmax(dim=1)).sum(dim=1).to(x.dtype)
        comp = active(comp, d_c)
        outs.append(rms_norm_native(comp, norm_w, norm_eps))
        for k in range(first, first + nb):
            seen[k % ratio] = True
    assert all(seen), f"reference saw an absent previous half: {seen}"
    return outs, kv_raw


# ---------------------------------------------------------------------------
# verification helpers
# ---------------------------------------------------------------------------

def _make_weights(hidden, d_c, ratio, seed, coff=2):
    g = torch.Generator().manual_seed(seed)
    wkv = (torch.randn(coff * 2 * d_c, hidden, generator=g) * 0.1).to(torch.bfloat16)
    wgate = (torch.randn(coff * 2 * d_c, hidden, generator=g) * 0.1).to(torch.bfloat16)
    ape = torch.randn(ratio, 2 * d_c, generator=g, dtype=torch.float32) * 0.1
    norm_w = torch.ones(d_c)
    return wkv, wgate, ape, norm_w


def _run_op(x, wkv, wgate, ape, norm_w, eps, state, ratio, *, start=None,
            **kw):
    """Single-request convenience wrapper around ``compress_native_v2``."""
    T = int(x.reshape(-1, x.shape[-1]).shape[0])
    return compress_native_v2(
        x, wkv, wgate, state, ratio,
        ape=ape,
        state_block_table=torch.tensor([0], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32),
        start_pos=torch.tensor([0 if start is None else start],
                               dtype=torch.int32),
        coff=2, cache_mode=2, norm_w=norm_w, norm_eps=eps, **kw,
    )


def verify_cmp_kv(hidden, d_c, ratio, eps, seq_lens, seed=0):
    """cmp_kv / kv_raw against an independent reference (fresh rings)."""
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, seed)
    g = torch.Generator().manual_seed(seed + 1)
    T = sum(seq_lens)
    x = (torch.randn(T, hidden, generator=g) * 0.1).to(torch.bfloat16)
    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor(seq_lens), 0)

    refs, ref_raw = compress_reference(
        x, cu, wkv, wgate, ape, norm_w, eps, ratio
    )
    ref_comp = torch.cat(refs, dim=0)

    state = torch.zeros(len(seq_lens), 128, 8 * d_c, dtype=torch.float32)
    got, kv_raw, meta = compress_native_v2(
        x, wkv, wgate, state, ratio, ape=ape,
        state_block_table=torch.arange(len(seq_lens), dtype=torch.int32),
        cu_seqlens=cu,
        start_pos=torch.zeros(len(seq_lens), dtype=torch.int32),
        coff=2, cache_mode=2,
        want_raw=True, norm_w=norm_w, norm_eps=eps,
    )
    assert got.shape == ref_comp.shape, (got.shape, ref_comp.shape)
    d = (got.float() - ref_comp.float()).abs().max().item()
    dr = (kv_raw.float() - ref_raw.float()).abs().max().item()
    print(f"  cmp_kv  shape={tuple(got.shape)} max_abs_diff={d:.3e}")
    print(f"  kv_raw  shape={tuple(kv_raw.shape)} max_abs_diff={dr:.3e}")
    return got, ref_comp, kv_raw, ref_raw


def verify_state_ring(seq_len=5, block_size=8, ratio=2, d_c=32, hidden=128,
                      eps=1e-6):
    """Exactly the trailing window is rewritten, as pre-ape [kv|gate] rows."""
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 7)
    g = torch.Generator().manual_seed(11)
    x = (torch.randn(seq_len, hidden, generator=g) * 0.1).to(torch.bfloat16)

    sentinel = 17.0
    state = torch.full((1, block_size, 8 * d_c), sentinel, dtype=torch.float32)
    before = state.clone()
    _run_op(x, wkv, wgate, ape, norm_w, eps, state, ratio)

    written = (state[0] != sentinel).any(dim=-1)
    expect_rows = min(seq_len, block_size)
    print(f"  ring    written_rows={int(written.sum())} expected={expect_rows}")
    assert int(written.sum()) == expect_rows, "wrong rows rewritten"
    assert written[:expect_rows].all(), "trailing window not covered"
    if seq_len < block_size:
        assert torch.equal(state[0, seq_len:], before[0, seq_len:]), \
            "rows past the window were touched"

    kv = F.linear(x, wkv).float()
    gate = F.linear(x, wgate).float()
    d = (state[0, :expect_rows] - torch.cat([kv, gate], -1)).abs().max().item()
    print(f"  ring    row_max_abs_diff={d:.3e} (pre-ape [kv|gate])")
    assert d < 1e-5
    return True


def verify_wrap_read_before_write(ratio=2, d_c=32, hidden=128, eps=1e-6):
    """Chunked continuation across a ring wrap == one full-length call."""
    block_size = 8
    step = 12           # > block_size, so the next chunk overwrites history
    seq_len = step + 4
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 13)
    g = torch.Generator().manual_seed(17)
    x = (torch.randn(seq_len, hidden, generator=g) * 0.1).to(torch.bfloat16)

    st1 = torch.zeros((1, block_size, 8 * d_c), dtype=torch.float32)
    one, _, _ = _run_op(x, wkv, wgate, ape, norm_w, eps, st1, ratio)

    st2 = torch.zeros((1, block_size, 8 * d_c), dtype=torch.float32)
    parts = []
    for lo, hi in ((0, step), (step, seq_len)):
        out, _, _ = _run_op(x[lo:hi], wkv, wgate, ape, norm_w, eps, st2, ratio,
                            start=lo)
        parts.append(out)
    two = torch.cat(parts, dim=0)

    d = (two.float() - one.float()).abs().max().item()
    print(f"  wrap    rows={one.shape[0]}vs{two.shape[0]} max_abs_diff={d:.3e}")
    assert two.shape == one.shape, (two.shape, one.shape)
    assert d < 1e-4, f"read-before-write violated across wrap: {d}"
    return True


def verify_prefix_continuation(ratio=2, d_c=32, hidden=128, eps=1e-6):
    """A request resumed mid-block pulls its first D from the ring."""
    block_size, step, n = 16, 11, 5     # step % ratio == 1
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 29)
    g = torch.Generator().manual_seed(31)
    all_x = (torch.randn(step + n, hidden, generator=g) * 0.1).to(torch.bfloat16)

    # Ground truth: one call over the whole sequence.
    st_ref = torch.zeros((1, block_size, 8 * d_c), dtype=torch.float32)
    full, _, _ = _run_op(all_x, wkv, wgate, ape, norm_w, eps, st_ref, ratio)

    # Two calls; the second resumes at `step` (not a ratio boundary).  The
    # full-length call compresses tokens step..(step+n) as blocks 5/6 alone;
    # the resumed call also needs the block-4 prefix that lies in `all_x`.
    st2 = torch.zeros((1, block_size, 8 * d_c), dtype=torch.float32)
    a, _, _ = _run_op(all_x[:step], wkv, wgate, ape, norm_w, eps, st2, ratio)
    warm_in = st2.clone()
    b, _, meta = _run_op(all_x[step:], wkv, wgate, ape, norm_w, eps, st2, ratio,
                         start=step)
    b = b.clone()
    got = torch.cat([a, b], dim=0)
    print(f"  prefix  start={step} n={n} blocks={int(meta[0][0])} "
          f"total_rows={got.shape[0]} vs {full.shape[0]}")
    # Compare the blocks the resumed call produced (ids >= step//ratio).
    gid = meta[1]
    d = (b.float() - full[gid].float()).abs().max().item()
    print(f"  prefix  resumed-vs-full max_abs_diff={d:.3e} ids={gid.tolist()}")
    assert d < 1e-4, d

    # And a cold ring at the same start must differ (history really is used).
    # Replay the warm call from its pre-call ring with the row it read zeroed:
    # the state row is written *after* the pool consumes it, so that row must
    # not move the result -- the history half really is pulled from the ring.
    cold_in = warm_in.clone()
    cold_in[0, 5] = 0.0
    cold, _, _ = _run_op(all_x[step:], wkv, wgate, ape, norm_w, eps, cold_in,
                         ratio, start=step)
    diff = (b[0].float() - cold[0].float()).abs().max().item()
    print(f"  prefix  warmed-vs-cold first-block max_abs_diff={diff:.3e}")
    assert diff > 1e-5, "history read did not affect the result"
    return True


def verify_slot_store(ratio=2, d_c=32, hidden=128, eps=1e-6, page_size=4,
                      quant_mode=0):
    """comp_cache rows land exactly at the requested (scrambled) slots."""
    seq_len = 12
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 19)
    g = torch.Generator().manual_seed(23)
    x = (torch.randn(seq_len, hidden, generator=g) * 0.1).to(torch.bfloat16)

    n_blk = seq_len // ratio
    slots = torch.arange(n_blk - 1, -1, -1, dtype=torch.int32) * 3 + 7
    n_slots = int(slots.max()) + page_size
    row_w = mx_row_width(d_c, 32) if quant_mode else d_c
    dtype = torch.uint8 if quant_mode else torch.bfloat16
    cache = torch.zeros(
        (n_slots // page_size + 1, page_size, 1, row_w), dtype=dtype
    )
    before = cache.clone()

    st = torch.zeros((1, 128, 8 * d_c), dtype=torch.float32)
    comp, _, _ = _run_op(x, wkv, wgate, ape, norm_w, eps, st, ratio,
                         comp_cache=cache, page_size=page_size,
                         slot=slots.view(1, -1), quant_mode=quant_mode)

    errors = []
    for j in range(n_blk):
        s = int(slots[j])
        got = cache[s // page_size, s % page_size, 0]
        if quant_mode:
            got = mx_dequant_rows(got, d_c, 32)
        errors.append((got.float() - comp[j].float()).abs().max().item())

    touched = torch.zeros(cache.shape[:2], dtype=torch.bool)
    for j in range(n_blk):
        s = int(slots[j])
        touched[s // page_size, s % page_size] = True
    clean = not (cache[~touched] != before[~touched]).any().item()
    worst = max(errors)
    print(f"  slots   n={n_blk} page_size={page_size} quant={quant_mode} "
          f"max_abs_err={worst:.3e} untouched_clean={clean}")
    assert worst < (0.15 if quant_mode else 1e-4), worst
    assert clean
    return True


def verify_quant_roundtrip(d_c=512, seed=0):
    """quant_mode=1 row width / MXFP8 round-trip error bound."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(4, d_c, generator=g).to(torch.bfloat16)
    packed = mx_quant_rows(rows, 32)
    assert packed.dtype == torch.uint8
    assert packed.shape[-1] == mx_row_width(d_c, 32) == d_c + d_c // 32
    back = mx_dequant_rows(packed, d_c, 32)
    rel = ((back.float() - rows.float()).abs()
           / rows.float().abs().clamp_min(1e-6))
    print(f"  quant   row_width={packed.shape[-1]} "
          f"(D={d_c}: {d_c}+{d_c // 32}) max_rel_err={rel.max():.4f}")
    assert rel.max() < 0.15, rel.max()
    return True


def verify_ape_cycle(ratio=4, d_c=16, hidden=64, eps=1e-6):
    """ape cycles with the global block id: R blocks cover all ape rows."""
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 47)
    g = torch.Generator().manual_seed(53)
    x = (torch.randn(ratio, hidden, generator=g) * 0.1).to(torch.bfloat16)
    st = torch.zeros((1, 16, 8 * d_c), dtype=torch.float32)
    _, _, meta = _run_op(x, wkv, wgate, ape, norm_w, eps, st, ratio)
    seen, gid = meta[2], meta[1]
    print(f"  ape     blocks={ratio} ids={gid.tolist()} seen={seen.tolist()}")
    assert bool(seen.all()) and gid.tolist() == list(range(ratio))
    return True


def verify_full_shapes(hidden=7196, d_c=512, ratio=4, eps=1e-6,
                       block_size=128, n=520):
    """Production-shape smoke: H=7196, D=512, R=4, ring block 128."""
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 41)
    g = torch.Generator().manual_seed(43)
    x = (torch.randn(n, hidden, generator=g) * 0.1).to(torch.bfloat16)
    state = torch.zeros((1, block_size, 8 * d_c), dtype=torch.float32)

    refs, ref_raw = compress_reference(
        x, torch.tensor([0, n], dtype=torch.int32),
        wkv, wgate, ape, norm_w, eps, ratio,
    )
    got, kv_raw, _ = _run_op(x, wkv, wgate, ape, norm_w, eps, state, ratio,
                             want_raw=True)
    ref_comp = torch.cat(refs, 0)
    d = (got.float() - ref_comp.float()).abs().max().item()
    dr = (kv_raw.float() - ref_raw.float()).abs().max().item()
    rows = int((state[0].abs().sum(-1) > 0).sum())
    print(f"  full    H={hidden} D={d_c} R={ratio} n={n} comp_rows={got.shape[0]}"
          f" ring_rows={rows} cmp_diff={d:.3e} raw_diff={dr:.3e}")
    assert got.shape[0] == n // ratio
    assert rows == min(n, block_size)
    assert d < 1e-2 and dr < 1e-2, (d, dr)
    return True


def _load_repo_ref():
    for base in (
        _HERE,
        r"E:\ascend-compute\glm-x\glm-kernel-ref_20261202\csa_ratio2_overlap",
    ):
        if os.path.isdir(base) and base not in sys.path:
            sys.path.insert(0, base)
    try:
        from csa_ratio2_overlap_multi_latent_attention_ref import (  # noqa: F401
            CSAOverlapCompressorRef,
            CSARatio2OverlapRefConfig,
        )
        return CSAOverlapCompressorRef, CSARatio2OverlapRefConfig
    except Exception:
        return None, None


def verify_repo_ref(hidden, d_c, ratio, eps):
    """Cross-check against the production-shaped repo reference module."""
    cls, cfg_cls = _load_repo_ref()
    if cls is None:
        print("  repo    reference not importable; skipped")
        return None
    wkv, wgate, ape, norm_w = _make_weights(hidden, d_c, ratio, 0)
    cfg = cfg_cls(hidden_size=hidden, head_dim=d_c, compress_ratio=ratio,
                  rope_head_dim=0, use_rope=False, norm_eps=eps)
    m = cls(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
        m.wkv.weight.copy_(wkv)
        m.wgate.weight.copy_(wgate)
        m.ape.data.copy_(ape.float())
        m.norm.weight.data.copy_(norm_w.float())
    g = torch.Generator().manual_seed(1)
    n = 2 * ratio
    x = (torch.randn(1, n, hidden, generator=g) * 0.1).to(torch.bfloat16)
    with torch.no_grad():
        refm = m(x, freqs_cis=None).squeeze(0)
    st = torch.zeros((1, 16, 8 * d_c), dtype=torch.float32)
    got, _, _ = _run_op(x.reshape(-1, hidden), wkv, wgate, ape, norm_w, eps,
                        st, ratio)
    d = (got.float() - refm.float()).abs().max().item()
    print(f"  repo    shape={tuple(got.shape)} vs {tuple(refm.shape)} "
          f"max_abs_diff={d:.3e}")
    return got, refm, d


def main() -> None:
    torch.manual_seed(0)
    print("=== compress torch_native (compressor_v2 ring contract) ===")
    hidden, d_c, ratio, eps = 128, 32, 2, 1e-6
    print(f"config: H={hidden} D={d_c} R={ratio} coff=2")

    print("\n[1] cmp_kv / kv_raw vs independent reference (multi-sequence TND)")
    got, ref, kv_raw, ref_raw = verify_cmp_kv(hidden, d_c, ratio, eps,
                                              [12, 10, 7])
    torch.testing.assert_close(got.float(), ref.float(), rtol=0.015, atol=0.004)
    torch.testing.assert_close(kv_raw.float(), ref_raw.float(),
                               rtol=0.015, atol=0.004)
    print("    PASS")

    print("\n[2] state_cache ring: write set / untouched rows / row content")
    verify_state_ring()
    print("    PASS")

    print("\n[3] state_cache ring: chunked continuation across a wrap")
    verify_wrap_read_before_write()
    print("    PASS")

    print("\n[4] state_cache ring: mid-block (cached prefix) continuation")
    verify_prefix_continuation()
    print("    PASS")

    print("\n[5] comp_cache slot store (bf16)")
    verify_slot_store(quant_mode=0)
    print("    PASS")

    print("\n[6] comp_cache slot store (mxfp8 quant_mode=1)")
    verify_slot_store(quant_mode=1)
    print("    PASS")

    print("\n[7] quant_mode=1 packed row width / round-trip")
    verify_quant_roundtrip()
    print("    PASS")

    print("\n[8] ape cycles over global block ids")
    verify_ape_cycle()
    print("    PASS")

    print("\n[9] production shapes H=7196 D=512 R=4")
    verify_full_shapes()
    print("    PASS")

    print("\n[10] cross-check vs repo CSAOverlapCompressorRef")
    res = verify_repo_ref(hidden, d_c, ratio, eps)
    if res is not None:
        g5, r5, d5 = res
        torch.testing.assert_close(g5.float(), r5.float(),
                                   rtol=0.015, atol=0.004)
        print("    PASS")

    print("\nPASS")


if __name__ == "__main__":
    main()
