"""Fixed-width GLM NEXTN teacher inputs, prepared before the plan stream waits."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.csa import glm_csa_graph_ops


@triton.jit
def _nextn_teacher(
    Seq,
    Accepted,
    Predict,
    Hidden,
    Correct,
    Select,
    Ids,
    Masked,
    Prefix,
    Extend,
    Post,
    Positions,
    Starts,
    Mrope,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    req = token // WIDTH
    offset = token % WIDTH
    count = tl.load(Accepted + req)
    keep = offset < count
    base = tl.load(Seq + req)
    prefix = tl.maximum(base, 0).to(tl.int32)
    position = (prefix + offset).to(tl.int64)
    tl.store(Positions + token, position)
    if Mrope is not None:
        for axis in tl.static_range(3):
            tl.store(Mrope + axis * tl.num_programs(0) + token, position)
    if offset == 0:
        tl.store(Prefix + req, prefix)
        tl.store(Extend + req, WIDTH)
        tl.store(Post + req, base + WIDTH)
        tl.store(Starts + req, token)
        if Correct is not None:
            tl.store(Correct + req, count - 1)
            tl.store(Select + req, token + count - 1)

    # Never mutate the verify outputs. Rejected rows can hold stale ids and
    # NaNs, so fill with zeros instead of multiplying by a validity mask.
    value = tl.load(Predict + token, keep, other=0)
    tl.store(Ids + token, value.to(tl.int64))
    col = tl.arange(0, BLOCK)
    addr = token * H + col
    row = tl.load(Hidden + addr, (col < H) & keep, other=0)
    tl.store(Masked + addr, row, col < H)


def prepare_teacher(seq, accepted, predict, hidden, width, prepared, with_mrope):
    """Return the masked teacher inputs and the layout read by ForwardBatch."""
    if not glm_csa_graph_ops.enabled("FUSE_DRAFT_META"):
        return None
    if prepared is not None:
        correct, select, predict = prepared
    bs = seq.numel()
    tokens = bs * width
    if (
        not tokens
        or hidden is None
        or hidden.ndim != 2
        or hidden.shape[0] != tokens
        or not 0 < hidden.shape[1] <= 8192
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or hidden.device != seq.device
        or any(
            t.shape != (n,)
            or t.device != seq.device
            or t.dtype not in (torch.int32, torch.int64)
            or not t.is_contiguous()
            for t, n in ((seq, bs), (accepted, bs), (predict, tokens))
        )
    ):
        return None
    if prepared is None:
        correct = torch.empty_like(accepted)
        select = seq.new_empty(bs, dtype=torch.int64)

    ids = seq.new_empty(tokens, dtype=torch.int64)
    masked = torch.empty_like(hidden)
    prefix = seq.new_empty(bs, dtype=torch.int32)
    extend = torch.empty_like(prefix)
    post = torch.empty_like(seq)
    positions = torch.empty_like(ids)
    starts = torch.empty_like(prefix)
    mrope = ids.new_empty(3, tokens) if with_mrope else None
    _nextn_teacher[(tokens,)](
        seq,
        accepted,
        predict,
        hidden,
        correct if prepared is None else None,
        select if prepared is None else None,
        ids,
        masked,
        prefix,
        extend,
        post,
        positions,
        starts,
        mrope,
        width,
        hidden.shape[1],
        triton.next_power_of_2(hidden.shape[1]),
    )
    layout = (prefix, extend, post, (positions, starts, mrope))
    return (correct, select, ids), masked, layout


@triton.jit
def _detach_seed(
    Top1, Hidden, Scores, Ids, Output, H: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    if tile == 0:
        tl.store(Scores + row, 1.0)
        tl.store(Ids + row, tl.load(Top1 + row))
    if Output is not None:
        col = tile * BLOCK + tl.arange(0, BLOCK)
        offset = row * H + col
        tl.store(Output + offset, tl.load(Hidden + offset, col < H, other=0), col < H)


def capture_top1(output, bs):
    """Use verify's row reduction for the teacher graph's top-1 seed."""
    from sglang.kernels.ops.sampling import argmax
    from sglang.srt.runtime_context import get_spec

    logits = output.next_token_logits
    if (
        logits is not None
        and logits.device.type == "npu"
        and logits.ndim == 2
        and logits.size(0) == bs
        and output.next_token_logits_vocab_shard is None
        and get_spec().speculative_eagle_topk == 1
        and not get_spec().speculative_use_rejection_sampling
        and glm_csa_graph_ops.enabled("FUSE_DRAFT_META")
    ):
        output.nextn_seed = (None, argmax(logits).view(bs, 1))


def detach_seed(hidden, top1, keep_hidden, *, inputs=None):
    """Publish a stable top-1 and detach the recurrent state in a single pass."""
    bs = hidden.shape[0]
    if (
        not bs
        or hidden.ndim != 2
        or not hidden.is_contiguous()
        or hidden.dtype != torch.bfloat16
        or not 0 < hidden.shape[1] <= 8192
        or top1.shape != (bs, 1)
        or top1.dtype not in (torch.int32, torch.int64)
        or top1.device != hidden.device
        or not top1.is_contiguous()
    ):
        return None
    # These three allocations are private to the proposal runner. A filter or
    # merge flushes their live rows to FutureMap before any replay can reuse them.
    if (
        inputs is not None
        and inputs.hidden_states.shape[0] >= bs
        and inputs.hidden_states.shape[1:] == hidden.shape[1:]
        and inputs.hidden_states.dtype == hidden.dtype
        and inputs.hidden_states.device == hidden.device
        and inputs.topk_index.shape[0] >= bs
        and inputs.topk_p.shape[0] >= bs
    ):
        scores = inputs.topk_p[:bs]
        ids = inputs.topk_index[:bs]
        output = inputs.hidden_states[:bs]
    else:
        scores = torch.empty_like(top1, dtype=torch.float32)
        ids = torch.empty_like(top1, dtype=torch.int64)
        output = None if keep_hidden else torch.empty_like(hidden)
    block = 2048
    tiles = 1 if output is None else triton.cdiv(hidden.shape[1], block)
    _detach_seed[(bs, tiles)](top1, hidden, scores, ids, output, hidden.shape[1], block)
    return (hidden if output is None else output), (scores, ids)
