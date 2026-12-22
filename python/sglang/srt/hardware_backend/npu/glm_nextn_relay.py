"""Scatter one NEXTN decode round's seed into the request-indexed relay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _stash_nextn(
    Indices,
    Bonus,
    Scores,
    Tokens,
    Hidden,
    BonusBuf,
    ScoreBuf,
    TokenBuf,
    HiddenBuf,
    n,
    capacity,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    slot = tl.load(Indices + row).to(tl.int64)
    # A padded batch can repeat the reserved slot. Use one writer per slot
    # so the metadata and all hidden-state tiles come from the same row.
    lane = tl.arange(0, 32)
    ids = tl.load(Indices + lane, lane < n, other=-1)
    writer = tl.max(tl.where(ids == slot, lane, -1), 0)
    if (slot >= 0) & (slot < capacity) & (writer == row):
        if block == 0:
            tl.store(BonusBuf + slot, tl.load(Bonus + row).to(tl.int64))
            tl.store(ScoreBuf + slot, tl.load(Scores + row))
            tl.store(TokenBuf + slot, tl.load(Tokens + row))
        col = block * BLOCK + tl.arange(0, BLOCK)
        val = tl.load(Hidden + row * WIDTH + col, col < WIDTH, other=0)
        tl.store(HiddenBuf + slot * WIDTH + col, val, col < WIDTH)


def can_reuse_nextn_inputs(runner):
    """Single-stage GLM decode consumes the teacher seed before the next replay."""
    from sglang.kernels.ops.attention.csa import glm_csa_graph_ops
    from sglang.srt.runtime_context import get_disagg, get_exec, get_schedule, get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec = get_spec()
    return (
        runner.pp_size == 1
        and runner.eagle_worker.speculative_algorithm == SpeculativeAlgorithm.EAGLE
        and runner.topk == 1
        and runner.speculative_num_steps > 1
        and not spec.enable_multi_layer_eagle
        and not spec.speculative_use_rejection_sampling
        and not runner.eagle_worker.seed_dsa_topk_from_draft_extend
        and runner.buffers.hidden_states is not None
        and get_disagg().disaggregation_mode == "decode"
        and get_schedule().launches_before_result
        and not get_exec().overlap.enable_two_batch_overlap
        and glm_csa_graph_ops.enabled("FUSE_DRAFT_META")
    )


def try_stash_nextn(relay, indices, payload):
    """Only the complete GLM top-1 layout. Partial stashes preserve old fields."""
    n = indices.numel()
    if (
        not 0 < n <= 32
        or indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or payload.draft_probs is not None
        or payload.dsa_topk_indices is not None
        or payload.bonus_tokens is None
        or payload.topk_p is None
        or payload.topk_index is None
        or payload.hidden_states is None
        or payload.bonus_tokens.dtype not in (torch.int32, torch.int64)
        or payload.topk_p.dtype != torch.float32
        or payload.topk_index.dtype not in (torch.int32, torch.int64)
        or payload.hidden_states.dtype != torch.bfloat16
    ):
        return False
    capacity = relay.output_tokens_buf.shape[0]
    sources = (
        payload.bonus_tokens,
        payload.topk_p,
        payload.topk_index,
        payload.hidden_states,
    )
    buffers = (
        relay.output_tokens_buf,
        relay.topk_p_buf,
        relay.topk_index_buf,
        relay.hidden_states_buf,
    )
    for src, dst, shape in zip(sources, buffers, ((), (1,), (1,), (7168,))):
        if src.shape != (n, *shape) or dst.shape != (capacity, *shape):
            return False
    from sglang.kernels.ops.attention.csa import glm_csa_graph_ops

    if not glm_csa_graph_ops.enabled("FUSE_DRAFT_META"):
        return False
    if not all(
        t.is_contiguous() and t.device == indices.device
        for t in (indices, *sources, *buffers)
    ):
        return False
    # Reject even sliced views into the relay. Workers may hand back tensors
    # owned by the preceding forward, so reordering an alias is not safe.
    writes = {t.untyped_storage().data_ptr() for t in buffers}
    if len(writes) != len(buffers) or any(
        t.untyped_storage().data_ptr() in writes for t in (indices, *sources)
    ):
        return False
    width, block = payload.hidden_states.shape[1], 2048
    _stash_nextn[(n, triton.cdiv(width, block))](
        indices, *sources, *buffers, n, capacity, WIDTH=width, BLOCK=block
    )
    return True
