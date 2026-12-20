"""Stage graph inputs for owner-local GLM NEXTN proposal and teacher batches."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.csa import glm_csa_graph_ops


@triton.jit
def _stage(src, dst, i, n, limit, pad):
    value = tl.load(src + i, i < n, other=pad)
    tl.store(dst + i, value, i < limit)


@triton.jit(do_not_specialize=["raw", "bs", "mrope_stride"])
def _prepare_nextn_replay(
    Seq,
    SeqOut,
    Req,
    ReqOut,
    Pos,
    PosOut,
    KV,
    KVOut,
    Hidden,
    HiddenOut,
    TopP,
    TopPOut,
    TopIdx,
    TopIdxOut,
    Tokens,
    TokensOut,
    Ext,
    ExtOut,
    Correct,
    CorrectOut,
    Accept,
    AcceptOut,
    Select,
    SelectOut,
    Track,
    TrackOut,
    Global,
    Logprob,
    MRope,
    MRopeOut,
    mrope_stride,
    raw,
    bs,
    fill,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    H: tl.constexpr,
    DP: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # The stock replay resets the whole allocation on padding, except for
    # teacher tokens, hidden states and selection indices (current bucket only).
    pid = tl.program_id(0)
    limit = tl.where(bs == raw, bs, CAP)
    if pid == 0:
        i = tl.arange(0, BLOCK)
        _stage(Seq, SeqOut, i, raw, limit, fill)
        _stage(Req, ReqOut, i, raw, limit, 0)
    elif pid == 1:
        i = tl.arange(0, BLOCK)
        _stage(Pos, PosOut, i, raw * WIDTH, limit * WIDTH, 0)
        _stage(KV, KVOut, i, raw * KV_WIDTH, limit * KV_WIDTH, 0)
    elif pid == 2:
        i = tl.arange(0, BLOCK)
        if TokensOut is None:
            _stage(TopP, TopPOut, i, raw, limit, 0.0)
            _stage(TopIdx, TopIdxOut, i, raw, limit, 0)
        else:
            _stage(Tokens, TokensOut, i, raw * WIDTH, bs * WIDTH, 0)
            # Dummy requests read an isolated zero row of their own.
            row = tl.load(Select + i, i < raw, other=0)
            tl.store(SelectOut + i, tl.where(i < raw, row, i * WIDTH), i < bs)
    elif pid == 3:
        i = tl.arange(0, BLOCK)
        if TokensOut is not None:
            _stage(Correct, CorrectOut, i, raw, limit, 0)
            _stage(Accept, AcceptOut, i, raw, limit, 0)
            if Ext is None:
                tl.store(ExtOut + i, WIDTH, i < limit)
            else:
                _stage(Ext, ExtOut, i, raw, limit, WIDTH)
            if TrackOut is not None:
                if Track is None:
                    tl.store(TrackOut + i, 0, i < bs)
                else:
                    _stage(Track, TrackOut, i, raw, bs, 0)
        if DP:
            tl.store(Global + i, bs * WIDTH, i < DP)
            tl.store(Logprob + i, bs, i < DP)
    elif pid == 4:
        if MRopeOut is not None:
            i = tl.arange(0, BLOCK)
            for axis in tl.static_range(3):
                dst = MRopeOut + axis * CAP * WIDTH
                if MRope is None:
                    tl.store(dst + i, 0, i < CAP * WIDTH)
                else:
                    src = MRope + axis * mrope_stride
                    _stage(src, dst, i, raw * WIDTH, limit * WIDTH, 0)
    else:
        j = (pid - 5) * TILE + tl.arange(0, TILE)
        if TokensOut is not None:
            limit = bs
        _stage(Hidden, HiddenOut, j, raw * WIDTH * H, limit * WIDTH * H, 0.0)


def prepare_replay(runner, batch, bs, *, select_index=None):
    """Copy and pad a fixed-width CSA bucket in one launch, or decline untouched."""
    if not glm_csa_graph_ops.enabled("FUSE_DRAFT_META"):
        return False
    b, spec = runner.buffers, batch.spec_info
    raw, cap = batch.batch_size, runner.max_bs
    teacher = select_index is not None
    width = runner.captured_req_width
    kv_width = width if teacher else runner.speculative_num_steps
    # Preserve the generic handling of token oracles,
    # multi-branch trees, and rejection sampling's full-vocabulary state.
    if (
        not 0 <= raw <= bs <= cap
        or b.hidden_states is None
        or b.hidden_states.ndim != 2
        or (teacher and batch.input_ids.numel() != raw * width)
        or (
            not teacher
            and (
                width != 1
                or b.rids_int is not None
                or b.bootstrap_room_ids_int is not None
                or b.draft_probs is not None
                or b.dsa_seed_topk is not None
            )
        )
    ):
        return False
    global_tokens = logprob = None
    dp = 0
    if runner.require_gathered_buffer:
        global_tokens = b.global_num_tokens_gpu
        logprob = b.global_num_tokens_for_logprob_gpu
        dp = global_tokens.numel()
    block = triton.next_power_of_2(max(cap * width, cap * kv_width, dp, 16))
    h = b.hidden_states.shape[1]
    if block > 2048 or cap * width * h >= 2**31:
        return False

    device = b.seq_lens.device
    mrope = mrope_out = None
    if runner.model_runner.model_config.model_is_mrope:
        mrope_out = b.mrope_positions
        mrope = batch.mrope_positions if raw else None
        if mrope is not None and (
            mrope.shape != (3, raw * width)
            or mrope.device != device
            or mrope.stride(1) != 1
            or torch._C._overlaps(mrope, mrope_out)
        ):
            return False

    # Ascend graph input allocations are private to the runner. In-place
    # top-1 and hidden aliases use the same element offset on read and write.
    pairs = [
        (batch.seq_lens, b.seq_lens, 1),
        (batch.req_pool_indices, b.req_pool_indices, 1),
        (batch.positions, b.positions, width),
        (batch.out_cache_loc, b.out_cache_loc, kv_width),
        (spec.hidden_states, b.hidden_states, width * h),
    ]
    if teacher:
        pairs.extend(
            [
                (None, None, 1),  # no top-1 probabilities or ids on teacher replay
                (None, None, 1),
                (batch.input_ids, b.input_ids, width),
                (batch.extend_seq_lens, b.extend_seq_lens, 1),
                (spec.num_correct_drafts, b.num_correct_drafts, 1),
                (spec.num_accept_tokens, b.num_accept_tokens, 1),
                (select_index, b.select_index, 1),
                (batch.mamba_track_indices, b.mamba_track_indices, 1),
            ]
        )
    else:
        pairs.extend([(spec.topk_p, b.topk_p, 1), (spec.topk_index, b.topk_index, 1)])
        pairs.extend([(None, None, 1)] * 6)

    pointers = []
    for src, dst, stride in pairs:
        if dst is None:
            pointers.extend((None, None))
            continue
        if dst.numel() != cap * stride or not dst.is_contiguous():
            return False
        # Idle EP ranks must not pass pointers to zero-size allocations.
        if not raw:
            src = dst
        if src is None:
            if not teacher or (
                dst is not b.extend_seq_lens and dst is not b.mamba_track_indices
            ):
                return False
        elif (
            src.device != device
            or not src.is_contiguous()
            or (raw and src.numel() != raw * stride)
            or (torch._C._overlaps(src, dst) and src.data_ptr() != dst.data_ptr())
        ):
            return False
        pointers.extend((src, dst))

    tile = 8192
    rows = bs if teacher or raw == bs else cap
    # The teacher already populated the proposal's private hidden rows.
    # A padded replay still needs the zero tail, including on an idle rank.
    if (
        not teacher
        and raw == bs
        and spec.hidden_states.data_ptr() == b.hidden_states.data_ptr()
    ):
        rows = 0
    _prepare_nextn_replay[(5 + triton.cdiv(rows * width * h, tile),)](
        *pointers,
        global_tokens,
        logprob,
        mrope,
        mrope_out,
        mrope.stride(0) if mrope is not None else 0,
        raw,
        bs,
        runner.seq_len_fill_value,
        cap,
        width,
        kv_width,
        h,
        dp,
        block,
        tile,
    )
    return True
