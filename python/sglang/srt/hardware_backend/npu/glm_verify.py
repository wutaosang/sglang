"""Local GLM NEXTN sampling after a fixed-width Ascend verify graph.

The target already owns the padded input ids, prefix lengths and logits. Capture
their local greedy reduction once at startup. KDA collectives and ring commits
remain in the common worker path, including for idle or non-greedy peers.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _greedy_chain(
    Target,
    Candidates,
    Seq,
    Predict,
    Accepted,
    Index,
    NewSeq,
    Bonus,
    Last,
    Correct,
    Select,
    Ids,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    token = row * WIDTH + col
    active = col < WIDTH
    target = tl.load(Target + token, active, other=0)
    nxt = tl.load(Candidates + token + 1, col + 1 < WIDTH, other=0)
    # The first mismatch emits the target's bonus token. Even an entirely
    # matched chain contributes exactly one bonus in its final column.
    match = (col + 1 < WIDTH) & (target == nxt)
    last = tl.min(tl.where(match, WIDTH, col), axis=0)
    keep = col <= last
    pred = tl.where(keep, target, 0)
    tl.store(Predict + token, pred, active)
    tl.store(Ids + token, pred, active)
    tl.store(Index + token, tl.where(keep, token, -1), active)
    tl.store(Accepted + row, last + 1)
    tl.store(NewSeq + row, tl.load(Seq + row) + last + 1)
    tl.store(Bonus + row, tl.load(Target + row * WIDTH + last))
    tl.store(Last + row, last)
    tl.store(Correct + row, last)
    tl.store(Select + row, row * WIDTH + last)


def _storage(seq, width):
    # A single D2D clone fences the returned results against later replays.
    # Keep the beginning of every field aligned even for a one-request graph.
    pitch = triton.cdiv(seq.numel(), 8) * 8
    return seq.new_empty((3 * width + 6, pitch), dtype=torch.int64)


def _views(storage, bs, width, seq_dtype):
    def field(i, count, dtype=torch.int32):
        return storage[i:].view(dtype).flatten()[:count]

    n = bs * width
    start = 2 * width
    return (
        field(0, n),
        field(start, bs),
        field(width, n).view(bs, width),
        field(start + 1, bs, seq_dtype),
        field(start + 2, bs),
        field(start + 3, bs, torch.int64),
        field(start + 4, bs),
        field(start + 5, bs, torch.int64),
        field(start + 6, n, torch.int64),
    )


def _accept(target, ids, seq, width, storage):
    _greedy_chain[(seq.numel(),)](
        target, ids, seq, *_views(storage, seq.numel(), width, seq.dtype), width, 32
    )


class GreedyVerify:
    def __init__(self, graph, storage, logits, seq, ids, width):
        self.graph = graph
        self.storage = storage
        self.logits = logits
        self.seq = seq
        self.ids = ids
        self.width = width

    @classmethod
    def capture(cls, runner, key, output, stream):
        from sglang.kernels.ops.attention.csa.glm_csa_graph_ops import enabled
        from sglang.kernels.ops.sampling import argmax
        from sglang.srt.runtime_context import get_spec

        spec = get_spec()
        width = runner.captured_req_width
        logits = getattr(output, "next_token_logits", None)
        if (
            stream is None
            or not enabled("FUSE_DRAFT_META")
            or spec.speculative_eagle_topk != 1
            or spec.speculative_use_rejection_sampling
            or runner.ragged_verify_mode
            or not 1 < width <= 16
            or width != runner.speculative_num_steps + 1
            or logits is None
            or output.next_token_logits_vocab_shard is not None
            or logits.ndim != 2
            or logits.shape[0] != key.size * width
            or logits.device.type != "npu"
        ):
            return None

        registry = runner.buffer_registry
        ids, seq = (
            registry.get_slot(name).slice_for(key.size, key.size * width)
            for name in ("input_ids", "seq_lens")
        )
        if any(
            t.shape != (n,)
            or not t.is_contiguous()
            or t.dtype not in (torch.int32, torch.int64)
            or t.device != logits.device
            for t, n in ((ids, key.size * width), (seq, key.size))
        ):
            return None

        graph = torch.npu.NPUGraph()
        with torch.npu.stream(stream):
            storage = _storage(seq, width)

            def run():
                _accept(argmax(logits), ids, seq, width, storage)

            run()
            stream.synchronize()
            with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
                run()
        return cls(graph, storage, logits, seq, ids, width)

    def replay(self, batch, tree, logits):
        bs = batch.seq_lens.numel()
        if (
            not 0 < bs <= self.seq.numel()
            or tree.draft_token_num != self.width
            or tree.max_tree_depth != self.width
            or logits is None
            or logits.shape != (bs * self.width, self.logits.shape[1])
            or logits.data_ptr() != self.logits.data_ptr()
            or logits.stride() != self.logits.stride()
            or logits.dtype != self.logits.dtype
            or batch.seq_lens.dtype != self.seq.dtype
        ):
            return None
        self.graph.replay()
        pred, lens, index, new_seq, bonus, last, correct, select, ids = _views(
            self.storage.clone(), bs, self.width, self.seq.dtype
        )
        return pred, lens, index, new_seq, bonus, (last, None), (correct, select, ids)


def replay_greedy(runner, batch, tree, logits, info):
    from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

    if (
        not getattr(tree, "direct_chain", False)
        or tree.topk != 1
        or tree.draft_probs is not None
        or SIMULATE_ACC_LEN > 0
        or batch.forward_mode.is_idle()
        or batch.mamba_track_indices is not None
        or batch.hisparse_coordinator is not None
        or not info.facts.all_greedy
        or info.facts.edits_logits
        or getattr(info, "verify_greedy_ids", None) is not None
    ):
        return None
    graphs = getattr(getattr(runner, "backend", None), "glm_verify_graphs", None)
    slot = graphs.get(runner._replay_graph_key) if graphs else None
    return slot.replay(batch, tree, logits) if slot is not None else None
