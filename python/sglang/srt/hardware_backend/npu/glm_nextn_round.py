"""Device-owned NEXTN round boundaries for owner-local CSA and KDA TP."""

from contextlib import contextmanager

import triton
import triton.language as tl
from sglang.srt.distributed.kda_parallel import get_kda_batch_size
from sglang.srt.hardware_backend.npu.attention.glm_csa_window_commit import (
    commit_window,
)
from sglang.srt.hardware_backend.npu.attention.glm_csa_window_start import snapshot_plan
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.utils.log_utils import print_info_once


@triton.jit
def _proposal_window(
    Rows,
    Prefix,
    Table,
    Full,
    Draft,
    Pos,
    Global,
    Logprob,
    stride,
    capacity,
    requests,
    BS: tl.constexpr,
    WIDTH: tl.constexpr,
    DP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    b = i // WIDTH
    j = i % WIDTH
    row = tl.load(Rows + b, b < BS, 0).to(tl.int64)
    p = tl.load(Prefix + b, b < BS, 0).to(tl.int64)
    col = p + j
    valid = (row > 0) & (row < requests) & (col >= 0) & (col < capacity)
    loc = tl.load(Table + row * stride + col, valid, 0)
    tl.store(Full + i, loc, b < BS)
    tl.store(Draft + b * (WIDTH - 1) + j, loc, (b < BS) & (j < WIDTH - 1))
    first = (b < BS) & (j == 0)
    tl.store(Pos + b, tl.where(row > 0, p, 0), first)
    if DP:
        tl.store(Global + i, BS, i < DP)
        tl.store(Logprob + i, BS, i < DP)


class CapturedRound:
    """One graph owns both ends of a ring transaction, including padding.

    Only the teacher seed and the KV window survive replay. Never retain a
    ScheduleBatch or assume the previous round's request order is still live.
    """

    @classmethod
    def create(cls, runner, *, teacher=False):
        worker = runner.eagle_worker
        draft = getattr(worker, "cuda_graph_runner", None) if teacher else runner
        inputs = getattr(draft, "nextn_inputs", None)
        if inputs is None or runner.max_bs > 64:
            return None
        width = worker.speculative_num_draft_tokens
        if (
            width != draft.speculative_num_steps + 1
            or not 3 <= width <= 8
            or (teacher and runner.captured_req_width != width)
            or inputs.rids_int is not None
            or inputs.bootstrap_room_ids_int is not None
            or runner.model_runner.canary_manager is not None
            or any(
                (space := ids.space(IdSpaceKind.FULL)) is None
                or space.write is not None
                for ids in (
                    worker.target_worker.model_runner.runner_ids,
                    draft.model_runner.runner_ids,
                )
            )
        ):
            return None
        obj = cls()
        obj.inputs = inputs
        obj.pad_length = draft.seq_len_fill_value
        obj.teacher = teacher
        obj.width = width if teacher else width - 2
        obj.pool = runner.model_runner.token_to_kv_pool
        obj.table = worker.req_to_token_pool
        b = runner.buffers
        if obj.plan(b.req_pool_indices, b.seq_lens, b.positions) is None:
            return None
        ring = obj.pool.csa_ring_pool
        dims = (
            ring.state.shape[-1],
            ring.idx_state.shape[-1],
            ring.raw_state.shape[-1],
        )
        if (
            any(not 0 < d <= 4096 or d & (d - 1) for d in dims)
            or obj.width > obj.pool.csa_ring_size - 2
            or obj.pool.csa_raw_batch.shape[1] < runner.max_bs
            or max(
                t.numel()
                for t in (
                    ring.state,
                    ring.idx_state,
                    ring.raw_state,
                    obj.pool.csa_raw_batch,
                )
            )
            >= 2**31
        ):
            return None
        # Keep capture addresses independent of eager snapshot resizing and
        # of graph pool reuse by verify. Buckets execute on the same stream.
        obj.storage = tuple(
            t.new_empty((runner.max_bs * obj.width, t.shape[0], t.shape[-1]))
            for t in (ring.state, ring.idx_state)
        )
        obj.snapshots = {}
        if not teacher:
            obj.full = b.req_pool_indices.new_empty(runner.max_bs * width)
        return obj

    def plan(self, rows, prefix, positions):
        from sglang.srt.layers.attention.glm_csa_backend import GlmCsaAttnBackend

        return snapshot_plan(
            self.pool,
            self.table,
            rows,
            prefix,
            self.width,
            "teacher" if self.teacher else "proposal",
            positions,
            GlmCsaAttnBackend._csa_ratio,
            GlmCsaAttnBackend._csa_max_nblk_cap,
        )

    @contextmanager
    def window(self, runner, fb):
        rows, prefix, bs = fb.req_pool_indices, fb.seq_lens, fb.batch_size
        if self.teacher:
            # The teacher sees P + width, even when only one token survived.
            keep = fb.spec_info.num_accept_tokens
        else:
            table = self.table.req_to_token
            b = runner.buffers
            dp = (
                b.global_num_tokens_gpu.numel() if runner.require_gathered_buffer else 0
            )
            width = self.width + 2
            _proposal_window[(1,)](
                rows,
                prefix,
                table,
                self.full,
                fb.out_cache_loc,
                fb.positions,
                b.global_num_tokens_gpu if dp else None,
                b.global_num_tokens_for_logprob_gpu if dp else None,
                table.stride(0),
                table.shape[1],
                table.shape[0],
                bs,
                width,
                dp,
                triton.next_power_of_2(max(bs * width, dp, 32)),
            )
        snap = self.plan(rows, prefix, fb.positions)(
            self.storage, bs, post_length=self.teacher
        )
        snap.role = "teacher" if self.teacher else "proposal"
        self.snapshots[bs] = snap
        yield
        if not commit_window(
            self.pool,
            snap,
            rows,
            keep if self.teacher else snap.zero_keep,
            graph_storage=self.storage,
        ):
            raise RuntimeError("Unsupported captured NEXTN ring commit layout")

    def prepare(self, runner, batch, spec, translator):
        """Skip eager ForwardBatch metadata for an unchanged KDA bucket."""
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        bs = batch.seq_lens.numel()
        b = self.inputs
        staged = getattr(b, "nextn_seed", None)
        b.nextn_seed = None
        planned = get_kda_batch_size()
        if (
            not bs
            or not getattr(spec, "nextn_relay_unchanged", False)
            or staged is None
            or spec.topk_index is not staged[0]
            or planned != staged[1]
            or planned < bs
            or planned not in runner.capture_bs
            or runner._attention_varies_at(planned)
            or not batch.req_pool_indices.is_contiguous()
            or not batch.seq_lens.is_contiguous()
            or any(x is not None for x in batch.multimodal_inputs or ())
            or any(
                src is None
                or src.shape != dst[:bs].shape
                or not src.is_contiguous()
                or src.data_ptr() != dst.data_ptr()
                for src, dst in (
                    (spec.hidden_states, b.hidden_states),
                    (spec.topk_p, b.topk_p),
                    (spec.topk_index, b.topk_index),
                )
            )
        ):
            return None
        spec.num_tokens_per_req = spec.num_tokens_for_logprob_per_req = 1
        fb = ForwardBatch(
            forward_mode=batch.forward_mode,
            batch_size=bs,
            input_ids=batch.input_ids,
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=batch.seq_lens_cpu,
            seq_lens_sum=batch.seq_lens_sum,
            out_cache_loc=b.out_cache_loc[: bs * runner.speculative_num_steps],
            positions=b.positions[:bs],
            spec_info=spec,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
            can_run_dp_draft_cuda_graph=batch.can_run_dp_draft_cuda_graph,
        )
        if not runner.can_run_graph(fb):
            return None
        spec.positions = fb.positions
        batch.out_cache_loc = self.full[: bs * (self.width + 2)]
        # Static FULL translation only. The plan borrows the device window;
        # verify and teacher consume it after proposal replay on this stream.
        ids = translator.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=batch.seq_lens_cpu,
            write_virtual=batch.out_cache_loc,
            read_extent=self.width + 2,
        )
        print_info_once("NEXTN draft reuses captured teacher seed and owner lengths")
        fb.nextn_owners_staged = True
        return fb, True, ids
