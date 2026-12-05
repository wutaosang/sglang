"""CSA attention for GLM-CSA (g123) on the SGLang runtime.

The full-attention layers of GLM-CSA use a learned ratio-2 compressor plus a
small raw window.  The KV state is stored in the paged pool
(:class:`GlmCsaTokenToKVPool`), addressed by the same physical slots the radix
tree hands out, so a cached prefix carries both its raw tokens and its
compressed blocks across a prefix-cache hit.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
from torch import nn

from sglang.srt.distributed.utils import divide
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.models.glm_csa_indexer_ops import (
    compressed_block_topk,
    lightning_indexer_unavailable_reason,
)
from sglang.srt.models.glm_csa_sfa import run_sfa, sfa_available
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once


def _rms_unit_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


class GlmCsaCompressor(nn.Module):
    """Ratio-2 overlap compressor.

    ``wkv`` / ``wgate`` produce ``2 * head_dim`` channels.  The second half is
    the current block's contribution; the first half is carried into the next
    block by the overlap transform.
    """

    def __init__(
        self,
        config,
        head_dim: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = head_dim
        self.compress_ratio = int(getattr(config, "compress_ratio", 2))
        assert self.compress_ratio == 2, "GLM-CSA only implements ratio 2"
        self.coff = 2
        self.eps = config.rms_norm_eps

        self.wkv = ReplicatedLinear(
            self.hidden_size,
            self.coff * head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wkv", prefix),
        )
        self.wgate = ReplicatedLinear(
            self.hidden_size,
            self.coff * head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wgate", prefix),
        )
        self.ape = nn.Parameter(
            torch.empty(self.compress_ratio, self.coff * head_dim, dtype=torch.float32)
        )
        self.norm = RMSNorm(head_dim, eps=self.eps, weight_dtype=torch.float32)

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kv, _ = self.wkv(x)
        score, _ = self.wgate(x)
        return kv, score

    def compress_blocks(
        self,
        kv: torch.Tensor,
        score: torch.Tensor,
        prev_first_kv: Optional[torch.Tensor],
        prev_first_score: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compress ``nb`` complete blocks.

        ``kv`` / ``score``: [nb, ratio, 2 * head_dim].  ``prev_first_*`` is the
        previous block's first half ([ratio, head_dim]) or ``None`` at the
        sequence start.  Returns [nb, head_dim].
        """
        ratio = self.compress_ratio
        dim = self.head_dim
        nb = kv.shape[0]
        score = score.float() + self.ape.unsqueeze(0)

        # Block 0's leading slots come from the previous block (or the
        # zero / -inf fill at the sequence start); every later block takes the
        # first half of the block before it.  This shift must be applied even
        # when ``prev_first_kv`` is None, otherwise all blocks after the first
        # lose their overlap contribution on a fresh prefill.
        first_kv = kv.new_zeros((nb, ratio, dim))
        first_score = score.new_full((nb, ratio, dim), float("-inf"))
        if nb > 1:
            first_kv[1:] = kv[:-1, :, :dim]
            first_score[1:] = score[:-1, :, :dim]
        if prev_first_kv is not None:
            first_kv[0] = prev_first_kv[..., :dim]
            first_score[0] = prev_first_score[..., :dim] + self.ape[:, :dim]

        kv_t = torch.cat([first_kv, kv[..., dim:]], dim=1)  # [nb, 2*ratio, dim]
        sc_t = torch.cat([first_score, score[..., dim:]], dim=1)
        comp = (kv_t * sc_t.softmax(dim=1)).sum(dim=1)
        return self.norm(comp.to(kv.dtype))

    def raw_window(self, kv_full: torch.Tensor) -> torch.Tensor:
        """Normalised second half of ``kv_full`` (the raw-window KV)."""
        raw = kv_full[..., self.head_dim :]
        return self.norm(raw.to(kv_full.dtype))


class GlmCsaIndexer(nn.Module):
    """Indexer weights for the sparse stage.

    Two scoring paths share the projections and the visibility rule:

    * :meth:`_project_and_score` -- plain PyTorch (``einsum`` + relu + weighted
      sum), the reference used off NPU and in numerical-alignment tests.
    * :meth:`forward_npu` -- the Ascend ``lightning_indexer`` operator, which
      ranks the same compressed history in one fused pass.

    :meth:`forward` dispatches on operator availability so the eager path stays
    correct on any platform.
    """

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self._use_npu_indexer: Optional[bool] = None

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wq_b", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.compressor = GlmCsaCompressor(
            config,
            head_dim=self.head_dim,
            quant_config=None,
            prefix=add_prefix("compressor", prefix),
        )

    def use_npu_indexer(self) -> bool:
        """Whether the fused operator serves this layer (probed once)."""
        if self._use_npu_indexer is None:
            reason = lightning_indexer_unavailable_reason(
                index_head_dim=self.head_dim, dtype=torch.bfloat16
            )
            # An escape hatch for A/B-ing the fused path against the eager one
            # on the same checkpoint, and for unblocking a run if the operator
            # misbehaves on a given CANN build.
            if reason is None and os.environ.get(
                "SGLANG_GLM_CSA_DISABLE_NPU_INDEXER", ""
            ).strip() not in ("", "0"):
                reason = "SGLANG_GLM_CSA_DISABLE_NPU_INDEXER is set"
            self._use_npu_indexer = reason is None
            if reason is not None:
                print_info_once(
                    f"GLM-CSA indexer falls back to the eager top-k: {reason}"
                )
        return self._use_npu_indexer

    def _projections(
        self, x: torch.Tensor, qr: torch.Tensor, *, fused: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Query and per-head weights for the indexer score.

        ``fused`` keeps ``weights`` in the query's dtype: the NPU operator
        requires ``query``/``key``/``weights`` to share one dtype, while the
        eager reference accumulates in fp32 for accuracy.
        """
        q, _ = self.wq_b(qr)
        q = q.view(x.shape[0], self.n_heads, self.head_dim)
        weights, _ = self.weights_proj(x)
        weights = weights.float() * (self.softmax_scale * self.n_heads**-0.5)
        if fused:
            weights = weights.to(q.dtype)
        return q, weights

    def _project_and_score(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_compressed: torch.Tensor,
        positions: torch.Tensor,
        ratio: int,
    ) -> torch.Tensor:
        """Reference scores ``[L, T_comp]``, ``-inf`` where not yet visible.

        Block ``b`` becomes visible at ``pos + 1 >= ratio * (b + 1)``.
        """
        q, weights = self._projections(x, qr)
        scores = torch.einsum("lhd,td->lht", q.float(), kv_compressed.float())
        scores = (scores.relu() * weights.unsqueeze(-1)).sum(dim=1)
        comp_id = torch.arange(kv_compressed.shape[0], device=x.device)
        valid = (comp_id[None, :] + 1) * ratio <= (positions[:, None] + 1)
        return scores.masked_fill(~valid, float("-inf"))

    @staticmethod
    def _pad_topk(topk_idx: torch.Tensor, width: int) -> torch.Tensor:
        """Right-pad ``[L, k]`` block ids to ``[L, width]`` with -1."""
        if topk_idx.shape[1] == width:
            return topk_idx
        pad = torch.full(
            (topk_idx.shape[0], width - topk_idx.shape[1]),
            -1,
            dtype=topk_idx.dtype,
            device=topk_idx.device,
        )
        return torch.cat([topk_idx, pad], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_compressed: Optional[torch.Tensor],
        positions: torch.Tensor,
        ratio: int,
        offset: int,
        key_view: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Top-k over the compressed history, offset into the unified KV.

        Matches ``modeling_glm_csa.py:GlmCsaIndexer.forward``: the result is
        ``[L, index_topk]`` long indices with ``-1`` for unused lanes.

        ``key_view`` / ``block_table`` are the NPU operator's view of the same
        compressed rows (see :meth:`GlmCsaTokenToKVPool.indexer_key_view` and
        :meth:`GlmCsaTokenToKVPool.indexer_block_table`).  When both are given
        and the operator is available, scoring runs fused; the eager path needs
        neither and gathers ``kv_compressed`` itself.
        """
        L = x.shape[0]
        if kv_compressed is None or kv_compressed.shape[0] == 0:
            return torch.full(
                (L, self.index_topk), -1, dtype=torch.long, device=x.device
            )

        t_comp = kv_compressed.shape[0]
        k = min(self.index_topk, t_comp)
        fused = (
            key_view is not None
            and block_table is not None
            and self.use_npu_indexer()
        )

        if fused:
            topk_idx = self.forward_npu(
                x=x,
                qr=qr,
                positions=positions,
                key_view=key_view,
                block_table=block_table,
                num_blocks=t_comp,
                ratio=ratio,
            )
        else:
            scores = self._project_and_score(x, qr, kv_compressed, positions, ratio)
            topk_idx = scores.topk(k, dim=-1)[1]
            visible = torch.isfinite(scores.gather(1, topk_idx))
            topk_idx = torch.where(
                visible, topk_idx, torch.full_like(topk_idx, -1)
            )
            topk_idx = self._pad_topk(topk_idx, self.index_topk)

        topk_idx = topk_idx.to(torch.long)
        return torch.where(topk_idx >= 0, topk_idx + offset, topk_idx)

    def forward_npu(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        key_view: torch.Tensor,
        block_table: torch.Tensor,
        num_blocks: int,
        ratio: int,
    ) -> torch.Tensor:
        """Fused ranking through ``lightning_indexer``.

        The operator reads the compressed rows straight out of the pool
        (``key_view`` + ``block_table``), so unlike :meth:`forward` no
        ``[T_comp, D]`` gather appears on this path.

        ``key_view``:    ``[num_pages, block_size, 1, D]`` indexer key; its
                         second axis is the operator's ``block_size``
                         (``page_size // ratio``, see ``indexer_block_size``).
        ``block_table``: ``[1, num_blocks]`` compressed slots
                         (``pool.indexer_block_table``).
        ``positions``:   ``[L]`` absolute position per query.

        Returns ``[L, index_topk]`` compressed slot ids, ``-1`` for unused
        lanes -- the same *set* as :meth:`forward`, but the lanes are in block
        order rather than score order.  Every consumer here treats them as a
        set (``_attend`` gathers and softmaxes over them), so the order is not
        observable; a consumer that assumed ``topk_idx[:, 0]`` were the best
        block would be wrong.
        """
        L = x.shape[0]
        width = min(self.index_topk, num_blocks)
        q, weights = self._projections(x, qr, fused=True)

        # Causal visibility: block b is visible to query t iff
        # (pos_t + 1) >= ratio * (b + 1), the rule _project_and_score masks with.
        # One request per query row: the operator ties each key length to one
        # query span, so every token gets its own batch entry and its own
        # causal cut -- which is exactly the per-query mask GLM-CSA needs.
        key_lens = ((positions + 1) // ratio).clamp(max=num_blocks).to(torch.int32)
        # TND cumulative query lengths, no leading zero: the operator's batch
        # count is this array's length, so it must be L, one token per entry.
        cu_seqlens_q = torch.arange(1, L + 1, dtype=torch.int32, device=x.device)

        # One batch entry per query row, so the single request's table repeats.
        table = block_table.expand(L, num_blocks).contiguous()

        topk_idx = compressed_block_topk(
            query=q,
            key_view=key_view,
            weights=weights,
            flat_block_table=table,
            cu_seqlens_q=cu_seqlens_q,
            key_lens_per_query=key_lens,
            topk=width,
        )
        # Lanes past a token's visible block count are padding and must not
        # index the KV pool.
        topk_idx = torch.where(
            topk_idx < key_lens.unsqueeze(1),
            topk_idx,
            torch.full_like(topk_idx, -1),
        )
        return self._pad_topk(topk_idx.to(torch.long), self.index_topk)


class GlmCsaAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.compress_ratio = int(getattr(config, "compress_ratio", 2))
        self.raw_width = 2 * self.compress_ratio - 1
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim**-0.5

        parallel = get_parallel()
        self.tp_size = parallel.attn_tp_size
        self.tp_rank = parallel.attn_tp_rank
        self.n_local_heads = divide(self.n_heads, self.tp_size)
        self.n_local_groups = divide(self.o_groups, self.tp_size)
        self.heads_per_group = divide(self.n_heads, self.o_groups)
        self.local_heads_per_group = divide(self.n_local_heads, self.n_local_groups)
        self.per_group_dim = self.heads_per_group * self.head_dim

        self.wq_a = ReplicatedLinear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_a", prefix),
        )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
            parallel_group="attn_tp",
        )
        # wo_a is bf16 in the checkpoint (no weight_scale_inv).
        self.wo_a = ColumnParallelLinear(
            self.per_group_dim,
            self.o_groups * self.o_lora_rank,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wo_a", prefix),
            parallel_group="attn_tp",
        )
        self.wo_b = RowParallelLinear(
            self.o_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("wo_b", prefix),
            parallel_group="attn_tp",
        )

        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32)
        )
        set_weight_attrs(
            self.attn_sink,
            {"weight_loader": sharded_weight_loader(0, parallel_group="attn_tp")},
        )

        self.compressor = GlmCsaCompressor(
            config,
            head_dim=self.head_dim,
            quant_config=quant_config,
            prefix=add_prefix("compressor", prefix),
        )
        self.indexer = GlmCsaIndexer(
            config,
            quant_config=quant_config,
            prefix=add_prefix("indexer", prefix),
        )

    # ------------------------------------------------------------------
    # cache helpers
    # ------------------------------------------------------------------
    def _raw_window_indices(
        self, positions: torch.Tensor, raw_cache_start: int
    ) -> torch.Tensor:
        ratio = self.compress_ratio
        width = self.raw_width
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        j = torch.arange(width, device=positions.device)
        abs_idx = raw_start[:, None] + j[None, :]
        valid = abs_idx <= positions[:, None]
        local = abs_idx - raw_cache_start
        return torch.where(valid, local, torch.full_like(local, -1)).long()

    def _attend(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk: torch.Tensor,
    ) -> torch.Tensor:
        # q: [L, H, D], kv: [N, D], topk: [L, K].  Chunk the query axis so the
        # gathered [L, K, D] KV and [L, H, K] scores stay bounded for long
        # prefills.
        num_q = q.shape[0]
        if topk.shape[1] == 0 or kv.shape[0] == 0:
            return q.new_zeros((num_q, q.shape[1], self.head_dim))

        sink = self.attn_sink.float().view(1, -1, 1)
        out = q.new_empty((num_q, q.shape[1], self.head_dim))
        chunk = 256
        for start in range(0, num_q, chunk):
            end = min(start + chunk, num_q)
            tk = topk[start:end]
            valid = tk >= 0
            safe = tk.clamp(min=0)
            selected = kv[safe]  # [c, K, D]
            selected = torch.where(
                valid.unsqueeze(-1), selected, torch.zeros_like(selected)
            )

            scores = torch.einsum(
                "lhd,lkd->lhk", q[start:end].float(), selected.float()
            )
            scores = scores * self.softmax_scale
            scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))

            scores_with_sink = torch.cat(
                [scores, sink.expand(end - start, -1, 1)], dim=-1
            )
            prob = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
            prob = torch.where(valid.unsqueeze(1), prob, torch.zeros_like(prob))
            out[start:end] = torch.einsum(
                "lhk,lkd->lhd", prob, selected.float()
            ).to(q.dtype)
        return out

    # ------------------------------------------------------------------
    # compressed-block maintenance
    # ------------------------------------------------------------------
    def _write_new_blocks(
        self,
        pool: GlmCsaTokenToKVPool,
        slots: torch.Tensor,
        prefix_len: int,
        total_len: int,
    ) -> None:
        """Compress every block completed by this forward."""
        ratio = self.compress_ratio
        # DP padding can hand us a "ghost" request with total_len == 0 but a
        # non-zero token count, which makes prefix_len negative.  Left
        # unguarded, b_start becomes -1 and the ``b_end <= b_start`` check
        # passes, so the slot slice is empty and sc_b.view() yields a zero
        # last dimension.
        if total_len <= 0 or prefix_len < 0:
            return
        b_start = prefix_len // ratio
        b_end = total_len // ratio
        if b_end <= b_start:
            return
        pos_start = b_start * ratio
        pos_end = b_end * ratio
        nb = b_end - b_start

        kv_b, sc_b, idx_kv_b, idx_sc_b = pool.get_csa_token(
            self.layer_id, slots[pos_start:pos_end]
        )
        kv_b = kv_b.view(nb, ratio, -1)
        sc_b = sc_b.view(nb, ratio, -1)
        idx_kv_b = idx_kv_b.view(nb, ratio, -1)
        idx_sc_b = idx_sc_b.view(nb, ratio, -1)

        if b_start > 0:
            prev_kv, prev_sc, prev_idx_kv, prev_idx_sc = pool.get_csa_token(
                self.layer_id, slots[pos_start - ratio : pos_start]
            )
        else:
            prev_kv = prev_sc = prev_idx_kv = prev_idx_sc = None

        comp = self.compressor.compress_blocks(kv_b, sc_b, prev_kv, prev_sc)
        idx_comp = self.indexer.compressor.compress_blocks(
            idx_kv_b, idx_sc_b, prev_idx_kv, prev_idx_sc
        )
        comp_slots = slots[(b_start + 1) * ratio - 1 : b_end * ratio : ratio]
        pool.set_csa_comp(self.layer_id, comp_slots, comp, idx_comp)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return hidden_states.new_empty(
                (hidden_states.shape[0], self.hidden_size)
            )
        if hidden_states.shape[0] == 0:
            return hidden_states

        x = hidden_states
        q_lora, _ = self.wq_a(x)
        q_lora = self.q_norm(q_lora)
        q, _ = self.wq_b(q_lora)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        # Keep the fp32 reduction used by the reference model; a bf16 fused
        # rms_norm shifts the attention logits enough to change greedy output.
        q = _rms_unit_norm(q, self.eps)

        kv_full, score_full = self.compressor.project(x)
        idx_kv_full, idx_score_full = self.indexer.compressor.project(x)

        pool = get_token_to_kv_pool()
        assert isinstance(pool, GlmCsaTokenToKVPool), (
            "GLM-CSA requires the GlmCsaTokenToKVPool; got "
            f"{type(pool).__name__}"
        )
        out_loc = forward_batch.out_cache_loc
        pool.set_csa_token(
            self.layer_id,
            out_loc,
            kv_full,
            score_full,
            idx_kv_full,
            idx_score_full,
        )

        reqs = forward_batch.req_pool_indices.tolist()
        req_to_token = get_req_to_token_pool().req_to_token
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None:
            seq_lens = forward_batch.seq_lens.tolist()
        seq_lens = [int(v) for v in seq_lens]

        if forward_batch.forward_mode.is_decode():
            lens = [1] * len(reqs)
        elif forward_batch.forward_mode.is_target_verify():
            # NPU target-verify: seq_lens excludes the draft window; each
            # request contributes spec_info.draft_token_num rows.
            draft_n = int(forward_batch.spec_info.draft_token_num)
            lens = [draft_n] * len(reqs)
            seq_lens = [int(v) + draft_n for v in seq_lens]
        else:
            lens = forward_batch.extend_seq_lens_cpu
            if lens is None:
                lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
            lens = list(lens)
            # A MIXED (chunked-prefill) batch lists the extend rows first and
            # appends the running decode rows, one token each.
            if len(lens) < len(reqs):
                lens += [1] * (len(reqs) - len(lens))

        use_sfa = sfa_available() and forward_batch.forward_mode.is_decode()
        sfa_raw_windows = []
        sfa_block_tables = []
        sfa_raw_indices = []
        sfa_comp_indices = []
        sfa_lens = []
        out = torch.empty_like(q)
        offset = 0
        # The operator's ``PA_BSND`` view of this layer's compressed indexer
        # keys; a pure reshape of the pool buffer, shared by every request.
        indexer_key_view = (
            pool.indexer_key_view(self.layer_id)
            if self.indexer.use_npu_indexer()
            else None
        )
        for rp, total_len, length in zip(reqs, seq_lens, lens):
            # DP attention pads every rank to the same batch shape, so padded
            # rows arrive here as ghost requests: seq_len == 0 but a decode
            # token count of 1.  They carry no cache and must be skipped.
            if length == 0 or total_len == 0:
                continue
            end = offset + length
            prefix_len = total_len - length
            pos_i = positions[offset:end]
            q_i = q[offset:end]
            q_lora_i = q_lora[offset:end]
            x_i = x[offset:end]

            slots = req_to_token[rp, :total_len].to(torch.long)
            self._write_new_blocks(pool, slots, prefix_len, total_len)

            nblk = total_len // self.compress_ratio
            if nblk > 0:
                comp_slots = slots[
                    self.compress_ratio - 1 : nblk * self.compress_ratio : self.compress_ratio
                ]
                comp, idx_comp = pool.get_csa_comp(self.layer_id, comp_slots)
            else:
                comp = None
                idx_comp = None
                comp_slots = slots[:0]

            # Raw window: the queries in this request need tokens from the
            # first query's window start to the end of the sequence.
            b_visible = (prefix_len + 1) // self.compress_ratio
            raw_cache_start = (
                0
                if b_visible == 0
                else self.compress_ratio * (b_visible - 1)
            )
            raw_kv_full = pool.get_csa_token(
                self.layer_id, slots[raw_cache_start:total_len]
            )[0]
            raw_kv = self.compressor.raw_window(raw_kv_full)

            raw_idx = self._raw_window_indices(pos_i, raw_cache_start)
            comp_idx = self.indexer(
                x_i,
                q_lora_i,
                idx_comp,
                pos_i,
                self.compress_ratio,
                offset=raw_kv.shape[0],
                key_view=indexer_key_view,
                block_table=(
                    None
                    if indexer_key_view is None
                    else pool.indexer_block_table(comp_slots)
                ),
            )
            if use_sfa:
                # SFA consumes the raw window and the compressed cache
                # separately; ``comp_idx`` is offset by the raw-window length,
                # so subtract it to recover the local block id (0..nblk-1).
                raw_len = raw_kv.shape[0]
                sfa_raw_windows.append(raw_kv)
                if nblk > 0:
                    sfa_block_tables.append(
                        (comp_slots // self.compress_ratio).to(torch.int32)
                    )
                else:
                    sfa_block_tables.append(
                        torch.empty(0, dtype=torch.int32, device=x.device)
                    )
                sfa_raw_indices.append(raw_idx)
                sfa_comp_indices.append(
                    torch.where(comp_idx >= 0, comp_idx - raw_len, comp_idx)
                )
                sfa_lens.append(length)
            else:
                topk = torch.cat([raw_idx, comp_idx], dim=1)
                kv_for_attn = (
                    raw_kv if comp is None else torch.cat([raw_kv, comp], dim=0)
                )
                out[offset:end] = self._attend(q_i, kv_for_attn, topk)
            offset = end

        if use_sfa:
            out = run_sfa(
                q=q[:offset],
                raw_windows=sfa_raw_windows,
                comp_cache=pool.comp_cache_view(self.layer_id),
                block_tables=sfa_block_tables,
                raw_indices=sfa_raw_indices,
                comp_indices=sfa_comp_indices,
                lens=sfa_lens,
                softmax_scale=self.softmax_scale,
                attn_sink=self.attn_sink,
                decode=True,
            )

        out = out.reshape(-1, self.n_local_heads * self.head_dim)
        out = out.view(-1, self.n_local_groups, self.per_group_dim)
        wo_a = self.wo_a.weight.view(
            self.n_local_groups, self.o_lora_rank, self.per_group_dim
        )
        out = torch.einsum("lgd,grd->lgr", out.float(), wo_a.float())
        out = out.to(hidden_states.dtype)
        out = out.reshape(-1, self.n_local_groups * self.o_lora_rank)
        out, _ = self.wo_b(out)
        return out

