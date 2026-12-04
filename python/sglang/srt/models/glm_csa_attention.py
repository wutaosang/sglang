"""Basic CSA attention for GLM-CSA (g123).

This is a correctness-first implementation: it follows the PyTorch reference in
``glm-kernel-ref/csa_ratio2_overlap`` and keeps the raw/compressed KV caches in
plain per-request tensors.  It deliberately does not use the paged KV pool, CUDA
graphs, prefix caching, or the sparse indexer top-k.  For contexts whose
compressed length is <= ``index_topk`` (1024), attending to every causally
visible compressed entry is equivalent to the indexer's top-k set.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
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
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.runtime_context import get_parallel


def _rms_unit_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


def _soft_clamp(x: torch.Tensor, limit: Optional[float]) -> torch.Tensor:
    if limit is None:
        return x
    return (limit * torch.tanh(x.float() / limit)).to(x.dtype)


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

    def compress_block(
        self,
        kv_block: torch.Tensor,
        score_block: torch.Tensor,
        positions_in_block: torch.Tensor,
        prev_first_kv: Optional[torch.Tensor],
        prev_first_score: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress one full block.

        kv_block / score_block: [ratio, 2 * head_dim]
        positions_in_block:    [ratio] in [0, ratio)
        Returns (compressed [head_dim], first_half_kv [ratio, D],
        first_half_score [ratio, D]).
        """
        ratio = self.compress_ratio
        dim = self.head_dim
        score_block = score_block.float() + self.ape[positions_in_block].float()

        first_kv = kv_block[:, :dim]
        first_score = score_block[:, :dim]
        second_kv = kv_block[:, dim:]
        second_score = score_block[:, dim:]

        if prev_first_kv is None:
            prev_kv = torch.zeros_like(first_kv)
            prev_score = torch.full_like(first_score, float("-inf"))
        else:
            prev_kv = prev_first_kv
            prev_score = prev_first_score

        kv_overlap = torch.cat([prev_kv, second_kv], dim=0)
        score_overlap = torch.cat([prev_score, second_score], dim=0)
        weights = torch.softmax(score_overlap, dim=0)
        comp = (kv_overlap * weights).sum(dim=0)
        comp = comp.to(kv_block.dtype)
        comp = self.norm(comp.unsqueeze(0)).squeeze(0)
        return comp, first_kv, first_score


class GlmCsaIndexer(nn.Module):
    """Indexer weights for the sparse stage.

    The basic path attends to all causally visible compressed entries, so the
    module only exists to load the checkpoint weights.  Its forward is kept for
    a later sparse-topk implementation.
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

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        kv_compressed: Optional[torch.Tensor],
        positions: torch.Tensor,
        ratio: int,
        offset: int,
    ) -> torch.Tensor:
        """Learned top-k indexer matching modeling_glm_csa.py GlmCsaIndexer.forward.

        x:              [L, hidden]
        qr:             [L, q_lora_rank]
        kv_compressed:  [T_comp, index_head_dim]  (indexer compressor output)
        positions:      [L] absolute positions (0-indexed)
        ratio:          compress ratio (2)
        offset:         offset into unified KV for compressed entries

        Returns [L, index_topk] indices into the unified KV, -1 padded.
        """
        L = x.shape[0]
        if kv_compressed is None or kv_compressed.shape[0] == 0:
            return torch.full(
                (L, self.index_topk), -1, dtype=torch.long, device=x.device
            )

        t_comp = kv_compressed.shape[0]

        q, _ = self.wq_b(qr)
        q = q.view(L, self.n_heads, self.head_dim)
        weights, _ = self.weights_proj(x)
        weights = weights.float() * (self.softmax_scale * self.n_heads**-0.5)

        scores = torch.einsum("lhd,td->lht", q.float(), kv_compressed.float())
        scores = (scores.relu() * weights.unsqueeze(-1)).sum(dim=1)  # [L, T_comp]

        comp_id = torch.arange(t_comp, device=x.device)
        valid = (comp_id[None, :] + 1) * ratio <= (positions[:, None] + 1)
        scores = scores.masked_fill(~valid, float("-inf"))

        k = min(self.index_topk, t_comp)
        topk_idx = scores.topk(k, dim=-1)[1]
        topk_valid = valid.gather(1, topk_idx)
        topk_idx = torch.where(
            topk_valid, topk_idx, torch.full_like(topk_idx, -1)
        )
        if k < self.index_topk:
            pad = torch.full(
                (L, self.index_topk - k), -1, dtype=torch.long, device=x.device
            )
            topk_idx = torch.cat([topk_idx, pad], dim=-1)
        return torch.where(topk_idx >= 0, topk_idx + offset, topk_idx)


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
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim**-0.5
        self.layer_soft_clamp_limit = getattr(config, "layer_soft_clamp_limit", None)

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

        # Per-request caches.  req_pool_idx -> list/tensor on this rank.
        self._raw_cache: Dict[int, torch.Tensor] = {}
        self._comp_cache: Dict[int, torch.Tensor] = {}
        self._block_kv: Dict[int, List[torch.Tensor]] = {}
        self._block_score: Dict[int, List[torch.Tensor]] = {}
        self._block_pos: Dict[int, List[int]] = {}
        self._prev_first_kv: Dict[int, torch.Tensor] = {}
        self._prev_first_score: Dict[int, torch.Tensor] = {}

        # Indexer compressor caches (head_dim=index_head_dim, separate from
        # the attention compressor which uses head_dim).
        self._idx_comp_cache: Dict[int, torch.Tensor] = {}
        self._idx_block_kv: Dict[int, List[torch.Tensor]] = {}
        self._idx_block_score: Dict[int, List[torch.Tensor]] = {}
        self._idx_block_pos: Dict[int, List[int]] = {}
        self._idx_prev_first_kv: Dict[int, torch.Tensor] = {}
        self._idx_prev_first_score: Dict[int, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # cache helpers
    # ------------------------------------------------------------------
    def _reset_request(self, req: int) -> None:
        self._raw_cache.pop(req, None)
        self._comp_cache.pop(req, None)
        self._block_kv.pop(req, None)
        self._block_score.pop(req, None)
        self._block_pos.pop(req, None)
        self._prev_first_kv.pop(req, None)
        self._prev_first_score.pop(req, None)
        self._idx_comp_cache.pop(req, None)
        self._idx_block_kv.pop(req, None)
        self._idx_block_score.pop(req, None)
        self._idx_block_pos.pop(req, None)
        self._idx_prev_first_kv.pop(req, None)
        self._idx_prev_first_score.pop(req, None)

    def _append_raw(self, req: int, kv_raw: torch.Tensor) -> None:
        old = self._raw_cache.get(req)
        self._raw_cache[req] = kv_raw if old is None else torch.cat([old, kv_raw], 0)

    def _append_comp(self, req: int, comp: torch.Tensor) -> None:
        old = self._comp_cache.get(req)
        self._comp_cache[req] = comp.unsqueeze(0) if old is None else torch.cat(
            [old, comp.unsqueeze(0)], 0
        )

    def _feed_blocks(
        self,
        req: int,
        kv_full: torch.Tensor,
        score_full: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        ratio = self.compress_ratio
        block_kv = self._block_kv.setdefault(req, [])
        block_score = self._block_score.setdefault(req, [])
        block_pos = self._block_pos.setdefault(req, [])

        for i in range(kv_full.shape[0]):
            block_kv.append(kv_full[i])
            block_score.append(score_full[i])
            block_pos.append(int(positions[i].item()) % ratio)
            if len(block_kv) == ratio:
                kv_block = torch.stack(block_kv, 0)
                score_block = torch.stack(block_score, 0)
                pos_block = torch.tensor(block_pos, device=kv_full.device, dtype=torch.long)
                comp, first_kv, first_score = self.compressor.compress_block(
                    kv_block,
                    score_block,
                    pos_block,
                    self._prev_first_kv.get(req),
                    self._prev_first_score.get(req),
                )
                self._append_comp(req, comp)
                self._prev_first_kv[req] = first_kv
                self._prev_first_score[req] = first_score
                block_kv.clear()
                block_score.clear()
                block_pos.clear()

    def _append_idx_comp(self, req: int, comp: torch.Tensor) -> None:
        old = self._idx_comp_cache.get(req)
        self._idx_comp_cache[req] = comp.unsqueeze(0) if old is None else torch.cat(
            [old, comp.unsqueeze(0)], 0
        )

    def _feed_idx_blocks(
        self,
        req: int,
        kv_full: torch.Tensor,
        score_full: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Feed tokens to the indexer compressor (same block logic as _feed_blocks
        but using the indexer's own compressor with index_head_dim)."""
        ratio = self.compress_ratio
        idx_compressor = self.indexer.compressor
        block_kv = self._idx_block_kv.setdefault(req, [])
        block_score = self._idx_block_score.setdefault(req, [])
        block_pos = self._idx_block_pos.setdefault(req, [])

        for i in range(kv_full.shape[0]):
            block_kv.append(kv_full[i])
            block_score.append(score_full[i])
            block_pos.append(int(positions[i].item()) % ratio)
            if len(block_kv) == ratio:
                kv_block = torch.stack(block_kv, 0)
                score_block = torch.stack(block_score, 0)
                pos_block = torch.tensor(block_pos, device=kv_full.device, dtype=torch.long)
                comp, first_kv, first_score = idx_compressor.compress_block(
                    kv_block,
                    score_block,
                    pos_block,
                    self._idx_prev_first_kv.get(req),
                    self._idx_prev_first_score.get(req),
                )
                self._append_idx_comp(req, comp)
                self._idx_prev_first_kv[req] = first_kv
                self._idx_prev_first_score[req] = first_score
                block_kv.clear()
                block_score.clear()
                block_pos.clear()

    # ------------------------------------------------------------------
    # attention
    # ------------------------------------------------------------------
    def _raw_window_indices(self, positions: torch.Tensor) -> torch.Tensor:
        ratio = self.compress_ratio
        width = 2 * ratio - 1
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        raw_count = positions - raw_start + 1
        j = torch.arange(width, device=positions.device)
        idx = raw_start[:, None] + j[None, :]
        valid = j[None, :] < raw_count[:, None]
        return torch.where(valid, idx, torch.full_like(idx, -1)).long()

    def _compressed_indices(
        self, positions: torch.Tensor, n_comp: int, offset: int
    ) -> torch.Tensor:
        ratio = self.compress_ratio
        if n_comp == 0:
            return torch.full(
                (positions.shape[0], 0), -1, device=positions.device, dtype=torch.long
            )
        j = torch.arange(n_comp, device=positions.device)
        visible = (positions + 1) // ratio
        valid = j[None, :] < visible[:, None]
        idx = offset + j[None, :]
        return torch.where(valid, idx, torch.full_like(idx, -1)).long()

    def _attend(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk: torch.Tensor,
    ) -> torch.Tensor:
        # q: [L, H, D], kv: [N, D], topk: [L, K].  Chunk the query axis so the
        # gathered [L, K, D] KV and [L, H, K] scores stay bounded for long
        # prefills (this path is correctness-first, not a fused kernel).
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return hidden_states.new_empty((0, self.hidden_size))
        if hidden_states.shape[0] == 0:
            return hidden_states

        x = hidden_states
        q_lora, _ = self.wq_a(x)
        q_lora = self.q_norm(q_lora)
        q, _ = self.wq_b(q_lora)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        q = _rms_unit_norm(q, self.eps)

        kv_full, score_full = self.compressor.project(x)
        idx_kv_full, idx_score_full = self.indexer.compressor.project(x)

        reqs = forward_batch.req_pool_indices.tolist()
        if forward_batch.forward_mode.is_decode():
            lens = [1] * len(reqs)
        else:
            lens = forward_batch.extend_seq_lens_cpu
            if lens is None:
                lens = [int(v) for v in forward_batch.extend_seq_lens.tolist()]
            lens = list(lens)
            # A MIXED (chunked-prefill) batch lists the extend rows first and
            # appends the running decode rows, one token each.
            if len(lens) < len(reqs):
                lens += [1] * (len(reqs) - len(lens))

        out = torch.empty_like(q)
        offset = 0
        for req, length in zip(reqs, lens):
            if length == 0:
                continue
            end = offset + length
            pos_i = positions[offset:end]
            q_i = q[offset:end]
            q_lora_i = q_lora[offset:end]
            x_i = x[offset:end]
            kv_full_i = kv_full[offset:end]
            score_full_i = score_full[offset:end]
            idx_kv_full_i = idx_kv_full[offset:end]
            idx_score_full_i = idx_score_full[offset:end]

            if int(pos_i[0].item()) == 0:
                self._reset_request(req)

            kv_raw_i = self.compressor.norm(kv_full_i[..., self.head_dim :])
            self._append_raw(req, kv_raw_i)
            self._feed_blocks(req, kv_full_i, score_full_i, pos_i)
            self._feed_idx_blocks(req, idx_kv_full_i, idx_score_full_i, pos_i)

            raw = self._raw_cache[req]
            comp = self._comp_cache.get(req)
            idx_comp = self._idx_comp_cache.get(req)
            kv_all = raw if comp is None else torch.cat([raw, comp], 0)

            raw_idx = self._raw_window_indices(pos_i)
            comp_idx = self.indexer(
                x_i,
                q_lora_i,
                idx_comp,
                pos_i,
                self.compress_ratio,
                offset=raw.shape[0],
            )
            topk = torch.cat([raw_idx, comp_idx], dim=1)
            out[offset:end] = self._attend(q_i, kv_all, topk)
            offset = end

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
