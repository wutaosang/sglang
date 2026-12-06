"""CSA attention for GLM-CSA (g123) on the SGLang runtime.

The full-attention layers of GLM-CSA use a learned ratio-2 compressor plus a
small raw window.  The compressed KV is stored in the paged pool
(:class:`GlmCsaTokenToKVPool`), addressed by the same physical slots the radix
tree hands out, so a cached prefix carries its compressed blocks across a
prefix-cache hit.  The per-token raw ``wkv`` / ``wgate`` projections live in a
per-request ring buffer (``cache_mode=2``) that only keeps the recent
``ring_size`` tokens — the raw window never reads beyond that.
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
from sglang.srt.models.glm_csa_indexer_o_ops import (
    compressed_block_topk_indexer_o,
    indexer_o_unavailable_reason,
)
from sglang.srt.models.glm_csa_indexer_ops import (
    compressed_block_topk,
    lightning_indexer_unavailable_reason,
)
from sglang.srt.models.glm_csa_sfa import run_sfa, sfa_available, sfa_decode_op
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

try:  # vendor name used when the wheel is built with --vendor_name=glmcsa
    from cann_ops_transformer_glmcsa import compressor_v2 as _compressor_v2
except ImportError:  # default vendor name
    try:
        from cann_ops_transformer import compressor_v2 as _compressor_v2
    except ImportError:  # pragma: no cover - surfaced lazily in forward
        _compressor_v2 = None


def _rms_unit_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


_INDEXER_IMPL_ENV = "SGLANG_GLM_CSA_INDEXER_IMPL"
# ``npu`` (default) uses ``lightning_indexer``; ``eager`` and ``opentile`` (the
# OpenTileIR ``csa_indexer.o`` operator) must be requested explicitly.
_INDEXER_IMPLS = ("npu", "eager", "opentile")


def _indexer_impl() -> str:
    """Selected indexer implementation from ``SGLANG_GLM_CSA_INDEXER_IMPL``.

    * ``npu`` (default) -- ``lightning_indexer`` when available, else the eager
      PyTorch reference.
    * ``eager`` -- force the reference PyTorch path everywhere.
    * ``opentile`` -- prefer the OpenTileIR ``csa_indexer.o`` operator on
      initial prefill; decode / chunked prefill still use ``lightning_indexer``
      when available.
    """
    impl = os.environ.get(_INDEXER_IMPL_ENV, "").strip().lower() or "npu"
    if impl not in _INDEXER_IMPLS:
        print_info_once(
            f"GLM-CSA: unknown {_INDEXER_IMPL_ENV}={impl!r}; expected one of "
            f"{_INDEXER_IMPLS}, falling back to 'npu'"
        )
        return "npu"
    return impl


_COMPRESSOR_IMPL_ENV = "SGLANG_GLM_CSA_COMPRESSOR_IMPL"
# ``compressor_v2`` (default) uses the fused ops-transformer operator; ``eager``
# is the plain PyTorch reference (no graph capture).
_COMPRESSOR_IMPLS = ("compressor_v2", "eager")


def _compressor_impl() -> str:
    """Selected compressor implementation from ``SGLANG_GLM_CSA_COMPRESSOR_IMPL``.

    * ``compressor_v2`` (default) -- the fused ops-transformer operator; required
      for the decode / verify graph paths.
    * ``eager`` -- the PyTorch reference, for numerical alignment and for
      environments without the operator.  It uses host-side per-request loops,
      so the graph fast paths are disabled.
    """
    impl = os.environ.get(_COMPRESSOR_IMPL_ENV, "").strip().lower() or "compressor_v2"
    if impl not in _COMPRESSOR_IMPLS:
        print_info_once(
            f"GLM-CSA: unknown {_COMPRESSOR_IMPL_ENV}={impl!r}; expected one of "
            f"{_COMPRESSOR_IMPLS}, falling back to 'compressor_v2'"
        )
        return "compressor_v2"
    return impl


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
        # The fused compressor consumes bf16 weights.  MXFP8 checkpoints are
        # dequantised once, lazily (before graph capture), instead of keeping a
        # quantised linear that we never call.
        self._bf16_ready = False

    def _ensure_bf16_weights(self) -> None:
        if self._bf16_ready:
            return
        for lin in (self.wkv, self.wgate):
            w = lin.weight
            if w.dtype != torch.float8_e4m3fn:
                continue
            scale_inv = getattr(lin, "weight_scale_inv", None)
            scale_name = "weight_scale_inv"
            if scale_inv is None:
                scale_inv = getattr(lin, "weight_scale", None)
                scale_name = "weight_scale"
            if scale_inv is None:
                continue
            # NPU post-load layouts:
            #   MXFP8:    weight [in, out], scale [in//64, out, 2] e8m0 (3D) or
            #             [out, in//32] e8m0 (2D, older builds).
            #   block-FP8: weight [out, in], scale [out//128, in//128] fp32.
            transposed = w.shape[0] == self.hidden_size
            out_dim = w.shape[1] if transposed else w.shape[0]
            in_dim = w.shape[0] if transposed else w.shape[1]
            w_oi = (w.t() if transposed else w).float()
            if scale_inv.dim() == 3:
                # MXFP8 [in//64, out, 2] (or already [out, in//64, 2]).
                s = (
                    scale_inv.permute(1, 0, 2)
                    if scale_inv.shape[1] == out_dim
                    else scale_inv
                )
                s = s.reshape(out_dim, -1)
                scale = torch.pow(
                    torch.tensor(2.0, device=w.device), s.float() - 127.0
                ).repeat_interleave(32, dim=1)
                w_bf16 = (w_oi * scale).to(torch.bfloat16)
            elif scale_inv.dtype == torch.uint8:
                # MXFP8 2D [out, in//32] e8m0.
                s = scale_inv.reshape(out_dim, -1)
                scale = torch.pow(
                    torch.tensor(2.0, device=w.device), s.float() - 127.0
                ).repeat_interleave(32, dim=1)
                w_bf16 = (w_oi * scale).to(torch.bfloat16)
            else:
                # Block-FP8: fp32 block scales, [out//bn, in//bk] or its
                # transpose.
                if (
                    out_dim % scale_inv.shape[0] == 0
                    and in_dim % scale_inv.shape[1] == 0
                ):
                    s = scale_inv
                elif (
                    out_dim % scale_inv.shape[1] == 0
                    and in_dim % scale_inv.shape[0] == 0
                ):
                    s = scale_inv.t()
                else:
                    raise RuntimeError(
                        "GLM-CSA compressor: unsupported fp8 scale shape "
                        f"{tuple(scale_inv.shape)} for weight {tuple(w.shape)}"
                    )
                bn = out_dim // s.shape[0]
                bk = in_dim // s.shape[1]
                s = (
                    s.float()
                    .repeat_interleave(bn, dim=0)
                    .repeat_interleave(bk, dim=1)
                )
                w_bf16 = (w_oi * s).to(torch.bfloat16)
            lin.weight = nn.Parameter(w_bf16, requires_grad=False)
            delattr(lin, scale_name)
        self._bf16_ready = True

    def op_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """bf16 ``[coff*D, H]`` weights consumed by ``compressor_v2``."""
        self._ensure_bf16_weights()
        return self.wkv.weight, self.wgate.weight

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Eager ``wkv`` / ``wgate`` projections, ``[T, coff*D]`` each."""
        wkv, wgate = self.op_weights()
        x = x.to(wkv.dtype)
        kv = torch.nn.functional.linear(x, wkv)
        score = torch.nn.functional.linear(x, wgate)
        return kv, score

    def compress_blocks(
        self,
        kv: torch.Tensor,
        score: torch.Tensor,
        prev_first_kv: Optional[torch.Tensor],
        prev_first_score: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Eager ratio-2 overlap compression of ``nb`` complete blocks.

        ``kv`` / ``score``: ``[nb, ratio, coff*D]`` fp32 state rows.  The
        previous block's first half is taken from the in-``kv`` shift, or from
        ``prev_first_*`` for the first block when it continues a cached prefix.
        Returns ``[nb, D]`` in the pool dtype.
        """
        ratio = self.compress_ratio
        dim = self.head_dim
        nb = kv.shape[0]
        score = score.float() + self.ape.unsqueeze(0)

        first_kv = kv.new_zeros((nb, ratio, dim))
        first_score = score.new_full((nb, ratio, dim), float("-inf"))
        if nb > 1:
            first_kv[1:] = kv[:-1, :, :dim]
            first_score[1:] = score[:-1, :, :dim]
        if prev_first_kv is not None:
            first_kv[0] = prev_first_kv[..., :dim]
            first_score[0] = prev_first_score[..., :dim] + self.ape[:, :dim]

        kv_t = torch.cat([first_kv, kv[..., dim:]], dim=1)
        sc_t = torch.cat([first_score, score[..., dim:]], dim=1)
        comp = (kv_t * sc_t.softmax(dim=1)).sum(dim=1)
        return self.norm(comp.to(kv.dtype))

    def raw_window(self, kv_full: torch.Tensor) -> torch.Tensor:
        """Normalised second half of the ``wkv`` projection (the raw-window KV).

        ``kv_full`` is the fp32 state row ``[kv (coff*D) | score (coff*D)]``;
        the raw KV is ``kv[D:2D]``.
        """
        raw = kv_full[..., self.head_dim : 2 * self.head_dim]
        return self.norm(raw.to(torch.bfloat16))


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
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.softmax_scale = self.head_dim**-0.5
        self._use_npu_indexer: Optional[bool] = None
        self._use_indexer_o: Optional[bool] = None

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
            impl = _indexer_impl()
            reason = lightning_indexer_unavailable_reason(
                index_head_dim=self.head_dim, dtype=torch.bfloat16
            )
            if reason is None and impl == "eager":
                # ``SGLANG_GLM_CSA_INDEXER_IMPL=eager`` is the single switch for
                # forcing the reference top-k; there is no separate kill switch.
                reason = f"{_INDEXER_IMPL_ENV}=eager"
            self._use_npu_indexer = reason is None
            if reason is not None:
                print_info_once(
                    f"GLM-CSA indexer falls back to the eager top-k: {reason}"
                )
        return self._use_npu_indexer

    def use_indexer_o(self) -> bool:
        """Whether the self-contained ``csa_indexer.o`` operator serves this layer.

        Unlike :meth:`use_npu_indexer` (which scores pre-compressed blocks from
        the pool), ``csa_indexer.o`` fuses projection + compression + scoring +
        top-k from raw hidden states.  It is therefore only usable on the
        initial-prefill path (``prefix_len == 0``) where the full sequence's
        hidden states are available in one batch; decode and chunked-prefill
        always fall back to :meth:`use_npu_indexer` / eager.

        Selected by ``SGLANG_GLM_CSA_INDEXER_IMPL``: ``opentile`` opts in,
        ``eager`` / ``npu`` (the default) opt out, so the operator is only used
        when explicitly requested.
        """
        if self._use_indexer_o is None:
            impl = _indexer_impl()
            reason = indexer_o_unavailable_reason(
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                index_head_dim=self.head_dim,
                index_n_heads=self.n_heads,
                index_topk=self.index_topk,
                ratio=self.compressor.compress_ratio,
                dtype=torch.bfloat16,
            )
            if reason is None and impl != "opentile":
                reason = f"{_INDEXER_IMPL_ENV}={impl}"
            self._use_indexer_o = reason is None
            if reason is not None:
                print_info_once(
                    f"GLM-CSA indexer does not use csa_indexer.o: {reason}"
                )
        return self._use_indexer_o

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
        prefix_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Top-k over the compressed history, offset into the unified KV.

        Matches ``modeling_glm_csa.py:GlmCsaIndexer.forward``: the result is
        ``[L, index_topk]`` long indices with ``-1`` for unused lanes.

        Three scoring paths, tried in order:

        * ``csa_indexer.o`` — the self-contained OpenTileIR fused operator,
          usable only on the initial prefill (``prefix_len == 0``) where the
          full sequence's raw hidden states are available.  Selected by
          ``SGLANG_GLM_CSA_INDEXER_IMPL=opentile``.
        * ``lightning_indexer`` — scores pre-compressed blocks from the pool
          (``key_view`` + ``block_table``); used for decode / chunked-prefill.
        * eager PyTorch — the reference path, always correct.

        ``SGLANG_GLM_CSA_INDEXER_IMPL`` (``npu`` | ``eager`` | ``opentile``)
        pins the implementation; see :func:`_indexer_impl`.

        ``key_view`` / ``block_table`` are the NPU operator's view of the same
        compressed rows (see :meth:`GlmCsaTokenToKVPool.indexer_key_view` and
        :meth:`GlmCsaTokenToKVPool.indexer_block_table`).  When both are given
        and the operator is available, scoring runs fused; the eager path needs
        neither and gathers ``kv_compressed`` itself.
        """
        L = x.shape[0]

        # csa_indexer.o: self-contained fused operator.  Only usable when the
        # full sequence's raw hidden states are in ``x`` (initial prefill,
        # prefix_len == 0); the operator compresses + scores + top-k internally
        # from ``x``, so it does not need ``kv_compressed`` / ``key_view`` /
        # ``block_table`` at all.  Placed before the ``kv_compressed`` early
        # return so the path is self-contained.
        if (
            prefix_len is not None
            and prefix_len == 0
            and self.use_indexer_o()
        ):
            num_blocks = L // ratio
            if num_blocks == 0:
                return torch.full(
                    (L, self.index_topk), -1, dtype=torch.long, device=x.device
                )
            topk_idx = self.forward_indexer_o(
                x=x, qr=qr, ratio=ratio, num_blocks=num_blocks
            )
            topk_idx = topk_idx.to(torch.long)
            return torch.where(topk_idx >= 0, topk_idx + offset, topk_idx)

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
        ``block_table``: ``[1, num_pages]`` key page indices
                         (``pool.indexer_block_table``).  The operator reads
                         whole pages; ``key_lens`` is in compressed blocks, so
                         it takes ``ceil(key_lens / block_size)`` pages.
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
        # The table is page-indexed; its width is the request's page count, not
        # its block count.
        table = block_table.expand(L, block_table.shape[1]).contiguous()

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

    def forward_indexer_o(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        ratio: int,
        num_blocks: int,
    ) -> torch.Tensor:
        """Fused ranking through the self-contained ``csa_indexer.o`` operator.

        Unlike :meth:`forward_npu` (which reads pre-compressed blocks from the
        pool), this path feeds the **raw** hidden states and lets the operator
        project + compress + score + top-k internally using its own compressor
        weights.  It therefore needs the full sequence's ``x`` / ``qr``, which
        is only available on the initial prefill (``prefix_len == 0``).

        ``x`` / ``qr``:  ``[T, hidden]`` / ``[T, q_lora_rank]`` for the full
                         sequence (the caller's ``x_i`` on initial prefill).
        ``ratio``:       compression ratio (``2`` for GLM-CSA).
        ``num_blocks``:  ``T // ratio`` compressed blocks (unused by the operator
                         directly, but kept for signature symmetry with
                         :meth:`forward_npu` and future validation).

        Returns ``[T, index_topk]`` int64 compressed block ids
        (``0..num_blocks-1``), ``-1`` for unused lanes -- the same *set* contract
        as :meth:`forward_npu`; the caller adds the raw-window offset.
        """
        T = x.shape[0]
        # Single request, full sequence: B=1, cu_seqlens=[0, T], base_offsets=[0].
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=x.device)
        base_offsets = torch.zeros(1, dtype=torch.long, device=x.device)

        topk_idx = compressed_block_topk_indexer_o(
            x=x,
            qr=qr,
            cu_seqlens=cu_seqlens,
            w_qb=self.wq_b.weight,
            w_proj=self.weights_proj.weight,
            w_wkv=self.compressor.wkv.weight,
            w_wgate=self.compressor.wgate.weight,
            ape=self.compressor.ape,
            norm_w=self.compressor.norm.weight,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            ratio=ratio,
            index_topk=self.index_topk,
            base_offsets=base_offsets,
            norm_eps=self.compressor.eps,
        )
        # The operator returns [T, index_topk] already padded to index_topk
        # with -1 for unused lanes and applies the causal mask internally.
        return topk_idx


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

    def _raw_window_by_query(
        self,
        pool,
        req_pool_idx: torch.Tensor,
        positions: torch.Tensor,
    ):
        """Gather each query's own raw window from the per-request ring.

        Returns ``(raw_kv_full, raw_idx)`` where ``raw_kv_full`` is
        ``[L * raw_width, 2*coff*D]`` and ``raw_idx`` is ``[L, raw_width]`` of
        local indices into it (-1 where the lane is invisible).

        Gathering one contiguous run covering every query's window would be
        ``O(chunk)``, and mapping those absolute positions through
        ``pos % ring_size`` collapses them onto the handful of rows the ring
        holds.  Taking each query's window separately keeps the gather at
        ``L * raw_width`` rows, all of which are live by construction.
        """
        ratio = self.compress_ratio
        width = self.raw_width
        j = torch.arange(width, device=positions.device)
        b_visible = (positions + 1) // ratio
        raw_start = torch.where(
            b_visible == 0,
            torch.zeros_like(positions),
            ratio * (b_visible - 1),
        )
        abs_idx = raw_start[:, None] + j[None, :]                 # [L, W]
        visible = abs_idx <= positions[:, None]                   # [L, W]
        # Accept either a python int (eager per-request loop) or a tensor.
        if not torch.is_tensor(req_pool_idx):
            req_pool_idx = torch.full(
                (positions.shape[0],),
                int(req_pool_idx),
                dtype=torch.long,
                device=positions.device,
            )
        raw_kv_full = pool.get_csa_raw_by_pos(
            self.layer_id,
            req_pool_idx[:, None].expand_as(abs_idx),
            abs_idx,
            visible,
        )                                                         # [L, W, 2*coff*D]
        raw_kv_full = raw_kv_full.reshape(
            positions.shape[0] * width, -1
        )                                                         # [L*W, 2*coff*D]
        # Each query owns a contiguous `width`-long slice of the gather.
        local = (
            torch.arange(positions.shape[0], device=positions.device)[:, None]
            * width
            + j[None, :]
        )
        raw_idx = torch.where(
            visible, local, torch.full_like(local, -1)
        ).long()
        return raw_kv_full, raw_idx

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
    # fused compressor_v2 path
    # ------------------------------------------------------------------
    def _compress_and_scatter(
        self,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
        max_new_blocks: int,
    ) -> None:
        """Run the fused compressor for main + indexer and scatter the rows.

        ``state_cache`` is the per-request ring buffer (``cache_mode=2``): the
        operator writes per-token projections into each request's ring, where
        the raw window reads them back within the ring's recent window.
        """
        if _compressor_impl() == "eager":
            self._compress_and_scatter_eager(
                x, pool, req_to_token, rp, cu_seqlens, seqused, start_pos
            )
            return
        if _compressor_v2 is None:
            raise RuntimeError(
                "GLM-CSA needs the ops-transformer compressor_v2 operator; "
                "build/install cann_ops_transformer_glmcsa first"
            )
        ratio = self.compress_ratio
        # DP attention pads every rank to the same batch shape, so padded rows
        # arrive as ghost requests: seq_len == 0 but one decode token, hence
        # ``start_pos == -1``.  They own no cache; zero their window so the
        # operator and the row->slot mapping skip them instead of writing at a
        # negative position.
        ghost = start_pos < 0
        seqused = torch.where(ghost, torch.zeros_like(seqused), seqused)
        start_pos = torch.where(ghost, torch.zeros_like(start_pos), start_pos)
        # cache_mode=2 (RING_BUFFER): the cycle table is simply the request
        # pool indices — one bank id per request.  The in-bank offset comes
        # from ``start_pos % ring_size`` inside the operator.
        cycle_table = rp.to(torch.int32).contiguous()

        wkv, wgate = self.compressor.op_weights()
        comp = _compressor_v2(
            x,
            wkv,
            wgate,
            pool.get_csa_state_view(self.layer_id),
            ratio,
            ape=self.compressor.ape,
            state_block_table=cycle_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            coff=self.compressor.coff,
            cache_mode=2,
        )
        comp = self.compressor.norm(comp)

        iwkv, iwgate = self.indexer.compressor.op_weights()
        idx_comp = _compressor_v2(
            x,
            iwkv,
            iwgate,
            pool.get_csa_idx_state_view(self.layer_id),
            ratio,
            ape=self.indexer.compressor.ape,
            state_block_table=cycle_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            coff=self.indexer.compressor.coff,
            cache_mode=2,
        )
        idx_comp = self.indexer.compressor.norm(idx_comp)

        row_to_slot = self._row_to_slot(
            req_to_token,
            rp,
            start_pos,
            seqused,
            max_new_blocks,
            comp.shape[0],
        )
        self._scatter_comp(pool, comp, idx_comp, row_to_slot)

    def _compress_and_scatter_eager(
        self,
        x: torch.Tensor,
        pool: GlmCsaTokenToKVPool,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        start_pos: torch.Tensor,
    ) -> None:
        """PyTorch reference for the fused compressor (``COMPRESSOR_IMPL=eager``).

        Writes the same ring-addressed fp32 state rows and the same compressed
        blocks as ``compressor_v2``.  It walks the batch on the host, so it is
        only used outside graph capture.

        Ordering matters: the overlap tail is read from the ring *before* this
        chunk's rows are written.  A chunk longer than the ring wraps over its
        own earlier rows, so writing first would overwrite the very tail the
        first block needs.  The block's own rows are sliced from the
        projections computed above rather than read back from the ring, for the
        same reason.
        """
        ratio = self.compress_ratio
        li = pool.csa_index(self.layer_id)
        kv, sc = self.compressor.project(x)
        ikv, isc = self.indexer.compressor.project(x)
        kv = kv.float()
        sc = sc.float()
        ikv = ikv.float()
        isc = isc.float()

        offset = 0
        for i in range(len(seqused)):
            n = int(seqused[i])
            sp = int(start_pos[i])
            if n <= 0:
                continue
            if sp < 0:
                # DP padding ghost: one token, no cache, no state write.
                offset += n
                continue

            rpi = rp[i]
            b_start = sp // ratio
            b_end = (sp + n) // ratio
            nb = b_end - b_start
            pos_start = b_start * ratio

            # Overlap tail of the block before this chunk's first one, read
            # before the ring is written (see the docstring).
            if nb > 0 and b_start > 0:
                prev_positions = torch.arange(
                    pos_start - ratio, pos_start, device=x.device
                )
                prev_loc = pool.csa_state_loc(
                    torch.full_like(prev_positions, rpi), prev_positions
                )
                prev_rows = pool.csa_state[li][prev_loc]
                prev_kv = prev_rows[:, : 2 * self.head_dim]
                prev_sc = prev_rows[:, 2 * self.head_dim :]
                iprev_rows = pool.csa_idx_state[li][prev_loc]
                iprev_kv = iprev_rows[:, : 2 * self.indexer.head_dim]
                iprev_sc = iprev_rows[:, 2 * self.indexer.head_dim :]
            else:
                prev_kv = prev_sc = iprev_kv = iprev_sc = None

            # Now publish this chunk's projections into the ring.
            positions = torch.arange(sp, sp + n, device=x.device)
            state_loc = pool.csa_state_loc(
                torch.full_like(positions, rpi), positions
            )
            rows = torch.cat([kv[offset : offset + n], sc[offset : offset + n]], dim=-1)
            irows = torch.cat(
                [ikv[offset : offset + n], isc[offset : offset + n]], dim=-1
            )
            pool.csa_state[li][state_loc] = rows
            pool.csa_idx_state[li][state_loc] = irows

            if nb > 0:
                # Block rows come straight from this chunk.  The span
                # [pos_start, b_end*ratio) always ends inside the chunk because
                # b_end*ratio <= sp + n.
                local_start = pos_start - sp
                local_end = b_end * ratio - sp
                sl = slice(offset + local_start, offset + local_end)
                shape = (nb, ratio, -1)
                kv_b = kv[sl].view(shape)
                sc_b = sc[sl].view(shape)
                idx_kv_b = ikv[sl].view(shape)
                idx_sc_b = isc[sl].view(shape)

                comp = self.compressor.compress_blocks(
                    kv_b, sc_b, prev_kv, prev_sc
                )
                idx_comp = self.indexer.compressor.compress_blocks(
                    idx_kv_b, idx_sc_b, iprev_kv, iprev_sc
                )

                comp_slots = req_to_token[
                    rpi,
                    (b_start + 1) * ratio - 1 : b_end * ratio : ratio,
                ].to(torch.long)
                pool.set_csa_comp(self.layer_id, comp_slots, comp, idx_comp)

            offset += n

    def _row_to_slot(
        self,
        req_to_token: torch.Tensor,
        rp: torch.Tensor,
        start_pos: torch.Tensor,
        seqused: torch.Tensor,
        max_new_blocks: int,
        num_rows: int,
    ) -> torch.Tensor:
        """Map each packed ``compressor_v2`` output row to its block-end slot.

        The TH output packs completed blocks request-major.  Rows that do not
        complete a block (or the operator's padding rows) map to -1.
        """
        ratio = self.compress_ratio
        b_start = start_pos // ratio
        nblk = (start_pos + seqused) // ratio - b_start
        offsets = torch.cumsum(nblk, dim=0) - nblk
        i = torch.arange(max_new_blocks, device=start_pos.device)
        row_idx = offsets[:, None] + i[None, :]
        valid = i[None, :] < nblk[:, None]
        block_end = (b_start[:, None] + i[None, :] + 1) * ratio - 1
        slots = req_to_token[
            rp[:, None],
            block_end.clamp(min=0, max=req_to_token.shape[1] - 1),
        ]
        out = torch.full(
            (num_rows + 1,), -1, dtype=torch.long, device=start_pos.device
        )
        flat_row = torch.where(
            valid, row_idx, torch.full_like(row_idx, num_rows)
        ).reshape(-1).long()
        flat_slot = torch.where(
            valid, slots, torch.full_like(slots, -1)
        ).reshape(-1).long()
        out.scatter_(0, flat_row, flat_slot)
        return out[:num_rows]

    def _scatter_comp(
        self,
        pool: GlmCsaTokenToKVPool,
        comp: torch.Tensor,
        idx_comp: torch.Tensor,
        row_to_slot: torch.Tensor,
    ) -> None:
        ratio = self.compress_ratio
        i = pool.csa_index(self.layer_id)
        valid = row_to_slot >= 0
        block = row_to_slot // ratio
        dummy = pool.csa_comp_kv[i].shape[0] - 1
        block = torch.where(valid, block, torch.full_like(block, dummy))
        # The operator leaves non-completed / padding rows uninitialised, so
        # mask them explicitly instead of multiplying: ``NaN * 0`` is still NaN.
        pool.csa_comp_kv[i].index_put_(
            (block,), torch.where(valid[:, None], comp, torch.zeros_like(comp))
        )
        dummy_i = pool.csa_idx_comp_kv[i].shape[0] - 1
        block_i = torch.where(
            valid, row_to_slot // ratio, torch.full_like(row_to_slot, dummy_i)
        )
        pool.csa_idx_comp_kv[i].index_put_(
            (block_i,),
            torch.where(valid[:, None], idx_comp, torch.zeros_like(idx_comp)),
        )

    # ------------------------------------------------------------------
    # graph-safe decode
    # ------------------------------------------------------------------
    def _forward_decode_graph(
        self,
        q: torch.Tensor,           # [B, H, D] projected + rms-normed
        x: torch.Tensor,           # [B, hidden]
        q_lora: torch.Tensor,      # [B, lora]
        positions: torch.Tensor,   # [B]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
    ) -> torch.Tensor:
        """Pure-device batched decode path for CUDA/NPU-graph replay.

        No ``.tolist()``, no per-request python loop. Every request is exactly
        one decode token, so ``T = B`` and the batched gather shapes are fixed
        by constants (``raw_width``, ``index_topk``) or by the page-table width
        (``max_nblk``). Uses compresser_v2 (batched) + lightning_indexer
        (batched) + SFA decode (batched).
        """
        B = x.shape[0]
        device = x.device
        ratio = self.compress_ratio
        req_to_token = get_req_to_token_pool().req_to_token

        # Device tensors carried by the graph buffers; replay updates them
        # in-place, so never sync them to host here.
        seq_lens = forward_batch.seq_lens.to(torch.int32)          # [B]
        reqs = forward_batch.req_pool_indices.to(torch.int64)      # [B]

        # ------------------------------------------------------------------
        # 1. Compressor (fused batched call, device-built metadata)
        # ------------------------------------------------------------------
        lens = torch.ones(B, dtype=torch.int32, device=device)
        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = lens.cumsum(0)
        start_pos = seq_lens - lens
        # decode adds one token per request, so at most one new block completes
        # (when seq_len is an exact multiple of ratio).  The compressor's
        # _row_to_slot arange uses this as its upper bound.
        max_new = 1
        self._compress_and_scatter(
            x, pool, req_to_token, reqs, cu_seqlens, lens, start_pos, max_new
        )

        # ------------------------------------------------------------------
        # 2. Raw window: batched ring gather (raw_width = 2*ratio-1, fixed)
        # ------------------------------------------------------------------
        raw_width = self.raw_width  # 3 for ratio=2
        # prefix_len = seq_len - 1; b_visible = (prefix+1)//ratio = seq_len//ratio
        b_visible = seq_lens // ratio                                    # [B]
        raw_cache_start = torch.where(
            b_visible <= 0,
            torch.zeros_like(b_visible),
            ratio * (b_visible - 1),
        )                                                               # [B]
        j_raw = torch.arange(raw_width, device=device)                  # [W]
        raw_abs = raw_cache_start[:, None] + j_raw[None, :]             # [B, W]
        raw_valid = raw_abs < seq_lens[:, None]                         # [B, W]
        # Ring-addressed gather: (req_pool_idx, position) → ring row.
        raw_kv_full = pool.get_csa_raw_by_pos(
            self.layer_id,
            reqs[:, None].expand(B, raw_width),
            raw_abs,
            raw_valid,
        )                                                               # [B, W, 2*coff*D]
        raw_kv = self.compressor.raw_window(raw_kv_full)                # [B, W, D]

        # raw_idx: local position inside the window, -1 where invisible.
        raw_idx = torch.where(
            raw_abs <= positions[:, None],
            j_raw[None, :].expand(B, raw_width),
            torch.full((B, raw_width), -1, dtype=torch.long, device=device),
        )                                                               # [B, W]

        # ------------------------------------------------------------------
        # 3. Indexer: one fused lightning_indexer call over the whole batch
        # ------------------------------------------------------------------
        # Build a batched [B, num_pages] page table.  The operator's PA_BSND
        # block table is page-indexed, not block-indexed; the pool helper maps
        # compressed block ids to pages and collapses each block_size group.
        # The page-table width (req_to_token.shape[1]) can be huge (full max
        # context), so cap max_nblk at a fixed graph-friendly upper bound;
        # rows past a request's key_len are masked by the operator via
        # key_lens_per_query, and requests longer than the cap fall back to the
        # eager path (the graph only serves short-enough batches).
        max_nblk_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
        )
        max_nblk = min(req_to_token.shape[1] // ratio, max_nblk_cap)
        b_idx = torch.arange(max_nblk, device=device)                   # [N]
        block_end = (b_idx + 1) * ratio - 1                             # [N]
        comp_slots_bt = req_to_token[
            reqs[:, None],
            block_end.clamp(min=0, max=req_to_token.shape[1] - 1).long(),
        ]                                                               # [B, N]
        key_lens = (seq_lens // ratio).clamp(max=max_nblk).to(torch.int32)  # [B]
        # No host-side alignment check here: this path is graph-captured.
        block_table = pool.indexer_page_table(comp_slots_bt)            # [B, P]

        q_idx, weights = self.indexer._projections(x, q_lora, fused=True)
        # one query token per request -> cu_seqlens_q = [1, 2, ..., B]
        cu_seqlens_q = torch.arange(
            1, B + 1, dtype=torch.int32, device=device
        )
        comp_idx = compressed_block_topk(
            query=q_idx,
            key_view=pool.indexer_key_view(self.layer_id),
            weights=weights,
            flat_block_table=block_table,
            cu_seqlens_q=cu_seqlens_q,
            key_lens_per_query=key_lens,
            topk=self.indexer.index_topk,
        ).to(torch.int32)                                               # [B, K]

        # ------------------------------------------------------------------
        # 4. SFA decode operator (batched, direct call)
        # ------------------------------------------------------------------
        op = sfa_decode_op()
        if op is None:
            raise RuntimeError(
                "SFA decode op unavailable on the graph path "
                "(sfa_available() should have gated entry)"
            )
        # decode: one token per request -> req_indices = [0,1,...,B-1]
        req_indices = torch.arange(B, dtype=torch.int32, device=device)
        comp_cache = pool.comp_cache_view(self.layer_id)               # [M,1,1,D]
        out = op(
            q.contiguous(),                                            # [B,H,D]
            cu_seqlens,                                                # [B+1]
            req_indices,                                               # [B]
            raw_kv.contiguous(),                                       # [B,W,D]
            comp_cache.contiguous(),                                   # [M,1,1,D]
            block_table,                                               # [B,N]
            raw_idx.to(torch.int32),                                   # [B,W]
            comp_idx,                                                  # [B,K]
            float(self.softmax_scale),
            self.attn_sink.to(torch.float32).reshape(-1).contiguous(),
        )                                                              # [B,H,D]

        # ------------------------------------------------------------------
        # 5. Output projection (identical to the eager path)
        # ------------------------------------------------------------------
        out = out.reshape(-1, self.n_local_heads * self.head_dim)
        out = out.view(-1, self.n_local_groups, self.per_group_dim)
        wo_a = self.wo_a.weight.view(
            self.n_local_groups, self.o_lora_rank, self.per_group_dim
        )
        out = torch.einsum("lgd,grd->lgr", out.float(), wo_a.float())
        out = out.to(x.dtype)
        out = out.reshape(-1, self.n_local_groups * self.o_lora_rank)
        out, _ = self.wo_b(out)
        return out

    def _forward_verify_graph(
        self,
        q: torch.Tensor,           # [T, H, D] projected + rms-normed, T = B * draft_n
        x: torch.Tensor,           # [T, hidden]
        q_lora: torch.Tensor,      # [T, lora]
        positions: torch.Tensor,   # [T]
        forward_batch,
        pool: "GlmCsaTokenToKVPool",
    ) -> torch.Tensor:
        """Pure-device TARGET_VERIFY (MTP) path for NPU-graph replay.

        Each request contributes ``draft_n`` query rows (the draft window),
        so ``T = B * draft_n``.  Unlike decode (1 token/req, fixed raw_width),
        the raw window length here depends on ``seq_len`` and varies per
        request.  We keep the per-request python loop (``B`` is a fixed
        capture-time constant, so the loop unrolls into the graph) and use
        fixed upper bounds + masks for the variable-length gathers, so every
        tensor shape is static and the whole forward is replayable.

        No SFA here: the MTP path reuses the eager ``_attend`` (pure torch,
        already graph-safe) instead of the decode-only SFA operator.
        """
        B = forward_batch.batch_size
        device = x.device
        ratio = self.compress_ratio
        req_to_token = get_req_to_token_pool().req_to_token

        # draft_n is a python int on the capture ForwardBatch (set from
        # spec_info at capture_prepare time), so reading it is graph-safe.
        draft_n = int(forward_batch.spec_info.draft_token_num)
        assert draft_n > 0, "TARGET_VERIFY graph path needs draft_token_num > 0"

        # Device tensors carried by the graph buffers; replay updates them
        # in-place, so never sync them to host here.
        seq_lens = forward_batch.seq_lens.to(torch.int32)          # [B]
        reqs = forward_batch.req_pool_indices.to(torch.int64)      # [B]
        # TARGET_VERIFY seq_lens excludes the draft window; the real context
        # length seen by attention is seq_lens + draft_n.
        full_lens = seq_lens + draft_n                             # [B]

        # ------------------------------------------------------------------
        # 1. Compressor (one fused batched call, device-built metadata)
        # ------------------------------------------------------------------
        lens = torch.full(
            (B,), draft_n, dtype=torch.int32, device=device
        )                                                         # [B]
        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = lens.cumsum(0)                           # [B+1]
        start_pos = seq_lens                                      # [B]
        # Upper bound on new compressed blocks a request can complete:
        # ceil(draft_n / ratio).  Fixed by draft_n, so graph-safe.
        max_new = (draft_n + ratio - 1) // ratio
        self._compress_and_scatter(
            x, pool, req_to_token, reqs, cu_seqlens, lens, start_pos, max_new
        )

        # Fixed upper bounds for the variable-length gathers.  Both are
        # capture-time constants, so every per-request tensor shape is static.
        max_nblk_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")
        )
        max_nblk = min(req_to_token.shape[1] // ratio, max_nblk_cap)
        max_raw_cap = int(
            os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_RAW", "8192")
        )

        # Shared indexer key view (pure reshape of the pool buffer).
        indexer_key_view = (
            pool.indexer_key_view(self.layer_id)
            if self.indexer.use_npu_indexer()
            else None
        )

        # Output buffer, fixed shape [T, H, D].
        out = torch.empty_like(q)

        # ------------------------------------------------------------------
        # 2. Per-request loop (B is a capture-time constant -> unrolls into
        #    the graph as B identical-shape op sequences).
        # ------------------------------------------------------------------
        for i in range(B):
            # Skip DP-padded ghost requests (seq_len == 0): they carry no
            # cache and must contribute zero rows.  We avoid .item() (D2H
            # sync) and instead build the per-request tensors unconditionally,
            # then zero the output rows via a device mask at the end.
            off = i * draft_n
            end = off + draft_n
            pos_i = positions[off:end]                            # [draft_n]
            q_i = q[off:end]                                      # [draft_n, H, D]
            x_i = x[off:end]                                      # [draft_n, hidden]
            q_lora_i = q_lora[off:end]                            # [draft_n, lora]

            # Paged slot gather for the whole sequence (capped).
            # Keep per-request scalars as 1-d [1] device tensors and use
            # broadcasted advanced indexing: indexing req_to_token with a
            # 0-d device tensor triggers a D2H sync on NPU graph capture,
            # but [1]-shaped index + expand stays fully on-device.
            full_len_i = full_lens[i:i + 1]                       # [1] device
            seq_len_i = seq_lens[i:i + 1]                         # [1] device
            rp_i = reqs[i:i + 1]                                  # [1] device

            # ---- raw window (variable length -> fixed cap + mask) ----
            # Ring-addressed: gather by (req_pool_idx, absolute_position)
            # directly from the per-request ring, no paged slot gather needed.
            prefix_len_i = seq_len_i                              # [1] device
            b_visible = (prefix_len_i + 1) // ratio               # [1] device
            raw_cache_start = torch.where(
                b_visible <= 0,
                torch.zeros_like(b_visible),
                ratio * (b_visible - 1),
            )                                                     # [1] device
            raw_len = torch.where(
                full_len_i > raw_cache_start,
                full_len_i - raw_cache_start,
                torch.zeros_like(full_len_i),
            )                                                     # [1] device
            raw_len_cap = torch.clamp(raw_len, max=max_raw_cap)   # [1] device
            raw_j = torch.arange(max_raw_cap, device=device)      # [max_raw_cap]
            raw_take = raw_j < raw_len_cap                        # [max_raw_cap]
            raw_abs_i = (raw_cache_start + raw_j).clamp(min=0)    # [max_raw_cap]
            raw_valid_i = torch.logical_and(
                raw_take, raw_abs_i < full_len_i
            )                                                     # [max_raw_cap]
            raw_kv_full = pool.get_csa_raw_by_pos(
                self.layer_id,
                rp_i.expand(max_raw_cap),
                raw_abs_i,
                raw_valid_i,
            )                                                     # [max_raw_cap, 2*coff*D]
            raw_kv = self.compressor.raw_window(raw_kv_full)      # [max_raw_cap, D]

            # raw_idx: local position inside the window, -1 where invisible.
            raw_idx = self._raw_window_indices(pos_i, raw_cache_start)
            # pad raw_idx to max_raw_cap width (queries see at most max_raw_cap)
            # _raw_window_indices returns [draft_n, raw_width]; we need width
            # == max_raw_cap to match raw_kv.  Right-pad with -1.
            cur_w = raw_idx.shape[1]
            if cur_w < max_raw_cap:
                pad = torch.full(
                    (draft_n, max_raw_cap - cur_w),
                    -1,
                    dtype=raw_idx.dtype,
                    device=device,
                )
                raw_idx = torch.cat([raw_idx, pad], dim=1)        # [draft_n, max_raw_cap]
            # mask raw_idx lanes beyond raw_len_cap (invisible rows)
            raw_idx = torch.where(
                raw_j[None, :] < raw_len_cap,
                raw_idx,
                torch.full_like(raw_idx, -1),
            )                                                     # [draft_n, max_raw_cap]

            # ---- compressed blocks (fixed max_nblk + mask) ----
            nblk_i = (full_len_i // ratio).clamp(max=max_nblk)    # [1] device
            b_idx = torch.arange(max_nblk, device=device)         # [max_nblk]
            block_end = (b_idx + 1) * ratio - 1                   # [max_nblk]
            comp_slots = req_to_token[
                rp_i.expand(max_nblk),
                block_end.clamp(min=0, max=req_to_token.shape[1] - 1).long(),
            ]                                                     # [max_nblk]
            comp, idx_comp = pool.get_csa_comp(self.layer_id, comp_slots)
            block_table_i = (comp_slots // ratio).to(torch.int32) # [max_nblk]

            # ---- indexer: per-request fused lightning_indexer call ----
            if indexer_key_view is not None:
                comp_idx = self.indexer.forward_npu(
                    x=x_i,
                    qr=q_lora_i,
                    positions=pos_i,
                    key_view=indexer_key_view,
                    block_table=pool.indexer_block_table(comp_slots),
                    num_blocks=max_nblk,
                    ratio=ratio,
                )                                                 # [draft_n, K]
            else:
                # eager scoring fallback (pure torch, graph-safe)
                kv_compressed = idx_comp
                scores = self.indexer._project_and_score(
                    x_i, q_lora_i, kv_compressed, pos_i, ratio
                )
                k = min(self.indexer.index_topk, max_nblk)
                topk_idx = scores.topk(k, dim=-1)[1]
                visible = torch.isfinite(scores.gather(1, topk_idx))
                comp_idx = torch.where(
                    visible,
                    topk_idx,
                    torch.full_like(topk_idx, -1),
                )
                comp_idx = self.indexer._pad_topk(
                    comp_idx.to(torch.long), self.indexer.index_topk
                )

            # ---- assemble topk and KV, run _attend ----
            topk = torch.cat([raw_idx, comp_idx], dim=1)          # [draft_n, W+K]
            kv_for_attn = (
                raw_kv if comp is None else torch.cat([raw_kv, comp], dim=0)
            )                                                     # [max_raw_cap + max_nblk, D]
            out_i = self._attend(q_i, kv_for_attn, topk)          # [draft_n, H, D]

            # Zero ghost requests (seq_len == 0) without host sync.
            is_ghost = seq_len_i == 0                             # [1] device bool
            out[off:end] = torch.where(
                is_ghost.expand(draft_n, *out_i.shape[1:]),
                torch.zeros_like(out_i),
                out_i,
            )

        # ------------------------------------------------------------------
        # 3. Output projection (identical to the eager path)
        # ------------------------------------------------------------------
        out = out.reshape(-1, self.n_local_heads * self.head_dim)
        out = out.view(-1, self.n_local_groups, self.per_group_dim)
        wo_a = self.wo_a.weight.view(
            self.n_local_groups, self.o_lora_rank, self.per_group_dim
        )
        out = torch.einsum("lgd,grd->lgr", out.float(), wo_a.float())
        out = out.to(x.dtype)
        out = out.reshape(-1, self.n_local_groups * self.o_lora_rank)
        out, _ = self.wo_b(out)
        return out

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

        pool = get_token_to_kv_pool()
        assert isinstance(pool, GlmCsaTokenToKVPool), (
            "GLM-CSA requires the GlmCsaTokenToKVPool; got "
            f"{type(pool).__name__}"
        )

        # Graph-safe fast paths: when the runner captured a decode/verify
        # graph, take the pure-device route so the whole forward is replayable.
        # The eager path below (host sync + per-request python loop) is
        # graph-breaking and must not run inside capture/replay.
        if (
            getattr(forward_batch, "can_run_decode_cuda_graph", False)
            and sfa_available()
            # The eager compressor walks the batch on the host, which is not
            # replayable inside a captured graph.
            and _compressor_impl() == "compressor_v2"
        ):
            if forward_batch.forward_mode.is_decode():
                return self._forward_decode_graph(
                    q, x, q_lora, positions, forward_batch, pool
                )
            if forward_batch.forward_mode.is_target_verify():
                return self._forward_verify_graph(
                    q, x, q_lora, positions, forward_batch, pool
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

        # One fused compressor call for the whole batch (TH layout).  It writes
        # the fp32 state rows that the raw window below and the next forward's
        # prefix reuse read back.
        cu_list = [0]
        for length in lens:
            cu_list.append(cu_list[-1] + length)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=x.device)
        seqused = torch.tensor(lens, dtype=torch.int32, device=x.device)
        start_pos = torch.tensor(
            [total - length for total, length in zip(seq_lens, lens)],
            dtype=torch.int32,
            device=x.device,
        )
        rp_t = torch.tensor(reqs, dtype=torch.int64, device=x.device)
        max_new = max(
            (
                total // self.compress_ratio
                - (total - length) // self.compress_ratio
                for total, length in zip(seq_lens, lens)
            ),
            default=0,
        )
        self._compress_and_scatter(
            x, pool, req_to_token, rp_t, cu_seqlens, seqused, start_pos, max_new
        )

        use_sfa = sfa_available() and forward_batch.forward_mode.is_decode()
        sfa_raw_windows = []
        sfa_block_tables = []
        sfa_raw_indices = []
        sfa_comp_indices = []
        sfa_lens = []
        # Zero-init the attention output buffer.  Under attention DP the
        # MLP-sync padding appends dummy rows at the tail that no request
        # owns, so the per-request loop below never writes them.  With
        # empty_like they hold arbitrary memory and flow into wo_b's attn_tp
        # all-reduce and the MoE a2a, where a NaN/Inf would escape the row
        # boundary and could poison collective communication.  Zeros keep the
        # dummy rows inert (0 * weight = 0) without touching the real rows,
        # which the loop fully overwrites via out[offset:end] = ...
        out = torch.zeros_like(q)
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

            # Raw window: gathered per query from the ring.  ``raw_idx`` is a
            # local offset into that gather, so the run it indexes is sized by
            # the window (L * raw_width), not by the chunk length.
            raw_kv_full, raw_idx = self._raw_window_by_query(pool, rp, pos_i)
            raw_kv = self.compressor.raw_window(raw_kv_full)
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
                    else pool.indexer_block_table(comp_slots, check_align=True)
                ),
                prefix_len=prefix_len,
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

