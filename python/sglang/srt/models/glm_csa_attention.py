"""CSA attention layers for GLM-CSA (g123) on the SGLang runtime.

The full-attention layers of GLM-CSA use a learned ratio-2 compressor plus a
small raw window.  The compressed KV is stored in the paged pool
(:class:`GlmCsaTokenToKVPool`), addressed by the same physical slots the radix
tree hands out, so a cached prefix carries its compressed blocks across a
prefix-cache hit.  The per-token raw ``wkv`` / ``wgate`` projections live in a
per-request ring buffer (``cache_mode=2``) that only keeps the recent
``ring_size`` tokens — the raw window never reads beyond that.

This module owns the learnable projections of the CSA full-attention layer
(``GlmCsaCompressor``, ``GlmCsaIndexer``, ``GlmCsaAttention``).  The attention
*compute* — compressor dispatch, indexer call, raw-window gather, SFA / torch
attention, and the per-forward graph metadata — lives in the companion backend
:mod:`sglang.srt.layers.attention.glm_csa_backend`
(:class:`GlmCsaAttnBackend`), following the same split as the upstream
``sglang-glm-5.5`` patch.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
from torch import nn

from sglang.srt.distributed.utils import divide
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.mem_cache.glm_csa_memory_pool import GlmCsaTokenToKVPool
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.kernels.ops.attention.csa import (
    compressed_block_topk,
    compressed_block_topk_indexer_opentile,
    compressed_block_topk_mxfp8,
    indexer_opentile_unavailable_reason,
    lightning_indexer_unavailable_reason,
    mxfp8_logits_pitch,
)
from sglang.srt.layers.pre_compress_unit_norm import pre_compress_unit_norm
from sglang.srt.models.glm_csa_norm_quant import project_query
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once
from sglang.srt.utils.device import is_npu

_INDEXER_SIDE_STREAMS: dict = {}


def _indexer_side_stream():
    import torch_npu

    dev = torch.npu.current_device()
    stream = _INDEXER_SIDE_STREAMS.get(dev)
    if stream is None:
        stream = torch.npu.Stream()
        _INDEXER_SIDE_STREAMS[dev] = stream
    return stream

def _is_npu_stream_capturing() -> None:
    try:
        npu = getattr(torch, "npu", None)
        check = getattr(npu, "is_current_stream_capturing", None)
        if check is None:
            return False
        return  bool(check())
    except Exception:
        return False

def _rms_unit_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Pre-compressor RMS unit norm.

    Routes to the fused CCE kernel by default (see
    :mod:`sglang.srt.layers.pre_compress_unit_norm`); the eager reference is
    used when the kernel is unavailable or disabled.  Both keep the FP32
    reduction, so the two paths are bit-identical on the GLM-CSA shapes.
    """
    return pre_compress_unit_norm(x, eps)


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
        """bf16 ``[coff*D, H]`` weights consumed by ``compressor_v2``.

        ``compressor_v2`` only accepts BF16 weights/inputs, while an MXFP8
        checkpoint stores ``wkv`` / ``wgate`` as E4M3 + UE8M0.  Dequantise the
        stored fp8 weights to BF16 (once, lazily) *only* for that backend; the
        tilelang path consumes the original fp8 weights + scales directly and
        must not be touched.
        """
        impl = os.environ.get("SGLANG_GLM_CSA_COMPRESSOR_IMPL", "compressor_v2")
        if impl in ("compressor_v2", "eager"):
            # ``eager`` (``project`` -> ``F.linear``) needs BF16 weights just like
            # ``compressor_v2``: ``aclnnMatmul`` rejects E4M3 ``matA``
            # (reproduced on Ascend950DT: "Tensor matA not implemented for
            # DT_FLOAT8_E4M3FN"). Only the tilelang path consumes fp8 directly.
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

    def norm_window(self, raw: torch.Tensor) -> torch.Tensor:
        """Finish :meth:`raw_window` when the caller already has the ``[D:2D]``
        half as bf16/fp32 (e.g. the compressor's ``kv_raw`` / ``raw_kv_ring``)."""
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
        self._use_indexer_opentile: Optional[bool] = None
        self._npu_bf16_indexer_gemm = None
        if is_npu() and envs.SGLANG_NPU_GLM_BF16_INDEXER.get():
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            if is_npu_arch35():
                try:
                    import deep_gemm
                except ImportError:
                    pass
                else:
                    gemm = getattr(deep_gemm, "bf16_gemm_nt", None)
                    if callable(gemm):
                        self._npu_bf16_indexer_gemm = gemm
        if envs.SGLANG_GLM_CSA_INDEXER_DUAL_STREAM.get():
            _indexer_side_stream()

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

    def _project_indexer_linear(self, layer, x):
        """Use BF16 GEMM for the unquantized indexer projections when supported."""
        if (
            self._npu_bf16_indexer_gemm is not None
            and type(layer) is ReplicatedLinear
            and layer.bias is None
        ):
            from sglang.kernels.ops.gemm.npu_deep_gemm import (
                can_use_npu_bf16_gemm,
                npu_bf16_gemm,
            )

            if can_use_npu_bf16_gemm(x, layer.weight):
                output = npu_bf16_gemm(x, layer.weight, self._npu_bf16_indexer_gemm)
                return output, None
        return layer(x)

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

    def use_indexer_opentile(self) -> bool:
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
        if self._use_indexer_opentile is None:
            impl = _indexer_impl()
            reason = indexer_opentile_unavailable_reason(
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
            self._use_indexer_opentile = reason is None
            if reason is not None:
                print_info_once(
                    f"GLM-CSA indexer does not use csa_indexer.o: {reason}"
                )
        return self._use_indexer_opentile

    def _projections(
        self, x: torch.Tensor, qr: torch.Tensor, *, fused: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Query and per-head weights for the indexer score.

        ``fused`` keeps ``weights`` in the query's dtype: the NPU operator
        requires ``query``/``key``/``weights`` to share one dtype, while the
        eager reference accumulates in fp32 for accuracy.
        """
        q, _ = self._project_indexer_linear(self.wq_b, qr)
        q = q.view(x.shape[0], self.n_heads, self.head_dim)
        weights, _ = self._project_indexer_linear(self.weights_proj, x)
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

    def prolog_index_weight(self, x, forward_batch, pool):
        """Use the same P128 MX32 query layout for proposal, teacher and verify."""
        mode, spec = forward_batch.forward_mode, forward_batch.spec_info
        rows = x.shape[0]
        bs = forward_batch.batch_size
        if not 0 < rows <= 96 or not bs:
            return None
        if mode.is_target_verify():
            if rows != bs * getattr(spec, "draft_token_num", 0):
                return None
        elif mode.is_draft_extend_v2():
            if rows % bs:
                return None
        elif not (
            mode.is_decode() and spec is not None and spec.is_draft_input() and rows == bs
        ):
            return None
        if (
            getattr(pool, "csa_dcp_size", 1) != 1
            or not pool.csa_indexer_p128
            or self.n_heads != 64
            or self.head_dim != 128
            or self.q_lora_rank % 128
            or type(self.wq_b) is not ReplicatedLinear
            or self.wq_b.bias is not None
        ):
            return None
        from sglang.kernels.ops.attention.csa import glm_csa_graph_ops
        from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant

        weight = self.wq_b.weight
        if (
            glm_csa_graph_ops.index_q_impl() == "tilelang"
            and get_capture_attention_variant() != "csa_all"
            and weight.shape == (8192, self.q_lora_rank)
            and weight.dtype == torch.bfloat16
            and weight.device == x.device
            and weight.is_contiguous()
            and glm_csa_graph_ops.is_nd(weight)
        ):
            return weight
        return None

    def _project_q_mxfp8(self, x, qr, fuse_q):
        if fuse_q and type(self.wq_b) is ReplicatedLinear and self.wq_b.bias is None:
            from sglang.kernels.ops.attention.csa import glm_csa_graph_ops
            from sglang.kernels.ops.gemm.npu_deep_gemm import can_use_npu_bf16_gemm

            weight = self.wq_b.weight
            if (
                self.n_heads == 64
                and self.head_dim == 128
                and qr.shape == (96, self.q_lora_rank)
                and weight.shape == (8192, self.q_lora_rank)
                and self.q_lora_rank % 128 == 0
                and qr.is_contiguous()
                and can_use_npu_bf16_gemm(qr, weight)
                and glm_csa_graph_ops.is_nd(qr, weight)
            ):
                project = glm_csa_graph_ops.tilelang_index_q_kernel(self.q_lora_rank)
                if project is not None:
                    # Never retry a failed device launch on another backend.
                    result = project(qr, weight)
                    print_info_once(
                        f"CSA Indexer Wq_b MXFP8 impl=tilelang T=96 K={self.q_lora_rank}"
                    )
                    return result

                from triton.compiler.errors import CompilationError

                try:
                    result = glm_csa_graph_ops.project_q_mx(qr, weight)
                    print_info_once("CSA fused Indexer Wq_b MXFP8 enabled impl=triton")
                    return result
                except CompilationError as exc:
                    print_info_once(f"CSA Indexer Q fusion unavailable: {exc}")
        q, _ = self._project_indexer_linear(self.wq_b, qr)
        return self._quantize_q(q.view(x.shape[0], self.n_heads, self.head_dim), x)

    def _projections_mxfp8(
        self, x: torch.Tensor, qr: torch.Tensor, fuse_q=False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Query, MX row-major scales and weights for the ``mxfp8_mqa`` score.

        The MXFP8 analogue of :meth:`_projections`.  ``q`` is quantized to
        ``float8_e4m3fn`` per MX group with E8M0 scales via ``dynamic_mx_quant``
        with ``scale_alg=1`` (the ``ceil(log2(amax/448))`` recipe ``mxfp8_mqa``
        was validated against).  The per-head ``weights`` are kept BF16 and the
        ``softmax_scale * n_heads**-0.5`` factor is passed separately as the
        host ``weight_scale``: the v4 decode kernel requires BF16 weights plus
        a host scale (it applies ``float(w) * weight_scale`` in-kernel), and
        ``weights_proj`` already emits BF16, so ``float(w) * scale`` is the same
        FP32 product the previous FP32 path computed.

        Returns:
            ``(q_fp8, q_scale, weights, weight_scale)``: ``q_fp8`` is
            ``[T, n_heads, head_dim]`` e4m3; ``q_scale`` is row-major
            ``[T*n_heads, 4]`` uint8 (4 UE8M0 bytes per MX vector, the v4
            zero-copy layout ``score_paged`` reads directly via MTE2
            ``dn2nz``); ``weights`` is ``[T, n_heads]`` bf16;
            ``weight_scale`` is the host FP32 ``softmax_scale * n_heads**-0.5``.
        """
        if fuse_q:
            q_fp8, q_scale = self._project_q_mxfp8(x, qr, True)
        else:
            q, _ = self._project_indexer_linear(self.wq_b, qr)
            q = q.view(x.shape[0], self.n_heads, self.head_dim)
        weights, _ = self._project_indexer_linear(self.weights_proj, x)
        weight_scale = self.softmax_scale * self.n_heads**-0.5
        weights = weights.to(torch.bfloat16)
        if not fuse_q:
            q_fp8, q_scale = self._quantize_q(q, x)
        return q_fp8, q_scale, weights, weight_scale

    def _quantize_q(
            self, q: torch.Tensor, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # Step 1: MX-quantize the query rows to e4m3 and the operator's
        # row-major uint8 scale codes.  Done inline (one ``dynamic_mx_quant``
        # launch, no host-side transpose) rather than through a helper, to keep
        # the hot decode path down to a single quant kernel.
        from sgl_kernel_npu.operators import quant as _npu_quant

        dim = self.head_dim
        mx_block = 32
        if dim % mx_block != 0 or dim // mx_block != 4:
            raise ValueError(
                f"mxfp8_qa expects head_dim 128 (4 groups of {mx_block}), got {dim}"
            )
        rows = q.reshape(-1, dim)  # [T*n_heads, dim]
        # ``scale_alg=1`` is the ceil(log2(amax/448)) E8M0 recipe ``mxfp8_mqa``
        # was validated against; ``scale_alg=0`` rounds and diverges.
        q_fp8_flat, scale = _npu_quant.dynamic_mx_quant(
            rows, dst_type=torch.float8_e4m3fn, scale_alg=1
        )  # q_fp8 [N, dim] e4m3; scale [N, 4] uint8 (4 groups of 32)
        # v4 takes the row-major ``[..., 4]`` uint8 scales as-is (MTE2
        # ``dn2nz`` zero-copy).  ``dynamic_mx_quant`` already yields them
        # group-major per vector, so a plain reshape/view is all that is needed
        # -- no ``[2, N]`` plane transpose, no extra copy.
        q_scale = scale.reshape(rows.shape[0], -1).contiguous()
        q_fp8 = q_fp8_flat.view(x.shape[0], self.n_heads, dim)
        return q_fp8, q_scale

    def _projections_mxfp8_dual(
            self,
            x: torch.Tensor,
            qr: torch.Tensor,
            visible: torch.Tensor,
            num_block_wide: int,
        fuse_q=False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        cur = torch.npu.current_stream()
        side = _indexer_side_stream()
        side.wait_stream(cur)
        with torch.npu.stream(side):
            weights, _ = self._project_indexer_linear(self.weights_proj, x)
            weights = weights.to(torch.bfloat16)
            if num_block_wide > 0:
                visible = visible.clamp(max=num_block_wide)

        q_fp8, q_scale = self._project_q_mxfp8(x, qr, fuse_q)
        weight_scale = self.softmax_scale * self.n_heads ** -0.5
        cur.wait_stream(side)
        return q_fp8, q_scale, weights, visible, weight_scale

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

    def forward_npu_batched(
        self,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        positions: torch.Tensor,
        key_view: torch.Tensor,
        block_tables: list,
        block_counts: list,
        lens: list,
        ratio: int,
        bucket_size: int = 8,
        buckets: Optional[list] = None,
    ) -> torch.Tensor:
        """One fused ranking call per bucket of requests.

        The operator still needs one batch entry per query token -- its causal
        cut differs per token -- but the query/weight projection and the
        operator launch are shared across a bucket of requests instead of
        repeated once per request.  ``block_tables`` holds each request's key
        page indices (``pool.indexer_page_table``) and ``block_counts`` its
        compressed block count ``N_i``: the table is page-indexed, while the
        operator's ``key_lens`` is in compressed blocks.  A request's table is
        padded to its bucket's ``P_max`` and blocks past its own ``N_i`` are
        masked by ``key_lens``.

        Requests are bucketed by page count (sorted, ``bucket_size`` per
        bucket) so a short-prefix request is not padded to a long-prefix
        request's table -- that padding is the one cost batching could
        otherwise add.

        Returns ``[T, index_topk]`` long block ids **relative to each request's
        history** (``0..N_i-1``), ``-1`` for unused lanes.  The caller adds the
        raw-window offset.
        """
        T = q.shape[0]
        out = torch.full(
            (T, self.index_topk), -1, dtype=torch.long, device=q.device
        )
        if T == 0:
            return out

        if buckets is not None:
            # Prebuilt once per forward by ``GlmCsaMetadata.update_prefill``:
            # the page table / causal key length / row gather are layer
            # independent, so only this layer's q/weights select remains here.
            for b in buckets:
                row_idx = b["row_idx"]
                key_lens = b["key_lens"]
                topk_idx = compressed_block_topk(
                    query=q.index_select(0, row_idx),
                    key_view=key_view,
                    weights=weights.index_select(0, row_idx),
                    flat_block_table=b["flat_block_table"],
                    cu_seqlens_q=b["cu_seqlens_q"],
                    key_lens_per_query=key_lens,
                    topk=min(self.index_topk, b["nblk_max"]),
                )
                topk_idx.masked_fill_(topk_idx >= key_lens.unsqueeze(1), -1)
                out[row_idx] = self._pad_topk(
                    topk_idx.to(torch.long), self.index_topk
                )
            return out

        starts = []
        off = 0
        for L in lens:
            starts.append(off)
            off += L
        # Group similar page counts so the per-bucket table width stays close
        # to each request's own table.
        order = sorted(range(len(lens)), key=lambda i: block_tables[i].shape[0])
        for b0 in range(0, len(order), bucket_size):
            bucket = order[b0 : b0 + bucket_size]
            page_max = max(block_tables[i].shape[0] for i in bucket)
            nblk_max = max(block_counts[i] for i in bucket)
            if page_max == 0 or nblk_max == 0:
                continue
            rows = []
            row_idx = []
            key_lens = []
            for i in bucket:
                L = lens[i]
                n_i = block_counts[i]
                p_i = block_tables[i].shape[0]
                bt = block_tables[i]
                if p_i < page_max:
                    bt = torch.cat([bt, bt.new_zeros(page_max - p_i)])
                # All tokens of a request share its page table; the operator's
                # per-token causal cut comes from key_lens below.  Padded pages
                # sit past ceil(key_lens / block_size), so they are never read.
                rows.append(bt.unsqueeze(0).expand(L, page_max))
                row_idx.append(
                    torch.arange(starts[i], starts[i] + L, device=q.device)
                )
                pos_i = positions[starts[i] : starts[i] + L]
                key_lens.append(
                    ((pos_i + 1) // ratio).clamp(max=n_i).to(torch.int32)
                )
            flat_block_table = torch.cat(rows, dim=0).contiguous()
            row_idx = torch.cat(row_idx)
            key_lens = torch.cat(key_lens)

            topk_idx = compressed_block_topk(
                query=q.index_select(0, row_idx),
                key_view=key_view,
                weights=weights.index_select(0, row_idx),
                flat_block_table=flat_block_table,
                cu_seqlens_q=torch.arange(
                    1, row_idx.numel() + 1, dtype=torch.int32, device=q.device
                ),
                key_lens_per_query=key_lens,
                topk=min(self.index_topk, nblk_max),
            )
            # ``compressed_block_topk`` returns a fresh tensor, so the mask can
            # be applied in place: this drops the ``full_like`` + ``where``
            # pair (two extra kernels per bucket) for one ``masked_fill_``.
            topk_idx.masked_fill_(topk_idx >= key_lens.unsqueeze(1), -1)
            out[row_idx] = self._pad_topk(
                topk_idx.to(torch.long), self.index_topk
            )
        return out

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

        * ``csa_indexer.o`` —the self-contained OpenTileIR fused operator,
          usable only on the initial prefill (``prefix_len == 0``) where the
          full sequence's raw hidden states are available.  Selected by
          ``SGLANG_GLM_CSA_INDEXER_IMPL=opentile``.
        * ``lightning_indexer`` —scores pre-compressed blocks from the pool
          (``key_view`` + ``block_table``); used for decode / chunked-prefill.
        * eager PyTorch —the reference path, always correct.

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
            and self.use_indexer_opentile()
        ):
            num_blocks = L // ratio
            if num_blocks == 0:
                return torch.full(
                    (L, self.index_topk), -1, dtype=torch.long, device=x.device
                )
            topk_idx = self.forward_indexer_opentile(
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
        key_lens: torch.Tensor = None,
        cu_seqlens_q: torch.Tensor = None,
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

        ``key_lens`` and ``cu_seqlens_q`` are layer-independent per-forward
        tensors the CSA backend builds once (``GlmCsaMetadata``).  When
        passed, they are used as-is instead of being rebuilt here for every
        CSA layer.
        """
        L = x.shape[0]
        width = min(self.index_topk, num_blocks)
        q, weights = self._projections(x, qr, fused=True)

        # Causal visibility: block b is visible to query t iff
        # (pos_t + 1) >= ratio * (b + 1), the rule _project_and_score masks with.
        # One request per query row: the operator ties each key length to one
        # query span, so every token gets its own batch entry and its own
        # causal cut -- which is exactly the per-query mask GLM-CSA needs.
        if key_lens is None:
            key_lens = ((positions + 1) // ratio).clamp(max=num_blocks).to(
                torch.int32
            )
        # TND cumulative query lengths, no leading zero: the operator's batch
        # count is this array's length, so it must be L, one token per entry.
        if cu_seqlens_q is None:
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
        # index the KV pool.  ``topk_idx`` is the indexer operator's fresh
        # output (no aliasing), so an in-place fill saves the ``FullLike`` +
        # ``SelectV2`` a ``torch.where`` would cost per layer.
        topk_idx.masked_fill_(topk_idx >= key_lens.unsqueeze(1), -1)
        return self._pad_topk(topk_idx.to(torch.long), self.index_topk)

    def forward_npu_mxfp8(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        fused_cache: torch.Tensor,
        block_table: torch.Tensor,
        row_request: torch.Tensor,
        ratio: int,
        visible: Optional[torch.Tensor] = None,
        logits_out: Optional[torch.Tensor] = None,
        mode: str = "auto",
        *,
        safe_end: Optional[torch.Tensor] = None,
        fuse_q: bool = False,
        stream_topk: bool = False,
        projected_weights: Optional[torch.Tensor] = None,
        projected_q: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fused ranking through ``mxfp8_mqa`` (v4 single-kernel scorer).

        The MXFP8 counterpart of :meth:`forward_npu`: the indexer cache is the
        row-interleaved ``uint8`` buffer (``pool.indexer_key_view``), and the
        score runs through the v4 ``mxfp8_mqa.score_paged`` followed by a
        ``deep_select.topk`` over the request-relative block ids.

        The v4 kernel needs **no workspace**: it reads the physical pages
        directly (MTE2 strided ND/NZ) in one TileLang launch, and ``grid`` is
        left at its default so the device's real ``cube_core_num`` is queried
        (28, 32, ...), instead of the old fixed ``grid=32``.

        Args:
            x, qr: hidden states and the q-LoRA projection input.
            positions: ``[T]`` absolute position per query row.
            fused_cache: ``[pages, 128, 1, 132]`` (or ``144``) uint8
                row-interleaved indexer cache, passed straight from the pool.
            block_table: ``[B, tw]`` int32 **request-level** page table (row ``r``
                is request ``r``'s pages, column ``lp`` covers its blocks
                ``lp*128 .. lp*128+127``).  A row-sliced (strided) view is fine.
            row_request: ``[T]`` int32 request index of each query row.
            ratio: compression ratio (``2``).
            visible: optional ``[T]`` int32 visible block count per row; derived
                from ``positions`` when omitted.  Clamped to the table's block
                span so ``deep_select.topk``'s ``end`` never exceeds ``width``.
            logits_out: optional preallocated ``[T, pitch]`` fp32 score buffer
                (``mxfp8_logits_pitch(tw * 128)``) kept fixed across graph
                replay; reused by ``deep_select.topk`` zero-copy when its row
                stride is continuous (the v4 recommendation).
            mode: ``"auto"`` / ``"prefill"`` / ``"decode"``.  v7 routes a
                uniform ``q_per_req`` in ``[1, 8]`` to ``decode_membound``
                (Q<=2) or ``decode_computebound`` (Q>=3); wider or non-uniform
                batches use ``prefill``.

        Returns:
            ``[T, index_topk]`` long block ids relative to each request's
            history (``0..visible-1``), ``-1`` for unused lanes.
        """
        num_blocks_wide = int(block_table.shape[1]) * 128
        if visible is None:
            visible = ((positions + 1) // ratio).to(torch.int32)
        # ``visible`` (the top-k ``end``) must never exceed the score width: a
        # row's reachable block count is capped by the table's block span.
        # ``clamp`` (out-of-place) is used, not ``clamp_``: ``visible`` may be a
        # shared ``meta.indexer_key_lens`` view the caller reuses (clamping it in
        # place would corrupt the bf16 indexer path that shares the buffer).
        if projected_weights is not None or projected_q is not None:
            if safe_end is None and num_blocks_wide > 0:
                visible = visible.clamp(max=num_blocks_wide)
            q_fp8, q_scale = (
                projected_q if projected_q is not None else self._project_q_mxfp8(x, qr, fuse_q)
            )
            if projected_weights is None:
                weights, _ = self._project_indexer_linear(self.weights_proj, x)
                weights = weights.to(torch.bfloat16)
            else:
                weights = projected_weights
            weight_scale = self.softmax_scale * self.n_heads**-0.5
        elif (
            envs.SGLANG_GLM_CSA_INDEXER_DUAL_STREAM.get()
            and _is_npu_stream_capturing()
        ):
            (
                q_fp8,
                q_scale,
                weights,
                visible,
                weight_scale,
            ) = self._projections_mxfp8_dual(
                x, qr, visible, num_blocks_wide if safe_end is None else 0, fuse_q
            )
        else:
            if safe_end is None and num_blocks_wide > 0:
                visible = visible.clamp(max=num_blocks_wide)
            q_fp8, q_scale, weights, weight_scale = self._projections_mxfp8(x, qr, fuse_q)
        topk = min(self.index_topk, num_blocks_wide)
        if stream_topk and all(
            t.is_contiguous() for t in (q_fp8, q_scale, weights, row_request, visible)
        ):
            from sglang.kernels.ops.attention.csa.glm_csa_graph_ops import score_select
            from triton.compiler.errors import CompilationError

            try:
                indices = score_select(
                    q_fp8, q_scale.view(torch.uint8), weights, fused_cache,
                    block_table, row_request, visible, weight_scale, topk,
                )
                print_info_once("CSA streaming MQA TopK enabled")
                return indices
            except CompilationError as exc:
                print_info_once(f"CSA streaming TopK unavailable: {exc}")
        # v4: ``score_paged``/``deep_select.topk`` read the preallocated
        # continuous buffer zero-copy.  When the caller does not hand one over
        # (eager path without a capture-fixed scratch), allocate exactly the
        # padded pitch here rather than allocating, then slicing, the width-only
        # ``logits[:, :width]`` view.
        if logits_out is None and num_blocks_wide > 0:
            logits_out = torch.empty(
                (x.shape[0], mxfp8_logits_pitch(num_blocks_wide)),
                dtype=torch.float32,
                device=x.device,
            )
        topk_idx = compressed_block_topk_mxfp8(
            q=q_fp8,
            q_scale=q_scale,
            weights=weights,
            fused_cache=fused_cache,
            block_table=block_table,
            row_request=row_request.to(torch.int32),
            visible=visible.to(torch.int32),
            safe_end=safe_end,
            topk=topk,
            weight_scale=weight_scale,
            logits_out=logits_out,
            mode=mode,
        )
        # compressed_block_topk_mxfp8 already hides the dummy column.
        # Pad to ``index_topk`` only when the page span was narrower.
        return self._pad_topk(topk_idx, self.index_topk)

    def forward_indexer_opentile(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        ratio: int,
        num_blocks: int,
        cu_seqlens: Optional[torch.Tensor] = None,
        base_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fused ranking through the self-contained ``csa_indexer.o`` operator.

        Unlike :meth:`forward_npu` (which reads pre-compressed blocks from the
        pool), this path feeds the **raw** hidden states and lets the operator
        project + compress + score + top-k internally using its own compressor
        weights.  It therefore needs the full sequence's ``x`` / ``qr``, which
        is only available on the initial prefill (``prefix_len == 0``).

        ``x`` / ``qr``:  ``[T, hidden]`` / ``[T, q_lora_rank]`` for the packed
                         sequence(s) (the caller's ``x_i`` on initial prefill).
        ``ratio``:       compression ratio (``2`` for GLM-CSA).
        ``num_blocks``:  ``T // ratio`` compressed blocks (unused by the operator
                         directly, but kept for signature symmetry with
                         :meth:`forward_npu` and future validation).
        ``cu_seqlens``:  ``[B+1]`` int32 segment boundaries.  Omitted for the
                         single-request case (``[0, T]``).
        ``base_offsets``: ``[B]`` int64 compressed-block base offset per segment
                         in the operator's packed workspace.  Omitted for the
                         single-request case (``[0]``); :meth:`forward_indexer_opentile_batched`
                         derives it from the segment lengths.

        Returns ``[T, index_topk]`` int64 compressed block ids
        (``0..num_blocks-1``), ``-1`` for unused lanes -- the same *set* contract
        as :meth:`forward_npu`; the caller adds the raw-window offset.
        """
        T = x.shape[0]
        if cu_seqlens is None:
            # Single request, full sequence: B=1, cu_seqlens=[0, T].
            cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=x.device)
        if base_offsets is None:
            base_offsets = torch.zeros(
                cu_seqlens.numel() - 1, dtype=torch.long, device=x.device
            )

        topk_idx = compressed_block_topk_indexer_opentile(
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

    def forward_indexer_opentile_batched(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        lens: torch.Tensor,
        ratio: int,
    ) -> torch.Tensor:
        """Batched initial-prefill ranking through ``csa_indexer.o``.

        ``x`` / ``qr`` are the packed query rows of ``B`` initial-prefill
        requests (each with no cached prefix), ``lens`` their row counts as an
        int32 device tensor.  The operator compresses every segment from its own
        raw hidden states, so the segments' compressed blocks are laid out
        contiguously in its workspace: ``base_offsets`` is the cumulative
        complete-block count.  The returned ids stay request-local
        (``0..nblk_i-1``), the same contract as the single-request call.

        Only requests whose whole sequence is in ``x`` may be included; a
        chunked-prefill request (``prefix_len > 0``) still needs the per-request
        fallback in :meth:`forward`.
        """
        B = lens.shape[0]
        if B == 0:
            return torch.full(
                (0, self.index_topk), -1, dtype=torch.long, device=x.device
            )
        lens_i32 = lens.to(torch.int32)
        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=x.device)
        cu_seqlens[1:] = torch.cumsum(lens_i32, dim=0)
        # Complete blocks per segment; the operator only compresses whole
        # ratio-token blocks, so a trailing partial block is not counted.
        nblk = (lens_i32 // ratio).to(torch.long)
        base_offsets = torch.cumsum(nblk, dim=0) - nblk
        return self.forward_indexer_opentile(
            x=x,
            qr=qr,
            ratio=ratio,
            num_blocks=0,
            cu_seqlens=cu_seqlens,
            base_offsets=base_offsets,
        )


class GlmCsaAttention(nn.Module):
    """CSA full-attention layer for GLM-CSA.

    Owns the learnable projections (``wq_a`` / ``wq_b`` / ``compressor`` /
    ``indexer`` / ``wo_a`` / ``wo_b``) and runs the query / output projections
    in :meth:`forward`.  The attention *compute* — compressor dispatch, indexer
    call, raw-window gather, SFA / torch attention, and the per-forward graph
    metadata — is delegated to
    :class:`sglang.srt.layers.attention.glm_csa_backend.GlmCsaAttnBackend`,
    following the same split as the upstream ``sglang-glm-5.5`` patch.

    The backend is stateless aside from a class-level graph-metadata cache, so
    every CSA layer in the process shares one metadata buffer per
    ``(batch_size, dn)`` shape.  CSA layers call the static compute methods
    directly (``GlmCsaAttnBackend.forward``); the framework creates a wrapper
    instance for the metadata lifecycle via :func:`attn_backend_wrapper`.
    """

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

        # Publish the (config-wide) constants to the CSA attention backend so
        # its prepare_graph_metadata classmethod can build the shared metadata
        # without a layer instance. All CSA layers share the same
        # ratio / raw_width.
        from sglang.srt.layers.attention.glm_csa_backend import GlmCsaAttnBackend

        GlmCsaAttnBackend.configure(
            self.compress_ratio,
            self.raw_width,
            int(os.environ.get("SGLANG_GLM_CSA_GRAPH_MAX_NBLK", "4096")),
        )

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

        # With DCP the decode merge gathers every TP rank's partial for the
        # whole head group, so the sink must be the full head vector on every
        # rank instead of a TP shard (avoids a per-forward all-gather).
        self._dcp_sink_full = bool(parallel.dcp_enabled)
        sink_heads = self.n_heads if self._dcp_sink_full else self.n_local_heads
        self.attn_sink = nn.Parameter(torch.empty(sink_heads, dtype=torch.float32))
        if not self._dcp_sink_full:
            set_weight_attrs(
                self.attn_sink,
                {
                    "weight_loader": sharded_weight_loader(
                        0, parallel_group="attn_tp"
                    )
                },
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
        self._wo_a_fp32_cache: Optional[torch.Tensor] = None
        self._attn_sink_fp32_cache: Optional[torch.Tensor] = None
        self._comp_cache_view_cache = None
        self._comp_cache_view_pool = None

    def _wo_a_fp32(self) -> torch.Tensor:
        """fp32 ``wo_a`` view, cached to avoid a per-step bf16->fp32 copy."""
        cache = self._wo_a_fp32_cache
        if cache is None or cache.device != self.wo_a.weight.device:
            cache = self.wo_a.weight.view(
                self.n_local_groups, self.o_lora_rank, self.per_group_dim
            ).float()
            self._wo_a_fp32_cache = cache
        return cache

    def _wo_a_native(self) -> torch.Tensor:
        """``wo_a`` view in its native (bf16) dtype, cached across steps."""
        cache = self._wo_a_fp32_cache
        if cache is None or cache.device != self.wo_a.weight.device:
            cache = self.wo_a.weight.view(
                self.n_local_groups, self.o_lora_rank, self.per_group_dim
            ).to(self.wo_a.weight.dtype)
            self._wo_a_fp32_cache = cache
        return cache

    def _wo_a_einsum(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``einsum('lgd,grd->lgr', x, wo_a)``.

        By default the einsum runs fully in native bf16, matching the reference
        implementation (which does ``wo_a.to(out.dtype)``): the checkpoint stores
        ``wo_a`` as BF16, so upcasting to fp32 only slows the GEMM down.
        Set ``SGLANG_CSA_WOA_FP32=1`` to force the legacy fp32 upcast path.
        """
        if os.environ.get("SGLANG_CSA_WOA_FP32", "").strip().lower() in ("1",):
            return torch.einsum("lgd,grd->lgr", x.float(), self._wo_a_fp32())
        return torch.einsum("lgd,grd->lgr", x, self._wo_a_native())

    def _attn_sink_fp32(self) -> torch.Tensor:
        """fp32 contiguous ``attn_sink``, cached across steps.

        The SFA operator wants a flat fp32 sink; converting it per layer is a
        needless copy of a small but constant tensor.
        """
        cache = self._attn_sink_fp32_cache
        if cache is None or cache.device != self.attn_sink.device:
            cache = (
                self.attn_sink.detach().to(torch.float32).reshape(-1).contiguous()
            )
            self._attn_sink_fp32_cache = cache
        return cache

    def _publish_csa_ring(self, forward_batch, pool) -> None:
        """Publish this layer's CSA ring after the output projection.

        Runs the checkpoint publish once the layer's result is final, so its
        slot bookkeeping overlaps ``wv_fused`` instead of sitting between SFA
        and the projection.  Decode/replay keeps its own hook
        (``track_csa_rings_after_replay``), so it is skipped here.
        """
        from sglang.srt.layers.attention.glm_csa_backend import GlmCsaAttnBackend
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
            or get_is_capture_mode()
        ):
            return
        GlmCsaAttnBackend.track_csa_ring_for_layer_id(
            self.layer_id, forward_batch, pool
        )

    def _comp_cache_view(self, pool):
        """Cached ``pool.comp_cache_view(layer_id)`` view (layer constant)."""
        if self._comp_cache_view_pool is not pool:
            self._comp_cache_view_cache = pool.comp_cache_view(self.layer_id)
            self._comp_cache_view_pool = pool
        return self._comp_cache_view_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        **kwargs,
    ) -> torch.Tensor:
        skip_decode_attn = os.environ.get("SKIP_DECODE_ATTN", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if forward_batch.forward_mode.is_idle() or (
            skip_decode_attn
            and (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
        ):
            return hidden_states.new_empty(
                (hidden_states.shape[0], self.hidden_size)
            )
        if hidden_states.shape[0] == 0:
            return hidden_states

        if os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG"):
            import datetime as _dt

            with open("/tmp/csa_entry.log", "a") as _f:
                _f.write(
                    f"{_dt.datetime.now().isoformat()} pid={os.getpid()} "
                    f"ENTRY L{getattr(self, 'layer_id', '?')} "
                    f"mode={forward_batch.forward_mode} "
                    f"T={hidden_states.shape[0]}\n"
                )

        x = hidden_states
        # SGLANG_GLM_USE_GLM_CSA_Q_PROLOG=1 (default on) replaces the whole 12-op Q path
        # below with one Ascend C fused kernel: DynamicMxQuant -> wq_a MXFP8 GEMM ->
        # q_norm -> DynamicMxQuant -> wq_b MXFP8 GEMM -> unit RMSNorm over head_dim.
        # glm_csa_q_prolog() returns None whenever the kernel is unavailable, keeping this
        # chain as the fallback (see sglang/srt/models/glm_csa_q_prolog_ops.py).
        from sglang.srt.models.glm_csa_q_prolog_ops import (
            glm_csa_q_prolog,
            q_prolog_debug_ab_enabled,
            q_prolog_debug_compare,
            q_prolog_debug_stats,
        )

        _q_layer_id = getattr(self, "layer_id", None)
        _q_mode = getattr(forward_batch, "forward_mode", None)
        pool = get_token_to_kv_pool()
        index_weight = (
            self.indexer.prolog_index_weight(x, forward_batch, pool)
            if self.head_dim == 512 and x.device.type == "npu"
            else None
        )
        prolog_out = glm_csa_q_prolog(self, x, forward_batch, index_weight=index_weight)
        projected_q = None
        if prolog_out is not None:
            q, q_lora = prolog_out[:2]
            if len(prolog_out) == 4:
                projected_q = prolog_out[2:]
        else:
            q_lora, _ = self.wq_a(x)
            q_lora = self.q_norm(q_lora)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            # Keep the fp32 reduction used by the reference model; a bf16 fused
            # rms_norm shifts the attention logits enough to change greedy output.
            q = _rms_unit_norm(q, self.eps)

        assert isinstance(pool, GlmCsaTokenToKVPool), (
            "GLM-CSA requires the GlmCsaTokenToKVPool; got "
            f"{type(pool).__name__}"
        )

        # Delegate the attention compute (compressor dispatch, indexer call,
        # raw-window gather, SFA / torch attention, graph metadata) to the
        # CSA attention backend. Returns [T, n_local_heads, head_dim].
        from sglang.srt.layers.attention.glm_csa_backend import GlmCsaAttnBackend

        from sglang.kernels.ops.attention.csa import glm_csa_graph_ops

        result = GlmCsaAttnBackend.forward(
            self, q, x, q_lora, positions, forward_batch, pool,
            projected_q=projected_q,
            defer_ghost=(
                x.shape[0] == 96
                and forward_batch.forward_mode.is_target_verify()
                and glm_csa_graph_ops.enabled("FUSE_WO_GHOST")
            ),
        )
        out, ghost = result if isinstance(result, tuple) else (result, None)
        _attn_pre = out

        # Output projection (shared by the graph and eager paths).
        # Fused wa->wo path (SGLANG_GLM_CSA_FUSED_WA_WO, default ON): one
        # v41f_wv_o_proj kernel replaces the einsum + dynamic MX quant + wo_b
        # MXFP8 GEMM chain below.  Returns None when unsupported (old deep_gemm
        # build, sharded groups, non-mxfp8 wo_b), keeping the eager chain.
        from sglang.srt.models.glm_csa_fused_wv_o_proj import use_fused_output_proj

        fused = use_fused_output_proj(self, out, ghost=ghost)
        if fused is not None:
            self._publish_csa_ring(forward_batch, pool)
            return fused

        out = out.reshape(-1, self.n_local_heads * self.head_dim)
        out = out.view(-1, self.n_local_groups, self.per_group_dim)
        out = self._wo_a_einsum(out)
        out = out.to(hidden_states.dtype)
        out = out.reshape(-1, self.n_local_groups * self.o_lora_rank)
        out, _ = self.wo_b(out)
        if (
            os.environ.get("SGLANG_GLM_CSA_VERIFY_DEBUG")
            and forward_batch.forward_mode.is_target_verify()
        ):
            import datetime as _dt

            try:
                def _st(t):
                    if t is None:
                        return "none"
                    f = t.float()
                    nn = int(torch.isnan(f).sum())
                    return (
                        f"{tuple(t.shape)} nan={nn} "
                        f"absmax={float(f.abs().max()):.4g} "
                        f"absmean={float(f.abs().mean()):.4g}"
                    )

                with open("/tmp/csa_nan.log", "a") as _f:
                    _f.write(
                        f"{_dt.datetime.now().isoformat()} pid={os.getpid()} "
                        f"NAN layer={getattr(self, 'layer_id', '?')} "
                        f"x[{_st(hidden_states)}] q[{_st(q)}] "
                        f"attnout[{_st(_attn_pre)}] int[...] "
                        f"wo_b_out[{_st(out)}]\n"
                    )
            except Exception as _e:  # noqa: BLE001
                with open("/tmp/csa_nan.log", "a") as _f:
                    _f.write(f"ERR {_e}\n")
        self._publish_csa_ring(forward_batch, pool)
        return out
