# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.2-Flash in SGLang.

The model is the Kimi-K3 hybrid stack with two changes:

* the full-attention layers are NoPE multi-query attention (one KV head of
  width 256) whose KV is selected block-sparsely (MoBA), instead of MLA;
* the KDA layers project from a small "latent" produced by ``c_proj`` rather
  than directly from the residual stream.

Everything else is shared with Kimi-K3 and reuses the existing SGLang modules:

* ``KimiLinearConfig`` (``srt/configs/kimi_linear.py``) for the text config, so
  the hybrid-cache / KDA state plumbing (``mamba2_cache_params``) is unchanged;
* ``srt/layers/attn_residual.py`` for the attention-residual stream;
* ``RadixLinearAttention`` (KDA kernels, incl. the Ascend backend) and
  ``RadixAttention`` (dense attention backends);
* ``srt/models/kimi_k3_vl.py`` for the MoonViT3d tower and its projector;
* ``srt/models/kimi_k3.py::KimiK3ForConditionalGeneration`` for the upstream
  multimodal plumbing (processor output, placeholder padding, weight streaming).

MoBA routing
------------
A query at position ``p`` reads its own KV block ``p // block_size`` densely
and the ``topk - 1`` best-scoring earlier blocks, where a block's score is the
dot product of the query with the mean of the block's keys. For contexts up to
``topk * block_size`` tokens every earlier block is selected, so the sparse
path is *exactly* dense causal attention there and the dense backend is used.
Above that window the selection is materialized with
:meth:`KimiK32FlashMobaAttention._sparse_attention`; see the notes there about
graph capture.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from typing import Optional

import torch
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.srt.configs.kimi_k32_flash import KimiK32FlashConfig, KimiK32FlashTextConfig
from sglang.srt.distributed import divide
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import get_prefix_cache_row_bound
from sglang.srt.layers.attention.graph_utils import (
    padded_extend_real_tokens,
    real_rows_scope,
)
from sglang.srt.layers.attn_residual import AttnResidual
from sglang.srt.layers.cp.utils import (
    cp_gather_full_sequence_states,
    cp_shard_hidden_states,
    get_cp_strategy,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration
from sglang.srt.models.kimi_k3_vl import KimiK3MultiModalProjector, KimiK3VisionTower
from sglang.srt.models.kimi_k32_flash_moba import (
    MOBA_TOPK,
    build_moba_page_table,
    ensure_moba_route_cache,
    moba_block_sparse_attention,
    moba_request_slices,
    rebuild_moba_route_keys,
    reorder_moba_query,
    select_moba_blocks,
    update_moba_route_cache,
    update_moba_route_cache_graph_safe,
)
from sglang.srt.models.llama import LlamaMLP
from sglang.srt.models.transformers import maybe_prefix
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    linear_attn_parallel_group,
    linear_attn_tp_size,
    should_skip_vision_tower,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.common import LazyValue
from torch import nn

_QUANT_TENSOR_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_inv",
    ".input_scale",
    ".weight_packed",
    ".weight_zero_point",
)

__all__ = [
    "KimiK32FlashForCausalLM",
    "KimiK32FlashForConditionalGeneration",
]

logger = logging.getLogger(__name__)

_MOBA_SPARSE_MODES = ("auto", "dense", "sparse")
# The checkpoint's full-attention query writes its 256-wide head as a 192-wide
# main part followed (for all heads together) by the 64-wide tail part.
_MOBA_Q_MAIN_DIM = 192
_MOBA_Q_TAIL_DIM = 64


def _moba_sparse_mode() -> str:
    mode = (envs.SGLANG_KIMI_K32_FLASH_MOBA_SPARSE.get() or "auto").strip().lower()
    if mode not in _MOBA_SPARSE_MODES:
        raise ValueError(
            f"SGLANG_KIMI_K32_FLASH_MOBA_SPARSE must be one of "
            f"{_MOBA_SPARSE_MODES}, got {mode!r}."
        )
    return mode


def _configured_context_length(fallback: int) -> int:
    """The served context length, used to decide whether MoBA can ever bite."""
    from sglang.srt.server_args import get_global_server_args

    try:
        context_length = get_global_server_args().context_length
    except Exception:  # server args not initialized (unit tests, offline use)
        context_length = None
    return int(context_length or fallback)


def _a_log_weight_loader(parallel_group):
    """Load KDA ``A_log`` written either 1-D ``[H]`` or legacy ``(1, 1, H, 1)``.

    The parameter keeps the ``(1, 1, local_heads, 1)`` layout the linear-attention
    kernels read; the head shard is picked on the head axis. Placement is frozen
    when the loader is created, like ``sharded_weight_loader``.
    """
    from sglang.srt.layers.linear import resolve_linear_parallel_group

    tp_rank, _ = resolve_linear_parallel_group(parallel_group)

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        shard_size = param.data.shape[2]
        start_idx = tp_rank * shard_size
        if loaded_weight.dim() == 4:
            loaded_weight = loaded_weight.view(loaded_weight.shape[2])
        else:
            loaded_weight = loaded_weight.reshape(-1)
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param.data.copy_(loaded_weight.view(param.data.shape))

    return loader


class KimiK32FlashMoE(nn.Module):
    """Latent MoE: routed experts run on a 2048-wide projection of the hidden
    state, shared experts on the hidden state itself."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        hidden_size = config.hidden_size
        latent_size = config.routed_expert_hidden_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.layer_idx = layer_idx
        self.num_shared_experts = config.num_shared_experts or 0
        a2a_backend = get_moe_a2a_backend()
        if not a2a_backend.is_none() and not a2a_backend.is_ep_a2a():
            raise ValueError(
                "Kimi-K3.2-Flash supports only the EP all-to-all MoE backends "
                f"(deepep/mooncake/mori/ascend_ops/ascend_fuseep/megamoe); got "
                f"{a2a_backend.value}."
            )
        self._ep_a2a = a2a_backend.is_ep_a2a()
        parallel = get_parallel()
        if self._ep_a2a:
            # EP all-to-all gives every rank a token shard. The shared experts
            # therefore run on that shard with replicated weights (the
            # Kimi-K3.1 default), while the routed experts' combine already
            # returns the complete latent and must not all-reduce over TP.
            if parallel.shared_experts_tp_size not in (None, 1):
                raise ValueError(
                    "Kimi-K3.2-Flash supports EP all-to-all only with "
                    "replicated shared experts; leave --shared-experts-tp-size "
                    "unset or 1."
                )
            if parallel.moe_ep_size <= 1 and parallel.tp_size > 1:
                raise ValueError(
                    "Kimi-K3.2-Flash requires --ep-size > 1 with an EP "
                    "all-to-all backend; ep_size=1 would leave the experts "
                    "TP-sharded while skipping their reduction."
                )
            if parallel.moe_tp_size != 1:
                raise ValueError(
                    "Kimi-K3.2-Flash EP all-to-all requires moe_tp_size=1 "
                    "(ep_size * moe_dp_size == tp_size). With expert TP > 1 "
                    "the A2A combine returns only a partial expert output, "
                    "but the model must disable the routed-expert TP "
                    "reduction to avoid double-counting the A2A result."
                )
        elif parallel.shared_experts_tp_size is not None:
            raise ValueError(
                "Kimi-K3.2-Flash independent shared-expert TP is not wired to "
                "this model: without EP A2A the shared experts follow the "
                "standard TP group. Leave --shared-experts-tp-size unset."
            )

        # Router reads the full hidden state and is never quantized. The
        # reference runs this matmul in fp32; keep the logits in fp32 even when
        # the hidden state and the router weight are bf16.
        self.gate = ReplicatedLinear(
            hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )

        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_idx,
            quant_config=quant_config,
            routed_scaling_factor=config.routed_scaling_factor,
            activation=config.hidden_act,
            # The per-expert w1/w3 tensors load into contiguous gate/up halves.
            gate_up_interleaved=False,
            # Without A2A the routed stack reads a reduced latent through
            # RMSNorm, so the experts' TP partials must be summed before
            # routed_expert_norm. Under EP A2A the combine already returns the
            # complete latent, so a second TP reduction would double-count.
            reduce_results=not self._ep_a2a,
            prefix=add_prefix("experts", prefix),
        )
        assert not config.use_grouped_topk, (
            "Kimi-K3.2-Flash routes without expert groups; "
            "use_grouped_topk must stay off."
        )
        self.topk = TopK(
            top_k=config.num_experts_per_token,
            layer_id=layer_idx,
            renormalize=config.moe_renormalize,
            use_grouped_topk=False,
            scoring_func=config.moe_router_activation_func,
            correction_bias=self.gate.e_score_correction_bias,
            quant_config=quant_config,
            routed_scaling_factor=config.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=(
                self.experts.should_fuse_routed_scaling_factor_in_topk
            ),
            # The routed experts consume the standard top-k layout on every
            # backend (the NPU MXFP4 MoE method included).
            output_format=TopKOutputFormat.STANDARD,
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

        if self.num_shared_experts:
            self.shared_experts = LlamaMLP(
                hidden_size=hidden_size,
                intermediate_size=config.moe_intermediate_size
                * self.num_shared_experts,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                # Completed inside the MLP: the shared output is summed with the
                # already-complete routed output. Under EP A2A the rows are a
                # token shard, so the shared experts use replicated weights and
                # need no cross-rank reduction.
                reduce_results=True,
                parallel_group="replicated" if self._ep_a2a else "tp",
                prefix=add_prefix("shared_experts", prefix),
            )
        else:
            self.shared_experts = None

    def get_moe_weights(self):
        from sglang.srt.layers.moe.utils import get_local_expert_weights

        return get_local_expert_weights(self)

    def _router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Router logits in FP32, matching the K3.2 reference.

        CUDA and NPU support BF16 GEMMs with an FP32 output. If that overload
        is unavailable, fall back to an explicit FP32 GEMM rather than silently
        rounding the logits back to BF16 before top-k.
        """
        weight = self.gate.weight
        if hidden_states.dtype == torch.bfloat16 and hidden_states.device.type in (
            "cuda",
            "npu",
        ):
            try:
                return torch.mm(hidden_states, weight.t(), out_dtype=torch.float32)
            except (TypeError, RuntimeError):
                pass
        return torch.mm(hidden_states.float(), weight.float().t())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_size)
        if hidden_states.shape[0] == 0:
            # An idle DP rank (SUM_LEN padding) has no rows; the router and the
            # MoE kernels reject empty batches.
            return hidden_states.view(num_tokens, hidden_size)

        # Which experts each token takes is chosen on the full hidden state.
        router_logits = self._router_logits(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)

        routed = self.routed_expert_down_proj(hidden_states)[0]
        routed = self.experts(routed, topk_output)
        routed = self.routed_expert_up_proj(self.routed_expert_norm(routed))[0]

        if self.shared_experts is not None and hidden_states.shape[0] > 0:
            routed = routed + self.shared_experts(hidden_states)
        return routed.view(num_tokens, hidden_size)


class KimiK32FlashDeltaAttention(nn.Module):
    """KDA layer projected from a latent, with asymmetric K/V head widths."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        kda = config.linear_attn_config
        self.config = config
        self.layer_idx = layer_idx
        self.prefix = prefix
        self.hidden_size = config.hidden_size
        self.head_k_dim = kda["head_dim"]
        self.head_v_dim = kda.get("head_v_dim", self.head_k_dim)
        self.num_heads = kda["num_heads"]
        self.latent_size = kda["latent_dim"]
        self.conv_size = kda["short_conv_kernel_size"]
        self.gate_lower_bound = kda.get("gate_lower_bound", None)
        latent_activation = kda.get("latent_activation", "none")
        latent_norm = kda.get("latent_norm", "rms")
        if latent_activation not in (None, "none", "gelu") or latent_norm not in (
            None,
            "none",
            "rms",
        ):
            raise ValueError(
                f"Unsupported KDA latent projection: activation="
                f"{latent_activation!r}, norm={latent_norm!r}."
            )
        self.latent_act = nn.GELU() if latent_activation == "gelu" else nn.Identity()

        # KDA heads are sharded on the attention-TP group so the mamba state
        # cache and the kernel see the same head count.
        self.head_group = linear_attn_parallel_group()
        self.shard_tp_size = linear_attn_tp_size()
        if self.num_heads % self.shard_tp_size:
            raise ValueError(
                f"KDA num_heads={self.num_heads} must be divisible by the "
                f"attention TP size {self.shard_tp_size}."
            )
        self.local_num_heads = divide(self.num_heads, self.shard_tp_size)

        qk_size = self.num_heads * self.head_k_dim
        v_size = self.num_heads * self.head_v_dim
        self.qk_size = qk_size
        self.v_size = v_size

        # Latent projection: cheap, replicated, and shared by q/k/g/f.
        self.c_proj = ReplicatedLinear(
            self.hidden_size,
            self.latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.c_proj",
        )
        self.latent_norm = (
            RMSNorm(self.latent_size, eps=config.rms_norm_eps)
            if latent_norm == "rms"
            else nn.Identity()
        )

        self.q_proj = ColumnParallelLinear(
            self.latent_size,
            qk_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
            parallel_group=self.head_group,
        )
        self.k_proj = ColumnParallelLinear(
            self.latent_size,
            qk_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_proj",
            parallel_group=self.head_group,
        )
        # v comes from the hidden state, not the latent.
        self.v_proj = ColumnParallelLinear(
            self.hidden_size,
            v_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_proj",
            parallel_group=self.head_group,
        )
        self.g_proj = ColumnParallelLinear(
            self.latent_size,
            v_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.g_proj",
            parallel_group=self.head_group,
        )
        # Forget gate: a replicated low-rank f_a, then a head-sharded f_b.
        self.f_a_proj = ReplicatedLinear(
            self.latent_size,
            self.head_k_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_a_proj",
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_k_dim,
            qk_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_b_proj",
            parallel_group=self.head_group,
        )
        self.b_proj = ColumnParallelLinear(
            self.latent_size,
            self.num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.b_proj",
            parallel_group=self.head_group,
        )

        self.dt_bias = nn.Parameter(
            torch.empty(divide(qk_size, self.shard_tp_size), dtype=torch.float32)
        )
        set_weight_attrs(
            self.dt_bias,
            {
                "weight_loader": sharded_weight_loader(
                    0, parallel_group=self.head_group
                )
            },
        )

        # One packed [q|k|v] short convolution; the kernels slice it back.
        self.conv1d = MergedColumnParallelLinear(
            input_size=self.conv_size,
            output_sizes=[qk_size, qk_size, v_size],
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
            parallel_group=self.head_group,
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(
            self.A_log,
            {"weight_loader": _a_log_weight_loader(self.head_group)},
        )

        # The reference keeps the gated output norm's weight in fp32.
        self.o_norm = FusedRMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation="sigmoid",
            dtype=torch.float32,
        )
        self.o_proj = RowParallelLinear(
            v_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            parallel_group=self.head_group,
            reduce_results=reduce_results,
            # The KDA heads live on the attention-TP group; with DP attention
            # that group is narrower than the global TP group, so the sum must
            # stay inside it.
            use_dp_attention_reduce=(self.head_group == "attn_tp"),
        )

        self.attn = RadixLinearAttention(
            layer_id=self.layer_idx,
            num_q_heads=self.local_num_heads,
            num_k_heads=self.local_num_heads,
            num_v_heads=self.local_num_heads,
            head_q_dim=self.head_k_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_weights=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
        )

    def _project(self, hidden_states: torch.Tensor):
        latent = self.latent_norm(self.latent_act(self.c_proj(hidden_states)[0]))
        q = self.q_proj(latent)[0]
        k = self.k_proj(latent)[0]
        v = self.v_proj(hidden_states)[0]
        gate = self.g_proj(latent)[0]
        forget_gate = self.f_b_proj(self.f_a_proj(latent)[0])[0]
        beta = self.b_proj(latent)[0]
        return torch.cat((q, k, v), dim=-1), beta, forget_gate, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
    ) -> torch.Tensor:
        cp_active = is_cp_active(forward_batch)
        if cp_active:
            # The KDA recurrence and TP output reduction need identical token
            # order on every TP rank. Return only this rank's CP rows.
            hidden_states = cp_gather_full_sequence_states(hidden_states, forward_batch)
        mixed_qkv, beta, forget_gate, norm_gate = self._project(hidden_states)

        # Match the Kimi-K3 gate layout: the recurrence kernels read decode
        # (and DP-relabelled decode) gates as [tokens, heads * k_dim], and
        # extend/verify as [1, tokens, heads, k_dim].
        if not forward_batch.logical_forward_mode.is_decode():
            forget_gate = forget_gate.unflatten(-1, (-1, self.head_k_dim))
            forget_gate = forget_gate.unsqueeze(0)
        beta = beta.unsqueeze(0)

        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=forget_gate,
            b=beta,
        )

        norm_gate = norm_gate.unflatten(-1, (-1, self.head_v_dim))
        core_attn_out = self.o_norm(core_attn_out, norm_gate)
        core_attn_out = core_attn_out.squeeze(0).flatten(-2)
        out = self.o_proj(core_attn_out)[0]
        if cp_active:
            out = cp_shard_hidden_states(out, forward_batch)
        return out


class _KimiK32FlashOutputGate(nn.Module):
    """The attention output gate: a 192-wide bottleneck then a head-sharded map.

    The module keeps the checkpoint's ``.0``/``.1`` child names. SGLang's
    linear layers return ``(output, bias)`` tuples, which ``nn.Sequential``
    cannot chain, so the two steps are called explicitly here.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int,
        width: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.add_module(
            "0",
            ReplicatedLinear(
                hidden_size,
                bottleneck_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.0",
            ),
        )
        self.add_module(
            "1",
            ColumnParallelLinear(
                bottleneck_size,
                width,
                bias=True,
                quant_config=quant_config,
                prefix=f"{prefix}.1",
                parallel_group="attn_tp",
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self._modules["0"](hidden_states)
        hidden_states, _ = self._modules["1"](hidden_states)
        return hidden_states


class KimiK32FlashMobaAttention(nn.Module):
    """NoPE multi-query attention with MoBA block selection."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        if self.head_dim != _MOBA_Q_MAIN_DIM + _MOBA_Q_TAIL_DIM:
            raise ValueError(
                "Kimi-K3.2-Flash full attention expects head_dim "
                f"{_MOBA_Q_MAIN_DIM + _MOBA_Q_TAIL_DIM}, got {self.head_dim}."
            )
        self.num_kv_heads = config.num_key_value_heads
        if self.num_kv_heads != 1:
            raise ValueError(
                "Kimi-K3.2-Flash MoBA attention shares K=V over a single KV "
                f"head; got num_key_value_heads={self.num_kv_heads}."
            )
        self.scaling = self.head_dim**-0.5
        self.moba_block_size = config.moba_block_size
        self.moba_topk = config.moba_topk
        self.moba_history_blocks = config.moba_history_blocks
        self.moba_window_tokens = config.moba_window_tokens

        self.tp_size = get_parallel().attn_tp_size
        if self.num_heads % self.tp_size:
            raise ValueError(
                f"num_attention_heads={self.num_heads} must be divisible by the "
                f"attention TP size {self.tp_size}."
            )
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.tp_rank = get_parallel().attn_tp_rank
        self.first_head = self.tp_rank * self.local_num_heads
        width = self.num_heads * self.head_dim

        # The checkpoint writes one `query` matrix over the full head width and
        # stores its rows as [all heads' 192-wide main part | all heads' 64-wide
        # tail part], so it is loaded unsharded and the local heads are sliced
        # after the reorder in forward(). `key` is a single shared KV head, also
        # replicated; `dense` consumes the head-sharded attention output.
        self.query = ReplicatedLinear(
            self.hidden_size,
            width,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.query",
        )
        self.key = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key",
        )
        self.dense = RowParallelLinear(
            width,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.dense",
            parallel_group="attn_tp",
            reduce_results=reduce_results,
            # Head shards are summed inside the attention-TP group (which is
            # narrower than the TP group when DP attention is on).
            use_dp_attention_reduce=True,
        )
        self.output_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.output_gate_proj = _KimiK32FlashOutputGate(
            self.hidden_size,
            192,
            width,
            quant_config,
            prefix=f"{prefix}.output_gate_proj",
        )

        self.attn = RadixAttention(
            num_heads=self.local_num_heads,
            head_dim=self.head_dim,
            scaling=self.scaling,
            num_kv_heads=1,
            layer_id=layer_idx,
            prefix=f"{prefix}.attn",
            is_nope_layer=True,
        )
        # Per-layer block-mean routing cache, allocated lazily once the KV
        # pool exists.  It follows physical KV pages because it is indexed by
        # token_slot // block_size (the SGLang page size is a multiple of the
        # 4-token block and of the kernel's 128-token paged-KV page).
        self._moba_route_cache: Optional[torch.Tensor] = None

    # -- MoBA ---------------------------------------------------------------

    def _moba_route_enabled(self) -> bool:
        """Whether routing keys must be maintained for this server."""
        if (
            get_parallel().enable_dsa_cache_layer_split
            or self.moba_block_size <= 0
            or self.moba_topk <= 0
        ):
            return False
        if not is_npu():
            # The routing cache feeds the NPU fused path only; the other
            # backends keep the eager reference fallback.
            return False
        mode = _moba_sparse_mode()
        if mode == "dense":
            return False
        # Decode graphs capture the dense in-window branch, but they still must
        # maintain routing keys for blocks completed before the request crosses
        # the window.  The capture uses the fixed-shape graph-safe update, so
        # the cache is also enabled while a graph is being recorded.
        if mode == "sparse":
            return True
        return (
            _configured_context_length(self.config.max_position_embeddings)
            > self.moba_window_tokens
        )

    def _get_moba_route_cache(self, forward_batch: ForwardBatch) -> torch.Tensor:
        pool = get_token_to_kv_pool()
        k_buffer = pool.get_key_buffer(self.attn.layer_id)
        if k_buffer.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise RuntimeError(
                "Kimi-K3.2-Flash MoBA routing does not support a quantized KV "
                f"cache (got {k_buffer.dtype}); use --kv-cache-dtype auto."
            )
        self._moba_route_cache = ensure_moba_route_cache(
            self._moba_route_cache,
            k_buffer,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            block_size=self.moba_block_size,
        )
        return self._moba_route_cache

    def prepare_moba_route_cache(self, model_runner) -> None:
        """Allocate the routing cache outside graph capture.

        The first decode graph records fixed-shape routing updates.  Allocating
        the cache lazily inside that capture would let the allocator see a new
        persistent tensor during graph recording, so the model preallocates it
        via ``prepare_before_cuda_graph_capture`` once the KV pool exists.
        """
        if not self._moba_route_enabled():
            return
        k_buffer = model_runner.token_to_kv_pool.get_key_buffer(self.attn.layer_id)
        if k_buffer.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise RuntimeError(
                "Kimi-K3.2-Flash MoBA routing does not support a quantized KV "
                f"cache (got {k_buffer.dtype}); use --kv-cache-dtype auto."
            )
        # Reserve one scratch row per possible decode-graph token so the
        # graph-safe routing update never submits duplicate write indices.
        width = 1
        get_width = getattr(model_runner, "decode_num_tokens_per_req", None)
        if callable(get_width):
            try:
                width = max(1, int(get_width()))
            except Exception:
                width = 1
        max_running = int(getattr(model_runner, "max_running_requests", 0) or 0)
        scratch_rows = max(1, max_running * width)
        self._moba_route_cache = ensure_moba_route_cache(
            self._moba_route_cache,
            k_buffer,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            block_size=self.moba_block_size,
            scratch_rows=scratch_rows,
        )

    def _update_moba_route_cache(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> None:
        if not self._moba_route_enabled():
            return
        if forward_batch.forward_mode.is_idle() or (
            forward_batch._original_forward_mode is not None
            and forward_batch._original_forward_mode.is_idle()
        ):
            # Idle DP ranks use dummy token slots; never let them overwrite a
            # routing key that a cached prefix page may later reuse.
            return
        if forward_batch.positions is None or forward_batch.out_cache_loc is None:
            return
        pool = get_token_to_kv_pool()
        k_buffer = pool.get_key_buffer(self.attn.layer_id).reshape(-1, self.head_dim)
        route_cache = self._get_moba_route_cache(forward_batch)
        if get_is_capture_mode():
            # Decode graphs record this fixed-shape update; the live positions,
            # cache slots, and seq_lens are refreshed by the graph runner
            # before replay.  The captured ops always take the dense branch.
            update_moba_route_cache_graph_safe(
                k_buffer,
                route_cache,
                forward_batch.positions,
                forward_batch.out_cache_loc,
                forward_batch.seq_lens,
                block_size=self.moba_block_size,
                num_tokens=num_tokens,
            )
        else:
            update_moba_route_cache(
                k_buffer,
                route_cache,
                forward_batch.positions,
                forward_batch.out_cache_loc,
                block_size=self.moba_block_size,
                num_tokens=num_tokens,
            )

    def _use_sparse_path(self, forward_batch: ForwardBatch) -> bool:
        """Whether this forward needs block selection at all."""
        if self.moba_block_size <= 0 or self.moba_topk <= 0:
            return False
        # Idle (or DP-padded) ranks still run the dense backend on their dummy
        # rows; the sparse fallback only handles rows of real requests.
        if forward_batch.forward_mode.is_idle() or (
            forward_batch._original_forward_mode is not None
            and forward_batch._original_forward_mode.is_idle()
        ):
            return False
        mode = _moba_sparse_mode()
        if mode == "dense":
            return False
        # "auto": dense attention *is* MoBA while every query stays inside the
        # window (all earlier blocks are read, so no selection is needed).
        # A decode graph always records this exact dense branch; the graph
        # runner's model hook rejects replay as soon as any request crosses the
        # window, so those batches fall back to the eager sparse path.  Forced
        # sparse mode never captures because the hook disables decode graphs
        # there.
        if get_is_capture_mode():
            if mode == "sparse":
                raise RuntimeError(
                    "Kimi-K3.2-Flash forced MoBA block-sparse attention cannot "
                    "run inside a captured CUDA/NPU graph; use auto/dense mode "
                    "or leave decode graphs disabled."
                )
            return False
        if mode == "sparse":
            return True
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None:
            # No host lengths: fall back to the served context, which the
            # override above already kept exact via graphs when it fits.
            return (
                _configured_context_length(self.config.max_position_embeddings)
                > self.moba_window_tokens
            )
        return int(seq_lens.max().item()) > self.moba_window_tokens

    def _sparse_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """MoBA attention above the dense window.

        On NPU this writes K=V to the paged cache, refreshes the block-mean
        routing cache, selects logical blocks, and runs the fused generic
        block-sparse attention kernel.  The other backends keep the eager
        reference fallback below.
        """
        if not is_npu():
            return self._sparse_attention_fallback(q, k, forward_batch)
        if self.moba_topk != MOBA_TOPK:
            raise ValueError(
                "Kimi-K3.2-Flash MoBA block-sparse attention expects topk="
                f"{MOBA_TOPK}, got {self.moba_topk}."
            )

        pool = get_token_to_kv_pool()
        layer = self.attn
        k3 = k.view(-1, 1, self.head_dim)
        real_rows = padded_extend_real_tokens(q.shape[0], forward_batch)
        num_real = q.shape[0] if real_rows is None else real_rows
        if real_rows is None:
            pool.set_kv_buffer(
                layer, KVWriteLoc.for_layer(forward_batch, layer), k3, k3
            )
        else:
            with real_rows_scope(forward_batch, real_rows):
                pool.set_kv_buffer(
                    layer,
                    KVWriteLoc.for_layer(forward_batch, layer),
                    k3[:real_rows],
                    k3[:real_rows],
                )
        k_buffer = pool.get_key_buffer(layer.layer_id)
        if k_buffer.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(
                "Kimi-K3.2-Flash MoBA block-sparse attention requires an "
                f"FP16/BF16 KV cache (got {k_buffer.dtype}); use "
                "--kv-cache-dtype auto or set "
                "SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=dense."
            )

        # Refresh routing keys before selection: a prefill chunk can complete
        # many blocks, and later queries in the same chunk must see them.
        self._update_moba_route_cache(forward_batch, num_real)
        route_cache = self._get_moba_route_cache(forward_batch)

        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None:
            seq_lens_cpu = forward_batch.seq_lens.to("cpu")
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_extend():
            if forward_mode.is_target_verify():
                raise RuntimeError(
                    "Kimi-K3.2-Flash MoBA block-sparse attention does not support "
                    "speculative verification (context past the MoBA window); "
                    "disable speculative decoding or set "
                    "SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=dense."
                )
            extend_seq_lens = forward_batch.extend_seq_lens_cpu
            if extend_seq_lens is None:
                extend_seq_lens = forward_batch.extend_seq_lens.to("cpu").tolist()
            req_rows = [int(n) for n in extend_seq_lens]
        else:
            req_rows = [1] * len(seq_lens_cpu)

        # A padded extend carries tail rows after every real request; a DP
        # batch can also carry zero-length dummy requests.  Keep only rows that
        # belong to an active request and scatter their outputs back.
        request_slices = moba_request_slices(
            seq_lens_cpu.tolist(), req_rows, num_real=num_real
        )
        if not request_slices:
            return torch.zeros_like(q)

        active_rows = torch.cat(
            [
                torch.arange(start, end, device=q.device, dtype=torch.long)
                for _, start, end, _ in request_slices
            ]
        )
        q_active = q.index_select(0, active_rows).contiguous()
        positions = forward_batch.positions[:num_real]
        positions_active = positions.index_select(0, active_rows)
        cu_q_cpu = [0]
        for _, start, end, _ in request_slices:
            cu_q_cpu.append(cu_q_cpu[-1] + (end - start))
        cu_q = torch.tensor(cu_q_cpu, dtype=torch.int64, device=q.device)
        active_seq_lens = torch.tensor(
            [seq_len for _, _, _, seq_len in request_slices],
            dtype=torch.int32,
            device=q.device,
        )
        active_req_indices = torch.tensor(
            [
                int(forward_batch.req_pool_indices[req_idx])
                for req_idx, _, _, _ in request_slices
            ],
            dtype=torch.int32,
            device=q.device,
        )
        req_to_token = get_req_to_token_pool().req_to_token
        page_size = pool.page_size
        max_seq_len = int(active_seq_lens.max().item())
        # The CANN kernel's paged KV view is fixed at 128 tokens per physical
        # page.  A larger SGLang page is a contiguous group of these kernel
        # pages, so map each token slot to slot // 128 rather than the SGLang
        # page id.
        pages = build_moba_page_table(
            req_to_token, active_req_indices, max_seq_len
        )

        q_pooled = q_active.float().sum(dim=1)
        if self.tp_size > 1:
            q_pooled = get_parallel().attn_tp_group.all_reduce(q_pooled)
        q_pooled = q_pooled / self.num_heads

        block_ids = torch.full(
            (q_active.shape[0], self.moba_topk),
            -1,
            dtype=torch.int32,
            device=q.device,
        )
        block_size = self.moba_block_size
        restore_routes = get_disagg().disaggregation_mode == "decode"
        for req_pos, (req_idx, start, end, _) in enumerate(request_slices):
            row_start = cu_q_cpu[req_pos]
            row_stop = cu_q_cpu[req_pos + 1]
            cur = positions_active[row_start:row_stop] // block_size
            max_blocks = int(cur.max().item())
            if max_blocks <= 0:
                block_ids[row_start:row_stop, 0] = cur.to(torch.int32)
                continue
            req_pool_idx = int(forward_batch.req_pool_indices[req_idx])
            route_ids = (
                req_to_token[
                    req_pool_idx,
                    : max_blocks * block_size : block_size,
                ].to(torch.int32)
                // block_size
            )
            if restore_routes:
                # PD transfers the KV rows, not the block means. Rebuild from
                # the live slot map so a reused receiver page cannot supply a
                # previous request's key.
                rebuild_moba_route_keys(
                    k_buffer, route_cache, route_ids, block_size=block_size
                )
            block_ids[row_start:row_stop] = select_moba_blocks(
                q_pooled[row_start:row_stop],
                positions_active[row_start:row_stop],
                route_ids,
                route_cache,
                block_size=block_size,
                topk=self.moba_topk,
            )

        active_out = moba_block_sparse_attention(
            q_active,
            k_buffer,
            pages,
            cu_q,
            active_seq_lens,
            block_ids,
            num_kv_heads=1,
            page_size=page_size,
            block_size=block_size,
            max_seqlen_q=max(end - start for _, start, end, _ in request_slices),
            softmax_scale=self.scaling,
        )
        out = torch.zeros_like(q)
        out.index_copy_(0, active_rows, active_out.to(out.dtype))
        return out

    def _sparse_attention_fallback(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        forward_batch: ForwardBatch,
        cp_query_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reference MoBA attention over the paged KV cache.

        Every query reads its own block densely plus the top-``topk - 1``
        earlier blocks scored by ``mean_heads(q) . mean(block keys)``. The KV
        write mirrors what the attention backends do on the dense path, so the
        layer's cache stays coherent across steps.

        The reference also handles interleaved PCP queries whose positions
        cannot be represented by the fused kernel's right-aligned causal mask.
        """
        pool = get_token_to_kv_pool()
        layer = self.attn
        # 3-D like the attention backends write: [tokens, 1 KV head, head_dim].
        k3 = k.view(-1, 1, self.head_dim)
        # V is K here: the layer is multi-query with num_kv_heads == 1.
        # An extend batch padded by MLP synchronization carries tail rows the
        # attention metadata does not address; writing their zero cache slots
        # would overwrite the first KV page. Mirror RadixAttention's real-row
        # path by narrowing the write.
        real_rows = padded_extend_real_tokens(k.shape[0], forward_batch)
        if real_rows is None:
            pool.set_kv_buffer(
                layer, KVWriteLoc.for_layer(forward_batch, layer), k3, k3
            )
        else:
            with real_rows_scope(forward_batch, real_rows):
                pool.set_kv_buffer(
                    layer,
                    KVWriteLoc.for_layer(forward_batch, layer),
                    k3[:real_rows],
                    k3[:real_rows],
                )
        if cp_query_rows is not None:
            self._update_moba_route_cache(
                forward_batch, k.shape[0] if real_rows is None else real_rows
            )
        layer_split = get_parallel().enable_dsa_cache_layer_split
        if layer_split:
            num_real = k.shape[0] if real_rows is None else real_rows
            k_buffer = pool.gather_layer_split_key_buffer(
                layer.layer_id,
                get_prefix_cache_row_bound(forward_batch),
                forward_batch.out_cache_loc[:num_real],
                k3[:num_real],
            )
        else:
            k_buffer = pool.get_key_buffer(layer.layer_id).reshape(-1, self.head_dim)
        if k_buffer.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            # The selection fallback reads raw KV with the compute-dtype GEMM,
            # so it cannot decode a quantized KV cache.
            raise RuntimeError(
                "Kimi-K3.2-Flash MoBA block-sparse attention does not support "
                f"a quantized KV cache (got {k_buffer.dtype}); use "
                "--kv-cache-dtype auto or set "
                "SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=dense."
            )

        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None:
            seq_lens = forward_batch.seq_lens.to("cpu")
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_extend():
            if forward_mode.is_target_verify():
                raise RuntimeError(
                    "Kimi-K3.2-Flash MoBA block-sparse attention does not support "
                    "speculative verification (context past the MoBA window); "
                    "disable speculative decoding or set "
                    "SGLANG_KIMI_K32_FLASH_MOBA_SPARSE=dense."
                )
            extend_seq_lens = forward_batch.extend_seq_lens_cpu
            if extend_seq_lens is None:
                extend_seq_lens = forward_batch.extend_seq_lens.to("cpu").tolist()
        else:
            extend_seq_lens = None

        req_to_token = get_req_to_token_pool().req_to_token
        row_positions = forward_batch.positions
        req_pool_indices = forward_batch.req_pool_indices
        out = torch.zeros_like(q)
        block = self.moba_block_size
        hist = self.moba_history_blocks
        force_dense = (
            (layer_split or cp_query_rows is not None) and _moba_sparse_mode() == "dense"
        )
        # The block score pools the query over heads; the heads are sharded
        # over the attention-TP group, so sum the local head means across it
        # to recover the global head mean. Ranks of the group carry the same
        # rows, so this collective runs once per layer on every rank.
        q_pooled = q.float().sum(dim=1)
        if self.tp_size > 1:
            q_pooled = get_parallel().attn_tp_group.all_reduce(q_pooled)
        q_pooled = q_pooled / self.num_heads
        row_start = 0
        for i, seq_len in enumerate(seq_lens.tolist()):
            seq_len = int(seq_len)
            num_rows = 1 if extend_seq_lens is None else int(extend_seq_lens[i])
            if num_rows <= 0:
                continue
            row_end = row_start + num_rows
            if cp_query_rows is None:
                rows = slice(row_start, row_end)
                query_positions = row_positions[rows]
            else:
                local_rows = (cp_query_rows >= row_start) & (cp_query_rows < row_end)
                rows = local_rows.nonzero().flatten()
                query_positions = row_positions[cp_query_rows[rows]]
            row_start = row_end
            if seq_len <= 0 or query_positions.numel() == 0:
                # Padded row of a DP-attention batch: masked downstream.
                continue
            slots = req_to_token[req_pool_indices[i], :seq_len].clamp(min=0)
            keys = k_buffer[slots]  # [L, head_dim]
            # Absolute position of each query row of this request; dummy rows
            # may carry positions past the request's cache, which is harmless
            # once clamped (their output is ignored).
            positions = query_positions.clamp(min=0, max=seq_len - 1)
            out[rows] = self._moba_request(
                q[rows],
                q_pooled[rows],
                keys,
                positions,
                block,
                seq_len // block if force_dense else hist,
            ).to(out.dtype)
        # DP-attention extend batches append zero-length dummy requests whose
        # token rows are padded onto the end of ``positions``. Those rows are
        # not addressed above and stay zero, matching every other masked
        # padding row. A shortfall is therefore expected; only overrunning the
        # query rows is an error.
        if cp_query_rows is None and row_start > q.shape[0]:
            raise RuntimeError(
                "Kimi-K3.2-Flash MoBA sparse attention row count mismatch: "
                f"{row_start} rows addressed, only {q.shape[0]} present."
            )
        return out

    @staticmethod
    def _moba_request(
        q_rows: torch.Tensor,
        q_pooled: torch.Tensor,
        keys: torch.Tensor,
        positions: torch.Tensor,
        block: int,
        hist: int,
    ) -> torch.Tensor:
        """Block-sparse attention for one request's query rows.

        ``q_rows``: [G, local_heads, D]; ``q_pooled``: [G, D] head-mean query
        in float32; ``keys``: [L, D] (K is V); ``positions``: [G] absolute
        positions. A block is scored with the head-mean query dotted into the
        block's mean key, and the best ``hist`` complete earlier blocks are
        shared by every head of the row (the current partial block is always
        read with a causal mask).
        """
        num_rows, num_heads, head_dim = q_rows.shape
        device = q_rows.device
        scale = head_dim**-0.5
        cur_blocks = torch.div(positions, block, rounding_mode="floor")
        max_full = int(cur_blocks.max().item())
        if max_full > 0:
            # Mean-pooled key of every complete earlier block, in bounded slabs.
            pooled_parts = []
            stride = 128
            for start_block in range(0, max_full, stride):
                stop_block = min(start_block + stride, max_full)
                part = keys[
                    start_block * block : stop_block * block
                ].float().view(stop_block - start_block, block, head_dim)
                pooled_parts.append(part.mean(1))
            pooled = torch.cat(pooled_parts)  # [max_full, D] float32
        else:
            pooled = q_rows.new_zeros((0, head_dim), dtype=torch.float32)

        num_hist = min(hist, max_full)
        within = torch.arange(block, device=device)
        # The current (partial) block, read causally: -1 pads.
        cur_tokens = cur_blocks[:, None] * block + within[None, :]
        cur_tokens = torch.where(
            cur_tokens <= positions[:, None], cur_tokens, -1
        )
        if num_hist > 0:
            # Head-pooled block selection. The reference's quantized NVFP4/MXFP4
            # routing keys are approximated by the bf16 mean of the KV cache.
            scores = q_pooled @ pooled.T  # [G, max_full]
            valid = (
                torch.arange(max_full, device=device)[None, :]
                < cur_blocks[:, None]
            )
            scores = scores.masked_fill(~valid, float("-inf"))
            picked = scores.topk(num_hist, dim=-1).indices  # [G, num_hist]
            picked = torch.where(
                torch.arange(num_hist, device=device)[None, :]
                < cur_blocks[:, None].clamp(max=num_hist),
                picked,
                -1,
            )
            sel_tokens = picked[..., None] * block + within  # [G, nh, block]
            indices = torch.cat(
                (sel_tokens.reshape(num_rows, -1), cur_tokens), dim=-1
            )
        else:
            indices = cur_tokens
        mask = indices >= 0
        safe = indices.clamp(min=0)

        qf = q_rows.float()
        out = torch.empty_like(q_rows)
        # Rows per gathered slab: chunk x (num_hist + 1) * block x D.
        chunk = 16
        for start in range(0, num_rows, chunk):
            stop = min(start + chunk, num_rows)
            gathered = keys[safe[start:stop]].float()  # [chunk, S, D]
            logits = torch.einsum("ghd,csd->ghs", qf[start:stop], gathered)
            logits = logits * scale
            logits = logits.masked_fill(~mask[start:stop, None, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            out[start:stop] = torch.einsum(
                "ghs,csd->ghd", probs, gathered
            ).to(out.dtype)
        return out

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator=None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q = self.query(hidden_states)[0]
        # The checkpoint stores the query rows as [all heads' 192-wide main part
        # | all heads' 64-wide tail part]; reorder to [token, head, 256] before
        # slicing this rank's heads.
        q = reorder_moba_query(
            q,
            self.num_heads,
            main_dim=_MOBA_Q_MAIN_DIM,
            tail_dim=_MOBA_Q_TAIL_DIM,
        )
        q = q[:, self.first_head : self.first_head + self.local_num_heads]
        k = self.key(hidden_states)[0].view(num_tokens, self.head_dim)

        cp_active = is_cp_active(forward_batch)
        if cp_active or get_parallel().enable_dsa_cache_layer_split:
            # Interleaved Q requires explicit causal positions. Layer split
            # also uses this path for short batches that cannot shard Q.
            cp_query_rows = None
            if cp_active:
                k = cp_gather_full_sequence_states(k, forward_batch)
                cp_query_rows = get_cp_strategy().local_q_indices(
                    k.shape[0], forward_batch
                )
            context = self._sparse_attention_fallback(
                q, k, forward_batch, cp_query_rows=cp_query_rows
            )
        elif self._use_sparse_path(forward_batch):
            context = self._sparse_attention(q, k, forward_batch)
        else:
            # No RoPE (NoPE layer): positions are not consumed here.
            context = self.attn(
                q.view(num_tokens, -1),
                k.view(num_tokens, -1),
                k.view(num_tokens, -1),
                forward_batch,
            ).view(num_tokens, self.local_num_heads, self.head_dim)
            # While the served context is still inside the window, Dense is
            # exact and no blocks have been selected.  The routing cache must
            # nevertheless already hold every block that will later be
            # historical when the request crosses the window.
            real_rows = padded_extend_real_tokens(num_tokens, forward_batch)
            self._update_moba_route_cache(
                forward_batch,
                num_tokens if real_rows is None else real_rows,
            )

        # The norm is per head: flatten to rows before handing it to the kernel.
        context = self.output_norm(
            context.reshape(-1, self.head_dim)
        ).view(num_tokens, self.local_num_heads, self.head_dim)
        gate = self.output_gate_proj(hidden_states).view(
            num_tokens, self.local_num_heads, self.head_dim
        )
        context = context * gate.sigmoid()
        return self.dense(context.flatten(-2))[0]


class KimiK32FlashDecoderLayer(nn.Module):
    """Decoder layer carrying the K3 attention-residual stream."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.attn_res_block_size = config.attn_res_block_size

        if config.is_kda_layer(layer_idx):
            self.self_attn = KimiK32FlashDeltaAttention(
                config,
                layer_idx,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            self.self_attn = KimiK32FlashMobaAttention(
                config,
                layer_idx,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )

        self.block_sparse_moe = KimiK32FlashMoE(
            config,
            layer_idx,
            quant_config=quant_config,
            prefix=f"{prefix}.block_sparse_moe",
        )

        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.self_attention_res_norm = RMSNorm(config.hidden_size, eps=eps)
        self.mlp_res_norm = RMSNorm(config.hidden_size, eps=eps)
        self.self_attention_res_proj = ReplicatedLinear(
            config.hidden_size, 1, bias=False
        )
        self.mlp_res_proj = ReplicatedLinear(config.hidden_size, 1, bias=False)

        self.starts_block = layer_idx % config.attn_res_block_size == 0
        self.block_index = layer_idx // config.attn_res_block_size
        self.previous_blocks = math.ceil(layer_idx / config.attn_res_block_size)

    def _forward_moe(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if is_cp_active(forward_batch):
            gathered = cp_gather_full_sequence_states(hidden_states, forward_batch)
            output = self.block_sparse_moe(gathered)
            return cp_shard_hidden_states(output, forward_batch)
        if get_moe_a2a_backend().is_ep_a2a():
            # EP A2A needs disjoint token shards: every attention-TP rank
            # already owns all rows of its DP replica, so shard those rows
            # by attention-TP rank instead of running all rows on every EP
            # rank. The per-rank expert output is gathered back so the
            # residual stream and the latent norm still see every row.
            parallel = get_parallel()
            tp_size = parallel.attn_tp_size
            num_tokens = hidden_states.shape[0]
            if num_tokens == 0:
                # Even an idle DP rank must enter the EP all-to-all; the MoE
                # module itself returns early on zero rows, so feed it one
                # disposable row to keep every EP rank in the collective.
                if parallel.moe_ep_size > 1:
                    self.block_sparse_moe(
                        hidden_states.new_zeros(
                            (1, *hidden_states.shape[1:])
                        )
                    )
                return hidden_states
            if tp_size == 1:
                return self.block_sparse_moe(hidden_states)
            chunk = (num_tokens + tp_size - 1) // tp_size
            padded_tokens = chunk * tp_size
            if padded_tokens != num_tokens:
                pad = hidden_states.new_zeros(
                    (padded_tokens - num_tokens, *hidden_states.shape[1:])
                )
                hidden_states = torch.cat((hidden_states, pad), dim=0)
            rank = parallel.attn_tp_rank
            shard = hidden_states[rank * chunk : (rank + 1) * chunk]
            shard_out = self.block_sparse_moe(shard)
            gathered = parallel.attn_tp_group.all_gather(
                shard_out.contiguous(), dim=0
            )
            return gathered[:num_tokens]

        # Under DP attention the attention/KDA layers run on this DP replica's
        # rows (replicated across its attention-TP group), while the latent MoE
        # is sharded over the whole TP group and reduces there. Gather every DP
        # replica's rows so each rank reduces one token set, then take this
        # replica's rows back.
        if get_parallel().attn_dp_size == 1:
            return self.block_sparse_moe(hidden_states)
        tp_group = get_parallel().tp_group
        global_x = get_global_dp_buffer(tp_group)
        dp_gather_replicate(global_x, hidden_states.contiguous(), forward_batch)
        global_out = self.block_sparse_moe(global_x)
        out = get_local_dp_buffer(tp_group)
        dp_scatter(out, global_out.contiguous(), forward_batch)
        return out

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_residual: AttnResidual,
        forward_batch: ForwardBatch,
        zero_allocator=None,
    ) -> torch.Tensor:
        # Attention reads the mixture of the banked blocks plus this layer's
        # input stream; a layer that starts a block banks that input first.
        x, stream = attn_residual.forward(
            hidden_states,
            None,
            self.self_attention_res_proj,
            self.self_attention_res_norm,
            self.input_layernorm,
            write=self.starts_block,
        )
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if forward_batch.forward_mode.is_idle() or (
            original_mode is not None and original_mode.is_idle()
        ):
            # DP-attention idle ranks carry no attention metadata. Their rows
            # only exist to keep the MoE collectives shape-matched, so skip the
            # attention kernels and keep a shape-preserving tensor (like K3's
            # idle attention does).
            pass
        else:
            x = self.self_attn(
                hidden_states=x,
                positions=positions,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
            )
        # A block-starting layer *replaces* the running stream with its
        # attention output; every other layer accumulates into it.
        stream = x if self.starts_block else stream + x

        x, _ = attn_residual.forward(
            stream,
            None,
            self.mlp_res_proj,
            self.mlp_res_norm,
            self.post_attention_layernorm,
        )
        x = self._forward_moe(x, forward_batch)
        return stream + x


class KimiK32FlashModel(nn.Module):
    """Kimi-K3.2-Flash text backbone."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.num_blocks = math.ceil(
            config.num_hidden_layers / config.attn_res_block_size
        )

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
                # Under DP attention each rank embeds only its local tokens:
                # reduce within the attention-TP group, not across DP replicas.
                **get_embedding_tp_kwargs(),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: KimiK32FlashDecoderLayer(
                config=config,
                layer_idx=idx,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.output_attn_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.output_attn_res_proj = ReplicatedLinear(
                config.hidden_size, 1, bias=False
            )
        else:
            self.norm = PPMissingLayer()
            self.output_attn_res_norm = PPMissingLayer()
            self.output_attn_res_proj = PPMissingLayer()

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        """Preallocate MoBA routing caches before decode graph capture."""
        for layer in self.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            attn = getattr(layer, "self_attn", None)
            if isinstance(attn, KimiK32FlashMobaAttention):
                attn.prepare_moba_route_cache(model_runner)

    def can_run_decode_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        """Keep in-window decode on the dense graph, eager past the window.

        A captured K3.2 decode graph contains the dense attention branch and
        the graph-safe routing update.  That branch is exact while every live
        request stays within ``block_size * topk`` tokens; once any request is
        past the window, MoBA needs block selection and the batch must run the
        eager sparse path instead.
        """
        if not is_npu():
            return True
        mode = _moba_sparse_mode()
        if mode == "dense":
            return True
        if mode == "sparse":
            return False
        # Read the window from the text config rather than this PP stage's
        # layers: a stage that owns only KDA layers must make the same graph
        # decision as the stages holding MoBA layers.
        window = int(getattr(self.config, "moba_window_tokens", 0) or 0)
        if window <= 0:
            return True
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None and forward_batch.seq_lens is not None:
            seq_lens = forward_batch.seq_lens.to("cpu")
        if seq_lens is None or seq_lens.numel() == 0:
            return True
        return int(seq_lens.max().item()) <= window

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if self.pp_group.is_first_rank:
            hidden_states = (
                self.embed_tokens(input_ids) if input_embeds is None else input_embeds
            )
            block_residual = None
        else:
            # The attention-residual stream and the banked blocks, not the
            # last layer's output alone, are what the next stage continues from.
            hidden_states = pp_proxy_tensors["hidden_states"]
            block_residual = pp_proxy_tensors["attn_res_bank"]

        # One attention-residual bank per forward pass; rows are the tokens of
        # this forward on this rank.
        attn_residual = AttnResidual(
            hidden_states,
            self.num_blocks,
            block_residual=block_residual,
        )

        for layer in self.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            hidden_states = layer(
                positions=positions,
                hidden_states=hidden_states,
                attn_residual=attn_residual,
                forward_batch=forward_batch,
            )

        if not self.pp_group.is_last_rank:
            return PPProxyTensors(
                {
                    "hidden_states": hidden_states,
                    "attn_res_bank": attn_residual.block_residual[
                        :, : attn_residual.num_valid_blocks, :
                    ],
                }
            )

        # Final read over every banked block plus the running sum, with the
        # model norm folded into the read.
        hidden_states, _ = attn_residual.forward(
            hidden_states,
            None,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            self.norm,
        )
        return hidden_states


class KimiK32FlashForCausalLM(nn.Module):
    """Text-only Kimi-K3.2-Flash."""

    # The router keeps the padding rows of a DP-attention batch routed (like
    # K3), so decode must build the MoE counts for them.
    moe_skips_dp_pad_rows = False

    packed_modules_mapping = {
        # The checkpoint keeps the shared-expert gate/up pair separate.
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self._prepare_quant_config(quant_config)
        self.model = KimiK32FlashModel(
            config, quant_config, prefix=maybe_prefix(prefix, "model")
        )
        self.start_layer = self.model.start_layer
        self.end_layer = self.model.end_layer
        self.pp_group = get_parallel().pp_group
        if self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(
            config=config, logit_scale=getattr(config, "logit_scale", 1.0)
        )
        self.capture_aux_hidden_states = False
        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: self.model.layers[layer_id].block_sparse_moe.get_moe_weights()
                for layer_id in range(self.model.start_layer, self.model.end_layer)
                if isinstance(self.model.layers[layer_id], KimiK32FlashDecoderLayer)
            }
        )

    def _prepare_quant_config(
        self, quant_config: Optional[QuantizationConfig]
    ) -> None:
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )

        if not isinstance(quant_config, CompressedTensorsConfig):
            return
        # The checkpoint quantizes a name-scoped subset of modules only (norms,
        # the KDA conv/beta projections and the output-gate bottleneck stay in
        # bf16), so an unmatched module is expected rather than an error.
        quant_config.ignore_unmatched_layers = True
        quant_config.update_packed_modules_mapping(
            {
                **(quant_config.packed_modules_mapping or {}),
                **self.packed_modules_mapping,
            }
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @staticmethod
    def get_model_config_for_expert_location(config):
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=config.num_expert_group,
        )

    # The server's speculative-decoding hooks probe this interface on every
    # multimodal LM. K3.2 has no draft layer stack, so it reports no width and
    # refuses to be asked for target taps.
    def get_pp_proxy_dspark_hidden_size(self) -> int:
        return 0

    def get_aux_hidden_states_width(self) -> int:
        return 0

    def set_dspark_layers_to_capture(self, layer_ids: list[int]) -> None:
        if layer_ids:
            raise NotImplementedError(
                "Kimi-K3.2-Flash does not support DSPARK aux hidden-state capture."
            )

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        self.set_dspark_layers_to_capture(layer_ids)

    def prepare_context_parallel_metadata_for_dcp(
        self,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        seq_lens_sum: int,
        kv_buffer_shape: torch.Size,
        kv_cache_dtype,
        kv_cache_device,
        create_chunked_prefix_cache_kv_indices_fn,
    ):
        raise NotImplementedError(
            "Kimi-K3.2-Flash does not support decode context parallelism."
        )

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    def post_load_weights(self) -> None:
        # Conv/f_a parameters are handed to the KDA kernel by reference at
        # construction; rebind them if the loader replaced the tensors.
        for layer in self.model.layers:
            attn = getattr(layer, "self_attn", None)
            if isinstance(attn, KimiK32FlashDeltaAttention):
                attn.attn.A_log = attn.A_log
                attn.attn.dt_bias = attn.dt_bias
                attn.attn.refresh_conv_weights(attn.conv1d.weight)

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        self.model.prepare_before_cuda_graph_capture(model_runner)

    def can_run_decode_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        return self.model.can_run_decode_cuda_graph(forward_batch)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        embeds = input_embeds if input_embeds is not None else inputs_embeds
        hidden_states = self.model(
            input_ids, positions, forward_batch, embeds, pp_proxy_tensors
        )
        if not self.pp_group.is_last_rank:
            return hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        # On Ascend the MXFP4 MoE scheme keeps the checkpoint's packed payload
        # names (`w13_weight_packed`); elsewhere the fused method registers the
        # unpacked `w13_weight` / `w2_weight` pair.
        remap_weight_packed = not is_npu()
        stacked_params_mapping = [
            # (param_name, checkpoint_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("conv1d", "q_conv1d", 0),
            ("conv1d", "k_conv1d", 1),
            ("conv1d", "v_conv1d", 2),
        ]
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_experts,
        )
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        num_hidden_layers = self.config.num_hidden_layers
        num_nextn = getattr(self.config, "num_nextn_predict_layers", 0) or 0
        skip_prefix = (
            f"model.layers.{num_hidden_layers}." if num_nextn else None
        )
        loaded_params = set()
        unmatched_quant_tensors = []

        for args in weights:
            name, loaded_weight = args[:2]
            raw_name = name
            kwargs = args[2] if len(args) > 2 else {}
            if skip_prefix is not None and name.startswith(skip_prefix):
                # Speculative-decoding head: not part of the served stack.
                continue
            if name.endswith(".weight_scale") and loaded_weight.ndim == 4:
                loaded_weight = loaded_weight[:, 0, :, 0]
            # This rank owns only its pipeline stage; other stages' layers are
            # instantiated as placeholders and skipped.
            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue
            # Layers past a truncated config (e.g. num_hidden_layers override).
            if ".layers." in name:
                _lid = name.split(".layers.")[1].split(".")[0]
                if _lid.isdigit() and int(_lid) >= num_hidden_layers:
                    continue
            if "rotary_emb." in name:
                # Neither attention type carries RoPE; old checkpoints may
                # still serialize the inv_freq buffers.
                continue
            if "weight_packed" in name and remap_weight_packed:
                name = name.replace("weight_packed", "weight")

            if ".experts." in name:
                matched_expert_param = False
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    matched_expert_param = True
                    mapped = name.replace(weight_name, param_name)
                    param = params_dict.get(mapped)
                    if param is None:
                        if raw_name.endswith(_QUANT_TENSOR_SUFFIXES):
                            unmatched_quant_tensors.append(mapped)
                        break
                    param.weight_loader(
                        param,
                        loaded_weight,
                        mapped,
                        expert_id=expert_id,
                        shard_id=shard_id,
                    )
                    loaded_params.add(mapped)
                    break
                if not matched_expert_param and raw_name.endswith(
                    _QUANT_TENSOR_SUFFIXES
                ):
                    unmatched_quant_tensors.append(raw_name)
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if f".{weight_name}." not in name:
                    continue
                mapped = name.replace(f".{weight_name}.", f".{param_name}.")
                param = params_dict.get(mapped)
                if param is None:
                    if raw_name.endswith(_QUANT_TENSOR_SUFFIXES):
                        unmatched_quant_tensors.append(mapped)
                    break
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(mapped)
                break
            else:
                param = params_dict.get(name)
                if param is None:
                    # Norms of modules the checkpoint does not quantize, MTP
                    # heads and other non-served tensors land here by design.
                    # A quantization scale with no matching module is *not*
                    # benign: it means the load mapped the dense name while
                    # the compressed-tensors config left that module bf16,
                    # silently serving unquantized weights.
                    if raw_name.endswith(_QUANT_TENSOR_SUFFIXES):
                        unmatched_quant_tensors.append(raw_name)
                    logger.debug("Skipping unmapped Kimi-K3.2-Flash weight %s", name)
                    continue
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight, **kwargs)
                loaded_params.add(name)
        if unmatched_quant_tensors:
            preview = ", ".join(unmatched_quant_tensors[:4])
            more = (
                f" (+{len(unmatched_quant_tensors) - 4} more)"
                if len(unmatched_quant_tensors) > 4
                else ""
            )
            raise ValueError(
                "Kimi-K3.2-Flash received quantized checkpoint tensors that no "
                f"module consumed: {preview}{more}. The quantization config "
                "mapped these layers to an unquantized implementation; fix the "
                "compressed-tensors scheme or checkpoint target before serving."
            )
        required_quant_params = {
            name
            for name in params_dict
            if name.endswith(
                (
                    ".weight_scale",
                    ".weight_scale_inv",
                    ".weight_packed",
                    ".weight_zero_point",
                    ".input_scale",
                )
            )
        }
        missing_quant_params = sorted(required_quant_params - loaded_params)
        if missing_quant_params:
            preview = ", ".join(missing_quant_params[:4])
            more = (
                f" (+{len(missing_quant_params) - 4} more)"
                if len(missing_quant_params) > 4
                else ""
            )
            raise ValueError(
                "Kimi-K3.2-Flash quantized module parameters were never loaded "
                f"from the checkpoint: {preview}{more}. The checkpoint omitted "
                "quantization scales/packed weights for modules the runtime "
                "instantiated as quantized; align the checkpoint targets and "
                "compressed-tensors config before serving."
            )
        return loaded_params


class KimiK32FlashForConditionalGeneration(KimiK3ForConditionalGeneration):
    """Kimi-K3.2-Flash: MoonViT3d tower + Kimi-K3.2-Flash text stack.

    The multimodal plumbing (processor output handling, placeholder padding,
    vision DP sharding, weight streaming) is inherited unchanged from the
    Kimi-K3 wrapper because the tower, the projector and the processor are
    identical; only the language model differs.
    """

    packed_modules_mapping = {
        **KimiK3ForConditionalGeneration.packed_modules_mapping,
        **KimiK32FlashForCausalLM.packed_modules_mapping,
    }

    # The checkpoint is already laid out for this runtime (`language_model.
    # model.layers...`, `...block_sparse_moe...`), and the compressed-tensors
    # target regexes reference those names, so nothing is rewritten here.
    hf_to_sglang_mapper = None

    def __init__(
        self,
        config: KimiK32FlashConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        **kwargs,
    ) -> None:
        # Deliberately not calling the Kimi-K3 __init__: it builds the K3 text
        # stack. Every other piece of the wrapper is set up the same way.
        nn.Module.__init__(self)
        self.config = config
        self.quant_config = quant_config

        # The dedicated tower runs replicated (per-rank full weights); shard the
        # work across ranks image-wise via the DP runner.
        self.use_data_parallel = True

        self._skip_vision = bool(
            getattr(config, "language_only", False) or should_skip_vision_tower(config)
        )
        if not self._skip_vision:
            self.vision_tower = KimiK3VisionTower(config.vision_config)
            self.mm_projector = KimiK3MultiModalProjector(config.vision_config)
        else:
            self.vision_tower = None
            self.mm_projector = None

        self.language_model = None
        if not getattr(config, "encoder_only", False):
            # A quant config that describes the checkpoint by its wrapper-level
            # names makes the text tower mirror `language_model.`; the
            # compressed-tensors targets used here are wrapper-agnostic, so the
            # text tower keeps the short prefix and `load_weights` strips it.
            quant_description = getattr(quant_config, "quant_description", {})
            uses_wrapper_quant_prefix = any(
                isinstance(name, str) and name.startswith("language_model.")
                for name in quant_description
            )
            language_prefix = (
                maybe_prefix(prefix, "language_model")
                if uses_wrapper_quant_prefix
                else prefix
            )
            self.language_model = KimiK32FlashForCausalLM(
                config.text_config,
                quant_config,
                prefix=language_prefix,
            )
        # K3.2 has no SiTU activation, so no routed MoE layer needs its tactic
        # table tuned at prefill.
        self._situ_routed_moe_layers = []

    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        if self.language_model is not None:
            self.language_model.prepare_before_cuda_graph_capture(model_runner)

    def can_run_decode_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        if self.language_model is None:
            return True
        return self.language_model.can_run_decode_cuda_graph(forward_batch)


EntryClass = [
    KimiK32FlashForConditionalGeneration,
    KimiK32FlashForCausalLM,
]
