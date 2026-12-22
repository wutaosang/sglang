# SPDX-License-Identifier: Apache-2.0
# The projection layouts follow the checkpoint and the Apache-licensed vLLM
# Kimi K3.2 Flash reference. TP, cache access, and weight loading use SGLang.

import math
import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.hardware_backend.npu.attention.moba import paged_moba_attention
from sglang.srt.layers.attn_residual import aggregate_stream_torch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.runtime_context import get_parallel, get_platform


def _mxfp8_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    group_scale = torch.exp2(scale.float() - 127)
    return (
        (weight.float().reshape(*scale.shape, 32) * group_scale.unsqueeze(-1))
        .reshape_as(weight)
        .bfloat16()
    )


class KimiK32FlashMoE(nn.Module):
    """Keep routed expert weights packed on A3, expanding only selected experts."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        latent = config.routed_expert_hidden_size
        inner = config.moe_intermediate_size
        self.topk = config.num_experts_per_token
        self.scaling = config.routed_scaling_factor
        self.tp_size = get_parallel().tp_size
        rank = get_parallel().tp_rank
        if config.num_experts % self.tp_size:
            raise ValueError("Kimi K3.2 Flash requires experts divisible by TP size.")
        local_experts = config.num_experts // self.tp_size
        self.first_expert = rank * local_experts
        self.end_expert = self.first_expert + local_experts
        self.gate = ReplicatedLinear(hidden, config.num_experts, bias=False)
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.routed_expert_down_proj = ReplicatedLinear(hidden, latent, bias=False)
        self.routed_expert_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(latent, hidden, bias=False)
        shared = inner * config.num_shared_experts
        self.shared_experts = nn.Module()
        self.shared_experts.gate_proj = ColumnParallelLinear(hidden, shared, bias=False)
        self.shared_experts.up_proj = ColumnParallelLinear(hidden, shared, bias=False)
        self.shared_experts.down_proj = RowParallelLinear(shared, hidden, bias=False)

        self.experts = nn.Module()
        for name, dim_out, dim_in in (
            ("w1", inner, latent),
            ("w2", latent, inner),
            ("w3", inner, latent),
        ):
            expert_proj = nn.Module()
            for field, width in (
                ("weight_packed", dim_in // 2),
                ("weight_scale", dim_in // 32),
            ):
                expert_proj.register_parameter(
                    field,
                    nn.Parameter(
                        torch.empty(local_experts, dim_out, width, dtype=torch.uint8),
                        requires_grad=False,
                    ),
                )
            self.experts.add_module(name, expert_proj)
        self.register_buffer(
            "fp4_values",
            torch.tensor(
                [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
                dtype=torch.bfloat16,
            ),
            persistent=False,
        )

    def _expert_linear(self, x: torch.Tensor, projection: nn.Module, slot: int):
        packed = projection.weight_packed[slot].to(torch.int32)
        low = packed & 15
        high = packed >> 4
        codes = torch.stack((low, high), dim=-1).flatten().long()
        values = self.fp4_values.index_select(0, codes)
        scales = torch.exp2(projection.weight_scale[slot].float() - 127)
        weight = (values.view(*scales.shape, 32) * scales.unsqueeze(-1)).flatten(1)
        return F.linear(x, weight.to(x.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The correction bias ranks experts. The uncorrected sigmoid weights
        # contribute to the output and are normalized only across selected experts.
        scores = F.linear(hidden_states.float(), self.gate.weight.float()).sigmoid()
        indices = (
            (scores + self.gate.e_score_correction_bias).topk(self.topk, dim=-1).indices
        )
        routing = scores.gather(1, indices)
        routing = routing * (self.scaling / routing.sum(dim=-1, keepdim=True))
        latent = self.routed_expert_down_proj(hidden_states)[0]
        result = torch.zeros_like(latent)
        experts = indices.cpu().flatten().tolist()
        local_routes = {}
        for route, expert in enumerate(experts):
            if self.first_expert <= expert < self.end_expert:
                local_routes.setdefault(expert - self.first_expert, []).append(route)
        for slot, routes in local_routes.items():
            route_ids = torch.tensor(routes, device=latent.device, dtype=torch.long)
            tokens = route_ids // self.topk
            x = latent.index_select(0, tokens)
            gate = self._expert_linear(x, self.experts.w1, slot)
            up = self._expert_linear(x, self.experts.w3, slot)
            out = self._expert_linear(F.silu(gate) * up, self.experts.w2, slot)
            combine = routing.flatten().index_select(0, route_ids).to(out.dtype)
            result.index_add_(0, tokens, out * combine.unsqueeze(1))
        result = tensor_model_parallel_all_reduce(result)
        result = self.routed_expert_up_proj(self.routed_expert_norm(result))[0]
        gate = self.shared_experts.gate_proj(hidden_states)[0]
        up = self.shared_experts.up_proj(hidden_states)[0]
        return result + self.shared_experts.down_proj(F.silu(gate) * up)[0]


class KimiK32FlashDeltaAttention(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        kda = config.linear_attn_config
        hidden = config.hidden_size
        latent = kda["latent_dim"]
        heads = kda["num_heads"]
        key_dim = kda["head_dim"]
        value_dim = kda["head_v_dim"]
        self.value_dim = value_dim
        local_heads = heads // get_parallel().tp_size
        self.eps = config.rms_norm_eps
        activation = kda.get("latent_activation", "none")
        norm = kda.get("latent_norm", "rms")
        if activation not in ("none", "gelu") or norm not in ("none", "rms"):
            raise ValueError(
                f"Unsupported KDA latent activation={activation}, norm={norm}"
            )
        self.latent_act = nn.GELU() if activation == "gelu" else nn.Identity()
        self.c_proj = ReplicatedLinear(hidden, latent, bias=False)
        self.latent_norm = (
            RMSNorm(latent, eps=self.eps) if norm == "rms" else nn.Identity()
        )
        self.q_proj = ColumnParallelLinear(latent, heads * key_dim, bias=False)
        self.k_proj = ColumnParallelLinear(latent, heads * key_dim, bias=False)
        self.v_proj = ColumnParallelLinear(hidden, heads * value_dim, bias=False)
        self.g_proj = ColumnParallelLinear(latent, heads * value_dim, bias=False)
        self.f_a_proj = ReplicatedLinear(latent, key_dim, bias=False)
        self.f_b_proj = ColumnParallelLinear(key_dim, heads * key_dim, bias=False)
        self.b_proj = ColumnParallelLinear(latent, heads, bias=False)
        self.qkv_conv = MergedColumnParallelLinear(
            kda["short_conv_kernel_size"],
            [heads * key_dim, heads * key_dim, heads * value_dim],
            bias=False,
            params_dtype=torch.float32,
        )
        self.A_log = nn.Parameter(
            torch.empty(local_heads, dtype=torch.float32), requires_grad=False
        )
        self.dt_bias = nn.Parameter(
            torch.empty(local_heads * key_dim, dtype=torch.float32), requires_grad=False
        )
        self.o_norm = RMSNorm(value_dim, eps=self.eps, weight_dtype=torch.float32)
        self.o_proj = RowParallelLinear(heads * value_dim, hidden, bias=False)
        for param in (self.A_log, self.dt_bias):
            set_weight_attrs(param, {"weight_loader": sharded_weight_loader(0)})
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=local_heads,
            num_k_heads=local_heads,
            num_v_heads=local_heads,
            head_q_dim=key_dim,
            head_k_dim=key_dim,
            head_v_dim=value_dim,
            conv_weights=self.qkv_conv.weight,
            A_log=self.A_log.view(1, 1, local_heads, 1),
            dt_bias=self.dt_bias,
            lower_bound=kda.get("gate_lower_bound"),
        )

    def forward(self, x: torch.Tensor, forward_batch):
        latent = self.latent_norm(self.latent_act(self.c_proj(x)[0]))
        q, k, v = self.q_proj(latent)[0], self.k_proj(latent)[0], self.v_proj(x)[0]
        gate = self.f_b_proj(self.f_a_proj(latent)[0])[0]
        if not forward_batch.logical_forward_mode.is_decode():
            gate = gate.unflatten(-1, (-1, self.attn.head_k_dim)).unsqueeze(0)
        beta = self.b_proj(latent)[0].unsqueeze(0)
        out = self.attn(forward_batch, torch.cat((q, k, v), dim=-1), gate, beta)
        output_gate = self.g_proj(latent)[0].unflatten(-1, (-1, self.value_dim))
        out = self.o_norm(out.float()) * output_gate.float().sigmoid()
        return self.o_proj(out.squeeze(0).flatten(1).to(x.dtype))[0]


class KimiK32FlashAttention(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        heads = config.num_attention_heads
        self.local_heads = heads // get_parallel().tp_size
        if self.head_dim != 256:
            raise ValueError(
                "Kimi K3.2 Flash's MoBA query layout expects 256-wide heads."
            )
        self.query = MergedColumnParallelLinear(
            hidden, [heads * 192, heads * 64], bias=False
        )
        self.key = ReplicatedLinear(hidden, self.head_dim, bias=False)
        self.output_gate_proj = nn.ModuleList(
            [
                ReplicatedLinear(hidden, 192, bias=False),
                ColumnParallelLinear(192, heads * self.head_dim, bias=True),
            ]
        )
        self.output_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.dense = RowParallelLinear(heads * self.head_dim, hidden, bias=False)
        self.block_size = config.moba_config["block_size"]
        self.topk = config.moba_config["topk"]
        self.attn = RadixAttention(
            self.local_heads, self.head_dim, self.head_dim**-0.5, 1, layer_id
        )

    def forward(self, x: torch.Tensor, forward_batch):
        main, tail = self.query(x)[0].split(
            [self.local_heads * 192, self.local_heads * 64], dim=-1
        )
        query = torch.cat(
            (main.unflatten(-1, (-1, 192)), tail.unflatten(-1, (-1, 64))), -1
        )
        key = self.key(x)[0].unsqueeze(1)
        attended = paged_moba_attention(
            self.attn, query, key, forward_batch, self.block_size, self.topk
        )
        gate = self.output_gate_proj[1](self.output_gate_proj[0](x)[0])[0].view_as(
            query
        )
        return self.dense((self.output_norm(attended) * gate.sigmoid()).flatten(1))[0]


class KimiK32FlashDecoderLayer(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        attn_cls = (
            KimiK32FlashDeltaAttention
            if config.is_kda_layer(layer_id)
            else KimiK32FlashAttention
        )
        self.self_attn = attn_cls(config, layer_id)
        self.block_sparse_moe = KimiK32FlashMoE(config)
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)
        self.self_attention_res_norm = RMSNorm(hidden, eps=eps)
        self.mlp_res_norm = RMSNorm(hidden, eps=eps)
        self.self_attention_res_proj = ReplicatedLinear(hidden, 1, bias=False)
        self.mlp_res_proj = ReplicatedLinear(hidden, 1, bias=False)
        self.starts_block = layer_id % config.attn_res_block_size == 0
        self.previous_blocks = math.ceil(layer_id / config.attn_res_block_size)

    def forward(self, partial_sum, blocks, forward_batch):
        x = aggregate_stream_torch(
            partial_sum,
            blocks,
            self.previous_blocks,
            self.self_attention_res_proj,
            self.self_attention_res_norm,
        )
        x = self.self_attn(self.input_layernorm(x), forward_batch)
        if self.starts_block:
            blocks[:, self.previous_blocks] = partial_sum
            partial_sum = x
        else:
            partial_sum = partial_sum + x
        x = aggregate_stream_torch(
            partial_sum,
            blocks,
            self.previous_blocks + self.starts_block,
            self.mlp_res_proj,
            self.mlp_res_norm,
        )
        return partial_sum + self.block_sparse_moe(self.post_attention_layernorm(x))


class KimiK32FlashTextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        hidden = config.hidden_size
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, hidden)
        self.layers = nn.ModuleList(
            KimiK32FlashDecoderLayer(config, i) for i in range(self.end_layer)
        )
        self.num_blocks = math.ceil(self.end_layer / config.attn_res_block_size)
        self.norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.output_attn_res_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.output_attn_res_proj = ReplicatedLinear(hidden, 1, bias=False)

    def forward(self, input_ids, forward_batch, input_embeds):
        x = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        if x.shape[0] != 0:
            blocks = x.new_empty((x.shape[0], self.num_blocks, x.shape[-1]))
            for layer in self.layers:
                x = layer(x, blocks, forward_batch)
            x = aggregate_stream_torch(
                x,
                blocks,
                self.num_blocks,
                self.output_attn_res_proj,
                self.output_attn_res_norm,
            )
        return self.norm(x)


class KimiK32FlashLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = KimiK32FlashTextModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        x = self.model(input_ids, forward_batch, input_embeds)
        return self.logits_processor(input_ids, x, self.lm_head, forward_batch)


class KimiK32FlashForConditionalGeneration(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        parallel = get_parallel()
        if (
            not get_platform().is_npu
            or parallel.pp_size != 1
            or parallel.attn_tp_size != parallel.tp_size
            or parallel.attn_dcp_size != 1
        ):
            raise ValueError("Kimi K3.2 Flash currently serves with Ascend TP only.")
        if not cuda_graph_fully_disabled():
            raise ValueError(
                "Kimi K3.2 Flash's eager Ascend path requires "
                "--disable-prefill-cuda-graph and --disable-decode-cuda-graph."
            )
        self.config = config
        self.language_model = KimiK32FlashLanguageModel(config.text_config)

    @property
    def model(self):
        return self.language_model

    @property
    def start_layer(self):
        return self.language_model.model.start_layer

    @property
    def end_layer(self):
        return self.language_model.model.end_layer

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def forward(self, input_ids, positions, forward_batch, **kwargs):
        if forward_batch.contains_mm_inputs():
            raise ValueError("Kimi K3.2 Flash currently serves text inputs on Ascend.")
        return self.language_model(input_ids, positions, forward_batch, **kwargs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        expert_pattern = re.compile(
            r"(.+\.block_sparse_moe)\.experts\.(\d+)\.(w[123]\.weight_(?:packed|scale))"
        )
        conv_names = ("q_conv1d", "k_conv1d", "v_conv1d")
        pending = {}
        for name, weight in weights:
            if name.startswith(("vision_tower.", "mm_projector.")):
                continue
            match = expert_pattern.fullmatch(name)
            if match:
                moe = self.get_submodule(match[1])
                expert_id = int(match[2])
                if moe.first_expert <= expert_id < moe.end_expert:
                    param = params[f"{match[1]}.experts.{match[3]}"]
                    with torch.no_grad():
                        param[expert_id - moe.first_expert].copy_(weight)
                continue

            if weight.dtype == torch.float8_e4m3fn or name.endswith(".weight_scale"):
                key = name.removesuffix("_scale")
                other = pending.pop(key, None)
                if other is None:
                    pending[key] = weight
                    continue
                if name.endswith(".weight_scale"):
                    weight = _mxfp8_to_bf16(other, weight)
                    name = key
                else:
                    weight = _mxfp8_to_bf16(weight, other)

            proj = name.rsplit(".", 2)[-2]
            if proj in conv_names:
                param = params[name.replace(f".{proj}.", ".qkv_conv.")]
                param.weight_loader(param, weight.squeeze(1), conv_names.index(proj))
                continue
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if name.endswith(".self_attn.query.weight"):
                heads = self.config.text_config.num_attention_heads
                main, tail = weight.split([heads * 192, heads * 64])
                loader(param, main, 0)
                loader(param, tail, 1)
            else:
                loader(param, weight)
        if pending:
            raise ValueError(f"Missing MXFP8 weight or scale for {sorted(pending)[:5]}")


EntryClass = KimiK32FlashForConditionalGeneration
