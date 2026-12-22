import logging
import math
from array import array
from contextlib import nullcontext
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.ops.attention import kda_fused_decode
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.layernorm.mhc import hc_contract
from sglang.kernels.ops.layernorm.mhc import hc_post as _hc_post_fn
from sglang.kernels.ops.layernorm.mhc import hc_pre as _hc_pre_fn
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.batch_overlap.two_batch_overlap import (
    model_forward_stages,
)
from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.distributed.utils import divide, get_pp_indices
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention import vision_utils
from sglang.srt.layers.attention.linear.kda_tp import KdaHeadLayout
from sglang.srt.layers.attention.vision import VisionAttention
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.conv import Conv2dLayer
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import (
    PLAIN_RESIDUAL_OPS,
    AttentionInputs,
    MHCState,
    SumGroup,
    TokenAxis,
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layer_boundary.residual import access as residual_access
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelBatchedLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedColumnParallelRepeatedLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    resolve_linear_parallel_group,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import post_experts_output_is_complete
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    get_num_fused_shared_experts,
    is_moe_input_scattered_across_dp_ranks,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import PPMissingLayer, add_prefix, set_weight_attrs
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.lora.utils import get_default_hidden_dim
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    prepare_mm_inputs,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
)
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
    apply_mhc_post_pre_boundary,
    is_cross_layer_mhc_fusion_enabled,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_common.utils import (
    _device_sm,
    _is_cuda,
    _use_aiter_gfx95,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP as Glm5NextMLP
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE as Glm5NextMoE
from sglang.srt.models.glm4v import glm4v_vision_reduces_over_attn_tp
from sglang.srt.models.glm_csa_norm_quant import NextNMoENorm
from sglang.srt.models.glm_mhc_ops import (
    dense_boundary_enabled,
    fused_boundary_enabled,
)
from sglang.kernels.ops.attention.csa.mhc_pre.mhc_pre import mhc_post_pre_full, mhc_post_pre_full_available
from sglang.srt.models.glm_ihc_ops import ihc_post_pre, ihc_unavailable_reason
from sglang.srt.models.glm_ocr import (
    GlmOcrRMSNorm,
    GlmOcrVisionBlock,
    GlmOcrVisionMLP,
    GlmOcrVisionModel,
    GlmOcrVisionPatchEmbed,
    GlmOcrVisionPatchMerger,
)
from sglang.srt.models.utils import WeightsMapper, bind_or_assign
from sglang.srt.multimodal.mm_utils import (
    run_dp_presharded_mrope_vision_model,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.runtime_context import (
    get_forward,
    get_lora,
    get_mm,
    get_parallel,
    get_spec,
    linear_attn_parallel_group,
    linear_attn_tp_size,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_npu
from sglang.srt.utils.common import BumpAllocator, LazyValue
from sglang.srt.utils.log_utils import log_info_on_rank0, print_info_once

if _use_aiter_gfx95:
    from sglang.srt.layers.rocm_linear_utils import (
        get_dsv3_gemm_output_zero_allocator_size,
    )

logger = logging.getLogger(__name__)

# Matches deepseek_v4_mhc.MHC_POST_MULT_VALUE; the fused and unfused boundaries
# must agree on it.
_MHC_POST_MULT_VALUE = 2.0

# Conservative cap, not the crossover: at GLM-5.3-Flash's hc_mult=4 and
# hidden_size=4096 the fusion wins to 16 tokens and reaches parity at 24, with
# 17-23 unmeasured. Past it the pre-norm GEMM drops mhc_pre's split-K kernel.
_MHC_FUSED_BOUNDARY_MAX_TOKENS = 16

# Measured at 8 and 16 KDA heads per rank: on H200 the fused decode kernel wins
# below this many (token, head) blocks and the unfused packed chain streams the
# fp32 state faster from here on; on B200 the fused kernel wins up to 256 tokens.
_KDA_FUSED_DECODE_MAX_BLOCKS_SM90 = 2048


@torch.compile
def swiglu_clamped(y: torch.Tensor, limit: float):
    gate, up = torch.chunk(y, 2, dim=-1)
    gate = torch.clamp(gate, max=limit)
    up = torch.clamp(up, min=-limit, max=limit)
    return F.silu(gate) * up


def _dense_mlp_parallel_group() -> str:
    """The group a dense layer's MLP shards over.

    Under attention DP the full TP group spans every DP replica, so sharding a
    dense MLP over it makes all replicas gather each other's tokens. The
    attention-TP group keeps the dense layers inside one replica, which is the
    proven NPU layout (the same option Kimi-K3 uses). ``replicated`` still wins
    when the FFN is fully data-parallel.
    """
    if is_dense_ffn_fully_dp():
        return "replicated"
    if get_parallel().enable_dense_mlp_attn_tp and is_dp_attention_enabled():
        return "attn_tp"
    return "tp"


class Glm5NextVisionMLP(GlmOcrVisionMLP):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        swiglu_limit: float,
        bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
    ):
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            bias=bias,
            quant_config=quant_config,
            prefix=prefix,
            use_data_parallel=use_data_parallel,
        )
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor):
        gate_up, _ = self.gate_up_proj(x)
        x = swiglu_clamped(gate_up, self.swiglu_limit)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionPatchMerger(GlmOcrVisionPatchMerger):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        swiglu_limit: float,
        quant_config: Optional[QuantizationConfig] = None,
        bias: bool = False,
        prefix: str = "",
        use_data_parallel: bool = False,
    ) -> None:
        super().__init__(
            d_model=d_model,
            context_dim=context_dim,
            quant_config=quant_config,
            bias=bias,
            prefix=prefix,
            use_data_parallel=use_data_parallel,
        )
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor):
        x, _ = self.proj(x)
        x = self.extra_activation_func(self.post_projection_norm(x))
        gate_up, _ = self.gate_up_proj(x)
        x = swiglu_clamped(gate_up, self.swiglu_limit)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionBlock(GlmOcrVisionBlock):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        num_heads: int,
        swiglu_limit: float,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        attn_qkv_bias: bool = True,
        num_dummy_heads: int = 0,
        rms_norm_eps: float = 1e-5,
        use_data_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.norm1 = RMSNorm(dim, eps=rms_norm_eps)
        self.norm2 = RMSNorm(dim, eps=rms_norm_eps)
        self.attn = VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            use_qkv_parallel=True,
            qkv_bias=attn_qkv_bias,
            proj_bias=True,
            qk_normalization_by_head_size=True,
            layer_norm_eps=rms_norm_eps,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
            num_dummy_heads=num_dummy_heads,
            use_data_parallel=use_data_parallel,
            use_dp_attention_reduce=glm4v_vision_reduces_over_attn_tp(
                use_data_parallel
            ),
        )
        self.mlp = Glm5NextVisionMLP(
            dim,
            intermediate_dim,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            use_data_parallel=use_data_parallel,
            swiglu_limit=swiglu_limit,
        )


class Glm5NextVisionModel(GlmOcrVisionModel):
    def __init__(
        self,
        vision_config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_data_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.out_hidden_size = vision_config.out_hidden_size
        self.intermediate_size = vision_config.intermediate_size
        self.use_data_parallel = use_data_parallel

        self.patch_embed = GlmOcrVisionPatchEmbed(
            patch_size=vision_config.patch_size,
            temporal_patch_size=vision_config.temporal_patch_size,
            in_channels=vision_config.in_channels,
            hidden_size=self.hidden_size,
        )

        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            rotary_dim=head_dim // 2,
            max_position=8192,
            base=10000.0,
            is_neox_style=True,
        )

        self.blocks = nn.ModuleList(
            [
                Glm5NextVisionBlock(
                    dim=self.hidden_size,
                    intermediate_dim=self.intermediate_size,
                    num_heads=self.num_heads,
                    quant_config=quant_config,
                    prefix=add_prefix(f"blocks.{layer_idx}", prefix),
                    rms_norm_eps=vision_config.rms_norm_eps,
                    attn_qkv_bias=vision_config.attention_bias,
                    use_data_parallel=use_data_parallel,
                    swiglu_limit=vision_config.swiglu_limit,
                )
                for layer_idx in range(vision_config.depth)
            ]
        )
        projection_intermediate_size = getattr(
            vision_config, "projection_intermediate_size", None
        )
        self.merger = Glm5NextVisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=(
                projection_intermediate_size
                if projection_intermediate_size is not None
                else vision_config.intermediate_size
            ),
            quant_config=quant_config,
            bias=False,
            prefix=add_prefix("merger", prefix),
            use_data_parallel=use_data_parallel,
            swiglu_limit=vision_config.swiglu_limit,
        )

        # These non-overlapping patches are equivalent to unfold + linear and
        # avoid MIOpen's expensive per-shape convolution search on ROCm.
        self.downsample = Conv2dLayer(
            in_channels=vision_config.hidden_size,
            out_channels=vision_config.out_hidden_size,
            kernel_size=vision_config.spatial_merge_size,
            stride=vision_config.spatial_merge_size,
            disable_linear=False,
        )
        self.post_layernorm = GlmOcrRMSNorm(
            vision_config.hidden_size, eps=vision_config.rms_norm_eps
        )


def is_current_stream_capturing() -> bool:
    try:
        if is_npu():
            return torch.npu.is_current_stream_capturing()
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


class MergedMXFP8LinearWeights(nn.Module):
    """Output-dim concatenation of several MXFP8 linear weights, built after loading.

    The source projections load exactly as before. ``build`` copies their
    processed weights and scales into one ``weight`` [K, N_total] and one
    ``weight_scale_inv`` [K // 64, N_total, 2], keeping the strided transpose
    layout that ``NPUMXFP8LinearMethod`` expects (so one GEMM over the merged
    weights computes what the source GEMMs did). ``forward`` accepts either the
    BF16 activations or the ``(quantized activations, scale)`` pair that
    ``NPUMXFP8LinearMethod.apply`` consumes.
    """

    def __init__(self, source_names: Sequence[str]):
        super().__init__()
        self.source_names = tuple(source_names)
        self.weight: Optional[nn.Parameter] = None
        self.weight_scale: Optional[nn.Parameter] = None
        self.weight_scale_inv: Optional[nn.Parameter] = None
        self.quant_method = None
        self._kernel = None

    def build(self, owner: nn.Module) -> bool:
        """Concatenate the source weights; handles raw and processed layouts.

        Raw (end of ``load_weights``): ``weight`` [N, K] float8 and
        ``weight_scale`` [N, K // 32] uint8, as loaded from the checkpoint; the
        generic ``process_weights_after_loading`` pass then re-lays the merged
        module out exactly like its sources. Processed (``post_load_weights``
        or a lazy build): ``weight`` [K, N] and ``weight_scale_inv`` [K // 64, N, 2]
        transpose views.
        """
        sources = [getattr(owner, name, None) for name in self.source_names]
        if all(
            getattr(s, "weight_scale", None) is not None
            and getattr(s, "weight", None) is not None
            and s.weight.dtype == torch.float8_e4m3fn
            and not getattr(s, "mxfp8_tp_padding", None)
            for s in sources
        ):
            weight = torch.cat([s.weight for s in sources], dim=0)
            weight_scale = torch.cat([s.weight_scale for s in sources], dim=0)
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.weight_scale = nn.Parameter(weight_scale, requires_grad=False)
            self.weight_scale_inv = None
            # Opt in to the generic process_weights_after_loading pass.
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUMXFP8LinearMethod,
            )

            self.quant_method = NPUMXFP8LinearMethod()
            return True
        if any(
            getattr(s, "weight", None) is None
            or s.weight.dtype != torch.float8_e4m3fn
            or getattr(s, "weight_scale_inv", None) is None
            for s in sources
        ):
            self.weight = self.weight_scale = self.weight_scale_inv = None
            return False
        # [K, N] and [K//64, N, 2] are transpose views of [N, K] / [N, K//64, 2]
        # storage; concatenate that storage and transpose back.
        weight = torch.cat([s.weight.t() for s in sources], dim=0).t()
        weight_scale_inv = torch.cat(
            [s.weight_scale_inv.transpose(0, 1) for s in sources], dim=0
        ).transpose(0, 1)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale_inv = nn.Parameter(weight_scale_inv, requires_grad=False)
        self.weight_scale = None
        self.quant_method = None
        return True

    def forward(self, x):
        if self._kernel is None:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUMXFP8LinearMethod,
            )

            self._kernel = NPUMXFP8LinearMethod()
        return self._kernel.apply(self, x)


class Glm5NextLinearAttention(nn.Module):
    _PACKED_MODULES_MAPPING = {
        "fused_qkvbfg_a_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
            "b_proj",
            "f_a_proj",
            "g_a_proj",
        ],
        "fused_bfg_a_proj": ["b_proj", "f_a_proj", "g_a_proj"],
        "fused_fg_b_proj": ["f_b_proj", "g_b_proj"],
    }

    @classmethod
    def _can_fuse_bfg_mxfp8(
        cls,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> bool:
        """Whether b_proj/f_a_proj/g_a_proj are all ModelSlim MXFP8 projections.

        They read the same activations, so their FP8 weights and uint8 scales can
        be concatenated along the output dim for prefill. The 32-element scale
        groups along K are untouched by that concatenation, so the merged GEMM
        computes exactly what the three separate GEMMs did.
        """
        if quant_config is None or quant_config.get_name() != "modelslim":
            return False
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
            ModelSlimMXFP8Scheme,
        )

        for proj in ("b_proj", "f_a_proj", "g_a_proj"):
            probe = LinearBase(1, 1)
            try:
                quant_config.get_quant_method(probe, prefix=f"{prefix}.{proj}")
            except Exception:
                return False
            if not isinstance(getattr(probe, "scheme", None), ModelSlimMXFP8Scheme):
                return False
        return True

    @classmethod
    def _can_fuse_proj(
        cls,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *fused_projs: str,
    ) -> bool:
        if get_lora().enable_lora or get_lora().lora_paths:
            return False
        if quant_config is None:
            return True
        if quant_config.get_name() not in {
            "fp8",
            "mxfp8",
            "modelopt_fp8",
            "modelopt_fp4",
            "modelopt_mixed",
            "quark",
        }:
            return False

        source_projs = [
            proj
            for fused_proj in fused_projs
            for proj in cls._PACKED_MODULES_MAPPING[fused_proj]
        ]
        if "fused_qkvbfg_a_proj" in fused_projs:
            source_projs.append("qkv_proj")
        return all(
            quant_config.is_linear_unquantized(f"{prefix}.{proj}")
            for proj in source_projs
        )

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        config: Glm5NextTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        rms_norm_eps: float = 1e-5,
        prefix: str = "",
        reduce_results: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.kda_layout = None
        if get_parallel().kda_tp_size > 1:
            from sglang.srt.distributed.parallel_state import get_kda_tp_group

            if not getattr(config, "is_csa", False) or reduce_results:
                raise ValueError("KDA TP requires GLM-CSA with a local O projection")
            self.kda_layout = KdaHeadLayout.from_group(
                get_kda_tp_group(),
                config.linear_attn_config["num_heads"],
                config.linear_layer_ids,
            )
            head_shard_size = self.kda_layout.tp
            head_parallel_group = "kda_tp"
        else:
            head_shard_size = linear_attn_tp_size()
            head_parallel_group = linear_attn_parallel_group()

        self.hidden_size = hidden_size
        self.config = config
        self.head_dim = config.linear_attn_config["head_dim"]
        self.num_heads = config.linear_attn_config["num_heads"]
        self.num_k_heads = config.linear_attn_config["num_heads"]
        self.num_v_heads = config.linear_attn_config["num_heads"]
        self.head_k_dim = config.linear_attn_config["head_dim"]
        self.head_v_dim = config.linear_attn_config["head_dim"]
        self.layer_idx = layer_idx
        self.prefix = prefix
        assert self.num_heads % head_shard_size == 0
        self.local_num_heads = divide(self.num_heads, head_shard_size)

        projection_size = self.head_dim * self.num_heads
        self.conv_size = config.linear_attn_config["short_conv_kernel_size"]

        self.do_fuse_qkvbfg = self._can_fuse_proj(
            quant_config, prefix, "fused_qkvbfg_a_proj", "fused_fg_b_proj"
        )
        self.fuse_bfg = not self.do_fuse_qkvbfg and self._can_fuse_proj(
            quant_config, prefix, "fused_bfg_a_proj", "fused_fg_b_proj"
        )
        if self.do_fuse_qkvbfg:
            self.qkvb_sizes = [
                projection_size,
                projection_size,
                projection_size,
                self.num_heads,
            ]
            self.fg_sizes = [self.head_dim, self.head_dim]

            self.fused_qkvbfg_a_proj = MergedColumnParallelRepeatedLinear(
                self.hidden_size,
                self.qkvb_sizes,
                self.fg_sizes,
                quant_config=None,
                prefix=f"{prefix}.fused_qkvbfg_a_proj",
                parallel_group=head_parallel_group,
            )
            self.split_sizes = [
                3 * projection_size // head_shard_size,
                self.num_heads // head_shard_size,
                2 * self.head_dim,
            ]
            self.fused_fg_b_proj = ColumnParallelBatchedLinear(
                2,
                self.head_dim,
                projection_size,
                dtype=self.fused_qkvbfg_a_proj.params_dtype,
                parallel_group=head_parallel_group,
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.num_heads,
                self.num_k_heads,
                bias=False,
                quant_config=quant_config,
                parallel_group=head_parallel_group,
                prefix=f"{prefix}.qkv_proj",
            )

            if self.fuse_bfg:
                self.fused_bfg_a_proj = MergedColumnParallelRepeatedLinear(
                    self.hidden_size,
                    [self.num_heads],
                    [self.head_dim, self.head_dim],
                    quant_config=None,
                    prefix=f"{prefix}.fused_bfg_a_proj",
                    parallel_group=head_parallel_group,
                )
                self.bfg_split_sizes = [self.local_num_heads, 2 * self.head_dim]
                self.fused_fg_b_proj = ColumnParallelBatchedLinear(
                    2,
                    self.head_dim,
                    projection_size,
                    dtype=self.fused_bfg_a_proj.params_dtype,
                    parallel_group=head_parallel_group,
                )
            else:
                self.f_a_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.f_a_proj",
                )

                self.f_b_proj = ColumnParallelLinear(
                    self.head_dim,
                    projection_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.f_b_proj",
                    parallel_group=head_parallel_group,
                )

                self.b_proj = ColumnParallelLinear(
                    self.hidden_size,
                    self.num_heads,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.b_proj",
                    parallel_group=head_parallel_group,
                )

                self.g_a_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.g_a_proj",
                )
                self.g_b_proj = ColumnParallelLinear(
                    self.head_dim,
                    projection_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.g_b_proj",
                    parallel_group=head_parallel_group,
                )

        # Prefill-only merge of b_proj/f_a_proj/g_a_proj for ModelSlim MXFP8
        # checkpoints: the three projections stay in place (decode, and any
        # non-extend batch, keeps using them); the merged copy is built in
        # post_load_weights and used by extend batches only.
        self.fuse_bfg_prefill = (
            not self.do_fuse_qkvbfg
            and not self.fuse_bfg
            and self._can_fuse_bfg_mxfp8(quant_config, prefix)
        )
        if self.fuse_bfg_prefill:
            from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
                ModelSlimMXFP8Scheme,
            )

            self.prefill_fused_bfg_a_proj = MergedMXFP8LinearWeights(
                ("b_proj", "f_a_proj", "g_a_proj")
            )
            self.prefill_bfg_split_sizes = [self.local_num_heads, 2 * self.head_dim]
            # qkv_proj reads the same activations: when it is MXFP8 too, one
            # dynamic quant feeds both the qkv GEMM and the merged GEMM.
            self.prefill_share_qkv_quant = isinstance(
                getattr(self.qkv_proj, "scheme", None), ModelSlimMXFP8Scheme
            )

        self.dt_bias = nn.Parameter(
            torch.empty(divide(projection_size, head_shard_size), dtype=torch.float32)
        )

        set_weight_attrs(
            self.dt_bias,
            {
                "weight_loader": sharded_weight_loader(
                    0, parallel_group=head_parallel_group
                )
            },
        )

        self.qkv_conv1d = MergedColumnParallelLinear(
            input_size=self.conv_size,
            output_sizes=[projection_size, projection_size, projection_size],
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.qkv_conv1d",
            parallel_group=head_parallel_group,
        )
        # ColumnParallelLinear's loader cannot reshape conv1d weights, so add the
        # singleton dimension after construction.
        self.qkv_conv1d.weight.data = self.qkv_conv1d.weight.data.unsqueeze(1)

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(
            self.A_log,
            {
                "weight_loader": sharded_weight_loader(
                    2, parallel_group=head_parallel_group
                )
            },
        )

        self.o_norm = FusedRMSNormGated(
            self.head_dim, eps=rms_norm_eps, activation="sigmoid"
        )
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            reduce_results=reduce_results,
            parallel_group=head_parallel_group,
        )

        conv_weights = self.qkv_conv1d.weight.squeeze(1)
        bias = self.qkv_conv1d.bias

        self.attn = RadixLinearAttention(
            layer_id=self.layer_idx,
            num_q_heads=self.local_num_heads,
            num_k_heads=self.local_num_heads,
            num_v_heads=self.local_num_heads,
            head_q_dim=self.head_k_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_weights=conv_weights,
            bias=bias,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )

        self.attn.lower_bound = config.linear_attn_config.get("gate_lower_bound", None)
        # Set by _prepare_fused_decode() once weights are loaded: decode batches
        # below the cap offer the fused KDA kernel, 0 keeps the unfused chain.
        self.attn._k3_fused_decode_args = None
        self._kda_fused_decode_max_tokens = 0
        self._direct_weight_update_error = None
        # Upstream 28835ce MegaKDA target-verify handoff (env-gated, NPU only):
        # the vendored cannbot kernel consumes the raw pre-projection hidden
        # states plus the full weight bundle, so the projections / o_norm /
        # o_proj below are skipped on the covered path.
        self.attn._megakda_weights = None
        self.attn._megakda_prepared = False

    def _prepare_fused_decode(self) -> None:
        """Static inputs of the fused KDA decode kernel, stashed on the attention
        layer for the KDA backend: per-segment transposed fp32 conv weights, dense
        conv bias and fp32 output-norm weight. Rebuilt in place on later weight
        loads, since captured CUDA graphs hold these buffers."""
        layer = self.attn
        seg = self.local_num_heads * self.head_dim
        if (
            not _is_cuda
            # The kernel stages the state with TMA (a trap below SM90) and was
            # measured on Hopper and datacenter Blackwell only.
            or _device_sm // 10 not in (9, 10)
            or self.local_num_heads not in kda_fused_decode.SUPPORTED_HEADS
            or self.head_dim != 128
            or self.conv_size != 4
            or layer.lower_bound is None
            or layer.conv_weights.dtype != torch.float32
        ):
            return
        wt = layer.conv_weights.t()  # [4, 3 * seg]
        conv_bias = (
            layer.bias.float()
            if layer.bias is not None
            else torch.zeros(3 * seg, dtype=torch.float32, device=wt.device)
        )
        fresh = (
            wt[:, :seg].contiguous(),
            wt[:, seg : 2 * seg].contiguous(),
            wt[:, 2 * seg :].contiguous(),
            conv_bias.contiguous(),
            layer.A_log.detach().reshape(-1),
            self.o_norm.weight.data.float().contiguous(),
        )
        old = layer._k3_fused_decode_args
        layer._k3_fused_decode_args = (
            *(
                bind_or_assign(None if old is None else old[i], t)
                for i, t in enumerate(fresh)
            ),
            float(self.o_norm.eps),
        )
        self._kda_fused_decode_max_tokens = (
            _KDA_FUSED_DECODE_MAX_BLOCKS_SM90 // self.local_num_heads
            if _device_sm // 10 == 9
            else math.inf
        )
        self._direct_weight_update_error = (
            "load_format='direct' does not refresh the GLM-5.3-Flash fused KDA "
            "decode buffers; update weights with the default load format."
        )

    def _prepare_mega_kda(self) -> None:
        """Deprecated: upstream MegaKDA prepares weights lazily.

        Kept as a no-op for callers that still invoke it; the weight bundle is
        built on the first eligible verify step by
        ``megakda_verify.megakda_verify_eligible``.
        """
        return

    def forward_qkvbfg_prefill_fused(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        quantized_hidden = None
        if self.prefill_share_qkv_quant:
            # Quantize the activations once; apply() accepts the
            # (quantized activations, scale) pair and skips its own dynamic quant.
            from sgl_kernel_npu.operators import quant as npu_quant_ops

            act = hidden_states
            if act.dtype not in (torch.float16, torch.bfloat16):
                act = act.to(torch.bfloat16)
            qx, input_scale = npu_quant_ops.dynamic_mx_quant(
                act.reshape(-1, act.shape[-1]), dst_type=torch.float8_e4m3fn
            )
            quantized_hidden = (qx, input_scale)
        qkv, _ = self.qkv_proj(
            hidden_states if quantized_hidden is None else quantized_hidden
        )
        fused_states = self.prefill_fused_bfg_a_proj(
            hidden_states if quantized_hidden is None else quantized_hidden
        )
        if quantized_hidden is not None:
            # apply() rebuilds the output shape from the 2D quantized activations
            shape = (*hidden_states.shape[:-1], -1)
            qkv = qkv.reshape(shape)
            fused_states = fused_states.reshape(shape)

        beta, fg_a_states = torch.split(
            fused_states, self.prefill_bfg_split_sizes, dim=-1
        )
        # Two matmuls reading the f_a / g_a column slices in place.
        f_a_states, g_a_states = fg_a_states.split(self.head_dim, dim=-1)
        forget_gate = self.f_b_proj(f_a_states)[0]
        g_proj_states = self.g_b_proj(g_a_states)[0]
        return qkv, beta, forget_gate, g_proj_states

    def forward_qkvbfg(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        if self.fuse_bfg_prefill and forward_batch.forward_mode.is_extend():
            merged = self.prefill_fused_bfg_a_proj
            if merged.weight is None and not is_current_stream_capturing():
                # Loaders that run neither hook above: weights are final by the
                # first forward. Never build while a graph is being captured.
                merged.build(self)
            if merged.weight_scale_inv is not None:
                return self.forward_qkvbfg_prefill_fused(hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)

        if self.fuse_bfg:
            fused_states = self.fused_bfg_a_proj(hidden_states)
            beta, fg_a_states = torch.split(fused_states, self.bfg_split_sizes, dim=-1)
            forget_gate, g_proj_states = self.fused_fg_b_proj(
                fg_a_states.view(-1, 2, self.head_dim).transpose(0, 1)
            )
        else:
            beta = self.b_proj(hidden_states)[0]
            forget_gate = self.f_b_proj(self.f_a_proj(hidden_states)[0])[0]
            g_proj_states = self.g_b_proj(self.g_a_proj(hidden_states)[0])[0]

        return (
            qkv,
            beta,
            forget_gate,
            g_proj_states,
        )

    def forward_qkvbfg_fused(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ):
        fused_states = self.fused_qkvbfg_a_proj(hidden_states)

        qkv, beta, fg_a_states = torch.split(fused_states, self.split_sizes, dim=-1)

        forget_gate, g_proj_states = self.fused_fg_b_proj(
            fg_a_states.view(-1, 2, self.head_dim).transpose(0, 1)
        )

        return (
            qkv,
            beta,
            forget_gate,
            g_proj_states,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> torch.Tensor:
        if self.kda_layout is not None:
            from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
                active_megakda_backend,
            )

            if get_forward().sp_active or self.o_proj.use_decode_attn_tp:
                raise RuntimeError("KDA TP cannot combine independent token reductions")
            backend = active_megakda_backend()
            rows = backend.kda_tp_batch(forward_batch, self.layer_idx)
            if rows.fused:
                return backend.forward_megakda_tp(self.attn, rows, hidden_states)
            return rows.forward(hidden_states, forward_batch, self.forward_local_heads)
        if forward_batch.forward_mode.is_idle():
            return hidden_states
        return self.forward_local_heads(hidden_states, forward_batch)

    def forward_local_heads(self, hidden_states, forward_batch):
        from sglang.srt.layers.cp.interleave import (
            cp_interleave_to_sequence_order,
            cp_sequence_to_interleave_order,
        )

        # Fused target-verify path: one megakernel replaces the projections,
        # conv1d, recurrence, gated norm and output projection. It needs the
        # raw attention input, so it must run before any interleave reshape.
        # This is the upstream 28835ce handoff: it returns rank-local projected
        # hidden states, so the Radix preallocated-output contract is bypassed
        # deliberately (see the interleave round-trip below).
        if is_npu() and forward_batch.forward_mode.is_target_verify():
            from sglang.srt.hardware_backend.npu.attention.megakda_verify import (
                active_megakda_backend,
                megakda_verify_eligible,
            )

            if megakda_verify_eligible(self, forward_batch, hidden_states):
                gathered_rows = hidden_states.shape[0]
                hidden_states = cp_interleave_to_sequence_order(
                    hidden_states, forward_batch
                )
                output = active_megakda_backend().forward_megakda_verify(
                    self.attn, forward_batch, hidden_states, self.attn._megakda_weights
                )
                return cp_sequence_to_interleave_order(
                    output, forward_batch, gathered_rows
                )
            pool = getattr(active_megakda_backend(), "state_pool", None)
            if (
                self.kda_layout is None
                and getattr(pool, "megakda_lazy_pending", None) is not None
            ):
                raise RuntimeError(
                    "Cannot fall back from MegaKDA with pending lazy replay. "
                    "Check MegaKDA eligibility or disable SGLANG_NPU_MEGAKDA_LAZY_REPLAY."
                )

        gathered_rows = hidden_states.shape[0]
        hidden_states = cp_interleave_to_sequence_order(hidden_states, forward_batch)

        if self.do_fuse_qkvbfg:
            mixed_qkv, beta, forget_gate, g_proj_states = self.forward_qkvbfg_fused(
                hidden_states, forward_batch
            )
        else:
            mixed_qkv, beta, forget_gate, g_proj_states = self.forward_qkvbfg(
                hidden_states, forward_batch
            )

        if not forward_batch.logical_forward_mode.is_decode():
            forget_gate = forget_gate.unsqueeze(0)
        beta = beta.unsqueeze(0)

        # Offer the output-norm gate to the fused decode kernel (the same
        # attempt-and-verify handoff as Kimi-K3); an unconsumed stash means the
        # backend ran the unfused chain and o_norm is applied here.
        fused_onorm = (
            forward_batch.forward_mode.is_decode()
            and mixed_qkv.shape[0] < self._kda_fused_decode_max_tokens
        )
        if fused_onorm:
            self.attn._k3_onorm_gate = g_proj_states
            self.attn._k3_onorm_consumed = False

        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=forget_gate,
            b=beta,
        )

        if fused_onorm:
            self.attn._k3_onorm_gate = None
            fused_onorm = self.attn._k3_onorm_consumed
        if not fused_onorm:
            norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))
            core_attn_out = self.o_norm(core_attn_out, norm_gate)
        core_attn_out = core_attn_out.squeeze(0).flatten(-2)

        return cp_sequence_to_interleave_order(
            self.o_proj(core_attn_out, skip_all_reduce=self.kda_layout is not None)[0],
            forward_batch,
            gathered_rows,
        )


class Glm5NextDecoderLayer(nn.Module):
    _kda_build_ep_mask = False

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config
        rope_theta = config.rope_theta
        rope_scaling = config.rope_scaling
        max_position_embeddings = config.max_position_embeddings
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.layer_id = layer_id
        self.is_nextn = is_nextn
        self.prefetch_first_csa_layer = False
        # The MTP/NextN slot reuses the draft-local index 0, which is a KDA
        # layer in the target config. The checkpoint's MTP block is CSA, so the
        # draft must skip the KDA branch and take the CSA attention.
        self.is_linear_attn = (not is_nextn) and config.is_kda_layer(layer_id)
        # A TP8 KDA first layer emits the EP mask with its owner descriptors.
        # CSA-first targets and NEXTN do not run that prologue.
        self._kda_build_ep_mask = (
            is_nextn or (layer_id == 0 and not self.is_linear_attn)
        ) and get_parallel().kda_tp_size > 1
        # Layer-level for the target: in a hybrid stack only the non-KDA layers
        # are CSA.  The NextN slot is the checkpoint's CSA block, so it takes
        # the model-level answer.
        self.is_csa = (
            bool(getattr(config, "is_csa", False))
            if is_nextn
            else (
                bool(getattr(config, "is_csa", False))
                and not config.is_kda_layer(layer_id)
            )
        )

        if self.is_linear_attn:
            self.self_attn = Glm5NextLinearAttention(
                layer_idx=layer_id,
                hidden_size=config.hidden_size,
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                rms_norm_eps=config.rms_norm_eps,
                reduce_results=False,
            )
        elif self.is_csa:
            from sglang.srt.models.glm_csa_attention import GlmCsaAttention

            self.self_attn = GlmCsaAttention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
                reduce_results=False,
            )
        else:
            self.self_attn = DeepseekV2AttentionMLA(
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                quant_config=quant_config,
                layer_id=layer_id,
                reduce_results=False,
                prefix=add_prefix("self_attn", prefix),
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                skip_rope=True,
            )

        if config.q_lora_rank is None and envs.SGLANG_USE_AG_AFTER_QLORA.get():
            raise ValueError(
                "SGLANG_USE_AG_AFTER_QLORA only supports the model with q_lora_rank"
            )

        self.is_layer_sparse = self._is_layer_sparse(
            config, layer_id, is_nextn=is_nextn
        )

        if self.is_layer_sparse:
            self.mlp = Glm5NextMoE(
                config=config,
                quant_config=moe_quant_config_override or quant_config,
                prefix=add_prefix("mlp", prefix),
                layer_id=self.layer_id,
                alt_stream=alt_stream,
                is_nextn=is_nextn,
                reduce_results=False,
            )
            # The HF text config can carry a checkpoint-specific model_type.
            self.mlp._glm_stage4 = True
        else:
            mlp_parallel_group = _dense_mlp_parallel_group()
            self.mlp = Glm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group=mlp_parallel_group,
                swiglu_limit=config.swiglu_limit,
                reduce_results=False,
                allow_fused_down=False,
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        ffn_norm = NextNMoENorm if is_nextn and is_npu() else RMSNorm
        self.post_attention_layernorm = ffn_norm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.attn_identity_res = not bool(getattr(config, "mhc", True))
        self._dense_activation = None
        self._dense_mhc = False
        self._dense_staged = None
        self.ffn_identity_res = bool(getattr(config, "mhc_identity_res", False))
        # Pre-split hc_ffn_fn blocks for the NPU mix_a boundary, filled once after
        # weights load (see Glm5NextForConditionalGeneration._prepare_ffn_fn_bf16_split).
        # None until then, and when the layer is not a mixed mHC/iHC FFN.
        self._hc_ffn_bf16_hi = None
        self._hc_ffn_bf16_lo = None
        if self.config.mhc:
            hc_mult = config.hc_mult
            mix_hc = (2 + hc_mult) * hc_mult
            hc_dim = hc_mult * config.hidden_size

            # Keep mHC params directly on the decoder layer so their names match
            # the checkpoint verbatim.
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self.hc_attn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32)
            )

            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self.hc_ffn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32)
            )

        terminal = layer_id == (1 if is_nextn else config.num_hidden_layers) - 1
        is_sparse = self._is_layer_sparse(config, layer_id, is_nextn)
        # Let the next attention consume the pending iHC update. The dense
        # transition keeps its original exit contract when TBO splits the batch.
        self._mhc_fused_boundary = (
            bool(getattr(config, "mhc", False))
            and fused_boundary_enabled()
            and not is_batch_invariant_mode_enabled()
        )
        self._mhc_full_fused = self._should_defer_ffn_post(
            config, layer_id, is_nextn=is_nextn
        )
        self._mhc_attn_read_fused = (
            self._mhc_fused_boundary
            and mhc_post_pre_full_available()[0]
        )
        if is_sparse and layer_id == config.first_k_dense_replace:
            ok_full, why_full = mhc_post_pre_full_available()
            print_info_once(
                "GLM mHC FFN->attn boundary: "
                f"defer={self._mhc_full_fused} "
                f"read_fused={self._mhc_attn_read_fused} "
                f"terminal={terminal}"
            )
            if self._mhc_fused_boundary and not ok_full:
                print_info_once(f"GLM mHC FFN->attn fusion unavailable: {why_full}")
        mhc = None
        if self.config.mhc:
            post_contract = None
            if terminal and is_npu() and not is_batch_invariant_mode_enabled():
                from sglang.kernels.ops.attention.csa import glm_csa_graph_ops

                if glm_csa_graph_ops.enabled("FUSE_LM_PRE"):
                    post_contract = self.hc_post_contract
            mhc = MHCState(
                hc_post_contract=post_contract,
                hc_mult=config.hc_mult,
                hc_attn_pre=self.hc_attn_pre,
                hc_ffn_pre=self.hc_ffn_pre,
                hc_post=self.hc_post,
                hc_ffn_post_pre=(
                    self.hc_ffn_post_pre
                    if is_cross_layer_mhc_fusion_enabled() and not self.ffn_identity_res
                    else None
                ),
                mix_mhc_post_ihc_pre=(
                    self._mix_mhc_post_ihc_pre if self.ffn_identity_res else None
                ),
                hc_attn_post_pre=(
                    self.hc_attn_post_pre if self._mhc_attn_read_fused else None
                ),
                initial_hidden_size=(
                    config.hidden_size
                    if layer_id == 0
                    and self.is_linear_attn
                    and self._mhc_attn_read_fused
                    and config.hc_mult == 4
                    and get_parallel().kda_tp_size == 8
                    else 0
                ),
                defer_ffn_post=self._mhc_full_fused,
                is_last_layer=terminal,
            ).residual_ops()
        attn, ffn = self.stage_facts(config, layer_id, is_nextn=is_nextn, mhc=mhc)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (
                attn,
                self.input_layernorm,
                {
                    "qkv_latent_func": self.self_attn.prepare_qkv_latent
                    if not (self.is_linear_attn or self.is_csa)
                    else None,
                },
            ),
            (ffn, self.post_attention_layernorm),
        )

    @classmethod
    def _is_pp_stage_last(cls, num_hidden_layers: int, layer_id: int) -> bool:
        pp_size = get_parallel().pp_size
        if pp_size <= 1:
            return False
        for rank in range(pp_size - 1):
            _, end_layer = get_pp_indices(num_hidden_layers, rank, pp_size)
            if layer_id == end_layer - 1:
                return True
        return False

    @classmethod
    def _should_defer_ffn_post(
        cls, config, layer_id: int, *, is_nextn: bool = False
    ) -> bool:
        terminal = layer_id == (1 if is_nextn else config.num_hidden_layers) - 1
        is_sparse = cls._is_layer_sparse(config, layer_id, is_nextn=is_nextn)
        next_layer_is_sparse = cls._is_layer_sparse(
            config, layer_id + 1, is_nextn=False
        )
        return (
            bool(getattr(config, "mhc", False))
            and fused_boundary_enabled()
            and not is_batch_invariant_mode_enabled()
            and not terminal
            and (is_nextn or not cls._is_pp_stage_last(config.num_hidden_layers, layer_id))
            and (
                is_sparse
                or dense_boundary_enabled(
                    next_sparse=next_layer_is_sparse,
                    identity_post=bool(getattr(config, "mhc_identity_res", False)),
                )
            )
            and mhc_post_pre_full_available()[0]
        )

    @classmethod
    def stage_facts(cls, config, layer_id, *, is_nextn=False, mhc=None):
        """The attention and FFN stages the layer at ``layer_id`` declares:
        the model's shared declaration function (see make_layers), which the
        layer declares itself with. The config selects the residual: a plain
        one, or hyper-connection streams, read and updated by ``mhc``, the
        layer's own reads and updates of them; without it, the stages
        declare what those do."""
        if config.mhc:
            residual = (
                MHCState.facts(
                    defer_ffn_post=cls._should_defer_ffn_post(
                        config, layer_id, is_nextn=is_nextn
                    )
                )
                if mhc is None
                else mhc
            )
        else:
            residual = PLAIN_RESIDUAL_OPS
        sparse = cls._is_layer_sparse(config, layer_id, is_nextn=is_nextn)
        # KDA heads follow the linear-attention parallel group.  Under CP-TP
        # group sharing with attention DP that group is the per-replica CP
        # group: the layer reads this replica's whole sequence (the stage
        # boundary gathers the CP shards) and owes its sum over that group.
        # NextN is CSA-only. Sharded decode already sums KDA partials
        # when it returns each request to its attention-DP owner.
        attn_group = SumGroup.ATTN_TP
        if (
            not is_nextn
            and config.is_kda_layer(layer_id)
            and get_parallel().kda_tp_size == 1
        ):
            head_group = linear_attn_parallel_group()
            if head_group == "tp":
                attn_group = SumGroup.TP
            elif head_group == "attn_cp":
                attn_group = SumGroup.ATTN_CP
        return (
            declare_attn(
                read=residual.attn_readout,
                update=residual.attn_update,
                tp_group=attn_group,
            ),
            declare_ffn(
                sparse=sparse,
                next_layer_sparse=cls._is_layer_sparse(
                    config, layer_id + 1, is_nextn=False
                ),
                read=residual.ffn_readout,
                update=residual.ffn_update,
                # The dense MLP is built with this same group, so the boundary
                # sums its partial output over that group instead of the full
                # TP group (which would gather every DP replica's tokens).
                dense_tp_size=(
                    None
                    if sparse
                    else resolve_linear_parallel_group(_dense_mlp_parallel_group())[1]
                ),
            ),
        )

    def _hc_pre(
        self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps,
        identity_res,
    ):
        if identity_res:
            return self._ihc_pre(
                hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps
            )
        return _hc_pre_fn(
            x=hidden_states,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_mult=self.config.hc_mult,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            sinkhorn_iters=self.config.hc_sinkhorn_iters,
            post_mult_value=_MHC_POST_MULT_VALUE,
            hc_norm_weight=None,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
        )

    def _ihc_pre(
        self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps
    ):
        """Identity hyper-connection pre (glm-kernel-ref/iHC)."""
        hc_mult = self.config.hc_mult
        hidden_size = self.config.hidden_size
        num_tokens = hidden_states.shape[0]

        # The CCE kernel always runs Post then Pre; a zero-weight Post leaves
        # the residual bit-identical (no clamp), so the same launch computes
        # this Pre alone.  Returns the same (layer_input, None, post, False).
        # TODO
        fused = self._ihc_pre_fused(
            hc_fn, hc_scale, hc_base, hidden_states, num_tokens, hc_mult, hidden_size
        )
        if fused is not None:
            return fused

        residual = hidden_states.reshape(num_tokens, hc_mult, hidden_size)
        flat = residual.reshape(num_tokens, hc_mult * hidden_size).float()
        rms = torch.rsqrt(
            flat.square().mean(dim=-1, keepdim=True) + self.config.rms_norm_eps
        )
        mixes = F.linear(flat, hc_fn[: 2 * hc_mult]) * rms
        pre = (
            torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult])
            + self.config.hc_eps
        )
        post = _MHC_POST_MULT_VALUE * torch.sigmoid(
            mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
            + hc_base[hc_mult : 2 * hc_mult]
        )
        # The reference applies the layer's input norm after ihc_pre; return the
        # unnormalized mix (norm_fused=False) so MHCState runs out_norm once.
        layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1)
        layer_input = layer_input.to(hidden_states.dtype)
        return layer_input, None, post, False

    def _ihc_pre_fused(
        self, hc_fn, hc_scale, hc_base, hidden_states, num_tokens, hc_mult, hidden_size
    ):
        """Pre through the CCE kernel, or ``None`` to take the PyTorch path."""
        if num_tokens == 0:
            return None
        reason = ihc_unavailable_reason(
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            dtype=hidden_states.dtype,
            num_tokens=num_tokens,
        )
        if reason is not None:
            print_info_once(f"GLM iHC pre falls back to PyTorch: {reason}")
            return None
        residual = hidden_states.reshape(num_tokens, hc_mult, hidden_size)
        # A zero Post gate with no clamp is the identity on the residual, so the
        # kernel's Post step passes the input through untouched.  ``x`` is
        # multiplied by that zero gate, so its values never reach the result;
        # it still has to exist as a contiguous [T, H] bf16 operand.
        x_operand = torch.zeros(
            num_tokens, hidden_size, dtype=hidden_states.dtype, device=hidden_states.device
        )
        post_mix = torch.zeros(
            num_tokens, hc_mult, dtype=torch.float32, device=hidden_states.device
        )
        _, _, post, layer_input, _ = ihc_post_pre(
            x=x_operand,
            residual=residual,
            post_mix=post_mix,
            fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=self.config.rms_norm_eps,
            hc_pre_eps=self.config.hc_eps,
            hc_post_mult_value=_MHC_POST_MULT_VALUE,
            post_soft_clamp_limit=None,
        )
        return layer_input, None, post, False

    def hc_attn_pre(self, hidden_states, out_norm_weight, out_norm_eps):
        return self._hc_pre(
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            hidden_states,
            out_norm_weight,
            out_norm_eps,
            identity_res=self.attn_identity_res,
        )

    def hc_ffn_pre(self, hidden_states, out_norm_weight, out_norm_eps):
        return self._hc_pre(
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            hidden_states,
            out_norm_weight,
            out_norm_eps,
            identity_res=self.ffn_identity_res,
        )

    def hc_attn_post_pre(self, hidden_states, residual, h_post, out_norm=None):
        """Fused iHC Post + full mHC Pre + RMSNorm for a deferred FFN output.

        Runs in the next layer's attention read when the previous
        layer deferred its FFN write-back. Returns ``(layer_input, new_residual,
        h_res, h_post)`` or ``None`` to take the PyTorch path.
        """
        # At stack entry there is no previous FFN. The kernel broadcasts
        # the embedding into four residual streams without a Post or clamp.
        initial = residual is None and h_post is None
        if not self._mhc_attn_read_fused or (residual is None) != (h_post is None):
            return None
        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0 or hidden_states.dtype != torch.bfloat16:
            return None
        if out_norm is None:
            return None
        hc_mult = self.config.hc_mult
        # The kernel reads the FFN-input norm gamma as fp32; the module stores it
        # in the checkpoint dtype. ``_prepare_mhc_norm_weight_fp32`` caches the
        # cast copy at load so the boundary does not convert the 7168-element
        # weight on every launch.
        norm_weight = getattr(out_norm, "_mhc_norm_weight_fp32", None)
        if norm_weight is None:
            norm_weight = out_norm.weight.data.float()
        norm_eps = out_norm.variance_epsilon
        limit = getattr(self.config, "layer_soft_clamp_limit", None)
        try:
            out = mhc_post_pre_full(
                x=hidden_states,
                residual=(
                    None if initial else residual.reshape(num_tokens, hc_mult, hidden_size)
                ),
                post_mix=None if initial else h_post.reshape(num_tokens, hc_mult),
                fn=self.hc_attn_fn,
                hc_scale=self.hc_attn_scale,
                hc_base=self.hc_attn_base,
                rms_eps=self.config.rms_norm_eps,
                hc_pre_eps=self.config.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                post_soft_clamp_limit=limit,
                sinkhorn_eps=self.config.hc_eps,
                sinkhorn_iters=self.config.hc_sinkhorn_iters,
                rmsnorm_weight=norm_weight,
                rmsnorm_eps=norm_eps,
            )
        except (RuntimeError, ValueError):
            return None
        new_residual, _pre, post, comb, _layer_input, y_normed = out
        if y_normed is None:
            return None
        return (
            y_normed,
            new_residual.reshape(num_tokens, -1),
            comb.reshape(num_tokens, hc_mult * hc_mult),
            post.reshape(num_tokens, hc_mult),
        )

    def hc_ffn_post_pre(
        self, hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
    ):
        # Fuses hc_post into the pre-norm GEMM; the mhc_pre big-fuse stage
        # still launches separately, so this is two launches instead of three.
        assert self.config.mhc, "hc_ffn_post_pre is only valid when config.mhc=True"
        if self.ffn_identity_res:
            return None
        num_tokens, hidden_size = hidden_states.shape
        # The fused boundary is used only up to a token count, so in batch-invariant
        # mode a token's kernels would follow its batch size.
        if (
            num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS
            or is_batch_invariant_mode_enabled()
        ):
            return None
        hc_mult = self.config.hc_mult
        fused = apply_mhc_post_pre_boundary(
            layer_input=hidden_states,
            residual=residual.view(num_tokens, hc_mult, hidden_size),
            post=h_post.view(num_tokens, hc_mult),
            comb=h_res.view(num_tokens, hc_mult, hc_mult),
            hc_fn=self.hc_ffn_fn,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            hc_mult=hc_mult,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            hc_post_mult=_MHC_POST_MULT_VALUE,
            sinkhorn_iters=self.config.hc_sinkhorn_iters,
            norm_weight=out_norm_weight,
            norm_eps=out_norm_eps,
            # Matches DeepSeek-V4's two hc_ffn_fn boundaries; the Triton tier's
            # parameter is hc_fn_t and this fn has the same [mix_hc, hc_dim] layout.
            fn_transpose=True,
        )
        if fused is None:
            return None
        next_residual, layer_input, post, comb, norm_fused = fused
        return (
            layer_input,
            next_residual.reshape(num_tokens, -1),
            comb.reshape(num_tokens, hc_mult * hc_mult),
            post.reshape(num_tokens, hc_mult),
            norm_fused,
        )

    def _mix_mhc_post_ihc_pre(
        self, hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
    ):
        """NPU fused mHC-post + iHC-pre + FFN-norm for a mixed mHC/iHC layer.

        Runs ``fused_mhc_post_ihc_pre_norm`` (operator mix_a) when the FFN uses
        iHC (``ffn_identity_res``) and the Ascend CCE kernel is usable. Returns
        ``(hidden_states, residual, h_post)`` with the norm applied inside the
        kernel, or ``None`` to let ``MHCState`` run its serial
        ``hc_post``/``_ihc_pre``/``out_norm`` chain.
        """
        from sglang.srt.layers.fused_mhc_ihc_ops import (
            mix_a_boundary,
            mix_a_unavailable_reason,
            quant_output_available,
        )
        from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
            _PENDING_ROUTE_ATTR,
            _UNSET_PENDING_ROUTE,
            deep_gemm_unified_enabled,
            is_deep_gemm_mega_moe_experts_ready,
            resolve_mega_moe_buffer,
        )

        # A fallback path must never inherit a marker set by an earlier layer.
        experts = getattr(self.mlp, "experts", None)
        if experts is not None:
            experts._mega_moe_x_in_buffer = None
            setattr(experts, _PENDING_ROUTE_ATTR, _UNSET_PENDING_ROUTE)
        if h_res is None:
            # iHC post path expects a comb matrix; mix_a needs the mHC post's comb.
            return None
        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0:
            return None
        hc_mult = self.config.hc_mult
        reason = mix_a_unavailable_reason(
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            dtype=hidden_states.dtype,
            num_tokens=num_tokens,
        )
        if reason is not None:
            return None
        # Guard the remaining operands' dtype/shape so a mismatch falls back to the
        # serial chain instead of tripping a hard TORCH_CHECK in the CCE adapter.
        if (
            residual.dtype != torch.bfloat16
            or h_post.dtype != torch.float32
            or h_res.dtype != torch.float32
            or residual.numel() != num_tokens * hc_mult * hidden_size
            or h_post.numel() != num_tokens * hc_mult
            or h_res.numel() != num_tokens * hc_mult * hc_mult
            or out_norm_weight is None
            or out_norm_weight.numel() != hidden_size
            or out_norm_weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            return None
        limit = getattr(self.config, "layer_soft_clamp_limit", None)
        # Fuse the MoE input quantisation into the boundary when the FFN will read
        # the MegaMoE SymmBuffer: write the normed rows straight into
        # buffer.x / buffer.x_sf and let forward_deep_gemm_mega_moe skip its own
        # DynamicMxQuant + two copies.
        y_fp8 = y_sf = None
        forward_batch = getattr(self, "_mhc_forward_batch", None)
        if forward_batch is None:
            forward_batch = get_forward().forward_batch
        if experts is not None:
            if (
                quant_output_available()
                and deep_gemm_unified_enabled()
                and forward_batch is not None
                and not get_forward().sp_active
                and is_deep_gemm_mega_moe_experts_ready(experts)
            ):
                # The MoE layer resolves its buffer from the same num_tokens and
                # forward mode; stage into it and hand the route on, so the two
                # cannot disagree when a POD topology is configured.
                route, buffer = resolve_mega_moe_buffer(
                    self.mlp, num_tokens, forward_batch
                )
                # Hand the resolved route on even when the buffer cannot hold
                # the rows, so the launch replays it instead of selecting twice.
                setattr(experts, _PENDING_ROUTE_ATTR, (num_tokens, route))
                if (
                    num_tokens <= buffer.x.shape[0]
                    and buffer.x.shape[1] == hidden_size
                    and buffer.x_sf.shape[1] == hidden_size // 64
                ):
                    y_fp8 = buffer.x[:num_tokens]
                    y_sf = buffer.x_sf[:num_tokens]
        elif self._dense_mhc and not get_forward().sp_active:
            from sglang.srt.hardware_backend.npu.glm_dense import dense_decode

            if dense_decode(hidden_states, forward_batch) and quant_output_available():
                y_fp8 = hidden_states.new_empty(
                    (num_tokens, hidden_size), dtype=torch.float8_e4m3fn
                )
                y_sf = hidden_states.new_empty(
                    (num_tokens, hidden_size // 64), dtype=torch.int16
                )
        # Pass the per-layer pre-split fn blocks when they exist and are on the
        # activation's device; otherwise the kernel splits fn itself. Shape is
        # fixed by presplit_fn_bf16 to what the kernel checks, so no numel test.
        presplit_ok = (
            self._hc_ffn_bf16_hi is not None
            and self._hc_ffn_bf16_hi.device == hidden_states.device
        )
        y, residual_mid, post_next = mix_a_boundary(
            x=hidden_states,
            residual=residual.reshape(num_tokens, hc_mult, hidden_size),
            post_mix=h_post.reshape(num_tokens, hc_mult),
            comb_mix=h_res.reshape(num_tokens, hc_mult, hc_mult),
            fn=self.hc_ffn_fn,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            norm_weight=out_norm_weight,
            norm_eps=out_norm_eps,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            hc_post_mult_value=_MHC_POST_MULT_VALUE,
            soft_clamp_limit=limit,
            presplit_fn0=self._hc_ffn_bf16_hi if presplit_ok else None,
            presplit_fn1=self._hc_ffn_bf16_lo if presplit_ok else None,
            y_fp8=y_fp8,
            y_sf=y_sf,
        )
        if y_fp8 is not None and experts is None:
            self._dense_staged = (y, y_fp8, y_sf.view(torch.uint8))
        elif y_fp8 is not None:
            # forward_deep_gemm_mega_moe consumes this marker and uses the rows
            # already quantised in the SymmBuffer.
            experts._mega_moe_x_in_buffer = num_tokens
        # residual_mid is [T, hc, H]; downstream expects flattened [T, hc*H].
        # post_next is [T, hc, 1]; MHCState stores h_post and hc_post views it as
        # (T, hc, 1), so the flattened (T, hc) form is the compatible shape.
        return (
            y,
            residual_mid.reshape(num_tokens, -1),
            post_next.reshape(num_tokens, hc_mult),
        )

    def hc_post_contract(self, hidden_states, residual, h_res, h_post):
        from sglang.srt.hardware_backend.npu.glm_draft_ops import post_contract

        limit = getattr(self.config, "layer_soft_clamp_limit", None)
        n = self.config.hc_mult
        if h_post is None or not hidden_states.shape[0]:
            return None
        if h_res is not None:
            if limit is None:
                return None
            # Keep Ascend's matrix mixing, fuse only clamp + contraction.
            residual = _hc_post_fn(
                x=hidden_states, residual=residual, h_post=h_post, h_res=h_res, hc_mult=n
            )
            h_post = None
        return post_contract(hidden_states, residual, h_post, n, limit)

    def hc_post(self, hidden_states, residual, h_res, h_post):
        assert self.config.mhc, "hc_post is only valid when config.mhc=True"
        if h_res is None:
            hc_mult = self.config.hc_mult
            hidden_size = self.config.hidden_size
            num_tokens = hidden_states.shape[0]
            if num_tokens == 0:
                return hidden_states.new_zeros((0, hc_mult * hidden_size))
            residual = residual.reshape(num_tokens, hc_mult, hidden_size)
            out = (
                residual.float()
                + h_post.reshape(num_tokens, hc_mult, 1)
                * hidden_states.float().unsqueeze(1)
            ).to(residual.dtype)
            limit = getattr(self.config, "layer_soft_clamp_limit", None)
            if limit is not None:
                out = (limit * torch.tanh(out.float() / limit)).to(out.dtype)
            return out.view(num_tokens, hc_mult * hidden_size)
        out = _hc_post_fn(
            x=hidden_states,
            residual=residual,
            h_post=h_post,
            h_res=h_res,
            hc_mult=self.config.hc_mult,
        )
        limit = getattr(self.config, "layer_soft_clamp_limit", None)
        if limit is not None:
            out = (limit * torch.tanh(out.float() / limit)).to(out.dtype)
        return out

    @staticmethod
    def _is_layer_sparse(config, layer_id: int, is_nextn: bool) -> bool:
        return is_nextn or (
            config.n_routed_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: Optional[BumpAllocator] = None,
        gemm_output_zero_allocator: BumpAllocator = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
        capture_output=None,
    ):
        if not forward_batch.is_extend_in_batch and envs.SKIP_DECODE.get():
            return (hidden_states, None)
        # The FFN boundary read below resolves the MegaMoE buffer and needs this
        # batch; the ForwardFlags contextvar is unset on the graph-runner paths,
        # so hand it over explicitly (host-side only, no device sync).
        self._mhc_forward_batch = forward_batch
        self._dense_staged = None
        if self._kda_build_ep_mask:
            from sglang.srt.model_executor.kda_batch import kda_valid_rows

            # Compute once inside the graph, from this replay's request ids
            # and (for teacher) accepted counts.
            forward_batch.kda_valid_rows = kda_valid_rows(
                forward_batch, positions.shape[-1]
            )
        hidden_states_orig = residual_access.buffer(hidden_states)

        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )
        # LayerNorm SP keeps the residual and mHC on this rank's rows; attention
        # and the FFN run on the gathered rows and hand back this rank's rows.
        sp_active = get_forward().sp_active

        if sp_active:
            hidden_states, topk_indices = self._run_attn_sp(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                prev_topk_indices=prev_topk_indices,
            )
        else:
            hidden_states, topk_indices = self._run_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
                prev_topk_indices=prev_topk_indices,
            )
        get_attn_tp_context().clear_attn_inputs()
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        if isinstance(self.post_attention_layernorm, NextNMoENorm) and not sp_active:
            hidden_states = self.post_attention_layernorm.prepare_input(
                self.ffn_boundary, hidden_states, forward_batch, self.mlp
            )
        else:
            hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        if self.prefetch_first_csa_layer:
            from sglang.srt.layers.attention.glm_csa_backend import GlmCsaAttnBackend

            # Let the FFN input collectives enter the CP group before prefetch.
            GlmCsaAttnBackend.prefetch_first_compressed_layer(forward_batch)

        if isinstance(self.mlp, Glm5NextMLP):
            gemm_output_zero_allocator = None
            staged, self._dense_staged = self._dense_staged, None
            if not sp_active and (
                staged is not None or self._dense_activation is not None
            ):
                from sglang.srt.hardware_backend.npu.glm_dense import run_dense

                hidden_states = run_dense(self, hidden_states, forward_batch, staged)
                return self.ffn_boundary.finish(hidden_states, forward_batch), topk_indices

        if sp_active:
            hidden_states = layernorm_sp.run_replicated_token_rows(
                hidden_states,
                lambda full_rows: self.mlp(
                    full_rows, forward_batch, gemm_output_zero_allocator
                ),
                output_is_tp_partial=self._sp_mlp_output_is_tp_partial(),
                total_rows=positions.shape[-1],
            )
            return self.ffn_boundary.finish(hidden_states, forward_batch), topk_indices

        if (
            isinstance(self.mlp, Glm5NextMoE)
            and not self.mlp.experts.moe_runner_config.inplace
            and not torch.compiler.is_compiling()
            and hidden_states_orig.shape[0] == hidden_states.shape[0]
        ):
            from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

            _mlp_ctx = moe_output_buffer_ctx(hidden_states_orig)
        else:
            _mlp_ctx = nullcontext()

        with _mlp_ctx:
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                gemm_output_zero_allocator,
            )
        hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)

        return (hidden_states, topk_indices)

    def _run_attn(self, **kwargs):
        output = self.self_attn(**kwargs)
        if isinstance(output, tuple):
            return output
        return output, None

    def _run_attn_sp(
        self,
        *,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        prev_topk_indices,
    ):
        topk_indices = None

        def attn_on_full_rows(full_rows):
            nonlocal topk_indices
            if not (self.is_linear_attn or getattr(self, "is_csa", False)):
                # MLA reads its QKV latent from the boundary's cached input, which
                # holds this rank's rows; point it at the gathered rows instead.
                get_attn_tp_context().set_attn_inputs(
                    AttentionInputs(
                        full_rows, forward_batch, self.self_attn.prepare_qkv_latent
                    )
                )
            output, topk_indices = self._run_attn(
                positions=positions,
                hidden_states=full_rows,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=False,
                prev_topk_indices=prev_topk_indices,
            )
            return output

        hidden_states = layernorm_sp.run_replicated_token_rows(
            hidden_states,
            attn_on_full_rows,
            output_is_tp_partial=True,
            total_rows=positions.shape[-1],
        )
        return hidden_states, topk_indices

    def _sp_mlp_output_is_tp_partial(self) -> bool:
        if isinstance(self.mlp, Glm5NextMoE):
            return not post_experts_output_is_complete(is_tp_path=True)
        return not is_dense_ffn_fully_dp()


class Glm5NextModel(nn.Module):
    def __init__(
        self,
        config: Glm5NextTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_id = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.first_k_dense_replace = config.first_k_dense_replace
        self.pp_group = get_parallel().pp_group

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                **get_embedding_tp_kwargs(),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.alt_stream = (
            torch.cuda.Stream()
            if (
                _is_cuda
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
            )
            else None
        )

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: Glm5NextDecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=self.alt_stream,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: Glm5NextDecoderLayer.stage_facts(config, idx),
        )
        if (
            getattr(config, "is_csa", False)
            and get_parallel().enable_csa_cache_layer_split
            and self.start_layer < self.end_layer
            and self.layers[self.start_layer].is_linear_attn
            and any(
                self.start_layer <= layer_id < self.end_layer
                for layer_id in config.full_attention_layer_ids
            )
        ):
            self.layers[self.start_layer].prefetch_first_csa_layer = True
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        self.gemm_output_zero_allocator_size = 0
        if (
            _use_aiter_gfx95
            and config.n_routed_experts == 256
            and self.embed_tokens.embedding_dim == 7168
        ):
            num_moe_layers = sum(
                [
                    1
                    for i in range(len(self.layers))
                    if isinstance(self.layers[i].mlp, Glm5NextMoE)
                ]
            )

            allocate_size = 0
            for i in range(len(self.layers)):
                if isinstance(self.layers[i].mlp, Glm5NextMoE):
                    a2a_backend = get_moe_a2a_backend()
                    is_a2a_moe = (
                        a2a_backend.is_deepep()
                        or a2a_backend.is_mori()
                        or a2a_backend.is_mooncake()
                    )
                    tp_size = 1 if is_a2a_moe else get_parallel().tp_size
                    intermediate_size = (
                        config.moe_intermediate_size * config.n_shared_experts
                    )
                    share_expert_output_size_per_partition = divide(
                        intermediate_size * 2, tp_size
                    )
                    allocate_size = share_expert_output_size_per_partition
                    break

            self.gemm_output_zero_allocator_size = (
                get_dsv3_gemm_output_zero_allocator_size(
                    config.n_routed_experts,
                    num_moe_layers,
                    allocate_size,
                    self.embed_tokens.embedding_dim,
                )
            )
        self.layers_to_capture = []
        self.dflash_capture = False
        self.enable_a2a_moe = is_moe_input_scattered_across_dp_ranks()

    def get_input_embeddings(self) -> torch.Tensor:
        return self.embed_tokens

    @staticmethod
    def _captures_attn_tp_slices(layer, forward_batch) -> bool:
        # The capture sees the previous FFN's output rows for this batch, which
        # stay whole on an unpadded batch (--disable-attn-tp-gather).
        plan = layer.attn_boundary.plan
        edge = plan.edges[plan.variant_for(forward_batch)].incoming
        return TokenAxis.ATTN_TP in edge.produced.layout.sharded

    def _prepare_aux_hidden_state(self, aux_hidden_state: torch.Tensor) -> torch.Tensor:
        if self.dflash_capture and self.config.mhc:
            aux_hidden_state = hc_contract(aux_hidden_state, self.config.hc_mult)
        return aux_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        total_num_layers = self.end_layer - self.start_layer
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )
        device = hidden_states.device
        # Only the MLA path consumes this scratch. GLM-CSA and KDA both
        # ignore zero_allocator, so avoid recording a memset on every replay.
        zero_allocator = None
        if not (is_npu() and getattr(self.config, "is_csa", False)):
            zero_allocator = BumpAllocator(
                buffer_size=total_num_layers * 2 * (2 if forward_batch.can_run_tbo else 1),
                dtype=torch.float32,
                device=device,
            )

        has_gemm_output_zero_allocator = hasattr(
            self, "gemm_output_zero_allocator_size"
        )

        gemm_output_zero_allocator = (
            BumpAllocator(
                buffer_size=self.gemm_output_zero_allocator_size,
                dtype=torch.float32,
                device=device,
            )
            if has_gemm_output_zero_allocator
            and self.gemm_output_zero_allocator_size > 0
            else None
        )

        normal_start_layer = self.start_layer
        normal_end_layer = self.end_layer
        if forward_batch.can_run_tbo and not self.dflash_capture:
            if (
                self.first_k_dense_replace > normal_start_layer
                and self.first_k_dense_replace < normal_end_layer
            ):
                normal_end_layer = self.first_k_dense_replace
            elif self.first_k_dense_replace < normal_start_layer:
                normal_end_layer = normal_start_layer = 0
        aux_hidden_states = AuxHiddenStateList()
        topk_indices = None
        for i in range(normal_start_layer, normal_end_layer):
            # NOTE: torch dynamo does not support graph break in context manager
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:

                def capture_output(aux_hidden_state, *, owned=False):
                    aux_hidden_state = self._prepare_aux_hidden_state(aux_hidden_state)
                    owned = owned or (self.dflash_capture and self.config.mhc)
                    if (
                        self.enable_a2a_moe
                        and i > self.first_k_dense_replace
                        and self._captures_attn_tp_slices(
                            layer=self.layers[i], forward_batch=forward_batch
                        )
                    ):
                        group = get_parallel().attn_tp_group
                        aux_hidden_state = group.all_gather(aux_hidden_state, dim=0)
                        owned = owned or group.world_size > 1
                    aux_hidden_states.capture(aux_hidden_state, owned=owned)

                layer = self.layers[i]
                (hidden_states, topk_indices) = layer(
                    positions,
                    hidden_states,
                    forward_batch,
                    zero_allocator,
                    gemm_output_zero_allocator,
                    prev_topk_indices=topk_indices,
                    capture_output=capture_output
                    if i in self.layers_to_capture
                    else None,
                )

        if normal_end_layer != self.end_layer:
            hidden_states = model_forward_stages(
                layers=self.layers[normal_end_layer : self.end_layer],
                enable_tbo=True,
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                zero_allocator=zero_allocator,
            )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        else:
            hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
            if not forward_batch.forward_mode.is_idle():
                hidden_states = residual_batch.final_norm(
                    hidden_states, forward_batch, self.norm
                )

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


def _refresh_csa_norms(model):
    if not is_npu() or not isinstance(model, nn.Module):
        return
    from sglang.kernels.ops.attention.csa.glm_csa_compressor_tilelang import (
        refresh_norm_weight,
    )
    from sglang.srt.models.glm_csa_attention import GlmCsaCompressor

    for module in model.modules():
        if isinstance(module, GlmCsaCompressor):
            refresh_norm_weight(module)


class Glm5NextForConditionalGeneration(nn.Module):
    hf_to_sglang_mapper = WeightsMapper(
        orig_to_new_substr={
            "model.visual": "visual",
            **(
                {
                    # ModelSlim W8A8 checkpoint naming variants.
                    ".forget_gate.": ".",
                    ".attn_hc.": ".hc_attn_",
                    ".ffn_hc.": ".hc_ffn_",
                }
                if is_npu()
                else {}
            ),
        },
        orig_to_new_prefix={
            "model.language_model.": "model.",
        },
        orig_to_new_suffix={".attn.qkv": ".attn.qkv_proj"},
    )
    packed_modules_mapping = {
        "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
        **Glm5NextLinearAttention._PACKED_MODULES_MAPPING,
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "qkv_conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    fall_back_to_pt_during_load = False

    def get_hidden_dim(self, module_name: str, layer_idx: int):
        if self.config.is_kda_layer(layer_idx):
            linear = self.config.linear_attn_config
            width = linear["num_heads"] * linear["head_dim"]
            if module_name == "qkv_proj":
                return self.config.hidden_size, 3 * width
            if module_name == "o_proj":
                return width, self.config.hidden_size
        return get_default_hidden_dim(module_name, self.config, layer_idx)

    def __init__(
        self,
        config: Glm5NextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        vision_utils.update_vit_attn_dummy_heads_config(config)
        self.mm_config = config
        text_config = config.text_config
        self.encoder_only = bool(getattr(config, "encoder_only", False))
        self.language_only = bool(getattr(config, "language_only", False))

        self.fuse_qkv_a_proj = (
            not self.encoder_only
            and getattr(text_config, "q_lora_rank", None) is not None
        )

        self.pp_group = get_parallel().pp_group
        self.config = text_config
        self.quant_config = quant_config
        self.use_dsa = is_deepseek_dsa(text_config)
        self.num_fused_shared_experts = 0
        self.model = None
        self.lm_head = None
        self.logits_processor = None
        if not self.encoder_only:
            # The weight loader reads this after the build.
            self.num_fused_shared_experts = get_num_fused_shared_experts()
            if self.num_fused_shared_experts:
                log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")
            self.model = Glm5NextModel(
                text_config, quant_config, prefix=add_prefix("model", prefix)
            )
            if self.pp_group.is_last_rank:
                if self.pp_group.world_size == 1 and text_config.tie_word_embeddings:
                    self.lm_head = self.model.embed_tokens
                else:
                    self.lm_head = ParallelLMHead(
                        text_config.vocab_size,
                        text_config.hidden_size,
                        quant_config=quant_config,
                        prefix=add_prefix("lm_head", prefix),
                        use_attn_tp_group=get_parallel().enable_dp_lm_head,
                    )
            else:
                self.lm_head = PPMissingLayer()
            self.logits_processor = LogitsProcessor(text_config)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: (
                {
                    layer_id: layer.mlp.get_moe_weights()
                    for layer_id, layer in enumerate(self.model.layers)
                    if isinstance(layer.mlp, Glm5NextMoE)
                }
                if self.model is not None
                else {}
            )
        )
        self.capture_aux_hidden_states = False

        if not self.encoder_only:
            get_attn_tp_context().init_context(
                getattr(text_config, "q_lora_rank", None),
                self.use_dsa,
                text_config.mhc,
            )

        self.use_data_parallel = get_mm().mm_enable_dp_encoder
        self.visual = None
        if not self.language_only:
            self.visual = Glm5NextVisionModel(
                config.vision_config,
                quant_config=quant_config,
                prefix=add_prefix("visual", prefix),
                use_data_parallel=self.use_data_parallel,
            )
        self.is_mrope_enabled = not self.encoder_only and "mrope_section" in (
            self.config.rope_scaling or {}
        )

    def get_input_embeddings(self) -> nn.Embedding:
        if self.model is None:
            raise AttributeError(
                "get_input_embeddings() is not available in encoder-only mode"
            )
        return self.model.embed_tokens

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        # Kept in lockstep with the wrapper gate below: a divergence drops the
        # shared-expert weights and runs the fused slot uninitialized.
        text_config = getattr(hf_config, "text_config", hf_config)
        if not getattr(text_config, "n_shared_experts", None):
            return "No shared experts are defined in the config."
        if getattr(text_config, "n_shared_experts", None) != 1:
            return "Shared experts fusion requires exactly one shared expert."
        if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
            first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
            for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
                moe_prefix = f"model.layers.{layer_id}.mlp"
                if quant_config.is_layer_excluded(
                    f"{moe_prefix}.shared_experts"
                ) and not quant_config.is_layer_excluded(f"{moe_prefix}.experts"):
                    return (
                        "ModelOpt FP4 keeps shared experts unquantized while routed "
                        "experts are quantized."
                    )
        if get_parallel().moe_ep_size > 1:
            return (
                "Shared experts fusion is not supported together with expert "
                "parallelism yet."
            )

        if _is_cuda:
            if _device_sm is not None and _device_sm < 80:
                return "Shared experts fusion requires SM80 or newer GPUs."
            if get_moe_a2a_backend().is_deepep():
                return (
                    "Shared experts fusion is not supported when Deepep MoE backend "
                    "is enabled."
                )
        else:
            if not _use_aiter_gfx95:
                return "HIP shared experts fusion requires AITER on a gfx950 device."
            if not get_moe_a2a_backend().is_none():
                return (
                    "HIP shared experts fusion is not supported when an MoE A2A "
                    "backend is enabled."
                )
            parallel = get_parallel()
            if (
                parallel.tp_size not in (4, 8)
                or parallel.moe_tp_size != parallel.tp_size
            ):
                return "HIP shared experts fusion is validated only for TP4 and TP8."
            if (
                getattr(text_config, "model_type", None) != "glm5_next_text"
                or getattr(text_config, "hidden_size", None) != 4096
                or getattr(text_config, "moe_intermediate_size", None) != 2048
                or getattr(text_config, "n_routed_experts", None) != 288
                or getattr(text_config, "num_experts_per_tok", None) != 8
            ):
                return (
                    "HIP shared experts fusion is validated only for the "
                    "GLM-5.3-Flash E=288/topk=8 expert geometry."
                )
            if (
                getattr(text_config, "hidden_act", None) != "silu"
                or getattr(text_config, "swiglu_limit", None) != 10.0
            ):
                return (
                    "HIP shared experts fusion requires the validated "
                    "clamped SiLU G1U1 activation."
                )
            if quant_config is not None and quant_config.get_name() == "quark":
                return cls._quark_mxfp4_shared_fusion_disable_reason(
                    text_config, quant_config
                )
            if (
                quant_config is None
                or quant_config.get_name() != "fp8"
                or not getattr(quant_config, "is_checkpoint_fp8_serialized", False)
                or getattr(quant_config, "weight_block_size", None) != [128, 128]
                or getattr(quant_config, "activation_scheme", None) != "dynamic"
            ):
                return (
                    "HIP shared experts fusion requires serialized dynamic "
                    "128x128 block-FP8 experts."
                )
            ignored_layers = getattr(quant_config, "ignored_layers", [])
            packed_mapping = getattr(quant_config, "packed_modules_mapping", {})
            first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
            for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
                moe_prefix = f"model.layers.{layer_id}.mlp"
                if is_layer_skipped(
                    f"{moe_prefix}.experts", ignored_layers, packed_mapping
                ) or is_layer_skipped(
                    f"{moe_prefix}.shared_experts", ignored_layers, packed_mapping
                ):
                    return (
                        "HIP shared experts fusion requires routed and shared "
                        "experts to use the same block-FP8 layout."
                    )
        return None

    @staticmethod
    def _quark_mxfp4_shared_fusion_disable_reason(text_config, quant_config):
        from sglang.srt.layers.quantization.quark.utils import (
            deep_compare,
            should_ignore_layer,
        )

        reason = (
            "HIP shared experts fusion requires routed and shared experts to "
            "use the same Quark MXFP4 layout."
        )
        if not quant_config.can_fuse_shared_expert():
            return reason
        lookup_stub = torch.nn.Module()
        first_sparse_layer = getattr(text_config, "first_k_dense_replace", 0)
        for layer_id in range(first_sparse_layer, text_config.num_hidden_layers):
            moe_prefix = f"model.layers.{layer_id}.mlp"
            routed_name = f"{moe_prefix}.experts"
            shared_names = [
                f"{moe_prefix}.shared_experts.{proj}"
                for proj in ("gate_up_proj", "down_proj")
            ]
            if any(
                should_ignore_layer(
                    name,
                    ignore=quant_config.exclude_layers,
                    fused_mapping=quant_config.packed_modules_mapping,
                )
                for name in (routed_name, *shared_names)
            ):
                return reason
            try:
                routed = quant_config._find_matched_config(routed_name, lookup_stub)
                shared = [
                    quant_config._find_matched_config(name, lookup_stub)
                    for name in shared_names
                ]
            except ValueError:
                return reason
            if not quant_config._is_mx_fp4(
                routed.get("weight"), routed.get("input_tensors")
            ) or not all(deep_compare(routed, cfg) for cfg in shared):
                return reason
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        """Return the model's fusable shared-expert count."""
        num_shared_experts = hf_config.text_config.n_shared_experts
        assert num_shared_experts == 1, (
            f"Only 1 fused shared expert is supported for {cls.__name__}"
        )
        return num_shared_experts

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
            deep_gemm_unified_enabled,
        )
        from sglang.srt.layers.moe.mega_moe import (
            build_mega_moe_shared_weights,
            should_fuse_mega_moe_shared_experts,
        )

        _refresh_csa_norms(self)
        if is_npu():
            from sglang.srt.hardware_backend.npu.glm_dense import prepare_dense

            for layer in self.modules():
                if isinstance(layer, Glm5NextDecoderLayer) and isinstance(
                    layer.mlp, Glm5NextMLP
                ):
                    prepare_dense(layer, _MHC_POST_MULT_VALUE)
        # Build the in-kernel shared FFN copy before ``_prepare_loaded_model``
        # allocates the MegaMoE symmetric buffers: their geometry (and the
        # kernel's C++ checks) must already know ``num_shared_experts``.
        log_info_on_rank0(logger, "GLM precompile_kernels_after_loading entered")
        for module in self.modules():
            if not isinstance(module, Glm5NextMoE):
                continue
            shared = getattr(module, "shared_experts", None)

            def _proj_desc(proj):
                weight = getattr(proj, "weight", None)
                scale = getattr(proj, "weight_scale_inv", None)
                return (
                    f"w={None if weight is None else (weight.dtype, tuple(weight.shape))}"
                    f",sf={None if scale is None else (scale.dtype, tuple(scale.shape))}"
                )

            log_info_on_rank0(
                logger,
                "MegaMoE shared fusion check: "
                f"ascend={module.moe_a2a_backend.is_ascend_ops()} "
                f"unified={deep_gemm_unified_enabled()} "
                f"n_shared={module.n_shared_experts} "
                f"fused={module.num_fused_shared_experts} "
                f"shared={'None' if shared is None else 'present'}"
                + (
                    ""
                    if shared is None
                    else " gate_up["
                    + _proj_desc(shared.gate_up_proj)
                    + "] down["
                    + _proj_desc(shared.down_proj)
                    + "]"
                ),
            )

            if not should_fuse_mega_moe_shared_experts(module):
                continue
            if module.moe_a2a_backend.is_ascend_ops():
                from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
                    build_deep_gemm_mega_moe_shared_weights,
                )

                build = build_deep_gemm_mega_moe_shared_weights
            else:
                build = build_mega_moe_shared_weights
            (
                module.mega_shared_l1_weights,
                module.mega_shared_l2_weights,
            ) = build(module.shared_experts)
            log_info_on_rank0(
                logger,
                "MegaMoE shared fusion: built in-kernel shared weights "
                f"(l1={module.mega_shared_l1_weights[0].shape}, "
                f"l2={module.mega_shared_l2_weights[0].shape})",
            )

    def wants_prefill_autotune(self) -> bool:
        backend = get_moe_runner_backend()
        return (
            (backend.is_flashinfer_trtllm() or backend.is_flashinfer_trtllm_routed())
            and self.moe_a2a_backend.is_none()
            and not is_dp_attention_enabled()
        )

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        seen = set()
        for module in self.model.modules():
            if not isinstance(module, Glm5NextMoE):
                continue
            experts = module.experts
            key = (experts.w13_weight.shape, experts.w2_weight.shape)
            if key in seen:
                continue
            seen.add(key)
            hidden_states = torch.randn(
                (num_tokens, module.gate.weight.shape[1]),
                dtype=dtype,
                device=experts.w13_weight.device,
            )
            router_logits = module.gate(hidden_states)
            experts(hidden_states, module.topk(hidden_states, router_logits))
            del hidden_states, router_logits
        if envs.SGLANG_FLASHINFER_AUTOTUNE_EXTEND.get():
            return 0
        return len(seen)

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        if layer_ids is None:
            self.capture_aux_hidden_states = True
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
        else:
            self.capture_aux_hidden_states = True
            self.model.layers_to_capture = [val + 1 for val in layer_ids]

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if not self.pp_group.is_last_rank:
            return

        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )

        self.capture_aux_hidden_states = True
        self.model.dflash_capture = True
        # Capturing before layer k + 1 gives the completed output of layer k.
        self.model.layers_to_capture = [val + 1 for val in layer_ids]

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(
            self.visual.dtype
        )
        image_grid_thw = torch.concat([item.image_grid_thw for item in items], dim=0)
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual, pixel_values, image_grid_thw.tolist(), rope_type="rope_3d"
            )
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        return image_embeds

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0).type(
            self.visual.dtype
        )
        video_grid_thw = torch.concat([item.video_grid_thw for item in items], dim=0)

        temp_frames_hw = []
        for t, h, w in video_grid_thw:
            repeated_row = (
                torch.tensor([1, h.item(), w.item()]).unsqueeze(0).repeat(t, 1)
            )
            temp_frames_hw.append(repeated_row)
        flattened_video_grid_thw = torch.cat(temp_frames_hw, dim=0)

        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()
        if items and getattr(items[0], "dp_decode_sharded", False):
            if len(items) != 1:
                raise ValueError("DP-sharded video decode requires one video item")
            dp_meta = items[0].dp_meta
            height = int(video_grid_thw[0][1])
            width = int(video_grid_thw[0][2])
            global_grid = [[1, height, width]] * int(dp_meta["n_units"])
            return run_dp_presharded_mrope_vision_model(
                self.visual,
                pixel_values,
                flattened_video_grid_thw.tolist(),
                global_grid,
                dp_meta["gpu_sample_counts"],
            )

        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual,
                pixel_values,
                flattened_video_grid_thw.tolist(),
                rope_type="rope_3d",
            )
        video_embeds = self.visual(pixel_values, grid_thw=flattened_video_grid_thw)
        return video_embeds

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        """Finish multimodal embedding injection before the runner shards tokens."""
        input_embeds = kwargs.pop("input_embeds", None)
        positions = (
            forward_batch.mrope_positions
            if self.is_mrope_enabled
            else forward_batch.positions
        )
        if input_embeds is None or forward_batch.contains_mm_inputs():
            input_embeds = prepare_mm_inputs(
                forward_batch.input_ids,
                forward_batch,
                self.model,
                kwargs,
                multimodal_model=self,
            )
        return input_embeds, positions, kwargs

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        # One per-forward scope: the gate's row masks are built once and shared
        # by every MoE layer. On NPU the fused gate follows
        # SGLANG_NPU_ENABLE_MEGA_GATE, so the scope must be entered there too.
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

        with mega_gate_forward_scope(forward_batch):
            return self._forward_impl(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            if input_embeds is not None and not forward_batch.contains_mm_inputs():
                # Preserve input_embeds / replace_embeds supplied by the runner.
                # The MM routine otherwise performs a fresh token lookup.
                hidden_states = self.model(
                    input_ids=input_ids,
                    positions=positions,
                    forward_batch=forward_batch,
                    input_embeds=input_embeds,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
            else:
                hidden_states = general_mm_embed_routine(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    language_model=self.model,
                    multimodal_model=self,
                    positions=positions,
                    pp_proxy_tensors=pp_proxy_tensors,
                )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        else:
            return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        weights = Glm5NextForConditionalGeneration.hf_to_sglang_mapper.apply(weights)
        if is_nextn:
            if hasattr(self.config, "num_nextn_predict_layers"):
                num_nextn_layers = self.config.num_nextn_predict_layers
                assert num_nextn_layers == 1, "Only 1 nextn layer is supported"
                nextn_layer_id = getattr(
                    self.config,
                    "mtp_layer_id",
                    0
                    if self.config.num_hidden_layers == 1
                    else self.config.num_hidden_layers,
                )
            else:
                raise ValueError("num_nextn_predict_layers is not in the config")

        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            (".fused_qkvbfg_a_proj", ".q_proj", 0),
            (".fused_qkvbfg_a_proj", ".k_proj", 1),
            (".fused_qkvbfg_a_proj", ".v_proj", 2),
            (".fused_qkvbfg_a_proj", ".b_proj", 3),
            (".fused_qkvbfg_a_proj", ".f_a_proj", 4),
            (".fused_qkvbfg_a_proj", ".g_a_proj", 5),
            (".fused_fg_b_proj", ".f_b_proj", 0),
            (".fused_fg_b_proj", ".g_b_proj", 1),
            (".fused_bfg_a_proj", ".b_proj", 0),
            (".fused_bfg_a_proj", ".f_a_proj", 1),
            (".fused_bfg_a_proj", ".g_a_proj", 2),
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_conv1d", ".q_conv1d", 0),
            (".qkv_conv1d", ".k_conv1d", 1),
            (".qkv_conv1d", ".v_conv1d", 2),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        if is_nextn:
            nextn_layer_prefix = f"model.layers.{nextn_layer_id}"
            nextn_spec_weight_names = [
                "shared_head.norm",
                "eh_proj",
                "enorm",
                "hnorm",
            ]

        fuse_qkv_a_proj = getattr(self, "fuse_qkv_a_proj", False)
        cached_a_proj: dict[str, torch.Tensor] = {} if fuse_qkv_a_proj else None
        qc = self.quant_config
        if qc is not None and qc.get_name() in {"awq", "awq_marlin", "moe_wna16"}:
            fused_cat_dim = 1
        else:
            fused_cat_dim = 0

        params_dict = dict(self.named_parameters())

        def maybe_map_fp8_block_scale_name(name: str) -> str:
            # Quark stores dequantization scales without native block-FP8's
            # "_inv" suffix, including fused w13/w2 expert parameters.
            if name not in params_dict and name.endswith("weight_scale"):
                candidate = name + "_inv"
                if candidate in params_dict:
                    return candidate
            return name

        weight_names = []
        for name, loaded_weight in weights:
            is_visual_weight = "visual" in name
            if getattr(self, "encoder_only", False) and not is_visual_weight:
                continue
            if getattr(self, "language_only", False) and is_visual_weight:
                continue

            if "language_model." in name:
                name = name.replace("language_model.", "")
            if "model.visual." in name:
                name = name.replace("model.visual.", "visual.")

            if "visual" in name:
                name = name.replace("attn.qkv.", "attn.qkv_proj.")
                loaded_weight = vision_utils.pad_vit_attn_dummy_heads(
                    self.mm_config, name, loaded_weight
                )

            weight_names.append(name)

            if self.num_fused_shared_experts > 0 and "mlp.shared_experts" in name:
                name = name.replace(
                    "mlp.shared_experts",
                    f"mlp.experts.{self.config.n_routed_experts}",
                )

            if not is_nextn:
                if hasattr(self.config, "num_nextn_predict_layers"):
                    num_nextn_layers = self.config.num_nextn_predict_layers
                    if num_nextn_layers > 0 and name.startswith("model.layers"):
                        name_list = name.split(".")
                        if (
                            len(name_list) >= 3
                            and int(name_list[2]) >= self.config.num_hidden_layers
                        ):
                            continue
            else:
                if not name.startswith(nextn_layer_prefix):
                    continue

                if "shared_head.head" in name or "embed_tokens" in name:
                    continue

                is_decoder = True
                for weight_name in nextn_spec_weight_names:
                    if weight_name in name:
                        name = name.replace(nextn_layer_prefix, "model")
                        is_decoder = False
                        break
                if is_decoder:
                    name = name.replace(nextn_layer_prefix, "model.decoder")

            if "rotary_emb.inv_freq" in name:
                continue
            if "hc_head" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "mlp.experts" in name:
                    continue
                candidate = name.replace(weight_name, param_name)
                candidate = maybe_map_fp8_block_scale_name(candidate)
                if (
                    param_name
                    in {
                        ".fused_qkvbfg_a_proj",
                        ".fused_bfg_a_proj",
                        ".fused_fg_b_proj",
                        ".qkv_proj",
                        ".qkv_conv1d",
                    }
                    and candidate not in params_dict
                ):
                    continue
                name = candidate
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name = name.replace(weight_name, param_name)
                    name = maybe_map_fp8_block_scale_name(name)
                    if name.endswith("_weight_scale_inv") and name not in params_dict:
                        name = name.removesuffix("_inv")
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    if is_npu() and getattr(qc, "use_mxfp8", False):
                        if param.dtype == torch.uint8 and name.endswith(
                            "_weight_scale"
                        ):
                            if loaded_weight.element_size() != 1:
                                raise ValueError(
                                    f"Expected byte-encoded MXFP8 scale for {name}"
                                )
                            loaded_weight = loaded_weight.view(torch.uint8).flatten(1)
                        elif name.endswith("_weight") and (
                            (loaded_weight.dtype == torch.float8_e4m3fn)
                            != (param.dtype == torch.float8_e4m3fn)
                        ):
                            raise ValueError(
                                f"MXFP8 expert layout mismatch for {name}, expert {expert_id}"
                            )
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    if fuse_qkv_a_proj and (
                        "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                    ):
                        cached_a_proj[name] = loaded_weight
                        q_a_proj_name = (
                            name
                            if "q_a_proj" in name
                            else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                        )
                        kv_a_proj_name = (
                            name
                            if "kv_a_proj_with_mqa" in name
                            else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                        )
                        if (
                            q_a_proj_name in cached_a_proj
                            and kv_a_proj_name in cached_a_proj
                        ):
                            fused_weight = torch.cat(
                                [
                                    cached_a_proj[q_a_proj_name],
                                    cached_a_proj[kv_a_proj_name],
                                ],
                                dim=fused_cat_dim,
                            )
                            target = (
                                name.replace("q_a_proj", "fused_qkv_a_proj_with_mqa")
                                if "q_a_proj" in name
                                else name.replace(
                                    "kv_a_proj_with_mqa",
                                    "fused_qkv_a_proj_with_mqa",
                                )
                            )
                            target = maybe_map_fp8_block_scale_name(target)
                            if target in params_dict:
                                param = params_dict[target]
                                weight_loader = getattr(
                                    param, "weight_loader", default_weight_loader
                                )
                                weight_loader(param, fused_weight)
                            cached_a_proj.pop(q_a_proj_name, None)
                            cached_a_proj.pop(kv_a_proj_name, None)
                        continue

                    name = maybe_map_fp8_block_scale_name(name)
                    if name not in params_dict:
                        continue

                    if name.endswith(".A_log") and loaded_weight.dim() == 1:
                        loaded_weight = loaded_weight.view(1, 1, -1, 1)

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)

        _refresh_csa_norms(self)
        # Weight-loading unit tests run this unbound on a stand-in with no decoder stack.
        if not is_nextn and isinstance(self, Glm5NextForConditionalGeneration):
            self._prepare_fused_decode_layers()
            self._prepare_ffn_fn_bf16_split()
            self._prepare_mhc_norm_weight_fp32()
            self._build_prefill_fused_bfg()

        if getattr(self, "encoder_only", False):
            run_post = False
        elif is_nextn:
            decoder_attn = getattr(self.model.decoder, "self_attn", None)
            run_post = decoder_attn is not None and hasattr(decoder_attn, "kv_b_proj")
        else:
            run_post = True
        if run_post:
            DeepseekV2WeightLoaderMixin.post_load_weights(
                self, is_nextn=is_nextn, weight_names=weight_names
            )

    def post_load_weights(self, is_nextn: bool = False, weight_names=None):
        if self.encoder_only:
            return
        DeepseekV2WeightLoaderMixin.post_load_weights(
            self, is_nextn=is_nextn, weight_names=weight_names
        )
        _refresh_csa_norms(self)
        # Loaders that skip load_weights (dummy, sharded state, remote instance)
        # call only this.
        if not is_nextn:
            self._prepare_fused_decode_layers()
            self._prepare_ffn_fn_bf16_split()
            self._prepare_mhc_norm_weight_fp32()
            self._build_prefill_fused_bfg()

    def _prepare_mhc_norm_weight_fp32(self) -> None:
        """Cache each deferred-boundary layer's attention-input norm gamma in fp32.

        ``mhc_post_pre_full`` reads ``rmsnorm_weight`` as fp32, but the norm
        module holds it in the checkpoint dtype, so the boundary used to cast
        the 7168-element weight on every launch. Weights are static across
        decode steps, so one cast at load (after which the boundary passes the
        cache) removes a Cast per layer per step. The cache is invalidated here
        too, so a weight reload rebuilds it.
        """
        if self.model is None:
            return
        for layer in self.model.layers:
            # ``hc_attn_post_pre`` is the attention stage's read, so the norm it
            # applies is the layer's input norm (``CsaInputNorm`` on CSA layers).
            norm = getattr(layer, "input_layernorm", None)
            if norm is None or isinstance(layer, PPMissingLayer):
                continue
            norm._mhc_norm_weight_fp32 = None
            if not getattr(layer, "_mhc_attn_read_fused", False):
                continue
            weight = norm.weight
            if weight is None or weight.dtype == torch.float32:
                norm._mhc_norm_weight_fp32 = weight.detach()
                continue
            # Match the boundary's fallback: cache a plain fp32 copy, and skip a
            # non-finite weight so the per-call cast path stays the safe default.
            if not torch.isfinite(weight).all():
                continue
            norm._mhc_norm_weight_fp32 = weight.detach().float().contiguous()

    def _build_prefill_fused_bfg(self) -> None:
        """Build the prefill-only merged b/f_a/g_a weights once weights are final.

        Called at the end of ``load_weights`` (raw layout, re-laid out by the
        generic ``process_weights_after_loading`` pass) and from
        ``post_load_weights`` for loaders that skip ``load_weights``. A layer
        whose projections did not end up as MXFP8 keeps no merged weights and
        falls back to the separate projections.
        """
        if self.model is None:
            return
        for layer in self.model.layers:
            attn = getattr(layer, "self_attn", None)
            merged = getattr(attn, "prefill_fused_bfg_a_proj", None)
            if merged is None or merged.weight_scale_inv is not None:
                continue
            if not merged.build(attn):
                logger.warning(
                    "prefill fused b/f_a/g_a weights not built for %s: "
                    "projections are not all MXFP8; using separate projections",
                    getattr(attn, "prefix", layer),
                )

    def _prepare_ffn_fn_bf16_split(self) -> None:
        """Pre-split each mixed mHC/iHC layer's ``hc_ffn_fn`` for the mix_a boundary.

        The NPU ``fused_mhc_post_ihc_pre_norm`` kernel splits the iHC
        pre-projection to bf16 hi/lo on every launch when the caller does not
        supply a pre-split pair. Splitting once here and passing it per call
        skips that per-call split. Only the first ``2*hc_mult`` rows are read,
        and weights are static across decode steps, so a single split per layer
        is valid until the weights change (this runs again after every reload).
        """
        # Step 1: bail out cheaply when there is no decoder stack or the kernel
        # cannot take a pre-split pair (older library, non-NPU build).
        if self.model is None:
            return
        from sglang.srt.layers.fused_mhc_ihc_ops import (
            presplit_available,
            presplit_fn_bf16,
        )

        if not presplit_available():
            return

        # Step 2: split each layer that actually routes through the mix_a boundary.
        for layer in self.model.layers:
            # Only mixed mHC-attn / iHC-ffn layers carry mix_mhc_post_ihc_pre; every
            # other layer (and a pipeline-missing placeholder) keeps None.
            layer._hc_ffn_bf16_hi = None
            layer._hc_ffn_bf16_lo = None
            if isinstance(layer, PPMissingLayer):
                continue
            if not getattr(layer, "ffn_identity_res", False):
                continue
            weight = layer.hc_ffn_fn.detach()
            # Step 3: refuse to cache a split of non-finite weights; the kernel's
            # in-launch split will then run as before.
            if not torch.isfinite(weight).all():
                continue
            layer._hc_ffn_bf16_hi, layer._hc_ffn_bf16_lo = presplit_fn_bf16(weight)

    def _prepare_fused_decode_layers(self) -> None:
        if self.model is None:
            return
        kda_attn = []
        for layer in self.model.layers:
            if not isinstance(layer, PPMissingLayer) and isinstance(
                layer.self_attn, Glm5NextLinearAttention
            ):
                layer.self_attn._prepare_fused_decode()
                # Reset the upstream MegaKDA weight bundle so a later weight
                # load rebuilds it; the bundle itself is prepared lazily on the
                # first eligible verify step (see megakda_verify_eligible).
                layer.self_attn.attn._megakda_weights = None
                layer.self_attn.attn._megakda_prepared = False
                if layer.self_attn.kda_layout is not None:
                    layer.self_attn.attn._conv_weights_t = None
                    layer.self_attn.attn.refresh_conv_weights(
                        layer.self_attn.qkv_conv1d.weight
                    )
                kda_attn.append(layer.self_attn)
        # The kernel-side weight fixups belong here too: this is the last point
        # where the weights are final and no decode graph holds them yet, and
        # doing them now keeps the bundle builder allocation free.
        if kda_attn:
            from sglang.srt.hardware_backend.npu.attention import megakda_verify

            megakda_verify.prepare_megakda_layer_weights(kda_attn)

    def get_embed_and_head(self):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "get_embed_and_head() is not available in encoder-only mode"
            )
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        if self.model is None or self.lm_head is None:
            raise AttributeError(
                "set_embed_and_head() is not available in encoder-only mode"
            )
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        config = getattr(config, "text_config", config)
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=None,
        )


EntryClass = [Glm5NextForConditionalGeneration]
