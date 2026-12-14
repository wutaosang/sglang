"""Ascend block-FP8 MoE with native G-B or opt-in MXFP8 execution."""

import torch

from sglang.kernels.ops.gemm import npu_w8a8_block_fp8_grouped_matmul
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import zbal_fuseep
from sglang.srt.hardware_backend.npu.moe.standard_dispatch import set_dispatch_dtype
from sglang.srt.hardware_backend.npu.moe.zbal_fuseep import ZbalPooledWeightsMixin
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _dequant_e4m3fn_to_float32,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUMXFP8MoEMethod,
    _pair_pack_mxfp_act_scale,
)
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    build_ascend_quant_info,
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.utils import npu_format_cast
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.runtime_context import get_exec

if True:
    try:
        from sgl_kernel_npu.operators import quant as npu_quant_ops
    except ImportError:
        npu_quant_ops = None


class _NPUBlockFp8MoEKernel:
    """One native G-B grouped GEMM; the runner supplies the activation."""

    def apply(
        self,
        quant_info,
        hidden_states,
        expert_tokens,
        pertoken_scale,
        output_dtype,
        weight_prefix,
        group_list_type,
    ):
        return npu_w8a8_block_fp8_grouped_matmul(
            hidden_states,
            getattr(quant_info, f"{weight_prefix}_weight"),
            getattr(quant_info, f"{weight_prefix}_weight_scale"),
            expert_tokens,
            group_list_type,
            output_dtype,
        )


class NPUBlockFp8MoEMethod(ZbalPooledWeightsMixin, Fp8MoEMethod):
    """Reuse checkpoint loading and select the Ascend execution format."""

    zbal_weight_layouts = ("fp8", "fp8")

    DISPATCHER_QUANT_CONFIG = {
        "dispatcher_output_dtype": "mxfp8",  # Ascend Ops prefill / transport fallback
        "normal_dispatcher_output_dtype": "bf16",
        "low_latency_dispatcher_output_dtype": "mxfp8",
    }

    def __init__(self, quant_config: Fp8Config):
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            raise ValueError(
                "Block FP8 MoE on Ascend requires --moe-runner-backend auto "
                f"or ascend, got {backend.value!r}"
            )
        dispatcher_dtype = get_exec().moe.deepep_dispatcher_output_dtype
        if dispatcher_dtype not in ("auto", "bf16"):
            raise ValueError(
                "--deepep-dispatcher-output-dtype must be auto or bf16, "
                f"got {dispatcher_dtype!r}"
            )
        super().__init__(quant_config)
        self.requant_block_fp8 = envs.SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8.get()
        if zbal_fuseep.use_zbal_fuseep() and not self.requant_block_fp8:
            raise ValueError(
                "ZBAL FuseEP block FP8 requires "
                "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1"
            )
        self._weights_prepared = False
        self._force_bf16_dispatch = (
            dispatcher_dtype == "bf16" or envs.SGLANG_DEEPEP_BF16_DISPATCH.get()
        )

    def create_weights(self, layer, *args, with_bias=False, **kwargs):
        if with_bias:
            raise ValueError("Ascend block FP8 MoE does not support expert bias")
        if zbal_fuseep.use_zbal_fuseep():
            # Peers prefetch expert weights through the symmetric window, so they have to come
            # from the pool allocator instead of the shared path's torch.empty.
            zbal_fuseep.create_block_fp8_weights(self, layer, *args, **kwargs)
            return
        super().create_weights(layer, *args, with_bias=False, **kwargs)

    def create_moe_runner(self, layer, moe_runner_config):
        if moe_runner_config.activation != "silu" or not moe_runner_config.is_gated:
            raise NotImplementedError(
                "Ascend block FP8 MoE requires gated SiLU (SwiGLU)"
            )
        if (
            moe_runner_config.gemm1_alpha is not None
            or moe_runner_config.gemm1_beta is not None
            or moe_runner_config.gemm1_clamp_limit is not None
        ):
            raise NotImplementedError(
                "Ascend block FP8 MoE does not support gemm1_alpha, "
                "gemm1_beta or gemm1_clamp_limit; swiglu_limit is supported"
            )
        if self.requant_block_fp8:
            w13_kernel = NPUMXFP8MoEMethod("w13")
            w2_kernel = NPUMXFP8MoEMethod("w2")
        else:
            w13_kernel = _NPUBlockFp8MoEKernel()
            w2_kernel = _NPUBlockFp8MoEKernel()
        self.moe_runner_config = moe_runner_config
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=w13_kernel,
            w2_kernel=w2_kernel,
        )
        self._owns_moe_runner = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        set_dispatch_dtype(layer, "mxfp8" if self.requant_block_fp8 else "bf16")
        if not self.requant_block_fp8:
            # Native G-B retains checkpoint shapes and FP32 block scales.
            layer.dispatcher.set_quant_config(
                {
                    "dispatcher_output_dtype": "bf16",
                    "normal_dispatcher_output_dtype": "bf16",
                    "low_latency_dispatcher_output_dtype": "bf16",
                }
            )
            return
        if self._weights_prepared:
            return
        block_n, block_k = self.weight_block_size
        use_zbal = zbal_fuseep.use_zbal_fuseep()
        for prefix in ("w13", "w2"):
            weight_param = getattr(layer, f"{prefix}_weight")
            scale_param = getattr(layer, f"{prefix}_weight_scale_inv")
            weight = weight_param.data
            if not weight.is_npu:
                weight = weight.to(f"npu:{torch.npu.current_device()}")
            scale = scale_param.data.to(weight.device)
            experts, n_dim, k_dim = weight.shape

            if use_zbal:
                # zbal sizes the symmetric pool and the DFC workspace from the
                # unpadded ffn/hidden, so the weights must keep the checkpoint
                # shape: padding would outgrow the reservation and disagree with
                # the kernel's ffn_dim = weight1.size(1).
                if k_dim % 64 != 0:
                    raise ValueError(
                        "ZBAL FuseEP block FP8 requires K divisible by 64 "
                        f"(the MXFP8 scale pair layout), got K={k_dim} for {prefix}."
                    )
                n_padded = n_dim
                k_padded = k_dim
            else:
                # Pad K to 64-byte alignment for MXFP8 requant.
                k_padded = ((k_dim + 63) // 64) * 64

                # Pad N (output dim) to 128 alignment for w13 so that
                # swiglu_group_quant (which requires input dim % 128 == 0)
                # works.  w2's K (input) must equal w13's N/2 after swiglu.
                if prefix == "w13":
                    n_padded = ((n_dim + 127) // 128) * 128
                else:
                    # w2 K should match w13 swiglu output = w13_n_padded / 2
                    w13_n = getattr(layer, "_w13_n_padded", None)
                    if w13_n is not None:
                        n_padded = n_dim  # w2 N is hidden_size, no pad needed
                        k_padded = max(k_padded, w13_n // 2)
                    else:
                        n_padded = n_dim
            pad_n = n_padded - n_dim
            pad_k = k_padded - k_dim

            # Dequant block-FP8 to BF16, then requant to MXFP8 per expert.
            # MoE w13 scale has a per-shard layout [E, num_shards, ceil(K/128)]
            # that differs from the standard per-block layout assumed by
            # _layout_npu_arch35_e4m3_weights, so do it inline here.
            qw = torch.empty(
                experts, n_padded, k_padded,
                dtype=torch.float8_e4m3fn, device=weight.device,
            )
            w_scale = torch.empty(
                experts, n_padded, k_padded // 64, 2,
                device=weight.device, dtype=torch.uint8,
            )
            for expert in range(experts):
                w_e = weight[expert]          # [N, K]
                s_e = scale[expert]            # [scale_rows, ceil(K/128)]
                scale_rows = s_e.shape[0]

                # Expand scale to [N, K]: each scale row covers N/scale_rows
                # weight rows and block_k columns.
                shard = n_dim // scale_rows if scale_rows > 0 else n_dim
                s_expanded = s_e.repeat_interleave(shard, dim=0)[:n_dim]
                s_expanded = s_expanded.repeat_interleave(block_k, dim=1)[:, :k_dim]

                # Pad N and K with zeros (zero weight → zero contribution).
                if pad_n > 0:
                    w_e = torch.nn.functional.pad(w_e, (0, 0, 0, pad_n))
                    s_expanded = torch.nn.functional.pad(s_expanded, (0, 0, 0, pad_n))
                if pad_k > 0:
                    w_e = torch.nn.functional.pad(w_e, (0, pad_k))
                    s_expanded = torch.nn.functional.pad(s_expanded, (0, pad_k))

                bf16 = (_dequant_e4m3fn_to_float32(w_e) * s_expanded).to(torch.bfloat16)
                qx, sx = npu_quant_ops.dynamic_mx_quant(
                    bf16, dst_type=torch.float8_e4m3fn
                )
                qw[expert] = qx
                if sx.dim() == 2:
                    sx = sx.reshape(sx.shape[0], sx.shape[1] // 2, 2)
                w_scale[expert] = sx

            if use_zbal:
                # Preserve the pool-resident checkpoint allocation and ND layout.
                # zbal repack consumes the flat [E, N, K//32] e8m0 scale, while the
                # requant produces the kernel pair layout [E, N, K//64, 2].
                weight_param.data.copy_(qw)
                layer.register_parameter(
                    f"{prefix}_weight_scale",
                    torch.nn.Parameter(w_scale.flatten(-2), requires_grad=False),
                )
                zbal_fuseep.prepare_weights(layer, prefix)
                layer.register_parameter(f"{prefix}_weight_scale_inv", None)
            else:
                weight_param.data = npu_format_cast(qw).transpose(1, 2)
                scale_param.data = w_scale.transpose(1, 2)
                if prefix == "w13":
                    layer._w13_n_padded = n_padded
                    if n_padded != n_dim:
                        setattr(layer, f"{prefix}_orig_n", n_dim)
                if k_padded != k_dim:
                    setattr(layer, f"{prefix}_orig_k", k_dim)
        self._weights_prepared = True

        layer.dispatcher.set_quant_config(dict(self.DISPATCHER_QUANT_CONFIG))

    def _prepare_dispatch_output(self, dispatch_output):
        if not self.requant_block_fp8 or not dispatch_output.format.is_deepep_ll():
            return dispatch_output
        scale = dispatch_output.hidden_states_scale
        if scale is None:
            if (
                self._force_bf16_dispatch
                and dispatch_output.hidden_states.dtype == torch.bfloat16
            ):
                return dispatch_output
            raise RuntimeError(
                "DeepEP low-latency MXFP8 dispatch returned no activation scales. "
                "Use a DeepEP-Ascend build supporting use_mxfp8, or explicitly "
                "set --deepep-dispatcher-output-dtype bf16."
            )
        x = dispatch_output.hidden_states
        if x.dtype != torch.float8_e4m3fn or scale.dtype not in (
            torch.uint8,
            torch.float8_e8m0fnu,
        ):
            raise ValueError(
                "DeepEP low-latency MXFP8 requires E4M3 activations and E8M0 "
                "scales (or raw uint8 bytes); ordinary FP8 with FP32 scales "
                "cannot be passed to the MXFP8 GEMM."
            )
        # DeepEP may return flat or rowwise scales, while NPU MX quantization
        # produces [M,K/64,2]. Normalize logical order, including strided/padded
        # rows, as bytes so no numerical conversion or requantization occurs.
        rows, cols = x.shape
        scale = scale.view(torch.uint8).reshape(rows, cols // 32).contiguous()
        scale = _pair_pack_mxfp_act_scale(scale)
        return dispatch_output._replace(hidden_states_scale=scale)

    def apply(self, layer, dispatch_output):
        return self.runner.run(
            self._prepare_dispatch_output(dispatch_output),
            build_ascend_quant_info(layer),
        )
