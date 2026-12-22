"""Opt-in GLM dense FFN optimizations. All probes run before graph capture."""

import logging
import os

import torch

logger = logging.getLogger(__name__)
_FP8 = torch.float8_e4m3fn
_ROWS = 96


def _eligible(proj):
    from .quantization.linear_method_npu import NPUMXFP8LinearMethod

    w = getattr(proj, "weight", None)
    sf = getattr(proj, "weight_scale_inv", None)
    kernel = getattr(getattr(proj, "scheme", None), "kernel", None)
    return (
        (
            isinstance(proj.quant_method, NPUMXFP8LinearMethod)
            or isinstance(kernel, NPUMXFP8LinearMethod)
        )
        and not getattr(proj, "mxfp8_tp_padding", None)
        and w is not None
        and w.device.type == "npu"
        and w.dtype == _FP8
        and w.ndim == 2
        and w.size(0) % 64 == 0
        and sf is not None
        and sf.shape == (w.size(0) // 64, w.size(1), 2)
    )


def _sample(w, width):
    # Vary signs, clipping and block exponents without advancing the model RNG.
    i = torch.arange(_ROWS * width, device=w.device, dtype=torch.int32)
    return (
        (((i * 37 % 257 - 128).float() / 8) / (1 + i // 32 % 17))
        .reshape(_ROWS, width)
        .bfloat16()
    )


def _nz(proj):
    import torch_npu

    w = proj.weight
    if int(torch_npu.get_npu_format(w)) in (29, 51):
        return
    if not w.t().is_contiguous():
        raise ValueError("expected a transposed ND weight")
    # Keep the old storage only during this projection's validation.
    old = w.detach()
    x = _sample(w, w.size(0))
    ref = proj.quant_method.apply(proj, x)
    try:
        w.data = torch_npu.npu_format_cast(old.t(), torch_npu.Format.FRACTAL_NZ).t()
        if int(torch_npu.get_npu_format(w)) not in (29, 51):
            raise ValueError("format cast did not produce NZ")
        if not torch.equal(ref, proj.quant_method.apply(proj, x)):
            raise ValueError("NZ matmul differs from ND")
    except Exception:
        w.data = old
        raise


def _check_quant(y, q, sf):
    from sgl_kernel_npu.operators import quant

    ref, scales = quant.dynamic_mx_quant(y, dst_type=_FP8)
    if (
        q.shape != ref.shape
        or q.dtype != _FP8
        or not q.is_contiguous()
        or not sf.is_contiguous()
        or sf.ndim < 2
        or sf.size(0) != y.size(0)
        or not torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
        or not torch.equal(
            sf.view(torch.uint8).flatten(),
            scales.contiguous().view(torch.uint8).flatten(),
        )
    ):
        raise ValueError("MXFP8 values or packed scales differ from DynamicMxQuant")


class DenseActivation:
    def __init__(self, mlp):
        from sgl_kernel_npu.operators.activation import swiglu_group_quant

        self.op = swiglu_group_quant
        self.limit = float(mlp.swiglu_limit)
        w = mlp.down_proj.weight
        self.count = torch.tensor([_ROWS], dtype=torch.int64, device=w.device)
        x = _sample(w, 2 * w.size(0))
        y = torch.ops.npu.npu_clipped_swiglu(
            x, alpha=1, limit=self.limit, bias=0, interleaved=False
        )
        _check_quant(y, *self(x))

    def __call__(self, x):
        q, sf, _ = self.op(
            x=x,
            group_index=self.count,
            quant_mode=2,
            group_list_type=0,
            clamp_value=self.limit,
        )
        return q, sf.view(torch.uint8)


def _probe_mhc(layer, post_mult):
    from sglang.srt.layers.fused_mhc_ihc_ops import (
        mix_a_boundary,
        mix_a_unavailable_reason,
        quant_output_available,
    )

    cfg = layer.config
    h, c = cfg.hidden_size, cfg.hc_mult
    reason = mix_a_unavailable_reason(
        hc_mult=c, hidden_size=h, dtype=torch.bfloat16, num_tokens=_ROWS
    )
    if reason or not quant_output_available():
        raise ValueError(reason or "mix_a lacks quantized outputs")
    x = _sample(layer.mlp.gate_up_proj.weight, h)
    q = torch.empty_like(x, dtype=_FP8)
    sf = x.new_empty((_ROWS, h // 64), dtype=torch.int16)
    y, _, _ = mix_a_boundary(
        x=x,
        residual=_sample(x, c * h).view(_ROWS, c, h),
        post_mix=x.new_ones((_ROWS, c), dtype=torch.float32),
        comb_mix=torch.eye(c, device=x.device, dtype=torch.float32)
        .expand(_ROWS, c, c)
        .contiguous(),
        fn=layer.hc_ffn_fn,
        hc_scale=layer.hc_ffn_scale,
        hc_base=layer.hc_ffn_base,
        norm_weight=layer.post_attention_layernorm.weight,
        norm_eps=cfg.rms_norm_eps,
        rms_eps=cfg.rms_norm_eps,
        hc_eps=cfg.hc_eps,
        hc_post_mult_value=post_mult,
        soft_clamp_limit=getattr(cfg, "layer_soft_clamp_limit", None),
        presplit_fn0=layer._hc_ffn_bf16_hi,
        presplit_fn1=layer._hc_ffn_bf16_lo,
        y_fp8=q,
        y_sf=sf,
    )
    _check_quant(y, q, sf)
    return True


def _try(layer, name, fn, *args):
    try:
        result = fn(*args)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("GLM dense layer %s skipping %s: %s", layer.layer_id, name, exc)
        return None
    logger.info("GLM dense layer %s enabled %s", layer.layer_id, name)
    return result


@torch.no_grad()
def prepare_dense(layer, post_mult):
    def enabled(name):
        return os.getenv("SGLANG_GLM_DENSE_" + name) == "1"

    mlp = layer.mlp
    gate, down = mlp.gate_up_proj, mlp.down_proj
    layer._dense_activation = None
    layer._dense_mhc = False
    if enabled("WEIGHT_NZ"):
        for proj in (gate, down):
            if _eligible(proj):
                _try(layer, "gate_up NZ" if proj is gate else "down NZ", _nz, proj)
    if (
        enabled("SWIGLU_QUANT")
        and mlp.swiglu_limit is not None
        and _eligible(down)
        and down.input_is_parallel
        and _eligible(gate)
        and gate.weight.size(1) == 2 * down.weight.size(0)
    ):
        layer._dense_activation = _try(layer, "SwiGLU quant", DenseActivation, mlp)
    if enabled("MHC_QUANT") and layer.ffn_identity_res and _eligible(gate):
        layer._dense_mhc = _try(layer, "mHC quant", _probe_mhc, layer, post_mult)


def dense_decode(x, batch):
    return (
        batch is not None
        and x.ndim == 2
        and x.size(0) == _ROWS
        and x.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify())
    )


def run_dense(layer, x, batch, staged):
    # Gather, redistribution or slicing invalidates the quantized row mapping.
    pair = staged[1:] if staged is not None and staged[0] is x else None
    mlp = layer.mlp
    if not dense_decode(x, batch):
        return mlp(x, batch)
    if layer._dense_activation is None:
        return mlp(x, batch, gateup_pre_quant=pair)
    gate_up, _ = mlp.gate_up_proj(x if pair is None else pair)
    out, _ = mlp.down_proj(layer._dense_activation(gate_up))
    return out
