"""PyTorch golden references and CCE wrapper for alternating mHC/iHC fused operators."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

HC_MULT = 4
_LOADED_LIB_PATH: str | None = None
_LOADED_LIB: ctypes.CDLL | None = None


def _default_cce_lib_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "cce" / "mhc_ihc" / "build" / "libmhc_ihc_cce.so"


def load_mhc_ihc_cce_library(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Load the compiled libmhc_ihc_cce.so shared library and register torch.ops.cce.*."""
    global _LOADED_LIB, _LOADED_LIB_PATH
    resolved = str(Path(lib_path or os.environ.get("MHC_IHC_CCE_LIB_PATH") or _default_cce_lib_path()))
    if _LOADED_LIB is not None and _LOADED_LIB_PATH == resolved:
        return _LOADED_LIB
    _LOADED_LIB = ctypes.CDLL(resolved, mode=ctypes.RTLD_GLOBAL)
    _LOADED_LIB_PATH = resolved
    return _LOADED_LIB


def _normalize_post_mix(post_mix: torch.Tensor) -> torch.Tensor:
    if post_mix.ndim == 2:
        return post_mix.unsqueeze(-1)
    if post_mix.ndim == 3:
        return post_mix
    raise ValueError(f"Expected 2D or 3D post_mix, got shape {tuple(post_mix.shape)}")


def _soft_clamp_bf16(tensor: torch.Tensor, soft_clamp_limit: float | None) -> torch.Tensor:
    if soft_clamp_limit is None:
        return tensor
    limit = float(soft_clamp_limit)
    xf = tensor.float()
    return (limit * torch.tanh(xf / limit)).to(tensor.dtype)


def _linear_fp32_no_hf32(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if flat.device.type == "npu":
        old_allow_hf32 = torch.npu.matmul.allow_hf32
        torch.npu.matmul.allow_hf32 = False
        try:
            return F.linear(flat, weight)
        finally:
            torch.npu.matmul.allow_hf32 = old_allow_hf32
    return F.linear(flat, weight)


def _sinkhorn_normalize(value: torch.Tensor, sinkhorn_iters: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def _apply_rmsnorm_bf16(layer_input_bf16: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float) -> torch.Tensor:
    xf = layer_input_bf16.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)
    return ((xf * inv_rms) * norm_weight.float()).to(torch.bfloat16)


@torch.no_grad()
def fused_mhc_post_ihc_pre_norm_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    soft_clamp_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Operator A PyTorch golden: mhc_post + ihc_pre + FFN RMSNorm."""
    num_tokens, hidden_size = x.shape
    if num_tokens == 0:
        return (
            torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
            torch.empty((0, HC_MULT, hidden_size), dtype=residual.dtype, device=residual.device),
            torch.empty((0, HC_MULT, 1), dtype=torch.float32, device=x.device),
        )

    post_mix_3d = _normalize_post_mix(post_mix).float()
    comb_mix_f32 = comb_mix.float()

    # 1. mhc_post: FP32 accumulate -> round to bf16 -> optional soft_clamp
    new_residual = (
        x.float().unsqueeze(1) * post_mix_3d
        + torch.einsum("tij,tih->tjh", comb_mix_f32, residual.float())
    ).to(torch.bfloat16)
    residual_mid = _soft_clamp_bf16(new_residual, soft_clamp_limit)

    # 2. ihc_pre: FP32 GEMM (reads first 2*hc rows) + unweighted RMS + gates + PreApply
    flat = residual_mid.flatten(1).float()
    mixes_raw = _linear_fp32_no_hf32(flat, fn[: 2 * HC_MULT].float())
    inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = mixes_raw * inv_rms

    pre_logits, post_logits = mixes.split(HC_MULT, dim=-1)
    pre_scale, post_scale = hc_scale[:2].float().unbind(0)
    pre_base, post_base = hc_base[: 2 * HC_MULT].float().split(HC_MULT, dim=-1)

    pre_mix = torch.sigmoid(pre_logits * pre_scale + pre_base) + hc_eps
    post_next = (hc_post_mult_value * torch.sigmoid(post_logits * post_scale + post_base)).unsqueeze(-1)

    layer_input = (pre_mix.unsqueeze(-1) * residual_mid.float()).sum(dim=1).to(torch.bfloat16)

    # 3. FFN RMSNorm
    y = _apply_rmsnorm_bf16(layer_input, norm_weight, norm_eps)
    return y, residual_mid, post_next


@torch.no_grad()
def fused_ihc_post_mhc_pre_norm_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float = 1e-5,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_iters: int = 20,
    soft_clamp_limit: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Operator B PyTorch golden: ihc_post + mhc_pre + Attn RMSNorm."""
    num_tokens, hidden_size = x.shape
    if num_tokens == 0:
        return (
            torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
            torch.empty((0, HC_MULT, hidden_size), dtype=residual.dtype, device=residual.device),
            torch.empty((0, HC_MULT, 1), dtype=torch.float32, device=x.device),
            torch.empty((0, HC_MULT, HC_MULT), dtype=torch.float32, device=x.device),
        )

    post_mix_3d = _normalize_post_mix(post_mix).float()

    # 1. ihc_post: FP32 accumulate -> round to bf16 -> optional soft_clamp
    new_residual = (residual.float() + post_mix_3d * x.float().unsqueeze(1)).to(torch.bfloat16)
    residual_mid = _soft_clamp_bf16(new_residual, soft_clamp_limit)

    # 2. mhc_pre: FP32 GEMM + unweighted RMS + gates + Sinkhorn + PreApply
    num_mhc_rows = (2 + HC_MULT) * HC_MULT
    flat = residual_mid.flatten(1).float()
    mixes_raw = _linear_fp32_no_hf32(flat, fn[:num_mhc_rows].float())
    inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = mixes_raw * inv_rms

    pre_logits, post_logits, comb_logits = mixes.split((HC_MULT, HC_MULT, HC_MULT * HC_MULT), dim=-1)
    s0, s1, s2 = hc_scale[:3].float().unbind(0)
    b0, b1, b2 = hc_base[:num_mhc_rows].float().split((HC_MULT, HC_MULT, HC_MULT * HC_MULT), dim=-1)

    pre_mix = torch.sigmoid(pre_logits * s0 + b0) + hc_pre_eps
    post_next = (hc_post_mult_value * torch.sigmoid(post_logits * s1 + b1)).unsqueeze(-1)
    comb_next = _sinkhorn_normalize(
        (comb_logits * s2 + b2).view(num_tokens, HC_MULT, HC_MULT),
        sinkhorn_iters,
        hc_sinkhorn_eps,
    )

    layer_input = (pre_mix.unsqueeze(-1) * residual_mid.float()).sum(dim=1).to(torch.bfloat16)

    # 3. Attn RMSNorm
    y = _apply_rmsnorm_bf16(layer_input, norm_weight, norm_eps)
    return y, residual_mid, post_next, comb_next


def _ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    bits = x.abs().float().view(torch.int32)
    exp = ((bits // 2**23) % 256) + (bits % 2**23).bool().to(torch.int32)
    return (exp.clamp(1, 254) << 23).view(torch.float32)


@torch.no_grad()
def quantize_mxfp8_row_major_torch(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [T, H] BF16/FP32 to MXFP8 (E4M3 + contiguous row-major UE8M0 int16 SF, gran_k=32)."""
    num_tokens, hidden = y.shape
    if num_tokens == 0:
        return (
            torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=y.device),
            torch.empty((0, hidden // 64), dtype=torch.int16, device=y.device),
        )
    groups = y.float().reshape(num_tokens, hidden // 32, 32)
    sf = _ceil_to_ue8m0(groups.abs().amax(dim=-1).clamp_min(1e-4) / 448.0)
    y_fp8 = (groups * sf.reciprocal().unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(y)
    y_sf = (sf.contiguous().view(torch.int32) // 2**23).to(torch.uint8).view(torch.int16)
    return y_fp8, y_sf


def presplit_ihc_fn(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-split FP32 iHC projection weight fn[:8] into contiguous BF16 (hi, lo) tensors [8, 4*H]."""
    fn_f32 = fn[: 2 * HC_MULT].contiguous().float()
    fn0 = fn_f32.to(torch.bfloat16).contiguous()
    fn1 = (fn_f32 - fn0.float()).to(torch.bfloat16).contiguous()
    return fn0, fn1


def fused_mhc_post_ihc_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    soft_clamp_limit: float | None = None,
    fn0: torch.Tensor | None = None,
    fn1: torch.Tensor | None = None,
    y_fp8: torch.Tensor | None = None,
    y_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch Operator A to the fused Ascend CCE kernel."""
    if not torch.compiler.is_compiling():
        if _LOADED_LIB is None:
            load_mhc_ihc_cce_library()
        num_tokens, hidden_size = x.shape
        if num_tokens == 0:
            if (y_fp8 is None) != (y_sf is None):
                raise ValueError("y_fp8 and y_sf must both be provided or both be None")
            return (
                torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
                torch.empty((0, HC_MULT, hidden_size), dtype=residual.dtype, device=residual.device),
                torch.empty((0, HC_MULT, 1), dtype=torch.float32, device=x.device),
            )
    if soft_clamp_limit is not None and float(soft_clamp_limit) <= 0.0:
        raise ValueError(f"soft_clamp_limit must be positive when provided, got {soft_clamp_limit}")
    limit_val = float(soft_clamp_limit) if soft_clamp_limit is not None else 0.0
    # The CCE op accepts post_mix as [T, 4] or [T, 4, 1]; pass it through to avoid a per-call reshape.
    return torch.ops.cce.fused_mhc_post_ihc_pre_norm(
        x,
        residual,
        post_mix,
        comb_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
        float(norm_eps),
        float(rms_eps),
        float(hc_eps),
        float(hc_post_mult_value),
        limit_val,
        fn0,
        fn1,
        y_fp8,
        y_sf,
    )
