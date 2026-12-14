"""NPU CCE binding for the GLM-5 fused mHC-post + iHC-pre + FFN-norm boundary.

This wraps the Ascend CCE operator ``torch.ops.cce.fused_mhc_post_ihc_pre_norm``
(operator "mix_a"), which fuses three adjacent steps at one FFN boundary of a
mixed mHC/iHC layer (attention uses mHC, FFN uses iHC):

* **Post** (``MHCState.hc_post``, ``h_res is not None`` branch):
  ``new_residual[k] = post[k] * x + sum_j comb[j, k] * residual[j]``
  (fp32 accumulate, bf16 store), optional ``limit * tanh(r / limit)`` clamp.
* **Pre** (``MHCState._ihc_pre``): one GEMM against ``fn[:2*hc_mult]``, an
  unweighted RMS scale, two sigmoid gates, and the weighted read-out
  ``layer_input = sum_h pre_h * new_residual_h``.
* **Norm**: ``layer_input`` rounded to bf16, then RMSNorm with ``norm_weight``.

The compiled kernel is a separate shared library, not part of torch_npu. This
module loads it on first use and reports why it is unavailable otherwise.
Everything here degrades to ``None`` off NPU or when the library is missing, so
callers keep their existing PyTorch path and a missing/unusable kernel never
breaks the model.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

import torch

# The CCE kernel is specialized for 4 residual streams.
MIX_A_HC_MULT = 4

# Rows of ``hc_ffn_fn`` the iHC pre projection reads (2 * hc_mult). The kernel's
# in-kernel split_fn_bf16_kernel also splits exactly these rows, so a pre-split
# buffer only needs this many rows to stand in for it.
MIX_A_FN_ROWS = 2 * MIX_A_HC_MULT

# Library search order when SGLANG_GLM_MHC_IHC_SO is not set. The build script
# (mhc_inc_3/csrc/cce/mhc_ihc/build_standalone.sh) emits into .../build/.
_DEFAULT_SO_CANDIDATES = (
    "/mnt/share/lws/glm5_x/mhc_inc/csrc/cce/mhc_ihc/build/libmhc_ihc_cce.so",
    "/workspace/mhc_post_ihc_pre/libmhc_ihc_cce.so",
)


def mix_a_enabled() -> bool:
    """Whether the fused mix_a boundary is enabled (default on, opt out)."""
    raw = os.environ.get("SGLANG_GLM_USE_FUSED_MHC_IHC", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _search_paths() -> list[str]:
    """Candidate shared-library paths, env override first."""
    candidate = os.environ.get("SGLANG_GLM_MHC_IHC_SO", "").strip()
    if candidate:
        return [candidate]
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(here, "libmhc_ihc_cce.so"), *_DEFAULT_SO_CANDIDATES]


@lru_cache(maxsize=1)
def _load_op():
    """Load the CCE library once; return the op or ``None`` plus a reason."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None, "not an NPU build"
    for path in _search_paths():
        if not os.path.isfile(path):
            continue
        try:
            torch.ops.load_library(path)
        except Exception as exc:  # pragma: no cover - depends on the build
            return None, f"failed to load {path}: {exc}"
        if hasattr(torch.ops, "cce") and hasattr(
            torch.ops.cce, "fused_mhc_post_ihc_pre_norm"
        ):
            return torch.ops.cce.fused_mhc_post_ihc_pre_norm, None
        return None, f"{path} did not register torch.ops.cce.fused_mhc_post_ihc_pre_norm"
    return None, (
        "libmhc_ihc_cce.so not found; build it from "
        "mhc_inc/csrc/cce/mhc_ihc/build_standalone.sh or point "
        "SGLANG_GLM_MHC_IHC_SO at it"
    )


@lru_cache(maxsize=1)
def quant_output_available() -> bool:
    """Whether the loaded kernel accepts caller-provided y_fp8/y_sf outputs."""
    op, _ = _load_op()
    if op is None:
        return False
    schema = str(op.default._schema)
    return "Tensor(a!)? y_fp8=" in schema and "Tensor(b!)? y_sf=" in schema


@lru_cache(maxsize=1)
def presplit_available() -> bool:
    """Whether the loaded kernel accepts caller-pre-split ``fn0``/``fn1`` operands."""
    op, _ = _load_op()
    if op is None:
        return False
    # The optional operands appear as ``Tensor? fn0=``/``Tensor? fn1=``; match the
    # ``=`` so the plain ``fn`` operand never satisfies the test.
    schema = str(op.default._schema)
    return "Tensor? fn0=" in schema and "Tensor? fn1=" in schema


def presplit_fn_bf16(fn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split ``fn``'s first ``MIX_A_FN_ROWS`` rows into the kernel's bf16 hi/lo pair.

    Mirrors ``vf_split_fn_chunk_1024`` bit for bit: ``b0 = bf16(f)``,
    ``hi = fp32(b0)``, ``b1 = bf16(f - hi)`` (PyTorch's bf16 cast rounds to
    nearest even, the kernel's ``ROUND_R`` rule).

    Args:
        fn: iHC pre projection ``[mix_hc, hc*H]`` fp32; only ``fn[:MIX_A_FN_ROWS]``
            is read.

    Returns:
        ``(fn0, fn1)``, each ``[MIX_A_FN_ROWS, hc*H]`` contiguous bf16 on ``fn``'s
        device.
    """
    if fn.shape[0] < MIX_A_FN_ROWS:
        raise ValueError(f"fn needs >= {MIX_A_FN_ROWS} rows, got {fn.shape[0]}")
    head = fn[:MIX_A_FN_ROWS].detach().float()
    fn0 = head.to(torch.bfloat16)
    fn1 = (head - fn0.float()).to(torch.bfloat16)
    return fn0.contiguous(), fn1.contiguous()


def mix_a_unavailable_reason(
    *,
    hc_mult: int,
    hidden_size: int,
    dtype: torch.dtype,
    num_tokens: int,
) -> Optional[str]:
    """Why the fused mix_a kernel cannot serve this call, or ``None`` if it can."""
    if not mix_a_enabled():
        return "SGLANG_GLM_USE_FUSED_MHC_IHC not enabled"
    op, reason = _load_op()
    if op is None:
        return reason
    if num_tokens == 0:
        return "empty batch"
    if hc_mult != MIX_A_HC_MULT:
        return f"mix_a kernel needs hc_mult={MIX_A_HC_MULT}, got {hc_mult}"
    if hidden_size % 128 != 0:
        return f"mix_a kernel needs hidden_size % 128 == 0, got {hidden_size}"
    if dtype != torch.bfloat16:
        return f"mix_a kernel needs bf16 activations, got {dtype}"
    return None


def mix_a_boundary(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float,
    hc_eps: float,
    hc_post_mult_value: float = 2.0,
    soft_clamp_limit: Optional[float] = None,
    presplit_fn0: Optional[torch.Tensor] = None,
    presplit_fn1: Optional[torch.Tensor] = None,
    y_fp8: Optional[torch.Tensor] = None,
    y_sf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused mHC-post + iHC-pre + FFN-norm boundary on NPU.

    Args:
        x: attention output ``[T, H]`` bf16.
        residual: entering stream residual ``[T, hc, H]`` bf16.
        post_mix: attention read's post gate ``[T, hc, 1]`` or ``[T, hc]`` fp32.
        comb_mix: attention read's comb matrix ``[T, hc, hc]`` fp32.
        fn: iHC projection ``[2*hc, hc*H]`` or wider (only first ``2*hc`` rows read).
        hc_scale: ``[2]``/``[3]`` fp32 (iHC uses first two).
        hc_base: ``>= 2*hc`` fp32.
        norm_weight: FFN input RMSNorm gamma ``[H]``.
        norm_eps: FFN input RMSNorm variance epsilon.
        rms_eps: iHC mix unweighted-RMS epsilon.
        hc_eps: iHC pre gate additive epsilon.
        hc_post_mult_value: iHC post gate multiplier.
        soft_clamp_limit: mHC-post soft clamp limit, None to skip.
        presplit_fn0: Optional pre-split bf16 hi block of ``fn`` (from
            :func:`presplit_fn_bf16`). When both blocks are given and the loaded
            kernel accepts them, the in-kernel ``split_fn_bf16_kernel`` is
            skipped and these are used directly.
        presplit_fn1: Optional pre-split bf16 lo block.
        y_fp8: Optional ``[T, H]`` fp8_e4m3 output; when given with ``y_sf`` the
            kernel's RMSNorm epilogue also writes MXFP8 into this buffer.
        y_sf: Optional ``[T, H/64]`` int16 output for the packed UE8M0 scales.

    Returns:
        ``(y[T,H] bf16, residual_mid[T,hc,H] bf16, post_next[T,hc,1] fp32)``.
    """
    op, reason = _load_op()
    if op is None:
        raise RuntimeError(f"fused mix_a kernel unavailable: {reason}")
    if (y_fp8 is None) != (y_sf is None):
        raise ValueError("y_fp8 and y_sf must both be provided or both be None")
    if y_fp8 is not None and not quant_output_available():
        raise RuntimeError("loaded mix_a kernel does not accept y_fp8/y_sf")
    num_tokens, hidden_size = x.shape
    hc_mult = residual.shape[1]
    if post_mix.dim() == 3:
        post_mix = post_mix.squeeze(-1)
    # The adapter TORCH_CHECKs that every tensor operand is contiguous; make the
    # operands contiguous here (a no-op when already so) so a non-contiguous
    # view from the model never aborts the network with a hard check failure.
    x = x.contiguous()
    residual = residual.contiguous()
    post_mix = post_mix.contiguous()
    comb_mix = comb_mix.contiguous()
    fn = fn.contiguous()
    hc_scale = hc_scale.contiguous()
    hc_base = hc_base.contiguous()
    norm_weight = norm_weight.contiguous()
    limit_val = 0.0 if soft_clamp_limit is None else float(soft_clamp_limit)

    # Step 1: use the pre-split fn only when both blocks are present and the
    # loaded kernel exposes the extra operands; otherwise the kernel splits fn.
    # fn0/fn1 are optional trailing operands, so pass them by keyword.
    if presplit_fn0 is not None and presplit_fn1 is not None and presplit_available():
        y, residual_mid, post_next = op(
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
            fn0=presplit_fn0.contiguous(),
            fn1=presplit_fn1.contiguous(),
            y_fp8=y_fp8,
            y_sf=y_sf,
        )
        return y, residual_mid, post_next

    # Step 2: no pre-split pair (or legacy schema) -- the kernel splits fn itself.
    y, residual_mid, post_next = op(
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
        y_fp8=y_fp8,
        y_sf=y_sf,
    )
    return y, residual_mid, post_next
