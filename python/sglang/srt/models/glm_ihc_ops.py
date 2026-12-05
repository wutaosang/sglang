"""NPU CCE binding for the GLM-5 iHC (identity hyper-connection) boundary.

GLM's identity-residual layers do two adjacent things at every sublayer
boundary:

* **Post** (``MHCState.hc_post``, ``h_res is None`` branch): fold the sublayer
  output back into the multi-stream residual,
  ``new_residual = residual + post_mix * x`` (fp32 accumulate, bf16 store),
  optionally soft-clamped with ``limit * tanh(r / limit)``.
* **Pre** (``MHCState._ihc_pre``): one GEMM against ``fn[:2*hc_mult]``, an
  unweighted RMS scale, two sigmoid gates, and the weighted read-out
  ``layer_input = sum_h pre_h * new_residual_h``.

The CCE kernel ``torch.ops.cce.ihc_post_pre`` fuses exactly that pair, and the
Pre step reads the *clamped* Post residual -- which is the ordering the model
needs and that the two separate calls also produce.

The compiled kernel is a separate shared library, not part of torch_npu, so
this module loads it on first use and reports why it is unavailable otherwise.
Everything here degrades to ``None`` off NPU or when the library is missing;
callers keep their existing PyTorch path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

import torch

# iHC is hard-wired to 4 residual streams; the kernel rejects anything else.
IHC_HC_MULT = 4


def ihc_max_tokens() -> int:
    """Token cap above which the boundary keeps the PyTorch path.

    The boundary sits between two layers, so its cost is O(T * H * 2*hc_mult)
    and it is launch-bound at small T.  Below this it wins; above it the fused
    kernel saves nothing over cuBLAS-shaped GEMMs and only adds risk.
    """
    raw = os.environ.get("SGLANG_GLM_IHC_MAX_TOKENS", "16384")
    try:
        return int(raw)
    except ValueError:
        return 16384


@lru_cache(maxsize=1)
def _load_ihc_op():
    """Load the CCE library once; return the op or ``None`` plus a reason."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None, "not an NPU build"

    candidate = os.environ.get("SGLANG_GLM_IHC_SO", "").strip()
    if candidate:
        paths = [candidate]
    else:
        # The operator ships as a separate build; look where its own
        # build_standalone.sh puts it, plus next to this module.
        here = os.path.dirname(os.path.abspath(__file__))
        paths = [
            os.path.join(here, "libihc_post_pre_cce.so"),
            "/mnt/share/fy/ihc/csrc/cce/ihc_post_pre/build/libihc_post_pre_cce.so",
        ]

    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            torch.ops.load_library(path)
        except Exception as exc:  # pragma: no cover - depends on the build
            return None, f"failed to load {path}: {exc}"
        if hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "ihc_post_pre"):
            return torch.ops.cce.ihc_post_pre, None
        return None, f"{path} did not register torch.ops.cce.ihc_post_pre"

    return None, (
        "libihc_post_pre_cce.so not found; build it from "
        "csrc/cce/ihc_post_pre/build_standalone.sh or point "
        "SGLANG_GLM_IHC_SO at it"
    )


def ihc_unavailable_reason(
    *,
    hc_mult: int,
    hidden_size: int,
    dtype: torch.dtype,
    num_tokens: int,
) -> Optional[str]:
    """Why the CCE kernel cannot serve this call, or ``None`` if it can."""
    op, reason = _load_ihc_op()
    if op is None:
        return reason
    if hc_mult != IHC_HC_MULT:
        return f"iHC kernel needs hc_mult={IHC_HC_MULT}, got {hc_mult}"
    if hidden_size % 128 != 0:
        return f"iHC kernel needs hidden_size % 128 == 0, got {hidden_size}"
    if dtype != torch.bfloat16:
        return f"iHC kernel needs bf16 activations, got {dtype}"
    if num_tokens > ihc_max_tokens():
        return (
            f"{num_tokens} tokens exceeds the iHC boundary cap "
            f"({ihc_max_tokens()}, SGLANG_GLM_IHC_MAX_TOKENS)"
        )
    return None


def ihc_post_pre(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_post_mult_value: float = 2.0,
    post_soft_clamp_limit: Optional[float] = None,
    rmsnorm_weight: Optional[torch.Tensor] = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused Post + Pre (+ optional RMSNorm) for one iHC boundary.

    ``x``: ``[T, H]`` bf16 sublayer output; ``residual``: ``[T, 4, H]`` bf16
    multi-stream residual; ``post_mix``: ``[T, 4]`` fp32 Post gate; ``fn``:
    the iHC projection, rows ``>= 2*4`` (a wider mHC buffer is accepted and
    only its first ``2*hc_mult`` rows are read); ``hc_scale`` ``[2]`` and
    ``hc_base`` ``[8]`` fp32.

    Returns ``(new_residual, new_pre_mix, new_post_mix, layer_input,
    y_normed)`` with ``y_normed`` ``None`` when no ``rmsnorm_weight`` is given.
    """
    op, reason = _load_ihc_op()
    if op is None:
        raise RuntimeError(f"iHC CCE kernel unavailable: {reason}")
    clamp = 0.0 if post_soft_clamp_limit is None else float(post_soft_clamp_limit)
    return op(
        x,
        residual,
        post_mix,
        fn,
        hc_scale,
        hc_base,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_post_mult_value),
        clamp,
        rmsnorm_weight,
        float(rmsnorm_eps),
        rmsnorm_scale,
    )
