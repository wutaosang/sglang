"""NPU CCE binding for the GLM-5 iHC post + mHC pre boundary.

The FFN (MoE) output is written back into the hyper-connection streams with the
iHC post gate, the next attention input is read with the full mHC pre
(including the Sinkhorn combination matrix), and the attention input norm is
applied.  ``torch.ops.cce.mhc_post_pre_full`` fuses exactly that sequence; it
is a standalone shared library
(``/mnt/share/t00934340/code/mhc_fusion_cce/mhc_post_pre_full``), not part of
torch_npu, so this module loads it on first use and reports why the boundary
cannot be fused.

Everything here degrades to ``None`` off NPU or when the library is missing.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

import torch

HC_MULT = 4


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def fused_boundary_enabled() -> bool:
    """Whether the fused FFN -> attention boundary may run.

    On by default on an NPU build; set ``SGLANG_GLM_MHC_FUSED_BOUNDARY=0`` to
    restore the PyTorch path.
    """
    on_npu = hasattr(torch, "npu") and torch.npu.is_available()
    return on_npu and _env_flag("SGLANG_GLM_MHC_FUSED_BOUNDARY", True)


def dense_boundary_enabled(*, next_sparse=False, identity_post=True) -> bool:
    """Defer an iHC update only if the next attention can consume it."""
    if not identity_post or not _env_flag("SGLANG_GLM_MHC_FUSED_BOUNDARY_DENSE", False):
        return False
    if not next_sparse:
        return True
    # A two-batch split needs materialized residuals at the dense exit.
    from sglang.srt.runtime_context import get_exec

    return (
        _env_flag("SGLANG_GLM_MHC_DENSE_TO_SPARSE", True)
        and not get_exec().overlap.enable_two_batch_overlap
    )


def boundary_max_tokens() -> int:
    raw = os.environ.get("SGLANG_GLM_MHC_FUSED_MAX_TOKENS", "16384")
    try:
        return int(raw)
    except ValueError:
        return 16384


# Default kernel path (outside the repo).  Same pattern as
# fused_mhc_ihc_ops / pre_compress_unit_norm: SGLANG_GLM_MHC_FULL_SO
# overrides, otherwise this absolute path is used.
_DEFAULT_SO_CANDIDATES = (
    "/mnt/share/t00934340/code/mhc_fusion_cce/mhc_post_pre_full/build/libmhc_post_pre_full_cce.so",
)


@lru_cache(maxsize=1)
def _load_full_op():
    """Load ``mhc_post_pre_full``; return the op or ``None`` with a reason."""
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return None, "not an NPU build"

    candidate = os.environ.get("SGLANG_GLM_MHC_FULL_SO", "").strip()
    if candidate:
        paths = [candidate]
    else:
        paths = list(_DEFAULT_SO_CANDIDATES)

    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            torch.ops.load_library(path)
        except Exception as exc:  # pragma: no cover - depends on the build
            return None, f"failed to load {path}: {exc}"
        if hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "mhc_post_pre_full"):
            return torch.ops.cce.mhc_post_pre_full, None
        return None, f"{path} did not register torch.ops.cce.mhc_post_pre_full"

    return None, (
        "libmhc_post_pre_full_cce.so not found; build it with "
        "/mnt/share/t00934340/code/mhc_fusion_cce/mhc_post_pre_full/build_standalone.sh or point "
        "SGLANG_GLM_MHC_FULL_SO at it"
    )


def mhc_post_pre_full_available() -> Tuple[bool, str]:
    op, reason = _load_full_op()
    return op is not None, reason or ""


def _check_common(
    x: torch.Tensor,
    residual: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
) -> Optional[str]:
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return "the fused boundary needs bf16 activations"
    if hidden_size % 128 != 0:
        return f"hidden_size must be a multiple of 128, got {hidden_size}"
    if num_tokens > boundary_max_tokens():
        return (
            f"{num_tokens} tokens exceeds the fused boundary cap "
            f"({boundary_max_tokens()}, SGLANG_GLM_MHC_FUSED_MAX_TOKENS)"
        )
    return None


def mhc_post_pre_full(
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
    sinkhorn_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    rmsnorm_weight: Optional[torch.Tensor] = None,
    rmsnorm_eps: float = 1e-6,
):
    """iHC Post + full mHC Pre + RMSNorm.

    ``x``: ``[T, H]`` bf16 sublayer output; ``residual``: ``[T, 4, H]`` (or
    ``[T, 4*H]``) bf16 streams; ``post_mix``: ``[T, 4]`` fp32 iHC post gate.
    Returns ``(new_residual, pre, post, comb, layer_input, y_normed)``.
    """
    op, reason = _load_full_op()
    if op is None:
        raise RuntimeError(f"mhc_post_pre_full unavailable: {reason}")

    num_tokens = x.shape[0]
    hidden_size = x.shape[1]
    problem = _check_common(x, residual, num_tokens, hidden_size)
    if problem is not None:
        raise ValueError(problem)
    if residual.dim() == 2:
        residual = residual.view(num_tokens, HC_MULT, hidden_size)
    if post_mix.dim() == 3:
        post_mix = post_mix.view(num_tokens, HC_MULT)

    clamp = 0.0 if post_soft_clamp_limit is None else float(post_soft_clamp_limit)
    return op(
        x.contiguous(),
        residual.contiguous(),
        post_mix.contiguous(),
        fn,
        hc_scale,
        hc_base,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_post_mult_value),
        clamp,
        float(sinkhorn_eps),
        int(sinkhorn_iters),
        rmsnorm_weight,
        float(rmsnorm_eps),
        None,
        # The only caller consumes new_residual / post / comb / y_normed; its `_pre`
        # and `_layer_input` results are discarded, so skip both GM writes.
        False,
        False,
    )
