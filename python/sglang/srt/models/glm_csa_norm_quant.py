"""Local Ascend RMSNorm + MXFP8 cast for the CSA query projection."""

import logging
import os
from contextvars import ContextVar
from functools import lru_cache

import torch

from sglang.srt.layers.layernorm import RMSNorm

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_norm_cast():
    if os.getenv("SGLANG_GLM_CSA_FUSED_NORM_QUANT", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return None

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return None
    try:
        from sglang.kernels.ops.attention.csa.norm_quant_asc import fused_rmsnorm_mxfp8
    except (ImportError, OSError) as exc:
        logger.warning("CSA using separate RMSNorm and MXFP8 cast: %s", exc)
        return None
    logger.info("CSA using local TileLang RMSNorm + MXFP8 for query projections")
    return fused_rmsnorm_mxfp8


def _eligible(x, proj, mode):
    if (
        x.device.type != "npu"
        or x.ndim != 2
        or x.numel() == 0
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not 0 < x.shape[1] <= 32768
        or x.shape[1] % 128
        or not (
            mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        )
        or getattr(getattr(proj, "weight", None), "dtype", None) != torch.float8_e4m3fn
        or getattr(proj, "mxfp8_tp_padding", None)
    ):
        return False

    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
    )
    from sglang.srt.runtime_context import get_forward

    # Both native and ModelSlim MXFP8 support a prequantized activation tuple.
    method = getattr(getattr(proj, "scheme", None), "kernel", proj.quant_method)
    return isinstance(method, NPUMXFP8LinearMethod) and not get_forward().sp_active


def _norm_cast(x, norm, proj, mode):
    cast = _load_norm_cast() if _eligible(x, proj, mode) else None
    if cast is None:
        return None

    qx, sf, qr = cast(x, norm.weight.data, norm.variance_epsilon)
    return qr, (qx, sf)


def project_query(x, norm, proj, mode):
    """The indexer needs the BF16 copy of the same normalized projection."""
    result = _norm_cast(x, norm, proj, mode)
    if result is None:
        qr = norm(x)
        activation = qr
    else:
        qr, activation = result
    q, _ = proj(activation)
    return q, qr


# The boundary may skip the norm (fused mHC), add a residual, or redistribute
# rows. Only reuse a cast produced by this very call on the unchanged tensor.
_pending_input = ContextVar("csa_input_cast", default=None)


class CsaInputNorm(RMSNorm):
    def prepare_input(self, boundary, hidden, batch, capture, proj):
        outputs = []
        token = _pending_input.set((self, proj, batch.forward_mode, outputs))
        try:
            x = boundary.prepare(hidden, batch, capture=capture)
        finally:
            _pending_input.reset(token)
        if len(outputs) == 1 and outputs[0][0] is x:
            return x, outputs[0][1]
        return x, None

    def forward_npu(
        self, x, residual=None, post_residual_addition=None, quant_linear=None
    ):
        ctx = _pending_input.get()
        if (
            ctx is not None
            and ctx[0] is self
            and residual is None
            and post_residual_addition is None
            and quant_linear is None
        ):
            _, proj, mode, outputs = ctx
            result = _norm_cast(x, self, proj, mode)
            if result is not None:
                outputs.append(result)
                return result[0]
        return super().forward_npu(x, residual, post_residual_addition, quant_linear)
