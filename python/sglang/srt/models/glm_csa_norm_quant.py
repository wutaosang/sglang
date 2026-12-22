"""Local Ascend RMSNorm + MXFP8 cast for CSA queries and NEXTN experts."""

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
    logger.info("CSA using local TileLang RMSNorm + MXFP8")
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


_pending_moe = ContextVar("nextn_moe_cast", default=None)


class NextNMoENorm(RMSNorm):
    """Feed BF16 to MegaGate and write the same rows as MXFP8 into MegaMoE."""

    def prepare_input(self, boundary, hidden, batch, moe):
        from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
            _PENDING_ROUTE_ATTR,
            _UNSET_PENDING_ROUTE,
        )

        experts = moe.experts
        experts._mega_moe_x_in_buffer = None
        setattr(experts, _PENDING_ROUTE_ATTR, _UNSET_PENDING_ROUTE)
        mode = batch.forward_mode
        dispatcher = getattr(experts, "dispatcher", None)
        if not (mode.is_decode() or mode.is_draft_extend_v2()) or (
            getattr(experts, "_stage4_route", None) is None
            and not getattr(dispatcher, "_deepgemm_pod_routes", None)
        ):
            return boundary.prepare(hidden, batch)

        outputs = []
        token = _pending_moe.set((self, moe, batch, outputs))
        try:
            x = boundary.prepare(hidden, batch)
        finally:
            _pending_moe.reset(token)
        # A TP/DP redistribution after the norm invalidates the local cast,
        # even when the resulting tensor has the same number of rows.
        if len(outputs) == 1 and outputs[0][0] is x:
            setattr(experts, _PENDING_ROUTE_ATTR, (x.shape[0], outputs[0][1]))
            experts._mega_moe_x_in_buffer = x.shape[0]
        return x

    def forward_npu(
        self, x, residual=None, post_residual_addition=None, quant_linear=None
    ):
        ctx = _pending_moe.get()
        if (
            ctx is not None
            and ctx[0] is self
            and post_residual_addition is None
            and quant_linear is None
        ):
            _, moe, batch, outputs = ctx
            result = self._stage_input(x, residual, moe, batch)
            if result is not None:
                y, residual_out, route = result
                outputs.append((y, route))
                return y if residual is None else (y, residual_out)
        return super().forward_npu(x, residual, post_residual_addition, quant_linear)

    def _stage_input(self, x, residual, moe, batch):
        from sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe import (
            _select_pod_route,
        )

        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[0] == 0
            or not 0 < x.shape[1] <= 32768
            or x.shape[1] % 128
            or self.weight.shape != (x.shape[1],)
            or self.weight.device != x.device
            or self.weight.dtype not in (torch.bfloat16, torch.float32)
            or not self.weight.is_contiguous()
        ):
            return None
        if residual is not None and (
            residual.shape != x.shape
            or residual.dtype != x.dtype
            or residual.device != x.device
            or not residual.is_contiguous()
        ):
            return None
        # Resolve using the actual norm input. A V5 bucket may use a smaller
        # workspace than the default MTE/V0 buffer on the same dispatcher.
        rows, width = x.shape
        route = _select_pod_route(moe, rows, batch)
        if route is None:
            return None
        q = route.buffer.x[:rows]
        sf = route.buffer.x_sf[:rows]
        if (
            q.shape != x.shape
            or q.dtype != torch.float8_e4m3fn
            or sf.shape != (rows, width // 64)
            or sf.dtype != torch.int16
            or q.device != x.device
            or sf.device != x.device
            or not q.is_contiguous()
            or not sf.is_contiguous()
        ):
            return None
        cast = _load_norm_cast()
        if cast is None:
            return None

        # Two E8M0 bytes per int16 word, with identical row strides.
        residual_out = None if residual is None else torch.empty_like(residual)
        _, _, y = cast(
            x,
            self.weight.data,
            self.variance_epsilon,
            out=(q, sf.view(torch.uint8)),
            residual=residual,
            residual_out=residual_out,
        )
        return y, residual_out, route
