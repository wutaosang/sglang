"""Opt-in TP8 MegaKDA verify adapter for GLM5 Next.

Preserves two-level BF16 gate projection and writes existing speculative scratch;
lazy ReplaySSM advances the working checkpoint inside the next verify.
Private padded pools isolate dummy requests and Conv's reserved slot zero.
All per-forward buffers are preallocated per static shape and reused in place,
so the path is safe inside the decode CUDA graph. LoRA and row-parallel
communication-owned paths still use the original backend.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import sys
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_MEGA_MODULE = None  # cached module, or False after a failed lookup

# The kernel accumulates in FP32 and accepts either an FP32 or a BF16 committed
# state, so the pool dtype follows --mamba-ssm-dtype instead of being pinned.
# SGLang's PAD_SLOT_ID: the kernel skips these rows entirely.
_PAD_SLOT_ID = -1

_STATE_DTYPES = (torch.float32, torch.bfloat16)


def _megakda_enabled() -> bool:
    """Whether the MegaKDA verify path is enabled (default on).

    Turned on by default because the CCE binding is the fast path; set
    SGLANG_NPU_MEGAKDA_VERIFY=0 to fall back to the eager KDA chain. The
    switch only decides whether to *try*: when the CCE library is missing or the
    layer/step is unsupported, megakda_verify_eligible still declines and
    the eager chain runs, so leaving this on is safe on any node.
    """
    raw = os.environ.get("SGLANG_NPU_MEGAKDA_VERIFY", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _weight_nz_enabled() -> bool:
    """Whether the projection weights are stored FRACTAL_NZ instead of plain ND.

    Two reasons to ask for NZ. The CANNBot-DSL binding reads fractal operands
    only. The CCE binding takes either and reads the format off the qkv weight,
    so NZ there is a deliberate trade: ``npu_format_cast`` repacks once at load
    and the kernel then feeds the cube pipe directly instead of converting every
    launch in its MTE2 pipe, which buys bandwidth at the cost of one permanent
    copy per projection. ND is the default because it costs no HBM at all.

    Only the four projections the cube unit consumes are cast; A_log, dt_bias,
    the output norm and the conv taps stay as stored in both modes, because the
    kernel reads them in its own layout either way.
    """
    raw = os.environ.get("SGLANG_NPU_MEGAKDA_WEIGHT_NZ", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _convert_projection_nz_(weight: torch.Tensor) -> torch.Tensor:
    """Repack one cube-pipe projection to FRACTAL_NZ, at load time.

    ``npu_format_cast`` needs a destination of its own, so this is the only
    place in the feature that materializes weight storage -- and it runs from
    the model's post-load hook, before any graph is captured, so the copy is not
    retained by a decode graph. Call it on a parameter's ``.data``: the module
    keeps the returned tensor and every later reader sees the fractal layout.

    A weight that is already fractal is returned as is, so calling this twice
    after a reload does not repack again.
    """
    import torch_npu

    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

    if _projection_in_nz(weight):
        return weight
    source = weight.detach()
    if not source.is_contiguous():
        source = source.contiguous()
    return torch_npu.npu_format_cast(source, NPUACLFormat.ACL_FORMAT_FRACTAL_NZ)


def _projection_in_nz(weight: torch.Tensor) -> bool:
    """Whether a projection is already FRACTAL_NZ (no conversion needed)."""
    import torch_npu

    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

    return torch_npu.get_npu_format(weight) == NPUACLFormat.ACL_FORMAT_FRACTAL_NZ


def _load_mega_module():
    """Load the DSL ``mega_recurrent_kda`` module (cached, NPU-only)."""
    global _MEGA_MODULE
    if _MEGA_MODULE is not None:
        return None if _MEGA_MODULE is False else _MEGA_MODULE
    import torch_npu  # noqa: F401  (the DSL module import requires it)

    path = os.environ.get("SGLANG_MEGAKDA_MODULE") or str(
        Path(__file__).with_name("cannbot") / "mega_recurrent_kda.py"
    )
    if not path or not os.path.isfile(path):
        logger.warning(
            "MegaKDA operator file %s is missing; verify stays disabled.", path
        )
        _MEGA_MODULE = False
        return None
    spec = importlib.util.spec_from_file_location("_sglang_cannbot_megakda", path)
    if spec.name in sys.modules:
        module = sys.modules[spec.name]
        if Path(module.__file__).resolve() != Path(path).resolve():
            raise RuntimeError("MegaKDA already loaded from a different path")
        _MEGA_MODULE = module
        return module
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    if "output_gate" not in inspect.signature(module.mega_recurrent_kda).parameters:
        logger.warning("MegaKDA module lacks the two-level GLM output-gate API; disabled")
        _MEGA_MODULE = False
        return None
    _MEGA_MODULE = module
    return module


def _ring_head_slice(
    t: torch.Tensor, head0: int, head1: int, layer_id: int
) -> torch.Tensor:
    """Head-range view of a ReplaySSM ring tensor.

    The pool holds every TP-local head and the kernel writes these tensors in
    place. Since v5.4 the kernel accepts a strided outer dimension as long as
    the inner layout is contiguous and the head ranges do not overlap, which a
    head slice satisfies, so the view is handed over with no copy.
    """
    if head0 == 0 and head1 == int(t.shape[1]):
        return t
    view = t[:, head0:head1]
    if view.stride(-1) != 1:
        raise ValueError(
            f"MegaKDA ReplaySSM layer {layer_id}: head slice [{head0}:{head1}] "
            f"of a ring tensor with {t.shape[1]} heads is not inner-contiguous, "
            "so the kernel cannot update it in place."
        )
    return view


def _replayssm_ring(cache):
    """Return the four ReplaySSM ring tensors, or None when the mode is off.

    All four live on the SGLang ``MambaPool`` layer cache and are allocated
    together, and only under ``--enable-linear-replayssm-spec``. Their absence
    is what keeps this optional, so it doubles as the mode switch.
    """
    names = ("replayssm_rawv", "replayssm_rawk", "replayssm_g", "replayssm_beta")
    ring = tuple(getattr(cache, name, None) for name in names)
    supplied = [t is not None for t in ring]
    if not any(supplied):
        return None
    if not all(supplied):
        raise ValueError(
            "ReplaySSM layer cache has only some of the ring tensors "
            f"{[n for n, s in zip(names, supplied) if s]}"
        )
    return ring


def _load_mega_backend():
    """Pick the kernel binding selected by ``SGLANG_NPU_MEGAKDA_BACKEND``.

    ``cce`` uses ``libmega_kda_cce.so`` (``torch.ops.cce``); ``obj`` uses the
    megakda_fp8_v8 ``megakda.o`` through ``ascend_o_runtime``. The ``obj`` backend is
    strict: when it is selected and unavailable, MegaKDA verify stays off (the
    eager KDA chain runs) and it *never* falls back to the CCE library.
    """
    from sglang.srt.hardware_backend.npu.attention import mega_kda_cce

    backend = mega_kda_cce.megakda_backend()
    if mega_kda_cce.megakda_cce_enabled():
        op, reason = mega_kda_cce._load_op()
        if op is not None:
            return mega_kda_cce
        if backend == "obj":
            logger.error(
                "MegaKDA megakda_fp8_v8 object backend is selected but unavailable (%s). "
                "MegaKDA verify stays off; the old CCE library is NOT used.",
                reason,
            )
            return None
        logger.info("MegaKDA CCE kernel unavailable (%s).", reason)
    # The DSL kernel reads FRACTAL_NZ projection weights and this module now
    # builds ND ones, so serving it would mean resurrecting a permanent HBM
    # copy of every projection. Leave the verify path off instead.
    if backend == "cce" and _load_mega_module() is not None:
        logger.warning(
            "MegaKDA verify is disabled: only the CANNBot-DSL kernel is "
            "available here, but it needs FRACTAL_NZ weights and this build "
            "feeds ND. Install libmega_kda_cce.so to enable it; the eager KDA "
            "path is used meanwhile."
        )
    return None


@dataclasses.dataclass
class MegaKDAWeights:
    """TP-local weights in the layouts consumed by mega_recurrent_kda."""

    n_heads: int  # N (6 / 12 / 24 for TP16 / 8 / 4)
    # Cube-pipe projections: ND as stored, or FRACTAL_NZ when asked for. All
    # four must agree; the kernel reads the format off qkv_weight.
    qkv_weight: torch.Tensor  # BF16 [3P, H], rows Q|K|V
    decay_a_weight: torch.Tensor  # BF16 [D, H]
    decay_b_weight: torch.Tensor  # BF16 [P, D]
    beta_weight: torch.Tensor  # BF16 [N, H]
    gate_weight: Optional[torch.Tensor]  # DSL W_z slot; None (never read)
    gate_a: torch.Tensor  # BF16 [D,H], original two-level projection
    gate_b: torch.Tensor  # BF16 [P,D]
    norm_weight: torch.Tensor  # FP32/BF16 [D]
    output_weight: torch.Tensor  # BF16 ND [H, P]
    conv1d_weight: torch.Tensor  # BF16/FP32, the module's own [3P, 1, K]
    a_log: torch.Tensor  # FP32/BF16 [N] or [1, 1, N, 1]
    dt_bias: torch.Tensor  # FP32/BF16 [N*D]
    rms_norm_eps: float
    # None when the bundle holds every head the layer has, so the weights are
    # already the active range. Set for a layer split into several groups: the
    # kernel then takes the full projections and offsets into them.
    head_start: Optional[int] = None
    head_end: Optional[int] = None
    # MXFP8: the e8m0 block scales that go with the float8 projections above.
    # Set together with an F8_E4M3 qkv_weight and None on a BF16 checkpoint --
    # the kernel picks its variant off the qkv weight dtype, so a bundle may
    # carry either set but never a mix. Shapes are the checkpoint's own
    # [rows, in // 32] (or [rows, in // 64, 2]); the kernel accepts both.
    qkv_scale: Optional[torch.Tensor] = None  # [3P, H // 32]
    decay_a_scale: Optional[torch.Tensor] = None  # [D, H // 32]
    beta_scale: Optional[torch.Tensor] = None  # [N, H // 32]
    output_scale: Optional[torch.Tensor] = None  # [H, P // 32]
    gate_a_scale: Optional[torch.Tensor] = None  # [D, H // 32]


# MXFP8 group size the checkpoint quantizes the projections in.
_MXFP8_BLOCK_SIZE = 32


def _linear_weight_bf16(module) -> torch.Tensor:
    """Return a module's weight as BF16 ``[out, in]``.

    Unquantized modules already store ``[out, in]`` BF16. ModelSlim MXFP8
    modules store a transposed ``[in, out]`` float8_e4m3fn payload plus an
    e8m0 block scale (``weight_scale_inv``, shape ``[in // 64, out, 2]``);
    decode that back to the exact per-element value the MXFP8 matmul uses.
    The fused kernel consumes plain BF16 weights, so this is the only way to
    keep the feature enabled on a quantized checkpoint.
    """
    weight = module.weight.detach()
    if weight.dtype == torch.bfloat16:
        return weight
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"unsupported linear weight dtype {weight.dtype} "
            "(expected BF16 or float8_e4m3fn)"
        )
    scale = getattr(module, "weight_scale_inv", None)
    if scale is None:
        raise ValueError("MXFP8 weight is missing weight_scale_inv")
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _dequant_e4m3fn_to_float32,
    )

    # ``weight`` is [in, out]; decode the e4m3 payload without a dtype cast
    # (aclnnInplaceCopy rejects fp8 -> fp32 on Ascend 950). The stored weight
    # is a transposed view, so materialize the logical [in, out] order first.
    payload = _dequant_e4m3fn_to_float32(weight.contiguous())
    in_dim, out_dim = payload.shape
    # e8m0 block scale: one byte per 32 inputs, packed as two bytes per
    # 64-input block. value = 2 ** (byte - 127).
    scale_bytes = scale.detach()
    if scale_bytes.dtype != torch.uint8:
        scale_bytes = scale_bytes.view(torch.uint8)
    exponent = scale_bytes.to(torch.float32) - 127.0
    block_scale = torch.pow(
        torch.tensor(2.0, dtype=torch.float32, device=exponent.device), exponent
    )
    # [blocks, out, 2] -> [blocks, 2, out] -> [(block, pair), out], i.e. one
    # row per 32-input block in ascending K order.
    block_scale = block_scale.permute(0, 2, 1).reshape(-1, out_dim)
    block_scale = block_scale.repeat_interleave(_MXFP8_BLOCK_SIZE, dim=0)[:in_dim]
    return (payload * block_scale).t().to(torch.bfloat16).contiguous()


def _linear_is_mxfp8(module) -> bool:
    """Whether a linear layer holds a ModelSlim MXFP8 payload."""
    return getattr(module, "weight", None) is not None and (
        module.weight.dtype == torch.float8_e4m3fn
    )


def _linear_weight_any(module) -> torch.Tensor:
    """A projection weight in the [out, in] layout the kernel reads.

    The kernel takes the cube-pipe projections either as BF16 or as a float8
    payload with its e8m0 scales, so a quantized checkpoint is handed over as
    stored: dequantizing would give back neither the memory nor the MXFP8
    variant's speed.

    One fixup is still needed. ``NPUMXFP8LinearMethod.process_weights_after_loading``
    leaves an MXFP8 payload transposed to ``[in, out]``, because
    ``npu_quant_matmul`` scans the reduction dim per output row and the strided
    view gives that scan stride-1 access. The fused kernel walks ``[out, in]``
    instead, so the view is materialized here. This happens once, inside the
    bundle builder, which runs during the first captured verify step -- after
    the layout step, since a post-load hook runs too early to see its result.
    """
    weight = module.weight.detach()
    if weight.dtype != torch.float8_e4m3fn:
        return _linear_weight_bf16(module)
    if weight.dim() == 2 and tuple(weight.stride()) == (1, weight.shape[0]):
        # [in, out] transpose view -> materialize the [out, in] the kernel walks.
        return weight.transpose(0, 1).contiguous()
    return weight


def _linear_scale(module) -> Optional[torch.Tensor]:
    """The e8m0 block scale of an MXFP8 linear, or None for a BF16 one.

    ModelSlim registers the exact checkpoint tensor as ``weight_scale``, then
    folds it into ``weight_scale_inv`` during ``process_weights_after_loading``:
    the [out, in // 32] bytes are paired into [out, in // 64, 2] and transposed
    to a [in // 64, out, 2] view, matching the transposed weight.

    The kernel wants one byte per 32 inputs in an [out, in // 32] ND row or its
    [out, in // 64, 2] pairing -- either way contiguous and with the output
    dimension leading. So the folded layout is undone here, and a tensor that is
    already in the checkpoint's own layout is passed straight through. Fixing
    this up is a real copy of the scale, which is one byte per 32 weights and
    therefore negligible next to the payload.
    """
    for name in ("weight_scale_inv", "weight_scale"):
        scale = getattr(module, name, None)
        if scale is None:
            continue
        scale = scale.detach()
        if scale.dim() == 3 and not scale.is_contiguous():
            # [in // 64, out, 2] transpose view -> [out, in // 64, 2].
            scale = scale.transpose(0, 1).contiguous()
        elif scale.dim() == 3:
            scale = scale.contiguous()
        return scale
    return None


def _second_level_weight(module) -> torch.Tensor:
    """A b-projection (``f_b_proj`` / ``g_b_proj``) as BF16 ``[out, in]``.

    The kernel runs the two second-level projections in BF16 with no scales.
    An unquantized module already stores ``[out, in]`` BF16; a ModelSlim MXFP8
    one keeps a transposed ``[in, out]`` float8 payload after
    ``process_weights_after_loading``, so decode it back to the BF16 values
    its MXFP8 matmul uses.
    """
    weight = module.weight.detach()
    if weight.dtype == torch.bfloat16:
        return weight
    return _linear_weight_bf16(module)


def _split_fg_b_weight(module, projection_size: int, head_dim: int):
    """Recover (Wfb [P, D], Wgb [P, D]) from ``fused_fg_b_proj``.

    The batched linear may pack the two per-branch weights either as
    ``[2, P, D]`` or as ``[2P, D]`` rows; both are asserted at runtime because
    the packing is only observable on a live module.
    """
    weight = module.weight.detach()
    if weight.dim() == 3 and weight.shape[0] == 2:
        return weight[0], weight[1]
    if weight.dim() == 2 and weight.shape[0] == 2 * projection_size:
        return weight[:projection_size], weight[projection_size:]
    raise ValueError(
        f"unexpected fused_fg_b_proj weight shape {tuple(weight.shape)}"
    )


def _kernel_head_cap() -> int:
    """Largest head count one kernel launch accepts (owned by the CCE binding)."""
    from sglang.srt.hardware_backend.npu.attention import mega_kda_cce

    return int(mega_kda_cce._MEGAKDA_MAX_HEADS)


def _head_group_size(local_num_heads: int) -> int:
    """Head group to hand the kernel; one group unless the kernel caps it.

    DP attention on one node keeps all 96 heads per rank and the v5.4 kernel
    accepts N up to 96, so a whole layer runs as a single group: one launch, no
    repeated hidden/decay_a reads, no partial-output accumulation, and the
    ReplaySSM ring is passed as a zero-copy strided view. Only a head count the
    kernel cannot take in one go is still split.
    """
    cap = _kernel_head_cap()
    if local_num_heads <= cap:
        return local_num_heads
    for group in (96, 48, 24, 12, 6):
        if group <= cap and local_num_heads % group == 0:
            return group
    raise ValueError(
        f"local_num_heads={local_num_heads} cannot be tiled into groups <= {cap}"
    )



def prepare_megakda_layer_weights(modules) -> int:
    """Bring every KDA layer's weights into the form the kernel reads, in place.

    Called from the model's post-load hook with the KDA attention modules, which
    is the one point where the weights are final and no decode graph exists yet.
    Doing the repacks here means both that they are a load-time cost and that the
    bundle builder, which runs inside the first captured verify forward, does
    not allocate anything.

    Only one thing is fixed up today: with ``SGLANG_NPU_MEGAKDA_WEIGHT_NZ=1``
    the cube-pipe projections are packed to FRACTAL_NZ. Everything else the
    kernel reads as stored, including the FP32 conv taps the eager Conv1D uses
    and the MXFP8 payload's orientation, which is restored where the bundle is
    built because this hook runs before the quantized linear's own
    ``process_weights_after_loading``.

    Returns how many tensors were touched.
    """
    converted = 0
    if not _weight_nz_enabled():
        return converted
    from sglang.srt.environ import envs

    for module in modules:
        if (
            getattr(module, "kda_layout", None) is not None
            and envs.SGLANG_NPU_MEGAKDA_TP_FUSION.get()
        ):
            # Mode B builds its bundle after ModelSlim transposes the projections.
            continue
        for attr in ("qkv_proj", "fused_qkvbfg_a_proj", "fused_bfg_a_proj"):
            linear = getattr(module, attr, None)
            weight = getattr(linear, "weight", None) if linear is not None else None
            if weight is None:
                continue
            packed = _convert_projection_nz_(weight.data)
            if packed is not weight.data:
                linear.weight.data = packed
                converted += 1
        # fused_fg_b_proj holds decay_b and gate_b as one batched weight.
        fg = getattr(module, "fused_fg_b_proj", None)
        if fg is not None and getattr(fg, "weight", None) is not None:
            packed = _convert_projection_nz_(fg.weight.data)
            if packed is not fg.weight.data:
                fg.weight.data = packed
                converted += 1
        for attr in ("f_b_proj", "g_b_proj"):
            linear = getattr(module, attr, None)
            weight = getattr(linear, "weight", None) if linear is not None else None
            if weight is not None:
                packed = _convert_projection_nz_(weight.data)
                if packed is not weight.data:
                    linear.weight.data = packed
                    converted += 1
    return converted


def _build_weights(
    model_layer, *, require_mxfp8=False
) -> list[MegaKDAWeights] | None:
    """Extract and convert one layer's TP-local weights (may return None)."""
    n = int(model_layer.local_num_heads)
    d = int(model_layer.head_dim)
    p = n * d
    h = int(model_layer.hidden_size)

    # The projections are handed over as stored: BF16 on an unquantized
    # checkpoint, float8 with its own scales on an MXFP8 one. Slicing a fused
    # MXFP8 weight is still just a row view, and the scales are sliced the same
    # way so the two stay aligned. The b-projections are the exception: the
    # kernel takes them in BF16 only, so an MXFP8 one is dequantized.
    projections = [model_layer.o_proj]
    if hasattr(model_layer, "qkv_proj"):
        projections.append(model_layer.qkv_proj)
        if model_layer.fuse_bfg:
            projections.append(model_layer.fused_bfg_a_proj)
        else:
            projections.extend(
                [model_layer.b_proj, model_layer.f_a_proj, model_layer.g_a_proj]
            )
    elif model_layer.do_fuse_qkvbfg:
        projections.append(model_layer.fused_qkvbfg_a_proj)
    else:
        return None
    # Mixed cube projections share the BF16 kernel. Decode FP8 weights once.
    use_fp8 = all(_linear_is_mxfp8(proj) for proj in projections)
    if require_mxfp8 and not use_fp8:
        raise ValueError(
            f"MegaKDA Mode B requires MXFP8 QKV, beta, decay A, gate A and O "
            f"projections on layer {model_layer.layer_idx}"
        )
    read_weight = _linear_weight_any if use_fp8 else _linear_weight_bf16

    def read_scale(proj):
        return _linear_scale(proj) if use_fp8 else None

    if hasattr(model_layer, "qkv_proj"):
        wqkv = read_weight(model_layer.qkv_proj)  # [3P, H], rows Q|K|V
        qkv_scale = read_scale(model_layer.qkv_proj)
        if model_layer.fuse_bfg:
            bfg_mod = model_layer.fused_bfg_a_proj
            wbfg = read_weight(bfg_mod)  # [N+2D, H]
            bfg_scale = read_scale(bfg_mod)
            beta, decay_a, gate_a = wbfg[:n], wbfg[n : n + d], wbfg[n + d :]
            if bfg_scale is None:
                beta_scale = decay_a_scale = gate_a_scale = None
            else:
                beta_scale = bfg_scale[:n]
                decay_a_scale = bfg_scale[n : n + d]
                gate_a_scale = bfg_scale[n + d :]
            decay_b, gate_b = _split_fg_b_weight(
                model_layer.fused_fg_b_proj, p, d
            )
        else:
            # The MXFP8 layout does not fuse the two-level projections, so each
            # one carries its own payload and scale.
            beta = read_weight(model_layer.b_proj)  # [N, H]
            decay_a = read_weight(model_layer.f_a_proj)  # [D, H]
            decay_b = _second_level_weight(model_layer.f_b_proj)  # [P, D]
            gate_a = read_weight(model_layer.g_a_proj)  # [D, H]
            gate_b = _second_level_weight(model_layer.g_b_proj)  # [P, D]
            beta_scale = read_scale(model_layer.b_proj)
            decay_a_scale = read_scale(model_layer.f_a_proj)
            gate_a_scale = read_scale(model_layer.g_a_proj)
    elif model_layer.do_fuse_qkvbfg:
        fused_mod = model_layer.fused_qkvbfg_a_proj
        fused = read_weight(fused_mod)
        fused_scale = read_scale(fused_mod)
        # Rows: [Q|K|V (3P) | beta (N) | f_a (D) | g_a (D)] per rank.
        wqkv = fused[: 3 * p]
        beta = fused[3 * p : 3 * p + n]
        decay_a = fused[3 * p + n : 3 * p + n + d]
        gate_a = fused[3 * p + n + d : 3 * p + n + 2 * d]
        if fused_scale is None:
            qkv_scale = beta_scale = decay_a_scale = gate_a_scale = None
        else:
            qkv_scale = fused_scale[: 3 * p]
            beta_scale = fused_scale[3 * p : 3 * p + n]
            decay_a_scale = fused_scale[3 * p + n : 3 * p + n + d]
            gate_a_scale = fused_scale[3 * p + n + d : 3 * p + n + 2 * d]
        decay_b, gate_b = _split_fg_b_weight(model_layer.fused_fg_b_proj, p, d)
    else:
        return None

    # The four cube-pipe projections share one dtype: the kernel picks its BF16
    # or MXFP8 variant from the qkv weight and requires the rest to match.
    cube_dtype = wqkv.dtype
    for name, weight, shape in (
        ("qkv", wqkv, (3 * p, h)),
        ("beta", beta, (n, h)),
        ("decay_a", decay_a, (d, h)),
        ("decay_b", decay_b, (p, d)),
        ("gate_a", gate_a, (d, h)),
        ("gate_b", gate_b, (p, d)),
    ):
        if tuple(weight.shape) != shape:
            raise ValueError(
                f"MegaKDA {name} weight shape {tuple(weight.shape)} != {shape}"
            )
        expected = cube_dtype if name in ("qkv", "beta", "decay_a", "gate_a") else torch.bfloat16
        if weight.dtype != expected:
            raise ValueError(
                f"MegaKDA {name} weight dtype {weight.dtype} is not {expected}"
            )

    if cube_dtype == torch.float8_e4m3fn:
        # The MXFP8 variant needs all four scales; the second-level projections
        # (decay_b / gate_b) stay BF16 and are unscaled.
        missing = [
            name
            for name, sc in (
                ("qkv", qkv_scale),
                ("decay_a", decay_a_scale),
                ("gate_a", gate_a_scale),
                ("beta", beta_scale),
                ("output", _linear_scale(model_layer.o_proj)),
            )
            if sc is None
        ]
        if missing:
            raise ValueError(
                f"MegaKDA MXFP8 weights are missing scales for {missing}"
            )
    else:
        qkv_scale = beta_scale = decay_a_scale = gate_a_scale = None

    # Every operand below is the module's own storage: the CCE kernel builds
    # the layouts it needs on the fly (ND2NZ for the projections in MTE2, a
    # vdintlv de-interleave for the conv taps), so nothing is repacked here.
    # The dtypes the checkpoint ships (BF16 projections, FP32 A_log/dt_bias,
    # BF16 o_norm) are all accepted directly.
    a_log = model_layer.attn.A_log.detach()  # [1, 1, N, 1], FP32
    dt_bias = model_layer.attn.dt_bias.detach()  # FP32 [N*D]
    norm_weight = model_layer.o_norm.weight.detach()  # BF16 [D]
    if norm_weight.numel() != d:
        raise ValueError("MegaKDA o_norm weight must be per-channel [D]")
    output_weight = read_weight(model_layer.o_proj)  # [H, P]
    output_scale = _linear_scale(model_layer.o_proj) if cube_dtype == torch.float8_e4m3fn else None
    if tuple(output_weight.shape) != (h, p):
        raise ValueError(
            f"MegaKDA output projection shape {tuple(output_weight.shape)} != {(h, p)}"
        )
    # The module builds this in FP32 for the eager Conv1D; the kernel takes the
    # taps in BF16 or FP32 and de-interleaves either in UB, so it is handed over
    # as stored and keeps the full FP32 mantissa.
    conv1d_weight = model_layer.qkv_conv1d.weight.detach()  # [3P, 1, K]

    # Mode B builds bundles before memory profiling. Pack the final logical
    # projections together, including the separate beta and output weights.
    # Other paths can build during capture and must not allocate here.
    nz = _weight_nz_enabled()
    if require_mxfp8 and nz:
        wqkv, beta, decay_a, gate_a, output_weight = map(
            _convert_projection_nz_, (wqkv, beta, decay_a, gate_a, output_weight)
        )
    if nz and not _projection_in_nz(wqkv):
        raise ValueError(
            "MegaKDA NZ was requested but the projections are still ND; "
            "prepare_megakda_layer_weights should have packed them from the "
            "post-load hook"
        )

    group = _head_group_size(n)
    bundles = []
    for head0 in range(0, n, group):
        head1 = head0 + group
        # A single group is the whole layer, so the weights already are the
        # active range and neither a gather nor a head range is needed. A split
        # layer hands the kernel the full projections plus the range it owns.
        split = group < n
        if split and nz and head0 % 16 != 0:
            # FRACTAL_NZ beta slices on 16-head boundaries only; ND offsets
            # freely. Splitting on a non-multiple would silently read the wrong
            # rows, so decline the whole path instead.
            raise ValueError(
                f"MegaKDA NZ head group start {head0} is not a multiple of 16"
            )
        bundles.append(
            MegaKDAWeights(
                n_heads=group,
                qkv_weight=wqkv,
                decay_a_weight=decay_a,
                decay_b_weight=decay_b,
                beta_weight=beta,
                gate_weight=None,
                gate_a=gate_a,
                gate_b=gate_b,
                norm_weight=norm_weight,
                output_weight=output_weight,
                conv1d_weight=conv1d_weight,
                a_log=a_log,
                dt_bias=dt_bias,
                rms_norm_eps=float(getattr(model_layer.o_norm, "eps", 1e-5)),
                head_start=head0 if split else None,
                head_end=head1 if split else None,
                qkv_scale=qkv_scale,
                decay_a_scale=decay_a_scale,
                beta_scale=beta_scale,
                output_scale=output_scale,
                gate_a_scale=gate_a_scale,
            )
        )
    return bundles


def prepare_megakda_weights(model_layer) -> Optional[list[MegaKDAWeights]]:
    """Build (once) and stash the weight bundles on the attention layer.

    The bundles hold the weights as stored -- BF16, or float8 with its scales on
    an MXFP8 checkpoint -- so they alias the model's own parameters. Reloading
    weights after the first preparation requires a restart while MegaKDA verify
    is on.
    """
    try:
        bundles = _build_weights(model_layer)
    except Exception as error:  # noqa: BLE001 - fall back loudly, not fatally
        logger.warning(
            "MegaKDA verify weights unavailable on layer %s: %s",
            model_layer.layer_idx,
            error,
        )
        bundles = None
    model_layer.attn._megakda_weights = bundles
    return bundles


def active_megakda_backend():
    """The linear-attention backend that owns the MegaKDA launch hooks."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    return getattr(backend, "linear_attn_backend", backend)


def active_replayssm_hooks():
    """The object carrying the ReplaySSM commit hooks, or None.

    update_mamba_state_after_mtp_verify -- which publishes the previous
    round's accept count -- lives on the hybrid wrapper, while the launch and
    state_layer_cache live on the inner linear backend. Look at the wrapper
    first and fall back to the inner backend for the non-hybrid case.
    """
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if hasattr(backend, "megakda_pending_accept"):
        return backend
    inner = getattr(backend, "linear_attn_backend", None)
    if hasattr(inner, "megakda_pending_accept"):
        return inner
    return None


def validate_kda_scale(scale, rows: int, columns: int):
    """MXFP8 scales must cover only the local projection, without tile padding."""
    if (
        columns % 32
        or scale is None
        or scale.element_size() != 1
        or not scale.is_contiguous()
        or not (
            tuple(scale.shape) == (rows, columns // 32)
            or (columns % 64 == 0 and tuple(scale.shape) == (rows, columns // 64, 2))
        )
    ):
        raise ValueError(
            f"Invalid KDA MXFP8 scale layout for logical [{rows}, {columns}]"
        )


def _validate_kda_projection(linear, rows, columns):
    quantized = _linear_is_mxfp8(linear)
    weight = _linear_weight_any(linear) if quantized else linear.weight
    if weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"Unsupported KDA projection dtype {weight.dtype}")
    if tuple(weight.shape) != (rows, columns):
        raise ValueError(
            f"Invalid KDA weight layout {tuple(weight.shape)}, expected {(rows, columns)}"
        )
    if quantized:
        validate_kda_scale(_linear_scale(linear), rows, columns)


def kda_tp_cce_shape(batch_size, width, local_heads, token_rows):
    """The CCE launch sees all physical requests, including the zero-length tail."""
    return (
        local_heads == 12
        and _kernel_head_cap() >= local_heads
        and width in (4, 6, 8)
        and 0 < batch_size <= 256
        and batch_size % 8 == 0
        and token_rows == batch_size * width
    )


def _kda_modules(model):
    return [m for m in model.modules() if getattr(m, "kda_layout", None) is not None]


def prepare_kda_tp_weights(model, width, *, fused=False):
    """Materialize mixed-dtype CCE projections before profiling free KV memory."""
    from sglang.srt.hardware_backend.npu.attention import mega_kda_cce

    modules = _kda_modules(model)
    if not modules:
        raise ValueError("No target KDA layers found")
    first = modules[0]
    n, d, h = first.local_num_heads, first.head_dim, first.hidden_size
    native = (
        _megakda_enabled()
        and (n == 12 if fused else kda_tp_cce_shape(8, width, n, 8 * width))
        and h == 7168
        and d == 128
        and mega_kda_cce.megakda_backend() == "cce"
        and mega_kda_cce.megakda_cce_enabled()
        and mega_kda_cce._load_op()[0] is not None
    )
    for module in modules:
        module.attn._megakda_weights = None
        if native and module.attn.lower_bound is not None:
            bundles = _build_weights(module, require_mxfp8=fused)
            if not bundles or len(bundles) != 1 or bundles[0].n_heads != n:
                raise ValueError("KDA TP lazy CCE requires one local head bundle")
            module.attn._megakda_weights = bundles
            if fused:
                module._derived_weight_cache_error = (
                    "MegaKDA Mode B caches derived projections across NPU graph replays. "
                    "Restart the server to load new weights."
                )
        module.attn._megakda_prepared = True
    return modules


def prepare_kda_tp_modules(model, pool, width):
    """Check final post-quantization weights and real pool strides before capture."""
    modules = _kda_modules(model)
    cache = pool.mamba_cache
    num_slots = pool.kda_owner_capacity * 8 + 1
    if not modules or len(modules) != cache.temporal.shape[0]:
        raise ValueError("GLM target KDA layer count does not match the pool")
    first = modules[0]
    n, d, h = first.local_num_heads, first.head_dim, first.hidden_size
    p = n * d
    if (
        tuple(cache.temporal.shape[1:]) != (num_slots, n, d, d)
        or tuple(cache.conv[0].shape) != (len(modules), num_slots, width + 2, 3 * p)
        or not cache.temporal.is_contiguous()
        or not cache.conv[0].is_contiguous()
        or cache.temporal.dtype not in _STATE_DTYPES
        or cache.conv[0].dtype != torch.bfloat16
        or first.conv_size != 4
    ):
        raise ValueError("GLM KDA TP requires local [V,K] state and a T+2 Conv4 window")
    if width > 1:
        ring = _replayssm_ring(cache)
        if (
            ring is None
            or pool.megakda_lazy_pending is None
            or pool.megakda_lazy_pending.numel() < num_slots + 1
            or pool.replayssm_request_ring
        ):
            raise ValueError("KDA TP verify requires lazy, state-indexed ReplaySSM")
        length = ring[0].shape[-2]
        for i, tensor in enumerate(ring):
            shape = (len(modules), num_slots, n, length)
            if i != 3:
                shape = (*shape, d)
            dtype = torch.bfloat16 if i < 2 else torch.float32
            if (
                length < width
                or tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Incompatible KDA TP ReplaySSM ring {i}")
    for module in modules:
        if module.o_proj.reduce_results or module.o_proj.use_decode_attn_tp:
            raise ValueError("GLM KDA TP output projection must be a local partial")
        _validate_kda_projection(module.o_proj, h, p)
        if module.do_fuse_qkvbfg:
            _validate_kda_projection(module.fused_qkvbfg_a_proj, 3 * p + n + 2 * d, h)
        else:
            _validate_kda_projection(module.qkv_proj, 3 * p, h)
            if module.fuse_bfg:
                _validate_kda_projection(module.fused_bfg_a_proj, n + 2 * d, h)
            else:
                _validate_kda_projection(module.b_proj, n, h)
                for a, b in (
                    (module.f_a_proj, module.f_b_proj),
                    (module.g_a_proj, module.g_b_proj),
                ):
                    _validate_kda_projection(a, d, h)
                    _validate_kda_projection(b, p, d)
        if (
            tuple(module.qkv_conv1d.weight.shape) != (3 * p, 1, 4)
            or tuple(module.A_log.shape) != (1, 1, n, 1)
            or tuple(module.dt_bias.shape) != (p,)
            or tuple(module.o_norm.weight.shape) != (d,)
            or (
                (module.do_fuse_qkvbfg or module.fuse_bfg)
                and tuple(module.fused_fg_b_proj.weight.shape) != (2, p, d)
            )
        ):
            raise ValueError(
                f"Incompatible GLM KDA layer {module.layer_idx} head layout"
            )
        if not getattr(module.attn, "_megakda_prepared", False):
            raise RuntimeError(
                "KDA weights must be finalized before sizing the KV pool"
            )
    native = sum(bool(module.attn._megakda_weights) for module in modules)
    logger.info(
        "GLM KDA TP layers=%d heads=%d width=%d owner_capacity=%d CCE layers=%d",
        len(modules),
        n,
        width,
        pool.kda_owner_capacity,
        native,
    )


def megakda_verify_eligible(model_layer, forward_batch, hidden_states) -> bool:
    if not _megakda_enabled() or hidden_states.device.type != "npu":
        return False
    if not forward_batch.forward_mode.is_target_verify() or forward_batch.spec_info is None:
        return False
    from sglang.srt.runtime_context import get_forward, get_lora

    if get_lora().enable_lora or get_lora().lora_paths or get_forward().sp_active:
        return False
    if model_layer.o_proj.reduce_results or model_layer.o_proj.use_decode_attn_tp:
        return False
    local_heads = int(model_layer.local_num_heads)
    if (model_layer.head_dim != 128 or model_layer.conv_size != 4
            or model_layer.hidden_size != 7168 or model_layer.num_heads != 96
            or local_heads % 6 != 0 or local_heads > 96
            or model_layer.attn.lower_bound is None
            or hidden_states.dtype != torch.bfloat16):
        return False
    batch_size = int(forward_batch.batch_size)
    rows = getattr(forward_batch, "kda_rows", None)
    if rows is not None and (
        not kda_tp_cce_shape(
            batch_size, rows.width, local_heads, hidden_states.shape[0]
        )
        or rows.query_start_loc.numel() != batch_size + 1
        or not getattr(model_layer.attn, "_megakda_weights", None)
    ):
        return False
    if not 1 <= batch_size <= 256:
        return False
    # The kernel validates model_batch against tp = 96 // N; pad to the same
    # alignment here so an eligible step can never fail inside the kernel.
    group = _head_group_size(local_heads)
    tp = 96 // group
    align = max(8, tp)
    padded_batch = (batch_size + align - 1) // align * align
    if padded_batch % tp != 0 or padded_batch > 32 * tp:
        return False
    backend = active_megakda_backend()
    if not hasattr(backend, "forward_megakda_verify"):
        return False
    if getattr(backend.forward_metadata, "retrieve_next_sibling", None) is not None:
        # The recurrence processes a linear candidate chain, not a branch tree.
        return False
    module = _load_mega_backend()
    if module is None or not module.supports_verify_tokens(
        int(forward_batch.spec_info.draft_token_num)
    ):
        return False
    if not getattr(model_layer.attn, "_megakda_prepared", False):
        model_layer.attn._megakda_prepared = True
        prepare_megakda_weights(model_layer)
    return getattr(model_layer.attn, "_megakda_weights", None) is not None


def _verify_scratch(
    layer,
    padded_batch,
    seq_len,
    steps,
    conv_len,
    hidden_size,
    n_full,
    d,
    dtype,
    device,
    replayssm=False,
    state_dtype=torch.float32,
):
    """Per-(padded_batch, seq_len) fixed buffers reused across forwards.

    Allocating/zeroing the multi-megabyte state pools on every layer forward
    dominated the MegaKDA input-assembly cost.  The buffers are keyed by the
    graph's static shape so capture and replay keep stable addresses; only the
    live rows are rewritten each forward, padded rows stay inert.
    """
    cache = getattr(layer, "_megakda_verify_scratch", None)
    if cache is None:
        cache = {}
        layer._megakda_verify_scratch = cache
    key = (
        padded_batch,
        seq_len,
        steps,
        conv_len,
        str(device),
        bool(replayssm),
        str(state_dtype),
    )
    buf = cache.get(key)
    if buf is None:
        buf = {
            "mega_hidden": torch.zeros(
                (padded_batch, seq_len, hidden_size), dtype=dtype, device=device
            ),
            # `output_sum` is accumulated only when a layer is split into
            # several head groups; a single group writes its output straight
            # into `mega_hidden`. It is created on first use (see the forward)
            # so the common path does not reserve a per-layer fp32 copy of the
            # hidden state that nothing ever reads.
            # No gathered conv/ssm staging buffers: the kernel addresses the
            # real pools directly, so the [B, L_conv, 3P] conv copy and the
            # [B, S, N, D, D] snapshot copy (the largest buffer in the forward)
            # are gone.
            "batch_rows": torch.arange(
                padded_batch, dtype=torch.long, device=device
            ),
            "conv_indices": torch.zeros(
                padded_batch, dtype=torch.int32, device=device
            ),
            # One slot per request in both modes: ReplaySSM replays from the
            # ring, and Snapshot-All hands the 5D `intermediate_ssm` block over
            # for the kernel to walk step by step. v5.7 therefore wants [B], not
            # the old [B*S] step-major table.
            "ssm_indices": torch.zeros(
                padded_batch,
                dtype=torch.int32,
                device=device,
            ),
            # Previous round's accept count, one per request, for the kernel to
            # replay. Only ReplaySSM reads it.
            "pending_accepted": torch.zeros(
                padded_batch, dtype=torch.int32, device=device
            ),
            "seq_lens": torch.full(
                (padded_batch,), seq_len, dtype=torch.int32, device=device
            ),
            # Snapshot-All hands the kernel the whole pool row, so the window
            # the kernel walks is the one the pool already holds: a count of 1
            # keeps it reading from the front of that row. (Feeding a full-S
            # count here faults on device -- the row is not a right-aligned
            # S-wide window in this path.)
            "accepted": torch.ones(
                padded_batch, dtype=torch.int32, device=device
            ),
            "groups": {},
        }
        cache[key] = buf
    return buf


def _verify_group_scratch(
    scratch,
    n,
    head0,
    head1,
    p,
    p_full,
    padded_batch,
    seq_len,
    conv_len,
    d,
    conv_dtype,
    state_dtype,
    device,
    *,
    need_state_pool: bool,
    need_conv_pool: bool,
):
    """Per-head-group pools and column maps, allocated once per shape.

    ``state_pool`` is only read on the ReplaySSM path -- Snapshot-All hands the
    kernel the real ``intermediate_ssm`` block instead -- and the private conv
    pools are only built when a layer is split into several head groups. Both
    are therefore created on demand: a default deployment (Snapshot-All, one
    group spanning every head) would otherwise reserve ~150 MB per layer that
    no op ever touches, and that cost is paid again by every KDA layer.
    """
    key = (n, head0)
    g = scratch["groups"].get(key)
    if g is None:
        g = {
            "conv_cols": torch.cat(
                [
                    torch.arange(
                        proj * p_full + head0 * d,
                        proj * p_full + head1 * d,
                        device=device,
                    )
                    for proj in range(3)
                ]
            ),
        }
        scratch["groups"][key] = g
    if need_state_pool and "state_pool" not in g:
        g["state_pool"] = torch.zeros(
            (padded_batch * seq_len, n, d, d),
            dtype=state_dtype,
            device=device,
        )
    if need_conv_pool and "conv_pool" not in g:
        g["conv_pool"] = torch.zeros(
            (padded_batch + 1, conv_len, 3 * p),
            dtype=conv_dtype,
            device=device,
        )
        g["conv_src"] = torch.empty(
            (padded_batch, conv_len, 3 * p),
            dtype=conv_dtype,
            device=device,
        )
    return g


def _launch_mega(launch, *, hidden_states, qkv_projection_weight,
                   decay_projection_a_weight, decay_projection_b_weight,
                   beta_projection_weight, output_norm_weight,
                   output_projection_weight, conv1d_weight, conv_state,
                   recurrent_state, conv_state_indices, ssm_state_indices,
                   conv_num_accepted_tokens, num_accepted_tokens, A_log,
                   dt_bias, scale, lower_bound, rms_norm_eps, output_gate,
                   ring=None, pad_slot_id=None, initial_state_source=None,
                   initial_state_indices=None, head_start=None, head_end=None,
                   output_gate_a_weight=None, output_gate_b_weight=None,
                   query_start_loc=None, seq_len=None, qkv_projection_weight_scale=None,
                   decay_projection_a_weight_scale=None,
                   beta_projection_weight_scale=None,
                   output_projection_weight_scale=None,
                   output_gate_a_weight_scale=None):
    """Call the kernel through whichever binding is active.

    Both bindings take the same 17 tensors positionally plus a keyword tail.
    The CCE binding has no W_z argument at all: it skips that GEMM whenever an
    external ``output_gate`` is supplied, so the slot is dropped from the call.

    ``ring`` is the ``(rawv, rawk, g, beta)`` tuple for ReplaySSM, or None for
    Snapshot-All and for the CANNBot-DSL kernel, neither of which take those
    arguments.

    ``initial_state_source`` / ``initial_state_indices`` / ``pad_slot_id`` are
    v5.7 CCE-only additions (dual-pool zero-copy). The CANNBot-DSL kernel has no
    equivalent, so those are simply not forwarded on that branch.

    ``head_start`` / ``head_end`` (v5.8 CCE-only) let a split layer pass the
    full projections and have the kernel index the head range itself instead of
    gathering a per-group copy.

    ``output_gate_a_weight`` / ``output_gate_b_weight`` (v5.9 CCE-only) let the
    kernel project GLM's two-level gate itself, which removes the two GEMMs that
    otherwise run ahead of the launch.

    ``query_start_loc`` (v5.9 CCE-only) tells the kernel where each request's
    rows start, which is how it decides a padded row is empty
    (``eff_s == 0``) and skips it before reading its pool slot. That is what
    lets the caller hand over raw, undeclared index tables instead of making
    them dense with Fill/Select/Clamp ops first.

    The ``*_scale`` arguments (v6.0 CCE-only) select the MXFP8 variant; see
    ``run_megakda_cce``. They are only forwarded on the CCE branch, since the
    DSL binding has no MXFP8 kernel.
    """
    if getattr(launch, "__module__", "").endswith("mega_kda_cce"):
        return launch(
            hidden_states=hidden_states,
            qkv_projection_weight=qkv_projection_weight,
            decay_projection_a_weight=decay_projection_a_weight,
            decay_projection_b_weight=decay_projection_b_weight,
            beta_projection_weight=beta_projection_weight,
            output_norm_weight=output_norm_weight,
            output_projection_weight=output_projection_weight,
            conv1d_weight=conv1d_weight,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            conv_state_indices=conv_state_indices,
            ssm_state_indices=ssm_state_indices,
            conv_num_accepted_tokens=conv_num_accepted_tokens,
            num_accepted_tokens=num_accepted_tokens,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            lower_bound=lower_bound,
            rms_norm_eps=rms_norm_eps,
            output_gate=output_gate,
            ring=ring,
            pad_slot_id=pad_slot_id,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            head_start=head_start,
            head_end=head_end,
            output_gate_a_weight=output_gate_a_weight,
            output_gate_b_weight=output_gate_b_weight,
            query_start_loc=query_start_loc,
            seq_len=seq_len,
            qkv_projection_weight_scale=qkv_projection_weight_scale,
            decay_projection_a_weight_scale=decay_projection_a_weight_scale,
            beta_projection_weight_scale=beta_projection_weight_scale,
            output_projection_weight_scale=output_projection_weight_scale,
            output_gate_a_weight_scale=output_gate_a_weight_scale,
        )
    return launch(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        None,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        recurrent_state,
        conv_state_indices,
        ssm_state_indices,
        conv_num_accepted_tokens,
        num_accepted_tokens,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        lower_bound=lower_bound,
        rms_norm_eps=rms_norm_eps,
        output_gate=output_gate,
    )


def run_megakda_verify(backend, layer, forward_batch, raw_hidden, weights):
    module = _load_mega_backend()
    if module is None:
        raise RuntimeError("MegaKDA module is unavailable")
    launch = getattr(module, "run_megakda_cce", None) or module.mega_recurrent_kda
    if not weights:
        raise ValueError("MegaKDA verify has no weight bundles")
    rows = getattr(forward_batch, "kda_rows", None)
    metadata = rows if rows is not None else backend.forward_metadata
    query_start_loc = metadata.query_start_loc
    seq_len = int(forward_batch.spec_info.draft_token_num)
    batch_size = int(query_start_loc.numel() - 1)
    if rows is not None and (
        batch_size != forward_batch.batch_size
        or not kda_tp_cce_shape(
            batch_size, seq_len, weights[0].n_heads, raw_hidden.shape[0]
        )
    ):
        raise ValueError("KDA TP CCE requires a dense physical [8B * T, H] input")
    if not module.supports_verify_tokens(seq_len):
        raise ValueError(
            f"MegaKDA {module.megakda_backend()} does not support {seq_len} verify tokens"
        )
    if raw_hidden.dtype != torch.bfloat16 or raw_hidden.shape[-1] != 7168:
        raise ValueError("MegaKDA verify requires BF16 hidden [T,7168]")
    # Graph-safe: never read token/slot values back to the host. Target-verify
    # graphs are dense (every request contributes exactly seq_len tokens), so
    # the token count is a static shape product. Ragged eager batches keep the
    # existing scatter path.
    num_dense_tokens = batch_size * seq_len
    hidden_size = raw_hidden.shape[-1]
    dense = raw_hidden.shape[0] == num_dense_tokens
    dense_token_indices = None
    if dense:
        tokens = num_dense_tokens
        dense_hidden = raw_hidden.reshape(
            batch_size, seq_len, hidden_size
        ).contiguous()
    else:
        starts = query_start_loc.detach().cpu().tolist()
        lengths = [b - a for a, b in zip(starts, starts[1:])]
        if starts[0] != 0 or any(x < 0 or x > seq_len for x in lengths):
            raise ValueError("invalid verify token boundaries")
        tokens = starts[-1]
        if tokens > raw_hidden.shape[0]:
            raise ValueError("verify boundaries exceed hidden rows")
        from sglang.srt.layers.attention.linear.kda_backend import ragged_verify_dense_scatter_indices

        dense_token_indices = ragged_verify_dense_scatter_indices(
            query_start_loc=query_start_loc, seq_len=tokens, draft_token_num=seq_len)
        dense_hidden = backend._scatter_tokens_to_dense(
            raw_hidden[:tokens], dense_token_indices, num_dense_tokens).reshape(
                batch_size, seq_len, hidden_size).contiguous()

    cache = backend.state_layer_cache(layer.layer_id)
    conv_states, intermediate = cache.conv[0], cache.intermediate_ssm
    d = 128
    n_full = sum(int(bundle.n_heads) for bundle in weights)
    p_full = n_full * d
    # ReplaySSM keeps one state slot per request and no per-draft snapshots, so
    # `intermediate_ssm` being absent is the mode, not a broken layout.
    replayssm = _replayssm_ring(cache)
    if replayssm is not None and not hasattr(module, "commit_kda_replayssm"):
        logger.info(
            "MegaKDA ReplaySSM requested but the loaded kernel lacks "
            "commit_kda_replayssm; using Snapshot-All state management."
        )
        replayssm = None
    if (tuple(cache.temporal.shape[1:]) != (n_full, d, d)
            or cache.temporal.dtype not in _STATE_DTYPES
            or conv_states.ndim != 3 or conv_states.shape[1] < seq_len + 2
            or conv_states.shape[2] != 3 * p_full or conv_states.dtype != torch.bfloat16):
        raise ValueError(
            "MegaKDA verify state layout/dtype is unsupported: "
            f"recurrent_state={tuple(cache.temporal.shape)} {cache.temporal.dtype} "
            f"conv_state={tuple(conv_states.shape)} {conv_states.dtype} "
            f"replayssm={'on' if replayssm is not None else 'off'}"
        )
    if replayssm is None and (
            intermediate is None or intermediate.ndim != 5
            or intermediate.shape[1] < seq_len
            or tuple(intermediate.shape[2:]) != (n_full, d, d)
            or intermediate.dtype not in _STATE_DTYPES):
        raise ValueError(
            "MegaKDA verify needs either an intermediate_ssm snapshot pool or "
            "the four ReplaySSM ring tensors; found neither "
            f"(intermediate_ssm={None if intermediate is None else tuple(intermediate.shape)})"
        )
    # Kept in whatever width the backend publishes (INT32 here): the kernel
    # reads both, and the slot tables below are INT32, so widening it only to
    # narrow it again costs two Cast launches per layer.
    cache_indices = metadata.mamba_cache_indices[:batch_size]
    # v5.7 takes the 5D snapshot block directly and walks
    # out_slot * stride_rec_slot + t * stride_rec_step itself, so no
    # view(-1, N, D, D) flattening and no [B*S] index construction.
    interm_pool = None if replayssm is not None else intermediate
    scratch_indices = (
        None
        if replayssm is not None
        else backend.verify_intermediate_state_indices[:batch_size]
    )
    # Keep every per-request op static: padded rows are detected from the
    # graph-refreshed query_start_loc (zero length) instead of a host read.
    # Padded rows carry the reserved mamba padding slot 0, so writing their
    # untouched state back is a no-op.
    tp = max(96 // int(bundle.n_heads) for bundle in weights)
    align = max(8, tp)
    padded_batch = (batch_size + align - 1) // align * align
    device = raw_hidden.device
    conv_len = conv_states.shape[1]
    # ReplaySSM sizes the ring from the pool, not from a snapshot grid.
    steps = seq_len if replayssm is not None else intermediate.shape[1]
    pending = getattr(getattr(backend, "state_pool", None), "megakda_lazy_pending", None)
    if rows is not None:
        if pending is None or replayssm is None or len(weights) != 1:
            raise RuntimeError("KDA TP CCE requires one local lazy ReplaySSM bundle")
        # The input was already packed as [8B,T,H]. Indices and both accepted
        # counts were frozen before the first KDA layer, even on a mixed
        # native/portable run. No per-token state scratch is needed.
        mega_hidden = dense_hidden
        conv_indices = ssm_indices = rows.slots
        accepted, conv_accepted = rows.pending, rows.history
    else:
        # Linear layers execute in order on the same stream. Share staging and
        # gather pending counts once per forward, including during graph capture.
        scratch = _verify_scratch(
            backend if pending is not None else layer,
            padded_batch,
            seq_len,
            steps,
            conv_len,
            hidden_size,
            n_full,
            d,
            raw_hidden.dtype,
            device,
            replayssm=replayssm is not None,
            state_dtype=cache.temporal.dtype,
        )
        # The kernel only reads hidden_states. Dense aligned inputs already
        # have the launch shape, including during graph replay.
        if dense and padded_batch == batch_size:
            mega_hidden = dense_hidden
        else:
            mega_hidden = scratch["mega_hidden"]
            mega_hidden[:batch_size].copy_(dense_hidden)
        # Nothing is clamped, filled or selected here any more. The kernel guards
        # every pool slot itself (`is_valid_pool_slot`, v5.9), and it derives which
        # rows are live from `query_start_loc`: a row whose length is zero gets
        # `eff_s == 0` and is skipped before its slot is even read. So the two index
        # tables are handed over raw -- a stale entry in a padding row is never
        # looked at -- and that is what removes the Sub/Greater/SelectV2/Fill/
        # ClipByValue/BroadcastTo chain that used to run ahead of each launch.
        conv_indices = scratch["conv_indices"]
        if pending is None:
            conv_indices[:batch_size] = cache_indices
        ssm_indices = scratch["ssm_indices"]
        seq_lens = scratch["seq_lens"]
        # Snapshot-All replays nothing, so a constant works. ReplaySSM needs each
        # request's previous-round accept count, published by the commit hook.
        accepted = (
            scratch["accepted"] if replayssm is None else scratch["pending_accepted"]
        )
        conv_accepted = accepted
        if pending is not None:
            from .megakda_lazy import prepare_verify

            if replayssm is None or len(weights) != 1 or conv_len != seq_len + 2:
                raise RuntimeError(
                    "Lazy MegaKDA requires single-group ReplaySSM and a fixed "
                    "verify length matching the convolution window"
                )
            conv_accepted = seq_lens
            # State-scoped rings use the same physical index for SSM and Conv.
            ssm_indices = conv_indices
            if backend.state_layer_indices[layer.layer_id] == 0:
                prepare_verify(
                    pending,
                    cache_indices,
                    query_start_loc,
                    conv_indices,
                    accepted,
                    conv_accepted,
                    seq_len,
                )
        elif replayssm is not None:
            hooks = active_replayssm_hooks()
            pending_accept = None if hooks is None else hooks.megakda_pending_accept
            if pending_accept is None:
                # First round after prefill: nothing to replay yet.
                accepted[:batch_size].zero_()
            else:
                accepted[:batch_size].copy_(pending_accept[:batch_size])
    # GLM's two-level gate stays in its low-rank form: the kernel projects it
    # from gate_a/gate_b below, which is what used to be two GEMM launches right
    # in front of this one.
    single_group = len(weights) == 1
    # A split layer sums its groups; a single group takes the kernel's own output
    # below, so it needs neither the clear nor the FP32 round trip.
    output_sum = None
    if not single_group:
        # Created on first use: a single group writes the kernel's output
        # straight through, so the fp32 accumulator is dead weight unless the
        # layer is actually split. Cached on `scratch` so its address is stable
        # across captures and replays of the same graph shape.
        output_sum = scratch.get("output_sum")
        if output_sum is None:
            output_sum = torch.zeros(
                (padded_batch, seq_len, hidden_size),
                dtype=torch.float32,
                device=device,
            )
            scratch["output_sum"] = output_sum
        output_sum.zero_()
    # Nothing is staged any more: the kernel reads the committed state straight
    # from `cache.temporal` through `initial_state_source` +
    # `initial_state_indices`, and writes the draft snapshots straight into the
    # 5D `intermediate_ssm` block through `ssm_state_indices`.
    # Dual-pool: `ssm_state_indices` addresses the *snapshot* pool
    # (`intermediate_ssm`), which is a different allocation from the committed
    # state pool (`temporal`). It therefore takes the intermediate slot map, not
    # the mamba slot map -- feeding it the latter indexes one pool with the
    # other's slot numbers and walks off the end on device.
    ssm_slots = scratch_indices if scratch_indices is not None else cache_indices
    if pending is None:
        ssm_indices[:batch_size] = ssm_slots
    head0 = 0
    for bundle in weights:
        n = int(bundle.n_heads)
        p = n * d
        head1 = head0 + n
        # Private pools prevent padded requests and the reserved Conv slot 0
        # from aliasing real SGLang requests (where request slot 0 is valid).
        g = None if pending is not None else _verify_group_scratch(
            scratch,
            n,
            head0,
            head1,
            p,
            p_full,
            padded_batch,
            seq_len,
            conv_len,
            d,
            conv_states.dtype,
            cache.temporal.dtype,
            device,
            need_state_pool=replayssm is not None,
            need_conv_pool=not single_group,
        )
        if single_group:
            # One group spans every head, so the column map is the whole width:
            # the kernel can address the real conv pool directly and no private
            # copy is built. Padding rows carry PAD_SLOT_ID, which the kernel
            # skips.
            #
            # The pool may have been sized for the largest draft count, in which
            # case only the last S+2 window columns are live; slicing them keeps
            # the call zero-copy (the kernel takes the slot stride from the outer
            # dimension) while making `conv_num_accepted_tokens = S` right-align
            # the history exactly as `conv_state_rollback` does.
            conv_arg = (
                conv_states
                if conv_states.shape[1] == seq_len + 2
                else conv_states[:, -(seq_len + 2) :, :]
            )
        else:
            # A split head count still needs a private pool: the kernel treats
            # `conv_state` rows as whole 3P-wide vectors, and one layer's conv
            # columns for a single group are not adjacent in the real pool.
            conv_cols = g["conv_cols"]
            conv_src = g["conv_src"][:batch_size]
            torch.index_select(
                conv_states[: batch_size], 2, conv_cols, out=conv_src
            )
            # Only this split path needs to know which rows are live: the
            # single-group path hands the real pool over and lets the kernel
            # decide. Computing it here keeps the flag off the single-group
            # launch, which is the one that runs.
            starts = query_start_loc[: batch_size + 1]
            conv_src.masked_fill_((starts[1:] - starts[:-1] <= 0).view(-1, 1, 1), 0)
            conv_pool = g["conv_pool"]
            conv_pool.index_copy_(0, scratch["batch_rows"][:batch_size], conv_src)
            conv_arg = conv_pool

        ring_view = (
            None
            if replayssm is None
            else tuple(
                _ring_head_slice(t, head0, head1, layer.layer_id)
                for t in replayssm
            )
        )
        output = _launch_mega(
            launch,
            hidden_states=mega_hidden,
            qkv_projection_weight=bundle.qkv_weight,
            decay_projection_a_weight=bundle.decay_a_weight,
            decay_projection_b_weight=bundle.decay_b_weight,
            beta_projection_weight=bundle.beta_weight,
            output_norm_weight=bundle.norm_weight,
            output_projection_weight=bundle.output_weight,
            conv1d_weight=bundle.conv1d_weight,
            conv_state=conv_arg,
            # Snapshot-All hands the 5D snapshot block straight over; ReplaySSM
            # keeps its own single committed pool.
            recurrent_state=(
                cache.temporal if pending is not None else (
                    g["state_pool"] if replayssm is not None else interm_pool
                )
            ),
            conv_state_indices=conv_indices,
            ssm_state_indices=ssm_indices,
            # Both counts describe the same round. The conv history offset is
            # max(count-1, 0) into the expanded window, so handing it the draft
            # length -- a constant across the whole run -- would make every round
            # read the same fixed slot regardless of what the previous round
            # actually accepted.
            conv_num_accepted_tokens=conv_accepted,
            num_accepted_tokens=accepted,
            A_log=bundle.a_log,
            dt_bias=bundle.dt_bias,
            scale=d**-0.5,
            lower_bound=float(layer.lower_bound),
            rms_norm_eps=bundle.rms_norm_eps,
            output_gate=None,
            output_gate_a_weight=bundle.gate_a,
            output_gate_b_weight=bundle.gate_b,
            # Per (layer, head-range) ring views; ReplaySSM mode only.
            ring=ring_view,
            # v5.7 dual-pool: read the committed state from `temporal` in place.
            # ReplaySSM already reads it out of the ring, so it passes neither.
            initial_state_source=None if replayssm is not None else cache.temporal,
            initial_state_indices=None if replayssm is not None else conv_indices,
            # -1 makes slot 0 a real slot, which Snapshot-All needs because the
            # live slot map contains it.
            pad_slot_id=-1,
            # Set only for a split layer: the bundle then carries the full
            # projections and the kernel offsets into them, which keeps the
            # per-group qkv/output slices out of memory.
            head_start=bundle.head_start,
            head_end=bundle.head_end,
            # The rows past `batch_size` in the index tables are stale, so the
            # kernel has to be told which rows are live. It reads that from
            # query_start_loc: a zero-length row is skipped before its slot is
            # touched, which is what makes the raw tables safe to hand over.
            query_start_loc=query_start_loc,
            seq_len=seq_len,
            # MXFP8: None on a BF16 checkpoint, which keeps the kernel on its
            # BF16 variant. On a quantized one the four projection scales are
            # what make the float8 payload usable.
            qkv_projection_weight_scale=bundle.qkv_scale,
            decay_projection_a_weight_scale=bundle.decay_a_scale,
            beta_projection_weight_scale=bundle.beta_scale,
            output_projection_weight_scale=bundle.output_scale,
            output_gate_a_weight_scale=bundle.gate_a_scale,
        )
        if output_sum is None:
            real_out = output
        else:
            output_sum += output.float()
        head0 = head1
    # Nothing is written back: in the single-group case the kernel already
    # updated `conv_states` and (Snapshot-All) the `intermediate_ssm` snapshots
    # in place. ReplaySSM wrote the committed state and the ring in place too.
    if output_sum is None:
        real = real_out[:batch_size].reshape(num_dense_tokens, hidden_size)
    else:
        real = output_sum[:batch_size].reshape(
            num_dense_tokens, hidden_size
        ).to(raw_hidden.dtype)
    if dense_token_indices is not None:
        padded = real.new_zeros((num_dense_tokens + 1, hidden_size))
        padded[:num_dense_tokens].copy_(real)
        real = padded.index_select(0, dense_token_indices.long())

    if dense:
        return real.reshape(raw_hidden.shape)
    result = raw_hidden.new_zeros(raw_hidden.shape)
    result[:tokens].copy_(real)
    return result
