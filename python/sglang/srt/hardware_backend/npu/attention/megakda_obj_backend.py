"""Adapter for the MegaKDA operator shipped as ``megakda.o`` (megakda_fp8_v8).

The v8 operator package (v5.21 API family / v6.0 spec) is a prebuilt Ascend
object loaded through ``ascend_o_runtime``
(see :mod:`megakda_obj_runtime`), not a ``torch.ops.cce`` shared library. This
module keeps the same call surface as :mod:`mega_kda_cce` so the model/verify
code does not care which kernel backend is active:

    run_megakda_obj(...)      <- mega_kda_cce.run_megakda_cce(...)
    commit_kda_replayssm(...) <- mega_kda_cce.commit_kda_replayssm(...)

Only the :func:`megakda_obj_runtime.mega_recurrent_kda` entry point is used;
it is the variant that carries the ReplaySSM ring this adapter needs.

The object is loaded from ``MEGAKDA_OBJ_PATH`` (shared drop directory), with
the sibling ``megakda.o`` as the fallback. Selecting this backend is strict: it
never falls back to the old CCE ``.so``. If the object or runtime is missing the
caller disables MegaKDA verify instead (eager KDA path).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_RUNTIME = None  # cached module, or False after a failed lookup
_LOAD_ERROR: Optional[str] = None
_LAUNCH_LOGGED = False


def _load_runtime():
    """Import and validate the runtime once.

    Returns ``(module, None)`` on success and ``(None, reason)`` on failure.
    """
    global _RUNTIME, _LOAD_ERROR
    if _RUNTIME is not None:
        return (None, _LOAD_ERROR) if _RUNTIME is False else (_RUNTIME, None)

    try:
        from sglang.srt.hardware_backend.npu.attention import (
            megakda_obj_runtime as runtime,
        )
    except Exception as exc:  # noqa: BLE001 - surface the real import failure
        _RUNTIME = False
        _LOAD_ERROR = f"failed to import megakda_obj_runtime: {exc}"
        return None, _LOAD_ERROR

    reason = runtime.runtime_available()
    if reason is None:
        path = runtime.obj_path()
        if not path or not os.path.isfile(path):
            reason = (
                f"megakda.o not found at {path!r}; set MEGAKDA_OBJ_PATH to the "
                "shared drop directory"
            )
    if reason is not None:
        _RUNTIME = False
        _LOAD_ERROR = reason
        return None, reason

    _RUNTIME = runtime
    _LOAD_ERROR = None
    return runtime, None


def available() -> Optional[str]:
    """``None`` when the operator can load, otherwise the reason it cannot."""
    _, reason = _load_runtime()
    return reason


def _trim(t: Optional[torch.Tensor], batch_size: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    if t.ndim >= 1 and int(t.shape[0]) > batch_size:
        return t[:batch_size]
    return t


def _conv_weight_2d(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Normalize the module's conv weight to a layout/dtype v5 understands.

    ``qkv_conv1d.weight`` is ``[3P, 1, K]`` on the model. The v5 operator
    accepts ``[3P, K]`` (layout 3) among others, so drop the singleton axis and
    keep the taps contiguous. The v5 kernel has no separate weight-dtype flag,
    so the taps follow the conv state's dtype (the pre-PR eager path did the
    same conversion).
    """
    w = weight.detach()
    if w.ndim == 3 and int(w.shape[1]) == 1:
        w = w.squeeze(1)
    if w.dtype != dtype:
        w = w.to(dtype)
    return w.contiguous()


def _is_mxfp8(weight: torch.Tensor, scale: Optional[torch.Tensor]) -> bool:
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    return (fp8_dt is not None and weight.dtype == fp8_dt) or scale is not None


def _external_gate(
    hidden_states: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
) -> torch.Tensor:
    """Two-level BF16 gate, matching the pre-fused-kernel eager path."""
    ga = torch.nn.functional.linear(hidden_states, gate_a)
    return torch.nn.functional.linear(ga, gate_b).contiguous()


def run_megakda_obj(
    *,
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float,
    output_gate: Optional[torch.Tensor],
    ring: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ring_indices: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    head_start: Optional[int] = None,
    head_end: Optional[int] = None,
    output_gate_a_weight: Optional[torch.Tensor] = None,
    output_gate_b_weight: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    qkv_projection_weight_scale: Optional[torch.Tensor] = None,
    decay_projection_a_weight_scale: Optional[torch.Tensor] = None,
    beta_projection_weight_scale: Optional[torch.Tensor] = None,
    output_projection_weight_scale: Optional[torch.Tensor] = None,
    output_gate_a_weight_scale: Optional[torch.Tensor] = None,
    hidden_states_scale: Optional[torch.Tensor] = None,
    mx_quant_scale_alg: int = 0,
) -> torch.Tensor:
    """Launch the v5 ``mega_recurrent_kda`` with the CCE binding's arguments."""
    runtime, reason = _load_runtime()
    if runtime is None:
        raise RuntimeError(f"MegaKDA v5 object unavailable: {reason}")

    # v5 supports N in [1, 96], so the layer's local heads always fit a single
    # launch. The CCE's head-range offsets have no v5 equivalent.
    if head_start is not None or head_end is not None:
        raise ValueError(
            "the v5 MegaKDA backend does not accept head_start/head_end; "
            "the caller must run one head group per layer (N <= 96)"
        )
    if hidden_states_scale is not None:
        raise NotImplementedError(
            "the v5 MegaKDA backend quantizes BF16 activations internally; "
            "pre-quantized hidden_states_scale is not supported"
        )
    if int(mx_quant_scale_alg) != 0:
        logger.warning(
            "mx_quant_scale_alg=%s is ignored by the v5 MegaKDA backend "
            "(it always uses rint rounding)",
            mx_quant_scale_alg,
        )

    # Dense verify passes a [B, S, H] staging buffer. Trim graph padding rows:
    # v5 has no query_start_loc-based skip, and padded rows would otherwise
    # index the state pool with stale slot values.
    if seq_len is None:
        if hidden_states.ndim != 3:
            raise ValueError(
                "v5 MegaKDA needs seq_len for a non-3D hidden_states input"
            )
        seq_len = int(hidden_states.shape[1])
    batch_size = (
        int(query_start_loc.numel()) - 1
        if query_start_loc is not None
        else int(hidden_states.shape[0])
    )
    if batch_size == 0:
        # DP rank with no live request: the kernel requires B >= 1.
        return hidden_states.new_zeros(hidden_states.shape)
    if hidden_states.ndim == 2:
        hidden_states = hidden_states.reshape(batch_size, seq_len, -1)
    if int(hidden_states.shape[0]) > batch_size:
        hidden_states = hidden_states[:batch_size]
    if int(hidden_states.shape[0]) != batch_size:
        raise ValueError(
            f"hidden_states rows {int(hidden_states.shape[0])} != batch {batch_size}"
        )

    conv_indices = _trim(conv_state_indices, batch_size)
    ssm_indices = _trim(ssm_state_indices, batch_size)
    conv_accept = _trim(conv_num_accepted_tokens, batch_size)
    num_accept = _trim(num_accepted_tokens, batch_size)
    init_indices = _trim(initial_state_indices, batch_size)
    if ring_indices is not None:
        ring_indices = _trim(ring_indices, batch_size)

    # v5 has no query_start_loc-driven empty-row skip. DP attention pads the
    # batch with zero-length requests inside `batch_size`, so point those rows
    # at the pad slot before the kernel reads their state. The mask is built
    # from the graph-refreshed query_start_loc on device (no host sync).
    if query_start_loc is not None:
        starts = query_start_loc[: batch_size + 1]
        live = (starts[1:] - starts[:-1]) > 0
        pad = -1 if pad_slot_id is None else int(pad_slot_id)

        def _pad_indices(t):
            if t is None:
                return None
            return torch.where(live, t, torch.full_like(t, pad))

        conv_indices = _pad_indices(conv_indices)
        ssm_indices = _pad_indices(ssm_indices)
        init_indices = _pad_indices(init_indices)
        ring_indices = _pad_indices(ring_indices)

    rawv = rawk = g = beta_ring = None
    if ring is not None:
        rawv, rawk, g, beta_ring = ring

    is_mxfp8 = _is_mxfp8(qkv_projection_weight, qkv_projection_weight_scale)
    gate_arg = None
    gate_a_arg = output_gate_a_weight
    gate_b_arg = output_gate_b_weight
    if output_gate is not None:
        # Already-projected gate wins, exactly as in the CCE kernel.
        output_gate = _trim(output_gate, batch_size)
        gate_a_arg = gate_b_arg = None
    elif gate_a_arg is not None and gate_b_arg is not None:
        if not is_mxfp8:
            # v5's BF16 variant computes the gate from a single W_z projection
            # or takes it pre-projected; it has no in-kernel two-level gate.
            # Compute the same two-level gate the eager path used.
            gate_arg = _external_gate(hidden_states, gate_a_arg, gate_b_arg)
            gate_a_arg = gate_b_arg = None
    else:
        raise ValueError(
            "v5 MegaKDA needs output_gate, or output_gate_a_weight + "
            "output_gate_b_weight"
        )

    conv_w = _conv_weight_2d(conv1d_weight, conv_state.dtype)

    global _LAUNCH_LOGGED
    if not _LAUNCH_LOGGED:
        _LAUNCH_LOGGED = True
        n_heads = int(qkv_projection_weight.shape[0]) // 3 // 128
        logger.warning(
            "[MegaKDA] using megakda_fp8_v8 object kernel (mega_kda_fused%s) "
            "from %s: B=%d S=%d N=%d replayssm=%s",
            "_mxfp8" if is_mxfp8 else "",
            runtime.obj_path(),
            batch_size,
            int(seq_len),
            n_heads,
            ring is not None,
        )

    return runtime.mega_recurrent_kda(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        None,  # output_gate_projection_weight: gate is external / two-level
        output_norm_weight,
        output_projection_weight,
        conv_w,
        conv_state,
        recurrent_state,
        conv_indices,
        ssm_indices,
        conv_accept,
        num_accept,
        A_log,
        dt_bias,
        float(scale),
        float(lower_bound),
        float(rms_norm_eps),
        output_gate=gate_arg,
        replayssm_rawv=rawv,
        replayssm_rawk=rawk,
        replayssm_g=g,
        replayssm_beta=beta_ring,
        replayssm_ring_indices=ring_indices,
        pad_slot_id=pad_slot_id,
        initial_state_source=initial_state_source,
        initial_state_indices=init_indices,
        # MXFP8 weight/scales (ignored on BF16 checkpoints).
        qkv_projection_scale=qkv_projection_weight_scale,
        decay_projection_a_scale=decay_projection_a_weight_scale,
        beta_projection_scale=beta_projection_weight_scale,
        output_projection_scale=output_projection_weight_scale,
        output_gate_a_weight=gate_a_arg,
        output_gate_a_scale=output_gate_a_weight_scale,
        output_gate_b_weight=gate_b_arg,
    )


def commit_kda_replayssm(
    *,
    checkpoint_state: torch.Tensor,
    replayssm_rawv: torch.Tensor,
    replayssm_rawk: torch.Tensor,
    replayssm_g: torch.Tensor,
    replayssm_beta: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    ring_indices: Optional[torch.Tensor] = None,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
) -> None:
    """Explicit ReplaySSM flush; same contract as the CCE binding."""
    runtime, reason = _load_runtime()
    if runtime is None:
        raise RuntimeError(f"MegaKDA v5 object unavailable: {reason}")
    runtime.commit_kda_replayssm(
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ssm_state_indices,
        accept_lens,
        ring_indices=ring_indices,
        mamba_track_indices=mamba_track_indices,
        mamba_steps_to_track=mamba_steps_to_track,
        null_block_id=int(null_block_id),
    )


__all__ = [
    "available",
    "commit_kda_replayssm",
    "run_megakda_obj",
]
