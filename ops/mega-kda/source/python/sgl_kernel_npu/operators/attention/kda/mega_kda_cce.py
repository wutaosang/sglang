"""Standalone zero-dependency CCE MegaKDA v5-ReplaySSM wrapper for SGLang on Ascend 950 (ARCH35).

Works with ZERO dependency on ``sgl_kernel_npu`` — simply place ``mega_kda_cce.py``
and ``libmega_kda_cce.so`` in the same directory (or set ``SGL_MEGA_KDA_CCE_SO``)
and import directly:

    from mega_kda_cce import mega_recurrent_kda, commit_kda_replayssm
"""

from __future__ import annotations

import os
import pathlib
import threading
from typing import Optional

import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

_LOAD_LOCK = threading.Lock()
_LOADED_SO: Optional[str] = None


def load_library(so_path: Optional[str] = None) -> str:
    """Load ``libmega_kda_cce.so`` and register ``torch.ops.cce.{mega_recurrent_kda,commit_kda_replayssm}``."""
    global _LOADED_SO
    if _LOADED_SO is not None and hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
        return _LOADED_SO
    with _LOAD_LOCK:
        if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
            return _LOADED_SO or "<preloaded>"
        candidates = []
        if so_path:
            candidates.append(pathlib.Path(so_path))
        env_so = os.environ.get("SGL_MEGA_KDA_CCE_SO", "").strip()
        if env_so:
            candidates.append(pathlib.Path(env_so))
        candidates.append(pathlib.Path(__file__).resolve().parent / "libmega_kda_cce.so")
        last_err: Optional[Exception] = None
        for cand in candidates:
            if cand.is_file():
                try:
                    torch.ops.load_library(str(cand))
                    if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
                        _LOADED_SO = str(cand)
                        return _LOADED_SO
                except Exception as exc:
                    last_err = exc
        searched = ", ".join(str(c) for c in candidates)
        msg = f"Failed to load libmega_kda_cce.so (searched: {searched})"
        if last_err is not None:
            raise RuntimeError(f"{msg}; last error: {last_err}") from last_err
        raise RuntimeError(msg)


def _pass_idx(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    # Native int32/int64 on-device support: zero Cast kernel overhead!
    if t is not None and not t.is_contiguous():
        return t.contiguous()
    return t


def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: Optional[torch.Tensor],
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    conv_num_accepted_tokens: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    replayssm_ring_indices: Optional[torch.Tensor] = None,
    replayssm_track_indices: Optional[torch.Tensor] = None,
    replayssm_steps_to_track: Optional[torch.Tensor] = None,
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
    """Drop-in standalone replacement with MXFP8 W8A8, fused low-rank gate, zero-copy weights/indices/2D ragged, ReplaySSM, and Dual-Pool Legacy."""
    load_library()
    return torch.ops.cce.mega_recurrent_kda(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        recurrent_state,
        _pass_idx(conv_state_indices),
        _pass_idx(ssm_state_indices),
        _pass_idx(conv_num_accepted_tokens),
        _pass_idx(num_accepted_tokens),
        A_log,
        dt_bias,
        float(scale),
        float(lower_bound),
        float(rms_norm_eps),
        output_gate,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        _pass_idx(replayssm_ring_indices),
        _pass_idx(replayssm_track_indices),
        _pass_idx(replayssm_steps_to_track),
        pad_slot_id,
        initial_state_source,
        _pass_idx(initial_state_indices),
        head_start,
        head_end,
        output_gate_a_weight,
        output_gate_b_weight,
        _pass_idx(query_start_loc),
        seq_len,
        qkv_projection_weight_scale,
        decay_projection_a_weight_scale,
        beta_projection_weight_scale,
        output_projection_weight_scale,
        output_gate_a_weight_scale,
        hidden_states_scale,
        int(mx_quant_scale_alg),
    )


def commit_kda_replayssm(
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
    """Multi-layer / single-layer bit-exact ReplaySSM commit/flush into checkpoint_state."""
    load_library()
    torch.ops.cce.commit_kda_replayssm(
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        _pass_idx(ssm_state_indices),
        _pass_idx(accept_lens),
        _pass_idx(ring_indices),
        _pass_idx(mamba_track_indices),
        _pass_idx(mamba_steps_to_track),
        int(null_block_id),
    )


def get_workspace_bytes(
    B: int,
    S: int,
    N: int,
    has_ext_gate: bool = False,
    gate_rank: int = 0,
    is_mxfp8: bool = False,
    H: int = 0,
) -> int:
    """Return exact transient workspace bytes required for (B, S, N, has_ext_gate, gate_rank, is_mxfp8, H)."""
    load_library()
    return int(
        torch.ops.cce.mega_kda_workspace_bytes(
            int(B), int(S), int(N), bool(has_ext_gate), int(gate_rank), bool(is_mxfp8), int(H)
        )
    )


def get_cached_workspace_bytes() -> int:
    """Return persistent cached workspace bytes (always 0 in v4/v5)."""
    load_library()
    return int(torch.ops.cce.mega_kda_cached_workspace_bytes())


def clear_workspace_cache() -> None:
    """No-op kept for API compatibility."""
    load_library()
    torch.ops.cce.mega_kda_clear_workspace_cache()


__all__ = [
    "load_library",
    "mega_recurrent_kda",
    "commit_kda_replayssm",
    "get_workspace_bytes",
    "get_cached_workspace_bytes",
    "clear_workspace_cache",
]
