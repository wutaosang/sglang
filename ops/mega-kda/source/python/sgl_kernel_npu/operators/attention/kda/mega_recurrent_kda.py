"""SGLang NPU operator for fused MegaKDA decode / MTP verify with ReplaySSM (Ascend 950 / ARCH35).

Registers ``attention.kda.mega_recurrent_kda`` and ``attention.kda.commit_kda_replayssm`` with the
``sgl_kernel_npu`` operator registry and loads ``libmega_kda_cce.so`` on demand (coexisting cleanly
with ``libflash_kda_cce.so`` and ``libsgl_kernel_npu.so`` via ``torch.ops.cce``).

Supports:
  1. Legacy Snapshot-All (``replayssm_rawv=None``): 100% drop-in compatible with cannbot-dsl.
  2. External two-stage low-rank BF16 ``output_gate=gate`` (skips internal ``W_z`` GEMM).
  3. Native SGLang ``MambaPool`` ReplaySSM (``replayssm_rawv/rawk/g/beta``):
     - **Path A (Fused Lazy ReplaySSM)**: pass ``num_accepted_tokens = prev_acc`` and the 4 ring
       buffers into ``mega_recurrent_kda`` -> fuses Replay + 1x Async Commit + Zero-Snapshot Verify
       in ONE kernel (0 extra commit kernel, -76% state HBM traffic, -87.5% KDA state pool HBM!).
     - **Path B (Standard 2-Phase Commit / Request-Finish Flush)**: call ``commit_kda_replayssm``
       across all KDA layers in 1 launch (supports ``extra_buffer`` Radix track snapshots).
"""

from __future__ import annotations

import os
import pathlib
import threading
from typing import Any, Optional

import torch

from .mega_kda_cce import KdaTpCommContext, create_kda_tp_comm

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator

_cce_load_lock = threading.Lock()
_cce_loaded = False
_cce_loaded_path: Optional[str] = None


def _ensure_cce_mega_kda_loaded(required: bool = True) -> bool:
    """Load standalone libmega_kda_cce.so on demand if torch.ops.cce.mega_recurrent_kda is absent."""
    global _cce_loaded, _cce_loaded_path
    if _cce_loaded and hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
        return True
    with _cce_load_lock:
        if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
            _cce_loaded = True
            return True
        candidates = []
        env_so = os.environ.get("SGL_MEGA_KDA_CCE_SO", "").strip()
        if env_so:
            candidates.append(pathlib.Path(env_so))
        here = pathlib.Path(__file__).resolve()
        candidates.append(here.parent / "libmega_kda_cce.so")
        if len(here.parents) >= 4:
            candidates.append(here.parents[3] / "lib" / "libmega_kda_cce.so")
        last_err: Optional[Exception] = None
        for cand in candidates:
            if cand.is_file():
                try:
                    torch.ops.load_library(str(cand))
                    if hasattr(getattr(torch.ops, "cce", None), "mega_recurrent_kda"):
                        _cce_loaded = True
                        _cce_loaded_path = str(cand)
                        return True
                except Exception as exc:
                    last_err = exc
        if required:
            searched = ", ".join(str(c) for c in candidates)
            msg = (
                f"mega_recurrent_kda[cce]: torch.ops.cce.mega_recurrent_kda is not registered and "
                f"libmega_kda_cce.so could not be loaded (searched: {searched})"
            )
            if last_err is not None:
                raise RuntimeError(f"{msg}; last error: {last_err}") from last_err
            raise RuntimeError(msg)
        return False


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
    _ensure_cce_mega_kda_loaded(required=True)
    return int(
        torch.ops.cce.mega_kda_workspace_bytes(
            int(B), int(S), int(N), bool(has_ext_gate), int(gate_rank), bool(is_mxfp8), int(H)
        )
    )


def get_cached_workspace_bytes() -> int:
    """Return persistent cached workspace bytes (always 0 in v4/v5)."""
    _ensure_cce_mega_kda_loaded(required=True)
    return int(torch.ops.cce.mega_kda_cached_workspace_bytes())


def clear_workspace_cache() -> None:
    """No-op kept for API compatibility."""
    _ensure_cce_mega_kda_loaded(required=True)
    torch.ops.cce.mega_kda_clear_workspace_cache()


def _pass_idx(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    # Native int32/int64 on-device support: zero Cast kernel overhead!
    if t is not None and not t.is_contiguous():
        return t.contiguous()
    return t


@register_impl(
    "attention.kda.mega_recurrent_kda", "cce", supported_generations={Generation.ARCH35}
)
@register_impl(
    "attention.kda.mega_recurrent_kda", "auto", supported_generations={Generation.ARCH35}
)
def _cce_impl(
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
    seq_gather_src: Optional[torch.Tensor] = None,
    seq_gather_dst: Optional[torch.Tensor] = None,
    seq_pad_mask: Optional[torch.Tensor] = None,
    seq_out_zero_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    tp_peer_sym_ptrs: Optional[torch.Tensor] = None,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    tp_epoch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _ensure_cce_mega_kda_loaded(required=True)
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
        _pass_idx(seq_gather_src),
        _pass_idx(seq_gather_dst),
        _pass_idx(seq_pad_mask),
        _pass_idx(seq_out_zero_mask),
        out,
        tp_peer_sym_ptrs,
        int(tp_rank),
        int(tp_world_size),
        tp_epoch,
    )


@register_operator("attention.kda.mega_recurrent_kda")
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
    seq_gather_src: Optional[torch.Tensor] = None,
    seq_gather_dst: Optional[torch.Tensor] = None,
    seq_pad_mask: Optional[torch.Tensor] = None,
    seq_out_zero_mask: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    tp_peer_sym_ptrs: Optional[torch.Tensor] = None,
    tp_rank: int = 0,
    tp_world_size: int = 1,
    tp_epoch: Optional[torch.Tensor] = None,
    *,
    impl: str = "auto",
) -> torch.Tensor:
    """Run fused QKV + Conv1D+SiLU + [Optional Lazy ReplaySSM or Dual-Pool Legacy] + Recurrent KDA + RMSNorm + Gate + O_proj + [Optional In-Kernel KDA-TP AG+RS]."""
    return get_impl_by_name("attention.kda.mega_recurrent_kda", impl)(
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
        conv_state_indices,
        ssm_state_indices,
        conv_num_accepted_tokens,
        num_accepted_tokens,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        rms_norm_eps,
        output_gate,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        replayssm_ring_indices,
        replayssm_track_indices,
        replayssm_steps_to_track,
        pad_slot_id,
        initial_state_source,
        initial_state_indices,
        head_start,
        head_end,
        output_gate_a_weight,
        output_gate_b_weight,
        query_start_loc,
        seq_len,
        qkv_projection_weight_scale,
        decay_projection_a_weight_scale,
        beta_projection_weight_scale,
        output_projection_weight_scale,
        output_gate_a_weight_scale,
        hidden_states_scale,
        mx_quant_scale_alg,
        seq_gather_src,
        seq_gather_dst,
        seq_pad_mask,
        seq_out_zero_mask,
        out,
        tp_peer_sym_ptrs,
        tp_rank,
        tp_world_size,
        tp_epoch,
    )


def mega_kda_tp(
    *args: Any,
    comm: Optional[KdaTpCommContext] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Concise alias for ``mega_recurrent_kda`` with in-kernel KDA-TP AllGather + ReduceScatter."""
    if comm is not None:
        kwargs.setdefault("tp_peer_sym_ptrs", comm.peer_sym_ptrs)
        kwargs.setdefault("tp_rank", comm.rank)
        kwargs.setdefault("tp_world_size", comm.world_size)
        kwargs.setdefault("tp_epoch", comm.epoch)
    return mega_recurrent_kda(*args, **kwargs)


@register_impl(
    "attention.kda.commit_kda_replayssm", "cce", supported_generations={Generation.ARCH35}
)
@register_impl(
    "attention.kda.commit_kda_replayssm", "auto", supported_generations={Generation.ARCH35}
)
def _commit_cce_impl(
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
    _ensure_cce_mega_kda_loaded(required=True)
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


@register_operator("attention.kda.commit_kda_replayssm")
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
    *,
    impl: str = "auto",
) -> None:
    """Bit-exact multi-layer/single-layer ReplaySSM commit/flush on Ascend 950."""
    return get_impl_by_name("attention.kda.commit_kda_replayssm", impl)(
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ssm_state_indices,
        accept_lens,
        ring_indices,
        mamba_track_indices,
        mamba_steps_to_track,
        null_block_id,
    )


__all__ = [
    "mega_recurrent_kda",
    "mega_kda_tp",
    "KdaTpCommContext",
    "create_kda_tp_comm",
    "commit_kda_replayssm",
    "get_workspace_bytes",
    "get_cached_workspace_bytes",
    "clear_workspace_cache",
]
