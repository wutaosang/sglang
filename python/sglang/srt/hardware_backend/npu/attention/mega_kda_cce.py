"""NPU CCE binding for the fused MegaKDA decode / MTP-verify kernel.

Wraps ``torch.ops.cce.mega_recurrent_kda``, the standalone CCE mega-kernel that
fuses the whole KDA verify chain into one mixed AIC/AIV launch:

    QKV projection -> causal Conv1D + SiLU (K=4) & conv_state update
    -> decay (Fa -> Fb) & beta -> recurrent KDA & recurrent_state update
    -> RMSNorm + output gate -> O projection

Why the CCE build rather than the CANNBot-DSL module it replaces:

* It does not allocate the DSL kernel's static ``_UNUSED_WEIGHTS`` ABI slots.
  Those exist so one compiled artifact can serve the N=6/12/24 head counts of a
  TP sweep, and only the active one is ever read, but all of them stay resident:
  105.5 MB at TP16, 211.1 MB at TP8 and 422.2 MB at TP4 per process.
* Its transient workspace goes straight to the PyTorch caching allocator
  instead of a process-level stream cache, so it holds nothing between calls.
* It takes contiguous BF16 ND projection weights and converts them to the cube
  fractal layout itself in the MTE2 pipe (GM -> L1 ND2NZ). The DSL kernel needs
  pre-fractalised storage, so it forced a permanent HBM copy per projection.

The v5.1 kernel additionally implements ReplaySSM: it replays a previous round's
accepted draft steps inside the verify launch and writes the raw-input ring,
which is what lets the state pool drop the per-draft-step snapshot grid.

Everything here degrades to ``None`` plus a reason when the library is missing
or unusable, so the caller keeps the eager KDA chain instead of failing.

The compiled library is not part of torch_npu. It is discovered through an env
override first, then next to this module, then from the shared drop directory,
so every node of a multi-node launch reads the same artifact.

``SGLANG_NPU_MEGAKDA_BACKEND`` selects the implementation:

* ``cce`` (default when ``SGLANG_NPU_MEGAKDA_CCE`` is on) -- the ``.so`` above;
* ``obj`` -- the v5 ``megakda.o`` loaded through ``ascend_o_runtime``
  (:mod:`megakda_obj_backend`). This selection is strict: it never falls back
  to the CCE library, even when the object is missing.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# Library search order when SGL_MEGA_KDA_CCE_SO is not set. The shared drop
# directory mirrors the layout of the other NPU CCE operators in this tree
# (see pre_compress_unit_norm.py).
_DEFAULT_SO_CANDIDATES = (
    "/mnt/share/fy/mega_kda_cce/libmega_kda_cce.so",
)

# Hard kernel limit (mega_kda_params.h).
_MEGAKDA_MAX_HEADS = 96

# Backend selection: the legacy CCE ``.so`` (``torch.ops.cce``) or the v5
# prebuilt ``megakda.o`` loaded through ``ascend_o_runtime``.
#   cce  -> only libmega_kda_cce.so
#   obj  -> only megakda.o (never falls back to the CCE path)
#   auto -> cce when SGLANG_NPU_MEGAKDA_CCE is on, otherwise obj
_BACKEND_ENV = "SGLANG_NPU_MEGAKDA_BACKEND"
_CCE_LAUNCH_LOGGED = False


def megakda_backend() -> str:
    """Return ``"cce"`` or ``"obj"`` for the process lifetime."""
    raw = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    if raw in ("obj", "v5", "object", "megakda_obj"):
        return "obj"
    if raw in ("cce", "so", "dsl"):
        return "cce"
    if raw not in ("", "auto"):
        raise ValueError(
            f"invalid {_BACKEND_ENV}={raw!r}; expected 'cce', 'obj' or 'auto'"
        )
    return "cce" if _cce_env_enabled() else "obj"


def supports_verify_tokens(verify_tokens: int) -> bool:
    # The object runtime takes S at launch. The legacy shared library does
    # not advertise its supported widths, so retain its existing allowlist.
    if megakda_backend() == "obj":
        return verify_tokens > 0
    return verify_tokens in (4, 6, 8)


def _cce_env_enabled() -> bool:
    raw = os.environ.get("SGLANG_NPU_MEGAKDA_CCE", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def megakda_cce_enabled() -> bool:
    """Whether the selected MegaKDA backend is enabled."""
    if megakda_backend() == "obj":
        return True
    return _cce_env_enabled()


def _load_obj():
    """Load the megakda_fp8_v8 ``megakda.o`` adapter; never falls back to CCE."""
    try:
        from sglang.srt.hardware_backend.npu.attention import megakda_obj_backend
    except Exception as exc:  # noqa: BLE001 - report the real import failure
        return None, f"failed to import megakda_obj_backend: {exc}"
    reason = megakda_obj_backend.available()
    if reason is not None:
        return None, reason
    logger.info(
        "MegaKDA backend: megakda_fp8_v8 megakda.o (%s)",
        os.environ.get("MEGAKDA_OBJ_PATH", "<sibling megakda.o>"),
    )
    return megakda_obj_backend, None


def _is_obj_backend(op) -> bool:
    """Whether ``op`` is the v5 adapter module rather than a torch op."""
    return getattr(op, "__name__", "").endswith("megakda_obj_backend")


def _search_paths() -> list[str]:
    """Candidate shared-library paths, env override first."""
    candidate = os.environ.get("SGL_MEGA_KDA_CCE_SO", "").strip()
    if candidate:
        return [candidate]
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(here, "libmega_kda_cce.so"), *_DEFAULT_SO_CANDIDATES]


@lru_cache(maxsize=1)
def _load_op():
    """Load the selected backend once; return it or ``None`` plus a reason."""
    if megakda_backend() == "obj":
        return _load_obj()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None, "not an NPU build"
    for path in _search_paths():
        if not os.path.isfile(path):
            continue
        try:
            torch.ops.load_library(path)
        except Exception as exc:  # pragma: no cover - depends on the build
            return None, f"failed to load {path}: {exc}"
        if hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "mega_recurrent_kda"):
            return torch.ops.cce.mega_recurrent_kda, None
        return None, f"{path} did not register torch.ops.cce.mega_recurrent_kda"
    return None, (
        "libmega_kda_cce.so not found; build it from "
        "sgl-kernel-npu source/csrc/cce/mega_kda or point SGL_MEGA_KDA_CCE_SO "
        "at it"
    )


def load_library() -> str:
    """Load the selected backend and return the artifact path that served it."""
    op, reason = _load_op()
    if op is None:
        raise RuntimeError(f"MegaKDA unavailable: {reason}")
    if _is_obj_backend(op):
        return os.environ.get("MEGAKDA_OBJ_PATH", "<preloaded megakda.o>")
    for path in _search_paths():
        if os.path.isfile(path):
            return path
    return "<preloaded>"


def _as_index(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Pass an index tensor through in whatever int width it already has.

    The kernel reads INT32 and INT64 natively and masks the width per tensor, so
    narrowing here would only add a Cast launch per index in front of every KDA
    layer -- that is what the caller's ``_as_i32`` used to cost. Only a layout
    the kernel cannot handle is fixed up.
    """
    if t is None:
        return None
    if t.dtype not in (torch.int32, torch.int64):
        return t.to(torch.int32).contiguous()
    return t if t.is_contiguous() else t.contiguous()


def run_megakda_cce(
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
    ring: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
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
    """Launch the fused CCE kernel.

    ``output_gate`` carries the external two-level BF16 gate. The kernel skips
    its internal ``output_gate_projection_weight`` GEMM whenever this is
    supplied, so that slot is a signature placeholder and is passed as None.

    ``ring`` is the ``(rawv, rawk, g, beta)`` window for ReplaySSM. Supplying it
    makes the kernel write the current draft window into those tensors and
    replay ``num_accepted_tokens`` steps from them, which is what replaces the
    per-draft-step snapshot grid. Supplying none of them runs Snapshot-All.

    ``initial_state_source`` / ``initial_state_indices`` decouple where the
    kernel reads the committed recurrent state from where it writes the draft
    snapshots. Passing ``cache.temporal`` plus the real slot map here lets the
    Snapshot-All path skip the gather that used to stage `temporal` into the
    kernel's recurrent pool. With a 5D ``recurrent_state``
    (``cache.intermediate_ssm``) ``ssm_state_indices`` is one slot per request
    (``[B]``) as well.

    With ReplaySSM, ``ssm_state_indices`` is one slot per request (``[B]``) and
    ``num_accepted_tokens`` carries the *previous* round's accept count, where
    0 means "nothing to replay". ``pad_slot_id`` defaults to -1 (SGLang's
    PAD_SLOT_ID) in that mode and 0 otherwise.

    ``head_start`` / ``head_end`` select a head range out of *unsliced* layer
    weights: the kernel takes the full fused tensors and offsets into them
    itself, so a layer with more heads than one launch can take still runs
    without gathering a per-group copy of the qkv and output projections. Leave
    both None to pass pre-sliced weights, which is what a single head group
    does.

    ``output_gate_a_weight`` / ``output_gate_b_weight`` make the kernel compute
    GLM's two-level output gate itself: it runs hidden @ A^T then that @ B^T
    alongside QKV and Conv1D, so the caller no longer issues the two MatMulV3
    launches that used to precede this one. Both must be supplied together and
    are mutually exclusive with ``output_gate``, which is the already-projected
    gate. ``a`` is ``[r, H]`` with ``r`` a multiple of 16, ``b`` is ``[P, r]``
    or the full ``[P_total, r]`` when a head range is given.

    ``query_start_loc`` (``[B + 1]``, int32/int64) marks where each request's
    rows start in a flat ``[T, H]`` input. With either it or ``seq_len`` the
    kernel takes the 2D layout directly, so a ragged batch no longer needs the
    zero-filled ``[B, S, H]`` staging the caller used to build.

    The ``*_scale`` arguments switch the launch to the MXFP8 (W8A8) variant and
    are only valid together with float8_e4m3fn projections: the kernel reads the
    dtype off ``qkv_projection_weight`` and rejects a mix. The four projection
    scales are then required; ``output_gate_a_weight_scale`` follows the gate
    weight. Each is the e8m0 block scale of 32 input elements, shaped
    ``[rows, in // 32]`` or ``[rows, in // 64, 2]``.

    ``hidden_states_scale`` is the matching quantisation of the activations.
    Leave it None and the kernel quantises BF16 ``hidden_states`` on device;
    supplying it means ``hidden_states`` must itself be float8_e4m3fn.
    ``mx_quant_scale_alg`` selects the on-device rounding (0 = rint, matching
    ``npu_dynamic_mx_quant``; 1 = ceil).
    """
    op, reason = _load_op()
    if op is None:
        raise RuntimeError(f"MegaKDA unavailable: {reason}")
    if ring is not None and pad_slot_id is None:
        pad_slot_id = -1
    if _is_obj_backend(op):
        # v5 ``megakda.o`` backend. It consumes the same keyword surface but
        # has no CCE head-range/query_start_loc arguments.
        return op.run_megakda_obj(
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
            ring_indices=ring_indices,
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
            hidden_states_scale=hidden_states_scale,
            mx_quant_scale_alg=mx_quant_scale_alg,
        )
    rawv, rawk, g, beta = ring if ring is not None else (None, None, None, None)
    global _CCE_LAUNCH_LOGGED
    if not _CCE_LAUNCH_LOGGED:
        _CCE_LAUNCH_LOGGED = True
        logger.warning(
            "[MegaKDA] using legacy CCE .so kernel (torch.ops.cce)"
        )
    return op(
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        None,  # output_gate_projection_weight: placeholder, never read
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        recurrent_state,
        _as_index(conv_state_indices),
        _as_index(ssm_state_indices),
        _as_index(conv_num_accepted_tokens),
        _as_index(num_accepted_tokens),
        A_log,
        dt_bias,
        float(scale),
        float(lower_bound),
        float(rms_norm_eps),
        output_gate,
        rawv,
        rawk,
        g,
        beta,
        _as_index(ring_indices),
        None,  # replayssm_track_indices: the fold writes track slots instead
        None,  # replayssm_steps_to_track
        pad_slot_id,
        initial_state_source,
        _as_index(initial_state_indices),
        head_start,
        head_end,
        output_gate_a_weight,
        output_gate_b_weight,
        _as_index(query_start_loc),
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
    """Replay and flush an explicit request subset in one launch.

    One launch covers every KDA layer: the kernel walks
    ``[num_layers, B_flush, N]`` across the AIVs. This is the explicit flush for
    requests whose state must be readable now -- finishing, preempted, or
    publishing a radix checkpoint. The steady-state path does not need it: the
    next `run_megakda_cce` launch folds the pending steps for free.

    After this returns the caller must reset those requests' pending accept
    count, or their steps are replayed twice.
    """
    op, reason = _load_op()
    if op is None:
        raise RuntimeError(f"MegaKDA unavailable: {reason}")
    if _is_obj_backend(op):
        return op.commit_kda_replayssm(
            checkpoint_state=checkpoint_state,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
            ssm_state_indices=ssm_state_indices,
            accept_lens=accept_lens,
            ring_indices=ring_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=null_block_id,
        )
    if not hasattr(torch.ops.cce, "commit_kda_replayssm"):
        raise RuntimeError(
            "the loaded libmega_kda_cce.so has no commit_kda_replayssm; "
            "ReplaySSM needs the v5.1 kernel or newer"
        )
    torch.ops.cce.commit_kda_replayssm(
        checkpoint_state,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        _as_index(ssm_state_indices),
        _as_index(accept_lens),
        _as_index(ring_indices),
        _as_index(mamba_track_indices),
        _as_index(mamba_steps_to_track),
        int(null_block_id),
    )


__all__ = [
    "commit_kda_replayssm",
    "load_library",
    "megakda_backend",
    "megakda_cce_enabled",
    "run_megakda_cce",
]
