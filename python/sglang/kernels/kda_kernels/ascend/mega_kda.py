"""Fused KDA megakernel facade for Ascend (mega_recurrent_kda).

One CANNBot-DSL kernel replaces the whole KDA layer front half plus the
recurrent core and the output projection:

    qkv / decay-a / decay-b / beta / output-gate projections
      -> causal Conv1D (width 4) + SiLU
      -> Q/K l2-normalize, softplus forget gate, sigmoid beta
      -> delta-rule recurrence (FP32 state, per-token snapshots)
      -> sigmoid-gated RMSNorm
      -> output projection back to hidden

That is normally 6+ launches per KDA layer; there are 58 KDA layers in
GLM-CSA, so the layer chain is the hot path at small batch.

Scope
-----
Only the MTP **target-verify** step is covered: one request contributes
exactly ``S = draft_token_num`` proposal tokens, and S must be 4, 6 or 8.
Decode (S=1) and prefill (variable length) keep the existing chain -- the
kernel evaluates all S proposals and does not truncate output, so padding a
single decode token up to 8 would waste 7/8 of the work.

State contract
--------------
* ``conv_state``: this backend stores it as ``[pool, window, channels]``
  (channel-last, the sample's native layout) rather than the shared KDA
  backend's ``[channels, window]``.  The kernel wants ``[C, L, 3P]`` with
  ``L >= S + 2`` and slot 0 reserved as an unwritable empty slot.
* ``recurrent_state``: FP32 ``[R, N, 128, 128]``, value-row x key-column.
* Per-token snapshots are written to ``ssm_state_indices[b * S + t]``; the
  verify step needs one pool slot per proposal token, which the scheduler
  already allocates through ``intermediate_ssm``.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SUPPORTED_SEQ_LENS = (4, 6, 8)
SUPPORTED_HEAD_DIMS = (128,)
SUPPORTED_CONV_WIDTH = 4
# The kernel hardcodes hidden_size=7168 (GLM-CSA / GLM-5 text trunk).
SUPPORTED_HIDDEN = 7168
# Per-rank head counts: N = 96 / TP.
SUPPORTED_LOCAL_HEADS = (6, 12, 24)

_enabled: Optional[bool] = None
_weights_cache: dict = {}
_KERNEL = None


def _import_kernel():
    global _KERNEL
    if _KERNEL is None:
        from sglang.kernels.kda_kernels.ascend.mega_recurrent_kda import (
            mega_recurrent_kda as impl,
            export_mega_recurrent_kda as export,
        )

        _KERNEL = (impl, export)
    return _KERNEL


def is_enabled() -> bool:
    """Whether the megakernel should be considered at all on this build."""
    global _enabled
    if _enabled is None:
        try:
            import cannbotdsl  # noqa: F401
            import torch_npu  # noqa: F401

            _enabled = True
        except Exception:  # pragma: no cover - optional backend
            _enabled = False
    return _enabled


def covered(
    model,
    hidden_states: torch.Tensor,
    draft_token_num: int,
) -> bool:
    """Static coverage check mirroring ``kda_fused_decode.covered``.

    Any mismatch falls back to the unfused chain instead of raising, so an
    unsupported checkpoint size cannot take down the server.
    """
    if not is_enabled():
        return False
    if hidden_states.dim() != 2:
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    if draft_token_num not in SUPPORTED_SEQ_LENS:
        return False
    if getattr(model, "hidden_size", None) != SUPPORTED_HIDDEN:
        return False
    head_dim = getattr(model, "head_dim", None)
    if head_dim not in SUPPORTED_HEAD_DIMS:
        return False
    layer = getattr(model, "attn", None)
    if layer is None:
        return False
    if getattr(layer, "head_v_dim", None) != head_dim:
        return False
    if getattr(layer, "conv_weights", None) is None:
        return False
    if layer.conv_weights.shape[-1] != SUPPORTED_CONV_WIDTH:
        return False
    if getattr(layer, "lower_bound", None) is None:
        return False
    local_heads = getattr(model, "local_num_heads", None)
    if local_heads not in SUPPORTED_LOCAL_HEADS:
        return False
    if getattr(layer, "num_q_heads", None) != local_heads:
        return False
    # Exactly B*S rows must be present: the kernel evaluates whole requests.
    if hidden_states.shape[0] % draft_token_num:
        return False
    return True


def _to_nz(weight: torch.Tensor) -> torch.Tensor:
    """FRACTAL_NZ allocation-root tensor, as the kernel requires."""
    import torch_npu

    value = weight.detach().to(device="npu", dtype=torch.bfloat16).contiguous()
    return torch_npu.npu_format_cast(value, torch_npu.Format.FRACTAL_NZ)


def _qkv_weight(model, projection_size: int) -> torch.Tensor:
    """``[3P, H]`` in Q|K|V order.

    The fused ``fused_qkvbfg_a_proj`` emits ``[3P | N | 2*head_dim]``; the
    kernel only needs the QKV slice.
    """
    if getattr(model, "do_fuse_qkvbfg", False):
        full = model.fused_qkvbfg_a_proj.weight  # [3P + N + 2*D, H]
        return full[: 3 * projection_size].detach().contiguous()
    return model.qkv_proj.weight.detach().contiguous()


def _decay_a_weight(model) -> torch.Tensor:
    """``[D, H]`` first decay projection."""
    if getattr(model, "fuse_bfg", False):
        # fused_bfg_a_proj emits [N | D | D] = beta | f_a | g_a
        full = model.fused_bfg_a_proj.weight
        start = model.local_num_heads
        return full[start : start + model.head_dim].detach().contiguous()
    return model.f_a_proj.weight.detach().contiguous()


def _decay_b_weight(model) -> torch.Tensor:
    """``[P, D]`` second decay projection."""
    if getattr(model, "fuse_bfg", False):
        # fused_fg_b_proj is batched over [f, g]; part 0 is the decay one.
        return model.fused_fg_b_proj.weight[0].detach().contiguous()
    return model.f_b_proj.weight.detach().contiguous()


def _beta_weight(model, num_heads: int) -> torch.Tensor:
    """``[N, H]`` per-head beta projection."""
    if getattr(model, "fuse_bfg", False):
        full = model.fused_bfg_a_proj.weight
        return full[:num_heads].detach().contiguous()
    return model.b_proj.weight.detach().contiguous()


def _output_gate_weight(model) -> torch.Tensor:
    """``[P, H]`` output-gate projection, folded from the two-level rank form."""
    if getattr(model, "fuse_bfg", False):
        a = model.fused_bfg_a_proj.weight
        start = model.local_num_heads + model.head_dim
        g_a = a[start : start + model.head_dim].detach().float()  # [D, H]
        g_b = model.fused_fg_b_proj.weight[1].detach().float()  # [P, D]
    else:
        g_a = model.g_a_proj.weight.detach().float()
        g_b = model.g_b_proj.weight.detach().float()
    # The kernel consumes a single [P, H] matrix, so fold the low rank once.
    return (g_b @ g_a).to(torch.bfloat16).contiguous()


def _conv_weight_native(model, num_heads: int, head_dim: int) -> torch.Tensor:
    """Repack the layer conv weight to ``[3, N, 4, D]`` (BF16, contiguous).

    ``RadixLinearAttention.conv_weights`` is ``[3P, width]`` with P = N*D and
    the channel order Q|K|V, which is the sample's "preferred" layout.
    """
    seg = num_heads * head_dim
    wt = model.attn.conv_weights.detach().transpose(0, 1)  # [width, 3P]
    packed = (
        wt[:, :seg].contiguous(),
        wt[:, seg : 2 * seg].contiguous(),
        wt[:, 2 * seg :].contiguous(),
    )
    # [3] segments of [width, P] -> [3, width, N, D] -> [3, N, width, D]
    stacked = torch.stack(packed, dim=0).reshape(3, SUPPORTED_CONV_WIDTH, num_heads, head_dim)
    return stacked.permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()


def prepare_static_weights(model, *, prefix: str = "") -> None:
    """Build and cache the kernel-side weight views for one KDA layer.

    Called after weights load, like ``_prepare_fused_decode``: captured graphs
    hold these buffers, so a later weight load must refresh them in place.

    ``model`` is the ``Glm5NextLinearAttention`` module; it owns the projection
    weights, while ``model.attn`` (``RadixLinearAttention``) owns conv/A_log/
    dt_bias/lower_bound.
    """
    layer = model.attn
    num_heads = model.local_num_heads
    head_dim = model.head_dim
    projection_size = num_heads * head_dim
    key = (prefix, layer.layer_id, num_heads, head_dim)
    _weights_cache[key] = dict(
        qkv=_to_nz(_qkv_weight(model, projection_size)),
        decay_a=_to_nz(_decay_a_weight(model)),
        decay_b=_to_nz(_decay_b_weight(model)),
        beta=_to_nz(_beta_weight(model, num_heads)),
        out_gate=_to_nz(_output_gate_weight(model)),
        o_proj=_to_nz(model.o_proj.weight),
        out_norm=model.o_norm.weight.detach().float().contiguous(),
        conv=_conv_weight_native(model, num_heads, head_dim),
        a_log=layer.A_log.detach().reshape(-1).float().contiguous(),
        dt_bias=layer.dt_bias.detach().reshape(num_heads, head_dim).float().contiguous(),
    )


def get_static_weights(model, *, prefix: str = "") -> dict:
    layer = model.attn
    key = (prefix, layer.layer_id, model.local_num_heads, model.head_dim)
    weights = _weights_cache.get(key)
    if weights is None:
        prepare_static_weights(model, prefix=prefix)
        weights = _weights_cache[key]
    return weights


def _conv_state_view(conv_states: torch.Tensor) -> torch.Tensor:
    """Expose the backend pool as the kernel's ``[C, L, 3P]``.

    ``AscendKDAAttnBackend`` allocates ``[pool, window, channels]``; the kernel
    wants the same axes, only it requires a window of at least S+2 rows.
    """
    return conv_states


def build_verify_indices(
    intermediate_state_indices: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> torch.Tensor:
    """Expand per-request scratch rows into per-token recurrent indices.

    ``intermediate_ssm`` is ``[spec_slots, S, N, V, K]``: request slot ``i``
    owns ``S`` consecutive snapshots. The kernel indexes it as a flat
    ``[R, N, V, K]`` pool, so request ``b`` uses ``row_b * S + step``. The
    kernel reads the *initial* state from ``indices[b*S + accepted - 1]`` and
    writes each token's new state to ``indices[b*S + t]``, which is exactly the
    per-step rollback contract ``update_mamba_state_after_mtp_verify`` expects.
    """
    rows = intermediate_state_indices[:batch_size].to(torch.int32)
    offsets = torch.arange(seq_len, dtype=torch.int32, device=rows.device)
    return (rows.unsqueeze(1) * seq_len + offsets.unsqueeze(0)).reshape(-1).contiguous()


def run_verify(
    model,
    hidden_states: torch.Tensor,
    *,
    seq_len: int,
    conv_states: torch.Tensor,
    conv_state_indices: torch.Tensor,
    intermediate_ssm: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    scale: float,
    rms_norm_eps: float,
    prefix: str = "",
) -> torch.Tensor:
    """Run the fused megakernel for a target-verify step.

    ``model`` is the ``Glm5NextLinearAttention`` module.  ``hidden_states`` is
    ``[B*S, H]`` BF16 (the raw attention input, before any projection).
    Returns ``[B*S, H]``: the layer output, output projection included.

    ``intermediate_ssm`` must be the per-layer scratch of shape
    ``[spec_slots, S, N, V, K]``; its per-step snapshots are what
    ``update_mamba_state_after_mtp_verify`` commits after rejection sampling.
    """
    impl, _ = _import_kernel()
    weights = get_static_weights(model, prefix=prefix)

    batch_size = hidden_states.shape[0] // seq_len
    device = hidden_states.device
    batched = hidden_states.reshape(batch_size, seq_len, -1).contiguous()

    # A fresh verify starts from the committed history, so every request claims
    # all S proposals; rejection sampling trims afterwards.
    accepted = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    conv_accepted = accepted.clone()

    ssm_indices = build_verify_indices(intermediate_state_indices, batch_size, seq_len)
    # [spec_slots, S, N, V, K] flattens to the kernel's [R, N, V, K] pool.
    recurrent_pool = intermediate_ssm.reshape(-1, *intermediate_ssm.shape[2:]).contiguous()

    return impl(
        batched,
        weights["qkv"],
        weights["decay_a"],
        weights["decay_b"],
        weights["beta"],
        weights["out_gate"],
        weights["out_norm"],
        weights["o_proj"],
        weights["conv"],
        _conv_state_view(conv_states),
        recurrent_pool,
        conv_state_indices[:batch_size].to(torch.int32).contiguous(),
        ssm_indices,
        conv_accepted.to(torch.int32).contiguous(),
        accepted.to(torch.int32).contiguous(),
        weights["a_log"],
        weights["dt_bias"],
        float(scale),
        float(model.attn.lower_bound),
        float(rms_norm_eps),
    ).reshape(hidden_states.shape[0], -1)


def export_all() -> None:
    """Precompile all supported S variants (used by warmup / tests)."""
    _, export = _import_kernel()
    export()


__all__ = [
    "SUPPORTED_SEQ_LENS",
    "is_enabled",
    "covered",
    "prepare_static_weights",
    "get_static_weights",
    "build_verify_indices",
    "run_verify",
    "export_all",
]
