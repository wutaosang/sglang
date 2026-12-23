"""K-dimension padding for asymmetric KDA heads on Ascend.

Kimi-K3.2-Flash uses KDA with ``head_k_dim=64`` and ``head_v_dim=128``.  The
Ascend ``chunk_kda_fwd`` kernel's compiled fast path only accepts
``K == V == 128`` (the configuration used by Kimi-K3); the generic path used
for ``K=64, V=128`` currently times out on device.

This adapter pads the K dimension of q/k/g and the V-first state to 128 with
zeros, runs the known-good ``K == V == 128`` path, and slices the persistent
state back to 64 before writing it to SGLang's cache pool.  Mathematically the
zero padded K channels contribute nothing (zero query/key and a zero state row),
while the original ``scale = head_k_dim ** -0.5`` must be preserved.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def kda_k_padding_target(head_k_dim: int, head_v_dim: int) -> Optional[int]:
    """Return the padded K dimension, or ``None`` when no padding is needed.

    Padding is intentionally limited to the shape the Ascend kernel fast path
    supports (``K == V == 128``).  Other asymmetric shapes keep the existing
    generic path instead of being silently approximated.
    """

    if head_k_dim < head_v_dim and head_v_dim == 128:
        return head_v_dim
    return None


def pad_last_dim(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Right-pad ``tensor``'s last dimension with zeros to ``target_dim``."""

    pad = target_dim - tensor.shape[-1]
    if pad < 0:
        raise ValueError(
            f"cannot pad last dimension {tensor.shape[-1]} down to {target_dim}"
        )
    if pad == 0:
        return tensor
    return F.pad(tensor, (0, pad))


def pad_kda_state(
    state: torch.Tensor, target_k_dim: int, *, state_v_first: bool
) -> torch.Tensor:
    """Pad the K dimension of a KDA recurrent state with zeros."""

    if state_v_first:
        return pad_last_dim(state, target_k_dim)
    pad = target_k_dim - state.shape[-2]
    if pad < 0:
        raise ValueError(
            f"cannot pad K dimension {state.shape[-2]} down to {target_k_dim}"
        )
    if pad == 0:
        return state
    return F.pad(state, (0, 0, 0, pad))


def slice_kda_state(
    state: torch.Tensor, target_k_dim: int, *, state_v_first: bool
) -> torch.Tensor:
    """Drop the K padding from a KDA recurrent state or intermediate state."""

    if state_v_first:
        return state[..., :target_k_dim].contiguous()
    return state[..., :target_k_dim, :].contiguous()
