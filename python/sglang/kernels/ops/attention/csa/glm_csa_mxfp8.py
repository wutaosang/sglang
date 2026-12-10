"""MXFP8 packing helpers for the GLM-CSA KV caches.

GLM-CSA's compressed KV and raw window are MLA-style shared rows (no head
dimension), so a packed row is simply

    row = [ fp8_e4m3 data : D bytes | E8M0 block scales : D/mx_block bytes ]

with one E8M0 (power-of-two) scale per ``mx_block`` (default 32) elements.
Unlike the MHA unified pool, which keeps data and scales as two parts of one
slot entry, GLM-CSA concatenates them into a single row: the SFA operator
gathers a whole row in one page-table hop and reads both payload and scales
from it.

These helpers are pure torch so they run on NPU (``torch.exp2`` instead of an
integer ``<< 23`` bitcast, which lowers to a pathologically slow path there).
"""

from __future__ import annotations

import os

import torch

E4M3_MAX = 448.0
E8M0_NAN = 255
DEFAULT_MX_BLOCK = 32

# Master switch for the MXFP8-MQA indexer path.  On by default: the 132B row
# store format (``[128B e4m3 payload | 4B E8M0 scales]`` per block) and the
# ``mxfp8_mqa`` scorer are the intended serving path.  It requires
# ``--page-size = 128 * compress_ratio`` (256 at ratio 2) so a request's 128
# compressed blocks are page-contiguous; set ``--page-size`` accordingly.
# Set to ``0`` / ``false`` to fall back to the bf16 ``lightning_indexer`` cache
# and scorer.
INDEXER_P128_ENV = "SGLANG_GLM_CSA_INDEXER_P128"


def indexer_p128_enabled() -> bool:
    """Whether the GLM-CSA indexer K cache uses the MXFP8 132B row layout.

    Reads ``SGLANG_GLM_CSA_INDEXER_P128``; it defaults to on, so only an
    explicit ``0`` / ``false`` / ``no`` disables it.  When on,
    ``csa_idx_comp_kv`` stores ``[rows, D + D/mx_block]`` uint8 rows (one block
    per row: ``128B e4m3 payload | 4B E8M0 scales``, no interleaving) and the
    scorer goes through ``mxfp8_mqa``; when off it keeps the bf16
    ``[rows, D]`` layout the ``lightning_indexer`` path consumes.
    """
    raw = os.environ.get(INDEXER_P128_ENV)
    if raw is None:
        return True
    return raw.lower() in ("1", "true", "yes")


def mx_row_width(dim: int, mx_block: int = DEFAULT_MX_BLOCK) -> int:
    """Packed row width: ``dim`` data bytes + ``dim/mx_block`` scale bytes."""
    if dim % mx_block != 0:
        raise ValueError(f"head dim {dim} must be a multiple of mx_block {mx_block}")
    return dim + dim // mx_block


def _e8m0_to_f32(e: torch.Tensor) -> torch.Tensor:
    """E8M0 byte -> float32 power of two (255 -> NaN, 0 -> 2^-126).

    ``e == 0`` maps to the smallest normal (``2^-126``) rather than a true
    zero, matching the pool's convention that a zero scale never zeroes a row.
    """
    e = e.to(torch.int32)
    scale = torch.exp2(e.to(torch.float32) - 127.0)
    scale = torch.where(e == 0, torch.full_like(scale, 2.0 ** -126), scale)
    scale = torch.where(e == E8M0_NAN, torch.full_like(scale, float("nan")), scale)
    return scale


def mx_quant_rows(rows: torch.Tensor, mx_block: int = DEFAULT_MX_BLOCK) -> torch.Tensor:
    """Quantize bf16/fp32 rows ``[..., D]`` to packed ``uint8 [..., D + D/mx_block]``.

    Per block: ``scale = 2^(ceil(log2(amax/448)) + 127)`` clamped to the E8M0
    range, payload ``clamp(x / scale, -448, 448)`` cast to e4m3.
    """
    if rows.shape[-1] % mx_block != 0:
        raise ValueError("row dim must be a multiple of mx_block")
    x = rows.float()
    lead = x.shape[:-1]
    dim = x.shape[-1]
    nb = dim // mx_block
    blocks = x.reshape(*lead, nb, mx_block)

    amax = blocks.abs().amax(dim=-1).clamp_min(1e-30)
    scale_biased = torch.ceil(torch.log2(amax / E4M3_MAX)) + 127.0
    scale_biased = scale_biased.clamp(0.0, 254.0)
    descale = torch.exp2(scale_biased - 127.0)

    xq = (blocks / descale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
    xq = xq.to(torch.float8_e4m3fn).view(torch.uint8).reshape(*lead, dim)
    sf = scale_biased.to(torch.uint8)
    # Write payload and scales into one preallocated row instead of
    # ``torch.cat``: the concat lowers to a TensorMove kernel (the largest
    # single small op in the prefill profile), while two slice copies reuse
    # the destination in place.
    out = torch.empty(
        *lead, dim + nb, dtype=torch.uint8, device=rows.device
    )
    out[..., :dim].copy_(xq)
    out[..., dim:].copy_(sf)
    return out


def mx_dequant_rows(
    packed: torch.Tensor,
    dim: int,
    mx_block: int = DEFAULT_MX_BLOCK,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack ``uint8 [..., D + D/mx_block]`` to ``dtype`` rows ``[..., D]``.

    ``dim`` is the logical head dimension (the packed width alone cannot
    distinguish it from the scale tail without it).
    """
    if packed.dtype != torch.uint8:
        raise ValueError("packed rows must be uint8")
    nb = dim // mx_block
    if packed.shape[-1] != dim + nb:
        raise ValueError(
            f"packed width {packed.shape[-1]} != {dim} + {nb} scale bytes"
        )
    lead = packed.shape[:-1]
    data = packed[..., :dim].view(torch.float8_e4m3fn).float().reshape(
        *lead, nb, mx_block
    )
    scale = _e8m0_to_f32(packed[..., dim:]).unsqueeze(-1)
    return (data * scale).reshape(*lead, dim).to(dtype)
