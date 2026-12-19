# SPDX-License-Identifier: Apache-2.0
"""Batched zeroing of exclusive compressed rows on a fake NPU worker."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def _zero_csa_rows(desc, rows, n, BLOCK_ROWS: tl.constexpr, BLOCK_BYTES: tl.constexpr):
    # Target and draft layers have separate allocations. Packed KV and
    # indexer rows also have different byte widths (e.g. 528 and 132).
    d = tl.program_id(1) * 3
    base = tl.cast(tl.load(desc + d), tl.pointer_type(tl.uint8))
    limit = tl.load(desc + (d + 1))
    stride = tl.load(desc + (d + 2))
    i = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row = tl.load(rows + i, mask=i < n, other=-1)
    col = tl.arange(0, BLOCK_BYTES)
    offsets = row[:, None] * stride + col[None, :]
    valid = ((row >= 0) & (row < limit))[:, None] & (col[None, :] < stride)
    tl.store(base + offsets, 0, mask=valid)


def _descriptor(buffers):
    return torch.tensor(
        [(t.data_ptr(), t.size(0), t.size(1) * t.element_size()) for t in buffers],
        dtype=torch.int64,
        device=buffers[0].device,
    )


class CsaRowClear:
    def __init__(self, buffers):
        # Compile and verify masked stores, including unaligned MXFP8 rows,
        # on scratch memory before handing the kernel real pool addresses.
        device = buffers[0].device
        widths = sorted({t.size(1) * t.element_size() for t in buffers})
        self.width = triton.next_power_of_2(max(widths))
        scratch = [
            torch.full((24, w), 91, device=device, dtype=torch.uint8) for w in widths
        ]
        self.desc = _descriptor(scratch)
        ids = [1, 4, 7, 8, 9, 13, 14, 17, 21, 22]
        self(torch.tensor(ids, dtype=torch.int64, device=device))
        for buf in scratch:
            expected = torch.full(buf.shape, 91, dtype=torch.uint8, device="cpu")
            expected[ids] = 0
            if not torch.equal(buf.cpu(), expected):
                raise RuntimeError("CSA fused row clear failed its startup check")
        # FakeCsaCache owns these buffers for the lifetime of the descriptor.
        self.desc = _descriptor(buffers)

    def __call__(self, rows):
        grid = (triton.cdiv(rows.numel(), 8), self.desc.size(0))
        _zero_csa_rows[grid](self.desc, rows, rows.numel(), 8, self.width)
