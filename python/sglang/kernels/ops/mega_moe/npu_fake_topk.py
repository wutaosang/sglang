"""Apply the precomputed Ascend MegaMoE probe routes in the symmetric buffer."""

import triton
import triton.language as tl


@triton.jit
def _apply_fake_topk_kernel(Ids, Table, n, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < n
    ids = tl.load(Ids + pos, mask, -1)
    fake = tl.load(Table + pos, mask, -1)
    # Preserve individual invalid slots, including rejected draft tokens.
    tl.store(Ids + pos, tl.where(ids < 0, -1, fake), mask)


def apply_fake_topk_(ids, table, num_tokens):
    """Replace active rows in place, leaving the unused workspace tail untouched."""
    if (
        ids.ndim != 2
        or table.ndim != 2
        or ids.shape[1] != table.shape[1]
        or not 0 <= num_tokens <= min(ids.shape[0], table.shape[0])
        or not ids.is_contiguous()
        or not table.is_contiguous()
        or ids.device != table.device
        or ids.dtype != table.dtype
    ):
        raise ValueError("Invalid MegaMoE fake TopK workspace or table")
    n = num_tokens * ids.shape[1]
    if n:
        block = 128
        _apply_fake_topk_kernel[(triton.cdiv(n, block),)](ids, table, n, block)
