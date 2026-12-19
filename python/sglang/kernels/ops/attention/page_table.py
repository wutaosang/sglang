"""Build the decode page table straight out of ``req_to_token``.

The eager/replay metadata built the table as

    token_table = req_to_token[rows, :L]
    page_table  = (token_table[:, ::P] // P).to(torch.int32)

which materialises a ``[bs, L]`` int64 gather (``L`` is the batch's longest KV
length, up to the pool width), slices it every ``P`` columns, divides and casts.
Only ``ceil(L / P)`` columns survive, i.e. ~1% of the traffic, and on Ascend the
gather alone is the dominant cost of the pre-forward metadata step.

This kernel reads exactly the ``num_pages`` columns it writes.  It is a pure
element-wise map over ``[bs, num_pages]`` and keeps torch's floor-division
semantics for negative slots.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _page_table_kernel(
    table_ptr,
    rows_ptr,
    out_ptr,
    row_stride,
    out_stride,
    n_rows,
    num_pages,
    page_size,
    BLOCK: tl.constexpr,
):
    row_i = tl.program_id(0)
    pid = tl.program_id(1)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < num_pages

    row = tl.load(rows_ptr + row_i).to(tl.int64)
    row = tl.where(row < 0, row + n_rows, row)  # torch wrap-around
    slot = tl.load(
        table_ptr + row * row_stride + cols.to(tl.int64) * page_size,
        mask=mask,
        other=0,
    ).to(tl.int64)
    pages = slot // page_size
    # ``//`` truncates toward zero; torch's floor division rounds down.
    rem = slot - pages * page_size
    pages = tl.where((rem != 0) & (slot < 0), pages - 1, pages)
    tl.store(out_ptr + row_i.to(tl.int64) * out_stride + cols, pages.to(tl.int32), mask=mask)


def build_page_table(
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    kv_len: int,
    page_size: int,
    out: torch.Tensor = None,
    out_stride: int = None,
    block: int = 256,
) -> torch.Tensor:
    """``(req_to_token[rows, :kv_len][:, ::page_size] // page_size).int()``.

    ``out`` may be a wider buffer (e.g. a graph runner's fixed page table); the
    writes then use ``out_stride`` as its row stride and only the first
    ``ceil(kv_len / page_size)`` columns are touched.
    """
    if rows.numel() == 0:
        width = max(1, min(int(kv_len), req_to_token.shape[1]))
        num_pages = max((width + page_size - 1) // page_size, 1)
        if out is None:
            return torch.empty(
                (0, num_pages), dtype=torch.int32, device=req_to_token.device
            )
        return out

    width = max(1, min(int(kv_len), req_to_token.shape[1]))
    num_pages = max((width + page_size - 1) // page_size, 1)
    if out is None:
        out = torch.empty(
            (rows.numel(), num_pages), dtype=torch.int32, device=req_to_token.device
        )
        out_stride = num_pages
    elif out_stride is None:
        out_stride = out.stride(0)

    _page_table_kernel[(rows.numel(), triton.cdiv(num_pages, block))](
        req_to_token,
        rows,
        out,
        req_to_token.stride(0),
        out_stride,
        req_to_token.shape[0],
        num_pages,
        int(page_size),
        BLOCK=block,
    )
    return out


@triton.jit
def _gather_cols_kernel(
    table_ptr,
    rows_ptr,
    cols_ptr,
    out_ptr,
    row_stride,
    out_stride,
    n_rows,
    table_cols,
    n_cols,
    BLOCK: tl.constexpr,
):
    row_i = tl.program_id(0)
    pid = tl.program_id(1)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    mask = j < n_cols

    row = tl.load(rows_ptr + row_i).to(tl.int64)
    row = tl.where(row < 0, row + n_rows, row)
    col = tl.load(cols_ptr + j, mask=mask, other=0).to(tl.int64)
    col = tl.where(col < 0, col + table_cols, col)
    val = tl.load(table_ptr + row * row_stride + col, mask=mask, other=0)
    tl.store(
        out_ptr + row_i.to(tl.int64) * out_stride + j,
        val.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def gather_rows_at(
    table: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    out: torch.Tensor,
    out_stride: int = None,
    block: int = 4096,
) -> torch.Tensor:
    """``out[b, j] = table[rows[b], cols[j]]`` without the index broadcast.

    ``table[rows[:, None].expand(bs, N), cols]`` materialises an ``[bs, N]``
    int64 index tensor; for a graph-width table (``N`` in the hundreds of
    thousands) that copy dominates the gather it feeds.
    """
    if out_stride is None:
        out_stride = out.stride(0)
    n_cols = cols.numel()
    _gather_cols_kernel[(rows.numel(), triton.cdiv(max(n_cols, 1), block))](
        table,
        rows,
        cols,
        out,
        table.stride(0),
        out_stride,
        table.shape[0],
        table.shape[1],
        n_cols,
        BLOCK=block,
    )
    return out


@triton.jit
def _stride_div_kernel(
    src_ptr,
    out_ptr,
    row_stride,
    out_stride,
    n_out,
    col_stride,
    divisor,
    BLOCK: tl.constexpr,
):
    row_i = tl.program_id(0)
    pid = tl.program_id(1)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    mask = j < n_out

    off = j.to(tl.int64) * col_stride
    val = tl.load(src_ptr + row_i.to(tl.int64) * row_stride + off, mask=mask, other=0)
    val = val.to(tl.int64)
    res = val // divisor
    rem = val - res * divisor
    res = tl.where((rem != 0) & (val < 0), res - 1, res)
    tl.store(
        out_ptr + row_i.to(tl.int64) * out_stride + j,
        res.to(tl.int32),
        mask=mask,
    )


def div_stride_to_int32(
    src: torch.Tensor,
    out: torch.Tensor,
    col_stride: int,
    divisor: int,
    block: int = 4096,
) -> torch.Tensor:
    """``out[b, j] = src[b, j * col_stride] // divisor`` (int32 result).

    Fuses the wide ``src // ratio`` + every-``k``-th slice + ``// k`` +
    int32 cast used to build the CSA block / indexer page tables, so the
    full-width int64 intermediates at ``src``'s width never materialise.
    """
    n_out = out.shape[1]
    _stride_div_kernel[(src.shape[0], triton.cdiv(max(n_out, 1), block))](
        src,
        out,
        src.stride(0),
        out.stride(0),
        n_out,
        int(col_stride),
        int(divisor),
        BLOCK=block,
    )
    return out


@triton.jit
def _csa_decode_tables(
    src,
    reqs,
    slots,
    blocks,
    blocks_q,
    pages,
    pages_q,
    src_stride,
    src_rows,
    src_width,
    width,
    page_width,
    block_tiles,
    RATIO_LOG: tl.constexpr,
    PAGE_LOG: tl.constexpr,
    DN: tl.constexpr,
    TILE: tl.constexpr,
    SHARED_PAGES: tl.constexpr,
):
    b = tl.program_id(0)
    pid = tl.program_id(1)
    row = tl.load(reqs + b).to(tl.int64)
    row = tl.where(row < 0, row + src_rows, row)
    # The narrow indexer table samples only the first block of each page.
    # Re-read those slots to avoid a global barrier between the two grids.
    if SHARED_PAGES:
        # Compile out all block stores: shared SFA has no slots buffer.
        is_page: tl.constexpr = True
        tile = pid
    else:
        is_page = pid >= block_tiles
        tile = tl.where(is_page, pid - block_tiles, pid)
    j = tile * TILE + tl.arange(0, TILE)
    mask = j < tl.where(is_page, page_width, width)
    block = tl.where(is_page, j << PAGE_LOG, j)
    col = tl.minimum(((block + 1) << RATIO_LOG) - 1, src_width - 1)
    val = tl.load(src + row * src_stride + col, mask=mask, other=0).to(tl.int64)
    # Signed arithmetic shifts also floor negative padding sentinels.
    bid = val >> RATIO_LOG
    if is_page:
        page = (bid >> PAGE_LOG).to(tl.int32)
        tl.store(pages + b * page_width + j, page, mask=mask)
        if DN > 1:
            for q in tl.static_range(DN):
                tl.store(pages_q + (b * DN + q) * page_width + j, page, mask=mask)
    else:
        tl.store(slots + b * width + j, val, mask=mask)
        tl.store(blocks + b * width + j, bid.to(tl.int32), mask=mask)
        if DN > 1:
            for q in tl.static_range(DN):
                tl.store(
                    blocks_q + (b * DN + q) * width + j, bid.to(tl.int32), mask=mask
                )


def try_decode_tables(
    meta, src, ratio, page_size, *, reqs=None, shared_pages=False, request_only=False
):
    """Build non-DCP tables in place, emitting only page ids for shared SFA."""
    bs, dn, width = meta.bs, meta.dn, meta.max_nblk
    if (
        not 1 <= dn <= 16
        or width <= 0
        or src.stride(1) != 1
        or min(ratio, page_size) <= 0
        or ratio & (ratio - 1)
        or page_size & (page_size - 1)
        or ratio != meta.ratio
    ):
        return False
    # With shared P128 pages, both score and SFA use [B,P] + row_request.
    # Specialize the store loop away without changing the actual query count.
    if request_only and shared_pages:
        dn = 1
    npages = triton.cdiv(width, page_size)

    def alloc(old, rows, cols, dtype=torch.int32):
        if old is None or old.shape != (rows, cols):
            return torch.empty((rows, cols), dtype=dtype, device=src.device)
        return old

    meta.block_table = alloc(meta.block_table, bs, npages)
    meta.block_table_q = (
        meta.block_table if dn == 1 else alloc(meta.block_table_q, bs * dn, npages)
    )
    tile = 2048
    if shared_pages:
        meta.csa_block_table = meta.block_table
        meta.csa_block_table_q = meta.block_table_q
        block_tiles = 0
    else:
        meta.comp_slots = alloc(meta.comp_slots, bs, width, torch.int64)
        meta.csa_block_table = alloc(meta.csa_block_table, bs, width)
        meta.csa_block_table_q = (
            meta.csa_block_table
            if dn == 1
            else alloc(meta.csa_block_table_q, bs * dn, width)
        )
        block_tiles = triton.cdiv(width, tile)
    _csa_decode_tables[(bs, block_tiles + triton.cdiv(npages, tile))](
        src,
        meta.reqs if reqs is None else reqs,
        meta.comp_slots,
        meta.csa_block_table,
        meta.csa_block_table_q,
        meta.block_table,
        meta.block_table_q,
        src.stride(0),
        src.shape[0],
        src.shape[1],
        width,
        npages,
        block_tiles,
        ratio.bit_length() - 1,
        page_size.bit_length() - 1,
        dn,
        tile,
        shared_pages,
    )
    return True
