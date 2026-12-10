"""Tensor interface to the TileLang Ascend MXFP8 MQA kernels; no native/CPU fallback."""

import math
import struct
from dataclasses import dataclass
from importlib import import_module
from numbers import Real

import torch


def _tensor(x, name, shape, dtype, device, *, contiguous=True):
    if not isinstance(x, torch.Tensor) or tuple(x.shape) != tuple(shape):
        raise ValueError(f"{name}: expected tensor of shape {tuple(shape)}")
    if x.dtype != dtype or x.device != device or x.layout != torch.strided:
        raise ValueError(
            f"{name}: expected strided {dtype} on {device}, got {x.dtype} on {x.device}"
        )
    if contiguous and not x.is_contiguous():
        raise ValueError(f"{name}: expected contiguous storage")
    return x


def _nat(x, name):
    if type(x) is not int or x < 0:
        raise ValueError(f"{name} must be a nonnegative Python int")
    return x


def _npu(device):
    if device.type != "npu":
        raise ValueError("expected Ascend NPU tensors; no CPU or native fallback")


def _weight_factor(weights, scale):
    if weights.dtype == torch.float32:
        if scale is not None:
            raise ValueError("FP32 weights are already effective; omit weight_scale")
        return False, 1.0
    if (
        weights.dtype != torch.bfloat16
        or not isinstance(scale, Real)
        or isinstance(scale, bool)
    ):
        raise ValueError(
            "expected BF16 weights plus a finite host weight_scale, or effective FP32 weights"
        )
    try:
        factor = struct.unpack("f", struct.pack("f", scale))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("weight_scale outside FP32 range") from exc
    if not math.isfinite(factor):
        raise ValueError("weight_scale must be finite in FP32")
    return True, factor


def _planes(sf, n, device, name):
    if not isinstance(sf, torch.Tensor) or sf.dtype not in (torch.int16, torch.uint16):
        raise ValueError(
            f"{name}: use packed int16/uint16 storage, not floating scales"
        )
    if sf.shape == (2, n) and sf.is_contiguous():
        planes = sf
    elif sf.shape == (n, 2) and sf.T.is_contiguous():
        planes = sf.T
    else:
        raise ValueError(
            f"{name}: expected contiguous [2,{n}] planes or their transpose; prepare scales explicitly"
        )
    return _tensor(planes, name, (2, n), sf.dtype, device).view(torch.uint16)


def pack_scale_planes(words):
    """Explicit lossless preprocessing: [...,2] packed SF words -> contiguous [2,N]."""
    if (
        not isinstance(words, torch.Tensor)
        or words.dtype not in (torch.int16, torch.uint16)
        or words.shape[-1:] != (2,)
    ):
        raise ValueError("expected [...,2] int16/uint16 packed E8M0 words")
    return words.reshape(-1, 2).T.contiguous().view(torch.uint16)


def _common(q, q_scale, weights, scale, grid, width):
    if type(grid) is not int or grid not in (8, 16, 32):
        raise ValueError("grid must be 8, 16 or 32")
    _nat(width, "width")
    if q.ndim not in (3, 4) or q.shape[1:] not in ((64, 128), (1, 64, 128)):
        raise ValueError("q: expected [rows,64,128] or [rows,1,64,128]")
    rows = q.shape[0]
    _tensor(q, "q", q.shape, torch.float8_e4m3fn, q.device)
    _npu(q.device)
    fused, factor = _weight_factor(weights, scale)
    _tensor(weights, "weights", (rows, 64), weights.dtype, q.device)
    qs = _planes(q_scale, rows * 64, q.device, "q_scale")
    return q.view(rows * 64, 128), qs, fused, factor


def _size_guard(rows, keys, width):
    # Generated element indices use int32.  The largest contractual output fits.
    pitch = (width + 127) // 128 * 128
    if max(rows * 64 * 128, keys * 128, rows * pitch, pitch) > 2**31 - 1:
        raise ValueError("shape exceeds int32 kernel indexing")
    return pitch


def _output(q, rows, pitch, out):
    if out is None:
        return torch.empty((rows, pitch), dtype=torch.float32, device=q.device)
    return _tensor(out, "out", (rows, pitch), torch.float32, q.device)


def _check_storage(outputs, inputs):
    # Reject overlapping writable storage. Disjoint allocations/views are fine.
    ranges = []
    for t in inputs + outputs:
        if not t.numel():
            ranges.append((0, 0))
            continue
        addr = t.data_ptr()
        ranges.append((addr, addr + t.numel() * t.element_size()))
    for i in range(len(inputs), len(ranges)):
        a, b = ranges[i]
        if any(a < d and c < b for c, d in ranges[:i]):
            raise ValueError("writable output/workspace overlaps another tensor")


@dataclass(frozen=True)
class PagedWorkspace:
    key_words: torch.Tensor
    scale_planes: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor


def alloc_paged_workspace(block_table, rows):
    """Allocate reusable scratch; no inputs are unpacked until score_paged is called."""
    _nat(rows, "rows")
    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        raise ValueError("block_table: expected [requests,page_slots] int32")
    slots = block_table.numel() * 128
    _size_guard(rows, slots, 0)
    dev = block_table.device
    _npu(dev)
    return PagedWorkspace(
        torch.empty((slots, 32), device=dev, dtype=torch.int32),
        torch.empty((2, slots), device=dev, dtype=torch.uint16),
        torch.empty(rows, device=dev, dtype=torch.int32),
        torch.empty(rows, device=dev, dtype=torch.int32),
    )


def _validate_pages(table, req, lengths, npages, width):
    nreq, tw = table.shape
    limits = [0] * nreq
    for r, n in zip(req.tolist(), lengths.tolist()):
        if not (0 <= r < nreq and 0 <= n <= min(width, tw * 128)):
            raise ValueError("invalid request index, row length or output width")
        limits[r] = max(limits[r], (n + 127) // 128)
    for row, limit in zip(table.tolist(), limits):
        if any(not 0 <= p < npages for p in row[:limit]):
            raise ValueError("visible logical page is not mapped to a physical page")


_PREFILL = {
    (4096, 2048): "short_paired_bands",
    (8192, 4096): "short_paired_bands",
    (16384, 8192): "half_paired",
    (16384, 63488): "pair_reuse",
}


def select_schedule(rows, width, *, mode="auto"):
    """Choose by total query rows and output width in compressed keys."""
    if mode == "auto":
        return _PREFILL.get((rows, width), "score")
    if mode == "prefill":
        return _PREFILL.get((rows, width), "short_paired_bands")
    if mode == "decode":
        return "score"
    if mode == "decode_reuse" and (rows, width) == (6, 65536):
        return "decode_reuse"
    raise ValueError(
        "expected auto, prefill, decode or decode_reuse (B1 Q6 width 65536)"
    )


def _launch(schedule, rows, keys, width, grid, fused, args):
    if schedule in ("score", "decode_reuse"):
        module = import_module("." + schedule, __package__)
        kernel = module.compiled_runtime(rows, keys, width, grid, fused)
    else:
        module = import_module(".prefill_" + schedule, __package__)
        kernel = module.compiled_dynamic(grid, fused)
    kernel(*args)


def score_contiguous(
    q,
    q_scale,
    k,
    k_scale,
    weights,
    starts,
    ends,
    *,
    width,
    grid,
    weight_scale=None,
    out=None,
    check_metadata=True,
    mode="auto",
):
    """Absolute K bounds [starts, ends) per row. Only the local visible prefix is valid."""
    q2, qs, fused, factor = _common(q, q_scale, weights, weight_scale, grid, width)
    rows, dev = len(q), q.device
    if k.ndim != 2:
        raise ValueError("k: expected [keys,128]")
    keys = len(k)
    _tensor(k, "k", (keys, 128), torch.float8_e4m3fn, dev)
    ks = _planes(k_scale, keys, dev, "k_scale")
    _tensor(starts, "starts", (rows,), torch.int32, dev)
    _tensor(ends, "ends", (rows,), torch.int32, dev)
    schedule = select_schedule(rows, width, mode=mode)
    if schedule == "decode_reuse" and (
        not check_metadata or len(set(starts.tolist())) != 1
    ):
        raise ValueError("decode_reuse requires checked Q6 rows sharing one K start")
    if check_metadata and any(
        not (0 <= a <= b <= keys and b - a <= width)
        for a, b in zip(starts.tolist(), ends.tolist())
    ):
        raise ValueError("invalid row bounds or width smaller than a visible row")
    pitch = _size_guard(rows, keys, width)
    y = _output(q, rows, pitch, out)
    _check_storage([y], [q2, k, qs, ks, weights, starts, ends])
    if rows and width and keys:
        _launch(
            schedule,
            rows,
            keys,
            width,
            grid,
            fused,
            (q2, k, qs, ks, weights, starts, ends, y, factor),
        )
    return y[:, :width]


def score_paged(
    q,
    q_scale,
    fused_cache,
    weights,
    block_table,
    row_request,
    visible,
    *,
    width,
    grid,
    weight_scale=None,
    out=None,
    workspace=None,
    check_metadata=True,
    mode="auto",
):
    """Unpack 132B-row pages on every call, then score within the current stream."""
    if mode == "decode_reuse":
        raise ValueError("decode_reuse is available only for contiguous K")
    from . import paged

    q2, qs, fused, factor = _common(q, q_scale, weights, weight_scale, grid, width)
    rows, dev = len(q), q.device
    if fused_cache.ndim != 4 or block_table.ndim != 2:
        raise ValueError(
            "expected native 132B-row cache and a request-level 2D block_table"
        )
    pages, (nreq, tw) = len(fused_cache), block_table.shape
    _tensor(fused_cache, "fused_cache", (pages, 128, 1, 132), torch.uint8, dev)
    _tensor(block_table, "block_table", (nreq, tw), torch.int32, dev)
    _tensor(row_request, "row_request", (rows,), torch.int32, dev)
    _tensor(visible, "visible", (rows,), torch.int32, dev)
    slots = nreq * tw * 128
    schedule = select_schedule(rows, width, mode=mode)
    if pages * 4224 > 2**31 - 1:
        raise ValueError("page cache exceeds int32 gather indexing")
    pitch = _size_guard(rows, slots, width)
    if check_metadata:
        _validate_pages(block_table, row_request, visible, pages, width)
    y = _output(q, rows, pitch, out)
    args = [q2, qs, fused_cache, weights, block_table, row_request, visible]
    if not (rows and width and pages and slots):
        _check_storage([y], args)
        return y[:, :width]
    cache = fused_cache.view(torch.int32).view(pages, 4224)
    ws = alloc_paged_workspace(block_table, rows) if workspace is None else workspace
    if not isinstance(ws, PagedWorkspace):
        raise TypeError("workspace must be a PagedWorkspace")
    kw = _tensor(ws.key_words, "key_words", (slots, 32), torch.int32, dev)
    ks = _tensor(ws.scale_planes, "scale_planes", (2, slots), torch.uint16, dev)
    a = _tensor(ws.starts, "workspace.starts", (rows,), torch.int32, dev)
    b = _tensor(ws.ends, "workspace.ends", (rows,), torch.int32, dev)
    _check_storage([y, kw, ks, a, b], args)
    if schedule == "score":
        gather = paged.compiled(nreq, pages, tw, rows, grid)
    else:
        gather = paged.compiled_dynamic(grid)
    gather(cache, block_table, row_request, visible, kw, ks, a, b)
    _launch(
        schedule,
        rows,
        slots,
        width,
        grid,
        fused,
        (
            q2,
            kw.view(torch.float8_e4m3fn).view(slots, 128),
            qs,
            ks,
            weights,
            a,
            b,
            y,
            factor,
        ),
    )
    return y[:, :width]
