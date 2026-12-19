"""Single-kernel Tensor interface to the TileLang Ascend MXFP8 MQA paged kernels.

Design guarantees on the default hot path (``check_metadata=False``, preallocated ``out``):
- Exactly ONE TileLang kernel launch per call (both Prefill and Decode, direct-paged 144B/132B).
- Native support for both BF16 (+ host ``weight_scale``) and effective FP32 weights across
  both Prefill and Decode paths.
- Decode supports two specialized regimes covering ``q_per_req`` in ``[1, 8]``:
    * ``q_per_req in (1, 2)`` (Memory-bound): ``decode_membound`` (Flat 1D persistent + 7-stage L1 fused ND2NZ ring + AIC ``l12ub`` + zero-``vgather2`` ``vdintlv`` SF pack + ``NOTALLOC_PW`` Y writeback).
    * ``q_per_req in [3, 8]`` (Compute-bound): ``decode_computebound`` (Flat 1D persistent + 4-stage L1 ring + exact odd-Q M64xN128 + adaptive CacheSF offload for Q=3,4).
- Prefill / ``q_per_req >= 9``: ``prefill`` (``mqa_prefill_kernel``).
- Ultra-lean Python dispatch: only routing-essential metadata checks run on the hot path;
  full tensor/stride/int32/aliasing/D2H metadata validations run when ``check_metadata=True``.
- Zero stray PyTorch compute/transpose/copy ops, zero H2D/D2H/D2D transfers, and zero
  cross-grid barriers (ACLGraph-capturable).
"""

import logging
import math
import os
import struct
from functools import lru_cache
from importlib import import_module
from numbers import Real

import torch

DECODE_MIN_Q = 1
DECODE_MEMBOUND_MAX_Q = 2
DECODE_MAX_Q = 8

_MODULES: dict[str, object] = {}


def _get_module(name):
    mod = _MODULES.get(name)
    if mod is None:
        mod = import_module(name, __package__)
        _MODULES[name] = mod
    return mod


def _tensor(x, name, shape, dtype, device, *, contiguous=True):
    if not isinstance(x, torch.Tensor) or x.shape != shape:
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


@lru_cache(maxsize=16)
def _query_device_cores(index):
    props = torch.npu.get_device_properties(index)
    cores = getattr(props, "cube_core_num", None)
    if cores is None:
        cores = getattr(props, "aicore_num", None)
    if cores is None or int(cores) < 1:
        raise RuntimeError(f"failed to query positive AI Cube core count for npu:{index}")
    return int(cores)


def _device_cores(device):
    index = torch.npu.current_device() if device.index is None else device.index
    return _query_device_cores(index)


def _resolve_grid(device, grid):
    if grid is None:
        return _device_cores(device)
    if type(grid) is not int or grid < 1:
        raise ValueError("grid must be a positive Python int or None")
    return grid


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


def _scales_fast(sf, n):
    """Hot-path zero-copy view of MXFP8 scales as row-major [n, 2] or planar [2, n] uint16."""
    dt = sf.dtype
    if dt == torch.uint8:
        if sf.ndim == 2:
            return sf.view(torch.uint16), True
        return sf.view(torch.uint16).view(n, 2), True
    if dt == torch.uint16 or dt == torch.int16:
        if sf.ndim == 2:
            s0, s1 = sf.shape
            if s0 == 2 and s1 == n and n != 1:
                return (sf if dt == torch.uint16 else sf.view(torch.uint16)), False
            if s0 == n and s1 == 2:
                if sf.stride(1) == 1:
                    return (sf if dt == torch.uint16 else sf.view(torch.uint16)), True
                t = sf.T
                return (t if dt == torch.uint16 else t.view(torch.uint16)), False
        return sf.view(torch.uint16).view(n, 2), True
    raise ValueError(
        f"scales: expected uint8 [...,4] or int16/uint16 packed scales, got {dt}"
    )


def _scales(sf, n, device, name):
    """Strict validation + zero-copy view for ``check_metadata=True`` and tests."""
    if not isinstance(sf, torch.Tensor):
        raise ValueError(f"{name}: expected torch.Tensor")
    if sf.device != device or sf.layout != torch.strided:
        raise ValueError(f"{name}: expected strided tensor on {device}")
    if sf.dtype == torch.uint8:
        if sf.ndim >= 1 and sf.shape[-1] == 4 and sf.numel() == n * 4 and sf.is_contiguous():
            return sf.view(torch.uint16).view(n, 2), True
        raise ValueError(f"{name}: uint8 scales must be contiguous [..., 4] with {n} vectors")
    if sf.dtype not in (torch.int16, torch.uint16):
        raise ValueError(
            f"{name}: expected uint8 [...,4] or int16/uint16 packed scales, got {sf.dtype}"
        )
    if sf.ndim >= 1 and sf.shape[-1] == 2 and sf.numel() == n * 2 and sf.is_contiguous():
        if sf.ndim == 2 and sf.shape == (2, n) and n != 1:
            return sf.view(torch.uint16), False
        return sf.view(torch.uint16).view(n, 2), True
    if sf.shape == (2, n) and sf.is_contiguous():
        return sf.view(torch.uint16), False
    if sf.shape == (n, 2) and sf.T.is_contiguous():
        return sf.T.view(torch.uint16), False
    raise ValueError(
        f"{name}: expected contiguous row-major [...,2] / [...,4](u8) or planar [2,{n}] scales"
    )


def _size_guard(rows, width):
    pitch = (width + 127) // 128 * 128
    if max(rows * 64 * 128, rows * pitch, pitch) > 2**31 - 1:
        raise ValueError("shape exceeds int32 kernel indexing")
    return pitch


def _output_checked(q, rows, pitch, out, *, strided_width=None):
    if out is None:
        return torch.empty((rows, pitch), dtype=torch.float32, device=q.device)
    if strided_width is not None:
        if (
            out.ndim != 2
            or out.stride(1) != 1
            or not strided_width <= out.shape[1] <= out.stride(0)
        ):
            raise ValueError(
                "strided out requires [rows, cols] with pitch >= cols >= width"
            )
        return _tensor(
            out, "out", (rows, out.shape[1]), torch.float32, q.device, contiguous=False
        )
    return _tensor(out, "out", (rows, pitch), torch.float32, q.device)


def _check_storage(outputs, inputs):
    ranges = []
    for t in inputs + outputs:
        if not t.numel():
            ranges.append((0, 0))
            continue
        addr = t.data_ptr()
        ranges.append(
            (
                addr,
                addr
                + (
                    1
                    + sum(
                        (n - 1) * stride
                        for n, stride in zip(t.shape, t.stride(), strict=True)
                    )
                )
                * t.element_size(),
            )
        )
    for i in range(len(inputs), len(ranges)):
        a, b = ranges[i]
        if any(a < d and c < b for c, d in ranges[:i]):
            raise ValueError("writable output overlaps another tensor")


def _validate_pages(table_rows, req_list, len_list, nreq, tw, npages, width):
    limits = [0] * nreq
    for r, n in zip(req_list, len_list):
        if not (0 <= r < nreq and 0 <= n <= min(width, tw * 128)):
            raise ValueError("invalid request index, row length or output width")
        limits[r] = max(limits[r], (n + 127) // 128)
    for row, limit in zip(table_rows, limits):
        if any(not 0 <= p < npages for p in row[:limit]):
            raise ValueError("visible logical page is not mapped to a physical page")


def _select_prefill(width):
    return "prefill"


def _decode_q_per_req(rows, num_requests):
    """Return valid decode ``q_per_req`` in ``[DECODE_MIN_Q, DECODE_MAX_Q]`` or ``None``."""
    if not rows or num_requests is None or num_requests <= 0:
        return None
    if rows % num_requests != 0:
        return None
    q_per_req = rows // num_requests
    if DECODE_MIN_Q <= q_per_req <= DECODE_MAX_Q:
        return q_per_req
    return None


@lru_cache(maxsize=1)
def _log_compute_fallback():
    logging.getLogger(__name__).info(
        "SGLANG_GLM_CSA_MQA_COMPUTEBOUND=0, using paged prefill scorer for Q3..8"
    )


def _decode_schedule_for_q(q_per_req, mode):
    if q_per_req is None:
        return None
    if q_per_req <= DECODE_MEMBOUND_MAX_Q:
        return "decode_membound"
    # Choose before launch: an AI Core exception cannot be retried in the
    # same context. Explicit decode remains available for isolated tests.
    if mode == "auto" and os.getenv("SGLANG_GLM_CSA_MQA_COMPUTEBOUND", "1") == "0":
        _log_compute_fallback()
        return "prefill"
    return "decode_computebound"


def select_schedule(
    rows, width, *, mode="auto", layout="paged", num_requests=None
):
    """Return the optimal dynamic single-kernel paged candidate for the workload regime."""
    if layout != "paged":
        raise ValueError("only paged layout is supported")
    if mode not in ("auto", "prefill", "decode"):
        raise ValueError("mode must be auto, prefill or decode")
    if mode == "prefill":
        return _select_prefill(width)
    q_per_req = _decode_q_per_req(rows, num_requests)
    if mode == "decode":
        if not width or q_per_req is None:
            raise ValueError(
                f"decode requires positive width and uniform q_per_req in [{DECODE_MIN_Q}, {DECODE_MAX_Q}]"
            )
        return _decode_schedule_for_q(q_per_req, mode)
    if width > 0 and q_per_req is not None:
        return _decode_schedule_for_q(q_per_req, mode)
    return _select_prefill(width)


def _decode_group_route(
    schedule, id_values, width, mode, check_metadata, q_per_req, *, valid_shape=True
):
    """Validate uniform-Q decode group eligibility without redundant host sync."""
    strict = mode == "decode"
    if valid_shape and q_per_req is not None:
        if not check_metadata:
            return schedule
        if all(
            len(set(id_values[i : i + q_per_req])) == 1
            for i in range(0, len(id_values), q_per_req)
        ):
            return schedule
    if strict:
        raise ValueError(
            f"decode requires nonempty storage, uniform q_per_req in [{DECODE_MIN_Q}, {DECODE_MAX_Q}], "
            "compatible dimensions, and a shared request ID per decode group"
        )
    return _select_prefill(width)


def _launch_paged(schedule, width, grid, fused, row_bytes, qs_row_major, args):
    q2, fused_cache, qs, block_table, row_request, visible, weights, y, factor = args
    pages = fused_cache.shape[0]
    if schedule == "decode_membound":
        nreq = block_table.shape[0]
        q_per_req = weights.shape[0] // nreq
        tiles = (width + 255) >> 8
        cache_full = fused_cache.view(torch.float8_e4m3fn).view(pages, 128, row_bytes)
        _get_module(".decode_membound").compiled(
            grid, q_per_req, fused, row_bytes, qs_row_major
        )(
            q2, cache_full, qs, block_table, row_request, visible, weights, y,
            factor, tiles,
        )
        return
    cache_k = fused_cache.view(torch.float8_e4m3fn).as_strided(
        (pages, 128, 128), (128 * row_bytes, row_bytes, 1)
    )
    cache_sf = fused_cache.view(torch.uint16).as_strided(
        (pages, 128, 2),
        (64 * row_bytes, row_bytes >> 1, 1),
        (fused_cache.storage_offset() >> 1) + 64,
    )
    if schedule == "decode_computebound":
        nreq = block_table.shape[0]
        q_per_req = weights.shape[0] // nreq
        tiles = (width + 255) >> 8
        _get_module(".decode_computebound").compiled(
            grid, q_per_req, fused, row_bytes, qs_row_major
        )(
            q2, cache_k, cache_sf, qs, block_table, row_request, visible, weights, y,
            factor, tiles,
        )
        return
    _get_module(".prefill").compiled(
        grid, fused, row_bytes, qs_row_major
    )(q2, cache_k, cache_sf, qs, block_table, row_request, visible, weights, y, factor)


def _score_paged_checked(
    q, q_scale, fused_cache, weights, block_table, row_request, visible,
    width, grid, weight_scale, out, mode,
):
    _nat(width, "width")
    if q.ndim not in (3, 4) or q.shape[1:] not in ((64, 128), (1, 64, 128)):
        raise ValueError("q: expected [rows,64,128] or [rows,1,64,128]")
    rows, dev = q.shape[0], q.device
    _tensor(q, "q", q.shape, torch.float8_e4m3fn, dev)
    _npu(dev)
    resolved_grid = _resolve_grid(dev, grid)
    fused, factor = _weight_factor(weights, weight_scale)
    _tensor(weights, "weights", (rows, 64), weights.dtype, dev)
    qs, qs_row_major = _scales(q_scale, rows * 64, dev, "q_scale")
    q2 = q.view(rows * 64, 128)
    if fused_cache.ndim != 4 or block_table.ndim != 2:
        raise ValueError(
            "expected native P128 cache [pages,128,1,144|132] and a request-level 2D block_table"
        )
    pages, (nreq, tw) = fused_cache.shape[0], block_table.shape
    row_bytes = fused_cache.shape[3]
    if row_bytes not in (132, 144):
        raise ValueError(
            f"fused_cache: expected row stride 144 (compressor r2.4) or 132, got {row_bytes}"
        )
    page_bytes = 128 * row_bytes
    _tensor(fused_cache, "fused_cache", (pages, 128, 1, row_bytes), torch.uint8, dev)
    _tensor(block_table, "block_table", (nreq, tw), torch.int32, dev, contiguous=False)
    if block_table.numel() and (
        block_table.stride(1) != 1 or block_table.stride(0) < tw
    ):
        raise ValueError("block_table needs unit column stride and nonoverlapping rows")
    _tensor(row_request, "row_request", (rows,), torch.int32, dev)
    _tensor(visible, "visible", (rows,), torch.int32, dev)

    req_list = row_request.tolist()
    vis_list = visible.tolist()
    table_rows = block_table.tolist()

    q_per_req = _decode_q_per_req(rows, nreq)
    schedule = select_schedule(
        rows, width, mode=mode, layout="paged", num_requests=nreq
    )
    if schedule in ("decode_membound", "decode_computebound"):
        schedule = _decode_group_route(
            schedule,
            req_list,
            width,
            mode,
            True,
            q_per_req,
            valid_shape=(
                q_per_req is not None
                and width <= tw * 128
                and 0 < pages * page_bytes < 2**31
            ),
        )
    if max(pages * page_bytes, nreq * tw) > 2**31 - 1:
        raise ValueError("page cache or table exceeds int32 indexing")
    pitch = _size_guard(rows, width)
    _validate_pages(table_rows, req_list, vis_list, nreq, tw, pages, width)
    y = _output_checked(
        q, rows, pitch, out, strided_width=width if width > 0 else None
    )
    _check_storage([y], [q2, qs, fused_cache, weights, block_table, row_request, visible])
    if rows and width and pages and nreq and tw:
        _launch_paged(
            schedule, width, resolved_grid, fused, row_bytes, qs_row_major,
            (q2, fused_cache, qs, block_table, row_request, visible, weights, y, factor),
        )
    return y if y.shape[1] == width else y[:, :width]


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
    grid=None,
    weight_scale=None,
    out=None,
    check_metadata=False,
    mode="auto",
):
    """Single-kernel direct-paged MQA scoring for both Prefill and Decode.

    Reads compressor P128 cache ``[pages, 128, 1, 144]`` (or unpadded ``132``) directly
    via MTE2 strided ND->NZ and DN->NZ with zero gather kernel, zero workspace, and
    minimal CPU hot-path overhead under default ``check_metadata=False``.
    Supports both BF16 (with host ``weight_scale``) and effective FP32 weights across
    Prefill and Decode, and generalized Decode query counts ``q_per_req`` in ``[1, 8]``
    (``[1, 2]`` -> ``decode_membound``, ``[3, 8]`` -> ``decode_computebound``).
    In auto mode, SGLANG_GLM_CSA_MQA_COMPUTEBOUND=0 routes Q3..8 to the
    general paged prefill kernel. Q1..2 and explicit modes are unchanged.
    Pass ``check_metadata=True`` for full tensor, aliasing, and host-side page/bounds checks.
    """
    if check_metadata:
        return _score_paged_checked(
            q, q_scale, fused_cache, weights, block_table, row_request, visible,
            width, grid, weight_scale, out, mode,
        )
    dev = q.device
    if dev.type != "npu":
        _npu(dev)
    if fused_cache.ndim != 4:
        raise ValueError(
            "expected native P128 cache [pages,128,1,144|132] and a request-level 2D block_table"
        )
    pages = fused_cache.shape[0]
    row_bytes = fused_cache.shape[3]
    if row_bytes != 132 and row_bytes != 144:
        raise ValueError(
            f"fused_cache: expected row stride 144 (compressor r2.4) or 132, got {row_bytes}"
        )
    rows = q.shape[0]
    nreq, tw = block_table.shape
    resolved_grid = _device_cores(dev) if grid is None else grid
    w_dtype = weights.dtype
    if w_dtype == torch.bfloat16:
        fused = True
        if weight_scale is None or type(weight_scale) is bool:
            raise ValueError(
                "expected BF16 weights plus a finite host weight_scale, or effective FP32 weights"
            )
        factor = float(weight_scale)
    elif w_dtype == torch.float32:
        fused = False
        factor = 1.0
    else:
        raise ValueError(
            "expected BF16 weights plus a finite host weight_scale, or effective FP32 weights"
        )
    q_per_req = (
        rows // nreq
        if (nreq > 0 and rows > 0 and rows % nreq == 0)
        else 0
    )
    decode_ok = (
        DECODE_MIN_Q <= q_per_req <= DECODE_MAX_Q
        and width > 0
        and width <= tw * 128
        and 0 < pages * 128 * row_bytes < 2147483648
    )
    if mode == "auto":
        is_decode = decode_ok
    elif mode == "decode":
        if not decode_ok:
            raise ValueError(
                f"decode requires nonempty storage, uniform q_per_req in [{DECODE_MIN_Q}, {DECODE_MAX_Q}], "
                "compatible dimensions, and a shared request ID per decode group"
            )
        is_decode = True
    elif mode == "prefill":
        is_decode = False
    else:
        raise ValueError("mode must be auto, prefill or decode")
    if out is None:
        y = torch.empty((rows, (width + 127) // 128 * 128), dtype=torch.float32, device=dev)
    else:
        y = out
    if rows and width and pages and nreq and tw:
        q2 = q.view(rows * 64, 128)
        qs, qs_row_major = _scales_fast(q_scale, rows * 64)
        if is_decode:
            schedule = _decode_schedule_for_q(q_per_req, mode)
        else:
            schedule = "prefill"
        _launch_paged(
            schedule, width, resolved_grid, fused, row_bytes, qs_row_major,
            (q2, fused_cache, qs, block_table, row_request, visible, weights, y, factor),
        )
    return y if y.shape[1] == width else y[:, :width]
