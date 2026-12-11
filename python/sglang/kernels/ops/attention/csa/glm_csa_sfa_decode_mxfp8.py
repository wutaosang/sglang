"""Framework-owned packed-MX decode SFA adapter (``sfa_decode.o``).

The decode operator ships its host-side dispatch (shape-selected CCE engines,
split-K, index preparation, per-device workspace caches) as
``sfa_decode_o.py``.  Reimplementing that dispatch in the framework would be
error-prone, so this adapter loads the operator's module **by explicit file
path** under a private module name and exposes only the ``sfa`` entry.  Loading
by path avoids the ``sfa_decode_o`` module-name collision with the legacy
opentile package.

Lifetimes:
* process -- the loaded ``sfa`` callable (``_entry``, cached);
* device  -- the operator initialises its kernel handles / workspaces on the
             first call; the framework's graph warmup runs before capture, so
             capture only replays the warmed path;
* call    -- one launch; the entry does not synchronise host/device.

The operator is packed-MX only (uint8 ``528``-byte rows); bf16 decode keeps
using the existing decode op.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import torch

_PY_NAME = "sfa_decode_o.py"
_OBJ_NAME = "sfa_decode.o"
_DIR_ENVS = (
    "SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR",
    "SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR",
    "SGLANG_GLM_CSA_SFA_NATIVE_DIR",
)

_LOAD_ERROR: Optional[str] = None


@lru_cache(maxsize=None)
def _paths() -> tuple[Optional[str], Optional[str]]:
    """Resolve ``(sfa_decode_o.py, sfa_decode.o)`` from the configured dir."""
    root = None
    for env in _DIR_ENVS:
        value = os.environ.get(env, "").strip()
        if value:
            root = Path(value)
            break
    if root is None:
        return None, None
    py_path = root / _PY_NAME
    obj_env = os.environ.get("SFA_DECODE_OBJ", "").strip()
    if obj_env:
        obj_path = Path(obj_env)
        if not obj_path.is_absolute():
            obj_path = root / obj_path
    else:
        obj_path = root / _OBJ_NAME
    if not py_path.is_file() or not obj_path.is_file():
        return None, None
    return str(py_path.resolve()), str(obj_path.resolve())


def available() -> bool:
    """Whether the packed-MX decode operator can be located and loaded.

    Cheap enough for the decode gate: paths are cached and the runtime import
    is only attempted here, never per layer.
    """
    global _LOAD_ERROR
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return False
    py_path, _ = _paths()
    if py_path is None:
        return False
    try:
        import ascend_o_runtime  # noqa: F401
    except Exception as exc:
        _LOAD_ERROR = f"ascend_o_runtime unavailable: {exc}"
        return False
    return True


@lru_cache(maxsize=None)
def _entry(py_path: str, obj_path: str) -> Callable:
    """Load ``sfa_decode_o.sfa`` under a private module name."""
    global _LOAD_ERROR
    # The operator resolves its object from ``SFA_DECODE_OBJ`` or its own
    # directory.  Pin it to the object we validated so a stale global value
    # cannot redirect it.
    if not os.environ.get("SFA_DECODE_OBJ"):
        os.environ["SFA_DECODE_OBJ"] = obj_path
    name = "_sglang_sfa_decode_mxfp8_" + hashlib.sha1(py_path.encode()).hexdigest()[:10]
    try:
        spec = importlib.util.spec_from_file_location(name, py_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot create import spec for {py_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module.sfa
    except Exception as exc:
        _LOAD_ERROR = f"failed to load {py_path}: {exc}"
        raise


def decode_op() -> Optional[Callable]:
    """The packed-MX ``sfa`` callable, or ``None`` when unavailable."""
    if not available():
        return None
    py_path, obj_path = _paths()
    if py_path is None:
        return None
    try:
        return _entry(py_path, obj_path)
    except Exception:
        return None


def run_decode(
    q: torch.Tensor,
    cu_seqlens: torch.Tensor,
    req_indices: torch.Tensor,
    raw_window: torch.Tensor,
    comp_cache: torch.Tensor,
    blk_table: torch.Tensor,
    raw_idx: torch.Tensor,
    comp_idx: torch.Tensor,
    softmax_scale: float,
    attn_sink: Optional[torch.Tensor] = None,
    *,
    return_lse: bool = False,
):
    """Launch the packed-MX decode operator (uint8 ``[T,W,528]`` inputs)."""
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[2] != 512:
        raise RuntimeError(
            f"packed-MX decode SFA expects BF16 q [T,H,512], got {q.dtype} {tuple(q.shape)}"
        )
    # if raw_window.dtype != torch.uint8 or raw_window.shape[-1] != 528:
    #     raise RuntimeError(
    #         "packed-MX decode SFA expects uint8 raw_window [T,W,528] "
    #         f"(got {raw_window.dtype} {tuple(raw_window.shape)})"
    #     )
    if comp_cache.dtype != torch.uint8:
        raise RuntimeError(
            f"packed-MX decode SFA expects uint8 comp_cache, got {comp_cache.dtype}"
        )
    entry = decode_op()
    if entry is None:
        raise RuntimeError(f"packed-MX decode SFA unavailable: {_LOAD_ERROR}")
    return entry(
        q,
        cu_seqlens,
        req_indices,
        raw_window,
        comp_cache,
        blk_table,
        raw_idx,
        comp_idx,
        float(softmax_scale),
        attn_sink,
        return_lse=return_lse,
    )


__all__ = ["available", "decode_op", "run_decode"]
