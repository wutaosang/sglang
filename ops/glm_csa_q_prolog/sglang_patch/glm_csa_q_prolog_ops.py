"""NPU CCE binding for the GLM-CSA Q-path prologue (``glm_csa_q_prolog``).

This wraps the Ascend CCE operator ``torch.ops.cce.glm_csa_q_prolog``, which fuses
the whole Q-path prologue of ``GlmCsaAttention`` into one kernel:

* DynamicMxQuant(x) -> wq_a (MXFP8 GEMM) -> q_norm -> DynamicMxQuant(q_lora)
* -> wq_b (MXFP8 GEMM) -> unit RMS norm over ``head_dim``

It returns the same ``(q, q_lora)`` pair as the eager 12-op chain; ``q_lora`` is kept
because ``GlmCsaIndexer.wq_b`` reads it. The FP32 reduction of the two norms is kept
inside the kernel, so on the GLM-CSA shapes the output is bit-identical to the eager
chain at decode sizes.

The compiled kernel is a separate shared library, not part of torch_npu. This module
loads it on first use and reports why it is unavailable otherwise. Everything here
degrades to the eager reference when the kernel is disabled, missing or unusable, so a
missing/unusable kernel never breaks the model.

Enabled by default; set ``SGLANG_GLM_USE_GLM_CSA_Q_PROLOG=0`` to turn it off. The library path can be
overridden with ``SGLANG_GLM_CSA_Q_PROLOG_SO``. Same convention as the other CCE operators
(``layers/fused_mhc_ihc_ops.py``, ``layers/pre_compress_unit_norm.py``).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_USE_ENV = "SGLANG_GLM_USE_GLM_CSA_Q_PROLOG"
_SO_ENV = "SGLANG_GLM_CSA_Q_PROLOG_SO"

_SO_FILENAME = "libglm_csa_q_prolog_cce.so"
# Library search order when SGLANG_GLM_CSA_Q_PROLOG_SO is not set.
_DEFAULT_SO_CANDIDATES = (
    f"/mnt/share/user/glm_csa_q_prolog/{_SO_FILENAME}",
)

_LOGGED_MODE: bool = False
_Q_PROLOG_R_DIM = 0


def q_prolog_enabled() -> bool:
    """Whether the fused Q-path prologue is enabled (default on, opt out)."""
    raw = os.environ.get(_USE_ENV, "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _search_paths() -> list:
    """Candidate shared-library paths, env override first."""
    candidate = os.environ.get(_SO_ENV, "").strip()
    if candidate:
        return [candidate]
    here = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(here, _SO_FILENAME), *_DEFAULT_SO_CANDIDATES]


def print_info_once(message: str) -> None:
    """Print ``message`` once per process (same helper name as sglang.srt.utils)."""
    try:
        from sglang.srt.utils import print_info_once as _pio

        _pio(message)
    except Exception:  # pragma: no cover - import fallback for standalone use
        logger.info(message)


@lru_cache(maxsize=1)
def _load_op():
    """Load the CCE library once; return the op plus its path, or ``None`` plus a reason."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        return None, "not an NPU build", None
    # Already loaded externally by another module
    if hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "glm_csa_q_prolog"):
        return torch.ops.cce.glm_csa_q_prolog, None, "preloaded"
    for path in _search_paths():
        if not os.path.isfile(path):
            continue
        try:
            torch.ops.load_library(path)
        except Exception as exc:  # pragma: no cover - depends on the build
            return None, f"failed to load {path}: {exc}", path
        if hasattr(torch.ops, "cce") and hasattr(torch.ops.cce, "glm_csa_q_prolog"):
            logger.info("GLM-CSA: loaded CCE q_prolog library from %s", path)
            return torch.ops.cce.glm_csa_q_prolog, None, path
        return None, f"{path} did not register torch.ops.cce.glm_csa_q_prolog", path
    return None, (
        f"{_SO_FILENAME} not found; build it with build_so.sh or point "
        f"{_SO_ENV} at it"
    ), None


def q_prolog_unavailable_reason(attn_module, x: torch.Tensor) -> Optional[str]:
    """Why the fused Q-prolog kernel cannot serve ``x``, or ``None`` if it can.

    Mirrors ``lightning_indexer_unavailable_reason`` / ``indexer_opentile_unavailable_reason``:
    the caller prints the returned string once and keeps the eager path. Checks, in order:
    the switch value, the library, the device / dtype, the module layout (MXFP8 weights, no bias)
    and the MX block-size divisibility.
    """
    if not q_prolog_enabled():
        return f"{_USE_ENV} not enabled"
    op, reason, _ = _load_op()
    if op is None:
        return reason
    if x.dim() != 2:
        return f"x must be 2-D [T, K], got {x.dim()}-D"
    if x.dtype != torch.bfloat16:
        return f"kernel needs bfloat16 input, got {x.dtype}"
    if x.device.type != "npu":
        return f"kernel runs on NPU, got device type {x.device.type}"
    wq_a = getattr(attn_module, "wq_a", None)
    wq_b = getattr(attn_module, "wq_b", None)
    q_norm = getattr(attn_module, "q_norm", None)
    if wq_a is None or wq_b is None or q_norm is None:
        return "module lacks wq_a / wq_b / q_norm"
    if getattr(wq_a, "bias", None) is not None or getattr(wq_b, "bias", None) is not None:
        return "wq_a / wq_b must not have bias"
    if not (hasattr(wq_a, "weight_scale_inv") and hasattr(wq_b, "weight_scale_inv")):
        return "wq_a / wq_b must be MXFP8 weights (weight_scale_inv missing)"
    if wq_a.weight.element_size() != 1 or wq_b.weight.element_size() != 1:
        return "wq_a / wq_b weights must be 1-byte FP8_E4M3FN"
    k_a = int(x.shape[1])
    r_dim = int(q_norm.weight.shape[0])
    if k_a % 64 != 0 or r_dim % 64 != 0:
        return f"K_a={k_a} and R={r_dim} must be multiples of 64"
    return None


# Kept as a thin boolean wrapper for callers / tests that only need yes-or-no.
def _can_use_cce_q_prolog(attn_module, x: torch.Tensor, forward_batch=None) -> bool:
    # Used in every forward phase (prefill and decode). `forward_batch` is accepted for interface
    # compatibility with the caller in glm_csa_attention.py and is not consulted here.
    return q_prolog_unavailable_reason(attn_module, x) is None


_WORKSPACE_CACHE: dict = {}
# Rows covered by the first allocation. Decode batches (<= cuda-graph-max-bs) are always smaller than
# this, so the buffer exists before any decode graph is captured and no allocation happens mid-capture.
_WORKSPACE_MIN_ROWS = 256


def _persistent_workspace(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Caller-owned workspace, reused on every call and grown when a larger batch shows up.

    The kernel records the workspace device pointer when it is captured into an NPUGraph
    (sglang decodes through a graph). Two rules follow:
      * the buffer must stay alive for the life of the process (a per-call ``torch.empty`` would be
        freed and every replay would read whatever memory lives at that address afterwards);
      * it must NOT be allocated while a graph is being captured (``torch.empty`` on NPU may
        synchronise, which fails with "operation not permitted when a stream is capturing").

    The first call allocates for ``_WORKSPACE_MIN_ROWS`` rows (>= any decode batch, so it happens in
    the pre-capture warm-up). A larger prefill batch re-allocates once for that many rows and keeps
    the bigger buffer; prefill is not graph-captured, so growing there is safe.
    """
    t, k_a = x.shape
    r_dim = int(_Q_PROLOG_R_DIM)  # set on first call by q_prolog_cce()
    key = (str(x.device), int(k_a), int(r_dim), int(num_heads), int(head_dim))
    rows = max(int(t), _WORKSPACE_MIN_ROWS)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is not None and ws.numel() >= _workspace_bytes(rows, k_a, r_dim, num_heads, head_dim):
        return ws
    import torch_npu  # noqa: F401  local import: keeps module importable off-NPU

    ws_bytes = _workspace_bytes(rows, k_a, r_dim, num_heads, head_dim)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=x.device)
    _WORKSPACE_CACHE[key] = ws          # the old (smaller) buffer is released here, outside capture
    logger.info("GLM-CSA: glm_csa_q_prolog persistent workspace: %d bytes (>= %d rows)", ws_bytes, rows)
    return ws


def _workspace_bytes(rows: int, k_a: int, r_dim: int, num_heads: int, head_dim: int) -> int:
    return int(torch.ops.cce.glm_csa_q_prolog_workspace_bytes(
        int(rows), int(k_a), int(r_dim), int(num_heads), int(head_dim)))


def _call_q_prolog_kernel(
    x: torch.Tensor,
    w_qa: torch.Tensor,
    w_qa_scale: torch.Tensor,
    gamma_q: torch.Tensor,
    w_qb: torch.Tensor,
    w_qb_scale: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps_lora: float = 1e-5,
    eps_q: float = 1e-5,
    q_norm_gamma: Optional[torch.Tensor] = None,
    weight_transposed: bool = True,
    return_q_lora: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Direct call to torch.ops.cce.glm_csa_q_prolog with ACLGraph-safe .detach() boundary."""
    global _Q_PROLOG_R_DIM
    op, reason, _ = _load_op()
    if op is None:
        raise RuntimeError(f"torch.ops.cce.glm_csa_q_prolog is not available: {reason}")
    _Q_PROLOG_R_DIM = int(gamma_q.shape[0])
    workspace = _persistent_workspace(x, num_heads, head_dim)
    return op(
        x.detach(),
        w_qa.detach(),
        w_qa_scale.detach(),
        gamma_q.detach(),
        w_qb.detach(),
        w_qb_scale.detach(),
        None if q_norm_gamma is None else q_norm_gamma.detach(),
        int(num_heads),
        int(head_dim),
        float(eps_lora),
        float(eps_q),
        bool(weight_transposed),
        bool(return_q_lora),
        workspace,
    )


def glm_csa_q_prolog(
    attn_module,
    x: torch.Tensor,
    forward_batch=None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run the fused Q-path prologue for ``attn_module``; ``None`` if it cannot be used.

    Returns the same ``(q, q_lora)`` pair as the eager chain in ``GlmCsaAttention.forward``.
    ``None`` means the caller must run the eager chain itself (the kernel is disabled, the
    library is missing, or the shapes are unsupported). The eager chain lives in the model and
    needs the module's weights, which is why the fallback is left to the caller here, unlike
    ``pre_compress_unit_norm`` whose reference is self-contained.

    The first call logs exactly one line: either that the fused kernel is in use, or why the
    eager chain is kept.
    """
    global _LOGGED_MODE

    reason = q_prolog_unavailable_reason(attn_module, x)
    if reason is not None:
        if not _LOGGED_MODE:
            print_info_once(f"GLM-CSA q_prolog keeps the eager 12-op chain: {reason}")
            _LOGGED_MODE = True
        return None

    if not _LOGGED_MODE:
        print_info_once(
            "GlmCsaAttention: q_prolog -> fused CCE kernel "
            f"({_USE_ENV}=1, all phases, {_load_op()[2] or 'not loaded'})"
        )
        _LOGGED_MODE = True

    return _call_q_prolog_kernel(
        x=x,
        w_qa=attn_module.wq_a.weight,
        w_qa_scale=attn_module.wq_a.weight_scale_inv,
        gamma_q=attn_module.q_norm.weight,
        w_qb=attn_module.wq_b.weight,
        w_qb_scale=attn_module.wq_b.weight_scale_inv,
        num_heads=attn_module.n_local_heads,
        head_dim=attn_module.head_dim,
        eps_lora=attn_module.eps,
        eps_q=attn_module.eps,
        q_norm_gamma=None,
        weight_transposed=True,
        return_q_lora=True,
    )
