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
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_USE_ENV = "SGLANG_GLM_USE_GLM_CSA_Q_PROLOG"
_SO_ENV = "SGLANG_GLM_CSA_Q_PROLOG_SO"
# One-time NZ (fractal) repack of wq_b, consumed by the kernel's flat GM->L1 copy.
_NZ_ENV = "SGLANG_GLM_CSA_Q_PROLOG_NZ_WEIGHT"
# Drop the original [N,K] wq_b once the NZ copy exists (rebuilt on eager fallback).
_FREE_ENV = "SGLANG_GLM_CSA_Q_PROLOG_FREE_WQ_B"

_SO_FILENAME = "libglm_csa_q_prolog_cce.so"
# Library search order when SGLANG_GLM_CSA_Q_PROLOG_SO is not set.
_DEFAULT_SO_CANDIDATES = (
    f"/mnt/share/fy/glm_csa_q_prolog/{_SO_FILENAME}",
)

_LOGGED_MODE: bool = False
_Q_PROLOG_R_DIM = 0

# Debug-only comparison aid: SGLANG_GLM_CSA_Q_PROLOG_DEBUG=1 logs shapes/stats
# before/after each path, =2 additionally runs the eager chain next to the fused
# kernel and prints the difference.  All device syncs (``.item()``) are skipped
# while an NPU graph is capturing, so this cannot break decode capture; prints
# are also capped and deduplicated per (tag, layer, mode).
_DEBUG_ENV = "SGLANG_GLM_CSA_Q_PROLOG_DEBUG"
_DEBUG_SEEN = set()
_DEBUG_LINES = 0
_DEBUG_LINE_CAP = 200


def q_prolog_debug_level() -> int:
    try:
        return int(os.environ.get(_DEBUG_ENV, "0").strip() or 0)
    except ValueError:
        return 0


def _debug_stream_capturing() -> bool:
    if not hasattr(torch, "npu"):
        return False
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _debug_should_print(kind, tag, layer_id, mode) -> bool:
    global _DEBUG_LINES
    if q_prolog_debug_level() <= 0:
        return False
    if _debug_stream_capturing():
        return False
    if _DEBUG_LINES >= _DEBUG_LINE_CAP:
        return False
    key = (kind, tag, layer_id, str(mode))
    if key in _DEBUG_SEEN:
        return False
    _DEBUG_SEEN.add(key)
    _DEBUG_LINES += 1
    return True


def q_prolog_debug_ab_enabled(layer_id=None, mode=None) -> bool:
    """Whether to run the eager chain alongside the fused one (debug level 2).

    Returns True at most once per (layer, mode) and never on a capturing stream,
    because the extra eager chain must not be recorded into a decode graph.
    """
    if q_prolog_debug_level() < 2 or _debug_stream_capturing():
        return False
    return _debug_should_print("ab", "ab", layer_id, mode)


def q_prolog_debug_stats(tag, tensor, layer_id=None, mode=None) -> None:
    """Print shape/dtype/first values of ``tensor`` once per (tag, layer, mode)."""
    if not _debug_should_print("stats", tag, layer_id, mode):
        return
    with torch.no_grad():
        f = tensor.detach().float()
        print(
            f"[q_prolog] L{layer_id} {mode} {tag}: shape={tuple(tensor.shape)} "
            f"dtype={tensor.dtype} sum={f.sum().item():.6g} "
            f"absmax={f.abs().max().item():.6g} mean={f.mean().item():.6g} "
            f"first8={f.reshape(-1)[:8].tolist()}",
            flush=True,
        )


def q_prolog_debug_compare(tag, fused, eager, layer_id=None, mode=None) -> None:
    """Print the fused-vs-eager difference for ``tag`` once per (tag, layer, mode)."""
    if q_prolog_debug_level() < 2:
        return
    if not _debug_should_print("cmp", tag, layer_id, mode):
        return
    with torch.no_grad():
        f = fused.detach().float()
        e = eager.detach().float()
        diff = (f - e).abs()
        rel = diff / e.abs().clamp_min(1.0)
        print(
            f"[q_prolog] L{layer_id} {mode} {tag} fused-vs-eager: "
            f"max_abs={diff.max().item():.6g} "
            f"max_rel={rel.max().item():.6g} "
            f"mean_abs={diff.mean().item():.6g} "
            f"allclose={torch.allclose(f, e, rtol=1e-2, atol=1e-2)} "
            f"fused_absmax={f.abs().max().item():.6g} "
            f"eager_absmax={e.abs().max().item():.6g} "
            f"fused_first8={f.reshape(-1)[:8].tolist()} "
            f"eager_first8={e.reshape(-1)[:8].tolist()}",
            flush=True,
        )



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


@lru_cache(maxsize=1)
def _op_supports_nz_weight() -> bool:
    """Whether the loaded kernel accepts a pre-packed NZ wq_b (``weight_block_major``).

    An older library without that argument keeps working: the caller then passes the
    plain [N, K] weight and the kernel runs its per-row ND2NZ copy as before.
    """
    try:
        op, _reason, _path = _load_op()
        if op is None:
            return False
        schema = op.default._schema
        return any(a.name == "weight_block_major" for a in schema.arguments)
    except Exception:  # pragma: no cover - schema introspection varies by torch build
        return False


def _nz_weight_enabled() -> bool:
    raw = os.environ.get(_NZ_ENV, "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _free_wq_b_enabled() -> bool:
    raw = os.environ.get(_FREE_ENV, "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


_NZ_LOGGED = False
_NZ_FALLBACK_LOGGED = False


def _packed_wq_b(attn_module, r_dim: int, num_heads: int, head_dim: int):
    """One-time NZ (fractal) repack of wq_b for the kernel's flat GM->L1 copy.

    Each ``(head, 256-wide K block)`` becomes one contiguous 128 KiB run laid out as
    ``[k_fractal=8][n_fractal=32][16][32]`` bytes (16x32B per fractal, k outer). The
    kernel indexes it as ``(head * (R/256) + k_block) * 128 KiB``.

    Returns the packed tensor, or ``None`` when the kernel/shape does not support it
    (the caller then keeps the plain weight). The result is cached on the module; the
    repack allocates, so it is never done on a capturing stream.
    """
    global _NZ_LOGGED, _NZ_FALLBACK_LOGGED
    if getattr(attn_module, "_q_prolog_wq_b_nz_disabled", False):
        return None
    reason = None
    if not _nz_weight_enabled():
        reason = f"{_NZ_ENV}=0"
    elif not _op_supports_nz_weight():
        reason = "loaded kernel has no weight_block_major"
    elif int(head_dim) != 512:
        reason = f"head_dim={int(head_dim)} != 512"
    elif int(r_dim) % 256 != 0:
        reason = f"R={int(r_dim)} is not a multiple of 256"
    if reason is not None:
        if not _NZ_FALLBACK_LOGGED:
            print_info_once(
                f"GLM-CSA: wq_b NZ packing off ({reason}); kernel uses the per-row ND2NZ copy"
            )
            _NZ_FALLBACK_LOGGED = True
        return None
    wq_b = getattr(attn_module, "wq_b", None)
    if wq_b is None:
        return None
    w = wq_b.weight
    if w is None:
        # The original was dropped after packing; the cache is the only copy.
        cached = getattr(attn_module, "_q_prolog_wq_b_nz", None)
        return None if cached is None else cached[1]
    if w.element_size() != 1 or w.dim() != 2:
        return None
    n_b = int(num_heads) * int(head_dim)
    if w.size(0) == r_dim and w.size(1) == n_b:
        base = w.transpose(0, 1)          # sglang stores [K, N] as a view of [N, K]
    elif w.size(0) == n_b and w.size(1) == r_dim:
        base = w
    else:
        return None
    key = (base.data_ptr(), int(w._version), tuple(w.shape), str(w.device))
    cached = getattr(attn_module, "_q_prolog_wq_b_nz", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if _debug_stream_capturing():
        # Allocating/permuting under NPUGraph capture is not allowed; the first eager
        # call (sglang warm-up) packs it, every later replay reuses the cached buffer.
        return None
    with torch.no_grad():
        if not base.is_contiguous():
            base = base.contiguous()
        nk = int(r_dim) // 256
        n_f = int(head_dim) // 16
        k_f = 256 // 32
        packed = base.view(int(num_heads), n_f, 16, nk, k_f, 32)
        packed = packed.permute(0, 3, 4, 1, 2, 5).contiguous().detach()
    attn_module._q_prolog_wq_b_nz = (key, packed)
    if not _NZ_LOGGED:
        print_info_once(
            "GLM-CSA: wq_b packed to NZ fractal layout for q_prolog "
            f"({tuple(packed.shape)}, +{packed.numel() / (1 << 20):.1f} MiB/layer)"
        )
        _NZ_LOGGED = True
    return packed


def _maybe_free_wq_b(attn_module, packed) -> bool:
    """Drop the original [N,K] wq_b once the packed NZ copy is cached.

    Saves ``N*R`` bytes per layer. The eager fallback rebuilds it from ``packed``
    through :func:`_restore_wq_b`. Disabled for debug A/B (it calls ``wq_b``) and
    when the user turns the env switch off (e.g. weight hot-updates).
    """
    if not _free_wq_b_enabled() or q_prolog_debug_level() >= 1:
        return False
    if getattr(attn_module, "_q_prolog_wq_b_freed", None) is not None:
        return False
    wq_b = getattr(attn_module, "wq_b", None)
    if wq_b is None:
        return False
    w = getattr(wq_b, "weight", None)
    if w is None:
        return False
    n_b = int(attn_module.n_local_heads) * int(attn_module.head_dim)
    r_dim = int(attn_module.q_norm.weight.shape[0])
    transposed = bool(w.dim() == 2 and w.size(0) == r_dim and w.size(1) == n_b)
    attn_module._q_prolog_wq_b_freed = {
        "num_heads": int(attn_module.n_local_heads),
        "head_dim": int(attn_module.head_dim),
        "r_dim": r_dim,
        "transposed": transposed,
    }
    wq_b.register_parameter("weight", None)
    return True


def _restore_wq_b(attn_module) -> None:
    """Rebuild the original wq_b from the NZ copy before an eager fallback.

    After a fallback the layer stays on the plain (non-NZ) path until the next load:
    re-packing would allocate the 96 MiB copy again on every oscillation.
    """
    meta = getattr(attn_module, "_q_prolog_wq_b_freed", None)
    if meta is None:
        return
    cached = getattr(attn_module, "_q_prolog_wq_b_nz", None)
    wq_b = getattr(attn_module, "wq_b", None)
    if cached is None or wq_b is None:
        return
    packed = cached[1]
    nh, hd, r_dim = meta["num_heads"], meta["head_dim"], meta["r_dim"]
    nk, n_f, k_f = r_dim // 256, hd // 16, 256 // 32
    with torch.no_grad():
        nk_t = packed.view(nh, nk, k_f, n_f, 16, 32).permute(0, 3, 4, 1, 2, 5)
        nk_t = nk_t.reshape(nh * hd, r_dim).contiguous()
        w = nk_t.transpose(0, 1) if meta["transposed"] else nk_t
        wq_b.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
    attn_module._q_prolog_wq_b_freed = None
    attn_module._q_prolog_wq_b_nz = None
    attn_module._q_prolog_wq_b_nz_disabled = True
    print_info_once(
        "GLM-CSA: restored wq_b from the NZ copy for the eager fallback "
        "(NZ packing stays off for this layer until the next load)"
    )


def prepare_q_prolog_weights(model) -> None:
    """Post-load pass: pack every GlmCsaAttention wq_b to NZ; optionally free it.

    Runs from the loader's ``post_quant_load_weights`` hook -- after the checkpoint is in
    place and before sglang sizes the KV cache (``get_available_gpu_memory`` empties the
    allocator cache), so a freed original becomes KV capacity instead of a dead block.
    When the kernel is unavailable nothing is touched and no extra HBM is used.
    """
    if not _nz_weight_enabled() or not _op_supports_nz_weight():
        return
    if model is None or not hasattr(model, "modules"):
        return
    prepared = freed = 0
    for m in model.modules():
        if getattr(m, "wq_a", None) is None or getattr(m, "wq_b", None) is None:
            continue
        if getattr(m, "q_norm", None) is None:
            continue
        try:
            r_dim = int(m.q_norm.weight.shape[0])
            nh = int(m.n_local_heads)
            hd = int(m.head_dim)
        except Exception:
            continue
        if hd != 512 or r_dim % 256 != 0:
            continue
        packed = _packed_wq_b(m, r_dim, nh, hd)
        if packed is None:
            continue
        prepared += 1
        if _maybe_free_wq_b(m, packed):
            freed += 1
    if freed:
        try:
            import torch_npu  # noqa: F401

            torch.npu.empty_cache()
        except Exception:
            pass
        print_info_once(
            f"GLM-CSA: q_prolog NZ prepped on {prepared} layers, freed the original "
            f"wq_b on {freed} layers (reclaimed HBM goes to the KV cache)"
        )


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
    if wq_a.weight.element_size() != 1:
        return "wq_a weight must be 1-byte FP8_E4M3FN"
    if wq_b.weight is not None and wq_b.weight.element_size() != 1:
        return "wq_b weight must be 1-byte FP8_E4M3FN"
    if wq_b.weight is None and getattr(attn_module, "_q_prolog_wq_b_nz", None) is None:
        return "wq_b weight was freed but no NZ copy is cached"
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
# Retired workspaces kept alive so NPUGraph-recorded addresses stay valid after a resize.
_RETIRED_WORKSPACES: list = []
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
    the pre-capture warm-up). A larger prefill batch re-allocates once for that many rows. The
    retired buffer is kept alive in ``_RETIRED_WORKSPACES``: even though prefill itself is not
    graph-captured, an already-captured decode graph still references the retired buffer's address,
    so releasing it there lets the allocator reuse that address and the decode replay then corrupts
    whatever tensor owns the block (reproduced on-device 2026-12-14).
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
    # BUGFIX (2026-12-14, confirmed on-device): the old (smaller) buffer must NOT be
    # released here. The decode NPUGraph recorded its device address at capture time;
    # overwriting the cache entry drops the last Python reference, the caching allocator
    # reclaims the block, and a later tensor can be handed the same address. Every replay
    # then writes this kernel's intermediates into whatever tensor now owns that block.
    # Measured on Ascend950DT (NPU3): replay overwrote 48167/3084288 bytes of a tensor
    # reallocated at the freed workspace address.
    # Fix: keep retired buffers alive for the process lifetime. The number of distinct
    # sizes is bounded (decode rows + a few prefill sizes), so this costs a few MiB.
    old_ws = _WORKSPACE_CACHE.get(key)
    if old_ws is not None and old_ws is not ws:
        _RETIRED_WORKSPACES.append(old_ws)
    _WORKSPACE_CACHE[key] = ws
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
    w_qb_block_major: bool = False,
    index_weight: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Direct call to torch.ops.cce.glm_csa_q_prolog with ACLGraph-safe .detach() boundary."""
    global _Q_PROLOG_R_DIM
    op, reason, _ = _load_op()
    if op is None:
        raise RuntimeError(f"torch.ops.cce.glm_csa_q_prolog is not available: {reason}")
    _Q_PROLOG_R_DIM = int(gamma_q.shape[0])
    workspace = _persistent_workspace(x, num_heads, head_dim)
    args = (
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
    if index_weight is not None:
        fused = getattr(torch.ops.cce, "glm_csa_q_prolog_index", None)
        if fused is not None:
            return fused(
                index_weight.detach(), *args[:6], int(num_heads), float(eps_lora),
                workspace, w_qb_block_major,
            )
        print_info_once("CSA Q Prolog library lacks glm_csa_q_prolog_index, keeping separate Project Q")
    if w_qb_block_major:
        return op(*args, True)
    return op(*args)


def glm_csa_q_prolog(
    attn_module,
    x: torch.Tensor,
    forward_batch=None,
    *,
    index_weight: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, ...]]:
    """Run the fused Q-path prologue for ``attn_module``; ``None`` if it cannot be used.

    Returns (q, q_lora), optionally followed by the indexer MXFP8 Q and E8M0 scales.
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
        _restore_wq_b(attn_module)  # eager chain below needs the original [N,K] weight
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

    _layer_id = getattr(attn_module, "layer_id", None)
    _mode = getattr(forward_batch, "forward_mode", None)
    q_prolog_debug_stats("x", x, _layer_id, _mode)
    _num_heads = int(attn_module.n_local_heads)
    _head_dim = int(attn_module.head_dim)
    _r_dim = int(attn_module.q_norm.weight.shape[0])
    _w_qb_nz = _packed_wq_b(attn_module, _r_dim, _num_heads, _head_dim)
    result = _call_q_prolog_kernel(
        x=x,
        w_qa=attn_module.wq_a.weight,
        w_qa_scale=attn_module.wq_a.weight_scale_inv,
        gamma_q=attn_module.q_norm.weight,
        w_qb=attn_module.wq_b.weight if _w_qb_nz is None else _w_qb_nz,
        w_qb_scale=attn_module.wq_b.weight_scale_inv,
        num_heads=_num_heads,
        head_dim=_head_dim,
        eps_lora=attn_module.eps,
        eps_q=attn_module.eps,
        q_norm_gamma=None,
        weight_transposed=True,
        return_q_lora=True,
        w_qb_block_major=_w_qb_nz is not None,
        index_weight=index_weight,
    )
    if len(result) == 4:
        print_info_once(
            f"CSA Q Prolog + Indexer Project Q fused CCE mode={getattr(_mode, 'name', _mode)} T={x.shape[0]}"
        )
    q, q_lora = result[:2]
    q_prolog_debug_stats("fused.q", q, _layer_id, _mode)
    q_prolog_debug_stats("fused.q_lora", q_lora, _layer_id, _mode)
    return result
