"""Fused wo_a + wo_b (wa->wo) output projection via DeepGEMM-Ascend ``v41f_wv_o_proj``.

Replaces the small-op chain traced as ops #50-#58 in the CSA profile
(Cast/Transpose/BatchMatMulV3/Transpose/Cast/Transpose/DynamicMxQuant/
QuantBatchMatmulV3, ~63 us per layer) with a single fused JIT kernel:

    y = mxfp8( einsum('lgd,grd->lgr', x, wo_a) ) @ wo_b^T   -> [T, hidden] bf16

The kernel is shape-specialized for the GLM-5.x CSA constants:
``o_groups`` in {8, 16}, ``o_lora_rank`` == 1024, K-grouped weight tiles of
4096 along D, and an MXFP8 ``wo_b`` [hidden, groups*rank].  It therefore only
covers the TP1 / full-group layout; callers fall back to the original chain
otherwise (see ``GlmCsaAttention.forward``).

Default ON. Disable with ``SGLANG_GLM_CSA_FUSED_WA_WO=0`` (or false/no).
Requires the experimental deep_gemm build that ships
``deep_gemm.experimental.v41f_wv_o_proj``; when deep_gemm is missing the
path logs a warning and falls back to the small-op chain.

Integration contract (framework default):
- **Default ON**: the fused path is enabled whenever the kernel contract can
  be satisfied.  Setting ``SGLANG_GLM_CSA_FUSED_WA_WO=0`` disables it
  completely -- deep_gemm is never imported and the small-op chain runs
  exactly as before.
- The required bisheng include flags
  (``-nostdinc++ -isystem /usr/include/c++/11
  -isystem /usr/include/aarch64-linux-gnu/c++/11``) are configured here
  via ``setdefault`` before the first deep_gemm import, so operators only
  need the ``SGLANG_GLM_CSA_FUSED_WA_WO`` switch.  An explicit
  ``DG_JIT_EXTRA_BISHENG_FLAGS`` supplied by the caller always takes
  precedence.
- Layouts that do not match the kernel contract (attention TP > 1, i.e.
  sharded groups) log the reason once and fall back to the small-op chain.
"""

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_DEFAULT_BISHENG_FLAGS = (
    "-nostdinc++ -isystem /usr/include/c++/11 "
    "-isystem /usr/include/aarch64-linux-gnu/c++/11"
)

_DISABLE_VALUES = ("0", "false", "no")


def _switch_disabled() -> bool:
    """True when the operator explicitly opted out (SGLANG_GLM_CSA_FUSED_WA_WO=0)."""
    return (
        os.environ.get("SGLANG_GLM_CSA_FUSED_WA_WO", "").strip().lower()
        in _DISABLE_VALUES
    )


if not _switch_disabled():
    # deep_gemm snapshots JIT options on first use, so set the default before
    # importing it.  setdefault preserves any user-provided compiler flags.
    os.environ.setdefault("DG_JIT_EXTRA_BISHENG_FLAGS", _DEFAULT_BISHENG_FLAGS)

_O_LORA_RANK = 1024
_K_TILE = 4096  # kernel's fixed wv input dim (per-group heads * head_dim)

_ENABLED: Optional[bool] = None
_V41F = None  # deep_gemm.experimental.v41f_wv_o_proj once resolved


def fused_wa_wo_enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        # Default ON; explicit opt-out with 0/false/no.
        _ENABLED = not _switch_disabled()
        if _ENABLED and _load_v41f() is None:
            logger.warning(
                "Fused wa->wo is on by default but deep_gemm.experimental."
                "v41f_wv_o_proj is unavailable; falling back to the small-op "
                "chain. Install the deep_gemm 0.1.6 wheel or set "
                "SGLANG_GLM_CSA_FUSED_WA_WO=0 to silence this warning."
            )
            _ENABLED = False
    return _ENABLED


def _load_standalone_v41f():
    """Load the fused op from its standalone extension, if available.

    The standalone module (v41f_wv_o_proj_ext) carries only this kernel and
    its JIT headers, so deep_gemm can stay the build selected by
    SGLANG_DEEPGEMM_PATH (owned by other teams).  Its directory can be given
    by SGLANG_GLM_CSA_V41F_EXT_DIR; 0/false/no disables it.  The JIT
    header root defaults to the directory holding the .so (include/ is
    expected next to it), overridable with SGLANG_GLM_CSA_V41F_EXT_ROOT.
    """
    import sys

    where = os.environ.get("SGLANG_GLM_CSA_V41F_EXT_DIR", "").strip()
    if where.lower() in _DISABLE_VALUES:
        return None
    if where and where not in sys.path:
        sys.path.insert(0, where)
    try:
        import v41f_wv_o_proj_ext as ext
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.debug("standalone v41f extension import failed: %s", exc)
        return None
    root = os.environ.get("SGLANG_GLM_CSA_V41F_EXT_ROOT", "").strip()
    if not root:
        root = os.path.dirname(os.path.realpath(ext.__file__))
    try:
        ext.init("0.1.6", root)
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("standalone v41f extension init failed: %s", exc)
        return None
    logger.info("fused wa->wo: using standalone v41f extension %s", ext.__file__)
    return getattr(ext, "v41f_wv_o_proj", None)


def _load_v41f():
    global _V41F
    if _V41F is None:
        try:
            api = _load_standalone_v41f()
            if api is None:
                from deep_gemm import experimental as exp

                api = getattr(exp, "v41f_wv_o_proj", None)
            # The fused path calls the bf16 plain-tensor overload.  Older 0.1.6
            # builds only expose the tuple(FP8) signature; calling those would
            # raise TypeError mid-forward, so treat them as unavailable.
            if api is not None and "x: torch.Tensor" not in (api.__doc__ or ""):
                logger.warning(
                    "v41f_wv_o_proj has no bf16 plain-tensor overload (old "
                    "build); fused wa->wo disabled."
                )
                api = None
            _V41F = api
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.debug("v41f import failed: %s", exc)
            _V41F = False
    return _V41F or None


class FusedWaWoProj:
    """Prepared arguments for one ``v41f_wv_o_proj`` call per CSA layer.

    Built lazily at first forward; returns ``None`` when the layer does not
    match the kernel contract so the caller keeps the eager chain.
    """

    def __init__(self, attn) -> None:
        self.attn = attn
        self._args: Optional[dict] = None
        self._tried = False

    # -- weight preparation ------------------------------------------------
    @staticmethod
    def _pack_o_weight(wo_b_layer):
        """Return ``(fp8 [H,K], int16 sf view (H,K/64) strides (1,H))``.

        ``NPUMXFP8LinearMethod.process_weights_after_loading`` leaves
        ``layer.weight`` as a ``[K, H]`` transpose view of the checkpoint
        ``[H, K]`` float8_e4m3fn tensor, and ``weight_scale_inv`` as
        ``[K/64, H, 2]`` (uint8 pairs viewed as e8m0).  The fused kernel wants
        the *original row-major* [H, K] payload plus its packed scales in
        MN-major stride form; both are pure views, no copies.
        """
        w_kn = wo_b_layer.weight  # [K, H] transpose view of [H, K] storage
        if not (w_kn.dtype == torch.float8_e4m3fn and w_kn.stride(0) == 1):
            return None
        h = w_kn.size(1)
        k = w_kn.size(0)
        if k % 64:
            return None
        if w_kn.stride(0) != 1 or w_kn.stride(1) != k:
            return None
        w_hk = w_kn.as_strided((h, k), (k, 1))  # back to checkpoint layout
        scale_inv = wo_b_layer.weight_scale_inv  # [K/64, H, 2] (e8m0 or uint8)
        if tuple(scale_inv.shape[:2]) != (k // 64, h) or scale_inv.size(2) != 2:
            return None
        codes = scale_inv.view(torch.uint8) if scale_inv.dtype != torch.uint8 else scale_inv
        # int16 pairs along the last dim (little-endian: lo byte = even block, hi
        # = odd block; matches quantize_mx_fp8 / the kernel).  Materialize on CPU
        # first: torch_npu can mis-order permute+contiguous on exotic dtypes.
        pairs_cpu = (
            codes.detach().to("cpu").permute(2, 0, 1).contiguous().view(torch.int16).squeeze(0)
        )
        # pairs: [K/64, H] contiguous; kernel wants sizes (H, K/64), strides (1, H)
        o_sf = pairs_cpu.to(codes.device).as_strided((h, k // 64), (1, h))
        return (w_hk, o_sf)

    def prepare(self):
        if self._tried:
            return self._args
        self._tried = True
        attn = self.attn
        dev = torch.device(f"npu:{torch.npu.current_device()}")
        if attn.o_groups not in (8, 16) or attn.o_lora_rank != _O_LORA_RANK:
            return None
        if attn.per_group_dim != _K_TILE:
            logger.info(
                "CSA layer %d: fused wa->wo not applicable (per_group_dim=%d, "
                "kernel needs %d)", attn.layer_id, attn.per_group_dim, _K_TILE,
            )
            return None
        # v41f kernel contract (host assert): G=16 pairs with hidden 7168,
        # G=8 with hidden 5120. GLM-5.x (hidden 7168) therefore requires the
        # full 16-group tile, i.e. attention TP size 1 (pure TP or attn-DP).
        g = attn.n_local_groups
        if not (
            (g == 16 and attn.hidden_size == 7168)
            or (g == 8 and attn.hidden_size == 5120)
        ):
            logger.info(
                "CSA layer %d: fused wa->wo not applicable (local_groups=%d, "
                "hidden=%d); v41f supports (16, 7168) or (8, 5120) per rank. "
                "Falling back to the small-op chain.",
                attn.layer_id, g, attn.hidden_size,
            )
            return None
        wa = attn._wo_a_native()
        if tuple(wa.shape) != (attn.n_local_groups, attn.o_lora_rank, _K_TILE):
            return None
        packed = self._pack_o_weight(attn.wo_b)
        if packed is None:
            logger.info(
                "CSA layer %d: fused wa->wo skipped (wo_b layout/dtype does "
                "not match the mxfp8 packing contract); falling back.",
                attn.layer_id,
            )
            return None
        o_data, o_sf = packed
        hidden = attn.hidden_size
        bias = getattr(attn.wo_b, "bias", None)
        if bias is not None and bias.numel():
            logger.info("CSA layer %d: fused wa->wo skipped (wo_b bias unsupported)", attn.layer_id)
            return None
        args = dict(hidden=hidden)
        args.update(wv_weight=wa.to(dev), o_weight=(o_data, o_sf))
        self._args = args
        logger.info(
            "CSA layer %d: fused wa->wo enabled (G=%d R=%d K=%d H=%d)",
            attn.layer_id, attn.o_groups,
            attn.o_lora_rank, _K_TILE, hidden,
        )
        return self._args

    # -- forward -----------------------------------------------------------
    def project(self, x3d: torch.Tensor) -> Optional[torch.Tensor]:
        """x3d: [T, G, D] bf16 contiguous attention output. Returns [T, H]."""
        args = self.prepare()
        if args is None:
            return None
        t = x3d.size(0)
        # Transient per-call output (FIA-style). Under graph capture this
        # allocation lands in the graph's private memory pool, so the captured
        # address is owned by the graph and never reused by a later eager call.
        y = torch.empty(
            (t, args["hidden"]), dtype=torch.bfloat16, device=x3d.device
        )
        # api = _load_v41f()
        # if api is None:
        #     return None
        # api(x=x3d, wv_weight=args["wv_weight"], o_weight=args["o_weight"], y=y)
        from sglang.kernels.ops.attention.csa.wv_o_proj import v41f_wv_o_proj
        v41f_wv_o_proj(x=x3d, wv_weight=args["wv_weight"], o_weight=args["o_weight"], y=y)

        return y


def use_fused_output_proj(attn, out: torch.Tensor) -> Optional[torch.Tensor]:
    """Entry point used from ``GlmCsaAttention.forward``.

    ``out`` is the raw backend output shaped [T, n_local_heads, head_dim] or
    [T, G, D] (bf16).  Returns the projected [T, hidden] tensor, or ``None``
    when the fused path does not apply (caller keeps the eager chain).
    """
    if not fused_wa_wo_enabled():
        return None
    if out.dim() == 2:
        d = attn.n_local_groups * attn.per_group_dim
        if out.size(-1) != d:
            return None
        out3 = out.view(out.size(0), attn.n_local_groups, attn.per_group_dim)
    elif out.dim() == 3 and out.shape[1] * out.shape[2] == attn.n_local_groups * attn.per_group_dim:
        out3 = out.reshape(out.size(0), attn.n_local_groups, attn.per_group_dim)
    else:
        return None
    holder = getattr(attn, "_fused_wa_wo", None)
    if holder is None or holder.attn is not attn:
        holder = attn._fused_wa_wo = FusedWaWoProj(attn)
    if not out3.is_contiguous():
        out3 = out3.contiguous()
    return holder.project(out3)
