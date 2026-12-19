"""Fused CSA output projection with BF16 wo_a and MXFP8 wo_b.

The local Ascend 950 TileLang kernel supports 16 groups and hidden size
7168. A compatible standalone or DeepGEMM v41f kernel also supports 8
groups and hidden size 5120. Other layouts use the model's unfused path.
Set SGLANG_GLM_CSA_FUSED_WA_WO=0 or SGLANG_CSA_WOA_FP32=1 to disable fusion.
"""

import logging
import os
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

_DEFAULT_BISHENG_FLAGS = (
    "-nostdinc++ -isystem /usr/include/c++/11 "
    "-isystem /usr/include/aarch64-linux-gnu/c++/11"
)

_DISABLE_VALUES = ("0", "false", "no")
_EXTENSION_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
)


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


def _load_tilelang_v41f():
    try:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35():
            return None
        import tilelang

        # The local kernel verifies the device argument ABI for this version.
        if getattr(tilelang, "__version__", None) != "0.1.16":
            return None
        from sglang.kernels.ops.attention.csa import wv_o_proj

        api = wv_o_proj.v41f_wv_o_proj
        if callable(api):
            return api, getattr(wv_o_proj, "prepare_for_tokens", None)
        return None
    except _EXTENSION_ERRORS as exc:
        logger.debug("TileLang v41f unavailable: %s", exc)
        return None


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
    except _EXTENSION_ERRORS as exc:
        logger.debug("standalone v41f extension import failed: %s", exc)
        return None
    try:
        root = os.environ.get("SGLANG_GLM_CSA_V41F_EXT_ROOT", "").strip()
        if not root:
            root = os.path.dirname(os.path.realpath(ext.__file__))
        ext.init("0.1.6", root)
    except _EXTENSION_ERRORS as exc:
        logger.warning("standalone v41f extension init failed: %s", exc)
        return None
    logger.info("fused wa->wo: using standalone v41f extension %s", ext.__file__)
    return getattr(ext, "v41f_wv_o_proj", None)


@lru_cache(maxsize=1)
def _load_v41f():
    # Older builds only expose a tuple(FP8) overload.
    def supports_bf16(api):
        return callable(api) and "x: torch.Tensor" in (api.__doc__ or "")

    api = _load_standalone_v41f()
    if supports_bf16(api):
        return api
    try:
        from deep_gemm import experimental as exp

        api = getattr(exp, "v41f_wv_o_proj", None)
        if supports_bf16(api):
            return api
    except _EXTENSION_ERRORS as exc:
        logger.debug("v41f import failed: %s", exc)
    return None


@lru_cache(maxsize=2)
def _resolve_v41f(groups, hidden):
    if _switch_disabled() or os.environ.get("SGLANG_CSA_WOA_FP32", "").strip() == "1":
        return None
    if (groups, hidden) == (16, 7168):
        api = _load_tilelang_v41f()
        if api is not None:
            return api
    elif (groups, hidden) != (8, 5120):
        return None
    api = _load_v41f()
    return (api, None) if api is not None else None


@lru_cache(maxsize=512)
def _api_for_tokens(api, prepare, tokens):
    # Failure before the first launch is recoverable. Never retry a kernel
    # that may have already written part of the output.
    if prepare is not None:
        try:
            prepare(tokens)
        except _EXTENSION_ERRORS as exc:
            logger.warning("TileLang wa->wo build failed for T=%d: %s", tokens, exc)
            return _load_v41f()
    return api


def fused_wa_wo_enabled() -> bool:
    """Whether a fused kernel is available for the full GLM-5.x layout."""
    return _resolve_v41f(16, 7168) is not None


class FusedWaWoProj:
    """Prepared arguments for one ``v41f_wv_o_proj`` call per CSA layer.

    Built lazily at first forward; returns ``None`` when the layer does not
    match the kernel contract so the caller keeps the eager chain.
    """

    def __init__(self, attn) -> None:
        self.attn = attn
        self._args: dict | None = None
        self._tried = False

    # -- weight preparation ------------------------------------------------
    @staticmethod
    def _pack_o_weight(wo_b_layer):
        """Return ``(fp8 [H,K], int16 sf view (H,K/64) strides (1,H))``.

        NPUMXFP8LinearMethod leaves a transposed [K,H] payload with
        [K/64,H,2] UE8M0 codes. Each int16 holds both codes for a single
        output channel and a single 64-element slice of the reduction.
        """
        w_kn = getattr(wo_b_layer, "weight", None)
        if w_kn is None or w_kn.ndim != 2 or w_kn.dtype != torch.float8_e4m3fn:
            return None
        k, h = w_kn.shape
        if k % 64 or w_kn.stride() != (1, k):
            return None
        scale = getattr(wo_b_layer, "weight_scale_inv", None)
        if (
            scale is None
            or scale.shape != (k // 64, h, 2)
            or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            or scale.device != w_kn.device
        ):
            return None
        # Pack the trailing byte pair before transposing the two logical
        # dimensions. Splitting the byte planes would mix output channels.
        codes = scale.detach().view(torch.uint8)
        pairs = codes.to("cpu").contiguous().view(torch.int16).squeeze(-1)
        return w_kn.T, pairs.to(w_kn.device).T

    def prepare(self):
        if self._tried:
            return self._args
        self._tried = True
        attn = self.attn
        g, hidden = attn.n_local_groups, attn.hidden_size
        if (
            g != attn.o_groups
            or attn.o_lora_rank != _O_LORA_RANK
            or attn.per_group_dim != _K_TILE
        ):
            return None
        api = _resolve_v41f(g, hidden)
        if api is None:
            return None
        wa = attn._wo_a_native()
        if (
            wa.shape != (g, _O_LORA_RANK, _K_TILE)
            or wa.dtype != torch.bfloat16
            or not wa.is_contiguous()
        ):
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
        if o_data.shape != (hidden, g * _O_LORA_RANK) or wa.device != o_data.device:
            return None
        bias = getattr(attn.wo_b, "bias", None)
        if bias is not None and bias.numel():
            logger.info(
                "CSA layer %d: fused wa->wo skipped (wo_b bias unsupported)",
                attn.layer_id,
            )
            return None
        self._args = {
            "api": api,
            "hidden": hidden,
            "wv_weight": wa,
            "o_weight": (o_data, o_sf),
        }
        logger.info(
            "CSA layer %d: fused wa->wo enabled (G=%d R=%d K=%d H=%d)",
            attn.layer_id,
            attn.o_groups,
            attn.o_lora_rank,
            _K_TILE,
            hidden,
        )
        return self._args

    # -- forward -----------------------------------------------------------
    def project(self, out: torch.Tensor, ghost=None) -> torch.Tensor | None:
        """Project a flat or grouped BF16 attention output to [T, H]."""
        args = self.prepare()
        if args is None or out.device != args["wv_weight"].device:
            return None
        t = out.size(0)
        if ghost is not None:
            if args["api"][1] is None or t != 96 or not _masked_mid_available():
                return None
            api = args["api"][0]
        else:
            api = _api_for_tokens(*args["api"], t)
        if api is None:
            return None
        x3d = out.reshape(t, self.attn.n_local_groups, _K_TILE).contiguous()
        # Transient per-call output (FIA-style). Under graph capture this
        # allocation lands in the graph's private memory pool, so the captured
        # address is owned by the graph and never reused by a later eager call.
        y = torch.empty((t, args["hidden"]), dtype=torch.bfloat16, device=x3d.device)
        kwargs = {} if ghost is None else {"ghost": ghost}
        api(x=x3d, wv_weight=args["wv_weight"], o_weight=args["o_weight"], y=y, **kwargs)
        return y


@lru_cache(maxsize=1)
def _masked_mid_available():
    # Compile and verify the pointer layout before launching anything.
    try:
        from sglang.kernels.ops.attention.csa.wv_o_proj import _fused_splitk_mid

        _fused_splitk_mid(96, True)
    except Exception as exc:
        logger.warning("CSA fused ghost mask unavailable, keeping masked_fill_: %s", exc)
        return False
    logger.info("CSA fused ghost mask enabled for TileLang wo_a -> wo_b T=96")
    return True


def use_fused_output_proj(attn, out: torch.Tensor, *, ghost=None) -> torch.Tensor | None:
    """Entry point used from ``GlmCsaAttention.forward``.

    ``out`` is the raw backend output shaped [T, n_local_heads, head_dim] or
    [T, G, D] (bf16).  Returns the projected [T, hidden] tensor, or ``None``
    when the fused path does not apply (caller keeps the eager chain).
    """
    eligible = (
        out.device.type == "npu"
        and out.dtype == torch.bfloat16
        and out.numel() > 0
        and out.ndim in (2, 3)
        and out.numel() == out.size(0) * attn.n_local_groups * attn.per_group_dim
    )
    if eligible:
        holder = getattr(attn, "_fused_wa_wo", None)
        if holder is None or holder.attn is not attn:
            holder = attn._fused_wa_wo = FusedWaWoProj(attn)
        if ghost is not None:
            projected = holder.project(out, ghost)
            if projected is not None:
                return projected
    # Includes standalone, DeepGEMM, disabled fusion and build failures. The
    # caller may immediately consume out with an unfused, row-wise projection.
    if ghost is not None:
        out.masked_fill_(ghost.unsqueeze(-1), 0)
    return holder.project(out) if eligible else None
