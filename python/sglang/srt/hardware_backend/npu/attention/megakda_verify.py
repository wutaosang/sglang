"""Opt-in TP8 MegaKDA verify adapter for GLM5 Next.

Preserves two-level BF16 gate projection and writes existing speculative scratch;
central Hybrid commit remains the only writer of persistent recurrent state.
Private padded pools isolate dummy requests and Conv's reserved slot zero.
All per-forward buffers are preallocated per static shape and reused in place,
so the path is safe inside the decode CUDA graph. LoRA and row-parallel
communication-owned paths still use the original backend.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import sys
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_MEGA_MODULE = None  # cached module, or False after a failed lookup


def _megakda_enabled() -> bool:
    return os.environ.get("SGLANG_NPU_MEGAKDA_VERIFY", "0").lower() in (
        "1",
        "true",
        "on",
    )


def _load_mega_module():
    """Load the DSL ``mega_recurrent_kda`` module (cached, NPU-only)."""
    global _MEGA_MODULE
    if _MEGA_MODULE is not None:
        return None if _MEGA_MODULE is False else _MEGA_MODULE
    import torch_npu  # noqa: F401  (the DSL module import requires it)

    path = os.environ.get("SGLANG_MEGAKDA_MODULE") or str(
        Path(__file__).with_name("cannbot") / "mega_recurrent_kda.py"
    )
    if not path or not os.path.isfile(path):
        logger.warning(
            "MegaKDA operator file %s is missing; verify stays disabled.", path
        )
        _MEGA_MODULE = False
        return None
    spec = importlib.util.spec_from_file_location("_sglang_cannbot_megakda", path)
    if spec.name in sys.modules:
        module = sys.modules[spec.name]
        if Path(module.__file__).resolve() != Path(path).resolve():
            raise RuntimeError("MegaKDA already loaded from a different path")
        _MEGA_MODULE = module
        return module
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    if "output_gate" not in inspect.signature(module.mega_recurrent_kda).parameters:
        logger.warning("MegaKDA module lacks the two-level GLM output-gate API; disabled")
        _MEGA_MODULE = False
        return None
    _MEGA_MODULE = module
    return module


@dataclasses.dataclass
class MegaKDAWeights:
    """TP-local weights in the layouts consumed by mega_recurrent_kda."""

    n_heads: int  # N (6 / 12 / 24 for TP16 / 8 / 4)
    qkv_weight: torch.Tensor  # BF16 FRACTAL_NZ [3P, H], rows Q|K|V
    decay_a_weight: torch.Tensor  # BF16 FRACTAL_NZ [D, H]
    decay_b_weight: torch.Tensor  # BF16 FRACTAL_NZ [P, D]
    beta_weight: torch.Tensor  # BF16 FRACTAL_NZ [N, H]
    gate_weight: torch.Tensor  # Unused NZ ABI slot when output_gate is supplied
    gate_a: torch.Tensor  # BF16 [D,H], original two-level projection
    gate_b: torch.Tensor  # BF16 [P,D]
    norm_weight: torch.Tensor  # FP32 ND [D]
    output_weight: torch.Tensor  # BF16 FRACTAL_NZ [H, P]
    conv1d_weight: torch.Tensor  # BF16 ND [4, 3P]
    a_log: torch.Tensor  # FP32 [N]
    dt_bias: torch.Tensor  # FP32 [N, D]
    rms_norm_eps: float


def _nz(weight: torch.Tensor) -> torch.Tensor:
    """Cast to BF16, take an allocation root, and convert to FRACTAL_NZ.

    Row slices of fused weights are contiguous *views* with a nonzero
    storage offset, which the kernel rejects; ``clone()`` gives every
    argument an independent allocation root.
    """
    import torch_npu

    root = weight.detach().to(torch.bfloat16).clone().contiguous()
    return torch_npu.npu_format_cast(root, torch_npu.Format.FRACTAL_NZ)


_MXFP8_BLOCK_SIZE = 32


def _linear_weight_bf16(module) -> torch.Tensor:
    """Return a module's weight as BF16 ``[out, in]``.

    Unquantized modules already store ``[out, in]`` BF16. ModelSlim MXFP8
    modules store a transposed ``[in, out]`` float8_e4m3fn payload plus an
    e8m0 block scale (``weight_scale_inv``, shape ``[in // 64, out, 2]``);
    decode that back to the exact per-element value the MXFP8 matmul uses.
    The fused kernel consumes plain BF16 weights, so this is the only way to
    keep the feature enabled on a quantized checkpoint.
    """
    weight = module.weight.detach()
    if weight.dtype == torch.bfloat16:
        return weight
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"unsupported linear weight dtype {weight.dtype} "
            "(expected BF16 or float8_e4m3fn)"
        )
    scale = getattr(module, "weight_scale_inv", None)
    if scale is None:
        raise ValueError("MXFP8 weight is missing weight_scale_inv")
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _dequant_e4m3fn_to_float32,
    )

    # ``weight`` is [in, out]; decode the e4m3 payload without a dtype cast
    # (aclnnInplaceCopy rejects fp8 -> fp32 on Ascend 950). The stored weight
    # is a transposed view, so materialize the logical [in, out] order first.
    payload = _dequant_e4m3fn_to_float32(weight.contiguous())
    in_dim, out_dim = payload.shape
    # e8m0 block scale: one byte per 32 inputs, packed as two bytes per
    # 64-input block. value = 2 ** (byte - 127).
    scale_bytes = scale.detach()
    if scale_bytes.dtype != torch.uint8:
        scale_bytes = scale_bytes.view(torch.uint8)
    exponent = scale_bytes.to(torch.float32) - 127.0
    block_scale = torch.pow(
        torch.tensor(2.0, dtype=torch.float32, device=exponent.device), exponent
    )
    # [blocks, out, 2] -> [blocks, 2, out] -> [(block, pair), out], i.e. one
    # row per 32-input block in ascending K order.
    block_scale = block_scale.permute(0, 2, 1).reshape(-1, out_dim)
    block_scale = block_scale.repeat_interleave(_MXFP8_BLOCK_SIZE, dim=0)[:in_dim]
    return (payload * block_scale).t().to(torch.bfloat16).contiguous()


def _split_fg_b_weight(module, projection_size: int, head_dim: int):
    """Recover (Wfb [P, D], Wgb [P, D]) from ``fused_fg_b_proj``.

    The batched linear may pack the two per-branch weights either as
    ``[2, P, D]`` or as ``[2P, D]`` rows; both are asserted at runtime because
    the packing is only observable on a live module.
    """
    weight = module.weight.detach()
    if weight.dim() == 3 and weight.shape[0] == 2:
        return weight[0], weight[1]
    if weight.dim() == 2 and weight.shape[0] == 2 * projection_size:
        return weight[:projection_size], weight[projection_size:]
    raise ValueError(
        f"unexpected fused_fg_b_proj weight shape {tuple(weight.shape)}"
    )


def _head_group_size(local_num_heads: int) -> int:
    """Largest kernel-supported head group that tiles ``local_num_heads``.

    The fused kernel accepts N in (6, 12, 24). DP attention on one node keeps
    all 96 heads per rank, so the adapter runs the kernel once per 24-head
    group and sums the partial output projections. This is exact because
    RMSNorm, the recurrence and the conv are per-head, and the output
    projection is linear in the head axis.
    """
    for group in (24, 12, 6):
        if local_num_heads % group == 0:
            return group
    raise ValueError(
        f"local_num_heads={local_num_heads} is not divisible by 6/12/24"
    )


def _build_weights(model_layer) -> Optional[list[MegaKDAWeights]]:
    """Extract and convert one layer's TP-local weights (may return None)."""
    n = int(model_layer.local_num_heads)
    d = int(model_layer.head_dim)
    p = n * d
    h = int(model_layer.hidden_size)

    if hasattr(model_layer, "qkv_proj"):
        wqkv = _linear_weight_bf16(model_layer.qkv_proj)  # [3P, H], rows Q|K|V
        if model_layer.fuse_bfg:
            wbfg = _linear_weight_bf16(model_layer.fused_bfg_a_proj)  # [N+2D, H]
            beta = wbfg[:n]
            decay_a = wbfg[n : n + d]
            gate_a = wbfg[n + d : n + 2 * d]
            decay_b, gate_b = _split_fg_b_weight(
                model_layer.fused_fg_b_proj, p, d
            )
        else:
            beta = _linear_weight_bf16(model_layer.b_proj)  # [N, H]
            decay_a = _linear_weight_bf16(model_layer.f_a_proj)  # [D, H]
            decay_b = model_layer.f_b_proj.weight.detach()  # [P, D]
            gate_a = _linear_weight_bf16(model_layer.g_a_proj)  # [D, H]
            gate_b = model_layer.g_b_proj.weight.detach()  # [P, D]
    elif model_layer.do_fuse_qkvbfg:
        fused = _linear_weight_bf16(model_layer.fused_qkvbfg_a_proj)
        # Rows: [Q|K|V (3P) | beta (N) | f_a (D) | g_a (D)] per rank.
        wqkv = fused[: 3 * p]
        beta = fused[3 * p : 3 * p + n]
        decay_a = fused[3 * p + n : 3 * p + n + d]
        gate_a = fused[3 * p + n + d : 3 * p + n + 2 * d]
        decay_b, gate_b = _split_fg_b_weight(model_layer.fused_fg_b_proj, p, d)
    else:
        return None

    for name, weight, shape in (
        ("qkv", wqkv, (3 * p, h)),
        ("beta", beta, (n, h)),
        ("decay_a", decay_a, (d, h)),
        ("decay_b", decay_b, (p, d)),
        ("gate_a", gate_a, (d, h)),
        ("gate_b", gate_b, (p, d)),
    ):
        if tuple(weight.shape) != shape:
            raise ValueError(
                f"MegaKDA {name} weight shape {tuple(weight.shape)} != {shape}"
            )
        if weight.dtype != torch.bfloat16:
            raise ValueError(
                f"MegaKDA {name} weight dtype {weight.dtype} is not BF16"
            )

    conv_weight = (
        model_layer.qkv_conv1d.weight.detach().squeeze(1).t().to(torch.bfloat16)
    ).contiguous()  # [4, 3P]

    a_log = model_layer.attn.A_log.detach().reshape(-1).float().contiguous()
    dt_bias = model_layer.attn.dt_bias.detach().reshape(n, d).float().contiguous()
    norm_weight = model_layer.o_norm.weight.detach().float().contiguous()
    if norm_weight.numel() != d:
        raise ValueError("MegaKDA o_norm weight must be per-channel [D]")
    output_weight = _linear_weight_bf16(model_layer.o_proj)  # [H, P]
    if tuple(output_weight.shape) != (h, p):
        raise ValueError(
            f"MegaKDA output projection shape {tuple(output_weight.shape)} != {(h, p)}"
        )

    group = _head_group_size(n)
    bundles = []
    for head0 in range(0, n, group):
        head1 = head0 + group
        pg = group * d
        # Q|K|V head slices are three disjoint row ranges of the fused qkv.
        qkv_rows = torch.cat(
            [
                torch.arange(proj * p + head0 * d, proj * p + head1 * d)
                for proj in range(3)
            ]
        ).to(wqkv.device)
        qkv_g = wqkv.index_select(0, qkv_rows)
        # Pre-pack to the kernel's canonical [QKV, head, tap, channel] layout
        # so the hot path never re-materializes conv weights.
        conv_g = (
            conv_weight.index_select(1, qkv_rows)
            .view(4, 3, group, d)
            .permute(1, 2, 0, 3)
            .contiguous()
        )
        # Keep the two original GEMMs and their BF16 intermediate rounding.
        gate_weight = torch.zeros(
            (pg, h), dtype=torch.bfloat16, device=gate_a.device
        )
        bundles.append(
            MegaKDAWeights(
                n_heads=group,
                qkv_weight=_nz(qkv_g),
                decay_a_weight=_nz(decay_a),
                decay_b_weight=_nz(decay_b[head0 * d : head1 * d]),
                beta_weight=_nz(beta[head0:head1]),
                gate_weight=_nz(gate_weight),
                gate_a=gate_a.clone().contiguous(),
                gate_b=gate_b[head0 * d : head1 * d].clone().contiguous(),
                norm_weight=norm_weight,
                output_weight=_nz(output_weight[:, head0 * d : head1 * d]),
                conv1d_weight=conv_g.contiguous(),
                a_log=a_log[head0:head1].contiguous(),
                dt_bias=dt_bias[head0:head1].contiguous(),
                rms_norm_eps=float(getattr(model_layer.o_norm, "eps", 1e-5)),
            )
        )
    return bundles


def prepare_megakda_weights(model_layer) -> Optional[list[MegaKDAWeights]]:
    """Build (once) and stash the weight bundles on the attention layer.

    The bundles cache FRACTAL_NZ copies; reloading weights after the first
    preparation requires a restart while MegaKDA verify is enabled.
    """
    try:
        bundles = _build_weights(model_layer)
    except Exception as error:  # noqa: BLE001 - fall back loudly, not fatally
        logger.warning(
            "MegaKDA verify weights unavailable on layer %s: %s",
            model_layer.layer_idx,
            error,
        )
        bundles = None
    model_layer.attn._megakda_weights = bundles
    return bundles


def active_megakda_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    return getattr(backend, "linear_attn_backend", backend)


def megakda_verify_eligible(model_layer, forward_batch, hidden_states) -> bool:
    if not _megakda_enabled() or hidden_states.device.type != "npu":
        return False
    if not forward_batch.forward_mode.is_target_verify() or forward_batch.spec_info is None:
        return False
    from sglang.srt.runtime_context import get_forward, get_lora

    if get_lora().enable_lora or get_lora().lora_paths or get_forward().sp_active:
        return False
    if model_layer.o_proj.reduce_results or model_layer.o_proj.use_decode_attn_tp:
        return False
    local_heads = int(model_layer.local_num_heads)
    if (model_layer.head_dim != 128 or model_layer.conv_size != 4
            or model_layer.hidden_size != 7168 or model_layer.num_heads != 96
            or local_heads % 6 != 0 or local_heads > 96
            or model_layer.attn.lower_bound is None
            or hidden_states.dtype != torch.bfloat16):
        return False
    if int(forward_batch.spec_info.draft_token_num) not in (4, 6, 8):
        return False
    batch_size = int(forward_batch.batch_size)
    if not 1 <= batch_size <= 256:
        return False
    # The kernel validates model_batch against tp = 96 // N; pad to the same
    # alignment here so an eligible step can never fail inside the kernel.
    group = _head_group_size(local_heads)
    tp = 96 // group
    align = max(8, tp)
    padded_batch = (batch_size + align - 1) // align * align
    if padded_batch % tp != 0 or padded_batch > 32 * tp:
        return False
    backend = active_megakda_backend()
    if not hasattr(backend, "forward_megakda_verify"):
        return False
    if getattr(backend.forward_metadata, "retrieve_next_sibling", None) is not None:
        # The recurrence processes a linear candidate chain, not a branch tree.
        return False
    if _load_mega_module() is None:
        return False
    if not getattr(model_layer.attn, "_megakda_prepared", False):
        model_layer.attn._megakda_prepared = True
        prepare_megakda_weights(model_layer)
    return getattr(model_layer.attn, "_megakda_weights", None) is not None


def _verify_scratch(
    layer,
    padded_batch,
    seq_len,
    steps,
    conv_len,
    hidden_size,
    n_full,
    d,
    dtype,
    device,
):
    """Per-(padded_batch, seq_len) fixed buffers reused across forwards.

    Allocating/zeroing the multi-megabyte state pools on every layer forward
    dominated the MegaKDA input-assembly cost.  The buffers are keyed by the
    graph's static shape so capture and replay keep stable addresses; only the
    live rows are rewritten each forward, padded rows stay inert.
    """
    cache = getattr(layer, "_megakda_verify_scratch", None)
    if cache is None:
        cache = {}
        layer._megakda_verify_scratch = cache
    key = (padded_batch, seq_len, steps, conv_len, str(device))
    buf = cache.get(key)
    if buf is None:
        buf = {
            "mega_hidden": torch.zeros(
                (padded_batch, seq_len, hidden_size), dtype=dtype, device=device
            ),
            "output_sum": torch.zeros(
                (padded_batch, seq_len, hidden_size),
                dtype=torch.float32,
                device=device,
            ),
            "temporal_src": torch.empty(
                (padded_batch, n_full, d, d), dtype=torch.float32, device=device
            ),
            "conv_updates": torch.empty(
                (padded_batch, conv_len, 3 * n_full * d),
                dtype=dtype,
                device=device,
            ),
            "scratch_updates": torch.empty(
                (padded_batch, steps, n_full, d, d),
                dtype=torch.float32,
                device=device,
            ),
            "batch_rows": torch.arange(
                padded_batch, dtype=torch.long, device=device
            ),
            "conv_indices": torch.zeros(
                padded_batch, dtype=torch.int32, device=device
            ),
            "ssm_indices": torch.arange(
                padded_batch * seq_len, dtype=torch.int32, device=device
            ),
            "seq_lens": torch.full(
                (padded_batch,), seq_len, dtype=torch.int32, device=device
            ),
            "accepted": torch.ones(
                padded_batch, dtype=torch.int32, device=device
            ),
            "groups": {},
        }
        cache[key] = buf
    return buf


def _verify_group_scratch(
    scratch,
    n,
    head0,
    head1,
    p,
    p_full,
    padded_batch,
    seq_len,
    conv_len,
    d,
    conv_dtype,
    state_dtype,
    device,
):
    """Per-head-group pools and column maps, allocated once per shape."""
    key = (n, head0)
    g = scratch["groups"].get(key)
    if g is None:
        g = {
            "conv_pool": torch.zeros(
                (padded_batch + 1, conv_len, 3 * p),
                dtype=conv_dtype,
                device=device,
            ),
            "state_pool": torch.zeros(
                (padded_batch * seq_len, n, d, d),
                dtype=state_dtype,
                device=device,
            ),
            "conv_cols": torch.cat(
                [
                    torch.arange(
                        proj * p_full + head0 * d,
                        proj * p_full + head1 * d,
                        device=device,
                    )
                    for proj in range(3)
                ]
            ),
            "conv_src": torch.empty(
                (padded_batch, conv_len, 3 * p),
                dtype=conv_dtype,
                device=device,
            ),
            "state_src": torch.empty(
                (padded_batch, n, d, d), dtype=state_dtype, device=device
            ),
        }
        scratch["groups"][key] = g
    return g


def run_megakda_verify(backend, layer, forward_batch, raw_hidden, weights):
    module = _load_mega_module()
    if module is None:
        raise RuntimeError("MegaKDA module is unavailable")
    if not weights:
        raise ValueError("MegaKDA verify has no weight bundles")
    metadata = backend.forward_metadata
    query_start_loc = metadata.query_start_loc
    seq_len = int(forward_batch.spec_info.draft_token_num)
    batch_size = int(query_start_loc.numel() - 1)
    if seq_len not in (4, 6, 8):
        raise ValueError("MegaKDA verify supports S4/S6/S8")
    if raw_hidden.dtype != torch.bfloat16 or raw_hidden.shape[-1] != 7168:
        raise ValueError("MegaKDA verify requires BF16 hidden [T,7168]")
    # Graph-safe: never read token/slot values back to the host. Target-verify
    # graphs are dense (every request contributes exactly seq_len tokens), so
    # the token count is a static shape product. Ragged eager batches keep the
    # existing scatter path.
    num_dense_tokens = batch_size * seq_len
    hidden_size = raw_hidden.shape[-1]
    dense = raw_hidden.shape[0] == num_dense_tokens
    dense_token_indices = None
    if dense:
        tokens = num_dense_tokens
        dense_hidden = raw_hidden.reshape(
            batch_size, seq_len, hidden_size
        ).contiguous()
    else:
        starts = query_start_loc.detach().cpu().tolist()
        lengths = [b - a for a, b in zip(starts, starts[1:])]
        if starts[0] != 0 or any(x < 0 or x > seq_len for x in lengths):
            raise ValueError("invalid verify token boundaries")
        tokens = starts[-1]
        if tokens > raw_hidden.shape[0]:
            raise ValueError("verify boundaries exceed hidden rows")
        from sglang.srt.layers.attention.linear.kda_backend import ragged_verify_dense_scatter_indices

        dense_token_indices = ragged_verify_dense_scatter_indices(
            query_start_loc=query_start_loc, seq_len=tokens, draft_token_num=seq_len)
        dense_hidden = backend._scatter_tokens_to_dense(
            raw_hidden[:tokens], dense_token_indices, num_dense_tokens).reshape(
                batch_size, seq_len, hidden_size).contiguous()

    cache = backend.state_layer_cache(layer.layer_id)
    conv_states, intermediate = cache.conv[0], cache.intermediate_ssm
    d = 128
    n_full = sum(int(bundle.n_heads) for bundle in weights)
    p_full = n_full * d
    if (intermediate is None or intermediate.ndim != 5
            or intermediate.shape[1] < seq_len
            or tuple(intermediate.shape[2:]) != (n_full, d, d)
            or intermediate.dtype != torch.float32
            or tuple(cache.temporal.shape[1:]) != (n_full, d, d)
            or cache.temporal.dtype != torch.float32
            or conv_states.ndim != 3 or conv_states.shape[1] < seq_len + 2
            or conv_states.shape[2] != 3 * p_full or conv_states.dtype != torch.bfloat16):
        raise ValueError("MegaKDA verify state layout/dtype is unsupported")
    cache_indices = metadata.mamba_cache_indices[:batch_size].long()
    scratch_indices = backend.verify_intermediate_state_indices[:batch_size].long()
    # Keep every per-request op static: padded rows are detected from the
    # graph-refreshed query_start_loc (zero length) instead of a host read.
    # Padded rows carry the reserved mamba padding slot 0, so writing their
    # untouched state back is a no-op.
    starts_dev = query_start_loc[: batch_size + 1]
    lengths_dev = starts_dev[1:] - starts_dev[:-1]
    valid = lengths_dev > 0
    safe_slots = cache_indices.clamp(0, conv_states.shape[0] - 1)
    safe_scratch = scratch_indices.clamp(0, intermediate.shape[0] - 1)
    tp = max(96 // int(bundle.n_heads) for bundle in weights)
    align = max(8, tp)
    padded_batch = (batch_size + align - 1) // align * align
    device = raw_hidden.device
    conv_len = conv_states.shape[1]
    steps = intermediate.shape[1]
    scratch = _verify_scratch(
        layer,
        padded_batch,
        seq_len,
        steps,
        conv_len,
        hidden_size,
        n_full,
        d,
        raw_hidden.dtype,
        device,
    )
    mega_hidden = scratch["mega_hidden"]
    mega_hidden[:batch_size].copy_(dense_hidden)
    batch_rows = scratch["batch_rows"][:batch_size]
    conv_rows = torch.where(valid, batch_rows + 1, torch.zeros_like(batch_rows))
    conv_indices = scratch["conv_indices"]
    conv_indices[:batch_size] = conv_rows.to(torch.int32)
    ssm_indices = scratch["ssm_indices"]
    seq_lens = scratch["seq_lens"]
    accepted = scratch["accepted"]
    # Retain GLM's two-level BF16 gate instead of multiplying its weights.
    ga = torch.nn.functional.linear(mega_hidden, weights[0].gate_a)
    output_sum = scratch["output_sum"]
    output_sum.zero_()
    # Snapshot the original state once; each head group only rewrites its slice.
    temporal_src = scratch["temporal_src"]
    torch.index_select(
        cache.temporal, 0, safe_slots, out=temporal_src[:batch_size]
    )
    conv_updates = scratch["conv_updates"]
    torch.index_select(
        conv_states, 0, safe_slots, out=conv_updates[:batch_size]
    )
    scratch_updates = scratch["scratch_updates"]
    torch.index_select(
        intermediate, 0, safe_scratch, out=scratch_updates[:batch_size]
    )
    valid_b = valid.view(batch_size, 1, 1)
    valid_s4 = valid.view(batch_size, 1, 1, 1)
    valid_s5 = valid.view(batch_size, 1, 1, 1, 1)
    head0 = 0
    for bundle in weights:
        n = int(bundle.n_heads)
        p = n * d
        head1 = head0 + n
        # Private pools prevent padded requests and the reserved Conv slot 0
        # from aliasing real SGLang requests (where request slot 0 is valid).
        g = _verify_group_scratch(
            scratch,
            n,
            head0,
            head1,
            p,
            p_full,
            padded_batch,
            seq_len,
            conv_len,
            d,
            conv_states.dtype,
            cache.temporal.dtype,
            device,
        )
        conv_pool = g["conv_pool"]
        state_pool = g["state_pool"]
        conv_cols = g["conv_cols"]
        conv_src = g["conv_src"][:batch_size]
        torch.index_select(
            conv_updates[:batch_size], 2, conv_cols, out=conv_src
        )
        conv_src.masked_fill_(~valid_b, 0)
        conv_pool.index_copy_(0, conv_rows, conv_src)
        state_src = g["state_src"][:batch_size]
        state_src.copy_(temporal_src[:batch_size, head0:head1])
        state_src.masked_fill_(~valid_s4, 0)
        state_pool.index_copy_(0, batch_rows * seq_len, state_src)
        gate = torch.nn.functional.linear(ga, bundle.gate_b).contiguous()
        output = module.mega_recurrent_kda(
            mega_hidden, bundle.qkv_weight, bundle.decay_a_weight,
            bundle.decay_b_weight, bundle.beta_weight, bundle.gate_weight,
            bundle.norm_weight, bundle.output_weight, bundle.conv1d_weight,
            conv_pool, state_pool, conv_indices, ssm_indices, seq_lens, accepted,
            A_log=bundle.a_log, dt_bias=bundle.dt_bias, scale=d**-0.5,
            lower_bound=float(layer.lower_bound), rms_norm_eps=bundle.rms_norm_eps,
            output_gate=gate)
        output_sum += output.float()
        # Only scratch changes during Verify; Hybrid remains the sole SSM commit.
        snapshots = state_pool.view(padded_batch, seq_len, n, d, d)[:batch_size]
        dst = scratch_updates[:batch_size, :seq_len, head0:head1]
        dst.copy_(torch.where(valid_s5, snapshots, dst))
        conv_group = torch.where(valid_b, conv_pool[1 : batch_size + 1], conv_src)
        conv_updates[:batch_size, :, conv_cols] = conv_group
        head0 = head1
    intermediate.index_copy_(0, safe_scratch, scratch_updates[:batch_size])
    conv_states.index_copy_(0, safe_slots, conv_updates[:batch_size])
    real = output_sum[:batch_size].reshape(
        num_dense_tokens, hidden_size
    ).to(raw_hidden.dtype)
    if dense_token_indices is not None:
        padded = real.new_zeros((num_dense_tokens + 1, hidden_size))
        padded[:num_dense_tokens].copy_(real)
        real = padded.index_select(0, dense_token_indices.long())
    result = raw_hidden.new_zeros(raw_hidden.shape)
    result[:tokens].copy_(real)
    return result
