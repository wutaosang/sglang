"""Verification tests for alternating mHC/iHC fused PyTorch golden and Operator A CCE kernel."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from mhc_ihc_ops import (
        HC_MULT,
        fused_ihc_post_mhc_pre_norm_torch,
        fused_mhc_post_ihc_pre_norm,
        fused_mhc_post_ihc_pre_norm_torch,
        load_mhc_ihc_cce_library,
        presplit_ihc_fn,
        quantize_mxfp8_row_major_torch,
    )
except SyntaxError:
    _ops_path = _PROJECT_ROOT / "mhc_ihc_ops.py"
    _spec = importlib.util.spec_from_file_location("mhc_ihc_ops", _ops_path)
    assert _spec is not None and _spec.loader is not None
    _ops = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_ops)
    HC_MULT = _ops.HC_MULT
    fused_ihc_post_mhc_pre_norm_torch = _ops.fused_ihc_post_mhc_pre_norm_torch
    fused_mhc_post_ihc_pre_norm = _ops.fused_mhc_post_ihc_pre_norm
    fused_mhc_post_ihc_pre_norm_torch = _ops.fused_mhc_post_ihc_pre_norm_torch
    load_mhc_ihc_cce_library = _ops.load_mhc_ihc_cce_library
    presplit_ihc_fn = _ops.presplit_ihc_fn
    quantize_mxfp8_row_major_torch = _ops.quantize_mxfp8_row_major_torch


def calc_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Relative Frobenius norm difference."""
    if actual.numel() == 0:
        return 0.0
    a = actual.float()
    b = expected.float()
    denom = float((a * a + b * b).sum().item())
    if denom == 0.0:
        return 0.0
    return float((2.0 * (a - b).square().sum() / denom).sqrt().item())


def _decomposed_soft_clamp(t: torch.Tensor, limit: float | None) -> torch.Tensor:
    if limit is None:
        return t
    return (float(limit) * torch.tanh(t.float() / float(limit))).to(t.dtype)


def _decomposed_sinkhorn(value: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    out = value.softmax(dim=-1) + eps
    out = out / (out.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        out = out / (out.sum(dim=-1, keepdim=True) + eps)
        out = out / (out.sum(dim=-2, keepdim=True) + eps)
    return out


def _decomposed_op_a(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float,
    hc_eps: float,
    hc_post_mult_value: float,
    soft_clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = x.shape[0]
    pm = post_mix.unsqueeze(-1) if post_mix.ndim == 2 else post_mix
    # Step 1: mhc_post
    new_res = (
        x.float().unsqueeze(1) * pm.float()
        + torch.einsum("tij,tih->tjh", comb_mix.float(), residual.float())
    ).to(torch.bfloat16)
    residual_mid = _decomposed_soft_clamp(new_res, soft_clamp_limit)

    # Step 2: ihc_pre (reads first 2*hc rows of fn)
    flat = residual_mid.flatten(1).float()
    mixes_raw = F.linear(flat, fn[: 2 * HC_MULT].float())
    mixes = mixes_raw * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    pre_l, post_l = mixes[:, :HC_MULT], mixes[:, HC_MULT : 2 * HC_MULT]
    pre_mix = torch.sigmoid(pre_l * hc_scale[0].float() + hc_base[:HC_MULT].float()) + hc_eps
    post_next = (
        hc_post_mult_value * torch.sigmoid(post_l * hc_scale[1].float() + hc_base[HC_MULT : 2 * HC_MULT].float())
    ).view(t, HC_MULT, 1)
    li = (pre_mix.unsqueeze(-1) * residual_mid.float()).sum(dim=1).to(torch.bfloat16)

    # Step 3: FFN RMSNorm
    xf = li.float()
    y = ((xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)) * norm_weight.float()).to(torch.bfloat16)
    return y, residual_mid, post_next


def _decomposed_op_b(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_iters: int,
    soft_clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = x.shape[0]
    pm = post_mix.unsqueeze(-1) if post_mix.ndim == 2 else post_mix
    # Step 1: ihc_post
    new_res = (residual.float() + pm.float() * x.float().unsqueeze(1)).to(torch.bfloat16)
    residual_mid = _decomposed_soft_clamp(new_res, soft_clamp_limit)

    # Step 2: mhc_pre
    flat = residual_mid.flatten(1).float()
    mixes_raw = F.linear(flat, fn.float())
    mixes = mixes_raw * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    pre_l = mixes[:, :HC_MULT]
    post_l = mixes[:, HC_MULT : 2 * HC_MULT]
    comb_l = mixes[:, 2 * HC_MULT : (2 + HC_MULT) * HC_MULT]

    pre_mix = torch.sigmoid(pre_l * hc_scale[0].float() + hc_base[:HC_MULT].float()) + hc_pre_eps
    post_next = (
        hc_post_mult_value * torch.sigmoid(post_l * hc_scale[1].float() + hc_base[HC_MULT : 2 * HC_MULT].float())
    ).view(t, HC_MULT, 1)
    comb_logits = (comb_l * hc_scale[2].float() + hc_base[2 * HC_MULT : (2 + HC_MULT) * HC_MULT].float()).view(
        t, HC_MULT, HC_MULT
    )
    comb_next = _decomposed_sinkhorn(comb_logits, sinkhorn_iters, hc_sinkhorn_eps)

    li = (pre_mix.unsqueeze(-1) * residual_mid.float()).sum(dim=1).to(torch.bfloat16)

    # Step 3: Attn RMSNorm
    xf = li.float()
    y = ((xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm_eps)) * norm_weight.float()).to(torch.bfloat16)
    return y, residual_mid, post_next, comb_next


def _make_op_a_inputs(
    num_tokens: int,
    hidden_size: int,
    *,
    fn_rows: int = 24,
    soft_clamp_limit: float | None = None,
    norm_weight_dtype: torch.dtype = torch.bfloat16,
    post_mix_3d: bool = True,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype=dtype, device=device)

    pm_shape = (num_tokens, HC_MULT, 1) if post_mix_3d else (num_tokens, HC_MULT)
    post_mix = randn(pm_shape, torch.float32).sigmoid() * 2.0
    comb_mix = torch.rand((num_tokens, HC_MULT, HC_MULT), generator=gen, dtype=torch.float32).to(device=device)
    if num_tokens > 0:
        for _ in range(3):
            comb_mix = comb_mix / comb_mix.sum(dim=-1, keepdim=True)
            comb_mix = comb_mix / comb_mix.sum(dim=-2, keepdim=True)

    x = randn((num_tokens, hidden_size), torch.bfloat16)
    residual = randn((num_tokens, HC_MULT, hidden_size), torch.bfloat16)

    if num_tokens > 1:
        for dup_idx in (15, 16, 31, 32, num_tokens - 1):
            if 0 < dup_idx < num_tokens:
                x[dup_idx] = x[0].clone()
                residual[dup_idx] = residual[0].clone()
                post_mix[dup_idx] = post_mix[0].clone()
                comb_mix[dup_idx] = comb_mix[0].clone()

    scale_len = 3 if fn_rows >= 24 else 2
    base_len = 24 if fn_rows >= 24 else 8
    return {
        "x": x,
        "residual": residual,
        "post_mix": post_mix,
        "comb_mix": comb_mix,
        "fn": randn((fn_rows, HC_MULT * hidden_size), torch.float32) * 0.05,
        "hc_scale": randn((scale_len,), torch.float32) * 0.2,
        "hc_base": randn((base_len,), torch.float32) * 0.1,
        "norm_weight": (randn((hidden_size,), torch.float32) * 0.1 + 1.0).to(norm_weight_dtype),
        "norm_eps": 1e-6,
        "rms_eps": 1e-5,
        "hc_eps": 1e-6,
        "hc_post_mult_value": 2.0,
        "soft_clamp_limit": soft_clamp_limit,
    }


def _make_op_b_inputs(
    num_tokens: int,
    hidden_size: int,
    *,
    soft_clamp_limit: float | None = None,
    norm_weight_dtype: torch.dtype = torch.bfloat16,
    post_mix_3d: bool = True,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype=dtype, device=device)

    pm_shape = (num_tokens, HC_MULT, 1) if post_mix_3d else (num_tokens, HC_MULT)
    num_mhc_rows = (2 + HC_MULT) * HC_MULT
    return {
        "x": randn((num_tokens, hidden_size), torch.bfloat16),
        "residual": randn((num_tokens, HC_MULT, hidden_size), torch.bfloat16),
        "post_mix": randn(pm_shape, torch.float32).sigmoid() * 2.0,
        "fn": randn((num_mhc_rows, HC_MULT * hidden_size), torch.float32) * 0.05,
        "hc_scale": randn((3,), torch.float32) * 0.2,
        "hc_base": randn((num_mhc_rows,), torch.float32) * 0.1,
        "norm_weight": (randn((hidden_size,), torch.float32) * 0.1 + 1.0).to(norm_weight_dtype),
        "norm_eps": 1e-6,
        "rms_eps": 1e-5,
        "hc_pre_eps": 1e-6,
        "hc_sinkhorn_eps": 1e-6,
        "hc_post_mult_value": 2.0,
        "sinkhorn_iters": 20,
        "soft_clamp_limit": soft_clamp_limit,
    }


@pytest.mark.parametrize("num_tokens", [0, 1, 15, 16, 17, 31, 32, 33, 65])
@pytest.mark.parametrize("hidden_size", [128, 1024, 3072])
@pytest.mark.parametrize("soft_clamp_limit", [None, 8.0])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_op_a_torch_matches_decomposed(
    num_tokens: int,
    hidden_size: int,
    soft_clamp_limit: float | None,
    norm_weight_dtype: torch.dtype,
) -> None:
    fn_rows = 8 if (num_tokens % 2 == 0) else 24
    inputs = _make_op_a_inputs(
        num_tokens,
        hidden_size,
        fn_rows=fn_rows,
        soft_clamp_limit=soft_clamp_limit,
        norm_weight_dtype=norm_weight_dtype,
        post_mix_3d=(num_tokens % 2 == 1),
        seed=1000 + num_tokens + hidden_size,
    )
    actual_out = fused_mhc_post_ihc_pre_norm_torch(**inputs)
    expected_out = _decomposed_op_a(**inputs)
    for actual, expected in zip(actual_out, expected_out):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if num_tokens > 0:
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_tokens", [0, 1, 15, 16, 32, 65])
@pytest.mark.parametrize("hidden_size", [128, 1024, 3072])
@pytest.mark.parametrize("soft_clamp_limit", [None, 8.0])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_op_b_torch_matches_decomposed(
    num_tokens: int,
    hidden_size: int,
    soft_clamp_limit: float | None,
    norm_weight_dtype: torch.dtype,
) -> None:
    inputs = _make_op_b_inputs(
        num_tokens,
        hidden_size,
        soft_clamp_limit=soft_clamp_limit,
        norm_weight_dtype=norm_weight_dtype,
        post_mix_3d=(num_tokens % 2 == 1),
        seed=2000 + num_tokens + hidden_size,
    )
    actual_out = fused_ihc_post_mhc_pre_norm_torch(**inputs)
    expected_out = _decomposed_op_b(**inputs)
    for actual, expected in zip(actual_out, expected_out):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if num_tokens > 0:
            assert torch.equal(actual, expected)


def test_alternating_op_a_to_op_b_chain_golden() -> None:
    num_tokens, hidden_size = 17, 256
    op_a_in = _make_op_a_inputs(num_tokens, hidden_size, fn_rows=8, soft_clamp_limit=8.0, seed=3001)
    y_ffn, residual_mid_a, post_next_a = fused_mhc_post_ihc_pre_norm_torch(**op_a_in)
    assert y_ffn.shape == (num_tokens, hidden_size) and y_ffn.dtype == torch.bfloat16
    assert residual_mid_a.shape == (num_tokens, HC_MULT, hidden_size) and residual_mid_a.dtype == torch.bfloat16
    assert post_next_a.shape == (num_tokens, HC_MULT, 1) and post_next_a.dtype == torch.float32

    ffn_out = (y_ffn.float() * 0.5).to(torch.bfloat16)
    op_b_in = _make_op_b_inputs(num_tokens, hidden_size, soft_clamp_limit=8.0, seed=3002)
    op_b_in["x"] = ffn_out
    op_b_in["residual"] = residual_mid_a
    op_b_in["post_mix"] = post_next_a
    y_attn, residual_mid_b, post_next_b, comb_next_b = fused_ihc_post_mhc_pre_norm_torch(**op_b_in)
    assert y_attn.shape == (num_tokens, hidden_size) and y_attn.dtype == torch.bfloat16
    assert residual_mid_b.shape == (num_tokens, HC_MULT, hidden_size) and residual_mid_b.dtype == torch.bfloat16
    assert post_next_b.shape == (num_tokens, HC_MULT, 1) and post_next_b.dtype == torch.float32
    assert comb_next_b.shape == (num_tokens, HC_MULT, HC_MULT) and comb_next_b.dtype == torch.float32


def _npu_cce_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    if not torch.npu.is_available():
        return False
    env_path = os.environ.get("MHC_IHC_CCE_LIB_PATH")
    default_path = Path(__file__).resolve().parents[2] / "csrc" / "cce" / "mhc_ihc" / "build" / "libmhc_ihc_cce.so"
    lib_path = Path(env_path) if env_path else default_path
    if not lib_path.is_file():
        return False
    load_mhc_ihc_cce_library(lib_path)
    return True


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
@pytest.mark.parametrize("num_tokens", [0, 1, 15, 16, 17, 31, 32, 33, 65, 128, 1025])
@pytest.mark.parametrize("hidden_size", [128, 3072, 4096, 6144])
@pytest.mark.parametrize("soft_clamp_limit", [None, 8.0])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_op_a_cce_matches_torch_on_npu(
    num_tokens: int,
    hidden_size: int,
    soft_clamp_limit: float | None,
    norm_weight_dtype: torch.dtype,
) -> None:
    fn_rows = 8 if ((num_tokens + hidden_size) % 2 == 0) else 24
    inputs = _make_op_a_inputs(
        num_tokens,
        hidden_size,
        fn_rows=fn_rows,
        soft_clamp_limit=soft_clamp_limit,
        norm_weight_dtype=norm_weight_dtype,
        post_mix_3d=(num_tokens % 2 == 1),
        seed=4096 + num_tokens + hidden_size,
        device="npu",
    )
    torch_out = fused_mhc_post_ihc_pre_norm_torch(**inputs)
    cce_out = fused_mhc_post_ihc_pre_norm(**inputs)

    names = ("y", "residual_mid", "post_next")
    for name, actual, expected in zip(names, cce_out, torch_out):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
        diff = calc_diff(actual, expected)
        tol = {"y": 5e-4, "residual_mid": 1e-4, "post_next": 5e-5}[name]
        assert diff < tol, (name, num_tokens, hidden_size, soft_clamp_limit, norm_weight_dtype, diff)
        if num_tokens > 1:
            for dup_idx in (15, 16, 31, 32, num_tokens - 1):
                if 0 < dup_idx < num_tokens:
                    assert torch.equal(
                        actual[dup_idx].contiguous().view(torch.uint8),
                        actual[0].contiguous().view(torch.uint8),
                    ), (name, dup_idx)


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
@pytest.mark.parametrize("num_tokens", [8, 17, 64, 96, 128, 600])
@pytest.mark.parametrize("soft_clamp_limit", [None, 8.0])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_op_a_cce_presplit_fn_matches_torch_on_npu(
    num_tokens: int,
    soft_clamp_limit: float | None,
    norm_weight_dtype: torch.dtype,
) -> None:
    hidden_size = 7168
    fn_rows = 8 if (num_tokens % 2 == 0) else 24
    inputs = _make_op_a_inputs(
        num_tokens,
        hidden_size,
        fn_rows=fn_rows,
        soft_clamp_limit=soft_clamp_limit,
        norm_weight_dtype=norm_weight_dtype,
        post_mix_3d=(num_tokens % 2 == 1),
        seed=8192 + num_tokens,
        device="npu",
    )
    fn0, fn1 = presplit_ihc_fn(inputs["fn"])
    torch_out = fused_mhc_post_ihc_pre_norm_torch(**inputs)
    cce_compat_out = fused_mhc_post_ihc_pre_norm(**inputs)
    cce_presplit_out = fused_mhc_post_ihc_pre_norm(**inputs, fn0=fn0, fn1=fn1)

    names = ("y", "residual_mid", "post_next")
    for name, actual, compat, expected in zip(names, cce_presplit_out, cce_compat_out, torch_out):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
        diff = calc_diff(actual, expected)
        tol = {"y": 5e-4, "residual_mid": 1e-4, "post_next": 5e-5}[name]
        assert diff < tol, (name, num_tokens, hidden_size, soft_clamp_limit, norm_weight_dtype, diff)
        assert torch.equal(
            actual.contiguous().view(torch.uint8),
            compat.contiguous().view(torch.uint8),
        ), (name, "presplit vs compat mismatch")
        if num_tokens > 1:
            for dup_idx in (15, 16, 31, 32, num_tokens - 1):
                if 0 < dup_idx < num_tokens:
                    assert torch.equal(
                        actual[dup_idx].contiguous().view(torch.uint8),
                        actual[0].contiguous().view(torch.uint8),
                    ), (name, dup_idx)


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
@pytest.mark.parametrize("use_presplit", [True, False])
def test_op_a_cce_npugraph_capture_and_replay(use_presplit: bool) -> None:
    num_tokens, hidden_size = 96, 7168
    inputs = _make_op_a_inputs(num_tokens, hidden_size, fn_rows=8, seed=9001, device="npu")
    x_buf = inputs["x"].clone()
    fn0, fn1 = presplit_ihc_fn(inputs["fn"]) if use_presplit else (None, None)

    def run_graph_step(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = x_in + 0.5
        y, r, p = fused_mhc_post_ihc_pre_norm(
            x1,
            inputs["residual"],
            inputs["post_mix"],
            inputs["comb_mix"],
            inputs["fn"],
            inputs["hc_scale"],
            inputs["hc_base"],
            inputs["norm_weight"],
            inputs["norm_eps"],
            inputs["rms_eps"],
            inputs["hc_eps"],
            inputs["hc_post_mult_value"],
            inputs["soft_clamp_limit"],
            fn0=fn0,
            fn1=fn1,
        )
        return y * 2.0, r, p

    # Capture g1 without prior warmup (verifies graph-pool workspace allocation & error checks).
    g1 = torch.npu.NPUGraph()
    s1 = torch.npu.Stream()
    with torch.npu.stream(s1):
        with torch.npu.graph(g1, stream=s1):
            out1 = run_graph_step(x_buf)
    torch.npu.synchronize()

    gen = torch.Generator(device="cpu").manual_seed(9002)
    x_buf.copy_(torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16).to("npu"))
    g1.replay()
    torch.npu.synchronize()
    ref1 = run_graph_step(x_buf)
    torch.npu.synchronize()
    for actual, expected in zip(out1, ref1):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))

    # Destroy g1 and capture g2 in a fresh graph pool to verify no dangling workspace pointer.
    del g1, out1
    torch.npu.empty_cache()

    g2 = torch.npu.NPUGraph()
    s2 = torch.npu.Stream()
    with torch.npu.stream(s2):
        with torch.npu.graph(g2, stream=s2):
            out2 = run_graph_step(x_buf)
    torch.npu.synchronize()

    x_buf.copy_(torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16).to("npu"))
    g2.replay()
    torch.npu.synchronize()
    ref2 = run_graph_step(x_buf)
    torch.npu.synchronize()
    for actual, expected in zip(out2, ref2):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
def test_op_a_cce_torch_compile_graph_capture() -> None:
    try:
        import torchair  # noqa: F401
    except ImportError:
        pytest.skip("torchair / npugraph_ex not available")

    backend = "npugraph_ex" if "npugraph_ex" in torch._dynamo.list_backends() else torchair.get_npu_backend()
    hidden_size = 7168
    static_in = _make_op_a_inputs(96, hidden_size, fn_rows=8, seed=9101, device="npu")
    fn0, fn1 = presplit_ihc_fn(static_in["fn"])

    def fn_step(
        x_in: torch.Tensor,
        res_in: torch.Tensor,
        pm_in: torch.Tensor,
        cm_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = x_in + 0.5
        y, r, p = fused_mhc_post_ihc_pre_norm(
            x1,
            res_in,
            pm_in,
            cm_in,
            static_in["fn"],
            static_in["hc_scale"],
            static_in["hc_base"],
            static_in["norm_weight"],
            static_in["norm_eps"],
            static_in["rms_eps"],
            static_in["hc_eps"],
            static_in["hc_post_mult_value"],
            static_in["soft_clamp_limit"],
            fn0=fn0,
            fn1=fn1,
        )
        return y * 2.0, r, p

    # Static shape graph capture
    compiled_static = torch.compile(fn_step, backend=backend, fullgraph=True)
    out_s = compiled_static(static_in["x"], static_in["residual"], static_in["post_mix"], static_in["comb_mix"])
    torch.npu.synchronize()
    ref_s = fn_step(static_in["x"], static_in["residual"], static_in["post_mix"], static_in["comb_mix"])
    torch.npu.synchronize()
    for actual, expected in zip(out_s, ref_s):
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))

    # Dynamic T shape graph capture (SymInt Meta inference + multi-shape execution)
    compiled_dyn = torch.compile(fn_step, backend=backend, fullgraph=True, dynamic=True)
    for num_tokens, seed in ((96, 9102), (64, 9103)):
        dyn_in = _make_op_a_inputs(num_tokens, hidden_size, fn_rows=8, seed=seed, device="npu")
        for t_arg in (dyn_in["x"], dyn_in["residual"], dyn_in["post_mix"], dyn_in["comb_mix"]):
            torch._dynamo.mark_dynamic(t_arg, 0)
        out_d = compiled_dyn(dyn_in["x"], dyn_in["residual"], dyn_in["post_mix"], dyn_in["comb_mix"])
        torch.npu.synchronize()
        ref_d = fn_step(dyn_in["x"], dyn_in["residual"], dyn_in["post_mix"], dyn_in["comb_mix"])
        torch.npu.synchronize()
        for actual, expected in zip(out_d, ref_d):
            assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
@pytest.mark.parametrize("num_tokens", [0, 1, 8, 16, 17, 32, 64, 96, 128, 160, 192, 256, 512, 600, 1025])
@pytest.mark.parametrize("hidden_size", [128, 512, 3072, 4096, 7168])
@pytest.mark.parametrize("soft_clamp_limit", [None, 8.0])
@pytest.mark.parametrize("norm_weight_dtype", [torch.bfloat16, torch.float32])
def test_op_a_cce_fp8_quant_matches_torch_on_npu(
    num_tokens: int,
    hidden_size: int,
    soft_clamp_limit: float | None,
    norm_weight_dtype: torch.dtype,
) -> None:
    fn_rows = 8 if ((num_tokens + hidden_size) % 2 == 0) else 24
    inputs = _make_op_a_inputs(
        num_tokens,
        hidden_size,
        fn_rows=fn_rows,
        soft_clamp_limit=soft_clamp_limit,
        norm_weight_dtype=norm_weight_dtype,
        post_mix_3d=(num_tokens % 2 == 1),
        seed=5000 + num_tokens + hidden_size,
        device="npu",
    )
    use_presplit = hidden_size == 7168 and num_tokens >= 17 and (num_tokens % 2 == 0)
    fn0, fn1 = presplit_ihc_fn(inputs["fn"]) if use_presplit else (None, None)

    torch_out = fused_mhc_post_ihc_pre_norm_torch(**inputs)
    ref_fp8_torch, ref_sf_torch = quantize_mxfp8_row_major_torch(torch_out[0])

    cce_bf16_only = fused_mhc_post_ihc_pre_norm(**inputs, fn0=fn0, fn1=fn1)

    y_fp8 = torch.empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device="npu")
    y_sf = torch.empty((num_tokens, hidden_size // 64), dtype=torch.int16, device="npu")
    cce_out = fused_mhc_post_ihc_pre_norm(**inputs, fn0=fn0, fn1=fn1, y_fp8=y_fp8, y_sf=y_sf)

    # y_bf16, residual_mid, post_next must stay bit-identical to BF16-only path.
    for actual, baseline in zip(cce_out, cce_bf16_only):
        assert torch.equal(actual.contiguous().view(torch.uint8), baseline.contiguous().view(torch.uint8))

    # Quantized outputs must match quantize_mxfp8_row_major_torch(cce_y_bf16) bit-for-bit,
    # and dequantized MXFP8 values must match Torch golden within 1e-3.
    exp_fp8_from_cce, exp_sf_from_cce = quantize_mxfp8_row_major_torch(cce_out[0])
    assert torch.equal(y_fp8.contiguous().view(torch.uint8), exp_fp8_from_cce.contiguous().view(torch.uint8))
    assert torch.equal(y_sf.contiguous().view(torch.uint8), exp_sf_from_cce.contiguous().view(torch.uint8))

    if num_tokens > 0:
        def _dequant(fp8: torch.Tensor, sf_i16: torch.Tensor) -> torch.Tensor:
            exp_u8 = sf_i16.contiguous().view(torch.uint8).to(torch.int32)
            sf_f32 = (exp_u8 << 23).view(torch.float32).unsqueeze(-1)
            return fp8.float().reshape(num_tokens, hidden_size // 32, 32) * sf_f32

        assert calc_diff(_dequant(y_fp8, y_sf), _dequant(ref_fp8_torch, ref_sf_torch)) < 2e-3

    if num_tokens > 1:
        for dup_idx in (15, 16, 31, 32, num_tokens - 1):
            if 0 < dup_idx < num_tokens:
                assert torch.equal(y_fp8[dup_idx].view(torch.uint8), y_fp8[0].view(torch.uint8))
                assert torch.equal(y_sf[dup_idx].view(torch.uint8), y_sf[0].view(torch.uint8))


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
def test_op_a_cce_fp8_quant_edge_values() -> None:
    num_tokens, hidden_size = 96, 7168
    inputs = _make_op_a_inputs(num_tokens, hidden_size, fn_rows=8, seed=7777, device="npu")
    # Row 0: all zeros -> clamp_min(1e-4)/448 -> UE8M0 exp = 105
    inputs["x"][0].zero_()
    inputs["residual"][0].zero_()
    # Row 1: tiny values well below 1e-4
    inputs["x"][1].fill_(1e-6)
    inputs["residual"][1].fill_(1e-6)
    # Row 2: large values near BF16/FP8 scale boundary
    inputs["x"][2].fill_(500.0)
    inputs["residual"][2].zero_()

    y_fp8 = torch.empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device="npu")
    y_sf = torch.empty((num_tokens, hidden_size // 64), dtype=torch.int16, device="npu")
    cce_out = fused_mhc_post_ihc_pre_norm(**inputs, y_fp8=y_fp8, y_sf=y_sf)
    exp_fp8, exp_sf = quantize_mxfp8_row_major_torch(cce_out[0])
    assert torch.equal(y_fp8.view(torch.uint8), exp_fp8.view(torch.uint8))
    assert torch.equal(y_sf.view(torch.uint8), exp_sf.view(torch.uint8))


@pytest.mark.skipif(not _npu_cce_available(), reason="Ascend NPU / compiled libmhc_ihc_cce.so not available")
@pytest.mark.parametrize("num_tokens", [96, 192])
def test_op_a_cce_fp8_quant_npugraph_and_compile(num_tokens: int) -> None:
    hidden_size = 7168
    inputs = _make_op_a_inputs(num_tokens, hidden_size, fn_rows=8, seed=9200 + num_tokens, device="npu")
    fn0, fn1 = presplit_ihc_fn(inputs["fn"])
    x_buf = inputs["x"].clone()
    y_fp8_graph = torch.empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device="npu")
    y_sf_graph = torch.empty((num_tokens, hidden_size // 64), dtype=torch.int16, device="npu")

    def run_step(x_in: torch.Tensor, fp8_out: torch.Tensor, sf_out: torch.Tensor):
        return fused_mhc_post_ihc_pre_norm(
            x_in + 0.25,
            inputs["residual"],
            inputs["post_mix"],
            inputs["comb_mix"],
            inputs["fn"],
            inputs["hc_scale"],
            inputs["hc_base"],
            inputs["norm_weight"],
            inputs["norm_eps"],
            inputs["rms_eps"],
            inputs["hc_eps"],
            inputs["hc_post_mult_value"],
            inputs["soft_clamp_limit"],
            fn0=fn0,
            fn1=fn1,
            y_fp8=fp8_out,
            y_sf=sf_out,
        )

    g = torch.npu.NPUGraph()
    s = torch.npu.Stream()
    with torch.npu.stream(s):
        with torch.npu.graph(g, stream=s):
            out_g = run_step(x_buf, y_fp8_graph, y_sf_graph)
    torch.npu.synchronize()

    gen = torch.Generator(device="cpu").manual_seed(9300 + num_tokens)
    x_buf.copy_(torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16).to("npu"))
    g.replay()
    torch.npu.synchronize()

    y_fp8_ref = torch.empty_like(y_fp8_graph)
    y_sf_ref = torch.empty_like(y_sf_graph)
    out_ref = run_step(x_buf, y_fp8_ref, y_sf_ref)
    torch.npu.synchronize()
    for a, b in zip(out_g, out_ref):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    assert torch.equal(y_fp8_graph.view(torch.uint8), y_fp8_ref.view(torch.uint8))
    assert torch.equal(y_sf_graph.view(torch.uint8), y_sf_ref.view(torch.uint8))

    try:
        import torchair  # noqa: F401
    except ImportError:
        return

    backend = "npugraph_ex" if "npugraph_ex" in torch._dynamo.list_backends() else torchair.get_npu_backend()
    compiled_fn = torch.compile(run_step, backend=backend, fullgraph=True)
    y_fp8_c = torch.empty_like(y_fp8_graph)
    y_sf_c = torch.empty_like(y_sf_graph)
    out_c = compiled_fn(x_buf, y_fp8_c, y_sf_c)
    torch.npu.synchronize()
    for a, b in zip(out_c, out_ref):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    assert torch.equal(y_fp8_c.view(torch.uint8), y_fp8_ref.view(torch.uint8))
    assert torch.equal(y_sf_c.view(torch.uint8), y_sf_ref.view(torch.uint8))
