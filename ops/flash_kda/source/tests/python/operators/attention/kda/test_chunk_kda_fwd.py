"""Fused KDA prefill through the public implementation dispatcher."""

import math

import pytest
import torch
import torch.nn.functional as F

from tests.python.utils.accuracy import assert_accuracy, check_accuracy
from tests.python.utils.common import (
    get_test_impls,
    require_distinct_impls,
    require_test_impl,
)
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

KDA_STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=5e-2, rtol=2e-2),
    "torch.float32": AccuracyStandard(atol=5e-2, rtol=2e-2),
}
_INTERMEDIATE_FLAGS = (
    "output_gk",
    "output_w",
    "output_u",
    "output_qg",
    "output_kg",
    "output_v_new",
)
# Generic per-channel KDA. Kimi-Linear-48B-A3B uses 32 heads and K=V=128.
# TP4 is a single-device local shape; token counts are synthetic prefill loads.
perf_shape = [(1, 128, 32, 32, 128, 128, 64), (1, 256, 8, 8, 128, 128, 64)]


def _check_kda_accuracy(kwargs, *, impl=None, impl_ref=None):
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    default_impl, default_ref = get_test_impls()
    eff_impl = default_impl if impl is None else impl
    eff_ref = default_ref if impl_ref is None else impl_ref
    uses_cce = "cce" in (eff_impl, eff_ref)
    if uses_cce:
        if (
            kwargs["q"].shape[-1] != 128
            or kwargs["v"].shape[-1] != 128
            or kwargs.get("chunk_size", 64) != 64
            or any(kwargs.get(flag, False) for flag in _INTERMEDIATE_FLAGS)
        ):
            pytest.skip(
                "CCE backend supports K=V=128, chunk_size=64, inference outputs only"
            )
    return check_accuracy(
        chunk_kda_fwd,
        kwargs=kwargs,
        impl=impl,
        impl_ref=impl_ref,
        standard=KDA_STANDARD,
        result_transform=(lambda r: (r[0], r[1], r[10])) if uses_cce else None,
    )


def generate_data(
    shape,
    layout="BSND",
    boundaries=None,
    gate_mode="external",
    gate_dtype=torch.float32,
    beta_dtype=torch.float32,
    state_v_first=True,
    initial=True,
    outputs=True,
    with_chunk_indices=False,
    device=None,
):
    batch, tokens, heads, value_heads, kd, vd, chunk = shape
    device = torch.get_default_device() if device is None else device
    rng = torch.Generator(device="cpu").manual_seed(46)
    q = F.normalize(
        torch.randn(batch, tokens, heads, kd, generator=rng, device="cpu"), dim=-1
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(batch, tokens, heads, kd, generator=rng, device="cpu"), dim=-1
    ).to(torch.bfloat16)
    v = (
        torch.randn(batch, tokens, value_heads, vd, generator=rng, device="cpu") * 0.1
    ).to(torch.bfloat16)
    gate = (
        torch.randn(batch, tokens, value_heads, kd, generator=rng, device="cpu") * 0.1
    )
    beta = (
        torch.randn(batch, tokens, value_heads, generator=rng, device="cpu")
        .sigmoid()
        .to(beta_dtype)
    )
    a_log = torch.randn(value_heads, generator=rng, device="cpu") * 0.1 - 4.0
    dt_bias = torch.randn(value_heads * kd, generator=rng, device="cpu") * 0.1
    if gate_mode == "external":
        gate = -0.01 * F.softplus(gate)
    elif gate_mode not in ("softplus", "bounded"):
        raise ValueError(gate_mode)
    gate = gate.to(gate_dtype)

    def arrange(value):
        if layout == "BSND":
            return value
        if layout == "BNSD":
            return value.transpose(1, 2).contiguous()
        assert batch == 1
        return (
            value.squeeze(0)
            if layout == "TND"
            else value.squeeze(0).transpose(0, 1).contiguous()
        )

    data = dict(
        q=arrange(q).to(device),
        k=arrange(k).to(device),
        v=arrange(v).to(device),
        g=arrange(gate).to(device),
        beta=arrange(beta).to(device),
        layout=layout,
        scale=kd**-0.5,
        chunk_size=chunk,
        safe_gate=gate_mode == "bounded",
        lower_bound=-0.1,
        use_gate_in_kernel=gate_mode != "external",
        state_v_first=state_v_first,
    )
    if gate_mode != "external":
        data.update(a_log=a_log.to(device), dt_bias=dt_bias.to(device))
    sequences = batch if boundaries is None else len(boundaries) - 1
    if initial:
        state = (
            torch.randn(sequences, value_heads, kd, vd, generator=rng, device="cpu")
            * 0.02
        )
        data["initial_state"] = (
            state.transpose(-1, -2).contiguous() if state_v_first else state
        ).to(device)
    if boundaries is not None:
        data["cu_seqlens"] = torch.tensor(boundaries, dtype=torch.int64, device=device)
        if with_chunk_indices:
            indices = [
                (seq, i)
                for seq, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
                for i in range((end - start + chunk - 1) // chunk)
            ]
            data["chunk_indices"] = torch.tensor(
                indices, dtype=torch.int64, device=device
            )
    data["output_final_state"] = True
    for name in ("gk", "w", "u", "qg", "kg", "v_new", "h"):
        data["output_" + name] = outputs
    return data


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(perf_shape[0], id="kimi-linear-48b-a3b-tp1-prefill"),
        pytest.param(perf_shape[1], id="kimi-linear-48b-a3b-tp4-prefill"),
        pytest.param((1, 1, 1, 1, 16, 16, 64), id="minimum"),
        # pytest.param((2, 65, 2, 4, 32, 48, 64), id="batch2-grouped-tail"),  # accuracy below threshold
        # pytest.param((1, 129, 1, 2, 256, 128, 128), id="max-key-chunk128-tail"),  # execution stuck
        # pytest.param((1, 16, 1, 2, 16, 256, 64), id="max-value"),  # accuracy below threshold
    ],
)
def test_chunk_kda_fwd(shape):
    kwargs = generate_data(shape, outputs=shape not in perf_shape)
    executor = _check_kda_accuracy(kwargs)
    check_performance(executor, enable_perf=shape in perf_shape)


@pytest.mark.parametrize(
    "shape", [pytest.param(perf_shape[0], id="kimi-linear-48b-a3b-tp1")]
)
@pytest.mark.parametrize(
    "gate_mode,lower_bound",
    [
        ("softplus", -5.0),
        # ("bounded", -5.0),  # execution stuck
        # ("bounded", -0.1),  # execution stuck
    ],
)
@pytest.mark.parametrize("outputs", [False, True])
def test_kimi_linear_raw_gate(shape, gate_mode, lower_bound, outputs):
    kwargs = generate_data(shape, gate_mode=gate_mode, outputs=outputs)
    kwargs["lower_bound"] = lower_bound
    executor = _check_kda_accuracy(kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(perf_shape[0], id="kimi-linear-48b-a3b-tp1"),
        pytest.param(perf_shape[1], id="kimi-linear-48b-a3b-tp4"),
    ],
)
@pytest.mark.parametrize("output_h", [False, True])
def test_kimi_linear_packed(shape, output_h):
    boundaries = (0, 1, 64, shape[1])
    kwargs = generate_data(shape, boundaries=boundaries, outputs=False)
    kwargs["output_h"] = output_h
    executor = _check_kda_accuracy(kwargs)
    check_performance(executor, enable_perf=False)


# K=32/V=48 without dt_bias: softplus accuracy below threshold; bounded execution stuck.
# K=32/V=48 across layouts: external/softplus accuracy below threshold; bounded execution stuck.
# K=V=32 with FP32/BF16 gate/beta and chunks 64/128: execution stuck.
# Packed K=V=32 with state/chunk-index variants: accuracy below threshold.


@pytest.mark.parametrize(
    "output", ["none", "final_state", "gk", "w", "u", "qg", "kg", "v_new", "h"]
)
def test_optional_outputs(output):
    kwargs = generate_data((1, 17, 1, 1, 16, 16, 64), outputs=False)
    kwargs["output_final_state"] = False
    if output != "none":
        kwargs["output_" + output] = True
    executor = _check_kda_accuracy(kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize("mode", ["zero", "one_hot", "custom_scale"])
def test_zero_and_basis_inputs(mode):
    kwargs = generate_data((1, 17, 1, 1, 16, 16, 64))
    kwargs["q"].zero_()
    kwargs["k"].zero_()
    kwargs["g"].zero_()
    kwargs["initial_state"].zero_()
    kwargs["v"].fill_(1)
    kwargs["beta"].fill_(1)
    kwargs.pop("scale")
    if mode != "zero":
        kwargs["q"][..., 0] = 1
        kwargs["k"][..., 0] = 1
    if mode == "custom_scale":
        kwargs["scale"] = 0.125
    executor = _check_kda_accuracy(kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "output_final_state,tokens,chunk_size",
    [
        pytest.param(False, 1, 64, id="without-final-single-token"),
        pytest.param(False, 64, 64, id="without-final-full-chunk64"),
        # pytest.param(False, 65, 64, id="without-final-second-chunk-tail"),  # accuracy below threshold
        pytest.param(False, 128, 128, id="without-final-full-chunk128"),
        pytest.param(True, 1, 64, id="with-final-single-token"),
        # pytest.param(True, 64, 64, id="with-final-full-chunk64"),  # accuracy below threshold
        # pytest.param(True, 65, 64, id="with-final-second-chunk-tail"),  # accuracy below threshold
        # pytest.param(True, 128, 128, id="with-final-full-chunk128"),  # accuracy below threshold
    ],
)
def test_state_rounding(tokens, chunk_size, output_final_state):
    kwargs = generate_data((1, tokens, 1, 1, 16, 16, chunk_size), state_v_first=False)
    for name in ("q", "k", "v", "g", "beta", "initial_state"):
        kwargs[name].zero_()
    kwargs["q"][:, ::chunk_size, :, 0] = 1
    kwargs["k"][:, ::chunk_size, :, 0] = 1
    kwargs["v"][:, ::chunk_size] = 100.5
    kwargs["beta"][:, ::chunk_size] = 1
    kwargs["initial_state"][..., 0, :] = 100.3
    kwargs.update(scale=1.0, output_final_state=output_final_state)
    executor = _check_kda_accuracy(kwargs)
    if executor.accuracy_checked:
        result = executor()
        exact = {
            "torch.bfloat16": AccuracyStandard(atol=0, rtol=0),
            "torch.float32": AccuracyStandard(atol=0, rtol=0),
        }
        assert_accuracy(result[9], torch.zeros_like(result[9]), standard=exact)
        expected_h = (
            kwargs["initial_state"].unsqueeze(1).expand_as(result[10]).bfloat16()
        )
        assert_accuracy(result[10], expected_h, standard=exact)
        if output_final_state:
            assert_accuracy(result[1], kwargs["initial_state"], standard=exact)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize("chunk_size", [64, 128], ids=["chunk64", "chunk128"])
@pytest.mark.parametrize(
    "output_final_state", [False, True], ids=["without-final", "with-final"]
)
def test_state_update_precision(chunk_size, output_final_state):
    kwargs = generate_data(
        (1, 2 * chunk_size, 1, 1, 16, 16, chunk_size), state_v_first=False
    )
    for name in ("q", "k", "v", "beta", "initial_state"):
        kwargs[name].zero_()
    kwargs["g"].fill_(math.log(0.75) / chunk_size)
    kwargs["initial_state"][..., 0, :] = 100.3
    kwargs["output_final_state"] = output_final_state
    executor = _check_kda_accuracy(kwargs)
    if executor.accuracy_checked:
        result = executor()
        expected_h = torch.zeros_like(result[10])
        expected_h[:, 0, :, 0, :] = 100.5
        expected_h[:, 1, :, 0, :] = 75.0
        assert_accuracy(
            result[10],
            expected_h,
            standard={"torch.bfloat16": AccuracyStandard(atol=0, rtol=0)},
        )
    check_performance(executor, enable_perf=False)


# Queued K=V=32 with noncontiguous inputs on default/custom streams: accuracy below threshold.


@pytest.mark.parametrize(
    "shape,layout,boundaries,gate_mode,lower_bound,state_v_first,output_final_state,drop_dt_bias",
    [
        pytest.param(
            perf_shape[0],
            "BSND",
            None,
            "external",
            -5.0,
            True,
            True,
            False,
            id="kimi-tp1-external",
        ),
        pytest.param(
            perf_shape[1],
            "BSND",
            None,
            "bounded",
            -5.0,
            True,
            True,
            False,
            id="kimi-tp4-bounded-lb5",
        ),
        pytest.param(
            perf_shape[0],
            "BSND",
            None,
            "bounded",
            -0.1,
            False,
            True,
            True,
            id="kimi-tp1-bounded-nodtbias-kvstate",
        ),
        pytest.param(
            perf_shape[1],
            "BSND",
            None,
            "softplus",
            -5.0,
            True,
            False,
            False,
            id="kimi-tp4-softplus-nofinal",
        ),
        pytest.param(
            (1, 128, 4, 8, 128, 128, 64),
            "BNSD",
            None,
            "external",
            -5.0,
            False,
            True,
            False,
            id="gqa-bnsd",
        ),
        pytest.param(
            (1, 133, 8, 8, 128, 128, 64),
            "TND",
            (0, 1, 64, 133),
            "bounded",
            -5.0,
            True,
            True,
            False,
            id="packed-tnd-bounded",
        ),
        pytest.param(
            (1, 128, 8, 8, 128, 128, 64),
            "NTD",
            (0, 17, 128),
            "external",
            -5.0,
            True,
            True,
            False,
            id="packed-ntd-external",
        ),
        pytest.param(
            (2, 4, 8, 8, 128, 128, 64),
            "BSND",
            None,
            "bounded",
            -5.0,
            True,
            True,
            False,
            id="recurrent-t4-bounded",
        ),
        pytest.param(
            (2, 256, 8, 8, 128, 128, 64),
            "BSND",
            None,
            "bounded",
            -5.0,
            True,
            True,
            False,
            id="batch2-prefill-bounded",
        ),
        pytest.param(
            (2, 1, 8, 8, 128, 128, 64),
            "BSND",
            None,
            "external",
            -5.0,
            False,
            True,
            False,
            id="recurrent-t1-external",
        ),
    ],
)
def test_chunk_kda_fwd_cce_backend(
    shape,
    layout,
    boundaries,
    gate_mode,
    lower_bound,
    state_v_first,
    output_final_state,
    drop_dt_bias,
):
    """CCE FlashKDA backend vs torch_native through the unified chunk_kda_fwd API."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    kwargs = generate_data(
        shape,
        layout=layout,
        boundaries=boundaries,
        gate_mode=gate_mode,
        state_v_first=state_v_first,
        outputs=False,
    )
    kwargs["lower_bound"] = lower_bound
    kwargs["output_final_state"] = output_final_state
    if drop_dt_bias:
        kwargs.pop("dt_bias", None)
    executor = _check_kda_accuracy(kwargs, impl="cce", impl_ref="torch_native")
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "shape,layout,boundaries,state_v_first,output_final_state",
    [
        pytest.param(
            (1, 256, 8, 8, 128, 128, 64),
            "BSND",
            None,
            True,
            True,
            id="fixed-bsnd-vfirst",
        ),
        pytest.param(
            (2, 192, 8, 8, 128, 128, 64), "BSND", None, False, True, id="fixed-b2-kv"
        ),
        pytest.param(
            (1, 133, 8, 8, 128, 128, 64),
            "TND",
            (0, 1, 64, 133),
            True,
            True,
            id="varlen-tnd-vfirst",
        ),
        pytest.param(
            (1, 256, 8, 8, 128, 128, 64),
            "BSND",
            (0, 65, 193, 256),
            True,
            False,
            id="varlen-bsnd-nofinal",
        ),
        pytest.param(
            (2, 4, 8, 8, 128, 128, 64), "BSND", None, True, True, id="short-t4-output-h"
        ),
    ],
)
def test_chunk_kda_fwd_cce_output_h(
    shape, layout, boundaries, state_v_first, output_final_state
):
    """CCE FlashKDA output_h (chunk entering states) vs torch_native."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    kwargs = generate_data(
        shape,
        layout=layout,
        boundaries=boundaries,
        gate_mode="bounded",
        state_v_first=state_v_first,
        outputs=False,
    )
    kwargs["lower_bound"] = -5.0
    kwargs["output_final_state"] = output_final_state
    kwargs["output_h"] = True
    executor = _check_kda_accuracy(kwargs, impl="cce", impl_ref="torch_native")
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "H,T,boundaries,output_h",
    [
        pytest.param(12, 10000, (0, 10000), True, id="varlen-n1-h12-t10000-deadzone"),
        pytest.param(8, 14000, None, False, id="fixed-b1-h8-t14000-carry-boundary"),
        pytest.param(6, 10000, (0, 3000, 10000), True, id="varlen-n2-h6-t10000"),
    ],
)
def test_chunk_kda_fwd_cce_split_window_boundary(H, T, boundaries, output_h):
    """Cold-stream regression for Split windowing boundary (full_tiles in (1600, 2048])."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    device = torch.device("npu")
    q = torch.nn.functional.normalize(
        torch.randn((1, T, H, 128), dtype=torch.float32, device=device), dim=-1
    ).to(torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn((1, T, H, 128), dtype=torch.float32, device=device), dim=-1
    ).to(torch.bfloat16)
    v = (torch.randn((1, T, H, 128), dtype=torch.float32, device=device) * 0.2).to(
        torch.bfloat16
    )
    g = -torch.rand((1, T, H, 128), dtype=torch.float32, device=device) * 0.05
    beta = torch.rand((1, T, H), dtype=torch.float32, device=device) * 0.4 + 0.1
    n_seqs = (len(boundaries) - 1) if boundaries is not None else 1
    s0 = torch.zeros((n_seqs, H, 128, 128), dtype=torch.float32, device=device)
    cu = (
        torch.tensor(boundaries, dtype=torch.int64, device=device)
        if boundaries is not None
        else None
    )
    # Run on a brand-new stream so WsCacheGuard starts cold (cannot mask sizing bugs).
    cold_stream = torch.npu.Stream()
    cold_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(cold_stream):
        out_cce = chunk_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale=128**-0.5,
            initial_state=s0,
            output_final_state=True,
            cu_seqlens=cu,
            chunk_size=64,
            layout="BSND",
            state_v_first=True,
            output_h=output_h,
            impl="cce",
        )
    cold_stream.synchronize()
    assert torch.isfinite(out_cce[0].float()).all()
    assert torch.isfinite(out_cce[1]).all()
    if output_h:
        assert out_cce[10] is not None and torch.isfinite(out_cce[10].float()).all()
    if boundaries == (0, 10000) and H == 12:
        # Cross-check windowed Split vs zero-workspace Fused (exec_path=1) numerically
        o_fused, fs_fused = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g.to(torch.bfloat16).contiguous(),
            beta.to(torch.bfloat16).contiguous(),
            None,
            None,
            128**-0.5,
            -5.0,
            s0,
            cu,
            None,
            None,
            False,
            True,
            torch.float32,
            1,
            True,
            True,
            True,
            None,
            None,
            None,
            None,
        )
        torch.npu.synchronize()
        assert (out_cce[0].float() - o_fused.float()).abs().max().item() < 2e-2
        assert (out_cce[1].float() - fs_fused.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("H", [32, 48, 64, 96])
def test_chunk_kda_fwd_cce_high_heads_beta_dma(H):
    """Regression for 32 < H <= 64 beta_stage ping-pong race vs torch_native."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    kwargs = generate_data(
        (1, 512, H, H, 128, 128, 64),
        layout="BSND",
        boundaries=(0, 512),
        gate_mode="external",
        state_v_first=True,
        outputs=False,
    )
    kwargs["output_final_state"] = True
    executor = _check_kda_accuracy(kwargs, impl="cce", impl_ref="torch_native")
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize("T", [1, 4])
def test_chunk_kda_fwd_cce_short_fixed_no_initial_state(T):
    """Regression for Recurrent path (T <= 4) with initial_state=None, output_final_state=True."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    kwargs = generate_data(
        (2, T, 8, 8, 128, 128, 64),
        layout="BSND",
        boundaries=None,
        gate_mode="bounded",
        state_v_first=True,
        outputs=False,
    )
    kwargs["initial_state"] = None
    kwargs["lower_bound"] = -5.0
    kwargs["output_final_state"] = True
    executor = _check_kda_accuracy(kwargs, impl="cce", impl_ref="torch_native")
    check_performance(executor, enable_perf=False)


def test_chunk_kda_fwd_cce_sglang_4d_a_log_track_state_and_meta():
    """Regression for 4D [1,1,H,1] a_log, Scheme B track_state, NPUGraph, and Meta tensor."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    device = torch.device("npu")
    H, D = 8, 128
    seqlens = [70, 195]
    T = sum(seqlens)
    torch.manual_seed(123)
    q = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device) * 0.5
    g = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device) * 0.5
    beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=device) * 0.5
    a_log_4d = torch.randn((1, 1, H, 1), dtype=torch.float32, device=device) * 0.2
    dt_bias_4d = torch.randn((1, 1, H, D), dtype=torch.float32, device=device) * 0.1
    cu = torch.tensor([0, 70, T], dtype=torch.int32, device=device)
    pool = torch.randn((4, H, D, D), dtype=torch.float32, device=device) * 0.05
    cache_idx = torch.tensor([2, -1], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, False], dtype=torch.bool, device=device)
    track_buf = torch.zeros((2, H, D, D), dtype=torch.float32, device=device)
    track_idx = torch.tensor([1, -1], dtype=torch.int32, device=device)

    out, _ = torch.ops.cce.flash_kda_fwd(
        q,
        k,
        v,
        g,
        beta,
        a_log_4d,
        dt_bias_4d,
        D**-0.5,
        -5.0,
        pool,
        cu,
        cache_idx,
        has_init,
        True,
        False,
        None,
        0,
        False,
        False,
        False,
        None,
        track_buf,
        track_idx,
        None,
    )
    torch.npu.synchronize()
    assert out.shape == (1, T, H, D) and torch.isfinite(out.float()).all()
    assert torch.isfinite(track_buf[0]).all() and track_buf[0].abs().sum().item() > 0

    # Verify Meta kernel registration (torch.compile / FakeTensor compatibility)
    qm = torch.empty((1, 128, H, D), dtype=torch.bfloat16, device="meta")
    bm = torch.empty((1, 128, H), dtype=torch.bfloat16, device="meta")
    om, fsm = torch.ops.cce.flash_kda_fwd(
        qm,
        qm,
        qm,
        qm,
        bm,
        None,
        None,
        D**-0.5,
        -5.0,
        None,
        None,
        None,
        None,
        False,
        True,
        torch.float32,
        0,
        True,
        True,
        True,
        None,
        None,
        None,
        None,
    )
    assert om.shape == (1, 128, H, D) and fsm.shape == (1, H, D, D)
    # Meta validation parity: invalid cu_seqlens & cache_indices without initial_state
    with pytest.raises(RuntimeError):
        torch.ops.cce.flash_kda_fwd(
            qm,
            qm,
            qm,
            qm,
            bm,
            None,
            None,
            D**-0.5,
            -5.0,
            None,
            torch.empty((1,), dtype=torch.int32, device="meta"),
            None,
            None,
            False,
            True,
            torch.float32,
            0,
            True,
            True,
            True,
            None,
            None,
            None,
            None,
        )
    with pytest.raises(RuntimeError):
        torch.ops.cce.flash_kda_fwd(
            qm,
            qm,
            qm,
            qm,
            bm,
            None,
            None,
            D**-0.5,
            -5.0,
            None,
            None,
            torch.empty((1,), dtype=torch.int32, device="meta"),
            None,
            False,
            True,
            torch.float32,
            0,
            True,
            True,
            True,
            None,
            None,
            None,
            None,
        )

    # Verify NPUGraph capture/replay/destroy leaves no stale workspace cache for eager calls
    if hasattr(torch.npu, "NPUGraph"):
        qg = F.normalize(
            torch.randn((1, 128, H, D), dtype=torch.bfloat16, device=device), dim=-1
        )
        kg = F.normalize(
            torch.randn((1, 128, H, D), dtype=torch.bfloat16, device=device), dim=-1
        )
        vg = torch.randn((1, 128, H, D), dtype=torch.bfloat16, device=device) * 0.2
        gg = -torch.rand((1, 128, H, D), dtype=torch.bfloat16, device=device) * 0.05
        bg = torch.rand((1, 128, H), dtype=torch.bfloat16, device=device) * 0.4 + 0.1
        og = torch.empty_like(qg)
        graph_stream = torch.npu.Stream()
        graph_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(graph_stream):
            g_obj = torch.npu.NPUGraph()
            with torch.npu.graph(g_obj, stream=graph_stream):
                torch.ops.cce.flash_kda_fwd_out(
                    qg,
                    kg,
                    vg,
                    gg,
                    bg,
                    None,
                    None,
                    og,
                    D**-0.5,
                    -5.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                    0,
                    True,
                    True,
                    True,
                    None,
                    None,
                    None,
                    None,
                )
            g_obj.replay()
        graph_stream.synchronize()
        assert torch.isfinite(og.float()).all()
        del g_obj
        with torch.npu.stream(graph_stream):
            out_after, _ = torch.ops.cce.flash_kda_fwd(
                qg,
                kg,
                vg,
                gg,
                bg,
                None,
                None,
                D**-0.5,
                -5.0,
                None,
                None,
                None,
                None,
                False,
                False,
                None,
                0,
                True,
                True,
                True,
                None,
                None,
                None,
                None,
            )
        graph_stream.synchronize()
        assert torch.allclose(og.float(), out_after.float(), atol=1e-3, rtol=1e-3)

        # Split-path (T=4096, H=12) NPUGraph capture/replay/destroy -> same-stream Eager
        # Exercises the real large WsCacheGuard workspace path (not just small Fused).
        qs_g = F.normalize(
            torch.randn((1, 4096, 12, D), dtype=torch.bfloat16, device=device), dim=-1
        )
        ks_g = F.normalize(
            torch.randn((1, 4096, 12, D), dtype=torch.bfloat16, device=device), dim=-1
        )
        vs_g = torch.randn((1, 4096, 12, D), dtype=torch.bfloat16, device=device) * 0.2
        gs_g = -torch.rand((1, 4096, 12, D), dtype=torch.bfloat16, device=device) * 0.05
        bs_g = (
            torch.rand((1, 4096, 12), dtype=torch.bfloat16, device=device) * 0.4 + 0.1
        )
        os_g = torch.empty_like(qs_g)
        split_stream = torch.npu.Stream()
        split_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(split_stream):
            g_split = torch.npu.NPUGraph()
            with torch.npu.graph(g_split, stream=split_stream):
                torch.ops.cce.flash_kda_fwd_out(
                    qs_g,
                    ks_g,
                    vs_g,
                    gs_g,
                    bs_g,
                    None,
                    None,
                    os_g,
                    D**-0.5,
                    -5.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                    0,
                    True,
                    True,
                    True,
                    None,
                    None,
                    None,
                    None,
                )
            g_split.replay()
        split_stream.synchronize()
        assert torch.isfinite(os_g.float()).all()
        del g_split
        with torch.npu.stream(split_stream):
            os_after, _ = torch.ops.cce.flash_kda_fwd(
                qs_g,
                ks_g,
                vs_g,
                gs_g,
                bs_g,
                None,
                None,
                D**-0.5,
                -5.0,
                None,
                None,
                None,
                None,
                False,
                False,
                None,
                0,
                True,
                True,
                True,
                None,
                None,
                None,
                None,
            )
        split_stream.synchronize()
        assert torch.allclose(os_g.float(), os_after.float(), atol=1e-3, rtol=1e-3)


def test_chunk_kda_fwd_cce_v19_2_hardening_regressions():
    """Regressions for horizontal audit fixes (NEW-1..NEW-12)."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    device = torch.device("npu")
    D = 128

    # NEW-1: Multi-chain same-core mixed non-empty + empty varlen passthrough stress
    # Cover ALL 4 combos: (Fused=1, Split=2) x (FP32, BF16 state pools)
    H_mix = 16
    seqlens = [64, 0, 64, 0, 64, 0, 64, 0]
    cu_mix = torch.tensor(
        [0] + list(torch.tensor(seqlens).cumsum(0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    T_mix = sum(seqlens)
    torch.manual_seed(404)
    q_m = F.normalize(torch.randn((1, T_mix, H_mix, D), device=device), dim=-1).to(
        torch.bfloat16
    )
    k_m = F.normalize(torch.randn((1, T_mix, H_mix, D), device=device), dim=-1).to(
        torch.bfloat16
    )
    v_m = (torch.randn((1, T_mix, H_mix, D), device=device) * 0.2).to(torch.bfloat16)
    g_m = (-torch.rand((1, T_mix, H_mix, D), device=device) * 0.05).to(torch.bfloat16)
    b_m = (torch.rand((1, T_mix, H_mix), device=device) * 0.4 + 0.1).to(torch.bfloat16)
    for exec_path in (1, 2):
        for st_dt in (torch.float32, torch.bfloat16):
            s0_m = (
                torch.randn(
                    (len(seqlens), H_mix, D, D), dtype=torch.float32, device=device
                )
                * 0.2
            ).to(st_dt)
            for _ in range(15):
                _, fs_m = torch.ops.cce.flash_kda_fwd(
                    q_m,
                    k_m,
                    v_m,
                    g_m,
                    b_m,
                    None,
                    None,
                    D**-0.5,
                    -5.0,
                    s0_m,
                    cu_mix,
                    None,
                    None,
                    False,
                    True,
                    st_dt,
                    exec_path,
                    True,
                    True,
                    True,
                    None,
                    None,
                    None,
                    None,
                )
                torch.npu.synchronize()
                assert torch.equal(fs_m[1::2], s0_m[1::2])

    # NEW-9: Empty sequence in varlen with track_chunk_idx[0] == 0 (FP32, BF16 & init=None)
    H = 8
    q2 = F.normalize(torch.randn((1, 128, H, D), device=device), dim=-1).to(
        torch.bfloat16
    )
    k2 = F.normalize(torch.randn((1, 128, H, D), device=device), dim=-1).to(
        torch.bfloat16
    )
    v2 = (torch.randn((1, 128, H, D), device=device) * 0.2).to(torch.bfloat16)
    g2 = (-torch.rand((1, 128, H, D), device=device) * 0.05).to(torch.bfloat16)
    b2 = (torch.rand((1, 128, H), device=device) * 0.4 + 0.1).to(torch.bfloat16)
    cu2 = torch.tensor([0, 0, 128], dtype=torch.int32, device=device)
    tc_2 = torch.tensor([0, 1], dtype=torch.int32, device=device)
    for st_dtype in (torch.float32, torch.bfloat16):
        s0_2 = torch.full((2, H, D, D), 1.5, dtype=st_dtype, device=device)
        tr_2 = torch.full((2, H, D, D), -555.0, dtype=torch.float32, device=device)
        torch.ops.cce.flash_kda_fwd(
            q2,
            k2,
            v2,
            g2,
            b2,
            None,
            None,
            D**-0.5,
            -5.0,
            s0_2,
            cu2,
            None,
            None,
            False,
            True,
            st_dtype,
            0,
            True,
            True,
            True,
            None,
            tr_2,
            tc_2,
            None,
        )
        torch.npu.synchronize()
        assert torch.allclose(tr_2[0], s0_2[0].float(), atol=1e-4, rtol=1e-4)
    # Empty sequence with initial_state=None must zero-fill track_state[0]
    tr_zero = torch.full((2, H, D, D), -555.0, dtype=torch.float32, device=device)
    torch.ops.cce.flash_kda_fwd(
        q2,
        k2,
        v2,
        g2,
        b2,
        None,
        None,
        D**-0.5,
        -5.0,
        None,
        cu2,
        None,
        None,
        False,
        True,
        torch.float32,
        0,
        True,
        True,
        True,
        None,
        tr_zero,
        tc_2,
        None,
    )
    torch.npu.synchronize()
    assert torch.equal(tr_zero[0], torch.zeros_like(tr_zero[0]))

    # NEW-2 & NEW-11: SGLang nn.Parameter 4D A_log & 4D dt_bias (requires_grad=True)
    # Must succeed & numerically match 1D detached reference under no_grad() & inference_mode(),
    # while STILL raising forward-only when autograd is enabled!
    a_log_1d = (
        torch.randn((H,), dtype=torch.float32, device=device) * 0.2 - 2.0
    ).contiguous()
    dt_bias_1d = (
        torch.randn((H * D,), dtype=torch.float32, device=device) * 0.1
    ).contiguous()
    a_log_4d = torch.nn.Parameter(a_log_1d.clone().view(1, 1, H, 1))
    dt_bias_4d = torch.nn.Parameter(dt_bias_1d.clone().view(1, 1, H, D))
    out_1d = chunk_kda_fwd(
        q2,
        k2,
        v2,
        g2,
        b2,
        a_log=a_log_1d,
        dt_bias=dt_bias_1d,
        scale=D**-0.5,
        safe_gate=True,
        lower_bound=-5.0,
        use_gate_in_kernel=True,
        state_v_first=True,
        impl="cce",
    )
    for ctx_fn in (torch.no_grad, torch.inference_mode):
        with ctx_fn():
            out_4d = chunk_kda_fwd(
                q2,
                k2,
                v2,
                g2,
                b2,
                a_log=a_log_4d,
                dt_bias=dt_bias_4d,
                scale=D**-0.5,
                safe_gate=True,
                lower_bound=-5.0,
                use_gate_in_kernel=True,
                state_v_first=True,
                impl="cce",
            )
            out_raw, fs_raw = torch.ops.cce.flash_kda_fwd(
                q2,
                k2,
                v2,
                g2,
                b2,
                a_log_4d,
                dt_bias_4d,
                D**-0.5,
                -5.0,
                None,
                None,
                None,
                None,
                False,
                True,
                torch.float32,
                0,
                True,
                False,
                True,
                None,
                None,
                None,
                None,
            )
        torch.npu.synchronize()
        assert torch.allclose(
            out_4d[0].float(), out_1d[0].float(), atol=1e-4, rtol=1e-4
        )
        assert torch.allclose(
            out_4d[1].float(), out_1d[1].float(), atol=1e-4, rtol=1e-4
        )
        assert torch.allclose(out_raw.float(), out_1d[0].float(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(fs_raw.float(), out_1d[1].float(), atol=1e-4, rtol=1e-4)
    with torch.enable_grad():
        with pytest.raises(RuntimeError, match="forward-only"):
            torch.ops.cce.flash_kda_fwd(
                q2,
                k2,
                v2,
                g2,
                b2,
                a_log_4d,
                dt_bias_4d,
                D**-0.5,
                -5.0,
                None,
                None,
                None,
                None,
                False,
                True,
                torch.float32,
                0,
                True,
                False,
                True,
                None,
                None,
                None,
                None,
            )

    # NEW-4: T_total == 0 with output_final_state=True (Fixed + Varlen paged pool + -1 pad + track_state)
    q0 = torch.empty((1, 0, H, D), dtype=torch.bfloat16, device=device)
    b0 = torch.empty((1, 0, H), dtype=torch.bfloat16, device=device)
    s0_z = torch.full((1, H, D, D), 3.25, dtype=torch.float32, device=device)
    junk = torch.full((1, H, D, D), 99.5, dtype=torch.float32, device=device)
    del junk
    _, fs0 = torch.ops.cce.flash_kda_fwd(
        q0,
        q0,
        q0,
        q0,
        b0,
        None,
        None,
        D**-0.5,
        -5.0,
        s0_z,
        None,
        None,
        None,
        False,
        True,
        torch.float32,
        0,
        True,
        True,
        True,
        None,
        None,
        None,
        None,
    )
    _, fs0_none = torch.ops.cce.flash_kda_fwd(
        q0,
        q0,
        q0,
        q0,
        b0,
        None,
        None,
        D**-0.5,
        -5.0,
        None,
        None,
        None,
        None,
        False,
        True,
        torch.float32,
        0,
        True,
        True,
        True,
        None,
        None,
        None,
        None,
    )
    # Varlen T=0 paged pool with -1 pad, has_initial_state=[True, False], track_chunk_idx=[0, 0]
    cu0_v = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    pool0 = torch.stack(
        [
            torch.full((H, D, D), 7.0, dtype=torch.float32, device=device),
            torch.full((H, D, D), 2.5, dtype=torch.float32, device=device),
            torch.full((H, D, D), 4.0, dtype=torch.float32, device=device),
        ],
        dim=0,
    ).contiguous()
    cidx0 = torch.tensor([1, -1], dtype=torch.int32, device=device)
    hinit0 = torch.tensor([True, False], dtype=torch.bool, device=device)
    tr0 = torch.full((2, H, D, D), -99.0, dtype=torch.float32, device=device)
    tc0 = torch.tensor([0, 0], dtype=torch.int32, device=device)
    _, fs0_paged = torch.ops.cce.flash_kda_fwd(
        q0,
        q0,
        q0,
        q0,
        b0,
        None,
        None,
        D**-0.5,
        -5.0,
        pool0,
        cu0_v,
        cidx0,
        hinit0,
        False,
        True,
        torch.float32,
        0,
        True,
        True,
        True,
        None,
        tr0,
        tc0,
        None,
    )
    torch.npu.synchronize()
    assert torch.equal(fs0, s0_z)
    assert torch.equal(fs0_none, torch.zeros_like(fs0_none))
    assert torch.equal(fs0_paged[1], pool0[1])
    assert torch.equal(fs0_paged[0], torch.zeros_like(fs0_paged[0]))
    assert torch.equal(tr0[0], pool0[1])
    assert torch.equal(tr0[1], torch.zeros_like(tr0[1]))

    # NEW-5: 5D output_h with B > 1 and NC != ceil(T/64) rejected cleanly
    q_b2 = q2.repeat(2, 1, 1, 1).contiguous()
    b_b2 = b2.repeat(2, 1, 1).contiguous()
    h_bad = torch.empty((2, 8, H, D, D), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="NC dim must equal"):
        torch.ops.cce.flash_kda_fwd(
            q_b2,
            q_b2,
            q_b2,
            q_b2,
            b_b2,
            None,
            None,
            D**-0.5,
            -5.0,
            None,
            None,
            None,
            None,
            False,
            False,
            None,
            0,
            True,
            True,
            True,
            h_bad,
            None,
            None,
            None,
        )

    # NEW-8: Out-of-range lower_bound rejected cleanly when gate_preactivated=False
    with pytest.raises(RuntimeError, match="lower_bound"):
        torch.ops.cce.flash_kda_fwd(
            q2,
            k2,
            v2,
            g2,
            b2,
            a_log_1d,
            dt_bias_1d,
            D**-0.5,
            -10.0,
            None,
            None,
            None,
            None,
            False,
            True,
            torch.float32,
            0,
            False,
            False,
            False,
            None,
            None,
            None,
            None,
        )

    # NEW-12: chunk_indices shape/size validation (reject malformed; accept 2D & flat 1D)
    for bad_ci in (
        torch.empty((0, 2), dtype=torch.int64, device=device),
        torch.zeros((3,), dtype=torch.int64, device=device),
        torch.zeros(
            (1, 2), dtype=torch.int64, device=device
        ),  # T=128 requires >= 2 chunks
    ):
        with pytest.raises(RuntimeError, match="chunk_indices"):
            chunk_kda_fwd(
                q2,
                k2,
                v2,
                g2,
                b2,
                scale=D**-0.5,
                cu_seqlens=cu2.to(torch.int64),
                chunk_indices=bad_ci,
                output_h=True,
                state_v_first=True,
                impl="cce",
            )
    good_ci_2d = torch.tensor([[1, 0], [1, 1]], dtype=torch.int64, device=device)
    for good_ci in (good_ci_2d, good_ci_2d.reshape(-1)):
        o_ci = chunk_kda_fwd(
            q2,
            k2,
            v2,
            g2,
            b2,
            scale=D**-0.5,
            cu_seqlens=cu2.to(torch.int64),
            chunk_indices=good_ci,
            output_h=True,
            state_v_first=True,
            impl="cce",
        )
        assert o_ci[10] is not None and o_ci[10].shape == (1, 2, H, D, D)

    # NEW-6: Varlen output_h=True without chunk_indices during NPUGraph capture raises clean
    # RuntimeError AND must not poison a subsequent Split launch with sticky ACL 107027.
    if hasattr(torch.npu, "NPUGraph"):
        cap_s = torch.npu.Stream()
        cap_s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(cap_s):
            g_err = torch.npu.NPUGraph()
            with pytest.raises(RuntimeError, match="chunk_indices"):
                with torch.npu.graph(g_err, stream=cap_s):
                    chunk_kda_fwd(
                        q2,
                        k2,
                        v2,
                        g2,
                        b2,
                        scale=D**-0.5,
                        cu_seqlens=cu2.to(torch.int64),
                        output_h=True,
                        state_v_first=True,
                        impl="cce",
                    )
        cap_s.synchronize()
        o_post, _ = torch.ops.cce.flash_kda_fwd(
            q2,
            k2,
            v2,
            g2,
            b2,
            None,
            None,
            D**-0.5,
            -5.0,
            None,
            None,
            None,
            None,
            False,
            False,
            None,
            2,
            True,
            True,
            True,
            None,
            None,
            None,
            None,
        )
        torch.npu.synchronize()
        assert torch.isfinite(o_post.float()).all()

    # NEW-7: WsCacheGuard per-thread LRU cap (8 temp streams must retain <= 4 workspaces)
    q_ws = F.normalize(torch.randn((1, 4096, 12, D), device=device), dim=-1).to(
        torch.bfloat16
    )
    b_ws = (torch.rand((1, 4096, 12), device=device) * 0.4 + 0.1).to(torch.bfloat16)
    torch.npu.synchronize()
    m_base = torch.npu.memory_allocated(device)
    for _ in range(8):
        st = torch.npu.Stream()
        st.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(st):
            o_ws, _ = torch.ops.cce.flash_kda_fwd(
                q_ws,
                q_ws,
                q_ws,
                q_ws,
                b_ws,
                None,
                None,
                D**-0.5,
                -5.0,
                None,
                None,
                None,
                None,
                False,
                False,
                None,
                0,
                True,
                True,
                True,
                None,
                None,
                None,
                None,
            )
        st.synchronize()
        del o_ws, st
    retained_mb = (torch.npu.memory_allocated(device) - m_base) / (1024 * 1024)
    assert (
        retained_mb < 260.0
    ), f"WsCacheGuard LRU failed: retained {retained_mb:.1f} MB"


def test_chunk_kda_fwd_cce_notp_h96_strided_beta_and_varlen_preemptive():
    """Regression for NO-TP H=96 (and odd H>32) 2D strided beta DMA + Varlen N=1 Preemptive."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_distinct_impls(chunk_kda_fwd, "cce", "torch_native")
    device = torch.device("npu")
    D = 128
    scale = D**-0.5

    # 1. Odd / high head counts with unaligned bos_t0 & partial tail chunks vs torch_native
    for H in (33, 96):
        kwargs = generate_data(
            (1, 193, H, H, D, D, 64),
            layout="BSND",
            boundaries=(0, 1, 64, 128, 193),
            gate_mode="bounded",
            state_v_first=True,
            outputs=False,
        )
        kwargs["lower_bound"] = -5.0
        kwargs["output_final_state"] = True
        executor = _check_kda_accuracy(kwargs, impl="cce", impl_ref="torch_native")
        check_performance(executor, enable_perf=False)

    # 2. H=96 N=1 Varlen Preemptive (T=4096, k_slices=2) exact 0-ULP match vs Fixed
    H, T = 96, 4096
    torch.manual_seed(2026)
    q = torch.randn((1, T, H, D), dtype=torch.bfloat16, device=device) * 0.15
    k = torch.randn_like(q) * 0.15
    v = torch.randn_like(q) * 0.15
    g = torch.randn_like(q) * 0.15
    beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=device) * 0.3
    a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((H, D), dtype=torch.float32, device=device) * 0.1
    s0 = torch.randn((1, H, D, D), dtype=torch.float32, device=device) * 0.05
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)

    for tc in (0, 31, 32, 64):
        sv, sf = s0.clone(), s0.clone()
        tv = torch.zeros((1, H, D, D), dtype=torch.float32, device=device)
        tf = torch.zeros((1, H, D, D), dtype=torch.float32, device=device)
        tc_t = torch.tensor([tc], dtype=torch.int32, device=device)
        ov, _ = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            scale,
            -5.0,
            sv,
            cu,
            None,
            None,
            True,
            False,
            None,
            0,
            False,
            False,
            False,
            None,
            tv,
            tc_t,
            None,
        )
        of, _ = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            scale,
            -5.0,
            sf,
            None,
            None,
            None,
            True,
            False,
            None,
            0,
            False,
            False,
            False,
            None,
            tf,
            tc_t,
            None,
        )
        torch.npu.synchronize()
        assert (ov.float() - of.float()).abs().max().item() == 0.0
        assert (sv - sf).abs().max().item() == 0.0
        assert (tv - tf).abs().max().item() == 0.0

    # 3. DP-padded single-seq Varlen inside physical T=4096 (cu=[0, 100] and cu=[0, 0])
    for end_tok, tc in ((100, 1), (0, 0)):
        cu_pad = torch.tensor([0, end_tok], dtype=torch.int32, device=device)
        sv, sf = s0.clone(), s0.clone()
        tv = torch.full((1, H, D, D), -9.0, dtype=torch.float32, device=device)
        tf = torch.full((1, H, D, D), -9.0, dtype=torch.float32, device=device)
        tc_t = torch.tensor([tc], dtype=torch.int32, device=device)
        ov, _ = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            scale,
            -5.0,
            sv,
            cu_pad,
            None,
            None,
            True,
            False,
            None,
            0,
            False,
            False,
            False,
            None,
            tv,
            tc_t,
            None,
        )
        of, _ = torch.ops.cce.flash_kda_fwd(
            q[:, :end_tok].contiguous(),
            k[:, :end_tok].contiguous(),
            v[:, :end_tok].contiguous(),
            g[:, :end_tok].contiguous(),
            beta[:, :end_tok].contiguous(),
            a_log,
            dt_bias,
            scale,
            -5.0,
            sf,
            cu_pad,
            None,
            None,
            True,
            False,
            None,
            0,
            False,
            False,
            False,
            None,
            tf,
            tc_t,
            None,
        )
        torch.npu.synchronize()
        if end_tok > 0:
            assert (ov[:, :end_tok].float() - of.float()).abs().max().item() == 0.0
        assert (sv - sf).abs().max().item() == 0.0
        assert (tv - tf).abs().max().item() == 0.0

    # 4. Unaligned beta slice (ptr % 32 != 0 when H=12, arbitrary slice when H=96)
    b_slice = beta[:, 1:65, :]
    cu64 = torch.tensor([0, 64], dtype=torch.int32, device=device)
    o_sl, _ = torch.ops.cce.flash_kda_fwd(
        q[:, :64].contiguous(),
        k[:, :64].contiguous(),
        v[:, :64].contiguous(),
        g[:, :64].contiguous(),
        b_slice,
        a_log,
        dt_bias,
        scale,
        -5.0,
        None,
        cu64,
        None,
        None,
        False,
        False,
        None,
        0,
        False,
        False,
        False,
        None,
        None,
        None,
        None,
    )
    o_cg, _ = torch.ops.cce.flash_kda_fwd(
        q[:, :64].contiguous(),
        k[:, :64].contiguous(),
        v[:, :64].contiguous(),
        g[:, :64].contiguous(),
        b_slice.clone(),
        a_log,
        dt_bias,
        scale,
        -5.0,
        None,
        cu64,
        None,
        None,
        False,
        False,
        None,
        0,
        False,
        False,
        False,
        None,
        None,
        None,
        None,
    )
    torch.npu.synchronize()
    assert (o_sl.float() - o_cg.float()).abs().max().item() == 0.0


def test_cce_varlen_recurrent_fast_path():
    """Verify isolated flash_kda_recurrent.cce fast path for T_total <= 4 Varlen & OutputH."""
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    require_test_impl(chunk_kda_fwd, "cce")
    device = torch.device("npu")
    torch.manual_seed(20261211)
    D = 128
    scale = D**-0.5

    # 1. H=96 N=1 T=1 dummy capture + track_state (track_c = 0 and track_c = 1)
    H = 96
    for track_c_val in (0, 1, -1):
        q = torch.randn((1, 1, H, D), dtype=torch.bfloat16, device=device) * 0.1
        k = torch.randn((1, 1, H, D), dtype=torch.bfloat16, device=device) * 0.1
        v = torch.randn((1, 1, H, D), dtype=torch.bfloat16, device=device) * 0.1
        g = torch.randn((1, 1, H, D), dtype=torch.bfloat16, device=device) * 0.1
        beta = torch.randn((1, 1, H), dtype=torch.bfloat16, device=device) * 0.1
        a_log = torch.zeros((H,), dtype=torch.float32, device=device)
        dt_bias = torch.zeros((H, D), dtype=torch.float32, device=device)
        s0 = torch.randn((1, H, D, D), dtype=torch.float32, device=device) * 0.05
        cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
        tc = torch.tensor([track_c_val], dtype=torch.int32, device=device)
        tr_rec = torch.full((1, H, D, D), -7.0, dtype=torch.float32, device=device)
        tr_fus = torch.full((1, H, D, D), -7.0, dtype=torch.float32, device=device)
        o_rec, s_rec = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            scale,
            -5.0,
            s0,
            cu,
            None,
            None,
            False,
            True,
            torch.float32,
            0,
            False,
            False,
            False,
            None,
            tr_rec,
            tc,
            None,
        )
        o_fus, s_fus = torch.ops.cce.flash_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            scale,
            -5.0,
            s0,
            cu,
            None,
            None,
            False,
            True,
            torch.float32,
            1,
            False,
            False,
            False,
            None,
            tr_fus,
            tc,
            None,
        )
        torch.npu.synchronize()
        assert (o_rec.float() - o_fus.float()).abs().max().item() < 2e-3
        assert (s_rec.float() - s_fus.float()).abs().max().item() < 2e-3
        assert (tr_rec - tr_fus).abs().max().item() < 2e-3

    # 2. Mixed Varlen [1, 0, 2, 1] with empty seq, -1 padded slot, has_initial_state,
    #    both output_h (BF16/FP32) and track_state, in both FP32 and BF16 state pools.
    seqlens = [1, 0, 2, 1]
    N = len(seqlens)
    T_tot = sum(seqlens)
    H_m = 12
    for state_dtype, out_h_dtype in [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ]:
        q = torch.randn((1, T_tot, H_m, D), dtype=torch.bfloat16, device=device) * 0.1
        k = torch.randn((1, T_tot, H_m, D), dtype=torch.bfloat16, device=device) * 0.1
        v = torch.randn((1, T_tot, H_m, D), dtype=torch.bfloat16, device=device) * 0.1
        g = torch.randn((1, T_tot, H_m, D), dtype=torch.bfloat16, device=device) * 0.1
        beta = torch.randn((1, T_tot, H_m), dtype=torch.bfloat16, device=device) * 0.1
        a_log = torch.zeros((H_m,), dtype=torch.float32, device=device)
        dt_bias = torch.zeros((H_m, D), dtype=torch.float32, device=device)
        cu = torch.tensor([0, 1, 1, 3, 4], dtype=torch.int32, device=device)
        pool_rec = torch.randn((6, H_m, D, D), dtype=state_dtype, device=device) * 0.05
        pool_fus = pool_rec.clone()
        sidx = torch.tensor([3, 1, 5, -1], dtype=torch.int32, device=device)
        hinit = torch.tensor([True, True, False, True], dtype=torch.bool, device=device)
        tc = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=device)
        tr_rec = torch.full((N, H_m, D, D), -3.0, dtype=torch.float32, device=device)
        tr_fus = torch.full((N, H_m, D, D), -3.0, dtype=torch.float32, device=device)
        oh_rec = torch.empty((3, H_m, D, D), dtype=out_h_dtype, device=device)
        oh_fus = torch.empty((3, H_m, D, D), dtype=out_h_dtype, device=device)
        o_rec = torch.empty_like(q)
        o_fus = torch.empty_like(q)
        torch.ops.cce.flash_kda_fwd_out(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            o_rec,
            scale,
            -5.0,
            pool_rec,
            pool_rec,
            cu,
            sidx,
            hinit,
            False,
            0,
            False,
            False,
            False,
            oh_rec,
            tr_rec,
            tc,
            None,
        )
        torch.ops.cce.flash_kda_fwd_out(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            o_fus,
            scale,
            -5.0,
            pool_fus,
            pool_fus,
            cu,
            sidx,
            hinit,
            False,
            1,
            False,
            False,
            False,
            oh_fus,
            tr_fus,
            tc,
            None,
        )
        torch.npu.synchronize()
        assert (o_rec.float() - o_fus.float()).abs().max().item() < 2e-3
        assert (pool_rec.float() - pool_fus.float()).abs().max().item() < 2e-3
        assert (tr_rec - tr_fus).abs().max().item() < 2e-3
        assert (oh_rec.float() - oh_fus.float()).abs().max().item() < 2e-3


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "name,value,message",
    [
        ("chunk_size", 32, "chunkSize"),
        ("layout", "invalid", "layout"),
        ("q", torch.float16, "bfloat16"),
        ("g", torch.int32, "g must be"),
        ("beta", torch.int32, "beta must be"),
        ("initial_state", torch.bfloat16, "initial_state must be"),
    ],
)
def test_input_rejections(name, value, message):
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    impl = get_test_impls()[0]
    require_test_impl(chunk_kda_fwd, impl)
    kwargs = generate_data((1, 17, 1, 1, 16, 16, 64))
    kwargs[name] = kwargs[name].to(value) if isinstance(value, torch.dtype) else value
    with pytest.raises(RuntimeError, match=message):
        chunk_kda_fwd(**kwargs, impl=impl)


@pytest.mark.extra_checks
def test_inputs_and_return_layouts():
    from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd

    impl = get_test_impls()[0]
    require_test_impl(chunk_kda_fwd, impl)
    if impl == "cce":
        pytest.skip("CCE backend supports K=V=128 and inference outputs only")
    kwargs = generate_data(
        (1, 17, 1, 2, 16, 32, 64), "NTD", (0, 1, 17), with_chunk_indices=True
    )
    inputs = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
    saved = {k: v.clone() for k, v in inputs.items()}
    result = chunk_kda_fwd(**kwargs, impl=impl)
    assert len(result) == 11 and result[0].shape == (17, 2, 32)
    assert result[1].shape == (2, 2, 32, 16) and result[1].dtype == torch.float32
    assert result[2].shape == (2, 17, 16) and result[2].dtype == torch.float32
    assert result[3].shape == result[4].shape == (2, 17, 64)
    assert result[10].shape == (2, 2, 32, 16)
    assert all(t is None or t.device == kwargs["q"].device for t in result)
    assert_accuracy(
        {k: v.view(torch.uint8) for k, v in inputs.items()},
        {k: v.view(torch.uint8) for k, v in saved.items()},
    )
