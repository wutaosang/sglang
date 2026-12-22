"""CPU dispatch and rollback tests for the optional Ascend GLM paths."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

path = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/srt/hardware_backend/npu/glm_dense.py"
)
spec = importlib.util.spec_from_file_location("glm_dense", path)
dense = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)


def batch(mode):
    return NS(
        forward_mode=NS(
            is_decode=lambda: mode == "decode",
            is_target_verify=lambda: mode == "verify",
        )
    )


@pytest.mark.parametrize("mode", ["decode", "verify"])
@pytest.mark.parametrize("remap", [True, False])
def test_run(mode, remap):
    y = torch.zeros(96, 64, dtype=torch.bfloat16)
    x = y.clone() if remap else y
    pair = (object(), object())
    gate = Mock(return_value=("gate", None))
    down = Mock(return_value=("output", None))
    act = Mock(return_value=("q", "scale"))
    layer = NS(mlp=NS(gate_up_proj=gate, down_proj=down), _dense_activation=act)
    assert dense.run_dense(layer, x, batch(mode), (y, *pair)) == "output"
    if remap:
        assert gate.call_args.args[0] is x
    else:
        gate.assert_called_once_with(pair)
    act.assert_called_once_with("gate")
    down.assert_called_once_with(("q", "scale"))


@pytest.mark.parametrize("rows,mode", [(0, "decode"), (95, "verify"), (96, "prefill")])
def test_fallback(rows, mode):
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)
    b = batch(mode)
    layer = NS(mlp=Mock(), _dense_activation=Mock())
    dense.run_dense(layer, x, b, None)
    layer.mlp.assert_called_once_with(x, b)
    layer._dense_activation.assert_not_called()


@pytest.mark.parametrize("bad", [True, False])
def test_nz(monkeypatch, bad):
    weight = torch.nn.Parameter(torch.ones(32, 64).t(), requires_grad=False)
    old = weight.data_ptr()
    npu = NS(
        Format=NS(FRACTAL_NZ=29),
        get_npu_format=lambda t: 2 if t.data_ptr() == old else 29,
        npu_format_cast=lambda w, fmt: w.clone() + int(bad),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    proj = NS(weight=weight, quant_method=NS(apply=lambda p, x: x.float() @ p.weight))
    if bad:
        with pytest.raises(ValueError, match="differs"):
            dense._nz(proj)
        assert weight.data_ptr() == old
    else:
        dense._nz(proj)
        assert weight.data_ptr() != old
        ptr = weight.data_ptr()
        dense._nz(proj)
        assert weight.data_ptr() == ptr
    assert proj.weight is weight and weight.stride() == (1, 64)


def test_scale_bytes(monkeypatch):
    q = torch.zeros(96, 64).to(torch.float8_e4m3fn)
    sf = torch.arange(192, dtype=torch.uint8).reshape(96, 1, 2)
    monkeypatch.setitem(
        sys.modules,
        "sgl_kernel_npu.operators",
        NS(quant=NS(dynamic_mx_quant=lambda y, dst_type: (q, sf))),
    )
    dense._check_quant(q, q, sf.view(torch.int16))
    with pytest.raises(ValueError, match="scales"):
        dense._check_quant(q, q, sf.flip(-1))


def test_ascend_dense_activation():
    """On Ascend, exercise the profiled width and independent random rows."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")
    w = torch.empty((21504, 1), device="npu", dtype=torch.bfloat16)
    act = dense.DenseActivation(NS(down_proj=NS(weight=w), swiglu_limit=7.0))
    x = torch.randn((96, 43008), device=w.device, dtype=w.dtype) * 5
    y = torch.ops.npu.npu_clipped_swiglu(
        x, alpha=1, limit=7.0, bias=0, interleaved=False
    )
    dense._check_quant(y, *act(x))
