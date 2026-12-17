from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.models import glm_csa_norm_quant as fusion
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_query_cast_preserves_indexer_and_scale_bytes(monkeypatch):
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    qr = x.clone()
    sf = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
    qx = x.to(torch.float8_e4m3fn)
    norm = Mock(weight=x[0], variance_epsilon=1e-6)
    proj = Mock(return_value=(x, None))
    cast = Mock(return_value=(qx, sf, qr))
    monkeypatch.setattr(fusion, "_eligible", lambda *args: True)
    monkeypatch.setattr(fusion, "_load_norm_cast", lambda: cast)
    q, actual = fusion.project_query(x, norm, proj, None)
    assert q is x and actual is qr
    norm.assert_not_called()
    assert cast.call_args.args[0] is x
    assert cast.call_args.args[2] == norm.variance_epsilon
    activation, scales = proj.call_args.args[0]
    assert activation is qx
    assert torch.equal(scales, sf)
    assert scales.data_ptr() == sf.data_ptr()


def test_fallback():
    x = torch.randn(2, 128)
    norm = Mock(return_value=x)
    proj = Mock(return_value=(x, None))
    fusion.project_query(x, norm, proj, None)
    norm.assert_called_once_with(x)
    proj.assert_called_once_with(x)


@pytest.mark.parametrize("redistribute", [True, False])
def test_boundary_scope(monkeypatch, redistribute):
    norm = object.__new__(fusion.CsaInputNorm)
    x = torch.randn(2, 128)
    activation = (object(), object())
    monkeypatch.setattr(fusion, "_norm_cast", lambda *args: (x, activation))

    def prepare(hidden, batch, capture):
        result = norm.forward_npu(hidden)
        return result.clone() if redistribute else result

    _, result = norm.prepare_input(
        SimpleNamespace(prepare=prepare),
        x,
        SimpleNamespace(forward_mode=None),
        None,
        None,
    )
    assert result is (None if redistribute else activation)
    assert fusion._pending_input.get() is None


@pytest.mark.parametrize("width", [1536, 7168])
def test_ascend_quantized_output(monkeypatch, width):
    npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or fusion._load_norm_cast() is None:
        pytest.skip("Ascend 950 TileLang required")
    monkeypatch.setattr(fusion, "_eligible", lambda *args: True)
    x = torch.randn(16, width, device="npu", dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.ones_like(x[0]), variance_epsilon=1e-6)
    qr, (qx, sf) = fusion._norm_cast(x, norm, None, None)
    assert sf.dtype == torch.uint8 and sf.shape == (16, width // 32)
    assert qx.dtype == torch.float8_e4m3fn and qr.dtype == torch.bfloat16
    ref = npu.npu_rms_norm(x, norm.weight, epsilon=norm.variance_epsilon)[0]
    torch.testing.assert_close(qr.cpu(), ref.cpu(), atol=0.02, rtol=0.01)
    expected, scale = npu.npu_dynamic_mx_quant(qr, dst_type=torch.float8_e4m3fn)
    assert torch.equal(sf.cpu(), scale.view(torch.uint8).reshape_as(sf).cpu())
    assert torch.equal(qx.view(torch.uint8).cpu(), expected.view(torch.uint8).cpu())


def test_disabled(monkeypatch):
    monkeypatch.setenv("SGLANG_GLM_CSA_FUSED_NORM_QUANT", "0")
    assert fusion._load_norm_cast.__wrapped__() is None


def test_bf16_and_padded_projections_fall_back():
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        ndim=2,
        dtype=torch.bfloat16,
        shape=(16, 1536),
        numel=lambda: 16 * 1536,
        is_contiguous=lambda: True,
    )
    mode = SimpleNamespace(is_decode=lambda: True)
    proj = SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16))
    assert not fusion._eligible(x, proj, mode)
    proj.weight.dtype = torch.float8_e4m3fn
    proj.mxfp8_tp_padding = (0, 32)
    assert not fusion._eligible(x, proj, mode)
