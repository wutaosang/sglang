"""Check stream ordering on CPU and allocator reuse on Ascend."""

import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch


def load_module():
    # Isolate from the serving runtime so the ordering test runs on CPU.
    path = (
        Path(__file__).resolve().parents[3]
        / "python/sglang/srt/sampling/grammar_mask.py"
    )
    spec = importlib.util.spec_from_file_location("verify_mask_test", path)
    mod = importlib.util.module_from_spec(spec)
    backend = ModuleType("base_grammar_backend")
    backend.BaseGrammarObject = backend.GrammarRow = object
    backend.GrammarMask = lambda grammar, mask: (grammar, mask)
    env = Mock()
    env.envs.SGLANG_NPU_OVERLAP_VERIFY_MASK_H2D.get.return_value = True
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.constrained.base_grammar_backend": backend,
            "sglang.srt.environ": env,
        },
    ):
        spec.loader.exec_module(mod)
    return mod


def test_order_and_reuse():
    mod = load_module()
    ops = Mock()
    npu = ops.npu
    mod.torch = SimpleNamespace(npu=npu)
    device = SimpleNamespace(type="npu", index=0)
    consumer = npu.current_stream.return_value
    consumer.device = device
    npu.stream.return_value = nullcontext()
    npu.is_current_stream_capturing.return_value = False
    mask = ops.mask
    mask.device.type = "cpu"
    mask.is_pinned.return_value = mask.is_contiguous.return_value = True
    mod._generate_token_bitmask = Mock(return_value=(mask, "grammar"))
    tree = Mock()
    tree.resolve.return_value = ()
    for _ in range(2):
        ops.reset_mock()
        _, result = mod.build_verify_grammar_mask(
            grammars=[], tree=tree, vocab_size=32, device=device
        )
        assert result is mask.to.return_value
        assert ops.mock_calls[-4:] == [
            call.mask.to(device, non_blocking=True),
            call.npu.Event().record(),
            call.npu.current_stream().wait_event(npu.Event.return_value),
            call.mask.to().record_stream(consumer),
        ]
        consumer.synchronize.assert_not_called()
        consumer.wait_stream.assert_not_called()
    npu.Stream.assert_not_called()
    npu.Event.assert_not_called()


@pytest.mark.parametrize("reason", ["cpu", "pageable", "capture", "off", "strided"])
def test_fallback(reason):
    mod = load_module()
    npu = Mock()
    mod.torch = SimpleNamespace(npu=npu)
    npu.is_current_stream_capturing.return_value = reason == "capture"
    mod.envs.SGLANG_NPU_OVERLAP_VERIFY_MASK_H2D.get.return_value = reason != "off"
    mask = Mock()
    mask.device.type = "cpu"
    mask.is_pinned.return_value = reason != "pageable"
    mask.is_contiguous.return_value = reason != "strided"
    device = SimpleNamespace(type="cpu" if reason == "cpu" else "npu")
    assert mod._copy_verify_mask(mask, device) is mask.to.return_value
    mask.to.assert_called_once_with(device, non_blocking=True)
    npu.current_stream.assert_not_called()


def test_npu_lifetime():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")
    mod = load_module()
    device = torch.device("npu", torch.npu.current_device())
    outputs = []
    for step in range(64):
        host = torch.full((48, 5000), step, dtype=torch.int32, pin_memory=True)
        mask = mod._copy_verify_mask(host, device)
        outputs.append(mask.clone())
        del mask, host
    assert hasattr(mod._verify_h2d, "stream")
    actual = torch.stack(outputs).cpu()
    expected = torch.arange(64, dtype=torch.int32)[:, None, None].expand_as(actual)
    torch.testing.assert_close(actual, expected)
