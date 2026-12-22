"""Isolate Ascend MXFP8 MQA from the compressor, Indexer Q and graph capture."""

import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/kernels/ops/attention/csa"
spec = importlib.util.spec_from_file_location(
    "_standalone_csa_mqa", ROOT / "mxfp8_mqa/__init__.py"
)
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
api = package.api
FLAG = "SGLANG_GLM_CSA_MQA_COMPUTEBOUND"


def inputs(row_bytes, device="cpu"):
    # Unit E4M3 queries and alternating 1/2 keys with unit E8M0 scales.
    # Consecutive requests start on opposite pages to detect a row mix-up.
    q = torch.full((96, 64, 128), 0x38, dtype=torch.uint8)
    scales = torch.full((96 * 64, 4), 127, dtype=torch.uint8)
    cache = torch.full((2, 128, 1, row_bytes), 127, dtype=torch.uint8)
    cache[0, ..., :128] = 0x38
    cache[1, ..., :128] = 0x40
    weights = torch.ones(96, 64, dtype=torch.bfloat16)
    table = torch.tensor([[0, 1, 0], [1, 0, 1]], dtype=torch.int32).repeat(8, 1)
    requests = torch.arange(16, dtype=torch.int32).repeat_interleave(6)
    lengths = torch.tensor([1, 127, 128, 129, 256, 257], dtype=torch.int32).repeat(16)
    lengths[-6:] = 0
    return (q.to(device).view(torch.float8_e4m3fn),) + tuple(
        t.to(device) for t in (scales, cache, weights, table, requests, lengths)
    )


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_mqa_routes(monkeypatch, checked, flag):
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    expected = "prefill" if flag == "0" else "decode_computebound"
    for width in range(1, 10):
        schedule = api.select_schedule(16 * width, 384, num_requests=16)
        if width <= 2:
            assert schedule == "decode_membound"
        elif width <= 8:
            assert schedule == expected
        else:
            assert schedule == "prefill"
    # Exercise production routing, including both metadata paths and the final
    # module choice. Stub only the hardware check and TileLang compilation.
    monkeypatch.setattr(api, "_npu", lambda device: None)
    module = Mock()
    monkeypatch.setattr(api, "_get_module", module)
    args = inputs(132)
    for mode, target in [
        ("auto", expected),
        ("decode", "decode_computebound"),
        ("prefill", "prefill"),
    ]:
        module.reset_mock()
        out = torch.empty(96, 384)
        got = api.score_paged(
            *args,
            width=384,
            grid=32,
            weight_scale=1 / 64,
            out=out,
            check_metadata=checked,
            mode=mode,
        )
        module.assert_called_once_with("." + target)
        module.return_value.compiled.return_value.assert_called_once()
        assert got is out


@pytest.mark.skipif(os.getenv("CSA_TEST_DEVICE") != "npu", reason="requires Ascend 950")
@pytest.mark.parametrize("row_bytes", [132, 144])
@pytest.mark.parametrize("schedule", ["prefill", "decode_computebound"])
def test_q6_device(monkeypatch, schedule, row_bytes):
    import torch_npu  # noqa: F401

    monkeypatch.setenv(FLAG, "0" if schedule == "prefill" else "1")
    args = inputs(row_bytes, "npu")
    out = torch.full((96, 384), float("nan"), device="npu")
    torch.npu.synchronize()
    api.score_paged(*args, width=384, grid=32, weight_scale=1 / 64, out=out)
    torch.npu.synchronize()
    table, requests, lengths = (x.cpu().long() for x in args[-3:])
    col = torch.arange(384)
    expected = (table[requests[:, None], col // 128].float() + 1) * 128
    valid = col < lengths[:, None]
    torch.testing.assert_close(out.cpu()[valid], expected[valid], atol=0, rtol=0)
