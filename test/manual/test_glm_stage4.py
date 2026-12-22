"""Stage4 GLM integration tests without importing the NPU runtime on CPU."""

import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"
MOE = ROOT / "srt/hardware_backend/npu/moe"
spec = importlib.util.spec_from_file_location("stage4", MOE / "stage4.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def model():
    return NS(
        config=NS(hidden_size=7168, moe_intermediate_size=3072, num_experts_per_tok=8),
        experts=NS(num_experts=576),
        routed_scaling_factor=2.5,
        n_shared_experts=1,
        num_fused_shared_experts=0,
        mega_shared_l1_weights=True,
        mega_shared_l2_weights=True,
    )


def test_protocol():
    moe = model()
    hosts = [i // 8 for i in range(64)]
    opts = stage.build_options(moe, hosts, 96, 2)
    assert opts["combine_urma"] and opts["dispatch_urma_experts"] == 2
    assert opts["soft_clamp"] and opts["shared_routed_post_scale"] == 2.5
    assert opts["use_sentinel_combine"] and not opts["has_rms_norm"]
    assert not stage.build_options(moe, hosts, 16, 2)["dispatch_urma"]
    assert not stage.build_options(moe, hosts, 96, 0)["dispatch_urma"]
    assert not stage.build_options(moe, [0] * 8, 96, 2)["combine_urma"]
    with pytest.raises(ValueError):
        stage.build_options(moe, hosts, 4097, 2)
    moe.mega_shared_l1_weights = None
    with pytest.raises(ValueError):
        stage.build_options(moe, hosts, 96, 2)


def buffer():
    b = object.__new__(stage.Stage4Buffer)
    b.cap, b.rank, b.size = 96, 0, 8
    b._reported = set()
    b.kernel = Mock()
    b.args = tuple(range(12))
    b.extra = (123, 456)
    b.stats = torch.zeros(9, dtype=torch.int32)
    b.rms = torch.ones(64, dtype=torch.bfloat16)
    b.x = torch.zeros(96, 64, dtype=torch.float8_e4m3fn)
    b.x_sf = torch.zeros(96, 1, dtype=torch.int16)
    b.topk_idx = torch.zeros(96, 8, dtype=torch.long)
    b.topk_weights = torch.zeros(96, 8)
    return b


@pytest.mark.parametrize("mode", ["decode", "verify", "idle"])
def test_collective_selection(mode):
    b = buffer()
    batch = NS(
        forward_mode=NS(
            is_decode_or_idle=lambda: mode != "verify",
            is_idle=lambda: mode == "idle",
            is_target_verify=lambda: mode == "verify",
        ),
        is_extend_in_batch=False,
    )
    rows = 0 if mode == "idle" else 16
    assert b.accepts(rows, batch, [0, 16, 96, 0, 12, 4, 0, 7], False)
    assert not b.accepts(rows, batch, [0, 16, 97, 0, 12, 4, 0, 7], False)
    assert not b.accepts(rows, batch, None, False)
    assert b.accepts(96, batch, None, True)
    assert not b.accepts(97, batch, None, True)
    batch.is_extend_in_batch = True
    assert not b.accepts(rows, batch, [16] * 8, False)
    batch.forward_mode = NS(
        is_decode_or_idle=lambda: False, is_target_verify=lambda: False
    )
    assert not b.accepts(16, batch, [16] * 8, True)


def load_dispatch(b):
    tree = ast.parse((MOE / "deep_gemm_mega_moe.py").read_text())
    bindings = dict(
        torch=torch,
        os=os,
        _SYMM_BUFFERS={5: b},
        _FAKE_TOPK={},
        get_deepgemm_mte_num_ai_cores=lambda: None,
    )
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in (
            "_launch",
            "_empty_tensor",
            "_deep_gemm_mega_moe_op",
        ):
            fn.decorator_list = []
            exec(ast.unparse(fn), bindings)
    return bindings["_launch"]


@pytest.mark.parametrize("rows", [0, 16, 96])
def test_launch(monkeypatch, rows):
    b = buffer()
    monkeypatch.setitem(sys.modules, "deep_gemm", NS())
    monkeypatch.setenv("ASCEND_FAKE_TOPK", "0")
    launch = load_dispatch(b)
    w = torch.empty(2, 3, 4, 5, dtype=torch.int8)
    s = torch.empty(2, 3, 5, 4, dtype=torch.int16)
    sh = torch.empty(3, 4, 5, dtype=torch.float8_e4m3fn)
    ss = torch.empty(3, 5, 4, dtype=torch.int16)
    x = torch.zeros(rows, 64, dtype=torch.bfloat16)
    stats = torch.zeros_like(b.stats)
    y = launch(
        x,
        torch.zeros(rows, 8, dtype=torch.long),
        torch.ones(rows, 8),
        (w, s),
        (w, s),
        5,
        7.0,
        True,
        1.0,
        (sh, ss),
        (sh, ss),
        stats,
        8,
        64,
        x_in_buffer=True,
    )
    args = b.kernel.call_args.args
    assert len(args) == 29 and args[-2:] == b.extra
    assert args[12].shape == (6, 4, 5) and args[12].data_ptr() == w.data_ptr()
    assert args[13].dtype == torch.uint16 and args[13].data_ptr() == s.data_ptr()
    assert args[16] is sh and args[17].data_ptr() == ss.data_ptr()
    assert args[21].shape == (96, 64) and y.shape == (rows, 64)
    assert args[22] is stats and args[23] == max(rows, 1)
    assert args[25] == 7.0
    if rows == 0:
        assert (b.topk_idx[0] == -1).all()
    else:
        assert (b.topk_weights[:rows] == 1).all()


def test_destroy_order(monkeypatch):
    calls = []
    b = buffer()
    b.manager = NS(destroy=lambda: calls.append("channels"))
    b.raw = NS(destroy=lambda: calls.append("buffer"))
    b.group = "hccl"
    monkeypatch.setattr(stage.dist, "destroy_process_group", calls.append)
    b.destroy()
    b.destroy()
    assert calls == ["channels", "buffer", "hccl"]


@pytest.mark.parametrize("stage4,expected", [(True, 1.0), (False, 2.5)])
def test_direct_gate_scale(stage4, expected):
    source = (ROOT / "srt/layers/moe/mega_gate.py").read_text()
    fn = next(
        t for t in ast.parse(source).body if getattr(t, "name", None) == "run_mega_gate"
    )
    gate = Mock(return_value=(None, None))
    bindings = dict(
        torch=torch,
        _is_npu=True,
        _gate_row_masks=lambda *a: (None, None),
        _captures_routed_experts=lambda moe: False,
        bf16_mega_gate=gate,
        get_parallel=lambda: NS(moe_ep_rank=0),
        routing_simulation_enabled=lambda: False,
        get_global_expert_distribution_recorder=Mock(),
        MegaGateRouting=lambda *a: a,
    )
    exec("from __future__ import annotations\n" + ast.unparse(fn), bindings)
    moe = model()
    moe.is_hash = False
    moe.routed_scaling_factor_fused_in_topk = False
    moe.gate = NS(
        weight=None, e_score_correction_bias_vl=None, e_score_correction_bias=None
    )
    moe.topk = NS(
        routing_inputs=lambda: (None, None), topk_config=NS(scoring_func="sigmoid")
    )
    b = buffer()
    b.defer_routed_scale = stage4
    bindings["run_mega_gate"](moe, torch.zeros(16, 64), None, b)
    assert gate.call_args.kwargs["routed_scaling_factor"] == expected
    assert gate.call_args.kwargs["out"][0].data_ptr() == b.topk_idx.data_ptr()


def weighted_model():
    moe = model()

    def pair(n, k, shared):
        prefix = () if shared else (9,)
        w = torch.empty(
            (*prefix, n // 256, 256, k if shared else k // 2),
            device="meta",
            dtype=torch.float8_e4m3fn if shared else torch.int8,
        )
        sf = torch.empty(
            (*prefix, n // 256, k // 64, 256), device="meta", dtype=torch.int16
        )
        return w, sf

    moe.experts.dg_mega_l1_weights = pair(6144, 7168, False)
    moe.experts.dg_mega_l2_weights = pair(7168, 3072, False)
    moe.mega_shared_l1_weights = pair(6144, 7168, True)
    moe.mega_shared_l2_weights = pair(7168, 3072, True)
    moe.experts.moe_runner_config = NS(swiglu_limit=7.0)
    return moe


def test_stage4_weight_geometry():
    moe = weighted_model()
    opts = stage.build_options(moe, [i // 8 for i in range(64)], 96, 2)
    stage.check_weights(moe, opts)
    moe.mega_shared_l1_weights = moe.mega_shared_l2_weights
    with pytest.raises(ValueError):
        stage.check_weights(moe, opts)


def test_stage4_layers():
    class Moe:
        is_nextn = False
        config = NS(model_type="glm5_next")

    target, draft, other = Moe(), Moe(), Moe()
    target._glm_stage4 = draft._glm_stage4 = True
    draft.is_nextn = True
    both = NS(modules=lambda: [target, draft, other])
    assert stage.stage4_layers(both, Moe, draft=False) == [target]
    assert stage.stage4_layers(both, Moe, draft=True) == [draft]
    assert not stage.stage4_layers(NS(modules=lambda: [draft]), Moe, draft=False)
    with pytest.raises(RuntimeError, match="no GLM target"):
        stage.stage4_layers(NS(modules=lambda: [other]), Moe, draft=False)


def test_nextn_workspace_compatibility(monkeypatch):
    b = buffer()
    b.size, b.group = 64, object()
    b.hosts = [r // 8 for r in range(b.size)]
    b.opts = stage.build_options(weighted_model(), b.hosts, b.cap, 2)
    draft = weighted_model()

    def gather(statuses, local, group):
        assert group is b.group
        statuses[:] = [local] * b.size
        if peer is not None:
            statuses[-1] = peer

    route = NS(buffer=b, buf_id=5)

    def eligible():
        stage.bind_draft_route(route, [draft], lambda config: config.swiglu_limit)
        return vars(draft.experts).pop("_stage4_route", None) is route

    monkeypatch.setattr(stage.dist, "all_gather_object", gather)
    peer = None
    assert eligible()
    for peer in [(1, "bad weight"), (0, None)]:
        assert not eligible()
    peer = None
    draft.routed_scaling_factor = 1.0
    assert not eligible()
    draft.routed_scaling_factor = 2.5
    draft.experts.moe_runner_config.swiglu_limit = float("inf")
    assert not eligible()
    draft.experts.moe_runner_config.swiglu_limit = 7.0
    draft.mega_shared_l1_weights = None
    assert not eligible()
    draft = weighted_model()
    del draft.experts.dg_mega_l1_weights
    assert not eligible()


@pytest.mark.parametrize("capturing", [True, False])
def test_nextn_routes(capturing, caplog):
    b = buffer()

    def accepts(mode, rows, draft=True, mixed=False):
        batch = NS(
            forward_mode=NS(
                is_decode_or_idle=lambda: mode in ("decode", "idle"),
                is_idle=lambda: mode == "idle",
                is_target_verify=lambda: mode == "verify",
                is_draft_extend_v2=lambda: mode == "extend_v2",
            ),
            is_extend_in_batch=mixed,
        )
        counts = None if capturing else [rows] * b.size
        return b.accepts(rows, batch, counts, capturing, draft=draft)

    assert accepts("verify", 96, draft=False)
    assert accepts("decode", 16)
    assert accepts("extend_v2", 96)
    assert accepts("idle", 0)
    for phase in ("target_verify", "draft_decode", "draft_extend"):
        assert f"phase={phase}" in caplog.text
    assert not accepts("extend_v2", 96, draft=False)
    assert not accepts("verify", 96)
    assert not accepts("prefill", 16)
    assert not accepts("extend_v2", 97)
    if not capturing:
        assert not accepts("extend_v2", 16, mixed=True)


def test_capture_below_cap_and_fallback(caplog):
    b = buffer()
    batch = NS(
        forward_mode=NS(is_decode_or_idle=lambda: True, is_idle=lambda: False),
        is_extend_in_batch=False,
    )
    for _ in range(2):
        assert b.accepts(48, batch, None, True)
        assert not b.accepts(48, batch, None, False)
    assert caplog.text.count("route=selected") == 1
    assert caplog.text.count("fallback: missing") == 1
