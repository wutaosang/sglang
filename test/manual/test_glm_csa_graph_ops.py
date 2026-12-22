"""TRITON_INTERPRET=1 python -m pytest -q test/manual/test_glm_csa_graph_ops.py
On Ascend, omit TRITON_INTERPRET and run with torch_npu installed.
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang"
ATTN = ROOT / "kernels/ops/attention"
LAYERS = ROOT / "srt/layers/attention"
CPU = os.getenv("TRITON_INTERPRET") == "1"
if not CPU:
    pytest.importorskip("torch_npu")
DEVICE = "cpu" if CPU else "npu"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


ops = load(ATTN / "csa/glm_csa_graph_ops.py")
metadata = load(LAYERS / "glm_csa_metadata_kernels.py")
pages = load(ATTN / "page_table.py")


@pytest.mark.parametrize("k", [17, 1024, 1025])
def test_bounds(k):
    n = 96
    meta = SimpleNamespace(
        T=n,
        raw_width=3,
        _ring_size=13,
        max_nblk=257,
        raw_idx=torch.empty(n, 3, dtype=torch.int32, device=DEVICE),
        ghost=torch.empty(n, 1, dtype=torch.bool, device=DEVICE),
        indexer_key_lens=torch.empty(n, dtype=torch.int32, device=DEVICE),
        indexer_safe_end=torch.empty(n, dtype=torch.int32, device=DEVICE),
    )
    for pad in (0, 9, n, 0):
        pos = torch.arange(n * 2, device=DEVICE)[::2] * 5
        meta.ghost[:, 0] = torch.arange(n, device=DEVICE) < pad
        metadata.update_raw_window(meta, pos, 2)
        end = ((pos + 1) // 2).clamp(max=257).masked_fill(meta.ghost[:, 0], 0).int()
        assert torch.equal(meta.indexer_key_lens, end)
        assert torch.equal(meta.indexer_safe_end, end.clamp_min(1))
        ids = torch.randint(-1, 300, (n, k), dtype=torch.int32, device=DEVICE)
        ids[:, 0] = 0
        expected = ids.masked_fill(ids >= end[:, None], -1)
        assert torch.equal(ops.clean_topk_(ids, end), expected)


@pytest.mark.parametrize("compact", [True, False])
def test_shared_pages(compact):
    src = torch.arange(5 * 1026, device=DEVICE, dtype=torch.int32).view(5, -1)
    meta = SimpleNamespace(
        bs=3,
        dn=6,
        ratio=2,
        max_nblk=513,
        comp_slots=None,
        reqs=torch.tensor([0, 4, 2], device=DEVICE),
        block_table=None,
        block_table_q=None,
    )
    for shift in (0, 256):
        src.add_(shift)
        assert pages.try_decode_tables(
            meta, src, 2, 128, shared_pages=True, request_only=compact
        )
        table = src[meta.reqs, 1::256] // 256
        assert torch.equal(meta.csa_block_table, table)
        assert torch.equal(
            meta.block_table_q, table if compact else table.repeat_interleave(6, 0)
        )
        assert meta.csa_block_table_q is meta.block_table_q


def test_short_graph_replay_boundary():
    variants = ops.CsaVerifyVariants(2, 1024, 6)
    fb = SimpleNamespace(max_seq_len_host=None, seq_lens_cpu=None)
    assert variants.select(fb) == "csa_ranked"
    for length, label in [(2049, "csa_all"), (2050, "csa_ranked"), (7, "csa_all")]:
        fb.max_seq_len_host = length
        assert variants.select(fb) == label
    fb.seq_lens_cpu = torch.tensor([1, 2044])
    assert variants.select(fb) == "csa_ranked"
    fb.max_seq_len_host = None
    fb.seq_lens_cpu[1] -= 1
    assert variants.select(fb) == "csa_all"


@pytest.mark.parametrize("k", [127, 1024, 2048])
def test_short_indices(k):
    end = torch.tensor([0, 1, k, k - 1], dtype=torch.int32, device=DEVICE)
    ids = ops.all_visible(end, k)
    col = torch.arange(k, dtype=torch.int32, device=DEVICE)
    assert torch.equal(ids, torch.where(col < end[:, None], col, -1))


def test_ghost_fallback():
    projection = load(ROOT / "srt/models/glm_csa_fused_wv_o_proj.py")
    out = torch.randn(96, 4, 128, dtype=torch.bfloat16)
    mask = (torch.arange(96) % 3 == 0).view(96, 1)
    out[mask.flatten()] = float("nan")
    ref = out.masked_fill(mask.unsqueeze(-1), 0)
    assert projection.use_fused_output_proj(None, out, ghost=mask) is None
    assert torch.equal(out, ref)


@pytest.mark.skipif(CPU, reason="requires Ascend 950 and TileLang 0.1.16")
def test_ghost_tilelang():
    wv = load(ATTN / "csa/wv_o_proj.py")
    x = torch.randn((96, 128, 512), dtype=torch.bfloat16, device=DEVICE)
    wa = torch.randn((16, 1024, 4096), dtype=torch.bfloat16, device=DEVICE) * 0.01
    wb = torch.randn((7168, 16384), dtype=torch.bfloat16, device=DEVICE).to(
        torch.float8_e4m3fn
    )
    sf = torch.full((256, 7168), 0x7878, dtype=torch.int16, device=DEVICE).T
    ref = x.new_empty(96, 7168)
    got = torch.empty_like(ref)
    ghost = torch.zeros((96, 1), dtype=torch.bool, device=DEVICE)
    dirty = x.clone()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        wv.v41f_wv_o_proj(dirty, wa, (wb, sf), got, ghost=ghost)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        wv.v41f_wv_o_proj(dirty, wa, (wb, sf), got, ghost=ghost)
    for step in (3, 1, 7, 0):
        if step:
            ghost[:, 0] = torch.arange(96, device=DEVICE) % step == 0
        else:
            ghost.zero_()
        dirty.copy_(x.masked_fill(ghost.unsqueeze(-1), float("nan")))
        wv.v41f_wv_o_proj(x.masked_fill(ghost.unsqueeze(-1), 0), wa, (wb, sf), ref)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        assert not got[ghost.flatten()].count_nonzero()


def test_q_mx():
    # Triton 3.4's interpreter multiplies raw BF16 uint16 storage. Use
    # exactly representable FP32 operands there, real BF16 on the device.
    dtype = torch.float32 if CPU else torch.bfloat16
    x = torch.eye(256, dtype=dtype, device=DEVICE)[:96].contiguous()
    n = 256 if CPU else 8192
    w = torch.zeros((n, 256), dtype=dtype, device=DEVICE)
    for i, value in enumerate([224, 448, 452, -1, 0, 0.125, -896, 512]):
        w[i::8, :96] = value
    q, sf = ops.project_q_mx(x, w)
    raw = (x @ w.T).to(torch.bfloat16)
    if CPU:
        groups = raw.float().view(-1, 32)
        exp = torch.ceil(torch.log2(groups.abs().amax(1) / 448)).clamp(min=-127)
        expected = (groups / torch.exp2(exp[:, None])).to(torch.float8_e4m3fn)
        scales = (exp + 127).byte()
    else:
        from sgl_kernel_npu.operators import quant

        expected, scales = quant.dynamic_mx_quant(
            raw.view(-1, 128), dst_type=torch.float8_e4m3fn, scale_alg=1
        )
    assert torch.equal(sf.flatten(), scales.view(torch.uint8).flatten())
    assert torch.equal(
        q.view(torch.uint8).flatten(), expected.view(torch.uint8).flatten()
    )


@pytest.mark.skipif(CPU, reason="requires Ascend 950 and TileLang")
def test_d128_fused_heads(caplog):
    decoder = load(
        ATTN / "csa/compressor-decode-q6-mxfp8/linear_compress_rmsnorm_decode.py"
    )

    def rand(*shape):
        return torch.randn(shape, device=DEVICE, dtype=torch.bfloat16) * 0.02

    x = rand(96, 7168)
    head = rand(64, 7168)
    args = {
        "wkv": rand(256, 7168),
        "wgate": rand(256, 7168),
        "norm_w": torch.ones(128, dtype=torch.bfloat16, device=DEVICE),
        "ape": torch.zeros((2, 256), dtype=torch.float32, device=DEVICE),
        "state_indices": torch.arange(16, dtype=torch.int32, device=DEVICE),
        "slot": torch.arange(48, dtype=torch.int32, device=DEVICE).view(16, 3),
        "comp_offsets": torch.full((16,), 3, dtype=torch.int32, device=DEVICE),
        "seqused": torch.full((16,), 6, dtype=torch.int32, device=DEVICE),
    }
    states = []
    heads = x.new_empty(96, 64)
    for fused in (False, True):
        fn = decoder.build_kernel(
            16,
            7168,
            128,
            16,
            capacity=8,
            cache_rows=128,
            max_q_len=6,
            quant_mode=1,
            fuse_weights=fused,
        )
        ring = torch.zeros((16, 8, 512), device=DEVICE, dtype=torch.float32)
        cache = torch.zeros((1, 128, 1, 132), device=DEVICE, dtype=torch.uint8)
        fn(
            x,
            torch.arange(17, dtype=torch.int32, device=DEVICE) * 6,
            torch.zeros(16, dtype=torch.int32, device=DEVICE),
            state_cache=ring,
            comp_cache=cache,
            **args,
            **({"head_weight": head, "head_out": heads} if fused else {}),
        )
        # Attribute async AI Core faults to this launch, before running the
        # next compressor or the reference GEMM.
        torch.npu.synchronize()
        states.append((ring, cache))
    assert "fused weights build failed" not in caplog.text
    torch.testing.assert_close(states[0], states[1], atol=0, rtol=0)
    torch.testing.assert_close(heads, x @ head.T, atol=1e-4, rtol=0.01)


@pytest.mark.parametrize("k", [128, 1024])
def test_score_select(k):
    # Non-monotone physical pages, negative scores, ties, partial last
    # page, the empty case and a second merge iteration.
    pages = k // 128 + 1
    ids = torch.arange(pages * 128, device=DEVICE)
    v = (ids % 16 + 1).float()
    q = torch.ones((4, 64, 128), device=DEVICE).to(torch.float8_e4m3fn)
    sf = torch.full((4 * 64, 4), 127, device=DEVICE, dtype=torch.uint8)
    w = torch.ones((4, 64), dtype=torch.bfloat16, device=DEVICE)
    w[-1] *= -1
    cache = torch.full((pages * 128, 132), 127, device=DEVICE, dtype=torch.uint8)
    cache[:, :128] = v.to(torch.float8_e4m3fn).view(torch.uint8)[:, None]
    cache[:, 128] += (ids % 3).byte()
    table = torch.arange(pages, device=DEVICE, dtype=torch.int32).flip(0).view(1, -1)
    req = torch.zeros(4, device=DEVICE, dtype=torch.int32)
    ends = [0, 5, k + 9, k + 73]
    end = torch.tensor(ends, device=DEVICE, dtype=torch.int32)
    out = ops.score_select(
        q, sf, w, cache.view(pages, 128, 1, 132), table, req, end, 0.125, k
    )
    score = (
        ((3 + torch.exp2((ids % 3).float())) * v)
        .view(pages, 128)
        .flip(0)
        .flatten()
        .cpu()
    )
    for row, length in enumerate(ends):
        expect = torch.full((k,), -1, dtype=torch.int32)
        expect[:length] = (
            score[:length].argsort(descending=row != 3, stable=True)[:k].int()
        )
        assert torch.equal(out[row].cpu(), expect)


def test_switches(monkeypatch):
    for name in ["FUSE_SCORE_TOPK", "SHORT_VERIFY", "FUSE_D128_WEIGHTS"]:
        monkeypatch.delenv("SGLANG_GLM_CSA_" + name, raising=False)
    for preset, want in [
        ("0", (False, False)),
        ("1", (True, False)),
        ("2", (True, True)),
    ]:
        monkeypatch.setenv("SGLANG_GLM_CSA_GRAPH_OPT", preset)
        assert (ops.enabled("SHORT_VERIFY"), ops.enabled("FUSE_SCORE_TOPK")) == want
        assert not ops.enabled("FUSE_D128_WEIGHTS")
    monkeypatch.setenv("SGLANG_GLM_CSA_FUSE_D128_WEIGHTS", "1")
    assert ops.enabled("FUSE_D128_WEIGHTS")
    monkeypatch.setenv("SGLANG_GLM_CSA_SHORT_VERIFY", "0")
    assert not ops.enabled("SHORT_VERIFY")


def test_index_q_selects_fusion_and_backend(monkeypatch):
    impl = "SGLANG_GLM_CSA_INDEX_Q_IMPL"
    legacy = "SGLANG_GLM_CSA_FUSE_INDEX_Q"
    monkeypatch.delenv(impl, raising=False)
    monkeypatch.delenv(legacy, raising=False)
    monkeypatch.setattr(ops, "_tilelang_project_q", lambda k: k)
    for preset, expected in [("0", "off"), ("1", "triton"), ("2", "triton")]:
        monkeypatch.setenv("SGLANG_GLM_CSA_GRAPH_OPT", preset)
        assert ops.index_q_impl() == expected
    monkeypatch.setenv(legacy, "0")
    assert ops.index_q_impl() == "off"
    monkeypatch.setenv("SGLANG_GLM_CSA_GRAPH_OPT", "0")
    monkeypatch.setenv(legacy, "1")
    assert ops.index_q_impl() == "triton"
    monkeypatch.delenv(legacy)
    for choice in ("off", "triton", "tilelang"):
        monkeypatch.setenv(impl, choice)
        assert ops.index_q_impl() == choice
        assert ops.tilelang_index_q_kernel(1536) == (
            1536 if choice == "tilelang" else None
        )
    monkeypatch.setenv(impl, "invalid")
    with pytest.raises(ValueError):
        ops.index_q_impl()
