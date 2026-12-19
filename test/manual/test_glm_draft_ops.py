"""Run with TRITON_INTERPRET=1 on CPU or directly on Ascend with torch_npu."""

import contextlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from test_glm_csa_graph_ops import CPU, DEVICE, ROOT, load, metadata
from test_glm_csa_mxfp8_cpu import method

ops = load(ROOT / "srt/hardware_backend/npu/glm_draft_ops.py")
Mode = load(ROOT / "srt/model_executor/forward_mode.py").ForwardMode


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("failed", [False, True])
def test_metadata_replay(width, failed):
    bs = 23
    t = bs * width
    n = (width + 1) // 2

    def empty(*shape, dtype=torch.int32):
        return torch.empty(*shape, dtype=dtype, device=DEVICE)

    def make():
        return NS(
            bs=bs,
            T=t,
            dn=width,
            raw_width=3,
            _ring_size=13,
            max_nblk=256,
            max_new=n,
            seq_lens=empty(bs),
            reqs=empty(bs, dtype=torch.int64),
            valid=empty(bs, dtype=torch.bool),
            state_slots=empty(bs),
            kernel_slots=empty(bs),
            lens=empty(bs).fill_(width),
            start_pos=empty(bs),
            ghost=empty(t, 1, dtype=torch.bool),
            start_pos_clean=empty(bs),
            seqused_clean=empty(bs),
            cycle_table=empty(bs),
            row_request=empty(t),
            comp_block_ids=empty(bs, n),
            comp_offsets_i32=empty(bs),
            raw_idx=empty(t, 3),
            indexer_key_lens=empty(t),
            indexer_safe_end=empty(t),
        )

    new, ref = make(), make()
    reqs = torch.arange(bs, device=DEVICE, dtype=torch.int64)
    batch = NS(req_pool_indices=reqs, seq_lens=reqs.int() * 8)
    mapping = torch.arange(bs, device=DEVICE, dtype=torch.int32).flip(0)
    pool = NS(mamba_pool=NS(kda_failures=torch.tensor([False, failed], device=DEVICE)))
    req_pool = NS(holds_state_slots=True, req_index_to_mamba_index_mapping=mapping)
    table = torch.arange(bs * 1024, device=DEVICE, dtype=torch.int32).reshape(bs, -1)[
        :, ::2
    ]
    table[1, 255] = -1
    assert metadata.prepare_request_slots(new, batch, pool, req_pool)
    ref.valid.copy_((reqs > 0) & (not failed))
    ref.reqs.copy_(reqs.masked_fill(~ref.valid, 0))
    ref.state_slots.copy_(mapping[ref.reqs].masked_fill(~ref.valid, 0))
    ref.kernel_slots.copy_(ref.state_slots.masked_fill(~ref.valid, -1))
    ref.seq_lens.copy_(batch.seq_lens)
    for step in [0, 1, 3, 7]:
        pos = (
            reqs[:, None] * 2 + 252 + step + torch.arange(width, device=DEVICE)
        ).flatten()
        pos[:width] = -1
        pos[2 * width : 3 * width] = torch.arange(width, device=DEVICE) + step
        ref.start_pos.copy_(pos[::width].masked_fill(~ref.valid, -1))
        metadata.prepare_compressor(ref, table, 2)
        metadata.update_raw_window(ref, pos, 2)
        metadata.prepare_compressor(new, table, 2, pos)
        for key, expected in vars(ref).items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(getattr(new, key), expected, msg=key)


@pytest.mark.parametrize("limit", [None, 3.0])
@pytest.mark.parametrize("identity", [False, True])
def test_terminal(limit, identity):
    n, h = 4, 7168
    x = torch.full((2, h), 0.5, dtype=torch.bfloat16, device=DEVICE)
    residual = (
        torch.arange(h, device=DEVICE).remainder(17).sub(8).bfloat16().repeat(2, n, 1)
    )
    post = (
        torch.tensor([[0.5, 1.0, 1.5, 2.0], [0, 0, 0, 0]], device=DEVICE)
        if identity
        else None
    )

    # Triton 3.4's interpreter truncates FP32 -> BF16 (create_fp_trunc
    # ignores rtne). Model its casts explicitly on CPU and use real BF16
    # rounding on Ascend. Check all elements exactly in both cases.
    def cast(x):
        if CPU:
            return (
                (x.contiguous().view(torch.int32) & -65536)
                .view(torch.float32)
                .bfloat16()
            )
        return x.bfloat16()

    ref = residual
    if post is not None:
        ref = cast(ref.float() + x.float()[:, None, :] * post[:, :, None])
    if limit is not None:
        ref = cast(limit * torch.tanh(ref.float() / limit))
    out = ops.post_contract(x, residual.view(2, -1), post, n, limit)
    torch.testing.assert_close(out, cast(ref.float().mean(1)), atol=0, rtol=0)
    assert ops.post_contract(x.float(), residual, post, n, limit) is None


def test_fixed_lm_rows(monkeypatch):
    parallel = NS(
        tp_size=8, attn_tp_size=1, attn_cp_size=1, attn_dp_size=8, attn_dp_rank=3
    )
    meta = NS(
        forward_mode=Mode.DRAFT_EXTEND_V2,
        global_num_tokens_for_logprob_gpu=torch.full((8,), 2),
        global_num_tokens_for_logprob_cpu=[2] * 8,
        global_dp_buffer_len=96,
    )
    capture = NS(get_is_capture_mode=lambda: True)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.model_executor.runner_utils.capture_mode", capture
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.dp_attention",
        NS(world_dp_gather_enabled=lambda: False),
    )

    def op(name):
        return method(
            "layers/logits_processor.py",
            "LogitsProcessor",
            name,
            get_parallel=lambda: parallel,
        )

    proc = NS(
        do_tensor_parallel_all_gather_dp_attn=True,
        _npu_fixed_lm_gather=True,
        _uses_narrow_lm_head_tp_group=lambda *_: False,
    )
    proc._fixed_lm_rows = lambda meta, rows: op("_fixed_lm_rows")(proc, meta, rows)
    all_rows = torch.arange(16 * 8).view(16, 8)
    local = all_rows[6:8]

    def gather(dst, src):
        assert src is local
        dst.copy_(all_rows)

    parallel.tp_group = NS(all_gather_into_tensor=gather)
    got, _ = op("_gather_dp_attn_hidden_states")(proc, local, meta)
    assert torch.equal(got, all_rows)
    logits = op("_scatter_dp_attn_logits")(proc, got, local, meta)
    assert torch.equal(logits, local)
    meta.global_num_tokens_for_logprob_cpu[1] = 1
    assert not proc._fixed_lm_rows(meta, 2)
    meta.global_num_tokens_for_logprob_cpu = None
    assert not proc._fixed_lm_rows(meta, 2)
    meta.forward_mode = Mode.TARGET_VERIFY
    assert proc._fixed_lm_rows(meta, 12)
    parallel.attn_tp_size = 2
    assert not proc._fixed_lm_rows(meta, 12)
    parallel.attn_tp_size = 1
    capture.get_is_capture_mode = lambda: False
    assert not proc._fixed_lm_rows(meta, 12)


def test_single_chain(monkeypatch):
    backend = Mock()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.glm_csa_backend",
        NS(GlmCsaAttnBackend=backend),
    )
    noop = lambda *args, **kw: None
    ctx = lambda *args, **kw: contextlib.nullcontext()
    run = method(
        "speculative/eagle_worker_v2.py",
        "EagleDraftWorker",
        "draft_forward",
        _is_cuda=False,
        _is_hip=False,
        _is_npu=True,
        contextlib=contextlib,
        get_parallel=lambda: NS(kda_tp_size=1),
        get_spec=lambda: NS(speculative_use_rejection_sampling=False),
        maybe_detect_nan=noop,
        maybe_detect_inf=noop,
        maybe_detect_oob=noop,
        per_step_draft_out_cache_loc=lambda loc, *args: loc,
        IndexTopKShareState=NS(mtp_iteration=ctx),
        forward_context=ctx,
        ForwardContext=NS,
        select_top_k_tokens=Mock(
            side_effect=AssertionError("unexpected tree selection")
        ),
    )
    seed = torch.tensor([[1], [4]])
    start = torch.arange(6).view(2, 3)
    spec = NS(topk_p=torch.ones(2, 1), topk_index=seed, hidden_states=start)
    batch = NS(
        forward_mode=Mode.DECODE,
        batch_size=2,
        out_cache_loc=list(range(5)),
        spec_info=spec,
        positions=torch.tensor([10, 13]),
        draft_step_fold=None,
    )

    def forward(fb):
        step = fb.out_cache_loc
        assert torch.equal(fb.input_ids, seed.flatten() + step)
        assert torch.equal(fb.spec_info.hidden_states, start + step)
        scores = torch.nn.functional.one_hot(fb.input_ids + 1, 10).float()
        return NS(
            logits_output=NS(next_token_logits=scores, hidden_states=start + step + 1)
        )

    worker = NS(
        topk=1,
        speculative_num_steps=5,
        hot_token_id=None,
        _topk1_parents_prealloc=torch.zeros(2, 5),
        _topk1_score_indices_prealloc=torch.zeros(2, 4),
        _draft_is_csa_model=lambda: True,
        index_share_for_mtp_iteration=False,
        seed_dsa_topk_from_draft_extend=False,
        draft_runner=NS(
            canary_manager=None, forward=forward, model_config=NS(model_is_mrope=False)
        ),
        draft_attn_backend=NS(attn_backends=list(range(4))),
        _build_verify_draft_probs=noop,
    )
    _, _, tokens, _ = run(worker, batch, greedy=True)
    assert torch.equal(tokens, seed + torch.arange(5))
    assert batch.positions.tolist() == [14, 17]
    assert backend.prepare_graph_metadata.call_count == 1
    assert backend.refresh_graph_metadata_dynamic.call_count == 3


@pytest.mark.parametrize("bound", [None, 133])
def test_teacher_rows(bound):
    reqs = torch.arange(24, device=DEVICE)
    reqs[3] = 0
    accepted = (reqs % 6 + 1).int()
    batch = NS(
        batch_size=24, req_pool_indices=reqs, spec_info=NS(num_accept_tokens=accepted)
    )
    bound_tensor = None if bound is None else torch.tensor([bound], device=DEVICE)
    for count in [1, 3, 6]:
        accepted[1] = count
        ref = (
            (reqs > 0)[:, None] & (torch.arange(6, device=DEVICE) < accepted[:, None])
        ).flatten()
        if bound is not None:
            ref[bound:] = False
        torch.testing.assert_close(ops.teacher_rows(batch, 144, bound_tensor), ref)


def test_terminal_callback():
    update = method(
        "layers/layer_boundary/residual/mhc.py",
        "_FfnUpdate",
        "update",
        hc_contract=lambda x, n: x.view(2, n, -1).mean(1),
    )
    original = torch.arange(32, dtype=torch.float32).view(2, 16)
    out = original.view(2, 4, -1).mean(1)
    state = NS(
        is_last_layer=True,
        hc_mult=4,
        h_post=object(),
        h_res=None,
        hc_post_contract=Mock(return_value=out),
        apply_post=Mock(return_value=original),
        clear_coefficients=Mock(),
    )
    assert update(NS(state=state), out, original) is out
    state.apply_post.assert_not_called()
    state.clear_coefficients.assert_called_once()
    state.hc_post_contract.return_value = None
    torch.testing.assert_close(update(NS(state=state), out, original), out)
    state.is_last_layer = False
    assert update(NS(state=state), out, original) is original
    assert state.hc_post_contract.call_count == 2


@pytest.mark.parametrize("rows,mode", [(16, Mode.DECODE), (96, Mode.DRAFT_EXTEND_V2)])
def test_draft_stage4_norm(monkeypatch, rows, mode):
    # Keep the CPU test independent of runtime initialization. On Ascend also
    # execute the residual kernel and compare with a separate add + norm cast.
    class Norm:
        weight = torch.ones(7168, device=DEVICE, dtype=torch.bfloat16)
        variance_epsilon = 1e-6

        def forward_npu(self, x, residual, *args):
            return x, x + residual

    monkeypatch.setitem(sys.modules, "sglang.srt.layers.layernorm", NS(RMSNorm=Norm))
    module = load(ROOT / "srt/models/glm_csa_norm_quant.py")
    buf = NS(
        cap=96,
        x=torch.empty(96, 7168, device=DEVICE, dtype=torch.float8_e4m3fn),
        x_sf=torch.zeros(96, 112, device=DEVICE, dtype=torch.int16),
    )
    route = NS(buffer=buf)
    dg = NS(
        _PENDING_ROUTE_ATTR="pending",
        _UNSET_PENDING_ROUTE=object(),
        _select_pod_route=Mock(return_value=route),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.hardware_backend.npu.moe.deep_gemm_mega_moe", dg
    )
    norm = module.NextNMoENorm()
    moe = NS(experts=NS(_stage4_route=route))
    batch = NS(forward_mode=mode)
    x = torch.randn(rows, 7168, device=DEVICE, dtype=torch.bfloat16)
    residual = torch.randn_like(x)

    def cpu_cast(x, weight, eps, *, out, residual, residual_out):
        residual_out.copy_(x + residual)
        out[1].fill_(127)
        return out[0], out[1], residual_out.clone()

    if CPU:
        cast = cpu_cast
    else:
        cast = load(
            ROOT / "kernels/ops/attention/csa/norm_quant_asc.py"
        ).fused_rmsnorm_mxfp8
    launch = Mock(wraps=cast)
    monkeypatch.setattr(module, "_load_norm_cast", lambda: launch)

    def prepare(hidden, batch):
        y, r = norm.forward_npu(hidden, residual)
        torch.testing.assert_close(r, x + residual, atol=0, rtol=0)
        return y

    y = norm.prepare_input(NS(prepare=prepare), x, batch, moe)
    assert moe.experts.pending == (rows, route)
    assert moe.experts._mega_moe_x_in_buffer == rows
    q, sf = launch.call_args.kwargs["out"]
    assert q.data_ptr() == buf.x.data_ptr() and sf.data_ptr() == buf.x_sf.data_ptr()
    assert sf.shape == (rows, 224)
    assert not buf.x_sf[rows:].cpu().any()
    if not CPU:
        ref_q, ref_sf, ref_y = cast(x + residual, norm.weight, norm.variance_epsilon)
        torch.testing.assert_close(y.cpu(), ref_y.cpu())
        torch.testing.assert_close(
            q.view(torch.uint8).cpu(), ref_q.view(torch.uint8).cpu()
        )
        torch.testing.assert_close(sf.cpu(), ref_sf.cpu())

    # Redistributing the rows invalidates the staged tensor, even at equal size.
    moved = NS(prepare=lambda h, b: prepare(h, b).flip(0))
    norm.prepare_input(moved, x, batch, moe)
    assert moe.experts.pending is dg._UNSET_PENDING_ROUTE
    assert moe.experts._mega_moe_x_in_buffer is None
    dg._select_pod_route.return_value = None
    norm.prepare_input(NS(prepare=prepare), x, batch, moe)
    assert launch.call_count == 2
    assert module._pending_moe.get() is None
