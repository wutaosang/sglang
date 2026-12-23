# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.2-Flash MoBA routing helpers and NPU block-sparse attention."""

import pytest
import torch
from sglang.srt.models import kimi_k32_flash_moba
from sglang.srt.models.kimi_k32_flash_moba import (
    MOBA_TOPK,
    build_moba_page_table,
    ensure_moba_route_cache,
    moba_block_sparse_attention,
    moba_kv_cache_pages,
    moba_num_route_blocks,
    moba_request_slices,
    rebuild_moba_route_keys,
    reorder_moba_query,
    select_moba_blocks,
    update_moba_route_cache,
    update_moba_route_cache_graph_safe,
)


def _make_k3_override_fixture(**overrides):
    from types import SimpleNamespace

    hf_config = SimpleNamespace(
        architectures=["KimiK32FlashForCausalLM"],
        text_config=SimpleNamespace(
            moba_config={"block_size": 4, "topk": 512},
            max_position_embeddings=10_485_760,
        ),
    )
    args = SimpleNamespace(
        model_path="/tmp/kimi-k32-flash",
        disable_cuda_graph=False,
        moe_a2a_backend=None,
        shared_experts_tp_size=None,
        ep_size=1,
        tp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        enable_prefill_cp=False,
        enable_layernorm_sp=False,
        enable_shared_experts_attn_tp=False,
        enable_dense_mlp_attn_tp=False,
        shared_experts_dwdp_size=None,
        dense_dwdp_size=None,
        speculative_algorithm=None,
        context_length=4096,
        page_size=None,
        kv_cache_dtype="auto",
        enable_hierarchical_cache=False,
        disaggregation_mode="null",
        enable_unified_memory=False,
        _resolved_overrides=None,
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    return args, hf_config


def test_kimi_k32_model_override_constraints(monkeypatch):
    from sglang.srt.arg_groups.model_overrides.kimi_k32_flash import (
        _kimi_k32_flash_overrides,
    )

    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)
    args, hf = _make_k3_override_fixture()
    result = _kimi_k32_flash_overrides(args, hf)
    assert result["page_size"] == 128
    assert result["decode_state_free_radix_default"] is True
    # Graph disabling is handled by the early cuda-graph hook, not a model
    # declaration (disable_cuda_graph is not model-overridable).
    assert "disable_cuda_graph" not in result

    # Dense mode leaves page size untouched.
    monkeypatch.setenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", "dense")
    args, hf = _make_k3_override_fixture()
    result = _kimi_k32_flash_overrides(args, hf)
    assert "page_size" not in result
    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)

    # A served context inside the window leaves the override unchanged; the
    # cuda-graph hook separately decides whether graph capture is allowed.
    args, hf = _make_k3_override_fixture(context_length=2048)
    result = _kimi_k32_flash_overrides(args, hf)
    assert "page_size" not in result

    # Explicitly forcing sparse mode inside the window still requests the
    # sparse page size; graph disabling is likewise handled by the early hook.
    monkeypatch.setenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", "sparse")
    args, hf = _make_k3_override_fixture(context_length=2048)
    result = _kimi_k32_flash_overrides(args, hf)
    assert result["page_size"] == 128
    assert "disable_cuda_graph" not in result
    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)

    # Sparse mode requires a 128-token page multiple and rejects EAGLE3.
    args, hf = _make_k3_override_fixture(page_size=64)
    with pytest.raises(ValueError, match="multiple of the 128-token"):
        _kimi_k32_flash_overrides(args, hf)

    args, hf = _make_k3_override_fixture(speculative_algorithm="EAGLE3")
    with pytest.raises(ValueError, match="EAGLE3"):
        _kimi_k32_flash_overrides(args, hf)

    # Unsupported CP and non-EP A2A backends fail at config time.
    args, hf = _make_k3_override_fixture(attn_cp_size=2)
    with pytest.raises(ValueError, match="context parallelism"):
        _kimi_k32_flash_overrides(args, hf)

    args, hf = _make_k3_override_fixture(moe_a2a_backend="unsupported")
    with pytest.raises(ValueError, match="expert-parallel all-to-all"):
        _kimi_k32_flash_overrides(args, hf)

    args, hf = _make_k3_override_fixture(
        moe_a2a_backend="deepep", tp_size=2, ep_size=1
    )
    with pytest.raises(ValueError, match="requires --ep-size > 1"):
        _kimi_k32_flash_overrides(args, hf)

    # Sparse MoBA rejects KV caches whose routing keys cannot be maintained.
    args, hf = _make_k3_override_fixture(kv_cache_dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="unquantized KV cache"):
        _kimi_k32_flash_overrides(args, hf)

    args, hf = _make_k3_override_fixture(enable_hierarchical_cache=True)
    with pytest.raises(ValueError, match="hierarchical KV cache"):
        _kimi_k32_flash_overrides(args, hf)

    for mode in ("prefill", "decode"):
        args, hf = _make_k3_override_fixture(disaggregation_mode=mode)
        _kimi_k32_flash_overrides(args, hf)

    args, hf = _make_k3_override_fixture(enable_unified_memory=True)
    with pytest.raises(ValueError, match="unified-memory"):
        _kimi_k32_flash_overrides(args, hf)

    monkeypatch.setenv("SGLANG_USE_HND_KVCACHE", "1")
    args, hf = _make_k3_override_fixture()
    with pytest.raises(ValueError, match="NHD KV layout"):
        _kimi_k32_flash_overrides(args, hf)
    monkeypatch.delenv("SGLANG_USE_HND_KVCACHE", raising=False)

    monkeypatch.setenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", "invalid")
    args, hf = _make_k3_override_fixture()
    with pytest.raises(ValueError, match="auto, dense or sparse"):
        _kimi_k32_flash_overrides(args, hf)
    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)


def test_kimi_k32_chat_encoding_uses_k3_wire():
    from types import SimpleNamespace

    from sglang.srt.entrypoints.openai.chat_encoding import resolve_chat_encoding_spec

    k32 = SimpleNamespace(
        architectures=["KimiK32FlashForConditionalGeneration"],
        model_type="kimi_k32_flash",
    )
    # K3.2 keeps the K3 adapter's media-slot mapping (the startup warmup and
    # multimodal requests depend on it), while the adapter renders K3.2's own
    # reasoning_effort fields instead of thinking_effort.
    assert (
        resolve_chat_encoding_spec(
            hf_config=k32, tokenizer=None, tool_call_parser="kimi_k3"
        )
        == "kimi_k3"
    )
    k3 = SimpleNamespace(
        architectures=["KimiK3ForConditionalGeneration"],
        model_type="kimi_k3",
    )
    assert (
        resolve_chat_encoding_spec(hf_config=k3, tokenizer=None, tool_call_parser=None)
        == "kimi_k3"
    )


def test_kimi_k32_adapter_uses_its_own_reasoning_effort():
    from types import SimpleNamespace

    pytest.importorskip("fastapi")
    from sglang.srt.entrypoints.openai.serving_kimi_k3 import (
        _KIMI_K32_LEVEL_BY_TIER,
        KimiK3ChatEncodingAdapter,
    )

    adapter = object.__new__(KimiK3ChatEncodingAdapter)
    adapter._is_kimi_k32_flash = True
    adapter._level_by_tier = _KIMI_K32_LEVEL_BY_TIER

    def effort_kwargs(effort, value=None):
        kwargs = {}
        adapter._apply_kimi_k32_effort_kwargs(
            kwargs,
            SimpleNamespace(reasoning_effort=effort, reasoning_effort_value=value),
        )
        return kwargs

    assert effort_kwargs("max") == {"reasoning_effort": "max"}
    assert effort_kwargs("medium") == {"reasoning_effort": "medium"}
    assert effort_kwargs("minimal") == {"reasoning_effort": "low"}
    assert effort_kwargs("ultra") == {"reasoning_effort": "max"}
    assert effort_kwargs("max", 37) == {"reasoning_effort_value": 37}
    assert effort_kwargs("none") == {"thinking": False}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "Describe the image."},
            ],
        }
    ]
    _, image_prompts, _ = adapter._prepare_messages(
        messages,
        SimpleNamespace(messages=messages, continue_final_message=False),
    )
    # The K3.2 encoder renders image_url parts through image_prompts, so this is
    # what puts the media_pad token the multimodal processor validates into ids.
    assert image_prompts == ["<|media_pad|>"]


def test_kimi_k32_cuda_graph_hook_disables_sparse_phases(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.arg_groups import cuda_graph_hook
    from sglang.srt.model_executor.cuda_graph_config import Backend

    monkeypatch.setattr(cuda_graph_hook, "parse_connector_type", lambda _path: None)

    def run_hook(args, hf_config):
        monkeypatch.setattr(
            cuda_graph_hook,
            "model_config_of",
            lambda _sa: SimpleNamespace(hf_config=hf_config),
        )
        cuda_graph_hook.apply_kimi_k32_moba_cuda_graph_default(args)
        if not args._resolved_overrides:
            return {}
        return dict(args._resolved_overrides[-1][1])

    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)
    args, hf = _make_k3_override_fixture(context_length=4096)
    declared = run_hook(args, hf)
    # Auto mode past the window still captures decode graphs for the dense
    # in-window branch; the model rejects replay once a request crosses it.
    assert "cuda_graph_backend_decode" not in declared
    assert declared["cuda_graph_backend_prefill"] == Backend.DISABLED

    # Below the window with auto mode, dense attention is graph-safe.
    args, hf = _make_k3_override_fixture(context_length=2048)
    assert run_hook(args, hf) == {}

    # Dense mode keeps graph capture even for a long served context.
    monkeypatch.setenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", "dense")
    args, hf = _make_k3_override_fixture(context_length=4096)
    assert run_hook(args, hf) == {}
    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)

    # Forced sparse inside the window must not capture the dense fallback.
    monkeypatch.setenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", "sparse")
    args, hf = _make_k3_override_fixture(context_length=2048)
    declared = run_hook(args, hf)
    assert declared["cuda_graph_backend_decode"] == Backend.DISABLED
    assert declared["cuda_graph_backend_prefill"] == Backend.DISABLED
    monkeypatch.delenv("SGLANG_KIMI_K32_FLASH_MOBA_SPARSE", raising=False)


def test_reorder_moba_query_head_layout():
    torch.manual_seed(0)
    num_heads, num_tokens = 4, 3
    main = torch.randn(num_tokens, num_heads, 192)
    tail = torch.randn(num_tokens, num_heads, 64)
    checkpoint_rows = torch.cat([main.flatten(1), tail.flatten(1)], dim=-1)
    reordered = reorder_moba_query(checkpoint_rows, num_heads)
    expected = torch.cat([main, tail], dim=-1)
    torch.testing.assert_close(reordered, expected)
    # A TP shard takes complete heads after the reorder.
    torch.testing.assert_close(reordered[:, 2:4], expected[:, 2:4])


def test_shared_kv_pool_eligibility(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.mem_cache import kimi_k32_kv_pool

    monkeypatch.setattr(kimi_k32_kv_pool, "is_npu", lambda: True)
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_memory",
        lambda: SimpleNamespace(enable_hierarchical_cache=False),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="null"),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "envs",
        SimpleNamespace(SGLANG_USE_HND_KVCACHE=SimpleNamespace(get=lambda: False)),
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["KimiK32FlashForConditionalGeneration"]
        ),
        num_key_value_heads=1,
    )
    kwargs = dict(
        model_config=model_config,
        kv_cache_dtype=torch.bfloat16,
        is_draft_worker=False,
        modelslim_cache_layout=None,
        kv_shard_rank=None,
    )
    assert kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)
    assert kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"kv_cache_dtype": torch.float16})
    )
    # Quantized KV keeps the standard pool.
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"kv_cache_dtype": torch.float8_e4m3fn})
    )
    # More than one KV head cannot share one K=V tensor.
    multi_head = SimpleNamespace(
        hf_config=model_config.hf_config, num_key_value_heads=2
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"model_config": multi_head})
    )
    # Other model families keep their regular pool.
    other_model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["OtherForCausalLM"]),
        num_key_value_heads=1,
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"model_config": other_model})
    )
    # The remaining exclusions fall back to the regular K/V pool.
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"is_draft_worker": True})
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"modelslim_cache_layout": object()})
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(
        **(kwargs | {"kv_shard_rank": 0})
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_memory",
        lambda: SimpleNamespace(enable_hierarchical_cache=True),
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_memory",
        lambda: SimpleNamespace(enable_hierarchical_cache=False),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="decode"),
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_disagg",
        lambda: SimpleNamespace(disaggregation_mode="null"),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="EAGLE3"),
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="NONE"),
    )
    assert kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    monkeypatch.setattr(
        kimi_k32_kv_pool,
        "envs",
        SimpleNamespace(SGLANG_USE_HND_KVCACHE=SimpleNamespace(get=lambda: True)),
    )
    assert not kimi_k32_kv_pool.use_kimi_k32_shared_kv_pool(**kwargs)


def test_shared_kv_pool_capacity_counts_one_copy():
    from sglang.srt.mem_cache.kimi_k32_kv_pool import (
        kimi_k32_shared_kv_bytes_per_token,
    )

    bytes_per_token = kimi_k32_shared_kv_bytes_per_token(
        num_kv_heads=1,
        head_dim=256,
        num_layers=8,
        element_size=2,
    )
    # 8 full-attention layers x 1 KV head x 256 dim x BF16, one K=V copy.
    assert bytes_per_token == 4096
    assert bytes_per_token * 10_485_760 == 42_949_672_960
    # The old separate K/V pool would reserve twice this amount.
    assert bytes_per_token * 2 == 8192


def test_pp_proxy_residual_bank_for_k32(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner_components import misc_utils

    monkeypatch.setattr(
        misc_utils,
        "get_parallel",
        lambda: SimpleNamespace(pp_size=2, pp_rank=1),
    )
    text_config = SimpleNamespace(attn_res_block_size=8)
    hf_config = SimpleNamespace(
        architectures=["KimiK32FlashForConditionalGeneration"],
        hf_text_config=text_config,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
    )
    # Layer 40 is the first layer of residual block 5.
    assert (
        misc_utils.resolve_pp_proxy_residual_num_blocks(
            model_config=model_config, start_layer=40
        )
        == 5
    )


def test_kimi_k32_text_config_moba_defaults_and_validation():
    from sglang.srt.configs.kimi_k32_flash import KimiK32FlashTextConfig

    linear_attn_config = {
        "kda_layers": [2],
        "full_attn_layers": [1],
        "num_heads": 64,
        "head_dim": 64,
        "head_v_dim": 128,
        "short_conv_kernel_size": 4,
    }
    config = KimiK32FlashTextConfig(
        num_hidden_layers=2,
        num_attention_heads=32,
        hidden_size=4352,
        linear_attn_config=linear_attn_config,
        moba_config={"block_size": 4, "topk": 512},
    )
    assert config.head_dim == 256
    assert config.num_key_value_heads == 1
    assert config.full_attention_layer_ids == [0]
    assert config.linear_layer_ids == [1]
    assert config.moba_history_blocks == 511
    assert config.moba_window_tokens == 2048

    # Full-attention layers without routing parameters fail at config load.
    with pytest.raises(ValueError, match="no usable MoBA config"):
        KimiK32FlashTextConfig(
            num_hidden_layers=2,
            linear_attn_config=linear_attn_config,
            moba_config={},
        )


def test_kimi_linear_state_shape_v_first():
    from sglang.srt.configs.mamba_utils import KimiLinearStateShape

    shape = KimiLinearStateShape.create(
        tp_world_size=16,
        num_heads=64,
        head_dim=64,
        head_v_dim=128,
    )
    # The KDA kernel's state_v_first / [N,H,V,K] layout.
    assert shape.temporal == (4, 128, 64)
    assert shape.conv == [(3, 1024)]


def test_build_moba_page_table_splits_larger_sglang_pages():
    # SGLang pages are 256 tokens here.  Positions 0/128 are the two halves of
    # physical SGLang page 3; positions 256/384 are the halves of page 7.
    # The CANN kernel always uses 128-token physical pages, so those two
    # SGLang pages become kernel page ids 6, 7 and 14, 15.
    req_to_token = torch.zeros(1, 512, dtype=torch.int32)
    req_to_token[0, :256] = torch.arange(256, dtype=torch.int32) + 3 * 256
    req_to_token[0, 256:] = torch.arange(256, dtype=torch.int32) + 7 * 256
    pages = build_moba_page_table(
        req_to_token,
        torch.tensor([0], dtype=torch.int32),
        max_seq_len=400,
    )
    assert pages.tolist() == [[6, 7, 14, 15]]


def test_moba_request_slices_skips_dummy_and_padded_rows():
    # Two active requests: each row of the extend batch belongs to its request
    # and the returned slice carries that request's full KV length.
    assert moba_request_slices(
        [5, 3], [5, 3], num_real=8
    ) == [(0, 0, 5, 5), (1, 5, 8, 3)]

    # A DP batch can append zero-length dummy requests; they must not consume
    # active rows or produce a GBSA sequence.
    assert moba_request_slices(
        [5, 0], [5, 1], num_real=5
    ) == [(0, 0, 5, 5)]
    assert moba_request_slices(
        [5, 0, 3], [5, 0, 3], num_real=8
    ) == [(0, 0, 5, 5), (2, 5, 8, 3)]

    # Rows beyond the real-token prefix belong to padding and are not passed
    # to GBSA, even if metadata still reports them.
    assert moba_request_slices(
        [5, 3], [5, 3], num_real=6
    ) == [(0, 0, 5, 5), (1, 5, 6, 3)]

    # A batch with no real rows yields no GBSA sequences.
    assert moba_request_slices([5, 3], [5, 3], num_real=0) == []


def test_moba_kv_views_accept_fia_and_stacked_layouts():
    page_size, dim, pages = 128, 256, 3
    kv_heads = 1
    slots = pages * page_size
    flat = torch.arange(slots * kv_heads * dim, dtype=torch.float32).view(
        slots, kv_heads, dim
    )
    stacked = flat.view(pages, page_size, kv_heads, dim)

    # FIA exposes [slots, H, D]; the non-FIA NPU pool exposes
    # [pages, page_size, H, D].  Both must produce the same kernel view.
    from_fia = moba_kv_cache_pages(
        flat, page_size=page_size, num_kv_heads=kv_heads, head_dim=dim
    )
    from_stacked = moba_kv_cache_pages(
        stacked, page_size=page_size, num_kv_heads=kv_heads, head_dim=dim
    )
    assert from_fia.shape == (pages, page_size, kv_heads, dim)
    assert torch.equal(from_fia, from_stacked)

    expected_blocks = slots // 4
    for k_buffer in (flat, stacked):
        assert (
            moba_num_route_blocks(
                k_buffer, num_kv_heads=kv_heads, head_dim=dim, block_size=4
            )
            == expected_blocks
        )

    with pytest.raises(ValueError, match="multiple of 128"):
        moba_kv_cache_pages(
            flat, page_size=64, num_kv_heads=kv_heads, head_dim=dim
        )
    with pytest.raises(ValueError, match="partial SGLang page"):
        moba_kv_cache_pages(
            flat[:-1], page_size=page_size, num_kv_heads=kv_heads, head_dim=dim
        )
    with pytest.raises(ValueError, match="element count is not a multiple"):
        moba_num_route_blocks(
            torch.zeros(3), num_kv_heads=kv_heads, head_dim=dim, block_size=4
        )


def test_update_moba_route_cache():
    block_size, dim, blocks = 4, 8, 16
    slots = blocks * block_size
    positions = torch.arange(slots)
    out_cache_loc = torch.arange(slots)
    expected = (
        torch.arange(slots * dim, dtype=torch.float32)
        .view(blocks, block_size, dim)
        .mean(dim=1)
    )
    # Real pools expose the shared KV head as a middle axis; the model
    # flattens that axis before calling the helper.
    for k_buffer in (
        torch.arange(slots * dim, dtype=torch.float32).view(slots, dim),
        torch.arange(slots * dim, dtype=torch.float32).view(slots, 1, dim),
    ):
        route_cache = torch.zeros(blocks, dim)
        update_moba_route_cache(
            k_buffer,
            route_cache,
            positions,
            out_cache_loc,
            block_size=block_size,
        )
        torch.testing.assert_close(route_cache, expected)


def test_ensure_moba_route_cache_preserves_rows_on_growth_and_dtype_change():
    head_dim = 8
    small_k = torch.zeros(16, 1, head_dim, dtype=torch.bfloat16)
    cache = ensure_moba_route_cache(
        None,
        small_k,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=4,
    )
    # route_blocks + 1: the trailing row is the graph-safe update scratch.
    assert cache.shape == (5, head_dim)
    cache.copy_(torch.arange(5 * head_dim).view(5, head_dim))

    larger_k = torch.zeros(32, 1, head_dim, dtype=torch.bfloat16)
    grown = ensure_moba_route_cache(
        cache,
        larger_k,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=4,
    )
    assert grown.shape == (9, head_dim)
    torch.testing.assert_close(grown[:5], cache)
    # A cache already covering the buffer is reused without clearing entries.
    reused = ensure_moba_route_cache(
        grown,
        larger_k,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=4,
    )
    assert reused is grown

    # A dtype change reallocates and converts the existing block keys.
    fp16_k = torch.zeros(16, 1, head_dim, dtype=torch.float16)
    cast = ensure_moba_route_cache(
        grown,
        fp16_k,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=4,
    )
    assert cast.shape == (5, head_dim)
    assert cast.dtype == torch.float16
    torch.testing.assert_close(cast, grown[:5].to(torch.float16))


def test_ensure_moba_route_cache_reserves_graph_scratch_rows():
    head_dim = 8
    block_size = 4
    k_buffer = torch.zeros(16, 1, head_dim)
    cache = ensure_moba_route_cache(
        None,
        k_buffer,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=block_size,
        scratch_rows=6,
    )
    assert cache.shape == (4 + 6, head_dim)
    cache.copy_(torch.arange(cache.numel()).view(cache.shape))

    # A later call with the default scratch request reuses the larger cache
    # instead of shrinking it; a larger scratch request grows while preserving
    # every existing routing-key row.
    assert (
        ensure_moba_route_cache(
            cache,
            k_buffer,
            num_kv_heads=1,
            head_dim=head_dim,
            block_size=block_size,
        )
        is cache
    )
    grown = ensure_moba_route_cache(
        cache,
        k_buffer,
        num_kv_heads=1,
        head_dim=head_dim,
        block_size=block_size,
        scratch_rows=12,
    )
    assert grown.shape == (4 + 12, head_dim)
    torch.testing.assert_close(grown[: cache.shape[0]], cache)


def test_update_moba_route_cache_ignores_padded_tail_rows():
    block_size, dim = 4, 8
    blocks = 4
    slots = blocks * block_size
    k_buffer = torch.randn(slots, dim)
    route_cache = torch.zeros(blocks, dim)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    out_cache_loc = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    # Only the first three rows are real; row 3 is a zero-padded tail row
    # that must not overwrite route block 0.
    update_moba_route_cache(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        block_size=block_size,
        num_tokens=3,
    )
    assert torch.equal(route_cache, torch.zeros(blocks, dim))
    # Once row 3 is included, block 0 is complete and is written.
    update_moba_route_cache(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        block_size=block_size,
        num_tokens=4,
    )
    torch.testing.assert_close(route_cache[0], k_buffer[:4].mean(dim=0))
    assert torch.equal(route_cache[1:], torch.zeros(blocks - 1, dim))


def test_update_moba_route_cache_rejects_misaligned_block_end():
    with pytest.raises(RuntimeError, match="block-aligned KV pages"):
        update_moba_route_cache(
            torch.randn(8, 4),
            torch.zeros(2, 4),
            torch.tensor([3]),
            torch.tensor([2]),
            block_size=4,
        )


def test_update_moba_route_cache_only_complete_blocks():
    block_size, dim = 4, 8
    page_base = 128
    # Tokens 5..10 of a page: only block ending at position 7 is complete.
    positions = torch.arange(5, 11)
    out_cache_loc = torch.arange(page_base + 5, page_base + 11)
    k_buffer = torch.randn(page_base + 16, dim)
    route_cache = torch.zeros((page_base + 16) // block_size, dim)

    update_moba_route_cache(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        block_size=block_size,
    )

    block = (page_base + 7) // block_size
    expected = k_buffer[page_base + 4 : page_base + 8].mean(dim=0)
    torch.testing.assert_close(route_cache[block], expected)
    # The incomplete blocks (positions 5..6 and 8..10) must not be written.
    for block_id in range(route_cache.shape[0]):
        if block_id != block:
            assert torch.equal(route_cache[block_id], torch.zeros(dim))


def test_update_moba_route_cache_graph_safe_matches_eager_and_ignores_padding():
    block_size, dim, blocks = 4, 8, 8
    slots = blocks * block_size
    positions = torch.tensor([3, 11, 2, 0, 0])
    out_cache_loc = torch.tensor([3, 11, 2, 0, 0])
    seq_lens = torch.tensor([4, 12, 3, 0, 0])
    for k_buffer in (
        torch.randn(slots, 1, dim),
        torch.randn(slots, dim),
    ):
        eager = torch.zeros(blocks, dim)
        update_moba_route_cache(
            k_buffer,
            eager,
            positions[:3],
            out_cache_loc[:3],
            block_size=block_size,
        )
        route_cache = torch.zeros(blocks + 1, dim)
        update_moba_route_cache_graph_safe(
            k_buffer,
            route_cache,
            positions,
            out_cache_loc,
            seq_lens,
            block_size=block_size,
        )
        torch.testing.assert_close(route_cache[:blocks], eager)
        # The trailing scratch row is not a routing block and stays untouched;
        # padded rows never overwrite real block 0.
        assert torch.equal(route_cache[blocks], torch.zeros(dim))
        assert torch.equal(route_cache[2], eager[2])

    # Even when block 0 is a real target, zero-length padded rows target the
    # scratch row instead of racing block 0.
    route_cache = torch.full((blocks + 1, dim), 7.0)
    update_moba_route_cache_graph_safe(
        torch.randn(slots, dim),
        route_cache,
        torch.tensor([0, 0, 0]),
        torch.tensor([0, 0, 0]),
        torch.tensor([0, 0, 0]),
        block_size=block_size,
    )
    assert torch.equal(route_cache, torch.full((blocks + 1, dim), 7.0))


def test_update_moba_route_cache_graph_safe_with_per_row_scratch_rows():
    block_size, dim, blocks = 4, 8, 8
    slots = blocks * block_size
    k_buffer = torch.randn(slots, dim)
    positions = torch.tensor([3, 11, 2, 0, 0])
    out_cache_loc = torch.tensor([3, 11, 2, 0, 0])
    seq_lens = torch.tensor([4, 12, 3, 0, 0])

    eager = torch.zeros(blocks, dim)
    update_moba_route_cache(
        k_buffer,
        eager,
        positions[:3],
        out_cache_loc[:3],
        block_size=block_size,
    )
    # One scratch row per padded/partial row: every graph-safe write target is
    # unique, without touching any routing-block row it does not own.
    route_cache = torch.zeros(blocks + 5, dim)
    route_cache[blocks:] = 7.0
    update_moba_route_cache_graph_safe(
        k_buffer,
        route_cache,
        positions,
        out_cache_loc,
        seq_lens,
        block_size=block_size,
    )
    torch.testing.assert_close(route_cache[:blocks], eager)
    assert torch.equal(route_cache[blocks:], torch.full((5, dim), 7.0))


def test_update_moba_route_cache_reuses_restored_prefix_blocks():
    block_size, dim, blocks = 4, 8, 8
    slots = blocks * block_size
    k_buffer = torch.randn(slots, dim)
    route_cache = torch.zeros(blocks, dim)
    positions = torch.arange(slots)

    # First request writes all blocks of its prefix.
    update_moba_route_cache(
        k_buffer,
        route_cache,
        positions,
        torch.arange(slots),
        block_size=block_size,
    )
    prefix_expected = (
        k_buffer[: 2 * block_size]
        .view(2, block_size, dim)
        .mean(dim=1)
    )

    # A second request reuses the same physical prefix slots and only computes
    # the next block.  The restored routing keys must remain in place; the new
    # block's key is the only one refreshed.
    update_moba_route_cache(
        k_buffer,
        route_cache,
        positions[2 * block_size : 3 * block_size],
        torch.arange(2 * block_size, 3 * block_size),
        block_size=block_size,
    )
    torch.testing.assert_close(route_cache[:2], prefix_expected)
    torch.testing.assert_close(
        route_cache[2], k_buffer[2 * block_size : 3 * block_size].mean(dim=0)
    )


def test_rebuild_moba_route_keys_for_received_pages():
    k_buffer = torch.arange(32 * 8, dtype=torch.float32).view(2, 16, 1, 8)
    k_buffer = k_buffer.to(torch.bfloat16)
    route_cache = torch.full((9, 8), -1, dtype=k_buffer.dtype)
    route_ids = torch.tensor([6, 1, 3], dtype=torch.int32)

    rebuild_moba_route_keys(k_buffer, route_cache, route_ids)

    blocks = k_buffer.reshape(8, 4, 8)
    expected = blocks[route_ids.long()].float().mean(dim=1).to(k_buffer.dtype)
    torch.testing.assert_close(route_cache[route_ids.long()], expected)
    torch.testing.assert_close(route_cache[2], torch.full_like(route_cache[2], -1))

    # Reuse a receiving slot: any previously cached key must be overwritten.
    blocks[6].fill_(2)
    rebuild_moba_route_keys(k_buffer, route_cache, route_ids[:1])
    torch.testing.assert_close(route_cache[6], torch.full_like(route_cache[6], 2))


def test_select_moba_blocks_shares_routing_across_heads():
    block_size, dim, blocks = 4, 4, 16
    route_cache = torch.zeros(blocks, dim)
    # Only three earlier blocks have a non-zero routing key.
    for block_id in (0, 5, 11):
        route_cache[block_id, 0] = 1.0
    q_pooled = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
    # Position 51 is in block 12; position 3 is in block 0.
    positions = torch.tensor([51, 3])
    route_ids = torch.arange(blocks, dtype=torch.int32)

    ids = select_moba_blocks(
        q_pooled,
        positions,
        route_ids,
        route_cache,
        block_size=block_size,
        topk=4,
    )

    assert ids.shape == (2, 4)
    assert ids[0, 0].item() == 12
    assert set(ids[0, 1:].tolist()) == {0, 5, 11}
    assert ids[1, 0].item() == 0
    assert ids[1, 1:].tolist() == [-1, -1, -1]


def test_select_moba_blocks_returns_logical_ids_for_physical_route_keys():
    block_size, dim, blocks = 4, 4, 8
    route_cache = torch.zeros(blocks, dim)
    # Physical blocks 7, 2 and 5 are the only ones with routing keys.
    for physical_block in (7, 2, 5):
        route_cache[physical_block, 0] = 1.0
    # Logical history blocks 0, 1, 2 live at physical blocks 7, 2, 5.
    route_ids = torch.tensor([7, 2, 5, 1, 0, 3, 4], dtype=torch.int32)
    q_pooled = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    positions = torch.tensor([28])  # logical block 7
    ids = select_moba_blocks(
        q_pooled,
        positions,
        route_ids,
        route_cache,
        block_size=block_size,
        topk=4,
    )
    assert ids[0, 0].item() == 7
    # The kernel consumes logical block ids (column positions), even though
    # the routing keys were gathered through physical block ids.
    assert set(ids[0, 1:].tolist()) == {0, 1, 2}


def test_select_moba_blocks_chunked_matches_gathered(monkeypatch):
    torch.manual_seed(0)
    block_size, dim, blocks = 4, 8, 32
    route_cache = torch.randn(blocks, dim, dtype=torch.float32)
    route_ids = torch.arange(blocks, dtype=torch.int32)
    q_pooled = torch.randn(6, dim, dtype=torch.float32)
    positions = torch.tensor([31, 19, 27, 7, 35, 15], dtype=torch.long)

    monkeypatch.setattr(kimi_k32_flash_moba, "_ROUTE_GATHER_BLOCKS", blocks)
    gathered = select_moba_blocks(
        q_pooled,
        positions,
        route_ids,
        route_cache,
        block_size=block_size,
        topk=5,
    )

    monkeypatch.setattr(kimi_k32_flash_moba, "_ROUTE_GATHER_BLOCKS", 4)
    monkeypatch.setattr(kimi_k32_flash_moba, "_ROUTE_CHUNK_BLOCKS", 4)
    chunked = select_moba_blocks(
        q_pooled,
        positions,
        route_ids,
        route_cache,
        block_size=block_size,
        topk=5,
    )

    # The two paths must agree on the selected block set for each query.  The
    # current block is always column 0; the remaining columns are earlier
    # blocks, with -1 padding when the history is shorter than topk.
    for row in range(q_pooled.shape[0]):
        assert chunked[row, 0].item() == positions[row].item() // block_size
        assert gathered[row, 0].item() == chunked[row, 0].item()
        assert set(chunked[row, 1:].tolist()) == set(gathered[row, 1:].tolist())


@pytest.mark.parametrize(
    ("layout", "page_size"),
    [("fia", 128), ("stacked", 128), ("fia", 256), ("stacked", 256)],
)
def test_moba_gbsa_wrapper_layouts(monkeypatch, layout, page_size):
    import sys
    import types

    captured = {}

    fake_attention = types.ModuleType("sgl_kernel_npu.operators.attention")

    def fake_sort(indices):
        captured["block_ids"] = indices.clone()
        sorted_ids = torch.full_like(indices, 16777215)
        counts = torch.zeros(indices.shape[0], dtype=torch.int32)
        for row in range(indices.shape[0]):
            valid = indices[row][indices[row] >= 0]
            valid_sorted, _ = torch.sort(valid)
            counts[row] = valid.numel()
            sorted_ids[row, : counts[row]] = valid_sorted
        return sorted_ids.unsqueeze(0), counts.unsqueeze(0)

    def fake_metadata(*args, **kwargs):
        captured["metadata"] = (args, kwargs)
        return torch.zeros(8, dtype=torch.int32)

    def fake_gbsa(q, k, v, ids, counts, block_shape, **kwargs):
        captured["q"] = q
        captured["k"] = k
        captured["v"] = v
        captured["ids"] = ids
        captured["counts"] = counts
        captured["block_shape"] = block_shape
        captured["kwargs"] = kwargs
        return torch.zeros_like(q), torch.zeros(
            q.shape[0], q.shape[1], dtype=torch.float32
        )

    fake_attention.qsa_sort_count_groups = fake_sort
    fake_attention.generic_block_sparse_attention_metadata = fake_metadata
    fake_attention.generic_block_sparse_attention = fake_gbsa

    pkg = types.ModuleType("sgl_kernel_npu")
    ops = types.ModuleType("sgl_kernel_npu.operators")
    ops.attention = fake_attention
    pkg.operators = ops
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu", pkg)
    monkeypatch.setitem(sys.modules, "sgl_kernel_npu.operators", ops)
    monkeypatch.setitem(
        sys.modules, "sgl_kernel_npu.operators.attention", fake_attention
    )

    num_sglang_pages, num_heads, head_dim = 2, 2, 32
    kernel_pages = num_sglang_pages * page_size // 128
    rows = 8
    q = torch.randn(rows, num_heads, head_dim, dtype=torch.bfloat16)
    flat_k = torch.randn(
        num_sglang_pages * page_size, 1, head_dim, dtype=torch.bfloat16
    )
    k_buffer = flat_k if layout == "fia" else flat_k.view(
        num_sglang_pages, page_size, 1, head_dim
    )
    block_ids = torch.full((rows, MOBA_TOPK), -1, dtype=torch.int32)
    for row in range(rows):
        block_ids[row, 0] = row // 4
    pages = torch.arange(kernel_pages, dtype=torch.int32).unsqueeze(0)
    cu_q = torch.tensor([0, rows], dtype=torch.int64)
    seq_lens = torch.tensor([rows], dtype=torch.int32)

    out = moba_block_sparse_attention(
        q,
        k_buffer,
        pages,
        cu_q,
        seq_lens,
        block_ids,
        num_kv_heads=1,
        page_size=page_size,
        block_size=4,
        max_seqlen_q=rows,
        softmax_scale=head_dim**-0.5,
    )

    assert out.shape == q.shape
    assert captured["k"].shape == (kernel_pages, 128, 1, head_dim)
    assert torch.equal(captured["k"].reshape(-1), flat_k.reshape(-1))
    assert captured["q"] is q
    assert captured["q"].is_contiguous()
    assert captured["k"].is_contiguous()
    # K is also V for the K3.2 full-attention layers; the wrapper passes the
    # same paged KV view to both operands.
    assert captured["v"] is captured["k"]
    assert captured["ids"].shape == (1, rows, MOBA_TOPK)
    assert captured["ids"].dtype == torch.int32
    # Unlike the fake sorter's input, the IDs handed to metadata/GBSA must be
    # ascending per row, with valid prefixes and 16777215 padding.
    orig_ids = captured["block_ids"]
    expected_counts = (orig_ids >= 0).sum(dim=1).to(torch.int32)
    assert torch.equal(captured["counts"][0], expected_counts)
    for row in range(rows):
        count = int(expected_counts[row])
        valid_sorted = torch.sort(orig_ids[row][orig_ids[row] >= 0]).values
        assert torch.equal(captured["ids"][0, row, :count], valid_sorted)
        assert bool((captured["ids"][0, row, count:] == 16777215).all())
    assert captured["block_shape"] == [1, 4]
    assert captured["kwargs"]["layout_q"] == "TND"
    assert captured["kwargs"]["layout_kv"] == "PA_BBND"
    assert captured["kwargs"]["layout_sparse_pattern"] == 4
    assert captured["kwargs"]["mask_mode"] == 1
    assert captured["kwargs"]["residual_block_mode"] == 0
    assert captured["kwargs"]["softmax_precision"] == 0
    assert captured["kwargs"]["block_table"] is pages
    assert captured["metadata"][1]["layout_q"] == "TND"
    assert captured["metadata"][1]["layout_kv"] == "PA_BBND"
    assert captured["metadata"][1]["residual_block_mode"] == 0

    with pytest.raises(ValueError, match="dtypes to match"):
        moba_block_sparse_attention(
            q,
            k_buffer.float(),
            pages,
            cu_q,
            seq_lens,
            block_ids,
            num_kv_heads=1,
            page_size=page_size,
            block_size=4,
            max_seqlen_q=rows,
            softmax_scale=head_dim**-0.5,
        )


def test_moba_gbsa_wrapper_rejects_non_128_page_multiple():
    q = torch.randn(1, 2, 32, dtype=torch.bfloat16)
    k = torch.randn(128, 1, 32, dtype=torch.bfloat16)
    block_ids = torch.zeros(1, MOBA_TOPK, dtype=torch.int32)
    pages = torch.zeros(1, 1, dtype=torch.int32)
    cu_q = torch.tensor([0, 1], dtype=torch.int64)
    seq_lens = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple of 128"):
        moba_block_sparse_attention(
            q,
            k,
            pages,
            cu_q,
            seq_lens,
            block_ids,
            num_kv_heads=1,
            page_size=64,
            block_size=4,
            max_seqlen_q=1,
            softmax_scale=32**-0.5,
        )


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU and sgl_kernel_npu",
)
def test_shared_kv_npu_pool_aliases_value_to_key():
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        SharedKVNPUMHATokenToKVPool,
    )

    pool = SharedKVNPUMHATokenToKVPool(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=256,
        layer_num=1,
        device="npu",
        enable_memory_saver=False,
        v_head_dim=256,
    )
    assert pool.get_key_buffer(0).data_ptr() == pool.get_value_buffer(0).data_ptr()
    k_bytes, v_bytes = pool.get_kv_size_bytes()
    assert k_bytes > 0
    assert v_bytes == 0


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU and sgl_kernel_npu",
)
def test_shared_kv_npu_pool_fia_views_alias_key(monkeypatch):
    monkeypatch.setenv("ASCEND_USE_FIA", "1")
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        SharedKVNPUMHATokenToKVPool,
    )

    pool = SharedKVNPUMHATokenToKVPool(
        size=256,
        page_size=128,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=256,
        layer_num=2,
        device="npu",
        enable_memory_saver=False,
        v_head_dim=256,
    )
    assert isinstance(pool.k_buffer, list)
    assert pool.v_buffer is pool.k_buffer
    for k_layer, v_layer in zip(pool.k_buffer, pool.v_buffer):
        assert k_layer.data_ptr() == v_layer.data_ptr()
        assert tuple(k_layer.shape) == (384, 1, 1, 256)
    k_bytes, v_bytes = pool.get_kv_size_bytes()
    # (size // page_size + 1) pages per layer, one shared K=V copy.
    assert k_bytes == 2 * 384 * 256 * 2
    assert v_bytes == 0


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU and sgl_kernel_npu",
)
def test_moba_block_sparse_attention_matches_dense():
    pytest.importorskip("sgl_kernel_npu")
    torch.npu.manual_seed(0)
    device = "npu"
    page_size, block_size, num_pages = 128, 4, 2
    num_heads, head_dim = 2, 32
    num_rows, seq_len = 8, 8
    q = torch.randn(num_rows, num_heads, head_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(
        num_pages * page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    )

    block_ids = torch.full((num_rows, MOBA_TOPK), -1, dtype=torch.int32, device=device)
    for row in range(num_rows):
        cur_block = row // block_size
        block_ids[row, 0] = cur_block
        for block in range(cur_block):
            block_ids[row, 1 + block] = block

    pages = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, num_rows], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    out = moba_block_sparse_attention(
        q,
        k,
        pages,
        cu_q,
        seq_lens,
        block_ids,
        num_kv_heads=1,
        page_size=page_size,
        block_size=block_size,
        max_seqlen_q=num_rows,
        softmax_scale=head_dim**-0.5,
    )

    # Dense causal attention with one shared KV head is the reference here.
    k_rows = k[:seq_len].squeeze(1).float()
    q_rows = q.float()
    scores = q_rows @ k_rows.t() * (head_dim**-0.5)
    future = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )
    scores.masked_fill_(future[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    # [rows, heads, seq] @ [seq, dim] -> [rows, heads, dim].
    expected = torch.einsum("ths,sd->thd", probs, k_rows)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
