"""Unit tests for the fused KDA verify megakernel facade.

Runs without the CANN/torch_npu toolchain: everything that would touch the
device is guarded, so the contract logic is covered on a plain CPU/CI box.
"""
from __future__ import annotations

import pytest
import torch

from sglang.kernels.kda_kernels.ascend import mega_kda


class _FakeConv(torch.nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(channels, width))


class _FakeLinear(torch.nn.Module):
    def __init__(self, out_features: int, in_features: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(out_features, in_features))


class _FakeNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = 1e-5


class _FakeAttn:
    def __init__(self, layer_id: int, num_heads: int, head_dim: int):
        self.layer_id = layer_id
        self.num_q_heads = num_heads
        self.num_k_heads = num_heads
        self.num_v_heads = num_heads
        self.head_k_dim = head_dim
        self.head_v_dim = head_dim
        self.conv_weights = torch.zeros(3 * num_heads * head_dim, 4)
        self.lower_bound = -5.0
        self.A_log = torch.zeros(num_heads)
        self.dt_bias = torch.zeros(num_heads, head_dim)


class _FakeLayer:
    """Minimal stand-in for Glm5NextLinearAttention."""

    def __init__(self, hidden_size=7168, num_heads=12, head_dim=128, *, fused=False):
        self.hidden_size = hidden_size
        self.local_num_heads = num_heads
        self.head_dim = head_dim
        self.conv_size = 4
        self.prefix = "model.layers.0.self_attn"
        self.attn = _FakeAttn(0, num_heads, head_dim)
        p = num_heads * head_dim
        self.do_fuse_qkvbfg = fused
        self.fuse_bfg = fused
        if fused:
            self.fused_qkvbfg_a_proj = _FakeLinear(3 * p + num_heads + 2 * head_dim, hidden_size)
            self.fused_bfg_a_proj = _FakeLinear(num_heads + 2 * head_dim, hidden_size)
            self.fused_fg_b_proj = _FakeLinear(2 * p, head_dim)
        else:
            self.qkv_proj = _FakeLinear(3 * p, hidden_size)
            self.f_a_proj = _FakeLinear(head_dim, hidden_size)
            self.f_b_proj = _FakeLinear(p, head_dim)
            self.b_proj = _FakeLinear(num_heads, hidden_size)
            self.g_a_proj = _FakeLinear(head_dim, hidden_size)
            self.g_b_proj = _FakeLinear(p, head_dim)
        self.o_proj = _FakeLinear(hidden_size, p)
        self.o_norm = _FakeNorm(head_dim)


@pytest.mark.parametrize("seq_len", mega_kda.SUPPORTED_SEQ_LENS)
def test_supported_seq_lens_cover_glm5_mtp(seq_len):
    # GLM-5 MTP cookbook: num-steps 3/5 -> draft tokens 4/6; 8 is DSpark.
    assert seq_len in (4, 6, 8)


def test_build_verify_indices_expands_per_token():
    rows_in = torch.tensor([0, 3, 7], dtype=torch.int32)
    out = mega_kda.build_verify_indices(rows_in, batch_size=3, seq_len=4)
    assert out.tolist() == [0, 1, 2, 3, 12, 13, 14, 15, 28, 29, 30, 31]


@pytest.mark.parametrize("seq_len", (4, 6, 8))
def test_build_verify_indices_shapes(seq_len):
    rows_in = torch.arange(5, dtype=torch.int32)
    out = mega_kda.build_verify_indices(rows_in, batch_size=5, seq_len=seq_len)
    assert out.numel() == 5 * seq_len
    assert out[0].item() == 0
    assert out[-1].item() == 4 * seq_len + seq_len - 1


def test_covered_rejects_unsupported_hidden():
    layer = _FakeLayer(hidden_size=4096)
    x = torch.zeros(8, 4096, dtype=torch.bfloat16)
    assert mega_kda.covered(layer, x, 8) is False


@pytest.mark.parametrize("seq_len", (4, 6, 8))
def test_covered_accepts_supported_widths(seq_len):
    layer = _FakeLayer()
    x = torch.zeros(2 * seq_len, 7168, dtype=torch.bfloat16)
    assert mega_kda.covered(layer, x, seq_len) is True


def test_covered_rejects_odd_width():
    layer = _FakeLayer()
    x = torch.zeros(6, 7168, dtype=torch.bfloat16)
    # 6 rows is not a multiple of 8, so it cannot map onto [B, S, H].
    assert mega_kda.covered(layer, x, 8) is False


def test_covered_rejects_non_bf16():
    layer = _FakeLayer()
    x = torch.zeros(8, 7168, dtype=torch.float16)
    assert mega_kda.covered(layer, x, 8) is False


def test_covered_rejects_wrong_conv_width():
    layer = _FakeLayer()
    layer.conv_size = 3
    x = torch.zeros(8, 7168, dtype=torch.bfloat16)
    assert mega_kda.covered(layer, x, 8) is False


def test_covered_rejects_missing_lower_bound():
    layer = _FakeLayer()
    layer.attn.lower_bound = None
    x = torch.zeros(8, 7168, dtype=torch.bfloat16)
    assert mega_kda.covered(layer, x, 8) is False


def test_covered_rejects_unsupported_head_count():
    layer = _FakeLayer(num_heads=16)
    x = torch.zeros(8, 7168, dtype=torch.bfloat16)
    assert mega_kda.covered(layer, x, 8) is False
