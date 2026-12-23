"""CPU tests for the KDA asymmetric-head padding adapter."""

import torch

from sglang.srt.hardware_backend.npu.attention.kda_head_padding import (
    kda_k_padding_target,
    pad_kda_state,
    pad_last_dim,
    slice_kda_state,
)


def test_kda_k_padding_target_only_for_64_to_128():
    assert kda_k_padding_target(64, 128) == 128
    assert kda_k_padding_target(128, 128) is None
    assert kda_k_padding_target(128, 64) is None
    assert kda_k_padding_target(64, 256) is None


def test_pad_last_dim_zero_fills_k_channels():
    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(1, 2, 3, 4)
    padded = pad_last_dim(x, 8)
    assert padded.shape == (1, 2, 3, 8)
    assert torch.equal(padded[..., :4], x)
    assert torch.count_nonzero(padded[..., 4:]) == 0
    assert pad_last_dim(x, 4) is x


def test_pad_and_slice_v_first_state_preserves_prefix():
    state = torch.randn(2, 3, 128, 64)
    padded = pad_kda_state(state, 128, state_v_first=True)
    assert padded.shape == (2, 3, 128, 128)
    assert torch.equal(padded[..., :64], state)
    assert torch.count_nonzero(padded[..., 64:]) == 0
    restored = slice_kda_state(padded, 64, state_v_first=True)
    assert torch.equal(restored, state)
    assert restored.is_contiguous()


def test_pad_and_slice_k_first_state_preserves_prefix():
    state = torch.randn(2, 3, 64, 128)
    padded = pad_kda_state(state, 128, state_v_first=False)
    assert padded.shape == (2, 3, 128, 128)
    assert torch.equal(padded[:, :, :64], state)
    assert torch.count_nonzero(padded[:, :, 64:]) == 0
    restored = slice_kda_state(padded, 64, state_v_first=False)
    assert torch.equal(restored, state)
    assert restored.is_contiguous()
