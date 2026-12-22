import pytest
import torch

from sglang.srt.hardware_backend.npu.attention.moba import moba_attention
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("prefix_len", [0, 3, 8])
def test_moba_routes_complete_history_and_keeps_causal_current_block(prefix_len):
    generator = torch.Generator().manual_seed(37)
    keys = torch.randn(11, 16, generator=generator)
    queries = torch.randn(11 - prefix_len, 4, 16, generator=generator)
    block_size, topk = 2, 3
    routing_query = queries.mean(dim=1)
    actual = moba_attention(queries, keys, routing_query, prefix_len, block_size, topk)

    expected = []
    for position, query in enumerate(queries, prefix_len):
        current = position // block_size
        complete = keys[: current * block_size].view(
            current, block_size, keys.shape[-1]
        )
        num_selected = min(current, topk - 1)
        scores = complete.mean(dim=1) @ query.mean(dim=0)
        selected = scores.topk(num_selected).indices
        history = complete.index_select(0, selected).flatten(0, 1)
        visible = torch.cat((history, keys[current * block_size : position + 1]))
        logits = query @ visible.T / keys.shape[-1] ** 0.5
        expected.append(logits.softmax(dim=-1) @ visible)
    torch.testing.assert_close(actual, torch.stack(expected))


def test_moba_is_dense_when_all_blocks_fit():
    keys = torch.arange(24, dtype=torch.float32).view(6, 4) / 10
    queries = torch.sin(keys[2:]).unsqueeze(1)
    actual = moba_attention(queries, keys, None, 2, 2, 3)
    expected = []
    for position, query in enumerate(queries, start=2):
        visible = keys[: position + 1]
        expected.append((query @ visible.T / 2).softmax(dim=-1) @ visible)
    torch.testing.assert_close(actual, torch.stack(expected))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
