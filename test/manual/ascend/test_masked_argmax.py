"""Run on Ascend or with TRITON_INTERPRET=1 on CPU."""

import importlib.util
import os
from pathlib import Path

import torch

path = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/kernels/ops/speculative/npu_masked_argmax.py"
)
spec = importlib.util.spec_from_file_location("npu_masked_argmax", path)
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)


def test_masked_argmax():
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "npu"
    if device == "npu":
        import torch_npu  # noqa: F401

    rng = torch.Generator().manual_seed(42)
    for v in (1, 31, 32, 33, 4095, 4096, 4097, 131073, 160000):
        words = (v + 31) // 32
        x = torch.randn(10, v + 7, generator=rng)
        mask = torch.randint(
            -(2**31), 2**31, (10, words + 3), dtype=torch.int32, generator=rng
        )
        mask[:7] = -1
        mask[0] = 0
        x[1, 0] = x[1, v - 1] = float("inf")
        x[2, v - 1] = float("nan")
        x[2, 0] = float("nan")
        x[3].fill_(-float("inf"))
        x[4].fill_(-0.0)
        x[4, v - 1] = 0.0
        x[5, v - 1] = float("nan")
        x[6].fill_(-1.0)
        mask[7, 0] = 0
        x[7, 0] = float("nan")
        if v >= 32:
            mask[8].zero_()
            mask[8, 0] = -(2**31)
        idx = torch.arange(v)
        allowed = ((mask[:, idx // 32] >> (idx % 32)) & 1).bool()
        expected = x[:, :v].masked_fill(~allowed, -torch.inf).argmax(1)
        actual = ops.masked_argmax(x.to(device)[:, :v], mask.to(device)[:, :words])
        torch.testing.assert_close(actual.cpu(), expected)


def benchmark(rows=48, vocab=160000):
    import torch_npu  # noqa: F401
    from sgl_kernel_npu.operators.sample import row_argmax
    from sgl_kernel_npu.operators.sampler import apply_token_bitmask

    scores = torch.randn(rows, vocab, device="npu", dtype=torch.float32)
    mask = torch.randint(
        -(2**31), 2**31, (rows, (vocab + 31) // 32), dtype=torch.int32
    ).to("npu")
    baseline = scores.clone()

    def stock():
        # Applying the same mask repeatedly is idempotent. Keep the clone
        # outside the timed section so both paths start with resident logits.
        apply_token_bitmask(baseline, mask)
        return row_argmax(baseline)

    def fused():
        return ops.masked_argmax(scores, mask)

    torch.testing.assert_close(fused().cpu(), stock().cpu())
    for fn in (stock, fused):
        for _ in range(10):
            fn()
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(100):
            fn()
        end.record()
        end.synchronize()
        print(f"{fn.__name__}: {start.elapsed_time(end) * 1000 / 100:.2f} us")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--vocab", type=int, default=160000)
    args = parser.parse_args()
    test_masked_argmax()
    if args.bench:
        benchmark(args.rows, args.vocab)
