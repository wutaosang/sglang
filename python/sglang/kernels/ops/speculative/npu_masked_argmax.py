"""Packed grammar mask + greedy verify reduction for Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_argmax_partial(
    X,
    Mask,
    Keys,
    Indices,
    V: tl.constexpr,
    SX: tl.constexpr,
    SM: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // PARTS
    start = (pid % PARTS) * BLOCK
    # Load one contiguous int32 per 32 logits, not one gather per token.
    word = start // 32 + tl.arange(0, BLOCK // 32)
    packed = tl.load(Mask + row * SM + word, word < (V + 31) // 32, 0)
    bits = (packed[:, None] >> tl.arange(0, 32)[None, :]) & 1
    allowed = tl.reshape(bits, (BLOCK,)) != 0
    col = start + tl.arange(0, BLOCK)
    x = tl.load(X + row * SX + col, col < V, -float("inf"))

    # Signed monotone FP32 keys let both passes use native integer reductions.
    # Fold signed zeros together and rank every NaN above +inf like torch.argmax.
    raw = x.to(tl.int32, bitcast=True)
    mag = raw & 0x7FFFFFFF
    key = tl.where(raw < 0, -mag, mag)
    key = tl.where(mag > 0x7F800000, 0x7FFFFFFF, key)
    key = tl.where(allowed, key, -0x7F800000)
    best = tl.max(key, 0)
    index = tl.min(tl.where(key == best, col, V), 0)
    tl.store(Keys + pid, best)
    tl.store(Indices + pid, index)


@triton.jit
def _masked_argmax_merge(Keys, Indices, Out, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    offset = row * PARTS + j
    keys = tl.load(Keys + offset, j < PARTS, -0x7FFFFFFF)
    ids = tl.load(Indices + offset, j < PARTS, 0x7FFFFFFF)
    best = tl.max(keys, 0)
    winner = tl.min(tl.where(keys == best, ids, 0x7FFFFFFF), 0)
    tl.store(Out + row, winner.to(tl.int64))


def masked_argmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """FP32 logits, little-endian packed int32 mask, unit column strides."""
    rows, vocab = logits.shape
    block = 4096
    parts = triton.cdiv(vocab, block)
    tmp = torch.empty((2, rows * parts), device=logits.device, dtype=torch.int32)
    keys, indices = tmp[0], tmp[1]
    out = torch.empty(rows, device=logits.device, dtype=torch.int64)
    _masked_argmax_partial[(rows * parts,)](
        logits,
        mask,
        keys,
        indices,
        vocab,
        logits.stride(0),
        mask.stride(0),
        parts,
        block,
    )
    _masked_argmax_merge[(rows,)](
        keys, indices, out, parts, max(16, triton.next_power_of_2(parts))
    )
    return out


def can_fuse(logits, grammar_mask):
    mask = grammar_mask.vocab_mask
    # ReasonerGrammarObject forwards this method to the active backend.
    backend = getattr(grammar_mask.grammar.apply_vocab_mask, "__module__", "")
    return (
        backend
        in (
            "sglang.srt.constrained.xgrammar_backend",
            "sglang.srt.constrained.llguidance_backend",
        )
        and logits.device.type == "npu"
        and logits.ndim == 2
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.shape[0] > 0
        and logits.shape[1] > 0
        and mask.device == logits.device
        and mask.dtype == torch.int32
        and mask.shape == (logits.shape[0], (logits.shape[1] + 31) // 32)
        and mask.stride(1) == 1
    )
