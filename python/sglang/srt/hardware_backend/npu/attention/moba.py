"""Eager BF16 block-routed attention for Kimi K3.2 Flash on Ascend."""

import torch

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import (
    get_kv_layers,
    get_req_to_token_pool,
)


def moba_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    routing_query: torch.Tensor | None,
    prefix_len: int,
    block_size: int,
    topk: int,
) -> torch.Tensor:
    """Attend to the best complete blocks plus the causal current block.

    Kimi shares its key and value projection and routes all query heads through
    the same blocks. BF16 does not need the rotation used by the FP4 cache:
    an orthogonal basis change cancels in both routing and attention.
    """
    token_positions = torch.arange(key.shape[0], device=key.device)
    key_blocks = token_positions // block_size
    if routing_query is not None:
        full_blocks = (key.shape[0] - 1) // block_size
        pooled_keys = (
            key[: full_blocks * block_size]
            .reshape(full_blocks, block_size, key.shape[-1])
            .mean(dim=1, dtype=torch.float32)
        )
        block_ids = torch.arange(full_blocks, device=key.device)

    outputs = []
    for start in range(0, query.shape[0], 32):
        q = query[start : start + 32]
        positions = token_positions[prefix_len + start : prefix_len + start + len(q)]
        visible = token_positions.unsqueeze(0) <= positions.unsqueeze(1)
        if routing_query is not None:
            current_blocks = positions // block_size
            historical = block_ids.unsqueeze(0) < current_blocks.unsqueeze(1)
            scores = routing_query[start : start + len(q)].float() @ pooled_keys.T
            scores = scores.masked_fill(~historical, float("-inf"))
            selected = scores.topk(topk - 1, dim=-1).indices
            allowed = torch.zeros_like(historical).scatter_(1, selected, True)
            allowed = allowed & historical
            # The last (possibly partial) block can only be the current block.
            allowed = torch.cat((allowed, torch.zeros_like(allowed[:, :1])), dim=1)
            visible = visible & (
                allowed.index_select(1, key_blocks)
                | (current_blocks.unsqueeze(1) == key_blocks)
            )
        logits = (q @ key.T).float() * (query.shape[-1] ** -0.5)
        probs = logits.masked_fill(~visible.unsqueeze(1), float("-inf")).softmax(-1)
        outputs.append(probs.to(key.dtype) @ key)
    return torch.cat(outputs, dim=0)


def paged_moba_attention(
    layer, query, key, forward_batch, block_size: int, topk: int
) -> torch.Tensor:
    if query.shape[0] == 0:
        return query
    layers = get_kv_layers()
    layers.layer(layer.layer_id).store(
        layer, KVWriteLoc(forward_batch.out_cache_loc), key, key
    )
    cache = layers.read(layer.layer_id).key().reshape(-1, key.shape[-1])
    req_to_token = get_req_to_token_pool().req_to_token
    request_rows = req_to_token.index_select(0, forward_batch.req_pool_indices.long())

    seq_lens = forward_batch.seq_lens_cpu
    if seq_lens is None:
        seq_lens = forward_batch.seq_lens.cpu()
    prefixes = forward_batch.extend_prefix_lens_cpu
    if forward_batch.forward_mode.is_decode():
        prefixes = (seq_lens - 1).tolist()
    lengths = seq_lens.tolist()

    # Each rank owns the same number of heads. Average the per-rank means
    # before block selection to match routing over all heads.
    routing = None
    if max(lengths) > block_size * topk:
        from sglang.srt.runtime_context import get_parallel

        routing = tensor_model_parallel_all_reduce(query.mean(1, dtype=torch.float32))
        routing = routing / get_parallel().tp_size

    outputs = []
    offset = 0
    for row, (prefix, length) in enumerate(zip(prefixes, lengths, strict=True)):
        count = length - prefix
        if count == 0:
            continue
        keys = cache.index_select(0, request_rows[row, :length].long())
        outputs.append(
            moba_attention(
                query[offset : offset + count],
                keys,
                routing[offset : offset + count]
                if length > block_size * topk
                else None,
                prefix,
                block_size,
                topk,
            )
        )
        offset += count
    return torch.cat(outputs, dim=0).view_as(query)
