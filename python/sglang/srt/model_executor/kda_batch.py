# SPDX-License-Identifier: Apache-2.0
"""Owner-local model inputs for GLM-CSA decode, shared by target and NEXTN."""

from __future__ import annotations

from copy import copy

import torch
from sglang.srt.model_executor.forward_mode import ForwardMode


def _pad(x, size):
    if x.shape[0] > size:
        raise ValueError("GLM owner rows exceed the planned batch")
    if x.shape[0] == size:
        return x
    return torch.cat((x, x.new_zeros((size - x.shape[0], *x.shape[1:]))))


def _pad_fields(obj, names, size):
    for name in names:
        x = getattr(obj, name, None)
        if x is not None:
            setattr(obj, name, _pad(x, size))


def build_kda_eager_batch(owner, bucket: int, *, is_draft: bool, verify_width: int):
    """Build the same B-row model view as graph replay, preserving worker state.

    A proposal uses one row per owner. Teacher and verify use the full chain.
    An idle batch has no local tokens, but joins every collective in its phase.
    """
    from sglang.srt.layers.dp_attention import DpPaddingMode

    n = owner.batch_size
    if not 0 <= n <= bucket or bucket == 0 or verify_width < 1:
        raise ValueError("Invalid GLM owner batch, bucket or chain width")
    batch = copy(owner)
    spec = batch.spec_info = copy(owner.spec_info)
    teacher = is_draft and getattr(spec, "num_accept_tokens", None) is not None
    if teacher:
        mode = ForwardMode.DRAFT_EXTEND_V2
    elif not is_draft and verify_width > 1:
        mode = ForwardMode.TARGET_VERIFY
    else:
        mode = ForwardMode.DECODE
    if owner.forward_mode != mode and not (n == 0 and owner.forward_mode.is_idle()):
        raise ValueError(f"Unexpected GLM decode phase {owner.forward_mode} for {mode}")
    width = 1 if mode.is_decode() else verify_width
    tokens = bucket * width
    if owner.input_ids.shape[0] != n * width:
        raise ValueError("GLM decode requires fixed-width owner token rows")
    batch.batch_size = bucket
    batch.num_padding = bucket - n
    batch.forward_mode = mode
    batch._original_forward_mode = None
    batch.attn_tp_sequence_sharded = False
    batch.is_extend_in_batch = False
    batch.next_token_logits_buffer = None
    _pad_fields(
        batch, ("req_pool_indices", "seq_lens", "seq_lens_cpu", "orig_seq_lens"), bucket
    )
    _pad_fields(
        batch,
        ("input_ids", "positions", "out_cache_loc", "input_embeds", "mm_input_embeds"),
        tokens,
    )
    if getattr(batch, "mrope_positions", None) is not None:
        batch.mrope_positions = _pad(batch.mrope_positions.T, tokens).T.contiguous()
    if spec is not None:
        _pad_fields(spec, ("hidden_states", "positions", "draft_token"), tokens)
    if teacher:
        _pad_fields(spec, ("num_correct_drafts", "num_accept_tokens"), bucket)
        # Eager worker indexes the full logits after the forward.
        spec.select_index = None
        batch.extend_num_tokens = tokens
        batch.extend_start_loc = (
            torch.arange(bucket, dtype=torch.int32, device=batch.input_ids.device)
            * width
        )
        batch.extend_seq_lens = torch.full_like(batch.extend_start_loc, width)
        batch.extend_seq_lens_cpu = [width] * bucket
        batch.extend_prefix_lens = (batch.seq_lens - width).clamp_min(0).int()
        if getattr(batch, "extend_prefix_lens_cpu", None) is not None:
            batch.extend_prefix_lens_cpu = list(batch.extend_prefix_lens_cpu) + [0] * (
                bucket - n
            )

    # Publish physical rows for embedding / LM collectives. Real-token bounds
    # are owner-local. Only the explicit mask can describe teacher's holes.
    device = batch.input_ids.device
    size = len(owner.global_num_tokens_cpu or [n])
    counts = [tokens] * size
    batch.global_num_tokens_cpu = batch.global_num_tokens_padded_cpu = counts
    batch.global_num_tokens_gpu = torch.full(
        (size,), tokens, dtype=torch.int64, device=device
    )
    batch.global_num_tokens_for_logprob_cpu = counts
    batch.global_num_tokens_for_logprob_gpu = batch.global_num_tokens_gpu
    batch.global_dp_buffer_len = tokens * size
    batch.dp_padding_mode = DpPaddingMode.MAX_LEN
    batch.global_num_token_non_padded_cpu = n * width
    batch.global_num_token_non_padded = batch.num_token_non_padded = torch.full(
        (), n * width, dtype=torch.int32, device=device
    )
    return batch


def trim_kda_eager_output(output, n, batch):
    """Return only rows owned by the caller, including an empty idle output."""
    real_tokens = n * (batch.input_ids.shape[0] // batch.batch_size)
    for name in (
        "next_token_logits",
        "hidden_states",
        "hidden_states_token_indices",
        "last_hidden_states",
        "mm_input_embeds",
    ):
        value = getattr(output, name, None)
        if value is not None:
            setattr(output, name, value[:real_tokens])
    return output


def kda_valid_rows(batch, num_tokens):
    """Token validity for both eager and replay. No host-side length reads."""
    bs = batch.batch_size
    if bs <= 0 or num_tokens % bs:
        raise ValueError("GLM-CSA EP requires a fixed token count per owner row")
    width = num_tokens // bs
    teacher = batch.forward_mode.is_draft_extend_v2()
    if teacher and width > 0 and batch.req_pool_indices.device.type == "npu":
        from sglang.kernels.ops.attention.csa import glm_csa_graph_ops

        if glm_csa_graph_ops.enabled("FUSE_DRAFT_META"):
            from sglang.srt.hardware_backend.npu.glm_draft_ops import teacher_rows

            # Teacher acceptance can leave holes inside each owner's chain.
            mask = teacher_rows(batch, num_tokens, None)
            if mask is not None:
                return mask
    valid = (batch.req_pool_indices[:bs] > 0)[:, None].expand(bs, width)
    if teacher:
        accept = batch.spec_info.num_accept_tokens[:bs]
        valid = valid & (torch.arange(width, device=valid.device) < accept[:, None])
    return valid.reshape(-1)


def mask_kda_routing(valid, ids, weights):
    """Drop ghost requests and rejected teacher tokens before EP dispatch."""
    invalid = ~valid[:, None]
    ids.masked_fill_(invalid, -1)
    weights.masked_fill_(invalid, 0)
