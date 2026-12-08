"""Standalone Mega KDA precision check: NPU kernel vs independent CPU golden.

Derived from the upstream sample test (test/attention/mega_recurrent_kda/
test_mega_recurrent_kda.py), adapted to:

  * run as a plain script (no pytest / _samples_path dependency),
  * sweep S = 4 / 6 / 8 (the widths the sglang facade needs),
  * keep the CPU golden bit-for-bit as shipped upstream,
  * report per-case max abs / rel error so partial failures are diagnosable.

Usage:
  python verify_mega.py --seq-lens 8 --batches 4 --heads 6 --cores max
  python verify_mega.py --seq-lens 4,6,8 --batches 4,8 --heads 6,12,24
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
import traceback
from typing import NamedTuple

import torch

HEAD_DIM = 128
CONV_KERNEL_SIZE = 4
RMS_EPSILON = 1e-6
TOL = 0.005
NZ_WEIGHT_ARGUMENTS = (1, 2, 3, 4, 5, 7)


# --------------------------------------------------------------------------- #
# CPU golden (verbatim logic from the upstream sample test)
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class MegaRecurrentKDAWeights:
    qkv_projection_weight: torch.Tensor
    decay_projection_a_weight: torch.Tensor
    decay_projection_b_weight: torch.Tensor
    beta_projection_weight: torch.Tensor
    output_gate_projection_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_projection_weight: torch.Tensor
    conv1d_weight: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor


@dataclasses.dataclass
class MegaRecurrentKDAGolden:
    output: torch.Tensor
    raw_qkv: torch.Tensor
    convolved_qkv: torch.Tensor
    decay_a: torch.Tensor
    raw_decay: torch.Tensor
    raw_beta: torch.Tensor
    raw_output_gate: torch.Tensor
    recurrent_output: torch.Tensor
    gated_output: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor


class _RecurrentCase(NamedTuple):
    convolved_qkv: torch.Tensor
    raw_decay: torch.Tensor
    raw_beta: torch.Tensor
    recurrent_state: torch.Tensor
    ssm_state_indices: torch.Tensor
    num_accepted_tokens: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    lower_bound: float


class _GoldenCase(NamedTuple):
    hidden_states: torch.Tensor
    weights: MegaRecurrentKDAWeights
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    conv_state_indices: torch.Tensor
    ssm_state_indices: torch.Tensor
    conv_num_accepted_tokens: torch.Tensor
    num_accepted_tokens: torch.Tensor
    scale: float
    lower_bound: float
    rms_norm_eps: float


class _CpuArguments(NamedTuple):
    hidden_states: torch.Tensor
    qkv_projection_weight: torch.Tensor
    decay_projection_a_weight: torch.Tensor
    decay_projection_b_weight: torch.Tensor
    beta_projection_weight: torch.Tensor
    output_gate_projection_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_projection_weight: torch.Tensor
    conv1d_weight: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    conv_state_indices: torch.Tensor
    ssm_state_indices: torch.Tensor
    conv_num_accepted_tokens: torch.Tensor
    num_accepted_tokens: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor


def _linear(value, weight, output_dtype):
    result = torch.matmul(value.float(), weight.float().transpose(-1, -2))
    return result.to(output_dtype)


def run_model_native_causal_conv1d_silu(
    raw_qkv, conv1d_weight, conv_state, conv_state_indices, conv_num_accepted_tokens
):
    if raw_qkv.ndim != 3:
        raise ValueError("raw_qkv must be [B,S,3*P]")
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    if tuple(conv1d_weight.shape) != (CONV_KERNEL_SIZE, channels):
        raise ValueError("conv1d_weight must be [4,3*P]")
    if conv_state.ndim != 3 or int(conv_state.shape[2]) != channels:
        raise ValueError("conv_state must be [pool,state_length,3*P]")
    if int(conv_state.shape[1]) < seq_len + CONV_KERNEL_SIZE - 2:
        raise ValueError("conv_state state_length must be at least S+2")
    if tuple(conv_state_indices.shape) != (batch_size,):
        raise ValueError("conv_state_indices must be [B]")
    if tuple(conv_num_accepted_tokens.shape) != (batch_size,):
        raise ValueError("conv_num_accepted_tokens must be [B]")
    result = torch.zeros_like(raw_qkv, dtype=torch.bfloat16)
    original_state = conv_state.clone()
    filter_fp32 = conv1d_weight.float()
    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index == 0:
            continue
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        history = original_state[cache_index, offset:history_stop].float().clone()
        if int(history.shape[0]) != CONV_KERNEL_SIZE - 1:
            raise ValueError("accepted Conv history exceeds state_length")
        for token in range(seq_len):
            current = raw_qkv[batch_index, token].float()
            window = torch.cat((history, current.unsqueeze(0)), dim=0)
            products = window * filter_fp32
            convolved = products[0] + products[1] + (products[2] + products[3])
            result[batch_index, token] = torch.nn.functional.silu(convolved).to(
                torch.bfloat16
            )
            history = torch.cat(
                (history[1:], current.to(torch.bfloat16).float().unsqueeze(0)), dim=0
            )
        selected = original_state[cache_index, offset:history_stop]
        conv_state[cache_index, :2].copy_(selected[1:])
        proposal_stop = 2 + seq_len
        conv_state[cache_index, 2:proposal_stop].copy_(raw_qkv[batch_index])
    return result


def _run_pooled_recurrent(case):
    (
        convolved_qkv,
        raw_decay,
        raw_beta,
        recurrent_state,
        ssm_state_indices,
        num_accepted_tokens,
        a_log,
        dt_bias,
        scale,
        lower_bound,
    ) = case
    batch_size, seq_len, _, num_heads, head_dim = convolved_qkv.shape
    query = convolved_qkv[:, :, 0].float()
    key = convolved_qkv[:, :, 1].float()
    value = convolved_qkv[:, :, 2].float()
    query *= torch.rsqrt(query.square().sum(dim=-1, keepdim=True) + RMS_EPSILON)
    key *= torch.rsqrt(key.square().sum(dim=-1, keepdim=True) + RMS_EPSILON)
    decay = float(lower_bound) * torch.sigmoid(
        torch.exp(a_log.float()).view(1, 1, num_heads, 1)
        * (raw_decay.float() + dt_bias.float().view(1, 1, num_heads, head_dim))
    )
    beta = torch.sigmoid(raw_beta.float())
    output = torch.empty(
        batch_size, seq_len, num_heads, head_dim,
        dtype=torch.float32, device=convolved_qkv.device,
    )
    state_indices = ssm_state_indices.reshape(batch_size, seq_len)
    for batch_index in range(batch_size):
        accepted = int(num_accepted_tokens[batch_index])
        initial_token = accepted - 1 if accepted > 0 else 0
        current = recurrent_state[int(state_indices[batch_index, initial_token])].float().clone()
        for token in range(seq_len):
            current *= torch.exp(decay[batch_index, token]).unsqueeze(-2)
            key_value = (current * key[batch_index, token].unsqueeze(-2)).sum(dim=-1)
            delta = (value[batch_index, token] - key_value) * beta[batch_index, token].unsqueeze(-1)
            current += delta.unsqueeze(-1) * key[batch_index, token].unsqueeze(-2)
            output[batch_index, token] = (
                current * query[batch_index, token].unsqueeze(-2)
            ).sum(dim=-1) * float(scale)
            recurrent_state[int(state_indices[batch_index, token])].copy_(
                current.to(recurrent_state.dtype)
            )
    return output


def run_mega_recurrent_kda_golden(case):
    (
        hidden_states, weights, conv_state, recurrent_state, conv_state_indices,
        ssm_state_indices, conv_num_accepted_tokens, num_accepted_tokens,
        scale, lower_bound, rms_norm_eps,
    ) = case
    assert hidden_states.device.type == "cpu", "golden must use independent CPU arithmetic"
    batch_size, seq_len, hidden_size = map(int, hidden_states.shape)
    num_heads = int(weights.beta_projection_weight.shape[0])
    projection_size = num_heads * HEAD_DIM
    raw_qkv = _linear(hidden_states, weights.qkv_projection_weight, torch.float32)
    convolved_flat = run_model_native_causal_conv1d_silu(
        raw_qkv, weights.conv1d_weight, conv_state, conv_state_indices,
        conv_num_accepted_tokens,
    )
    convolved_qkv = convolved_flat.view(batch_size, seq_len, 3, num_heads, HEAD_DIM)
    decay_a = _linear(hidden_states, weights.decay_projection_a_weight, torch.bfloat16)
    raw_decay = _linear(decay_a, weights.decay_projection_b_weight, torch.bfloat16).view(
        batch_size, seq_len, num_heads, HEAD_DIM)
    raw_beta = _linear(hidden_states, weights.beta_projection_weight, torch.bfloat16).view(
        batch_size, seq_len, num_heads)
    raw_output_gate = _linear(
        hidden_states, weights.output_gate_projection_weight, torch.bfloat16
    ).view(batch_size, seq_len, num_heads, HEAD_DIM)
    recurrent_output = _run_pooled_recurrent(
        _RecurrentCase(
            convolved_qkv, raw_decay, raw_beta, recurrent_state, ssm_state_indices,
            num_accepted_tokens, weights.a_log, weights.dt_bias, scale, lower_bound,
        )
    )
    inverse_rms = torch.rsqrt(
        recurrent_output.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
    normalized = recurrent_output * inverse_rms * weights.output_norm_weight.float()
    gated_output = (normalized * torch.sigmoid(raw_output_gate.float())).to(torch.bfloat16)
    output = _linear(
        gated_output.view(batch_size, seq_len, projection_size),
        weights.output_projection_weight, torch.bfloat16,
    ).view(batch_size, seq_len, hidden_size)
    return MegaRecurrentKDAGolden(
        output=output, raw_qkv=raw_qkv, convolved_qkv=convolved_qkv, decay_a=decay_a,
        raw_decay=raw_decay, raw_beta=raw_beta, raw_output_gate=raw_output_gate,
        recurrent_output=recurrent_output, gated_output=gated_output,
        conv_state=conv_state, recurrent_state=recurrent_state,
    )


def _make_cpu_arguments(batch_size, seq_len, seed, num_heads=6):
    generator = torch.Generator().manual_seed(seed)
    hidden_size, head_dim = (7168, 128)
    projection_size = num_heads * head_dim

    def randn(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=generator) * scale).to(dtype)

    conv_indices = torch.randperm(batch_size, generator=generator).int() + 1
    conv_indices[::7] = 0
    state_indices = torch.randperm(batch_size * seq_len, generator=generator).int() + 1
    accepted = torch.arange(batch_size, dtype=torch.int32) % (seq_len + 1)
    return _CpuArguments(
        randn((batch_size, seq_len, hidden_size)),
        randn((3 * projection_size, hidden_size)),
        randn((head_dim, hidden_size)),
        randn((projection_size, head_dim)),
        randn((num_heads, hidden_size)),
        randn((projection_size, hidden_size)),
        randn((head_dim,), torch.float32, scale=0.2),
        randn((hidden_size, projection_size)),
        randn((4, 3 * projection_size)),
        # conv_state window: the contract requires conv_tokens >= 10.
        randn((batch_size + 1, max(seq_len + 2, 10), 3 * projection_size)),
        randn((batch_size * seq_len + 1, num_heads, head_dim, head_dim), torch.float32, scale=0.002),
        conv_indices,
        state_indices,
        accepted,
        (seq_len - accepted).contiguous(),
        randn((num_heads,), torch.float32, scale=0.1),
        randn((num_heads, head_dim), torch.float32, scale=0.1),
    )


def _to_npu_arguments(arguments):
    import torch_npu
    actual = [value.to("npu") for value in arguments]
    for index in NZ_WEIGHT_ARGUMENTS:
        actual[index] = torch_npu.npu_format_cast(actual[index], torch_npu.Format.FRACTAL_NZ)
    return tuple(actual)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _diff_report(name, value, truth):
    a = value.cpu().float()
    b = truth.cpu().float()
    diff = (a - b).abs()
    denom = b.abs().clamp_min(1e-6)
    rel = (diff / denom)
    ok = bool(torch.allclose(a, b, atol=TOL, rtol=TOL))
    print(f"    {name:<22} max_abs={diff.max():.3e}  max_rel={rel.max():.3e}  "
          f"mean_abs={diff.mean():.3e}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        idx = int(diff.argmax())
        flat_a, flat_b = a.reshape(-1), b.reshape(-1)
        print(f"      worst idx={idx} actual={flat_a[idx]:.6f} golden={flat_b[idx]:.6f}")
    return ok, float(diff.max()), float(rel.max())


def check_case(mega_recurrent_kda, batch_size, seq_len, num_heads, quota):
    import torch_npu

    scale, lower = 128 ** -0.5, -5.0
    arguments = _make_cpu_arguments(batch_size, seq_len, 731 + batch_size + seq_len, num_heads)
    initial = (arguments[9].clone(), arguments[10].clone())
    weights = MegaRecurrentKDAWeights(*arguments[1:9], arguments[15], arguments[16])

    t0 = time.time()
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(original_threads, 8))
        expected = run_mega_recurrent_kda_golden(
            _GoldenCase(
                arguments[0], weights, initial[0].clone(), initial[1].clone(),
                *arguments[11:15], scale, lower, 1e-5,
            )
        )
    finally:
        torch.set_num_threads(original_threads)
    golden_s = time.time() - t0

    actual = _to_npu_arguments(arguments)

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    torch.npu.set_stream_limit(stream, cube_num=quota, vector_num=2 * quota)
    all_ok = True
    try:
        with torch.npu.stream(stream):
            t1 = time.time()
            actual[9].copy_(initial[0])
            actual[10].copy_(initial[1])
            y = mega_recurrent_kda(
                *actual[:15], A_log=actual[15], dt_bias=actual[16],
                scale=scale, lower_bound=lower, rms_norm_eps=1e-5,
            )
            torch.npu.synchronize()
            npu_s = time.time() - t1
            print(f"    compile+run wall={npu_s:.1f}s (golden {golden_s:.1f}s)")

            ok, _, _ = _diff_report("output", y, expected.output)
            all_ok &= ok
            ok, _, _ = _diff_report("conv_state", actual[9], expected.conv_state)
            all_ok &= ok
            ok, _, _ = _diff_report("recurrent_state", actual[10], expected.recurrent_state)
            all_ok &= ok

            # immutability of the reserved slot 0
            for label, act, init in (("conv_state[0]", actual[9][0], initial[0][0]),
                                     ("recurrent_state[0]", actual[10][0], initial[1][0])):
                same = torch.equal(act.cpu(), init.cpu())
                if not same:
                    print(f"    {label}: MUTATED (slot 0 must be immutable)")
                all_ok &= same
    finally:
        torch.npu.synchronize()
        torch.npu.reset_stream_limit(stream)
    return all_ok


def available_core_counts(module):
    device = torch.npu.current_device()
    hardware = torch.npu.get_device_properties(device)
    stream = torch.npu.current_stream(device)
    info = module.cannbotdsl.get_platform_info(stream=stream)
    cube = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector = min(int(hardware.vector_core_num), int(info.vector_core_num))
    return tuple(core for core in module.VALID_CORES if core <= cube and 2 * core <= vector)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-lens", default="8")
    ap.add_argument("--batches", default="16",
                    help="operator B (= model_batch * TP); must be a multiple of 96/heads")
    ap.add_argument("--heads", default="6")
    ap.add_argument("--cores", default="max")
    args = ap.parse_args()

    # The isolated verification copy is supplied via PYTHONPATH; only fall back
    # to the shared checkout when nothing else is on the path.
    if "sglang" not in sys.modules:
        repo = os.environ.get("SGLANG_PY", "/mnt/share/r00648901/deepinfer/sglang/python")
        if os.path.isdir(repo) and repo not in sys.path:
            sys.path.append(repo)

    import torch_npu  # noqa: F401
    from sglang.kernels.kda_kernels.ascend import mega_recurrent_kda as module
    from sglang.kernels.kda_kernels.ascend.mega_recurrent_kda import mega_recurrent_kda

    grids = available_core_counts(module)
    print(f"available AIC quotas: {grids}")
    if not grids:
        print("RESULT: SKIP (need >=8 AIC / 16 AIV)")
        return 2
    if args.cores == "max":
        quota = grids[-1]
    elif args.cores == "auto":
        quota = None
    else:
        quota = int(args.cores)
    print(f"quota selected: {quota if quota is not None else 'auto(current stream)'}")

    seq_lens = [int(v) for v in args.seq_lens.split(",")]
    batches = [int(v) for v in args.batches.split(",")]
    heads_list = [int(v) for v in args.heads.split(",")]

    results = []
    for num_heads in heads_list:
        tp = 96 // num_heads
        for seq_len in seq_lens:
            for batch_size in batches:
                tag = f"S={seq_len} heads={num_heads} B={batch_size}"
                print(f"\n=== {tag} ===")
                if batch_size % tp or not tp <= batch_size <= 32 * tp:
                    print(f"    SKIP: B must be a multiple of TP={tp} in [{tp}, {32 * tp}]")
                    results.append((tag, None))
                    continue
                try:
                    # quota=None keeps the ambient stream quota
                    effective = grids[-1] if quota is None else quota
                    ok = check_case(mega_recurrent_kda, batch_size, seq_len, num_heads, effective)
                except Exception:
                    print("    EXCEPTION:")
                    traceback.print_exc()
                    ok = False
                results.append((tag, ok))
                print(f"  -> {'PASS' if ok else 'FAIL'}")

    print("\n===== SUMMARY =====")
    for tag, ok in results:
        state = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"  {state:<5} {tag}")
    npass = sum(1 for _, ok in results if ok)
    nfail = sum(1 for _, ok in results if ok is False)
    print(f"  {npass} passed, {nfail} failed, {len(results) - npass - nfail} skipped")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
