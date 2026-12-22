#!/usr/bin/env python3
"""Standalone 8-card example: MegaKDA-CCE v6.6-RC13-S4D Single-Kernel KDA-TP.

Demonstrates the canonical final-state KDA-TP API in a single kernel launch
(In-Kernel 64-AIV HCCS P2P AllGather + MegaKDA + In-Kernel 64-AIV
FP32-Accumulating P2P ReduceScatter):
  - Primary SGLang production input: rank-local BF16 ``hidden_states [B_local*T, H]``
    with ``hidden_states_scale=None`` (quantized on-the-fly across all 64 AIVs with
    balanced ping-pong ``tp_g2_quant_bf16_local_pp``); pre-quantized MXFP8
    (``--input-mode mxfp8`` with native ``[B_local*T, H//64, 2]`` scale) remains
    100% backward-compatible.
  - Rank-ordered global ``slots / history / pending`` (hole rows marked ``-1``, ``pad_slot_id=-1``)
  - ``query_start_loc=None``, ``seq_len=T``, ``out=out_local_buf``, ``comm=comm``
  - Automatic 8-rank effective-core consensus in ``KdaTpCommContext.__init__`` + optional
    ``comm.check_dispatch_consensus(b_local=B_local, seq_len=T, ...)`` pre-NPUGraph guard
  - Static ``NPUGraph`` capture + replay with dynamic hole hot-switch & ``comm.close()``

Usage:
  torchrun --nproc_per_node=8 examples/example_kda_tp_v66_rc13_s4d.py --so-dir ./cann9.2+-torch2.13
  torchrun --nproc_per_node=8 examples/example_kda_tp_v66_rc13_s4d.py --so-dir ./cann9.2+-torch2.13 --input-mode mxfp8
  torchrun --nproc_per_node=8 examples/example_kda_tp_v66_rc13_s4d.py --installed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch_npu

HEAD_DIM = 128


def _load_ops(so_dir: Optional[str], installed: bool):
    if installed:
        from sgl_kernel_npu.operators.attention.kda import (
            create_kda_tp_comm,
            mega_kda_tp,
            mega_recurrent_kda,
        )

        return mega_recurrent_kda, mega_kda_tp, create_kda_tp_comm, "installed sgl_kernel_npu"
    target = Path(so_dir).resolve() if so_dir else (Path(__file__).resolve().parent.parent / "cann9.2+-torch2.13")
    sys.path.insert(0, str(target))
    os.environ.setdefault("SGL_MEGA_KDA_CCE_SO", str(target / "libmega_kda_cce.so"))
    import mega_kda_cce

    loaded = mega_kda_cce.load_library(str(target / "libmega_kda_cce.so"))
    return (
        mega_kda_cce.mega_recurrent_kda,
        mega_kda_cce.mega_kda_tp,
        mega_kda_cce.create_kda_tp_comm,
        f"standalone ({loaded})",
    )


def _quant_mxfp8(x_bf16: torch.Tensor):
    q, sc = torch_npu.npu_dynamic_mx_quant(x_bf16, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn)
    return q.contiguous(), sc.contiguous()


def _make_rank_ordered_metadata(
    per_rank_valid: list[int],
    b_local: int,
    dev: torch.device,
):
    hole_mask = []
    for vc in per_rank_valid:
        hole_mask.extend([False] * vc + [True] * (b_local - vc))
    slots = torch.tensor([(-1 if h else (i + 1)) for i, h in enumerate(hole_mask)], device=dev, dtype=torch.int32)
    history = torch.tensor([(0 if h else 1) for h in hole_mask], device=dev, dtype=torch.int32)
    pending = torch.tensor([(0 if h else 3) for h in hole_mask], device=dev, dtype=torch.int32)
    return slots, history, pending


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="MegaKDA-CCE v6.6-RC13-S4D 8-card KDA-TP example")
    ap.add_argument("--so-dir", type=str, default=None, help="Directory with libmega_kda_cce.so & mega_kda_cce.py")
    ap.add_argument("--installed", action="store_true", help="Use installed sgl_kernel_npu operator")
    ap.add_argument(
        "--input-mode",
        choices=("bf16", "mxfp8"),
        default="bf16",
        help="Primary SGLang BF16 hidden_states (hidden_states_scale=None) or pre-quantized MXFP8",
    )
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dev = torch.device(f"npu:{local_rank}")

    _, mega_kda_tp_fn, create_comm_fn, mode_str = _load_ops(args.so_dir, args.installed)

    # TP8 Kimi-K2 / KDA parameters
    H = 7168
    N = 12
    P = N * HEAD_DIM
    GATE_RANK = 128
    B_local = 16
    B_global = B_local * world_size  # 128
    T = 6
    RING_L = 8
    POOL = B_global + 32

    # 1. One-time HCCS P2P symmetric arena initialization (auto-checks 8-rank effective_cores consensus)
    comm = create_comm_fn(
        rank=rank,
        world_size=world_size,
        max_local_tokens=B_local * T,
        hidden_size=H,
        device=dev,
    )
    # Optional one-time per-bucket consensus verification before NPUGraph capture (0 hot-path overhead)
    comm.check_dispatch_consensus(
        b_local=B_local,
        seq_len=T,
        num_heads=N,
        weight_nd=False,
        has_replayssm=True,
        rec_state_is_bf16=True,
    )

    # 2. Per-rank MXFP8 weights (FRACTAL_NZ format)
    torch.manual_seed(5000 + rank * 37)
    rn_bf = lambda sh: (torch.randn(sh, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    wq, wq_sc = _quant_mxfp8(rn_bf((3 * P, H)))
    wfa, wfa_sc = _quant_mxfp8(rn_bf((128, H)))
    wfb = torch_npu.npu_format_cast(rn_bf((P, 128)), 29)
    wb, wb_sc = _quant_mxfp8(rn_bf((N, H)))
    wga, wga_sc = _quant_mxfp8(rn_bf((GATE_RANK, H)))
    wgb = torch_npu.npu_format_cast(rn_bf((P, GATE_RANK)), 29)
    wo, wo_sc = _quant_mxfp8(rn_bf((H, P)))
    wq = torch_npu.npu_format_cast(wq, 29)
    wfa = torch_npu.npu_format_cast(wfa, 29)
    wb = torch_npu.npu_format_cast(wb, 29)
    wga = torch_npu.npu_format_cast(wga, 29)
    wo = torch_npu.npu_format_cast(wo, 29)
    sc2d = lambda s: s.reshape(s.shape[0], -1).contiguous()
    w_norm = torch.ones((HEAD_DIM,), device=dev, dtype=torch.bfloat16)
    w_conv = rn_bf((3 * P, 1, 4))
    a_log = (-torch.rand(N, device=dev, dtype=torch.float32) - 0.5).contiguous()
    dt_bias = torch.zeros((P,), device=dev, dtype=torch.float32)

    # Persistent ReplaySSM state pools
    conv_state = torch.zeros((POOL, 8, 3 * P), device=dev, dtype=torch.bfloat16)
    rec_state = torch.zeros((POOL, N, HEAD_DIM, HEAD_DIM), device=dev, dtype=torch.bfloat16)
    rv = torch.zeros((POOL, N, RING_L, HEAD_DIM), device=dev, dtype=torch.bfloat16)
    rk = torch.zeros((POOL, N, RING_L, HEAD_DIM), device=dev, dtype=torch.bfloat16)
    rg = torch.zeros((POOL, N, RING_L, HEAD_DIM), device=dev, dtype=torch.float32)
    rb = torch.zeros((POOL, N, RING_L), device=dev, dtype=torch.float32)

    # Primary SGLang production input: BF16 hidden_states with hidden_states_scale=None
    # (or pre-quantized MXFP8 with native [B_local*T, H//64, 2] scale, 100% backward-compatible)
    x_bf = (torch.randn(B_local * T, H, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
    if args.input_mode == "bf16":
        x_in, x_sc_in = x_bf, None
    else:
        x_in, x_sc_in = _quant_mxfp8(x_bf)
    out_local_buf = torch.empty((B_local * T, H), device=dev, dtype=torch.bfloat16)

    # 3. Rank-ordered global slots / history / pending (holes marked -1, pad_slot_id=-1)
    per_rank_valid_init = [14, 13, 16, 11, 15, 12, 10, 9]
    slots, history, pending = _make_rank_ordered_metadata(per_rank_valid_init, B_local, dev)

    # Eager warmup (query_start_loc=None, seq_len=T, out=out_local_buf, comm=comm)
    out_eager = mega_kda_tp_fn(
        x_in, wq, wfa, wfb, wb, None, w_norm, wo, w_conv,
        conv_state, rec_state, slots, slots, history, pending, a_log, dt_bias,
        HEAD_DIM ** -0.5, -5.0, 1e-5, None, rv, rk, rg, rb, slots, None, None, -1,
        None, None, None, None, wga, wgb, None, T,
        sc2d(wq_sc), sc2d(wfa_sc), sc2d(wb_sc), sc2d(wo_sc), sc2d(wga_sc),
        x_sc_in, 0,
        out=out_local_buf,
        comm=comm,
    )
    torch.npu.synchronize()

    # 4. Static NPUGraph capture + dynamic hole hot-switch replay
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_graph = mega_kda_tp_fn(
            x_in, wq, wfa, wfb, wb, None, w_norm, wo, w_conv,
            conv_state, rec_state, slots, slots, history, pending, a_log, dt_bias,
            HEAD_DIM ** -0.5, -5.0, 1e-5, None, rv, rk, rg, rb, slots, None, None, -1,
            None, None, None, None, wga, wgb, None, T,
            sc2d(wq_sc), sc2d(wfa_sc), sc2d(wb_sc), sc2d(wo_sc), sc2d(wga_sc),
            x_sc_in, 0,
            out=out_local_buf,
            comm=comm,
        )

    # Hot-switch active sequence counts per rank in-place without re-capturing NPUGraph
    per_rank_valid_next = [12, 16, 8, 15, 9, 14, 11, 13]
    slots_next, hist_next, pend_next = _make_rank_ordered_metadata(per_rank_valid_next, B_local, dev)
    slots.copy_(slots_next)
    history.copy_(hist_next)
    pending.copy_(pend_next)

    g.replay()
    torch.npu.synchronize()

    my_vc = per_rank_valid_next[rank]
    hole_max = float(out_graph.view(B_local, T, H)[my_vc:].abs().max().item()) if my_vc < B_local else 0.0
    assert out_eager.data_ptr() == out_local_buf.data_ptr() and out_graph.data_ptr() == out_local_buf.data_ptr()
    assert hole_max == 0.0 and torch.isfinite(out_eager).all() and torch.isfinite(out_graph).all()

    comm.close()
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print(
            f"[PASS] MegaKDA v6.6-RC13-S4D 8-card KDA-TP example ({mode_str}, input={args.input_mode}): "
            f"NPUGraph hot-switch hole_max={hole_max}"
        )


if __name__ == "__main__":
    main()
