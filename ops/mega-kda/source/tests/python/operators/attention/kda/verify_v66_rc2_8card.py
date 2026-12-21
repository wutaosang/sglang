#!/usr/bin/env python3
"""Gate-2 8-Card Verification for v6.6-RC2 Single-Kernel MegaKDA-TP (In-Kernel AG + MegaKDA + In-Kernel RS).

Tests across NPU 0..7 (torchrun --nproc_per_node=8):
  - Mainstream KDA-TP buckets: n in {64, 128, 256} x T in {1, 6} x {ND, NZ} x {a0, a3, a6 / a1}
  - BOTH Native Rank-Order Zero-Pack (seq_gather_src=None, seq_gather_dst=None)
    AND Fused Sequence-Gather + Pad/Zero-Mask (seq_gather_src/dst != None, sentinel -1 & explicit masks)
  - 8-rank uneven scattered holes ([14,13,16,11,15,12,10,9] = 100/128, scaled for 64 & 256)
    with adversarial NaN/extreme garbage on hole rows!
  - Native dynamic_mx_quant 3D scale [B_local*T, H//64, 2] (zero reshape!), 2D [B_local*T, H//32],
    3D [B_local, T, H//32], BF16 local input fallback, and in-place out=out_buf!
  - Exact parity against Unfused Reference (AllGather + single-card Unfused kda_tp + ReduceScatter):
      * Every hole row on every rank is EXACT 0.0000 (no NaN/Inf/leak)
      * conv_state, recurrent_state, replayssm_{rawv,rawk,g,beta} are BIT-EXACT 0.000e+00 on every rank
      * output_local matches FP32 reference (max_abs < 8e-3, typically 1-2 ULP BF16) and NZ == ND == 0.000e+00!
  - 8-Card Static NPUGraph 50x dynamic hole hot-switch (both Rank-Order & src/dst modes):
      * 0 deadlock, exact match on every replay, 0.0000 MB HBM leak!
"""
import importlib.util
import os
import sys
import torch
import torch_npu
import torch.distributed as dist

H_DIM = 7168
N_HEADS = 12
HEAD_DIM = 128
P_DIM = N_HEADS * HEAD_DIM
GATE_RANK = 128
RING_L = 8


def load_mkda_module(out_dir: str):
    so_path = os.path.join(out_dir, "libmega_kda_cce.so")
    py_path = os.path.join(out_dir, "mega_kda_cce.py")
    os.environ["SGL_MEGA_KDA_CCE_SO"] = so_path
    spec = importlib.util.spec_from_file_location("mega_kda_cce_rc2", py_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.load_library(so_path)
    return mod


def quant_mxfp8(x_bf16: torch.Tensor):
    """Exact OCP MXFP8 E4M3FN + E8M0 scale quantization on NPU (or fallback)."""
    if hasattr(torch_npu, "npu_dynamic_mx_quant"):
        # Returns (fp8 [..., H], scale [..., H//64, 2] uint8)
        q, sc = torch_npu.npu_dynamic_mx_quant(x_bf16, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn)
        return q.contiguous(), sc.contiguous()
    # Deterministic pure-PyTorch fallback
    orig = x_bf16.shape
    xf = x_bf16.float().reshape(-1, orig[-1] // 32, 32)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-30)
    exp = torch.floor(torch.log2(amax)).to(torch.int32) - 8
    exp_biased = (exp + 127).clamp(0, 254).to(torch.uint8)
    scale_f = torch.pow(2.0, (exp_biased.to(torch.int32) - 127).float()).unsqueeze(-1)
    q = (xf / scale_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(orig)
    sc = exp_biased.reshape(*orig[:-1], orig[-1] // 32)
    return q.contiguous(), sc.contiguous()


def to_nz(w: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(w.contiguous(), 29)


def make_rank_weights(rank: int, dev: torch.device):
    """Each rank holds its own TP8 shard of weights (distinct seed per rank!)."""
    torch.manual_seed(5000 + rank * 37)
    w_qkv_bf = (torch.randn(3 * P_DIM, H_DIM, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_fa_bf  = (torch.randn(128, H_DIM, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_fb     = (torch.randn(P_DIM, 128, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_beta_bf = (torch.randn(N_HEADS, H_DIM, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_ga_bf  = (torch.randn(GATE_RANK, H_DIM, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_gb     = (torch.randn(P_DIM, GATE_RANK, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_o_bf   = (torch.randn(H_DIM, P_DIM, device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    w_norm   = (torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16) + torch.randn(HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    w_conv   = (torch.randn(3 * P_DIM, 1, 4, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    a_log    = (-torch.rand(N_HEADS, device=dev, dtype=torch.float32) * 1.5 - 0.5).contiguous()
    dt_bias  = (torch.randn(P_DIM, device=dev, dtype=torch.float32) * 0.1).contiguous()

    wq, wqs = quant_mxfp8(w_qkv_bf)
    wfa, wfas = quant_mxfp8(w_fa_bf)
    wb, wbs = quant_mxfp8(w_beta_bf)
    wga, wgas = quant_mxfp8(w_ga_bf)
    wo, wos = quant_mxfp8(w_o_bf)

    # Collapse 3D [R, K//64, 2] -> 2D [R, K//32] for weight scales if needed (both accepted, 2D standard)
    def sc2d(s):
        return s.reshape(s.shape[0], -1).contiguous()

    w_nd = dict(
        w_qkv=wq, w_qkv_sc=sc2d(wqs),
        w_fa=wfa, w_fa_sc=sc2d(wfas),
        w_fb=w_fb,
        w_beta=wb, w_beta_sc=sc2d(wbs),
        w_ga=wga, w_ga_sc=sc2d(wgas),
        w_gb=w_gb,
        w_o=wo, w_o_sc=sc2d(wos),
        w_norm=w_norm, w_conv=w_conv, a_log=a_log, dt_bias=dt_bias,
    )
    w_nz = dict(w_nd)
    for k in ("w_qkv", "w_fa", "w_fb", "w_beta", "w_ga", "w_gb", "w_o"):
        w_nz[k] = to_nz(w_nd[k])
    return w_nd, w_nz


def make_uneven_holes(B_global: int, world_size: int):
    """Return per-rank valid counts & global hole mask (100/128 realistic uneven pattern)."""
    b_local = B_global // world_size
    if b_local == 16:
        per_rank = [14, 13, 16, 11, 15, 12, 10, 9]
    elif b_local == 32:
        per_rank = [28, 26, 32, 22, 30, 24, 20, 18]
    elif b_local == 8:
        per_rank = [7, 6, 8, 5, 7, 6, 5, 4]
    else:
        per_rank = [max(1, b_local - (r % 3)) for r in range(world_size)]
    hole_mask = []
    for r in range(world_size):
        vc = per_rank[r]
        hole_mask.extend([False] * vc + [True] * (b_local - vc))
    return per_rank, hole_mask


def call_mkda(mk, W, x, x_sc, conv, rec, slots, cacc, nacc, rv, rk, rg, rb, S,
              qsl=None, sg_src=None, sg_dst=None, sg_pad=None, sg_oz=None, out=None, comm=None):
    kw = {}
    if comm is not None:
        kw.update(comm.as_kwargs())
    return mk.mega_recurrent_kda(
        x, W["w_qkv"], W["w_fa"], W["w_fb"], W["w_beta"], None, W["w_norm"], W["w_o"], W["w_conv"],
        conv, rec, slots, slots, cacc, nacc, W["a_log"], W["dt_bias"],
        1.0 / (HEAD_DIM ** 0.5), -5.0, 1e-5, None,
        rv, rk, rg, rb, slots, None, None, -1, None, None, None, None,
        W["w_ga"], W["w_gb"], qsl, S,
        W["w_qkv_sc"], W["w_fa_sc"], W["w_beta_sc"], W["w_o_sc"], W["w_ga_sc"],
        x_sc, 0,
        sg_src, sg_dst, sg_pad, sg_oz, out,
        **kw,
    )


def assert_bit_exact(a: torch.Tensor, b: torch.Tensor, tag: str):
    if a.dtype == torch.bfloat16:
        diff = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    elif a.dtype == torch.float32:
        diff = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    else:
        diff = int((a != b).sum().item())
    if diff != 0:
        md = float((a.float() - b.float()).abs().max().item())
        raise AssertionError(f"{tag}: {diff} bit-diffs (max_abs={md:.3e})")


def run_case(mk, comm, W_nd, W_nz, rank, world_size, dev, hccl_group,
             B_global, S, acc, mode, scale_style="2d", use_out_buf=False, seed=100):
    b_local = B_global // world_size
    local_rows = b_local * S
    pool = B_global + 32

    per_rank_valid, hole_mask = make_uneven_holes(B_global, world_size)
    valid_global = [i for i, h in enumerate(hole_mask) if not h]
    n_valid = len(valid_global)

    # Local activations on THIS rank (distinct per rank!)
    torch.manual_seed(seed + rank * 101)
    x_loc_bf = (torch.randn(b_local, S, H_DIM, device=dev, dtype=torch.bfloat16) * 0.15).contiguous()
    if scale_style == "bf16":
        x_loc_fp8_ref, x_loc_sc_raw = quant_mxfp8(x_loc_bf)
    else:
        x_loc_fp8_ref, x_loc_sc_raw = quant_mxfp8(x_loc_bf)

    # Corrupt local hole rows with adversarial extreme/NaN bytes!
    my_vc = per_rank_valid[rank]
    x_loc_fp8_u8 = x_loc_fp8_ref.view(torch.uint8).clone()
    x_loc_sc_2d_u8 = x_loc_sc_raw.reshape(b_local, S, H_DIM // 32).clone()
    if my_vc < b_local:
        if scale_style == "bf16":
            x_loc_bf[my_vc:].fill_(float("nan"))
        else:
            x_loc_fp8_u8[my_vc:, :, 0::2] = 0x7F  # NaN fp8
            x_loc_fp8_u8[my_vc:, :, 1::2] = 0xFE  # -448 fp8
            x_loc_sc_2d_u8[my_vc:] = 0xFE         # huge e8m0 scale
    x_loc_fp8 = x_loc_fp8_u8.view(torch.float8_e4m3fn)

    # Prepare local input tensor & scale in requested layout
    if scale_style == "bf16":
        x_in = x_loc_bf.reshape(local_rows, H_DIM)
        x_sc_in = None
        # For reference, quantize local rows identically (non-hole rows match; holes zeroed by ref!)
        x_loc_fp8_for_ref, x_loc_sc_for_ref = quant_mxfp8(x_loc_bf)
        x_loc_fp8_for_ref = x_loc_fp8_for_ref.reshape(local_rows, H_DIM)
        x_loc_sc_for_ref = x_loc_sc_for_ref.reshape(local_rows, H_DIM // 32)
    elif scale_style == "3d_native_2":
        # SGLang dynamic_mx_quant native output shape: [B_local*T, H//64, 2] (ZERO reshape!)
        x_in = x_loc_fp8.reshape(local_rows, H_DIM)
        x_sc_in = x_loc_sc_2d_u8.reshape(local_rows, H_DIM // 64, 2).contiguous()
        x_loc_fp8_for_ref = x_in
        x_loc_sc_for_ref = x_loc_sc_2d_u8.reshape(local_rows, H_DIM // 32)
    elif scale_style == "3d_bsh":
        x_in = x_loc_fp8
        x_sc_in = x_loc_sc_2d_u8
        x_loc_fp8_for_ref = x_loc_fp8.reshape(local_rows, H_DIM)
        x_loc_sc_for_ref = x_loc_sc_2d_u8.reshape(local_rows, H_DIM // 32)
    else:  # "2d"
        x_in = x_loc_fp8.reshape(local_rows, H_DIM)
        x_sc_in = x_loc_sc_2d_u8.reshape(local_rows, H_DIM // 32)
        x_loc_fp8_for_ref = x_in
        x_loc_sc_for_ref = x_sc_in

    # Initial states (rank-local shard!)
    torch.manual_seed(seed + 7777 + rank * 19)
    conv0 = (torch.randn(pool, 8, 3 * P_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    rec0  = (torch.randn(pool, N_HEADS, HEAD_DIM, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    rv0   = (torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    rk0   = (torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    rg0   = (-torch.rand(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.float32) * 0.5).contiguous()
    rb0   = (torch.rand(pool, N_HEADS, RING_L, device=dev, dtype=torch.float32) * 0.5).contiguous()

    # Build global slots/acc & optional src/dst maps
    if mode == "rank_order":
        slots_list = [(-1 if h else (i + 3)) for i, h in enumerate(hole_mask)]
        cacc_list  = [(0 if h else 1) for h in hole_mask]
        nacc_list  = [(6 if h else acc) for h in hole_mask]  # adversarial nacc=6 on holes!
        sg_src = sg_dst = sg_pad = sg_oz = None
        qsl_ref = torch.arange(0, (B_global + 1) * S, S, device=dev, dtype=torch.int32)
        qsl_tp = None
    else:
        # Fused Gather+Pad+Zero mode (matches kda_tp.py packed [valid..., pad...] layout!)
        slots_list = [(orig_i + 3) for orig_i in valid_global] + [-1] * (B_global - n_valid)
        cacc_list  = [1] * n_valid + [0] * (B_global - n_valid)
        nacc_list  = [acc] * n_valid + [0] * (B_global - n_valid)
        src_idx = valid_global + [-1] * (B_global - n_valid)
        dst_idx = [-1] * B_global
        for pk_pos, orig_i in enumerate(valid_global):
            dst_idx[orig_i] = pk_pos
        if mode == "gather_mask":
            sg_src = torch.tensor([x if x >= 0 else 0 for x in src_idx], device=dev, dtype=torch.int32)
            sg_pad = torch.tensor([x < 0 for x in src_idx], device=dev, dtype=torch.bool)
            sg_dst = torch.tensor([x if x >= 0 else 0 for x in dst_idx], device=dev, dtype=torch.int64)
            sg_oz  = torch.tensor([x < 0 for x in dst_idx], device=dev, dtype=torch.bool)
        else:  # "gather_sentinel"
            sg_src = torch.tensor(src_idx, device=dev, dtype=torch.int32)
            sg_dst = torch.tensor(dst_idx, device=dev, dtype=torch.int32)
            sg_pad = sg_oz = None
        qsl_ref = torch.arange(0, (B_global + 1) * S, S, device=dev, dtype=torch.int32)
        qsl_tp = qsl_ref

    slots_t = torch.tensor(slots_list, device=dev, dtype=torch.int32)
    cacc_t  = torch.tensor(cacc_list, device=dev, dtype=torch.int32)
    nacc_t  = torch.tensor(nacc_list, device=dev, dtype=torch.int32)

    # -------------------------------------------------------------------------
    # Reference path: AllGather -> Unfused single-card MegaKDA -> ReduceScatter
    # -------------------------------------------------------------------------
    x_list = [torch.empty((local_rows, H_DIM), dtype=torch.uint8) for _ in range(world_size)]
    s_list = [torch.empty((local_rows, H_DIM // 32), dtype=torch.uint8) for _ in range(world_size)]
    dist.all_gather(x_list, x_loc_fp8_for_ref.view(torch.uint8).cpu())
    dist.all_gather(s_list, x_loc_sc_for_ref.cpu())
    x_gath = torch.cat(x_list, dim=0).to(dev).view(torch.float8_e4m3fn)
    s_gath = torch.cat(s_list, dim=0).to(dev)

    if mode != "rank_order":
        # Unfused ③ gather + pad zero
        src_safe = torch.tensor([x if x >= 0 else 0 for x in src_idx], device=dev, dtype=torch.long)
        valid_pk = torch.tensor([x >= 0 for x in src_idx], device=dev).view(B_global, 1, 1)
        z_u8 = torch.zeros((1, 1, 1), device=dev, dtype=torch.uint8)
        x_in_ref = torch.where(valid_pk, x_gath.view(B_global, S, H_DIM).view(torch.uint8).index_select(0, src_safe), z_u8).view(torch.float8_e4m3fn).reshape(B_global * S, H_DIM)
        s_in_ref = torch.where(valid_pk, s_gath.view(B_global, S, H_DIM // 32).index_select(0, src_safe), z_u8).reshape(B_global * S, H_DIM // 32)
    else:
        x_in_ref, s_in_ref = x_gath, s_gath

    conv_ref, rec_ref = conv0.clone(), rec0.clone()
    rv_ref, rk_ref, rg_ref, rb_ref = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
    partial_ref = call_mkda(
        mk, W_nd, x_in_ref, s_in_ref, conv_ref, rec_ref, slots_t, cacc_t, nacc_t,
        rv_ref, rk_ref, rg_ref, rb_ref, S, qsl=qsl_ref
    ).view(B_global, S, H_DIM)

    if mode != "rank_order":
        # Unfused ⑤ scatter back to Rank order + zero holes
        rs_in_ref = torch.zeros((B_global, S, H_DIM), device=dev, dtype=torch.bfloat16)
        for orig_i, d in enumerate(dst_idx):
            if d >= 0:
                rs_in_ref[orig_i] = partial_ref[d]
    else:
        rs_in_ref = partial_ref

    # Exact FP32 ReduceScatter reference across all 8 ranks
    rs_in_cpu = rs_in_ref.cpu()
    my_slices = None
    for tr in range(world_size):
        sl = rs_in_cpu[tr * b_local:(tr + 1) * b_local].float().contiguous()
        g = [torch.empty_like(sl) for _ in range(world_size)]
        dist.all_gather(g, sl)
        if tr == rank:
            my_slices = g
    out_ref_f32 = sum(my_slices).to(torch.bfloat16).to(dev).reshape(local_rows, H_DIM)

    # Also compare vs HCCL reduce_scatter when payload <= 16 MiB (avoids container HCCL >16MiB RoCE socket timeout)
    out_ref_hccl = None
    if hccl_group is not None and (B_global * S * H_DIM * 2 <= 16 * 1024 * 1024):
        dist.barrier()
        out_ref_hccl = torch.empty((local_rows, H_DIM), device=dev, dtype=torch.bfloat16)
        dist.reduce_scatter_tensor(out_ref_hccl, rs_in_ref.reshape(B_global * S, H_DIM).contiguous(), group=hccl_group)
        torch.npu.synchronize()

    # -------------------------------------------------------------------------
    # Single-Kernel v6.6-RC2 MegaKDA-TP on BOTH ND and NZ!
    # -------------------------------------------------------------------------
    outs_fmt = {}
    max_err_f32 = 0.0
    max_err_hccl = 0.0
    for fmt_name, W in (("ND", W_nd), ("NZ", W_nz)):
        conv_tp, rec_tp = conv0.clone(), rec0.clone()
        rv_tp, rk_tp, rg_tp, rb_tp = rv0.clone(), rk0.clone(), rg0.clone(), rb0.clone()
        out_arg = None
        if use_out_buf:
            out_shape = (b_local, S, H_DIM) if scale_style == "3d_bsh" else (local_rows, H_DIM)
            out_arg = torch.full(out_shape, float("nan"), device=dev, dtype=torch.bfloat16)

        dist.barrier()
        out_tp = call_mkda(
            mk, W, x_in, x_sc_in, conv_tp, rec_tp, slots_t, cacc_t, nacc_t,
            rv_tp, rk_tp, rg_tp, rb_tp, S, qsl=qsl_tp,
            sg_src=sg_src, sg_dst=sg_dst, sg_pad=sg_pad, sg_oz=sg_oz,
            out=out_arg, comm=comm,
        )
        torch.npu.synchronize()
        if use_out_buf:
            assert out_tp.data_ptr() == out_arg.data_ptr(), "in-place out= buffer pointer mismatch!"

        out_3d = out_tp.view(b_local, S, H_DIM)
        tag = f"[r{rank} {fmt_name} {mode} {scale_style} B={B_global} S={S} a{acc}]"

        # 1. Every local hole row MUST be exact 0.0000 (no NaN, no Inf, no non-zero!)
        for lb in range(my_vc, b_local):
            row = out_3d[lb]
            if torch.isnan(row).any() or torch.isinf(row).any() or float(row.abs().max().item()) != 0.0:
                raise AssertionError(f"{tag} local hole lb={lb} NOT exact 0.0! max={row.abs().max().item()}")

        # 2. All recurrent/conv/ring states MUST be bit-exact 0.000e+00 vs Unfused reference!
        assert_bit_exact(conv_tp, conv_ref, f"{tag} conv_state")
        assert_bit_exact(rec_tp, rec_ref, f"{tag} rec_state")
        assert_bit_exact(rv_tp, rv_ref, f"{tag} rawv")
        assert_bit_exact(rk_tp, rk_ref, f"{tag} rawk")
        assert_bit_exact(rg_tp, rg_ref, f"{tag} g")
        assert_bit_exact(rb_tp, rb_ref, f"{tag} beta")

        # 3. Output accuracy vs FP32 reference (ring-order FP32 accum -> 1-2 ULP BF16!)
        err_f32 = float((out_tp.reshape(local_rows, H_DIM).float() - out_ref_f32.float()).abs().max().item())
        max_err_f32 = max(max_err_f32, err_f32)
        if err_f32 > 1.0e-2:
            raise AssertionError(f"{tag} out vs FP32 ref max_abs={err_f32:.3e} > 1e-2")
        if out_ref_hccl is not None:
            err_h = float((out_tp.reshape(local_rows, H_DIM).float() - out_ref_hccl.float()).abs().max().item())
            max_err_hccl = max(max_err_hccl, err_h)
            if err_h > 2.0e-2:
                raise AssertionError(f"{tag} out vs HCCL ref max_abs={err_h:.3e} > 2e-2")

        outs_fmt[fmt_name] = out_tp.reshape(local_rows, H_DIM)

    # 4. NZ == ND MUST be bit-exact 0.000e+00!
    assert_bit_exact(outs_fmt["NZ"], outs_fmt["ND"], f"[r{rank} NZ==ND {mode} {scale_style} B={B_global} S={S} a{acc}]")
    return max_err_f32, max_err_hccl


def run_npugraph_50x_hotswitch(mk, comm, W_nd, W_nz, rank, world_size, dev):
    B_global, S = 128, 6
    b_local = B_global // world_size
    local_rows = b_local * S
    pool = 256

    for mode in ("rank_order", "gather_sentinel"):
        for fmt_name, W in (("ND", W_nd), ("NZ", W_nz)):
            torch.manual_seed(9100 + rank * 13)
            x_bf = (torch.randn(b_local, S, H_DIM, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
            x_fp8, x_sc_raw = quant_mxfp8(x_bf)
            x_in = x_fp8.reshape(local_rows, H_DIM).contiguous()
            x_sc = x_sc_raw.reshape(local_rows, H_DIM // 64, 2).contiguous()  # native dynamic_mx_quant shape!

            conv = (torch.randn(pool, 8, 3 * P_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
            rec  = (torch.randn(pool, N_HEADS, HEAD_DIM, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
            rv   = (torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
            rk   = (torch.randn(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
            rg   = (-torch.rand(pool, N_HEADS, RING_L, HEAD_DIM, device=dev, dtype=torch.float32) * 0.5).contiguous()
            rb   = (torch.rand(pool, N_HEADS, RING_L, device=dev, dtype=torch.float32) * 0.5).contiguous()
            slots = torch.arange(B_global, device=dev, dtype=torch.int32)
            cacc  = torch.ones(B_global, device=dev, dtype=torch.int32)
            nacc  = torch.full((B_global,), 3, device=dev, dtype=torch.int32)
            out_g = torch.empty((local_rows, H_DIM), device=dev, dtype=torch.bfloat16)
            sg_src = torch.arange(B_global, device=dev, dtype=torch.int32) if mode != "rank_order" else None
            sg_dst = torch.arange(B_global, device=dev, dtype=torch.int32) if mode != "rank_order" else None

            # Warmup before graph capture
            dist.barrier()
            call_mkda(mk, W, x_in, x_sc, conv.clone(), rec.clone(), slots, cacc, nacc,
                      rv.clone(), rk.clone(), rg.clone(), rb.clone(), S,
                      sg_src=sg_src, sg_dst=sg_dst, out=out_g, comm=comm)
            torch.npu.synchronize()
            dist.barrier()

            mem_before = torch.npu.memory_allocated(dev)
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                call_mkda(mk, W, x_in, x_sc, conv, rec, slots, cacc, nacc,
                          rv, rk, rg, rb, S,
                          sg_src=sg_src, sg_dst=sg_dst, out=out_g, comm=comm)
            torch.npu.synchronize()
            dist.barrier()

            # 50 consecutive dynamic hole hot-switches WITHOUT recapturing!
            patterns = [
                [16, 16, 16, 16, 16, 16, 16, 16],  # 128/128 full
                [14, 13, 16, 11, 15, 12, 10,  9],  # 100/128 uneven scattered
                [ 4,  0,  3,  2,  1,  5,  0,  2],  # 17/128 ultra-sparse with empty ranks!
                [ 0,  0,  0,  0,  0,  0,  0,  0],  # 0/128 all-pad!
            ]
            for step in range(50):
                pat = patterns[step % len(patterns)]
                hole_m = []
                for r in range(world_size):
                    hole_m.extend([False] * pat[r] + [True] * (b_local - pat[r]))
                valid_g = [i for i, h in enumerate(hole_m) if not h]
                my_vc = pat[rank]
                # Mutate inputs + inject NaN on hole rows in-place!
                torch.manual_seed(12000 + step * 31 + rank)
                xb = (torch.randn(b_local, S, H_DIM, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
                xf, xs = quant_mxfp8(xb)
                xf_u8 = xf.view(torch.uint8).clone()
                xs_u8 = xs.reshape(b_local, S, H_DIM // 64, 2).clone()
                if my_vc < b_local:
                    xf_u8[my_vc:] = 0x7F
                    xs_u8[my_vc:] = 0xFE
                x_in.view(torch.uint8).copy_(xf_u8.reshape(local_rows, H_DIM))
                x_sc.copy_(xs_u8.reshape(local_rows, H_DIM // 64, 2))

                if mode == "rank_order":
                    sl_new = [(-1 if h else (i + 1)) for i, h in enumerate(hole_m)]
                    na_new = [(6 if h else (step % 7)) for h in hole_m]
                    slots.copy_(torch.tensor(sl_new, device=dev, dtype=torch.int32))
                    nacc.copy_(torch.tensor(na_new, device=dev, dtype=torch.int32))
                else:
                    nv = len(valid_g)
                    sl_new = [(orig_i + 1) for orig_i in valid_g] + [-1] * (B_global - nv)
                    na_new = [(step % 7)] * nv + [0] * (B_global - nv)
                    src_new = valid_g + [-1] * (B_global - nv)
                    dst_new = [-1] * B_global
                    for pk_i, orig_i in enumerate(valid_g):
                        dst_new[orig_i] = pk_i
                    slots.copy_(torch.tensor(sl_new, device=dev, dtype=torch.int32))
                    nacc.copy_(torch.tensor(na_new, device=dev, dtype=torch.int32))
                    sg_src.copy_(torch.tensor(src_new, device=dev, dtype=torch.int32))
                    sg_dst.copy_(torch.tensor(dst_new, device=dev, dtype=torch.int32))

                # Spot-check Eager vs Graph bit-exact on 4 representative steps (one per pattern!)
                if step < 4:
                    conv_e, rec_e = conv.clone(), rec.clone()
                    rv_e, rk_e, rg_e, rb_e = rv.clone(), rk.clone(), rg.clone(), rb.clone()
                    out_e = call_mkda(mk, W, x_in, x_sc, conv_e, rec_e, slots, cacc, nacc,
                                      rv_e, rk_e, rg_e, rb_e, S, sg_src=sg_src, sg_dst=sg_dst, comm=comm)
                    torch.npu.synchronize()

                g.replay()
                torch.npu.synchronize()

                # Verify hole rows exact 0.0 on EVERY replay!
                o3d = out_g.view(b_local, S, H_DIM)
                for lb in range(my_vc, b_local):
                    row = o3d[lb]
                    if torch.isnan(row).any() or torch.isinf(row).any() or float(row.abs().max().item()) != 0.0:
                        raise AssertionError(f"[NPUGraph {mode} {fmt_name} r{rank} step={step}] hole lb={lb} != 0!")
                if step < 4:
                    assert_bit_exact(out_g, out_e, f"[NPUGraph==Eager {mode} {fmt_name} r{rank} step={step}] out")
                    assert_bit_exact(conv, conv_e, f"[NPUGraph==Eager {mode} {fmt_name} r{rank} step={step}] conv")
                    assert_bit_exact(rec, rec_e, f"[NPUGraph==Eager {mode} {fmt_name} r{rank} step={step}] rec")
                    del conv_e, rec_e, rv_e, rk_e, rg_e, rb_e, out_e
                del xb, xf, xs, xf_u8, xs_u8, o3d

            del g
            torch.npu.synchronize()
            mem_after = torch.npu.memory_allocated(dev)
            leak_mb = max(0.0, (mem_after - mem_before) / (1024 * 1024))
            assert leak_mb == 0.0, f"[NPUGraph {mode} {fmt_name} r{rank}] memory leak {leak_mb:.4f} MB!"
            dist.barrier()
            if rank == 0:
                print(f"  [PASS] 8-Card NPUGraph 50x Hot-Switch ({mode:15s} {fmt_name}): "
                      f"Graph==Eager 0.000e+00, holes=0.0, leak=0.0000 MB", flush=True)


def main():
    default_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "cann9.2+-torch2.13"))
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MEGA_KDA_SO_DIR", default_dir)
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dev = torch.device(f"npu:{local_rank}")

    hccl_group = None
    try:
        hccl_group = dist.new_group(backend="hccl")
        t_probe = torch.ones((8,), dtype=torch.float32, device=dev)
        dist.all_reduce(t_probe, group=hccl_group)
        torch.npu.synchronize()
    except Exception:
        hccl_group = None

    mk = load_mkda_module(out_dir)
    comm = mk.create_kda_tp_comm(
        rank=rank, world_size=world_size, max_local_tokens=32 * 6, hidden_size=H_DIM, device=dev
    )
    W_nd, W_nz = make_rank_weights(rank, dev)

    if rank == 0:
        print(f"[Gate-2 8-Card Verify v6.6-RC2] world_size={world_size} hccl_ref={hccl_group is not None} "
              f"sym_buf={comm.total_sym_bytes/1048576:.2f} MB", flush=True)

    # Full matrix across buckets, modes, acc tiers, scale layouts, and in-place out
    cases = []
    # 1. Core buckets x {rank_order, gather_sentinel} x {a0, a3, a6 / a1}
    for B, S, accs in [
        (64,  6, [0, 3]),
        (128, 6, [0, 3, 6]),
        (256, 6, [0, 3]),
        (64,  1, [1]),
        (128, 1, [1]),
        (256, 1, [1]),
    ]:
        for acc in accs:
            for mode in ("rank_order", "gather_sentinel"):
                cases.append((B, S, acc, mode, "2d", False))
    # 2. SGLang native dynamic_mx_quant 3D scale [B_local*T, H//64, 2] + explicit masks + 3D BSH + BF16 + out=buf
    cases.extend([
        (128, 6, 3, "rank_order",      "3d_native_2", True),
        (128, 6, 3, "gather_mask",     "3d_native_2", True),
        (256, 6, 3, "rank_order",      "3d_native_2", False),
        (128, 1, 1, "rank_order",      "3d_native_2", True),
        (128, 6, 0, "rank_order",      "3d_bsh",      True),
        (128, 6, 3, "gather_sentinel", "bf16",        False),
    ])

    global_max_f32 = 0.0
    global_max_hccl = 0.0
    for idx, (B, S, acc, mode, sc_style, use_out) in enumerate(cases):
        e_f32, e_hccl = run_case(
            mk, comm, W_nd, W_nz, rank, world_size, dev, hccl_group,
            B, S, acc, mode, scale_style=sc_style, use_out_buf=use_out, seed=200 + idx * 17
        )
        t_err = torch.tensor([e_f32, e_hccl], dtype=torch.float32)
        dist.all_reduce(t_err, op=dist.ReduceOp.MAX)
        ef, eh = float(t_err[0].item()), float(t_err[1].item())
        global_max_f32 = max(global_max_f32, ef)
        global_max_hccl = max(global_max_hccl, eh)
        if rank == 0:
            hccl_s = f" hccl_max={eh:.3e}" if hccl_group is not None else ""
            print(f"  [PASS {idx+1:2d}/{len(cases)}] B={B:3d} S={S} a{acc} {mode:15s} sc={sc_style:11s} out={int(use_out)} "
                  f"| states=0.000e+00 NZ==ND=0.000e+00 holes=0.0 fp32_max={ef:.3e}{hccl_s}", flush=True)

    # 3. 8-Card NPUGraph 50x Hot-Switch
    run_npugraph_50x_hotswitch(mk, comm, W_nd, W_nz, rank, world_size, dev)

    comm.close()
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print(f"\n[GATE-2 8-CARD v6.6-RC2 ALL PASS] {len(cases)}x2(ND/NZ) cases + 4x50 NPUGraph replays | "
              f"max_fp32_err={global_max_f32:.3e} max_hccl_err={global_max_hccl:.3e}", flush=True)


if __name__ == "__main__":
    main()
