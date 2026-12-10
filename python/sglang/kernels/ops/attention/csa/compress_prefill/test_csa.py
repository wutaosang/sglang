"""Golden reference & msprof_detail benchmark for full-in-kernel CSA Compressor (weight_dtype=0/1)."""

import torch
import torch.nn.functional as F
import torch_npu

H_DIM = 7168
R_RATIO = 2
PAGE_SIZE = 128
PEAK_BF16 = 432.54   # 32-core Ascend 9582 BF16 TFLOPS
PEAK_MXFP8 = 865.08  # 32-core Ascend 9582 MXFP8 TFLOPS


def encode_mxfp8_ref(x_bf16: torch.Tensor, stride_bytes: int) -> torch.Tensor:
    """Exact updated §15.2 reference (deepinfer 950DT): amax32 = max(amax, 1e-4), zero -> scale_byte=105."""
    orig_shape = x_bf16.shape
    D = orig_shape[-1]
    n_groups = D // 32
    x = x_bf16.to(torch.bfloat16).float().reshape(-1, n_groups, 32)
    rows = x.shape[0]
    amax = x.abs().amax(dim=-1).clamp(min=1e-4)  # [rows, n_groups]
    bits = (amax / 448.0).view(torch.int32)
    code = (((bits + 0x007FFFFF) >> 23)).clamp(0, 254)
    scale_byte = code.to(torch.uint8)
    inv_scale = torch.pow(2.0, (127 - code).float()).unsqueeze(-1)
    q_fp8 = (x * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch.zeros((rows, stride_bytes), dtype=torch.uint8, device=x.device)
    out[:, :D] = q_fp8.reshape(rows, D).view(torch.uint8)
    out[:, D : D + n_groups] = scale_byte
    return out.reshape(*orig_shape[:-1], stride_bytes)


def quantize_mxfp8_matrix(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] BF16 -> (fp8_e4m3fn [M, K], uint8 UE8M0 [M, K//32]) per §15.2."""
    M, K = x_bf16.shape
    n_g = K // 32
    x = x_bf16.float().reshape(M, n_g, 32)
    amax = x.abs().amax(dim=-1).clamp(min=1e-4)
    bits = (amax / 448.0).view(torch.int32)
    code = (((bits + 0x007FFFFF) >> 23)).clamp(0, 254)
    inv_scale = torch.pow(2.0, (127 - code).float()).unsqueeze(-1)
    q = (x * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(M, K)
    return q, code.to(torch.uint8)


def dequantize_mxfp8_matrix(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    M, K = q.shape
    n_g = K // 32
    scale = torch.pow(2.0, (s.to(torch.int32) - 127).float()).unsqueeze(-1)
    return (q.float().reshape(M, n_g, 32) * scale).reshape(M, K)


def decode_mxfp8_ref(buf: torch.Tensor, D: int) -> torch.Tensor:
    orig_shape = buf.shape
    n_groups = D // 32
    flat = buf.reshape(-1, orig_shape[-1])
    data = flat[:, :D].contiguous().view(torch.float8_e4m3fn).float().reshape(-1, n_groups, 32)
    sb = flat[:, D : D + n_groups].to(torch.int32)
    scale = torch.pow(2.0, (sb - 127).float()).unsqueeze(-1)
    return (data * scale).reshape(*orig_shape[:-1], D)


def rmsnorm_bf16_ref(z_fp32: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    inv = torch.rsqrt(z_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (z_fp32 * inv * norm_w.float()).to(torch.bfloat16)


def compress_ref(
    x, cu_seqlens, start_pos, wkv, wgate, ape, norm_w,
    state_cache, state_indices, slot, comp_cache,
    D_c: int, weight_dtype: int = 1, norm_eps: float = 1e-6,
    seqused=None, kv_fun_ring_cache=None,
    x_scale=None, wkv_scale=None, wgate_scale=None,
):
    """Exact full-FP32-intermediate reference for weight_dtype=0 (BF16) and weight_dtype=1 (MXFP8)."""
    is_main = (D_c == 512)
    stride = 528 if D_c == 512 else 144
    pool_size = int(state_cache.shape[1])
    B = start_pos.shape[0]
    T_tot = x.shape[0]
    dev = x.device
    if weight_dtype == 1:
        xf = dequantize_mxfp8_matrix(x, x_scale)
        wkv_f = dequantize_mxfp8_matrix(wkv, wkv_scale)
        wgt_f = dequantize_mxfp8_matrix(wgate, wgate_scale)
    else:
        xf, wkv_f, wgt_f = x.float(), wkv.float(), wgate.float()
    # Full FP32 intermediate (no intermediate BF16 round!)
    kv_all = F.linear(xf, wkv_f)
    gt_all = F.linear(xf, wgt_f)
    raw_idx = torch.full((T_tot, 3), -1, dtype=torch.int32, device=dev) if is_main else None
    kv_raw = torch.zeros((T_tot, D_c), dtype=torch.bfloat16, device=dev) if (is_main and weight_dtype == 0) else None
    work_state = state_cache.clone()

    for b in range(B):
        row = int(state_indices[b].item())
        if row < 0:
            continue
        s = int(start_pos[b].item())
        c0, c1 = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
        q = c1 - c0
        u = int(seqused[b].item()) if seqused is not None else q
        h = min(s, 2)
        if is_main:
            ob = max(s - 2, 0)
            if h > 0:
                hist_raw = kv_fun_ring_cache[b, (s - h - ob) : (s - ob)].clone()
                kv_fun_ring_cache[b, 0:h].copy_(hist_raw)
        j = 0
        for lp in range(u):
            p, t = s + lp, c0 + lp
            cur = torch.cat([kv_all[t], gt_all[t]], dim=-1)
            if p % 2 == 1:
                ks, gs = [], []
                for idx_k, ap in enumerate([p - 3, p - 2, p - 1, p]):
                    is_front = idx_k < 2
                    ape_seg = ape[idx_k % 2, :D_c] if is_front else ape[idx_k % 2, D_c:]
                    if ap < 0:
                        ks.append(torch.zeros(D_c, dtype=torch.float32, device=dev))
                        gs.append(torch.full((D_c,), float("-inf"), dtype=torch.float32, device=dev))
                    else:
                        src = cur if ap == p else work_state[row, ap % pool_size]
                        ks.append(src[:D_c] if is_front else src[D_c : 2 * D_c])
                        gs.append((src[2 * D_c : 3 * D_c] if is_front else src[3 * D_c :]) + ape_seg)
                w = torch.softmax(torch.stack(gs, dim=0), dim=0)
                pooled = (w * torch.stack(ks, dim=0)).sum(dim=0)  # stays FP32!
                comp_bf16 = rmsnorm_bf16_ref(pooled, norm_w, norm_eps)
                sl = int(slot[b, j].item())
                if sl >= 0:
                    pg, rw = sl // PAGE_SIZE, sl % PAGE_SIZE
                    comp_cache[pg, rw, 0] = encode_mxfp8_ref(comp_bf16, stride) if weight_dtype == 1 else comp_bf16
                j += 1
            work_state[row, p % pool_size] = cur
            if lp >= u - 3:
                state_cache[row, p % pool_size] = cur
            if is_main:
                r_bf16 = rmsnorm_bf16_ref(cur[D_c : 2 * D_c], norm_w, norm_eps)
                if weight_dtype == 1:
                    kv_fun_ring_cache[b, h + lp] = encode_mxfp8_ref(r_bf16, stride)
                else:
                    kv_fun_ring_cache[b, h + lp] = r_bf16
                    kv_raw[t] = r_bf16
                b_vis = (p + 1) // 2
                r_start = 0 if b_vis == 0 else 2 * (b_vis - 1)
                rc_start = max(s - 2, 0)
                for jj in range(3):
                    aj = r_start + jj
                    raw_idx[t, jj] = (aj - rc_start) if aj <= p else -1
        if is_main:
            if u < q:
                kv_fun_ring_cache[b, h + u : h + q].zero_()
    return kv_raw, raw_idx


def make_inputs(B: int, S: int, D_c: int, weight_dtype: int = 1, start_pos_val: int = 0, u_val=None, seed: int = 42, device="npu", pool_size: int = 8):
    torch.manual_seed(seed)
    T = B * S
    stride = 528 if D_c == 512 else 144
    x_bf = torch.randn((T, H_DIM), dtype=torch.bfloat16, device=device) * 0.5
    wkv_bf = torch.randn((2 * D_c, H_DIM), dtype=torch.bfloat16, device=device) * (H_DIM ** -0.5)
    wgt_bf = torch.randn((2 * D_c, H_DIM), dtype=torch.bfloat16, device=device) * (H_DIM ** -0.5)
    if weight_dtype == 1:
        x, x_scale = quantize_mxfp8_matrix(x_bf)
        wkv, wkv_scale = quantize_mxfp8_matrix(wkv_bf)
        wgate, wgate_scale = quantize_mxfp8_matrix(wgt_bf)
    else:
        x, x_scale = x_bf, None
        wkv, wkv_scale = wkv_bf, None
        wgate, wgate_scale = wgt_bf, None
    cu_seqlens = torch.arange(0, T + 1, S, dtype=torch.int32, device=device)
    start_pos = torch.full((B,), start_pos_val, dtype=torch.int32, device=device)
    seqused = torch.full((B,), u_val, dtype=torch.int32, device=device) if u_val is not None else None
    ape = torch.randn((2, 2 * D_c), dtype=torch.float32, device=device) * 0.1
    norm_w = torch.randn((D_c,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    state_cache = torch.randn((B + 2, pool_size, 4 * D_c), dtype=torch.float32, device=device) * 0.1
    state_indices = torch.arange(B, dtype=torch.int32, device=device)
    u_eff = u_val if u_val is not None else S
    n_comp = (start_pos_val + u_eff) // 2 - start_pos_val // 2
    max_comp = max(n_comp, 1)
    comp_offsets = torch.full((B,), n_comp, dtype=torch.int32, device=device)
    total_slots = B * max_comp
    num_blocks = max(1, (total_slots + PAGE_SIZE - 1) // PAGE_SIZE + 1)
    slot = torch.arange(total_slots, dtype=torch.int32, device=device).reshape(B, max_comp)
    if weight_dtype == 1:
        comp_cache = torch.zeros((num_blocks, PAGE_SIZE, 1, stride), dtype=torch.uint8, device=device)
    else:
        comp_cache = torch.zeros((num_blocks, PAGE_SIZE, 1, D_c), dtype=torch.bfloat16, device=device)
    ring = None
    if D_c == 512:
        h = min(start_pos_val, 2)
        W = h + S
        if weight_dtype == 1:
            ring = torch.zeros((B, W, stride), dtype=torch.uint8, device=device)
            if h > 0:
                ring[:, :h] = encode_mxfp8_ref(torch.randn((B, h, D_c), dtype=torch.bfloat16, device=device) * 0.3, stride)
        else:
            ring = torch.zeros((B, W, D_c), dtype=torch.bfloat16, device=device)
            if h > 0:
                ring[:, :h] = torch.randn((B, h, D_c), dtype=torch.bfloat16, device=device) * 0.3
    return dict(
        x=x, cu_seqlens=cu_seqlens, start_pos=start_pos, seqused=seqused,
        wkv=wkv, wgate=wgate, ape=ape, norm_w=norm_w,
        state_cache=state_cache, state_indices=state_indices,
        slot=slot, comp_offsets=comp_offsets, comp_cache=comp_cache,
        kv_fun_ring_cache=ring,
        x_scale=x_scale, wkv_scale=wkv_scale, wgate_scale=wgate_scale,
    )


def verify_case(name: str, fn, D_c: int, weight_dtype: int, inp: dict, pool_size: int = 8):
    ref_in = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
    tst_in = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
    ref_raw, ref_ridx = compress_ref(
        ref_in["x"], ref_in["cu_seqlens"], ref_in["start_pos"],
        ref_in["wkv"], ref_in["wgate"], ref_in["ape"], ref_in["norm_w"],
        ref_in["state_cache"], ref_in["state_indices"], ref_in["slot"], ref_in["comp_cache"],
        D_c=D_c, weight_dtype=weight_dtype, norm_eps=1e-6,
        seqused=ref_in["seqused"], kv_fun_ring_cache=ref_in["kv_fun_ring_cache"],
        x_scale=ref_in["x_scale"], wkv_scale=ref_in["wkv_scale"], wgate_scale=ref_in["wgate_scale"],
    )
    tst_raw, tst_ridx = fn(**tst_in, weight_dtype=weight_dtype, norm_eps=1e-6, pool_size=pool_size)
    torch.npu.synchronize()
    st_err = (tst_in["state_cache"] - ref_in["state_cache"]).abs().max().item()
    ref_cmp = decode_mxfp8_ref(ref_in["comp_cache"], D_c) if weight_dtype == 1 else ref_in["comp_cache"].float()
    tst_cmp = decode_mxfp8_ref(tst_in["comp_cache"], D_c) if weight_dtype == 1 else tst_in["comp_cache"].float()
    cmp_err = (tst_cmp - ref_cmp).abs().max().item()
    cmp_close = torch.isclose(tst_cmp, ref_cmp, atol=1e-3, rtol=2e-2).float().mean().item()
    pad_err = int(tst_in["comp_cache"][..., 132:144].abs().max().item()) if (D_c == 128 and weight_dtype == 1) else 0
    msg = f"[ACC wd={weight_dtype} {name}] state={st_err:.5f} cmp_max={cmp_err:.5f} close={cmp_close*100:.3f}% pad={pad_err}"
    ok = (st_err < 5e-2) and (cmp_close > 0.999) and (cmp_err <= 0.25) and (pad_err == 0)
    if D_c == 512:
        ref_r = decode_mxfp8_ref(ref_in["kv_fun_ring_cache"], D_c) if weight_dtype == 1 else ref_in["kv_fun_ring_cache"].float()
        tst_r = decode_mxfp8_ref(tst_in["kv_fun_ring_cache"], D_c) if weight_dtype == 1 else tst_in["kv_fun_ring_cache"].float()
        r_err = (tst_r - ref_r).abs().max().item()
        r_close = torch.isclose(tst_r, ref_r, atol=1e-3, rtol=2e-2).float().mean().item()
        idx_ok = torch.equal(tst_ridx, ref_ridx)
        raw_ok = True if weight_dtype == 1 else torch.isclose(tst_raw.float(), ref_raw.float(), atol=1e-3, rtol=2e-2).float().mean().item() > 0.999
        msg += f" ring_max={r_err:.5f} r_close={r_close*100:.3f}% ridx={idx_ok} raw={raw_ok}"
        ok = ok and (r_close > 0.999) and (r_err <= 0.25) and idx_ok and raw_ok
    print(f"{msg} -> {'PASS' if ok else 'FAIL'}")
    return ok


def bench_msprof(fn, D_c: int, weight_dtype: int, shapes=((1, 4096), (2, 4096), (4, 4096)), pool_size: int = 8):
    from tilelang.profiler import do_bench
    torch.npu.set_op_timeout_ms(30000)
    peak = PEAK_MXFP8 if weight_dtype == 1 else PEAK_BF16
    mfus = []
    for B, S in shapes:
        inp = make_inputs(B, S, D_c, weight_dtype=weight_dtype, start_pos_val=0, pool_size=pool_size)
        for _ in range(3):
            fn(**inp, weight_dtype=weight_dtype, norm_eps=1e-6, pool_size=pool_size)
        torch.npu.synchronize()
        prof = do_bench(
            lambda: fn(**inp, weight_dtype=weight_dtype, norm_eps=1e-6, pool_size=pool_size),
            backend="msprof_detail", _n_warmup=5, _n_repeat=15, cache_size=1024,
        )
        dur_us = prof.dur_us
        flops = 2.0 * (B * S) * H_DIM * (4 * D_c)
        tflops = flops / (dur_us * 1e-6) / 1e12
        mfu = tflops / peak * 100.0
        mfus.append(mfu)
        print(f"[D={D_c} wd={weight_dtype} B={B} S={S}] dur={dur_us:.2f} us | {tflops:.2f} TFLOPS | MFU={mfu:.2f}% (peak={peak})")
        print(f"  {prof}")
    print(f"=== D={D_c} wd={weight_dtype} AVG MFU = {sum(mfus)/len(mfus):.2f}% ===")
    return mfus


if __name__ == "__main__":
    import sys
    torch.npu.set_op_timeout_ms(15000)
    which = sys.argv[1] if len(sys.argv) > 1 else "d512"
    wd = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    pool_size = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    from csa_dim import csa_compress
    if which == "d128":
        for name, B, S, sp, u in [("B2_S256_s0", 2, 256, 0, None), ("B2_S256_s4", 2, 256, 4, None), ("B2_S256_s3_u5", 2, 256, 3, 5), ("B1_S4096_s0", 1, 4096, 0, None)]:
            assert verify_case(name, csa_compress, 128, wd, make_inputs(B, S, 128, wd, sp, u, pool_size=pool_size), pool_size=pool_size)
        bench_msprof(csa_compress, 128, wd, pool_size=pool_size)
    elif which == "d512":
        for name, B, S, sp, u in [("B2_S256_s0", 2, 256, 0, None), ("B2_S256_s4", 2, 256, 4, None), ("B2_S256_s3_u5", 2, 256, 3, 5), ("B1_S4096_s0", 1, 4096, 0, None)]:
            assert verify_case(name, csa_compress, 512, wd, make_inputs(B, S, 512, wd, sp, u, pool_size=pool_size), pool_size=pool_size)
        bench_msprof(csa_compress, 512, wd, pool_size=pool_size)
