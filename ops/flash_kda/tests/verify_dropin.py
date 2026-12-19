#!/usr/bin/env python3
"""Verification script for the CCE FlashKDA v19 SGLang drop-in package.

Verifies:
  - Library loading & torch.ops.cce.flash_kda_fwd{,_out} registration
  - Fixed BSND + output_h=True (BF16 entering states)
  - SGLang ragged varlen BSND + output_h=True (Radix Prefix Cache path)
  - Scheme B single-point FP32 boundary snapshot (track_state + track_chunk_idx)

Modes:
  1. Standalone mode (works with or without sgl_kernel_npu):
       python3 tests/verify_dropin.py --dir cann9.2.0 [--cpu-only]
  2. Installed sgl_kernel_npu mode (after running install_into_sglang.sh):
       python3 tests/verify_dropin.py --installed [--cpu-only]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def _ref_kda_chunk(q, k, v, g, beta, initial_state, scale, state_v_first):
    """Simple pure-PyTorch reference returning (out, final_state, entering_chunk_states)."""
    B, T, H, D = q.shape
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if initial_state is None:
        h = torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)
    else:
        h = initial_state.float().clone()
        if state_v_first:
            h = h.transpose(-1, -2).contiguous()  # [B, H, K, V]
    outs = []
    chunk_hs = []
    for t in range(T):
        if t % 64 == 0:
            ent = h.transpose(-1, -2).contiguous() if state_v_first else h.clone()
            chunk_hs.append(ent)
        qt = qf[:, t] * scale
        kt = kf[:, t]
        vt = vf[:, t]
        gt = gf[:, t].exp()
        bt = bf[:, t]
        h = h * gt.unsqueeze(-1)
        v_pred = torch.einsum("bhk,bhkv->bhv", kt, h)
        delta = (vt - v_pred) * bt.unsqueeze(-1)
        h = h + torch.einsum("bhk,bhv->bhkv", kt, delta)
        ot = torch.einsum("bhk,bhkv->bhv", qt, h)
        outs.append(ot)
    o = torch.stack(outs, dim=1).to(torch.bfloat16)
    fs = h.transpose(-1, -2).contiguous() if state_v_first else h
    h_stack = torch.stack(chunk_hs, dim=1)  # [B, NC, H, V/K, K/V] fp32
    return o, fs, h_stack


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="Path to cann9.2.0 or cann9.3.0 directory in release package")
    ap.add_argument("--installed", action="store_true", help="Test installed sgl_kernel_npu.operators.attention.kda.chunk_kda_fwd")
    ap.add_argument("--cpu-only", action="store_true", help="Only verify .so dlopen and op registration (do not touch NPU)")
    args = ap.parse_args()

    if args.installed:
        from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd
        from sgl_kernel_npu.operators.attention.kda import chunk_kda_fwd as mod_fn

        mod = sys.modules[mod_fn.__module__]
        mod._ensure_cce_flash_kda_loaded(required=True)
        print(f"[OK] Loaded installed chunk_kda_fwd from {mod.__file__}")
        print(f"[OK] CCE library: {getattr(mod, '_cce_loaded_path', '<preloaded>')}")
        fn = lambda *a, **kw: chunk_kda_fwd(*a, **kw)
    else:
        pkg_dir = Path(args.dir).resolve()
        if not pkg_dir.is_dir():
            raise SystemExit(f"Directory not found: {pkg_dir}")
        sys.path.insert(0, str(pkg_dir))
        import flash_kda_cce

        loaded = flash_kda_cce.load_library()
        print(f"[OK] Standalone flash_kda_cce loaded: {loaded}")
        fn = flash_kda_cce.chunk_kda_fwd

    assert hasattr(torch.ops.cce, "flash_kda_fwd"), "torch.ops.cce.flash_kda_fwd not registered!"
    assert hasattr(torch.ops.cce, "flash_kda_fwd_out"), "torch.ops.cce.flash_kda_fwd_out not registered!"
    print("[OK] torch.ops.cce.flash_kda_fwd & flash_kda_fwd_out registered!")

    if args.cpu_only:
        print("[CPU-ONLY CHECK PASSED]")
        return

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # Case 1: Fixed BSND + output_h=True (BF16)
    B, T, H, D = 2, 128, 4, 128
    q = F.normalize(torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    k = F.normalize(torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    v = (torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    g = (-torch.rand(B, T, H, D, dtype=torch.float32, device=dev) * 0.2 - 0.05).contiguous()
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float32, device=dev)).contiguous()
    s0 = (torch.randn(B, H, D, D, dtype=torch.float32, device=dev) * 0.1).contiguous()
    scale = D ** -0.5

    outs = fn(
        q, k, v, g, beta,
        scale=scale,
        initial_state=s0,
        output_final_state=True,
        output_h=True,
        chunk_size=64,
        layout="BSND",
        safe_gate=False,
        use_gate_in_kernel=False,
        state_v_first=True,
        impl="cce",
    )
    assert len(outs) == 11, f"Expected 11-tuple, got {len(outs)}"
    o, fs, ch = outs[0], outs[1], outs[10]
    o_ref, fs_ref, ch_ref = _ref_kda_chunk(q, k, v, g, beta, s0, scale, state_v_first=True)
    o_diff = (o.float() - o_ref.float()).abs().max().item()
    fs_diff = (fs.float() - fs_ref.float()).abs().max().item()
    ch_diff = (ch.float() - ch_ref.to(torch.bfloat16).float()).abs().max().item()
    print(f"[Case 1 Fixed BSND + output_h] o_max={o_diff:.3e}, fs_max={fs_diff:.3e}, h_max={ch_diff:.3e}")
    assert o_diff < 2e-2 and fs_diff < 2e-2 and ch_diff < 2e-2

    # Case 2: SGLang ragged varlen BSND + output_h=True (B=1, cu_seqlens int64, unaligned lengths)
    cu = torch.tensor([0, 70, 210], dtype=torch.int64, device=dev)
    qv = F.normalize(torch.randn(1, 210, H, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    kv = F.normalize(torch.randn(1, 210, H, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    vv = (torch.randn(1, 210, H, D, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    gv = (-torch.rand(1, 210, H, D, dtype=torch.float32, device=dev) * 0.2 - 0.05).contiguous()
    bv = torch.sigmoid(torch.randn(1, 210, H, dtype=torch.float32, device=dev)).contiguous()
    s0v = (torch.randn(2, H, D, D, dtype=torch.float32, device=dev) * 0.1).contiguous()

    outsv = fn(
        qv, kv, vv, gv, bv,
        scale=scale,
        initial_state=s0v,
        cu_seqlens=cu,
        output_final_state=True,
        output_h=True,
        chunk_size=64,
        layout="BSND",
        safe_gate=False,
        use_gate_in_kernel=False,
        state_v_first=True,
        impl="auto",
    )
    ov, fsv, chv = outsv[0], outsv[1], outsv[10]
    o_r0, fs_r0, ch_r0 = _ref_kda_chunk(qv[:, :70], kv[:, :70], vv[:, :70], gv[:, :70], bv[:, :70], s0v[0:1], scale, True)
    o_r1, fs_r1, ch_r1 = _ref_kda_chunk(qv[:, 70:], kv[:, 70:], vv[:, 70:], gv[:, 70:], bv[:, 70:], s0v[1:2], scale, True)
    ov_ref = torch.cat([o_r0, o_r1], dim=1)
    fsv_ref = torch.cat([fs_r0, fs_r1], dim=0)
    chv_ref = torch.cat([ch_r0, ch_r1], dim=1)
    ov_diff = (ov.float() - ov_ref.float()).abs().max().item()
    fsv_diff = (fsv.float() - fsv_ref.float()).abs().max().item()
    chv_diff = (chv.float() - chv_ref.to(torch.bfloat16).float()).abs().max().item()
    print(f"[Case 2 Varlen SGLang + output_h] o_max={ov_diff:.3e}, fs_max={fsv_diff:.3e}, h_max={chv_diff:.3e}")
    assert ov_diff < 2e-2 and fsv_diff < 2e-2 and chv_diff < 2e-2

    # Case 3: Scheme B single-point FP32 snapshot (track_state + track_chunk_idx)
    track_idx = torch.tensor([1, 2], dtype=torch.int32, device=dev)  # 70//64=1, 140//64=2
    track_buf = torch.empty((2, H, D, D), dtype=torch.float32, device=dev)
    torch.ops.cce.flash_kda_fwd(
        qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
        None, None, scale, -5.0, s0v, cu, None, None,
        False, True, torch.float32, 0, True, True, True,
        None, track_buf, track_idx, None,
    )
    t0_diff = (track_buf[0] - ch_r0[0, 1]).abs().max().item()
    t1_diff = (track_buf[1] - ch_r1[0, 2]).abs().max().item()
    print(f"[Case 3 Scheme B track_state FP32] seq0_max={t0_diff:.3e}, seq1_max={t1_diff:.3e}")
    assert t0_diff < 2e-2 and t1_diff < 2e-2

    # Case 4: Cold-stream Split windowing deadzone (full_tiles in (1600, 2048])
    # Run each case on a brand-new stream so WsCacheGuard starts cold!
    for cname, (ch_h, ch_t, ch_cu, ch_oh) in [
        ("Varlen N=1 H=12 T=10000 (full_tiles=1896)", (12, 10000, [0, 10000], True)),
        ("Fixed B=1 H=8 T=14000 (carry boundary)", (8, 14000, None, False)),
        ("Varlen N=2 H=6 T=10000", (6, 10000, [0, 3000, 10000], True)),
    ]:
        q4 = F.normalize(torch.randn(1, ch_t, ch_h, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        k4 = F.normalize(torch.randn(1, ch_t, ch_h, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        v4 = (torch.randn(1, ch_t, ch_h, D, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        g4 = (-torch.rand(1, ch_t, ch_h, D, dtype=torch.float32, device=dev) * 0.05).contiguous()
        b4 = (torch.rand(1, ch_t, ch_h, dtype=torch.float32, device=dev) * 0.4 + 0.1).contiguous()
        n4 = (len(ch_cu) - 1) if ch_cu is not None else 1
        s4 = torch.zeros(n4, ch_h, D, D, dtype=torch.float32, device=dev)
        cu4 = torch.tensor(ch_cu, dtype=torch.int64, device=dev) if ch_cu is not None else None
        cold_s = torch.npu.Stream()
        cold_s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(cold_s):
            o4 = fn(
                q4, k4, v4, g4, b4,
                scale=scale,
                initial_state=s4,
                cu_seqlens=cu4,
                output_final_state=True,
                output_h=ch_oh,
                chunk_size=64,
                layout="BSND",
                safe_gate=False,
                use_gate_in_kernel=False,
                state_v_first=True,
                impl="cce",
            )
        cold_s.synchronize()
        assert torch.isfinite(o4[0].float()).all() and torch.isfinite(o4[1]).all()
        if ch_oh:
            assert o4[10] is not None and torch.isfinite(o4[10].float()).all()
        if ch_cu == [0, 10000] and ch_h == 12:
            o4_fused, fs4_fused = torch.ops.cce.flash_kda_fwd(
                q4, k4, v4, g4.to(torch.bfloat16).contiguous(), b4.to(torch.bfloat16).contiguous(),
                None, None, scale, -5.0, s4, cu4, None, None,
                False, True, torch.float32, 1, True, True, True, None, None, None, None,
            )
            torch.npu.synchronize()
            assert (o4[0].float() - o4_fused.float()).abs().max().item() < 2e-2
            assert (o4[1].float() - fs4_fused.float()).abs().max().item() < 2e-2
        print(f"[Case 4 Cold-Stream Split Window] {cname}: OK")

    # Case 5: High head counts H in {32, 48, 64, 96} (beta_stage ping-pong race regression)
    for hh in (32, 48, 64, 96):
        th = 256
        qh = F.normalize(torch.randn(1, th, hh, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        kh = F.normalize(torch.randn(1, th, hh, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        vh = (torch.randn(1, th, hh, D, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        gh = (-torch.rand(1, th, hh, D, dtype=torch.float32, device=dev) * 0.1 - 0.02).contiguous()
        bh = torch.sigmoid(torch.randn(1, th, hh, dtype=torch.float32, device=dev)).contiguous()
        s0h = (torch.randn(1, hh, D, D, dtype=torch.float32, device=dev) * 0.05).contiguous()
        cuh = torch.tensor([0, th], dtype=torch.int64, device=dev)
        oh = fn(
            qh, kh, vh, gh, bh,
            scale=scale, initial_state=s0h, cu_seqlens=cuh,
            output_final_state=True, chunk_size=64, layout="BSND",
            safe_gate=False, use_gate_in_kernel=False, state_v_first=True, impl="cce",
        )
        oh_ref, fsh_ref, _ = _ref_kda_chunk(qh, kh, vh, gh, bh, s0h, scale, True)
        do_h = (oh[0].float() - oh_ref.float()).abs().max().item()
        ds_h = (oh[1].float() - fsh_ref.float()).abs().max().item()
        print(f"[Case 5 High-H beta_stage H={hh:2d}] o_max={do_h:.3e}, fs_max={ds_h:.3e}")
        assert do_h < 2e-2 and ds_h < 2e-2

    # Case 6: Fixed short T in {1, 4} with initial_state=None, output_final_state=True (Recurrent path)
    for ts in (1, 4):
        qs = F.normalize(torch.randn(2, ts, 4, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        ks = F.normalize(torch.randn(2, ts, 4, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        vs = (torch.randn(2, ts, 4, D, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        gs = (-torch.rand(2, ts, 4, D, dtype=torch.float32, device=dev) * 0.1 - 0.02).contiguous()
        bs = torch.sigmoid(torch.randn(2, ts, 4, dtype=torch.float32, device=dev)).contiguous()
        os_out = fn(
            qs, ks, vs, gs, bs,
            scale=scale, initial_state=None, output_final_state=True,
            chunk_size=64, layout="BSND", safe_gate=False, use_gate_in_kernel=False,
            state_v_first=True, impl="cce",
        )
        os_ref, fss_ref, _ = _ref_kda_chunk(qs, ks, vs, gs, bs, None, scale, True)
        dos = (os_out[0].float() - os_ref.float()).abs().max().item()
        dss = (os_out[1].float() - fss_ref.float()).abs().max().item()
        print(f"[Case 6 Short Fixed T={ts} init=None] o_max={dos:.3e}, fs_max={dss:.3e}")
        assert dos < 2e-2 and dss < 2e-2

    # Case 7: SGLang 4D layer.A_log [1, 1, H, 1] + 4D dt_bias [1, 1, H, D] + Scheme B paged pool with -1 pad slot
    a_log_4d = (torch.randn(1, 1, H, 1, dtype=torch.float32, device=dev) * 0.2).contiguous()
    dt_bias_4d = (torch.randn(1, 1, H, D, dtype=torch.float32, device=dev) * 0.1).contiguous()
    pool = (torch.randn(4, H, D, D, dtype=torch.float32, device=dev) * 0.05).contiguous()
    pool_slot3_before = pool[3].clone()
    cache_idx = torch.tensor([1, -1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([True, False], dtype=torch.bool, device=dev)
    tr_buf = torch.zeros((2, H, D, D), dtype=torch.float32, device=dev)
    tr_idx = torch.tensor([1, -1], dtype=torch.int32, device=dev)
    out7, _ = torch.ops.cce.flash_kda_fwd(
        qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
        a_log_4d, dt_bias_4d, scale, -5.0, pool, cu.to(torch.int32), cache_idx, has_init,
        True, False, None, 0, False, False, False, None, tr_buf, tr_idx, None,
    )
    torch.npu.synchronize()
    assert torch.isfinite(out7.float()).all() and torch.isfinite(tr_buf[0]).all()
    assert torch.equal(pool[3], pool_slot3_before), "Padded -1 row corrupted pool!"
    print("[Case 7 4D A_log + 4D dt_bias + Paged Pool -1 Pad + Scheme B] OK")

    # Case 8: NPUGraph capture + replay + destroy + subsequent eager call (WsCacheGuard safety)
    g_stream = torch.npu.Stream()
    g_out = torch.empty_like(qv)
    g_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(g_stream):
        # Warmup once on g_stream before capture
        torch.ops.cce.flash_kda_fwd_out(
            qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
            None, None, g_out, scale, -5.0, s0v, None, cu.to(torch.int32), None, None,
            True, 0, True, True, True, None, tr_buf, tr_idx, None,
        )
    g_stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=g_stream):
        torch.ops.cce.flash_kda_fwd_out(
            qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
            None, None, g_out, scale, -5.0, s0v, None, cu.to(torch.int32), None, None,
            True, 0, True, True, True, None, tr_buf, tr_idx, None,
        )
    graph.replay()
    torch.npu.synchronize()
    del graph
    # Subsequent eager call on same stream must NOT hit freed graph pool!
    with torch.npu.stream(g_stream):
        torch.ops.cce.flash_kda_fwd_out(
            qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
            None, None, g_out, scale, -5.0, s0v, None, cu.to(torch.int32), None, None,
            True, 0, True, True, True, None, tr_buf, tr_idx, None,
        )
    g_stream.synchronize()
    assert torch.isfinite(g_out.float()).all()
    # Split-path (T=4096, H=12) NPUGraph capture/replay/destroy -> same-stream Eager (real large WsCacheGuard path)
    qs_g = F.normalize(torch.randn(1, 4096, 12, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    ks_g = F.normalize(torch.randn(1, 4096, 12, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
    vs_g = (torch.randn(1, 4096, 12, D, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
    gs_g = (-torch.rand(1, 4096, 12, D, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    bs_g = (torch.rand(1, 4096, 12, dtype=torch.bfloat16, device=dev) * 0.4 + 0.1).contiguous()
    os_g = torch.empty_like(qs_g)
    sp_stream = torch.npu.Stream()
    sp_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(sp_stream):
        g_sp = torch.npu.NPUGraph()
        with torch.npu.graph(g_sp, stream=sp_stream):
            torch.ops.cce.flash_kda_fwd_out(
                qs_g, ks_g, vs_g, gs_g, bs_g, None, None, os_g, scale, -5.0,
                None, None, None, None, None, False, 0, True, True, True, None, None, None, None,
            )
        g_sp.replay()
    sp_stream.synchronize()
    assert torch.isfinite(os_g.float()).all()
    del g_sp
    with torch.npu.stream(sp_stream):
        os_eager, _ = torch.ops.cce.flash_kda_fwd(
            qs_g, ks_g, vs_g, gs_g, bs_g, None, None, scale, -5.0,
            None, None, None, None, False, False, None, 0, True, True, True, None, None, None, None,
        )
    sp_stream.synchronize()
    assert torch.allclose(os_g.float(), os_eager.float(), atol=1e-3, rtol=1e-3)
    # NEW-6: Varlen output_h=True without chunk_indices during NPUGraph capture raises clear error
    # AND does not poison a subsequent Split launch with sticky ACL 107027.
    cap_s = torch.npu.Stream()
    cap_s.wait_stream(torch.npu.current_stream())
    caught_cap = False
    with torch.npu.stream(cap_s):
        g_err = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(g_err, stream=cap_s):
                fn(
                    qv, kv, vv, gv, bv, scale=scale, cu_seqlens=cu,
                    output_final_state=False, output_h=True, chunk_size=64,
                    layout="BSND", state_v_first=True, impl="cce",
                )
        except RuntimeError as exc:
            assert "chunk_indices" in str(exc), f"Unexpected capture error: {exc}"
            caught_cap = True
    cap_s.synchronize()
    assert caught_cap, "Varlen output_h=True without chunk_indices during capture must raise RuntimeError!"
    o_post, _ = torch.ops.cce.flash_kda_fwd(
        qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
        None, None, scale, -5.0, None, None, None, None, False, False, None, 2,
        True, True, True, None, None, None, None,
    )
    torch.npu.synchronize()
    assert torch.isfinite(o_post.float()).all()
    print("[Case 8 NPUGraph Fused+Split Capture/Destroy + NEW-6 Error Recovery] OK")

    # Case 9: Meta tensor (torch.compile / FakeTensor compatibility + NEW-10 validation parity)
    qm = torch.empty((1, 128, H, D), dtype=torch.bfloat16, device="meta")
    bm = torch.empty((1, 128, H), dtype=torch.bfloat16, device="meta")
    om, fsm = torch.ops.cce.flash_kda_fwd(
        qm, qm, qm, qm, bm, None, None, scale, -5.0, None, None, None, None,
        False, True, torch.float32, 0, True, True, True, None, None, None, None,
    )
    assert om.shape == (1, 128, H, D) and fsm.shape == (1, H, D, D)
    for bad_cu_m, bad_ci_m in (
        (torch.empty((1,), dtype=torch.int32, device="meta"), None),
        (None, torch.empty((1,), dtype=torch.int32, device="meta")),
    ):
        try:
            torch.ops.cce.flash_kda_fwd(
                qm, qm, qm, qm, bm, None, None, scale, -5.0, None, bad_cu_m, bad_ci_m, None,
                False, True, torch.float32, 0, True, True, True, None, None, None, None,
            )
            raise AssertionError("Invalid Meta inputs should have been rejected!")
        except RuntimeError:
            pass
    print("[Case 9 Meta Tensor / FakeTensor + Validation Parity] OK")

    # Case 10: _is_cce_eligible safe rejection on edge inputs + NEW-11 nn.Parameter auto check (installed mode)
    if args.installed:
        q0 = torch.empty((1, 0, H, D), dtype=torch.bfloat16, device=dev)
        b0 = torch.empty((1, 0, H), dtype=torch.float32, device=dev)
        g0 = torch.empty((1, 0, H, D), dtype=torch.float32, device=dev)
        cu0 = torch.tensor([0, 0], dtype=torch.int64, device=dev)
        assert not mod._is_cce_eligible(
            q0, q0, q0, g0, b0,
            a_log=None, dt_bias=None, initial_state=None, cu_seqlens=cu0, chunk_indices=None,
            layout="BSND", scale=scale, chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject T=0!"
        q_cpu = torch.randn((1, 64, H, D), dtype=torch.bfloat16)
        b_cpu = torch.rand((1, 64, H), dtype=torch.float32)
        g_cpu = -torch.rand((1, 64, H, D), dtype=torch.float32)
        assert not mod._is_cce_eligible(
            q_cpu, q_cpu, q_cpu, g_cpu, b_cpu,
            a_log=None, dt_bias=None, initial_state=None, cu_seqlens=None, chunk_indices=None,
            layout="BSND", scale=scale, chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject CPU tensors!"
        assert not mod._is_cce_eligible(
            qv, kv, vv, gv, bv,
            a_log=None, dt_bias=None, initial_state=None, cu_seqlens=None, chunk_indices=None,
            layout="BSND", scale=float("nan"), chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject NaN scale!"
        assert not mod._is_cce_eligible(
            qv, kv, vv[:, :10], gv, bv,
            a_log=None, dt_bias=None, initial_state=None, cu_seqlens=None, chunk_indices=None,
            layout="BSND", scale=scale, chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject shape mismatch!"
        assert not mod._is_cce_eligible(
            qv, kv, vv, gv, bv,
            a_log=None, dt_bias=None, initial_state=None,
            cu_seqlens=torch.tensor([0], dtype=torch.int64, device=dev), chunk_indices=None,
            layout="BSND", scale=scale, chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject cu_seqlens len=1!"
        assert not mod._is_cce_eligible(
            qv, kv, vv, gv, bv,
            a_log=None, dt_bias=None, initial_state=None, cu_seqlens=cu,
            chunk_indices=torch.empty((0, 2), dtype=torch.int64, device=dev),
            layout="BSND", scale=scale, chunk_size=64, safe_gate=False, lower_bound=-5.0,
            use_gate_in_kernel=False, output_gk=False, output_w=False, output_u=False,
            output_qg=False, output_kg=False, output_v_new=False, output_h=False,
        ), "_is_cce_eligible must reject malformed chunk_indices!"
        a_log_param = torch.nn.Parameter(a_log_4d.clone())
        dt_bias_param = torch.nn.Parameter(dt_bias_4d.clone())
        with torch.enable_grad():
            assert not mod._is_cce_eligible(
                qv, kv, vv, gv, bv,
                a_log=a_log_param, dt_bias=dt_bias_param, initial_state=None, cu_seqlens=None, chunk_indices=None,
                layout="BSND", scale=scale, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, output_gk=False, output_w=False, output_u=False,
                output_qg=False, output_kg=False, output_v_new=False, output_h=False,
            ), "_is_cce_eligible must reject requires_grad=True under enable_grad()!"
        out_1d_ref = fn(
            qv, kv, vv, gv, bv,
            a_log=a_log_4d.reshape(-1).contiguous(), dt_bias=dt_bias_4d.reshape(-1).contiguous(),
            scale=scale, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            state_v_first=True, impl="cce",
        )
        for ctx_fn in (torch.no_grad, torch.inference_mode):
            with ctx_fn():
                assert mod._is_cce_eligible(
                    qv, kv, vv, gv, bv,
                    a_log=a_log_param, dt_bias=dt_bias_param, initial_state=None, cu_seqlens=None, chunk_indices=None,
                    layout="BSND", scale=scale, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                    use_gate_in_kernel=True, output_gk=False, output_w=False, output_u=False,
                    output_qg=False, output_kg=False, output_v_new=False, output_h=False,
                ), "_is_cce_eligible must accept nn.Parameter under no_grad/inference_mode!"
                out_4d_auto = fn(
                    qv, kv, vv, gv, bv,
                    a_log=a_log_param, dt_bias=dt_bias_param, scale=scale,
                    safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
                    state_v_first=True, impl="auto",
                )
            torch.npu.synchronize()
            assert torch.allclose(out_4d_auto[0].float(), out_1d_ref[0].float(), atol=1e-4, rtol=1e-4)
        print("[Case 10 _is_cce_eligible Safe Fallback + nn.Parameter GradMode + 4D Auto Checks] OK")

    # Case 11 (NEW-1 & NEW-9): Multi-chain empty-seq stress (Fused & Split x FP32 & BF16) + empty-seq track_state
    H_mix = 16
    seqlens_mix = [64, 0, 64, 0, 64, 0, 64, 0]
    cu_mix = torch.tensor([0] + list(torch.tensor(seqlens_mix).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    T_mix = sum(seqlens_mix)
    q_m = F.normalize(torch.randn((1, T_mix, H_mix, D), device=dev), dim=-1).to(torch.bfloat16)
    k_m = F.normalize(torch.randn((1, T_mix, H_mix, D), device=dev), dim=-1).to(torch.bfloat16)
    v_m = (torch.randn((1, T_mix, H_mix, D), device=dev) * 0.2).to(torch.bfloat16)
    g_m = (-torch.rand((1, T_mix, H_mix, D), device=dev) * 0.05).to(torch.bfloat16)
    b_m = (torch.rand((1, T_mix, H_mix), device=dev) * 0.4 + 0.1).to(torch.bfloat16)
    for ep in (1, 2):
        for st_dt in (torch.float32, torch.bfloat16):
            s0_m = (torch.randn((len(seqlens_mix), H_mix, D, D), dtype=torch.float32, device=dev) * 0.2).to(st_dt)
            for _ in range(10):
                _, fs_m = torch.ops.cce.flash_kda_fwd(
                    q_m, k_m, v_m, g_m, b_m, None, None, scale, -5.0, s0_m, cu_mix, None, None,
                    False, True, st_dt, ep, True, True, True, None, None, None, None,
                )
                torch.npu.synchronize()
                assert torch.equal(fs_m[1::2], s0_m[1::2]), f"Empty-seq race (ep={ep}, dt={st_dt})!"
    # Empty seq track_chunk_idx == 0 (FP32, BF16, and initial_state=None -> zeros)
    cu_e = torch.tensor([0, 0, qv.shape[1]], dtype=torch.int32, device=dev)
    tc_e = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    for st_dt in (torch.float32, torch.bfloat16):
        s0_e = torch.full((2, H, D, D), 1.5, dtype=st_dt, device=dev)
        tr_e = torch.full((2, H, D, D), -555.0, dtype=torch.float32, device=dev)
        torch.ops.cce.flash_kda_fwd(
            qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
            None, None, scale, -5.0, s0_e, cu_e, None, None,
            False, True, st_dt, 0, True, True, True, None, tr_e, tc_e, None,
        )
        torch.npu.synchronize()
        assert torch.allclose(tr_e[0], s0_e[0].float(), atol=1e-4, rtol=1e-4), "Empty-seq track_state[0] not written!"
    tr_ez = torch.full((2, H, D, D), -555.0, dtype=torch.float32, device=dev)
    torch.ops.cce.flash_kda_fwd(
        qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
        None, None, scale, -5.0, None, cu_e, None, None,
        False, True, torch.float32, 0, True, True, True, None, tr_ez, tc_e, None,
    )
    torch.npu.synchronize()
    assert torch.equal(tr_ez[0], torch.zeros_like(tr_ez[0])), "Empty-seq init=None track_state[0] must be zero!"
    print("[Case 11 Empty-Seq Pipe Hazard Stress (Fused/Split x FP32/BF16) + Empty-Seq track_state] OK")

    # Case 12 (NEW-4, NEW-5, NEW-8, NEW-12): T=0 Fixed+Varlen paged pool, 5D output_h, lower_bound, chunk_indices guards
    q_z = torch.empty((1, 0, H, D), dtype=torch.bfloat16, device=dev)
    b_z = torch.empty((1, 0, H), dtype=torch.bfloat16, device=dev)
    s0_z = torch.full((1, H, D, D), 3.25, dtype=torch.float32, device=dev)
    junk = torch.full((1, H, D, D), 99.5, dtype=torch.float32, device=dev)
    del junk
    _, fs_z = torch.ops.cce.flash_kda_fwd(
        q_z, q_z, q_z, q_z, b_z, None, None, scale, -5.0, s0_z, None, None, None,
        False, True, torch.float32, 0, True, True, True, None, None, None, None,
    )
    cu0_v = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    pool0 = torch.stack([
        torch.full((H, D, D), 7.0, dtype=torch.float32, device=dev),
        torch.full((H, D, D), 2.5, dtype=torch.float32, device=dev),
    ], dim=0).contiguous()
    cidx0 = torch.tensor([1, -1], dtype=torch.int32, device=dev)
    hinit0 = torch.tensor([True, False], dtype=torch.bool, device=dev)
    tr0 = torch.full((2, H, D, D), -99.0, dtype=torch.float32, device=dev)
    tc0 = torch.tensor([0, 0], dtype=torch.int32, device=dev)
    _, fs0_v = torch.ops.cce.flash_kda_fwd(
        q_z, q_z, q_z, q_z, b_z, None, None, scale, -5.0, pool0, cu0_v, cidx0, hinit0,
        False, True, torch.float32, 0, True, True, True, None, tr0, tc0, None,
    )
    torch.npu.synchronize()
    assert torch.equal(fs_z, s0_z), "T=0 output_final_state returned dirty memory!"
    assert torch.equal(fs0_v[1], pool0[1]) and torch.equal(fs0_v[0], torch.zeros_like(fs0_v[0]))
    assert torch.equal(tr0[0], pool0[1]) and torch.equal(tr0[1], torch.zeros_like(tr0[1]))
    try:
        q_b2 = qv[:, :128].repeat(2, 1, 1, 1).contiguous()
        b_b2 = bv[:, :128].to(torch.bfloat16).repeat(2, 1, 1).contiguous()
        h_bad = torch.empty((2, 8, H, D, D), dtype=torch.bfloat16, device=dev)
        torch.ops.cce.flash_kda_fwd(
            q_b2, q_b2, q_b2, q_b2, b_b2, None, None, scale, -5.0, None, None, None, None,
            False, False, None, 0, True, True, True, h_bad, None, None, None,
        )
        raise AssertionError("5D output_h with B=2, NC=8 should have failed!")
    except RuntimeError as exc:
        assert "NC dim must equal" in str(exc)
    try:
        torch.ops.cce.flash_kda_fwd(
            qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
            a_log_4d, dt_bias_4d, scale, -10.0, None, None, None, None,
            False, True, torch.float32, 0, False, False, False, None, None, None, None,
        )
        raise AssertionError("lower_bound=-10.0 should have been rejected!")
    except RuntimeError as exc:
        assert "lower_bound" in str(exc)
    for bad_ci in (
        torch.empty((0, 2), dtype=torch.int64, device=dev),
        torch.zeros((3,), dtype=torch.int64, device=dev),
        torch.zeros((1, 2), dtype=torch.int64, device=dev),
    ):
        try:
            fn(
                qv, kv, vv, gv, bv, scale=scale, cu_seqlens=cu, chunk_indices=bad_ci,
                output_final_state=False, output_h=True, chunk_size=64,
                layout="BSND", state_v_first=True, impl="cce",
            )
            raise AssertionError("Malformed chunk_indices should have been rejected!")
        except RuntimeError as exc:
            assert "chunk_indices" in str(exc)
    print("[Case 12 T=0 Fixed+Varlen + 5D output_h + lower_bound + chunk_indices Guards] OK")

    # Case 13 (NEW-3, NEW-7, NEW-8, NEW-11): nn.Parameter GradMode + flash_kda_extend + WsCacheGuard LRU cap
    a_log_p = torch.nn.Parameter(a_log_4d.clone())
    dt_bias_p = torch.nn.Parameter(dt_bias_4d.clone())
    out_p_ref, _ = torch.ops.cce.flash_kda_fwd(
        qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
        a_log_4d.reshape(-1).contiguous(), dt_bias_4d.reshape(-1).contiguous(), scale, -5.0,
        None, None, None, None, False, False, None, 0, True, False, True, None, None, None, None,
    )
    for ctx_fn in (torch.no_grad, torch.inference_mode):
        with ctx_fn():
            out_p, _ = torch.ops.cce.flash_kda_fwd(
                qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
                a_log_p, dt_bias_p, scale, -5.0, None, None, None, None,
                False, False, None, 0, True, False, True, None, None, None, None,
            )
        torch.npu.synchronize()
        assert torch.allclose(out_p.float(), out_p_ref.float(), atol=1e-4, rtol=1e-4)
    with torch.enable_grad():
        try:
            torch.ops.cce.flash_kda_fwd(
                qv, kv, vv, gv.to(torch.bfloat16).contiguous(), bv.to(torch.bfloat16).contiguous(),
                a_log_p, dt_bias_p, scale, -5.0, None, None, None, None,
                False, False, None, 0, True, False, True, None, None, None, None,
            )
            raise AssertionError("requires_grad=True under enable_grad() must fail!")
        except RuntimeError as exc:
            assert "forward-only" in str(exc)
    if not args.installed:
        pool_ro = torch.full((2, H, D, D), 1.25, dtype=torch.float32, device=dev)
        pool_ro_orig = pool_ro.clone()
        out_ext = torch.empty_like(qv)
        cidx_ext = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        tr_ext = torch.zeros((2, H, D, D), dtype=torch.float32, device=dev)
        tc_i64 = torch.tensor([1, -1], dtype=torch.int64, device=dev)
        with torch.inference_mode():
            flash_kda_cce.flash_kda_extend(
                qv, kv, vv, gv, bv, ssm_states=pool_ro, cache_indices=cidx_ext, query_start_loc=cu.to(torch.int32),
                a_log=a_log_p, dt_bias=None, out=out_ext, inplace_final_state=False,
                beta_preactivated=True, gate_preactivated=False, skip_qk_l2norm=True,
                track_state=tr_ext, track_chunk_idx=tc_i64,
            )
        torch.npu.synchronize()
        assert torch.equal(pool_ro, pool_ro_orig), "flash_kda_extend(inplace_final_state=False) mutated ssm_states!"
        assert torch.isfinite(out_ext.float()).all() and tr_ext[0].abs().sum().item() > 0
    # WsCacheGuard LRU cap check (8 created/destroyed streams must retain <= 4 workspaces)
    q_ws = F.normalize(torch.randn((1, 4096, 12, D), device=dev), dim=-1).to(torch.bfloat16)
    b_ws = (torch.rand((1, 4096, 12), device=dev) * 0.4 + 0.1).to(torch.bfloat16)
    torch.npu.synchronize()
    m_base = torch.npu.memory_allocated(dev)
    for _ in range(8):
        st = torch.npu.Stream()
        st.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(st):
            o_ws, _ = torch.ops.cce.flash_kda_fwd(
                q_ws, q_ws, q_ws, q_ws, b_ws, None, None, scale, -5.0, None, None, None, None,
                False, False, None, 0, True, True, True, None, None, None, None,
            )
        st.synchronize()
        del o_ws, st
    retained_mb = (torch.npu.memory_allocated(dev) - m_base) / (1024 * 1024)
    assert retained_mb < 260.0, f"WsCacheGuard LRU failed: retained {retained_mb:.1f} MB for 8 streams!"
    print(f"[Case 13 flash_kda_extend Read-Only + int64 track_idx + WsCacheGuard LRU ({retained_mb:.1f} MB <= 260 MB)] OK")

    # Case 14 (v19.4 NO-TP H=96 / H>32 2D Strided Beta DMA + Varlen N=1 Preemptive + DP Padding)
    for H_hi, lens_hi in ((33, [1, 63, 64, 65]), (96, [1, 63, 64, 65, 195])):
        T_hi = sum(lens_hi)
        N_hi = len(lens_hi)
        cu_hi = torch.tensor([0] + [sum(lens_hi[: i + 1]) for i in range(N_hi)], dtype=torch.int32, device=dev)
        q_hi = F.normalize(torch.randn(1, T_hi, H_hi, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        k_hi = F.normalize(torch.randn(1, T_hi, H_hi, D, dtype=torch.bfloat16, device=dev), p=2, dim=-1)
        v_hi = (torch.randn(1, T_hi, H_hi, D, dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
        g_hi = (-torch.rand(1, T_hi, H_hi, D, dtype=torch.float32, device=dev) * 0.2 - 0.05).contiguous()
        b_hi = torch.sigmoid(torch.randn(1, T_hi, H_hi, dtype=torch.float32, device=dev)).contiguous()
        s0_hi = (torch.randn(N_hi, H_hi, D, D, dtype=torch.float32, device=dev) * 0.05).contiguous()
        out_hi = fn(
            q_hi, k_hi, v_hi, g_hi, b_hi, scale=scale, initial_state=s0_hi, cu_seqlens=cu_hi,
            output_final_state=True, output_h=False, chunk_size=64, layout="BSND",
            safe_gate=False, use_gate_in_kernel=False, state_v_first=True, impl="cce",
        )
        o_hi, fs_hi = out_hi[0], out_hi[1]
        for si, (b0, b1) in enumerate(zip(cu_hi[:-1].tolist(), cu_hi[1:].tolist())):
            o_r, fs_r, _ = _ref_kda_chunk(
                q_hi[:, b0:b1], k_hi[:, b0:b1], v_hi[:, b0:b1], g_hi[:, b0:b1], b_hi[:, b0:b1],
                s0_hi[si : si + 1], scale, state_v_first=True,
            )
            assert (o_hi[:, b0:b1].float() - o_r.float()).abs().max().item() < 2e-2
            assert (fs_hi[si : si + 1].float() - fs_r.float()).abs().max().item() < 2e-2

    # H=96 N=1 T=4096 Varlen Preemptive 0-ULP parity vs Fixed + DP-padded cu=[0,100]/[0,0] + unaligned beta slice
    H96, T96 = 96, 4096
    q96 = torch.randn((1, T96, H96, D), dtype=torch.bfloat16, device=dev) * 0.15
    k96 = torch.randn_like(q96) * 0.15
    v96 = torch.randn_like(q96) * 0.15
    g96 = torch.randn_like(q96) * 0.15
    b96 = torch.randn((1, T96, H96), dtype=torch.bfloat16, device=dev) * 0.3
    al96 = torch.randn((H96,), dtype=torch.float32, device=dev) * 0.2
    db96 = torch.randn((H96, D), dtype=torch.float32, device=dev) * 0.1
    s0_96 = torch.randn((1, H96, D, D), dtype=torch.float32, device=dev) * 0.05
    cu96 = torch.tensor([0, T96], dtype=torch.int32, device=dev)
    with torch.no_grad():
        for tc in (0, 31, 32, 64):
            sv, sf = s0_96.clone(), s0_96.clone()
            tv = torch.zeros((1, H96, D, D), dtype=torch.float32, device=dev)
            tf = torch.zeros((1, H96, D, D), dtype=torch.float32, device=dev)
            tc_t = torch.tensor([tc], dtype=torch.int32, device=dev)
            ov, _ = torch.ops.cce.flash_kda_fwd(
                q96, k96, v96, g96, b96, al96, db96, scale, -5.0, sv, cu96, None, None,
                True, False, None, 0, False, False, False, None, tv, tc_t, None,
            )
            of, _ = torch.ops.cce.flash_kda_fwd(
                q96, k96, v96, g96, b96, al96, db96, scale, -5.0, sf, None, None, None,
                True, False, None, 0, False, False, False, None, tf, tc_t, None,
            )
            torch.npu.synchronize()
            assert (ov.float() - of.float()).abs().max().item() == 0.0
            assert (sv - sf).abs().max().item() == 0.0
            assert (tv - tf).abs().max().item() == 0.0
        for end_tok, tc in ((100, 1), (0, 0)):
            cu_pad = torch.tensor([0, end_tok], dtype=torch.int32, device=dev)
            sv, sf = s0_96.clone(), s0_96.clone()
            tv = torch.full((1, H96, D, D), -9.0, dtype=torch.float32, device=dev)
            tf = torch.full((1, H96, D, D), -9.0, dtype=torch.float32, device=dev)
            tc_t = torch.tensor([tc], dtype=torch.int32, device=dev)
            ov, _ = torch.ops.cce.flash_kda_fwd(
                q96, k96, v96, g96, b96, al96, db96, scale, -5.0, sv, cu_pad, None, None,
                True, False, None, 0, False, False, False, None, tv, tc_t, None,
            )
            of, _ = torch.ops.cce.flash_kda_fwd(
                q96[:, :end_tok].contiguous(), k96[:, :end_tok].contiguous(), v96[:, :end_tok].contiguous(),
                g96[:, :end_tok].contiguous(), b96[:, :end_tok].contiguous(), al96, db96, scale, -5.0,
                sf, cu_pad, None, None, True, False, None, 0, False, False, False, None, tf, tc_t, None,
            )
            torch.npu.synchronize()
            if end_tok > 0:
                assert (ov[:, :end_tok].float() - of.float()).abs().max().item() == 0.0
            assert (sv - sf).abs().max().item() == 0.0
            assert (tv - tf).abs().max().item() == 0.0
        # Unaligned beta slice parity
        b_sl = b96[:, 1:65, :]
        cu64 = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        osl, _ = torch.ops.cce.flash_kda_fwd(
            q96[:, :64].contiguous(), k96[:, :64].contiguous(), v96[:, :64].contiguous(), g96[:, :64].contiguous(),
            b_sl, al96, db96, scale, -5.0, None, cu64, None, None, False, False, None, 0, False, False, False,
            None, None, None, None,
        )
        ocg, _ = torch.ops.cce.flash_kda_fwd(
            q96[:, :64].contiguous(), k96[:, :64].contiguous(), v96[:, :64].contiguous(), g96[:, :64].contiguous(),
            b_sl.clone(), al96, db96, scale, -5.0, None, cu64, None, None, False, False, None, 0, False, False, False,
            None, None, None, None,
        )
        torch.npu.synchronize()
        assert (osl.float() - ocg.float()).abs().max().item() == 0.0
    print("[Case 14 NO-TP H=96/33 2D Strided Beta DMA + Varlen N=1 Preemptive + DP Padding + Unaligned Beta Slice] OK")


    # Case 15 (v19.5 Isolated flash_kda_recurrent.cce: Varlen T_total<=4 + OutputH + track_state + empty seq)
    with torch.no_grad():
        for tc_val in (0, 1, -1):
            q1 = torch.randn((1, 1, 96, D), dtype=torch.bfloat16, device=dev) * 0.1
            k1 = torch.randn_like(q1) * 0.1
            v1 = torch.randn_like(q1) * 0.1
            g1 = torch.randn_like(q1) * 0.1
            b1 = torch.randn((1, 1, 96), dtype=torch.bfloat16, device=dev) * 0.1
            s1 = torch.randn((1, 96, D, D), dtype=torch.float32, device=dev) * 0.05
            cu1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
            tc1 = torch.tensor([tc_val], dtype=torch.int32, device=dev)
            tr_r = torch.full((1, 96, D, D), -7.0, dtype=torch.float32, device=dev)
            tr_f = torch.full((1, 96, D, D), -7.0, dtype=torch.float32, device=dev)
            o_r, fs_r = torch.ops.cce.flash_kda_fwd(
                q1, k1, v1, g1, b1, al96, db96, scale, -5.0, s1, cu1, None, None,
                False, True, torch.float32, 0, False, False, False, None, tr_r, tc1, None,
            )
            o_f, fs_f = torch.ops.cce.flash_kda_fwd(
                q1, k1, v1, g1, b1, al96, db96, scale, -5.0, s1, cu1, None, None,
                False, True, torch.float32, 1, False, False, False, None, tr_f, tc1, None,
            )
            torch.npu.synchronize()
            assert (o_r.float() - o_f.float()).abs().max().item() < 2e-3
            assert (fs_r.float() - fs_f.float()).abs().max().item() < 2e-3
            assert (tr_r - tr_f).abs().max().item() < 2e-3
        # Mixed [1, 0, 2, 1] varlen with empty seq, -1 slot, has_initial_state, output_h & track_state
        for st_dt, oh_dt in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
            qm = torch.randn((1, 4, 12, D), dtype=torch.bfloat16, device=dev) * 0.1
            km = torch.randn_like(qm) * 0.1
            vm = torch.randn_like(qm) * 0.1
            gm = torch.randn_like(qm) * 0.1
            bm = torch.randn((1, 4, 12), dtype=torch.bfloat16, device=dev) * 0.1
            alm = torch.zeros((12,), dtype=torch.float32, device=dev)
            dbm = torch.zeros((12, D), dtype=torch.float32, device=dev)
            cum = torch.tensor([0, 1, 1, 3, 4], dtype=torch.int32, device=dev)
            pr = torch.randn((6, 12, D, D), dtype=st_dt, device=dev) * 0.05
            pf = pr.clone()
            sidx = torch.tensor([3, 1, 5, -1], dtype=torch.int32, device=dev)
            hinit = torch.tensor([True, True, False, True], dtype=torch.bool, device=dev)
            tcm = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=dev)
            trr = torch.full((4, 12, D, D), -3.0, dtype=torch.float32, device=dev)
            trf = torch.full((4, 12, D, D), -3.0, dtype=torch.float32, device=dev)
            ohr = torch.empty((3, 12, D, D), dtype=oh_dt, device=dev)
            ohf = torch.empty((3, 12, D, D), dtype=oh_dt, device=dev)
            orr, orf = torch.empty_like(qm), torch.empty_like(qm)
            torch.ops.cce.flash_kda_fwd_out(
                qm, km, vm, gm, bm, alm, dbm, orr, scale, -5.0, pr, pr, cum, sidx, hinit,
                False, 0, False, False, False, ohr, trr, tcm, None,
            )
            torch.ops.cce.flash_kda_fwd_out(
                qm, km, vm, gm, bm, alm, dbm, orf, scale, -5.0, pf, pf, cum, sidx, hinit,
                False, 1, False, False, False, ohf, trf, tcm, None,
            )
            torch.npu.synchronize()
            assert (orr.float() - orf.float()).abs().max().item() < 2e-3
            assert (pr.float() - pf.float()).abs().max().item() < 2e-3
            assert (trr - trf).abs().max().item() < 2e-3
            assert (ohr.float() - ohf.float()).abs().max().item() < 2e-3
    print("[Case 15 Isolated Recurrent Fast Path (H=96 T<=4 Varlen + OutputH + track_state + Empty Seq)] OK")

    print("[ALL NPU VERIFICATION CHECKS PASSED]")


if __name__ == "__main__":
    main()
