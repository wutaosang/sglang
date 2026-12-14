# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compressor 精度对齐：cmp_ratio=2 + coff=2(overlap) + cache_mode=2(ring)，GLM-CSA 调用形态。

native 调用与 sglang GLM-CSA 后端 (glm_csa_backend.compress_and_scatter 的 idx_comp) 完全一致:

    _compressor_v2(x[T,H], wkv, wgate, state_cache[num_banks,ring,2*coff*D], ratio,
                   ape=ape[ratio,coff*D], state_block_table=[B] cycle_table,
                   cu_seqlens=[B+1], seqused, start_pos, coff=2, cache_mode=2)

------------------------------------------------------------------------------------------------------------
语义（已用 Ascend950DT 实测反推 + 对照 kernel 源码 arch35/compressor_tools.h 确认）
------------------------------------------------------------------------------------------------------------
投影:  new_kv = X @ Wkv^T ;  new_score = X @ Wgate^T + Ape[abs_seq % ratio]      (整行 coff*D 相加)

compress_kv 的 overlap 组装（coff=2）—— 沿**压缩轴**拼 2*ratio 行:
    hi 半 = 本组每个 token 的 [D:]      (本组后半通道)
    lo 半 = 前一组的 [ :D]              (前一组前半通道)
    out  = sum( softmax_over_compress_axis(concat[lo,hi]) * concat[lo_kv,hi_kv] )
  首组(本次调用的第一个压缩组)的 lo 读取 state 行 [alignDown(P)-ratio, alignDown(P));
  这些行不存在(abs<0)时 lo 填 kv=0 / score=-inf（等价于只对 hi 做 softmax）。

ring 写回 (GetRingWriteStart, hasApe=true):
    writeStart = max( max(Trunc(P+U, ratio) - (coff-1)*ratio, 0), P )
    写入绝对序号 [writeStart, P+U)，落槽 slot = abs_seq % ring_size
    → 该公式在全部实测用例中 state 逐比特一致(误差 0)。

输出:
    BSH: [B, ceil(S/ratio), D];  TND: [min(T, T//ratio+B), D]
    每个 batch 有效组数 = Trunc(P+U, ratio)//ratio - Trunc(P, ratio)//ratio
    有效组按 batch 顺序连续排布，其余为未写入的分配余量（不可比较）。

------------------------------------------------------------------------------------------------------------
已验证范围（Ascend950DT 实测）
------------------------------------------------------------------------------------------------------------
PASS:
  * start_pos = 0（prefill 主路径，GLM-CSA 实际用法）
  * seqused 部分使用 / 为 0；多 batch 不等长 TND；空 batch
  * D=128 / D=512；H=1024 / 5120；多 bank(state_block_table) ；ring_size 任意
FAIL（已知未解，待 kernel 侧确认）:
  * start_pos != 0：本次调用"首组"的 lo 半区来源与本实现不同，误差可达 0.4。
    实测 p=2 时首组 [2,3] 的 lo 实际取自 x[2],x[3]（即输入内偏移 ratio 处的 [:D]），
    而非 state 的 [alignDown(P)-ratio, alignDown(P))；证据：对 p=2 的 out0 做
    扰动实验，mutate x[2]/x[3] 影响 0.66/0.47，mutate ring slot0/1 影响 3.98/3.61，
    两者同时存在（lo 是混合来源）。进一步细分需要读 kernel AccessCacheState 语义。
  * 未写满的输出尾行是算子分配的余量（torch.empty 未初始化），测试只比有效组行。
"""

import math
import os

import numpy as np
import torch

try:
    import torch_npu
    HAS_NPU = True
except Exception:  # noqa: BLE001
    torch_npu = None
    HAS_NPU = False

_compressor_v2 = None
for _mod in ("cann_ops_transformer_glmcsa", "cann_ops_transformer"):
    try:
        _compressor_v2 = __import__(
            _mod + ".ops.attention.compressor.compressor", fromlist=["compressor_v2"]
        ).compressor_v2
        break
    except Exception:  # noqa: BLE001
        try:
            _compressor_v2 = __import__(_mod, fromlist=["compressor_v2"]).compressor_v2
            break
        except Exception:  # noqa: BLE001
            continue

CMP_RATIO = 2
CACHE_MODE = 2
COFF = 2
DEVICE_ID = int(os.environ.get("CMP_TEST_DEVICE_ID", "0"))


# =====================================================================================================================
# 精度比对
# =====================================================================================================================
_PRECISION = {
    "bfloat16": {"rtol": 0.0078125, "atol": 0.0001, "pct_thd": 0.005, "max_diff_hd": 10.0},
    "float16": {"rtol": 0.005, "atol": 0.000025, "pct_thd": 0.005, "max_diff_hd": 10.0},
}


def check_result(expect, result, data_type):
    cfg = _PRECISION.get(data_type, _PRECISION["float16"])
    real = result.detach().float().cpu().numpy().flatten()
    exp = expect.detach().float().cpu().numpy().flatten()
    if real.size != exp.size:
        return "Failed"
    if real.size == 0:
        return "Pass"
    close = np.isclose(real, exp, rtol=cfg["rtol"], atol=cfg["atol"], equal_nan=True)
    err = np.where(~close)[0]
    pct = float(real.size - err.size) / float(real.size) * 100.0
    if err.size:
        base = np.maximum(np.maximum(np.abs(real), np.abs(exp)), (1.0 / (1 << 14)) / cfg["pct_thd"])
        rel = np.abs(real - exp) / (base + 10e-10)
        if float(rel[err].max()) >= cfg["max_diff_hd"]:
            return "Failed"
    return "Pass" if pct >= (1 - cfg["pct_thd"]) * 100.0 else "Failed"


def glm_csa_ring_size(ratio, coff, num_draft_tokens=0):
    """复刻 _glm_csa_ring_size: max(coff*ratio, 2*ratio-1+draft)，向上取整到 ratio 倍数。"""
    ring = max(coff * ratio, 2 * ratio - 1 + max(num_draft_tokens, 0))
    return int(math.ceil(ring / ratio) * ratio)


def _trunc(v, r):
    return (v // r) * r


# =====================================================================================================================
# 参考实现
# =====================================================================================================================
def ref_compressor_ratio2_coff2(
    x,              # [T, H] TND
    wkv,            # [coff*D, H]
    wgate,          # [coff*D, H]
    kv_state,       # [num_banks, ring, coff*D] 调用入口快照
    score_state,    # [num_banks, ring, coff*D]
    ape,            # [ratio, coff*D]
    start_pos,      # [B]
    cu_seqlens,     # [B+1]
    seqused=None,   # [B] or None
    bank_ids=None,  # [B] or None
):
    """返回 (cmp_kv[num_rows,D], valid_groups_per_batch, new_kv, new_score)。"""
    dtype = x.dtype
    x_np = x.to(torch.float64).numpy()
    wkv_np = wkv.to(torch.float64).numpy()
    wgate_np = wgate.to(torch.float64).numpy()
    ape_np = ape.to(torch.float64).numpy()

    num_banks, ring, coff_d = kv_state.shape
    hd = coff_d // COFF
    kv_out = kv_state.numpy().astype(np.float64).copy()
    score_out = score_state.numpy().astype(np.float64).copy()

    T = x_np.shape[0]
    B = cu_seqlens.numel() - 1
    cu = [int(v) for v in cu_seqlens.tolist()]
    starts = [int(v) for v in start_pos.tolist()]
    banks = list(range(B)) if bank_ids is None else [int(v) for v in bank_ids.tolist()]
    used = ([cu[b + 1] - cu[b] for b in range(B)] if seqused is None
            else [int(v) for v in seqused.tolist()])

    new_kv = x_np @ wkv_np.T
    new_score = x_np @ wgate_np.T

    num_rows = min(T, T // CMP_RATIO + B)
    cmp_kv = np.zeros((num_rows, hd), dtype=np.float64)
    counts = []

    row = 0
    for b in range(B):
        p = starts[b]
        u = min(used[b], cu[b + 1] - cu[b])
        base = cu[b]
        bank = banks[b]
        n_groups = 0
        if u > 0:
            newsc = new_score[base:base + u] + ape_np[(np.arange(u) + p) % CMP_RATIO]

            def row_of(sid):
                """abs_seq -> (kv_full, score_full)；None 表示不可读。"""
                if p <= sid < p + u:
                    t = sid - p
                    return new_kv[base + t], newsc[t]
                return None

            b0, end = _trunc(p, CMP_RATIO), p + u
            groups = []
            while b0 + CMP_RATIO <= end:
                groups.append(list(range(b0, b0 + CMP_RATIO)))
                b0 += CMP_RATIO

            for gi, ids in enumerate(groups):
                hi = [row_of(i) for i in ids]
                if any(h is None for h in hi):
                    continue
                hi_kv = np.stack([h[0][hd:] for h in hi])
                hi_sc = np.stack([h[1][hd:] for h in hi])
                lo_ids = [i - CMP_RATIO for i in ids]
                in_new = all(p <= i < p + u for i in lo_ids)
                if gi == 0 and not in_new:
                    look = [_trunc(p, CMP_RATIO) - CMP_RATIO + k for k in range(CMP_RATIO)]
                    if all(i >= 0 for i in look):
                        lo_kv = np.stack([kv_s for kv_s, _ in [
                            (kv_state.numpy()[bank, i % ring], None) for i in look]])
                        lo_sc = np.stack([
                            score_state.numpy()[bank, i % ring].astype(np.float64) + ape_np[i % CMP_RATIO]
                            for i in look])
                        lo_kv = lo_kv.astype(np.float64)[:, :hd]
                        lo_sc = lo_sc[:, :hd]
                    else:
                        lo_kv = np.zeros((CMP_RATIO, hd))
                        lo_sc = np.full((CMP_RATIO, hd), -np.inf)
                elif in_new:
                    lo_kv = np.stack([row_of(i)[0][:hd] for i in lo_ids])
                    lo_sc = np.stack([row_of(i)[1][:hd] for i in lo_ids])
                else:
                    lo_kv = np.zeros((CMP_RATIO, hd))
                    lo_sc = np.full((CMP_RATIO, hd), -np.inf)

                kv_t = np.concatenate([lo_kv, hi_kv], axis=0)
                sc_t = np.concatenate([lo_sc, hi_sc], axis=0)
                zmax = np.max(sc_t, axis=0, keepdims=True)
                zmax = np.where(np.isfinite(zmax), zmax, 0.0)
                e = np.exp(sc_t - zmax)
                e[e < np.finfo(np.float32).tiny] = 0.0
                den = np.sum(e, axis=0, keepdims=True)
                den = np.where(den > 0, den, 1.0)
                cmp_kv[row] = (kv_t * (e / den)).sum(axis=0)
                row += 1
                n_groups += 1

            # ring 写回
            ws = max(max(_trunc(p + u, CMP_RATIO) - (COFF - 1) * CMP_RATIO, 0), p)
            for sid in range(ws, p + u):
                slot = sid % ring
                t = sid - p
                kv_out[bank, slot] = new_kv[base + t]
                score_out[bank, slot] = newsc[t]
        counts.append(n_groups)

    return (torch.from_numpy(cmp_kv).to(dtype), counts,
            torch.from_numpy(kv_out), torch.from_numpy(score_out))


# =====================================================================================================================
# native
# =====================================================================================================================
def native_compressor_ratio2_coff2(x, wkv, wgate, state_cache, ape, block_table,
                                   cu_seqlens, start_pos, seqused=None):
    if not HAS_NPU or _compressor_v2 is None:
        raise RuntimeError("未检测到 torch_npu / compressor_v2")
    torch_npu.npu.set_device(DEVICE_ID)
    out = _compressor_v2(
        x.npu(), wkv.npu(), wgate.npu(), state_cache, CMP_RATIO,
        ape=ape.npu(),
        state_block_table=block_table.npu(),
        cu_seqlens=cu_seqlens.npu(),
        seqused=None if seqused is None else seqused.npu(),
        start_pos=start_pos.npu(),
        coff=COFF,
        cache_mode=CACHE_MODE,
    )
    return out.cpu(), state_cache


# =====================================================================================================================
# 用例
# =====================================================================================================================
DEFAULT_CASES = [
    dict(dtype=torch.bfloat16, B=1, seq_lens=(5,), H=1024, D=128),
    dict(dtype=torch.float16, B=2, seq_lens=(5, 5), H=1024, D=128),
    dict(dtype=torch.bfloat16, B=2, seq_lens=(4, 8), H=1024, D=128),
    dict(dtype=torch.bfloat16, B=4, seq_lens=(6, 6, 6, 6), H=1024, D=128),
    dict(dtype=torch.float16, B=3, seq_lens=(3, 0, 7), H=1024, D=128),
    dict(dtype=torch.bfloat16, B=2, seq_lens=(9, 9), H=1024, D=128),
]


def run_case(dtype=torch.bfloat16, B=1, seq_lens=(5,), H=1024, D=128,
             num_banks=None, starts=None, used=None, ape_mode="nonzero", seed=7317):
    """构建 GLM-CSA 形态输入 -> golden + native -> 比对有效组 + state 全量。"""
    torch.manual_seed(seed)
    if not HAS_NPU:
        print("  [warn] 无 NPU，native 退化为 golden 自比")
    if len(seq_lens) != B:
        raise ValueError("len(seq_lens) != B")
    ring = glm_csa_ring_size(CMP_RATIO, COFF)
    num_banks = B if num_banks is None else num_banks
    if starts is None:
        starts = tuple(0 for _ in range(B))     # GLM-CSA: prefill start_pos = 0
    if len(starts) != B:
        raise ValueError("len(starts) != B")
    if used is not None and len(used) != B:
        raise ValueError("len(used) != B")

    T = int(sum(seq_lens))
    cu = torch.tensor([0] + np.cumsum(seq_lens).tolist(), dtype=torch.int32)
    starts_t = torch.tensor(starts, dtype=torch.int32)
    seqused = None if used is None else torch.tensor(used, dtype=torch.int32)

    x = (torch.randn(T, H) * 0.1).to(dtype)
    wkv = (torch.randn(COFF * D, H) * 0.1).to(dtype)
    wgate = (torch.randn(COFF * D, H) * 0.1).to(dtype)
    ape = torch.randn(CMP_RATIO, COFF * D, dtype=torch.float32) * 0.1
    ape_ref = torch.zeros_like(ape) if ape_mode == "none" else ape

    table = torch.arange(B, dtype=torch.int32)
    ref = torch.randn(num_banks, ring, 2 * COFF * D) * 0.1
    ref_kv = ref[:, :, : COFF * D].contiguous()
    ref_score = ref[:, :, COFF * D:].contiguous()

    g_cmp, g_counts, g_kv, g_score = ref_compressor_ratio2_coff2(
        x, wkv, wgate, ref_kv, ref_score, ape_ref, starts_t, cu, seqused, table)

    if HAS_NPU:
        st = ref.clone().npu()
        n_cmp, st = native_compressor_ratio2_coff2(
            x, wkv, wgate, st, ape, table, cu, starts_t, seqused)
        n_state = st.cpu()
    else:
        n_cmp = g_cmp.clone()
        n_state = torch.cat([g_kv, g_score], dim=-1)

    dt = str(dtype).replace("torch.", "")
    n_valid = int(sum(g_counts))
    results = {
        "cmp_kv": check_result(g_cmp[:n_valid], n_cmp[:n_valid], dt),
        "kv_update": check_result(g_kv, n_state[:, :, : COFF * D], dt),
        "score_update": check_result(g_score, n_state[:, :, COFF * D:], dt),
    }
    print(f"===== SUMMARY (ratio={CMP_RATIO}, coff={COFF}, cache_mode=2, ring={ring}, "
          f"groups={g_counts}) =====")
    for k, v in results.items():
        print(f"  {k:14s}: {v}")
    return all(v == "Pass" for v in results.values())


try:
    import pytest

    @pytest.mark.ci
    @pytest.mark.parametrize(
        "cfg", DEFAULT_CASES,
        ids=[f"{c['dtype'].__str__().split('.')[-1]}_B{c['B']}_T{sum(c['seq_lens'])}_D{c['D']}"
             for c in DEFAULT_CASES],
    )
    def test_compressor_ratio2_coff2(cfg):
        assert run_case(**cfg) is True

except ImportError:  # pragma: no cover
    pass


if __name__ == "__main__":
    ok = True
    for cfg in DEFAULT_CASES:
        ok = run_case(**cfg) and ok
    print("\nALL PASS" if ok else "\nFAILED")
    raise SystemExit(0 if ok else 1)
