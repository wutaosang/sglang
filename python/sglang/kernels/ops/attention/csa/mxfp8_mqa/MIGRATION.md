# 迁移指南：升级至 v7

本指南面向 v1 / v4 / v5 / v6 接入方，帮助平滑升级至 **v7（纯分页 + 原生 FP32/BF16 权重 + Flat-1D 平铺调度 + `2×AIV` Scale 卸载 + 规范命名版）**。

- **如果你已接入 v6 的 `score_paged`**：**调用签名 100% 兼容**，直接替换包即可获得 `Q=1..8` 全面提速（冷 HBM `Q=1,2` `~1.6×`、`Q=3,4` `~1.9×–2.1×`、`Q=6,8` 达 `91.9%–92.4%` MFU）。
- **命名规范变更**：若业务代码或单测中直接引用了内部模块名或 `select_schedule` 返回字符串，请按表更新：

| 项目 | v6 旧名称 | v7 规范名称 |
|---|---|---|
| Prefill 模块 / 算子 / 调度名 | `prefill_medium_n160.py` / `mqa_prefill_v5_bankpart_paged` / `"medium_n160"` | **`prefill.py` / `mqa_prefill_kernel` / `"prefill"`** |
| Memory-bound Decode (`Q ∈ {1, 2}`) | `decode_membound_paged.py` / `mqa_decode_membound_paged` / `"decode_membound_paged"` | **`decode_membound.py` / `mqa_decode_membound_kernel` / `"decode_membound"`** |
| Compute-bound Decode (`Q ∈ [3, 8]`) | `decode_dynamic_paged.py` / `mqa_decode_dynamic_paged` / `"decode_dynamic_paged"` | **`decode_computebound.py` / `mqa_decode_computebound_kernel` / `"decode_computebound"`** |

---

## 1. 推荐调用示例（`score_paged`）

```python
from mxfp8_mqa import score_paged

# BF16 权重 + 宿主机标量 weight_scale
logits = score_paged(
    q, q_scale, fused_cache, weights_bf16,
    block_table, row_request, visible,
    width=width,
    weight_scale=weight_scale,
    out=out,      # 建议预分配连续 FP32 [rows, ceil(width/128)*128]，零拷贝喂给 deep_select
    mode="auto",  # 或显式 "prefill" / "decode"
)

# 有效 FP32 权重（省略 weight_scale，同样直进 Decode 专用核）
logits = score_paged(
    q, q_scale, fused_cache, weights_fp32,
    block_table, row_request, visible,
    width=width,
    out=out,
    mode="auto",
)
```

---

## 2. 路由与契约要点

1. **纯分页架构**：已彻底移除 `score_contiguous`，`select_schedule` 仅支持 `layout="paged"`；`fused_cache` 支持逐行交织 `144B`（`compressor r2.4`）与 `132B`（紧凑格式）。
2. **`Q`（MTP）分档路由**：
   - `Q ∈ {1, 2}` → `decode_membound`（`mqa_decode_membound_kernel`）
   - `Q ∈ [3, 8]` → `decode_computebound`（`mqa_decode_computebound_kernel`）
   - `Q ≥ 9` 或非均匀请求 → `prefill`（`mqa_prefill_kernel`）；显式 `mode="decode"` 时若不满足 `Q ∈ [1, 8]` 则抛出 `ValueError`。
3. **BF16 / FP32 权重全路径原生支持**：传 BF16 时须提供有限 `weight_scale`；传 FP32 时省略 `weight_scale`（`None`）。
4. **零 D2H 同步与 ACLGraph**：`check_metadata` 默认 `False`；首次运行按 `(grid, q_per_req, fused, row_bytes, qs_row_major)` 缓存编译。

---

## 3. 一键验收

```bash
sha256sum -c SHA256SUMS
python -B -m unittest -q
python examples/pipeline_144b_compressor_mqa_deepselect.py --backend cpu
python examples/pipeline_132b_compressor_mqa_deepselect.py --backend cpu
python check.py --device 0 --row-bytes 144 --weights both
python check.py --device 0 --row-bytes 132 --weights both
python -B check_dynamic.py --row-bytes 144
python -B check_dynamic.py --row-bytes 132
```
