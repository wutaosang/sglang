# 迁移指南：从原始版本（v1）升级至 v4

本指南面向已接入原始交付版（`MXFP8-MQA-Ascend950` v1，或基于 v1 修改过 `paged.py` 以适配 132B 逐行分页缓存的版本）的接入方，帮助快速、低风险地迁移至 **v4（统一 3 核单算子融合直读版）**。

核心变化一句话总结：**删掉 `pack_scale_planes`、`alloc_paged_workspace` 和 `workspace=`，直接把上游逐行 `144B`/`132B` 缓存和行优先 `q_scale` 传给 `score_paged` 即可。**

---

## 1. 变更总览（v1 → v4）

| 变更项 | 原始版本（v1） | v4 新版 | 迁移动作 |
|---|---|---|---|
| **导出 API** | `score_contiguous`, `score_paged`, `select_schedule`, `pack_scale_planes`, `alloc_paged_workspace`, `PagedWorkspace` | 仅保留 `score_contiguous`, `score_paged`, `select_schedule` | **删除** `pack_scale_planes`、`alloc_paged_workspace`、`PagedWorkspace` 的导入与调用 |
| **分页解页与显存** | 独立 `paged.py` 先解页到 `workspace`，再调打分核（2 个 kernel + 全量 D2D workspace） | 核内 MTE2 直接跨步读物理页，**无 `workspace` 参数**，单次调用严格 **1 个 TileLang kernel** | **删除** `workspace=...` 参数与所有自定义解页脚本 |
| **`fused_cache` 格式** | `uint8 [pages, 128, 1, 132]`，页内分形布局（先 `[4,128,32]` payload 后 `[8,2,16,2]` scale） | **统一逐 token 行交织**，自动按末维识别：<br>• `144`：`[128B data \| 4B scale \| 12B zero pad]`（直连 `compressor r2.4`）<br>• `132`：`[128B data \| 4B scale]`（紧凑逐行格式） | 不再支持旧分形布局；上游逐行 132B/144B 缓存**零拷贝直传**，144B 无需切片去填充 |
| **`q_scale` / `k_scale`** | 仅接受平面 `[2, N]` `int16/uint16`，需先调 `pack_scale_planes`（游离 PyTorch 转置） | **推荐使用行优先** `uint8 [..., 4]` 或 `int16/uint16 [..., 2]`（MTE2 `dn2nz` 零拷贝直读）；同时**零拷贝兼容**旧平面 `[2, N]` | 删掉 `pack_scale_planes(...)` 直接传行优先 scale；旧平面 `[2, N]` 不改也能跑 |
| **`grid` 参数** | 必填，且仅允许 `8` / `16` / `32` | 可选，**默认 `grid=None` 自动查询设备 `cube_core_num`**；也支持任意正整数 `grid >= 1` | 改为省略 `grid`（或传 `grid=None`），自动适配 28/32 等任意核数设备 |
| **`check_metadata`** | 默认 `True`（每次触发 `.tolist()` D2H 同步） | 默认 `False`（热路径 **0 D2H 同步**，原生支持 ACLGraph 捕获） | 联调阶段可临时传 `check_metadata=True`，上线保持默认 `False` |
| **`mode` 枚举** | `"auto"`, `"prefill"`, `"decode"`, `"decode_reuse"` | `"auto"`, `"prefill"`, `"decode"`（已移除 `"decode_reuse"`） | 删除 `mode="decode_reuse"` 分支，Decode 统一用 `"auto"` 或 `"decode"` |
| **Strided 切片** | `block_table`、`out` 要求 C 连续 | `block_table` 全路径支持 `stride(0) >= cols, stride(1) == 1`；`out` 在分页与 Decode 路径支持带行步长切片 | 去掉多余的 `.contiguous()` 拷贝；预分配 `out[rows, ceil(width/128)*128]` 可零拷贝对接 `deep_select` |
| **内核与分发** | 7 个核（含静态 `score.py`、`paged.py` 与 3 个 Prefill 核） | **3 个全动态核**：1 个统一 Prefill 核（`medium_n160`，8-Q L0A + Zigzag）+ 2 个 Decode 核（连续/分页） | `select_schedule` 在全部 Prefill 区间统一返回 `"medium_n160"` |

---

## 2. Before / After 代码改造对照

### 2.1 分页路径（`score_paged`，最常用）

**迁移前（v1）：**
```python
from mxfp8_mqa import score_paged, pack_scale_planes, alloc_paged_workspace

# 1. 游离 PyTorch 转置打包 scale
qs = pack_scale_planes(q_sf_words)  # [rows, 64, 2] -> [2, rows*64]

# 2. 为独立解页核分配临时 workspace（显存开销大，且发射 2 个 kernel）
ws = alloc_paged_workspace(block_table, rows)

# 3. 必须传 grid=32 且默认触发 D2H 元数据校验
logits = score_paged(
    q, qs, fused_cache, weights,
    block_table, row_request, visible,
    width=width,
    grid=32,
    weight_scale=weight_scale,
    out=out,
    workspace=ws,
    check_metadata=False,
    mode="auto",
)
```

**迁移后（v4）：**
```python
from mxfp8_mqa import score_paged

# 1. q_scale 直接传行优先 uint8 [rows, 64, 4]（或 uint16/int16 [rows, 64, 2]），无需 pack_scale_planes
# 2. fused_cache 直接传上游 uint8 [pages, 128, 1, 144]（compressor r2.4）或 [pages, 128, 1, 132]
# 3. 无需 alloc_paged_workspace / workspace 参数，单次调用仅发射 1 个 TileLang 算子
# 4. grid=None 自动探测设备核数；check_metadata 默认 False（0 D2H 同步）
logits = score_paged(
    q, q_scale, fused_cache, weights,
    block_table, row_request, visible,
    width=width,
    weight_scale=weight_scale,
    out=out,      # 建议预分配连续 FP32 [rows, ceil(width/128)*128]，可直接零拷贝喂给 deep_select
    mode="auto",  # 或显式 "prefill" / "decode"
)
```

### 2.2 连续路径（`score_contiguous`）

**迁移前（v1）：**
```python
from mxfp8_mqa import score_contiguous, pack_scale_planes

qs = pack_scale_planes(q_sf_words)
ks = pack_scale_planes(k_sf_words)
logits = score_contiguous(
    q, qs, k, ks, weights, starts, ends,
    width=width, grid=32, weight_scale=weight_scale,
    check_metadata=False, mode="auto",
)
```

**迁移后（v4）：**
```python
from mxfp8_mqa import score_contiguous

# q_scale / k_scale 直接传行优先 uint8 [..., 4] 或 uint16/int16 [..., 2]（也兼容旧平面 [2, N]）
logits = score_contiguous(
    q, q_scale, k, k_scale, weights, starts, ends,
    width=width, weight_scale=weight_scale, out=out, mode="auto",
)
```

---

## 3. 逐项检查清单（特别注意 5 个易踩坑点）

1. **`fused_cache` 页内字节布局必须为“逐 token 行交织”**
   - 每个物理页含 `128` 个压缩 token，第 `t` 行（`0 <= t < 128`）存放：`[0:128]` 为 128B `float8_e4m3fn` 数据、`[128:132]` 为 4B `uint8` UE8M0 块尺度（每 32 通道 1 字节，小端对应通道 `0..31, 32..63, 64..95, 96..127`）；`144B` 格式尾部 `[132:144]` 为 12B 写零填充（核内自动跳过）。
   - 如果此前保留了旧 v1 的分形打包逻辑（整页 payload 后接整页 scale），**必须切换为上游逐行交织格式**，否则计算结果数值错误。
   - 如果此前自行魔改过 `paged.py` 来解 132B 逐行缓存，**现在可以直接删除该魔改**，v4 的 `score_paged` 已核内零拷贝原生支持 132B 与 144B。

2. **Decode 自动路由与显式 `mode="decode"` 约束**
   - `mode="auto"` 下：
     - `score_paged` 在 `rows == block_table.shape[0] * 6`（即每请求恰好 6 行，MTP6/Q6）时路由到 `decode_dynamic_paged`；
     - `score_contiguous` 在 `0 < rows <= 768` 且 `rows % 6 == 0` 时路由到 `decode_dynamic_contiguous`；
     - 其余情况路由到统一 Prefill 核 `medium_n160`。
   - Decode 核要求：**BF16 权重 + `weight_scale`**（FP32 权重在 `mode="auto"` 下会自动回退到 `medium_n160`，在 `mode="decode"` 下会抛 `ValueError`），且每组 6 行共享同一个 `row_request`（或 `starts`）。
   - 若 Decode 阶段 `Q_per_request != 6`（例如单 token `Q=1` 或 `Q=4`），直接传 `mode="auto"` 或 `mode="prefill"` 即可由统一核正确处理。

3. **预分配 `out` 与下游 `deep_select.interface.topk` 零拷贝对接**
   - `score_paged` / `score_contiguous` 返回的 `logits` 是 `out[:, :width]` 视图；当 `width` 不是 128 的倍数时，`out[:, :width]` 非连续。
   - **最佳实践**：外部预分配连续 `out = torch.empty((rows, pitch), dtype=torch.float32, device=device)`（`pitch = ((width + 127) // 128) * 128`），打分完成后**直接把连续 `out` 与 `end=visible` 传给 `deep_select.interface.topk`**，避免对 `logits` 调 `.contiguous()` 触发整块 D2D 拷贝（详见 `examples/`）。

4. **首次调用编译缓存与 ACLGraph 捕获**
   - 核按 `(grid, fused, row_bytes, qs_row_major)` 缓存编译；正式跑 ACLGraph 捕获前请先用目标规格热身 1 次以完成 JIT 编译，之后 `check_metadata=False`（默认）热路径无任何主机同步，可直接入图。

5. **旧单测或调度名断言**
   - 若上游测试里硬编码断言 `select_schedule(...) == "short_paired_bands"` 或 `"pair_reuse"`，请统一更新为 `"medium_n160"`。

---

## 4. 常见迁移报错速查

| 报错现象 | 原因 | 解决方法 |
|---|---|---|
| `ImportError: cannot import name 'pack_scale_planes' / 'alloc_paged_workspace'` | v4 已删除这两个废弃符号 | 从 import 和业务代码中删除，直接传行优先 `q_scale` 且不传 `workspace` |
| `TypeError: score_paged() got an unexpected keyword argument 'workspace'` | 调用点仍传入旧参数 `workspace=` | 删除 `workspace=` 参数 |
| `ValueError: fused_cache: expected uint8 [pages, 128, 1, 144] or [pages, 128, 1, 132]` | `fused_cache` 形状或 dtype 不符 | 确认传入 4D 连续 `uint8`，末维为 `144` 或 `132` |
| `ValueError: mode must be auto, prefill or decode` | 传入了已废弃的 `mode="decode_reuse"` | 改为 `mode="auto"` 或 `mode="decode"` |
| `ValueError: decode requires BF16 weights...` | `mode="decode"` 下传入了 FP32 权重或每组 6 行请求号不一致 | 改用 BF16 权重 + `weight_scale`，或改用 `mode="auto"` / `"prefill"` |
| 结果数值整体不对但未报错 | `fused_cache` 仍是旧 v1 分形布局，或 `q_scale` 字节序/通道组顺序不匹配 | 核对每行前 128B 为 E4M3FN、第 128–131B 为 4 组 UE8M0，并用下方示例对拍 |

---

## 5. 迁移后一键验收

在交付包根目录下依次执行：

```bash
# 1. 文件完整性与 CPU 契约单测（无 NPU 依赖）
sha256sum -c SHA256SUMS
python -m unittest -q

# 2. 两套端到端接网示例 CPU 自检（144B 标准 & 132B 紧凑）
python examples/pipeline_144b_compressor_mqa_deepselect.py --backend cpu
python examples/pipeline_132b_compressor_mqa_deepselect.py --backend cpu

# 3. NPU 实卡精度回归（144B & 132B，全动态核数）
python check.py --device 0 --row-bytes 144
python check.py --device 0 --row-bytes 132
python -B check_dynamic.py --row-bytes 144
python -B check_dynamic.py --row-bytes 132
```

完整端到端接网代码（含上游 `compressor` → `score_paged` → 下游 `deep_select` 的详细中文注释）见 [`examples/README.md`](examples/README.md)。
