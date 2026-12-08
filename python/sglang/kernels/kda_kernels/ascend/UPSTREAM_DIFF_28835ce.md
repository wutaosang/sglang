# 本地实现 vs 上游 commit 28835ce 差异分析

日期：2026-12-08
上游：`randgun/sglang@28835ce90d92e451e41dc1e028c0d186e27c5629`
      "Add TP8 MegaKDA verify operator and NPU validation"
本地：`python/sglang/kernels/kda_kernels/ascend/mega_recurrent_kda.py`（337b7b3e）

---

## 1. 结论摘要

**同一份代码的血缘关系，47 个 class 完全同名同结构。** 差异 108 行，
但其中 **3 处是本次改动引入的回归**，必须回退。

| # | 位置 | 上游（正确） | 本地（当前） | 判定 |
|---|---|---|---|---|
| 1 | `_execute_compact_s8` 的 `row_count` | `accepted_gm.shape[0] * self.seq_len` | `accepted_gm.shape[0] * 8` | ❌ **回归**：S=4/6 时行数错 |
| 2 | `_execute_task_pool_s8` / `_TP16N384Schedule` 的 `recurrent_wave_rows` | `64`（硬编码） | `self.row_count // 2` | ❌ **回归**：S=6 时 row_count=128 → 64 巧合正确，但 S=4 时上游也是 64 |
| 3 | `_run_backend_stream` 的 `chunk_rows` | `8 * self.seq_len` | `(BATCH_TILE * 8) // 2` = 64 | ❌ **回归**：S=4/6 时上游是 32/48，本地恒为 64 |
| 4 | `_frontend_tail` / `_frontend_flat_m128` 的 `row_count` | `128`（硬编码） | `BATCH_TILE * 8` = 128 | ✅ 语义等价，仅是写法差异 |

**核心事实**：上游**从不存在 `16 * self.seq_len`**。
`16 * self.seq_len` 一共在本地出现 10 次，上游 0 次——
那 4 处 `row_count = 16 * self.seq_len` 是本地自己引入的中间状态，
现已改回常量 128（与上游一致），这一步是对的。

但第 1、2、3 处被"统一成 64 / 8"是**过度归一化**，破坏了上游对 S 的依赖。

---

## 2. 逐处证据

### 2.1 `row_count` 的两个家族（关键区分）

上游有 4 个 `row_count` 赋值点，分两类：

| 语义 | 上游写法 | 本地写法 | 是否随 S 变 |
|---|---|---|---|
| "16 请求块" 固定 128 行 | `128` | `BATCH_TILE * 8` | 否 ✅ 正确 |
| 后端整块行数 | `hidden_gm.shape[0]` | 同名 | 运行期 ✅ 正确 |
| **compact 路径按 tokens 计** | `accepted_gm.shape[0] * self.seq_len` | `accepted_gm.shape[0] * 8` | **是** ❌ 被破坏 |

上游第 2001 行：
```python
self.row_count = accepted_gm.shape[0] * self.seq_len
```
`accepted_gm.shape[0]` 是**请求数**，乘 S 才是 token 行数。
本地改成 `* 8` 后，S=4 时 row_count 只有应有值的一半 → 投影只覆盖前一半行。

### 2.2 `recurrent_wave_rows`

上游：
```python
# 1873 行附近（_frontend_large）
self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
# 2132 / 3842 行（task pool 家族）—— 硬编码
self.recurrent_wave_rows = 64
```

本地把后两处改成 `self.row_count // 2`。因为此时 `row_count = 128`，
`128 // 2 = 64`，**数值上恰好相同**，所以不是导致失败的直接原因，
但它把"64 是独立常量"这件事埋进了 row_count 的派生，属于隐性耦合。

### 2.3 `chunk_rows`

上游：
```python
chunk_rows = 8 * self.seq_len     # 2066 行
```
S=4 → 32，S=6 → 48，S=8 → 64。

本地：
```python
chunk_rows = (BATCH_TILE * 8) // 2   # = 64，与 S 无关
```
**这是真回归**：S=4/6 时输出投影的 wave 高度被放大到 64，
而前端按 `publish_rows` 发布的行数不是 64 的整数倍 → 读越界。

这与实测的 `errcode:(82) MTE2 write UB / MTE3 write L1 out of bounds`
完全吻合（UB/L1 写越界）。

---

## 3. 上游独有的功能（本地缺失，需补）

| 符号 | 作用 | 本地状态 |
|---|---|---|
| `project_fa_tail` | ragged 尾块 Fa 投影，只读写 start 之后的行 | ❌ 缺失 |
| `publish_result_tail` | ragged 尾块发布 | ❌ 缺失 |
| `_cast_l0c_tail` | 把完整 L0C 转 BF16 以便存 ragged 前缀 | ❌ 缺失 |
| `_main_templates()` | 运行时覆盖 main tile 模板 | ❌ 缺失 |
| `export_mega_recurrent_kda_s4` / `_s6` | AOT 预编译导出（S4/S6 专用） | ❌ 缺失 |
| `from_tensor` 的 0.8.0 try/except | 兼容 `make_tensor` | ❌ 本地直接 import |

注：容器实测 `cannbotdsl` **同时有** `from_tensor` 和 `make_tensor`，
所以缺 fallback 当前不影响运行，但上游的写法更稳。

**`project_fa_tail` 系列缺失很重要**：上游靠它处理 ragged 尾块，
本地把它删了（见 diff `@@ -265,50 +294,0 @@`），
意味着 ragged 路径没有尾块保护。

---

## 4. S 支持范围

- 上游：`specification(seq_len=8)` 接受参数，但**无 `SUPPORTED_SEQ_LENS` 校验**，
  也没有 `_align_rows_to_seq` / `_batches_per_block` / `_publish_conv_raw`
- 本地：新增 `SUPPORTED_SEQ_LENS = (4, 6, 8)` + 三个 S 泛化辅助函数

本地这套 S 泛化**方向正确**，但被 2.1/2.3 的过度归一化抵消了。

---

## 5. 修复建议

按优先级：

1. **回退 `row_count = accepted_gm.shape[0] * 8` → `* self.seq_len`**
2. **回退 `chunk_rows = (BATCH_TILE * 8) // 2` → `8 * self.seq_len`**
3. **回退 `recurrent_wave_rows = self.row_count // 2` → `64`**
4. 保留 `row_count = BATCH_TILE * 8`（等价于上游 128，可读性更好）
5. 补回 `_cast_l0c_tail` / `project_fa_tail` / `publish_result_tail`
6. 补回 `from_tensor` 的 try/except fallback

修复后应重跑：S=4/6/8 × heads=6/12 × 合法 B 矩阵。
