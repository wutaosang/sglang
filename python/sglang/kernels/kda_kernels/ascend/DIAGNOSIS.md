# Mega KDA（Ascend）单算子验证诊断报告

日期：2026-12-07
远端：`141.61.141.58` / 容器 `sglang-zkk` / 工程 `/mnt/share/r00648901/deepinfer/sglang`
本机代码：`python/sglang/kernels/kda_kernels/ascend/`

---

## 1. 结论摘要

单算子验证已从"完全跑不起来"推进到**编译期**，在 `cannbotdsl 0.8.0` 的
MLIR pass 上卡住。共定位并修复 **4 个独立缺陷**（3 个是真实接入缺陷，1 个是 S 泛化遗漏），
剩余 **1 个是 0.8.0 编译器与 kernel 设计的结构性问题**，需要设计决策而非局部修补。

| # | 问题 | 性质 | 状态 |
|---|---|---|---|
| 1 | 本地代码比远端新，远端仍是 `from_tensor` 旧 API | 同步问题 | ✅ 已同步 |
| 2 | `from sglang...ascend import mega_kda` 导入失败 | **真实接入缺陷（阻塞）** | ✅ 已修 |
| 3 | S=6 + 32 核：`auxiliary_rows` 不是 S 的倍数 | **真实逻辑缺陷（行为错误）** | ✅ 已修 |
| 4 | `tile_slice` 动态高度在 UB 上不被支持 | 0.8.0 兼容问题 | ✅ 已修 |
| 5 | L0C 累加器 M 维动态 → matmul pitch 无法证明 | **结构性问题（阻塞）** | ❌ 未解决 |

---

## 2. 环境实测

| 项 | 值 |
|---|---|
| 设备 | 8 × Ascend950DT（npu-smi 25.6.rc3，全部 OK） |
| Python | 3.12.15 |
| torch / torch_npu | 2.13.0+cpu / 2.13.0 |
| **cannbotdsl** | **0.8.0** |
| CANN | 9.2.0 |

说明：`torch.__version__` 显示 `+cpu` 是 torch_npu 的正常表现，`torch.npu.is_available() == True`，可正常使用。

---

## 3. 已修复问题（含证据）

### 3.1 【阻塞·真实缺陷】facade 导入名不存在

**现象**：任何调用方都无法导入算子。

```
ImportError: cannot import name 'mega_kda' from
'sglang.kernels.kda_kernels.ascend'
```

**证据**：两处真实调用方都写 `import ... mega_kda`：

- `srt/models/glm5_next.py:695` → `from sglang.kernels.kda_kernels.ascend import mega_kda`
- `test/kernels/test_mega_recurrent_kda_ascend.py:11` → 同上

但 `ascend/__init__.py` 本身就是 facade 内容，没有导出任何名为 `mega_kda` 的对象。

**危害**：`glm5_next.py` 的 `_prepare_mega_kda` 把异常吞掉后置 `_mega_kda_enabled = False`
（第 709-711 行），于是**整条融合路径静默永久失效**，只留一行日志，线上难以发现。

**修复**：
- 新增 `ascend/mega_kda.py`（facade 主体，内容与原 `__init__.py` 相同）
- `ascend/__init__.py` 改为只做再导出（434 字节）

**验证**：`facade import OK; is_enabled = True`。

### 3.2 【真实缺陷】S=6 + 32 核：辅助阶段行数非 S 对齐

**现象**：`plan()` 在 225 组参数里 2 组产出非法几何。

```
BAD align 6 4 1 32 24 6 8     # rows, main_m, auxiliary_rows
BAD align 6 8 1 32 48 12 16
```

**根因**：`_core32_geometry()` 直接对 `math.gcd(rows, aux)` 取值，而 gcd 不保证结果是 S 的倍数
（`gcd(24, 32) = 8`，S=6 时为 8，不是 6 的倍数）。同函数其它字段都经过
`_align_rows_to_seq`，唯独这一处漏了。

**危害**：块高含非整数个请求，S=6 时辅助阶段会跨请求错位，产出错误结果。
这与 README 反复强调的"块高必须是 S 的整数倍"契约直接冲突。

**修复**：对该字段补 `_align_rows_to_seq(..., seq_len)`。

**验证**：`plan()` 扩到 450 组（S=4/6/8 × TP=4/8/16 × mb=10 档 × cores=5 档），
`rows / main_m / auxiliary_rows / publish_rows` **全部为 S 的整数倍，0 问题**。

### 3.3 【0.8.0 兼容】`tile_slice` 动态高度在 UB 上不支持

**报错演进**（三次，逐步收敛）：

```
1) 'cannir.tile_slice' op tile leaf 0 must be a positive compile-time constant
   or carry a TileType alignment declaration
2) dynamic tile leaves currently require an Identity/ND GM input      <- GM 端通过，UB 端失败
3) TypeError: 'Int64' object cannot be interpreted as an integer      <- dsl_range 作用域
```

**根因**：原代码 S 写死 8，`(8, TILE)` 是编译期常量。S 泛化后
`self.seq_len` 变成运行时 Int64，`tile_slice(..., (self.seq_len, TILE), ...)` 出现动态 leaf；
而 DSL 明确**只允许 Identity/ND GM 输入带动态 leaf**，UB 端不支持。

**修复**：新增 `@jit def _publish_conv_raw(...)`，按行（`(1, TILE)` 静态 tile）
把 UB 的 raw-QKV 写入 Conv 池，替换 3 处动态高度拷贝。字节布局与原来完全一致。

**验证**：AST 追踪与 MLIR 校验全部通过，推进到下一个错误。

### 3.4 代码同步

远端原文件是旧版（273699 B，仍用 `from_tensor`，0.8.0 下**导入即失败**），
本地是 0.8.0 适配版。已把本地推上远端，原文件备份在
`/mnt/share/r00648901/kda_ascend_backup/`。

---

## 4. 未解决问题（阻塞项）

### 4.1 L0C 累加器 pitch 无法证明

**报错**：

```
'cannir.matmul' op matmul requires compact L0 physical pitch for its M/N extent;
cannot prove explicit pitch for operand 0 axis 0
```

**涉及张量**（来自 MLIR 原始输出）：

```
!cannir.tensor<<l0c, f32>, <<(-1, 256)>, <(256, 1)>, <<(16, -1, 16, 16)>, ...>
                                 ^^^^^^^^ M 维是动态的
```

**根因链**：

1. 失败点在 `_HeadOutputStage.__init__` 的
   `RingBuffer(MemLoc.L0C, ..., make_layout((rows, 256)), depth=1)`（4 个累加器 `c0..c3`）。
2. `rows` 由 `_HeadOutputStage(self.rows, self.heads)`（第 3670 行）传入，
   `self.rows` 源自 `TPSchedule` 的运行时值（plan 的 `publish_rows`），**不是编译期常量**。
3. 0.8.0 要求 matmul 的 L0C M/N 维 pitch 能静态证明，动态 M 维无法证明 → pass 失败。

**为什么绕不开**：

- 编译是**全分支展开**：`cores=16` 与 `cores=32` 报的是**同一个 op、同一个 SSA 编号**
  （`%103365`），换成 8/16/24 核也不会跳过 `_HeadPanelBackend` 分支。
- 这是 0.8.0 **新增的严格校验**：上游 master 仍用 `from_tensor` 旧 API，
  在本机 0.8.0 下连 import 都过不去（`ImportError: cannot import name 'from_tensor'`），
  所以**无法用上游做基线对比**。

**已尝试但无效的修法**：

把 12 处 `RingBuffer(...).next_write(bare=True).view(make_layout(...), data_format='nz')`
改成直接声明逻辑形状的 `RingBuffer(..., make_layout((rows, 256)), depth=1).next_write()`
（与已能工作的 `_BaseProjection384` 第 2376 行写法一致）。
结果：**报错完全相同**，证明问题不在视图写法，而在 M 维本身是动态的。

### 4.2 推荐修法（需要设计决策）

| 方案 | 做法 | 代价 | 风险 |
|---|---|---|---|
| **A. 容量固定上界**（推荐） | 把 `_HeadOutputStage` 等的 L0C/L0A 容量改为固定上界（如 M=128/256），运行时靠 mask/tail 处理实际行数 | 中等改动，集中在几个 stage 的 buffer 声明 | 需确认 tail 语义（`allow_tail` 已有先例）；可能牵出更多动态 M 的同类点 |
| B. 抬升 S 与 batch 为编译期常量 | 按 (S, publish_rows) 组合各编译一份 | 编译份数暴涨，违背"一份 kernel 覆盖动态 batch"的设计 | 与现有契约冲突 |
| C. 换 cannbotdsl 版本 | 用支持该写法的 DSL 版本 | 依赖外部版本 | 上游声明依赖 0.8.0，降版本可能与样例不匹配 |

**建议先做 A 的可行性穿刺**：只改 `_HeadOutputStage` 的 4 个累加器 + 对应 `a_l1/l0a`，
跑一次纯编译，看是否解锁或暴露下一批同类点。这样能低成本判断 A 的改动规模。

---

## 5. 已就绪但未执行的验证资产

远端已具备，随时可跑：

| 文件 | 作用 |
|---|---|
| `/mnt/share/r00648901/kda_ascend/verify_mega.py` | 独立精度脚本，NPU vs CPU golden，S=4/6/8 |
| `/mnt/share/r00648901/kda_ascend/runverify.sh` | 安装 + 运行包装 |
| `/mnt/share/r00648901/kda_ascend/sample_test.py` | 官方样例测试（含内联 CPU golden，517 行） |
| `/mnt/share/r00648901/kda_ascend/upstream_mega.py` | 上游 master 源码，用于差异对比 |

**golden 来源说明**：`verify_mega.py` 的 CPU 参考实现**逐行取自官方样例测试的内联
golden**（`test/attention/mega_recurrent_kda/test_mega_recurrent_kda.py`），
不是自造，权威性有保证。已核对的关键语义：

- Conv：`silu(sum(window * w))`，历史行来自 `conv_state[idx, offset:offset+3]`，写回 `[0:2]` 选历史、`[2:S+2]` 写 raw QKV
- 归一化：Q/K 用 `rsqrt(sum(x²) + 1e-6)`
- decay：`lower_bound * sigmoid(exp(A_log) * (raw_decay + dt_bias))`
- delta rule：`S *= exp(decay)`；`kv = (S·k).sum(-1)`；`S += ((v-kv)*beta)·kᵀ`；`o = (S·q).sum(-1) * scale`
- 输出：`RMSNorm(rms_norm_eps) × norm_w × sigmoid(gate)` → 输出投影
- 容差：`atol = rtol = 0.005`；保留槽 0 零容差校验

---

## 6. 顺带发现（未验证，建议单独跟进）

README 中列出的待收口项，其中两项已在本次改动中自然涉及，但**尚未在板上验证**：

1. **conv_state 布局**：facade 的 `_conv_state_view()` 是恒等返回（`return conv_states`），
   注释说后端池已是 `[pool, window, channels]`，与 kernel 的 `[C, L, 3P]` 同构。
   而 `_fused_chain_verify_fn` 用的是 `conv_states.transpose(-1, -2)`。
   **两者不一致**，需要确认后端实际分配的到底是哪种布局——这是最容易出隐性 bug 的地方，
   一旦布局错，Conv 结果会全错但不会报错。
2. **output_gate 折叠精度**：`_output_gate_weight()` 用 FP32 做 `g_b @ g_a` 再转 BF16，
   思路正确，但实际舍入误差要在板上对比 golden 才能确认在 0.005 内。

---

## 7. 本次改动清单

```
python/sglang/kernels/kda_kernels/ascend/
├── __init__.py            改写：只做再导出（新）
├── mega_kda.py            新增：facade 主体
└── mega_recurrent_kda.py  修改 3 处：
    ├── 新增 _publish_conv_raw()，替换 3 处动态高度 tile_slice（第 1395/2774/3450 行）
    └── _core32_geometry(): auxiliary_rows 补 S 对齐（第 4056 行）
```

所有改动均已通过 `ast.parse` 语法校验，远端安装后 `import` / `plan` 全路径验证通过。
