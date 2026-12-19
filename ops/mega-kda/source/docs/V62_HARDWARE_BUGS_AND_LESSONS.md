# MegaKDA v6.2 Ascend 950DT 硬件/算子 Bug 与性能陷阱全量复盘

> **适用平台**：Ascend 950DT (`dav-3510`, 32 AIC / 64 AIV @ `1640 MHz`, L1 `512 KB`, L0A `64 KB`, L0B `64 KB`, L0C `256 KB`, UB `256 KB`, L2 ~`100–128 MB`)
> **核心工作负载**：`N=96, D=128, P=12288, H=7168, R=128, S=6`, Pre-Quant MXFP8 + Fused Low-Rank Gate & BF16
> **证据来源**：全部为真机空卡 `msprof --aic-metrics=PipeUtilization`、1ns `get_sys_cnt()` 硬件打点、`msobjdump --sass` 汇编审计及独立 PyTorch FP32 + CANN `npu_quant_matmul` Golden 实测结论（参考 [v62_large_shape_roofline_report.md](../benchmarks/v62_large_shape_roofline_report.md) 与 [v62_b1_8_generalization_audit.csv](../benchmarks/v62_b1_8_generalization_audit.csv)）。

---

## 总览索引

| 编号 | 级别 | 类别 | 问题简述 | 实测影响 | 状态 |
|---|---|---|---|---|---|
| **BUG-01** | **P0** | 性能 / Cube | `B=32` `Dual-M 96+96` 零 L0A 双缓冲 + 每轮 scale 重载 + `O_proj` 仅用 28 核 | **`+67.51 us`** Pure-AIC (`240.6` vs CANN `173.1`) | 修复开发中 (`Native M=192`) |
| **BUG-02** | **P0** | 精度 + 性能 | `B=1` 回退旧 `Bal28` 路径，未对 `raw_lo` 做 BF16 舍入导致 FP8 量化边界翻转 | **Golden FAIL (`out_rel=1.29e-2`)** + **`+13~19 us`** 悬崖 | 根因已定位，纳入终版合入 |
| **BUG-03** | **P1** | 性能 / Cube | `B=16 a0` 4-panel `nt<=256` 分片过碎 + 30/31 辅核空转 + 6 次跨核 barrier | **`+21.46 us`** Pure-AIC (`138.7` vs `nt=384` `117.2`) | 修复开发中 (`Build V15 K=3`) |
| **BUG-04** | **P1** | 性能 / 调度 | `B=16 a3_sc7` Prologue 中 `Fa+Fb (core 30)` 慢于 QKV 成拖尾 | **`+4.43 us`** Prologue 延迟 (`46.67` vs `42.24 us`) | 修复开发中 (`Build V15`) |
| **BUG-05** | **P1** | 性能 / AIV | 64-AIV 静态步长 `first_item + k*64` 跨面板叠加 HBM 通道热点 | **`6.11 us`** 核间倾斜 (`+3.0 us` 拖尾) | 修复开发中 (旋转步长) |
| **BUG-06** | **P1** | 性能 / L2 | `SchB` 全写 L2 溢出（>107 MB 驱逐权重）vs `ReplaySSM` Ring 禁 L2 破坏写合并 | `SchB` 损 **`+15~32 us`**；Ring 禁 L2 损 **`+1.7~8.3 us`** | **已验证修复** |
| **BUG-07** | **P1** | 性能 / 泛化 | `B=6/7 SchB` 面板波次断崖（`B=7 > B=8` 倒挂）与 `B=4 SchB` L2 Bank 冲突 | `B=7` 损 **`+8.7 us`**；`B=4` 损 **`+2~3 us`** | 根因已验证，纳入终版合入 |
| **BUG-08** | **P2** | 性能 / 门控 | 小 shape (`B<=7`) 无条件开 `Decoupled PC` 引入额外同步与搬运税 | `B=2..7` 退化 **`+1.03~1.68 us`** | 门控修复：`B*S >= 72` |
| **BUG-09** | **P2** | 编译器 / AIV | SASS `[S95]` 栈溢出、`mix_aiv` 34K 行 I-cache 爆炸及 4 类负收益 Vector 写法 | `+3~50 us` 退化或 Golden FAIL (`6.4e-3`) | **已规避并固化铁律** |
| **BUG-10** | **P2** | 评测基础设施 | 评测中途 `synchronize()`、shell 引号吞参、整机降频与 `rb0` 维度误用 | `+4~22 us` 假退化或 silent 跑错模式 | **已修复** (`bench_standard.py`) |
| **BUG-11** | **P0** | 性能 / ND Cube | `WeightND` `gm2l1_nd2nz` 奇 64B `KC` (`320/448/576B`) 破坏 HBM 128/256B Burst + ND `ws_x_fp8_nz` 与 Decoupled PC 面板重叠 + `f32=select` 编错 | **`+15~24 us`** 跨全 ND shape 损耗；修复后 **12/12 ND 全破纪录 (`-7~-34 us`)** | **已验证修复** (`v62_nd_opt_final`) |
| **BUG-12** | **P1** | 性能 / BF16 回归 | `SchB-opt` 在 BF16 `B>=16` (`total_states>6144`) 上固定 96MB L2 吸收 + `use_chunk_schb` 密集写回，导致 BF16 `B=16 ND SchB` 退化 | **`+12.07 us (+3.24%)`** 相对 v6.1 退化；10 行修复后翻正为 **`-0.52 us`**（零 MXFP8 影响） | **已验证修复** (`bf16_fix.patch`) |
| **BUG-13** | **P0** | 性能 / 流水调度 | `B=32 a3` `m14` 把 `CubeH0` 放 `P0+P1` 且排在 `QKV(P4)` 后导致 AIC 死等 `70.7 us`；`B=16` `v14` 写死 `max_1pass_nf=24u` 导致 `K=3` 退回 2-pass QKV (`+7~14 us`)；`ROT` 旋转步长破坏 L2 局部性 (`+1.5~4.9 us`) | `B=32 a3` 白损 **`+45~55 us`**；`B=16 K=3` 假退化 **`+7~14 us`** | 修复下发中 (`v9/V15`) |
| **BUG-14** | **P0** | 显存 / NPUGraph | `torch_adapter.cpp` / `mega_kda_torch.cpp` / `mega_kda_stream.cpp` 在 `NPUGraph` 捕图期间无条件对 `&ws`、`&output` 及全部 20+ 输入张量调用 `NPUCachingAllocator::recordStream`，导致块挂起无法跨层复用 | 纯算子按层线性暴涨 **`+4.3~18.0 MB/层`**；若框架传入 84MB 临时输入则被钉死成 **`+95 MB/层`** (`+1.43 GB @ 15L`)；修复后全场景 **`0.00 MB/层`** | **已真机实证修复**（v6.1 补丁已生成，同步合入 v6.2） |

---

## 详细技术记录

### BUG-01 [P0]：`B=32` `Dual-M 96+96` 零 L0A 双缓冲 + Scale 重载 + `O_proj` 仅用 28 核（`+67.51 us`）

- **涉及文件与函数**：
  - `MegaKDA/csrc/mega_kda_cube.h`：`aic_mxfp8_gemm_dual_m_to_l0c`、`aic_mxfp8_build_l1_plan`
  - `MegaKDA/csrc/mega_kda_kernel.h`：`aic_run_oproj_range`、`run_head_panel_streamed_g1`
- **现象与真机证据（NPU 2）**：
  - CANN `M=192 QKV+O (NZ)` 实测 **`173.12 us @ 1640 MHz`**（`QKV 128.71 us, c_mac=0.928`；`O_proj 44.41 us, c_mac=0.888`）。
  - 早期 `v6.2-b32-p1` 的 `Dual-M 96+96` Pure-AIC `QKV+O` 高达 **`240.63 us @ 1640 MHz`**（`QKV 181.53 + O_proj 57.64 us`，`c_mac` 暴跌至 **`0.685`**），纯 AIC 侧白亏 **`+67.51 us`**，导致 `B=32 a0` 被卡在 `282.45 us`（显著落后硬件 Roofline）。
- **根因**：
  1. `aic_mxfp8_gemm_dual_m_to_l0c` 将 `l0a[0]` 写死给 `m0`、`l0a[1]` 写死给 `m1`，导致 **`pipe_wait<PIPE_M, PIPE_MTE1>` 串行阻塞，L0A 实际零双缓冲**。
  2. 未启用 `preload_scales`，每次 `ki` 迭代都重新走 `dn2nz` 加载 `sb_l1 / sa0_l1 / sa1_l1`（QKV 发生 **48 次**、O_proj 发生 **84 次** scale stall）。
  3. `aic_run_oproj_range` 按 `28 × 256 = 7168` 切分，**4 个 AIC 核（28..31）全程空转**。
  4. 历史遗留的 `rows_g <= 96` 门控限制了 `B=32 (M=192)` 走 `G=1` Head-Panel Streaming，且旧路径 `half_mtile` 导致 `W_o` 被读两遍（`181.7 MB` vs `90.8 MB`）。
- **修复方案**：
  - `M=192, n_tile<=256, KS=128, KC=384` **100% 原生装得进单次 `aic_mxfp8_gemm_tile_to_l0c`**：
    - `L0C`: `192 × 256 × 4 B = 192 KB <= 256 KB`（`O_proj 224c = 168 KB`）
    - `L0A`: `2 × (192 × 128 × 1 B) = 48 KB <= 64 KB`（真双缓冲）
    - `L0B`: `2 × (256 × 128 × 1 B) = 64 KB <= 64 KB`（真双缓冲）
    - `L1`: `sa_full (42 KB) + sb_full (56 KB) + 2×(192+256)×384 (344 KB) = 442 KB <= 512 KB`（100% `preload_scales`）
  - `O_proj` 改为 **`32 × 224 = 7168`** 满 32 核并发；同步放开 `B=32` 走 `G=1` Decoupled PC + FusedConv。
  - **预期收益**：Pure-AIC `240.6 -> ~182 us`（`-55~-62 us`），叠加 `AIV-V8` 后 `B=32 a0` 直达 `~222–236 us`（叠加 `BF16 CubeH0` 分流直达 `202–215 us`）。

---

### BUG-02 [P0]：`B=1` 精度 FAIL（`out_rel = 1.29e-2`）+ `+13~19 us` 性能悬崖

- **涉及文件与函数**：
  - `MegaKDA/csrc/mega_kda_params.h`：`plan_head_panel_stream`、`use_head_panel_stream_ws`
  - `MegaKDA/csrc/mega_kda_vec.h`：`conv1d_silu_seq_vf`
- **现象与真机证据（NPU 3, `B=1..8` 48 格全量审计）**：
  - 在 R3O、R4F、SchB-opt 三个分支上，`B=1, S=6` 均出现独立 Golden 失败：**`out_rel = 1.29e-2`**（远超 `2e-3` 门禁），同时延迟暴涨至 `127~131 us`（比 `B=2` 还慢 `+13~19 us`）。
- **根因**：
  1. Host 调度条件 `B < 2 || B*S < 8 || B*N < 128` 把 `B=1, S=6` 踢回了旧的 `Bal28` FP32 `ws_raw_qkv` 路径。
  2. 旧路径 `conv1d_silu_seq_vf` 在读取 FP32 `raw_qkv` 后**未将 `raw_lo` 按 BF16 舍入**就直接进 SiLU / L2Norm / MXFP8 量化，导致约 **15% 的元素跨越 FP8 量化分桶边界**，造成相对误差放大近百倍。
- **修复方案**：
  1. 放宽 HP-Stream 入口条件至 `B >= 1 && B*S >= 1`，设 `min_waves = (N >= 72) ? 1 : 6`，让 `B=1` 直接走 BF16 `raw_panel` + FusedConv 主路（同时修复精度并立砍 `-13~-19 us`）。
  2. 在 `conv1d_silu_seq_vf` 中补齐 `raw_lo` 的 BF16 舍入，确保任何回落到 `G >= 2` 的冷门 shape 也保持精度对齐。

---

### BUG-03 [P1]：`B=16 a0` AIC 侧 `+21.46 us` 隐性损耗（`nt<=256` 分片 + 30/31 核空转 + 6 次 Barrier）

- **涉及文件与函数**：
  - `MegaKDA/csrc/mega_kda_params.h`：`plan_head_panel_stream`
  - `MegaKDA/csrc/mega_kda_kernel.h`：`aic_run_qkv_panel_to_gm`、`run_head_panel_streamed_g1`
- **现象与真机证据（NPU 2 1ns `SYS_CNT` Gantt）**：
  - `B=16 a0`（`156.83 us` / `V14 155.56 us`）已 **100% 是 AIC-bound**：AIC 在全部 3 段 `O_proj` 上等待 AIV 的时间均为 **`0.01 us`**，AIV 提前 `7.5 us` 完工并累计空等 `31.6 us`。
  - 同卡实测 Pure-AIC 差距分解：
    - **`+12.25 us` Tile 尺寸损耗**：`Bal32_QO_384`（`nt=384`，3 chunks/core）实测 **`117.23 us`**（`QKV 84.55 us`），而 `nt<=256`（5 chunks/core）需 **`129.48 us`**（`QKV 97.56 us`）。
    - **`+9.21 us` 4-Panel 碎片损耗**（`PureAIC_sc0 = 138.69` vs `129.48 us`）：
      - 每个面板 `P1/P2/P3` 上 `Fb/Gb` 专核（30, 31）仅跑 `10~18 us` 后**原地空转 `15~17 us`**（QKV 仅用 29/30 核而非 32 核，损 `~4.5 us`）。
      - 6 次跨 AIC barrier 叠加核间长尾倾斜（单 3-chunk `O_proj` 就有 `+2.92 us` 纯 barrier skew、`+7.79 us` 相对 1-pass Bal32 税，损 `~4.7 us`）。
- **修复方案（`Build V15` 开发中）**：
  - 改用 **`K=3` 宏面板**（如 `32+36+28` / `36+36+24`）配 `nt=384` 1-pass QKV + **2-chunk `O_proj`** + 提前/合并计算 `Fb/Gb` 以回收 30/31 核参与 QKV（目标 `B=16 a0 -> 141–146 us`）。

---

### BUG-04 [P1]：`B=16 a3_sc7` Prologue 中 `Fa+Fb (core 30)` 拖尾 `+4.43 us`

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_kernel.h`（`run_head_panel_streamed_g1` Prologue）
- **现象与真机证据（1ns `SYS_CNT`）**：
  - 在 `28+28+28+12 (sc7)` 下，Prologue `P0` 的 QKV 最慢核在 **`42.24 us`** 结束，但 AIC 30 上的串行 `Fa + Fb` 直到 **`46.67 us`** 才完成（比 QKV 慢 **`+4.43 us`**），直接拖慢 `P0` 发布与 AIV 后续流水启动。
- **修复方案**：拆分 `Fa` 与 `Fb` 到两个核并行或调整 P0 辅核分工，消除 Prologue 辅核拖尾。

---

### BUG-05 [P1]：64-AIV 静态任务映射导致 `6.11 us` 累积核间倾斜

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_vec.h`（`aiv_precommit_replay_g1`、`aiv_run_recurrent_range_replay`）
- **现象与真机证据（1ns `SYS_CNT`）**：
  - 在 `B=16 a3` 下，AIV `PreCommit` 阶段即出现 `3.7~4.3 us` 核间离散；后续 `Rec(P0..P3)` 继续使用相同的静态映射 `first_item + k*64`，导致 HBM 通道/Bank 热点反复砸在同一批 AIV 核上，最终完工时间拉开到 **`min 157.42 .. max 163.53 us`（`6.11 us` 跨度，`+3.0 us` 拖尾高于中位数）**，直接拖长 AIC 等待与整体耗时。
- **修复方案**：按面板序号对 AIV 索引做互质旋转 **`(aiv_id + p_idx * 17) & 63`**（并在 `PreCom` 与 `Rec` 间错位），打散 HBM 通道热点，预计免费回收 `-3.0~-3.5 us`（`B=16 a3`）及 `-4~-7 us`（`B=32`）。

---

### BUG-06 [P1]：L2 Cache 双向陷阱——`SchB` 溢出驱逐权重 vs `ReplaySSM` Ring 禁写合并

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_vec.h`（`aiv_run_recurrent_range`、ReplaySSM ring 写回）
- **现象与真机证据**：
  1. **正向溢出（`SchB` 写爆 100–107 MB L2）**：
     - 当 `B >= 6`（`N=96, S=6`）时，全量 BF16 状态快照（`B × 96 × 6 × 32 KB`）超过 950DT L2 有效吸收预算（`~100–107 MB`），全开 `NORMAL_FIRST_VICTIM` 会反手将权重与热状态踢出 L2，造成 **`+15~32 us` 性能悬崖**。
     - **已验证修复（`SchB-opt`）**：按 ~`100–107 MB` 预算动态分配 L2 吸收——`B<=5` 全 `1V`；`B=6..11` 仅前 `head < 3264/(B*S)` 走 `LV`；`B>=12` 仅最后 `t >= S - 3072/(B*N)` 步走 `LV`（其余 `NOTALLOC_CLEAN`）。实测将 `NZ B=8 SchB` 从 `183.94 -> 151.33 us`（`-32.61 us`）、`NZ B=16 SchB` 从 `235.82 -> 220.55 us`（`-15.27 us`）、`ND B=8 SchB` 从 `213.63 -> 189.27 us`（`-24.36 us`）；`B=32 SchB` 仅 `t==S-1` 进 L2 可省 `100.7 MB` 并发 HBM（`-30 us`）。
  2. **反向误杀（`ReplaySSM` Ring 改 `NOTALLOC_CLEAN` 破坏写合并）**：
     - 将 ReplaySSM 零散小块写回（`rawv/rawk` 1.5 KB、`gk` 3 KB、`beta` 32 B）从 `NORMAL_FIRST_VICTIM` 改为 `NOTALLOC_CLEAN` 后，**在 Decoupled PC 上 5/5 全线退化 `+1.71 ~ +8.33 us`**（`prof_v13` NPU 5 干净同卡 A/B：`a0_R4F +7.00 us`、`a0_sc0 +3.04 us`、`a3_R4F +8.33 us`、`a3_sc0 +1.71 us`）。
     - 根因：绕过 L2 直接导致小包零散写入失去 L2 write-combining，`aiv_mte3_ratio` 暴涨 **+28%**（`0.046 -> 0.059`）。
     - **铁律**：ReplaySSM Ring 缓冲区**必须保持 `NORMAL_FIRST_VICTIM`**。

---

### BUG-07 [P1]：`B=6/7 SchB` 波次非单调倒挂（`B=7 > B=8`）与 `B=4 SchB` Bank 冲突

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_params.h`、`MegaKDA/csrc/mega_kda_vec.h`
- **现象与真机证据（NPU 3, `B=1..8` 全量审计）**：
  - `NZ B=7 SchB`（`157.33 us`）竟比更大计算量的 `NZ B=8 SchB`（`152.84 us`）慢 **`+4.5 us`**。根因是面板切分策略在 `B=6/7` 选了 `K=4` 面板导致多出一整波，切回 `K=3` 后实测 `B=6` 立降 **`-3.7 us`**、`B=7` 立降 **`-8.7 us`**。
  - `NZ B=4 SchB` 在特定地址对齐下出现基础地址 L2 Bank 别名冲突，波动 `+2~3 us`（改用 `32+32+32` 面板或 `(b, h)` XOR 映射可消除）。
- **修复方案**：统一合入平滑最小波次 `SchB` 面板选择器与 `B=4` XOR 映射。

---

### BUG-08 [P2]：小 Shape（`B<=7`）误开 `Decoupled PC` 导致 `+1.03~1.68 us` 退化

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_params.h`
- **现象与真机证据**：`B=2..7` 处于 AIC 权重主导区，AIV 早已完全藏在 AIC 后面，此时开 `Decoupled PC` 反而引入额外的跨核发布与 6.75 MB BF16 panel 写入税，实测全线慢 **`+1.03 ~ +1.68 us`**。
- **修复方案**：严格门控 `Decoupled PC` 仅在 **`B * S >= 72`（即 `B >= 12`）** 启用，小 shape 保持零开销。

---

### BUG-09 [P2]：BiSheng 编译器与 950DT AIV 微架构陷阱（严禁重踩清单）

全部经 `msobjdump --sass` 与真机 `msprof`（NPU 4 / NPU 7）实测证伪：

| 陷阱写法 | 实测后果 | 根因与正确做法 |
|---|---|---|
| **Stage B 改 FP16 (`VCADD.f16`)** | **Golden FAIL (`6.40e-3`)** + 慢 **`+50 us`** (`214/234 us`) | `VCADD.f16` 吞吐惩罚严重且累加精度不够；**必须保持 FP32 累加** |
| **Stage B 用 `VNCHW` 去 `VCADD`** | Golden PASS (`1.83e-4`)，但慢 **`+25 us`** | 转置指令开销远大于 `VCADD`；改用 **FP32 1-row 软件流水 `VLDS` 预取**（实测 `-2.5~-3.1 us`） |
| **Stage B 用 `VCVTFF.bf162f32`** | 慢 **`+23.4 us/AIV`** | 远慢于 **`VLDS + VSHLI #16`** 零成本位拼接转 FP32 |
| **Stage A1 单基本块去掉 `if (t+2u < eff_s)`** | `total_s95: 6 -> 109`，慢 **`+3 us`** | 触发 `VLOOP #126` 每轮 15 次 `[S95]` scalar 栈溢出；保持紧凑 2-token 分支结构（`All_S95 = 6`） |
| **12-way / 22-way 直线展开 `VEXP`/`VDIV`** | 慢 **`+8.2 us/AIV`** | 未穿插 VALU 指令导致 SFU 发射队列阻塞 + I-cache 膨胀（`951 -> 1999` 行）；用 **4-way/6-way 与 VALU 交错** |
| **AIV 4 个 phase driver 默认内联** | `mix_aiv` 膨胀至 **`34,412` 行**，`v_icm = 0.035` | 4 个驱动函数标 **`__attribute__((noinline))`**，函数缩至 `1,393` 行，`v_icm -> 0.027` |
| **Stage C2 常量 `1.0f` 被 CSE 跨循环提升** | 触发 **`V_spills > 0`**（`[S95]` 向量溢出） | 用 `rms_norm_eps >= -1.0f` 防 CSE，把 `V_spills` 锁死在 **`0`**（发版硬门禁：`grep -iEc "(VLD|VST).*\[S95" == 0`） |

---

### BUG-10 [P2]：评测与验证基础设施坑（曾导致假退化 / 跑错模式）

1. **Warmup 与正式计时之间插 `torch.npu.synchronize()`**：
   - 导致 Ascend 950DT L2 状态冷却 / DVFS 掉频，凭空虚增 **`+4 ~ +8 us`**，是早期不同脚本口径差 ~4 us 的主因。
   - **修复**：统一使用 [bench_standard.py](../benchmarks/bench_standard.py) —— 全局 MatMul 预热 + **`15 + 15` 连续背靠背无 `sync` 跑法**，并输出实测等效频率 `eff_mhz = aic_total_cycles / (32 * dur_us)`（有效口径要求 `>= 1630 MHz`）。
2. **`msprof --application="... --cases '$cases'"` 单引号吞参 bug**：
   - 外层双引号里的单引号导致字面 `'NZ` 和 `a3'` 传进 Python，静默把第 0 格跑成 ND（误报 `143 us`）并丢掉最后 1 格（150 vs 180 行）。
   - **修复**：彻底废弃命令行传 case 字符串，改用 `--cases-file <path>`。
3. **同机多卡功耗墙 / 降频污染（`1638 -> 1371–1512 MHz`）**：
   - 共享机箱重负载时芯片降频可制造 `+15 ~ +22 us` 假退化甚至 `1000–2200 us` 毛刺。任何数据入表前必须核验 `eff_mhz` 并做同卡锚定对比。
4. **`replayssm_beta` 张量维度误写**：
   - `replayssm_beta` 正确形状为 3D **`[B+2, N, 8]`**（区别于 `replayssm_g` 的 4D `[B+2, N, 8, D]`），曾导致自定义单测脚本越界/报错。

---

### BUG-11 [P0]：`WeightND` 奇 64B `KC` HBM Burst 悬崖（`+15~24 us`）+ ND Decoupled PC 地址重叠 + `f32=select` 编译陷阱

- **涉及文件与函数**：
  - `MegaKDA/csrc/mega_kda_cube.h`：`aic_mxfp8_build_l1_plan<WeightND>`
  - `MegaKDA/csrc/mega_kda_params.h` / `mega_kda_kernel.h`：`use_decoupled_pc`、`ws_x_fp8_nz`、`split_beta_lr`
  - `MegaKDA/csrc/mega_kda_vec.h`：`rec_chunk_phase_v_vf<false,true,...>`
- **现象与真机证据（NPU 2, 12/12 ND 全量实测）**：
  1. **奇 64B `KC` HBM Burst 悬崖（`-15~-24 us`）**：`aic_mxfp8_build_l1_plan<WeightND>` 在 `n_pad_tile > 256` 时按 `64` 对齐 `KC`（`kc_raw & ~63`），生成了 **`320 / 448 / 576 B`** 等非 128B/256B 对齐的 `KC`，严重打碎 `asc_copy_gm2l1_nd2nz` 的 HBM Burst 对齐，导致 `B=16 28h` 慢 `+18.2 us`、`B=8 56+40` 慢 `+16.9 us`、`B=8 48+40+8` 慢 `+23.9 us`！
  2. **ND Decoupled PC 双重门控与内存重叠 bug**：`use_decoupled_pc` 被 `(!mxfp8_overlap_p0)` 误拦，且 `ws_x_fp8_nz` 与 disjoint `raw_panel` 区域 `[0..disjoint_raw_total)` 重叠；同时 `pc_preload_qkv/wo`、`pc_fast_pub`、`pc_tight_sync` 带 `(!WeightND)` 限制，白丢 `-10.15 us` 的 barrier 内 `nd2nz` 权重预取掩盖；且 ND `split_beta_lr` 在 `P0>=24` 时 9 核 V 分支拖尾 `+4.91 us`。
  3. **BiSheng `f32 = select` 降级编译错误**：叠加 `AIV-V8` 时，ND 模板实例 `rec_chunk_phase_v_vf<false,true,...>` 触发编译器 `f32 = select` lowering error，需改为 `gam_lo - gam_lo + 1.0f` 规避。
- **已验证修复（`v62_nd_opt_final`，0 V-spills，12/12 Golden + `NZ==ND 0.0e+00` + 50× 压测 PASS）**：
  - `if constexpr (WeightND)` 优先取 `256B/512B` 倍数（否则 `& ~127` 强制 128B 对齐），零改动 NZ；
  - 将 `ws_x_fp8_nz` 移至 `ws_off_raw_qkv + disjoint_raw_total` 安全无重叠区，放开 ND Decoupled PC + `PRELOAD_QKV/WO` + `O2CHUNK (0..72h, 72..96h)` + `p0_n <= 20u` + `SchB-opt` + `AIV-V8`；
  - **实测全 12 格 ND 暴降 `-7 ~ -34 us`**：`ND B=2/4/8/16 a0 = 133.38 / 141.29 / 151.90 / 179.03 us`，`a3 = 133.47 / 140.95 / 153.43 / 180.38 us`，`SchB = 133.36 / 146.06 / 169.02 / 232.56 us`（`B=16` ND-vs-NZ 差值缩至 `+12~23 us`，优于 CANN 原生 `QKV+O` 的 `+26.05 us` 差值！）。

---

### BUG-12 [P1]：`SchB-opt` 误伤 BF16 `B=16 ND SchB` 相对 v6.1 退化 `+12.07 us`

- **涉及文件与函数**：`MegaKDA/csrc/mega_kda_vec.h`（`resolve_schb_l2_mode`、`use_chunk_schb`）
- **现象与真机证据（NPU 3 / NPU 5 同卡对比 v6.1 原生 `.so`）**：
  - 全量 152 格 BF16 零退化回归（32 格 DP96 + 12 格 B1/B32 + 108 格 TP4/8/16）精准揪出 **1 处真实退化**：`BF16 DP96 B=16 ND SchB` 从 v6.1 的 `373.18 us` 劣化至 `385.25 us`（**`+12.07 us / +3.24%`**，`aiv_mte3` 近乎翻倍 `0.161 -> 0.301`）。
- **根因**：
  1. `resolve_schb_l2_mode` 在 `B>=16` (`total_states > 6144`) 时将 96 MiB 只写 BF16 快照标为 `NORMAL_LAST_VICTIM`；而在 BF16 下权重体积翻倍（745 MB）且伴随 FP32 `raw_qkv` 与 ND `ws_x_nz`/`ws_yg_nz` 占 L2，导致 L2 抖动（`+9.4 us`）。
  2. BF16 `G=1 B=16` 下 `use_chunk_schb` 的 7-pass 压缩 `PIPE_V` 将 6×32 KB `NOTALLOC_CLEAN` 写回挤得过密，与并发 AIC ND 读冲突（`+2.7 us`）。
- **已验证修复（[bf16_fix.patch](../artifacts_archive/v6.2_bf16_audit/bf16_fix.patch)，10 行，SASS 实证对全部 4 个 MXFP8 `.o` 指令数零改变）**：
  - 将 `resolve_schb_l2_mode<YgOutMXFP8>` 模板化：对 `!IsMxfp8 && total_states > 6144` 保持 v6.1 `NOTALLOC_CLEAN`（完整保留 `B<=8` BF16 `-11~-16 us` L2 收益）；
  - 对 `(!YgOutMXFP8) && (num_groups == 1u) && (B*S*N > 6144ull)` 对称关闭 `use_chunk_schb`（保证 `NZ == ND 0.00e+00` 且保留 BF16 `B=32 G>1` 的 `-15~-25 us` 收益）。
  - **修复后全表过关**：BF16 DP96 **0/32 退化（30/32 严格更快，最高 `-40.5 us / -11.96%`，`B=16 ND SchB` 由 `+12.07 us` 翻正为 `-0.52 us`）**、Bonus `B=1/32` **0/12 退化**、36-shape TP4/8/16 **0/108 退化**、47/47 Golden + `NZ==ND 0.0e+00` PASS、`0` V-spills。

---

### BUG-13 [P0]：Round-2 X-Ray 新定位 3 处流水调度 Bug 与证伪清单

- **真机 1ns `SYS_CNT` 证据**（[v62_roofline_round2_unlanded_gains.md](../benchmarks/v62_roofline_round2_unlanded_gains.md)）：
  1. **`B=32 a3` `70.7 us` AIC 死等（`-45~-55 us`）**：`v8` `task-939.log` 实测 AIC 在 `198.5 -> 269.2 us` **整整 70.7 us 100% 空转**——根因是 `m14` 把 `CubeH0(38h)` 放在 `P0+P1 (0..38h)` 却排到 `QKV(P4)` 完成后（`168 us`）才算，导致 `O_proj(Chunk 0)` 被死锁到 `269.2 us`，整段 `55.6 us` 的 `O_proj` 完全串行暴露在 AIV 之后！**修复**：保持 `FullPC`（实测 `PartPC` 因 64KB FP32 状态膨胀反慢 `+20 us`）并将 `CubeH0` 移至 `P2..P4`（或 `P1` 后立刻插算）。
  2. **`B=16` `K=3` 假退化（`+7~14 us`）**：`v14_stacked_b16.patch` L427 写死 `max_1pass_nf = 24u`（`false && m_pad <= 128u`），导致 `32h/36h` 宏面板退回 2-pass `208-col` QKV；改为 `max_1pass_nf = 32u` 即可释放 `nt=384` 真 1-pass QKV（`-12.25 us`）。
  3. **证伪死胡同（`BUG-05` 修正）**：实测 `ROT`（`rec_aiv_id` 跨面板旋转步长）在 NZ 和 ND 上均退化 **`+1.5~4.9 us`**，因为打散映射同时破坏了 L2 空间局部性，**严禁启用**！

---

### BUG-14 [P0]：`NPUGraph` 捕图期间 `NPUCachingAllocator::recordStream` 导致显存随层数线性暴涨

- **涉及文件与函数**：
  - v6.1 / v6.2：`torch_adapter.cpp`（`mega_recurrent_kda_npu` L1516–1570、`commit_kda_replayssm_npu` L1969–1982）
  - v6.2 独立构建：`MegaKDA/csrc/mega_kda_torch.cpp`（L1262–1312、`&ws`/`&output`）、`MegaKDA/csrc/mega_kda_stream.cpp`（`record_tensor_on_current_stream` L118–123）
- **现象与真机证据（NPU 2 / NPU 5 / NPU 6, CANN 9.3.0, `torch_npu 2.13.0`）**：
  - 业务侧开启 MegaKDA v6.1 捕图时显存随层数线性暴涨（4bs `5/10/15` 层 `1.41 / 2.08 / 2.73 GB`，约 `+134 MB/层`；2bs `+114 MB/层`；8bs `+180 MB/层`），关闭 MegaKDA 后 5/10/15 层恒定 `0.74 GB`（`0 MB/层`）。
  - **纯算子真机复现**：
    - `v6.1` 原版 `.so` 在 `L=5/10/15` 下：`SINGLE B=2/4/8` `resv` 线性增长 **`+22/+42/+64 MB` (`4.3 MB/L`)**、**`+62/+104/+166 MB` (`11.1 MB/L`)**、**`+74/+148/+220 MB` (`14.8 MB/L`)**；`MULTI bs=[1,2,4,8]` 达 **`+94/+178/+270 MB` (`18.0 MB/L`)**，`phys_hbm` 1:1 同步增长（排除 CANN RTS 图节点泄漏）。
    - 同口径 `torch.empty(ws)` 最小对照：加 `ws.record_stream(cur_stream)` 精确复现 `+76/+112/+166 MB`；去掉 `record_stream` 立刻变为 **`+40/+40/+40 MB`（`0.00 MB/L`）**。
    - **输入放大实证**：若上游每层构造一个 84 MB 瞬态输入（模拟 SGLang 内临时张量）传入 `mega_recurrent_kda`：原版 v6.1 暴涨 **`+482 / +944 / +1426 MB`（`+95.1 MB/层`，且 `memory_allocated` 仅 `+0.33 MB` 具有极强迷惑性！）**；修复后立刻回落为 **`+106 / +106 / +106 MB`（`0.00 MB/层`）**。
- **根因**：
  1. `torch_adapter.cpp` 在调用 `at::empty` 申请本流局部 `ws` 和 `output` 后，无条件对 `&ws`、`&output` 以及**全部 20+ 个输入张量**调用 `c10_npu::NPUCachingAllocator::recordStream(ptr, npu_stream)`。
  2. 在 `torch_npu` 的 `NPUGraph` 捕图阶段，被 `recordStream` 标记的分配器块会进入跨流事件挂起态；由于捕图期间事件不会完成，`NPUCachingAllocator::free()` 无法将该块放回空闲池，导致每一层、每一个捕获 `bs` 桶都无法复用上一层的 `ws`、`output` 以及任何经过 `mega_recurrent_kda` 的上游瞬态张量，被迫持续申请新 HBM Segment。
  3. **链接器坑（严禁踩）**：不可 `#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>` 调 `c10_npu::currentStreamCaptureStatus()`，因其在 `torch_npu 2.13` 内联引用了未导出的 `c10_npu::IsContextInitialized()`，会导致 `dlopen` 报 `undefined symbol`；必须直接调公共 `<acl/acl.h>` 的 **`aclmdlRICaptureGetInfo(stream, &cap_status, &cap_ri)`**（全版本 CANN/PyTorch 通用零私符号）。
- **已验证修复**（[v61_recordstream_npugraph_fix.patch](../artifacts_archive/v61_npugraph_vram_fix/v61_recordstream_npugraph_fix.patch)）：
  - 永久移除对本流局部 `&ws`、`&output` 的 `recordStream`；
  - 用 `aclmdlRICaptureGetInfo(stream, &cap_status, &cap_ri)` 判断 `is_capturing`，捕图期间跳过全部输入张量的 `recordStream`（Eager 多流安全性 100% 保留）；
  - **真机回归（`TASK_QUEUE_ENABLE=1` 与 `TASK_QUEUE_ENABLE=0` 双验证，NPU 2）**：
    - `SINGLE B=2/4/8` (`L=5/10/15`): **`+22/+22/+22 MB`**、**`+22/+22/+22 MB`**、**`+16/+16/+16 MB`**（**`0.00 MB/层`**）；
    - `MULTI bs=[1,2] / [1,2,4] / [1,2,4,8]` (`L=5/10/15`): **`+22/+22/+22 MB`**、**`+22/+22/+22 MB`**、**`+22/+24/+22 MB`**（**`0.00 MB/层`**）；
    - `TMP_84MB B=4` (`L=5/10/15`): **`+106/+106/+106 MB`**（**`0.00 MB/层`**）；
    - 3 层 Eager vs NPUGraph 回放精度 **`max_diff = 0.000e+00`**（`finite=True`）。
