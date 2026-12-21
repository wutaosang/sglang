# MegaKDA-CCE 详细设计文档（Ascend 950 / `dav-3510` 1C:2V）

> **适用目标**：Kimi Delta Attention（KDA）Decode / MTP 投机验证（Speculative Verification）全融合 Mega-Kernel（**v5.7 完整版：非 ReplaySSM 方案 B 双池零拷贝 & 原生 5D `intermediate_ssm` + 2×32 KB BF16 乒乓 MTE3 + FP32 BIU 去争抢 + 28/32-AIC 自适应 Head-Panel 流式流水 + 双引擎 MTE2 `WFirst` + Prologue ReplaySSM 预提交 + 独立 `mega_kda_stream_g1_kernel` + `N<=96` 单组全头 + 原生融合 SGLang ReplaySSM + 零常驻显存**）  
> **目标硬件**：Ascend 950DT（`dav-3510` / ARCH35，28 AIC : 56 AIV，1C:2V 异构架构，实测 HBM 拷贝带宽 `3.11 TB/s`，硬件 `ND2NZ` 权重搬运峰值 `3.37 TB/s`）  
> **工具链支持**：CANN 9.2.0（`B237` / PyTorch 2.13） & CANN 9.3.0（`beta.1 B008` PyTorch 2.13 / `B060` PyTorch 2.10）  
> **形态**：标准 `sgl-kernel-npu` 独立 Torch Op 库（`libmega_kda_cce.so`，`TORCH_LIBRARY_FRAGMENT(cce, m)`，无 Python C-API 依赖，与 `libflash_kda_cce.so` 零冲突共存）

---

## 1. 设计背景与优化目标

在 Kimi Linear / KDA 模型的 Decode 及 MTP（Multi-Token Prediction，典型 `S=8`）投机验证阶段，每层 KDA 需要连续执行 6 个紧密耦合的子算子：

1. **QKV / Decay($F_a \to F_b$) / Beta / OutputGate($Z$) 投影**（Cube GEMM）
2. **因果深度卷积 + SiLU（`Conv1D + SiLU`，`K=4`）与 `conv_state` 原地更新**（Vector）
3. **Q/K L2Norm、安全衰减门控 `decay`、Beta Sigmoid**（Vector）
4. **递推 KDA 状态更新 `recurrent_state`（FP32 或 BF16 `[R, N, 128, 128]`，核内恒 FP32 递推）与输出累积**（Vector + 高带宽 HBM R/W）
5. **Head 级 RMSNorm + `sigmoid(output_gate)` 门控缩放**（Vector）
6. **输出投影 `O_proj`（`[B*S, P] × [H, P]^T -> [B, S, H]`）**（Cube GEMM）

### 1.1 `cannbot-dsl` 基线痛点

在 Ascend 950DT 实机（`H=7168, S=8, D=128`，TP16/TP8/TP4 × `mb=1..32` 共 18 组 shape）上对 `cannbot-dsl` 进行剖析后，定位到五大瓶颈：

1. **不支持外部两级低秩 `output_gate`**：`cannbot-dsl` 强制在核内用完整矩阵 `W_z: [P, H]` 做全秩 GEMM，无法复用外部两级低秩投影 `ga = F.linear(hidden, gate_a); gate = F.linear(ga, gate_b)` 的结果，白白多读 `11–44 MB` 权重并多占一组 `ws_gate` 显存。
2. **Eager 调度与编译开销巨大**：首次 JIT 编译高达 `109.0 s`，Eager 执行耗时恒定 `1887–1915 us`（Host 调度开销淹没小/中 batch 计算）。
3. **Cube 与 Vector 未形成全异构重叠**：QKV / Aux / Z / O_proj 与 Recurrent KDA / Conv1D 之间存在明显串行空泡；大 batch 场景 AIC 与 AIV 未按 batch-group 形成双槽 Ping-Pong 宏流水。
4. **显存浪费严重（`550.5 MB`）**：`cannbot-dsl` 静态持有 `369.4 MB` 未使用的 `_UNUSED_WEIGHTS`，并对 18 组 `(N, B)` 分别缓存全量 workspace（`181.1 MB`），合计常驻 `550.5 MB` HBM。
5. **无谓 L2 污染与 Host Repack**：`recurrent_state`（大 batch 高达 `1.77 GB` R+W）若走普通 L2 缓存会彻底驱逐高频复用的投影权重与中间 workspace；同时 `conv1d_weight` 存在 3 种常见布局，Host 侧转置会引入额外内存与延迟。

### 1.2 核心设计目标与 v3（核 v5）达成情况

| 维度 | 目标 | v3（核 v5）Ascend 950DT 实测达成 |
| :--- | :--- | :--- |
| **全 ND + NZ 自动适配** | 原生直读连续 ND 权重（免 `npu_format_cast`、免 NZ 副本显存），同时无缝兼容 `FRACTAL_NZ` | 编译期 4 变体 `<HasExtGate, WeightND>` 自动分发；**40/40**（27 NZ + 13 Full-ND）独立 CPU 黄金测试全过（`out <= 1.53e-5`, `rec <= 3.53e-6`）；**Full-ND 与 NZ 差距缩小至 3.1%（Geomean `1.031x`），6/18 场景 Full-ND 反超 NZ** |
| **极致性能** | Full-ND 与 FRACTAL_NZ 在全部 18 组 TP16/TP8/TP4 × `mb=1..32` 场景全面超越 `cannbot-dsl`（含端到端两级外部门控） | **Full-ND 18/18 全胜**（`ext=1` **`1.22x–2.20x` / Geomean `1.49x`**，`E2E` **`1.16x–1.83x` / Geomean `1.36x`**，较 v2 全部 18/18 正提升、0 回退）；**FRACTAL_NZ 18/18 全胜**（`ext=1` **`1.24x–2.19x` / Geomean `1.53x`**，`TP16 mb=32` `891.3 us / 1.61x`） |
| **极致省显存** | 常驻独占显存彻底归零（追平未融合 PyTorch），瞬时工作区压至单槽极限并融入共享池 | **常驻独占 HBM = `0.00 MB`**（较 `cannbot` `550.5 MB` 降幅 **100%**）；单槽 `ws_k/v/gate` 使瞬时工作区降至 `0.75–9.03 MB`（TP16/8）/ `18.03 MB`（TP4），与 MLP / 多 `bs` 共享 NPUGraph 池且任意升降序捕获 bit-exact 安全 |
| **原生 SGLang ReplaySSM（v5 完整版）** | 100% 复用 SGLang `MambaPool` 4 张量，核内融合惰性重放 + 零快照 Verify + 伴随多层 `commit_kda_replayssm` | **KDA 状态池显存直降 `87.5%`**（`8× -> 1×`，省 ~9 GB）；稳态 `a=4` Full-ND Geomean **`1.54x`** vs CB（`TP16-mb32` **`792.8 us / 1.81x`**，`TP4-mb32` **`856.9 us / 1.60x`**），比 2-Phase 快 **`111–155 us/层`**；11/11 多轮回归 **`0.00e+00`** bit-exact |
| **硬件效率** | 零寄存器溢出、全片 Cube 均衡满载、BIU 感知带宽利用 | 全部 4 变体 + `commit_kda_replayssm` `TOTAL_S95_SPILLS = 0`，全部 SIMD VF `Stack = 0 B`；**Bal28 Dual-M QKV 实测 `327–344 TFLOPS`**、**Dual-M O_proj 实测 `282–340 TFLOPS`**、硬件 `ND2NZ` 权重搬运峰值 **`3.37 TB/s`** |
| **零额外 Pass 融合 BF16/FP32 状态与三槽 Commit（v5.3）** | 解耦 `conv_state ∈ {BF16,FP32}` × `recurrent_state/checkpoint_state ∈ {FP32,BF16}`，消除独立转换 Pass 与 `VDINTLV` 串行停顿、FP32 全面反超 v5.1、`.text` 减半 | 内联 `SrcBf16` 读取 + 硬件 `vcvt(PART_EVEN)` / `vsts(PK_B32)` 无 `VDINTLV` 4 路软件流水 + `Conv1D` 寄存器直舍入 + 5D Commit 三槽 `MTE2 \|\| PIPE_V \|\| MTE3` 预取 + 内联去重（`.text -51%`，`.so 1.79 MB`，`TOTAL_S95_SPILLS=0`）；**FP32 11/12 反超 v5.1**（ReplaySSM `-0.3%~-2.2%`，69L Commit **`-26.1%~-29.4%`**），**BF16 12/12 完胜 v5.2**（ReplaySSM `-0.7%~-4.1%`，Legacy `-6.0%~-6.5%`，69L Commit **`-20.9%~-23.2%`**），v5.3 vs v5.2 全部 **`0.00e+00`** bit-exact |
| **`N<=96` EP64 DP64 / 单机 DP8 单组全头 + 零拷贝 Strided 视图（v5.4）** | 消除 `N=96` 拆 `4×24` 切片报错与 4× 重复开销，专项优化 DP64/DP8 全 batch 延迟 | `CubeMem` Aux 精确 `512 KB` L1 吃满 `N<=96` + `RecItemIO::beta` 16-head 2D 切片（**UB 净省 3 KB** 至 `252.5 KB`）+ 27 核 Bal28 M1（`rows<=48`）+ 56-AIV 对齐 `heads_w0` 隐藏 50–66% `176 MB W_o` + `B=32` `G=2×128` 异构重叠（`-114 us`）；**`1×96` 较 `4×24` 6/6 全胜（`-0.7% ~ -19.6%` / 最高 `1.24x`）**；外层 strided 视图 `t[:,h0:h1]` 零拷贝 `0.00e+00` bit-exact；v5.4 vs v5.3 45 张量 **`0.00e+00`**、TP16/8/4 均值 `-0.2%` |
| **`N>=24` 流式权重 L2 保护 + `S<=2` 异步预取（v5.5）** | 消除 TP4（176 MB）至 DP96（704 MB）超大权重污染片上 L2，隐藏 `S=1` 标准 Decode 搬运延迟 | `p.N >= 24u` 自动关闭 `MKDA_FLAG_L2_WEIGHT_PERSIST` 走 `NOTALLOC_KEEP` 保护热状态/workspace，`S<=2` 在 `t=0` 前启动下一项状态+IO 异步预取；实机较 v5.4：**TP4 `-2.2% ~ -2.8%`**、**DP96 `S=8` `-2.0% ~ -12.1%`**、**DP96 `S=1` `-10.8% ~ -13.6%`**，TP16/TP8 零回退，14/14 场景端到端领先 `fla_npu` **`1.08x–1.69x`**，`TOTAL_S95_SPILLS=0` |
| **28/32-AIC Head-Panel 流式 + 双引擎 MTE2 + Prologue 预提交 + 独立 G1 核（v5.6）** | 消除单组大头数（`N>=48, G==1`）AIC/AIV 阶段串行气泡，提供标准 NZ 高性能模式与全 ND 零增量省内存模式，兼顾 32 AIC 量产与全场景零回退 | 动态波次对齐半尾切分（28 AIC `27+27+27+15` / 32 AIC `28+28+28+12`）+ 独立 1 核 `ded_fb` + 双 `PIPE_MTE2` 子引擎错峰发射（标准 `FRACTAL_NZ` 实测 `QKV 3.13 TB/s`；全 ND 复用 `ws_raw_qkv` 尾空间零增量预转 `ws_x_nz`/`ws_yg_nz`）+ L2 驻留 `O_proj` 激活与 `3.5×` 偶数头 `KC=256` 重平衡 + `O_proj L0C[1]` + Prologue 空闲 AIV ReplaySSM Phase R 预提交 + 独立 `__global__` 入口 `mega_kda_stream_g1_kernel`；`B=16 S=6 N=96 BF16 ext=1` 较 v5.5：**NZ 高性能模式 `277.2 us`（`-133.1 us / +48.0%`，32 AIC 约 `~243 us < 250 us`）**、**全 ND 省内存模式 `319.7 us`（`-110.5 us / +34.6%`，32 AIC 约 `~280 us`）**、`a=3/6` 最高 **`+52.4%`**；48/48 泛化与优先场景 `0.00e+00` bit-exact、零回退、`TOTAL_S95_SPILLS=0` |
| **非 ReplaySSM 方案 B 双池零拷贝 + 原生 5D `intermediate_ssm` + 2×32 KB BF16 乒乓 MTE3（v5.7）** | 彻底消灭 SGLang 非 ReplaySSM 全部 3 处 `aclnnIndexSelect` 拷贝与 `view(-1)` 限制，并将 Legacy 核内性能推至 28-AIC 硬件 HBM 带宽极限 | 新增只读初态源 `initial_state_source` + `initial_state_indices` 与原生 5D `recurrent_state`（二维独立步长，支持 4 种 `{FP32,BF16}²` 解耦精度与真实槽位含 `0`，默认 `pad_slot_id=-1`）；将 64 KB `state_buf[wr_slot]` 拆分为 2×32 KB 乒乓 MTE3（事件 `wr_slot` + `3u`，0 额外 UB）并在 HP-Stream FP32 关闭 `EarlyPrefetch` 避三路 BIU 争抢；有效 HBM 带宽达 **`2.92–3.08 TB/s`**，SGLang 非 ReplaySSM 端到端（`B=16 N=96 ext=1`）：**NZ BF16 `S=6` `694.3 -> 348.8 us`（`1.99x`）**、**NZ FP32 `S=6` `1090.8 -> 449.8 us`（`2.42x`）**、**NZ BF16 `S=8` `854.8 -> 399.2 us`（`2.14x`）**、**NZ FP32 `S=8` `1314.8 -> 524.9 us`（`2.51x`）**；TP16/8/4/2/DP96 Legacy BF16 普涨 **`+7.6%~+11.0%`**，ReplaySSM 零回退，全部 `0.00e+00` bit-exact、`TOTAL_S95_SPILLS=0` |

---

## 2. 精确数学语义与外部两级 `output_gate` 契约

### 2.1 前向计算定义

给定输入 `hidden_states` $X \in \text{BF16}^{B \times S \times H}$（$H \bmod 128 = 0$，典型 $H=7168, S=8, D=128, P=N \cdot 128$）：

1. **QKV 线性投影（FP32 累加）**：
   $$U = X W_{\text{qkv}}^T \in \text{FP32}^{B \times S \times 3P}$$
2. **因果深度卷积 + SiLU（`K=4`）与 `conv_state` 原地更新**：
   对每条序列 $b \in [0, B)$，取槽位 `idx = conv_state_indices[b]`（`idx == 0` 为空槽，输出全零且 `conv_state[0]` 严格只读）：
   - 历史偏移 `off = max(conv_num_accepted_tokens[b] - 1, 0)`，初始 3 拍历史 `hist = conv_state[idx, off : off+3]`（FP32 提升）。
   - 对 $t = 0 \dots S-1$：将 `[hist[0], hist[1], hist[2], U[b, t]]` 与 `conv1d_weight`（FP32）做 4-tap 点积（按 `(p0+p1)+(p2+p3)` 成对归约）再经 `SiLU` 转回 BF16，拆分得到 $Q, K, V \in \text{BF16}^{B \times S \times N \times 128}$；历史滑窗写入 `U[b, t].bf16()`。
   - 原地写回：`conv_state[idx, 0:2] <- orig[idx, off+1 : off+3]`，`conv_state[idx, 2:2+S] <- U[b, 0:S].bf16()`。
3. **Decay 与 Beta 投影（BF16 中间语义）**：
   $$F_a = \text{BF16}(X W_{fa}^T) \in \text{BF16}^{B \times S \times 128}, \quad G_{\text{raw}} = \text{BF16}(F_a W_{fb}^T) \in \text{BF16}^{B \times S \times N \times 128}$$
   $$B_{\text{raw}} = \text{BF16}(X W_{\beta}^T) \in \text{BF16}^{B \times S \times N}$$
4. **Output Gate 分支（编译期双路径 `<bool HasExtGate>`）**：
   - **`HasExtGate = false`（`output_gate=None`）**：核内 AIC 执行 $Z_{\text{raw}} = \text{BF16}(X W_z^T) \in \text{BF16}^{B \times S \times P}$ 写入单槽共享 `ws_gate`。
   - **`HasExtGate = true`（`output_gate=gate`）**：调用方在外部执行两级低秩 BF16 投影：
     ```python
     ga = F.linear(mega_hidden, weights[0].gate_a)        # BF16
     gate = F.linear(ga, bundle.gate_b).contiguous()      # BF16
     ```
     内核直接从 `ext_output_gate`（支持 `[B, S, P]` / `[B*S, P]` / `[B, S, N, 128]`）按行读取 BF16 `gate`，**完全跳过 `W_z` GEMM 与 `ws_gate` 显存分配**，`output_gate_projection_weight` 仅作为签名占位参数永不解引用（支持直接传 `None`）。
5. **Recurrent KDA（FP32 状态递推）**：
   - $q \leftarrow q \cdot \text{rsqrt}(\|q\|_2^2 + 10^{-6})$，$k \leftarrow k \cdot \text{rsqrt}(\|k\|_2^2 + 10^{-6})$
   - $d = \text{lower\_bound} \cdot \sigma\!\left(\exp(A_{\log}) \cdot (G_{\text{raw}} + \text{dt\_bias})\right)$，$\beta = \sigma(B_{\text{raw}})$
   - 对每条序列 $b$，取初始状态槽 `s_idx[b, max(num_accepted_tokens[b] - 1, 0)]`，逐步递推 $t = 0 \dots S-1$：
     $$S_t = S_{t-1} \odot \exp(d_t)^T, \quad \delta_t = \beta_t (v_t - S_t k_t), \quad S_t \leftarrow S_t + \delta_t k_t^T, \quad y_t = \text{scale} \cdot (S_t q_t)$$
     并将每步 $S_t$ 原地写回 `recurrent_state[s_idx[b, t]]`。
6. **RMSNorm + OutputGate + `O_proj`**：
   $$y_{\text{gated}} = \text{BF16}\!\left(\frac{y}{\sqrt{\text{mean}(y^2) + \epsilon}} \odot w_{\text{norm}} \odot \sigma(Z_{\text{raw}})\right), \quad \text{out} = \text{BF16}(y_{\text{gated}} W_o^T) \in \text{BF16}^{B \times S \times H}$$

---

## 3. 总体架构：1C:2V 全异构宏流水与 v5 核心突破

MegaKDA-CCE 以单个 `__global__ __mix__(1, 2)` 融合核覆盖全部计算，按总行数 `total_rows = B * S` 与头数 `N` 自适应划分为 `G` 个 batch-group（详见第 4 节）：

### 3.1 v5（Phase A）四大微架构优化（基于 Ascend 950DT `SYS_CNT` 硬件 X-Ray 实测）

在 v4（发布包 v2）完成全 ND 与零常驻显存基础上，我们通过 `SYS_CNT`（`1000 MHz` 纳秒级周期计数）拆解了全部 18 组 shape 的 AIC/AIV 阶段耗时，定位并攻克了 4 个硬件瓶颈：

1. **Bal28 16-Fractal 均衡 Dual-M QKV / Z 投影（`2×` 权重复用，`327–344 TFLOPS`）**：
   - 在 Step A（`G >= 2`）中，`W_qkv` 占全核权重流量大头。v4 以单 M-tile（`M=128`）读权重，`group_m_tiles = 2..4` 时每份 `W_qkv` 需重复搬运 `2..4` 遍。
   - **v5 创新**：在 256 KB L0C 内同时驻留一对相邻 M-tile（`[M0, N_col]` + `[M1, N_col]`，L1 `B_l1[2]=256 KB + A_pair[2]=256 KB = 512 KB` 严丝合缝），**单次搬运 `W_qkv` 权重同时计算 2 个 M-tile（权重 HBM 流量直接减半）**；同时将 `ws_raw_qkv` 改为严格行主序 `[rows_g, 3*P]` FP32，使 `QKV` 列宽可按 **16-fractal 粒度**精确均衡切分给 **24–26 个 QKV 专用核**，搭配 **2–4 个独立 Wave-0 Aux 核**（总计 **28/28 AIC 满载、零跨核尾波空泡**）。
   - *硬件实测否定方案*：把 QKV 分片混塞进 Aux 核会在 Step A HBM 竞争下导致 Aux 退化并拖慢 `+225–280 us`；采用 `N=256` 粗粒度只用 18 核会损失 25% Cube 算力。**Bal28 专用 Wave-0 Aux + 16-fractal 均衡 Dual-M** 实测将 `QKV` 推升至 **`327–344 TFLOPS`**（较 v4 提升 `+30%~+40%`）。
2. **Dual-M Weight-Stationary `O_proj` 与最优 Step B 切分（`282–340 TFLOPS`）**：
   - 全部 TP（TP16 / TP8 / TP4）的 `O_proj` 在多 M-tile 场景统一升级为 `aic_gemm_dual_m_to_l0c`（`2×` 复用 `W_o [H, P]`），28 个 AIC 各负责 `256` 输出通道（`28 × 256 = 7168` 零尾波），实测吞吐从 single-M `255 TFLOPS` 跃升至 **`282–340 TFLOPS`**。
   - Step B（`ext=1`）对 TP16（`group_m_tiles=4`）采用干净的 `stepb_oproj_m = 2`（即 Step B 与 Step A 各跑一组完整 Dual-M 对 `2+2`，优于 `3+1` 达 `-24 us`、优于 `4+0` 达 `-22 us`）。
3. **BIU 感知混合 3-Buffer `state_buf[3]` Ring（`<bool HasExtGate, bool EarlyPrefetch>`）**：
   - 将 AIV `RecurrentUBPlan` 升级为 **`state_buf[3][128×128]` FP32 环形 3 缓冲**（总 UB `247.25 KB <= 256 KB`），在计算当前 item 时提前发起下一 item 初始状态 `MTE2` 预取，且严格消除跨项 `MTE3 -> MTE2` 串行等待。
   - **Ascend 950 1C:2V BIU 关键发现**：由于 1 AIC 与 2 AIV 共享同一 BIU，在 AIC 繁忙并发的 **Step A** 中，若在 `t==0` 激进预取下一 item 会与 AIC `QKV` 争抢 BIU 导致 Step A 变慢 `+135 us`；而在 AIC 空闲或轻载的 **`G == 1` 与 `Final Group`** 中，开启 `EarlyPrefetch=true` 可将 Recurrent 延迟直接砍掉 **`-10% ~ -11%`**！因此 v5 通过编译期模板参数 `EarlyPrefetch` 实现 **混合策略**：`G == 1` / `Final` 开启 `EarlyPrefetch=true`，Step A 保持 `EarlyPrefetch=false`（同时保留 3-buffer 零 `MTE3->MTE2` 停顿收益）。
4. **Head-Major 连续 `ws_k / ws_v` + 单次消费 `conv_state` L2 Bypass**：
   - `ws_k / ws_v` 在 GM 中改为 head-major 连续布局 `[N, group_rows, 128]`（与 `ws_q` 保持 `[group_rows, P]` 给 `O_proj` 复用），将 Recurrent 阶段读取 `K/V` 从 `S` 次跨步 2D DMA 合并为 **单次连续 1D 突发搬运**；对单次消费的 `conv_state` 历史读取启用 `NOTALLOC_KEEP` 进一步保护 L2 中的热点权重。
5. **原生融合 SGLang ReplaySSM（Phase R + Phase V 单核合一 + 伴随 5D `commit_kda_replayssm`）**：
   - 100% 复用 SGLang `--enable-linear-replayssm-spec` 分配的 `MambaPool` 标准 4 张量（`replayssm_rawv/rawk` `[R_ring, N, L, 128]` BF16、`replayssm_g` `[R_ring, N, L, 128]` FP32、`replayssm_beta` `[R_ring, N, L]` FP32），每请求仅占 **1 槽 `recurrent_state`**（状态池省 **87.5%**）。
   - 在单核 `aiv_run_recurrent_range_replay` 内（`RecurrentUBPlan = 255.50 KB <= 256 KB`，Union 复用 `replay_in / replay_g_out`）：
     - **Phase R**：读入上一轮 `acc` 步 ring（`~1–8 KB`），通过零溢出 `rec_replay_step_vf`（20 VReg, 0 B Stack）在 UB 内重放并可选写出 Radix `extra_buffer` track 快照，随后异步 `MTE3` 提交 **1 份** `64 KB` 基准态；
     - **Phase V**：状态不出 UB 续跑本轮 `t = 0..S-1`（最后一步 `t == S-1` 跳过 Pass 2 状态更新），写出 **0 字节**状态快照与 `~8 KB` ring 数据。
   - 因 ReplaySSM 将 Step A 的 AIV `MTE3` 写回从 `512 KB` 降至 `64 KB`（BF16 仅 `32 KB`，降 8×–16×），1C:2V BIU 彻底解放，Step A 开启 `EarlyPrefetch=true` 后 `mb=32` 再快 **`-26 ~ -48 us`**；完整接入规范与 `num_accepted_tokens` 全取值语义见 [SGLANG_REPLAYSSM_INTEGRATION.md](SGLANG_REPLAYSSM_INTEGRATION.md)。
6. **v5.3 零额外 Pass 融合 BF16/FP32、`PK_B32` 4 路软件流水、三槽 Commit 预取与 `.text` 减半**：
   - **`conv_state` 解耦 + 寄存器直舍入（`conv_state_is_fp32`）**：`ConvUBPlan` 以 union 复用 `conv_hist_wb`（BF16 `9.5 KB`）与 `conv_hist_wb_f32`（FP32 `19.0 KB`），总大小 `92.00 KB << offsetof(RecurrentUBPlan, norm_gamma) = 245.00 KB`；`conv1d_silu_seq_vf` 采用 `asc_float2bfloat16_rn(..., m64)` + `asc_storealign_pack(..., PK_B32)` + `VSHLI #16` 在寄存器内直接生成 `float(BF16(raw))` 滑窗历史，彻底消除每序列 `S-1` 次 `SMEM_BAR.VST_VLD` 流水栅栏与 UB 回读。
   - **零额外 Pass 融合 BF16 状态与 `PK_B32` 无 `VDINTLV` 4 路软件流水**：彻底删除独立 `unpack / pack / pack_and_round` VF 与 6 处 `VLD_VST` 栅栏；32 KB BF16 状态直接 DMA 到 `state_buf[slot] + 0`，由 `rec_token_fused_vf<SaveReplayG, TokenStateOut, SrcBf16>` 与 `rec_replay_step_vf<SrcBf16, ReplayOutMode>` 在单趟 Pass 1/Pass 2 内融合解包与寄存器直出写回；全部 BF16 打包改用 `asc_float2bfloat16_rn(..., m64)` + `asc_storealign_pack(..., PK_B32, m64)`（消除 `VDINTLV / VINTLV / VOR` 偶奇寄存器对约束），SASS 实证恢复 `V4..V19` 满带宽 4 路交错软件流水（`0` 溢出、`0` 气泡），与 v5.2 保持 **`0.00e+00` 逐位一致**。
   - **5D `commit_kda_replayssm` 三槽 `MTE2 || PIPE_V || MTE3` 预取流水 + 内联去重**：复用 `CommitReplayUBPlan` 既有的 `state_buf[3]` + `replay_in[2] / beta_in[2]` 隐藏全部跨项 64/32 KB 状态加载（69 层 Commit FP32 `-26.1% ~ -29.4%`、BF16 `-20.9% ~ -23.2%`）；合并 `run_final_group_overlapped` 与 `G==1/G>1` 内联点将单核 Recurrent 副本从 22 份压至 4 份，`.text` 指令数直降 **~51%**（`.so` 缩至 `1.79 MB`）。

### 3.2 单组模式（`G == 1`，小/中 Batch `mb=1..4`）

```mermaid
flowchart LR
    subgraph P1["Phase 1: Cooperative Frontend (Zero GM raw_qkv)"]
        AIC1["AIC: QKV M128xN384/256/128\nL0C -> UB (DUAL_DST_SPLIT_M)"]
        AIV1["2x AIV: Conv1D+SiLU (NOTALLOC_KEEP conv_state)\n直接读 UB -> 写 ws_q + 连续头主序 ws_k/v"]
        AIC2["AIC: 同 Wave 补齐 Aux (Beta+Fa->L1->Fb)\n+ 可选 Z (仅 ext=0)"]
        AIC1 -->|"FFTS L0C->UB\n双缓冲 Ping-Pong"| AIV1
        AIC1 --> AIC2
    end
    S1(("global_sync_all"))
    subgraph P2["Phase 2+3: Overlapped Recurrent (3-Buf EarlyPrefetch=true) || Dual-M O_proj"]
        AIV2["56 AIV: Recurrent KDA\nWave 0 (前 heads_w0 或前半 M-tile)\n3-Buf state_buf[3] + 1D 连续 K/V 读"]
        AIV3["56 AIV: Recurrent KDA\nWave 1 (剩余 Head / 后半 M-tile)"]
        AIC3["28 AIC: O_proj 第一段\n(Head-Panel L0C 常驻累加 / Dual-M 前半)"]
        AIC4["28 AIC: O_proj 第二段\n(L0C 继续累加 / Dual-M 后半 -> GM)"]
        AIV2 -->|"aiv_publish_to_all_aic"| AIC3
        AIV2 --> AIV3
        AIV3 -->|"aiv_publish_to_all_aic"| AIC4
        AIC3 --> AIC4
    end
    P1 --> S1 --> P2
```

### 3.3 多组模式（`G >= 2`，大 Batch `mb=4..32` 双槽 Ping-Pong 全异构流水）

```mermaid
flowchart TD
    PRO["Prologue (g=0 -> slot 0)\nCooperative QKV(L0C->UB)->Conv1D + Aux (+Z if ext=0)"]
    PRO --> BAR0(("global_sync_all"))
    BAR0 --> LOOP

    subgraph LOOP["Steady-State Loop: g = 0 .. G-2"]
        direction TB
        subgraph STEPA["Step A: 100% 异构重叠 (BIU 均衡)"]
            A_AIV["56 AIV: Recurrent KDA(g) on slot[cur]\n3-Buf Ring (EarlyPrefetch=false 避免 BIU 争抢) + 1D 连续 K/V"]
            A_AIC["28 AIC:\n• Dual-M O_proj_rem(g-1) on slot[other]\n• Bal28 16-Fractal Dual-M QKV(g+1) (24-26 cores) -> 行主序 ws_raw_qkv\n• 专用 Wave-0 Fused Aux(g+1) (2-4 cores) -> slot[other]"]
        end
        BAR1(("global_sync_all"))
        subgraph STEPB["Step B: 100% 异构重叠 (~14-20 us)"]
            B_AIV["56 AIV: Pure-AIV Conv1D+SiLU(g+1)\n读行主序 ws_raw_qkv -> 写 ws_q + 连续头主序 ws_k/v + conv_state"]
            B_AIC["28 AIC:\n• ext=0: Dual-M Z(g+1) (全核 1 Wave)\n• ext=1: Dual-M O_proj 前半 M-tiles(g) (TP16 2+2 对称切分)"]
        end
        STEPA --> BAR1 --> STEPB
    end

    LOOP --> BAR2(("global_sync_all"))
    BAR2 --> EPI["Epilogue (g = G-1)\nOverlapped Final Group:\nAIC Dual-M O_proj_rem(G-2) + Head-Panel/Dual-M O_proj(G-1)\n|| AIV Recurrent KDA(G-1) (3-Buf EarlyPrefetch=true)"]
```

---

## 4. 自适应 Batch-Group 划分与极简 Workspace 设计

### 4.1 自适应 `plan_group_schedule`

每个 M-tile 固定满足 `m_tile_rows = m_tile_seqs * S <= 128`（`S=8` 时 `m_tile_seqs=16, m_tile_rows=128`），保证每条序列完整落在同一 M-tile 内且 `m_tile_seqs` 为偶数以支持 `DUAL_DST_SPLIT_M` 均分给双 AIV：

| 并行度 | 头数 `N` / `P` | `target_rows` | 大 Batch 典型组数 `G` | 单次调用瞬时峰值 WS (`ext=1` / `ext=0`) | 常驻独占 HBM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TP16** | `N=6`, `P=768` | `512`（`mb=4` 特判 `256`） | `mb=16 -> G=4`, `mb=32 -> G=8` | **`0.75–9.03 MB`** / `0.94–9.78 MB` | **`0.00 MB`** |
| **TP8** | `N=12`, `P=1536` | `256` | `mb=16 -> G=4`, `mb=32 -> G=8` | **`0.75–9.02 MB`** / `0.94–9.77 MB` | **`0.00 MB`** |
| **TP4** | `N=24`, `P=3072` | `256`（`mb=8` 特判 `128`） | `mb=16 -> G=2`, `mb=32 -> G=4` | **`0.75–18.03 MB`** / `0.94–19.53 MB` | **`0.00 MB`** |

### 4.2 极致省显存 Workspace 架构（`0.00 MB` 常驻 + 单槽 `ws_k/v/gate` + `ws_q` 原地覆写）

1. **零常驻独占显存（`0.00 MB` Persistent HBM）**：
   - `torch_adapter.cpp` 彻底移除静态/thread-local 缓存，每次直接通过 `at::empty(...)` 从 PyTorch `NPUCachingAllocator` 申请瞬时 workspace 并配对 `recordStream`：
     - **Eager 模式**：算子返回即刻归还缓存池，算子外常驻 HBM 实测 **`0.0000 MB`**（追平未融合原生 PyTorch）；
     - **NPUGraph 模式**：与模型全部 KDA 层、所有 `bs`（**升序 `1->2->4->8` 或降序 `32->1` 捕获均 bit-exact `0.00e+00` 零悬空指针风险**）以及 MLP / MLA 自动共享同一套 `graph_pool_handle()`，重放开销 **`0.00 us`**。
2. **精确生命周期压缩（`ws_k / ws_v / ws_gate` 单槽化，0 性能损失）**：
   - **双槽 Ping-Pong（仅 3 块）**：`ws_q_or_gated`（原地覆写为 `y_gated`，省去独立输出缓冲）、`ws_decay`、`ws_beta`；
   - **单槽共享（仅 1 份）**：`ws_k`（head-major `[N, group_rows, 128]`）、`ws_v`（head-major `[N, group_rows, 128]`）、`ws_gate`（仅 `ext=0` 分配）、`ws_raw_qkv`（FP32 行主序 `[group_rows, 3*P]`，仅 `G > 1` 分配）。

### 4.3 原生全 ND 权重硬件加速（`<bool WeightND>`）

- 通过 `at_npu::native::get_npu_format(qkv_projection_weight)` 自动检测权重布局，编译期分发 `WeightND=true`（ND）或 `WeightND=false`（`FRACTAL_NZ`），**无需调用方做任何 `npu_format_cast`，零 NZ 影子权重显存**。
- 在 `WeightND=true` 路径中，Cube `MTE2` 直接对连续 ND 权重矩阵 $W[N_{\text{out}}, K_{\text{in}}]$ 调用硬件 `asc_set_gm2l1_nz_para(1, 1, n_pad_tile, 0)` + `asc_copy_gm2l1_nd2nz(...)`，在片上 L1 直接产出与 `FRACTAL_NZ` **按位完全一致**的分形块（`W_beta[N, H]` 非 16 对齐头数自动按 `n_valid = N` 读取零越界）。
- 叠加 v5 **Bal28 Dual-M**（`2×` 权重复用）与 **Dual-M O_proj** 后，权重搬运占比大幅下降，**全 18 组 Full-ND 相对 FRACTAL_NZ 的 Geomean 比值从 v4 的 `1.06x` 进一步收窄至 `1.031x`（仅差 3.1%），其中 6/18 组 Full-ND 直接反超 FRACTAL_NZ**！

---

## 5. 片上存储规划（UB / L1 / L0A / L0B / L0C）

### 5.1 AIV Unified Buffer（容量 256 KB，按 Phase Union 复用）

Frontend（Conv1D）与 Recurrent 阶段由 `global_sync_all` 严格隔离，在 UB 偏移 `0` 处直接 Union 复用（`csrc/cce/mega_kda/op_kernel/mega_kda_memory.h`）：

1. **`ConvUBPlan`（总占用 `<= 82 KB / 256 KB`）**：
   - `raw_qkv_fp32[2][64 × 128]`（64 KB）：双缓冲接收 AIC `L0C -> UB (DUAL_DST_SPLIT_M)`；Step B GM 路径复用低 16 KB 作为双缓冲 `raw_qkv_gm[2][16 × 128]`。
   - `conv_hist_wb[2][(MAX_S + 3) × 128]` BF16（9.5 KB）：紧凑存放 `[H_orig[0..2], raw_bf16[0..S-1]]`，单次 2D DMA 写回 `conv_state`。
   - `conv_out[2][MAX_S × 128]` BF16（8 KB）+ `conv_w[4 × 128]` BF16（1 KB，直接支持 `[3,N,4,128]` / `[4,3*P]` / `[3,4,128]` 零 Host Repack）。
2. **`RecurrentUBPlan`（总占用 `255.50 KB / 256 KB`，零溢出）**：
   - **`state_buf[3][128 × 128]` FP32（192 KB 3-Buffer Ring）**：`cur / alt` 步内双缓冲 Ping-Pong + 第 3 槽位提前承载下一 item 初始状态预取，彻底消除跨 item `MTE3 -> MTE2` 写后读停顿。
   - 双缓冲每项输入 `io[2]`（`45.0 KB`）、双缓冲输出 `y_gated[2]`（`8.0 KB`）、Union 复用的 `replay_in / replay_g_out`（`8.0 KB`）+ `replay_beta_in`（`0.25 KB`）、常驻 `norm_gamma[128]` 与暂存向量（`2.25 KB`）。
3. **`CommitReplayUBPlan`（总占用 `209.50 KB / 256 KB`，用于伴随 5D `commit_kda_replayssm`）**：3 缓冲状态环（`192 KB`）+ 双缓冲 8 步 `replay_in[2]`（`16 KB`）+ `beta_in[2]` + 暂存向量。

### 5.2 AIC 片上存储规划（L1 = 512 KB，L0A = 64 KB，L0B = 64 KB，L0C = 256 KB）

- **Weight-Stationary Dual-M GEMM（v3/v5，`csrc/cce/mega_kda/op_kernel/mega_kda_cube.h`）**：
  - L1 布局（`KC=256, N_tile<=256`）：`B_l1[2]` (`2 × 128 KB = 256 KB`) + `A_pair[0]` (`2 × 64 KB = 128 KB`) + `A_pair[1]` (`2 × 64 KB = 128 KB`) = **`512 KB` 严丝合缝**！
  - L0C 布局：`L0C_0 (128 KB, M0 × N)` + `L0C_1 (128 KB, M1 × N)` = **`256 KB` 全双槽驻留**，单次遍历 `K` 维同步累加 2 个 M-tile，权重 HBM 流量减半！
- **单 M-tile 宽 N 双缓冲 GEMM（Prologue / `G==1`）**：`A_l1[2]` (`128 KB`) + `B_l1[2]` (`384 KB` for `N=384`) = `512 KB`；
- **纯 AIC 融合 Aux（`aic_run_fused_aux_tile`）**：单次遍历 `hidden` 的 `K` 维同步完成 `Beta (M × N_pad)` 与 `Fa (M × 128)`，硬件 FixPipe `L0C -> L1 (F322BF16)` 驻留 `Fa` 后直接计算 `Fb = Fa × W_fb^T`，**0 AIV 参与、0 UB 占用、0 `Fa` GM 落盘**。

---

## 6. 微架构优化、SASS 审计与硬件冒险根治

### 6.1 零寄存器溢出 `__simd_vf__` 微内核

全部 5 个核心向量计算封装为独立 `__simd_vf__` 函数（`csrc/cce/mega_kda/op_kernel/mega_kda_vec.h`），编译开启 `-mllvm -enable-hiipu-vf-loop-unroll`：

| SIMD VF 微内核 | 功能 | VReg | PReg | Stack Size | S95 Spills |
| :--- | :--- |---:|---:|---:|---:|
| `conv1d_zero_seq_vf` | 空槽 (`conv_idx==0`) 快速清零 | 3 | 1 | **0 B** | **0** |
| `conv1d_silu_seq_vf` | 4-tap 因果 Conv1D + SiLU + 历史写回组装 | 19 | 2 | **0 B** | **0** |
| `rec_extract_beta_vf` | 批量抽取 `beta` 并做 `sigmoid` | 2 | 2 | **0 B** | **0** |
| `rec_token_fused_vf` | 代数融合 QK-L2Norm + Decay + State Update (`VLOOP=2`) + RMSNorm + Gate（支持 `<SaveReplayG, UpdateState>`） | 21–22 | 3 | **0 B** | **0** |
| `rec_replay_step_vf` | 位精确轻量化 ReplaySSM 单步重放（供 Phase R 及 5D `commit_kda_replayssm` 共享） | 20 | 2 | **0 B** | **0** |

### 6.2 FFTS 同步协议与 L2 缓存策略

- 采用 Ascend 950 硬件 FFTS Flag（`csrc/cce/mega_kda/op_kernel/mega_kda_sync.h`），严格遵守双核方向 flag `< 16` 约束（`AIV1` 内部偏移 `+16`），在所有 Cube 跨阶段切换处配对 `pipe_barrier(PIPE_FIX); pipe_sync<PIPE_FIX, PIPE_M>(0u);` 杜绝 L0C 端口冒险。
- `recurrent_state` 读写与单次消费的 `conv_state` 历史读取采用 `NOTALLOC_KEEP` / `NOTALLOC_CLEAN` 旁路 L2，权重使用 `NORMAL_LAST_VICTIM`（避免 `NORMAL_PERSISTENT` 锁死 L2 驱逐 workspace），最终 `output` 使用 `NOTALLOC_CLEAN`。

---

## 7. `sgl-kernel-npu` 规范集成与多 CANN 兼容性

- **独立 Torch Op 库（`libmega_kda_cce.so`）**：使用 `TORCH_LIBRARY_FRAGMENT(cce, m)` 注册 `torch.ops.cce.mega_recurrent_kda`、`torch.ops.cce.commit_kda_replayssm` 与 workspace 查询算子；**零 `pybind11` / `libtorch_python.so` 依赖**、**无 RPATH**、标准 `SONAME = libmega_kda_cce.so`，与 `libflash_kda_cce.so`（Prefill）及 `libsgl_kernel_npu.so` 同进程零冲突共存。
- **动态流核配额支持**：`csrc/cce/mega_kda/op_host/mega_kda_dispatch.cpp` 通过 `aclrtGetDeviceInfo` + `aclrtGetDeviceResLimit` + `aclrtGetStreamResLimit` 自动适配 `torch.npu.set_stream_limit`（实测 8 / 16 / 24 / 28 核精度全过）。
- **多环境预编译覆盖**：同一套源码分别在 **CANN 9.2.0 (`torch 2.13`)**、**CANN 9.3.0 (`torch 2.13`)**、**CANN 9.3.0 (`torch 2.10`)** 三个容器内编译并通过 Ascend 950DT NPU 7 实机端到端验证。

---

## 8. Ascend 950DT 实机全量对比数据（18 组 Shape，Snapshot-All v3 / v5）

测试平台：Ascend 950DT（28 AIC / 56 AIV，NPU 7），`H=7168, S=8, D=128`，两级外部低秩门控 `gate_rank=128`，**常驻独占显存均为 `0.00 MB`**：

| TP | mb | rows | CB Graph (NZ) | ND Int (us) | ND Ext (us) | ND Spd Ext | ND E2E (us) | ND Spd E2E | NZ Ext (us) | NZ Spd Ext | CB WS | CCE 瞬时 WS (`ext=1`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 128 | 123.3 | 56.1 | 55.9 | **2.20x** | 67.2 | **1.83x** | 56.3 | **2.19x** | 0.97M | **0.75M** |
| 16 | 2 | 256 | 162.7 | 94.2 | 93.4 | **1.74x** | 106.9 | **1.52x** | 92.7 | **1.76x** | 1.95M | **1.51M** |
| 16 | 4 | 512 | 215.7 | 182.3 | 147.3 | **1.46x** | 165.7 | **1.30x** | 148.8 | **1.45x** | 3.89M | **4.52M** |
| 16 | 8 | 1024 | 366.0 | 316.6 | 259.8 | **1.41x** | 279.6 | **1.31x** | 263.2 | **1.39x** | 7.78M | **9.03M** |
| 16 | 16 | 2048 | 658.6 | 615.4 | 479.9 | **1.37x** | 514.1 | **1.28x** | 466.8 | **1.41x** | 15.56M | **9.03M** |
| 16 | 32 | 4096 | 1434.9 | 1217.3 | 932.3 | **1.54x** | 973.2 | **1.47x** | 891.3 | **1.61x** | 31.12M | **9.03M** |
| 8 | 1 | 64 | 112.7 | 66.4 | 64.6 | **1.75x** | 77.3 | **1.46x** | 66.3 | **1.70x** | 0.96M | **0.75M** |
| 8 | 2 | 128 | 171.6 | 99.7 | 97.9 | **1.75x** | 113.7 | **1.51x** | 97.1 | **1.77x** | 1.91M | **1.50M** |
| 8 | 4 | 256 | 227.7 | 192.1 | 158.8 | **1.43x** | 176.8 | **1.29x** | 161.3 | **1.41x** | 3.82M | **3.01M** |
| 8 | 8 | 512 | 392.4 | 318.2 | 259.7 | **1.51x** | 276.7 | **1.42x** | 260.8 | **1.50x** | 7.64M | **9.02M** |
| 8 | 16 | 1024 | 669.0 | 625.5 | 494.6 | **1.35x** | 518.4 | **1.29x** | 470.1 | **1.42x** | 15.28M | **9.02M** |
| 8 | 32 | 2048 | 1309.8 | 1249.3 | 955.8 | **1.37x** | 993.0 | **1.32x** | 910.9 | **1.44x** | 30.56M | **9.02M** |
| 4 | 1 | 32 | 142.3 | 128.3 | 96.1 | **1.48x** | 110.8 | **1.28x** | 81.6 | **1.74x** | 0.95M | **0.75M** |
| 4 | 2 | 64 | 180.1 | 155.3 | 121.5 | **1.48x** | 136.0 | **1.32x** | 109.1 | **1.65x** | 1.89M | **1.50M** |
| 4 | 4 | 128 | 249.3 | 207.2 | 172.4 | **1.45x** | 188.0 | **1.33x** | 166.1 | **1.50x** | 3.79M | **3.01M** |
| 4 | 8 | 256 | 397.8 | 379.9 | 317.9 | **1.25x** | 333.6 | **1.19x** | 293.8 | **1.35x** | 7.58M | **9.02M** |
| 4 | 16 | 512 | 675.6 | 622.9 | 552.9 | **1.22x** | 583.6 | **1.16x** | 544.3 | **1.24x** | 15.16M | **18.03M** |
| 4 | 32 | 1024 | 1367.8 | 1250.6 | 1086.9 | **1.26x** | 1102.1 | **1.24x** | 1039.9 | **1.32x** | 30.31M | **18.03M** |

- **全量 18-Shape 几何均值加速比**：
  - Full-ND：`Ext` **`1.49x`**（`1.22x–2.20x`）、`E2E` **`1.36x`**（`1.16x–1.83x`）、`Int (gate=None)` **`1.26x`**（`1.05x–2.20x`）；
  - FRACTAL_NZ：`Ext` **`1.53x`**（`1.24x–2.19x`）、`E2E` **`1.40x`**（`1.19x–1.85x`）、`Int` **`1.31x`**（`1.11x–2.16x`）；
  - Full-ND 相对 FRACTAL_NZ 比值 Geomean 仅 **`1.031x`**（差距 **3.1%**），且 **6/18 场景 Full-ND 反超 FRACTAL_NZ**。
- **常驻显存对比**：`cannbot-dsl` 常驻独占 `550.5 MB`（`369.4 MB` `_UNUSED_WEIGHTS` + `181.1 MB` 18 组缓存）；`MegaKDA-CCE v5` 常驻独占 **`0.00 MB`**（算子返回即归还 `NPUCachingAllocator`，多 `bs` 多层与 MLP 共享 NPUGraph 池），且 Full-ND 无需任何 `FRACTAL_NZ` 权重副本。
