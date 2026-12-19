# GLM-CSA Q 路径 Ascend C 算子融合减层实验报告

**版本**：v4.1  
**实验日期**：2026-12-12  
**数据来源**：host 本次重跑数据  
**适用对象**：AI Infra、昇腾算子开发、SGLang NPU 推理性能优化

---

## 1. 实验目标

验证 Q 路径的 12 个逻辑算子融合成单个 Ascend C kernel 后是否改善昇腾 NPU 推理性能，具体回答：

1. 融合前后延迟变化；
2. Kernel Launch 与调度开销是否降低；
3. 中间 Tensor 和 Global Memory（GM）访问是否减少；
4. Cube/Vector 是否有效并行；
5. 是否出现新瓶颈、资源竞争或性能退化；
6. 精度是否满足实验要求。

本报告只使用实测数据。代码分析、理论下界和实测指标分别标注。

## 2. 实验材料盘点

### 2.1 实现及调用链

| 实现 | 计算路径 | 单次 Q 路径逻辑 kernel 数 | 来源 |
|---|---|---:|---|
| 纯 eager（A） | `DynamicMxQuant → QuantMatmul → RmsNorm → DynamicMxQuant → QuantMatmul → Cast → Square → ReduceMean → Add → Rsqrt → Mul → Cast` | 12 | `sglang_patch/test_sglang_q_prolog_cce.py` |
| 5+7 小融合（B） | 前 5 个原生 CANN 算子 + `rmsnorm_quant` 尾部小融合 | 6 | `pre_compress_unit_norm.py` 及 `.so` |
| 大融合（C） | 全部 12 个逻辑阶段合并为 `glm_csa_q_prolog` | 1 | `include/q_prolog_kernel.hpp`、`include/q_prolog_cube.hpp` |

Q 路径两次 GEMM 之间必须输出 `q_lora`，供旁路继续使用；因此大融合并非无任何中间 GM 数据，仅消除了可片上传输的 `q_raw`。

### 2.2 硬件与软件

| 项 | 实测值 |
|---|---|
| 机器 | host，8× Ascend 950DT |
| 算子微基准设备 | 单卡；测试日志记录逻辑 Device 0，物理卡由 `ASCEND_RT_VISIBLE_DEVICES` 指定 |
| NPU 名称 | Ascend950DT_9582 |
| 微架构目标 | dav-3510；32 AIC + 64 AIV（源码拓扑常量） |
| CANN | 9.3.0-beta.1 |
| torch | 2.13.0+cpu |
| torch_npu | 2.13.0 |
| 大融合库 | `/mnt/share/user/glm_csa_q_prolog/libglm_csa_q_prolog_cce.so`，MD5 `47dd34aeb99beb2ede072c79df8d003a` |
| 小融合库 | `/mnt/share/user/pre_compress_unit_norm/libpre_compress_unit_norm_cce.so`，MD5 `20003a4589ca78327b96306c99f60939` |

### 2.3 输入 Tensor

| Tensor | Shape / Dtype / Layout |
|---|---|
| 输入 x | `[T, 7168]`，BF16，ND 连续 |
| wq_a | 逻辑 `[7168,1536]`，FP8_E4M3FN，物理 `[1536,7168]` 转置视图 |
| wq_a scale | `[112,1536,2]`，UE8M0 packed pairs |
| gamma_q | `[1536]`，BF16 |
| wq_b | 逻辑 `[1536,H×512]`，FP8_E4M3FN，物理转置视图 |
| 输出 q | `[T,H,512]`，BF16，ND 连续 |
| 输出 q_lora | `[T,1536]`，BF16，ND 连续 |

性能形状：`(T,H) ∈ {(1,16),(8,16),(16,16),(24,128),(64,16),(192,16),(512,16),(4096,16),(6832,16)}`。

### 2.4 测试日志与 profiling

- 27 组延迟数据：`raw/latency_raw.csv`，含每个独立批次样本。
- 6 形状精度对拍：`raw/accuracy_raw.csv`。
- 独立精度套件日志：`raw/standalone_accuracy.log`，15 个 PASS + `ALL ACCURACY TESTS PASSED`。
- T=512 三种实现 profiling：`raw/qpath_105_1212_profiles.tar.gz`。
- T=6832 纯 eager 与大融合 profiling：`raw/qpath_105_1212_t6832_profiles.tar.gz`。
- 本次整网测试原始位置：`/mnt/share/user/e2e_105/bench/{G0,G3}/`。

### 2.5 缺失数据

| 数据 | 状态 | 本报告处理 |
|---|---|---|
| `msprof-analyze compare` 工具化结果 | **缺失** | 对同机、同参数 `op_summary` 手工比较；不声称生成工具对比文件 |
| DDR 实测带宽、物理读写字节数 | **缺失** | N/A；仅给理论下界 |
| Cube/Vector 并行时间线 | **缺失** | 可由同步设计与耗时占比判断存在重叠设计，不宣称直接测得并行比例 |
| 稳定态 Host Launch 耗时 | **缺失** | profiling 初始化 API 不能当稳定态 Launch 开销 |
| 整网逐请求 P50/P90/P99 | **缺失** | 原始 serving bench 仅提取逐轮 Median TTFT/ITL |
| 全模型大融合前后 profiling | **缺失** | 不用旧的非融合 profiling 推断全模型收益 |
| 独立套件逐用例绝对/相对误差 CSV | **部分缺失** | 独立套件仅有日志 PASS；本次 6 形状补充全量误差 CSV |

## 3. 实验方案

### 3.1 Baseline 计算与中间数据

设 `K=7168,R=1536,D=512`：

| 序号 | 算子 | 输入→输出 | 中间 Tensor 读写 |
|---:|---|---|---|
| 1 | DynamicMxQuant | `[T,K]→[T,K] FP8 + scale` | 写 x_fp8/x_sf，供 GEMM 读 |
| 2 | QuantMatmul wq_a | `[T,K]×[K,R]→[T,R] BF16` | 写/读 z_lora |
| 3 | RmsNorm | `[T,R]→[T,R] BF16` | 输出 q_lora，后续量化再读 |
| 4 | DynamicMxQuant | `[T,R]→FP8 + scale` | 写/读 ql_fp8/ql_sf |
| 5 | QuantMatmul wq_b | `[T,R]×[R,H·D]→[T,H·D]` | 写 q_raw，尾部再读 |
| 6～12 | UnitRmsNorm 的 7 个算子 | `[T,H,D]→[T,H,D]` | 多次 FP32/BF16 中间向量 GM 往返 |

5+7 将第 6～12 步合并为一个小融合 kernel，但 `q_raw` 仍需跨 kernel 写读。

### 3.2 Fusion 设计

```text
AIC 32 核：权重预取 → Stage2 wq_a GEMM → Stage4 wq_b GEMM
                         ↓                         ↓
AIV 64 核：Stage1 x量化 → Stage3 q_lora归一化+量化 → UnitRmsNorm 输出
```

- Stage 1/2/3 之间默认使用阶段级同步；Stage 4 通过 L0C→UB 按子块传递，由 credit 控制 GEMM 与尾部 UnitRmsNorm 流水。
- Stage 2/4 使用 L1 多级 buffer、L0B ping-pong、权重预取；Tiling 按形状选择。
- 大 T：Stage 2 `BLOCK_M=256`（可自适应）、Stage 4 `BLOCK_M=128,BLOCK_K=128`。
- 行块流水已实现但默认关闭：历史实验说明它破坏 L2 局部性，属于负收益路径，不作为本次交付实现。
- 片上常量：L1 512 KiB、L0C 256 KiB、UB 256 KiB（源码预留可用 244 KiB）。**这不是实际占用率测量。**

### 3.3 公平计时设计

- 同一容器、同一 `.so`、同一随机权重、同一输入张量。
- 三种实现分别捕获 NPUGraph；每个独立批次 replay 20 次，使用 `torch.npu.Event` 计时，共 15 批。
- P50/P90 为**批次均值分布**，不是逐次 kernel 分布；均值、标准差和 CV 同时给出。
- 主要对照是**5+7→大融合**（现网默认路径）；纯 eager 是补充参考。
- NPUGraph 排除了稳定态 Host Launch 影响，所以其加速比不能解释为 Launch 节省的独立贡献。

## 4. 性能数据分析

### 4.1 三种实现延迟（μs）

| T,H | 纯 eager P50 | 5+7 P50 | 大融合 P50 | 相对 eager 加速 | 相对 5+7 加速 | 相对 5+7 提升 |
|---|---:|---:|---:|---:|---:|---:|
| 1,16 | 35.21 | 30.06 | **23.20** | 1.52× | 1.42× | 29.6% |
| 8,16 | 43.73 | 32.36 | **22.65** | 1.97× | 1.54× | 35.3% |
| 16,16 | 46.39 | 34.12 | **24.19** | 1.99× | 1.38× | 27.6% |
| 24,128 | 79.88 | 82.71 | **64.12** | 1.25× | 1.29× | 22.5% |
| 64,16 | 53.98 | 45.92 | **30.44** | 1.75× | 1.69× | 40.9% |
| 192,16 | 63.82 | 67.45 | **39.79** | 1.60× | 1.70× | 41.2% |
| 512,16 | 104.50 | 130.62 | **60.08** | 1.72× | 2.15× | 53.5% |
| 4096,16 | 621.95 | 1061.67 | **332.30** | 1.88× | 3.19× | 68.7% |
| 6832,16 | 1060.64 | 1840.30 | **583.01** | 1.82× | 3.15× | 68.3% |

定义：`Speedup = Baseline延迟 / Fusion延迟`；`提升率 = (Baseline-Fusion)/Baseline×100%`。

![shape trend](figures/shape_latency_trend.png)

### 4.2 均值、P90 与波动

| T,H | eager 均值/P90/CV | 5+7 均值/P90/CV | 大融合均值/P90/CV |
|---|---|---|---|
| 1,16 | 37.95 / 46.33 / 14.05% | 35.32 / 42.00 / 18.92% | 24.93 / 30.90 / 19.91% |
| 24,128 | 80.15 / 80.41 / 0.29% | 82.76 / 83.05 / 0.19% | 64.19 / 64.47 / 0.24% |
| 512,16 | 104.60 / 104.74 / 0.19% | 130.64 / 130.83 / 0.09% | 60.79 / 60.75 / 4.31% |
| 6832,16 | 1061.81 / 1065.76 / 0.28% | 1840.84 / 1840.88 / 0.16% | 583.57 / 583.33 / 0.42% |

小 T 时小 batch 调度/计时扰动导致 CV 偏高，P90 不代表长尾业务请求；大 T 测量稳定。

![latency](figures/latency_comparison.png)

### 4.3 汇总性能表

| 指标 | Baseline 纯 eager | Baseline 5+7 | Fusion v4.1 | 变化 |
|---|---:|---:|---:|---|
| Kernel 数量 | 12 | 6 | **1** | −11 / −5 |
| T=6832 总实测时长（均值×300 replay） | 318.54 ms | 552.25 ms | **175.07 ms** | 不是端到端耗时 |
| T=6832 平均执行时间 | 1061.81 μs | 1840.84 μs | **583.57 μs** | −45.04% / −68.30% |
| T=6832 P50 | 1060.64 μs | 1840.30 μs | **583.01 μs** | 见上表 |
| T=6832 P90 | 1065.76 μs | 1840.88 μs | **583.33 μs** | 见原始 CSV |
| T=6832 最大批次均值 | 1069.92 μs | 1851.44 μs | **592.40 μs** | 见原始 CSV |
| 加权 Cube MAC 比（T=6832） | 36.06% | N/A | **69.07%** | 口径见 §5.2 |
| 加权 AIV Vector 比（T=6832） | 10.89% | N/A | **24.97%** | 口径见 §5.2 |
| 加权 AIV MTE2 比（T=6832） | 58.08% | N/A | **5.33%** | 口径见 §5.2 |
| DDR 带宽 | N/A | N/A | N/A | 未测 |
| 实际内存读写量 | N/A | N/A | N/A | 仅有理论下界 |

## 5. Profiling 深度分析

### 5.1 T=6832 纯 device 对比

剔除初始化用的 `StatelessNormal`、权重量化和 `OnesLike`，仅保留 Q 路径：

| 项 | 纯 eager | 大融合 |
|---|---:|---:|
| Device kernel 总时间（3 次调用） | 3190.50 μs | 1742.38 μs |
| 单次平均 kernel 时间合计 | **1063.50 μs** | **580.79 μs** |
| wq_a/wq_b 两个 GEMM 合计（单次） | **398.24 μs** | 包含在融合 kernel 内 |
| 尾部 Square 平均 | 145.77 μs | 融合，不单独出现 |
| 尾部 Mul 平均 | 135.38 μs | 融合，不单独出现 |
| 两个 Cast 平均 | 210.40 μs | 融合，不单独出现 |
| ReduceMean 平均 | 91.58 μs | 融合，不单独出现 |

eager 两个 GEMM 的 MAC ratio 平均 **96.23%**。即使如此，尾部向量操作仍使总 Q 路径耗时增加约 665 μs。大融合减少了尾部跨 kernel 数据搬运，但融合后 MAC ratio 约 69%，说明 GEMM 数据供给、阶段同步和 epilogue 已成为新的优化重点。

### 5.2 流水利用率口径

下表由 `op_summary` 的 `aic_mac_ratio/aiv_vec_ratio/aiv_mte2_ratio` 以 kernel duration 加权得到；它**不是整段 wall-clock 利用率**。

| T=6832 | Cube MAC | AIV Vector | AIV MTE2 |
|---|---:|---:|---:|
| eager Q 路径各 kernel 加权 | 36.06% | 10.89% | 58.08% |
| 大融合单 kernel 平均 | 69.07% | 24.97% | 5.33% |

![resource](figures/resource_utilization_t6832.png)

结论：

- 大融合将更多执行时间集中到含 Cube 的阶段，AIV 单独搬运占比下降；
- Stage 4 的 GEMM 与 epilogue 设计支持局部重叠，但没有独立时间线量化重叠比例；
- Stage 1/2/3 默认仍是阶段同步，不能宣称全流程 Cube/Vector 并行；
- 本次采集未生成 `kernel_details.csv`，不做 Device 任务间空隙数值分析。

### 5.3 T=512 小融合异常退化

同机 msprof 实测：

| 实现 | Q 路径 device 时间合计（单次均值） | 其中尾部 UnitRmsNorm |
|---|---:|---:|
| 纯 eager | 104.30 μs | 7 个小算子合计约 51.53 μs |
| 5+7 | 141.25 μs | 单个小融合 kernel **82.59 μs** |

注：该 profiling 是预热与首次运行混合样本，因此小融合 device 时间合计高于独立图回放的 130.62 μs；用于定位尾部异常，不替代 §4 的主延迟结果。
| 大融合 | 57.15 μs | 内含 |

5+7 在此形状慢于纯 eager，主要是 `rmsnorm_quant` 尾部 kernel 自身的 MTE2/Vector 流水耗时；其三次采样为 90.85、71.61、85.31 μs，存在预热/频率影响，但均较慢。

![kernel eager](figures/kernel_distribution_eager12.png)
![kernel small](figures/kernel_distribution_small5plus7.png)
![kernel fused](figures/kernel_distribution_fused_v41.png)

### 5.4 Host Launch 与 GM 流量

- 已确认逻辑 kernel 数量 12/6→1。
- 采集到的 `aclnn*GetWorkspaceSize` 等初始化时间包含首次调用和 profiler 开销，**不能用作稳定态 Host Launch 数字**。
- 需要独立测量“非图捕获、充分预热、同输入连续提交”的 Host enqueue 与 device 时间，才能拆分 Launch 收益。
- 源码中 `q_raw` 只在通用 fallback 分配；D=512 路径不分配。每次调用消除的理论 GM 写+读下界为 `2×T×H×D×2 bytes`：
  - T=512,H=16：**15.625 MiB**；
  - T=6832,H=16：**106.75 MiB**（按 1024² 换算）。
- 该数是理论数据量下界，不等于 DDR 实际流量；`x_fp8,z_lora,ql_fp8` 等中间数据仍存在。

## 6. 精度分析

### 6.1 独立精度套件

本次在 目标机器重新编译、运行 v4.1 独立测试程序，结果：

```text
Summary: ALL ACCURACY TESTS PASSED
PASS=16（15 个用例 + 1 条 Summary）
```

覆盖 decode、prefill、tail shape、fallback shape 以及 `T=24,H=128`。其中 `T=24,H=128`：

```text
q:      cos=1.000000, rel=5.1294e-05, max=1.5625e-02
q_lora: cos=1.000000, rel=5.0493e-06
```

### 6.2 本次 6 形状与 NPU eager 对拍

下表为大融合与纯 eager 的误差。逐元素相对误差在参考值为零处无定义，实际统计使用 `abs(ref).clamp_min(1e-30)`；L2 相对误差用于整体数值比较。

| 形状 | 输出 | 最大绝对误差 | 平均绝对误差 | 最大逐元素相对误差 | L2 相对误差 | Cosine | BF16 逐位一致率 |
|---|---|---:|---:|---:|---:|---:|---:|
| T1,H16 | q | 0 | 0 | 0 | 0 | 1.000000 | 100% |
| T1,H16 | q_lora | 0 | 0 | 0 | 0 | 1.000000 | 100% |
| T24,H128 | q | 0.001953 | 1.24e-9 | 4.44e-3 | 1.57e-6 | 1.000000 | 99.999934% |
| T24,H128 | q_lora | 0 | 0 | 0 | 0 | 1.000000 | 100% |
| T64,H16 | q | 0 | 0 | 0 | 0 | 1.000000 | 100% |
| T64,H16 | q_lora | 0.007812 | 7.95e-8 | 7.09e-3 | 2.48e-5 | 1.000000 | 99.998981% |
| T512,H16 | q | 0.003906 | 2.56e-9 | 5.38e-3 | 2.90e-6 | 1.000000 | 99.999905% |
| T512,H16 | q_lora | 0.015625 | 3.23e-8 | 7.41e-3 | 1.97e-5 | 1.000000 | 99.999619% |

其余 T12、T33 的结果均为逐位一致，完整值在 `raw/accuracy_raw.csv`。5+7 在所有 6 个形状上与纯 eager 的 `q/q_lora` 均逐位一致。

### 6.3 误差来源

- 两侧输入及权重量化相同，排除量化输入不一致这一因素。
- 大融合保留 BF16 GEMM 输出边界，避免将 FP32 直接传入尾部归一化带来的额外差异。
- 大 T 的 `q_lora` 存在少量 BF16 舍入差异；`q` 经 UnitRmsNorm 后整体相对误差进一步缩小。
- 当前精度数据证明的是**对已测形状、以 NPU eager 为参考满足实验判据**，不等价于真实业务数据集精度或全模型端到端质量验证。

## 7. 减层整网 A/B（补充，不与微基准混算）

环境：同机 8 卡，rjw 分支 + 大融合补丁，`weights_moe-mxfp4` 5 层模型，第 3 层 CSA，compressor_v2，decode graph 开启。G0 禁用大融合，G3 启用大融合；两组日志均确认各 8 rank 生效。

| 指标 | G0 五次中位数的均值±标准差 | G3 | G0 中位数 | G3 中位数 | 中位数变化 |
|---|---:|---:|---:|---:|---:|
| Prefill TTFT | 1533.01±62.36 ms | 1451.84±52.65 ms | 1506.81 | 1452.51 | **−3.60%** |
| Decode ITL | 18.066±1.253 ms | 17.112±1.290 ms | 18.45 | 16.81 | 中位数 −8.89%，**均值 +5.29%（变慢）** |

![e2e](figures/e2e_ab_5layer.png)

解读：Prefill 方向一致，Decode 的均值/中位数方向不一致，且波动大于部分差值；因此只能报告观测结果，不能据此宣称稳定 Decode 收益。5 层模型也不代表完整模型。

## 8. 瓶颈、优化方向与验证方法

详见 `optimization_plan.md`。优先级最高的两项：

1. **提升融合 GEMM 的 MAC 占满度**：T=6832 大融合 69%，而原生 GEMM 约 96%；分析 MTE2、L1 buffer 和 stage 同步，避免只追求减少 kernel 数。
2. **小融合大 T 退化**：T=6832 小融合为 1840 μs，远大于纯 eager 1061 μs；本次已实测，应优先排查 `rmsnorm_quant` 的数据搬运和 tiling。

## 9. 最终结论

1. **融合成功**：本次 9 个形状 P50 均改善，精度套件全部通过。
2. **性能收益**：相对纯 eager，大 T 加速约 1.82×；相对 5+7，大 T 加速约 3.15×；部署形状 T=24,H=128 相对 5+7 加速 1.29×。
3. **收益来源**：减少尾部重复向量计算/搬运、消除 `q_raw` GM 往返、减少 kernel 数量；尚不能独立量化 Launch 贡献。
4. **主要瓶颈**：融合后 GEMM/数据供给与阶段同步，MAC ratio 尚有差距。
5. **值得继续优化**：尤其是融合 GEMM 的 MTE2 和 L1 流水。
6. **SGLang 接入条件**：具备继续灰度验证条件；全模型收益、生产精度和稳定整网 Decode 收益仍待验证。

## 10. 复现

原始脚本保存在 `scripts/`；本次没有修改算子源代码。将脚本及 `glm_csa_q_prolog_ops.py`、`pre_compress_unit_norm.py` 放入容器 `/root/work`，执行：

```bash
source /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh
export PYTHONPATH=/root/work:${PYTHONPATH:-}

# 延迟：9 shapes × 3 implementations × 15 batches × 20 replays
ASCEND_RT_VISIBLE_DEVICES=1 python3 /root/work/qpath_benchmark_105_20261212.py \
  --out /mnt/share/user/e2e_105/operator_1212/latency_raw.csv

# 6-shape 精度
ASCEND_RT_VISIBLE_DEVICES=1 python3 /root/work/qpath_accuracy_105_20261212.py \
  --out /mnt/share/user/e2e_105/operator_1212/accuracy_raw.csv

# profiling：impl 可为 eager12/small5plus7/fused_v41
ASCEND_RT_VISIBLE_DEVICES=2 msprof \
  --output=/mnt/share/user/e2e_105/operator_1212/profile_fused \
  --application="python3 /root/work/qpath_profile_driver_20261212.py --impl fused_v41 --tokens 512 --iters 3" \
  --ai-core=on --aic-metrics=PipeUtilization --export=on
```

整网原始日志和启动脚本仍在 目标机器 `/mnt/share/user/e2e_105/`；本报告未修改这些原始文件。
