# glm_csa_q_prolog 验证说明

## 版本与范围

本目录源码来自 OperatorLab 的 `glm_csa_q_prolog` v4.1 已验证材料。当前分支以 `master` 新建，与仓库既有 `glmx` 分支分开管理。

- 本地源目录无 Git 元数据，源文件以 SHA256 清单作为快照证据。
- 历史报告声称 kernel `glmx @ c8060db`、SGLang `glm5.x @ 1a792bef7f`，不据此推断本分支的历史验证 Commit。
- 本文件不表示新分支已在当前 Windows 环境完成设备复测。

## 历史独立精度

2026-12-12，host，Ascend950DT_9582，CANN 9.3.0-beta.1：

- 独立 CPU FP64/OCP-MXFP8 Reference，15 个用例及 Summary 全部通过。
- 覆盖空输入、decode/prefill、非整除尾块、行流水、D=256 fallback 和 H=128。
- 当前源码判据：cosine≥0.999、L2 相对误差≤0.02。
- 六形状 NPU eager 对拍有 24 条记录（两个实现×两个输出）。

独立套件没有完整逐用例 RMSE、Max Relative Error、NaN/Inf 原始表；全模型生产精度未验证。

## 历史单算子性能

主实验使用 NPUGraph replay，预热 5 次，15 个独立批次，每批 20 replay，使用 `torch.npu.Event`。P50/P90 是批次均值分布，不是逐次 Kernel 或请求分位数。

| T,H | 纯 eager P50 (μs) | 5+7 P50 (μs) | 大融合 P50 (μs) | eager/融合 | 5+7/融合 |
|---|---:|---:|---:|---:|---:|
| 1,16 | 35.21 | 30.06 | 23.20 | 1.52× | 1.42× |
| 8,16 | 43.73 | 32.36 | 22.65 | 1.97× | 1.54× |
| 16,16 | 46.39 | 34.12 | 24.19 | 1.99× | 1.38× |
| 24,128 | 79.88 | 82.71 | 64.12 | 1.25× | 1.29× |
| 64,16 | 53.98 | 45.92 | 30.44 | 1.75× | 1.69× |
| 192,16 | 63.82 | 67.45 | 39.79 | 1.60× | 1.70× |
| 512,16 | 104.50 | 130.62 | 60.08 | 1.72× | 2.15× |
| 4096,16 | 621.95 | 1061.67 | 332.30 | 1.88× | 3.19× |
| 6832,16 | 1060.64 | 1840.30 | 583.01 | 1.82× | 3.15× |

## Profiling 证据边界

历史原始包记录 T=512 三实现与 T=6832 eager/fused 的 Host/Device 数据、SQLite、JSON 和 CSV。

T=6832 的非图捕获分析中，eager Q 路径单次平均 device kernel 合计 1063.50 μs，大融合 580.79 μs。按 kernel duration 加权：大融合 Cube MAC 69.07%、AIV Vector 24.97%、AIV MTE2 5.33%。这些不是整段 wall-clock 利用率。

缺少 `msprof-analyze compare`、全模型大融合前后 Profiling、DDR 实测和稳定 Host Launch 独立分解。大体量原始包不进入源码仓库。

## SGLang 与整网

Python 接入通过 `torch.ops.cce.glm_csa_q_prolog`，由 `SGLANG_GLM_USE_GLM_CSA_Q_PROLOG` 控制开关，`SGLANG_GLM_CSA_Q_PROLOG_SO` 指定库路径。

目标机器 5 层裁层模型历史记录：Prefill TTFT 中位数 1506.81→1452.51 ms（−3.60%），Decode ITL 中位数 18.45→16.81 ms（−8.89%）。但 Decode 均值方向与中位数不同，不能宣称稳定 Decode 收益；5 层模型也不能代表全模型生产收益。

原始 serving/server 日志未包含在本仓库，不能从摘要重建完整证据。

## 当前已知限制

1. SGLang 测试与当前 Python 接口存在函数名不一致，需核对版本后验证。
2. 其他设备、A3、不同 CANN/编译器未验证。
3. 三实现脚本依赖外部 `.so`、`pre_compress_unit_norm` 和历史路径。
4. 本分支提交时的 Windows 环境没有目标 NPU/CANN，设备构建与测试为 `BLOCKED`。
5. 后续任何优化都必须重新执行受影响精度、性能及接入验证，不能沿用本文件作为新实现的验证结论。

完整主实验原文见 `verification_report_20261212.md`。
