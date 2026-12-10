# Kimi-K3 NPU 推理空泡消除技术方案

> 对应开源贡献：[SGLang PR #46483 — Avoid CPU sequence length synchronization for Kimi K3](https://github.com/sgl-project/sglang/pull/46483)
>
> **优化目标：** 打通 DSpark 投机推理的 Device-side Attention Metadata 执行链路，消除 CPU Sequence Length Mirror 引入的同步开销，提升 NPU Decode 执行效率。

## 1. 技术背景

Kimi-K3 Target Model 采用 KDA 与 Gated MLA 混合 Attention 架构，并结合 MoE FFN；DSpark Draft Model 使用 GQA 类 Attention，一次处理多个候选 Query Token。两类 Attention 的 KV 存储和计算方式不同，需要分别适配支持 Device 侧序列长度的算子。

![图1 Kimi-K3 DSpark 投机推理架构](figures/01-model-architecture.svg)

*图 1　Kimi-K3 DSpark 投机推理架构（模型结构示意）*

本方案主要针对 **Target 的 Gated MLA Verify 路径和 Draft 的 GQA Attention 路径**，不改变 KDA 原有的递归状态计算及 MoE 执行逻辑。

## 2. 问题分析：Host 同步引入 NPU 空泡

原有 Attention 路径虽然已经在 Device 侧维护请求序列长度 `seq_lens`，但部分算子仍依赖 Host 侧的 CPU Length Mirror（`seq_lens_cpu`）。在 Decode 过程中，长度信息需要同步至 CPU，用于构造 Attention 参数及更新 Graph 输入。

当后续执行依赖该同步结果时，Host 无法及时完成后续任务提交，可能造成 NPU 计算流水线出现等待空泡。

![图2 优化前 CPU NPU 执行时序](figures/02-before-sequence.svg)

*图 2　优化前的 Host/NPU 依赖时序（示意）*

**问题根因：** Attention 所需的长度数据已在 Device 上，但原有算子接口和 Graph 回放仍存在 Host 长度依赖，使 D2H 同步进入投机 Decode 关键路径。

## 3. 总体技术方案

采用 **双 Attention 算子适配、Device Metadata 构造和 Graph Replay 去 Host 长度依赖** 的协同优化方案。

![图3 总体技术方案](figures/03-solution-architecture.svg)

*图 3　Device Length 驱动的 Target / Draft 双路径方案*

| 层级 | 设计方案 |
| --- | --- |
| 算子层 | Target 接入 FlashMLA，Draft 接入 Paged MTP Attention |
| 数据层 | 适配 Combined KV Cache，在 Device 侧构造 Attention Metadata |
| 执行层 | 按 Backend 能力关闭 CPU Mirror，Graph Replay 跳过 Host Length 更新 |

### 3.1 Target：FlashMLA 与 Combined KV Cache

针对 Gated MLA 的 Verify 路径引入 CANN FlashMLA，直接消费 Device 侧的有效 KV 长度、Query 偏移、Page Table 和调度 Metadata。

为匹配 FlashMLA 的输入布局，将原有分离的 Latent KV 和 RoPE KV 改为连续的 Combined KV Buffer，使算子直接读取合并后的分页缓存。同时保留拆分视图，以兼容原有 Prefill 接口。

![图4 Target MLA KV Cache 布局适配](figures/04-target-kv-layout.svg)

*图 4　Target KV Cache 布局适配（512 + 64 为 PR 测试所用的维度示例）*

### 3.2 Draft：Paged MTP Attention

针对 DSpark Draft 的 GQA 架构，引入支持多 Query Token 的 Paged MTP Attention Decode 算子。算子直接使用 Device 侧序列长度及 Query 偏移，通过 Block Table 访问对应的分页 K/V Cache，不再依赖 CPU 长度镜像。

![图5 Draft Paged MTP Attention 输入结构](figures/05-draft-paged-mtp.svg)

*图 5　Draft 多 Token Attention 与 Device Metadata 输入关系*

Metadata 构造采用实际有效的 KV 长度，而不是已预留的 KV 容量，并处理分页边界、无效请求及 Padding，保证 Attention 访问范围正确。

### 3.3 Runtime：CPU Mirror 与 Graph Replay 解耦

Target 和 Draft 均具备 Device Length 访问能力后，SGLang 按 Attention Backend 能力决定是否保留 CPU Sequence Length Mirror。

- **Device Metadata：** 使用预分配 Buffer 并原地刷新内容，保持 Graph 捕获地址稳定，同时保留原始 Prefix Length。
- **Graph Replay：** 对支持 Device Length 的路径，跳过 Host 长度参数更新，直接提交 Graph 回放。
- **兼容性：** 仍依赖 Host 长度的 Attention 路径保留原有 CPU Mirror 和 Graph 更新逻辑。

![图6 优化后 CPU NPU 执行时序](figures/06-after-sequence.svg)

*图 6　优化后的 Host/NPU 执行时序（示意）*

## 4. 优化效果

通过消除序列长度对应的 Host 同步依赖，后续 Attention 执行不再需要等待 CPU Mirror 更新，有利于减少 NPU 关键路径上的执行空泡。

![图7 优化前后 NPU 空泡对比](figures/07-execution-timeline.svg)

*图 7　NPU 执行时序对比（原理示意，非实测时间线）*

### 4.1 性能验证

测试环境：Ascend 950PR × 4，Kimi-K3 深度裁剪 12 层 BF16 模型，TP4/DP4，DSpark Static（Block Size = 7），Page Size = 128；输入 16K（16000）Token、输出 1000 Token，64 请求、并发 64。

| 指标 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| Output Token Throughput | 396.65 tok/s | 405.35 tok/s | **+2.2%** |
| Total Token Throughput | 6743.01 tok/s | 6891.02 tok/s | **+2.2%** |
| Mean TPOT | 57.09 ms | 54.87 ms | **−3.9%** |
| Mean E2E | 103276.40 ms | 100799.20 ms | **−2.4%** |

PR 中的 Profiling 对比显示，优化后该序列长度同步路径的 `MemCopySync` 事件消失。[查看 PR 原始 Profiling 与性能数据](https://github.com/sgl-project/sglang/pull/46483)。

**验证边界：** 上述性能数据为 PR 描述中的组合优化 A/B 测试结果，不能单独归因于 CPU Mirror 消除，也不代表完整模型的固定收益。图 2、6、7 均为设计原理示意，而非 Profiling 原图。

### 4.2 适用范围

最终 PR 合入方案面向 DSpark Target MLA Verify 和 Draft Paged MTP Attention，支持相应的 Eager 与 Graph Replay 路径。普通非投机 Decode 保留原有算子路径；两个优化算子均启用且关闭 CPU Mirror 时，才形成该双路径的完整去 Host 长度依赖方案。

## 5. 方案总结

通过 FlashMLA、Paged MTP Attention、Device Metadata 以及 NPU Graph Replay 的协同改造，实现 Kimi-K3 DSpark 投机推理关键路径的序列长度 Device 化，消除不必要的 D2H 同步，提升 Decode 执行连续性。

---

**参考资料：** [PR 说明与实验结果](https://github.com/sgl-project/sglang/pull/46483) · [最终代码改动与环境变量说明](https://github.com/sgl-project/sglang/pull/46483/files)。本文按最终合入代码采用 Paged MTP 命名；PR 中较早的性能测试脚本仍使用 Mojo MTP 命名。
