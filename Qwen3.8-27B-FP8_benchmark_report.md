# Qwen3.8-27B-FP8 单卡 PPU 推理性能测试报告

- 测试日期：2026-12-19
- 机器：141.61.22.89（8× ZW-M890P，单卡 144 GiB）
- 容器：`w00948925_sglang`，镜像 `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/sglang:v0.5.23-ppu2.2.1-20261201`
- 推理框架：镜像内 `sglang 0.5.23+v0.1.0.ppu2.2.1`（PPU 厂商构建），torch 2.13.0
- 服务端口：30010，绑定 PPU 4

## 1. 模型与启动参数

| 项 | 值 |
|---|---|
| 模型 | `/bmcp_lvm_fs/cusa/models/Qwen3.8-27B-FP8` |
| 结构 | 稠密 27B，64 层，16 层 full attention + 48 层 linear attention（GDN），FP8 |
| 权重显存 | 28.54 GB |
| 卡 | PPU 4（147456 MiB） |
| KV cache | 1,380,544 tokens（K/V 各 42.13 GB，bf16） |
| Mamba cache | 64 槽，9.14 GB（默认 308 槽会占 43.45 GB，导致 128k×8 放不下） |
| max_running_requests | 12（受 mamba 槽位限制） |
| context-length | 133120 |
| mem-fraction-static | 0.85 |
| chunked-prefill-size | 8192 |
| attention-backend | fa3 |

启动命令：

```bash
CUDA_VISIBLE_DEVICES=4 python -m sglang.launch_server \
  --model-path /bmcp_lvm_fs/cusa/models/Qwen3.8-27B-FP8 \
  --host 0.0.0.0 --port 30010 --tp-size 1 \
  --mem-fraction-static 0.85 --max-running-requests 64 \
  --max-mamba-cache-size 64 --context-length 133120 \
  --chunked-prefill-size 8192 --page-size 64 \
  --attention-backend fa3 --disable-custom-all-reduce \
  --cuda-graph-backend-prefill=disabled --trust-remote-code
```

## 2. 测试方法

- 工具：`python -m sglang.benchmark.serving`（`sglang/benchmark/serving.py`）
- 数据集：`random`，随机 token 采样自本地 ShareGPT，`--random-range-ratio 1.0`（定长）
- 每档输入长度 16384 / 65536 / 131072，输出长度 256，seed=42
- 并发 1 / 4 / 8，每档请求数 = max(2×并发, 4)，即 4 / 8 / 16
- 每档 1 次 warmup（seed=12345）+ **3 轮正式测量**，每轮前调用 `/flush_cache` 清除 radix cache，避免跨轮命中
- 结果为 3 轮中位数；16 条请求全部成功，压测期间 0 次 preemption

## 3. 性能结果（3 轮中位数）

| 输入长度 | 并发 | TTFT | Mean TPOT | P99 ITL | 输出吞吐 | 输入吞吐 | E2E |
|---|---|---|---|---|---|---|---|
| 16384 | 1 | 2.25 s | 22.11 ms | 22.5 ms | 32.4 tok/s | 2076 tok/s | 7.89 s |
| 16384 | 4 | 6.22 s | 34.24 ms | 25.4 ms | 68.4 tok/s | 4380 tok/s | 14.95 s |
| 16384 | 8 | 10.40 s | 55.11 ms | 27.2 ms | 83.7 tok/s | 5356 tok/s | 24.46 s |
| 65536 | 1 | 11.65 s | 23.71 ms | 24.3 ms | 14.5 tok/s | 3701 tok/s | 17.70 s |
| 65536 | 4 | 33.30 s | 80.20 ms | 31.1 ms | 19.0 tok/s | 4875 tok/s | 53.76 s |
| 65536 | 8 | 55.08 s | 184.93 ms | 40.7 ms | 20.0 tok/s | 5128 tok/s | 102.22 s |
| 131072 | 1 | 30.47 s | 25.85 ms | 26.6 ms | 6.9 tok/s | 3536 tok/s | 37.06 s |
| 131072 | 4 | 86.95 s | 170.85 ms | 40.0 ms | 7.8 tok/s | 4016 tok/s | 130.52 s |
| 131072 | 8 | 143.82 s | 438.82 ms | 57.0 ms | 8.0 tok/s | 4099 tok/s | 255.80 s |

> **Mean TPOT 说明**：高并发下 Mean TPOT 包含 decode 与 chunked prefill 的交错等待，并非单步 decode 时延。稳态 decode 应参考 P99 ITL（25–57 ms）。Max ITL 达 6.5 s（16k×4）～211 s（128k×8），是 decode token 等待整批 prefill chunk 的调度效应。

## 4. 逐轮明细

| 输入 | 并发 | 轮次 | TTFT(ms) | Mean TPOT(ms) | P99 ITL(ms) | 输出吞吐(tok/s) | E2E(ms) |
|---|---|---|---|---|---|---|---|
| 16384 | 1 | 1 | 2255 | 22.12 | 22.8 | 32.4 | 7896 |
| 16384 | 1 | 2 | 2248 | 22.11 | 22.5 | 32.4 | 7887 |
| 16384 | 1 | 3 | 2243 | 22.10 | 22.5 | 32.5 | 7879 |
| 16384 | 4 | 1 | 6220 | 34.24 | 24.3 | 68.4 | 14951 |
| 16384 | 4 | 2 | 6220 | 34.26 | 25.9 | 68.4 | 14956 |
| 16384 | 4 | 3 | 6216 | 34.19 | 25.4 | 68.5 | 14935 |
| 16384 | 8 | 1 | 10404 | 55.11 | 27.2 | 83.7 | 24456 |
| 16384 | 8 | 2 | 10404 | 55.09 | 26.7 | 83.7 | 24452 |
| 16384 | 8 | 3 | 10404 | 55.13 | 27.8 | 83.7 | 24463 |
| 65536 | 1 | 1 | 11654 | 23.71 | 24.4 | 14.5 | 17699 |
| 65536 | 1 | 2 | 11656 | 23.72 | 24.3 | 14.4 | 17705 |
| 65536 | 1 | 3 | 11655 | 23.71 | 24.1 | 14.5 | 17700 |
| 65536 | 4 | 1 | 33305 | 80.20 | 31.1 | 19.0 | 53756 |
| 65536 | 4 | 2 | 33287 | 80.45 | 31.7 | 19.0 | 53802 |
| 65536 | 4 | 3 | 33312 | 80.12 | 31.1 | 19.1 | 53742 |
| 65536 | 8 | 1 | 55059 | 184.93 | 40.5 | 20.0 | 102216 |
| 65536 | 8 | 2 | 55081 | 184.93 | 42.0 | 20.0 | 102238 |
| 65536 | 8 | 3 | 55761 | 182.03 | 40.7 | 20.0 | 102178 |
| 131072 | 1 | 1 | 30466 | 25.85 | 26.4 | 6.9 | 37056 |
| 131072 | 1 | 2 | 30468 | 25.84 | 26.6 | 6.9 | 37058 |
| 131072 | 1 | 3 | 30469 | 25.86 | 26.7 | 6.9 | 37064 |
| 131072 | 4 | 1 | 86955 | 170.85 | 40.7 | 7.8 | 130522 |
| 131072 | 4 | 2 | 79459 | 200.38 | 40.0 | 7.8 | 130555 |
| 131072 | 4 | 3 | 87087 | 170.15 | 39.6 | 7.8 | 130475 |
| 131072 | 8 | 1 | 147528 | 424.61 | 57.8 | 8.0 | 255804 |
| 131072 | 8 | 2 | 143817 | 438.82 | 57.0 | 8.0 | 255718 |
| 131072 | 8 | 3 | 140016 | 454.19 | 56.8 | 8.0 | 255834 |

## 5. Profiling 数据

目录：`/bmcp_lvm_fs/w00948925/prof_qwen38/`，按 prefill/decode 分阶段采集，各 20 个 step，activities=[CPU,GPU]。

| 目录 | EXTEND (prefill) | DECODE |
|---|---|---|
| `L16384_c1/` | 1.0 MB | 1.2 MB |
| `L65536_c4/` | 4.1 MB | 1.2 MB |
| `L131072_c8/` | 8.3 MB | 1.2 MB |

`*.trace.json.gz` 可用 Perfetto / chrome://tracing 打开。

128k×8 top 算子：

- **EXTEND**：`FlashAttnFwdSm80`（cutlass sm89）47.3%，`fp8_deep_gemm` 38.1%，GDN chunk 相关约 5%
- **DECODE**：`fp8_deep_gemm` 66.8%，FlashAttention 16.9%，`gemvt_op` 4.5%

## 6. 结论

1. 稠密 27B 的 prefill 吞吐为 3.5–5.4k tok/s，单步 decode 约 22–26 ms；相比 3B 激活的 MoE（Qwen3.6-35B-A3B）慢 2–3 倍。
2. 128k 长上下文下 prefill 吞吐饱和在约 4k tok/s，TTFT 随并发近似线性增长（30.5s→144s）。
3. prefill 侧 FlashAttention 占 47%、GEMM 占 38%，是长上下文 TTFT 的主要优化点；decode 侧 GEMM 占 67%。
4. 高并发 Mean TPOT 受 prefill/decode 交错影响显著，评估交互体验应以 P99 ITL 为准；如需降低长上下文 ITL，可调整 chunked-prefill 与 decode 的交错策略。

## 7. 产物

- 原始日志/逐请求明细：`/bmcp_lvm_fs/w00948925/results_qwen38/`（`summary.csv` 为汇总）
- 压测脚本：`/bmcp_lvm_fs/w00948925/bench_qwen38.sh`
- Profiling 脚本：`/bmcp_lvm_fs/w00948925/prof_qwen38.sh`
- 服务日志：`/bmcp_lvm_fs/w00948925/logs/server_qwen38_30010.log`
