# PD 分离 16 节点启动失败日志分析（2026-12-15 07:27 启动轮次）

> 分析对象：`/mnt/share/zhouyiwen/run_glmx_prefill_node{0..7}.log`（prefill，177.42.x / 172.27.9.101-108）与 `run_glmx_node{0..7}.log`（decode，177.5.x / 172.27.2.101-108）。
> 日志时间戳为各节点本地时钟（约等于 CST-8h；rank0 时钟曾偏慢约 2 分钟）。
> 启动脚本：`run_prefill.sh` / `run_decode.sh`（07:08–07:19 更新版），sglang 代码 `a7c7d5aedb` + 本地未提交修改（含今日 3 处 PD 修复）。

---

## 0. 一句话结论

**这一轮的根因是模型加载后处理阶段的 NPU OOM**：`process_weights_after_loading → npu_dynamic_mx_quant`（非专家线性层 BF16→MXFP8）时，进程自身已占用 **90.28–90.53 GiB**（设备共 91.75 GiB），再申请 16–252 MiB 即失败。prefill 6 台整机 + 1 台部分 rank、decode 1 台整机 OOM 退出；加载完成的 rank 随后在 `monitored_barrier` 里因对端进程已死而**立即**失败（不是等满 480 s 超时），再被 `kill_process_tree` 连带杀掉同节点其余 rank。

之前修的三个 PD 问题（TENT hostname、NoOp 占位条目、GLM-CSA 压缩缓存条目）**本轮尚未被验证**：失败发生在 `init_disaggregation` 之前。但 TENT 引擎初始化已确认正常（见 §4）。

---

## 1. 逐节点总览

| 节点 | 角色 | DP ranks | Load begin | Load end（已打印） | 首个异常 | 类型 | 内存快照（申请 @ 已分配 / 剩余） |
|---|---|---|---|---|---|---|---|
| P0 `172.27.9.101` | prefill | 0–7 | 23:33:24 | **8/8** (23:35:09–12) | 23:35:12 DP0 | 屏障失败 | 加载完成后 `mem usage=62.38–62.50 GB, avail=28.0–28.4 GB` |
| P1 `172.27.9.102` | prefill | 8–15 | 23:33:31 | 0 | 23:35:14 DP8 | **OOM** | 252 MiB @ 90.28 GiB / 413 MiB free |
| P2 `172.27.9.103` | prefill | 16–23 | 23:34:04 | 0 | 23:35:46 DP16 | **OOM** | 20 MiB @ 90.52 GiB / 178 MiB free |
| P3 `172.27.9.104` | prefill | 24–31 | 23:33:26 | 0 | **23:35:11 DP24** | **OOM** | 252 MiB @ 90.28 GiB / 422 MiB free —— **全集群最早失败** |
| P4 `172.27.9.105` | prefill | 32–39 | 23:33:46 | 6/8 (DP32,33,34,35,38,39) | 23:35:34 DP32–35,38,39 | 屏障失败 ×6 | DP36/DP37 无 traceback（OOM 后未来得及打印即被杀） |
| P5 `172.27.9.106` | prefill | 40–47 | 23:33:39 | 0 | 23:35:23 DP40 | **OOM** | 252 MiB @ 90.28 GiB / 404 MiB free |
| P6 `172.27.9.107` | prefill | 48–55 | 23:33:34 | 0 | 23:35:18 DP48 | **OOM** | 20 MiB @ 90.52 GiB / 186 MiB free |
| P7 `172.27.9.108` | prefill | 56–63 | **23:37:10**（晚 ~3.5 min） | 0 | 23:38:53 DP56 | **OOM** | 20 MiB @ 90.52 GiB / 212 MiB free |
| D0 `172.27.2.101` | decode | 0–7 | 23:35:55 | 4/8 | 23:37:39 DP0 | 屏障失败 | — |
| D1 `172.27.2.102` | decode | 8–15 | 23:35:40 | 1/8 | 23:37:24 DP10 | 屏障失败 | — |
| D2 `172.27.2.103` | decode | 16–23 | 23:35:34 | 1/8 | 23:37:19 DP19 | 屏障失败 | — |
| D3 `172.27.2.104` | decode | 24–31 | 23:35:36 | 1/8 | 23:37:19 DP27 | 屏障失败 | — |
| D4 `172.27.2.105` | decode | 32–39 | 23:35:28 | 0 | **23:37:10 DP32** | **OOM** | 16 MiB @ 90.53 GiB / 195 MiB free —— **decode 侧最早失败** |
| D5 `172.27.2.106` | decode | 40–47 | 23:35:37 | 2/8 | 23:37:23 DP42 | 屏障失败 | — |
| D6 `172.27.2.107` | decode | 48–55 | 23:35:31 | 1/8 | 23:37:16 DP53 | 屏障失败 | — |
| D7 `172.27.2.108` | decode | 56–63 | 23:35:37 | 1/8 | 23:37:21 DP58 | 屏障失败 | — |

说明：
- 每个节点只有**第一个**失败的 rank 来得及打印 traceback；它一退出，父进程 `kill_process_tree` 会在同一秒内杀掉本节点其余 7 个 rank，所以"OOM=1"并不代表只挂了 1 个 rank。
- "Load end" 为下界：部分行被 8 进程并发 `tee` 的进度条吞掉，或 rank 在打印前即被杀。
- 所有 16 个日志均以 `Received sigquit from a child process` + `kill_process_tree called` 结尾；prefill node0 / decode node0 另有 `DataParallelController hit an exception: EOFError`（子进程管道断开的连带现象）。
- 本轮 16 份日志中 `Mooncake failed to register` / `Unable to find registered buffer` / `Failed to bind or listen` 均为 **0**。

---

## 2. 根因：加载后处理阶段 NPU OOM

### 2.1 典型 traceback（prefill node1 DP8，其余 OOM rank 完全一致）

```
File ".../managers/scheduler.py", line 1161, in init_tp_model_worker
    self.tp_worker = TpModelWorker(**worker_kwargs)
File ".../model_executor/model_runner.py", line 854, in initialize
    self.load_model()
File ".../model_executor/model_runner.py", line 1559, in load_model
    loaded = load_model_with_memory_saver(
File ".../model_executor/model_runner_components/load_model_utils.py", line 460
    model = loader.load_model(
File ".../model_loader/loader.py", line 1125, in load_weights_and_postprocess
    DefaultModelLoader.postprocess_weights(model, target_device)
File ".../model_loader/loader.py", line 1184, in postprocess_weights
    quant_method.process_weights_after_loading(module)
File ".../hardware_backend/npu/quantization/linear_method_npu.py", line 250
    qw, w_scale = npu_quant_ops.dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn)
torch.OutOfMemoryError: NPU out of memory. Tried to allocate 252.00 MiB
  (NPU 0; 91.75 GiB total capacity; 90.28 GiB already allocated; 90.28 GiB current active;
   413.40 MiB free; 90.29 GiB reserved in total by PyTorch).
```

### 2.2 数字说明了什么

| 量 | 值 | 含义 |
|---|---|---|
| 加载完成（后处理结束）后常驻 | **62.38–62.50 GB**（P0） | 模型最终占用 |
| 后处理进行中（OOM 时刻）已分配 | **90.28 / 90.52–90.53 GiB** | checkpoint 原格式（专家 MXFP4 + 非专家 BF16 + NEXTN 草稿模型等）几乎填满设备 |
| 失败时的申请 | 252 MiB（较大的线性层）或 16–20 MiB（较小的） | 后处理按模块顺序量化，走到哪一层取决于碎片，于是出现两簇快照 |
| 剩余 | 178–422 MiB | 余量 < 0.5 GiB，是否成功取决于分配器碎片 |

`linear_method_npu.py` 在线路径的内存模式：`weight`（BF16）作为局部变量一直存活到函数返回，`dynamic_mx_quant(weight)` 产出 `qw`（≈W/2）时两者并存 —— 每个模块的峰值 = 加载态 + 该层 BF16 权重的一半。P0 的 8 个 rank 和 P4 的 6 个 rank 只是碎片恰好少几百 MiB 才挤过去。

### 2.3 屏障为何"立即"失败（次生现象）

`load_model()` 末尾调用 `dist.monitored_barrier(timeout=UNBALANCED_MODEL_LOADING_TIMEOUT_S=480, wait_all_ranks=True)`（`load_model_utils.py:488-509`）。gloo 的 monitored barrier 在等待时会向每个对端发心跳；对端进程已因 OOM 退出时，心跳发送失败立即抛 `RuntimeError`，被包装成：

```
ValueError: TP rank N could finish the model loading, but there are other ranks that didn't finish loading. ...
```

证据：P3 DP24 于 23:35:11 OOM，P0 的 DP0 于 23:35:12 进屏障即报错（距其加载完成仅 0–3 s，远小于 480 s）。

---

## 3. 时间线（节点时钟；CST ≈ +8h）

| 时刻 | 事件 |
|---|---|
| 23:27:24 | prefill P0 启动；8 个 DP 进程 TENT 引擎安装，`segment_name=172.27.9.101:<port>`（各节点均为自身 IP ✅） |
| 23:33:24–23:33:46 | P0–P6 全部 rank `Load weight begin. avail mem=90.80 GB` |
| 23:35:09–12 | P0 8 个 rank `Load weight end. elapsed≈105 s, mem usage=62.38–62.50 GB`（上一轮约 16 min，本轮模型已在页缓存） |
| **23:35:11** | **P3 DP24 OOM —— 全集群首个失败** |
| 23:35:12 | P0 DP0 进 `monitored_barrier` → 立即失败 → `kill_process_tree` P0 |
| 23:35:14 / 18 / 23 | P1 DP8、P6 DP48、P5 DP40 OOM |
| 23:35:30–34 | P4 6 个 rank 加载完成 → 进屏障失败 → 杀掉 DP36/DP37（无 traceback） |
| 23:35:46 | P2 DP16 OOM |
| 23:35:28–56 | decode D0–D7 `Load weight begin` |
| 23:37:10 | **D4 DP32 OOM —— decode 侧首个失败**；P7 此刻才开始加载（启动晚了 ~3.5 min） |
| 23:37:16–39 | D6、D2、D3、D7、D5、D1、D0 依次进屏障失败 → 全部 kill |
| 23:38:53 | P7 DP56 OOM → kill（最后一个节点） |

---

## 4. 本轮已确认正常 / 已排除的项

| 项 | 状态 | 依据 |
|---|---|---|
| TENT `rpc_server_hostname` 用首节点 IP 的问题 | ✅ 已修复并验证 | 16 节点 `segment_name=` 均为自身数据网 IP；`Failed to bind or listen` = 0；`MemFabricTransport installed` 每节点 8 次 |
| `Unable to find registered buffer`（NoOp 占位条目 / GLM-CSA 压缩缓存条目） | ⏸ 本轮未执行到 | 失败在 `init_disaggregation` 之前；`init_disagg`/`KV manager bind` 出现次数 = 0 |
| 节点 NPU 残留占用 | ✅ 已排除（抽查） | P0、D4 `npu-smi info` 显示 8 卡 Memory/HBM-Usage = 0，无进程 |
| `SGLANG_NPU_MEGAKDA_VERIFY=1` 导致加载期多占内存 | ✅ 已排除 | 该开关默认即 "1"（`megakda_verify.py:44`），且 scratch 在 forward 时才分配 |
| rendezvous / shm 广播器死锁（AGENTS.md #3/#4） | ✅ 未复现 | 16 节点均顺利进入 `init_torch_distributed` 与权重加载 |

---

## 5. 与上一轮成功启动（04:5x）的差异

sglang 代码两轮相同（今日 3 处 PD 修改均在 `init_disaggregation` 之后的路径，不影响加载期内存）。差异集中在**启动脚本被重写**（`diff run_prefill.sh.bak.20261215-041235 run_prefill.sh`）：

| 类别 | 旧脚本 | 新脚本（本轮） | 对加载期内存的可能影响 |
|---|---|---|---|
| 清理 | `pkill -9 python/sglang` | `ps -ef \| grep ... \| kill -9`（含 mindie/VLLM/defunct） | 无 |
| CANN | 仅 source vendor `set_env.bash` | 额外 source `ascend-toolkit/latest/set_env.sh` | 无（镜像 ENV 已含） |
| ACL 任务队列 | 未设（默认开） | `TASK_QUEUE_ENABLE=0` | 算子改为同步执行，理论上不增峰值；待 A/B |
| **DeepEP HCCL 缓冲** | `DEEPEP_HCCL_BUFFSIZE=1200` | **已删除** | 若 a2a/HCCL 缓冲在建模期按默认值（可能 >1200 MB）分配，会直接吃掉余量 —— **首要怀疑项** |
| DeepGEMM | 无 | `SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY=pod-ep16-topology.json` | 若按 POD 拓扑预分配通信缓冲，影响同上 |
| KDA | `MEGAKDA_VERIFY` 注释掉 | 显式 `=1` + `MEGAKDA_BACKEND=cce` + `SGL_MEGA_KDA_CCE_SO` | 已排除（见 §4） |
| MHC | 无 | `SGLANG_GLM_MHC_FULL_SO=...libmhc_post_pre_full_cce.so` | MegaMoE 共享融合权重约 66 MB，但在后处理**之后**分配，非本次 OOM 点 |
| TopK | `ASCEND_FAKE_TOPK=1` | 注释掉 | 运行期行为，无 |
| 其它 | — | `--tokenizer-worker-num 16` | 仅主机内存 |
| 加载耗时 | ~16 min（NFS 冷） | ~105 s（页缓存热） | 预取线程（`--weight-loader-prefetch-num-threads 8`）在 I/O 变快后可能在设备上堆积更多预取张量 —— 待确认预取落点 |

---

## 6. 建议

1. **先做一次 A/B**（成本最低）：用 `run_prefill.sh.bak.20261215-041235` 的环境变量段重跑 prefill，确认是否脚本能去掉的项（尤其 `DEEPEP_HCCL_BUFFSIZE=1200`）决定了余量。若旧环境能过，再逐项二分。
2. **量化余量**：加载期在任一 rank 上周期采样 `npu-smi info` 的 HBM-Usage，对比"Load weight begin → 后处理"之间的峰值，确认 ~90.3 GiB 的组成（专家 MXFP4 / 非专家 BF16 / 草稿模型 / 通信缓冲 / 预取缓冲）。
3. **代码侧缓解后处理峰值**（`linear_method_npu.py` 在线路径）：在量化前释放对原 BF16 权重的引用，或分块量化写入预分配的 `qw`，避免 W 与 qw 并存；这能省下恰好是本次失败量级（≈252 MiB）的峰值，但不改变"加载态 ~90.3 GiB 几乎填满设备"这一根本约束。
4. **根本约束**：91.75 GiB 设备上加载态 90.3 GiB 意味着任何额外常驻缓冲都会随机触发 OOM；需要从加载态入手（非专家线性层在加载时即量化、草稿模型延迟加载等）。
5. PD 链路（NoOp/压缩缓存条目修复）需要等加载通过后才能验证；重启后关注 `Mooncake failed to register`、`Unable to find registered buffer`、decode 侧 `Deferred KV release ... timed out` 三个指标。

---

## 附：分析方法

- 概览：对 16 份日志统计 `Traceback` / `Mooncake failed to register` / `Unable to find registered buffer` / `Failed to bind or listen` / `KVTransferError` / `hit an exception` / `kill_process_tree` 计数。
- 逐 rank 归因：解析 `[时间 DPn TPn EPn PIDx] Scheduler hit an exception` 之后的异常行（`OutOfMemoryError` / `ValueError: TP rank`），归属到当前 DPn，并统计 `Load weight end` 的 DPn 集合。
- 代码对照：`load_model_utils.py:488-509`（屏障）、`model_runner.py:1559/1656`（加载→屏障顺序）、`linear_method_npu.py:225-260`（后处理量化）。
- 现场核验：P0、D4 `npu-smi info`；P3 SSH 因并发限流未取到。
