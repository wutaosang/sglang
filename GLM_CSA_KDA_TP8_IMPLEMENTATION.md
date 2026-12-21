# GLM-CSA 混合并行开发与验证记录

基线为 `glm5.x-finally@6abbccf6edac9240bc6b67a48322a38d45dcfac0`。上级项目的方案见 [混合并行设计](../GLM-CSA-DP64-KDA-DP8TP8-EP64-Design.md)。本记录覆盖首版扩展的 NPU Graph、KDA ReplaySSM 和可配置 NEXTN 宽度。默认配置不启用该并行方式。

## 拓扑与变更范围

| 路径 | Prefill，8 机 × 8 卡 | Decode，8 机 × 8 卡 |
| --- | --- | --- |
| CSA 和纯 CSA 的 NextN | DP64，attention TP1 | DP64，attention TP1 |
| 主模型 KDA | DP64，每卡 96 头 | DP8 × TP8，连续 8 个 rank 组成一组，每卡 12 头 |
| MoE | EP64 | EP64 |
| 请求归属 | 一张卡持有该请求的完整状态 | 一个 owner 管理请求和 CSA，同组各卡保管各自的 KDA 头 |
| 传输 | 按层、字段和头范围生成写入地址 | CSA 与 AUX 到 owner，KDA 到 8 个最终槽 |

实现复用 SGLang 的进程组、线性层分片、DP 同步、图运行器、Hybrid pool、请求退役和 Mooncake Transfer Engine。直写协议和 Rust bootstrap 的能力校验在这个仓库内，Mooncake 源码无需修改。两端须同时升级。首版使用 PP1、CP1、DCP1、静态池、256-token 页、early 分配和延迟释放，P 默认启用本地 radix，D 关闭 radix。两端关闭 staging、角色切换和 KV 卸载。PCP 未启用。后续可将 `Plan` 中的整头源布局换成 8 个分片源，保留 D 端槽位和目标布局，另加跨源完成栅栏。

## 开发计划与执行结果

- [x] 1. 在已有 parallel 和 disagg 参数组中注册 `--kda-tp-size` 和 `--kda-direct`。解码 KDA 组独立创建、登记到图捕获上下文并随模型并行组销毁。校验角色、拓扑、设备、传输引擎和投机参数。
- [x] 2. 接通 GLM 投影与 scale 的按头加载、Conv4、门控和局部 O 投影。每轮先交换请求描述符，每个 KDA 层只在机内 gather 隐状态，压紧有效行，计算局部输出，再还原行序并 reduce-scatter 求和。主模型收到的行数保持本地桶大小。
- [x] 3. 分离请求表、CSA 逻辑槽和 KDA 物理槽。每个 owner 的本地槽 `u∈[1,C]` 映射到 `k=owner×C+u`，组内 owner 编号为 0 至 7。0 号槽保留。每张卡有 `8C` 个 KDA 分片槽。主草稿 CSA 环独立，页表和请求数按本地容量分配。
- [x] 4. 接通 NPU 图和 eager 的主模型验证、草稿逐步提议及 teacher 补写。按旧前缀、请求行、槽号和代次校验回放。针对不等长接受结果回滚 CSA 的 raw 和压缩环，按同一接受前缀发布 KDA 待回放计数。
- [x] 5. 接通 Mooncake 注册、直写、取消、完成和回收。注册时核对模型布局、会话和 T，传输时核对 room、prompt 摘要、代次、页覆盖和已注册地址范围。Conv 按 Q、K、V 各自的头范围切分，保留完整窗口。整页可分段发送，最后一段可以只有状态。8 路状态写全部完成后再完成 owner 的 AUX。
- [x] 6. 通过现有 DP 投票统一选桶并驱动组内 PREPARE、COMMIT 和 RETIRE。空 owner 参与同一轮集合通信。按请求上限及 decode 预留量做页对齐预算。发布前等槽就绪，成功或取消后等传输排空和组内退役确认，再一起释放请求、页和槽。传输结果不确定时隔离相关资源，确认没有悬挂写之前禁止复用。
- [x] 7. 更新 P/D 运行脚本，完成四轮复审、离线测试和静态检查。集群验收项单独列在末尾。

## NEXTN、图回放与显存

`VERIFY_TOKENS=T` 表示包含根 token 的一次验证宽度，默认 6。采用单链 `topk=1`、`steps=T−1`，两端使用同一个 T。启动时可设任意整数 T≥2，每次捕获使用固定宽度，实际每行接受 1 到 T 个 token。更改 T 需重启两端。当前 DeepGEMM 的每卡 dispatch 上限为 4096 行，因此脚本约束 `B×T≤4096`。未显式设置 `PER_RANK_BS` 时，D 端会为宽链下调默认 B。可运行上限还受显存、上下文长度和安装的算子约束。

- DP64 先取全局最大本地请求数，再选择最小可容纳的图桶 B。图外执行使用相同的补齐规则。KDA 每卡处理 `8B×T` 行，EP 每卡处理 `B×T` 行，屏蔽空请求和 teacher 拒绝尾部。避免分支改变通信顺序，代价是负载偏斜时有额外空算。
- KDA 在下一轮先回放上次已接受的前缀，再写本轮候选。Conv4 历史窗口为 `T+2`。ReplaySSM 环长至少为 T，向上取整到二次幂。P 端只提供持久状态，D 端负责初始化每槽的待回放计数。
- 满足 12 头、批形状、权重和算子条件时，T 为 4、6 或 8 可以用现有 MegaKDA CCE。其余宽度和不满足快路径条件的批次使用可捕获的固定宽度张量递推与按槽写回。宽度增加会增加算子数、捕获时间和内存占用。
- 混合精度 CCE 权重在 KV 测算前物化。容量核算包括实际分片状态、ReplaySSM 环、代次表、CSA 快照与通用递推的临时矩阵。B=16、每片 12 头、状态为 128×128 时，5 份 FP32 临时矩阵的预算为 480 MiB。该数字只覆盖递推矩阵。

## Prefill 前缀复用与直写

P 使用本地 Unified Radix Cache 和 Mamba 跟踪槽。主模型 CSA 环、KDA Conv 和递推状态、纯 CSA 草稿环必须描述同一个前缀。CSA 只在本次 extend 结束时复制环，因此只发布对齐检查点网格的真实 chunk 末尾。块内分叉或未对齐的尾块保留此前有效的检查点。

单层 NextN 的第 N 行使用第 N+1 个输入 token。P 只在有真实下一 prompt token 的非末块建立联合检查点，沿用框架的 bigram key。键使用 N+1 个原始 token，状态深度和 KV 行数均为 N。例如前 256 个 token 相同、第 257 个不同的两个请求不能复用该 256 行检查点。单块短请求仍可命中已有前缀，自身不发布以采样结果补尾的 NextN 检查点。无投机时可发布对齐的末块。P 可显式用 `--disable-radix-cache` 做对照。

P 命中减少本地计算量。D 端保持 `--disable-radix-cache`，接收从第 0 页开始的完整 prompt。已锁定的命中页可先发，待去重的页使用最终映射。末包使用请求的活动槽，KDA 按头直写 8 个目的槽，CSA 和 AUX 发往 owner。传输完成或失败后按原有请求生命周期释放。

## Atlas 950 的 MemFabric 准备

P、D 的 `MF_PROTOCOL=device_urma` 都依赖 HYBM AICPU 内核。每台机器在实际运行服务的容器和 Python 环境里检查。加载环境后先核对 `ASCEND_HOME_PATH` 指向的 CANN 版本。Atlas 950 使用 A5，安装命令与仓库的 Ascend 安装指南一致。

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash
echo "${ASCEND_HOME_PATH:?CANN environment is not loaded}"
command -v mfcli
kernel="$ASCEND_HOME_PATH/opp/vendors/cust/op_impl/aicpu/hybm/config/libcann_hybm_kernel.json"
if [[ ! -r "$kernel" ]]; then
    mfcli kernel install --soc-version A5
fi
realpath "$kernel" && test -r "$kernel"
```

共享启动脚本在加载模型前检查所选 CANN 的 HYBM 文件、`MC_TENT_CONF`、Mooncake Python 包以及 `libmf_smem.so` 的接口。默认使用当前 `python3` 的包路径，也可显式指定 `PYTHON_SITEPACK`。`--dry-run` 跳过设备环境检查。预检不初始化设备，仍需在集群确认 Mooncake 完成内存注册。

遇到 `batch_register_memory` 报错时，先按 PID 查找前面的 HYBM 错误。若出现 `realpath failed for kernel json`，检查该进程的 CANN 目录、软链和容器挂载，在同一环境安装。日志中的 `on device None` 打印的是 IB 网卡配置。注册批次的区域数和总字节数只描述本次提交给传输引擎的缓冲区。

## 启动方式

### 8P+8D 完整模型

在仓库根目录执行。P 与 D 分别设置所在集群 8 个节点的 `PD_NODE_IPS`，按 rank 顺序以空格分隔。`NODE_RANK` 为 0 至 7，省略时脚本按本机地址查找。按部署设置 `MODEL_PATH`、`PD_HOST_IP`、`HCCL_SOCKET_IFNAME`、`MC_TENT_CONF` 和 `LOG_DIR`。脚本保留原环境的 Ascend、SFA、MHC、CCE 库路径，部署前核对本机安装位置。`--dry-run` 仅输出命令，正式启动时去掉该参数。

```bash
# 在 P 集群各节点执行，示例为 rank 0
NODE_RANK=0 VERIFY_TOKENS=9 ./run_glm_mxfp4_prefill.sh --dry-run

# 在 D 集群各节点执行，示例为 rank 0
NODE_RANK=0 VERIFY_TOKENS=9 PER_RANK_BS=16 ./run_glm_mxfp4_decode.sh --dry-run
```

### 4P+4D 裁层模型验证

每台 8 卡，P、D 各自组成一个 32 卡实例。两侧都用 `--nnodes 4 --tp-size 32 --attn-dp-size 32 --ep-size 32`。框架的普通 `--dp-size` 保持 1。KDA 的 TP 维度独立配置。

| 路径 | Prefill | Decode |
| --- | --- | --- |
| CSA 与纯 CSA MTP | DP32 | DP32 |
| 主模型 KDA | DP32，TP1，每卡 96 头 | DP4 × TP8，每卡 12 头 |
| MoE | EP32 | EP32 |
| 默认并发与分块 | 每卡 4 请求、1024 个分块 token | 每卡 4 请求、图桶 1/2/4，T=6 |

D 的四组 rank 为 0–7、8–15、16–23、24–31。每个请求只向所在组的 8 个 KDA 槽直写，CSA 和 AUX 到 owner。每卡仍按本地容量 C 分配 CSA，按 8C 分配 KDA。P、D 各自的 `--max-running-requests` 为 128，`--chunked-prefill-size` 为 32768。宽 T 时 D 按实际 dispatch 行数增大分块预算。

**权重准备**　沿用 `run_glm_1node_layer5.sh` 的默认目录 `/mnt/share/fy/weights_moe-mxfp4`、`modelslim` 和静态显存比例 0.6。脚本加载已有裁层权重。两侧使用相同的权重、层号、量化格式和 T。若使用原 PD 的 MXFP8 格式，设置 `QUANTIZATION=mxfp8`。`MEM_FRACTION_STATIC`、`PER_RANK_BS`、`VERIFY_TOKENS` 可覆盖默认值。

- 保留 CSA 和 KDA 主层、至少一层 MoE 以及一层纯 CSA MTP。`num_hidden_layers`、`kda_layers` 和 `full_attn_layers` 对应裁层后的实际布局。若 MTP 仍在原始权重层号，可用 `mtp_layer_id` 指定，框架也会从 safetensors 的 `.enorm.weight` 探测。
- 保留 96 头、每头 128 维和 Conv4。KDA 投影使用 BF16 或符合布局要求的 MXFP8。路由专家数须是 32 的倍数，576 个专家对应每卡 18 个。
- 检查网卡、算子库和 `MC_TENT_CONF`。默认使用原 PD 脚本的 `data0.172`。未配置 EP32 POD 路由时使用 MTE。不要从其他集群继承不匹配的 POD 拓扑。

**启动**　4P+4D 入口在全部机器上共用一份 `PD_NODE_IPS`，按 P0 至 P3、D0 至 D3 排列。默认取原先两个网段的前四台。以下命令在仓库根目录执行，示例地址和路径按部署环境替换。

```bash
export PD_NODE_IPS="172.27.9.101 172.27.9.102 172.27.9.103 172.27.9.104 172.27.2.101 172.27.2.102 172.27.2.103 172.27.2.104"
export MODEL_PATH=/mnt/share/fy/weights_moe-mxfp4
export QUANTIZATION=modelslim VERIFY_TOKENS=6 PER_RANK_BS=4

# 先检查各角色命令。NODE_RANK 在每一侧各自从 0 编到 3。
NODE_RANK=0 ./run_glm_mxfp4_4p4d_prefill.sh --dry-run
NODE_RANK=3 ./run_glm_mxfp4_4p4d_decode.sh --dry-run

# P0 至 P3 各执行一次，按 hostname -I 自动识别本侧节点编号。
./run_glm_mxfp4_4p4d_prefill.sh

# D0 至 D3 各执行一次。
./run_glm_mxfp4_4p4d_decode.sh

# 两侧服务就绪后，在一台可访问 P0 和 D0 的机器上启动一次。
./run_glm_mxfp4_4p4d.sh router

# 在 Router 所在机另开终端执行。
./run_glm_mxfp4_4p4d.sh smoke
```

Router 监听 8001，连接 P0、D0 的 8000 端口，通过 `/server_info` 发现角色。冒烟请求忽略 EOS 并请求 32 个输出 token。HTTP 失败、响应无法解析、`finish_reason` 为 `abort` 或 `meta_info.completion_tokens` 不等于 32 时，脚本以非零状态退出。裁层后的文本质量不作为功能判据。两侧日志查 `kda_direct_v1` 和 `lanes=8`，D 端查 `GLM KDA TP` 中的 `heads=12 width=6`、`CCE layers`、`KDA TP pool` 的槽数比例及图捕获结果。若需覆盖通用递推，将两侧的 `VERIFY_TOKENS` 同时改为 9 并重启。

各节点按实际安装位置设置 `SGLANG_GLM_CSA_SFA_DIR`、`SGLANG_GLM_CSA_SFA_{PREFILL,DECODE}_MXFP8_DIR`、`SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO`、`SGLANG_GLM_{MHC_IHC,IHC,MHC_FULL}_SO` 和 `SGL_MEGA_KDA_CCE_SO`。未设置时沿用原 PD 脚本的默认路径。DeepGEMM 自定义路由表需覆盖本侧 32 个 EP rank。

## 四轮复审

| 轮次 | 检查范围 | 复审后落实的改动 |
| --- | --- | --- |
| 1 | 拓扑、配置和权重 | 对齐 TP8 rank 顺序与量化 scale，验证完整源形状，约束 O 只求和一次，隔离纯 CSA 草稿 |
| 2 | 容量、PD 和请求退役 | 分离 C 与 8C，修正页预留、并发读取 Conv 和错误释放，处理迟到消息、重复分段、注册更新和首 token EOS |
| 3 | 图、ReplaySSM 和 NEXTN | 修正空卡、首轮图外执行、T=2、换行和跨页回滚，防止本地分配 u 清除其他 owner 的待提交计数，校验请求行、代次和前缀 |
| 4 | 默认路径和性能 | 将常驻权重计入容量，校验临时矩阵峰值，调整宽 T 的 dispatch 空间，过滤 EP 填充行，验证脚本参数与框架默认行为 |

## 首版本地验证

在 macOS、Python 3.12 和 CPU PyTorch 上执行。下列集合有重叠，不能相加。

| 检查 | 结果 |
| --- | --- |
| 本次新增单测 | 161 通过，含 28 个子测试 |
| 定向回归，包含新增单测、调度、PD、池、参数、图运行器和投机相关测试 | 356 通过，1 跳过，223 个子测试通过 |
| 8 个真实 Gloo 进程 | T=2、3、6、9、17 通过，覆盖不均匀分布、空 owner、AG/RS、接受提交、退役和换代 |
| 全部 disaggregation 单测与 NGRAM Mamba verify | 当前分支 541 通过、28 跳过、16 失败，原始基线 496 通过、28 跳过、18 失败。按测试 ID 比对，当前 16 项均在基线上失败 |
| 静态检查 | 66 个 Python 文件通过 py_compile 和 Ruff F、E9 检查，排除框架注解使用的 F722。三个启动脚本通过 bash -n，Rust bootstrap 通过 rustfmt，Git diff 通过空白检查 |
| Rust bootstrap | 用真实路由模块进行本地 HTTP 测试，T=17 注册成功，同组 T=6 和旧协议被拒绝，查询仍返回初始能力。完整服务依赖 Linux 专有接口，未在 macOS 编译通过 |

扩展回归的 16 项失败中，11 项依赖仅支持 Linux 的 HiCache native hash，2 项是 PP 混合 KV 测试，3 项是 NGRAM/Mamba 提交或回放测试。后两组在相同基线环境也失败。

```bash
export PYTHONPATH="$PWD/python:$PWD/test:${PYTHONPATH:-}"
u=test/registered/unit
python -m pytest -q "$u/kda_tp" "$u/disaggregation/test_kda_direct.py" \
    "$u/layers/attention/linear/test_glm_kda_tp.py" "$u/npu/test_glm_csa_round.py"
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=8 test/manual/test_glm_kda_collectives.py
SGLANG_HOST_IP=127.0.0.1 python -m pytest -q "$u/disaggregation" "$u/spec/test_ngram_mamba_verify_update.py"
```

## 2026-12-17 独立运行路径复审

复审基线为 `ba147b25da`。按启动、P 写入、D 首轮验证、连续回放、异常和退役的顺序检查。以下结果均来自本机 CPU，测试集合有重叠。

### 图回放与 NEXTN

- NPU 分页器分配第 1 至 N 页。原来的填充写会覆盖最后一页的有效压缩块。现在将填充写导向保留位置，检查真实页号、页内偏移和窗口上界。测试覆盖最后一个 token、跨页、空 owner 及换行。
- 草稿提议和 teacher 补写使用独立的图输入视图，保留 owner 的请求行、接受长度和 CSA 元数据。拒绝形状不匹配的隐藏状态与桶，清空填充尾部。TP8 图回放跳过未使用的 FIA 主机长度更新。
- 设备端固定地址记录描述符、槽位、窗口和提交错误。重叠调度随结果异步取回标志，输出 token 前检查。错误保持到 worker 退出，避免后续图覆盖证据。非重叠路径在本轮 forward 结束检查。
- 单链跳过冗余排序、行复制和前缀掩码。复用 `build_chain_tree` 与 `QLEN_ONLY`。B=16、T=6、前缀 262144 时，原掩码需 25,166,400 字节，当前批次写 576 字节，预分配上限由本地请求表容量决定。CPU 测试验证分派、形状和地址，Ascend Triton 内核留待上机。

### KDA ReplaySSM 与权重

- 修正通用递推提前将 Conv4 权重量化到 BF16 的误差，按参考实现对齐四项求和、Q/K 归一化和缩放顺序。检查完整投影、卷积与 scale 的源形状，以及实际层数和缓存步长。
- 按 slot、头和时间从连续存储读取前 T 项，同一轮各层共享索引。T=3、环长 16、8 个物理行、每片 12 头、头维 128 时，四个环的 gather 输出从 1,579,008 字节降到 296,064 字节。CPU 跟踪同时存活的 FP32 状态矩阵从 5 份降到 3 份。容量规划仍保留 5 份，Ascend 图池的实际峰值需单独测量。
- T 取 2、3、4、5、6、7、8、9、17，每个宽度连续验证 3 轮。对照仓库 MegaKDA 的逐 token 参考快照，BF16 输出、FP32 持久状态、Conv4 历史和 K/V 环记录逐位相同。原生 CCE 路径的本地测试检查到算子调用边界。

### PD 直写与退役

- P 和 D 复用页号回读事件传递状态槽号。P 默认共享一个至少可启动 8 路写入的线程池，保留显式线程数配置。用真实队列、管理器和模拟 Transfer Engine 的八方栅栏验证并发。
- 重新注册撤销尚未启动的传输，旧会话和跨组注册不能覆盖当前目录。重复 room、迟到回执、健康检查和取消分别处理。发送方清理后仍保留未排空写入的归属。PENDING 等待终态，超时或写入结果不确定时隔离，禁止提前复用。

### 本轮验证

| 检查 | 结果 |
| --- | --- |
| TP8、CSA、KDA 和直写专项 | 199 通过，42 个子测试通过，11 个测试入口可被 CI 收集 |
| 调度、池、投机、图、PD 和配置定向回归 | 399 通过，237 个子测试通过，1 项 CUDA 同步检测跳过 |
| 线性注意力、KDA 算子和 CSA 补充回归 | 126 通过，1 跳过 |
| 8 进程 Gloo | T=2、3、6、9、17，覆盖空 owner、AG/RS、接受提交、退役和同槽换代 |
| 脚本参数解析 | 本地模型配置和模拟 NPU 设备信息下，P、D 各 9 组 T 均通过 `resolve_once` 和 `check_server_args`，最大 T=257 |
| 全部 disaggregation 与 NGRAM/Mamba verify | 554 通过、28 跳过、16 失败。隔离检出的复审基线为 541 通过、28 跳过、16 失败，失败 ID 完全相同 |
| 静态检查 | 33 个 Python 文件通过编译和 Ruff F、E9 检查，排除 F722。三个启动脚本、Rust bootstrap 格式、本地路由测试和 Git 空白检查通过 |

## Ascend 集群验收清单

以下检查需要目标机器、权重和对应运行库，本地未执行。

- [ ] 单机先运行 `torchrun --standalone --nproc-per-node=8 test/manual/test_glm_kda_collectives.py --device npu`。检查 HCCL 集合通信与图回放在有请求、全空、重新有请求之间切换，确认所有 rank 退役并复用槽位。
- [ ] 用相同权重和固定输入，比较原 DP64、TP8 eager 与 TP8 Graph 的逐层输出、接受长度、最终 token 和分片拼接后的状态。覆盖 T=2、3、4、6、8、9、17，P=255、256、257，短接受、全接受和同桶换行。验证单链 Triton、NPU 验证、SFA 与 CCE 算子的实际宽度范围。
- [ ] 两套 64 卡实例做真实 Mooncake 直写。逐层比对 8 个目的槽、主草稿 CSA 页和环，检查没有 D 端整头暂存。注入单路延迟、失败、取消、进程重启和 room 复用，核对端到端可见性和失败隔离。
- [ ] 关闭假路由，测均匀和偏斜流量的 TTFT、TPOT、P99、吞吐、峰值 HBM、图命中率、AG/RS 和传输耗时。分别记录原路径、CCE 快路径和通用递推，评估全局补齐、退役栅栏及宽 T 的成本。## 2026-12-21 MegaKDA-CCE v6.6-RC13-S4D 落树与 Mode B 对接（分支 `feat/glm5x-finally-kda-tp-fusion` → `glm5.x-finally`）

基线 `glm5.x-finally@4ecadc3591`。树内 vendor 的 MegaKDA 算子（`ops/mega-kda/`，#30 引入）停在 **v6.5-RC4**：没有 `seq_gather_*` / `tp_*` 尾部，也没有 `kda_tp_*` op；而 #36 的 Mode B（`megakda_tp.py`）已经直接通过 `torch.ops.cce.kda_tp_*` / `mega_recurrent_kda(tp_*)` 驱动 v6.6 算子。本 MR（单提交）把 vendor 源更新到 **v6.6-RC13-S4D**（`d8a736e9`，integration candidate，`libmega_kda_cce.so` SHA256 `47d6dd3b…a35a4`），并补齐 RC11 起要求、RC13-S4D 沿用的 SGLang 侧跨 rank 守卫。两部分：

### 1. `ops/mega-kda`：vendor 树 v6.5-RC4 → v6.6-RC13-S4D

沿用 #30 的取舍（不含预编译 `.so`、dashboard、根目录 `tests/`/`examples` 副本、benchmark 数据文件；只收 `.py`）。53 个文件全部与发布包逐字节一致。

| 区域 | v6.5-RC4 → v6.6-RC13-S4D 的内容 |
| --- | --- |
| `torch_adapter.cpp` | `mx_quant_scale_alg` 之后新增可选尾部：`seq_gather_src/dst`、`seq_pad_mask`、`seq_out_zero_mask`、`out`（RC5）；`tp_peer_sym_ptrs`、`tp_rank`、`tp_world_size`、`tp_epoch`（v6.6 RC2）供单核 KDA-TP。新 op：`kda_tp_{alloc_sym,write_sym_header,free_sym,enable_peer_access,can_access_peer,ipc_export_key,ipc_set_import_pids,ipc_import_key,ipc_close}`，RC11 起再加 `kda_tp_get_effective_cores` / `kda_tp_query_dispatch_signature`；RC13-S4D 在 dispatch 里接入 `n12_tp_gen` 专用 TU（`S=4@B128`、`S=8@B64/B128` TP 快路径） |
| 内核头 | `mega_kda_kernel.h`、`mega_kda_vec.h`、`cubeh0/cube/sync/hw_guards/params`：RC5–RC11（KDA-TP、ReplaySSM、RC9 BF16 输入核内局部 MXFP8 量化 `tp_g2_quant_bf16_local_pp`、RC11 Tier-1 栈）+ RC12/RC13-S4D "KDA-TP 5×3 泛化"（`CCE_MEGA_KDA_TP_GEN` 独立 32-TU 布局、M1 B128-S4 `tp_g2_direct`、M2a 内联 BF16 Replay `acc<=8`、M2b B64/B128-S8 CubeH0）；`MAX_S` 保持 16 |
| Python | `mega_kda_cce.py` 新增 `KdaTpCommContext` / `create_kda_tp_comm` / `mega_kda_tp`、8 rank `effective_cores` 同构校验、`check_dispatch_consensus`（RC11 → RC13-S4D 无变化）；`mega_recurrent_kda.py` 跟随 schema |
| 测试 / 示例 / 文档 | 新增 `verify_kda_tp_fusion.py`、`verify_v66_rc2_8card.py`、`fast7.py`、`golden_t013.py`、`example_kda_tp_v66_rc13_s4d.py`；RC5–RC13-S4D release notes、`SGLANG_REPLAYSSM_INTEGRATION.md`（与 RC11 相同）、接口 spec；包已不再携带 `bench_standard.py` 与 `V62_HARDWARE_BUGS_AND_LESSONS.md`，随之删除 |

RC11 → RC13-S4D 的增量：schema / op 集合 / 两个 Python wrapper / `SGLANG_REPLAYSSM_INTEGRATION.md` **完全相同**；变化在内核头（`kernel.h` 1678 行、`vec.h` 3872 行、`cube.h`/`hw_guards.h` 等）、`torch_adapter.cpp` 29 行（dispatch 快路径判定）、示例改名为 `rc13_s4d`、README/RELEASE_NOTES/MANIFEST。二进制仍从发布 drop 安装（`install_into_sglang.sh` / `SGL_MEGA_KDA_CCE_SO`），不入库；RC13-S4D 预编译包目标 **CANN 9.3.0-beta.1 + torch/torch_npu 2.13**。

### 2. SGLang 侧：Mode B 对 RC13-S4D（叠在 #36 之上）

canonical 调用面与 #36 一致：Rank 序 `slots / history / pending`（空洞 `-1`、`pad_slot_id=-1`）、`query_start_loc=None`、`seq_len=T`、`comm=`；RC9 起 kernel 在 AllGather 之前用全部 64 AIV 把本卡 BF16 就地量化成 MXFP8，RC11+ 把"BF16 进核、`hidden_states_scale=None`"定为 SGLang 生产主路径，因此 #36 的 BF16 输入无需改动，也不做主机侧 pre-quant。补的是：

- `_KdaTpComm` 在 arena 分配阶段读取本卡 `kda_tp_get_effective_cores`，随 `(device, pid)` 聚合，各 rank 有效 AI Core 配额不一致时在导出任何 IPC key 之前抛错（镜像 RC11+ `KdaTpCommContext.__init__`）。
- 新增 `_KdaTpComm.check_dispatch_consensus(b_local, seq_len, num_heads, weight_nd, has_replayssm, rec_state_is_bf16)`：调 `kda_tp_query_dispatch_signature`（Mode B 标志：`has_seq_gather=False, is_mxfp8=True, gate_rank=128`），在 KDA CPU group 上比对 10 元 dispatch 签名，分歧直接抛错并打印各 rank 字段，替代设备侧 HCCS 信号死等。
- `AscendKDAAttnBackend.check_kda_tp_dispatch(bucket)` 用首个 KDA 层真实权重格式（ND/NZ）与真实状态池 dtype 填标志；`DecodeCudaGraphRunner._capture_one_stream` 捕获每个 bucket 前调用一次——捕获循环各 rank 顺序相同，集合安全；非 fused bucket、draft worker、路径关闭时为空操作。RC13-S4D 新增的 `S=4/S=8` dispatch 快路径自动落在这一检查里。
- `run_megakda_tp` 改为 canonical 的 `out=`：`KdaTPBatch.out_local` 为 bucket 私有 buffer，首次启动分配后所有层、所有回放复用，并校验 `Tensor(g!)` 返回同一性。
- `_preflight` 要求 RC11 起的两个 op 存在（更早的 `.so` 在任何 rank 分配 IPC 内存前被拒绝），打印加载的 `.so` 路径与 SHA256（匹配 RC13-S4D 时标注）；并按 MANIFEST 的 `s8_calling_contract` 增加 **T=8 时 ReplaySSM ring 长度必须为 8 或 16** 的检查（默认 `--linear-replayssm-cache-len 16` 满足；`conv_state.size(1) == T+2` 已由 `prepare_kda_tp_modules` 保证）。

### 验证

**算子设备侧**。RC13-S4D 是 integration candidate（`status: integration_candidate_full_regression_pending`），包内给出的数据：

| 项 | 结果 |
| --- | --- |
| S=8 TP8 专用路径独立 FP32 参考 | **144/144** |
| DET-20x 确定性 | **2/2** |
| 冷缓存 ABBA vs S4B | **20/20 全胜** |
| 完整 release 回归 | 包内标注 pending |

RC13-S4D 声明继承 RC5–RC11 Pure Tier-1 栈与修复、对 RC2–RC11 **0 ABI 破坏**；所继承的 RC11 基线在包内有完整 Gate 数据（Gate-1 30/30 TU 0 spill；Gate-2A 160/160 + 96/96 bit-exact；Gate-2B `verify_tp8_fp32.py` 36/36，`holes=0.0`、`det=0.0e+00`；Gate-2C 12/12 `0.0e+00`；Gate-3 10/10 ABBA），覆盖的正是这条调用面（Rank 序 `-1` 空洞、`pad_slot_id=-1`、`query_start_loc=None`、`seq_len=T`、`out=`、`comm=`、BF16 输入）。

**SGLang 侧接线**（桩 torch）：配额不一致时在导出 key 前中止并释放 arena、同构时记录 `effective_cores`；dispatch 签名一致通过、某 rank 分歧时抛错并带字段；`run_megakda_tp` 传 `out=`、跨层复用同一 buffer、算子不返回该 buffer 时拒绝；`_preflight` 对缺 op 的库报错。vendor 树 27 个 Python 文件语法解析通过，53 个文件与包逐字节一致。

### 部署确认

- [ ] 日志出现 `MegaKDA Mode B library … sha256=47d6dd3b… (matches v6.6-RC13-S4D)` 与 `MegaKDA Mode B ranks=… T=… effective_cores=N`。
- [ ] 捕获阶段无 `dispatch signature mismatch`（各 rank 流核数 / `MEGAKDA_*` 已对齐时不会触发）。
- [ ] T=8（MTP7）时 `--linear-replayssm-cache-len` 为 8 或 16。
