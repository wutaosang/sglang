# MegaKDA CCE v5 全代码库深度审计、真机探针复盘与 v5.1 闭环报告

- **编写日期**：2026-12-10
- **审计方法论**：参照 `docs/flash_kda_v19_postmortem_and_audit.md` 的 **5 大错误类别 + 8 项生产准入门禁**
- **审计基线**：MegaKDA-CCE `v5`（`4ee4f13`，发布包 `sgl-kernel-npu-mega-kda-v5-ascend950-20261210.tar.gz`）
- **闭环修复版本**：MegaKDA-CCE **`v5.1`**（发布包 `sgl-kernel-npu-mega-kda-v5.1-ascend950-20261210.tar.gz`；**三轮审计 `MKDA-1` ~ `MKDA-20` 全部 20 项问题与 2 项内核微优化已在三套 Ascend 950 环境全量闭环验证通过且 100% 绑定自动化看护用例**）
- **验证硬件**：Huawei Ascend 950DT（`dav-3510` / ARCH35，28 AIC / 56 AIV，NPU 7 真机实测）
- **审计范围**：
  - 核函数与头文件：`csrc/{mega_kda_params.h, mega_kda_memory.h, mega_kda_sync.h, mega_kda_cube.h, mega_kda_vec.h, mega_kda_kernel.h, mega_kda_inst_*.asc}`、`sgl_kernel_npu/csrc/cce/mega_kda/op_kernel/mega_kda_fwd.cce`
  - Host 分发与 PyTorch 适配：`op_host/mega_kda_dispatch.cpp`、`torch_adapter.cpp`、`csrc/mega_kda_torch.cpp`
  - Python 封装与脚本：`mega_recurrent_kda.py`、`mega_kda_cce.py`、`python/mega_kda_cce/__init__.py`、`verify_dropin.py`、`install_into_sglang.sh`

---

## 执行摘要

1. **按 5 大错误类别逐行三轮深挖 + Ascend 950DT NPU 7 定向硬件探针**：针对 MegaKDA `v5` 全代码库（全部核函数、Host 分发、两套 C++ 适配层、Python 封装及安装/构建脚本）开展 Round-1 / Round-2 / Round-3 三轮逐行审计并运行定向硬件探针，**累计确认并闭环 20 项问题（`MKDA-1` ~ `MKDA-20`，含 6 项 P0、11 项 P1、3 项 P2）**，额外落地 **2 项位精确内核微优化**，同时**实机排除了 12 项高疑点**（`DUAL_DST_SPLIT_M` 非 32 对齐切分、`same_m_pad=false` 尾块 Dual-M、奇数 `group_m_tiles ∈ {3, 5}`、奇数 head-panel `heads_w0=11`、`N=1` Bal28 `nt=16`、`S=1 B=65` 奇序列回退与多 item `EarlyPrefetch`、`L=64 acc=64` 满 8 块重放边界、低核配额 `1..13`、30 轮多 item 同核管道竞态、`trk_step == acc - 1` 同槽双发 `MTE3` 竞态、8 临时流显存零泄漏、NPUGraph 原地修改标量 D-Cache 一致性与 Destroy→Eager 无 UAF）。
2. **全部 20 项问题（`MKDA-1` ~ `MKDA-20`）与 2 项微优化已于 `v5.1` 全量闭环并 100% 用例看护**：
   - 全部 **3 套 CANN 环境（`cann9.2.0` / `cann9.3.0` / `cann9.3.0-torch2.10`）× 4 变体 = 12 个 `.o` 对象** SASS 审计 **`TOTAL_S95_SPILLS = 0`**，5 个 SIMD VF 保持 `Stack = 0 B`。
   - 生产场景与防复发门禁套件 [test_mega_kda_scenarios.py](../tests/test_mega_kda_scenarios.py)（**6 大门禁，含 48 项负向 Fuzzing**）与 **18 项** [verify_dropin.py](../sgl_kernel_npu/scripts/verify_dropin.py) 在全部 3 套环境 Ascend 950DT NPU 7 上均达成 **100% PASS**（`cann9.2.0` 另完成 `install_into_sglang.sh --cann auto` 安装 `--installed` 18/18 PASS 与 `--uninstall` 干净还原）。

---

## 第一部分：按 5 大错误类别的深度排查与实机探针结果

### 类别 1：Host 尺寸校验 / 片上缓冲规划 vs Device 索引假设不一致

| 编号 / 排查项 | 级别 | 代码位置 | 根因与测试逃逸原因 | NPU 7 探针复现 vs `v5.1` 修复实测 |
| :--- | :---: | :--- | :--- | :--- |
| **`MKDA-1`**：`32 < N <= 64` 时 L1 `W_beta` 缓冲溢出，致 620× 静默精度劣化 | **P0** | `mega_kda_memory.h:129-141`, `torch_adapter.cpp:193` | `torch_adapter.cpp` 放行 `N <= 64`，但 `CubeMem::AUX_WB_L1_OFF_0 = 256 KB`、`AUX_WB_L1_OFF_1 = 272 KB` 每槽仅 **16 KB**（仅够 `N_pad <= 32`）。当 `N ∈ (32, 64]` 时，单块 `W_beta`（24/32 KB）直接踩踏 `wb_l1[1]` 与 `fa_res_l1`。<br>*逃逸原因*：此前仅测 Kimi-K3 TP16/8/4 的 `N ∈ {6, 12, 24}`，完全跳过了 `(32, 64]` 区间（与 FlashKDA Bug 3 同源）。 | **复现（Probe 1b）**：高幅值下 `N=32` `rec=2.09e-4`，进入 `N=33/48/64` 后误差暴涨 **500×–620×**（`N=33 rec=1.296e-1`, `N=64 out=2.257e-1, rec=1.070e-1`）。<br>**`v5.1` 修复**：利用 L1 顶部空余 64 KB 将 `W_beta_l1[2]` 扩为 `2×32 KB`（总 L1 `480 KB <= 512 KB`）。实测 `N=33/48/64`（ND & NZ）回落至 **`2.52e-4 ~ 3.17e-4`**（与 `N=32` 一致）。 |
| **`MKDA-2`**：Bal28 Dual-M 在 `m_pairs > qkv_budget` 时 `cpm == 0`，整段 QKV 被跳过 | **P0** | `mega_kda_kernel.h:103-108` | `aic_run_qkv_and_aux_to_gm_group` 未检查 `cpm >= 1u`（对比 `aic_run_z_group:322` 已做检查）。当 `MEGAKDA_MAX_GROUP_ROWS=1280` 且流核配额 `num_cores=4`、`m_tiles=10`（`m_pairs=5`）时，`cpm = 4/5 = 0`，`used_qkv_cores = 0`，所有核跳过 QKV 直接 `return`。 | **复现（Probe 3b）**：`conv` 误差暴涨 300× 至 **`3.564e-2`**，`out` 暴涨 80× 至 **`2.961e-4`**。<br>**`v5.1` 修复**：在 Bal28 快路径入口增加 `(p.num_cores >= (m_tiles >> 1u))`，保证 `cpm >= 1u` 恒成立，否则回退标准 Single-M 路径。实测恢复至 **`out=3.81e-6, conv=6.10e-5, rec=8.76e-7`**。 |
| **`MKDA-3`**：Legacy Snapshot-All 忽略 `pad_slot_id` 导致写坏 `rec_state[0]`、负槽位 `-1` 发生 HBM 下溢，且 `acc / conv_acc` 未截断 | **P0** | `mega_kda_vec.h:225, 390, 920-934, 1100-1108` | Legacy `aiv_run_recurrent_range` 未校验 `slot >= 0 && slot > p.pad_slot_id`：传 `pad_slot_id=0` 且含 `ssm_idx=0` 时直接写坏 `rec_state[0]`；传 `pad_slot_id=-1` 且含 `-1` 时，`uint64_t(-1) * N * 16384` 回绕到 `rec_state_gm` 之前静默破坏相邻分配器内存！另 `acc > S` 与 `conv_acc > L_conv - 2` 缺边界截断。 | **复现（Probe 5a/5c）**：`pad=0` 时 `conv_state[0]` 正常为 `0`，但 **`rec_state[0]` 被篡改 `3.25e+00`**；`pad=-1` 发生静默负偏移访存。<br>**`v5.1` 修复**：全路径引入 `is_valid_slot(slot, pad_slot_id)`（要求 `slot >= 0 && slot > pad_slot_id`）及 `clamp_conv_hist_off` / `init_t < S` 截断；Legacy 无效槽零输出、跳过读写。实测前置 canary 块 + `rec_state[0]` 在 `pad_id ∈ {0,-1,-2}` 30 轮压测下全部 **`0.000e+00`**。 |
| `DUAL_DST_SPLIT_M` 非 32 倍数 `m_valid` 与 `S=1..16` 全扫 | 已排除 | `mega_kda_kernel.h:453-471, 515-520` | 验证 `B=6,S=8 (m_valid=48)`、`B=8,S=5 (40)`、`B=16,S=12 (120/72)`、`B=12,S=3 (36)`、`B=6,S=7 (42)` 等半切分非 16 倍数是否错位。 | **实机排除（Probe 2 & Gate 2b）**：全部 19 组 `S=1..16`（含奇偶 `B` 与非 32 对齐 `m_valid`）对比 CPU Golden 均 **`out <= 3.8e-6, rec <= 7.8e-7`**。 |
| `Dual-M` 尾块 `same_m_pad == false` + 低核配额 `1..13` + `H=128..8192` | 已排除 | `mega_kda_cube.h:315-361`, `mega_kda_kernel.h:719` | 验证 `B=49 (N=12)` / `B=97 (N=6)` / `B=33 (N=24)` 触发 `m0_pad=128 != m1_pad=16`、低流配额 `1,2,3,4,7,13` 与 `H ∈ [128..8192]`。 | **实机排除（Probe 3a & Probe 4a & Gate 2c/2d）**：全部 19 组 ND/NZ、ext0/ext1 对比 CPU Golden 均 **`<= 7.6e-6`**。 |

### 类别 2：片上 UB / L1 缓冲复用、多管道同步与硬件缓存一致性

| 排查项 | 状态 | 代码位置 | Ascend 950DT NPU 7 实测结论 |
| :--- | :---: | :--- | :--- |
| 多 item 同核 ReplaySSM 管道竞态压测（`B=128, S=12, N=12, L=16`，~27 items/AIV） | **已排除（安全）** | `mega_kda_vec.h:1285-1713` | 交错 `active / pad=-1 / acc={0,1,2,4,8,9,11,12} / track={0,2,7,10,-1}` 连续 **30 轮**，相对 Legacy Snapshot-All 误差 **`0.000e+00`**，30 轮漂移 **`0.000e+00`**。 |
| 多层 5D `commit_kda_replayssm` 管道竞态压测（8 层 × 128 req × 12 heads）+ 69 层全深度 | **已排除（安全）** | `mega_kda_vec.h:1721-1924` | 连续 **30 轮** 相对融合路径误差 **`0.000e+00`**，跨层一致性 **`0.000e+00`**；69 层 Kimi-K3 全深度测试非目标槽位篡改 **`0.000e+00`**。 |
| NPUGraph 原地修改全部标量读入缓冲（`idx, acc, A_log, dt_bias`）的 D-Cache 一致性 | **已排除（安全）** | `mega_kda_kernel.h:1050, 1200` | `gm_dcache_invalidate()` 生效；捕获后原地翻转索引（含把 row 0 改为 `-1`）、改 `acc` / `A_log` / `dt_bias` 重放，对比 Eager **`out=0.000e+00, rec=0.000e+00, conv=0.000e+00`**（5D Commit 同理 **`0.000e+00`**）。 |

### 类别 3 & 4：SGLang 真实契约、跨设备/连续性校验与异常输入 Fuzzing

| 编号 | 级别 | 代码位置 | 根因与实机复现 | `v5.1` 闭环修复与验证 |
| :--- | :---: | :--- | :--- | :--- |
| **`MKDA-4`** | **P0** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | ① `mega_recurrent_kda` 漏检 15 个输入张量同 NPU 设备（Probe 7 传 CPU `A_log` 直接触发 **`device error type 3` 硬件 Fault**！）；② `commit_kda_replayssm` 漏检 6+ 张量设备且**未校验 `replayssm_{rawv,rawk,g,beta}` 内层 `[N,L,128]`/`[N,L]` 连续性**（Probe 7 传入转置非连续 `rawv` 被静默放行并算错！）。 | 两处 C++ 入口补全全张量 `check_same_npu`、`commit_kda_replayssm` 补全 4 缓存张量内层 stride 严格校验、`!requires_grad()`、`N > 0` 与非空池检查。Gate 5 全部 **23 项**负向 Fuzzing 用例均在 Host 端清晰抛 `RuntimeError`（0 设备 Fault）。 |
| **`MKDA-5`** | **P1** | `torch_adapter.cpp:189,224`, `mega_kda_torch.cpp:130,170` | 硬编码 `A_log.dim() == 1` 与 `dt_bias.dim() == 2`；而 SGLang Kimi-K3 / Kimi-Linear 模型层 `A_log` 为 4D `[1,1,N,1]`、`dt_bias` 为 1D `[N*128]` 或 4D `[1,1,N,128]`（与 FlashKDA Bug 4 & `NEW-2` 完全同源）。Probe 4b 3/3 必崩。 | 放宽为 `dim() >= 1 && is_contiguous()` 按 `numel()` 校验（`A_log.numel() == N`、`dt_bias.numel() == N * 128`），零开销、NPUGraph 安全。Gate 4 全部 **`<= 3.05e-5`** PASS。 |
| **`MKDA-6`** | **P1** | `torch_adapter.cpp:110,185,495`, `mega_kda_torch.cpp:126` | `B == 0` 抛异常而非优雅返回 `[0, S, H]`（与 `commit_kda_replayssm` 及 FlashKDA `NEW-4` 不一致）；`mega_recurrent_kda_meta` / `commit_kda_replayssm_meta` 校验过松。 | 完成全部契约校验后对 `B == 0` 直接返回 `[0, S, H]` 空 BF16 张量且不改状态；收紧 Meta kernel 维度校验。Gate 5 `B=0`（Legacy + ReplaySSM + Commit）与 `FakeTensorMode` 全过。 |
| **`MKDA-8`** | **P2** | `mega_recurrent_kda.py`, `mega_kda_cce.py`, `__init__.py` | Python 封装未对 `int64` 索引张量做零开销自动转换（生产 `int32` 热路径零开销、无分配，兼容 Eager 脚本传默认 `torch.long` 索引）。 | 新增 `_as_i32(t)`（仅在 `t.dtype == torch.int64` 时转 `int32`，`int32` 直接透传、NPUGraph 安全）。Gate 4 `int64` 实测 PASS。 |

### 类别 5：运行时生命周期、粘滞 ACL 错误、多流与 SASS 门禁

| 编号 / 排查项 | 级别 | 代码位置 | 根因 / 验证结论 |
| :--- | :---: | :--- | :--- |
| **`MKDA-7`**：粘滞线程级 ACL 错与核启动错误漏检 | **P1** | `mega_kda_fwd.cce:35-49`, `mega_kda_inst_*.asc` | 原启动函数发射 `<<<...>>>` 后直接硬编码 `return ACL_SUCCESS`，既不清理前序 `ACL_RT_THREAD_LEVEL` 残留错也不检查发射返回错。`v5.1` 在启动前后配对调用 `aclrtGetLastError(aclrtLastErrLevel::ACL_RT_THREAD_LEVEL)`（同 FlashKDA `v19.2` `NEW-6`）。Gate 6 故意触发 `aclnnNpuFormatCast` 错误捕获后紧接调用 MegaKDA & Commit 全部 PASS。 |
| 8 临时流显存零泄漏 & 多 `bs` 共享池 NPUGraph & Destroy→Eager | **已排除（安全）** | `torch_adapter.cpp:391-422` | 8 临时 `torch.npu.Stream()` 循环建删 `delta_HBM = 0.0000 MB`（无 `WsCacheGuard` 泄漏隐患）；共享 `graph_pool_handle()` 捕获 `bs=8/16/32/64` 逆序+顺序重放 **`0.000e+00`**；图销毁后同流 Eager **`0.000e+00`** 无 UAF。 |

### Round-2 横向复查发现（`MKDA-9` ~ `MKDA-14`）与 2 项内核微优化

在 `MKDA-1` ~ `MKDA-8` 闭环后，对 C++ 适配层（`torch_adapter.cpp` / `mega_kda_torch.cpp`）、核函数多组/重放管线（`mega_kda_memory.h` / `mega_kda_kernel.h` / `mega_kda_vec.h`）与安装脚本（`install_into_sglang.sh`）开展第二轮同类缺陷横向排查，再闭环 **6 项边界隐患（`MKDA-9` ~ `MKDA-14`）** 与 **2 项零溢出位精确微优化**：

| 编号 / 优化项 | 级别 | 代码位置 | 根因 / 风险 | `v5.1` 闭环修复与 NPU 7 实测 |
| :--- | :---: | :--- | :--- | :--- |
| **`MKDA-9`**：`FRACTAL_NZ` 激活/门控/状态张量绕过 `is_contiguous()` 静默算错 | **P0** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | `torch_npu` 下私有格式（`FRACTAL_NZ` / `FRACTAL_NZ_C0_16`）张量的 `is_contiguous()` 仍返回 `true`，若调用方误将 NZ 格式传给 `hidden_states / output_gate / conv_state / recurrent_state / replayssm_* / checkpoint_state`，核函数会按线性 ND 读取产生静默垃圾。 | 新增 `check_nd_format()` 严格校验全部非投影权重张量为标准 ND 存储格式。Gate 5 & `verify_dropin.py` 实测注入 `FRACTAL_NZ` `hidden_states / output_gate / conv_state` 与 `FRACTAL_NZ_C0_16` `replayssm_beta` 全部在 Host 端清晰拦截。 |
| **`MKDA-10`**：转置 `output_gate` `[P, B*S]` 与 Legacy 孤立 ReplaySSM 索引静默错位 | **P1** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | 原 `output_gate` 仅校验 `numel() == B*S*P`，会放行转置 `[P, B*S]`；Legacy 模式下（`replayssm_rawv=None`）误传 `replayssm_{ring,track,steps}` 亦未报错而被静默忽略。 | 限定 `output_gate` 形状仅允许 `[B,S,P]`、`[B*S,P]` 或 `[B,S,N,128]`；Legacy 模式下检测到孤立 ReplaySSM 辅助索引立即抛 `RuntimeError`。Gate 5 实测拦截 PASS。 |
| **`MKDA-11`**：`commit_kda_replayssm` 缺少 `R_state > 0`、`R_ring > 0` 与 4 缓存 `R_ring` 一致性校验 | **P0** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | `B > 0 && num_layers > 0` 时若传入 `R_state == 0` 或 `R_ring == 0` 会向设备传空指针；若 4 个 `replayssm_*` 缓存槽数不等会静默越界读。 | 补全 `R_state > 0`、`R_ring > 0` 及 4 缓存 `R_ring` 严格一致校验。Gate 5 & `verify_dropin.py` 实测 `commit_R0_state / commit_R0_ring / commit_R_ring_mismatch` 全部拦截 PASS。 |
| **`MKDA-12`**：`commit_kda_replayssm` 未检查外层 stride 32B 对齐与 `checkpoint_state` `expand()` 重叠写竞态 | **P1** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | 对 4D/5D `as_strided` 或 `expand()` 广播张量（`stride == 0`），原逻辑未拦截导致多 AIV 并发写同一槽发生数据竞态，或未满足 32B DMA 对齐触发硬件错。 | 强制外层 stride 满足 32B 对齐（FP32 `% 8 == 0`、BF16 `% 16 == 0`）且可写 `checkpoint_state` 满足 `st_slot_stride >= N*16384`、`st_layer_stride >= R_state*N*16384`。Gate 5 & `verify_dropin.py` 实测 `commit_expand_overlap / commit_unaligned_beta` 全部拦截 PASS。 |
| **`MKDA-13`**：`install_into_sglang.sh` 尾逗号多行 `__all__` 注入双逗号 `SyntaxError` 与 `--cann auto` 路径回退 | **P1** | `install_into_sglang.sh` | 当目标 `__init__.py` 存在多行尾逗号 `__all__ = [\n  "foo",\n]` 时，原正则会拼出 `,,` 语法错；另旧镜像若仅有 `/usr/local/Ascend/ascend-toolkit/latest` 时 `--cann auto` 探测不足。 | 修复尾逗号处理并在写盘前用 `ast.parse()` 自检语法；补全 `/usr/local/Ascend/ascend-toolkit/latest` 回退。单测覆盖 5 种 `__all__` 形式 + `sgl-can920-B050` 实机 `--cann auto` 安装/卸载全过。 |
| **`MKDA-14`**：`mega_kda_workspace_bytes` 边界未与核函数一致 | **P2** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | `B == 0` 应返回 `0`，且 `S > 16` / `N > 64` 未校验。 | 对齐为 `B == 0 -> 0`、`S ∈ [1, 16]`、`N ∈ [1, 64]`，Gate 5 负向用例验证 PASS。 |
| **微优化 1**：`ub.norm_gamma` 组外一次性加载 + `static_assert` UB 安全证明 | 优化 | `mega_kda_memory.h`, `mega_kda_kernel.h` | `G > 1` 时每组重复从 GM 加载 512 B `norm_gamma` 并等待 `PIPE_MTE2->PIPE_V` 屏障。 | 新增 `static_assert(sizeof(ConvUBPlan) <= offsetof(RecurrentUBPlan, norm_gamma))`（`82.5 KB <= 245.0 KB`）编译期保证 Conv 阶段不覆盖 `norm_gamma`，将加载与同步提到 `for (g = 0; g < G; ++g)` 外。3 套环境 `S95=0`、精度 `0.000e+00` 偏差。 |
| **微优化 2**：消除 `trk_step == acc - 1` 冗余 64 KB `MTE3→V` 停顿 & Legacy 空槽跳过 `a_log` 加载 | 优化 | `mega_kda_vec.h` | 当 Radix track 步恰好落在最后一步（`trk_step == prev_acc - 1`）时，原代码在 track 与最终 commit 之间对同一只读 `state_buf[rd_slot]` 插了多余的 `MTE3->V` 同步；Legacy 空槽多做 1 次 `a_log_gm[h_cur]` 标量读。 | 通过 `tracked_on_last` 连续下发两次只读 `MTE3` 写回仅同步一次；将 `a_log_gm[h_cur]` 移入有效槽分支。Gate 3 30 轮压测（含显式 `trk_step == acc - 1` 覆盖）`0.000e+00` bit-exact。 |

### Round-3 全文件逐行深挖闭环（`MKDA-15` ~ `MKDA-20`）

为确保全代码库无遗漏的同类边界漏洞，逐行复读全部头文件（`mega_kda_{params,memory,sync,cube,vec,kernel}.h`）、`mega_kda_inst_*.asc`、`mega_kda_{dispatch,stream}.cpp`、两套 C++ 适配层与 Python 封装，再闭环最后 **6 项边界隐患（`MKDA-15` ~ `MKDA-20`）** 并全部绑定自动化看护用例：

| 编号 | 级别 | 代码位置 | 根因 / 风险 | `v5.1` 闭环修复与 NPU 7 看护用例 |
| :--- | :---: | :--- | :--- | :--- |
| **`MKDA-15`**：奇偏移连续 ND 切片违背 32B DMA 地址对齐 | **P0** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | `buf[1:].view(...)` 满足 `is_contiguous()==true` 且 `is_nd_format()==true`，但 `data_ptr() % 32 != 0`，Ascend 950 DMA 指令会触发 `AICORE_ADDR_ALIGN_ERROR` 或低 5 位截断静默读写错位。 | 新增 `check_32b_aligned()` 覆盖全部 DMA 访存张量（激活、权重、门控、norm、dt_bias、conv/rec state、replayssm 4 缓存、checkpoint_state）。Gate 5 新增 5 项奇偏移切片用例 + `verify_dropin.py` Gate D 全部拦截 PASS。 |
| **`MKDA-16`**：5D `checkpoint_state` 带 slot padding 时的交错重叠漏检 & slot-major 合法布局误拒 | **P1** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | 原 `st_layer_stride >= R_state * head_block` 漏检 `st_slot_stride = 2*hb, st_layer_stride = 4*hb`（layer 0 slot 2 与 layer 1 slot 0 写冲突），且误拒合法的 slot-major `[R, L, N, 128, 128].transpose(0,1)`。 | 用 `__int128` 精确判定 `(st_layer_stride >= (R-1)*st_slot_stride + hb) || (st_slot_stride >= (L-1)*st_layer_stride + hb)`。Gate 5 `commit_5d_interleaved_ovlp` 拦截 PASS + Gate 3 Slot-Major 5D 正向 `0.000e+00` bit-exact PASS。 |
| **`MKDA-17`**：`requires_grad()` 守卫不全且未区分 `torch.no_grad()` | **P1** | `torch_adapter.cpp`, `mega_kda_torch.cpp` | 原仅检 `hidden_states`/`checkpoint_state`，非 `no_grad()` 下权重/状态/门控/replay 含 `requires_grad=True` 会静默丢梯度；而在 `torch.no_grad()` 下 `nn.Parameter` 权重本应合法放行。 | 新增 `check_no_grad_if_enabled()`（基于 `c10::GradMode::is_enabled()`）覆盖全部浮点输入与原地状态。Gate 5 6 项负向全拦 + Gate 4d `torch.no_grad()` 下 `requires_grad=True` 权重正向 PASS。 |
| **`MKDA-18`**：独立扩展 `mega_kda_inst_*.asc` 未回传启动错且 `mega_kda_torch.cpp` 缺多卡 `DeviceGuard` | **P1** | `mega_kda_inst_*.asc`, `mega_kda_kernel.h`, `mega_kda_torch.cpp` | 独立 `build.sh` 扩展启动器返回 `void` 漏检发射后 `aclrtGetLastError`，且缺少 `c10::DeviceGuard`。 | 全部 5 个启动器返回 `aclError` 并 `TORCH_CHECK(status == ACL_SUCCESS)`，两入口补全 `c10::DeviceGuard`。 |
| **`MKDA-19`**：`dev_id` 未归一化与 `MEGAKDA_NUM_AI_CORES` 超流配额死锁风险 | **P1** | `mega_kda_dispatch.cpp`, `mega_kda_stream.cpp` | `dev_id` 仅在子函数按值归一化；设置 `MEGAKDA_NUM_AI_CORES=28` 且流限核 `4` 时会超额发射触发全局屏障死锁。 | 抽取 `resolve_dev_id()` 统一归一化，`MEGAKDA_NUM_AI_CORES` 改为 `std::min(cores, env_v)`。Gate 2e `MKDA19_envcap`（`MEGAKDA_NUM_AI_CORES=28` + `stream_limit=4`）实测 0 死锁且 `out=4.77e-07` PASS。 |
| **`MKDA-20`**：`ring_slot` 与 `pad_slot_id/null_block_id` 阈值不一致、整型范围溢出与 Meta dtype 宽松 | **P2** | `mega_kda_vec.h`, `torch_adapter.cpp`, `mega_kda_torch.cpp`, `__init__.py` | `ring_slot` 仅检 `>= 0` 而非 `is_valid_slot`；`BN = p.B * p.N` 为 32 位；`pad_slot_id/null_block_id/B` 缺范围校验；Meta 放行错 dtype。 | `ring_slot` 统一 `is_valid_slot`、`BN` 升 `uint64_t`、加 `check_i32_range` 与 `B <= 2^24` 守卫、Meta 强制 BF16/FP32。Gate 4e `pad_slot_id=0` 护栏 `0.000e+00` + Gate 5 溢出/Meta dtype 全部拦截 PASS。 |

---

## 第二部分：防复发测试准入门禁与全覆盖矩阵（`test_mega_kda_scenarios.py` & `verify_dropin.py`）

独立生产场景套件 [test_mega_kda_scenarios.py](../tests/test_mega_kda_scenarios.py)（6 大门禁，**48 项负向 Fuzzing + 全边界正向覆盖**）与 **18 项** [verify_dropin.py](../sgl_kernel_npu/scripts/verify_dropin.py) 已对 `MKDA-1` ~ `MKDA-20` 及全部关键内核路径实现 100% 自动化看护：

1. **Gate 1（Cold-Stream & Zero-Leak）**：所有边界用例全新冷流首跑 + 8 临时流建删校验 `delta_HBM == 0.0000 MB`。
2. **Gate 2（No-Gap Sweep）**：`N ∈ {1..64}`（`N >= 32` 高幅值放大 `W_beta` 防 `MKDA-1`）、`S ∈ 1..16` + 非 32 对齐 `DUAL_DST_SPLIT_M` + `S=1 B=65` 奇序列回退、`H ∈ {128..8192}`、`same_m_pad=false` 尾块、`N=1/2` Bal28 (`nt=16/32`)、奇数 `heads_w0=11`（`k_start=1408`）、低核配额 `1..13`、奇数 `group_m_tiles ∈ {3, 5}`、`MEGAKDA_MAX_GROUP_ROWS=1280 + cores=4`（防 `MKDA-2`）及 `MEGAKDA_NUM_AI_CORES=28 + stream_limit=4`（防 `MKDA-19`）。
3. **Gate 3（Multi-Item Pipe Stress, Max-L & Pad Guard）**：30 轮 `B=128, S=12, N=12, L=16` 交错压测（含 `trk_step == acc - 1`）+ 30 轮 8 层 5D Commit + 69 层全深度 + Slot-Major 5D Commit（`MKDA-16`）+ **`L=64 acc=64`（8 块上限 + `trk=0/31/63`）& `S=1 B=65` ReplaySSM** + 30 轮 Legacy `pad_slot_id ∈ {0,-1,-2}` 前置 canary 防 `MKDA-3`。
4. **Gate 4（SGLang Contract）**：4D `A_log`、1D/4D `dt_bias`、2D `norm`、`int64` 索引、`lower_bound=0.0`、全 padding 批次、负 `acc/conv_acc` 与 `acc > L` 截断、`torch.no_grad()` 下 `nn.Parameter` 权重（`MKDA-17`）及 `pad_slot_id=0 / null_block_id=0` 护 `ring_slot=0`（`MKDA-20`）。
5. **Gate 5（Empty Batch, 48-Case Fuzzing & Meta）**：`B=0` + **48 项**异常/CPU/`FRACTAL_NZ`/奇偏移 32B 未对齐切片/转置 gate/孤立索引/`expand()` 重叠/5D 交错重叠/非对齐 stride/`R_ring` 不匹配/`requires_grad`/int32 溢出 Fuzzing + `FakeTensorMode` 正向与错 dtype 拦截。
6. **Gate 6（NPUGraph Lifecycle & Sticky ACL）**：前序 ACL 错自愈（`MKDA-7`）+ Capture→原地改标量→Replay→Destroy→同流 Eager + 多 `bs` 共享池 + 5D Commit NPUGraph。

---

## 第三部分：`v5.1` 三套 CANN 环境 SASS 审计与全量真机闭环记录（2026-12-10）

| 环境子目录 | CANN / PyTorch | `.so` 大小 | SHA-256（前 16 位） | SASS 审计 (`TOTAL_S95`) | `verify_dropin.py` | `test_mega_kda_scenarios.py` |
| :--- | :--- |---:| :--- | :--- | :---: | :---: |
| `cann9.2.0/` | CANN 9.2.0 (`B237`) / Torch `2.13.0` | `2,629,232 B` (`2.51 MB`) | `817c40209245cc0b` | **0**（CANN 9.3.0 交叉审计 `52,912 insns`） | **18/18**（独立 + `--cann auto` 安装 + `--uninstall`） | **6/6 Gates PASS**（48 Fuzz） |
| `cann9.3.0/` | CANN 9.3.0 (`beta.1 B008`) / Torch `2.13.0` | `2,633,952 B` (`2.51 MB`) | `901af5d5d839014d` | **0**（`ext0_nd=52,747`, `ext0_nz=56,339`, `ext1_nd=51,405`, `ext1_nz=53,921`） | **18/18 PASS** | **6/6 Gates PASS**（48 Fuzz） |
| `cann9.3.0-torch2.10/` | CANN 9.3.0 (`B060`) / Torch `2.10.0.post7` | `2,657,968 B` (`2.53 MB`) | `ebbe23c9111cf2a0` | **0**（`ext0_nd=52,751`, `ext0_nz=56,343`, `ext1_nd=51,407`, `ext1_nz=53,925`） | **18/18 PASS** | **6/6 Gates PASS**（48 Fuzz） |
