# SGLang CCE FlashKDA v19.5 发布包（Ascend 950 / CANN 9.2.0 & 9.3.0）

本发布包基于 `sgl-kernel-npu` `v19.5`（在 `v19.4` 基础上实现 **0-ULP 精度零损全线微架构流水重排** 与 **独立编译单元 Varlen/Fixed `T ≤ 4` Recurrent 快路径**，TP8 `H=12` 与 NO-TP `H=96` 双线全面正收益、零场景回退）打包，整合了 **3 套预编译二进制（`.so`）**、**即插即用 Python 适配文件（`.py`）** 以及 **完整源码与补丁**。

### `v19.5` 核心突破（在 `v19.4` 基础上全线再提速，0 精度损失、`.so` 体积反而更小）

1. **AIC/AIV 四级零气泡流水重排（Fused & Split 全路径 0-ULP 精确等价）**：
   - **`A_kk`-First 解耦 Gram + `AIC_AQK_UB_READY` 提前放行**：先发射 `A_kk` MMAD 与 FixPipe 并提前唤醒 AIV `inv16`，同时将 `Q_main/Q_bl` L1→L0A 搬运与 `A_kk` 矩阵乘重叠，并把 `PIPE_FIX→PIPE_M` 等待隐藏在 `A_qk` MMAD 之后。
   - **Fused WY Wave 2 零气泡流水**：先算 `-W` 并通过严格 1:1 `(M, N)` 的 `asc_unit_flag_mode::ENABLE_UPDATE` 将 `-W → L1` 流式回写与 `U_pre` MMAD 并行，随后 `S_T → L0B` 与 `-W → 空闲 L0A` 并行预加载，`V_new → L1` 与 `K_res^T → 空闲 L0A` 并行。
   - **`ΔS`-First Recurrence Wave 2 FixPipe 重叠**：Fused 与 Split Stage 2 均先流式回写 `ΔS → UB` 并提前发出 `AIC_DST_READY`，与 `O += A_qk @ V_new` MMAD 完全重叠；Split Stage 1 `ToGM` 同步引入 `ws_u_init_gm` / `ws_negw_gm` FixPipe 与 MMAD 重叠。
   - **`emit_h_pending` 细粒度屏障**：`OutputH=true` 仅在上一 chunk 真正写出 `output_h`/`track_state` 时等待 `ev3`，彻底消除 Scheme B（`track_state`）在 99% 普通 chunk 上的空等开销。
2. **独立 19th 编译单元 `flash_kda_recurrent.cce`（Fixed + Varlen `T ≤ 4` 统一快路径）**：
   - 将 `recurrent_kda_aiv_kernel<StateFP32>` 抽离为独立 4 KB `.o` 编译单元（从 6 份 Fixed `.o` 中去重），不仅消除 Split Stage 1 设备 ELF 对齐扰动并让 3 套 `.so` 体积缩小 `30~80 KB`，还将 `T ≤ 4` AIV-only FP32 Recurrent 快路径扩展至 **Varlen 模式**（完整支持 `OutputH` / `track_state` / `track_c == 0,1` / 空序列 / 分页池 / `-1` 槽位）。
3. **Ascend 950DT 28 核实测收益（vs `v19.4` & CANNBot 0.8.2）**：
   - **TP8（`H=12`）**：常用 Prefill（`512 ~ 16K`、`B4×4K`）与 4 组 Chunked Prefill 混批全部稳定提速 **`+3% ~ +6.3%`**；Varlen `T=1`（SGLang DP Dummy / Decode）提速 **`2.5× ~ 3.4×`**，Fixed `B=8, T=1` 提速 **`1.39× ~ 1.90×`**；`150K / 1M` 超长序列保持持平且领先 CANNBot **`5.32× / 6.09×`**。
   - **NO-TP（`H=96`）& 其他头数（`H=48/64/128`）**：全部 17/17 场景零回退、稳定提速 **`+3.1% ~ +5.2%`**（`H96_N1_T1_Dummy` 纯核 **`2.87×`**）；对 CANNBot 0.8.2 的 14/14 Scheme B 场景全部领先（NPUGraph **`1.04× ~ 1.97×`**，Eager **`2.33× ~ 39.05×`**，`150K/256K/1M` 达 **`29.8 / 50.5 / 189.4 ms`**，领先 **`1.91× ~ 2.06×`**，且 `1M` 下 CANNBot `+h` OOM）。
4. **57 对象全量 SASS 审计与多卡验证**：
   - 3 环境 × 19 编译单元：**`TOTAL_S95 = 0`**，`MAX_AIV = 15,652 B`（距 16 KB 红线余量 **`+732 B`**），`recurrent.o = 4,068 B`。
   - 3 套环境 `verify_dropin.py` **15/15 PASS** + 上游 `pytest -k cce` **28/28 PASS** + 4 卡 HCCL（`TASK_QUEUE_ENABLE=2` Eager & `TASK_QUEUE_ENABLE=1` NPUGraph）**100% PASS**。
5. **完整继承 `v19.1`–`v19.4` 全部修复与能力**：方案 A（`output_h=True`）、方案 B（`track_state + track_chunk_idx`）、2D Strided Beta DMA（`H > 32`）、单序列 Varlen Preemptive/Hybrid Tail、Bulk+LPT 调度器、跨卡 `DeviceGuard`、以及全部 12 项审计修复（`NEW-1` ~ `NEW-12`）。

---

## 目录结构

```text
sgl-kernel-npu-flash-kda-v19.5-ascend950/
├── README.md                              # 本说明文档
├── RELEASE_NOTES.md                       # 编译环境、57 对象 SASS 审计、TP8/NO-TP 全量实测对比
├── SHA256SUMS.txt                         # 全部二进制与脚本 SHA-256 校验和
├── install_into_sglang.sh                 # 一键安装/卸载到已有 sgl_kernel_npu（零改 SGLang 代码）
├── build_from_source.sh                   # 一键从自带源码重编 19 单元 libflash_kda_cce.so
├── cann9.2.0/                             # 官方 SGLang CANN 9.2.0（torch 2.13.0 + torch_npu 2.13.0, Py 3.12）
│   ├── libflash_kda_cce.so                # 独立 Torch Op 库（SONAME=libflash_kda_cce.so，无 RPATH）
│   ├── chunk_kda_fwd.py                   # sgl_kernel_npu/operators/attention/kda/chunk_kda_fwd.py 替换件
│   ├── flash_kda_cce.py                   # 零依赖独立 Python 封装（支持 chunk_kda_fwd 与 flash_kda_extend）
│   └── build_info.json                    # 工具链版本 + 19 单元 SASS 审计明细
├── cann9.3.0/                             # 官方 SGLang CANN 9.3.0（torch 2.13.0 + torch_npu 2.13.0, Py 3.12）
│   ├── libflash_kda_cce.so
│   ├── chunk_kda_fwd.py
│   ├── flash_kda_cce.py
│   └── build_info.json
├── cann9.3.0-torch2.10/                   # CANN 9.3.0 + torch 2.10.0 / torch_npu 2.10.0 兼容包（Py 3.12）
│   ├── libflash_kda_cce.so
│   ├── chunk_kda_fwd.py
│   ├── flash_kda_cce.py
│   └── build_info.json
├── source/                                # 完整 v19.5 源码 + git 补丁
│   ├── csrc/cce/flash_kda/                # 19 单元 CCE 核源码、host 分发器、torch_adapter.cpp、CMakeLists.txt
│   ├── python/sgl_kernel_npu/.../chunk_kda_fwd.py
│   ├── tests/python/operators/attention/kda/test_chunk_kda_fwd.py
│   ├── docs/api/{en,zh}/operators/attention/kda/chunk_kda_fwd.md
│   └── sgl-kernel-npu-1d854cf.patch       # 可直接 git am 到 sgl-kernel-npu main 的单 commit 补丁
└── tests/
    └── verify_dropin.py                   # 15 项端到端 NPU 精度与回归验证（含 Case 15 Varlen Recurrent 全边界）
```

---

## 环境与目录对应关系

| 子目录 | 目标 CANN | PyTorch / `torch_npu` | 适用镜像示例 |
| :--- | :--- | :--- | :--- |
| `cann9.2.0/` | CANN 9.2.0 (`B237`) | `2.13.0` / `2.13.0` (`cxx11_abi=True`, Py 3.12) | `lmsysorg/sglang:cann9.2.0-950-B050` / `B062` |
| `cann9.3.0/` | CANN 9.3.0 (`beta.1 B008` / 9.3.x) | `2.13.0` / `2.13.0` (`cxx11_abi=True`, Py 3.12) | `lmsysorg/sglang:cann9.3.0-950-test-arm64` |
| `cann9.3.0-torch2.10/` | CANN 9.3.0 (`B060`) | `2.10.0` / `2.10.0.post7` (`cxx11_abi=True`, Py 3.12) | CANN 9.3.0 + PyTorch 2.10 容器 |

---

## 快速使用

### 方式一：一键安装到 SGLang 镜像（零改动 SGLang，默认同时加速 `output_h=False/True`）

```bash
tar -xzf sgl-kernel-npu-flash-kda-v19.5-ascend950-20261211.tar.gz
cd sgl-kernel-npu-flash-kda-v19.5-ascend950

# 自动识别或显式指定 --cann 9.2.0 / 9.3.0 / 9.3.0-torch2.10
bash install_into_sglang.sh --cann 9.2.0

# 15 项全量回归验证（含 Case 14 NO-TP H=96 + Case 15 Varlen T<=4 Recurrent 全边界）
python3 tests/verify_dropin.py --installed

# 卸载还原
bash install_into_sglang.sh --uninstall
```

环境变量开关：`SGL_KDA_FWD_IMPL=cce`（默认，ARCH35 满足条件即走 CCE，含 `output_h=True`，不满足则自动安全回退 AscendC）/ `ascendc` / `torch_native`。

### 方式二：直调方案 B（`track_state + track_chunk_idx` 单点 FP32 快照 + 分页状态池）

```python
import sys
sys.path.insert(0, "/path/to/sgl-kernel-npu-flash-kda-v19.5-ascend950/cann9.2.0")
from flash_kda_cce import flash_kda_extend

# track_chunk_idx: int32 [N]，未对齐序列为 extend_len // 64，对齐或无需追踪序列为 -1
# track_state: float32 [N, H, 128, 128]，仅在 tracked chunk 边界写入 1 份 FP32 状态
out = flash_kda_extend(
    q, k, v, g, beta,
    ssm_states=ssm_state_pool,      # [pool_size, H, 128, 128] FP32 或 BF16
    cache_indices=cache_indices,    # [N] int32/int64
    query_start_loc=cu_seqlens,     # [N+1] int32/int64
    has_initial_state=has_init,     # [N] bool/uint8
    a_log=A_log, dt_bias=dt_bias,
    inplace_final_state=True,
    track_state=h_track_buf,        # [N, H, 128, 128] float32
    track_chunk_idx=track_chunk_idx,# [N] int32
)
```

### 方式三：从自带源码重编

```bash
bash build_from_source.sh --out-dir ./my_build --jobs 19
python3 tests/verify_dropin.py --dir ./my_build
```
