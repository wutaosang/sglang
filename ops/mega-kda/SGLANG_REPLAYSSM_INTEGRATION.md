# MegaKDA-CCE v6.0：SGLang 接入与标准格式详细说明（MXFP8 W8A8 + 低秩 Gate 融合 + Stage 2 零小算子/原生 int64/2D Ragged + FP32 `conv1d_weight` + 全权重零拷贝 + ReplaySSM / Ascend 950）

> **适用版本**：MegaKDA-CCE **v6.0**（Ascend 950 / `dav-3510` 1C:2V，自适应 32/28 AIC，10 编译期特化变体，预编译兼容 CANN 9.2.0 / 9.3.0 / 9.3.0-torch2.10）
> **v6.0 MXFP8 (W8A8) 混合精度核心新增（权重显存减半 `40.7 GiB -> 20.34 GiB`，单层 353.05 MiB，32/28-AIC 实测再提速 `1.12x–1.31x`！）**：
> - **原生 MXFP8 (`F8_E4M3` + OCP `E8M0` block-32 scale) 硬件双引擎 GEMM**：`qkv_proj`（拼接 `[3*P, H]`）、`o_proj`、`f_a_proj`、`g_a_proj`、`b_proj` 全面支持 MXFP8，同时保留 `f_b_proj` 与 `g_b_proj` 为高精度 **BF16**（各自独立可选 ND 或 `FRACTAL_NZ`）；
> - **ND 与 `FRACTAL_NZ` 双排布零误差支持**：原生接受原始 ND 权重与 `npu_format_cast(w, 29)` 转后的 `FRACTAL_NZ` 权重，ND 与 NZ 数值 **`0.00e+00` 逐位一致**；
> - **片上 64-AIV 动态量化 + 预量化 FP8 双入口**：可直接传常规 BF16 `hidden_states`（核内 `vmxfp4v2 + vcvt.bf16.f8e4m3` 与 `npu_dynamic_mx_quant` 0 字节偏差，支持 2D ragged `query_start_loc`），或直接传上游预量化 `F8_E4M3` `hidden_states` + `hidden_states_scale` 跳过入口量化；Scale 同时接受 `uint8` / `float8_e8m0fnu` 与 2D `[Out, In//32]` / 3D `[Out, In//64, 2]`；详见 §2.4。
> **v5.9 全栈融合能力（全部完整继承，与 MXFP8 正交组合）**：
> - **Stage 1 核内融合两级低秩 Output Gate**：传入 `output_gate_a_weight [r, H]` + `output_gate_b_weight [P, r]`（或整块 `[P_total, r]` 配 `head_start/head_end`），跳过核外两次 `MatMulV3`（省 `14.12 us/层`，支持 NZ/ND 任意组合）；
> - **Stage 2 核内吸收全部索引准备与 2D Ragged Padding 小算子**（省 `~25 us/层`）：
>   - 全部索引张量原生支持 `int64` / `int32`（零 `Cast`）；
>   - 新增 `query_start_loc`（`[B_act+1]`）核内自动屏蔽空行/半满行 + 越界槽位 OOB 保护（零 `Sub / Greater / ClipByValueV2×2 / SelectV2 / Fill`）；
>   - `conv_num_accepted_tokens` / `num_accepted_tokens` 均可传 `None`，短索引 `len <= B` 自动补 pad；
>   - `hidden_states` 原生支持 2D `[T, H]`（uniform 零拷贝 + 64-AIV 2×32 KB 乒乓 ragged pack/unpack，零 `ZerosLike [B, S, H]`），并支持 2D ragged `output_gate [T, P]`；
> - **`conv1d_weight` 原生零拷贝支持 `BF16` 与 `FP32`**（保留 24-bit 完整 FP32 精度，覆盖全部 8 种布局 + 多 Head-Group `head_start/head_end`）；
> - `A_log` / `dt_bias` / `output_norm_weight` 各自独立支持 **`BF16` 与 `FP32`**，消除 `~0.05 MB/层` `.float()` 拷贝；
> - `head_start=None, head_end=None` 支持多 Head-Group 整块未切片权重零拷贝（含 `qkv`、`o_proj`、`fb`、`w_z`、`w_gate_b`、`beta`、`conv1d_weight`、`conv_state`、`output_gate`、`A_log`、`dt_bias`）。
> **覆盖两种 SGLang 运行模式**：
> 1. **ReplaySSM 模式（`--enable-linear-replayssm-spec`）**：0 `intermediate_ssm`（省 87.5%–93.75% 状态显存），单核融合惰性重放，`B=16, S=6, N=96, H=7168, BF16, ext=1, a=0` 达 **`275.8–279.6 us` (NZ) / `318.0 us` (ND)**（32 AIC 推算 `~242 us`）。
> 2. **非 ReplaySSM 模式（v5.7 方案 B 双池零拷贝 + 原生 5D `intermediate_ssm`）**：保留 `temporal + intermediate_ssm` 双池的前提下，通过 **`initial_state_source` + `initial_state_indices` + 原生 5D `recurrent_state`** 彻底消灭 SGLang 侧全部 3 处 `aclnnIndexSelect / index_copy` 拷贝与 `view(-1)` 连续性限制，配合核内 2×32 KB BF16 乒乓 MTE3 与 FP32 BIU 去争抢，端到端提速 **`1.80x–2.51x`**（`B=16, S=6, N=96, NZ BF16`: **`694.3 -> 348.8 us`，单层省 `345.5 us`，69 层省 `23.8 ms`/步**；`NZ FP32`: **`1090.8 -> 449.8 us`，69 层省 `44.2 ms`/步**）。
> **可运行完整样例**：[`examples/example_replayssm_no_intermediate.py`](../examples/example_replayssm_no_intermediate.py)（ReplaySSM 无 `intermediate_ssm`）与 [`tests/test_mega_kda_dual_pool.py`](../tests/test_mega_kda_dual_pool.py)（方案 B 非 ReplaySSM 双池 + 5D `intermediate_ssm` 全套契约测试）。

---

## 1. 为什么在 MegaKDA v5 内原生融合 ReplaySSM？

对比 MTP 投机验证（以典型 `S = 8` 个 draft token 为例）下的三种状态管理方案：

| 方案 | KDA 状态池大小 | 每轮每 `(req, head)` 状态 HBM 流量 | Kernel 数量 / 层 | Radix `extra_buffer` | 典型大 Batch 延迟 (`TP16-mb32`, ND) |
| :--- | :--- | :--- | :--- | :--- |---:|
| **旧方案：Snapshot-All** (`cannbot` / v5 默认) | `max_reqs × S × 64 KB`（`8×`） | `1` 读 + `8` 写 = **`576 KB`** | 1 (`Verify`) + `move_intermediate_cache_kda` | 支持 | `1434.9 us` (CB) / `932.3 us` (v5) |
| **路径 B：标准 2-Phase ReplaySSM**（GPU 当前路线） | `max_reqs × 1 × 64 KB`（**省 87.5%**）+ `~8 KB` ring | Verify(`1` 读 + `8 KB` 写) + Commit(`1` 读 + `8 KB` 读 + `1` 写) = **`208 KB`** | 1 (`Verify`) + 1 (`commit_kda_replayssm`) | 支持 | `~730 + 217 = 947 us` |
| **路径 A：MegaKDA v5 融合惰性 ReplaySSM（推荐）** | `max_reqs × 1 × 64 KB`（**省 87.5%**）+ `~8 KB` ring | **单核内** `1` 读 + `~4 KB` 读 + `1` 异步写 + `8 KB` 写 = **`~140 KB`（降 76%）** | **1 (`mega_recurrent_kda`，稳态 0 额外 commit)** | **核内原生支持** | **`792.8 us`（`1.81x` vs CB，比路径 B 快 `154.7 us/层`！）** |

**核心硬件机理**：
1. 在 Ascend 950 上，独立 Commit（路径 B）必须把所有请求的状态 `64 KB` 从 HBM **重新读进 UB 一次**，并且独立运行时没有 AIC Cube 计算可重叠，单层就需 `~217 us`（69 层 KDA 合计多花 `15 ms`）。
2. 在 MegaKDA v5 融合惰性 ReplaySSM（路径 A）中，第 `k` 轮把第 `k-1` 轮的 `acc_{k-1}` 步重放直接塞进 `aiv_run_recurrent_range_replay` 的 **Phase R**：
   - `S_base`（`64 KB`）只读一次进 UB；
   - Phase R 在 UB 内完成 `acc_{k-1}` 步纯状态递推（无 `q`/RMSNorm/Gate），通过 `state_buf[3]` 异步 `MTE3` 写回 **1 份**提交态 `S_cur`；
   - **状态不出 UB** 直接衔接 Phase V 跑完本轮 `t = 0..S-1`（最后一步 `t = S-1` 跳过 Pass 2 状态更新），写出 `~8 KB` 标准 `replayssm_{rawv, rawk, g, beta}`；
   - 整个 Phase R + Phase V 与 AIC `Bal28 Dual-M QKV + Aux` 在 1C:2V 上完全并行，且因 `MTE3` 写流量从 `512 KB` 骤降为 `64 KB`（降 8×），Step A 释放 BIU 后可直接开启 `EarlyPrefetch=true` 隐藏下一项 `64 KB` 读延迟！

---

## 2. 标准接口与张量格式定义（100% 对齐 SGLang `MambaPool`）

我们在 `libmega_kda_cce.so`（`torch.ops.cce` 及 `sgl_kernel_npu.operators.attention.kda`）中提供 **两个互补算子**：

### 2.1 主算子：`mega_recurrent_kda`（0 破坏性向后兼容，末尾追加标准 ReplaySSM 可选参数）

```python
from sgl_kernel_npu.operators.attention.kda import mega_recurrent_kda

output = mega_recurrent_kda(
    # --- 原有 21 个参数（位置与签名 100% 向后兼容；v5.9 放宽 hidden_states 2D 与 acc 可选 None；v6.0 支持 MXFP8 权重与预量化 FP8 输入） ---
    hidden_states: torch.Tensor,                             # 3D [B, S, H] 或 2D [T, H] BF16 ND；v6.0 MXFP8 亦可直接传预量化 F8_E4M3 + hidden_states_scale
    qkv_projection_weight: torch.Tensor,                     # [3*P, H]（或整块 [3*P_total, H]）BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    decay_projection_a_weight: torch.Tensor,                 # [128, H]           BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    decay_projection_b_weight: torch.Tensor,                 # [P, 128]           BF16（MXFP8 模式下仍为 BF16，ND/NZ 独立可选）
    beta_projection_weight: torch.Tensor,                    # [N, H]             BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    output_gate_projection_weight: Optional[torch.Tensor],   # [P, H]             BF16 ND/NZ（传 output_gate 或低秩 gate_a/b 时可传 None；MXFP8 仅用低秩或外部 gate）
    output_norm_weight: torch.Tensor,                        # [128]              FP32 或 BF16 ND（v5.8 零拷贝支持 BF16）
    output_projection_weight: torch.Tensor,                  # [H, P] 或整块 [H, P_total] / strided ND BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    conv1d_weight: torch.Tensor,                             # [3*P,1,4] / strided [3,N,4,128] (4*P,512,1,4) / [3,N,128,4] / [4,3*P] / [3,4,128] BF16 或 FP32 ND（v5.9 支持 FP32）
    conv_state: torch.Tensor,                                # [C, L_conv>=S+2, 3*P]（或整块 3*P_total）BF16 或 FP32 ND (in-place)
    recurrent_state: torch.Tensor,                           # 4D [R, N, 128, 128] 或 5D [R_int, L>=S, N, 128, 128] FP32/BF16 ND (in-place)
    conv_state_indices: torch.Tensor,                        # [<=B] INT32/INT64（v5.9 原生 int64 零 Cast + 未钳制 OOB 核内保护 + 短索引）
    ssm_state_indices: torch.Tensor,                         # [<=B] (ReplaySSM 或 5D) 或 [<=B*S] (4D) INT32/INT64（v5.9 原生 int64 + OOB 保护）
    conv_num_accepted_tokens: Optional[torch.Tensor],        # [<=B] INT32/INT64 或 None（v5.9: None 默认全 1）
    num_accepted_tokens: Optional[torch.Tensor],             # [<=B] INT32/INT64 或 None（v5.9: None -> ReplaySSM 默认 0，Legacy 默认 1）
    A_log: torch.Tensor,                                     # [N] 或 [1,1,N,1]（或整块 [N_total]）FP32 或 BF16
    dt_bias: torch.Tensor,                                   # [N, 128] / [N*128] / [1,1,N,128]（或整块 [N_total, 128]）FP32 或 BF16
    scale: float,                                            # 128 ** -0.5
    lower_bound: float,                                      # [-5.0, 0.0]
    rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None,              # [B, S, P] / [T, P]（支持 2D ragged）/ [B, S, N, 128] BF16

    # --- 标准 SGLang MambaPool ReplaySSM 参数（全部默认 None；全部索引原生支持 INT32/INT64） ---
    replayssm_rawv: Optional[torch.Tensor] = None,           # [R_ring, N, L, 128] BF16 ND (in-place)
    replayssm_rawk: Optional[torch.Tensor] = None,           # [R_ring, N, L, 128] BF16 ND (in-place)
    replayssm_g: Optional[torch.Tensor] = None,              # [R_ring, N, L, 128] FP32 ND (in-place)
    replayssm_beta: Optional[torch.Tensor] = None,           # [R_ring, N, L]      FP32 ND (in-place)
    replayssm_ring_indices: Optional[torch.Tensor] = None,   # [<=B] INT32/INT64（可选独立 ring 槽索引；None 时复用 ssm_state_indices）
    replayssm_track_indices: Optional[torch.Tensor] = None,  # [<=B] INT32/INT64（可选 Radix extra_buffer track 槽；<=pad_slot_id 跳过）
    replayssm_steps_to_track: Optional[torch.Tensor] = None, # [<=B] INT32/INT64（可选 0..acc-1 跨边界步号；<0 跳过）
    pad_slot_id: Optional[int] = None,                       # None 时：ReplaySSM / 双池 Scheme B / 5D recurrent_state 默认 -1；旧 4D 单池默认 0

    # --- v5.7 新增：非 ReplaySSM 双池零拷贝初态源（方案 B；仅非 ReplaySSM 模式可用） ---
    initial_state_source: Optional[torch.Tensor] = None,     # [R_src, N, 128, 128] FP32 或 BF16 ND（只读！dtype 独立于 recurrent_state！）
    initial_state_indices: Optional[torch.Tensor] = None,    # [<=B] INT32/INT64（指向 initial_state_source 的真实槽位，含 0，<=pad_slot_id 跳过）

    # --- v5.8 新增：多 Head-Group 整块权重零拷贝范围 [head_start, head_end)（默认 None 不切片） ---
    head_start: Optional[int] = None,                        # 起始 head 号（0 <= head_start < head_end）
    head_end: Optional[int] = None,                          # 结束 head 号（有效头数 N = head_end - head_start <= 96）

    # --- v5.9/v6.0 Stage 1：核内融合两级低秩 Output Gate（与 output_gate 互斥，跳过 2 次外部 MatMulV3） ---
    output_gate_a_weight: Optional[torch.Tensor] = None,     # [r, H] BF16 或 F8_E4M3（ND 或 FRACTAL_NZ，独立于主权重排布，r >= 16 && r % 16 == 0）
    output_gate_b_weight: Optional[torch.Tensor] = None,     # [P, r] 或整块 [P_total, r] BF16（MXFP8 模式下仍保持 BF16，ND/NZ 独立可选）

    # --- v5.9 Stage 2：核内 query_start_loc 屏蔽与原生 2D [T, H] seq_len ---
    query_start_loc: Optional[torch.Tensor] = None,          # [B_act + 1] INT32/INT64（核内自动算 eff_s = clamp(s[b+1]-s[b], 0, S)）
    seq_len: Optional[int] = None,                           # 2D hidden_states [T, H] 时指定步长 S（3D 时可省略）

    # --- v6.0 新增：MXFP8 (W8A8) E8M0 block-32 权重/激活 scale 与量化模式（默认全 None = BF16） ---
    qkv_projection_weight_scale: Optional[torch.Tensor] = None,     # [3*P, H//32] 或 [3*P, H//64, 2] uint8 / float8_e8m0fnu（整块支持 3*P_total）
    decay_projection_a_weight_scale: Optional[torch.Tensor] = None, # [128, H//32] 或 [128, H//64, 2] uint8 / float8_e8m0fnu
    beta_projection_weight_scale: Optional[torch.Tensor] = None,    # [N, H//32] 或 [N, H//64, 2] uint8 / float8_e8m0fnu（整块支持 N_total）
    output_projection_weight_scale: Optional[torch.Tensor] = None,  # [H, P//32] 或 [H, P//64, 2] uint8 / float8_e8m0fnu（整块支持 P_total）
    output_gate_a_weight_scale: Optional[torch.Tensor] = None,      # [r, H//32] 或 [r, H//64, 2] uint8 / float8_e8m0fnu（使用低秩 gate_a 时必传）
    hidden_states_scale: Optional[torch.Tensor] = None,             # 可选预量化输入 scale: [B, S, H//32] / [T, H//32]（None 时片上 64 AIV 动态量化）
    mx_quant_scale_alg: int = 0,                                    # 0=OCP/PyTorch rint (floor, 对齐 npu_dynamic_mx_quant), 1=ceil
) -> torch.Tensor                                            # [B, S, H] 或 [T, H] BF16 ND（预量化 FP8 输入同样输出 BF16）
```

#### v5.9 SGLang 极简一行零拷贝全融合调用范式（彻底消除前置 12 小算子 + 2×MatMulV3 + 全部权重拷贝）

```python
# 直接把原始 2D hidden_states [T, H]、原始 int64 query_start_loc、未 clamp 的原始 int64 slots/scratch、
# 原始 nn.Conv1d FP32/BF16 weight、BF16 A_log/dt_bias/norm_weight 和两级低秩 gate_a/gate_b 权重全部原样传入！
out_2d = mega_recurrent_kda(
    hidden_states_2d,                                        # [T, H] BF16（0 ZerosLike、0 scatter/unpad！）
    qkv_proj.weight, decay_a.weight, decay_b.weight, beta_proj.weight,
    None, output_norm.weight, o_proj.weight, qkv_conv1d.weight,
    cache.conv[0], cache.intermediate_ssm,                   # 5D intermediate_ssm（或 ReplaySSM 时传 cache.temporal）
    raw_slots_i64, raw_scratch_i64,                          # 原生 int64，无需 clamp / where / to(int32)！
    None, None,                                              # 无需构造 ones_like！
    A_log, dt_bias, scale, lower_bound, rms_norm_eps,
    initial_state_source=cache.temporal,
    initial_state_indices=raw_slots_i64,
    output_gate_a_weight=gate_a.weight,
    output_gate_b_weight=gate_b.weight,
    query_start_loc=query_start_loc_i64,
    seq_len=S,
)
```

#### 标准张量格式与约束明细（与 SGLang `memory_pool.py` 逐字节一致）

| 张量名 | SGLang `MambaPool` 对应字段（单层切片） | 形状 | Dtype | 内存布局与语义 |
| :--- | :--- | :--- | :--- | :--- |
| `conv_state` | `layer_cache.conv[0]` | `[C, L_conv>=S+2, 3*P]` | **`BF16` 或 `FP32`**（独立解耦） | 与 `recurrent_state` 的 dtype **完全解耦**（任意组合 4 种均可）；FP32 模式下滑窗历史全程保留 FP32 精度 |
| `recurrent_state` | `layer_cache.temporal` | `[R, N, 128, 128]` | **`FP32` 或 `BF16`**（独立解耦） | 连续 `[V=128, K=128]`（`K` 维连续），每请求仅占 **1 个槽位**（**无需 `intermediate_ssm`**！）。核内递推恒为 FP32 累加；BF16 模式下按 `32 KB` 加载/提交并在提交后精确回舍入 `float(BF16(S_commit))`，与 2-Phase 及 Legacy BF16 保持 `0.00e+00` 位精确 |
| `replayssm_rawv` | `layer_cache.replayssm_rawv` | `[R_ring, N, L, 128]` | `BF16` | Conv1D+SiLU 后的原始 `v` 向量；`L` 为 8 的倍数（如 SGLang 2 的幂 `8 / 16 / 32`）且 `L >= S` |
| `replayssm_rawk` | `layer_cache.replayssm_rawk` | `[R_ring, N, L, 128]` | `BF16` | Conv1D+SiLU 后、**L2Norm 前**的原始 `k` 向量 |
| `replayssm_g` | `layer_cache.replayssm_g` | `[R_ring, N, L, 128]` | `FP32` | 激活后 per-K 对数衰减门控 $g_k = \text{lower\_bound} \cdot \sigma(\exp(A_{\log}) \cdot (\text{raw\_decay} + \text{dt\_bias}))$ |
| `replayssm_beta` | `layer_cache.replayssm_beta` | `[R_ring, N, L]` | `FP32` | 激活后更新步长 $\beta = \sigma(\text{raw\_beta})$（`L % 8 == 0` 保证每行 32B 硬件对齐） |
| `ssm_state_indices` | `metadata.mamba_cache_indices[:B]` | `[B]` | `INT32` | 每请求 1 个物理状态槽位；Padding 行填 `PAD_SLOT_ID`（`-1`） |
| `replayssm_ring_indices` | `metadata.replayssm_ring_indices[:B]` | `[B]`（可选） | `INT32` | 请求级独立 ring 槽位；若 `state_pool.replayssm_request_ring == False` 则直接传 `None` 复用 `ssm_state_indices` |
| `replayssm_track_indices` | `prev_mamba_track_indices[:B]` | `[B]`（可选） | `INT32` | Radix `extra_buffer` 跨检查点间隔时上一轮要保存的快照目标槽位（`<= pad_slot_id` 跳过） |
| `replayssm_steps_to_track` | `prev_mamba_steps_to_track[:B]` | `[B]`（可选） | `INT32` | 上一轮重放中需要快照的第 `r` 步（`0 <= r < num_accepted_tokens[b]`；`-1` 跳过） |

> **关键不变量与同步报错保证（v5.5）**：
> 1. 4 个 ring 张量（`replayssm_rawv / rawk / g / beta`）要么全为 `None`（旧 Snapshot-All 模式），要么同时传入（ReplaySSM 模式）。
> 2. **`N ∈ [1, 96]` 单 Head Group 直跑（EP64 DP64 / 单机 DP8 必读）**：v5.4/v5.5 原生支持最高 `N = 96` 个头，SGLang 侧应将 MegaKDA-CCE 的 `_head_group_size(num_heads)` 上限设为 **`96`**（`N=96` 单组直跑，**无需再拆成 `4×24`**；v5.5 叠加上 `N>=24` 流式权重 L2 保护与 `S<=2` 预取后，DP96 `S=8` 再降 `-2.0%~-12.1%`、`S=1` 再降 `-10.8%~-13.6%`）。
> 3. **`conv_state` 布局与 SGLang Ascend `MambaPool` 100% 一致**：SGLang Ascend `_init_npu_conv_state` 与 `KimiLinearStateShape` 均分配为 `[layers, pool, window, channels]`（单层 `[pool, S+2, 3*P]`），直接零转置传入即可；若在开启 MTP 扩窗（`L = S_draft + 2 > 3`）下临时执行 `S = 1` 普通 Decode，直接传零拷贝视图 **`conv_states[:, -3:, :]`**（依赖外层 32B 对齐 `stride(0)` 支持）以对齐 prefill/rollback 的右端窗口。
> 4. **零拷贝 Strided 外层视图兼容**：若上层因其他原因仍按 head group 切片传入 `t[:, h0:h1]`（`replayssm_*`、`recurrent_state`、`conv_state`）或 `output_gate[:, :, h0*128:h1*128]` / `[:, :, h0:h1, :]`，只要内层维度连续、外层 `stride(0)` / 行 stride 非重叠且满足 32B DMA 对齐，即可直接零拷贝原地读写（**切勿调用 `.contiguous()`**，否则原地写回将落到临时副本导致丢状态）。
> 5. **`conv_state` 与 `recurrent_state` dtype 完全解耦**：支持全部 4 种独立组合 `(BF16, FP32)`、`(BF16, BF16)`、`(FP32, FP32)`、`(FP32, BF16)`，零额外编译变体、FP32 零回退。
> 6. **同步 Host 报错（即使 `TASK_QUEUE_ENABLE=2`）**：所有张量的 `dtype`、`shape`、`stride`、`device`、`ND/NZ format` 与 `32B` 对齐检查均在 **Host 侧核函数入队前同步完成**；若不匹配（例如传入 `float16` 状态或误将 `replayssm_g` 设为 `bfloat16`），调用瞬间抛出包含明确张量名、期望 dtype、实际 `got` dtype 与 `shape` 的 `RuntimeError`（如 `recurrent_state must have dtype Float or BFloat16, got Half (shape=[...])`），**永不产生异步设备侧报错**，也不污染流状态。
> 7. 复用同一槽位原地覆盖**零竞争**：单核内先在 Phase R 将上一轮 `replayssm_*[ring_slot, h, 0:acc]` 全部读入 UB，再在 Phase V 将本轮 `0:S` 写入同一 `ring_slot`，**无需双份 ring 显存**。
> 8. **Padding 安全（EP64 DP64 / NPUGraph 必需）**：`ssm_state_indices[b] <= pad_slot_id`（默认 `-1`）的填充请求（包括整卡全 `-1` 空 rank）零 HBM 状态读取、零状态/ring 写回，输出严格清零。

---

### 2.1.1 `num_accepted_tokens` 与 `conv_num_accepted_tokens` 精确语义规范（必读）

两个参数均为每请求 1 个整数的 `[B]` `INT32`（Python 包装层自动兼容 `INT64`），但其取值在 **ReplaySSM 模式** 与 **旧 Snapshot-All 模式** 下存在关键语义差异，特别是 **`0` 与 `1` 的区别**：

| 参数 | 取值 | **ReplaySSM 模式**（`replayssm_*` 已传入） | **旧 Snapshot-All 模式**（`replayssm_*=None`） |
| :--- | :--- | :--- | :--- |
| **`num_accepted_tokens[b]`** | **`<= 0`**（如 `0` 或 `-1`） | **跳过 Phase R（重放 0 步）**：直接以 `recurrent_state[ssm_slot]` 原值起跑本轮 Phase V，`recurrent_state[ssm_slot]` 本身不修改、track 快照不写出。**用于 Prefill 后首轮（Round 0）或显式 `commit_kda_replayssm` 落盘后** | 读取 `init_t = 0`，即 `ssm_state_indices[b, 0]`（**与 `1` 等价**） |
| **`num_accepted_tokens[b]`** | **`1`** | **Phase R 重放 1 步（`r = 0`）**：将上一轮 ring 的第 `0` 步演进并异步提交到 `recurrent_state[ssm_slot]`，再从 $S_1$ 起跑本轮 Phase V（**与 `0` 严格不同！**） | 读取 `init_t = 0`，即 `ssm_state_indices[b, 0]`（上一轮第 0 个 token 的快照，**已包含 1 步更新**） |
| **`num_accepted_tokens[b]`** | **`k ∈ [2 .. L]`**（Legacy：`[2 .. S]`） | **Phase R 重放 `k` 步（`r = 0 .. k-1`）**：演进并提交 $S_k \to$ `recurrent_state[ssm_slot]`；若 `0 <= steps_to_track[b] < k`，在 `r == steps_to_track[b]` 时异步写出快照 $S_{r+1} \to$ `recurrent_state[track_slot]`；随后从 $S_k$ 起跑本轮 Phase V | 读取 `init_t = k - 1`，即 `ssm_state_indices[b, k - 1]`（上一轮第 `k-1` 个 token 的快照，对应 $S_k$） |
| **`num_accepted_tokens[b]`** | **`> L`**（Legacy：`> S`） | 安全钳制到 `L`（重放 `L` 步），绝不越界读 ring | 安全钳制到 `S - 1`（读取 `ssm_state_indices[b, S - 1]`） |
| **`conv_num_accepted_tokens[b]`** | **`<= 0` 或 `1`** | 滑窗起点 `off = 0`，从 `conv_state[conv_slot, 0:3]` 读取 3 拍历史；写回 `conv_state[conv_slot, 0:S+2]`（其中 `[0:2] = orig[1:3]`，`[2:2+S] = raw_qkv[0:S]`） | **完全一致**（`off = 0`） |
| **`conv_num_accepted_tokens[b]`** | **`k >= 2`** | 滑窗起点 `off = min(k - 1, L_conv - 3)`，从 `conv_state[conv_slot, off : off+3]` 读取 3 拍历史；写回 `conv_state[conv_slot, 0:S+2]`（`[0:2] = orig[off+1 : off+3]`，`[2:2+S] = raw_qkv[0:S]`） | **完全一致**（`off = min(k - 1, L_conv - 3)`） |

> **一句话记忆**：
> - ReplaySSM 的 `num_accepted_tokens[b]` 表示**“上一轮已接受、尚未提交进 `recurrent_state[slot]` 的待重放步数”**（`0` = 无需重放；`1..S` = 重放 `1..S` 步）；**`0` 与 `1` 严格区分！**
> - 若采用 **Path B（显式 2-Phase）**：先调用 `commit_kda_replayssm(..., accept_lens=prev_acc)` 提交 SSM，再调用 `mega_recurrent_kda` 时传 `num_accepted_tokens = 0`（避免重复重放），而 `conv_num_accepted_tokens` 视是否调用了 `conv_state_rollback` 决定（已回滚传 `0`，未回滚传 `prev_acc`）。
> - 在 `test_mega_kda_scenarios.py` Gate 7 中已对 **`S=8` 全取值 `acc ∈ {0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 10}`** 与 **`S=1` `acc ∈ {0, 1}`** 在 4 种解耦 dtype 组合、G=1/G=2 下完成 **`0.00e+00` bit-exact** 全覆盖看护。

---

### 2.2 伴随多层级提交/落盘算子：`commit_kda_replayssm`

与 SGLang `kda_replayssm_spec_decode.py` 的 `commit_kda_replayssm_spec_all_layers` 1-to-1 对齐，编译在同一个 `libmega_kda_cce.so` 内，调用**完全相同的 `rec_replay_step_vf`**：

```python
from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm

commit_kda_replayssm(
    checkpoint_state: torch.Tensor,                    # [num_layers, R, N, 128, 128] 或 [R, N, 128, 128] FP32 或 BF16 (in-place!)
    replayssm_rawv: torch.Tensor,                      # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] BF16
    replayssm_rawk: torch.Tensor,                      # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] BF16
    replayssm_g: torch.Tensor,                         # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] FP32
    replayssm_beta: torch.Tensor,                      # [num_layers, R_ring, N, L]      或 [R_ring, N, L]      FP32
    ssm_state_indices: torch.Tensor,                   # [B_flush] INT32（仅传入需要立刻落盘的请求子集即可！）
    accept_lens: torch.Tensor,                         # [B_flush] INT32（0=跳过，1..L=重放步数）
    ring_indices: Optional[torch.Tensor] = None,       # [B_flush] INT32（None 时复用 ssm_state_indices）
    mamba_track_indices: Optional[torch.Tensor] = None,# [B_flush] INT32（可选 Radix extra_buffer track 槽位）
    mamba_steps_to_track: Optional[torch.Tensor] = None,# [B_flush] INT32（可选 0..accept_len-1 步号；<0 跳过）
    null_block_id: int = -1,                           # slots <= null_block_id 跳过（对齐 SGLang PAD_SLOT_ID=-1）
) -> None
```

- **单次启动扫全模型全部 69 层 KDA**：跨 `[num_layers, B_flush, N]` 在 56 个 AIV 上并行重放，支持 `extra_buffer` Radix track 快照。
- **在路径 A 中**：仅在请求结束/抢占/立即发布 Radix 前缀缓存节点时对极少数请求调用（通常每步 `0..2` 条请求，耗时 `< 100 us` 总计 69 层！）。
- **在路径 B 中**：可直接作为 `commit_kda_replayssm_spec_all_layers` 的 NPU 原生替代品。

---

### 2.3 非 ReplaySSM 零拷贝接入（v5.7 方案 B：消灭全部 3 处 `aclnnIndexSelect` 与 `view(-1)` 依赖！）

当业务阶段暂未开启 `--enable-linear-replayssm-spec`、需要保留 SGLang 现有的 `cache.temporal` + `cache.intermediate_ssm` 双池时，旧包装层会在每层 `mega_recurrent_kda` 前后执行 3 处设备侧拷贝（触发大量 `aclnnIndexSelect_GatherV2AiCore` / `index_copy_` / `Cast`，在 `B=16, S=6, N=96` 下额外消耗 **`321–641 us/层`**，69 层合计多花 **`22–44 ms/步`**！）：
1. `temporal_src <- cache.temporal[mamba_cache_indices]`（+ 可能的 FP32/BF16 `Cast`）
2. `conv_updates <- cache.conv[0][mamba_cache_indices]` + 写回
3. `scratch_updates <- cache.intermediate_ssm[intermediate_state_indices]` + 写回

**v5.7 方案 B 通过两项内核级能力，让不开 ReplaySSM 也能做到 3/3 全部 0 Copy**：
1. **`initial_state_source` + `initial_state_indices`（只读初态源）**：内核直接从 `cache.temporal[mamba_cache_indices[b]]` 读取初始状态（保证 `100%` 只读不修改），且 **`initial_state_source` 与 `recurrent_state` 的 dtype (`{FP32, BF16}`) 完全解耦**（支持全部 4 种组合 `FP32->FP32`、`BF16->BF16`、`FP32->BF16`、`BF16->FP32`，核内 `t==0` 直接完成精度转换，连外部 `Cast` 也一并消灭！）。
2. **原生 5D `recurrent_state`（`[R_int, L>=S, N, 128, 128]`）+ `[B]` `ssm_state_indices`**：内核直接按二维独立步长 `out_slot * stride_rec_slot + t * stride_rec_step + head * 16384` 把 `t = 0..S-1` 写回 `cache.intermediate_ssm[intermediate_state_indices[b], t]`，无需再构造 `[B*S]` 索引、无需 `view(-1, N, D, D)`！

#### SGLang 接入侧高频疑问权威确认（逐行核对内核实现）

> **Q1：`conv_state_indices` 直接传 SGLang 真实槽位（含 0 号槽，不再是 `i+1` 私有行号），内核内部对索引有没有隐藏假设？会不会崩？**
> - **不会崩，内核对槽位编号没有任何 `i+1` / 连续性 / 单调性假设**。
> - 内核全部 3 条 Conv1D 路径（Coop / Bal28 / HP-Stream）与全部状态读写路径**唯一**的有效性判断就是：
>   ```cpp
>   is_valid_slot(slot, pad_slot_id) := (slot >= 0) && (slot > pad_slot_id)
>   ```
>   物理地址按 `slot * stride_conv_slot + hist_off * (3 * P) + ch_off` 直接计算。
> - **必须注意 `pad_slot_id` 默认值**：
>   - **v5.7 方案 B（传入 `initial_state_source` 或 5D `recurrent_state`）及 ReplaySSM 模式**：`pad_slot_id` **自动默认 `-1`**（建议调用方仍显式写 `pad_slot_id=-1`）。此时 **`0` 是完全合法的活跃槽位**，仅 `slot <= -1`（SGLang `PAD_SLOT_ID = -1`）跳过读写并将该行输出置 0。
>   - **旧版 4D 单池 Legacy**（`initial_state_source=None` 且 `recurrent_state.dim()==4` 且 `replayssm_rawv=None`）：为 100% 向后兼容 `cannbot-dsl`，`pad_slot_id` 默认仍为 **`0`**；若在旧 4D 模式下传含 `0` 的真实槽位，**务必显式传入 `pad_slot_id=-1`**！
> - **两项安全边界**：
>   1. 同一 batch 内不同**活跃**请求不能共享同一个 `conv_state` 槽（并发写回会产生数据竞争），但 `-1` padding 槽允许任意多行重复且绝不访存。
>   2. 若 `cache.conv[0]` 按最大 `S_max` 分配导致 `L_conv > S + 2`（例如 `L_conv = 10` 但当前 `S = 6`），直接零拷贝切片 **`cache.conv[0][:, -(S + 2):, :]`** 传入即可（`stride_conv_slot` 已原生支持非连续外维槽步长，且 `3 * P = 3 * N * 128` 天然满足 32B DMA 对齐），同时 `conv_num_accepted_tokens` 传全 `S`（右端对齐历史 `[L-3 : L]`，与 `conv_state_rollback` 100% 逐位一致！）。
>
> **Q2：如果用 `ssm_state_indices = slot * S + step` 指向 `intermediate_ssm.view(-1, N, D, D)`，是否依赖 `intermediate_ssm` 每层块连续？**
> - **是的，4D `view(-1, ...)` 强依赖 `stride(0) == L * stride(1)` 且 `L == S`（否则 `view` 报错或触发隐式拷贝）——但 v5.7 已经原生支持 5D `recurrent_state`，强烈建议直接放弃 `view(-1)` 和 `slot * S + step`！**
> - 直接把 5D **`cache.intermediate_ssm`**（`[R_int, L, N, 128, 128]`，`L >= S`）传给 `recurrent_state`，`ssm_state_indices` 直接传 **`[B]` 的 `intermediate_state_indices`**（每请求 1 个真实槽位号，含 0，`-1` 跳过）：
>   - 核内按 `out_slot * stride_rec_slot + t * stride_rec_step + head * 16384` 独立二维寻址；
>   - 仅要求最内层 `[N, 128, 128]` 连续、`stride(1)` 与 `stride(0)` 非重叠且 32B 对齐；
>   - 因此无论 `L > S`、还是按 head-group 切片 `cache.intermediate_ssm[:, :, h0:h1]`、还是外两维带对齐 padding，**全部 100% 零拷贝**，同时还省掉构造 `[B*S]` 索引张量。

#### SGLang 非 ReplaySSM 零拷贝调用模板（`ascend_kda_backend.py`，0 Copy！）

```python
import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators.attention.kda import mega_recurrent_kda

def forward_kda_mega_verify_legacy_zerocopy(
    layer,
    hidden_states: torch.Tensor,        # [B, S, H] BF16 ND (contiguous)
    layer_cache,                        # state_pool.state_layer_cache(layer.layer_id)
    mamba_cache_indices: torch.Tensor,  # [B] INT32/INT64 (真实槽位含 0, PAD_SLOT_ID = -1)
    intermediate_state_indices: torch.Tensor,  # [B] INT32/INT64 (真实槽位含 0, PAD_SLOT_ID = -1)
) -> torch.Tensor:
    B, S, _ = hidden_states.shape

    # 1. 外部两级低秩 BF16 门控
    ga = F.linear(hidden_states, layer.gate_a_weight)               # [B, S, 128] BF16
    output_gate = F.linear(ga, layer.gate_b_weight).contiguous()    # [B, S, P]   BF16

    # 2. Conv 状态右端零拷贝视图（当 L_conv == S+2 时为原张量；当 L_conv > S+2 时零拷贝切片！）
    conv_pool = layer_cache.conv[0]                                 # [R, L_conv, 3*P] BF16/FP32
    conv_view = conv_pool if conv_pool.size(1) == S + 2 else conv_pool[:, -(S + 2):, :]
    # 配合 verify 后的 conv_state_rollback（将历史右对齐至末尾 3 行），传全 S 即可从 [L-3:L] 读取！
    conv_acc = torch.full((B,), S, dtype=torch.int32, device=hidden_states.device)
    dummy_ssm_acc = conv_acc  # 双池 Scheme B 模式下核内直接读 initial_state_source[initial_state_indices[b]]，不依赖此值

    # 3. 单次融合调用：0 index_select、0 copy_、0 index_put、0 view(-1)、0 外部 Cast！
    out = mega_recurrent_kda(
        hidden_states,
        layer.qkv_proj_weight,          # [3*P, H] BF16 FRACTAL_NZ (高性能) 或 ND (省显存)
        layer.f_a_proj_weight,
        layer.f_b_proj_weight,
        layer.b_proj_weight,
        None,                           # output_gate 已外算，传 None
        layer.o_norm_weight,
        layer.o_proj_weight,
        layer.conv_weight,
        conv_view,                      # [R, S+2, 3*P] 原地零拷贝！
        layer_cache.intermediate_ssm,   # 5D [R_int, L>=S, N, 128, 128] 原地零拷贝！
        mamba_cache_indices,            # [B] 真实槽位（含 0，-1 跳过）
        intermediate_state_indices,     # [B] 真实槽位（含 0，-1 跳过；不再需要 [B*S]！）
        conv_acc,
        dummy_ssm_acc,
        layer.A_log,
        layer.dt_bias,
        scale=layer.head_k_dim ** -0.5,
        lower_bound=float(layer.lower_bound),
        rms_norm_eps=float(layer.rms_norm_eps),
        output_gate=output_gate,
        pad_slot_id=-1,                 # v5.7 方案 B 默认即为 -1，显式写明更清晰
        initial_state_source=layer_cache.temporal,   # [R_src, N, 128, 128] 只读初态池（BF16/FP32 独立！）
        initial_state_indices=mamba_cache_indices,   # [B] 真实槽位（含 0，-1 跳过）
    )
    return out  # [B, S, H] BF16 ND
```

> **Verify 后的状态提交**：照常执行 SGLang 原有的 `move_intermediate_cache_kda`（将 `intermediate_ssm[int_idx, acc-1]` 移回 `temporal[mamba_idx]`）和 `conv_state_rollback`，**调度器与缓存管理 0 改动**！
> - **NPUGraph 提示**：上述 `conv_acc` 在捕获时放进静态 buffer（全 `S`），`mamba_cache_indices` 与 `intermediate_state_indices` 复用 SGLang 现有静态元数据 buffer；整段前向仅 2 个 `F.linear` + 1 个 `mega_recurrent_kda`，**彻底消灭 `aclnnIndexSelect_GatherV2AiCore`！**

---

### 2.4 v6.0 MXFP8 (W8A8) 混合精度接入规范（生产 Layer-0 353 MiB/层）

#### 1. 权重张量清单与排布规则（59 层 KDA 共 20.34 GiB）

| 参数名 | 来源权重 | dtype | 形状 | 对应 scale（`uint8` / `float8_e8m0fnu`） | 权重排布 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qkv_projection_weight` | `cat([q, k, v], dim=0)` | `float8_e4m3fn` | `[36864, 7168]` | `[36864, 224]` 或 `[36864, 112, 2]` | ND 或 `FRACTAL_NZ` |
| `output_projection_weight` | `o_proj.weight` | `float8_e4m3fn` | `[7168, 12288]` | `[7168, 384]` 或 `[7168, 192, 2]` | ND 或 `FRACTAL_NZ` |
| `decay_projection_a_weight` | `f_a_proj.weight` | `float8_e4m3fn` | `[128, 7168]` | `[128, 224]` 或 `[128, 112, 2]` | ND 或 `FRACTAL_NZ` |
| `output_gate_a_weight` | `g_a_proj.weight` | `float8_e4m3fn` | `[128, 7168]` | `[128, 224]` 或 `[128, 112, 2]` | ND 或 `FRACTAL_NZ`（独立） |
| `beta_projection_weight` | `b_proj.weight` | `float8_e4m3fn` | `[96, 7168]` | `[96, 224]` 或 `[96, 112, 2]` | ND 或 `FRACTAL_NZ` |
| `decay_projection_b_weight` | `f_b_proj.weight` | **`bfloat16`** | `[12288, 128]` | 无（BF16） | ND 或 `FRACTAL_NZ`（独立） |
| `output_gate_b_weight` | `g_b_proj.weight` | **`bfloat16`** | `[12288, 128]` | 无（BF16） | ND 或 `FRACTAL_NZ`（独立） |

#### 2. 一行零拷贝 MXFP8 全融合调用模板（支持 ND / `FRACTAL_NZ`、2D Ragged、ReplaySSM 与 Scheme B 双池）

```python
# 可选离线转 FRACTAL_NZ（推荐，可比 ND 再省 20-45 us/层；也可直接传原始 ND）：
# w_nz = torch_npu.npu_format_cast(w_nd.contiguous(), 29)  # scale 始终保持连续 ND！

out = mega_recurrent_kda(
    hidden_states,                                           # BF16 [B,S,H]/[T,H]（片上自动量化）或预量化 F8_E4M3
    w_qkv_fp8, w_fa_fp8, w_fb_bf16, w_beta_fp8,
    None, output_norm_weight, w_o_fp8, qkv_conv1d.weight,
    cache.conv[0], cache.intermediate_ssm,                   # 或 ReplaySSM 时传 cache.temporal + replayssm_*
    raw_slots_i64, raw_scratch_i64, None, None,
    A_log, dt_bias, scale, lower_bound, rms_norm_eps,
    initial_state_source=cache.temporal,                     # 非 ReplaySSM 双池；ReplaySSM 时传 None
    initial_state_indices=raw_slots_i64,
    output_gate_a_weight=w_ga_fp8,
    output_gate_b_weight=w_gb_bf16,
    query_start_loc=query_start_loc_i64,
    seq_len=S,
    qkv_projection_weight_scale=s_qkv,
    decay_projection_a_weight_scale=s_fa,
    beta_projection_weight_scale=s_beta,
    output_projection_weight_scale=s_o,
    output_gate_a_weight_scale=s_ga,
    hidden_states_scale=x_scale_or_none,                     # BF16 输入传 None；预量化 F8_E4M3 输入传对应 scale
)
```

> **MXFP8 关键注意事项**：
> 1. **主权重排布一致 + 低秩/BF16 解耦**：`w_qkv / w_fa / w_beta / w_o` 四个 MXFP8 权重需同为 ND 或同为 `FRACTAL_NZ`（Scale 张量本身始终保持连续 ND，**切勿对 scale 做 `npu_format_cast`**）；`w_fb`、`w_gb`、`w_ga` 三者各自的 ND / `FRACTAL_NZ` 格式**完全独立**，可任意混用。
> 2. **E8M0 编码标准**：严格遵循 PyTorch / OCP MXFP8 默认标准 `scale = 2^(u8 - 127)`，片上 AIV 动态量化与 `torch_npu.npu_dynamic_mx_quant(axis=-1, round_mode="rint", dst_type=24)` 达到 **0 字节偏差**；传入预量化 `hidden_states` 时与 BF16 入口达到 **`0.00e+00` 逐位一致**。
> 3. **多 Head-Group 零拷贝**：支持 `head_start/head_end` 传入整块 `w_qkv` `[3*P_total, H]`、`w_o` `[H, P_total]`、`w_beta` `[N_total, H]` 及其整块 scale（ND 任意 `head_start`，`FRACTAL_NZ` 要求 `w_beta` `head_start % 16 == 0` 或预切）。
> 4. **同步报错防护**：缺失任一必填 scale、将 `w_fb / w_gb` 误传为 FP8、未传 `output_gate` 且未传低秩 `w_ga/w_gb`（MXFP8 不支持旧全秩 `W_z`）、或将 `hidden_states_scale` 误与 BF16 输入混传，均在 Host 入队前同步抛出明确 `RuntimeError`。

---

## 3. SGLang 全生命周期状态机（怎么调、何时清零、怎么配合 Radix Cache）

```mermaid
stateDiagram-v2
    [*] --> Prefill: 新请求进入
    Prefill --> Verify_R0: chunk_kda_fwd 写入 1 份 temporal[slot]\n设置 req.pending_replay_acc = 0
    Verify_R0 --> Sample_Check: mega_recurrent_kda(..., num_accepted=0, replayssm_*)\n跳过 Phase R, 写出 Round 0 ring (~8KB)
    Sample_Check --> Verify_Rk: 请求继续 Decode (99% 稳态!)\n更新 req.pending_replay_acc = acc_k\n(若有 Radix 跨越且延后发布, 记录 pending_track)
    Verify_Rk --> Sample_Check: mega_recurrent_kda(..., num_accepted=acc_{k-1}, replayssm_*)\n单核融合: Phase R(重放+1x异步Commit+Track) -> Phase V(不出UB Verify+写Ring)\n【稳态 0 额外 commit kernel!】
    Sample_Check --> Flush_Commit: 请求结束 / 抢占 / 切回 Extend / 需立即发布 Radix 节点
    Flush_Commit --> [*]: 1 次 5D commit_kda_replayssm(仅对结束/发布子集)\n+ conv_state_rollback\n置 pending_replay_acc = 0
```

### 3.1 每条请求只需维护的轻量状态（均在现有 SGLang 元数据上顺带保存）

| 元数据字段 | 初始值（Prefill 后） | Verify Round `k` 采样接受 `acc_k` 后 | `commit_kda_replayssm` 显式落盘后 |
| :--- | :--- | :--- | :--- |
| `req.pending_replay_acc` (`int32`) | `0` | `acc_k`（`1 .. S`） | **`0`**（防止重复重放！） |
| `req.pending_conv_acc` (`int32`) | `0`（conv_state 在 `0:3`） | `acc_k`（`1 .. S`） | **`0`**（配合 `conv_state_rollback` 归位到 `0:3`） |
| `req.pending_track_slot` (`int32`) | `-1` | 若本轮跨越 Radix interval 则填 `track_slot`，否则 `-1` | **`-1`** |
| `req.pending_track_step` (`int32`) | `-1` | 跨边界步号 `0 .. acc_k-1`，否则 `-1` | **`-1`** |

> **防重放铁律（最重要的一条不变量）**：
> 只要对某请求 `slot` 调用过显式 `commit_kda_replayssm`，就必须立即将该请求的 `pending_replay_acc` 置为 **`0`**；反之，只要该请求继续进入下一轮 `mega_recurrent_kda`（路径 A），就不调用 `commit_kda_replayssm`，而是把 `pending_replay_acc = acc_k` 传给下一轮 `mega_recurrent_kda`，由核内 Phase R 自动完成重放并提交 `temporal[slot]`！

---

## 4. SGLang 代码接入方案（精确到文件与调用模板）

### 4.1 启动参数与显存池（`sglang/srt/mem_cache/memory_pool.py` —— 零新池代码！）

在 SGLang 启动参数中直接开启现有的 **`--enable-linear-replayssm-spec`**（与 Kimi-K3.1 GPU 版完全一致）：
- `MambaPool` 自动跳过 `intermediate_ssm`（省 **~9 GB** HBM！），并自动按标准形状分配：
  - `temporal`: `[num_kda_layers, num_slots, N, 128, 128]` **FP32 或 BF16**（直接由 `--mamba-ssm-dtype` 决定，零格式转换！）
  - `replayssm_rawv`: `[num_kda_layers, num_ring_slots, N, L, 128]` BF16
  - `replayssm_rawk`: `[num_kda_layers, num_ring_slots, N, L, 128]` BF16
  - `replayssm_g`: `[num_kda_layers, num_ring_slots, N, L, 128]` FP32
  - `replayssm_beta`: `[num_kda_layers, num_ring_slots, N, L]` FP32
- 只需放宽 `sglang/srt/arg_groups/attention_hook.py` 第 461 行的校验（允许 NPU 平台在 `--enable-linear-replayssm-spec` 下使用 `ascend` / `mega_kda_cce` 后端）并确保 `L >= draft_token_num` 且 `L % 8 == 0`（SGLang 默认 2 的幂 `L=8` 或 `L=16` 天然满足）。
- `conv_state` 布局保持 Ascend 现有的 `[num_kda_layers, num_slots, L_conv, 3*P]` **BF16 或 FP32**（与 `temporal` dtype 完全解耦，`L_conv >= S + 2`，例如 `S=8` 时 `L_conv >= 10`）。
- **独立可运行无 `intermediate_ssm` 样例**：直接参考仓库与发布包内置的 [`examples/example_replayssm_no_intermediate.py`](../examples/example_replayssm_no_intermediate.py)（完整演示 0 `intermediate_ssm` 分配、4 组解耦 `(conv_dtype, rec_dtype)` 组合、Path A vs Path B 位精确一致及 5D 多层 flush）。

### 4.2 模型层调用（`sglang/srt/models/kimi_k3.py` -> `AscendKDAAttnBackend`）

在 TARGET_VERIFY（或单步 DECODE）前向中，直接传入原生 **Full-ND** 权重（无需任何 `npu_format_cast`）与外部两级低秩 BF16 门控：

```python
import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators.attention.kda import mega_recurrent_kda

def forward_kda_mega_verify(
    layer,
    hidden_states: torch.Tensor,        # [B, S, H] BF16 ND (contiguous)
    layer_cache,                        # state_pool.state_layer_cache(layer.layer_id)
    fm,                                 # AscendKDAAttnBackend.forward_metadata
) -> torch.Tensor:
    # 1. 外部两级低秩 BF16 门控（保留原始两级 BF16 精度语义，彻底跳过核内全秩 W_z）
    ga = F.linear(hidden_states, layer.gate_a_weight)               # [B, S, 128] BF16
    output_gate = F.linear(ga, layer.gate_b_weight).contiguous()    # [B, S, P]   BF16

    # 2. 单次融合 MegaKDA + Lazy ReplaySSM（自动识别 Full-ND / FRACTAL_NZ 权重，0 MB 常驻工作区）
    out = mega_recurrent_kda(
        hidden_states,
        layer.qkv_proj_weight,          # [3*P, H] BF16 ND（直传，零 NZ 转换副本！）
        layer.f_a_proj_weight,          # [128, H] BF16 ND
        layer.f_b_proj_weight,          # [P, 128] BF16 ND
        layer.b_proj_weight,            # [N, H]   BF16 ND
        None,                           # output_gate_projection_weight：传 output_gate 时直接传 None 省 W_z 显存
        layer.o_norm_weight,            # [128]    FP32
        layer.o_proj_weight,            # [H, P]   BF16 ND
        layer.conv_weight,              # [4, 3*P] 或 [3, N, 4, 128] 或 [3, 4, 128] BF16 ND（零 Host Repack）
        layer_cache.conv[0],            # [C, L_conv>=S+2, 3*P] BF16 或 FP32 (in-place，独立解耦)
        layer_cache.temporal,           # [R, N, 128, 128]      FP32 或 BF16 (in-place，1 槽/请求，无 intermediate_ssm！)
        fm.mamba_cache_indices,         # [B] INT32 (PAD_SLOT_ID = -1)
        fm.mamba_cache_indices,         # [B] INT32（ReplaySSM 模式每请求仅需 1 个 ssm 槽位！）
        fm.pending_conv_accepted,       # [B] INT32（路径 A = 上一轮 acc；路径 B = 全 0）
        fm.pending_ssm_accepted,        # [B] INT32（路径 A = 上一轮 acc；路径 B = 全 0）
        layer.A_log,                    # [N] FP32
        layer.dt_bias,                  # [N, 128] FP32
        scale=layer.head_k_dim ** -0.5,
        lower_bound=float(layer.lower_bound),
        rms_norm_eps=float(layer.rms_norm_eps),
        output_gate=output_gate,
        # --- 标准 SGLang MambaPool ReplaySSM 4 张量 ---
        replayssm_rawv=layer_cache.replayssm_rawv,
        replayssm_rawk=layer_cache.replayssm_rawk,
        replayssm_g=layer_cache.replayssm_g,
        replayssm_beta=layer_cache.replayssm_beta,
        replayssm_ring_indices=getattr(fm, "replayssm_ring_indices", None),
        replayssm_track_indices=getattr(fm, "pending_track_indices", None),
        replayssm_steps_to_track=getattr(fm, "pending_steps_to_track", None),
        pad_slot_id=-1,
    )
    return out  # [B, S, H] BF16 ND
```

### 4.3 Verify 后提交钩子（`AscendKDAHybridLinearAttnBackend.update_mamba_state_after_mtp_verify`）

根据是否愿意改造 20 行请求级元数据，提供**路径 A（推荐，极致性能）**与**路径 B（零调度器改动）**两种接入代码：

#### 路径 A：融合惰性提交（推荐 —— 稳态 0 额外 Commit Kernel，省 `55~150 us/层`）

```python
from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm
from sgl_kernel_npu.operators.mamba import conv_state_rollback

def update_mamba_state_after_mtp_verify_lazy(
    self,
    *,
    state_indices: torch.Tensor,          # [B] INT32
    accept_lens: torch.Tensor,            # [B] INT32 (含 bonus token, 1..S)
    need_immediate_flush_mask: torch.Tensor, # [B] bool（仅结束/抢占/需立即对外可见 Radix 节点的请求为 True）
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    ring_indices: torch.Tensor | None = None,
):
    # 1. 稳态继续解码的请求（need_immediate_flush_mask == False）：
    #    仅记录轻量元数据，ZERO NPU kernel launch！由下一轮 mega_recurrent_kda 在 UB 内顺手重放并提交！
    self.record_pending_replay_metadata(
        state_indices=state_indices,
        pending_acc=torch.where(need_immediate_flush_mask, 0, accept_lens),
        pending_track_indices=(
            torch.where(need_immediate_flush_mask, -1, mamba_track_indices)
            if mamba_track_indices is not None else None
        ),
        pending_steps_to_track=(
            torch.where(need_immediate_flush_mask, -1, mamba_steps_to_track)
            if mamba_steps_to_track is not None else None
        ),
    )

    # 2. 仅对结束 / 抢占 / 需立即发布 Radix 检查点的极少数请求，单次 5D 启动落盘全部 KDA 层！
    if need_immediate_flush_mask.any():
        flush_idx = need_immediate_flush_mask.nonzero(as_tuple=False).flatten()
        mamba_caches = self.linear_attn_backend.state_pool.get_speculative_mamba2_params_all_layers()
        f_slots = state_indices.index_select(0, flush_idx).to(torch.int32).contiguous()
        f_acc   = accept_lens.index_select(0, flush_idx).to(torch.int32).contiguous()
        f_ring  = ring_indices.index_select(0, flush_idx).to(torch.int32).contiguous() if ring_indices is not None else None
        f_trk   = mamba_track_indices.index_select(0, flush_idx).to(torch.int32).contiguous() if mamba_track_indices is not None else None
        f_tstep = mamba_steps_to_track.index_select(0, flush_idx).to(torch.int32).contiguous() if mamba_steps_to_track is not None else None

        commit_kda_replayssm(
            checkpoint_state=mamba_caches.temporal,          # [num_layers, R, N, 128, 128] FP32 或 BF16
            replayssm_rawv=mamba_caches.replayssm_rawv,      # [num_layers, R_ring, N, L, 128] BF16
            replayssm_rawk=mamba_caches.replayssm_rawk,      # [num_layers, R_ring, N, L, 128] BF16
            replayssm_g=mamba_caches.replayssm_g,            # [num_layers, R_ring, N, L, 128] FP32
            replayssm_beta=mamba_caches.replayssm_beta,      # [num_layers, R_ring, N, L]      FP32
            ssm_state_indices=f_slots,
            accept_lens=f_acc,
            ring_indices=f_ring,
            mamba_track_indices=f_trk,
            mamba_steps_to_track=f_tstep,
            null_block_id=-1,
        )
        # Conv state 归位到 [0:3] 供 Radix 缓存 / Prefill 复用
        conv_state_rollback(mamba_caches.conv[0], f_slots, f_acc - 1, draft_token_num=self.draft_token_num)
```

#### 路径 B：标准 2-Phase 接入（零调度器改造，15 行直接替代 `move_intermediate_cache_kda`）

若暂时不想在调度器里跟踪 `pending_ssm_accepted`：
1. Verify 阶段调用 `mega_recurrent_kda` 时，`pending_conv_accepted` 与 `pending_ssm_accepted` 恒传全 0 张量（`zeros_like(state_indices)`）；
2. 在 `AscendKDAHybridLinearAttnBackend.update_mamba_state_after_mtp_verify` 中，将原来的 `move_intermediate_cache_kda(...)` 直接替换为一次 `commit_kda_replayssm(...)`（全 `B` 批量 5D 启动）+ `conv_state_rollback(...)` 即可，同样立省 **87.5%** KDA 状态显存！

---

### 4.4 NPUGraph 捕获与共享内存池规范

1. **输入缓冲静态化**：SGLang 在捕获 `bs` 对应的 NPUGraph 时，为每个 `bs` 准备静态 NPU buffer：
   - `mamba_cache_indices` (`[bs]` INT32，无效行填 `-1`)
   - `pending_conv_accepted` (`[bs]` INT32，无效行填 `0`)
   - `pending_ssm_accepted` (`[bs]` INT32，无效行填 `0`)
   - 若启用 `extra_buffer` Radix 延后提交：`pending_track_indices` (`[bs]` INT32，默认 `-1`) 与 `pending_steps_to_track` (`[bs]` INT32，默认 `-1`)
   - 每次 Replay 前只需 `copy_()` 更新这几个 `< 4 KB` 的整型元数据，**无需重新捕获 NPUGraph**（即使每条请求的 `acc` 每轮动态变化、`0..S` 任意组合，图内全部动态读取 `num_accepted_tokens[b]` 完好运行！）。
2. **零常驻工作区显存（`0.00 MB`）**：`mega_recurrent_kda` 瞬时工作区直接走 PyTorch `NPUCachingAllocator`，在任意升序/降序多 `bs` 共享 `graph_pool_handle()` 下均已实机验证 `0.00e+00` bit-exact，与 MLP / MLA 共享池，**SGLang 无需改动显存池管理**。

---

## 5. 边界条件与验证清单

| 边界场景 | 内核行为 | SGLang 侧要求 |
| :--- | :--- | :--- |
| **Prefill 后首次 Verify（Round 0）** | `num_accepted_tokens[b] == 0` -> 跳过 Phase R，直接从 `temporal[slot]` 起跑 Verify 并写 ring | Prefill 完成写 `temporal[slot]` 后将 `pending_replay_acc = 0` |
| **NPUGraph Padding 行** | `ssm_state_indices[b] <= pad_slot_id`（`-1`）-> 0 HBM 读、0 状态/ring 写、输出全 0 | 填充槽填 `-1`（`pad_slot_id=-1`） |
| **纯 Decode（`S == 1`）** | 支持 `S = 1`；Phase V 直接跳过 Pass 2 并写 1 步 ring（或直接关 ReplaySSM 走旧单槽） | `L` 保持 `8` 的倍数即可（`L = 8`） |
| **超长验证窗（`S = 9..16`, `L = 16`）** | Phase R 自动按 `REPLAY_CHUNK = 8` 分块加载并连续重放，零 UB 溢出 | `L % 8 == 0` 且 `S <= L <= 64` |
| **分离 Request-Scoped Ring** | 传入 `replayssm_ring_indices` 时按 `ring_idx` 读写 4 个 ring 张量（`ring_idx < 0` 跳过） | `state_pool.replayssm_request_ring=True` 时透传即可 |
| **Radix `extra_buffer` 跨间隔快照** | Phase R 在 `r == steps_to_track[b]` 时异步写 `64 KB` 到 `temporal[track_slot]` | 若需当轮立刻对外可见，对该请求走 `commit_kda_replayssm` 并清零 `pending_replay_acc` |
| **与旧调用方共存** | `replayssm_rawv=None` 自动零开销走旧 Snapshot-All（`pad_slot_id=0`） | 旧测试与旧后端 0 改动直接兼容 |

---

## 6. Ascend 950DT 实机验证与 18-Shape 性能实测

> **精度与编译审计**（Ascend 950DT_9572，28 AIC / 56 AIV，NPU 7）：
> - **SASS 审计**：`TOTAL_S95_SPILLS = 0`，全部 5 个 SIMD VF（含新增 `rec_replay_step_vf`）**`Stack size = 0 bytes`**；`RecurrentUBPlan = 255.50 KB <= 256 KB`、`CommitReplayUBPlan = 209.50 KB <= 256 KB`。
> - **11/11 多轮 Bit-Exact 回归（`test_mega_kda_replayssm.py`）**：3 轮连续 Verify + 5D 多层 `commit_kda_replayssm` + Radix `track_slot` + `PAD_SLOT_ID=-1` + 分离 `ring_indices` + `S=1` + `S=12/L=16` 多块 + NPUGraph，相对 Snapshot-All **全部 `0.00e+00` 位精确一致**，常驻独占显存 **`0.0000 MB`**。
> - **40/40 历史全量回归（`test_mega_kda_cce.py`）**：全部通过，零回归。

### 18-Shape 实测性能对比（Ascend 950DT NPU 7，Full-ND 权重，`H=7168, S=8, L=8, D=128`，两级低秩 `output_gate`）

> 对比口径：`CB(NZ)` 为 `cannbot-dsl`（强制 `FRACTAL_NZ`）；`v5-Snap` 为 MegaKDA v5 Snapshot-All（Full-ND）；`Rep(a=0/4/8)` 为 MegaKDA v5 融合惰性 ReplaySSM（Full-ND，分别对应上一轮接受 `0 / 4 / 8` token）；`Path B 2-Phase` = `Rep(a=0) + Commit1L(a=4)`。

| Shape | CB Graph (NZ) | v5-Snap (ND) | Rep `a=0` (Verify) | **Rep `a=4` (稳态 ND)** | Rep `a=8` (满接受 ND) | **Rep E2E `a=4`** | Commit 1L (`a=4`) | Path B (2-Phase) | **Path A vs Path B** | **Path A vs CB** | **Path A vs v5** |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TP16-mb1` | 123.3 | 55.9 | 57.2 | **61.9** | 66.8 | **73.3** | 15.4 | 72.6 | **`-10.8 us`** | **1.99x** | 0.90x |
| `TP16-mb2` | 162.7 | 93.4 | 89.6 | **98.7** | 108.3 | **110.5** | 19.4 | 109.0 | **`-10.2 us`** | **1.65x** | 0.95x |
| `TP16-mb4` | 215.7 | 147.3 | 136.7 | **148.5** | 166.4 | **162.5** | 28.0 | 164.8 | **`-16.2 us`** | **1.45x** | 0.99x |
| `TP16-mb8` | 366.0 | 259.8 | 218.2 | **257.0** | 285.2 | **267.0** | 47.1 | 265.4 | **`-8.4 us`** | **1.42x** | **1.01x** |
| `TP16-mb16` | 658.6 | 479.9 | 385.5 | **419.5** | 483.3 | **465.9** | 86.0 | 471.5 | **`-52.0 us`** | **1.57x** | **1.14x** |
| `TP16-mb32` | 1434.9 | 932.3 | 714.6 | **772.4** | 893.7 | **827.9** | 161.0 | 875.6 | **`-103.2 us`** | **1.86x** | **1.21x** |
| `TP8-mb1` | 112.7 | 64.6 | 67.8 | **72.4** | 77.3 | **84.7** | 16.5 | 84.4 | **`-12.0 us`** | **1.56x** | 0.89x |
| `TP8-mb2` | 171.6 | 97.9 | 97.5 | **106.5** | 115.9 | **120.5** | 19.6 | 117.1 | **`-10.6 us`** | **1.61x** | 0.92x |
| `TP8-mb4` | 227.7 | 158.8 | 142.8 | **161.2** | 179.9 | **174.1** | 28.0 | 170.8 | **`-9.6 us`** | **1.41x** | 0.99x |
| `TP8-mb8` | 392.4 | 259.7 | 222.4 | **251.8** | 287.2 | **269.2** | 47.4 | 269.8 | **`-17.9 us`** | **1.56x** | **1.03x** |
| `TP8-mb16` | 669.0 | 494.6 | 384.8 | **434.2** | 500.8 | **464.3** | 86.3 | 471.1 | **`-36.9 us`** | **1.54x** | **1.14x** |
| `TP8-mb32` | 1309.8 | 955.8 | 714.7 | **822.4** | 953.3 | **834.8** | 160.9 | 875.7 | **`-53.3 us`** | **1.59x** | **1.16x** |
| `TP4-mb1` | 142.3 | 96.1 | 94.6 | **100.2** | 103.8 | **111.6** | 16.3 | 110.9 | **`-10.7 us`** | **1.42x** | 0.96x |
| `TP4-mb2` | 180.1 | 121.5 | 133.2 | **126.7** | 136.5 | **140.5** | 19.2 | 152.4 | **`-25.7 us`** | **1.42x** | 0.96x |
| `TP4-mb4` | 249.3 | 172.4 | 155.1 | **173.5** | 189.7 | **197.4** | 27.9 | 183.0 | **`-9.5 us`** | **1.44x** | 0.99x |
| `TP4-mb8` | 397.8 | 317.9 | 252.8 | **278.2** | 304.0 | **293.0** | 47.4 | 300.2 | **`-22.0 us`** | **1.43x** | **1.14x** |
| `TP4-mb16` | 675.6 | 552.9 | 416.5 | **466.3** | 541.0 | **489.4** | 85.7 | 502.2 | **`-35.9 us`** | **1.45x** | **1.19x** |
| `TP4-mb32` | 1367.8 | 1086.9 | 742.2 | **867.2** | 1004.1 | **1105.6** | 161.1 | 903.4 | **`-36.2 us`** | **1.58x** | **1.25x** |

- **全量 18-Shape 几何均值汇总（v5.3 实测）**：
  - **Full-ND**：`Rep(a=0)` **`1.70x`** vs CB；**`Rep(a=4)` 稳态 `1.55x`** vs CB（`1.41x–1.99x`）；**`Rep E2E(a=4)` `1.40x`** vs CB；`Rep(a=8)` 满接受 **`1.39x`** vs CB。
  - **FRACTAL_NZ**：`Rep(a=0)` **`1.74x`** vs CB；**`Rep(a=4)` 稳态 `1.55x`** vs CB（`TP16-mb32` `766.2 us / 1.87x`、`TP8-mb32` `813.1 us / 1.61x`）；**`Rep E2E(a=4)` `1.40x`** vs CB。
  - **路径 A（融合惰性）vs 路径 B（2-Phase）**：即使在 v5.3 `Commit1L` 经三槽预取提速 `25.4%`（`215.7 -> 161.0 us`）后，**路径 A 依然在 18/18 全部完胜路径 B**（`TP16-mb32` 每层再省 **`103.2 us`**，69 层单步再省 **`7.1 ms`**），且 Full-ND 与 FRACTAL_NZ 差距缩至 **`0.5%`**（`1.005x`）！
  - **大 batch 即使 100% 满接受（`acc=8` = 16 步递推）仍全面快于 v5 Snapshot-All**：`TP16-mb32` `893.7 vs 932.3 us`、`TP8-mb32` `953.3 vs 955.8 us`、`TP4-mb32` `1004.1 vs 1086.9 us`（快 `83 us`），同时 KDA 状态显存直降 **87.5%**（FP32）/ **93.75%**（BF16）！
- 原始实测 JSON：`benchmarks/megakda_cce_replayssm_nd.json` · `benchmarks/megakda_cce_replayssm_nz.json`。

### 6.1 v5.3 解耦 BF16/FP32 状态实机性能对比（Ascend 950DT NPU 7，无降频 NPUGraph，Full-ND `ext=1`）

| 测试场景 | v5.1 FP32 | v5.2 FP32 | **v5.3 FP32** | **FP32 vs v5.1** | v5.2 BF16 | **v5.3 BF16** | **BF16 vs v5.2** | **v5.3 BF16 vs FP32** | **v5.3 FP32c+BF16r** |
| :--- |---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TP16_mb1_Replay_a4` | `62.5 us` | `62.4 us` | **`62.3 us`** | **`-0.40%`** | `63.6 us` | **`63.1 us`** | **`-0.71%`** | `+1.36%` | `62.7 us` |
| `TP16_mb8_Replay_a4` | `250.1 us` | `252.7 us` | **`247.6 us`** | **`-1.00%`** | `261.4 us` | **`251.8 us`** | **`-3.68%`** | `+1.70%` | `252.1 us` |
| `TP16_mb32_Replay_a4` | `777.0 us` | `781.1 us` | **`759.9 us`** | **`-2.19%`** | `786.8 us` | **`754.6 us`** | **`-4.10%`** | **`-0.70%`** | **`758.9 us`** |
| `TP8_mb1_Replay_a4` | `72.9 us` | `73.8 us` | **`71.6 us`** | **`-1.84%`** | `74.6 us` | **`73.3 us`** | **`-1.76%`** | `+2.32%` | **`71.7 us`** |
| `TP8_mb8_Replay_a4` | `253.1 us` | `261.4 us` | **`252.2 us`** | **`-0.39%`** | `264.4 us` | **`258.7 us`** | **`-2.18%`** | `+2.59%` | `259.5 us` |
| `TP8_mb32_Replay_a4` | `801.1 us` | `798.7 us` | **`787.2 us`** | **`-1.73%`** | `830.1 us` | **`799.6 us`** | **`-3.67%`** | `+1.58%` | `803.3 us` |
| `TP4_mb8_Replay_a4` | `280.0 us` | `280.3 us` | **`276.4 us`** | **`-1.28%`** | `285.5 us` | **`274.5 us`** | **`-3.87%`** | **`-0.70%`** | `277.0 us` |
| `TP4_mb32_Replay_a4` | `828.2 us` | `833.5 us` | **`825.5 us`** | **`-0.33%`** | `848.1 us` | **`828.1 us`** | **`-2.35%`** | `+0.32%` | `834.7 us` |
| `TP16_mb8_Legacy` | `258.2 us` | `258.3 us` | **`258.8 us`** | `+0.23%` | `296.4 us` | **`277.2 us`** | **`-6.47%`** | `+7.11%` | `278.4 us` |
| `TP8_mb8_Legacy` | `261.9 us` | `262.1 us` | **`261.5 us`** | **`-0.18%`** | `301.4 us` | **`283.4 us`** | **`-5.97%`** | `+8.39%` | `284.1 us` |
| `Commit69L_TP16_B16` | `455.7 us` | `455.5 us` | **`336.9 us`** | **`-26.07%`** | `435.3 us` | **`344.3 us`** | **`-20.91%`** | `+2.20%` | `344.7 us` |
| `Commit69L_TP8_B64` | `3725.4 us` | `3728.4 us` | **`2631.6 us`** | **`-29.36%`** | `3503.6 us` | **`2691.6 us`** | **`-23.17%`** | `+2.28%` | `2691.8 us` |

- **结论**：v5.3 借助零额外 Pass 融合 + `PK_B32` 无 `VDINTLV` 4 路软件流水 + `Conv1D` 寄存器舍入 + 5D Commit 三槽预取 + 代码体减半（`-51%`），**FP32 在 11/12 场景反超 v5.1**（ReplaySSM `-0.33% ~ -2.19%`，69 层 Commit **`-26.1% ~ -29.4%`**），**BF16 在 12/12 场景全面击败 v5.2**（ReplaySSM `-0.71% ~ -4.10%`，Legacy `-6.0% ~ -6.5%`，69 层 Commit **`-20.9% ~ -23.2%`**），且跨版本 v5.3 vs v5.2 全模式全 dtype 保持 **`0.00e+00` 逐位一致**！原始实测 JSON：`benchmarks/megakda_v53_bf16_fp32_bench.json`。
