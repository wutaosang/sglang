# `mega_recurrent_kda` & `commit_kda_replayssm`（CCE Ascend 950）

## 算子功能

在 Ascend 950（`ARCH35` / `dav-3510`）上以单次融合 1C:2V CCE Mega-Kernel 执行 KDA Decode / MTP 验证全流程，支持 **BF16 (W16A16)** 与 **v6.0 MXFP8 (W8A8, `F8_E4M3` + OCP `E8M0` block-32 scale，ND / `FRACTAL_NZ` 全支持)** 混合精度：
`[可选片上 AIV 动态 MXFP8 量化] -> QKV 投影 -> 因果 Conv1D+SiLU (K=4) & conv_state 更新 -> Decay (Fa->Fb) & Beta -> [可选融合低秩 Gate Ga->Gb] -> [可选融合惰性 ReplaySSM] -> Recurrent KDA & recurrent_state 更新 -> RMSNorm + OutputGate -> [可选片上 MXFP8 量化] -> O_proj`。

支持三种状态模式：
1. **标准 SGLang ReplaySSM 模式**（传入 `replayssm_rawv / rawk / g / beta`）：每请求仅占 **1 槽 `recurrent_state`**（状态池省 **87.5%–93.75%**），在单核 UB 内融合上一轮 `num_accepted_tokens` 步重放 + 1 次异步提交 + 本轮 0 快照 Verify + `~8 KB` ring 写出，稳态零额外 commit kernel。
2. **v5.7 非 ReplaySSM 双池零拷贝模式（方案 B）**（`replayssm_rawv=None`，传入 `initial_state_source` + `initial_state_indices` 且 `recurrent_state` 可直接为 5D `[R_int, L>=S, N, 128, 128]`）：直接只读 `cache.temporal[mamba_cache_indices]`、按二维独立步长写回 5D `cache.intermediate_ssm[intermediate_state_indices, 0:S]`，彻底消灭 3 处 `aclnnIndexSelect` 拷贝、`view(-1)` 连续性约束与外部 `Cast`（支持全部 4 种 `{FP32,BF16}²` 解耦精度），`pad_slot_id` 自动默认 `-1`（`0` 号槽为合法活跃槽）。
3. **传统 4D 单池 Snapshot-All 模式**（`replayssm_rawv=None`, `initial_state_source=None`, 4D `recurrent_state`）：100% 向后兼容 `cannbot-dsl` 与历史调用方（`pad_slot_id` 默认 `0`；若传含 `0` 的真实槽位需显式传 `pad_slot_id=-1`）。

## 函数签名

### 1. `mega_recurrent_kda`

```python
from sgl_kernel_npu.operators.attention.kda import mega_recurrent_kda

output = mega_recurrent_kda(
    hidden_states: torch.Tensor,                             # 3D [B, S, H] 或 2D [T, H] BF16 ND；MXFP8 模式下亦可直接传预量化 F8_E4M3 + hidden_states_scale
    qkv_projection_weight: torch.Tensor,                     # [3*P, H]（或整块 [3*P_total, H]）BF16 或 F8_E4M3（ND 或 FRACTAL_NZ，自动检测）
    decay_projection_a_weight: torch.Tensor,                 # [128, H]  BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    decay_projection_b_weight: torch.Tensor,                 # [P, 128]（或整块 [P_total, 128]）BF16（MXFP8 模式下仍保持 BF16，ND/NZ 独立可选）
    beta_projection_weight: torch.Tensor,                    # [N, H]（或整块 [N_total, H]）BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    output_gate_projection_weight: Optional[torch.Tensor],   # [P, H]    BF16 ND/NZ（传 output_gate 或低秩 gate_a/b 时可传 None；MXFP8 仅支持 output_gate 或低秩 gate_a/b）
    output_norm_weight: torch.Tensor,                        # [128]     FP32 或 BF16 ND（v5.8 零拷贝支持 BF16）
    output_projection_weight: torch.Tensor,                  # [H, P]（或整块 [H, P_total] / strided ND）BF16 或 F8_E4M3（ND 或 FRACTAL_NZ）
    conv1d_weight: torch.Tensor,                             # [3*P,1,4] / strided [3,N,4,128] / [3,N,128,4] / [4,3*P] / [3,4,128] BF16 或 FP32 ND（v5.9 支持 FP32）
    conv_state: torch.Tensor,                                # [C, L_conv>=S+2, 3*P] BF16 或 FP32 ND (in-place，支持非连续 stride(0) / 切片 / 整块 3*P_total)
    recurrent_state: torch.Tensor,                           # 4D [R, N, 128, 128] 或 5D [R_int, L>=S, N, 128, 128] FP32 或 BF16 ND (in-place)
    conv_state_indices: torch.Tensor,                        # [<=B]     INT32/INT64（v5.9 原生 int64 零 Cast + OOB 核内保护 + 短索引）
    ssm_state_indices: torch.Tensor,                         # [<=B] (ReplaySSM 或 5D) 或 [<=B*S] (4D) INT32/INT64
    conv_num_accepted_tokens: Optional[torch.Tensor],        # [<=B]     INT32/INT64 或 None（None 默认全 1）
    num_accepted_tokens: Optional[torch.Tensor],             # [<=B]     INT32/INT64 或 None（None -> ReplaySSM 默认 0，Legacy 默认 1）
    A_log: torch.Tensor,                                     # [N] 或 [1,1,N,1]（或整块 [N_total]）FP32 或 BF16
    dt_bias: torch.Tensor,                                   # [N, 128] / [N*128] / [1,1,N,128]（或整块 [N_total, 128]）FP32 或 BF16
    scale: float,
    lower_bound: float,                                      # [-5.0, 0.0]
    rms_norm_eps: float = 1e-5,
    output_gate: Optional[torch.Tensor] = None,              # 可选外部预计算 BF16 gate ([B,S,P] / [T,P] / [B,S,N,128])
    replayssm_rawv: Optional[torch.Tensor] = None,           # [R_ring, N, L, 128] BF16 (in-place, L%8==0 & L>=S)
    replayssm_rawk: Optional[torch.Tensor] = None,           # [R_ring, N, L, 128] BF16 (in-place)
    replayssm_g: Optional[torch.Tensor] = None,              # [R_ring, N, L, 128] FP32 (in-place)
    replayssm_beta: Optional[torch.Tensor] = None,           # [R_ring, N, L]      FP32 (in-place)
    replayssm_ring_indices: Optional[torch.Tensor] = None,   # [<=B] INT32/INT64（可选独立 ring 槽；None 复用 ssm_state_indices）
    replayssm_track_indices: Optional[torch.Tensor] = None,  # [<=B] INT32/INT64（可选 Radix extra_buffer track 槽）
    replayssm_steps_to_track: Optional[torch.Tensor] = None, # [<=B] INT32/INT64（可选 0..acc-1 跨边界步号；<0 跳过）
    pad_slot_id: Optional[int] = None,                       # None -> ReplaySSM / 双池 Scheme B / 5D 默认 -1；旧 4D 单池默认 0
    initial_state_source: Optional[torch.Tensor] = None,     # [R_src, N, 128, 128] FP32 或 BF16 只读初态源（仅非 ReplaySSM）
    initial_state_indices: Optional[torch.Tensor] = None,    # [<=B] INT32/INT64（指向 initial_state_source，含 0，<=pad_slot_id 跳过）
    head_start: Optional[int] = None,                        # v5.8 多 Head-Group 零拷贝起始 head 号
    head_end: Optional[int] = None,                          # v5.8 多 Head-Group 零拷贝结束 head 号（N = head_end - head_start <= 96）
    output_gate_a_weight: Optional[torch.Tensor] = None,     # v5.9/v6.0 低秩 Gate 第一级 [r, H] BF16 或 F8_E4M3（ND/NZ 独立可选，r%16==0）
    output_gate_b_weight: Optional[torch.Tensor] = None,     # v5.9/v6.0 低秩 Gate 第二级 [P, r]（或整块 [P_total, r]）BF16（MXFP8 模式下保持 BF16，ND/NZ 独立可选）
    query_start_loc: Optional[torch.Tensor] = None,          # v5.9 Stage 2 [B_act+1] INT32/INT64 核内有效长度与 2D ragged 映射
    seq_len: Optional[int] = None,                           # v5.9 Stage 2 2D hidden_states [T, H] 步长 S
    qkv_projection_weight_scale: Optional[torch.Tensor] = None,     # v6.0 MXFP8: [3*P, H//32] 或 [3*P, H//64, 2] uint8 / float8_e8m0fnu
    decay_projection_a_weight_scale: Optional[torch.Tensor] = None, # v6.0 MXFP8: [128, H//32] 或 [128, H//64, 2] uint8 / float8_e8m0fnu
    beta_projection_weight_scale: Optional[torch.Tensor] = None,    # v6.0 MXFP8: [N, H//32] 或 [N, H//64, 2] uint8 / float8_e8m0fnu
    output_projection_weight_scale: Optional[torch.Tensor] = None,  # v6.0 MXFP8: [H, P//32] 或 [H, P//64, 2] uint8 / float8_e8m0fnu
    output_gate_a_weight_scale: Optional[torch.Tensor] = None,      # v6.0 MXFP8: [r, H//32] 或 [r, H//64, 2] uint8 / float8_e8m0fnu（使用低秩 gate_a 时必传）
    hidden_states_scale: Optional[torch.Tensor] = None,             # v6.0 可选预量化输入 scale: [B, S, H//32] / [T, H//32]（支持尾维 [..., H//64, 2]）；None 时由片上 64 AIV 零开销动态量化 BF16 hidden_states
    mx_quant_scale_alg: int = 0,                                    # v6.0 MXFP8 动态量化 scale 舍入策略: 0=OCP/PyTorch rint (floor, 对齐 npu_dynamic_mx_quant), 1=ceil
    *,
    impl: str = "auto",
) -> torch.Tensor                                            # [B, S, H] 或 [T, H] BF16 ND（即使输入为预量化 F8_E4M3，输出恒为 BF16）
```

### 2. `commit_kda_replayssm`（多层级伴随提交 / 退出落盘算子）

```python
from sgl_kernel_npu.operators.attention.kda import commit_kda_replayssm

commit_kda_replayssm(
    checkpoint_state: torch.Tensor,                    # [num_layers, R, N, 128, 128] 或 [R, N, 128, 128] FP32 或 BF16 (in-place)
    replayssm_rawv: torch.Tensor,                      # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] BF16
    replayssm_rawk: torch.Tensor,                      # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] BF16
    replayssm_g: torch.Tensor,                         # [num_layers, R_ring, N, L, 128] 或 [R_ring, N, L, 128] FP32
    replayssm_beta: torch.Tensor,                      # [num_layers, R_ring, N, L]      或 [R_ring, N, L]      FP32
    ssm_state_indices: torch.Tensor,                   # [B_flush] INT32/INT64（v5.9 原生 int64 零 Cast）
    accept_lens: torch.Tensor,                         # [B_flush] INT32/INT64
    ring_indices: Optional[torch.Tensor] = None,       # [B_flush] INT32/INT64
    mamba_track_indices: Optional[torch.Tensor] = None,# [B_flush] INT32/INT64
    mamba_steps_to_track: Optional[torch.Tensor] = None,# [B_flush] INT32/INT64
    null_block_id: int = -1,
    *,
    impl: str = "auto",
) -> None
```

## v6.0 MXFP8 (W8A8) 混合精度契约

1. **自动触发条件**：当 `qkv_projection_weight.dtype == torch.float8_e4m3fn` 时自动派发至 MXFP8 零溢出特化变体（`mxfp8_ext1_{nz,nd}` / `mxfp8_lr_{nz,nd}`）；BF16 路径完全不受影响。
2. **混合权重组合（精确匹配生产 Layer-0 353 MiB/层、59 层 20.34 GiB 规格）**：
   - **MXFP8 (`torch.float8_e4m3fn` + E8M0 scale)**：`qkv_projection_weight`（拼接 `[3*P, H]`，支持 `head_start/head_end` 整块 `[3*P_total, H]`）、`output_projection_weight`（`[H, P]` / 整块 `[H, P_total]`）、`decay_projection_a_weight`（`[128, H]`）、`output_gate_a_weight`（`[r, H]`）、`beta_projection_weight`（`[N, H]` / `[N_total, H]`）。
   - **BF16（保持高精度，无需 scale）**：`decay_projection_b_weight`（`[P, 128]`）、`output_gate_b_weight`（`[P, r]`）；两者各自**独立支持 ND 或 `FRACTAL_NZ`**（与 MXFP8 主权重格式完全解耦）。
   - **Scale 格式**：支持 `torch.uint8` 或 `torch.float8_e8m0fnu`（OCP/PyTorch 默认 `2^(u8 - 127)`，对齐 `torch_npu.npu_dynamic_mx_quant(axis=-1, round_mode="rint", dst_type=24)`），兼容 2D `[Out, In//32]` 与 CANN 原生 3D `[Out, In//64, 2]`。
   - **权重排布**：MXFP8 权重同时支持原生 **ND** 与 **`FRACTAL_NZ`**（`torch_npu.npu_format_cast(w, 29)`），ND 与 NZ 数值 **`0.00e+00` 逐位一致**；推荐部署 `FRACTAL_NZ` 以获最大提速。
   - **激活输入**：可直接传入常规 **BF16 `hidden_states`**（核内 64 AIV 通过 `vmxfp4v2` / `vcvt.bf16.f8e4m3` 与 `npu_dynamic_mx_quant` 0 字节偏差动态量化，兼容 2D ragged `query_start_loc`），或直接传入上游 RMSNorm 预量化的 **F8_E4M3 `hidden_states` + `hidden_states_scale`** 省去入口量化。输出恒为 **BF16**。
3. **Workspace 查询**：`get_workspace_bytes(B, S, N, has_ext_gate=False, gate_rank=0, is_mxfp8=False, H=0)` 支持查询 MXFP8 模式的瞬态 workspace 字节数（全部来自 PyTorch `NPUCachingAllocator`，常驻独占显存恒为 `0 B`）。

## 状态 Dtype 解耦、真实槽位索引、`num_accepted_tokens` 语义与同步诊断（v5.2–v6.0）

1. **状态张量独立解耦**：`conv_state`（`BF16` / `FP32`）、`recurrent_state` / `checkpoint_state`（`FP32` / `BF16`）与 `initial_state_source`（`FP32` / `BF16`）全部独立解耦，适配 SGLang `--mamba-ssm-dtype` 与 MambaPool 独立池分配（零额外 `Cast`）。
2. **真实槽位索引与 5D `intermediate_ssm`（v5.7）**：
   - 内核唯一槽位跳过规则为 `is_valid_slot(slot, pad_slot_id) := (slot >= 0) && (slot > pad_slot_id)`，对 `conv_state_indices` / `initial_state_indices` / `ssm_state_indices` 的槽位号无任何 `i+1` 或单调连续假设；`pad_slot_id=-1`（方案 B / 5D / ReplaySSM 默认值）下 **`0` 号槽是完全合法的活跃槽位**。
   - 5D `recurrent_state`（`[R_int, L>=S, N, 128, 128]`）配 `[B]` `ssm_state_indices` 按独立二维步长 `slot * stride_rec_slot + t * stride_rec_step` 写回，彻底免除 `view(-1, N, D, D)` 连续性依赖与 `[B*S]` 索引构造。
3. **`num_accepted_tokens` 与 `conv_num_accepted_tokens` 语义**：
   - **ReplaySSM 模式 `num_accepted_tokens[b]`**：`<= 0` = 跳过 Phase R（0 步重放，直接从 `recurrent_state[slot]` 起跑 Verify，用于 Prefill 后首轮或显式 `commit_kda_replayssm` 后）；`k ∈ [1..L]` = 重放上一轮 ring 的 `k` 步 `0..k-1` 并异步提交 $S_k$（`> L` 安全钳制为 `L`）。**`0` 与 `1` 严格不同**。
   - **Legacy 模式 `num_accepted_tokens[b]`**：`<= 1` 读 `ssm_state_indices[b, 0]`，`k >= 2` 读 `ssm_state_indices[b, min(k-1, S-1)]`。
   - **`conv_num_accepted_tokens[b]`（双模式一致）**：`<= 1` 滑窗起点 `off = 0`，`k >= 2` 起点 `off = min(k - 1, L_conv - 3)`。
3. **同步 Host 参数诊断**：所有 `dtype / shape / device / format / 32B alignment` 检查均在核函数入队前同步完成，即使 `TASK_QUEUE_ENABLE=2` 也立即抛出带明确张量名与 `got` 类型的 `RuntimeError`。
4. **零 `intermediate_ssm` 完整可运行样例**：见 `examples/example_replayssm_no_intermediate.py`。

详细 SGLang 接入指南、全生命周期状态机与 NPUGraph 规范见 [SGLANG_REPLAYSSM_INTEGRATION.md](../../../../SGLANG_REPLAYSSM_INTEGRATION.md)。

## 环境变量

- `SGL_MEGA_KDA_CCE_SO`：显式指定 `libmega_kda_cce.so` 路径。
- `MEGAKDA_NUM_AI_CORES`：覆盖自动查询的 AIC 核数（默认自动适配设备与 `torch.npu.set_stream_limit` 配额）。
- `MEGAKDA_MAX_GROUP_ROWS`：覆盖自适应 batch-group 行数上限（`128..8192`）。
