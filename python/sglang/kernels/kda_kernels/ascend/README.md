# 融合 KDA verify 大算子（Ascend）

将 CANNBot-DSL 样例 `mega_recurrent_kda`（S=4/6/8 适配版）并入 sglang 算子目录，
并接入 GLM-CSA / GLM-5 的 **target-verify** 路径。

## 文件

| 路径 | 作用 |
|---|---|
| `kernels/kda_kernels/ascend/mega_recurrent_kda.py` | CANNBot-DSL 算子本体（支持 S=4/6/8） |
| `kernels/kda_kernels/ascend/__init__.py` | Facade：覆盖判断、权重准备、启动 |
| `srt/models/glm5_next.py` | `_try_fused_verify` / `_prepare_mega_kda` 接入点 |
| `test/kernels/test_mega_recurrent_kda_ascend.py` | 契约测试 |

目录遵循工程既有约定：`kernels/kda_kernels/` 放实现，`kernels/ops/attention/kda_*.py`
放 facade。NPU 侧 facade 直接放在算子旁边，因为它不会在 CUDA 上运行。

## 为什么只覆盖 verify

算子会**完整计算 S 个 proposal token 且不截断输出**，所以：

| 阶段 | 每请求 token 数 | 是否可用 |
|---|---|---|
| prefill | 变长 | 否 |
| decode | 1 | 否（补齐到 4 会浪费 3/4 算力） |
| **target verify** | `draft_token_num` = 4 / 6 / 8 | **是** |

GLM-5 MTP cookbook 实际使用 `--speculative-num-draft-tokens 4`（num-steps 3）
与 `6`（num-steps 5），DSpark 使用 8——正好是本算子支持的三个宽度。

## 数据流契约

```
Glm5NextLinearAttention.forward(hidden_states[B*S, H])
  └─ _try_fused_verify                     <- 在任何 CP interleave 之前
       ├─ covered()             静态闸门，False 则走原链路
       ├─ mega_kda.run_verify()
       │    ├─ 权重取自 _weights_cache（FRACTAL_NZ，只构建一次）
       │    ├─ recurrent_pool = intermediate_ssm[slot, S, N, V, K] -> [R, N, V, K]
       │    ├─ ssm_indices    = slot * S + step
       │    └─ 算子把每步快照写回 intermediate_ssm
       └─ 返回 [B*S, H]（输出投影已包含在内）
```

**状态写回目标很关键**：verify 必须写入 `intermediate_ssm`，而不是活的
`ssm_states` 池。原因是 `update_mamba_state_after_mtp_verify` 在拒绝采样后
要靠这些快照回滚到已接收前缀。算子要求的扁平 `[R, N, V, K]` 池，与
scratch 的 `[spec_slots, S, N, V, K]` 在物理上同构——把 slot/step 两轴压平即可。

## 回退条件

以下情况全部返回 `None`，调用方继续走原链路，行为不变：

- 不是 target-verify 阶段，或缺少 `spec_info.draft_token_num`
- ragged verify 布局（token 按请求打散）
- 启用了 attention CP（会重排 token 行）
- `hidden_size != 7168`、头数不在 {6,12,24}、head_dim != 128、conv 宽度 != 4
- `lower_bound is None`、输入非 BF16、行数不是 S 的整数倍
- `intermediate_ssm` 非 FP32、conv 池非 BF16
- 启动时任何异常 → 该层锁定 `_mega_kda_enabled = False` 并打日志

`_prepare_mega_kda` 与 `_prepare_fused_decode` 一起在 `post_load_weights` 中执行，
因此重新加载权重时会重建 NZ 权重；准备失败只禁用该层，不会导致加载失败。

## S=4/6/8 适配要点

算子原本写死 `S=8`。S 同时影响三处语义，必须分开处理：

1. **请求步长**：`local_row = local_batch * S + token`、`base = batch_index * S`、
   快照索引 `indices[batch*S + S-1]`
2. **块高换算**：`main_rows` / `publish_rows` 是 token 行数，请求数应除以 **S**
   （原代码写死 `// 8`）
3. **形状契约**：`rows = S * B` 是编译期表达式，按 S 各编译一份

### S=6 与 128 行 tile 的冲突

`128 % 6 ≠ 0`，"块高含整数个请求"与"块高=128"无法同时成立：

- **S=4/8**：128 行块天然装 32/16 个请求，走原 `aligned` 快速路径，行为不变
- **S=6**：禁用 `aligned` 快速路径（条件增加 `128 % S == 0`），
  改由 `_tile_rows` 取 S 对齐高度：96→90、128→126、256→252

### 状态池要求

`conv_state` 长度须满足 `L >= S + 2`（`CONV_KERNEL=4`）：S=4→6、S=6→8、S=8→10。
recurrent 池要求 `R >= B*S`。

## 远端实测（Ascend 950DT）

环境：容器 `sglang-zkk`，CANN 9.2.0，Python 3.12.15，`torch_npu 2.13.0`，
**`cannbotdsl 0.8.0`**，8 张 Ascend950DT。

### 已定位并修复的 API 差异（cannbotdsl 0.8.0）

样例 README 声明依赖 0.8.0，但实际 API 与样例源码使用的不是同一代，
导入期即报错：

| 症状 | 根因 | 修复 |
|---|---|---|
| `ImportError: cannot import name 'from_tensor'` | 0.8.0 无此符号 | `RingBuffer.next_*()` 已直接返回 `Tensor`；改用它 |
| `AttributeError: 'Tensor' object has no attribute 'type'` | `make_tensor` 要 `_Pointer`，拿到的是 `Tensor` | 用 `next_write(bare=True)` 取 `Storage`，再 `Storage.view(layout, data_format=...)` |
| `TypeError: Cannot evaluate truthiness of dynamic DSL integer` | `_batches_per_block` 里的 Python `if` 被内联进 `@jit` | 改为无分支纯算术 `rows // seq_len` |

改写规模：**65 处**调用点，统一模式
`from_tensor(X.next_write(), layout=L, data_format=F)`
→ `X.next_write(bare=True).view(L, data_format=F)`。

### 验证进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| Stage 1 | 导入、plan 全 S 路径、校验器行为 | ✅ 通过 |
| Stage 2 | 真实编译 + NPU 执行 + CPU golden 对比 | 🔄 进行中 |

Stage 1 结果：导入成功；`plan()` 在 S=4/6/8 × TP=4/8/16 × mb=1..32 全路径无异常，
块高均为 S 的整数倍；校验器正确接受 S=4/6/8、拒绝 S=5 与 H=4096。

Stage 2 当前阻塞点：部分 schedule 类（`_Core32ProjectionSchedule`、
`MultiCoreSchedule`、`BackendSchedule` 等）读取 `self.seq_len` 但未赋值，
需在各自入口处由 `x.shape[0] // conv_accepted.shape[0]` 推导。

## 待收口项（必须在 950 上完成）

- [ ] **完成 Stage 2**：编译通过并跑通 S=4/6/8 的 CPU golden 对比
      （容差 `atol=rtol=0.005`）
- [ ] **conv_state 布局**：算子按自身 slot 契约原地更新。后端池是
      `[pool, window, channels]`；需核对算子的 `conv_state_indices` +
      `conv_num_accepted_tokens` 语义是否与 `_fused_chain_verify_fn` 使用的
      宽度主序视图一致（后者传 `conv_states.transpose(-1, -2)`），
      否则此处需补同样的转置
- [ ] **output_gate 折叠精度**：GLM5 是两级（`g_a_proj` + `g_b_proj`），
      算子是单级 `[P,H]`，权重准备时折一次 `g_b @ g_a`；确认 bf16 舍入在容差内
- [ ] **S=6 性能**：块高 126/252 非 2 的幂，投影 wave 效率可能低于 S=8，需实测评测
- [ ] `intermediate_ssm` dtype 若被配置为 bf16（而非默认 FP32），该层会回退；
      如需支持，需转换出 FP32 scratch
