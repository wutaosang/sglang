# SGLang ReplaySSM `state_pool` (`MambaPool`) 自检与定界指南

> **用途**：直接发给 SGLang 侧开发/排查 Agent，用于 5 分钟内逐项核查 ReplaySSM 场景下 `state_pool` 的**内存生命周期、跨层共享边界、零拷贝原地写回、状态机语义与 NPUGraph 捕图显存归属**，并输出带行号与指针证据的自检报告。
>
> **关联算子**：`sgl_kernel_npu.operators.attention.kda.{mega_recurrent_kda, commit_kda_replayssm}`（MegaKDA-CCE v6.1.1 / v6.2+，已修复 `BUG-14` NPUGraph `recordStream` 捕图显存按层增长问题）。

---

## 一、核心架构铁律（先对齐正确设计）

在 ReplaySSM（`--enable-linear-replayssm-spec`）场景下，**既绝对不能“每次 forward 动态创建 `state_pool`”，也不能把持久化状态或 ReplaySSM Ring“全层共享同一块底层显存”**。

唯一正确的架构是：**服务启动时在 `MambaPool.__init__` 一次性静态预分配 1 个全局 `state_pool` 对象**，按张量生命周期严格区分“**每层独立切片**”与“**全层共享 1 块**”：

| 内存对象 | 正确分配方式 | 能否每步/每层重建？ | 能否全层共享 1 块显存？ | 根本原因 |
|---|---|---:|---:|---|
| **`temporal` (`recurrent_state`)** | 启动预分配 `[L_kda, num_slots, N, 128, 128]`（FP32/BF16），每层切片 `[layer_id]` | **绝对不能** | **绝对不能** | 每层隐藏态 $H_t^{(l)}$ 跨步独立演化；跨层共享立刻覆写毁精度。 |
| **`conv` (`conv_state`)** | 启动预分配 `[L_kda, num_slots, L_conv, 3P]`（BF16/FP32），每层切片 `[layer_id]` | **绝对不能** | **绝对不能** | 每层 Conv1D 滑窗跨步独立演化。 |
| **`replayssm_{rawv, rawk, g, beta}`（Ring）** | 启动预分配 `[L_kda, R_ring, N, L, D]`（`beta` 无 `D` 维），每层切片 `[layer_id]` | **绝对不能** | **绝对不能** | **Path B (2-Phase)**：需等全部 59/69 层 Verify + LM Head 采样得出 `accept_len` 后再统一 `commit` 全部层，共享 1 块则 Layer 1 立刻覆盖 Layer 0。<br>**Path A (融合惰性重放)**：第 $k$ 步 Layer $l$ 写的 Ring 要活到**第 $k+1$ 步 Layer $l$ 的 Phase R**，生命周期横跨一整步，更绝不能跨层共享！ |
| **`intermediate_ssm`** | ReplaySSM 下必须为 **`None`（0 字节，完全不分配）** | — | — | ReplaySSM 的目的就是消灭 `S×` 中间状态池（单层单请求省 `36 MB` FP32 / `18 MB` BF16）。 |
| **适配层私有临时拷贝池**（如 `cache[indices]` / `torch.empty` 局部状态） | **必须彻底删除（0 创建、0 拷贝）** | **严禁存在** | **严禁存在** | `mega_recurrent_kda` 通过索引参数对 `MambaPool` 原地零拷贝读写；任何临时拷贝都会导致**写回落入私有副本不进 cache**，且在 NPUGraph 捕图期放大显存占用。 |
| **算子临时工作区 `ws` & 层内瞬态张量** | 层内生命周期，由分配器自动跨层复用同 1 块 | — | **必须全层共享 1 块** | 各层同流串行；**算子需升级至 v6.1.1 / v6.2+**（修复 `BUG-14` 后 NPUGraph 捕图实测 `0.00 MB/层`）。 |
| **Batch 元数据索引**（`mamba_cache_indices`、`replayssm_ring_indices`、`pending_*_accepted`、`query_start_loc`） | 1 份静态 NPUGraph 输入缓冲，回放前 `copy_` 一次 | **不能** | **全层共享 1 块** | 全部 KDA 层只读同一份 `[B]` 槽位映射。 |

> **如何正确压低 ReplaySSM Ring 显存？（千万不要靠“跨层共享”，而要靠 `replayssm_request_ring=True`！）**
> - 开启 `replayssm_request_ring=True`，将 Ring 槽数按活跃并发 **`R_ring = max_running_requests`** 分配（而非按几千个 Radix `num_slots`），调用算子时传入 `replayssm_ring_indices`。
> - 以 `N=96, D=128, L_ring=8` 计，单个 `(层, 请求)` 4 个 Ring 张量合计仅 **`771 KB` (`0.75 MB`)**（比 FP32 `intermediate_ssm` 的 `36 MB` 小 **48×**）；59 层 × 32 并发总显存仅 **`1.42 GB`**。

---

## 二、SGLang 侧 6 项逐条自检清单（请逐项核查并给出代码行号与实测结果）

### Check 1：池分配与 `intermediate_ssm` 归零检查
请检查 `sglang/srt/mem_cache/memory_pool.py`（及 NPU 派生池 `memory_pool_npu.py`）和后端初始化逻辑：
1. 开启 `--enable-linear-replayssm-spec` 后，`state_pool` 是否只在服务启动时分配 **1 次**？
2. `state_pool.intermediate_ssm`（或对应各层 `layer_cache.intermediate_ssm`）是否严格为 **`None`（0 字节）**？
3. `temporal`、`conv[0]`、`replayssm_rawv`、`replayssm_rawk`、`replayssm_g`、`replayssm_beta` 的第 0 维是否全部等于 **`num_kda_layers`**，且满足标准形状与 dtype：
   - `temporal[layer_id]`：`[R, N, 128, 128]`，`FP32` 或 `BF16`
   - `conv[0][layer_id]`：`[C, L_conv >= S + 2, 3*P]`，`BF16` 或 `FP32`
   - `replayssm_rawv[layer_id]`：`[R_ring, N, L, 128]`，`BF16`（`L >= S` 且 `L % 8 == 0`）
   - `replayssm_rawk[layer_id]`：`[R_ring, N, L, 128]`，`BF16`
   - `replayssm_g[layer_id]`：`[R_ring, N, L, 128]`，`FP32`（**严禁 BF16**）
   - `replayssm_beta[layer_id]`：`[R_ring, N, L]`，`FP32`（**注意是 3D，无 128 维**）
4. 不同层 `layer_id = 0` 与 `layer_id = 1` 的 `data_ptr()` 是否**严格不同**（确认没有误把所有层指向同一块内存）？

### Check 2：`replayssm_request_ring` 显存规模检查
1. 核查 `replayssm_rawv.shape[1]`（即 `R_ring`）当前是 `max_running_requests` 还是全量 Radix `num_slots`？
2. 若开启 `replayssm_request_ring=True`，调用 `mega_recurrent_kda` 与 `commit_kda_replayssm` 时是否都正确传入了 `replayssm_ring_indices` / `ring_indices`（来自 `state_slots.ring[:B]`，而不是混用 `mamba_cache_indices`）？
3. 若 `replayssm_request_ring=False`，`replayssm_ring_indices` 应传 `None`（算子自动复用 `ssm_state_indices`）。

### Check 3：原地零拷贝指针核验（排查“写到私有池没写到 cache”的核心！）
请逐行检查 `kimi_k3.py` / `ascend_kda_backend.py` / `hybrid_linear_attn_backend.py` 中调用 `mega_recurrent_kda` 前后的每一行代码，**以下 4 种写法只要命中任意一条都是 Bug**：
- ❌ **雷区 A**：调用前做了 gather/拷贝，例如 `rec = layer_cache.temporal[indices]`、`conv = layer_cache.conv[0][indices]`、`rawv = layer_cache.replayssm_rawv[ring_idx]`（索引切片会创建新 Tensor，算子原地写回全部写进了临时副本，`MambaPool` 根本没更新！）。
- ❌ **雷区 B**：在 `forward()` 内调用了 `.contiguous()`、`.clone()`、`.float()`、`.to(dtype)` 处理 `conv_state / recurrent_state / replayssm_*`（哪怕原本非连续，如 `conv_pool[:, -(S+2):, :]` 或 head-group 切片 `[:, h0:h1]`，MegaKDA **原生支持外层非连续 32B 对齐零拷贝视图**，绝对不要调用 `.contiguous()`！）。
- ❌ **雷区 C**：在每层 `forward()` 内 `torch.empty/zeros` 创建私有临时 `state_pool` 传给算子。
- ❌ **雷区 D**：在 `forward()` 内每层新建 `torch.full((B,), ...)` / `torch.zeros((B,), ...)` 传给 `num_accepted_tokens` 等参数（在 NPUGraph 捕图期会增加每层私池分配；应复用全层共享的静态 buffer）。

**必跑指针断言（放在调用 `mega_recurrent_kda` 的紧前一行，打印 2 层即可立判真假）**：
```python
def assert_inplace_pool_binding(layer_id, state_pool, conv_arg, rec_arg, rawv_arg, rawk_arg, g_arg, beta_arg):
    lc = state_pool.state_layer_cache(layer_id)
    pairs = [
        ("conv", conv_arg, lc.conv[0]),
        ("temporal", rec_arg, lc.temporal),
        ("rawv", rawv_arg, lc.replayssm_rawv),
        ("rawk", rawk_arg, lc.replayssm_rawk),
        ("g", g_arg, lc.replayssm_g),
        ("beta", beta_arg, lc.replayssm_beta),
    ]
    for name, arg, pool_t in pairs:
        same_storage = (arg.untyped_storage().data_ptr() == pool_t.untyped_storage().data_ptr())
        assert same_storage, (
            f"[BUG! Layer {layer_id}] {name} NOT backed by MambaPool storage! "
            f"arg_ptr={hex(arg.data_ptr())} vs pool_ptr={hex(pool_t.data_ptr())}"
        )
```
> **判定**：只要有任意一项 `same_storage == False`，就说明**写进了私有临时张量而没有写进 `MambaPool` cache**！

### Check 4：`pad_slot_id` 与槽位冲突检查
1. 核查调用 `mega_recurrent_kda` 时是否显式传入 **`pad_slot_id=-1`**（ReplaySSM 模式下默认 `-1`，`0` 号槽是合法活跃槽位，仅 `slot <= -1` 跳过读写并清零输出；严禁误传 `pad_slot_id=0`！）。
2. 核查同一 batch 内所有有效请求（`slot >= 0`）的 `ssm_state_indices`、`conv_state_indices`、`replayssm_ring_indices` 是否**两两互异**（并发写回同一活跃槽位会产生数据竞争；`-1` padding 槽允许任意重复）。
3. 核查 `conv_state` 若按 `L_conv > S + 2` 分配，是否用零拷贝右端切片 `layer_cache.conv[0][:, -(S + 2):, :]` 传入（或确认 `conv_num_accepted_tokens` 与 `conv_state_rollback` 对齐一致）。

### Check 5：状态机一致性（Path A 融合惰性重放 vs Path B 显式 2-Phase）
**最易踩坑点**：在 ReplaySSM 模式下，**`num_accepted_tokens = 0`（跳过 Phase R）与 `num_accepted_tokens = 1`（重放 1 步）严格不同！**

请核查框架当前走哪条路径，确保**严禁双倍重放**也**严禁漏重放**：
- **若走 Path A（融合惰性重放 — 推荐，稳态 0 额外 commit kernel）**：
  1. Prefill 后首轮（Round 0）：`num_accepted_tokens = 0`（跳过 Phase R，写出本轮 Ring）。
  2. 稳态继续解码（Round $k \ge 1$）：**不调用** `commit_kda_replayssm`，把上一轮接受数 `prev_acc`（`1..S`）传给本轮 `mega_recurrent_kda(..., num_accepted_tokens=prev_acc)`，由核内 Phase R 自动重放并原地异步提交 `temporal[slot]`（同时若有 Radix 跨界，传 `replayssm_track_indices` / `replayssm_steps_to_track`）。
  3. 请求结束 / 抢占 / 需立刻发布 Radix 节点时：仅对该请求子集调用 1 次 5D `commit_kda_replayssm`，并**立刻将其 `pending_replay_acc` 清零为 `0`**！
- **若走 Path B（显式 2-Phase Commit）**：
  1. 每轮 Verify 后统一调 `commit_kda_replayssm` 把本轮 `accept_lens` 提交到 `temporal`；
  2. 下一轮调用 `mega_recurrent_kda` 时，**`num_accepted_tokens` 必须恒传全 `0`**（或 `None`，ReplaySSM 下 `None` 等价全 `0`），绝不可再传 `prev_acc`！

### Check 6：NPUGraph 捕图显存按层增长快速定界（框架 vs 算子一刀切清）
在 5 / 10 / 15 层捕图复现脚本中，打印每层前后 `memory_allocated` 与 `memory_reserved`：
```python
torch.npu.synchronize()
a0, r0 = torch.npu.memory_allocated() / 1e6, torch.npu.memory_reserved() / 1e6
# capture L layers ...
a1, r1 = torch.npu.memory_allocated() / 1e6, torch.npu.memory_reserved() / 1e6
print(f"L={L} delta_alloc={a1-a0:.2f} MB ({(a1-a0)/L:.2f} MB/L) | delta_resv={r1-r0:.2f} MB ({(r1-r0)/L:.2f} MB/L)")
```

| 现象 | 精确归因 | 解决动作 |
|---|---|---|
| `delta_alloc ≈ 0 MB/L`，但 `delta_resv` 随层数线性暴涨（例如 `+95~180 MB/层`） | **v6.1 旧版算子 `BUG-14`**（捕图期间 `recordStream` 将释放块挂死在图私有池，阻止分配器把块回收到空闲 cache 供下一层复用） | 升级 `libmega_kda_cce.so` 至 **v6.1.1** 或 **v6.2+**（捕图期间跳过 `recordStream`，实测 `delta_resv` 立即归零至 `0.00 MB/层`） |
| 升级 v6.1.1 / v6.2 后，`delta_alloc` 仍随层数线性增长 | **框架侧每层有持久引用/新建未释放张量**（如每层新建私有 `state_pool` 存入 `self.` / list，或被图外部持久引用） | 按 **Check 1 & Check 3** 排查每层新建对象，改为启动预分配 `MambaPool` 零拷贝原地绑定 |
| 升级 v6.1.1 / v6.2 后，`delta_alloc ≈ 0` 且 `delta_resv` 恒定（不随 5/10/15 层增长） | **框架与算子均 100% 健康**（所有层内临时 `ws` 已自动全层共享同一块） | 验收通过 ✅ |

---

## 三、请 SGLang 侧 Agent 按以下格式回复核查结果

```markdown
### SGLang ReplaySSM `state_pool` 自检报告
- [ ] **Check 1 (启动预分配 + `intermediate_ssm=None` + `[L_kda, ...]` 每层独立)**：PASS / FAIL（文件:行号 + 实际 shape/dtype）
- [ ] **Check 2 (`replayssm_request_ring` 与 `R_ring` 大小)**：`True/False`，`R_ring=?`，59/69 层总 Ring 显存 `=? GB`
- [ ] **Check 3 (`assert_inplace_pool_binding` 原地零拷贝指针校验)**：PASS / FAIL（Layer 0/1 实测 `same_storage` 均为 True，无 gather/`.contiguous()`/`.clone()`）
- [ ] **Check 4 (`pad_slot_id=-1` & 无同 batch 活跃槽冲突)**：PASS / FAIL（文件:行号）
- [ ] **Check 5 (状态机路径 Path A 惰性重放 / Path B 显式 Commit)**：当前走 Path `?`，`num_accepted_tokens` 传值规则与清零点（文件:行号）
- [ ] **Check 6 (NPUGraph 5/10/15 层捕图显存实测)**：所用算子版本 `v6.?`，`delta_alloc/L = ? MB`，`delta_resv/L = ? MB`
- **发现的问题与待改点**：...
```
