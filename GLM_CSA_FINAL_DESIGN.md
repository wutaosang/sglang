# GLM-CSA 最终架构设计与适配方案

> **结论**：采用 **「DSV4 C4 → C2 + SWA → RAW KV」** 的移植路线。CSA 层在框架里就是一条 `compress_ratio == 2` 的低压缩比压缩注意力层；raw KV 走框架已有的 **TREE_WINDOW 窗口子池**，从而同时满足 prefix cache 复用、chunk prefill、decode 入图与 MTP。
>
> 社区参考实现（`Comm/sglang`, `glm-5.5-csa`）**不作为架构蓝本**，只用作"哪些细节容易写错"的对照清单：它的未压缩状态放在按请求的 3 行环里（不随 radix 页复用、跨页会缺 token），也不支持 NPU 融合算子与 `mxfp8` KV。本文按**从头构建应有的结构**组织；现有融合算子（SFA / indexer / compressor / DCP merge / q_prolog / wa→wo）作为实现细节**直接沿用，接口不动**。

---

## 0. 一页总览

### 0.1 五条设计原则

1. **融入框架，不旁路**：状态由池管、metadata 由框架构建、backend 进注册表、模型层只调 `get_attn_backend().forward(...)`。新增代码文件可以，但不得新增一条"平行的生命周期"。
2. **只加差异**：凡是 DSV4 已有的（压缩池、窗口池、状态池、页表展开、图重建、verify/idle、DCP、多步 draft、PD/HiCache），一律继承或参数化。
3. **每项能力都落在框架已有的钩子上**：prefix cache → radix 组件；chunk prefill → 窗口池 + `req_to_token`；decode 入图 → `init_forward_metadata_in_graph`；MTP → 多步 draft backend + 基类状态提交钩子。
4. **差异可枚举**：GLM 与 DSV4 的差别写成一张表（§2），每条都能定位到一个参数或一个方法重写。
5. **不选"另起一层抽象"**：不做自造的 kernel 枚举、不做自造的 metadata 结构、不做自造的池。融合算子由 `get_exec().kernel` / 平台分发 / `sfa_available()` 的既有回退链选择。

### 0.2 与社区版、当前主线的关系

| | 社区版 `Comm/sglang` | 当前主线 `sglang-currentmain` | **本方案** |
|---|---|---|---|
| 压缩层归属 | 自建 backend + 自建池 | 包壳 backend + 自建池 | **框架 `compress_ratio=2` 层**（继承 DSV4） |
| 未压缩状态 | 每请求 3 行环（`4D`，存 compressor 输入，attention 前现算 `norm`） | 每请求私有环 + 独立 raw packed 池 | **TREE_WINDOW 窗口子池**，按 token 槽存 `norm(wkv[D:])` |
| prefix cache | 环随 `SlotIndexedState` 被 COW，但 raw 仍需重算 | raw 与 radix 脱节 | **窗口页随 radix 复用**，命中不重算 |
| NPU 算子 | 只支持 CUDA | 已接 SFA / mxfp8 / DCP | **全部沿用** |
| chunk prefill | 环 + 每请求拼窗口 | 逐请求 Python 循环 | **扁平 `positions + req_to_token`**，设备端一次算子化 |
| decode 入图 | 实例级 metadata，图内重建 | 类级缓存 + 框架补丁 | **框架 `DSV4Metadata` + 图内重建** |
| MTP | 独立 draft backend + 环提交 | 无 | **框架多步 draft backend + 基类状态提交钩子** |

### 0.3 三条硬约束（来自启动脚本实测）

以 `run_glm_1node_layer5.sh` / `run_glm_mxfp8_dp64ep64.sh` / `run_glm_mxfp8_dp8tp8.sh` 为准：

| 约束 | 脚本证据 | 设计影响 |
|---|---|---|
| `--disable-prefill-cuda-graph` | 三个脚本都带 | 图路径只需保证 **decode + target-verify**；prefill 走 eager，但图重放仍要能重建 metadata |
| `--kv-cache-dtype mxfp8` + `--page-size 256` | 1node / dp64 脚本 | comp KV 与 raw KV 都必须支持 **packed MQA 布局**；indexer K 用 132B/行 |
| `--speculative-algorithm NEXTN --speculative-num-draft-tokens 6 --speculative-eagle-topk 1` | 全部脚本 | 必须支持 **request-major 静态 verify 布局**（与 DSV4.1 的静态模式同构）与"接受前缀后提交状态" |
| `--attn-dp-size` = 8 / 64、`moe-a2a-backend ascend_ops` | 1node / dp64 | DP attention 空批（idle replay）必须正确；prefill CP 默认关闭，组合需显式拒绝 |
| `--mamba-full-memory-ratio 20/38`（显式给出） | 1node / dp64 | 该比例只用于 KDA 状态池；CSA 作为 **KV 侧**参与 roofline 计价，不能借 KDA 的比例 |

---

## 1. 目标架构

### 1.1 分层

```
┌──────────────────────────────────────────────────────────────────────────┐
│ L5 启动/参数   ServerArgs + model_overrides/glm_csa.py（能力声明与拒绝）      │
├──────────────────────────────────────────────────────────────────────────┤
│ L4 模型层     models/glm_csa.py（CsaLayer / CsaAttention）+ 复用 KDA 层      │
│               attn = RadixAttention(compress_ratio=2, sliding_window=3)   │
│               调 get_attn_backend().forward(q, k, v, layer, fb, **inputs)  │
├──────────────────────────────────────────────────────────────────────────┤
│ L3 backend    DeepseekV4AscendAttnBackend  ← 参数化（ratio 集合 / 窗口宽）   │
│               C2 复用 LowRatioCompressAscendBackendMixin 的全部逻辑           │
│               仅新增一处：C2 的稀疏注意力调用（§3.3）                         │
│               多步：DeepseekV4AscendMultiStepDraftBackend（继承）            │
├──────────────────────────────────────────────────────────────────────────┤
│ L2 池        DeepSeekV4TokenToKVPool ← 参数化（window=3、ratio=2）          │
│               comp 池：每页 page_size/ratio 个块（已有）                     │
│               window 池：BaseSWAKVPool.swa_kv_pool（已有，宽度由配置给）       │
│               state 池：CompressStatePool(request_scoped=True, ratio=2)     │
├──────────────────────────────────────────────────────────────────────────┤
│ L1 radix     UnifiedRadixCache：TREE_TOKEN / TREE_WINDOW / TREE_STATE      │
│               （已存在；GLM 不需要任何专属组件）                             │
└──────────────────────────────────────────────────────────────────────────┘
```

要点：

- **没有新的池类型、没有新的 radix 组件、没有新的 metadata 结构**。
- `DeepseekV4AscendAttnBackend` 本身就是 `AttentionBackend + C4IndexerAscendBackendMixin + CompressorAscendBackendMixin + LowRatioCompressAscendBackendMixin`（`ascend_dsv4_backend.py:2770`）。GLM 用的正是最后的 `ratio ∈ {1,2}` 路径——**不是 C4 那条**，也不是新写一条。

### 1.2 文件级分工

| 文件 | 动作 | 说明 |
|---|---|---|
| `models/glm_csa.py` | 新增 | `GlmCsaAttention`（compressor / indexer / wo_a / wo_b / sink）+ `GlmCsaDecoderLayer`；KDA 层复用 `glm5_next` |
| `models/glm_csa_nextn.py` | 新增 | MTP 层：复用 `GlmCsaAttention`，只换 `shared_head` 与 `eh_proj`；**沿用 checkpoint 的 `model.layers.<N>` 前缀**以命中 FP8 skip list |
| `layers/attention/csa_window.py` | 新增（小） | `RawWindowWriter`：`wkv` 后半 → `norm` → 写窗口池；prefill 复用 `compressor_v2.forward_unified` 的 `kv_full` |
| `hardware_backend/npu/attention/ascend_dsv4_backend.py` | 改 | 参数化 `ratio` 集合 / 窗口宽 / top-k 来源；新增 `_forward_c2_indexed`（§3.3） |
| `layers/attention/deepseek_v4_backend.py` | 改 | `DSV4Metadata` 的 c2 字段已存在，只需让 c2 的 top-k 由 indexer 填 |
| `mem_cache/deepseek_v4_memory_pool.py` | 改 | 放开 `ratio==4` 的 overlap 假设与 `swa_page_size % SWA_WINDOW` 断言 |
| `mem_cache/deepseek_v4_compress_state.py` | 改（小） | `request_scoped` 形态补 ratio=2 的 ring 尺寸 |
| `arg_groups/model_overrides/glm_csa.py` | 新增 | 能力校验 + 容量推导（§5） |
| `configs/glm_csa.py` | 新增 | 解析权重 config、推导 `layer_types` / `compress_ratios` / `window`，拒绝未实现变体 |

---

## 2. 差异表（全部差异，也是全部改动面）

| # | 维度 | DSV4（C4 路径） | GLM-CSA | 处理方式 |
|---|---|---|---|---|
| D1 | 压缩比 | 4（`compress_ratios=[4,128,…]`） | **2** | 走框架已有的 `ratio ∈ {1,2}` 低压缩比路径（`deepseek_v4_backend.py:1389-1395`） |
| D2 | 压缩器结构 | 非重叠（`coff=1`），`wkv_gate` 融合 | **重叠 `coff=2`**：`wkv [2D,hidden]` + `wgate [2D,hidden]` + `ape [2,2D]` + `norm [D]` | 复用 `Compressor(overlap=True)`；NPU 要求非融合 wkv/wgate（`ascend_dsv4_backend.py:1357-1360` 已有断言） |
| D3 | 未压缩 KV 来源 | 独立 `self_attn.wkv` | **`compressor.wkv(x)[D:]` 经 `norm`** | 新增 small writer：`raw = norm(kv_full[:, D:])`，与 comp 共用一次投影 |
| D4 | 未压缩窗口宽 | 128（`SWA_WINDOW`） | **3 = 2·ratio − 1** | 池与算子按 `sliding_window` 取宽，不再硬编码 128 |
| D5 | 注意力形式 | SWA 窗口（因果滑动）+ C4 top-k | **raw 窗口（3 个位置，含 2 个 overlap）+ C2 top-k，统一 softmax** | 复用 C2 的 `cmp_kv + cmp_sparse_indices`，`ori_*` 侧改为 3 行窗口（§3.3） |
| D6 | 压缩块可见性 | `(p+1)//4` | **`(p+1)//2`** | 已由 `cmp_ratio` 参数化 |
| D7 | indexer | 对 raw 估计的 C4 块定位 | **独立小压缩器（head_dim=128）+ 对 C2 块打分** | 复用 `dsv4/indexer.py` 形状；indexer 自带 compressor |
| D8 | 残差 | hyper-connection（含组合矩阵） | **identity hyper-connection** | 只用 identity 形态，其它在 L5 拒绝 |
| D9 | 激活 | SwiGLU | **soft-clamp SwiGLU（`limit·tanh(x/limit)`, limit=10）** | 框架加字段（§4 G2） |
| D10 | 位置编码 | 有 RoPE 尾部 | **`use_rope=false`** | 模型层不建 RoPE；池的 `qk_rope_head_dim` 设 0 |
| D11 | 源层共享 | C4 层可共享压缩 KV | **每层独立 compressor/indexer** | `kv_source_layers = 全部 CSA 层`（每层自给） |

> 除这 11 条，其余（页表、状态池、verify、idle、DCP、PD、HiCache、多步 draft、radix 组件）**一律不改**。

---

## 3. 核心设计

### 3.1 模型层：`CsaLayer` 就是一条 `compress_ratio=2` 的 RadixAttention 层

```python
class GlmCsaAttention(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        self.ratio  = config.compress_ratio           # 2
        self.window = 2 * self.ratio - 1              # 3   ← D4
        self.compressor = Compressor(                 # 复用框架 Compressor
            compress_ratio=2, overlap=True,           #     ← D2
            head_dim=config.head_dim, prefix=..., quant_config=quant_config)
        self.indexer = GlmCsaIndexer(config, quant_config)      # D7
        self.attn = RadixAttention(
            num_heads=..., head_dim=512, scaling=512 ** -0.5, layer_id=layer_id,
            compress_ratio=self.ratio,                # ← D1
            sliding_window=self.window,               # ← D4：注册到 TREE_WINDOW
            attn_sink=True, is_causal=True)

    def forward(self, positions, hidden_states, forward_batch):
        q_lora = self.wq_a(hidden_states)[0]
        q = self.q_head_norm(self.wq_b(self.q_norm(q_lora))[0].view(...))
        return get_attn_backend().forward(
            q=q, k=None, v=None, layer=self.attn, forward_batch=forward_batch,
            csa_inputs=CsaLayerInputs(                  # 只是"模型侧输入"，不是 metadata
                compressor_input=self.compressor.project(hidden_states),
                compressor_params=self.compressor.params(),
                indexer_query=self.indexer.query(q_lora),
                indexer_params=self.indexer.params()))
```

- **模型层不产出 metadata、不碰池、不判前向模式**。何时压缩、何时打分由 backend 决定。
- `RadixAttention(compress_ratio=2, sliding_window=3)` 让框架自动完成两件事：①在 `layer_info` 里把该层标成 window + compressed 两类子池的使用者；②把窗口宽传给 radix 的 `SWAComponent.sliding_window_size`。
- KDA 层直接复用线性注意力实现；`HybridLinearAttnBackend` 的 full 子后端换成本 backend。

### 3.2 池层：raw KV 是**按 token 槽**的窗口 KV

这是本方案与社区版最关键的主动分歧。社区版把 raw 放在"每请求 3 行环"里，代价是：不随 radix 页复用（命中后要重算）、跨页会缺 token、注意力前每层每步再算一次 `norm`。

```python
class DeepSeekV4TokenToKVPool(BaseSWAKVPool):
    # 已有结构：full_kv_pool（压缩行）+ swa_kv_pool（窗口行）+ state 池
    # GLM 只改参数：
    #   sliding_window = 3           ← D4（原为 128）
    #   swa_page_size  = page_size   ← 窗口页与 token 页同粒度
    #   compress_ratio = 2           ← D1
```

**地址空间**（沿用 DSV4 的三个 ID 空间，不新增）：

| 状态 | 池 | 地址 | 生命周期 |
|---|---|---|---|
| 压缩 KV（每 2 token 1 行） | `full_kv_pool` | 压缩页 = 全池页号（`page = full_slot // page_size`），页内块 = `(slot % page_size) // 2` | radix `TREE_TOKEN` |
| **raw KV**（每 token 1 行，`[T, 512]`） | `swa_kv_pool` | `full_to_swa_index_mapping[full_page] // swa_page_size` | radix **`TREE_WINDOW`** |
| 压缩器跨块 pending/tail | `CompressStatePool(request_scoped=True, ratio=2)` | `req_pool_idx` 的环 | `SlotIndexedState`（框架 COW / offload / PD） |

**为什么窗口宽只有 3，仍必须用"按页"的窗口池**：

1. 框架的窗口淘汰是**按页**的（`allocator/swa.py:547 free_swa`、`kv/advance.py:60 retain`、`req.window_dead_lo` 都以 `page_size` 为粒度）。若按 3 行分配，请求刚跨过页边界就会丢掉上一页最后 2 个 token。
2. 因此令 **`swa_page_size = page_size`**：一个窗口页承载 `page_size` 个 token 的 raw KV。窗口淘汰按页做，保留量取 `ceil_align(max(window, page_size), page_size)`（框架 `kv/alloc/demand.py:73-79` 已有该行为），所以任何时刻窗口至少有一整页。
3. `sliding_window = 3` 只用于**算子侧可见性**（每 query 只读 3 行），不决定分配粒度。
4. 于是 radix 的 `TREE_WINDOW` 拿到的是"与 token 页一一对应的 raw 页"，prefix 命中时窗口页**按页复用**，raw 不必重算——这正是社区版做不到的。

**写入路径（一次投影，两个去向）**：

```python
kv_full = compressor.wkv(x)                        # [T, 2D]
raw     = compressor.norm(kv_full[:, D:])         # [T, D] → 窗口池（按 out_cache_loc 的窗口页）
comp    = compressor.compress(x, kv_full=kv_full) # 复用同一投影 → 压缩池（按 slot // 2）
```

- **`ape` 必须先加再进 state 池**（参考实现与官方 transformer 都如此）；raw 走 `norm`，不再加 `ape`（`ape` 是压缩器打分用）。
- prefill 用 `compressor_v2.forward_unified(..., kv_full=...)` 共享一次 GEMM；decode 用同一 kernel 输出 `kv_raw / kv_comp` 两段。

**容量代价（实话）**：窗口池按页保留，raw 池约 `max_running × page_size × D × sizeof` 每层。以 `page_size=256`、`max_running=128`、`D=512`、bf16 计约 32 MB/层；`mxfp8` 下约为其 1/2。若显存紧张，可把窗口保留上限收到 2 页（仍保证跨 chunk 的 3 个位置可用），代价是共享前缀跨越保留区时需重算那一段 raw。

### 3.3 Backend：C2 路径 + raw 窗口，全部走已有 mixin

GLM 的 backend **不是一个新类**，而是 `DeepseekV4AscendAttnBackend` 在 `compress_ratio=2` 下的行为参数化。真正需要新增的只有 **C2 的注意力调用**这一处，因为它与 DSV4.1 的 C2 语义不同：

| | DSV4.1 ratio-2 | GLM ratio-2 |
|---|---|---|
| 窗口侧 | SWA 128 行（`ori_mask_mode=4`, `ori_win_left=127`） | **3 行窗口**（`ori_win_left = 2`） |
| 压缩侧 | C2 块，top-k **全量**（`c2_sparse_page_indices` 全填，`topk_lengths = (p+1)//2`，`deepseek_v4_backend.py:427-455`） | C2 块，**indexer top-k**（`index_topk=1024`），不足处以 `-1` 补齐并给 `topk_lengths` |
| 合并 | 窗口与压缩块由算子按 `cmp_ratio` 拼成一次 softmax | 同上，但压缩侧是稀疏 top-k |
| sink | 只进分母 | 同（`attn_sink [128]`） |

新增一个方法（与 `_forward_compressed` 并列，不改其签名）：

```python
def _forward_c2_indexed(self, q, layer, forward_batch, attn_sink) -> torch.Tensor:
    fm, pool = self.forward_metadata, self.token_to_kv_pool
    return attn_op(
        q=q,
        # 窗口侧：3 行，可见性由 positions 直接给（p<2 时越界位置不可见）
        ori_kv=pool.get_swa_buffer(layer.layer_id),
        ori_block_table=fm.swa_page_table,
        ori_mask_mode=4, ori_win_left=self._csa_window - 1, ori_win_right=0,
        # 压缩侧：indexer 选出的 top-k
        cmp_kv=pool.get_compress_buffer(layer.layer_id, False),
        cmp_ratio=2, cmp_mask_mode=3, cmp_block_table=fm.c2_page_table,
        cmp_sparse_indices=fm.c2_topk_indices.view(-1, 1, self._dsv4_index_topk),
        cmp_topk_lengths=fm.c2_topk_lengths,
        seqused_kv=..., cu_seqlens_q=fm.actual_seq_lengths_q_pa,
        sinks=attn_sink, metadata=fm.kernel_metadata["c2a_metadata"],
        softmax_scale=layer.scaling, layout_q="TND", layout_kv="PA_BBND")
```

它复用的既有能力：

- `LowRatioCompressAscendBackendMixin`：metadata 构建、slot 公式、verify / idle / 图刷新（`ascend_dsv4_backend.py:1289-2132`）；
- `CompressorAscendBackendMixin.forward_compress`：NPU 压缩算子 + 状态环；
- `C4IndexerAscendBackendMixin`：把"对 C4 打分"换成"对 C2 打分"只是 `ratio` 参数（`_low_ratio_index_topk`，`:1417-1451`）；
- 图路径的 `init_forward_metadata_in_graph` / `_refresh_graph_dsv41_*`（`:2652-2740`）。

**top-k 的产法**沿用 DSV4.1 的低压缩比 indexer（`make_full_topk_indexer` / `make_candidate_indexer`，`deepseek_v4_backend.py:1399-1417`），把 `index_topk` 设成 GLM 的 1024。**不需要**手写 top-k 选择，也**不需要**自造的 kernel 枚举——算子选择留在 `get_exec().kernel` 与 `sfa_available()` 的既有回退链里。

### 3.4 prefix cache：不需要新组件

| 组件 | 承载 | GLM 用法 |
|---|---|---|
| `TREE_TOKEN`（FullComponent） | 压缩 KV（每页 `page_size/2` 块） | 命中即复用压缩块 |
| `TREE_WINDOW`（SWAComponent） | raw 窗口页 | `sliding_window_size = 3`（可见性），页粒度保留 |
| `TREE_STATE`（MambaComponent） | KDA 循环态 | 不变 |

要点：

1. **窗口页与 token 页一一对应**（`swa_page_size = page_size`），`full_to_swa_index_mapping[full_page]` 照旧成立，`SWATokenToKVPoolAllocator` 与 `free_swa` 无需改动。
2. **命中后 raw 不重算**：窗口页随 radix 命中被借用，请求只为新 token 计算 raw。
3. **窗口淘汰不得早于压缩块**：由 `retained_window_tokens = ceil_align(max(window, page_size), page_size)` 保证。
4. **chunk 起点落在页中间**时窗口页仍完整（页是分配单位），不存在"只存 3 行、跨页缺 2 个 token"的问题。
5. **不需要** `C128SidecarComponent` 一类的第四类组件，也不需要 `SGLANG_GLM_CSA_CHECK_ALIGN` 的运行期校验：压缩页号直接由 `full_slot // page_size` 给出。

### 3.5 chunk prefill：`positions + req_to_token` 设备端推导

一次 chunk 的 metadata 只需要 `positions`、`seq_lens`、`req_to_token`：

```python
# 1) 本 chunk 闭合的压缩块（每 2 个 token 闭合一块）
closed   = (positions + 1) % 2 == 0
comp_loc = where(closed, out_cache_loc // 2, -1)                  # 框架 _low_ratio_compression_metadata

# 2) query 可见的 raw 窗口：W=3，早于序列头的位置自动不可见
raw_pos  = positions[:, None] - (2, 1, 0)                         # [T,3]
raw_loc  = where(raw_pos >= 0, req_to_token[req_idx, raw_pos], -1)

# 3) 可见压缩块数
n_comp   = (positions + 1) // 2
```

- **没有逐请求 Python 循环**：整批一次算子化。
- **没有"每请求 raw slab"**：窗口就是池里的行，跨 chunk 直接读上一 chunk 的 token 槽。
- **压缩器跨块 tail**：上一块的后半来自 `CompressStatePool` 的 pending 环（request_scoped），与 prefix 命中同一条路径。

### 3.6 decode 入图

沿用框架图生命周期，不引入 GLM 分支：

| 阶段 | 框架钩子 | GLM 实现 |
|---|---|---|
| capture 前 | `init_forward_metadata_out_graph` | 无额外动作（metadata 就是 `DSV4Metadata`） |
| 图内 | `init_forward_metadata_in_graph` → `prepare_graph_metadata` | c2 的 `out_loc` / top-k / `swa_page_table` 用**持久缓冲 `copy_`** 刷新 |
| replay | `_refresh_graph_dsv41_index_page_tables` / `_refresh_graph_verify_1d` | 已有；只需把 ratio 集合从 `{1,2}` 收成 `{2}` |
| idle | `forward_mode.is_idle()` 早退 | 已有 |

两条必须遵守的规则：

1. **图内不得分配、不得 host sync**：metadata 张量在 capture 时分配，replay 只 `copy_`；raw 窗口的 `raw_loc` 也必须是捕获时的持久张量。
2. **verify 用 request-major 静态矩形**：`--speculative-eagle-topk 1` + `dn=6` 与 DSV4.1 静态模式同构，`_refresh_graph_dsv41_verify_1d` 已按此写；`topk>1` 或 ragged 模式启动即拒绝（沿用 `ascend_dsv4_backend.py:2934-2965` 的思路，但改为通用"拒绝 + 原因"）。

### 3.7 decode MTP

| 层 | 框架已有 | GLM 需要 |
|---|---|---|
| draft 步独立 backend | `DeepseekV4AscendMultiStepDraftBackend`（`ascend_dsv4_backend.py:5013`） | 直接继承；每步把 `seq_lens + step + 1` 与窗口宽传给 c2 metadata 构建 |
| 多步 metadata | `init_forward_metadata_replay_cuda_graph` | 无新增 |
| **接受前缀后提交状态** | **框架缺通用钩子** | 基类加 `commit_state_after_mtp_verify()`（默认 no-op）→ hybrid 在提交 KDA 状态后转发 → c2 推进 `CompressStatePool` 的 pending 与"已提交位置" |
| 草稿隔离 | 无统一做法 | draft 步写 **scratch**，verify 通过后按 `last_correct_step` 拷回 |

这条钩子必须**进基类**而不是 GLM 私有：它同时服务 KDA（已有 `update_mamba_state_after_mtp_verify`）和任何"按 token 有状态"的 full-attn 层，放在基类 + hybrid 转发，后续模型都能直接复用。

### 3.8 与社区版的具体取舍

| 社区版做法 | 本方案 | 理由 |
|---|---|---|
| 未压缩状态放 `CsaStatePool` 环（`4D`） | 放 `TREE_WINDOW` 窗口池（`D`） | radix 可复用；跨页不缺 token；与 DSV4 SWA 同构 |
| attention 前现算 `norm` | 写入时 `norm` 一次 | 避免每层每步重复归一化，算子直接拿 KV |
| 自建 `GlmCsaAttnBackend` | 继承 DSV4 backend | 不重写页表 / verify / idle / 图刷新 |
| 自建 config 校验 | `model_overrides/glm_csa.py` | 与框架的 capability + override 机制一致 |
| **不持久化 raw** | 持久化 | 本方案的主要收益，也是主动分歧 |

### 3.9 融合算子复用清单（代码零改动，只改调用点）

| 算子 | 位置 | 场景 |
|---|---|---|
| SFA decode（含 mxfp8 变体） | `kernels/ops/attention/csa/glm_csa_sfa.py` | decode / verify 稀疏注意力 |
| SFA prefill（`sfa_mx.o`） | 同上 | prefill（eager） |
| SFA partial + DCP merge | `glm_csa_dcp_remap.py`, `merge_dcp_partials_triton` | DCP decode |
| `lightning_indexer` / `mxfp8_mqa.score_paged` | indexer 路径 | c2 top-k 打分 |
| `compressor_v2` / `csa_tilelang` | `dsv4/compressor_v2.py`, `compressor_tilelang_d512_quant_prefill.py` | 一次投影出 raw + comp |
| MXFP8 行打包 | `glm_csa_mxfp8.py` | comp / raw 的 packed 布局 |
| `q_prolog`（wq_a→norm→wq_b→unit-norm） | `glm_csa_q_prolog_ops.py` | 模型层 Q 预处理（`ServerArgs` 开关） |
| `wa→wo` 融合 | `glm_csa_fused_wa_wo.py` | 输出投影（要求 attn-TP=1 布局，脚本已满足） |

约束（写进 backend 文档字符串）：

1. packed-MX 必须 **raw 与 comp 同时开启**；
2. `comp_idx` 是 top-k 的后半段，`raw_idx` 是前 `W` 段；
3. DCP 下 `raw_idx` 也要 localize；
4. `sfa_partial_op` 需要 `attn_sink=None + return_lse=True`。

---

## 4. 框架需补的通用能力（3 处，均非 GLM 专属）

| # | 能力 | 现状 | 改动 | 收益 |
|---|---|---|---|---|
| G1 | **压缩比参数化** | `Compressor(compress_ratio: Literal[0,4,128])`、`overlap = ratio==4`、`swa_page_size % SWA_WINDOW==0` 等写死 4 与 128 | `overlap`、`coff`、窗口宽、index 页宽改为配置驱动；`Literal` 放宽为 `int` | GLM(2) 与后续压缩比直接可用 |
| G2 | **soft-clamp SwiGLU** | 全仓无 `swiglu_soft_clamp` | `DeepseekV2MLP` / MoE runner（`base / deep_gemm / triton / fused_moe`）/ residual 增加 `soft` 分支；不支持的 runner 启动拒绝 | GLM 数值正确（当前主线是硬 clamp） |
| G3 | **MTP 状态提交钩子** | 只有 KDA 私有实现 | 基类 `commit_state_after_mtp_verify`（no-op）+ hybrid 转发 | CSA 与后续有状态 full-attn 层复用 |

> 原先设想的 `SparseAttnKernelBackend` 枚举**取消**：算子选择已由 `get_exec().kernel`、`sfa_available()` 与平台分发完成，再加一层属于"另起炉灶"。

---

## 5. 启动参数与容量

### 5.1 `model_overrides/glm_csa.py`

```python
@_register_for("GlmCsaForConditionalGeneration",
               "GlmCsaForConditionalGenerationNextN")
def _glm_csa_overrides(server_args, hf_config):
    reject_unserved(text_config)            # stage!=sparse / mhc 非 identity / fp32 residual /
                                            # linear_allow_neg_eigval / use_rope=True ...
    require(text_config.compress_ratio == 2)
    require(page_size % 2 == 0 and page_size % index_page_size == 0)
    reject(attention_backend not in (None, "dsv4"))     # NPU 走 dsv4 后端
    reject(moe runner 不支持 soft clamp)
    reject(enable_two_batch_overlap)
    reject(prefill CP / DCP × mxfp8 组合)                # 与现有实现约束一致
    if cfg.mamba_full_memory_ratio is None:              # 脚本显式给出时不覆盖
        overrides["mamba_full_memory_ratio"] = ratio_by_attn_tp(tp_size, attn_dp_size)
```

- **`--attention-backend` 用 `dsv4`（或默认）**，不再需要独立的 `"csa"` 后端名。
- `mamba_full_memory_ratio` 只影响 KDA 状态；CSA 的 comp/raw 容量由 `kv_cache_configurator` 的 roofline 计价决定。

### 5.2 容量计价

```
每 token：
  comp  = (1 / ratio) × D × sizeof(dtype)      # ratio=2, D=512 → 512B (bf16) / 264B (mxfp8)
  raw   = 1         × D × sizeof(dtype)        # 窗口页与 token 页同粒度
  index = (1 / ratio) × (index_head_dim + 4)   # 132B/块（mxfp8）
每层每 token ≈ (0.5 + 1) × 512B + 66B ≈ 834B（bf16）/ 约 460B（mxfp8）
```

与当前实现的关键差异：**raw 不再按"每请求 3 行 × 层数"另算**，而与 comp 同粒度计入 token 计价；`swa_max_total_num_tokens` 由框架分配器按窗口页数给出。

---

## 6. 验证矩阵（按能力门禁）

| 能力 | 用例 | 判据 |
|---|---|---|
| 数值 | soft-clamp 与官方 `clamped_swiglu` 逐元素一致；`soft=true/false` 必须不同 | 防回退到硬 clamp |
| 压缩语义 | chunk 起点在 `0 / 1 / 页边界 / 页中间` | 与整段一次算等价（防首块掩码缺失） |
| prefix cache | 1/2/3 请求共享前缀；部分命中；命中点落在页中间 | raw 不重算（计数器）+ 输出一致 |
| chunk prefill | `chunked_prefill_size ∈ {page, 2*page, 8k}`；`-1`（整段） | 跨 chunk 压缩块闭合正确 |
| decode 图 | `--cuda-graph-bs-decode 2 4 [8]`；idle replay；DP 空批 | 图内无分配、无 host sync |
| MTP | `dn=6`，接受 1~5 个草稿 | 接受前缀后窗口/压缩块位置与整段重算等价 |
| mxfp8 | `--kv-cache-dtype mxfp8` + `--page-size 256` | raw/comp 同时 packed；index key 132B/行 |
| 并行 | attn-DP（dp8 / dp64）、TP8、DCP | 空批/idle 正确；DCP 的 sink 与 top-k localize |
| 算子回退 | SFA 不可用时回退 | 逐级 `*_unavailable_reason`，不静默 |

---

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 窗口池按页保留使 raw 池变大 | 显存 | 保留上限收至 1~2 页；mxfp8 下 raw 也 packed |
| 压缩比参数化触碰 DSV4 既有路径 | 回归 | 先做"零行为变化"重构（`Literal` 放宽、`overlap` 配置化），DSV4 用例全绿后再接 GLM |
| `page_size` 需同时满足 indexer 与窗口页对齐 | 启动失败 | `model_overrides` 早失败并给原因 |
| 图内 c2 top-k 是稀疏张量 | 捕获失败 | 持久缓冲 + `copy_`；宽度固定为 `index_topk` 的对齐值 |
| MTP 草稿改写窗口 | 接受率下降 / 错位 | 草稿写 scratch，verify 后按 `last_correct_step` 提交（G3） |

---

## 附录 A：代码索引（框架侧）

| 能力 | 位置 |
|---|---|
| 后端组合 | `hardware_backend/npu/attention/ascend_dsv4_backend.py:2770` |
| 低压缩比压缩 / 打分 | 同上 `:1308-1466` |
| 低压缩比注意力 | 同上 `:2133` |
| C4/C128 注意力 | 同上 `:4754` |
| 窗口注意力 | 同上 `:4694` |
| 多步 draft | 同上 `:5013` |
| metadata | `layers/attention/deepseek_v4_backend.py:1156`、`:427-455` |
| 池 | `mem_cache/deepseek_v4_memory_pool.py:1031`、`base_swa_memory_pool.py:15` |
| 窗口分配 / 淘汰 | `mem_cache/allocator/swa.py:37`、`mem_cache/kv/advance.py:60`、`mem_cache/kv/alloc/demand.py:73` |
| radix 组件 | `mem_cache/unified_radix_cache.py:182` |
| 状态池 | `mem_cache/deepseek_v4_compress_state.py:82` |
| 可移植单测 | 社区版 `test_glm_csa_{prefill,kv_pool,chain,config}.py` |

## 附录 B：权重形状（`g123_w4a8_experts_ceilx`, layer 3 = CSA 层）

| 参数 | 形状 | 说明 |
|---|---|---|
| `compressor.wkv.weight` | `[1024, 7168]` | `2D × hidden`，raw 取后半 |
| `compressor.wgate.weight` | `[1024, 7168]` | 打分 |
| `compressor.ape` | `[2, 1024]` | 位置编码，先加 |
| `compressor.norm.weight` | `[512]` | raw 与 comp 共用 |
| `indexer.compressor.wkv/wgate` | `[256, 7168]` | index head_dim = 128 |
| `indexer.wq_b` / `weights_proj` | `[8192, 1536]` / `[64, 7168]` | indexer Q / 权重 |
| `attn_sink` | `[128]` | 只进分母 |
| `wo_a` / `wo_b` | `[16384, 4096]` / `[7168, 16384]` | 16 组 × 1024 |
| `mlp.shared_experts.{gate,up,down}_proj` | `[3072,7168]` / `[3072,7168]` / `[7168,3072]` | W8A8 MXFP8，soft-clamp |

**无** `self_attn.wkv` / `kv_norm`。
