# Ratio-2 Overlap 压缩器算子规格（Prefill + Decode 统一）

> 接口对齐：算子规格分析 §1.10.2 ② compress
> 适用阶段：prefill / chunkprefill / decode / target_verify（四态合一，同一接口）

---

## 1. 概述

ratio-2 overlap 压缩器将隐层 `x` 投影为压缩 KV。核心特性：

- **overlap 强制**：每个压缩块覆盖 R=2 个 token；query 落在块边界时还需看前一块的后半（open-overlap），raw 可见窗口宽 2R-1=3，压缩池化窗口宽 2R=4。
- **两次调用**：调度层按 `D_c` 参数化调用两次——主实例（D_c=512）与私有实例（D_c=128），共享批次几何，权重各独立。
- **三件事一次完成**：① 从 `state_cache` 读历史窗口 → ② overlap 池化产出压缩 KV、按 `slot` 写 `comp_cache` → ③ 写回 `state_cache` 环尾 + 写 `kv_fun_ring_cache`（仅主实例）。
- **全层唯一拥有 state 读写的算子**，主/私有 state 各一份。

### 计算流程图（主实例 `D = 512`）

```text
                本步输入 x : [T, 7168]  (BF16 或 FP8；TND 合轴: T = Σ 段长)
                         │                │
               × wkv.T   │                │ × wgate.T   (BF16 或 W8A8 MXFP8；
                         ▼                ▼              FP32 累加并保留 FP32)
               kv_full [T, 1024]     gate_full [T, 1024]
                 │          │             │
                 │          └──────┬──────┘
                 │                 ▼
                 │   仅有效前缀 (lp < u, u = seqused[b]) 参与，严格【先读后写】：
                 │     state_cache[row, p % C, 2048] FP32  (GM 持久·C 行环·pre-APE)
                 │     ├─ ① 先读历史 [p-3, p-2, p-1] 参与下方闭块池化
                 │     └─ ② 再将当前投影 [kv_full | gate_full] 写回槽 p % C
                 │                 │
        ┌────────┘                 ▼
        │ 取后半            【仅当有效位置 p 为奇数时闭合 1 块，本步共 M_t 块】
        │ [:, 512:]         3 行历史 + 当前投影，拼出 4 行 Overlap 窗：
        ▼                     行 0, 1 (p-3, p-2 前块): 取前半 (kv_前, gate_前)  [首块填 0/-inf]
     kv_own [T, 512]          行 2, 3 (p-1, p   本块): 取后半 (kv_后, gate_后)
        │                          │                      │
        │                          ▼                      ▼
        │                 kv_win [M_t, 4, 512]    gate_win [M_t, 4, 512]
        │                          │                      │
        │                          │                      ▼  (可选) + APE[2, 1024]
        │                          │                softmax(dim=4行) FP32
        │                          │                      │
        │                          │                      ▼
        │                          │                weights [M_t, 4, 512]
        │                          │                      │
        │                          └──────────┬───────────┘
        │                                     ▼
        │                        加权求和: sum(weights * kv_win, dim=4行)
        │                                     │
        │                                     ▼
        │                             pooled [M_t, 512]  (FP32 直接进入 RMSNorm)
        │                                     │
        ▼                                     ▼
  RMSNorm(·, norm_w)                    RMSNorm(·, norm_w)
        │                                     │
        ├──► (want_raw=1)                     ▼ (quant_mode=1 时接 MXFP8 编码)
        │    kv_raw [T, 512] BF16        按 slot[b, j] 散写 GM 持久页池 (slot=-1 跳过):
        │    (padding 尾部行清零)              comp_cache [num_blocks, 128, 1, 512]
        │                                (quant_mode=1 为 uint8 [..., 528])
        ▼ (按绝对位置 p%W 写入 raw 环；quant_mode=1 时接 MXFP8 编码)
  原地更新 GM: kv_fun_ring_cache [B, W, 512]  (quant_mode=1 为 uint8 [B, W, 528])
  + 输出: raw_idx [T, 3] INT32  (padding 行填 -1)
```

> 注：上图以主实例 `D = 512` 为例；私有实例 `D = 128` 流程同构（维度缩为 `128 / 256 / 512`，`pooled` 以 FP32 直入 RMSNorm，`quant_mode=1` 页池步幅 `144B` 且尾 12B 写零），仅省略左侧全部 raw 支路。

---

## 2. 配置

| 字段 | 值 | 说明 |
|---|---|---|
| `hidden` (H) | 7168 | 模型隐层 |
| `cmp_ratio` (R) | 2 | 压缩比，固定 |
| `coff` | 2 | wkv/wgate 各 2 段（前半/后半） |
| `D_c` | 512 / 128 | 主实例 / 私有实例 |
| `page_size` | 128 | 固定页大小 |
| `norm_eps` | 1e-6 | RMSNorm eps |
| `cache_mode` | 2 | 环形 |

---

## 3. 两个实例

| 维度 | 主实例 compress_main | 私有实例 compress_indexer |
|---|---|---|
| `D_c` | 512 | 128 |
| `wkv` / `wgate` | `[1024, 7168]` 各一套 | `[256, 7168]` 各一套（独立权重） |
| `ape` | `[2, 1024]` fp32 | `[2, 256]` fp32 |
| `norm_w` | `[512]` bf16 | `[128]` bf16 |
| `state_cache` | `[num_state_slots, C, 2048]` fp32 | `[num_state_slots, C, 512]` fp32 |
| 写哪个 comp 池 | `kv_comp_cache` | `idx_comp_cache` |
| 产 raw | ✓（`kv_raw` + `kv_fun_ring_cache` + `raw_idx`） | ✗（零 raw 产出） |
| 下游消费 | 下游注意力算子的 comp 段 + raw 段 | 下游索引打分 + comp 段 |

> **一次调用只服务一个实例**。两实例在权重/state/comp 池上完全独立，可共享输入及批次几何（`x / cu_seqlens / start_pos / seqused / comp_offsets`）。两池的物理行分配一致时还可共享 `slot`。

---

## 4. 统一接口（TND）

整网按阶段选择模块：prefill / chunkprefill 使用 `linear_compress_rmsnorm_prefill`，decode / target_verify 使用 `linear_compress_rmsnorm_decode`。两个模块公开相同的 `build_kernel` 与调用签名。

设备日志和 profiling 中，prefill / chunkprefill 对应 `compressor_prefill_kernel`，decode / target_verify 对应 `compressor_decode_kernel`。

下面以 BF16、D=512、单请求为例。假设已有 NPU 上连续的 BF16 张量：`x_prefill[8,7168]`、`x_verify[6,7168]`、`wkv/wgate[1024,7168]` 和 `norm_w[512]`。先 prefill 位置 0–7，再用同一组缓存验证位置 8–13 的六个候选。

```python
import torch
import linear_compress_rmsnorm_prefill as prefill
import linear_compress_rmsnorm_decode as decode

device = x_prefill.device
def i32(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

state_cache = torch.zeros((4, 8, 2048), dtype=torch.float32, device=device)
comp_cache = torch.zeros((1, 128, 1, 512), dtype=torch.bfloat16, device=device)
raw_ring = torch.zeros((1, 8, 512), dtype=torch.bfloat16, device=device)

def build(module):
    return module.build_kernel(
        max_reqs=1,                    # 单次调用最多 1 个请求
        hidden=7168,                   # 投影输入宽度 H
        dim=512,                       # 压缩输出宽度 D
        slots=state_cache.shape[0],    # 历史池共有 4 个物理槽
        capacity=state_cache.shape[1], # 每槽保存 8 行历史投影
        cache_rows=128,                # 压缩页池总行数，本例为 1 页 × 128 行
        eps=1e-6,                      # RMSNorm 的 epsilon
        max_T=None,                    # 不额外限制本批 T
        max_q_len=None,                # 不额外限制段长；decode 仍须 q≤C−2
        weight_dtype=0,                # BF16 输入和权重投影
        quant_mode=0,                  # 压缩页池和 raw 环均存 BF16
        want_raw=1,                    # 额外写出连续 BF16 kv_raw
    )

def run(launch, x, start, page_rows, *, need_ring_indices):
    t = x.shape[0]
    raw = torch.empty((t, 512), dtype=torch.bfloat16, device=device)
    idx = torch.empty((t, 3), dtype=torch.int32, device=device) if need_ring_indices else None
    launch(
        x=x,                              # 输入 [T,7168]，本例 T 为 8 或 6
        cu_seqlens=i32([0, t]),           # 输入 [B+1]，请求占用 TND 的第 0 至 t-1 行
        start_pos=i32([start]),           # 输入 [B]，首 token 的绝对位置为 0 或 8
        wkv=wkv,                          # 输入 [1024,7168]，KV 投影权重
        wgate=wgate,                      # 输入 [1024,7168]，gate 投影权重
        ape=None,                         # 可选输入 [2,1024] FP32，本例关闭位置偏置
        norm_w=norm_w,                    # 输入 [512]，RMSNorm 逐元素权重
        state_cache=state_cache,          # 读写 [4,8,2048] FP32，投影写入行 p % 8
        state_indices=i32([2]),           # 输入 [B]，本请求使用 state_cache[2]
        slot=i32([page_rows]),            # 输入 [B,块数上限]，各闭合块的页池物理行号
        comp_offsets=i32([len(page_rows)]), # 输入 [B]，本请求本步闭合块数，分别为 4、3
        comp_cache=comp_cache,            # 写入 [1,128,1,512] BF16，按 slot 定位
        seqused=None,                     # 可选输入 [B]，None 表示本段所有 token 有效
        x_scale=None,                     # 预量化激活的 scale，本例使用 BF16 激活
        wkv_scale=None,                   # MXFP8 KV 权重的 scale，本例使用 BF16 权重
        wgate_scale=None,                 # MXFP8 gate 权重的 scale，本例使用 BF16 权重
        kv_raw=raw,                       # 输出 [T,512] BF16，由调用方预分配
        kv_fun_ring_cache=raw_ring,       # 读写 [1,8,512] BF16，按请求和 p % 8 寻址
        raw_idx=idx,                      # 输出 [T,3] INT32，每个 query 可见的 raw 环行号
    )
    return raw, idx

prefill_raw, prefill_idx = run(build(prefill), x=x_prefill, start=0, page_rows=[0, 1, 2, 3], need_ring_indices=False)
verify_raw, verify_idx = run(build(decode), x=x_verify, start=8, page_rows=[4, 5, 6], need_ring_indices=True)
```

这里 `slots=4` 是历史池总槽数，`state_indices=[2]` 让该请求使用第 2 号历史槽。`slot=[[4,5,6]]` 则是本次调用的压缩页池目的行，分别接收位置 9、11、13 闭合的压缩块。示例传入 `seqused=None`，表示六个候选全部参与本轮计算。若事后只接受前两个，下一轮从绝对位置 10 继续，调度器保留页池行 4，并可回收行 5、6。prefill 的连续 kv_raw 使用框架自己的 TND 行号；chunk 跨界所需的最多两行历史须在覆写旧环前取得。

launch 返回 None，示例中的 run 返回预分配的结果缓冲。两个阶段原地更新同一请求的缓存。chunk 长度通过 TND 边界传入；decode 的候选长度限制为 C−2。跨阶段变更容量时按绝对位置迁移有效历史。


prefill、chunkprefill、decode、target_verify **共用同一套参数**，差异仅在取值（见 §5）。

| 方向 | 参数 | 形状 / 值 | dtype | 说明 |
|---|---|---|---|---|
| 输入 | `x` | `[T, 7168]` | bf16 或 fp8_e4m3 | 本步 token 合轴；`weight_dtype=0` 为 `bf16`，`weight_dtype=1` 可选 `fp8_e4m3`（配 `x_scale`）或 `bf16`（核内即时量化为 MXFP8）；两实例传同一 tensor 指针（无拷贝） |
| 输入 | `cu_seqlens` | `[B+1]` | INT32 | 请求边界；两实例共用 |
| 输入 | `start_pos` | `[B]` | INT32 | 每请求首 token 绝对位置；两实例共用 |
| 输入 | `seqused`（可选） | `[B]` | INT32 | 每个请求在本次调用中实际参与压缩的前缀 token 数。省略时取该请求的 TND 段长；两实例共用 |
| 输入 | `wkv` / `wgate` | `[coff·D_c, 7168]` | bf16 或 fp8_e4m3 | 实例私有；主 `[1024,7168]`、私有 `[256,7168]`；`weight_dtype=1` 时为 MXFP8 数据 |
| 输入（`weight_dtype=1`） | `wkv_scale` / `wgate_scale` | `[coff·D_c, 224]` | uint8 (UE8M0) | 实例私有 MXFP8 块缩放因子（每 32 维一组）；`weight_dtype=0` 时置空 |
| 输入（`weight_dtype=1`，可选） | `x_scale` | `[T, 224]` | uint8 (UE8M0) | 激活侧 MXFP8 块缩放因子（每 32 维一组）；`x` 为 `fp8_e4m3` 时必传，`x` 为 `bf16` 时置空并由核内即时量化 |
| 输入 | `ape` | `[2, coff·D_c]` | fp32 | 实例私有；按块内相位 0/1 加。**永不量化** |
| 输入 | `norm_w` | `[D_c]` | bf16 | 实例私有 |
| 输入/输出 | `state_cache` | `[num_state_slots, C, 4·D_c]` | fp32 | 实例私有压缩历史窗口。**先读后写**，保持 fp32 |
| 输入 | `state_indices` | `[B]` | INT32 | 每请求在 `state_cache` 的行号；负数为 pad 请求，槽 0 有效；pad 请求（不读不写） |
| 输入 | `slot` | `[B, comp_offsets_max]` | INT32 | 压缩 KV 写位置：`page = slot//page_size`、`row = slot%page_size`；`-1` 跳过该闭合块的页池写入，仍占闭合块编号 |
| 输入 | `comp_offsets` | `[B]` | INT32 | 活跃请求的闭合数为 `floor((s+u)/2) - floor(s/2)`，pad 请求为 0；launcher 核对计数，kernel 按位置计算闭合块编号；`slot=-1` 不减少计数 |
| 输入/输出 | `comp_cache`（`quant_mode=0`） | `[num_blocks,128,1,D_c]` | bf16 | 每个闭合块产一个压缩 token，占一行。物理行号 `z=slot[b,j]` 对应 `[z//128,z%128,0,:]`；`z=-1` 跳过写入。每行存 `D_c` 个 BF16 值，无 scale。 |
| 输入/输出 | `comp_cache`（`quant_mode=1`） | D=128：`[num_blocks,128,1,144]`；D=512：`[num_blocks,128,1,528]` | uint8 | 每个压缩 token 一行，按同一 `slot` 规则寻址。**D=128**：`row[0:128]` 为 FP8 data，`row[128:132]` 为 4 个 scale，`row[132:144]` 填零，步幅 144 B。**D=512**：`row[0:512]` 为 FP8 data，`row[512:528]` 为 16 个 scale，无填充，步幅 528 B。 |
| 输入/输出 | `kv_fun_ring_cache`（raw 环，`quant_mode=0`） | `[B,W,512]` | bf16 | 仅 D=512。prefill/chunkprefill 仅写本段末尾 min(u,W) 个有效 token；decode 写每个有效 token。绝对位置 `p` 对应 `[b,p%W,:]`。每行存 512 个 BF16 值，无 scale。 |
| 输入/输出 | `kv_fun_ring_cache`（raw 环，`quant_mode=1`） | `[B,W,528]` | uint8 | 仅 D=512。prefill/chunkprefill 仅写本段末尾 min(u,W) 个有效 token；decode 写每个有效 token。`row=kv_fun_ring_cache[b,p%W,:]`。`row[0:512]` 为 FP8 data，`row[512:528]` 为 16 个 scale，无填充，步幅 528 B。回绕时 data 与 scale 同行覆盖。 |
| 输出 | `kv_raw` | `[T, D_c]` | bf16 | **仅主实例、`want_raw=1`**：本步有效 token 的已 norm raw KV，padding 行置零 |
| 输出 | `raw_idx` | `[T, 3]` | INT32 | **仅主实例**：decode/target_verify 必传；prefill/chunkprefill 可传 None，跳过索引计算和写回。传入时为物理环槽号，`-1` 补齐 |

两种 MXFP8 缓存均按字节寻址。通道 `d` 的 E4M3FN 数据字节是 `row[d]`，对应的 UE8M0 scale 字节是 `row[D_c + d//32]`。每连续 32 个通道共用一个 scale，同一行的所有 scale 紧跟在全部 data 之后。

**属性（kernel 常量）**

| 属性 | 值 | 说明 |
|---|---|---|
| `cmp_ratio` / `coff` | 2 / 2 | 固定；两实例相同 |
| `D_c` | 512 / 128 | 实例私有 |
| `page_size` | 128 | `slot` 位宽分解依据 |
| `weight_dtype` | 0（bf16）/ 1（mxfp8） | 实例私有；主/私有可不同，`1` 走 W8A8 MXFP8 Cube |
| `quant_mode` | 0（bf16）/ 1（mxfp8） | 只改 `comp_cache` / `kv_fun_ring_cache` 行宽与 dtype |
| `want_raw` | 0（默认）/ 1 | 仅 D=512 可启用。两种缓存格式下均输出连续 BF16 kv_raw；关闭时仅省略 kv_raw，raw 环仍必传，raw_idx 是否可省由阶段决定 |
| `mx_block` | 32 | MXFP8 量化块宽：投影侧与 KV 侧均按每 32 元素一组 UE8M0 scale |
| `cache_mode` | 2（环形） | 两实例相同 |

---

## 5. 四态语义（同一接口，取值不同）

| 态 | T | `start_pos` | `state_cache` 行为 | `raw_idx` | 说明 |
|---|---|---|---|---|---|
| **prefill** | ΣS | 0 | 从空环播种后写满；块数 = S//2 | 物理槽 p%W；整段 attention 从连续 kv_raw 取数 | 一次产出全部压缩行 |
| **chunkprefill** | chunk_S | = past_seen（≠0） | 读前 chunk 尾 `min(S,2R-1)` 行 → 续写 | 按绝对位置对 W 取余 | 首块可能半叠前 chunk 尾 |
| **decode** | B | = past_seen | 单 token 环形刷新，闭合才写池 | 见 §8 奇偶规则 | T=B，1 token/请求 |
| **target_verify** | Σq_b（等长时 q_len·B） | = past_seen | 计算全部有效候选，逐块闭合 | 每 draft 一个元组 | 候选前向与续步见 §14.2 |

**统一要点**：四态走同一套 overlap 池化逻辑，差异仅体现在：
1. `T`（token 总数）与 `start_pos`（每请求起点）；
2. `state_cache` 初始状态（空环 vs 已播种）；
3. 各阶段为 raw 环提供的容量 W。

---

## 6. 计算逻辑（统一伪代码）

```text
# ② 被调用两次：调用 A = 主实例(D_c=512)，调用 B = 私有实例(D_c=128)
# 公共批次几何：x, cu_seqlens, start_pos, seqused, slot, comp_offsets

for b in range(B):
    row   = state_indices[b]
    if row < 0: continue                          # pad 请求，跳过

    s, q = start_pos[b], seq_len[b]
    u = seqused[b] if supplied else q
    j = 0
    for lp in range(u):
        p, t = s+lp, cu_seqlens[b]+lp
        current = cat(kv_projection_fp32(t), gate_projection_fp32(t))
        if p % 2 == 1:
            # 三个历史行按绝对位置读；越界行使用首块掩码
            hist = read_history(row, [p-3,p-2,p-1])
            window = [front(hist[0]), front(hist[1]), back(hist[2]), back(current)]
            pooled = pool_fp32(window, ape)  # 相位 0,1,0,1
            comp = rmsnorm(pooled, norm_w).bf16()
            if slot[b,j] >= 0: store_comp(slot[b,j], comp, quant_mode)
            j += 1
        state_cache[row,p%C] = current
        if is_main: emit_raw(b, t, rmsnorm(kv_back(current), norm_w).bf16())
    if is_main:
        finish_raw_window_and_indices(b, s, q, u)  # 整理窗口、清padding 行、产出 raw_idx
```

完整舍入链路、W8A8 MXFP8、raw 窗口、量化缓存与验收边界以本文件 §13–§16 为准。伪代码定义数据依赖，不要求单 kernel 或逐 token 串行执行；并行实现须保证先读历史后写回。

本仓库的 BF16 decode 与 target_verify 关闭 RoPE。两种 D 的池化加权和均以 FP32 进入 RMSNorm。

以下 BF16 计算规则适用于 prefill、chunkprefill、decode 和 target_verify。两路投影在完整 K 维上以 FP32 累加，保留完整归约后的 FP32 结果。state 保存这份 pre-APE 投影。闭块时按时间依次取前块两行的前半和本块两行的后半，gate 按同一半段加对应相位的 APE。负位置的 KV 置零、logit 置负无穷。每通道跨四行做 FP32 softmax 和加权和，再以 FP32 加权和计算 RMSNorm。归一化使用同一份输入 v 计算分子和均方，结果为 BF16(v × rsqrt(mean(v²) + norm_eps) × norm_w)。

主实例对当前 KV 投影后半做 RMSNorm，按 p%W 写入该请求的 raw 环，want_raw=1 时同时写连续 kv_raw[t]。四态的索引与持久化规则见 §8、§14。


---

## 7. state_cache 槽布局

Prefill、chunkprefill、decode 与 target_verify 均取 `C = state_cache.shape[1]`，要求 C≥3。该缓冲可支持的 MTP 候选数为 `C−2`。例如 C=3、6、8、11 分别支持最多 1、4、6、9 个候选。Decode 每请求的物理段长 q≤C−2，有效输入数 u≤q。Prefill 与 chunkprefill 可处理超过 C 的序列，按绝对位置 p%C 循环播种，保留最近 min(S,C) 行供下一步使用。

```text
state_cache[row, :, :]   shape [C, 4·D_c]   fp32   pre-ape

  行 = 最近至多 C 个位置的投影：按绝对位置 p%C 寻址；按时间读取的最后一行最新

  [0      : D_c)     wkv 前半      ← 前块首半池化用
  [D_c    : 2·D_c)   wkv 后半      ← raw KV 现算 + 本块后半池化用
  [2·D_c  : 3·D_c)   wgate 前半    ← 池化打分（softmax 前再 + ape）
  [3·D_c  : 4·D_c)   wgate 后半    ← 本块后半打分
```

- **先读后写**：读最近 2R-1=3 行做池化，再写本步投影到环尾。
- **保持 fp32**：量化它会直接把误差叠进 score，破坏打分精度。
- 主/私有两环独立编址，按各自 `state_indices` 寻址，不可复用。

---

## 8. raw_idx 计算（统一公式，仅主实例）

对 token `t`（请求 `b`，局部位置 `lp`，绝对位置 `p = start_pos[b] + lp`）：

对有效位置 p，令 first=max(0,2*((p+1)//2-1))。对 j=0,1,2，若 first+j≤p，返回 (first+j)%W，否则填 -1。padding 的三个索引均填 -1。decode 消费者逐行 gather。prefill 的 raw_idx 仍为物理环槽号，较早 token 的值可能已不在环中。读取完整 prefill 需开启 want_raw=1，并用连续 TND 行号索引 kv_raw；chunk 边界之前的历史从调用前的历史取得。例如 W=8，p=16 时输出 [6,7,0]。

---

## 9. 量化变体（两个正交开关）

### 9.1 `weight_dtype`（投影侧 MXFP8 W8A8，实例私有）

| 值 | wkv/wgate | scale | 激活 `x` 与 `x_scale` | 说明 |
|---|---|---|---|---|
| 0 | bf16 | 置空 | `x` 为 bf16，`x_scale` 置空 | 默认 BF16 投影 |
| 1 | fp8_e4m3 | `wkv_scale`/`wgate_scale` `[N, 224]` uint8 (UE8M0) | 可选：① 预量化 `x`（fp8_e4m3）+ `x_scale`（`[T, 224]` UE8M0）；② `x`（bf16）+ `x_scale=None`（核内即时量化为 MXFP8） | 走 W8A8 MXFP8 Cube GEMM，FP32 累加，与 bf16 路径同舍入点 |

- 主/私有 `weight_dtype` **可以不同**（各自配自己的权重与 scale）。
- `ape` / `norm_w` 永远 fp32/bf16，不参与权重量化。
- `x` 为 bf16 时的核内即时量化与 §9.2 KV 池量化共用同一套 per-32 MXFP8 编码规则；`wkv_scale` / `wgate_scale` / `x_scale` 均采用朴素行主序 `uint8 (UE8M0)`。

### 9.2 `quant_mode`（KV 池量化，与下游注意力算子同值）

| 值 | comp_cache / kv_fun_ring_cache | 行宽 | 说明 |
|---|---|---|---|
| 0 | bf16 | D_c | BF16 缓存 |
| 1 | uint8（行内 `[data | scale]` 尾接） | D_c + D_c//32（主有效 528、步幅 528 / 私有有效 132、步幅 144） | RMSNorm FP32 结果先转 BF16，再按 §15.2 编码，raw 段由 `kv_fun_ring_cache` 承载 |

物理页池形状为 `[num_blocks, 128, 1, stride_bytes]`，主实例 raw 池形状为 `[B, W, 528]`，均为 `uint8`（`quant_mode=1`）。`D=128` 有效行的 `[132, 144)` 填充字节**须写零**（消费者跳过，`slot=-1` 不写任何字节），物理布局与固定编码算法见 §15。

- `quant_mode` 必须在 ② 与下游注意力算子之间**保持一致**。
- `weight_dtype` 与 `quant_mode` **互相独立**：权重 bf16 + KV 池 mxfp8 是最常见组合。
- `state_cache` **不随 `quant_mode` 变化**，始终 fp32。

---

## 10. 接口冗余分析（两次调用的共享项）

| 参数 | 两次是否重复 | 处理建议 |
|---|---|---|
| `x` | 是（同一指针） | 保留（跨调用无共享状态可省） |
| `cu_seqlens` / `start_pos` / `seqused` | 是（冗余） | 保留，利于单算子抠测；fused 包装层可复用 |
| `slot` / `comp_offsets` | 是（冗余） | comp_offsets 可共享；仅当两池为同一逻辑块分配相同且有效的物理行号时共享 slot |
| `state_indices` | 否（各一套 state 池） | 各传 |
| `wkv/wgate/ape/norm_w/D_c` | 否（各自权重） | 各传 |
| `state_cache` / `comp_cache` | 否（各一份） | 各传 |
| `kv_raw/kv_fun_ring_cache/raw_idx` | 私有实例不需要 | 私有调用不暴露这些参数 |

---

## 11. 关键约束

1. **overlap 强制**：首块无前块时，越界行 score 填 `-inf`、kv 填 0（不可用大负数近似）。
2. **块闭合判据**：`p % R == R-1`（R=2 即所有奇数位置）。
3. **D=512 产 raw，D=128 零 raw**：主实例按 want_raw 选择输出 `kv_raw`，并生成 `kv_fun_ring_cache`/`raw_idx`，私有实例完全不产，与下游索引 compress 接口同形。
4. **两次调用独立**：主/私有 `state_cache`、`comp_cache`、权重各一份；闭合数 comp_offsets 相同，slot 按各自页池的实际分配传入。
5. **尾部残块不产 comp**：序列末尾 p 为偶数时不写 `comp_cache`，但每个有效 token 均产 raw 并写入 raw 缓冲。
6. **state_cache 不量化**：是池化 + softmax 的精确输入，量化会直接污染 score。
7. **want_raw 只控制连续 BF16 kv_raw**：prefill 的完整 raw 段可从连续 kv_raw 读取，decode 历史由 `kv_fun_ring_cache` 承载，仅主实例更新 raw 环并输出 raw_idx。
8. **chunkprefill 首块**：投影 state 提供最近至多 3 行历史，raw 环提供最近至多 2 行已接受历史；`start_pos > 0` 时缺历史为非法调用，由调度器确保槽已为当前请求和位置播种；算子无法从缓存内容判断历史归属。新序列显式以 `start_pos = 0` 开始。

---

## 12. 验收口径

PyTorch 参考入口为 `test_csa.py::compress_ref(x, cu_seqlens, start_pos, wkv, wgate, ape, norm_w, ..., seqused=None, kv_fun_ring_cache=..., ...)`，其张量参数名与设备 launch 一致；`D_c / weight_dtype / norm_eps / seqused` 作为关键字传入。`build_kernel` 接受 `max_reqs, hidden, dim, slots, capacity, cache_rows, eps` 与 `max_T / max_q_len / weight_dtype / quant_mode / want_raw`。`compress_ref` 当前只实现一次前向（prefill / chunkprefill / decode 单步 / 整个 verify 候选段等价），不区分 stage。对拍时分别为参考与设备准备独立的缓存副本。接口表中的 comp 结果均指 comp_cache 内有效行。


- **② compress**：`kv_comp` / `kv_raw` / `idx_comp` 与参考压缩器逐序列容差内一致（见 §16）；主/私有两次调用各自与对应实例独立路径一致。
- **chunkprefill**：核对投影 state 的末尾 `min(S,C)` 行与逐 token 播种结果一致（S 为累计已接受长度），并将连续 kv_raw 及 raw 环保留的尾部与全序列 raw 对照，S 奇数重点覆盖。
- **decode vs prefill**：单步 decode 复现 prefill 对应 token 行。
- **MXFP8**（`quant_mode=1`）：同一 BF16 输入的编码与 §15.2 参考逐字节一致（含 `D=128` 写零 padding）；端到端按 §16 比较，不要求有损反量化与 BF16 原值逐位相等。
- **W8A8 MXFP8**（`weight_dtype=1`）：覆盖预量化 `fp8_e4m3 x + x_scale` 与 `bf16 x` 核内即时量化两种入口；参考使用同一 FP8 激活、权重及 UE8M0 scale，相对原始 BF16 模型的量化损失另行报告。

---

## 13. 精度与 W8A8 MXFP8 完整契约

本算子不执行 RoPE，不接收 rotary 参数，comp/raw 输出均未旋转。完整计算与舍入链路如下：

1. 完整 K 归约后的 FP32 投影直接供 pre-APE state、池化与 raw RMSNorm 使用。
2. `gate + APE`、稳定 softmax、加权 KV 求和均为 FP32。softmax 沿窗口 token 维，对每个 D 通道独立计算。
3. 四个候选的 APE 切片依次为 `ape[0, :D]`、`ape[1, :D]`、`ape[0, D:]`、`ape[1, D:]`。
4. D=512 和 D=128 均保留 FP32 加权和，直接进入 RMSNorm。
5. RMSNorm 按 FP32 计算 `z * rsqrt(mean(z * z) + norm_eps) * float(norm_w)`，最后转 BF16。
6. `quant_mode = 0` 存该 BF16；`quant_mode = 1` 对该 BF16 执行 §15.2 MXFP8 编码。
7. raw 使用 `wkv` 后 D 通道，直接进入步骤 5–6，无池化和 APE。

`weight_dtype = 1` 表示 **W8A8 MXFP8** 投影，沿 K=7168 连续 32 元素分组，共 224 组，与 Ascend 950DT 原生 MXFP8 Cube 硬件对齐：

- 权重由调用方预量化为 `fp8_e4m3fn` + 朴素行主序 `uint8 (UE8M0)` 缩放因子 `wkv_scale` / `wgate_scale` `[N, 224]`；反量化值 `W_hat[n, k] = float(Wq[n, k]) * 2^(Wscale[n, k//32] - 127)`。
- 激活 `x` 支持两种入口：
  1. **上游已量化**：`x` 为 `fp8_e4m3fn` `[T, 7168]`，且必传朴素行主序 `x_scale` `uint8 (UE8M0)` `[T, 224]`，直接进入 MXFP8 Cube GEMM；
  2. **上游未量化**：`x` 为 `bf16` `[T, 7168]` 且 `x_scale` 置空，核内按 §15.2 同一套 per-32 MXFP8 算法即时量化出 `(Xq, Xscale)` 后进入 MXFP8 Cube GEMM。
- `weight_dtype = 0` 时权重与激活 scale 均置空；`weight_dtype = 1` 时权重 scale 必填，`x_scale` 与 `x` 的 dtype 配套（`fp8_e4m3fn` 必传、`bf16` 置空）。
- 第一版输入域为有限数，并要求所需 FP32 中间值可表示；不支持 NaN/Inf 输入，不要求热路径额外检测。

数学参考（`g = 0..223`，`i = 0..31`，`s_x(t, g) = 2^(Xscale[t, g] - 127)`，`s_w(n, g) = 2^(Wscale[n, g] - 127)`）：
```text
Y[t, n] = sum_g (s_x(t, g) * s_w(n, g) *
                 sum_i (float(Xq[t, 32*g + i]) * float(Wq[n, 32*g + i])))
projected = FP32(Y)
```
各组缩放贡献以 FP32 累加；归约顺序可优化，按 §16 容差验收。

---

## 14. raw 窗口与提交完整契约

令 s 为绝对起点，q 为该请求的 TND 段长，h=min(s,2)。本次调用处理前 u 个 token：传入 seqused 时 u=seqused[b]，要求 0≤u≤q；省略时 u=q。

例如 q=6，若末两行是 padding，传 seqused[b]=4。若六行都参与 target forward，传 6 或省略。随后 verify 若只接受前两个，框架将下一轮 start_pos 设为 s+2；本轮仍按六个候选计算。

### 14.1 持久 raw 环

W 从 kv_fun_ring_cache.shape[1] 获取，与投影环容量 C 独立。prefill/chunkprefill 要求 W>0，只将本段最后 min(u,W) 个有效 token 按绝对位置取余写环；padding 不修改环。接下来的 decode 若复用该环，按 decode 的容量要求分配。decode/target_verify 的每个非空活跃请求要求 W ≥ h+q。本步按 (s+r)%W 写入，r<u 写 raw，其余写零（MXFP8 整行含 scale 全零）。历史行原位保留，q=0 不改环。负 state_indices 不改持久状态。有效请求的 state 槽和非负页池写地址不得冲突。

同一请求须等本轮消费者完成后才能覆盖对应行。更换 raw 环宽度或从 prefill 切到不同容量的 decode 缓冲时，将最近 h 行已接受 raw 从 a%W_old 复制到 a%W_new；量化行连同 scale 按字节复制。请求重排时随请求绑定对应缓存。prefill 与 decode 复用同一宽度和缓冲区时，尾部历史已在目标物理槽中。

### 14.2 闭合块与 verify 时序

- `comp_offsets[b] = floor((s + u) / 2) - floor(s / 2)`。`slot[b, j]` 对应本次第 `j` 个闭合块，`-1` 只跳过写入，不减少 `j` 或 `comp_offsets`。
- `slot` 第二维容量至少为 `max(comp_offsets)`，所有非负 `slot` 均在页池容量内。
- 验证前向处理全部有效输入 u，紧凑 TND 可省略 seqused。活跃请求 u>0 时，框架事后确定实际推进数 1≤a≤u，下一轮从 s+a 开始，重新使用同一 state 槽。q≤C−2 时，按 p%C 写回全部有效投影后仍保留下一次可能需要的最老位置 s−2。读本轮历史须先于可能覆盖它的写入。u=0 的空输入不推进。
- 框架仅发布已接受前缀的闭合块映射，在本轮消费者完成后回收其余物理 slot。有效候选均生成正常 raw 与索引，核只对输入 padding 清零。

---

## 15. 量化缓存与 MXFP8 统一编码契约

### 15.1 物理字节布局

data 使用 `E4M3FN`，沿通道每 `mx_block = 32` 元素一组，不跨行。每组一个 `UE8M0` 反量化 scale 字节，`e ∈ [0, 254]` 表示 `2^(e - 127)`，`255` 为 NaN 保留编码，有限输入路径不产生 `255`。

| D | data 字节范围 | scale 字节范围 | padding | 步幅 L |
|---|---|---|---|---|
| 512 | `[0, 512)` | `[512, 528)` | 无 | 528B |
| 128 | `[0, 128)` | `[128, 132)` | `[132, 144)` | 144B |

- `quant_mode = 1` 的 `comp_cache` 物理 shape 为 `uint8 [num_blocks, 128, 1, L]`，C 连续。
- 主实例 `kv_fun_ring_cache` 为 `uint8 [B, W, 528]`，C 连续；私有实例不产 raw。
- 页面行地址为 `base + (page * 128 + row) * L`，第 `g` 组 scale 位于 `行首 + D + g`。
- data 字节保存 FP8 位模式，不是将浮点数值转为整数。
- **有效行 padding（`D=128` 的 `[132, 144)`）须写零**，下游跳过；`slot = -1` 不写任何字节。
- BF16 模式采用接口表 shape 和连续元素布局。
- 下游必须按本 ABI 解码，接入已有注意力实现时需核对布局一致。

### 15.2 固定 MXFP8 量化算法（对齐 `deepinfer` Ascend 950DT 约定）

本算法由 **KV 池量化（输入为 RMSNorm 输出经 BF16 舍入后的数值）** 与 **投影侧 `bf16 x` 核内即时量化** 共用。对每个连续 32 元素组：

```text
a          = max(abs(float(z)))
clamped    = max(a, 1e-4)
bits       = uint32_bits(float32(clamped * (1.0 / 448.0)))
scale_byte = clamp((bits + 0x007FFFFF) >> 23, 0, 254)   # 向上取整到 2 的整数次幂；全 0 块固定得 105 (2^-22)
inv_scale  = float32_from_bits((254 - scale_byte) << 23) # 精确 2^(127 - scale_byte)
data       = E4M3FN_RNE_SAT(float(z) * inv_scale)
```

- **RNE** 为最近偶数舍入，**SAT** 为饱和到 `±448`，保留次正规数；全零组统一输出正零 `data`、固定 `scale_byte = 105`（对应 $2^{-22}$）。
- `+ 0x007FFFFF`（尾数全置 1）与 `((bits - 1) >> 23) + 1` 在有限正输入上逐位等价，参考实现见 `test_csa.py::quantize_mxfp8_matrix`。
- 因 scale 严格向上取整，所有有限输入缩放后天然落于 `[-448, 448]` 不溢出；解码公式为 `float(data[d]) * 2^(scale_byte[d // 32] - 127)`。
- 指数选择遵循上述位运算精确定义，优化实现须在二次幂阈值及相邻值上与参考逐字节一致。
- 第一版不支持 NaN/Inf 输入，要求有效路径 FP32 中间值有限且可表示。

---

## 16. 补充验收与实施边界

1. **BF16 同路径参考**：使用逐元素 `atol = 1e-3`、`rtol = 2e-2`。先核对投影、池化和 RMSNorm，再核对页池与 raw 缓冲。
2. **MXFP8 单测逐字节一致**：相同 BF16 输入的编码与 §15.2 参考逐字节一致，覆盖全零（`scale_byte = 105`）、`< 1e-4` 极小值、正负、最大值、次正规数、舍入中点、二次幂阈值两侧以及 `D=128` 写零 padding。
3. **端到端量化验收**：先执行 §13 同一舍入链路，再执行 §15.2 编码；解码输出与该参考按 `atol = 1e-3`、`rtol = 2e-2` 比较。量化阈值附近失败须定位最早中间差异，不直接放宽阈值；不同归约顺序不强制端到端编码逐字节一致。
4. **量化损失独立报告**：解码值与量化前 BF16 的最大绝对误差、相对 L2 误差单独报告，模型损失门槛由模型评估确定，不要求有损量化逐位等价。
5. **W8A8 MXFP8 验收**：同时覆盖预量化 `fp8_e4m3 x + x_scale` 与 `bf16 x` 核内即时量化两条入口；正确性参考使用同一 `(Xq, Xscale, Wq, Wscale)`，相对原始 BF16 模型的量化误差另行报告，不能用 BF16 投影替代 W8A8 正确性参考。
6. **全边界窗口矩阵**：覆盖 `s` 奇偶、`q = 0 / 1 / 6 / 长 prefill`、`u = 0 / 1 / q-1 / q`（合法组合）、`s < 3`、请求重排、扩容、`slot = -1`、pad 请求及两个 `D`。
7. **增量等价性**：`chunkprefill` / `decode` / `target_verify` 对同一接受序列须与一次 `prefill` 参考一致，核对下一步所需的历史投影、每个接受 query 的 `raw_idx`、raw 环回绕及 padding 行不提交。
8. **实现自由度**：本统一规格本身不强制单 kernel，可拆分或融合，但调用完成时所有输出和持久缓存须满足契约，并保证旧历史读取与写回不竞争（Decode 专项交付仍以单次 launch 为性能目标）。
9. **实施状态说明**：文档补全不代表现有 TileLang 代码已支持全部路径，W8A8 MXFP8 与 KV 缓存量化需按本契约分别实现与真机验证。

在解压目录运行 `python test_csa.py d512 <weight_dtype> [pool_size]`（或 `d128`）可验证接口、参考结果和跨步缓存；`csa_dim` 模块为本目录之外的集成封装。在配置了 torch_npu 与 Ascend TileLang 的 9582 环境中，测试还会运行 prefill 与 decode 实卡用例。
