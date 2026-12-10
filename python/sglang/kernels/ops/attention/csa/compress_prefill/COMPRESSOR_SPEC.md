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

---

## 2. 配置

| 字段 | 值 | 说明 |
|---|---|---|
| `hidden` (H) | 7168 | 模型隐层 |
| `cmp_ratio` (R) | 2 | 压缩比，固定 |
| `coff` | 2 | wkv/wgate 各 2 段（前半/后半） |
| `D_c` | 512 / 128 | 主实例 / 私有实例 |
| `page_size` | 128 | `comp_cache` 页大小 |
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
| `state_cache` | `[num_state_slots, 3, 2048]` fp32 | `[num_state_slots, 3, 512]` fp32 |
| 写哪个 comp 池 | `kv_comp_cache` | `idx_comp_cache` |
| 产 raw | ✓（`kv_raw` + `kv_fun_ring_cache` + `raw_idx`） | ✗（零 raw 产出） |
| 下游消费 | 下游注意力算子的 comp 段 + raw 段 | 下游索引打分 + comp 段 |

> **一次调用只服务一个实例**。两实例在权重/state/comp 池上完全独立，只有张量无关的"批次几何"（`x / cu_seqlens / start_pos / seqused / slot / comp_offsets`）共享。

---

## 4. 统一接口（TND）

公开 Python 入口为 `compressor_prefill`。

prefill、chunkprefill、decode、target_verify **共用同一套参数**，差异仅在取值（见 §5）。

| 方向 | 参数 | 形状 / 值 | dtype | 说明 |
|---|---|---|---|---|
| 输入 | `x` | `[T, 7168]` | bf16 或 fp8_e4m3 | 本步 token 合轴；`weight_dtype=0` 为 `bf16`，`weight_dtype=1` 可选 `fp8_e4m3`（配 `x_scale`）或 `bf16`（核内即时量化为 MXFP8）；两实例传同一 tensor 指针（无拷贝） |
| 输入 | `cu_seqlens` | `[B+1]` | INT32 | 请求边界；两实例共用 |
| 输入 | `start_pos` | `[B]` | INT32 | 每请求首 token 绝对位置；两实例共用 |
| 输入 | `seqused`（可选） | `[B]` | INT32 | 每请求本步实际接受的前缀长度（≤ chunk 长度）；两实例共用 |
| 输入 | `wkv` / `wgate` | `[coff·D_c, 7168]` | bf16 或 fp8_e4m3 | 实例私有；主 `[1024,7168]`、私有 `[256,7168]`；`weight_dtype=1` 时为 MXFP8 数据 |
| 输入（`weight_dtype=1`） | `wkv_scale` / `wgate_scale` | `[coff·D_c, 224]` | uint8 (UE8M0) | 实例私有 MXFP8 块缩放因子（每 32 维一组）；`weight_dtype=0` 时置空 |
| 输入（`weight_dtype=1`，可选） | `x_scale` | `[T, 224]` | uint8 (UE8M0) | 激活侧 MXFP8 块缩放因子（每 32 维一组）；`x` 为 `fp8_e4m3` 时必传，`x` 为 `bf16` 时置空并由核内即时量化 |
| 输入 | `ape` | `[2, coff·D_c]` | fp32 | 实例私有；按块内相位 0/1 加。**永不量化** |
| 输入 | `norm_w` | `[D_c]` | bf16 | 实例私有 |
| 输入/输出 | `state_cache` | `[num_state_slots, 3, 4·D_c]` | fp32 | 实例私有压缩历史窗口。**先读后写**，保持 fp32 |
| 输入 | `state_indices` | `[B]` | INT32 | 每请求在 `state_cache` 的行号；负数为 pad 请求，槽 0 有效；pad 请求（不读不写） |
| 输入 | `slot` | `[B, comp_offsets_max]` | INT32 | 压缩 KV 写位置：`page = slot//page_size`、`row = slot%page_size`；`-1` 跳过该闭合块的页池写入，仍占闭合块编号 |
| 输入 | `comp_offsets` | `[B]` | INT32 | 活跃请求的闭合数为 `floor((s+u)/2) - floor(s/2)`，pad 请求为 0；`slot=-1` 不减少计数 |
| 输入/输出 | `comp_cache` | `[num_blocks, page_size, 1, D_c]` | bf16 | 实例私有输出池；量化时行宽变 `D_c + D_c//32`（主有效 528B、步幅 528B；私有有效 132B、步幅 144B），dtype uint8，见 §15 |
| 输入/输出 | `kv_fun_ring_cache` | `[B, W, D_c]` | bf16 | **仅主实例**：按本批请求寻址的持久 raw 环；核内读旧历史并更新。时间顺序布局中，旧绝对位置 `a` 对应行 `a − raw_old_base[b]`；`W ≥ max_b(min(s_b,2) + q_b)`，prefill 保留全部本次 raw，decode 至多 3 行，q=6 至多 8 行；量化物理布局见 §15 |
| 输入（只读） | `raw_old_base` | `[B]` | INT32 | **仅主实例**：每请求输入窗口第 0 行的绝对位置（首次空历史取 0）；核内只读不改写，调用方在步末随 `start_pos += u` 一并推进为 `max(s−2, 0)`，见 §14 |
| 输出 | `kv_raw` | `[T, D_c]` | bf16 | **仅主实例、`quant_mode=0`**：本步接受 token 的已 norm raw KV，拒绝行置零。量化时不输出 |
| 输出 | `raw_idx` | `[T, 3]` | INT32 | **仅主实例**：相对 `kv_fun_ring_cache[req]` 的本地行号，`-1` 补齐 |

**属性（kernel 常量）**

| 属性 | 值 | 说明 |
|---|---|---|
| `cmp_ratio` / `coff` | 2 / 2 | 固定；两实例相同 |
| `D_c` | 512 / 128 | 实例私有 |
| `page_size` | 128 | `slot` 位宽分解依据 |
| `weight_dtype` | 0（bf16）/ 1（mxfp8） | 实例私有；主/私有可不同，`1` 走 W8A8 MXFP8 Cube |
| `quant_mode` | 0（bf16）/ 1（mxfp8） | 只改 `comp_cache` / `kv_fun_ring_cache` 行宽与 dtype，并决定是否输出 `kv_raw` |
| `mx_block` | 32 | MXFP8 量化块宽：投影侧与 KV 侧均按每 32 元素一组 UE8M0 scale |
| `cache_mode` | 2（环形） | 两实例相同 |

---

## 5. 四态语义（同一接口，取值不同）

| 态 | T | `start_pos` | `state_cache` 行为 | `raw_idx` | 说明 |
|---|---|---|---|---|---|
| **prefill** | ΣS | 0 | 从空环播种后写满；块数 = S//2 | 以 0 为基址，索引可大于 2；`W ≥ 最长请求长度` | 一次产出全部压缩行 |
| **chunkprefill** | chunk_S | = past_seen（≠0） | 读前 chunk 尾 `min(S,2R-1)` 行 → 续写 | 本地化到 `raw_cache_start = max(0, past_seen-2)` | 首块可能半叠前 chunk 尾 |
| **decode** | B | = past_seen | 单 token 环形刷新，闭合才写池 | 见 §8 奇偶规则 | T=B，1 token/请求 |
| **target_verify** | q_len·B | = past_seen | 提交已知接受前缀 u 步，逐块闭合 | 每 draft 一个元组 | 接受长度已知后的提交语义；候选验证前向边界见 §14.2 |

**统一要点**：四态走同一套 overlap 池化逻辑，差异仅体现在：
1. `T`（token 总数）与 `start_pos`（每请求起点）；
2. `state_cache` 初始状态（空环 vs 已播种）；
3. `raw_idx` 的 `raw_cache_start` 本地化基准。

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
    if is_main:
        retain_raw_history_from_input_ring(b, s)  # 先保存后续需要的历史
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
        state_cache[row,p%3] = current
        if is_main: emit_raw(b, t, rmsnorm(kv_back(current), norm_w).bf16())
    if is_main:
        finish_raw_window_and_indices(b, s, q, u)  # 整理窗口、清拒绝行、产出 raw_idx
```

完整舍入链路、W8A8 MXFP8、raw 窗口、量化缓存与验收边界以本文件 §13–§16 为准。伪代码定义数据依赖，不要求单 kernel 或逐 token 串行执行；并行实现须保证先读历史后写回。

所有路径均不执行 RoPE。两个实例的投影结果和池化加权和均保留 FP32，验收标杆使用相同精度。

以下 BF16 计算规则适用于 prefill、chunkprefill、decode 和 target_verify。两路投影在完整 K 维上以 FP32 累加并直接输出 FP32。state 保存这份 pre-APE 投影。闭块时按时间依次取前块两行的前半和本块两行的后半，gate 按同一半段加对应相位的 APE。负位置的 KV 置零、logit 置负无穷。每通道跨四行做 FP32 softmax 和加权和，以 FP32 加权和直接进入 RMSNorm。归一化使用同一份输入 v 计算分子和均方，结果为 BF16(v × rsqrt(mean(v²) + norm_eps) × norm_w)。

主实例对每个接受位置取当前 KV 投影后半做 RMSNorm，写入该请求的 raw 窗口；quant_mode=0 时同时写连续 kv_raw[t]。每个 query 的 raw_idx 相对本次输出窗口起点，按 §8 计算。四态的窗口更新如下。

- **Prefill** 从 s=0 开始，无须读取旧历史。整段接受时，窗口第 p 行保存位置 p 的 raw。例如 S=4 时，最后一个 query 的索引为 [2,3,-1]。结束后，三槽 state 和 raw 窗口可为下一次调用提供已接受历史。
- **Chunkprefill** 在覆盖旧窗口前保存最近 h=min(s,2) 行 raw；绝对位置 a 的旧行号为 a−raw_old_base[b]。新窗口先写这 h 行，再按序写本 chunk 的候选行。单步 **decode** 采用相同顺序，候选长度为 1。
- **Target_verify** 按 q 个候选分配窗口，仅前 u 个候选推进 state 并参与闭块。拒绝尾部的窗口行和连续 kv_raw 行清零，raw_idx 三列填 -1。例如 s=8、q=6、u=4 时，窗口依次保存位置 6、7、8、9、10、11 和两个零行。下一步从位置 12 继续，先取旧窗口第 4、5 行，再更新窗口。


---

## 7. state_cache 槽布局

```text
state_cache[row, :, :]   shape [2R-1=3, 4·D_c]   fp32   pre-ape

  行 = 最近 2R-1=3 个位置的历史：按绝对位置 p%3 寻址；按时间读取的最后一行最新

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

```text
1) 可见块数     b_visible = (p + 1) // R
2) 窗口起点     raw_start = 0                    if b_visible == 0
                           R * (b_visible - 1)    otherwise
3) 环起点       raw_cache_start 按阶段取值，见下表
4) 本地化       for j in 0 .. 2R-2:
                   abs_j = raw_start + j
                   raw_idx[t, j] = (abs_j - raw_cache_start)   if abs_j <= p
                                  = -1                          otherwise
```

`last_pos` 与 `raw_cache_start` 按阶段取值：

| 阶段 | `last_pos` | `raw_cache_start` |
|---|---|---|
| prefill | `S-1` | `0`；每请求容量至少 S，共用物理宽度 W 时取 W ≥ max(S_b) |
| chunkprefill | `past_seen + chunk_S - 1` | `max(0,past_seen-2)`，有效宽度为 `min(past_seen,2)+chunk_S` |
| decode | `past_seen` | `max(0,past_seen-2)` |
| target_verify | `past_seen+q_len-1` | `max(0,past_seen-2)`；候选视图宽度 min(past_seen,2)+q_len，拒绝行索引全 -1 |

**R=2 decode 取值**：`p≥2` 后，`p` 偶数 → `[0,1,2]`，`p` 奇数 → `[1,2,-1]`；`p=0/1` 为首两步特殊分支（环未满）。

有效索引为非负行号，无效槽统一填 -1，读取方可用 raw_idx < 0 跳过。对非空活跃的 target_verify 请求，令 h=min(s,2)。分配至少 h+q 行，已接受数据占前 h+u 行。拒绝候选的窗口行及 BF16 kv_raw 行清零，raw_idx 三列均填 -1。下一次调用使用本次输出基址 s−h 和新起点 s+u 定位历史。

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
| 0 | bf16 | D_c | 默认；主实例额外输出 `kv_raw` |
| 1 | uint8（行内 `[data | scale]` 尾接） | D_c + D_c//32（主有效 528、步幅 528 / 私有有效 132、步幅 144） | RMSNorm FP32 结果先转 BF16，再按 §15.2 编码；**不输出 `kv_raw`**，raw 段由 `kv_fun_ring_cache` 承载 |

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
| `slot` / `comp_offsets` | 是（冗余） | 保留一份即可，私有实例直接复用 |
| `state_indices` | 否（各一套 state 池） | 各传 |
| `wkv/wgate/ape/norm_w/D_c` | 否（各自权重） | 各传 |
| `state_cache` / `comp_cache` | 否（各一份） | 各传 |
| `kv_raw/kv_fun_ring_cache/raw_idx/raw_old_base` | 私有实例不需要 | 私有调用不暴露这些参数 |

---

## 11. 关键约束

1. **overlap 强制**：首块无前块时，越界行 score 填 `-inf`、kv 填 0（不可用大负数近似）。
2. **块闭合判据**：`p % R == R-1`（R=2 即所有奇数位置）。
3. **D=512 产 raw，D=128 零 raw**：主实例产 `kv_raw`/`kv_fun_ring_cache`/`raw_idx`，私有实例完全不产，与下游索引 compress 接口同形。
4. **两次调用独立**：主/私有 `state_cache`、`comp_cache`、权重各一份；`slot`/`comp_offsets`（批次几何）共享且取值相同。
5. **尾部残块不产 comp**：序列末尾 p 为偶数时不写 `comp_cache`，但每个接受 token 均产 raw 并写入 raw 缓冲。
6. **state_cache 不量化**：是池化 + softmax 的精确输入，量化会直接污染 score。
7. **`quant_mode=1` 时 ② 不输出 `kv_raw`**：raw 段统一由 `kv_fun_ring_cache` 承载，仅主实例更新 raw 环并输出 raw_idx。
8. **chunkprefill 首块**：投影 state 提供最近至多 3 行历史，raw 环提供最近至多 2 行已接受历史；`start_pos > 0` 时缺历史为非法调用，禁止静默重置为 prefill。新序列显式以 `start_pos = 0` 开始。

---

## 12. 验收口径

- **② compress**：`kv_comp` / `kv_raw` / `idx_comp` 与参考压缩器逐序列容差内一致（见 §16）；主/私有两次调用各自与对应实例独立路径一致。
- **chunkprefill**：核对投影 state 的末尾 `min(S,3)` 行与逐 token 播种结果一致（S 为累计已接受长度），并按每个 query 的 `raw_idx` 读取窗口与全序列 raw 对照，S 奇数重点覆盖。
- **decode vs prefill**：单步 decode 复现 prefill 对应 token 行。
- **MXFP8**（`quant_mode=1`）：同一 BF16 输入的编码与 §15.2 参考逐字节一致（含 `D=128` 写零 padding）；端到端按 §16 比较，不要求有损反量化与 BF16 原值逐位相等。
- **W8A8 MXFP8**（`weight_dtype=1`）：覆盖预量化 `fp8_e4m3 x + x_scale` 与 `bf16 x` 核内即时量化两种入口；参考使用同一 FP8 激活、权重及 UE8M0 scale，相对原始 BF16 模型的量化损失另行报告。

---

## 13. 精度与 W8A8 MXFP8 完整契约

本算子不执行 RoPE，不接收 rotary 参数，comp/raw 输出均未旋转。完整计算与舍入链路如下：

1. 投影结果以 FP32 直接供池化和 pre-APE state 使用。
2. `gate + APE`、稳定 softmax、加权 KV 求和均为 FP32。softmax 沿窗口 token 维，对每个 D 通道独立计算。
3. 四个候选的 APE 切片依次为 `ape[0, :D]`、`ape[1, :D]`、`ape[0, D:]`、`ape[1, D:]`。
4. **两个实例均保留池化的 FP32 结果**，直接进入 RMSNorm。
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
projected = Y                 # FP32
```
各组缩放贡献以 FP32 累加；归约顺序可优化，按 §16 容差验收。

---

## 14. raw 窗口与提交完整契约

对请求 `b`，令 `s = start_pos[b]`，`q = cu_seqlens[b+1] - cu_seqlens[b]`，`u = seqused[b]`（未传则 `q`），`h = min(s, 2)`。要求 `s ≥ 0`、`0 ≤ u ≤ q`，调用方在步末将下一次 `start_pos[b]` 推进为 `s + u`，并将下一次 `raw_old_base[b]` 更新为本步输出基址 `max(s - 2, 0)`。

### 14.1 旧历史与新窗口

- `state_cache` 保存结束于 `s - 1` 的最近 `min(s, 3)` 行，按绝对位置 `p % 3` 寻址。
- `raw_old_base` 为**只读输入**，表示旧 raw 缓冲第 0 行的绝对位置（核内不修改该张量，由调用方与 `start_pos` 同步维护）。旧有效数据连续结束于 `s - 1`，旧有效长度 `= s - raw_old_base[b]`，因此无需额外有效长度游标。
- `s = 0` 时不读旧历史，输入 `raw_old_base[b] = 0`；`s > 0` 时必须能读到 `[s - h, s)` 的历史，且地址 `a - raw_old_base[b]` 落在旧容量内。
- 先读取旧行 `a - raw_old_base[b]` 保存历史，再将历史写入新缓冲 `[0, h)`、接受 raw 写入 `[h, h + u)`。原地更新必须在覆盖旧数据前保存历史。
- `W ≥ max_b(h_b + q_b)`。`[h + u, h + q)` 拒绝行清零；其余未使用容量内容不定义。`raw_idx` 拒绝行全为 `-1`；BF16 `kv_raw` 拒绝行清零。
- `u = 0` 时不提交 `state_cache` 或 `comp_cache`，但可按本步 `s` 整理 raw 历史；累计接受长度不变。`q = 0` 同样适用。
- `quant_mode = 1` 下，历史 raw **直接搬运字节，绝不重复反量化再量化**；量化拒绝行全字节清零（528 字节全零），禁止通过无效索引解码这些行。
- 负 `state_indices`（pad）请求不读写其持久状态与页池，调用方不得消费其输出。
- 有效请求不能并发写同一 `state_cache` 槽；非负 `comp_cache` `slot` 写地址不得冲突。

prefill 必须保留全部接受 raw，直到本次注意力消费完成，`W` 至少为最长请求 `q`（单 query 最多看三行不等于整个 prefill 仅需三行）。容量不足时由框架先扩容并搬运旧历史，保持 `raw_old_base` 语义。同一请求的后续更新必须等待当前注意力完成 raw 消费。

- **示例 1（部分接受）**：`s=8, q=6, u=4` → 输出窗口为 `[raw6, raw7, raw8, raw9, raw10, raw11, 0, 0]`，本步输出基址为 `6`。调用方推进 `start_pos=12, raw_old_base=6`；下一次从旧行 `4, 5` 取 `raw10, raw11`。
- **示例 2（prefill → decode）**：prefill `S=8` 时 query 7 的索引为 `[6, 7, -1]`，输出基址 `0`；调用方推进 `start_pos=8, raw_old_base=0`；下一次 decode `s=8` 从旧行 `6, 7` 取历史，新窗口为 `[raw6, raw7, raw8]`，索引 `[0, 1, 2]`，之后推进 `start_pos=9, raw_old_base=6`。

### 14.2 闭合块与 verify 时序

- `comp_offsets[b] = floor((s + u) / 2) - floor(s / 2)`。`slot[b, j]` 对应本次第 `j` 个闭合块，`-1` 只跳过写入，不减少 `j` 或 `comp_offsets`。
- `slot` 第二维容量至少为 `max(comp_offsets)`，所有非负 `slot` 均在页池容量内。
- 本接口 `target_verify` 表示**接受长度 `u` 已知后的持久缓存提交**。若 target 前向需要先计算全部 `q` 个候选才能决定 `u`，候选计算须使用临时状态/缓存或另行定义事务式提交；不能在接受结果未知时按本契约覆盖持久状态。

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
scale_byte = clamp(((bits - 1) >> 23) + 1, 0, 254)      # 向上取整到 2 的整数次幂；全 0 块固定得 105 (2^-22)
inv_scale  = float32_from_bits((254 - scale_byte) << 23) # 精确 2^(127 - scale_byte)
data       = E4M3FN_RNE_SAT(float(z) * inv_scale)
```

- **RNE** 为最近偶数舍入，**SAT** 为饱和到 `±448`，保留次正规数；全零组统一输出正零 `data`、固定 `scale_byte = 105`（对应 $2^{-22}$）。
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
7. **增量等价性**：`chunkprefill` / `decode` / `target_verify` 对同一接受序列须与一次 `prefill` 参考一致，核对最终 `state_cache`、每个接受 query 的 `raw_idx`、raw 窗口搬运及拒绝行不提交。
8. **实现自由度**：本统一规格本身不强制单 kernel，可拆分或融合，但调用完成时所有输出和持久缓存须满足契约，并保证旧历史读取与写回不竞争（Decode 专项交付仍以单次 launch 为性能目标）。
9. **实施状态说明**：交付需按本契约验证 W8A8 MXFP8、KV 缓存量化及完整调用。
