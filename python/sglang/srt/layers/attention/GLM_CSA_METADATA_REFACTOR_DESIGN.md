# GLM-CSA Metadata / Forward 重构设计文档

| 项 | 内容 |
|---|---|
| 状态 | 设计（未实施） |
| 目标文件 | `sglang/srt/layers/attention/glm_csa_backend.py`（下称 **CSA**） |
| 参照文件 | `sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`（下称 **DSV4**，重点为 `LowRatioCompressAscendBackendMixin`，ratio=2 路径） |
| 关联文件 | `sglang/srt/mem_cache/glm_csa_memory_pool.py`、`sglang/kernels/ops/attention/csa/glm_csa_compressor_tilelang.py` |
| 目的 | 复用 DSV4.1 的 graph-safe metadata 范式，消除 CSA 在**正确性（idle replay）、性能（AI CPU Index fallback / D2H / 逐请求 launch）、可维护性（三处重复 comp 网格推导）**上的问题 |
| 追加内容 | **§5.4 slot / block_table 复用 C2（cache_mode=2, ratio=2）逻辑**、§6.6/§6.7 阶段 5/6、§7.2 C2 接口一览、§8.6–8.9 C2 约束、§9 C2 专项验证 |

---

## 1. 背景与现状

### 1.1 CSA 当前结构

```
GlmCsaAttnBackend (backend wrapper)
├─ init_forward_metadata / init_forward_metadata_in_graph
│   └─ _prepare_csa_metadata
│       ├─ mode.is_extend()  → _prepare_prefill_metadata → GlmCsaMetadata.update_prefill()
│       └─ decode / verify   → prepare_graph_metadata     → GlmCsaMetadata.update()
├─ forward()
│   ├─ graph-safe  → forward_graph()   （读 GlmCsaMetadata 中的 layer-independent buffer）
│   └─ otherwise   → forward_eager()  → _eager_batch_layout / _eager_compress
│                                        / _eager_index_meta / _eager_attention
└─ compress_and_scatter()
    ├─ eager      → _compress_and_scatter_eager()
    ├─ tilelang   → _compress_and_scatter_tilelang()
    └─ compressor_v2 / _row_to_slot + _scatter_comp
```

`GlmCsaMetadata` 的 comp 网格（`comp_b_start / comp_nblk / comp_offsets / comp_row_idx / comp_valid_g / comp_block_end / comp_slots_new / row_to_slot / comp_block_kv / comp_block_idx`）在 **`update()`（L630–681）** 与 **`update_prefill()`（L778–814）** 中推导了两次，**`_compress_and_scatter_tilelang()`（L1817–1835）** 在 eager 路径又推导了第三次。

### 1.2 与 DSV4.1 的关键差异

| 维度 | DSV4.1 | CSA |
|---|---|---|
| 压缩块行来源 | `positions` + `out_cache_loc` 扁平行公式（`_dsv41_ratio_row_values`） | `req_to_token[reqs, block_end]` 2-D 广播 gather |
| 不定长行压缩 | `_stable_compact_1d`（cumsum 序 + scatter_add） | `[B, max_new]` 网格 + `scatter_scratch` + slice |
| idle replay | `_clear_graph_dsv41_verify_metadata` 显式清零/哨兵化 | **无** |
| prefill 变长 gather | 批量化 / `_stable_compact_1d` | 逐请求 Python 循环（`update_prefill` L822–847） |
| graph page table 刷新 | `_copy_page_table_into_graph` + high_water | 每 forward 重新赋值（依赖 graph pool 生命周期） |
| skip 哨兵 | `_loc_pad_value()` 按 arch 区分（-1 / 0） | 混用 `-1` 与 dummy 行号 |

---

## 2. 问题清单（重构输入）

| ID | 严重度 | 问题 | 位置 | 影响 |
|---|---|---|---|---|
| P1 | **Blocker** | 无 idle replay 清零：idle step 沿用上一步 `comp_slots_new/comp_block_*`，向已释放槽写入 | `GlmCsaMetadata.update()` 全流程；`forward_graph()` | 图 replay 数据踩踏 / 精度异常 |
| P2 | High | tilelang eager 路径 `req_to_token[rp[:,None].expand(...), block_end]` 2-D 广播 gather | `_compress_and_scatter_tilelang` L1824–1827 | aclnn Index 落 AI CPU kernel，~100~300µs/次（`_row_to_slot` L2012–2021 已注释证实） |
| P3 | High | tilelang eager 每 forward 两次 D2H：`int(nblk.max())`、`int(lengths.max())` | L1818–1820、L1849–1852 | 同步阻塞流水 |
| P4 | Medium | `update_prefill` 逐请求 Python 循环（每请求 ~5 个小 kernel） | L822–867 | B=64 时数百次 launch |
| P5 | Medium | comp 网格推导三处重复，且 DCP 分支语义不一致（L676–681 走 `csa_block_is_local/local_kv`，L813–814 不走） | `update` / `update_prefill` / `_compress_and_scatter_tilelang` | 维护风险、潜在 DCP 缺陷 |
| P6 | Medium | `update_prefill` 的 `lens += [1] * (bs - len(lens))` 假设 extend 行在前；无 mirror 时 `.tolist()` D2H | L704–723 | MIXED 边界易错 + 同步 |
| P7 | Low | `update()` 中 `full_like / zeros_like` 每次 forward 临时分配 | L472–563 | 额外 alloc / 拷贝 |
| P8 | Low | graph `block_table / csa_block_table` 每 forward 重新赋值，跨 bs bucket 无 high-water 补齐 | L580–596 | 图内存复用期踩踏风险 |

---

## 3. 重构原则

1. **契约不变**：`GlmCsaMetadata` 对外字段名与语义保持不变（`forward_graph` / `forward_eager` 不感知重构）；`compress_and_scatter` 的 public 签名不变。
2. **公共逻辑下沉**：把与模型无关的 device 帮助函数抽到独立模块，CSA 与 DSV4 共享一份实现（DSV4 后续可切换过去，本期先建立新模块，DSV4 不改）。
3. **分层推进**：每个阶段独立可合入、独立验证、独立回滚。
4. **图安全优先**：任何新增代码在 graph 路径下禁止 `.tolist() / .item() / bool(tensor)` / 动态 shape。

---

## 4. 总体方案

```
新增模块: sglang/srt/hardware_backend/npu/attention/common/compress_meta.py
    ├─ ratio_row_values()              ← 复用 DSV4 _dsv41_ratio_row_values
    ├─ stable_compact_1d()             ← 复用 DSV4 _stable_compact_1d
    ├─ copy_1d_with_tail()             ← 复用 DSV4 _copy_1d_with_zero_tail
    ├─ copy_table_with_high_water()    ← 复用 DSV4 _copy_page_table_into_graph
    ├─ loc_pad_value()                 ← 复用 DSV4 _loc_pad_value
    └─ flatten_gather(req_to_token, rows, cols)   ← 新增，消除 2-D 广播

CSA 内部新增私有接口（见 §5.2）:
    GlmCsaMetadata._refresh_seq_scalars()
    GlmCsaMetadata._refresh_raw_window()
    GlmCsaMetadata._refresh_comp_grid()
    GlmCsaMetadata._refresh_block_tables()
    GlmCsaMetadata.clear_idle()
    GlmCsaMetadata._host_mirrors()
    GlmCsaAttnBackend._csa_use_graph_path()

CSA 内部复用（不变）:
    GlmCsaMetadata.update() / update_prefill()      （改造成调用上述私有接口）
    GlmCsaAttnBackend.prepare_graph_metadata / get_graph_metadata
    GlmCsaAttnBackend.compress_and_scatter / _scatter_comp
    GlmCsaAttnBackend.raw_window_by_query / raw_window_by_query_prefill
```

---

## 5. 详细设计

### 5.1 新增公共模块 `compress_meta.py`

> 模块位置：`sglang/srt/hardware_backend/npu/attention/common/compress_meta.py`
> 目的：DSV4 与 CSA 的 ratio≥2 压缩行逻辑只保留一份实现。

#### 5.1.1 `ratio_row_values`

```python
def ratio_row_values(
    positions: torch.Tensor,          # [N] int64  扁平 token 位置
    out_loc: torch.Tensor,            # [N] int64  扁平 token KV 写入槽
    ratio: int,
    row_live: Optional[torch.Tensor] = None,   # [N] int  有效行掩码（DP padding/ghost 传 0）
    dummy_slot_floor: int = 0,        # 低于此值的 slot 视为保留/哨兵行
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (keep, pos_values, slot_values)。

    keep        : 该行闭合一个 ratio 组且携带真实槽
    pos_values  : 组起始位置 (positions // ratio) * ratio
    slot_values : 压缩块全局 id = out_loc // ratio
    """
```
- **来源**：DSV4 `_dsv41_ratio_row_values`（L2296–2320），仅把 `out_loc >= page_size` 泛化成 `dummy_slot_floor`。
- **CSA 专用参数**：`dummy_slot_floor = pool.csa_dummy_slot_floor`（§5.1.6 新增 pool 属性）。

#### 5.1.2 `stable_compact_1d`

```python
def stable_compact_1d(dst: torch.Tensor, values: torch.Tensor,
                      keep: torch.Tensor, fill: int = 0) -> None
```
- **来源**：DSV4 `_stable_compact_1d`（L3559–3605），**原样搬移**，实现零改动。
- **依赖**：仅 `torch.cumsum / scatter_add_ / masked_fill_`，aclgraph 安全。

#### 5.1.3 `copy_1d_with_tail`

```python
def copy_1d_with_tail(dst: torch.Tensor, src: Optional[torch.Tensor],
                      fill: int = 0) -> None
```
- **来源**：DSV4 `_copy_1d_with_zero_tail`（L3543–3556），把 `_loc_pad_value()` 参数化为 `fill`。

#### 5.1.4 `copy_table_with_high_water`

```python
def copy_table_with_high_water(dst: torch.Tensor, src: torch.Tensor,
                               state: dict, key: str, fill: int = -1) -> None
```
- **来源**：DSV4 `_copy_page_table_into_graph`（L3528–3540），把 `self._graph_table_high_water` 参数化为 `state: dict`。

#### 5.1.5 `loc_pad_value`

```python
@functools.lru_cache(maxsize=1)
def loc_pad_value() -> int: ...   # arch35 → -1；A2/A3 → 0
```
- **来源**：DSV4 `_loc_pad_value()`（L288–291），原样搬移。

#### 5.1.6 `flatten_gather`（**新增**）

```python
def flatten_gather(table: torch.Tensor, rows: torch.Tensor,
                   cols: torch.Tensor) -> torch.Tensor:
    """等价 table[rows, cols]，用 1-D gather 实现，避免 aclnn Index 的
    广播落 AI CPU kernel。rows / cols 逐元素匹配（可先自行 expand）。"""
    ctx = table.shape[1]
    lin = (rows.to(torch.long) * ctx + cols.clamp(0, ctx - 1)).reshape(-1)
    return table.view(-1).gather(0, lin).view(cols.shape)
```
- **来源**：`_row_to_slot` L2016–2021 已有写法，抽成函数统一供三处使用。
- **注意**：调用方仍需自行 `expand`（expand 是 view，不触发 kernel），`flatten_gather` 内部只保证 1-D gather。

#### 5.1.7 新增 Pool 属性（`glm_csa_memory_pool.py`）

```python
@property
def csa_dummy_slot_floor(self) -> int:
    """保留哨兵槽上界：`out_cache_loc < floor` 的行视为无效(dummy)。"""
```
- 若当前分配器不保留 row 0，返回 `0`（退化为不额外过滤，仅靠 `row_live`）。
- 需与 `csa_comp_kv[0].shape[0] - 1`（dummy 行）语义对齐，否则 ghost 行会写进 dummy 行——dummy 行本身不可达，语义上仍安全，但**必须**在 `row_live` 缺省路径下保持有效（见 §7 验证 V2）。

---

### 5.2 CSA 新增私有接口

#### 5.2.1 `GlmCsaMetadata._refresh_seq_scalars`

```python
def _refresh_seq_scalars(self, forward_batch, is_verify: bool) -> None:
    """原地刷新 seq_lens / reqs / lens / cu_seqlens / start_pos /
       start_pos_clean / seqused_clean / cycle_table / ghost，全部 copy_。"""
```
- **复用**：现有 `update()` L453–466、L598–614；`update_prefill()` L744–751。
- **改造点**：`cycle_table` 改用公共 helper 的 1-D 语义（等价 `reqs.to(int32)`），
  `start_pos` 由 `torch.where(ghost, -1, seq_lens-1)` 改为 `torch.where(ghost, NEG1_SCALAR, seq_lens-1)`
  其中 `NEG1_SCALAR` 是 init 时预分配的 `torch.full(bs, -1, int32)`（P7）。

#### 5.2.2 `GlmCsaMetadata._refresh_raw_window`

```python
def _refresh_raw_window(self, positions: torch.Tensor, pool) -> None:
    """原地刷新 raw_start / raw_abs / raw_valid / raw_loc /
       raw_read_loc / raw_packed_{read,write}_loc / raw_idx。"""
```
- **复用**：现有 `update()` L472–563；逻辑不变。
- **改造点**（P7）：`full_like(self.raw_loc, self._state_zero_row)` → `self._const_state_zero_row`（init 预分配）。
- **不做**：不引入 DSV4 的 `ratio_row_values` 替换，因为 raw window 是 per-query 的 `[T, W]` 展开而非扁平行，语义不同；只在**参数计算**上保持与 `ratio_row_values` 一致（`b_visible = (positions+1)//ratio`）。

#### 5.2.3 `GlmCsaMetadata._refresh_comp_grid`

**核心改造**（P2 / P5 / P1 联合）：

```python
def _refresh_comp_grid(self, req_to_token: torch.Tensor, ratio: int,
                       *, flat: bool = False) -> None:
    """刷新 compressor 行 → 压缩槽映射，单一实现供 update /
       update_prefill / tilelang 使用。

    flat=False: 写出 comp_offsets[bs]（per-request 计数），并保持
                comp_slots_new[bs, max_new] 形状（tilelang / compressor_v2 入参）。
    flat=True : 同时写出 row_to_slot[num_comp_rows] / comp_block_{kv,idx}。

    两种情况都先用 flatten_gather 取 comp_slots_new，再用 stable_compact_1d
    把扁平 slot 压到 row_to_slot（不平移到 [B, max_new] 网格）。
    """
```

内部流程：

```python
S = self.start_pos_clean
L = self.seqused_clean

# 1) per-request 块数（原地，Device）
self.comp_b_start.copy_(S // ratio)
self.comp_nblk.copy_((S + L) // ratio - self.comp_b_start)
self.comp_offsets.copy_(torch.cumsum(self.comp_nblk, 0) - self.comp_nblk)

# 2) [B, max_new] block-end 绝对位置，与合法前缀掩码
self.comp_block_end.copy_((self.comp_b_start[:, None] + self.i_new[None, :] + 1) * ratio - 1)
self.comp_valid_g.copy_(self.i_new[None, :] < self.comp_nblk[:, None])

# 3) 1-D gather（替代 req_to_token[...2D...]，P2）
self.comp_slots_new.copy_(flatten_gather(
    req_to_token,
    self.reqs[:, None].expand(self.bs, self.max_new),
    self.comp_block_end,
))

# 4) flat=True 时：行压缩到 row_to_slot（替代 scatter_scratch 网格，P5）
if flat:
    keep = self.comp_valid_g.reshape(-1)
    # 保持 tilelang 语义：每一 request 的块顺序不变（block order = 位置升序）
    stable_compact_1d(
        self.row_to_slot,
        self.comp_slots_new.reshape(-1),
        keep,
        fill=-1,                       # 用 -1 标记无效行；实际下游走 dummy 行
    )
    self.comp_valid.copy_(self.row_to_slot >= 0)
    blk = self.row_to_slot // ratio
    # 单一 DCP 判定（P5）
    owned = self.comp_valid & self.pool.csa_block_is_local(blk)
    local_kv = self.pool.csa_block_to_local(blk)
    self.comp_block_idx.copy_(torch.where(self.comp_valid, blk, self.dummy_idx))
    self.comp_block_kv.copy_(torch.where(owned, local_kv, self.dummy_kv))
```

- **前提**：`self.pool / self.dummy_kv / self.dummy_idx` 在 `update()` / `update_prefill()` 首次调用时注入（init 时从 `pool` 取，见 5.2.6）。
- **重要语义保证**：`stable_compact_1d` 的 stable 序 = `(request, block)` 序；`row_to_slot` 的 `[num_comp_rows]` 顺序必须与 `compressor_v2` 的 TH 输出行序一致（`comp_offsets` 前缀序），已在 `update()` L652–664 注释里显式约定，本改造**保持该约定**。
- **tilelang 兼容**：tilelang 的 `_compress_and_scatter_tilelang` 直接用 `block_ids` 作 `slot`，仍走 `comp_offsets / comp_slots_new`，因此**不调用 `flat=True`**（见 §6.3）。

#### 5.2.4 `GlmCsaMetadata._refresh_block_tables`

```python
def _refresh_block_tables(self, pool) -> None:
    """原地刷新 block_table / block_table_q / csa_block_table /
       csa_block_table_q，并补齐 high-water（P8）。"""
```
- **改造点**：
  1. 首次 assign 保持 `self.block_table = pool.indexer_page_table(self.comp_slots)` 不变（图内存归 graph pool）。
  2. 补齐 high-water：`copy_table_with_high_water(self.block_table, src, self._table_high_water, "block_table")`。
  3. `block_table_q / csa_block_table_q` 若为 `expand(...).reshape`（缓冲区），改为对底层 buffer 原地 `copy_`，不使用 `expand`（expand 是只读视图，下游读一致，但 `copy_` 后需要重新赋值）。

#### 5.2.5 `GlmCsaMetadata.clear_idle`

```python
def clear_idle(self) -> None:
    """图 replay idle step：把本 forward 会读的 metadata 全部归零 + 哨兵化。

    复刻 DSV4 LowRatioCompressAscendBackendMixin._clear_graph_dsv41_verify_metadata
    (ascend_dsv4_backend.py L2740–2767)。
    """
    self.start_pos.fill_(0)
    self.start_pos_clean.fill_(0)
    self.seqused_clean.fill_(0)
    self.seq_lens.fill_(0)
    self.comp_offsets.fill_(0)
    self.comp_nblk.fill_(0)
    self.comp_slots_new.fill_(0)
    self.comp_valid_g.fill_(False)
    self.row_to_slot.fill_(-1)
    self.comp_valid.fill_(False)
    self.comp_block_kv.fill_(self.dummy_kv)
    self.comp_block_idx.fill_(self.dummy_idx)
    self.indexer_key_lens.fill_(0)
    self.ghost.fill_(True)
```
- **调用方**：`GlmCsaAttnBackend._prepare_csa_metadata` 在 `forward_batch.forward_mode.is_idle()` 分支调用（见 §5.3.1）。
- **注意**：idle step 下游 `forward_graph` 仍会执行（模型 forward 整体 dry run），必须保证 `compress_and_scatter` 的入参是合法零长度：
  - `seqused_clean == 0` → tilelang 的 `comp_offsets == 0` → 不写 cache；
  - `cu_seqlens` 需要保持 `[0, 0, ...]`（init_done 的 `cu_seqlens` 在 idle 下必须由 `_refresh_seq_scalars` 置零；见 §5.2.1 增加 `is_idle` 分支）。
- **`is_idle` 下 `cu_seqlens` 归零** → SFA 算子无 query，输出 attention 需零填充（由 `attn_out` 复用路径覆盖）。

#### 5.2.6 `GlmCsaMetadata.__init__` 新增字段

```python
# init 时注入的常量
self._const_neg1 = torch.full((bs,), -1, dtype=torch.int32, device=device)
self._const_state_zero_row = torch.full((T, raw_width), <zero_row>, dtype=torch.int64)
self.dummy_kv: int  # 由 pool 解析，类似 dummy_idx

# 首次 update() 时从 pool 解析
self.pool = None        # 延迟注入，避免 init 时拿不到 pool
self.dummy_kv = -1
self.dummy_idx = -1
self._table_high_water: dict[str, int] = {}
```

#### 5.2.7 `GlmCsaMetadata._host_mirrors`（P6）

```python
@staticmethod
def _host_mirrors(forward_batch) -> tuple[list[int], list[int], list[int]]:
    """cpu-mirror 优先：reqs / seq_lens / lens；无 mirror 时门槛由调用方决定。"""
```
- **复用**：DSV4 `_to_cpu_int_list`（L325–329）+ `_extend_prefix_lens_cpu`（L333–353）的逻辑，**不改 DSV4 代码**，在 `common/compress_meta.py` 中新增一份等价函数 `to_cpu_int_list` / `extend_prefix_lens_cpu`。
- **改造点**：`lens` 用 `cu_seqlens` 差分推导，不补 `[1]*(bs-len)`：

  ```python
  lens = [int(b - a) for a, b in zip(cu_cpu, cu_cpu[1:])]
  ```
- 若 `lens` 的 `sum() != T`（MIXED 或 TP padding），在 `has_ghost` 里并入（§5.2.1 已有）。

---

### 5.3 Backend 层改动

#### 5.3.1 `_prepare_csa_metadata`（L1189–1211）

```python
def _prepare_csa_metadata(self, forward_batch) -> None:
    ...
    mode = forward_batch.forward_mode
    if mode.is_idle():
        for meta in type(self)._graph_metadata_cache.values():
            meta.clear_idle()          # ← 新增入口
        return
    if mode.is_extend() and not mode.is_target_verify():
        self._prepare_prefill_metadata(forward_batch, positions)
        return
    type(self).prepare_graph_metadata(forward_batch, positions)
```
- `_graph_metadata_cache` 是 dict；idle 时对所有 bucket 清零，避免不同 bucket 的 replay 复用过期 buffer（对齐 DSV4 `_clear_graph_dsv41_verify_metadata` 的 `for ratio in ...` 语义，CSA 是“per bucket”）。
- `forward()` 的 graph 分支（L3372–3394）在 `mode.is_idle()` 时调用 `forward_graph`（保持现有行为），由 metadata 清零兜底；`forward_graph` 内部不需要额外分支。

#### 5.3.2 `_compress_and_scatter_tilelang`（L1755–1869）

| 改动 | 前 | 后 |
|---|---|---|
| 行映射 | 本地构造 `slots_2d`（2-D 广播 gather） | 调用 `meta._refresh_comp_grid(..., flat=False)`，读 `comp_offsets / comp_slots_new` |
| `max_new` | `int(nblk.max())`（**D2H**） | `max_new_blocks`（上限，kernel 靠 `comp_offsets` 截断） |
| `max_q` | `int(lengths.max())`（**D2H**） | cpu-mirror `extend_seq_lens_cpu` / `seq_lens_cpu`；无 mirror 时回退 `.tolist()` 并注释 |
| 图路径 | 已有 `comp_meta.comp_slots_new` / `comp_valid_g` | 不变（走 `_refresh_comp_grid` 产出的同一字段） |

**关键约束**：tilelang 分支不写 `row_to_slot`（因为 tilelang 用自己的 `slot` 参数把行压缩进 kernel），`_refresh_comp_grid(flat=False)` 只更新 `comp_offsets / comp_slots_new / comp_valid_g`，**不**触碰 `row_to_slot`。这意味着：
- `_refresh_comp_grid` 内部要把 `flat` 分成 **`update_map=True`**（写 `comp_offsets / comp_slots_new`）与 **`flat_rows=True`**（写 `row_to_slot`）两个独立开关；
- 或更简单：拆成 `_refresh_comp_slots()`（永远执行）与 `_flatten_comp_rows()`（tilelang 跳过）。

**最终接口**（推荐）：

```python
def _refresh_comp_slots(self, req_to_token, ratio) -> None: ...
def _flatten_comp_rows(self, pool, ratio) -> None: ...
```

#### 5.3.3 `_compress_and_scatter_eager` / `_row_to_slot`

- 现状已用 1-D gathering（L2670–2672、L2016–2021），**不改逻辑**；
- 增加一行：`row_to_slot` 若通过 `meta.row_to_slot` 提供（`comp_meta is not None`），直接复用（目前已有 `comp_meta` 分支，无需改动）。

#### 5.3.4 `update_prefill`（L683–867）

| 改动 | 前 | 后 |
|---|---|---|
| host mirrors | `rp_cpu.tolist()` + `seq_lens_cpu.tolist()` + `extend_seq_lens_cpu` | `_host_mirrors(forward_batch)`（公共 helper） |
| `lens` 补 1 | `lens += [1] * (bs - len(lens))` | `lens = cu_cpu 差分` |
| comp 网格 | 重复 40 行推导 | `_refresh_comp_slots()` + `_flatten_comp_rows()` |
| 逐请求循环 | 逐请求 `arange/gather/page/...` | 批量：一次 `flatten_gather` + `nblk_max = max(seq_lens)//ratio` 网格 + `stable_compact_1d` |

批量化的核心（**新增接口** `GlmCsaMetadata._refresh_prefill_per_req`）：

```python
def _refresh_prefill_per_req(self, req_to_token, pool, ratio) -> None:
    """批量生成 req_comp_slots / req_block_ids / req_pages / req_nblk。

    输入: self.reqs / self.seq_lens / self.lens（update_prefill 的 host mirror 已填）
    输出: 仍保持 list-of-tensor（下游保持 list 访问），但设备算一次。

    req_pages 需要按 nblk 切段 → 用 host nblk（来自 mirror，无 D2H）split。
    """
```

- 下游 `_eager_index_meta` 与 SFA 循环（L3044–3058）继续用 `meta.req_*`，**接口不变**；
- 唯一风险是 `req_pages` 的 split 长度依赖 host nblk，若 mirror 缺失（mirrorless prefill）则回退到现有逐请求循环（保留 fallback，见 §6.2）。

---

### 5.4 slot 申请 / 使用 / block_table 复用 C2（cache_mode=2, ratio=2）逻辑

#### 5.4.1 DSV4 “C2” 的准确边界

DSV4 中 C2 涉及两个**不同**的对象，必须分开看，否则会导出错误结论：

| 对象 | 语义 | DSV4 实现 | 是否按 bank 分片 |
|---|---|---|---|
| **C2-state（compressor 状态环）** | 压缩器 fp32 状态按 `[bank=req_pool_idx, pos % ring_size]` 寻址 | `_build_cycle_state_block_table` L278–285 → `state_block_table = req_pool_indices.to(int32)`；调用点 `cache_mode=2`（L660、L1378）；图侧 buffer L3420–3424 | **是**（一请求一个 bank） |
| **C2-KV（压缩 KV 池）** | 压缩块的行 = `token_slot // ratio`，写进全池扁平行表 | `_low_ratio_compress` L1408–1414：`slot = fm.c{ratio}_loc` → `set_compress_buffer(layer_id, slot, kv)`；`slot` 来自 `_dsv41_ratio_row_values` 的 `out_loc // ratio`（L2320） | **否**（全局 slot 整除） |

**结论**：DSV4 的 C2-KV 与 GLM-CSA 现在的 `block_id = comp_slots // ratio` **同构**，真正可复用的差异只有两点：

1. **slot 来源**：DSV4 直接从 `out_cache_loc // ratio` 推（L2320），不查 `req_to_token`；GLM-CSA 走 `req_to_token[reqs, block_end]` gather。
2. **block_table 形态**：DSV4 是**页表**（`block_tables` 全池页号 + `c{ratio}_index_page_table` 展开，L2373–2397）；GLM-CSA 的 `csa_block_table` 是**物理 block id 表**（pool L652–679）。

因此“slot 申请/使用/block_table 可用 C2 逻辑”这句话的正确落地方式是：**复用 C2 的“从 `out_cache_loc` 直接整除”的 slot 公式，以及 C2 的“页表 + 展开”的 block_table 形态；但不要把压缩 KV 池改成 ring bank**（见 §5.4.4）。

#### 5.4.2 现状四段链路 vs C2 公式

**现状（GLM-CSA）**：

```
allocator 分配 → out_cache_loc                        （仅本 forward 新 token）
       ↓ scatter（write_req_to_token_pool_triton）
req_to_token[req_pool, pos]                           （历史所有 token）
       ↓ gather（block_end 位置，每层/每 forward）
comp_slots = req_to_token[req_pools, block_end]        ← P2 的 2-D 广播 gather
       ↓
block_id = comp_slots // ratio → csa_comp_kv[block_id]
```

**C2 公式（DSV4 ratio=2 方式）**：

```
out_cache_loc（当前 forward 的 token 槽）
       ↓ 直接整除，不查 req_to_token
comp_slot = out_cache_loc // ratio
       ↓ keep = (positions % ratio == ratio-1) & (out_loc >= dummy_floor) & (row_live > 0)
       ↓ stable_compact_1d
row_to_slot[num_comp_rows]  （或 [bs, max_new] 的 comp_slots_new）
```

**等价性判断**（实施前必须核对，见 §5.4.5）：

- `out_cache_loc[k]` = 本 forward 第 k 个新 token 的池行；
- `req_to_token[req_pool, p]` 在调度期被写成该 token 的 `out_cache_loc`；
- 因此当 `p` **属于本 forward 写入的位置**时，`out_cache_loc // ratio == req_to_token[...] // ratio`；
- 当 `p` 是**历史 prefix 位置**（跨 chunk 闭合的块）时，历史 token 的 `out_cache_loc` 已不可得，只能用 `req_to_token`。

→ **decode / verify**：新闭合块一定由本 forward 的 token 闭合，C2 公式完全正确。
→ **prefill / chunked prefill**：一个压缩块可能跨 chunk 闭合，本 chunk 的 `out_cache_loc` 不含前半个块的 token，**C2 公式不完整**，必须保留 `req_to_token` 路径。

#### 5.4.3 新增：C2 slot 公式（decode / verify）

在 `common/compress_meta.py` 增加：

```python
def c2_comp_rows(
    positions: torch.Tensor,          # [N] int64  扁平 token 位置
    out_cache_loc: torch.Tensor,      # [N] int64  本 forward 的 token 槽
    ratio: int,
    row_live: Optional[torch.Tensor] = None,   # [N]  有效行掩码（ghost/DP padding 传 0）
    dummy_slot_floor: int = 0,        # 低于此值的 slot 视为保留/哨兵行
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """C2 公式（与 DSV4 _dsv41_ratio_row_values L2296–2320 等价）。

    keep        : 该 token 行闭合一个 ratio 组且携带真实槽
    pos_values  : 组起始位置 (positions // ratio) * ratio
    slot_values : 压缩块全局 id = out_cache_loc // ratio
    """
    keep = ((positions % ratio) == (ratio - 1)) & (out_cache_loc >= dummy_slot_floor)
    if row_live is not None:
        keep = keep & (row_live > 0)
    return keep, (positions // ratio) * ratio, out_cache_loc // ratio
```

> 注：本函数与 §5.1.1 的 `ratio_row_values` 是同一公式的两个入口（`ratio_row_values` 用 `out_loc` 命名、`c2_comp_rows` 用 `out_cache_loc` 命名并暴露 `row_live/dummy_floor`）。实现上只保留一份（`ratio_row_values`），`c2_comp_rows` 作为语义别名 alias 暴露给 CSA 调用方，避免两套公式漂移。

`GlmCsaMetadata` 新增：

```python
def _refresh_comp_slots_c2(self, forward_batch, ratio: int) -> None:
    """decode / verify 专用：从 out_cache_loc 直接推压缩槽，不查 req_to_token。

    输入 : forward_batch.positions[T] / forward_batch.out_cache_loc[T] /
           seq_lens（用于 row_live）/ pool.csa_dummy_slot_floor
    输出 : comp_slots_new[bs, max_new] / comp_offsets[bs] / comp_valid_g
           （flat_rows=True 时同时写 row_to_slot / comp_block_{kv,idx}）
    """
```

实现要点：

1. `positions / out_cache_loc` 需按 `[bs, dn]` reshape（`T = bs * dn`），逐行应用 `ratio_row_values`；
2. `row_live = seq_lens[:, None].expand(bs, dn)`（ghost 行 `seq_lens == 0` → `keep=False`）；
3. `keep` 压缩进 `[bs, max_new]`：`max_new = ceil(dn / ratio)`（decode dn=1 → `max_new=1`）；
4. `comp_offsets = keep.sum(dim=1)`；
5. `flat_rows=True` 时 `stable_compact_1d(row_to_slot, slot_values.reshape(-1), keep.reshape(-1))`，行序为 `(request, 位置)`，与 `compressor_v2` 的 TH 行序一致；
6. **dtype**：`out_cache_loc` 可能是 int32，整除前统一 `to(int64)`，避免 `//` 截断差异。

**调用点**：

| 路径 | 是否启用 C2 |
|---|---|
| `GlmCsaMetadata.update()`（decode） | ✅ 替换 `comp_block_end + req_to_token gather`（L638–646） |
| `GlmCsaMetadata.update()`（target-verify） | ✅ 同上 |
| `_compress_and_scatter_tilelang`（eager decode/verify） | ✅ 替换 L1817–1835 的 `slots_2d / block_ids_2d` |
| `_compress_and_scatter_eager` | 保留现状（纯 torch 参考路径，用于对照） |
| `update_prefill()` / tilelang prefill | ❌ 保留 `req_to_token` + `flatten_gather` |

#### 5.4.4 明确的“不可做”：压缩 KV 池不改成 ring bank

`csa_comp_kv` 的读写模式是“**随机 block id 寻址 + 长期保留 + prefix cache 复用**”。若改成 ring：

- 容量必须按“请求数 × 最大块数”分配，与 radix cache 按 token 分配矛盾；
- prefix cache 复用时无法按块寻址（历史块可能被换出/复用）；
- SFA / indexer 算子都要改寻址语义（`comp_cache[blk_table[comp_idx]]`）。

→ **C2 的价值在“状态环”（`csa_state`，GLM-CSA 已在用），不在“压缩 KV”**。GLM-CSA 的 `cycle_table = req_pool_indices`（CSA L614 / L751）已经是 C2-state 的正确实现，无需改动。

#### 5.4.5 block_table 页表化（indexer）

**现状**：`pool.indexer_page_table(comp_slots)` 从 block id 取页（pool L585–650），`pool.csa_block_table(comp_slots)` 返回物理 block id 表（SFA 用）。

**C2/DSV4 方式**：

```python
block_tables = (
    self.req_to_token[req_pool_indices, :seq_lens_max][:, ::page_size] // page_size
)                                                            # 全池页号 [bs, P]
# 压缩页表 = 全池页表（压缩页 j 就是全池页 j），读时 page_size // ratio
c2_page_table = block_tables
# indexer 页表：按 index_page_size 展开
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
index_page_table = expand_index_page_table(
    block_tables,
    full_page_size=page_size,
    compress_ratio=ratio,
    index_page_size=DSV41_INDEX_PAGE_SIZE,   # 或 GLM-CSA 自己的 index_page_size
)
```

**新增接口**：

```python
def _refresh_indexer_page_table(self, forward_batch, ratio: int) -> None:
    """从 block_tables 展开 indexer / SFA-comp 页表，替代 comp_slots gather。"""
```

**前提（必须核对）**：`indexer_page_table(comp_slots)` 与 `expand_index_page_table(block_tables)` 是否严格等价。

- `indexer_page_table` 逻辑：`block = comp_slots // ratio; page = block[..., ::block_size] // block_size`（pool L631–650），依赖“每请求首块页对齐”（`check_align` 校验）。
- `expand_index_page_table` 逻辑：`base = page_table * blocks_per_page; expanded = base + arange(blocks_per_page)`（dsv4/metadata L458–462）。
- 二者在“首块页对齐”前提下数学一致；`check_align` 就是该前提的运行时校验（pool L633–645）。
- **风险**：GLM-CSA 的 `indexer_page_size` 与 DSV4 的 `DSV41_INDEX_PAGE_SIZE` 是否相同，需要查 `glm_csa_memory_pool.indexer_block_size()`；若不同，需要适配 `index_page_size` 参数。

**范围限制**：

| buffer | 是否页表化 | 原因 |
|---|---|---|
| `meta.block_table` / `block_table_q`（indexer 页表） | ✅ 可页表化 | indexer 算子按页读 |
| `meta.csa_block_table` / `csa_block_table_q`（SFA comp 表） | ❌ **保持 block id** | SFA 算子 `comp_cache[blk_table[comp_idx]]` 是“页大小 1”的块 id 索引；若改页内偏移需改 kernel |
| `req_pages`（prefill 逐请求） | ✅ 可用同一展开批量生成 | 见 §5.3.4 |

**收益**：
- `block_tables` 只依赖 `req_to_token`，**每 forward 构建一次、跨层复用**；
- indexer 页表一次展开，替代每层 `pool.indexer_page_table(comp_slots)`；
- decode/verify 下 `comp_slots` 已由 C2 公式产出（§5.4.3），SFA 的 `csa_block_table` 只需 `// ratio`，**零 gather**。

#### 5.4.6 实施前必须核对的 4 个前提

| # | 前提 | 核对方法 | 不成立的后果 |
|---|---|---|---|
| C2-P1 | `out_cache_loc == 0` 是否为保留哨兵槽（或分配器有一个明确的 dummy 下界） | 查 `glm_csa_memory_pool.py` 的 allocator 初始化 & `token_to_kv_pool` 的 row 0 用途 | `keep` 误判 ghost 行为“闭合块”，写进真实槽 |
| C2-P2 | DP padding ghost 的 `out_cache_loc` 取值（0 / 合法槽 / 未初始化） | 打印 DP padding 场景的 `forward_batch.out_cache_loc` | ghost 行写 cache；`row_live` 可兜底，但需确认 |
| C2-P3 | verify 的 `out_cache_loc` 是否覆盖全部 draft 槽（无空洞） | 检查 verify 调度是否对每个 draft token 都分配 | 尾行缺槽 → 需 `F.pad`（DSV4 L2336 做法）或过滤 |
| C2-P4 | `indexer_page_size` 与 `DSV41_INDEX_PAGE_SIZE` 关系 | 读 `glm_csa_memory_pool.indexer_block_size()` | 页表展开尺寸错误，indexer 读越界 |

**核对结论会写入本节的“核对记录”子表**（实施时补）：

| # | 结论 | 依据 |
|---|---|---|
| C2-P1 | 待确认 | — |
| C2-P2 | 待确认 | — |
| C2-P3 | 待确认 | — |
| C2-P4 | 待确认 | — |

#### 5.4.7 收益与风险

| 项 | 收益 | 风险 |
|---|---|---|
| C2 slot 公式（decode/verify） | 去掉 `req_to_token` gather（P2 的 AI CPU fallback 根因之一）；图路径完全 device-only | 依赖 §5.4.6 的 C2-P1/P2/P3 |
| prefill 保留 gather | 正确性无风险 | P2 仍存在于 prefill（但 prefill 不在关键路径） |
| indexer 页表化 | 每层零 gather，一次展开，跨层复用 | 依赖 C2-P4；需 `check_align` 前提成立 |
| SFA comp 表不动 | 不动 kernel | 仍需 1 次 `// ratio`（无 gather，可忽略） |
| 压缩 KV 池不改 ring | 避免破坏 prefix cache / SFA 寻址 | 无（不做即为无） |

**推荐落地顺序**：
1. **decode/verify 的 C2 slot 公式**（§5.4.3）——收益最大、风险最低；
2. **indexer 页表化**（§5.4.5）——次之；
3. prefill 的 C2 化**暂缓**（跨 chunk 语义未解决）。

---

## 6. 分阶段实施

### 6.1 阶段 0（骨架）— 新建 `compress_meta.py`

- **新增文件**：`common/compress_meta.py`
- **来源**：
  - `ratio_row_values`   ← DSV4 L2296–2320
  - `stable_compact_1d`  ← DSV4 L3559–3605
  - `copy_1d_with_tail`  ← DSV4 L3543–3556
  - `copy_table_with_high_water` ← DSV4 L3528–3540
  - `loc_pad_value`      ← DSV4 L288–291
  - `flatten_gather`     ← 新增（基于 `_row_to_slot` L2016–2021）
  - `to_cpu_int_list` / `extend_prefix_lens_cpu` ← DSV4 L325–353
- **约束**：本阶段**不改** DSV4 代码（`ascend_dsv4_backend.py` 保持原状，其内部同名函数继续存在，后续可由另一个 PR 收敛），只保证新模块独立可测。
- **新增单测**：`tests/test_compress_meta.py`，对 `stable_compact_1d / flatten_gather` 与 torch 参考实现（`torch.nonzero` / `table[rows, cols]`）逐元素比对。

### 6.2 阶段 1（P1 + P7 + P8）

1. `GlmCsaMetadata.__init__` 新增常量字段（5.2.6）
2. `_prepare_csa_metadata` 增加 `mode.is_idle()` 分支（5.3.1）
3. `clear_idle` 实现（5.2.5）
4. `_refresh_seq_scalars` 中 `torch.where(...full_like)` 改常量（P7）
5. `_refresh_block_tables` 引入 high-water（P8）
- **接口变更**：**零**（全部私有）
- **风险**：低。`clear_idle` 只在 idle step 触发，正常 forward 不变。

### 6.3 阶段 2（P2 + P3）

1. `_compress_and_scatter_tilelang` 中 `req_to_token[...2D...]` → `flatten_gather`
2. `max_new` 改为 `max_new_blocks`；`max_q` 改为 cpu-mirror 推导
3. `GlmCsaMetadata` 新增 `_refresh_comp_slots()`（不写 `row_to_slot`），由 `update()` / `update_prefill()` / tilelang eager 共用
- **接口变更**：新增 API 无；移除 tilelang eager 中的两处 D2H
- **风险**：中。`max_q` 语义必须保证：kernel 分支 `decode/prefill` 的判定与旧实现一致；如果 mirror 缺失，保留 `.tolist()` 回退。
- **验证**：`IMPL=tilelang` 与 `IMPL=compressor_v2` 的 `comp_slots_new / comp_offsets` 逐元素 diff。

### 6.4 阶段 3（P5）

1. `update()` 与 `update_prefill()` 的 comp 网格都改为调用 `_refresh_comp_slots` + `_flatten_comp_rows`
2. `_flatten_comp_rows` 统一 DCP 判定（`csa_block_is_local / csa_block_to_local`），消除 `update_prefill` L813–814 的不一致
3. **兼容点**：`num_comp_rows = min(T, T // ratio + bs)` 公式保持（`update_prefill` L760 已同式）
- **接口变更**：无（字段行为对齐）
- **风险**：中。`row_to_slot` 的行序若与 `compressor_v2` 输出序不一致会丢数据 → 用稳定压缩必须保证 `(request, block)` 字典序；已用 `stable_compact_1d`。

### 6.5 阶段 4（P4 + P6）

1. `_refresh_prefill_per_req` 批量化（5.3.4）
2. `update_prefill` 的 `_host_mirrors` 改造 + `lens` 由 `cu_seqlens` 差分推导
3. 保留 mirrorless fallback（无 cpu-mirror 时走现有逐请求循环）
- **接口变更**：无（`req_*` 字段类型仍是 list）
- **风险**：高。涉及 MIXED / TP padding / chunked prefill 等大量边界 → 放在最后，配套全量用例。

### 6.6 阶段 5（C2 slot 公式，§5.4.3）

1. 先完成 §5.4.6 的 4 个前提核对（C2-P1~P4），把结论写入该节“核对记录”子表
2. `GlmCsaMetadata._refresh_comp_slots_c2()` 实现
3. `update()` 的 decode / verify 分支切换到 C2 公式
4. `_compress_and_scatter_tilelang` 的 eager decode/verify 分支切换到 C2 公式
- **接口变更**：`GlmCsaMetadata` 新增私有方法 `_refresh_comp_slots_c2`；`common/compress_meta.py` 新增 `c2_comp_rows` alias
- **依赖**：阶段 0（`ratio_row_values` / `stable_compact_1d`）、阶段 3（`_flatten_comp_rows`）
- **风险**：中。依赖 4 个前提；prefill 路径必须**不走**此公式（跨 chunk）
- **验证**：`comp_slots_new / row_to_slot` 与 `req_to_token` gather 版逐元素 diff（decode & verify，含 ghost）

### 6.7 阶段 6（indexer 页表化，§5.4.5）

1. `GlmCsaMetadata._refresh_indexer_page_table()` 实现
2. `meta.block_table / block_table_q` 改为页表 + `expand_index_page_table`
3. `cache_index_lens` / indexer 读侧校验
- **接口变更**：`GlmCsaMetadata` 新增私有方法 `_refresh_indexer_page_table`
- **依赖**：阶段 1（high-water 刷新）
- **风险**：中高。必须确认 C2-P4 与 `check_align` 前提；SFA comp 表**不动**（§5.4.5 范围限制表）
- **验证**：`block_table_q / index_page_table` 与 `pool.indexer_page_table(comp_slots)` 逐元素 diff（含 prefix-cache 命中、跨页请求）

---

## 7. 复用 / 新增接口总表

### 7.1 直接复用（不改实现，CSA 调用）

| 复用项 | 来源 | CSA 使用点 |
|---|---|---|
| `stable_compact_1d` | `compress_meta.py`（源自 DSV4 L3559–3605） | `_flatten_comp_rows`、`_refresh_prefill_per_req` |
| `ratio_row_values` | `compress_meta.py`（源自 DSV4 L2296–2320） | `_refresh_raw_window` 的 `b_visible` 派生；`_refresh_prefill_per_req` 的 `keep` |
| `copy_1d_with_tail` | `compress_meta.py`（源自 DSV4 L3543–3556） | `indexer_key_lens`、`cycle_table`、`comp_offsets` 刷新 |
| `copy_table_with_high_water` | `compress_meta.py`（源自 DSV4 L3528–3540） | `_refresh_block_tables` |
| `loc_pad_value` | `compress_meta.py`（源自 DSV4 L288–291） | `stable_compact_1d` 的 `fill` 参数 |
| `to_cpu_int_list` / `extend_prefix_lens_cpu` | `compress_meta.py`（源自 DSV4 L325–353） | `update_prefill` 的 host mirror |
| `GlmCsaAttnBackend._eager_index_meta` 的 1-D gather | CSA 现有 L2767–2772 | `flatten_gather` 实现来源；`_eager_index_meta` 保持现有调用 |
| `GlmCsaAttnBackend.raw_window_by_query` / `raw_window_by_query_prefill` | CSA 现有 L1424–1554 | 不变 |
| `GlmCsaAttnBackend._scatter_comp` | CSA 现有 L2035–2070 | 不变（compressor_v2 路径仍用它） |
| `GlmCsaMetadata.update()` / `update_prefill()` 的 public 签名 | CSA 现有 L438、L683 | 不变 |
| `GlmCsaAttnBackend.prepare_graph_metadata` / `get_graph_metadata` | CSA 现有 L1229–1311 | 不变 |
| `GlmCsaTokenToKVPool.indexer_page_table` / `csa_block_table` / `csa_block_to_local` / `csa_block_is_local` | `glm_csa_memory_pool.py` L585–679 | 不变（仅新增 `csa_dummy_slot_floor` 属性） |
| `GlmCsaTokenToKVPool.get_csa_state_view` / `get_csa_idx_state_view` / `get_csa_raw_scratch` | `glm_csa_memory_pool.py` L695–729 | 不变 |
| `glm_csa_compressor_tilelang.run` | `glm_csa_compressor_tilelang.py` L589–685 | 入参不变，只改上游来源 |

### 7.2 新增（仅 CSA 内部 / 公共模块）

| 新增接口 | 所在 | 类型 | 说明 |
|---|---|---|---|
| `ratio_row_values` | `common/compress_meta.py` | 模块函数 | DSV4 标准化 |
| `stable_compact_1d` | `common/compress_meta.py` | 模块函数 | DSV4 搬移 |
| `copy_1d_with_tail` | `common/compress_meta.py` | 模块函数 | DSV4 搬移 |
| `copy_table_with_high_water` | `common/compress_meta.py` | 模块函数 | DSV4 搬移 |
| `loc_pad_value` | `common/compress_meta.py` | 模块函数 | DSV4 搬移 |
| `flatten_gather` | `common/compress_meta.py` | 模块函数 | **全新**，消除 2-D 广播 |
| `to_cpu_int_list` / `extend_prefix_lens_cpu` | `common/compress_meta.py` | 模块函数 | DSV4 逻辑复用（重写为独立函数） |
| `GlmCsaMetadata._refresh_seq_scalars` | CSA | 私有方法 | 拆分 update |
| `GlmCsaMetadata._refresh_raw_window` | CSA | 私有方法 | 拆分 update |
| `GlmCsaMetadata._refresh_comp_slots` | CSA | 私有方法 | 三处共用 |
| `GlmCsaMetadata._flatten_comp_rows` | CSA | 私有方法 | 三处共用 |
| `GlmCsaMetadata._refresh_block_tables` | CSA | 私有方法 | high-water |
| `GlmCsaMetadata._refresh_prefill_per_req` | CSA | 私有方法 | 批量化 |
| `GlmCsaMetadata.clear_idle` | CSA | 私有方法 | idle 清零 |
| `GlmCsaMetadata._host_mirrors` | CSA（static） | 私有方法 | mirror 管理 |
| `GlmCsaTokenToKVPool.csa_dummy_slot_floor` | `glm_csa_memory_pool.py` | property | ghost 过滤下界 |
| `c2_comp_rows` | `common/compress_meta.py` | 模块函数（alias） | C2 slot 公式，`ratio_row_values` 的语义别名（§5.4.3） |
| `GlmCsaMetadata._refresh_comp_slots_c2` | CSA | 私有方法 | decode/verify 从 `out_cache_loc` 直接推压缩槽（§5.4.3） |
| `GlmCsaMetadata._refresh_indexer_page_table` | CSA | 私有方法 | indexer 页表化（§5.4.5） |
| `common/compress_meta.py` 模块 | 新文件 | — | 公共实现 |

> **C2 复用（§5.4）新增/复用一览**
>
> | 接口 | 类型 | 来源 |
> |---|---|---|
> | `c2_comp_rows` / `ratio_row_values` | 复用（公式） | DSV4 `_dsv41_ratio_row_values` L2296–2320 |
> | `stable_compact_1d` | 复用 | DSV4 L3559–3605 |
> | `_refresh_comp_slots_c2` | **新增** | CSA |
> | `_refresh_indexer_page_table` | **新增** | CSA |
> | `expand_index_page_table` | 复用（跨模块） | `sglang/srt/layers/attention/dsv4/metadata.py` L428–462 |
> | `block_tables` 构建（`req_to_token[..., ::page_size] // page_size`） | 复用（写法） | DSV4 L721–726 / CSA L630–632 已有 |
> | `cycle_table = req_pool_indices`（C2-state） | 复用（已实现） | CSA L614 / L751 |
> | `pool.indexer_page_table` | **保留**（作为校验参考） | `glm_csa_memory_pool.py` L585–650 |
> | `pool.csa_block_table`（SFA 物理 block id） | **不页表化** | `glm_csa_memory_pool.py` L652–679 |

### 7.3 废弃 / 合并

| 项 | 处理 |
|---|---|
| `GlmCsaMetadata.scatter_scratch` | 阶段 3 起不再使用，保留字段以兼容（不删） |
| `GlmCsaMetadata.comp_row_flat / comp_slot_flat` | 阶段 3 起不再使用，保留字段（不删） |
| `_compress_and_scatter_tilelang` 中的本地 `slots_2d / block_ids_2d / comp_offsets_int` | 阶段 2 删除，改走 `meta.comp_slots_new / comp_offsets` |
| `update_prefill` L822–851 逐请求循环 | 阶段 4 改为 `_refresh_prefill_per_req`，旧循环作为 fallback 保留（`_ENABLE_BATCHED_PREFILL = False` 可回退） |

---

## 8. 一致性 / 兼容性约束

1. **`row_to_slot` 行序**：必须等于 `compressor_v2` 的 TH 行序（`request` 优先、块位置升序）。`stable_compact_1d` 的 stable 序天然满足；若重组 `comp_slots_new` 的行顺序（例如按 `block_end` 升序），必须保持该序。
2. **tilelang 分支独立性**：tilelang 的 `slot` 是**块内 block_id**（`comp_slots_new // ratio`），不是 `row_to_slot`；因此 tilelang **不**调用 `_flatten_comp_rows`。这是 `_refresh_comp_slots` / `_flatten_comp_rows` 拆开的根本原因。
3. **idle 语义**：`clear_idle` 后 `forward_graph` 必须能“空跑”而不写任何 cache：`comp_offsets == 0`、`seqused_clean == 0`、`cu_seqlens == [0]*T`；SFA 算子对 `lens == 0` 的输出需保持零（`attn_out` 复用路径已覆盖，但需要单测）。
4. **DSV4 不改**：本期只新增 `compress_meta.py`，DSV4 内部的同名函数保留；后续计划单独 PR 让 DSV4 切换到新模块（`DeepseekV4AttnBackend` 内部 `_dsv41_ratio_row_values` 等调用点替换为 `compress_meta.*`）。
5. **`csa_dummy_slot_floor` 兼容**：当前分配器若未保留 row 0，property 返回 `0`，此时 `ratio_row_values` 的 `keep` 退化为 `positions % ratio == ratio-1`，等效现有 `_row_to_slot` 行为。
6. **C2 slot 公式的适用范围不可扩大**：`c2_comp_rows` / `_refresh_comp_slots_c2` **只用于 decode / target-verify**。prefill / chunked prefill 下压缩块可能跨 chunk 闭合，本 forward 的 `out_cache_loc` 不覆盖前半块，必须继续走 `req_to_token` + `flatten_gather`（§5.4.2）。代码层面用 `if forward_mode.is_decode() or forward_mode.is_target_verify()` 硬门控，禁止在 `update_prefill()` 中调用。
7. **压缩 KV 池不改 ring bank**：`csa_comp_kv` 保持“全局 block id 行表”语义（§5.4.4）。C2 只复用其 **slot 公式** 与 **block_table 形态**，不复用其 **状态环** 到压缩 KV 上。
8. **SFA comp 表保持物理 block id**：`csa_block_table` 不页表化，SFA 算子寻址语义不变（§5.4.5 范围限制表）。只有 indexer 页表可页表化。
9. **`indexer_page_table` 与 `expand_index_page_table` 等价前提**：每请求首压缩块必须页对齐（`check_align` 已校验，`glm_csa_memory_pool.py` L633–645）；阶段 6 切换前必须在 prefix-cache 命中场景下做逐元素 diff。

---

## 9. 验证方案

| 阶段 | 单元测试 | 集成测试 |
|---|---|---|
| 0 | `test_compress_meta.py`：`stable_compact_1d` vs `torch.nonzero`、`flatten_gather` vs `table[rows, cols]` | — |
| 1 | `clear_idle` 后的 metadata 快照 | 图 replay idle 冒烟（bs=1 / bs=64 / 多 bucket）；确认 `comp_block_kv/all(dummy)` |
| 2 | tilelang eager 与 compressor_v2 的 `comp_slots_new / comp_offsets` 逐元素 diff | `npu-prof` 确认 AI CPU Index 不再出现；D2H 计数为零 |
| 3 | `row_to_slot` 与旧实现逐元素 diff（含 ghost / nblk=0 / max_new 溢出） | compressor_v2 全量精度用例；tilelang 全量精度用例 |
| 4 | `req_comp_slots / req_pages` 与旧循环逐元素 diff | chunked prefill（4k，chunk=512）/ MIXED / DP padding / TP padding 精度用例；`npu-prof` 确认 launch 数下降 |
| 5 | `_refresh_comp_slots_c2` vs `req_to_token` gather 版逐元素 diff（decode / verify，含 ghost、nblk=0、dummy 行） | decode / verify 精度用例（3 种 compressor impl）；`npu-prof` 确认 `req_to_token` gather 消失；idle replay 不写 cache |
| 6 | `_refresh_indexer_page_table` vs `pool.indexer_page_table(comp_slots)` 逐元素 diff | prefix-cache 命中（含 mid-page 起始）/ 跨页请求 / chunked prefill 的 indexer top-k 与精度用例 |

**C2 专项验证（阶段 5 / 6 额外门禁）**：

1. **dummy 行审计**：对 ghost / 无效行的 `out_cache_loc` 打印，确认 `keep` 正确排除；`csa_comp_kv[dummy_row]` 内容不可达（下游 SFA 不读 dummy）。
2. **slot 一致性**：同一 forward 下 `out_cache_loc // ratio` 与 `req_to_token[req_pool, block_end] // ratio` 逐元素相等（decode/verify）。
3. **verify 尾槽**：draft 行 `out_cache_loc` 无空洞；若有空洞，`keep` 需按 `F.pad` 补齐（DSV4 L2336）或过滤。
4. **页表等价**：`expand_index_page_table` 与 `pool.indexer_page_table` 在“首块页对齐”请求上逐元素相等；非对齐请求应被 `check_align` 提前拒绝。

**回归门禁**（每阶段必跑）：

1. `SGLANG_GLM_CSA_COMPRESSOR_IMPL=compressor_v2`：decode / prefill / verify 精度用例；
2. `SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang`：同上；
3. `SGLANG_GLM_CSA_COMPRESSOR_IMPL=eager`：同上（参考路径，确保 ref 仍然正确）；
4. 图 path：`can_run_decode_cuda_graph=1` 的 decode / verify；含 idle replay；
5. 长 prefill（4k-16k）/ chunked prefill / prefix-cache hit 中页对齐场景。

---

## 10. 风险与回滚

| 风险 | 影响 | 缓解 |
|---|---|---|
| `stable_compact_1d` 改变了 `row_to_slot` 的行序 | compressor_v2 写入错行 | 阶段 3 用逐元素 diff + 全量精度用例；保留旧实现开关 `_ENABLE_STABLE_COMPACT = True/False` |
| `clear_idle` 清零后 `cu_seqlens` 非法 | idle replay 里 SFA 算子越界 | `clear_idle` 同时把 `cu_seqlens` 置为 `[0]*T`；idle 单测必跑 |
| tilelang 的 `max_q` 从 mirror 推导与实际不符 | kernel 走错分支（decode vs prefill） | 优先用 `spec_info.draft_token_num` / `extend_seq_lens_cpu.max()`；保留 fallback |
| `req_pages` split 长度依赖 host nblk | mirrorless prefill 崩溃 | 保留 mirrorless fallback 到旧逐请求循环 |
| DSV4 与 CSA 共用模块的后续收敛 | 两边同时改易冲突 | 本期只新增模块，DSV4 不改；后续单 PR 收敛 |
| C2 slot 公式用在 prefill 上 | 跨 chunk 闭合块漏写/错写 | 门控 `is_decode() or is_target_verify()`；`update_prefill()` 禁止调用（§8.6） |
| `out_cache_loc == 0` 不是保留槽 | ghost/dummy 行误判为闭合块 | 前提 C2-P1 未确认前，`_ENABLE_C2_SLOT = False` 关闭；`row_live` 兜底 |
| `expand_index_page_table` 与 `pool.indexer_page_table` 不等价 | indexer 读越界 / top-k 错 | 阶段 6 前做逐元素 diff；`_ENABLE_INDEXER_PAGE_TABLE = False` 可回退到 `indexer_page_table` |

**回滚**：所有阶段均以 feature flag 控制（`_ENABLE_STABLE_COMPACT / _ENABLE_BATCHED_PREFILL / _ENABLE_IDLE_CLEAR / _ENABLE_C2_SLOT / _ENABLE_INDEXER_PAGE_TABLE`），默认可按 arch 关闭；阶段 3/4/5/6 保留旧代码路径。

---

## 11. 附录：代码位置索引

| 逻辑 | DSV4 | CSA |
|---|---|---|
| ratio 行选择 | L2296–2320 `_dsv41_ratio_row_values` | `update()` L472–483、L630–646 |
| stable compact | L3559–3605 `_stable_compact_1d` | 无（`scatter_scratch` 网格） |
| idle 清零 | L2740–2767 `_clear_graph_dsv41_verify_metadata` | **无** |
| graph replay 刷新 | L2614–2738 `_refresh_graph_dsv41_{,verify_}1d` | `GlmCsaMetadata.update()` |
| graph page table 刷新 | L3528–3540 `_copy_page_table_into_graph` | `update()` L580–596 |
| host mirror | L325–353 `_to_cpu_int_list / _extend_prefix_lens_cpu` | `update_prefill()` L704–723 |
| page table 展开 | L2362–2397 `_build_dsv41_ratio_metadata` | `update()` L580–596 / `_eager_index_meta` L2762–2786 |
| cycle table | L278–285 `_build_cycle_state_block_table` | `update()` L614 / `update_prefill()` L751 |
| ratio 行预算 | L2362–2370 `pad = min(n, n//ratio + bs)` | `num_comp_rows = min(T, T//ratio + bs)` L337/L760 |
| 2-D 广播 gather 修复 | L549–551 `index_select` | `_row_to_slot` L2016–2021（已修）、`_compress_and_scatter_tilelang` L1824–1827（**未修**） |
| **C2-state（ring bank）** | L278–285 `_build_cycle_state_block_table`、L660 / L1378 `cache_mode=2`、L3420–3424 图侧 buffer | CSA L614 / L751 `cycle_table = reqs.to(int32)`（**已等价**） |
| **C2-KV slot（`out_loc // ratio`）** | L2320 `_dsv41_ratio_row_values`、L1408–1414 `set_compress_buffer(slot)` | CSA `update()` L630–646 `comp_block_end → req_to_token gather → //ratio`（**待切 C2 公式**） |
| **C2 indexer 页表展开** | L2373–2397 `_build_dsv41_ratio_metadata`；`dsv4/metadata.py` L428–462 `expand_index_page_table` | `glm_csa_memory_pool.py` L585–650 `indexer_page_table(comp_slots)`（**待切换**） |
| **SFA comp 物理 block id 表** | —（DSV4 无对应） | `glm_csa_memory_pool.py` L652–679 `csa_block_table`（**保持**） |
| **verify 尾槽补齐** | L2336 `F.pad(out_loc, ...)` | CSA 无（**待核对 C2-P3**） |
