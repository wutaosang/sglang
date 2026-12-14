# Compressor Decode · MXFP8

适用于 Ascend 950DT 9582、CANN 9.2.1、PyTorch、torch_npu 和 TileLang-Ascend。单个实例一次设备 launch。预量化输入路径已在 q=6、D=128/512、B=1/2/4/8/16/32 实卡验证。H=7168，page_size=128。

## FP8 输入和输出 scale

设置 `weight_dtype=1, quant_mode=1`。x、wkv、wgate 的 dtype 均为 torch.float8_e4m3fn，每 32 个连续元素共用一个 uint8 UE8M0 指数。x_scale 为 [T,224]，wkv_scale 和 wgate_scale 各为 [2D,224]。两路投影完整归约后保留 FP32，overlap 池化加权和直接送入 RMSNorm。归一化结果舍入 BF16，再按 32 个通道一组编码 MXFP8。

输出 scale 与 FP8 数据同一次写入。每个缓存行的物理 dtype 为 torch.uint8。

| D | FP8 数据字节 | 输出 scale 字节 | 行步幅 |
|---:|---|---|---:|
| 512 | [0,512) | [512,528)，16 个 | 528 B |
| 128 | [0,128) | [128,132)，4 个 | 144 B，末 12 B 填零 |

comp_cache 和 D=512 的 kv_fun_ring_cache 使用相同的行格式。针对一个已经写入的压缩槽，可按以下方式读取 FP8 数据和输出 scale。每个 scale 字节 e 表示乘数 2 的 (e−127) 次方。

```python
import torch
from linear_compress_rmsnorm_decode import build_kernel

# 输入和缓存由调用方分配在同一 NPU，张量连续。
kernel = build_kernel(max_reqs=len(start_pos), hidden=7168, dim=D,
                      slots=state_cache.shape[0], capacity=3,
                      cache_rows=comp_cache.shape[0] * 128,
                      max_q_len=6, weight_dtype=1, quant_mode=1)
raw_args = (dict(kv_fun_ring_cache=kv_fun_ring_cache, raw_idx=raw_idx,
                 raw_old_base=raw_old_base) if D == 512 else {})
kernel(x, cu_seqlens, start_pos, wkv=wkv, wgate=wgate, ape=ape,
       norm_w=norm_w, state_cache=state_cache, state_indices=state_indices,
       slot=slot, comp_offsets=comp_offsets, seqused=seqused, comp_cache=comp_cache,
       x_scale=x_scale, wkv_scale=wkv_scale, wgate_scale=wgate_scale, **raw_args)

# physical_slot 为本步已写入且非负的 slot 值。
row = comp_cache[physical_slot // 128, physical_slot % 128, 0]
fp8 = row[:D].view(torch.float8_e4m3fn)
output_scale = row[D:D + D // 32]  # uint8 UE8M0
```

## 调用接口

单文件入口为 `build_kernel(max_reqs, 7168, dim, slots, 3, cache_rows, max_q_len=6, weight_dtype=0, quant_mode=0)`。返回的 callable 接收 `x, cu_seqlens, start_pos`，其余张量按规格名以关键字传入。输出缓冲由调用方分配并原地更新。

| 参数 | 形状与模式 |
|---|---|
| x、wkv、wgate | x 为 [T,7168]，两份独立权重各为 [2D,7168]。weight_dtype=0 时均为 BF16；weight_dtype=1 时权重为 E4M3FN，x 可为 BF16 或 E4M3FN |
| wkv_scale、wgate_scale、x_scale | W8A8 的两份权重 scale 各为 uint8 [2D,224]。预量化 x 必传 uint8 [T,224] 的 x_scale，BF16 x 核内即时量化时省略。BF16 投影省略全部 scale |
| ape、norm_w | FP32 [2,2D]、BF16 [D]。关闭 APE 时传零 |
| cu_seqlens、start_pos、seqused | INT32 [B+1]、[B]、可选 [B]。seqused 缺省表示接受整段 |
| state_indices、state_cache | INT32 [B]、FP32 [slots,3,4D]。负槽号表示 pad，槽 0 有效 |
| slot、comp_offsets | INT32 [B,K] 物理页行号、INT32 [B] 闭块数。slot=-1 跳过写入，仍计入闭块数 |
| comp_cache | BF16 [num_blocks,128,1,D]；quant_mode=1 时为 uint8 [num_blocks,128,1,L]，D=128/512 对应 L=144/528 |
| kv_fun_ring_cache、raw_old_base、raw_idx | 仅 D=512。窗口为 BF16 [B,W,512] 或量化 uint8 [B,W,528]，旧基址为只读 INT32 [B]，输出索引为 INT32 [T,3] |
| kv_raw | 仅 D=512 且 quant_mode=0 时传 BF16 [T,512]，其余组合省略 |

raw_old_base 给出输入窗口第 0 行的绝对位置。对非空有效请求，核先保存起点前至多两行 raw 历史，再按时间顺序写历史和本步候选。输出窗口起点为 max(0,start_pos−2)，q=6 物理宽度可统一取 8。被拒行 raw 清零、raw_idx 三列为 −1。续步按实际接受数推进 start_pos，并随请求维护窗口及其起点。

