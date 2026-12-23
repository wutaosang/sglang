#!/bin/bash

set -o pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1
mkdir -p logs || exit 1

export PYTHONUNBUFFERED=1
export SGLANG_DEBUG_NPU_BATCH_TIMING="${SGLANG_DEBUG_NPU_BATCH_TIMING:-1}"
export SGLANG_LOG_FORWARD_ITERS="${SGLANG_LOG_FORWARD_ITERS:-1}"
export SGLANG_LOG_MS="${SGLANG_LOG_MS:-1}"

echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=10
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

# Kimi-K3.2-Flash 检查点为 compressed-tensors 混合精度：
# linear = MXFP8，experts = MXFP4；不要使用 modelslim。
MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/Kimi-K3.2-Flash}"

# 单机启动。默认按 16 卡配置（与原 K3 脚本的单节点设备数一致）；
# 如单机设备数不同，请通过 TP_SIZE 覆盖。
TP_SIZE="${TP_SIZE:-4}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"

unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY

# Discard inherited code overrides before CANN restores its Python dependencies.
unset PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# profiling (optional)
# export SGLANG_NPU_PROFILING=1
export SGLANG_NPU_PROFILING_BS=4
export SGLANG_NPU_PROFILING_PATH="${SGLANG_NPU_PROFILING_PATH:-/home/hanwlax/workspace/progress/kimi_k3_2/profiling}"

# fias v2
export ASCEND_USE_FIA=1
export SGLANG_NPU_USE_FIAS_V2_BSND=1

# Experts fine-grained dual stream
export SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM=0

# K3.2 MoBA: 默认 auto；上下文超过 block_size * topk (2048) 时使用 NPU 融合
# block-sparse attention。decode 图捕获窗口内的精确 dense 分支（并记录
# graph-safe 路由键更新），任一批次请求超过窗口时自动退回 eager 稀疏路径；
# prefill 图仍保持关闭。
# page-size 需为 CANN paged-KV 页(128) 的整数倍，稀疏路径当前使用 BF16 KV；
# K=V 的 8 个 full-attention 层使用共享单份 BF16/FP16 KV（约减半），
# 10M 级上下文仍需后续 NVFP4/FP8 量化共享 KV 才能接近参考容量。
export SGLANG_KIMI_K32_FLASH_MOBA_SPARSE="${SGLANG_KIMI_K32_FLASH_MOBA_SPARSE:-auto}"

# PYTHONPATH
CODEPATH="${CODEPATH:-/mnt/share/hanwlax/workspace}"
SGLANG_PATH="${CODEPATH}/sglang/python"
export PYTHONPATH="${SGLANG_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
export TRITON_CACHE_DIR="/root/.cache/sglang/triton"

# 单机纯 TP 的基础 NPU / 通信配置。
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export STREAMS_PER_DEVICE=32
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=200
# Size the MoE HCCL group for MC2 decode.
export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-1024}"

unset ASCEND_CUSTOM_OPP_PATH
unset SGLANG_NPU_FUSED_MOE_MODE
unset ENABLE_PROFILING
unset ASCEND_RT_VISIBLE_DEVICES
unset ASCEND_LAUNCH_BLOCKING

mkdir -p "${LOG_DIR}" || exit 1

sglang serve \
    --model-loader-extra-config '{"enable_multithread_load": true}' \
    --model-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --quantization compressed-tensors \
    --mamba-ssm-dtype bfloat16 \
    --dtype bfloat16 \
    --kv-cache-dtype bf16 \
    --page-size 128 \
    --tp-size "$TP_SIZE" \
    --ep-size "$TP_SIZE" \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --mem-fraction-static 0.75 \
    --max-total-tokens 250000 \
    --max-mamba-cache-size 240 \
    --chunked-prefill-size 20480 \
    --cuda-graph-backend-decode full \
    --reasoning-parser kimi_k3 \
    --max-running-requests 64 \
    --host 0.0.0.0 \
    --port 30000 \
    --watchdog-timeout 9000  2>&1 | tee "${LOG_DIR}/serve_$(date +%Y-%m-%d_%H-%M-%S).log"

exit "${PIPESTATUS[0]}"
