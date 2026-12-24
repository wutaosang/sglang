#!/usr/bin/env bash
set -eo pipefail
R=${K31_TASK:?}
export PYTHONPATH="$R/sglang/python:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ASCEND_LAUNCH_BLOCKING SGLANG_K3_CP_SP_RESIDUAL
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SGLANG_SET_CPU_AFFINITY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HCCL_BUFFSIZE=200 HCCL_OP_EXPANSION_MODE=AIV HCCL_NPU_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=enp196s0f0 HCCL_SOCKET_IFNAME=enp196s0f0 TP_SOCKET_IFNAME=enp196s0f0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1 DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1800}
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1 SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
# Prefill uses normal dispatch; Decode auto mode uses low-latency dispatch.
# Low-latency dispatch needs a positive capacity (the SGLang default is 128).
if [ "$ROLE" = decode ]; then
 export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-128}
else
 export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=0
fi
export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=900 SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export ASCEND_MF_STORE_URL=tcp://192.168.25.212:24746 ASCEND_MF_TRANSFER_PROTOCOL=sdma
extra=()
if [ "$ROLE" = prefill ]; then
 port=30520
 extra+=(--disaggregation-bootstrap-port 9058)
 if [ "$CP_SIZE" -gt 1 ]; then extra+=(--enable-prefill-cp --attn-cp-size "$CP_SIZE" --cp-strategy interleave); fi
else
 port=30521
fi
exec python3 -m sglang.launch_server --trust-remote-code \
 --model-path "$MODEL_PATH" --tokenizer-path "$MODEL_PATH" --served-model-name kimi-k3.1 \
 --attention-backend ascend --device npu --quantization modelslim \
 --tp-size "$TP_SIZE" --ep-size "$TP_SIZE" --pp-size "$PP_SIZE" --base-gpu-id 0 \
 --nnodes "$NNODES" --node-rank "$NODE_RANK" --dist-init-addr "$DIST_ADDR" \
 --host "$NODE_HOST" --port "$port" \
 --disaggregation-mode "$ROLE" --disaggregation-transfer-backend ascend "${extra[@]}" \
 --shared-experts-tp-size "$TP_SIZE" --moe-a2a-backend deepep --deepep-mode auto \
 --context-length 262272 --max-total-tokens "$KV_TOKENS" --max-running-requests 8 \
 --mem-fraction-static "$MEM_FRACTION" --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
 --page-size 128 --disable-radix-cache --disable-cuda-graph --disable-shared-experts-fusion \
 --random-seed 42 --reasoning-parser kimi_k3 --skip-server-warmup \
 --watchdog-timeout 9000 --dist-timeout 3600 \
 --model-loader-extra-config '{"enable_multithread_load":true}' --enable-metrics
