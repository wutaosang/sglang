#!/bin/bash
# Full GLM-CSA mxfp8, DP8TP8 (8 nodes x 8 cards), attention DP=8.
# MoE stays at the default ep_size=1, i.e. moe_tp_size = tp_size = 64.
set -e

NODE_IPS=(
    '141.61.141.22'
    '141.61.141.66'
    '141.61.141.26'
    '141.61.141.54'
    '141.61.141.14'
    '141.61.141.18'
    '141.61.141.58'
    '141.61.141.62'
)

export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/h00990513/models/g123_mxfp8

export SGLANG_ADMIN_API_KEY=123
# pip install /mnt/share/z00890001/codeagent/opentile/ascend_o_runtime-0.2.1
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=4096

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=8
export HCCL_BUFFSIZE=400

source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash

for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]]; then
        echo "Starting DP8TP8 as node-rank ${i}"
        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization modelslim \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes 8 \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --tp-size 64 \
            --attn-dp-size 8 \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "allgather", "decode": "low_latency"}' \
            --attention-backend ascend \
            --device npu \
            --disable-radix-cache \
            --chunked-prefill-size -1 \
            --max-prefill-tokens 8192 \
            --trust-remote-code \
            --mem-fraction-static 0.8 \
            --max-running-requests 16 \
            --disable-prefill-cuda-graph \
            --cuda-graph-max-bs-decode 16 \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup
    fi
done
