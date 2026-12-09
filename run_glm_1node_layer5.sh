#!/bin/bash
set -e

NODE_IPS=(
    '141.61.141.26'
)

# Run the tree this script lives in; the previous hard-coded deepinfer path
# silently shadowed local edits to the MegaKDA adapter.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH=${SCRIPT_DIR}/python:$PYTHONPATH
MODEL_PATH=/mnt/share/fy/weights_mxfp8

export SGLANG_ADMIN_API_KEY=123
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=4096

# Opt-in fused KDA target-verify megakernel (cannbot, TP8 S4/S6/S8, graph-safe).
# 1 = route covered target-verify steps through mega_recurrent_kda; 0 = original chain.
export SGLANG_NPU_MEGAKDA_VERIFY=1

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001

DP_SIZE=1
PER_RANK_BS=16
VERIFY_TOKENS=6

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((PER_RANK_BS * VERIFY_TOKENS))
export HCCL_BUFFSIZE=1000

source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash

for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]]; then
        echo "Starting DP1TP8 as node-rank ${i}"
        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization modelslim \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes 1 \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --tp-size 8 \
            --attn-dp-size ${DP_SIZE} \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "allgather", "decode": "low_latency"}' \
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size 8192 \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --mem-fraction-static 0.8 \
            --max-running-requests $((PER_RANK_BS * DP_SIZE)) \
            --disable-prefill-cuda-graph \
            --cuda-graph-max-bs-decode ${PER_RANK_BS} \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens $VERIFY_TOKENS \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup
    fi
done

            # --moe-ascend-ops-config '{"prefill": "allgather", "decode": "deepgemm"}' \

exit

# 压测命令
export PYTHONPATH=/mnt/share/fy/codes/glmx/sglang/python:$PYTHONPATH
python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 141.61.141.26 \
    --port 8000 \
    --model /mnt/share/fy/weights_mxfp8 \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 128 \
    --gsp-system-prompt-len 1024 \
    --gsp-question-len 1 \
    --gsp-output-len 1024 \
    --cache-report \
    --warmup-requests 0
