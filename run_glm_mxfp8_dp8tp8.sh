#!/bin/bash
# cpu高性能
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

pkill -9 python
pkill -9 sglang
sleep 3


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
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/share/fy/codes/glmx/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/h00990513/models/g123_w4a8_experts_ceilx
#MODEL_PATH=/mnt/jfs/g123_mxfp8
#export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export SGLANG_SET_CPU_AFFINITY=1
# megakda会多内存，待量化分析
#export SGLANG_NPU_MEGAKDA_VERIFY=1
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=262144
export SGLANG_ADMIN_API_KEY=123
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

DP_SIZE=8
PER_RANK_BS=4
VERIFY_TOKENS=6
ATTN_TP_SIZE=8

export SGLANG_GLM_MHC_IHC_SO=/mnt/share/fy/mhc_post_ihc_pre/libmhc_ihc_cce.so
export SGLANG_GLM_IHC_SO=/mnt/share/fy/ihc/csrc/cce/ihc_post_pre/build/libihc_post_pre_cce.so

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((2 * PER_RANK_BS * VERIFY_TOKENS))
export DEEPEP_HCCL_BUFFSIZE=400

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
            --attn-dp-size ${DP_SIZE} \
            --enable-dense-mlp-attn-tp \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "allgather", "decode": "low_latency"}' \
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size 4096 \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --mem-fraction-static 0.89 \
            --disable-prefill-cuda-graph \
            --max-running-requests $((PER_RANK_BS * DP_SIZE)) \
            --cuda-graph-max-bs-decode $((PER_RANK_BS * ATTN_TP_SIZE)) \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens $VERIFY_TOKENS \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup
    fi
done
