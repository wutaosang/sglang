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
    '141.61.45.122'
)
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/share/r00648901/deepinfer/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/fy/weights_moe-mxfp4
#MODEL_PATH=/mnt/jfs/g123_mxfp8
# Unified MegaMoE: both phases run the DeepGEMM kernel, which is required for
# in-kernel shared-expert fusion. Override from the caller to pick other paths.
MOE_ASCEND_OPS_CONFIG=${MOE_ASCEND_OPS_CONFIG:-'{"prefill": "deepgemm", "decode": "deepgemm"}'}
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
ATTN_TP_SIZE=1

export HCCL_SOCKET_IFNAME=enp34s0f1
export GLOO_SOCKET_IFNAME=data0.3001
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((PER_RANK_BS * VERIFY_TOKENS))  # 2 *
export DEEPEP_HCCL_BUFFSIZE=600
#export SGLANG_ZBAL_DFC_MOE_LAYERS=75

# SFA operators must come from /mnt/share/t00882532/Code1209/sfaop
# (sfa_decode.o for decode, sfa_mx.o for prefill), loaded through ascend_o_runtime.
# Do NOT set SGLANG_GLM_CSA_MXFP8_SO: that legacy path expects a torch host .so,
# while sfa_decode.o is a device ELF.
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR=/mnt/share/t00882532/Code1209/sfaop
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR=/mnt/share/t00882532/Code1209/sfaop

export SGLANG_GLM_CSA_SFA_PREFILL=1
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8=1
#export ASCEND_FAKE_TOPK=1

 
export SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang
export SGLANG_GLM_CSA_INDEXER_P128=1

# export SGLANG_GLM_CSA_COMPRESSOR_IMPL=compressor_v2
# export SGLANG_GLM_CSA_INDEXER_P128=1

source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash

export SGLANG_NPU_ENABLE_MEGA_GATE=1
export SGLANG_DEEPGEMM_PATH=/mnt/share/z00890001/megagate/site

for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]]; then
        echo "Starting DP8EP8 as node-rank ${i}"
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
            --moe-ascend-ops-config "${MOE_ASCEND_OPS_CONFIG}" \
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size $((1024 * DP_SIZE)) \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --mem-fraction-static 0.7 \
            --disable-prefill-cuda-graph \
            --max-running-requests $((PER_RANK_BS * DP_SIZE)) \
            --cuda-graph-bs-decode 2 4 \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens $VERIFY_TOKENS \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup \
            --kv-cache-dtype mxfp8 \
            --mamba-full-memory-ratio 20 \
            --page-size 256 \
            --mamba-ssm-dtype bfloat16 \

    fi
done
exit

            # --disable-decode-cuda-graph \
            # --cuda-graph-backend-decode=disabled \
            # --cuda-graph-bs-decode 2 4 \
# --cuda-graph-max-bs-decode $((PER_RANK_BS * ATTN_TP_SIZE)) \
#/mnt/share/t00882532/weight/glmx-w4a8
# --moe-ascend-ops-config '{"prefill": "alltoallv", "decode": "low_latency"}' \
#            --enable-linear-replayssm-spec \
#            --linear-replayssm-cache-len 16


# 压测命令
export PYTHONPATH=/mnt/share/fy/codes/glmx/sglang/python:$PYTHONPATH
python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 127.0.0.1 \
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
