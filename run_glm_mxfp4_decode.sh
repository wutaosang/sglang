#!/bin/bash
# System
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
# Clean up
ps -ef | grep "mindie" | grep -v "grep" | awk '{print $2}' | xargs -t kill -9
ps -ef | grep "sglang" | grep -v "grep" | awk '{print $2}' | xargs -t kill -9
ps -ef | grep "VLLM" | grep -v "grep" | awk '{print $2}' | xargs -t kill -9
ps -ef | grep "python" | grep -v "grep" | awk '{print $2}' | xargs -t kill -9
ps -ef | grep "<defunct>" | grep -v "grep" | awk '{print $3" "$2}' | xargs -t kill -9
sleep 3

# CANN
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash

# HCCL
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export HCCL_SOCKET_IFNAME=data0.172
export GLOO_SOCKET_IFNAME=data0.172

# PyTorch
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=0

# WorkSpace
export PYTHONPATH=/mnt/share/zhouyiwen/sglang_new/python:$PYTHONPATH
MODEL_PATH=/mnt/zai/GLM_5_MXFP4

# MoonCake TE
export PD_HOST_IP=172.27.9.101
PYTHON_SITEPACK="/usr/local/python3.12.16/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${PYTHON_SITEPACK}/memfabric_hybrid/lib:${PYTHON_SITEPACK}/mooncake:${LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_SITEPACK}:${PYTHONPATH}"
export MF_PROTOCOL=device_urma
export MF_LOG_LEVEL=2
export ASCEND_MF_LOG_LEVEL=2
export MC_USE_TENT=1
export MOONCAKE_PROTOCOL=ascend
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MF_TRANSFER_TIMEOUT=10000
export MC_TENT_CONF="/mnt/share/zhouyiwen/memfabric_tent.json"
export LOG_DIR=/mnt/share/zhouyiwen/logs/sglang_mf
mkdir -p "${LOG_DIR}"
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS SGLANG_HICACHE_MOONCAKE_MEMFABRIC_PROTOCOL

# SGLang
ATTN_DP_SIZE=64
ATTN_TP_SIZE=1
PER_RANK_BS=16
VERIFY_TOKENS=6
NODE_IPS=(
   172.27.2.101
   172.27.2.102
   172.27.2.103
   172.27.2.104
   172.27.2.105
   172.27.2.106
   172.27.2.107
   172.27.2.108
)
# NODE_IPS=(
#     172.27.9.101
#     172.27.9.102
#     172.27.9.103
#     172.27.9.104
#     172.27.9.105
#     172.27.9.106
#     172.27.9.107
#     172.27.9.108
# )
export SGLANG_ADMIN_API_KEY=123
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=0
# KDA
export SGLANG_NPU_MEGAKDA_VERIFY=1
export SGLANG_NPU_MEGAKDA_BACKEND=cce
export SGL_MEGA_KDA_CCE_SO=/mnt/zai/sgl/pkgs/libmega_kda_cce.so
export SGLANG_NPU_MEGAKDA_LAZY_REPLAY=1
# CSA
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=262144
export SGLANG_GLM_CSA_SFA_DIR=/workspace/opentile
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR=/workspace/sfaop
#export SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR=/workspace/sfaop
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR=/mnt/share/zhouyiwen/sfa_decode
export SGLANG_GLM_CSA_SFA_PREFILL=1
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8=1
export SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang
export SGLANG_GLM_CSA_INDEXER_P128=1
export SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO=/mnt/zai/sgl/pkgs/libsgl_kernel_npu_rmsnorm_quant.so
# export SGLANG_GLM_CSA_VERIFY_METADATA_OUT_OF_GRAPH=1
# export SGLANG_GLM_CSA_Q_PROLOG_SO=/mnt/zai/sgl/pkgs/libglm_csa_q_prolog_cce.so
# HC
export SGLANG_GLM_MHC_IHC_SO=/mnt/zai/sgl/pkgs/libmhc_ihc_cce_1216.so
export SGLANG_GLM_IHC_SO=/workspace/ihc_post_pre/build/libihc_post_pre_cce.so
export SGLANG_GLM_MHC_FULL_SO=/mnt/zai/sgl/pkgs/libmhc_post_pre_full_cce.so
export SGLANG_GLM_MHC_FUSED_BOUNDARY=1
# export SGLANG_GLM_MHC_FUSED_BOUNDARY_DENSE=1
# MoE
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((PER_RANK_BS * VERIFY_TOKENS))  # 2 *
export SGLANG_NPU_ENABLE_MEGA_GATE=1
export SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY=/mnt/zai/sgl/pkgs/pod-ep16-topology.json
# Misc
export ASCEND_FAKE_TOPK=1
export AVOID_NAN=1
export SGLANG_LM_HEAD_TP=8


### Startup
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
LOCAL_HOST3=$(hostname -I | awk '{print $3}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
echo "${LOCAL_HOST3}"

for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" || "$LOCAL_HOST3" == "${NODE_IPS[$i]}" ]]; then

        export MOONCAKE_LOCAL_HOSTNAME=${NODE_IPS[$i]}
        export SGLANG_HOST_IP=${NODE_IPS[$i]}

        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization mxfp8 \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes ${#NODE_IPS[@]} \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --tp-size $(( ${ATTN_DP_SIZE} * ${ATTN_TP_SIZE} )) \
            --attn-dp-size ${ATTN_DP_SIZE} \
            --enable-dense-mlp-attn-tp \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "deepgemm", "decode": "deepgemm"}' \
            --attention-backend ascend \
            --device npu \
            --disable-radix-cache \
            --disaggregation-mode decode \
            --disaggregation-transfer-backend mooncake \
            --disaggregation-bootstrap-port 31200 \
            --chunked-prefill-size $((1024 * ${ATTN_DP_SIZE})) \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --watchdog-timeout 9000 \
            --mem-fraction-static 0.97 \
            --disable-prefill-cuda-graph \
            --cuda-graph-bs-decode ${PER_RANK_BS} \
            --max-running-requests $((PER_RANK_BS * ${ATTN_DP_SIZE})) \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens $VERIFY_TOKENS \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --kv-cache-dtype mxfp8 \
            --max-mamba-cache-size 1152 \
            --enable-linear-replayssm-spec \
            --disaggregation-decode-extra-slots 0 \
            --page-size 256 \
            --tokenizer-worker-num 16 \
            --mamba-ssm-dtype bfloat16 2>&1 | tee run_glmx_node${i}.log

    fi
done
