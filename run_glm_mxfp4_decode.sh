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
    172.27.2.101 172.27.2.102 172.27.2.103 172.27.2.104
    172.27.2.105 172.27.2.106 172.27.2.107 172.27.2.108
)
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/mnt/share/zhouyiwen/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/zai/GLM_5_MXFP4
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export SGLANG_SET_CPU_AFFINITY=1
# megakda会多内存，待量化分析
#export SGLANG_NPU_MEGAKDA_VERIFY=1
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=262144
export SGLANG_ADMIN_API_KEY=123
export SGLANG_GLM_CSA_SFA_DIR=/workspace/opentile

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
LOCAL_HOST3=$(hostname -I | awk '{print $3}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"
echo "${LOCAL_HOST3}"

DP_SIZE=64
PER_RANK_BS=16
VERIFY_TOKENS=6
ATTN_TP_SIZE=1

export HCCL_SOCKET_IFNAME=data0.172
export GLOO_SOCKET_IFNAME=data0.172
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((PER_RANK_BS * VERIFY_TOKENS))  # 2 *
export DEEPEP_HCCL_BUFFSIZE=1200
export SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=0
#export SGLANG_ZBAL_DFC_MOE_LAYERS=75

export PD_HOST_IP=172.27.9.101
PYTHON_SITEPACK="/usr/local/python3.12.16/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${PYTHON_SITEPACK}/memfabric_hybrid/lib:${PYTHON_SITEPACK}/mooncake:${LD_LIBRARY_PATH}"
export PYTHONPATH="${PYTHON_SITEPACK}:${PYTHONPATH}"
export MF_PROTOCOL=device_urma
export MC_USE_TENT=1
export MOONCAKE_PROTOCOL=ascend ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
export MF_TRANSFER_TIMEOUT=10000
export MC_TENT_CONF="/mnt/share/zhouyiwen/memfabric_tent.json"
unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS SGLANG_HICACHE_MOONCAKE_MEMFABRIC_PROTOCOL
export LOG_DIR=/mnt/share/zhouyiwen/logs/sglang_mf
mkdir -p "${LOG_DIR}"

export SGLANG_GLM_MHC_IHC_SO=/workspace/mhc_post_ihc_pre/libmhc_ihc_cce.so
export SGLANG_GLM_IHC_SO=/workspace/ihc_post_pre/build/libihc_post_pre_cce.so

# Packed-MX operators (framework-owned wrappers load these by file path).
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR=/workspace/sfaop
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR=/workspace/sfaop
# Independent A/B switches: set either to 0 to fall back to the previous impl.
export SGLANG_GLM_CSA_SFA_PREFILL=1
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8=1
# export ASCEND_FAKE_TOPK=1
export AVOID_NAN=1

export SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang
export SGLANG_GLM_CSA_INDEXER_P128=1

export SGLANG_NPU_ENABLE_MEGA_GATE=1
export SGLANG_DEEPGEMM_PATH=/workspace/megagate/site
export SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO=/workspace/pre_compress_unit_norm/libsgl_kernel_npu_rmsnorm_quant.so
export SGLANG_GLM_MHC_FUSED_BOUNDARY=1
# export SGLANG_GLM_CSA_V41F_EXT_DIR=/mnt/share/lws/glm5_x/v41f_only
source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash
export SGLANG_LM_HEAD_TP=8

for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" || "$LOCAL_HOST3" == "${NODE_IPS[$i]}" ]]; then
        export MOONCAKE_LOCAL_HOSTNAME=${NODE_IPS[$i]}
        export SGLANG_HOST_IP=${NODE_IPS[$i]}
        echo "Starting DP8TP8 as node-rank ${i}"
        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization mxfp8 \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes 8 \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --tp-size 64 \
            --attn-dp-size ${DP_SIZE} \
            --enable-dense-mlp-attn-tp \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "deepgemm", "decode": "deepgemm"}' \
            --attention-backend ascend \
            --device npu \
            --disaggregation-mode decode \
            --disaggregation-transfer-backend mooncake \
            --disaggregation-bootstrap-port 31200 \
            --chunked-prefill-size $((1024 * DP_SIZE)) \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --mem-fraction-static 0.82 \
            --disable-prefill-cuda-graph \
            --max-running-requests $((PER_RANK_BS * DP_SIZE)) \
            --cuda-graph-bs-decode 16 \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens $VERIFY_TOKENS \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup \
            --kv-cache-dtype mxfp8 \
            --mamba-full-memory-ratio 36 \
            --page-size 256 \
            --mamba-ssm-dtype bfloat16 2>&1 | tee run_glmx_node${i}.log

    fi
done
