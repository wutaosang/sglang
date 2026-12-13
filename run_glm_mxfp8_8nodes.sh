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
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
export DEEPEP_HCCL_BUFFSIZE=600
export SGLANG_SET_CPU_AFFINITY=1

# export SGLANG_GLM_CSA_SFA_IMPL=native
# export SGLANG_GLM_CSA_SFA_NATIVE_DIR=/mnt/share/l00890003/codes/y/sglang/glm_ops
# export SGLANG_GLM_CSA_SFA_PREFILL=1
# export SKIP_DECODE_ATTN=1
export SGLANG_ZBAL_DFC_MOE_LAYERS=10
export SGLANG_PP_LAYER_PARTITION=10,10,10,10,9,10,9,10

export PYTHONPATH=/mnt/share/l00890003/codes/y_pcp/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/h00990513/models/g123_w4a8_experts_ceilx

export SGLANG_GLM_MHC_IHC_SO=/mnt/share/fy/mhc_post_ihc_pre/libmhc_ihc_cce.so
export SGLANG_GLM_IHC_SO=/mnt/share/fy/ihc/csrc/cce/ihc_post_pre/build/libihc_post_pre_cce.so

export SGLANG_ADMIN_API_KEY=123
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=4096

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001

source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash

for i in "${!NODE_IPS[@]}";
do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]];
    then
        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization modelslim \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes 8 \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --tp-size 8 \
            --pp-size 8 \
            --moe-a2a-backend zbal_fuseep \
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size 2048 \
            --max-prefill-tokens 300000 \
            --max-total-tokens 300000 \
            --trust-remote-code \
            --mem-fraction-static 0.8 \
            --max-running-requests 16 \
            --disable-prefill-cuda-graph \
            --cuda-graph-max-bs-decode 16 \
            --skip-server-warmup \
            --kv-cache-dtype mxfp8
    fi
done

            #--moe-ascend-ops-config '{"prefill": "allgather", "decode": "low_latency"}' \

exit 1

# 95% cache
export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 141.61.141.22 \
    --port 8000 \
    --model /mnt/share/h00990513/models/g123_mxfp8 \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 128 \
    --gsp-system-prompt-len 124518 \
    --gsp-question-len 6554 \
    --gsp-output-len 1 \
    --cache-report \
    --warmup-requests 0

# 97% cache
export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 141.61.141.22 \
    --port 8000 \
    --model /mnt/share/h00990513/models/g123_mxfp8 \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len 145500 \
    --gsp-question-len 1 \
    --gsp-output-len 1 \
    --cache-report \
    --warmup-requests 0

export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 141.61.141.22 \
    --port 8000 \
    --model /mnt/share/h00990513/models/g123_mxfp8 \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len 150000 \
    --gsp-question-len 1 \
    --gsp-output-len 1 \
    --cache-report \
    --warmup-requests 0

# flush_cache
export SGLANG_ADMIN_API_KEY=123
curl -X POST http://141.61.141.22:8000/flush_cache \
    -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}"
