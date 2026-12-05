#!/bin/bash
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
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size 8192 \
            --max-prefill-tokens 160000 \
            --trust-remote-code \
            --mem-fraction-static 0.8 \
            --max-running-requests 16 \
            --disable-prefill-cuda-graph \
            --disable-decode-cuda-graph \
            --skip-server-warmup
    fi
done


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
    --gsp-prompts-per-group 1 \
    --gsp-system-prompt-len 142500 \
    --gsp-question-len 1 \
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