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

export PYTHONPATH=/mnt/share/l01000686/glm/sglang_glm55/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/l01000686/weights/GLM-5.x_mxfp8

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001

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
            --disable-radix-cache \
            --chunked-prefill-size -1 \
            --max-prefill-tokens 8192 \
            --trust-remote-code \
            --mem-fraction-static 0.8 \
            --max-running-requests 16 \
            --disable-prefill-cuda-graph \
            --disable-decode-cuda-graph \
            --page-size 1 \
            --skip-server-warmup 
    fi
done
