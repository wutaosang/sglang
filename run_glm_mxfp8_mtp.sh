export PYTHONPATH=/mnt/share/l01000686/glm/sglang_glm55/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/h00990513/models/g123_w4a8_experts_ceilx

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --quantization modelslim \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --nnodes 1 \
    --chunked-prefill-size -1 \
    --trust-remote-code \
    --disable-multimodal \
    --mem-fraction-static 0.8 \
	--disable-prefill-cuda-graph \
    --disable-decode-cuda-graph \
    --host 0.0.0.0 \
    --port 8000 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 4 --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 