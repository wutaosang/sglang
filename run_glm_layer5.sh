export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/z00890001/g123

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --nnodes 1 \
    --chunked-prefill-size -1 \
    --trust-remote-code \
    --mem-fraction-static 0.4 \
	--disable-prefill-cuda-graph \
    --disable-decode-cuda-graph \
    --host 0.0.0.0 \
    --port 8000