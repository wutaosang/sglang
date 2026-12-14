MODEL_PATH=/mnt/zai/GLM_5_MXFP4
sgl-router \
    --model-id ${MODEL_PATH} \
    --no-tokenizer \
    --worker-urls http://172.27.9.101:8000 http://172.27.2.101:8000 \
    --host 0.0.0.0 \
    --port 8001 \
    --policy round_robin

curl --location 'http://127.0.0.1:8001/generate' --header 'Content-Type: application/json' --data '{
    "text": "The capital of France is",
    "sampling_params": {
        "temperature": 0,
        "max_new_tokens": 64
    }
}'