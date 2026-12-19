export PYTHONPATH=/mnt/share/t00882532/Code1209/sglang/python:$PYTHONPATH

python3 -m sglang.benchmark.serving \
    --backend sglang \
    --host 0.0.0.0 \
    --port 8000 \
    --model /mnt/share/t00882532/weight/glmx-w4a8 \
    --dataset-name generated-shared-prefix \
    --gsp-num-groups 1 \
    --gsp-prompts-per-group 64 \
    --gsp-system-prompt-len 131072 \
    --gsp-question-len 1 \
    --gsp-output-len 3500 \
    --cache-report \
    --warmup-requests 0 \
    --extra-request-body '{"sampling_params":{"temperature":0,"max_new_tokens":3500,"ignore_eos":true,"regex":"[0-9a-zA-Z]+"}}'