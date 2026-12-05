export PYTHONPATH=/mnt/share/z00890001/sglang/python:$PYTHONPATH
MODEL_PATH=/mnt/share/z00890001/g123_mxfp8

export SGLANG_ADMIN_API_KEY=123
# pip install --no-build-isolation --force-reinstall --no-deps /mnt/share/z00890001/codeagent/opentile/ascend_o_runtime-0.2.1
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=4096

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --chunked-prefill-size -1 \
    --trust-remote-code \
    --mem-fraction-static 0.80 \
    --cuda-graph-max-bs-decode 16 \
	--disable-prefill-cuda-graph \
    --quantization modelslim \
    --host 0.0.0.0 \
    --port 8000 \
    --skip-server-warmup
