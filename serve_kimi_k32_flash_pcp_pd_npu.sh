#!/bin/bash

set -o pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

MODEL_PATH="${MODEL_PATH:-/mnt/share/weight/s00991162/Kimi-K3.2-Flash}"
CODEPATH="${CODEPATH:-/mnt/share/w00948925}"
TP_SIZE="${TP_SIZE:-4}"
SERVE_MODE="${SERVE_MODE:-pcp}"
PREFILL_NPU_DEVICES="${PREFILL_NPU_DEVICES:-0,1,2,3}"
DECODE_NPU_DEVICES="${DECODE_NPU_DEVICES:-4,5,6,7}"
PREFILL_PORT="${PREFILL_PORT:-30101}"
DECODE_PORT="${DECODE_PORT:-30102}"
PD_BOOTSTRAP_PORT="${PD_BOOTSTRAP_PORT:-30103}"
SERVE_PORT="${SERVE_PORT:-}"
export ASCEND_MF_STORE_URL="${ASCEND_MF_STORE_URL:-tcp://127.0.0.1:30106}"

# 在宿主机上运行时，把同一个脚本交给容器执行。
if [[ -n "${PD_CONTAINER:-}" ]] || { [[ "$SERVE_MODE" == pd ]] && ! command -v sglang >/dev/null; }; then
    container="${PD_CONTAINER:-kimi-k32-pd-check}"
    docker_args=(-i -e "SERVE_MODE=$SERVE_MODE" -e PD_CONTAINER=)
    [[ -t 0 && -t 1 ]] && docker_args+=(-t)
    for var in CODEPATH MODEL_PATH TP_SIZE LOG_DIR SERVE_HOST SERVE_PORT NPU_VISIBLE_DEVICES \
        PREFILL_NPU_DEVICES DECODE_NPU_DEVICES PREFILL_PORT DECODE_PORT \
        PD_BOOTSTRAP_PORT ASCEND_MF_STORE_URL ENABLE_PCP_LAYER_SPLIT PD_STARTUP_TIMEOUT; do
        [[ -v "$var" ]] && docker_args+=(-e "$var=${!var}")
    done
    docker start "$container" >/dev/null || exit 1
    container_script="$SCRIPT_DIR/serve_kimi_k32_flash_pcp_pd_npu.sh"
    if ! docker exec "$container" test -r "$container_script"; then
        container_script="$CODEPATH/sglang/serve_kimi_k32_flash_pcp_pd_npu.sh"
    fi
    exec docker exec "${docker_args[@]}" "$container" bash -lc 'exec bash "$@"' _ \
        "$container_script" "$@"
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
source /usr/local/Ascend/nnal/atb/set_env.sh || exit 1

export PYTHONUNBUFFERED=1
export PYTHONPATH="$CODEPATH/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_USE_FIA=1 SGLANG_NPU_USE_FIAS_V2_BSND=1
export SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM=0
export SGLANG_SET_CPU_AFFINITY=1 SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE=1
export SGLANG_KIMI_K32_FLASH_MOBA_SPARSE="${SGLANG_KIMI_K32_FLASH_MOBA_SPARSE:-auto}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.cache/sglang/triton}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export STREAMS_PER_DEVICE=32 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=200
unset ASCEND_CUSTOM_OPP_PATH SGLANG_NPU_FUSED_MOE_MODE ENABLE_PROFILING ASCEND_LAUNCH_BLOCKING

# 两端共用一份模型和 worker 参数。
worker_args=(
    --model-path "$MODEL_PATH" --tokenizer-path "$MODEL_PATH" --trust-remote-code
    --model-loader-extra-config '{"enable_multithread_load": true}'
    --device npu --attention-backend ascend --quantization compressed-tensors
    --dtype bfloat16 --kv-cache-dtype bf16 --mamba-ssm-dtype bfloat16 --page-size 128
    --tp-size "$TP_SIZE" --mem-fraction-static 0.75
    --context-length 4096 --max-total-tokens 8192 --chunked-prefill-size 1024
    --max-mamba-cache-size 24 --max-running-requests 4
    --disable-decode-cuda-graph --disable-prefill-cuda-graph
    --reasoning-parser kimi_k3 --watchdog-timeout 9000
)
prefill_args=(--disaggregation-mode prefill --disaggregation-transfer-backend ascend
    --disaggregation-bootstrap-port "$PD_BOOTSTRAP_PORT")
decode_args=(--disaggregation-mode decode --disaggregation-transfer-backend ascend)

# 单独调试 PCP、Prefill 或 Decode。
if [[ "$SERVE_MODE" != pd ]]; then
    case "$SERVE_MODE" in
        pcp)
            mode_args=(--enable-prefill-cp --attn-cp-size "$TP_SIZE" --cp-strategy interleave)
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            SERVE_PORT="${SERVE_PORT:-30000}"
            ;;
        prefill|decode)
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
            if [[ "$SERVE_MODE" == prefill ]]; then
                mode_args=("${prefill_args[@]}")
                SERVE_PORT="${SERVE_PORT:-$PREFILL_PORT}"
            else
                mode_args=("${decode_args[@]}")
                SERVE_PORT="${SERVE_PORT:-$DECODE_PORT}"
            fi
            ;;
        *) echo "SERVE_MODE must be pd, pcp, prefill or decode." >&2; exit 2 ;;
    esac
    LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
    mkdir -p "$LOG_DIR" || exit 1
    unset ASCEND_RT_VISIBLE_DEVICES
    [[ -n "${NPU_VISIBLE_DEVICES:-}" ]] && export ASCEND_RT_VISIBLE_DEVICES="$NPU_VISIBLE_DEVICES"
    sglang serve "${worker_args[@]}" "${mode_args[@]}" \
        --host "${SERVE_HOST:-0.0.0.0}" --port "$SERVE_PORT" "$@" \
        2>&1 | tee "$LOG_DIR/serve_${SERVE_MODE}_$(date +%F_%H-%M-%S).log"
    exit "${PIPESTATUS[0]}"
fi

# 启动 Prefill 和 Decode，再启动共用的 OpenAI 入口。
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
MODEL_NAME="$(basename -- "$MODEL_PATH")"
SERVE_HOST="${SERVE_HOST:-127.0.0.1}"
SERVE_PORT="${SERVE_PORT:-30000}"

for tool in sglang sgl-router curl setsid; do
    command -v "$tool" >/dev/null || { echo "Missing $tool in the container." >&2; exit 1; }
done
IFS=, read -r -a p_cards <<< "$PREFILL_NPU_DEVICES"
IFS=, read -r -a d_cards <<< "$DECODE_NPU_DEVICES"
cards=$(printf '%s\n' "${p_cards[@]}" "${d_cards[@]}" | sort -u | wc -l)
if (( ${#p_cards[@]} != TP_SIZE || ${#d_cards[@]} != TP_SIZE || cards != 2 * TP_SIZE )); then
    echo "Prefill and Decode each need TP_SIZE distinct cards." >&2
    exit 2
fi

ports=("$PREFILL_PORT" "$DECODE_PORT" "$PD_BOOTSTRAP_PORT" "$SERVE_PORT")
[[ "$ASCEND_MF_STORE_URL" == tcp://127.0.0.1:* ]] && ports+=("${ASCEND_MF_STORE_URL##*:}")
if (( $(printf '%s\n' "${ports[@]}" | sort -u | wc -l) != ${#ports[@]} )); then
    echo "PD ports must be distinct." >&2
    exit 2
fi
for port in "${ports[@]}"; do
    if [[ -n "$(ss -Hltn "sport = :$port" 2>/dev/null)" ]]; then
        echo "Port $port is already listening." >&2
        exit 1
    fi
done

PD_LOG_ROOT="/mnt/share/w00948925/KimiK3.2"
if [[ -w "$PD_LOG_ROOT" ]]; then
    LOG_DIR="${LOG_DIR:-$PD_LOG_ROOT/kimi-k32-pd}"
else
    LOG_DIR="${LOG_DIR:-/tmp/kimi-k32-pd}"
fi
mkdir -p "$LOG_DIR" || exit 1
LOG_DIR="$(mktemp -d "$LOG_DIR/run.XXXXXX")" || exit 1
if [[ "${ENABLE_PCP_LAYER_SPLIT:-0}" == 1 ]]; then
    prefill_args+=(--enable-prefill-cp --attn-cp-size "$TP_SIZE" --cp-strategy interleave --enable-dsa-cache-layer-split)
fi

pids=()
stop_pd() {
    local pid
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    wait
}
trap stop_pd EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_ready() {
    local url="$1" deadline=$((SECONDS + ${PD_STARTUP_TIMEOUT:-600})) pid
    while (( SECONDS < deadline )); do
        for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null || return 1; done
        curl --noproxy '*' -fs --max-time 2 "$url" >/dev/null && return 0
        sleep 2
    done
    return 1
}

setsid env ASCEND_RT_VISIBLE_DEVICES="$PREFILL_NPU_DEVICES" \
    sglang serve "${worker_args[@]}" "${prefill_args[@]}" --sampling-backend pytorch \
    --host 127.0.0.1 --port "$PREFILL_PORT" --served-model-name "$MODEL_NAME" "$@" >"$LOG_DIR/prefill.log" 2>&1 &
pids+=("$!")
setsid env ASCEND_RT_VISIBLE_DEVICES="$DECODE_NPU_DEVICES" \
    sglang serve "${worker_args[@]}" "${decode_args[@]}" --sampling-backend pytorch \
    --host 127.0.0.1 --port "$DECODE_PORT" --served-model-name "$MODEL_NAME" "$@" >"$LOG_DIR/decode.log" 2>&1 &
pids+=("$!")

echo "PD logs: $LOG_DIR"
PREFILL_URL="http://127.0.0.1:$PREFILL_PORT"
DECODE_URL="http://127.0.0.1:$DECODE_PORT"
if ! wait_ready "$PREFILL_URL/health" || ! wait_ready "$DECODE_URL/health"; then
    echo "Prefill or Decode startup failed. See $LOG_DIR." >&2
    exit 1
fi

setsid sgl-router --model-id "$MODEL_NAME" --no-tokenizer --worker-urls "$PREFILL_URL" "$DECODE_URL" \
    --host "$SERVE_HOST" --port "$SERVE_PORT" --shutdown-drain-secs 0 >"$LOG_DIR/router.log" 2>&1 &
pids+=("$!")
ROUTER_HOST="$SERVE_HOST"
case "$ROUTER_HOST" in
    0.0.0.0) ROUTER_HOST=127.0.0.1 ;;
    ::) ROUTER_HOST='[::1]' ;;
    *:*) ROUTER_HOST="[$ROUTER_HOST]" ;;
esac
if ! wait_ready "http://$ROUTER_HOST:$SERVE_PORT/readiness"; then
    echo "Router startup failed. See $LOG_DIR/router.log." >&2
    exit 1
fi
echo "PD ready at http://$ROUTER_HOST:$SERVE_PORT/v1 (model: $MODEL_NAME)"
wait -n "${pids[@]}"
echo "A PD process exited. See $LOG_DIR." >&2
exit 1
