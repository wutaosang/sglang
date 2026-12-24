#!/usr/bin/env bash
set -euo pipefail
NODE=${1:?Usage: bash launch_node.sh 212|209|216|217 [on|off]}
PCP=${2:-on}
case "$PCP" in on|off) ;; *) echo "PCP must be on or off" >&2; exit 2;; esac
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TASK=${K31_TASK:-/home/w00948925/k31_pd_scheduled_20261120_0600}
CONTAINER=${CONTAINER:-qyb-1117}
case "$NODE" in
  212) ROLE=prefill; NODE_RANK=0; DIST_ADDR=192.168.25.212:23260;;
  209) ROLE=prefill; NODE_RANK=1; DIST_ADDR=192.168.25.212:23260;;
  216) ROLE=decode; NODE_RANK=0; DIST_ADDR=192.168.25.216:23261;;
  217) ROLE=decode; NODE_RANK=1; DIST_ADDR=192.168.25.216:23261;;
  *) echo "Unknown node $NODE" >&2; exit 2;;
esac
CP_SIZE=1
if [ "$ROLE" = prefill ]; then
  BUFFER=2048; LL_CAPACITY=0
  if [ "$PCP" = on ]; then CP_SIZE=8; fi
else
  BUFFER=256; LL_CAPACITY=16
fi
LOG_DIR="$TASK/manual_four_node/$PCP"
mkdir -p "$LOG_DIR"
args=(docker exec -d -w "$TASK"
  -e K31_TASK="$TASK" -e ROLE="$ROLE" -e NODE_RANK="$NODE_RANK"
  -e NNODES=2 -e NODE_HOST="192.168.25.$NODE" -e DIST_ADDR="$DIST_ADDR"
  -e TP_SIZE=8 -e PP_SIZE=4 -e CP_SIZE="$CP_SIZE"
  -e MODEL_PATH="$TASK/model93" -e KV_TOKENS=262400 -e MEM_FRACTION=0.97
  -e SGLANG_PP_LAYER_PARTITION=24,23,23,23
  -e DEEPEP_HCCL_BUFFSIZE="$BUFFER"
  -e SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="$LL_CAPACITY"
  -e HCCL_HOST_SOCKET_PORT_RANGE=auto
  "$CONTAINER" bash -lc)
printf -v command 'exec bash %q > %q 2>&1' "$SCRIPT_DIR/start.sh" "$LOG_DIR/${NODE}_${ROLE}.log"
"${args[@]}" "$command"
echo "$NODE $ROLE rank=$NODE_RANK PCP=$PCP log=$LOG_DIR/${NODE}_${ROLE}.log"
