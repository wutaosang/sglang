#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TASK=${K31_TASK:-/home/w00948925/k31_pd_scheduled_20261120_0600}
NAME=k31-four-node-manual-router
IMAGE=${ROUTER_IMAGE:-sha256:c5cf2deb674cd1c8aba10a70d8dcb3e413d3739f6a54808c568e11d711d2e263}
for url in http://192.168.25.212:30520/ready http://192.168.25.216:30521/ready; do
  ready=0
  for ((i=0;i<360;i++)); do
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then ready=1; break; fi
    sleep 5
  done
  if [ "$ready" -ne 1 ]; then echo "Timed out waiting for $url" >&2; exit 1; fi
done
mkdir -p "$TASK/manual_four_node"
printf -v command 'exec bash %q > %q 2>&1' "$SCRIPT_DIR/route.sh" "$TASK/manual_four_node/router.log"
docker run -d --name "$NAME" --label "codex.task=$SCRIPT_DIR" --network host   -v /home:/home -e K31_TASK="$TASK" --entrypoint bash "$IMAGE" -lc "$command"
echo "Router endpoint http://192.168.25.212:6718"
