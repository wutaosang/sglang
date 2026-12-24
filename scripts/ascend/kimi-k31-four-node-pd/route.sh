#!/usr/bin/env bash
set -e
R=${K31_TASK:?}
export PYTHONPATH="$R/sglang/python:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
exec python3 -m sglang_router.launch_router --pd-disaggregation --policy round_robin \
 --prefill http://192.168.25.212:30520 9058 --decode http://192.168.25.216:30521 \
 --host 0.0.0.0 --port 6718 --prometheus-port 26718 --health-check-endpoint /ready --health-check-timeout-secs 120 \
 --worker-startup-timeout-secs 1800 --health-check-interval-secs 86400 --disable-retries
