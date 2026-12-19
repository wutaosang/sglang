#!/usr/bin/env bash
# Build and run standalone Interface 3 (glm_csa_q_prolog) verification & benchmark on Ascend 950DT.
# NOTE: Execute on the Ascend 950DT host/container once notified the machine is free.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
ASCEND_SET_ENV="${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
DEVICE_ID="${DEVICE_ID:-0}"

if [[ -f "${ASCEND_SET_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${ASCEND_SET_ENV}"
fi

mkdir -p "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
    -DBUILD_TORCH_SO=OFF
cmake --build "${BUILD_DIR}" -j"$(nproc)" --target glm_csa_q_prolog

echo "=== Running standalone glm_csa_q_prolog verification & benchmark (device=${DEVICE_ID}) ==="
"${BUILD_DIR}/glm_csa_q_prolog" --device "${DEVICE_ID}" "$@"
