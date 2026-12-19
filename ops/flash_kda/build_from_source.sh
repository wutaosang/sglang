#!/usr/bin/env bash
# Rebuild standalone libflash_kda_cce.so from the bundled v19.5 source/csrc/cce/flash_kda
# inside any Ascend 950 CANN 9.2.0 / 9.3.0 + PyTorch / torch_npu environment.
#
# Usage:
#   bash build_from_source.sh [--out-dir ./custom_build] [--jobs 19] [--python python3]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/source/csrc/cce/flash_kda"
OUT_DIR="${SCRIPT_DIR}/custom_build"
JOBS="${JOBS:-19}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="${2:?missing value for --out-dir}"; shift 2 ;;
        --jobs|-j) JOBS="${2:?missing value for --jobs}"; shift 2 ;;
        --python) PYTHON_BIN="${2:?missing value for --python}"; shift 2 ;;
        -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"
[[ -x "${CANN_ROOT}/bin/bisheng" ]] || CANN_ROOT="$(readlink -f /usr/local/Ascend/cann)"
BISHENG="${CANN_ROOT}/bin/bisheng"
CANN_ARCH_DIR="${CANN_ROOT}/aarch64-linux"
[[ -d "${CANN_ARCH_DIR}" ]] || CANN_ARCH_DIR="${CANN_ROOT}"

BUILD_DIR="${OUT_DIR}/.obj"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/cce" "${OUT_DIR}"

PY_ENV_FILE="${BUILD_DIR}/py_env.sh"
"${PYTHON_BIN}" - "${PY_ENV_FILE}" <<'PY'
import os, sys, sysconfig, torch, torch_npu
with open(sys.argv[1], "w") as f:
    f.write(f"TORCH_ROOT={os.path.dirname(torch.__file__)!r}\n")
    f.write(f"TORCH_NPU_ROOT={os.path.dirname(torch_npu.__file__)!r}\n")
    f.write(f"PY_INC={sysconfig.get_path('include')!r}\n")
    f.write(f"CXX11_ABI={1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0}\n")
PY
# shellcheck disable=SC1090
source "${PY_ENV_FILE}"

VARIANTS=(
    "in0_out0_bf16_fixed:0:0:0:0:0"
    "in0_out0_bf16_varlen:0:0:0:1:0"
    "in0_out1_bf16_fixed:0:1:0:0:0"
    "in0_out1_bf16_varlen:0:1:0:1:0"
    "in0_out1_fp32_fixed:0:1:1:0:0"
    "in0_out1_fp32_varlen:0:1:1:1:0"
    "in1_out0_bf16_fixed:1:0:0:0:0"
    "in1_out0_bf16_varlen:1:0:0:1:0"
    "in1_out0_fp32_fixed:1:0:1:0:0"
    "in1_out0_fp32_varlen:1:0:1:1:0"
    "in1_out1_bf16_fixed:1:1:0:0:0"
    "in1_out1_bf16_varlen:1:1:0:1:0"
    "in1_out1_fp32_fixed:1:1:1:0:0"
    "in1_out1_fp32_varlen:1:1:1:1:0"
    "in1_out1_bf16_fixed_h:1:1:0:0:1"
    "in1_out1_bf16_varlen_h:1:1:0:1:1"
    "in1_out1_fp32_fixed_h:1:1:1:0:1"
    "in1_out1_fp32_varlen_h:1:1:1:1:1"
)

ASC_INC_FLAGS=()
[[ -d "${CANN_ARCH_DIR}/asc/include" ]] && ASC_INC_FLAGS+=(-isystem "${CANN_ARCH_DIR}/asc/include")
[[ -d "${CANN_ARCH_DIR}/asc/impl" ]] && ASC_INC_FLAGS+=(-isystem "${CANN_ARCH_DIR}/asc/impl")

echo "[1/3] Compiling 19 CCE units (18 Fused/Split + 1 standalone Recurrent) with ${BISHENG} (jobs=${JOBS})..."
pids=()
for entry in "${VARIANTS[@]}"; do
    IFS=":" read -r vname hin hout sfp32 ivar outh <<< "${entry}"
    obj="${BUILD_DIR}/cce/cce_flash_kda-${vname}.o"
    (
        "${BISHENG}" \
            -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
            "-I${CANN_ARCH_DIR}/include" \
            "${ASC_INC_FLAGS[@]}" \
            -DFLASH_KDA_IS_BUILD_ON_ASCEND=1 \
            "-DCCE_KDA_HAS_STATE_IN=${hin}" \
            "-DCCE_KDA_HAS_STATE_OUT=${hout}" \
            "-DCCE_KDA_STATE_FP32=${sfp32}" \
            "-DCCE_KDA_IS_VARLEN=${ivar}" \
            "-DCCE_KDA_OUTPUT_H=${outh}" \
            "-DCCE_KDA_LAUNCHER_NAME=cce_launch_flash_kda_${vname}" \
            -mllvm -enable-hiipu-vf-loop-unroll \
            -mllvm -cce-aicore-dcpreload-args=false \
            -x asc \
            "${SRC_DIR}/op_kernel/flash_kda_fwd.cce" \
            -o "${obj}"
    ) &
    pids+=($!)
    while (( $(jobs -pr | wc -l) >= JOBS )); do
        sleep 0.2
    done
done

# 19th standalone unit: T<=4 Recurrent fast path (Fixed & Varlen)
(
    "${BISHENG}" \
        -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
        "-I${CANN_ARCH_DIR}/include" \
        "${ASC_INC_FLAGS[@]}" \
        -DFLASH_KDA_IS_BUILD_ON_ASCEND=1 \
        -mllvm -enable-hiipu-vf-loop-unroll \
        -mllvm -cce-aicore-dcpreload-args=false \
        -x asc \
        "${SRC_DIR}/op_kernel/flash_kda_recurrent.cce" \
        -o "${BUILD_DIR}/cce/cce_flash_kda-recurrent.o"
) &
pids+=($!)

for pid in "${pids[@]}"; do wait "${pid}"; done

echo "[2/3] Compiling host dispatcher & torch adapter..."
CXX="${CXX:-g++}"
"${CXX}" -std=c++17 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
    "-D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}" \
    "-I${SRC_DIR}" "-I${CANN_ARCH_DIR}/include" \
    -c "${SRC_DIR}/op_host/flash_kda_dispatch.cpp" \
    -o "${BUILD_DIR}/flash_kda_dispatch.o"

"${CXX}" -std=c++17 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
    -DSGL_CPP_CCE_FLASH_KDA=1 "-D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}" \
    "-I${SRC_DIR}" "-I${TORCH_ROOT}/include" "-I${TORCH_ROOT}/include/torch/csrc/api/include" \
    "-I${TORCH_NPU_ROOT}/include" "-I${CANN_ARCH_DIR}/include" "-I${PY_INC}" \
    -c "${SRC_DIR}/torch_adapter.cpp" \
    -o "${BUILD_DIR}/torch_adapter.o"

ar rcs "${BUILD_DIR}/libsgl_cce_flash_kda.a" "${BUILD_DIR}/flash_kda_dispatch.o" "${BUILD_DIR}/cce/"*.o

ASCENDC_RT_A=""
for cand in "${CANN_ROOT}/lib64/libascendc_runtime.a" "${CANN_ARCH_DIR}/lib64/libascendc_runtime.a"; do
    [[ -f "${cand}" ]] && { ASCENDC_RT_A="${cand}"; break; }
done

echo "[3/3] Linking ${OUT_DIR}/libflash_kda_cce.so..."
LINK_ARGS=(
    -shared -Wl,-soname,libflash_kda_cce.so
    "${BUILD_DIR}/torch_adapter.o"
    "${BUILD_DIR}/libsgl_cce_flash_kda.a"
)
[[ -n "${ASCENDC_RT_A}" ]] && LINK_ARGS+=("${ASCENDC_RT_A}")
LINK_ARGS+=(
    "-L${TORCH_ROOT}/lib" "-L${TORCH_NPU_ROOT}/lib"
    "-L${CANN_ARCH_DIR}/lib64" "-L${CANN_ROOT}/lib64"
    -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendcl -lruntime -ldl
    -o "${OUT_DIR}/libflash_kda_cce.so"
)
"${CXX}" "${LINK_ARGS[@]}"

cp "${SCRIPT_DIR}/cann9.3.0/chunk_kda_fwd.py" "${OUT_DIR}/chunk_kda_fwd.py" 2>/dev/null || true
cp "${SCRIPT_DIR}/cann9.3.0/flash_kda_cce.py" "${OUT_DIR}/flash_kda_cce.py" 2>/dev/null || true
rm -rf "${BUILD_DIR}"
echo "[DONE] Built ${OUT_DIR}/libflash_kda_cce.so"
