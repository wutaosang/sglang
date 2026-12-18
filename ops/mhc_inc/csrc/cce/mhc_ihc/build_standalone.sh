#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}"
if [[ ! -d "${ASCEND_HOME}" ]]; then
    ASCEND_HOME="$(ls -d /usr/local/Ascend/cann* 2>/dev/null | head -n 1 || true)"
fi
BISHENG="${ASCEND_HOME}/bin/bisheng"

if [[ ! -x "${BISHENG}" ]]; then
    echo "ERROR: bisheng not found at ${BISHENG}" >&2
    exit 1
fi

TORCH_INCS="$(python3 -c "import torch, torch_npu, os; ti = os.path.join(os.path.dirname(torch.__file__), 'include'); tni = os.path.join(os.path.dirname(torch_npu.__file__), 'include'); print(f'-I{ti} -I{ti}/torch/csrc/api/include -I{tni}')")"
TORCH_LIBS="$(python3 -c "import torch, torch_npu, os; tl = os.path.join(os.path.dirname(torch.__file__), 'lib'); tnl = os.path.join(os.path.dirname(torch_npu.__file__), 'lib'); print(f'-L{tl} -L{tnl} -Wl,-rpath,{tl}:{tnl}')")"
CXX11_ABI="$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")"

EXTRA_CCE_FLAGS="${EXTRA_CCE_FLAGS:---cce-disable-vf-stack-reserved-ubuf}"

echo "[1/3] Compiling CCE device+host kernel with bisheng (dav-3510) ..."
"${BISHENG}" -std=c++17 --npu-arch=dav-3510 -O2 -Werror -fPIC -c \
    ${EXTRA_CCE_FLAGS} \
    -I"${ASCEND_HOME}/include" \
    -I"${SCRIPT_DIR}" \
    "${SCRIPT_DIR}/op_kernel/mhc_post_ihc_pre.cce" \
    -o "${BUILD_DIR}/mhc_post_ihc_pre.o"

echo "[2/3] Compiling PyTorch/TorchNPU adapter ..."
g++ -std=c++17 -O2 -fPIC -c \
    -DMHC_IHC_STANDALONE_BUILD \
    -D_GLIBCXX_USE_CXX11_ABI="${CXX11_ABI}" \
    -I"${ASCEND_HOME}/include" \
    -I"${SCRIPT_DIR}" \
    ${TORCH_INCS} \
    "${SCRIPT_DIR}/torch_adapter.cpp" \
    -o "${BUILD_DIR}/torch_adapter.o"

echo "[3/3] Linking shared library ..."
"${BISHENG}" -shared -fPIC \
    "${BUILD_DIR}/mhc_post_ihc_pre.o" \
    "${BUILD_DIR}/torch_adapter.o" \
    ${TORCH_LIBS} \
    -L"${ASCEND_HOME}/lib64" \
    -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendcl -lruntime \
    -o "${BUILD_DIR}/libmhc_ihc_cce.so"

echo "✅ Built ${BUILD_DIR}/libmhc_ihc_cce.so"
