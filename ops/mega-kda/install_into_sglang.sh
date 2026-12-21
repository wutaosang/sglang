#!/usr/bin/env bash
# Drop-in installer for CCE MegaKDA v6.6-RC13-S4D (d8a736e) — 0 ABI change vs v6.6-RC2..RC11 (KDA-TP 5x3 Generalization: Dedicated 32-TU n12_tp_gen + M1 B128-S4 + M2a Inline BF16 Replay acc<=8 + M2b-1 B64-S8 G=2x32 CubeH0 + M2b-2 B128-S8 G=2x64 CubeH0 + Inherits RC5..RC11 Pure Tier-1 Stack + ReplaySSM + Scheme B)
# into an existing SGLang / sgl_kernel_npu environment (CANN 9.2.0 & CANN 9.3.0, PyTorch 2.13).
# Coexists cleanly with libsgl_kernel_npu.so.
# Usage:
#   bash install_into_sglang.sh [--variant cann9.2+-torch2.13|auto] [--python python3]
#   bash install_into_sglang.sh [--cann auto|9.2+-torch2.13|9.3.0|9.2.0] [--python python3]
#   bash install_into_sglang.sh --uninstall [--python python3]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANT_SEL="auto"
PYTHON_BIN="${PYTHON_BIN:-python3}"
UNINSTALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant|--cann) VARIANT_SEL="${2:?missing value for $1}"; shift 2 ;;
        --python) PYTHON_BIN="${2:?missing value for --python}"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

SGL_PKG_DIR="$("${PYTHON_BIN}" - <<'PY'
import os
try:
    import sgl_kernel_npu
    print(os.path.dirname(os.path.abspath(sgl_kernel_npu.__file__)))
except ImportError:
    print("")
PY
)"

if [[ -z "${SGL_PKG_DIR}" ]]; then
    echo "[ERROR] sgl_kernel_npu is not installed in ${PYTHON_BIN}." >&2
    echo "        For containers without sgl_kernel_npu, use standalone <cann>/mega_kda_cce.py + libmega_kda_cce.so directly." >&2
    exit 1
fi

LIB_DST="${SGL_PKG_DIR}/lib/libmega_kda_cce.so"
KDA_DIR="${SGL_PKG_DIR}/operators/attention/kda"
PY_DST="${KDA_DIR}/mega_recurrent_kda.py"
PY_BAK="${PY_DST}.bak.pre_mega_kda_v1"
INIT_DST="${KDA_DIR}/__init__.py"
INIT_BAK="${INIT_DST}.bak.pre_mega_kda_v1"

if [[ "${UNINSTALL}" -eq 1 ]]; then
    if [[ -f "${INIT_BAK}" ]]; then
        mv -f "${INIT_BAK}" "${INIT_DST}"
        echo "[RESTORED] ${INIT_DST} from ${INIT_BAK}"
    fi
    if [[ -f "${PY_BAK}" ]]; then
        mv -f "${PY_BAK}" "${PY_DST}"
        echo "[RESTORED] ${PY_DST} from ${PY_BAK}"
    elif [[ -f "${PY_DST}" ]]; then
        rm -f "${PY_DST}"
        echo "[REMOVED] ${PY_DST}"
    fi
    if [[ -f "${LIB_DST}" ]]; then
        rm -f "${LIB_DST}"
        echo "[REMOVED] ${LIB_DST}"
    fi
    echo "[DONE] Uninstalled CCE MegaKDA drop-in."
    exit 0
fi

TORCH_MINOR="$("${PYTHON_BIN}" -c 'import torch; p=torch.__version__.split("."); print(f"{p[0]}.{p[1]}")')"
CANN_CAND="${ASCEND_HOME_PATH:-}"
if [[ -z "${CANN_CAND}" ]]; then
    if [[ -e /usr/local/Ascend/cann ]]; then
        CANN_CAND="/usr/local/Ascend/cann"
    elif [[ -e /usr/local/Ascend/ascend-toolkit/latest ]]; then
        CANN_CAND="/usr/local/Ascend/ascend-toolkit/latest"
    fi
fi
CANN_REAL="$(readlink -f "${CANN_CAND}" 2>/dev/null || true)"

case "${VARIANT_SEL}" in
    auto|cann9.2+-torch2.13|9.2+-torch2.13|9.3.0|cann9.3.0|9.2.0|cann9.2.0)
        RESOLVED_DIR="cann9.2+-torch2.13"
        if [[ "${TORCH_MINOR}" != "2.13" ]]; then
            echo "[WARN] Detected PyTorch ${TORCH_MINOR}; prebuilt binary targets PyTorch 2.13 (for other PyTorch versions, run: bash build_from_source.sh)." >&2
        fi
        echo "[SELECT] CANN_REAL=${CANN_REAL:-unknown}, torch=${TORCH_MINOR} -> ${RESOLVED_DIR} (cross-CANN 9.2+/9.3 single package)"
        ;;
    *)
        RESOLVED_DIR="${VARIANT_SEL}"
        ;;
esac

SRC_SUB="${SCRIPT_DIR}/${RESOLVED_DIR}"
if [[ ! -f "${SRC_SUB}/libmega_kda_cce.so" ]]; then
    echo "[ERROR] Missing ${SRC_SUB}/libmega_kda_cce.so (bundled: cann9.2+-torch2.13; for custom PyTorch versions run bash build_from_source.sh)." >&2
    exit 1
fi

# Verify binary compatibility BEFORE touching installed package files
"${PYTHON_BIN}" - "${SRC_SUB}/libmega_kda_cce.so" <<'PY'
import sys, torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
so = sys.argv[1]
torch.ops.load_library(so)
assert hasattr(torch.ops.cce, "mega_recurrent_kda"), "torch.ops.cce.mega_recurrent_kda missing after load_library!"
assert hasattr(torch.ops.cce, "commit_kda_replayssm"), "torch.ops.cce.commit_kda_replayssm missing after load_library!"
assert hasattr(torch.ops.cce, "kda_tp_alloc_sym"), "torch.ops.cce.kda_tp_alloc_sym missing after load_library!"
assert hasattr(torch.ops.cce, "kda_tp_get_effective_cores"), "torch.ops.cce.kda_tp_get_effective_cores missing after load_library!"
assert hasattr(torch.ops.cce, "kda_tp_query_dispatch_signature"), "torch.ops.cce.kda_tp_query_dispatch_signature missing after load_library!"
print(f"[ABI CHECK OK] Loaded {so} cleanly with torch {torch.__version__} (mega_recurrent_kda + commit_kda_replayssm + kda_tp_*)")
PY

mkdir -p "$(dirname "${LIB_DST}")" "${KDA_DIR}"
if [[ -f "${PY_DST}" && ! -f "${PY_BAK}" ]]; then
    cp -a "${PY_DST}" "${PY_BAK}"
    echo "[BACKUP] Saved original ${PY_DST} -> ${PY_BAK}"
fi
if [[ -f "${INIT_DST}" && ! -f "${INIT_BAK}" ]]; then
    cp -a "${INIT_DST}" "${INIT_BAK}"
    echo "[BACKUP] Saved original ${INIT_DST} -> ${INIT_BAK}"
fi

install -m 755 "${SRC_SUB}/libmega_kda_cce.so" "${LIB_DST}"
install -m 644 "${SRC_SUB}/mega_recurrent_kda.py" "${PY_DST}"

# Export mega_recurrent_kda, mega_kda_tp, KdaTpCommContext, create_kda_tp_comm & commit_kda_replayssm
"${PYTHON_BIN}" - "${INIT_DST}" <<'PY'
import ast, pathlib, re, sys

p = pathlib.Path(sys.argv[1])
text = p.read_text() if p.is_file() else ""
syms = (
    "mega_recurrent_kda",
    "mega_kda_tp",
    "KdaTpCommContext",
    "create_kda_tp_comm",
    "commit_kda_replayssm",
)
import_line = "from .mega_recurrent_kda import KdaTpCommContext, commit_kda_replayssm, create_kda_tp_comm, mega_kda_tp, mega_recurrent_kda"
if import_line not in text:
    if text and not text.endswith("\n"):
        text += "\n"
    text += import_line + "\n"
for sym in syms:
    if "__all__" in text and f'"{sym}"' not in text and f"'{sym}'" not in text:
        def _insert_sym(m, s=sym):
            inner = m.group(2).rstrip()
            if not inner.strip():
                return f'{m.group(1)}"{s}"{m.group(3)}'
            sep = " " if inner.endswith(",") else ", "
            return f'{m.group(1)}{inner}{sep}"{s}"{m.group(3)}'
        text = re.sub(r"(__all__\s*=\s*\[)([^\]]*)(\])", _insert_sym, text, count=1)
if "__all__" not in text:
    text += '__all__ = ["mega_recurrent_kda", "mega_kda_tp", "KdaTpCommContext", "create_kda_tp_comm", "commit_kda_replayssm"]\n'
ast.parse(text)  # Self-validate generated Python syntax before writing!
p.write_text(text)
PY

echo "[INSTALLED]"
echo "  SO   : ${LIB_DST}"
echo "  PY   : ${PY_DST}"
echo "  INIT : ${INIT_DST}"
echo ""
echo "Usage in SGLang:"
echo "  from sgl_kernel_npu.operators.attention.kda import create_kda_tp_comm, mega_kda_tp, mega_recurrent_kda"
echo "  comm = create_kda_tp_comm(rank=rank, world_size=8, max_local_tokens=32*6, hidden_size=7168)"
echo "  out = mega_kda_tp(..., out=local_out_buf, comm=comm)  # Canonical Final-State KDA-TP API (Rank-Ordered Zero-Pack)"
