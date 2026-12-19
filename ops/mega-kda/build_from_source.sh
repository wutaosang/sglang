#!/usr/bin/env bash
# Rebuild standalone libmega_kda_cce.so from the bundled sgl-kernel-npu source tree
# inside any Ascend 950 CANN 9.2.0 / 9.3.0 + PyTorch / torch_npu environment.
#
# Usage:
#   bash build_from_source.sh [--out-dir ./custom_build] [--jobs 2] [--python python3] [--env-tag custom]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/source/csrc/cce/mega_kda"
OUT_DIR="${SCRIPT_DIR}/custom_build"
JOBS="${JOBS:-4}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_TAG="${ENV_TAG:-custom}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src-dir) SRC_DIR="${2:?missing value for --src-dir}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:?missing value for --out-dir}"; shift 2 ;;
        --jobs|-j) JOBS="${2:?missing value for --jobs}"; shift 2 ;;
        --python) PYTHON_BIN="${2:?missing value for --python}"; shift 2 ;;
        --env-tag) ENV_TAG="${2:?missing value for --env-tag}"; shift 2 ;;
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
    f.write(f"PY_VER={sys.version.split()[0]!r}\n")
    f.write(f"TORCH_VER={torch.__version__!r}\n")
    f.write(f"TORCH_NPU_VER={torch_npu.__version__!r}\n")
PY
# shellcheck disable=SC1090
source "${PY_ENV_FILE}"

ASC_INC_FLAGS=()
[[ -d "${CANN_ARCH_DIR}/asc/include" ]] && ASC_INC_FLAGS+=(-isystem "${CANN_ARCH_DIR}/asc/include")
[[ -d "${CANN_ARCH_DIR}/asc/impl" ]] && ASC_INC_FLAGS+=(-isystem "${CANN_ARCH_DIR}/asc/impl")

echo "[1/4] Compiling 18 CCE variants (6 BF16 + 4 MXFP8 g1/cce + 4 MXFP8 dual_m + 2 MXFP8 m8v44_b16 + 2 MXFP8 n12_mg) with ${BISHENG} (jobs=${JOBS})..."
VARIANTS=(
    "ext0_nz:0:0:0:0:0" "ext1_nz:1:0:0:0:0" "ext0_nd:0:1:0:0:0" "ext1_nd:1:1:0:0:0" "lr_nz:2:0:0:0:0" "lr_nd:2:1:0:0:0"
    "mxfp8_ext1_nz:1:0:1:1:0" "mxfp8_ext1_nd:1:1:1:1:0" "mxfp8_lr_nz:2:0:1:1:0" "mxfp8_lr_nd:2:1:1:1:0"
    "mxfp8_ext1_nz_dm:1:0:1:2:0" "mxfp8_ext1_nd_dm:1:1:1:2:0" "mxfp8_lr_nz_dm:2:0:1:2:2" "mxfp8_lr_nd_dm:2:1:1:2:2"
    "mxfp8_lr_nz_b16:2:0:1:2:1" "mxfp8_lr_nd_b16:2:1:1:2:1" "mxfp8_lr_nz_n12:2:0:1:2:3" "mxfp8_lr_nd_n12:2:1:1:2:3"
)
pids=()
for entry in "${VARIANTS[@]}"; do
    IFS=":" read -r vname gate_mode weight_nd weight_mxfp8 tu_role dm_scope <<< "${entry}"
    obj="${BUILD_DIR}/cce/cce_mega_kda-${vname}.o"
    (
        "${BISHENG}" \
            -std=c++17 --npu-arch=dav-3510 -O2 -fPIC -c \
            "-I${SRC_DIR}/op_host" \
            "-I${SRC_DIR}/op_kernel" \
            "-isystem" "${CANN_ARCH_DIR}/include" \
            "${ASC_INC_FLAGS[@]}" \
            "-DCCE_MEGA_KDA_GATE_MODE=${gate_mode}" \
            "-DCCE_MEGA_KDA_WEIGHT_ND=${weight_nd}" \
            "-DCCE_MEGA_KDA_WEIGHT_MXFP8=${weight_mxfp8}" \
            "-DCCE_MEGA_KDA_TU_ROLE=${tu_role}" \
            "-DCCE_MEGA_KDA_DM_SCOPE=${dm_scope}" \
            "-DCCE_MEGA_KDA_LAUNCHER_NAME=cce_launch_mega_kda_${vname}" \
            -mllvm -enable-hiipu-vf-loop-unroll \
            -mllvm -cce-aicore-dcpreload-args=false \
            -Wno-unneeded-internal-declaration \
            -Wno-microsoft-template \
            -Wno-deprecated-declarations \
            -x asc \
            "${SRC_DIR}/op_kernel/mega_kda_fwd.cce" \
            -o "${obj}"
    ) &
    pids+=($!)
    while (( $(jobs -pr | wc -l) >= JOBS )); do
        sleep 0.2
    done
done
for pid in "${pids[@]}"; do wait "${pid}"; done

echo "[2/4] Compiling host dispatcher & torch adapter (no Python C-API dependency)..."
CXX="${CXX:-g++}"
"${CXX}" -std=c++17 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
    "-D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}" \
    "-I${SRC_DIR}" "-I${SRC_DIR}/op_host" "-I${CANN_ARCH_DIR}/include" \
    -c "${SRC_DIR}/op_host/mega_kda_dispatch.cpp" \
    -o "${BUILD_DIR}/mega_kda_dispatch.o"

"${CXX}" -std=c++17 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
    -DSGL_CPP_CCE_MEGA_KDA=1 "-D_GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}" \
    "-I${SRC_DIR}" "-I${SRC_DIR}/op_host" \
    "-I${TORCH_ROOT}/include" "-I${TORCH_ROOT}/include/torch/csrc/api/include" \
    "-I${TORCH_NPU_ROOT}/include" "-I${CANN_ARCH_DIR}/include" \
    -c "${SRC_DIR}/torch_adapter.cpp" \
    -o "${BUILD_DIR}/torch_adapter.o"

ar rcs "${BUILD_DIR}/libsgl_cce_mega_kda.a" "${BUILD_DIR}/mega_kda_dispatch.o" "${BUILD_DIR}/cce/"*.o

ASCENDC_RT_A=""
for cand in "${CANN_ROOT}/lib64/libascendc_runtime.a" "${CANN_ARCH_DIR}/lib64/libascendc_runtime.a"; do
    [[ -f "${cand}" ]] && { ASCENDC_RT_A="${cand}"; break; }
done

echo "[3/4] Linking ${OUT_DIR}/libmega_kda_cce.so (SONAME=libmega_kda_cce.so, no RPATH)..."
LINK_ARGS=(
    -shared -Wl,-soname,libmega_kda_cce.so
    "${BUILD_DIR}/torch_adapter.o"
    "${BUILD_DIR}/libsgl_cce_mega_kda.a"
)
[[ -n "${ASCENDC_RT_A}" ]] && LINK_ARGS+=("${ASCENDC_RT_A}")
LINK_ARGS+=(
    "-L${TORCH_ROOT}/lib" "-L${TORCH_NPU_ROOT}/lib"
    "-L${CANN_ARCH_DIR}/lib64" "-L${CANN_ROOT}/lib64"
    -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendcl -lruntime -ldl
    -o "${OUT_DIR}/libmega_kda_cce.so"
)
"${CXX}" "${LINK_ARGS[@]}"

echo "[4/4] Running SASS & ELF audit and generating build_info.json..."
"${PYTHON_BIN}" - "${OUT_DIR}/libmega_kda_cce.so" "${BUILD_DIR}/cce" "${OUT_DIR}/build_info.json" "${ENV_TAG}" "${CANN_ROOT}" "${BISHENG}" "${PY_VER}" "${TORCH_VER}" "${TORCH_NPU_VER}" "${CXX11_ABI}" <<'PY'
import datetime, hashlib, json, os, re, shutil, subprocess, sys

so_path, cce_dir, out_json, env_tag, cann_root, bisheng, py_ver, torch_ver, torch_npu_ver, cxx11_abi = sys.argv[1:]

def run_out(cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)

sha256 = hashlib.sha256(open(so_path, "rb").read()).hexdigest()
so_size = os.path.getsize(so_path)

readelf_out = run_out(["readelf", "-d", so_path])
dt_needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", readelf_out)
soname_m = re.search(r"\(SONAME\)\s+Library soname:\s+\[([^\]]+)\]", readelf_out)
soname = soname_m.group(1) if soname_m else ""
has_rpath = bool(re.search(r"\((RPATH|RUNPATH)\)", readelf_out))

cann_info = ""
for cand in (
    os.path.join(cann_root, "aarch64-linux", "ascend_toolkit_install.info"),
    os.path.join(cann_root, "ascend_toolkit_install.info"),
):
    if os.path.isfile(cand):
        cann_info = open(cand).read().strip()
        break

bisheng_ver = run_out([bisheng, "--version"]).splitlines()[0].strip()

msobjdump = shutil.which("msobjdump") or os.path.join(os.path.dirname(bisheng), "msobjdump")
variants = {}
total_s95 = 0
total_v_spills = 0
total_s95_refs = 0
if os.path.isfile(msobjdump):
    # Try per-.o first; if msobjdump requires a linked ELF, fall back to auditing the linked .so
    per_obj_ok = True
    for fn in sorted(os.listdir(cce_dir)):
        if not fn.endswith(".o"):
            continue
        proc = subprocess.run([msobjdump, "--sass", os.path.join(cce_dir, fn)], text=True, capture_output=True)
        if proc.returncode != 0:
            per_obj_ok = False
            variants.clear()
            total_s95 = 0
            total_v_spills = 0
            total_s95_refs = 0
            break
        sass = proc.stdout
        s95 = len(re.findall(r"\[s95", sass))
        s95_refs = len(re.findall(r"\[S95", sass, re.IGNORECASE))
        vsp = len(re.findall(r"(?:VLD|VST).*\[S95", sass, re.IGNORECASE))
        insns = len(re.findall(r"^\s*[0-9a-f]+:", sass, re.MULTILINE))
        total_s95 += s95 + vsp
        total_v_spills += vsp
        total_s95_refs += s95_refs
        variants[fn] = {"s95_spills": s95, "v_spills": vsp, "s95_refs": s95_refs, "text_insns": insns, "approx_text_bytes": insns * 4}
    if not per_obj_ok:
        proc = subprocess.run([msobjdump, "--sass", so_path], text=True, capture_output=True)
        if proc.returncode == 0:
            sass = proc.stdout
            s95 = len(re.findall(r"\[s95", sass))
            s95_refs = len(re.findall(r"\[S95", sass, re.IGNORECASE))
            vsp = len(re.findall(r"(?:VLD|VST).*\[S95", sass, re.IGNORECASE))
            insns = len(re.findall(r"^\s*[0-9a-f]+:", sass, re.MULTILINE))
            total_s95 = s95 + vsp
            total_v_spills = vsp
            total_s95_refs = s95_refs
            variants["libmega_kda_cce.so"] = {"s95_spills": s95, "v_spills": vsp, "s95_refs": s95_refs, "text_insns": insns, "approx_text_bytes": insns * 4}
        else:
            variants["audit_note"] = f"msobjdump rc={proc.returncode}"

coexist = "not_installed"
try:
    import sgl_kernel_npu
    coexist = f"OK ({os.path.dirname(os.path.abspath(sgl_kernel_npu.__file__))})"
except Exception:
    pass

info = {
    "env_tag": env_tag,
    "built_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    "operator": "cce_mega_kda (MegaKDA-CCE v6.5-RC4 [@ 4a4be47]: T022 TP8 n12_mg Entry Flattening & c2_ch0 mod8==0 + T020 T1_rot Wave16 Head Rotation + 18-TU 3-Way Kernel Isolation + Single-Package Cross-CANN 9.2+/9.3 + BF16 Zero-Regression Guard [BUG-12] + NPUGraph Capture Zero-Leak [BUG-14])",
    "git_commit": "4a4be4794a3b38a706ba6709a5c2db92c02d71b6",
    "release_tag": "v6.5-RC4",
    "arch": "dav-3510 (Ascend 950 / ARCH35)",
    "python_version": py_ver,
    "torch_version": torch_ver,
    "torch_npu_version": torch_npu_ver,
    "cxx11_abi": bool(int(cxx11_abi)),
    "cann_root": os.path.realpath(cann_root),
    "cann_info": cann_info,
    "bisheng_version": bisheng_ver,
    "so_file": "libmega_kda_cce.so",
    "so_size_bytes": so_size,
    "so_sha256": sha256,
    "soname": soname,
    "has_rpath": has_rpath,
    "dt_needed": dt_needed,
    "coexist_sgl_kernel_npu": coexist,
    "sass_audit": {
        "total_s95_spills": total_s95,
        "total_v_spills": total_v_spills,
        "total_s95_refs": total_s95_refs,
        "variants": variants,
    },
}
with open(out_json, "w") as f:
    json.dump(info, f, indent=2)
print(f"  SO        : {so_path} ({so_size/1024/1024:.2f} MB, SONAME={soname}, RPATH={has_rpath})")
print(f"  DT_NEEDED : {', '.join(dt_needed)}")
print(f"  SASS AUDIT: total_v_spills={total_v_spills}, total_s95_refs={total_s95_refs}, total_s95_spills={total_s95}, variants={variants}")
if has_rpath:
    raise SystemExit("ERROR: unexpected RPATH/RUNPATH found in libmega_kda_cce.so")
if any("libtorch_python" in d for d in dt_needed):
    raise SystemExit("ERROR: libmega_kda_cce.so must not depend on libtorch_python")
if total_s95 != 0:
    raise SystemExit(f"ERROR: non-zero S95/V spills detected ({total_s95})")
import torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
torch.ops.load_library(so_path)
assert hasattr(torch.ops.cce, "mega_recurrent_kda"), "mega_recurrent_kda missing after load_library"
assert hasattr(torch.ops.cce, "commit_kda_replayssm"), "commit_kda_replayssm missing after load_library"
print(f"  ABI LOAD  : OK (torch {torch.__version__}, mega_recurrent_kda + commit_kda_replayssm)")
PY

for pyf in mega_recurrent_kda.py mega_kda_cce.py; do
    src_py="${SCRIPT_DIR}/source/python/sgl_kernel_npu/operators/attention/kda/${pyf}"
    [[ -f "${src_py}" ]] && cp "${src_py}" "${OUT_DIR}/${pyf}"
done
rm -rf "${BUILD_DIR}"
echo "[DONE] Built ${OUT_DIR}/libmega_kda_cce.so"
