#!/bin/bash
# cpu高性能
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

pkill -9 python
pkill -9 sglang
sleep 3

export TASK_QUEUE_ENABLE=0

#NODE_IPS=(
#    '141.61.141.22'
#    '141.61.141.66'
#    '141.61.141.26'
#    '141.61.141.54'
#)
NODE_IPS=(
  '141.61.141.14'
  '141.61.141.18'
  '141.61.141.58'
  '141.61.141.62'
)
export SKIP_DECODE=1

export SGL_KDA_CONV_QKV_OUT=1
export SGL_KDA_SPARSE_CONV_STATE=0

#export SGLANG_GLM_CSA_PREFILL_META_IMPL=eager
export SGLANG_GLM_MHC_FUSED_BOUNDARY=1
export SGLANG_GLM_MHC_TL_MIN_TOKENS=999999
export SGLANG_PP_LAYER_PARTITION=20,20,20,18
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
#export PYTHONPATH=/mnt/share/z00515769/sglang_pri/python:$PYTHONPATH

export PYTHONPATH=/mnt/share/y00992653/Agentic_Script/tmp/conv1d_qkv_out/formal/pkg/:$PYTHONPATH
export PYTHONPATH=/mnt/share/l00890003/codes/y_1220/sglang/python:$PYTHONPATH
#export TILELANG_VERBOSE=1

#export PYTHONPATH=/mnt/share/r00648901/deepinfer/sglang-dev/python:$PYTHONPATH
MODEL_PATH=/mnt/share/r00648901/weights/g123_mxfp4_1217_ceilx

#MODEL_PATH=/mnt/jfs/g123_mxfp8
#export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_GLM_CSA_GRAPH_MAX_NBLK=262144
export SGLANG_ADMIN_API_KEY=123
export SGLANG_GLM_CSA_SFA_DIR=/mnt/share/z00890001/codeagent/opentile

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
echo "${LOCAL_HOST1}"
echo "${LOCAL_HOST2}"

DP_SIZE=1
PER_RANK_BS=16
VERIFY_TOKENS=6

export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=data0.3001
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$((PER_RANK_BS * VERIFY_TOKENS))  # 2 *
export DEEPEP_HCCL_BUFFSIZE=1200
#export SGLANG_ZBAL_DFC_MOE_LAYERS=75

export SGLANG_GLM_MHC_IHC_SO=/mnt/share/fy/mhc_post_ihc_pre/libmhc_ihc_cce_1214_quant.so
export SGLANG_GLM_IHC_SO=/mnt/share/fy/ihc/csrc/cce/ihc_post_pre/build/libihc_post_pre_cce.so

# Packed-MX operators (framework-owned wrappers load these by file path).
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8_DIR=/mnt/share/t00882532/Code1209/sfaop
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8_DIR=/mnt/share/t00882532/Code1209/sfaop
# Independent A/B switches: set either to 0 to fall back to the previous impl.
export SGLANG_GLM_CSA_SFA_PREFILL=1
export SGLANG_GLM_CSA_SFA_PREFILL_MXFP8=1
export SGLANG_GLM_CSA_SFA_DECODE_MXFP8=1
export ASCEND_FAKE_TOPK=1
#export AVOID_NAN=1

export SGLANG_GLM_CSA_COMPRESSOR_IMPL=tilelang
export SGLANG_GLM_CSA_INDEXER_P128=1

export SGLANG_NPU_ENABLE_MEGA_GATE=1

export SGLANG_GLM_PRE_COMPRESS_UNIT_NORM_SO=/mnt/share/fy/pre_compress_unit_norm/libsgl_kernel_npu_rmsnorm_quant.so

#export SGLANG_GLM_CSA_V41F_EXT_DIR=/mnt/share/lws/glm5_x/v41f_only         # 与SGLANG_DEEPGEMM_PATH 冲突，合并算子代码后可开启
source /usr/local/Ascend/ascend-toolkit/latest/vendors/glmcsa_transformer/bin/set_env.bash
export SGLANG_LM_HEAD_TP=8
export SGLANG_ENABLE_PP_SPEC=1
#export SGLANG_GLM_MHC_FUSED_BOUNDARY=1

# 12/17 envs
export SGLANG_GLM_MHC_FUSED_BOUNDARY_DENSE=1
export SGLANG_GLM_CSA_VERIFY_METADATA_OUT_OF_GRAPH=1
export SGLANG_GLM_CSA_Q_PROLOG_SO=/mnt/share/lws/glm5_x/Q_prolog/exp_nz_best/operators/glm_csa_q_prolog/build_torch/libglm_csa_q_prolog_cce.so

export SGLANG_NPU_MEGAKDA_VERIFY=1
# MegaKDA backend: cce = libmega_kda_cce.so, obj = megakda.o (strict, no CCE fallback)
export SGLANG_NPU_MEGAKDA_BACKEND=cce
# Shared drop of the uploaded megakda_fp8_v8 object; adjust to the real upload path.
# export MEGAKDA_OBJ_PATH=/mnt/share/f00932606/GLM/megakda_fp8_v8/megakda.o

# replayssm, --max-mamba-cache-size xxx, --enable-linear-replayssm-spec \
export SGLANG_NPU_MEGAKDA_LAZY_REPLAY=1

export SGLANG_DEEPGEMM_PATH=/mnt/share/chenxu/codes/hangzhou/DeepGEMM-Ascend
export DG_JIT_CACHE_DIR="${SGLANG_DEEPGEMM_PATH}/.jit"
#export SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY=/mnt/share/chenxu/codes/hangzhou/deepgemm-megagate-pr2/pod-ep64-topology.json
#
for i in "${!NODE_IPS[@]}"; do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]]; then
        echo "Starting DP8TP8 as node-rank ${i}"
        python3 -m sglang.launch_server \
            --model-path ${MODEL_PATH} \
            --quantization modelslim \
            --host 0.0.0.0 \
            --port 8000 \
            --nnodes 4 \
            --dist-init-addr ${NODE_IPS[0]}:5000 \
            --node-rank ${i} \
            --pp-size 4 \
            --tp-size 8 \
            --attn-cp-size 8 \
            --enable-prefill-cp \
            --cp-strategy interleave \
            --enable-dense-mlp-attn-tp \
            --moe-a2a-backend ascend_ops \
            --moe-ascend-ops-config '{"prefill": "deepgemm", "decode": "deepgemm"}' \
            --attention-backend ascend \
            --device npu \
            --chunked-prefill-size $((4096 * 8)) \
            --max-prefill-tokens 16000000 \
            --trust-remote-code \
            --mem-fraction-static 0.78 \
            --disable-decode-cuda-graph \
            --disable-prefill-cuda-graph \
            --max-running-requests $((PER_RANK_BS * DP_SIZE)) \
            --speculative-algorithm NEXTN \
            --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 \
            --weight-loader-prefetch-checkpoints \
            --weight-loader-prefetch-num-threads 8 \
            --skip-server-warmup \
            --kv-cache-dtype mxfp8 \
            --mamba-full-memory-ratio 1 \
            --page-size 256 \
            --tokenizer-worker-num 16 \
            --mamba-ssm-dtype bfloat16 2>&1 | tee run_glmx_node${i}.log

    fi
done

# --enable-linear-replayssm-spec, --mem-fraction-static 0.75   --enable-linear-replayssm-spec \

