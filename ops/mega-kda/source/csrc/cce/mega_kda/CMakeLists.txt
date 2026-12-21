# Raw CCE operator for Ascend 950 (arch 3510): MegaKDA v6.0 fused decode & MTP verify
# (QKV + Causal Conv1D+SiLU + Recurrent KDA + RMSNorm + OutputGate + O_proj, BF16 + MXFP8 W8A8).
#
# A single op_kernel/mega_kda_fwd.cce source is compiled into 18 specialized
# variants covering (GateMode, WeightND, WeightMXFP8, TuRole, DmScope):
#   BF16 (6 variants, role=0): ext0_nz, ext1_nz, ext0_nd, ext1_nd, lr_nz, lr_nd
#   MXFP8 W8A8 g1/cce (4 variants, role=1): mxfp8_ext1_nz, mxfp8_ext1_nd, mxfp8_lr_nz, mxfp8_lr_nd
#   MXFP8 W8A8 dual_m (4 variants, role=2): mxfp8_ext1_nz_dm (scope=0), mxfp8_ext1_nd_dm (scope=0), mxfp8_lr_nz_dm (scope=2), mxfp8_lr_nd_dm (scope=2)
#   MXFP8 W8A8 m8v44_b16 (2 variants, role=2, scope=1): mxfp8_lr_nz_b16, mxfp8_lr_nd_b16
#   MXFP8 W8A8 n12_mg (2 variants, role=2, scope=3): mxfp8_lr_nz_n12, mxfp8_lr_nd_n12
# Zero persistent workspace memory (0.00 MB static HBM; shares NPUCachingAllocator / NPUGraph pool).
sgl_register_operator(
    ID cce_mega_kda
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    CPP_SOURCES op_host/mega_kda_dispatch.cpp
    TORCH_ADAPTER torch_adapter.cpp
)

set(_sgl_mega_kda_variants
    "ext0_nz:0:0:0:0:0:0:0"
    "ext1_nz:1:0:0:0:0:0:0"
    "ext0_nd:0:1:0:0:0:0:0"
    "ext1_nd:1:1:0:0:0:0:0"
    "lr_nz:2:0:0:0:0:0:0"
    "lr_nd:2:1:0:0:0:0:0"
    "mxfp8_ext1_nz:1:0:1:1:0:0:0"
    "mxfp8_ext1_nd:1:1:1:1:0:0:0"
    "mxfp8_lr_nz:2:0:1:1:0:0:0"
    "mxfp8_lr_nd:2:1:1:1:0:0:0"
    "mxfp8_ext1_nz_dm:1:0:1:2:0:0:0"
    "mxfp8_ext1_nd_dm:1:1:1:2:0:0:0"
    "mxfp8_lr_nz_dm:2:0:1:2:2:0:0"
    "mxfp8_lr_nd_dm:2:1:1:2:2:0:0"
    "mxfp8_lr_nz_b16:2:0:1:2:1:0:0"
    "mxfp8_lr_nd_b16:2:1:1:2:1:0:0"
    "mxfp8_lr_nz_n12:2:0:1:2:3:0:0"
    "mxfp8_lr_nd_n12:2:1:1:2:3:0:0"
    "mxfp8_lr_nz_sg:2:0:1:1:0:1:0"
    "mxfp8_lr_nd_sg:2:1:1:1:0:1:0"
    "mxfp8_lr_nz_dm_sg:2:0:1:2:2:1:0"
    "mxfp8_lr_nd_dm_sg:2:1:1:2:2:1:0"
    "mxfp8_lr_nz_n12_sg:2:0:1:2:3:1:0"
    "mxfp8_lr_nd_n12_sg:2:1:1:2:3:1:0"
    "mxfp8_lr_nz_tp:2:0:1:1:0:1:1"
    "mxfp8_lr_nd_tp:2:1:1:1:0:1:1"
    "mxfp8_lr_nz_dm_tp:2:0:1:2:2:1:1"
    "mxfp8_lr_nd_dm_tp:2:1:1:2:2:1:1"
    "mxfp8_lr_nz_n12_tp:2:0:1:2:3:1:1"
    "mxfp8_lr_nd_n12_tp:2:1:1:2:3:1:1"
    "mxfp8_lr_nz_n12_tp_gen:2:0:1:2:3:1:2"
    "mxfp8_lr_nd_n12_tp_gen:2:1:1:2:3:1:2"
)

foreach(_entry IN LISTS _sgl_mega_kda_variants)
    string(REPLACE ":" ";" _parts "${_entry}")
    list(GET _parts 0 _variant)
    list(GET _parts 1 _gate_mode)
    list(GET _parts 2 _weight_nd)
    list(GET _parts 3 _weight_mxfp8)
    list(GET _parts 4 _tu_role)
    list(GET _parts 5 _dm_scope)
    list(GET _parts 6 _enable_sg)
    list(GET _parts 7 _enable_tp)
    set(_sg_defs "")
    if(_enable_sg EQUAL 1)
        list(APPEND _sg_defs CCE_MEGA_KDA_ENABLE_SEQ_GATHER=1)
    endif()
    if(_enable_tp EQUAL 1)
        list(APPEND _sg_defs CCE_MEGA_KDA_ENABLE_TP=1)
    elseif(_enable_tp EQUAL 2)
        list(APPEND _sg_defs CCE_MEGA_KDA_ENABLE_TP=1 CCE_MEGA_KDA_TP_GEN=1)
    endif()
    sgl_register_cce_kernel(
        ID cce_mega_kda
        ARCH 3510
        VARIANT ${_variant}
        SOURCE op_kernel/mega_kda_fwd.cce
        INCLUDE_DIRECTORIES
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        COMPILE_DEFINITIONS
            CCE_MEGA_KDA_GATE_MODE=${_gate_mode}
            CCE_MEGA_KDA_WEIGHT_ND=${_weight_nd}
            CCE_MEGA_KDA_WEIGHT_MXFP8=${_weight_mxfp8}
            CCE_MEGA_KDA_TU_ROLE=${_tu_role}
            CCE_MEGA_KDA_DM_SCOPE=${_dm_scope}
            CCE_MEGA_KDA_LAUNCHER_NAME=cce_launch_mega_kda_${_variant}
            ${_sg_defs}
        COMPILE_OPTIONS
            -mllvm -enable-hiipu-vf-loop-unroll
            -mllvm -cce-aicore-dcpreload-args=false
            -x asc
    )
endforeach()
