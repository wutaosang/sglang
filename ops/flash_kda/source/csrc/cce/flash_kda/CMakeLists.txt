# Raw CCE operator for Ascend 950 (arch 3510): FlashKDA forward
# (Flash Kimi Delta Attention, D=128) with fused/split/recurrent execution
# paths and SGLang paged state pool support.
#
# A single op_kernel/flash_kda_fwd.cce source is compiled into 18 specialized
# Fused/Split variants covering (HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH),
# plus a standalone op_kernel/flash_kda_recurrent.cce variant for the T<=4 Recurrent
# fast path (isolated so it never perturbs Fused/Split device ELF alignment). The host
# dispatcher in op_host/ selects the matching variant at runtime; all objects
# are archived into libsgl_cce_operators.a and linked into libsgl_kernel_npu.so.
sgl_register_operator(
    ID cce_flash_kda
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    CPP_SOURCES op_host/flash_kda_dispatch.cpp
    TORCH_ADAPTER torch_adapter.cpp
)

# Variant table: "<variant_name>:<has_state_in>:<has_state_out>:<state_fp32>:<is_varlen>:<output_h>"
set(_sgl_flash_kda_variants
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

foreach(_entry IN LISTS _sgl_flash_kda_variants)
    string(REPLACE ":" ";" _parts "${_entry}")
    list(GET _parts 0 _variant)
    list(GET _parts 1 _has_in)
    list(GET _parts 2 _has_out)
    list(GET _parts 3 _state_fp32)
    list(GET _parts 4 _is_varlen)
    list(GET _parts 5 _output_h)
    sgl_register_cce_kernel(
        ID cce_flash_kda
        ARCH 3510
        VARIANT ${_variant}
        SOURCE op_kernel/flash_kda_fwd.cce
        COMPILE_DEFINITIONS
            FLASH_KDA_IS_BUILD_ON_ASCEND=1
            CCE_KDA_HAS_STATE_IN=${_has_in}
            CCE_KDA_HAS_STATE_OUT=${_has_out}
            CCE_KDA_STATE_FP32=${_state_fp32}
            CCE_KDA_IS_VARLEN=${_is_varlen}
            CCE_KDA_OUTPUT_H=${_output_h}
            CCE_KDA_LAUNCHER_NAME=cce_launch_flash_kda_${_variant}
        COMPILE_OPTIONS
            -mllvm -enable-hiipu-vf-loop-unroll
            -mllvm -cce-aicore-dcpreload-args=false
            -x asc
    )
endforeach()

sgl_register_cce_kernel(
    ID cce_flash_kda
    ARCH 3510
    VARIANT recurrent
    SOURCE op_kernel/flash_kda_recurrent.cce
    COMPILE_DEFINITIONS
        FLASH_KDA_IS_BUILD_ON_ASCEND=1
    COMPILE_OPTIONS
        -mllvm -enable-hiipu-vf-loop-unroll
        -mllvm -cce-aicore-dcpreload-args=false
        -x asc
)
