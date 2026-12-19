// Host dispatcher for the CCE FlashKDA forward operator: routes runtime
// (has_state_in, has_state_out, state_fp32, is_varlen) configurations to the
// matching bisheng-compiled variant archived in libsgl_cce_operators.a.
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#include "flash_kda_dispatch.h"

#include "../op_kernel/params.h"

#define DECLARE_KDA_VARIANT(NAME) extern "C" aclError cce_launch_flash_kda_##NAME(const CceFlashKdaLaunchParams *params)

DECLARE_KDA_VARIANT(in0_out0_bf16_fixed);
DECLARE_KDA_VARIANT(in0_out0_bf16_varlen);
DECLARE_KDA_VARIANT(in0_out1_bf16_fixed);
DECLARE_KDA_VARIANT(in0_out1_bf16_varlen);
DECLARE_KDA_VARIANT(in0_out1_fp32_fixed);
DECLARE_KDA_VARIANT(in0_out1_fp32_varlen);
DECLARE_KDA_VARIANT(in1_out0_bf16_fixed);
DECLARE_KDA_VARIANT(in1_out0_bf16_varlen);
DECLARE_KDA_VARIANT(in1_out0_fp32_fixed);
DECLARE_KDA_VARIANT(in1_out0_fp32_varlen);
DECLARE_KDA_VARIANT(in1_out1_bf16_fixed);
DECLARE_KDA_VARIANT(in1_out1_bf16_varlen);
DECLARE_KDA_VARIANT(in1_out1_fp32_fixed);
DECLARE_KDA_VARIANT(in1_out1_fp32_varlen);
DECLARE_KDA_VARIANT(in1_out1_bf16_fixed_h);
DECLARE_KDA_VARIANT(in1_out1_bf16_varlen_h);
DECLARE_KDA_VARIANT(in1_out1_fp32_fixed_h);
DECLARE_KDA_VARIANT(in1_out1_fp32_varlen_h);

#undef DECLARE_KDA_VARIANT

extern "C" aclError cce_launch_flash_kda_recurrent(const CceFlashKdaLaunchParams *params, bool state_fp32);

extern "C" uint64_t cce_flash_kda_min_meta_bytes(uint64_t num_chains)
{
    return kda_ascend::KdaWorkspaceOffsets::meta_bytes(num_chains);
}

extern "C" int64_t cce_flash_kda_workspace_size(int64_t total_tokens, int64_t num_heads, int64_t num_seqs,
                                                int32_t num_ai_cores, int32_t exec_path)
{
    return kda_ascend::compute_kda_ascend_workspace_size(total_tokens, num_heads, num_seqs, num_ai_cores, exec_path);
}

extern "C" aclError cce_launch_flash_kda_fwd(const CceFlashKdaLaunchParams *params, bool has_state_in,
                                             bool has_state_out, bool state_fp32, bool is_varlen)
{
    if (params == nullptr || params->head_dim != 128 || params->num_heads <= 0 || params->num_seqs <= 0 ||
        params->num_ai_cores <= 0 || params->stream == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const bool can_recurrent =
        (params->exec_path == static_cast<int32_t>(KdaExecPath::Auto) ||
         params->exec_path == static_cast<int32_t>(KdaExecPath::Recurrent)) &&
        params->total_tokens > 0 && params->num_seqs > 0 &&
        ((!is_varlen && (params->total_tokens / params->num_seqs) <= kda_ascend::RECURRENT_MAX_T_SEQ) ||
         (is_varlen && params->total_tokens <= kda_ascend::RECURRENT_MAX_T_SEQ && params->cu_seqlens != nullptr));
    if (can_recurrent) {
        return cce_launch_flash_kda_recurrent(params, state_fp32);
    }

    if (params->output_h != nullptr || params->track_state != nullptr) {
        const bool use_fp32 = state_fp32 || (!has_state_in && !has_state_out);
        if (is_varlen) {
            return use_fp32 ? cce_launch_flash_kda_in1_out1_fp32_varlen_h(params)
                            : cce_launch_flash_kda_in1_out1_bf16_varlen_h(params);
        }
        return use_fp32 ? cce_launch_flash_kda_in1_out1_fp32_fixed_h(params)
                        : cce_launch_flash_kda_in1_out1_bf16_fixed_h(params);
    }

#define DISPATCH_STATE(SUFFIX)                                      \
    if (!has_state_in && !has_state_out) {                          \
        return cce_launch_flash_kda_in0_out0_bf16_##SUFFIX(params); \
    } else if (has_state_in && has_state_out && state_fp32) {       \
        return cce_launch_flash_kda_in1_out1_fp32_##SUFFIX(params); \
    } else if (has_state_in && has_state_out && !state_fp32) {      \
        return cce_launch_flash_kda_in1_out1_bf16_##SUFFIX(params); \
    } else if (!has_state_in && has_state_out && state_fp32) {      \
        return cce_launch_flash_kda_in0_out1_fp32_##SUFFIX(params); \
    } else if (!has_state_in && has_state_out && !state_fp32) {     \
        return cce_launch_flash_kda_in0_out1_bf16_##SUFFIX(params); \
    } else if (has_state_in && !has_state_out && state_fp32) {      \
        return cce_launch_flash_kda_in1_out0_fp32_##SUFFIX(params); \
    } else {                                                        \
        return cce_launch_flash_kda_in1_out0_bf16_##SUFFIX(params); \
    }

    if (is_varlen) {
        DISPATCH_STATE(varlen);
    } else {
        DISPATCH_STATE(fixed);
    }

#undef DISPATCH_STATE
}
