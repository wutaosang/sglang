#pragma once

#include <acl/acl.h>
#include <cstdint>

#include "mega_kda_params.h"

#ifdef __cplusplus
extern "C" {
#endif

// Compiled from op_kernel/mega_kda_fwd.cce across (GateMode, WeightND, WeightMXFP8)
aclError cce_launch_mega_kda_ext0_nz(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_ext1_nz(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_ext0_nd(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_ext1_nd(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_lr_nz(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_lr_nd(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_ext1_nz(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_ext1_nd(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_ext1_nz_dm(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_ext1_nd_dm(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_dm(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_dm(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_b16(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_b16(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_n12(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_n12(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_dm_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_dm_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_n12_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_n12_sg(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_dm_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_dm_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_n12_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_n12_tp(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nz_n12_tp_gen(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_mega_kda_mxfp8_lr_nd_n12_tp_gen(const megakda::MegaKdaParams *params, aclrtStream stream);
aclError cce_launch_commit_kda_replayssm_kernel(
    const megakda::CommitReplaySsmParams *params,
    aclrtStream stream);

// Unified host dispatchers
aclError cce_launch_mega_kda_fwd_mode_ex(
    const megakda::MegaKdaParams *params,
    uint32_t gate_mode,
    bool weight_nd,
    bool weight_mxfp8,
    aclrtStream stream);

aclError cce_launch_mega_kda_fwd_mode(
    const megakda::MegaKdaParams *params,
    uint32_t gate_mode,
    bool weight_nd,
    aclrtStream stream);

aclError cce_launch_mega_kda_fwd(
    const megakda::MegaKdaParams *params,
    bool has_ext_gate,
    bool weight_nd,
    aclrtStream stream);

aclError cce_launch_commit_kda_replayssm(
    const megakda::CommitReplaySsmParams *params,
    aclrtStream stream);

// Effective AI Core count respecting device & stream resource limits (torch.npu.set_stream_limit)
int32_t cce_mega_kda_effective_ai_cores(int32_t dev_id, aclrtStream stream);

#ifdef __cplusplus
}
#endif
