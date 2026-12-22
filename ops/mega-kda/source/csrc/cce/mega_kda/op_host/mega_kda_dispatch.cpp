// Host dispatcher and dynamic core-quota resolver for CCE MegaKDA (Ascend 950 / arch 3510).
// Pure C++ / ACLRT with zero PyTorch dependency; archived into libsgl_cce_operators.a.
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#include "mega_kda_dispatch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace {

inline int32_t get_env_cores_once()
{
    static const int32_t env_val = []() -> int32_t {
        if (const char *env = std::getenv("MEGAKDA_NUM_AI_CORES")) {
            const int32_t v = std::atoi(env);
            if (v > 0 && static_cast<uint32_t>(v) <= megakda::MAX_CORES) {
                return v;
            }
        }
        return 0;
    }();
    return env_val;
}

inline int32_t resolve_dev_id(int32_t dev_id)
{
    if (dev_id >= 0 && dev_id < 64) {
        return dev_id;
    }
    int32_t queried = 0;
    if (aclrtGetDevice(&queried) == ACL_SUCCESS && queried >= 0 && queried < 64) {
        return queried;
    }
    return 0;
}

inline int32_t get_device_cube_cores(int32_t dev_id)
{
    dev_id = resolve_dev_id(dev_id);
    static std::atomic<int32_t> cached[64]{};
    int32_t c = cached[dev_id].load(std::memory_order_relaxed);
    if (c > 0) {
        return c;
    }

    int64_t cube_cores = 0;
    aclError ret = aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube_cores);
    if (ret != ACL_SUCCESS || cube_cores <= 0) {
        int64_t aicore = 0;
        ret = aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_AICORE_CORE_NUM, &aicore);
        if (ret != ACL_SUCCESS || aicore <= 0) {
            cube_cores = 28;
        } else {
            cube_cores = (aicore > 32) ? (aicore / 2) : aicore;
        }
    }
    if (cube_cores > static_cast<int64_t>(megakda::MAX_CORES)) {
        cube_cores = static_cast<int64_t>(megakda::MAX_CORES);
    }
    c = static_cast<int32_t>(cube_cores);
    cached[dev_id].store(c, std::memory_order_relaxed);
    return c;
}

}  // namespace

extern "C" int32_t cce_mega_kda_effective_ai_cores(int32_t dev_id, aclrtStream stream)
{
    dev_id = resolve_dev_id(dev_id);
    int32_t cores = get_device_cube_cores(dev_id);

    // Query device-level resource limits if active
    uint32_t dev_cube = 0;
    uint32_t dev_vec = 0;
    if (aclrtGetDeviceResLimit(dev_id, ACL_RT_DEV_RES_CUBE_CORE, &dev_cube) == ACL_SUCCESS && dev_cube > 0) {
        cores = std::min(cores, static_cast<int32_t>(dev_cube));
    }
    if (aclrtGetDeviceResLimit(dev_id, ACL_RT_DEV_RES_VECTOR_CORE, &dev_vec) == ACL_SUCCESS && dev_vec >= 2) {
        cores = std::min(cores, static_cast<int32_t>(dev_vec / 2u));
    }

    // Query stream-level core quota (supports torch.npu.set_stream_limit dynamically)
    if (stream != nullptr) {
        uint32_t st_cube = 0;
        uint32_t st_vec = 0;
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_CUBE_CORE, &st_cube) == ACL_SUCCESS && st_cube > 0) {
            cores = std::min(cores, static_cast<int32_t>(st_cube));
        }
        if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &st_vec) == ACL_SUCCESS && st_vec >= 2) {
            cores = std::min(cores, static_cast<int32_t>(st_vec / 2u));
        }
    }

    // Cap optional MEGAKDA_NUM_AI_CORES by active device/stream quota to prevent global barrier deadlock!
    const int32_t env_v = get_env_cores_once();
    if (env_v > 0) {
        cores = std::min(cores, env_v);
    }

    if (cores < 1) {
        cores = 1;
    }
    if (cores > static_cast<int32_t>(megakda::MAX_CORES)) {
        cores = static_cast<int32_t>(megakda::MAX_CORES);
    }
    return cores;
}

extern "C" aclError cce_launch_mega_kda_fwd_mode_ex(
    const megakda::MegaKdaParams *params,
    uint32_t gate_mode,
    bool weight_nd,
    bool weight_mxfp8,
    aclrtStream stream)
{
    if (params == nullptr || stream == nullptr || params->num_cores == 0u ||
        params->num_cores > megakda::MAX_CORES ||
        !std::isfinite(params->lower_bound) ||
        !megakda::is_valid_lower_bound(static_cast<double>(params->lower_bound))) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (weight_mxfp8) {
        megakda::MegaKdaParams eff_params = *params;
        if (eff_params.replayssm_enabled != 0u && eff_params.rec_state_is_bf16 != 0u &&
            static_cast<uint64_t>(eff_params.B) * static_cast<uint64_t>(eff_params.N) <= 768ull) {
            eff_params.runtime_flags |= megakda::MKDA_FLAG_STATE_L2_NORMAL;
        }
        const bool is_dm = megakda::should_launch_stream_g1_dual_m(eff_params);
        const bool has_tp = (eff_params.tp_world_size > 1u);
        const bool has_sg = (eff_params.seq_gather_src != nullptr) || (eff_params.seq_gather_dst != nullptr);
        if (gate_mode == megakda::GATE_MODE_LOW_RANK_AB) {
            if (has_tp) {
                if (is_dm) {
                    if (megakda::should_launch_n12_mg(eff_params)) {
                        if ((eff_params.tp_world_size == 8u && eff_params.B == 128u && eff_params.S == 4u) ||
                            (eff_params.S == 8u)) {
                            return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_n12_tp_gen(&eff_params, stream)
                                             : cce_launch_mega_kda_mxfp8_lr_nz_n12_tp_gen(&eff_params, stream);
                        }
                        return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_n12_tp(&eff_params, stream)
                                         : cce_launch_mega_kda_mxfp8_lr_nz_n12_tp(&eff_params, stream);
                    }
                    return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_dm_tp(&eff_params, stream)
                                     : cce_launch_mega_kda_mxfp8_lr_nz_dm_tp(&eff_params, stream);
                }
                return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_tp(&eff_params, stream)
                                 : cce_launch_mega_kda_mxfp8_lr_nz_tp(&eff_params, stream);
            }
            if (has_sg) {
                if (is_dm) {
                    if (megakda::should_launch_n12_mg(eff_params)) {
                        return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_n12_sg(&eff_params, stream)
                                         : cce_launch_mega_kda_mxfp8_lr_nz_n12_sg(&eff_params, stream);
                    }
                    return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_dm_sg(&eff_params, stream)
                                     : cce_launch_mega_kda_mxfp8_lr_nz_dm_sg(&eff_params, stream);
                }
                return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_sg(&eff_params, stream)
                                 : cce_launch_mega_kda_mxfp8_lr_nz_sg(&eff_params, stream);
            }
            if (megakda::should_launch_m8v44_b16(eff_params, weight_nd)) {
                return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_b16(&eff_params, stream)
                                 : cce_launch_mega_kda_mxfp8_lr_nz_b16(&eff_params, stream);
            }
            if (is_dm) {
                if (megakda::should_launch_n12_mg(eff_params)) {
                    return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_n12(&eff_params, stream)
                                     : cce_launch_mega_kda_mxfp8_lr_nz_n12(&eff_params, stream);
                }
                return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd_dm(&eff_params, stream)
                                 : cce_launch_mega_kda_mxfp8_lr_nz_dm(&eff_params, stream);
            }
            return weight_nd ? cce_launch_mega_kda_mxfp8_lr_nd(&eff_params, stream)
                             : cce_launch_mega_kda_mxfp8_lr_nz(&eff_params, stream);
        }
        if (has_sg) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (gate_mode == megakda::GATE_MODE_EXT_PRECOMP) {
            if (is_dm) {
                return weight_nd ? cce_launch_mega_kda_mxfp8_ext1_nd_dm(&eff_params, stream)
                                 : cce_launch_mega_kda_mxfp8_ext1_nz_dm(&eff_params, stream);
            }
            return weight_nd ? cce_launch_mega_kda_mxfp8_ext1_nd(&eff_params, stream)
                             : cce_launch_mega_kda_mxfp8_ext1_nz(&eff_params, stream);
        }
        return ACL_ERROR_INVALID_PARAM;
    }
    if (gate_mode == megakda::GATE_MODE_LOW_RANK_AB) {
        return weight_nd ? cce_launch_mega_kda_lr_nd(params, stream)
                         : cce_launch_mega_kda_lr_nz(params, stream);
    }
    if (gate_mode == megakda::GATE_MODE_EXT_PRECOMP) {
        return weight_nd ? cce_launch_mega_kda_ext1_nd(params, stream)
                         : cce_launch_mega_kda_ext1_nz(params, stream);
    }
    if (gate_mode == megakda::GATE_MODE_FULL_Z) {
        return weight_nd ? cce_launch_mega_kda_ext0_nd(params, stream)
                         : cce_launch_mega_kda_ext0_nz(params, stream);
    }
    return ACL_ERROR_INVALID_PARAM;
}

extern "C" aclError cce_launch_mega_kda_fwd_mode(
    const megakda::MegaKdaParams *params,
    uint32_t gate_mode,
    bool weight_nd,
    aclrtStream stream)
{
    return cce_launch_mega_kda_fwd_mode_ex(params, gate_mode, weight_nd, false, stream);
}

extern "C" aclError cce_launch_mega_kda_fwd(
    const megakda::MegaKdaParams *params,
    bool has_ext_gate,
    bool weight_nd,
    aclrtStream stream)
{
    if (params == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t gate_mode = has_ext_gate
        ? megakda::GATE_MODE_EXT_PRECOMP
        : ((params->gate_rank > 0u) ? megakda::GATE_MODE_LOW_RANK_AB : megakda::GATE_MODE_FULL_Z);
    return cce_launch_mega_kda_fwd_mode(params, gate_mode, weight_nd, stream);
}

extern "C" aclError cce_launch_commit_kda_replayssm(
    const megakda::CommitReplaySsmParams *params,
    aclrtStream stream)
{
    if (params == nullptr || stream == nullptr || params->num_cores == 0u ||
        params->num_cores > megakda::MAX_CORES) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return cce_launch_commit_kda_replayssm_kernel(params, stream);
}
