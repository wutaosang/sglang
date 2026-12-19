#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "config.h"
#include "params.h"
#include "platform.h"
#ifndef CCE_KDA_EXTERNAL_RECURRENT
#include "recurrent_kda_kernel.h"
#endif
#include "fused_kda_kernel.h"
#include "split_kda_kernel.h"

namespace kda_ascend {

inline int32_t resolve_exec_path(int64_t T_total, int64_t H, int64_t N, int32_t num_ai_cores, int32_t requested_path,
                                 bool is_varlen)
{
    if (requested_path == static_cast<int32_t>(KdaExecPath::Recurrent)) {
        if (!is_varlen && N > 0 && (T_total / N) <= RECURRENT_MAX_T_SEQ) {
            return requested_path;
        }
        return prefer_split_prefill(T_total, H, N, num_ai_cores, is_varlen)
                   ? static_cast<int32_t>(KdaExecPath::SplitVSliced)
                   : static_cast<int32_t>(KdaExecPath::Fused);
    }
    // SplitStage1Only (4) / SplitStage2Only (5) are explicit non-Auto benchmarking hooks:
    // they are returned verbatim so the caller can isolate K1 / K2 timings.
    if (requested_path == static_cast<int32_t>(KdaExecPath::SplitStage1Only) ||
        requested_path == static_cast<int32_t>(KdaExecPath::SplitStage2Only)) {
        return requested_path;
    }
    if (requested_path != static_cast<int32_t>(KdaExecPath::Auto)) {
        return requested_path;
    }
    if (!is_varlen && N > 0 && (T_total / N) <= RECURRENT_MAX_T_SEQ) {
        return static_cast<int32_t>(KdaExecPath::Recurrent);
    }
    if (prefer_split_prefill(T_total, H, N, num_ai_cores, is_varlen)) {
        return static_cast<int32_t>(KdaExecPath::SplitVSliced);
    }
    return static_cast<int32_t>(KdaExecPath::Fused);
}

// Simple in-place insertion/shell sort of LPT jobs by descending t_tiles (no STL <vector>/<algorithm> needed)
inline void sort_jobs_lpt(KdaChainJobDesc *jobs, uint32_t num_jobs)
{
    for (uint32_t i = 1; i < num_jobs; ++i) {
        KdaChainJobDesc key = jobs[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && jobs[j].t_tiles < key.t_tiles) {
            jobs[j + 1] = jobs[j];
            --j;
        }
        jobs[j + 1] = key;
    }
}

}  // namespace kda_ascend

template <int D, bool HasStateIn, bool HasStateOut, bool StateFP32, bool IsVarlen, bool OutputH>
void launch_kda_ascend(const KdaAscendParams &params)
{
    static_assert(D == 128, "Ascend FlashKDA currently supports D == 128 only.");
    KDA_ASSERT_NPU(params.D == 128, "Invalid D: %d", params.D);
    if (params.T_total <= 0 || params.H <= 0 || params.N <= 0) {
        return;
    }

    const int32_t num_cores = static_cast<int32_t>(kda_ascend::clamp_grid_cores_host(params.num_ai_cores));

    const int32_t path =
        kda_ascend::resolve_exec_path(params.T_total, params.H, params.N, num_cores, params.exec_path, IsVarlen);

#ifndef CCE_KDA_EXTERNAL_RECURRENT
    if (path == static_cast<int32_t>(KdaExecPath::Recurrent)) {
        kda_ascend::launch_recurrent_kda_ascend<StateFP32>(params);
        return;
    }
#endif

    const uint32_t num_chains = static_cast<uint32_t>(params.N) * static_cast<uint32_t>(params.H);

    if constexpr (IsVarlen) {
        KDA_ASSERT_NPU(params.cu_seqlens != nullptr, "cu_seqlens must be non-null in varlen mode");
    }

    // Resolve KdaChainJobDesc directly on-device via cu_seqlens (zero host D2H/sync overhead)
    KDA_KERNEL_GM const kda_ascend::KdaChainJobDesc *dev_jobs = nullptr;

    const bool is_split_path = (path == static_cast<int32_t>(KdaExecPath::SplitVSliced)) ||
                               (path == static_cast<int32_t>(KdaExecPath::SplitStage1Only)) ||
                               (path == static_cast<int32_t>(KdaExecPath::SplitStage2Only));

    if (is_split_path) {
        // If Auto/Recurrent routed to Split but caller supplied a metadata-only workspace,
        // safely fall back to zero-workspace Fused rather than risking out-of-bounds DMA.
        if ((params.exec_path == static_cast<int32_t>(KdaExecPath::Auto) ||
             params.exec_path == static_cast<int32_t>(KdaExecPath::Recurrent)) &&
            params.workspace_bytes != 0ull) {
            const uint64_t auto_ws = static_cast<uint64_t>(kda_ascend::compute_kda_ascend_workspace_size(
                params.T_total, params.H, params.N, num_cores, static_cast<int32_t>(KdaExecPath::Auto)));
            if (params.workspace_bytes < auto_ws) {
                kda_ascend::launch_fused_kda_ascend<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(
                    params, dev_jobs, num_chains, 0u);
                return;
            }
        }
        kda_ascend::launch_split_kda_ascend<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(params, dev_jobs,
                                                                                                   num_chains, 0u);
    } else {
        kda_ascend::launch_fused_kda_ascend<HasStateIn, HasStateOut, StateFP32, IsVarlen, OutputH>(params, dev_jobs,
                                                                                                   num_chains, 0u);
    }
}
