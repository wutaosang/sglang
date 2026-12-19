// Torch adapter for the CCE FlashKDA forward operator (Ascend 950 / arch 3510),
// exposing torch.ops.cce.flash_kda_fwd and torch.ops.cce.flash_kda_fwd_out.
// Launches through the host dispatcher archived in libsgl_cce_operators.a.
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#ifdef SGL_CPP_CCE_FLASH_KDA

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/GradMode.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <tuple>
#include <vector>

#include "op_host/flash_kda_dispatch.h"

namespace {

constexpr int64_t kKdaHeadDim = 128;
constexpr int64_t kKdaChunkSize = 64;
constexpr int64_t kAdaptiveL2MaxBytes = 8LL * 1024LL * 1024LL;
constexpr uint64_t kMaxCachedWorkspaceBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxWsCacheEntriesPerThread = 4;
constexpr int32_t kDefaultAiCores = 32;
constexpr int32_t kMaxAiCores = 64;

struct WsCacheEntry {
    int32_t dev_id;
    aclrtStream stream;
    at::Tensor ws;
};

struct WsCacheGuard {
    std::vector<WsCacheEntry> *entries;

    WsCacheGuard() : entries(new std::vector<WsCacheEntry>()) {}

    ~WsCacheGuard()
    {
        if (entries == nullptr) {
            return;
        }
        int32_t dev = -1;
        if (aclrtGetDevice(&dev) == ACL_SUCCESS) {
            delete entries;
        }
        entries = nullptr;
    }
};

inline bool is_stream_capturing(aclrtStream stream)
{
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    if (aclmdlRICaptureGetInfo(stream, &status, nullptr) == ACL_SUCCESS) {
        return status != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    }
    return false;
}

inline at::Tensor get_or_alloc_workspace(int32_t dev_id, aclrtStream stream, const at::TensorOptions &opts,
                                         int64_t needed_bytes)
{
    // Never read from or populate the thread-local cache during NPUGraph capture:
    // tensors allocated inside graph capture belong to the graph's private memory pool.
    if (is_stream_capturing(stream)) {
        return at::empty({needed_bytes}, opts);
    }
    thread_local WsCacheGuard guard;
    auto &cache = *guard.entries;
    for (size_t i = 0; i < cache.size(); ++i) {
        if (cache[i].dev_id == dev_id && cache[i].stream == stream) {
            at::Tensor ws;
            if (cache[i].ws.defined() && cache[i].ws.numel() >= needed_bytes) {
                ws = cache[i].ws;
            } else {
                ws = at::empty({needed_bytes}, opts);
                if (static_cast<uint64_t>(needed_bytes) <= kMaxCachedWorkspaceBytes) {
                    cache[i].ws = ws;
                }
            }
            if (i + 1 < cache.size()) {
                WsCacheEntry mru = std::move(cache[i]);
                cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(i));
                cache.push_back(std::move(mru));
            }
            return ws;
        }
    }
    at::Tensor ws = at::empty({needed_bytes}, opts);
    if (static_cast<uint64_t>(needed_bytes) <= kMaxCachedWorkspaceBytes) {
        if (cache.size() >= kMaxWsCacheEntriesPerThread) {
            cache.erase(cache.begin());
        }
        cache.push_back(WsCacheEntry{dev_id, stream, ws});
    }
    return ws;
}

inline void check_base_format(const at::Tensor &tensor, const char *name)
{
    const auto format = at_npu::native::get_npu_format(tensor);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW, name,
                " must use base-format (ND/NCHW/NCDHW) NPU storage");
}

inline void check_npu_contiguous(const at::Tensor &tensor, c10::Device device, at::ScalarType dtype, const char *name)
{
    TORCH_CHECK(tensor.device() == device, name, " must be on the query NPU");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    check_base_format(tensor, name);
    TORCH_CHECK(!(c10::GradMode::is_enabled() && tensor.requires_grad()), "cce::flash_kda_fwd is forward-only");
}

inline void check_state_tensor(const c10::optional<at::Tensor> &state, c10::Device device, const char *name,
                               bool &present, bool &fp32, bool &strided, int64_t &slot_stride, int64_t num_heads,
                               int64_t head_dim, int64_t expected_slots_or_neg1)
{
    present = state.has_value();
    fp32 = false;
    strided = false;
    slot_stride = 0;
    if (!present) {
        return;
    }
    const auto &st = state.value();
    TORCH_CHECK(st.device() == device, name, " must be on the query NPU");
    TORCH_CHECK(st.dim() == 4, name, " must be 4D [N/pool, H, D, D]");
    TORCH_CHECK(st.scalar_type() == at::kBFloat16 || st.scalar_type() == at::kFloat, name,
                " must be bfloat16 or float32");
    TORCH_CHECK(st.size(1) == num_heads && st.size(2) == head_dim && st.size(3) == head_dim, name,
                " inner shape must be [*, H, D, D]");
    if (expected_slots_or_neg1 > 0) {
        TORCH_CHECK(st.size(0) == expected_slots_or_neg1, name, " dim-0 must equal N");
    } else {
        TORCH_CHECK(st.size(0) > 0, name, " pool must be non-empty");
    }
    const int64_t inner = num_heads * head_dim * head_dim;
    TORCH_CHECK(
        st.stride(3) == 1 && st.stride(2) == head_dim && st.stride(1) == head_dim * head_dim && st.stride(0) >= inner,
        name, " must be contiguous in [H, D, D] with dim-0 stride >= H*D*D");
    check_base_format(st, name);
    TORCH_CHECK(!(c10::GradMode::is_enabled() && st.requires_grad()), "cce::flash_kda_fwd is forward-only");
    slot_stride = st.stride(0);
    strided = (slot_stride != inner);
    fp32 = (st.scalar_type() == at::kFloat);
}

inline int32_t get_env_ai_cores_once()
{
    static const int32_t env_val = []() -> int32_t {
        if (const char *env = std::getenv("FLASH_KDA_NUM_AI_CORES")) {
            const int32_t val = std::atoi(env);
            if (val > 0 && val <= kMaxAiCores) {
                return val;
            }
        }
        return 0;
    }();
    return env_val;
}

inline int32_t get_num_ai_cores(int32_t dev_id)
{
    const int32_t env_v = get_env_ai_cores_once();
    if (env_v > 0) {
        return env_v;
    }
    if (dev_id < 0 || dev_id >= 64) {
        int32_t queried_dev = 0;
        if (aclrtGetDevice(&queried_dev) == ACL_SUCCESS && queried_dev >= 0 && queried_dev < 64) {
            dev_id = queried_dev;
        } else {
            dev_id = 0;
        }
    }
    static std::atomic<int32_t> cached_cores[64]{};
    int32_t cached = cached_cores[dev_id].load(std::memory_order_relaxed);
    if (cached > 0) {
        return cached;
    }
    int64_t cores = 0;
    aclError ret = aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_CUBE_CORE_NUM, &cores);
    if (ret != ACL_SUCCESS || cores <= 0) {
        int64_t ai_or_vec = 0;
        ret = aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_AICORE_CORE_NUM, &ai_or_vec);
        if (ret != ACL_SUCCESS || ai_or_vec <= 0) {
            return kDefaultAiCores;
        }
        cores = (ai_or_vec > 32) ? (ai_or_vec / 2) : ai_or_vec;
    }
    cached = static_cast<int32_t>(cores);
    cached_cores[dev_id].store(cached, std::memory_order_relaxed);
    return cached;
}

inline int get_out_l2_mode_once()
{
    static const int mode = []() -> int {
        const char *env = std::getenv("FLASH_KDA_OUT_L2_MODE");
        if (env == nullptr || *env == '\0') {
            return -1;
        }
        const int val = std::atoi(env);
        return (val == 0 || val == 1) ? val : -1;
    }();
    return mode;
}

void flash_kda_fwd_launch_core(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g, const at::Tensor &beta,
    const c10::optional<at::Tensor> &a_log, const c10::optional<at::Tensor> &dt_bias, const at::Tensor &out,
    double scale, double lower_bound, const c10::optional<at::Tensor> &initial_state,
    const c10::optional<at::Tensor> &final_state, const c10::optional<at::Tensor> &cu_seqlens,
    const c10::optional<at::Tensor> &cache_indices, const c10::optional<at::Tensor> &has_initial_state,
    bool inplace_final_state, int64_t exec_path, bool beta_preactivated, bool gate_preactivated, bool skip_qk_l2norm,
    const c10::optional<at::Tensor> &output_h, const c10::optional<at::Tensor> &track_state,
    const c10::optional<at::Tensor> &track_chunk_idx, const c10::optional<at::Tensor> &seq_chunk_offsets)
{
    const auto device = q.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    TORCH_CHECK(std::isfinite(scale), "scale must be finite");
    TORCH_CHECK(std::isfinite(lower_bound), "lower_bound must be finite");
    TORCH_CHECK(exec_path >= 0 && exec_path <= 5, "exec_path must be in [0, 5]");

    TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "q must be 3D [T, H, D] or 4D [B, T, H, D]");
    const bool is_3d = (q.dim() == 3);
    const int64_t batch = is_3d ? 1 : q.size(0);
    const int64_t t_seq = is_3d ? q.size(0) : q.size(1);
    const int64_t num_heads = is_3d ? q.size(1) : q.size(2);
    const int64_t head_dim = is_3d ? q.size(2) : q.size(3);
    const int64_t total_tokens = batch * t_seq;

    TORCH_CHECK(head_dim == kKdaHeadDim, "cce::flash_kda_fwd currently supports D == 128 only");
    TORCH_CHECK(num_heads > 0 && num_heads <= 65535, "H must be in [1, 65535]");

    check_npu_contiguous(q, device, at::kBFloat16, "q");
    check_npu_contiguous(k, device, at::kBFloat16, "k");
    check_npu_contiguous(v, device, at::kBFloat16, "v");
    check_npu_contiguous(g, device, at::kBFloat16, "g");
    check_npu_contiguous(beta, device, at::kBFloat16, "beta");
    check_npu_contiguous(out, device, at::kBFloat16, "out");
    if (!gate_preactivated) {
        TORCH_CHECK(a_log.has_value(), "a_log is required when gate_preactivated is false");
        TORCH_CHECK(dt_bias.has_value(), "dt_bias is required when gate_preactivated is false");
        check_npu_contiguous(a_log.value(), device, at::kFloat, "a_log");
        check_npu_contiguous(dt_bias.value(), device, at::kFloat, "dt_bias");
    }

    TORCH_CHECK(k.sizes() == q.sizes(), "k must match q shape");
    TORCH_CHECK(v.sizes() == q.sizes(), "v must match q shape");
    TORCH_CHECK(g.sizes() == q.sizes(), "g must match q shape");
    TORCH_CHECK(out.sizes() == q.sizes(), "out must match q shape");
    if (is_3d) {
        TORCH_CHECK(beta.dim() == 2 && beta.size(0) == t_seq && beta.size(1) == num_heads,
                    "beta must be [T, H] matching 3D q");
    } else {
        TORCH_CHECK(beta.dim() == 3 && beta.size(0) == batch && beta.size(1) == t_seq && beta.size(2) == num_heads,
                    "beta must be [B, T, H] matching 4D q");
    }

    if (!gate_preactivated) {
        TORCH_CHECK(lower_bound >= -5.0 && lower_bound < 0.0,
                    "lower_bound must be in [-5.0, 0.0) when gate_preactivated is false");
        const auto &al = a_log.value();
        const auto &dtb = dt_bias.value();
        TORCH_CHECK(al.dim() >= 1 && al.numel() == num_heads,
                    "a_log must contain H elements (e.g. [H] or [1, 1, H, 1])");
        TORCH_CHECK(dtb.dim() >= 1 && dtb.numel() == num_heads * head_dim,
                    "dt_bias must contain H * D elements (e.g. [H, D], [H * D], or [1, 1, H, D])");
    }

    const bool is_varlen = cu_seqlens.has_value();
    int64_t num_seqs = batch;
    const void *cu_seqlens_dev = nullptr;
    bool cu_is_i32 = false;
    if (is_varlen) {
        TORCH_CHECK(batch == 1, "B must be 1 when cu_seqlens is provided");
        const auto &cu_t = cu_seqlens.value();
        TORCH_CHECK(cu_t.device() == device, "cu_seqlens must be on the query NPU");
        TORCH_CHECK(cu_t.is_contiguous(), "cu_seqlens must be contiguous");
        TORCH_CHECK(cu_t.scalar_type() == at::kLong || cu_t.scalar_type() == at::kInt,
                    "cu_seqlens must be int64 or int32");
        TORCH_CHECK(cu_t.dim() == 1, "cu_seqlens must be 1D");
        check_base_format(cu_t, "cu_seqlens");
        num_seqs = cu_t.numel() - 1;
        TORCH_CHECK(num_seqs > 0, "cu_seqlens must have at least 2 elements");
        cu_is_i32 = (cu_t.scalar_type() == at::kInt);
        cu_seqlens_dev = cu_t.data_ptr();
    }
    TORCH_CHECK(num_seqs > 0 && num_seqs <= 65535, "N must be in [1, 65535]");

    const bool has_state_indices = cache_indices.has_value();
    bool state_idx_i64 = false;
    if (has_state_indices) {
        const auto &idx_t = cache_indices.value();
        TORCH_CHECK(idx_t.device() == device && idx_t.is_contiguous(), "cache_indices must be contiguous NPU tensor");
        TORCH_CHECK(idx_t.dim() == 1 && idx_t.size(0) >= num_seqs, "cache_indices must be 1D with length >= N");
        TORCH_CHECK(idx_t.scalar_type() == at::kInt || idx_t.scalar_type() == at::kLong,
                    "cache_indices must be int32 or int64");
        check_base_format(idx_t, "cache_indices");
        state_idx_i64 = (idx_t.scalar_type() == at::kLong);
    }

    const bool has_init_mask = has_initial_state.has_value();
    if (has_init_mask) {
        const auto &hm_t = has_initial_state.value();
        TORCH_CHECK(hm_t.device() == device && hm_t.is_contiguous(), "has_initial_state must be contiguous NPU tensor");
        TORCH_CHECK(hm_t.dim() == 1 && hm_t.size(0) >= num_seqs, "has_initial_state must be 1D with length >= N");
        TORCH_CHECK(hm_t.scalar_type() == at::kBool || hm_t.scalar_type() == at::kByte,
                    "has_initial_state must be bool or uint8");
        check_base_format(hm_t, "has_initial_state");
    }

    if (inplace_final_state) {
        TORCH_CHECK(initial_state.has_value(), "inplace_final_state=True requires initial_state");
        TORCH_CHECK(!final_state.has_value() || final_state->data_ptr() == initial_state->data_ptr(),
                    "cannot pass a distinct final_state when inplace_final_state=True");
    }

    const c10::optional<at::Tensor> &eff_final_state =
        (!final_state.has_value() && inplace_final_state && initial_state.has_value()) ? initial_state : final_state;

    bool has_state_in = false;
    bool has_state_out = false;
    bool in_fp32 = false;
    bool out_fp32 = false;
    bool in_strided = false;
    bool out_strided = false;
    int64_t in_stride = 0;
    int64_t out_stride = 0;
    const int64_t expected_slots = has_state_indices ? -1 : num_seqs;
    check_state_tensor(initial_state, device, "initial_state", has_state_in, in_fp32, in_strided, in_stride, num_heads,
                       head_dim, expected_slots);
    check_state_tensor(eff_final_state, device, "final_state", has_state_out, out_fp32, out_strided, out_stride,
                       num_heads, head_dim, expected_slots);
    if (has_state_in && has_state_out) {
        TORCH_CHECK(in_fp32 == out_fp32, "initial_state and final_state must have the same dtype");
    }
    const bool state_fp32 = in_fp32 || out_fp32;

    const bool has_output_h = output_h.has_value();
    bool output_h_fp32 = false;
    if (has_output_h) {
        const auto &h_t = output_h.value();
        TORCH_CHECK(h_t.device() == device, "output_h must be on the query NPU");
        TORCH_CHECK(h_t.is_contiguous(), "output_h must be contiguous");
        TORCH_CHECK(h_t.scalar_type() == at::kBFloat16 || h_t.scalar_type() == at::kFloat,
                    "output_h must be bfloat16 or float32");
        TORCH_CHECK(h_t.dim() == 4 || h_t.dim() == 5,
                    "output_h must be 4D [total_chunks, H, D, D] or 5D [B, NC, H, D, D]");
        if (h_t.dim() == 5) {
            TORCH_CHECK(
                h_t.size(0) == batch && h_t.size(2) == num_heads && h_t.size(3) == head_dim && h_t.size(4) == head_dim,
                "5D output_h shape must be [B, NC, H, D, D]");
            if (!is_varlen) {
                const int64_t need_nc = (t_seq + kKdaChunkSize - 1) / kKdaChunkSize;
                if (batch > 1) {
                    TORCH_CHECK(h_t.size(1) == need_nc, "5D output_h NC dim must equal ceil(T/64) when B > 1");
                } else {
                    TORCH_CHECK(h_t.size(1) >= need_nc, "5D output_h NC dim is smaller than ceil(T/64)");
                }
            }
        } else {
            TORCH_CHECK(h_t.size(1) == num_heads && h_t.size(2) == head_dim && h_t.size(3) == head_dim,
                        "4D output_h shape must be [total_chunks, H, D, D]");
            if (!is_varlen) {
                const int64_t need_nc = batch * ((t_seq + kKdaChunkSize - 1) / kKdaChunkSize);
                TORCH_CHECK(h_t.size(0) >= need_nc, "4D output_h total_chunks is smaller than B*ceil(T/64)");
            }
        }
        check_base_format(h_t, "output_h");
        TORCH_CHECK(!(c10::GradMode::is_enabled() && h_t.requires_grad()), "cce::flash_kda_fwd is forward-only");
        output_h_fp32 = (h_t.scalar_type() == at::kFloat);
    }

    const bool has_track_state = track_state.has_value();
    TORCH_CHECK(has_track_state == track_chunk_idx.has_value(),
                "track_state and track_chunk_idx must be provided together");
    if (has_track_state) {
        const auto &ts_t = track_state.value();
        const auto &tc_t = track_chunk_idx.value();
        check_npu_contiguous(ts_t, device, at::kFloat, "track_state");
        TORCH_CHECK(ts_t.dim() == 4 && ts_t.size(0) >= num_seqs && ts_t.size(1) == num_heads &&
                        ts_t.size(2) == head_dim && ts_t.size(3) == head_dim,
                    "track_state must be 4D [>=N, H, D, D] float32");
        TORCH_CHECK(tc_t.device() == device && tc_t.is_contiguous(), "track_chunk_idx must be contiguous NPU tensor");
        TORCH_CHECK(tc_t.dim() == 1 && tc_t.size(0) >= num_seqs && tc_t.scalar_type() == at::kInt,
                    "track_chunk_idx must be 1D int32 with length >= N");
        check_base_format(tc_t, "track_chunk_idx");
    }

    const bool has_seq_chunk_offsets = seq_chunk_offsets.has_value();
    if (has_seq_chunk_offsets) {
        const auto &sco_t = seq_chunk_offsets.value();
        TORCH_CHECK(sco_t.device() == device && sco_t.is_contiguous(),
                    "seq_chunk_offsets must be contiguous NPU tensor");
        TORCH_CHECK(sco_t.dim() == 1 && sco_t.size(0) >= num_seqs && sco_t.scalar_type() == at::kLong,
                    "seq_chunk_offsets must be 1D int64 with length >= N");
        check_base_format(sco_t, "seq_chunk_offsets");
    }

    if (total_tokens == 0) {
        if (!has_state_out && !has_track_state) {
            return;
        }
        const c10::DeviceGuard guard(device);
        const at::Tensor init_mask_b =
            has_init_mask ? has_initial_state->slice(0, 0, num_seqs).to(at::kBool).view({num_seqs, 1, 1, 1})
                          : at::Tensor();
        at::Tensor seq_state;
        if (has_state_in) {
            if (has_state_indices) {
                const at::Tensor idx = cache_indices->slice(0, 0, num_seqs).to(at::kLong);
                const at::Tensor valid = (idx >= 0).view({num_seqs, 1, 1, 1});
                const at::Tensor safe_idx = idx.clamp_min(0);
                seq_state = initial_state->index_select(0, safe_idx);
                seq_state = at::where(valid, seq_state, at::zeros_like(seq_state));
            } else {
                seq_state = initial_state.value();
            }
            if (has_init_mask) {
                seq_state = at::where(init_mask_b, seq_state, at::zeros_like(seq_state));
            }
        } else {
            const auto st_dtype = has_state_out ? eff_final_state->scalar_type() : at::kFloat;
            seq_state = at::zeros({num_seqs, num_heads, head_dim, head_dim}, q.options().dtype(st_dtype));
        }

        if (has_state_out) {
            const bool same_inplace = has_state_in && (eff_final_state->data_ptr() == initial_state->data_ptr()) &&
                                      ((!in_strided && !out_strided) || (in_stride == out_stride));
            if (!same_inplace || has_init_mask) {
                if (has_state_indices) {
                    const at::Tensor idx = cache_indices->slice(0, 0, num_seqs).to(at::kLong);
                    const at::Tensor valid_pos = at::nonzero(idx >= 0).squeeze(1);
                    if (valid_pos.numel() > 0) {
                        const at::Tensor valid_idx = idx.index_select(0, valid_pos);
                        const at::Tensor valid_src =
                            seq_state.index_select(0, valid_pos).to(eff_final_state->scalar_type());
                        const_cast<at::Tensor &>(eff_final_state.value()).index_copy_(0, valid_idx, valid_src);
                    }
                } else {
                    const_cast<at::Tensor &>(eff_final_state.value())
                        .copy_(seq_state.to(eff_final_state->scalar_type()));
                }
            }
        }
        if (has_track_state) {
            const at::Tensor tc_zero = (track_chunk_idx->slice(0, 0, num_seqs) == 0).view({num_seqs, 1, 1, 1});
            at::Tensor tr_view = const_cast<at::Tensor &>(track_state.value()).slice(0, 0, num_seqs);
            tr_view.copy_(at::where(tc_zero, seq_state.to(at::kFloat), tr_view));
        }
        return;
    }

    const c10::DeviceGuard guard(device);
    const int32_t dev_id = static_cast<int32_t>(device.index());
    const int32_t num_ai_cores = get_num_ai_cores(dev_id);
    const auto npu_stream = c10_npu::getCurrentNPUStream(device.index());
    const aclrtStream stream = npu_stream.stream();
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");

    const uint64_t min_meta_bytes = cce_flash_kda_min_meta_bytes(static_cast<uint64_t>(num_seqs * num_heads));
    const int64_t needed_bytes = std::max<int64_t>(
        static_cast<int64_t>(min_meta_bytes),
        cce_flash_kda_workspace_size(total_tokens, num_heads, num_seqs, num_ai_cores, static_cast<int32_t>(exec_path)));
    const auto workspace = get_or_alloc_workspace(dev_id, stream, q.options().dtype(at::kByte), needed_bytes);
    c10_npu::NPUCachingAllocator::recordStream(workspace.storage().data_ptr(), npu_stream);

    for (const auto *t : {&q, &k, &v, &g, &beta, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), npu_stream);
    }
    if (!gate_preactivated) {
        c10_npu::NPUCachingAllocator::recordStream(a_log->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(dt_bias->storage().data_ptr(), npu_stream);
    }
    if (has_state_in) {
        c10_npu::NPUCachingAllocator::recordStream(initial_state->storage().data_ptr(), npu_stream);
    }
    if (has_state_out) {
        c10_npu::NPUCachingAllocator::recordStream(eff_final_state->storage().data_ptr(), npu_stream);
    }
    if (is_varlen) {
        c10_npu::NPUCachingAllocator::recordStream(cu_seqlens->storage().data_ptr(), npu_stream);
    }
    if (has_state_indices) {
        c10_npu::NPUCachingAllocator::recordStream(cache_indices->storage().data_ptr(), npu_stream);
    }
    if (has_init_mask) {
        c10_npu::NPUCachingAllocator::recordStream(has_initial_state->storage().data_ptr(), npu_stream);
    }
    if (has_output_h) {
        c10_npu::NPUCachingAllocator::recordStream(output_h->storage().data_ptr(), npu_stream);
    }
    if (has_track_state) {
        c10_npu::NPUCachingAllocator::recordStream(track_state->storage().data_ptr(), npu_stream);
        c10_npu::NPUCachingAllocator::recordStream(track_chunk_idx->storage().data_ptr(), npu_stream);
    }
    if (has_seq_chunk_offsets) {
        c10_npu::NPUCachingAllocator::recordStream(seq_chunk_offsets->storage().data_ptr(), npu_stream);
    }

    const int64_t total_tiles = is_varlen ? ((total_tokens + kKdaChunkSize - 1) / kKdaChunkSize + num_seqs)
                                          : (num_seqs * ((t_seq + kKdaChunkSize - 1) / kKdaChunkSize));

    uint32_t rflags = 0u;
    if (has_state_indices) {
        rflags |= CCE_FLASH_KDA_FLAG_HAS_STATE_INDICES;
    }
    if (state_idx_i64) {
        rflags |= CCE_FLASH_KDA_FLAG_STATE_IDX_I64;
    }
    if (has_init_mask) {
        rflags |= CCE_FLASH_KDA_FLAG_HAS_INIT_MASK;
    }
    if (in_strided || out_strided) {
        rflags |= CCE_FLASH_KDA_FLAG_STRIDED_STATE;
    }
    if (cu_is_i32) {
        rflags |= CCE_FLASH_KDA_FLAG_CU_SEQLENS_I32;
    }
    if (beta_preactivated) {
        rflags |= CCE_FLASH_KDA_FLAG_BETA_PREACTIVATED;
    }
    if (gate_preactivated) {
        rflags |= CCE_FLASH_KDA_FLAG_GATE_PREACTIVATED;
    }
    if (skip_qk_l2norm) {
        rflags |= CCE_FLASH_KDA_FLAG_SKIP_QK_L2NORM;
    }
    if (output_h_fp32) {
        rflags |= CCE_FLASH_KDA_FLAG_OUTPUT_H_FP32;
    }

    const int out_l2_mode = get_out_l2_mode_once();
    const int64_t out_bytes = out.numel() * static_cast<int64_t>(out.element_size());
    if (out_l2_mode == 1 || (out_l2_mode < 0 && out_bytes <= kAdaptiveL2MaxBytes)) {
        rflags |= CCE_FLASH_KDA_FLAG_OUT_L2_NORMAL;
    }
    if (has_state_out) {
        const int64_t state_bytes = num_seqs * num_heads * head_dim * head_dim * (state_fp32 ? 4LL : 2LL);
        if (out_l2_mode == 1 || (out_l2_mode < 0 && state_bytes <= kAdaptiveL2MaxBytes)) {
            rflags |= CCE_FLASH_KDA_FLAG_STATE_L2_NORMAL;
        }
    }

    CceFlashKdaLaunchParams params{};
    params.batch = static_cast<int32_t>(batch);
    params.num_heads = static_cast<int32_t>(num_heads);
    params.head_dim = static_cast<int32_t>(head_dim);
    params.num_seqs = static_cast<int32_t>(num_seqs);
    params.total_tokens = total_tokens;
    params.total_tiles = total_tiles;
    params.workspace_bytes = static_cast<uint64_t>(workspace.numel());
    params.num_ai_cores = num_ai_cores;
    params.t_seq = is_varlen ? 0u : static_cast<uint32_t>(t_seq);
    params.t_seq_tiles = is_varlen ? 0u : static_cast<uint32_t>((t_seq + kKdaChunkSize - 1) / kKdaChunkSize);
    params.scale = static_cast<float>(scale);
    params.lower_bound = static_cast<float>(lower_bound);
    params.q = q.data_ptr();
    params.k = k.data_ptr();
    params.v = v.data_ptr();
    params.g = g.data_ptr();
    params.beta = beta.data_ptr();
    params.a_log = gate_preactivated ? nullptr : a_log->data_ptr<float>();
    params.dt_bias = gate_preactivated ? nullptr : dt_bias->data_ptr<float>();
    params.initial_state = has_state_in ? initial_state->data_ptr() : nullptr;
    params.final_state = has_state_out ? eff_final_state->data_ptr() : nullptr;
    params.out = out.data_ptr();
    params.cu_seqlens = cu_seqlens_dev;
    params.workspace = reinterpret_cast<uint8_t *>(workspace.data_ptr());
    params.exec_path = static_cast<int32_t>(exec_path);
    params.runtime_flags = rflags;
    params.stream = stream;
    params.state_indices = has_state_indices ? cache_indices->data_ptr() : nullptr;
    params.has_initial_state =
        has_init_mask ? reinterpret_cast<const uint8_t *>(has_initial_state->data_ptr()) : nullptr;
    params.init_state_slot_stride = in_stride;
    params.final_state_slot_stride = out_stride;
    params.output_h = has_output_h ? output_h->data_ptr() : nullptr;
    params.track_state = has_track_state ? track_state->data_ptr<float>() : nullptr;
    params.track_chunk_idx = has_track_state ? track_chunk_idx->data_ptr<int32_t>() : nullptr;
    params.seq_chunk_offsets = has_seq_chunk_offsets ? seq_chunk_offsets->data_ptr<int64_t>() : nullptr;

    const aclError status = cce_launch_flash_kda_fwd(&params, has_state_in, has_state_out, state_fp32, is_varlen);
    TORCH_CHECK(status == ACL_SUCCESS, "cce::flash_kda_fwd kernel launch failed: ", status);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> flash_kda_fwd_npu(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g, const at::Tensor &beta,
    const c10::optional<at::Tensor> &a_log, const c10::optional<at::Tensor> &dt_bias, double scale, double lower_bound,
    const c10::optional<at::Tensor> &initial_state, const c10::optional<at::Tensor> &cu_seqlens,
    const c10::optional<at::Tensor> &cache_indices, const c10::optional<at::Tensor> &has_initial_state,
    bool inplace_final_state, bool output_final_state, c10::optional<at::ScalarType> final_state_dtype,
    int64_t exec_path, bool beta_preactivated, bool gate_preactivated, bool skip_qk_l2norm,
    const c10::optional<at::Tensor> &output_h, const c10::optional<at::Tensor> &track_state,
    const c10::optional<at::Tensor> &track_chunk_idx, const c10::optional<at::Tensor> &seq_chunk_offsets)
{
    const auto device = q.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "q must be 3D [T, H, D] or 4D [B, T, H, D]");
    const c10::DeviceGuard guard(device);
    const bool is_3d = (q.dim() == 3);
    const int64_t batch = is_3d ? 1 : q.size(0);
    const int64_t num_heads = is_3d ? q.size(1) : q.size(2);
    const int64_t head_dim = is_3d ? q.size(2) : q.size(3);
    const int64_t num_seqs = cu_seqlens.has_value() ? (cu_seqlens->numel() - 1) : batch;
    TORCH_CHECK(num_seqs > 0, "num_seqs must be positive (cu_seqlens requires at least 2 elements)");

    auto out = at::empty_like(v);
    c10::optional<at::Tensor> final_state = c10::nullopt;
    if (output_final_state && !inplace_final_state) {
        at::ScalarType st_dtype = at::kFloat;
        if (initial_state.has_value()) {
            st_dtype = initial_state->scalar_type();
            if (final_state_dtype.has_value()) {
                TORCH_CHECK(final_state_dtype.value() == st_dtype, "final_state_dtype must match initial_state dtype");
            }
        } else if (final_state_dtype.has_value()) {
            st_dtype = final_state_dtype.value();
        }
        TORCH_CHECK(st_dtype == at::kFloat || st_dtype == at::kBFloat16,
                    "final_state_dtype must be float32 or bfloat16");
        if (cache_indices.has_value()) {
            TORCH_CHECK(initial_state.has_value(),
                        "output_final_state=True with cache_indices and inplace_final_state=False requires "
                        "initial_state (to determine pool capacity) or flash_kda_fwd_out");
            final_state =
                at::zeros({initial_state->size(0), num_heads, head_dim, head_dim}, q.options().dtype(st_dtype));
        } else {
            final_state = at::empty({num_seqs, num_heads, head_dim, head_dim}, q.options().dtype(st_dtype));
        }
    }

    flash_kda_fwd_launch_core(q, k, v, g, beta, a_log, dt_bias, out, scale, lower_bound, initial_state, final_state,
                              cu_seqlens, cache_indices, has_initial_state, inplace_final_state, exec_path,
                              beta_preactivated, gate_preactivated, skip_qk_l2norm, output_h, track_state,
                              track_chunk_idx, seq_chunk_offsets);
    return {out, final_state};
}

void flash_kda_fwd_out_npu(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                           const at::Tensor &beta, const c10::optional<at::Tensor> &a_log,
                           const c10::optional<at::Tensor> &dt_bias, const at::Tensor &out, double scale,
                           double lower_bound, const c10::optional<at::Tensor> &initial_state,
                           const c10::optional<at::Tensor> &final_state, const c10::optional<at::Tensor> &cu_seqlens,
                           const c10::optional<at::Tensor> &cache_indices,
                           const c10::optional<at::Tensor> &has_initial_state, bool inplace_final_state,
                           int64_t exec_path, bool beta_preactivated, bool gate_preactivated, bool skip_qk_l2norm,
                           const c10::optional<at::Tensor> &output_h, const c10::optional<at::Tensor> &track_state,
                           const c10::optional<at::Tensor> &track_chunk_idx,
                           const c10::optional<at::Tensor> &seq_chunk_offsets)
{
    flash_kda_fwd_launch_core(q, k, v, g, beta, a_log, dt_bias, out, scale, lower_bound, initial_state, final_state,
                              cu_seqlens, cache_indices, has_initial_state, inplace_final_state, exec_path,
                              beta_preactivated, gate_preactivated, skip_qk_l2norm, output_h, track_state,
                              track_chunk_idx, seq_chunk_offsets);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> flash_kda_fwd_meta(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &g, const at::Tensor &beta,
    const c10::optional<at::Tensor> &a_log, const c10::optional<at::Tensor> &dt_bias, double scale, double lower_bound,
    const c10::optional<at::Tensor> &initial_state, const c10::optional<at::Tensor> &cu_seqlens,
    const c10::optional<at::Tensor> &cache_indices, const c10::optional<at::Tensor> &has_initial_state,
    bool inplace_final_state, bool output_final_state, c10::optional<at::ScalarType> final_state_dtype,
    int64_t exec_path, bool beta_preactivated, bool gate_preactivated, bool skip_qk_l2norm,
    const c10::optional<at::Tensor> &output_h, const c10::optional<at::Tensor> &track_state,
    const c10::optional<at::Tensor> &track_chunk_idx, const c10::optional<at::Tensor> &seq_chunk_offsets)
{
    (void)k;
    (void)g;
    (void)beta;
    (void)a_log;
    (void)dt_bias;
    (void)scale;
    (void)lower_bound;
    (void)has_initial_state;
    (void)exec_path;
    (void)beta_preactivated;
    (void)gate_preactivated;
    (void)skip_qk_l2norm;
    (void)output_h;
    (void)track_state;
    (void)track_chunk_idx;
    (void)seq_chunk_offsets;

    TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "q must be 3D [T, H, D] or 4D [B, T, H, D]");
    const bool is_3d = (q.dim() == 3);
    const int64_t batch = is_3d ? 1 : q.size(0);
    const int64_t num_heads = is_3d ? q.size(1) : q.size(2);
    const int64_t head_dim = is_3d ? q.size(2) : q.size(3);
    const int64_t num_seqs = cu_seqlens.has_value() ? (cu_seqlens->numel() - 1) : batch;
    TORCH_CHECK(num_seqs > 0, "num_seqs must be positive (cu_seqlens requires at least 2 elements)");

    auto out = at::empty_like(v);
    c10::optional<at::Tensor> final_state = c10::nullopt;
    if (output_final_state && !inplace_final_state) {
        at::ScalarType st_dtype = at::kFloat;
        if (initial_state.has_value()) {
            st_dtype = initial_state->scalar_type();
            if (final_state_dtype.has_value()) {
                TORCH_CHECK(final_state_dtype.value() == st_dtype, "final_state_dtype must match initial_state dtype");
            }
        } else if (final_state_dtype.has_value()) {
            st_dtype = final_state_dtype.value();
        }
        TORCH_CHECK(st_dtype == at::kFloat || st_dtype == at::kBFloat16,
                    "final_state_dtype must be float32 or bfloat16");
        if (cache_indices.has_value()) {
            TORCH_CHECK(initial_state.has_value(),
                        "output_final_state=True with cache_indices and inplace_final_state=False requires "
                        "initial_state (to determine pool capacity) or flash_kda_fwd_out");
            final_state =
                at::empty({initial_state->size(0), num_heads, head_dim, head_dim}, q.options().dtype(st_dtype));
        } else {
            final_state = at::empty({num_seqs, num_heads, head_dim, head_dim}, q.options().dtype(st_dtype));
        }
    }
    return {out, final_state};
}

void flash_kda_fwd_out_meta(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                            const at::Tensor &, const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
                            const at::Tensor &, double, double, const c10::optional<at::Tensor> &,
                            const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
                            const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &, bool, int64_t, bool,
                            bool, bool, const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
                            const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &)
{}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    m.def(
        "flash_kda_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor? a_log, Tensor? dt_bias, "
        "float scale, float lower_bound=-5.0, Tensor(a!)? initial_state=None, Tensor? cu_seqlens=None, "
        "Tensor? cache_indices=None, Tensor? has_initial_state=None, bool inplace_final_state=False, "
        "bool output_final_state=False, ScalarType? final_state_dtype=None, int exec_path=0, "
        "bool beta_preactivated=False, bool gate_preactivated=False, bool skip_qk_l2norm=False, "
        "Tensor(d!)? output_h=None, Tensor(e!)? track_state=None, Tensor? track_chunk_idx=None, "
        "Tensor? seq_chunk_offsets=None) -> (Tensor, Tensor?)");
    m.def(
        "flash_kda_fwd_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor? a_log, Tensor? dt_bias, "
        "Tensor(a!) out, float scale, float lower_bound=-5.0, Tensor(b!)? initial_state=None, "
        "Tensor(c!)? final_state=None, Tensor? cu_seqlens=None, Tensor? cache_indices=None, "
        "Tensor? has_initial_state=None, bool inplace_final_state=False, int exec_path=0, "
        "bool beta_preactivated=False, bool gate_preactivated=False, bool skip_qk_l2norm=False, "
        "Tensor(d!)? output_h=None, Tensor(e!)? track_state=None, Tensor? track_chunk_idx=None, "
        "Tensor? seq_chunk_offsets=None) -> ()");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("flash_kda_fwd", &flash_kda_fwd_npu);
    m.impl("flash_kda_fwd_out", &flash_kda_fwd_out_npu);
}

TORCH_LIBRARY_IMPL(cce, Meta, m)
{
    m.impl("flash_kda_fwd", &flash_kda_fwd_meta);
    m.impl("flash_kda_fwd_out", &flash_kda_fwd_out_meta);
}

#endif  // SGL_CPP_CCE_FLASH_KDA
