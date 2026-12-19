#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <mutex>
#include <tuple>
#include <unordered_map>

#include "op_kernel/mhc_post_ihc_pre.h"

namespace {

constexpr int64_t kNumRoutes = 4;
constexpr int64_t kNumIHCOutputs = 2 * kNumRoutes;  // 8

void check_tensor(const at::Tensor& t, const char* name, at::ScalarType expected_dtype, bool expect_meta) {
    if (expect_meta) {
        TORCH_CHECK(t.is_meta(), name, " must be a Meta tensor");
    } else {
        TORCH_CHECK(t.device().type() == at::kPrivateUse1, name, " must be on NPU");
    }
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == expected_dtype, name, " has an unexpected dtype");
}

void validate_op_a_args(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    double soft_clamp_limit,
    const c10::optional<at::Tensor>& fn0,
    const c10::optional<at::Tensor>& fn1,
    const c10::optional<at::Tensor>& y_fp8,
    const c10::optional<at::Tensor>& y_sf,
    bool expect_meta) {
    check_tensor(x, "x", at::kBFloat16, expect_meta);
    check_tensor(residual, "residual", at::kBFloat16, expect_meta);
    check_tensor(post_mix, "post_mix", at::kFloat, expect_meta);
    check_tensor(comb_mix, "comb_mix", at::kFloat, expect_meta);
    check_tensor(fn, "fn", at::kFloat, expect_meta);
    check_tensor(hc_scale, "hc_scale", at::kFloat, expect_meta);
    check_tensor(hc_base, "hc_base", at::kFloat, expect_meta);
    if (expect_meta) {
        TORCH_CHECK(norm_weight.is_meta(), "norm_weight must be a Meta tensor");
    } else {
        TORCH_CHECK(norm_weight.device().type() == at::kPrivateUse1, "norm_weight must be on NPU");
    }
    TORCH_CHECK(norm_weight.is_contiguous(), "norm_weight must be contiguous");
    TORCH_CHECK(
        norm_weight.scalar_type() == at::kBFloat16 || norm_weight.scalar_type() == at::kFloat,
        "norm_weight must be bfloat16 or float32");

    TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
    const int64_t num_tokens = x.size(0);
    const int64_t hidden_size = x.size(1);
    TORCH_CHECK(hidden_size > 0 && hidden_size % 128 == 0, "hidden_size must be a positive multiple of 128");
    TORCH_CHECK(
        residual.sizes() == at::IntArrayRef({num_tokens, kNumRoutes, hidden_size}),
        "residual shape mismatch");
    TORCH_CHECK(
        (post_mix.dim() == 2 && post_mix.sizes() == at::IntArrayRef({num_tokens, kNumRoutes})) ||
            (post_mix.dim() == 3 && post_mix.sizes() == at::IntArrayRef({num_tokens, kNumRoutes, 1})),
        "post_mix must be [T, 4] or [T, 4, 1]");
    TORCH_CHECK(
        comb_mix.sizes() == at::IntArrayRef({num_tokens, kNumRoutes, kNumRoutes}),
        "comb_mix must be [T, 4, 4]");
    TORCH_CHECK(
        fn.dim() == 2 && fn.size(0) >= kNumIHCOutputs && fn.size(1) == kNumRoutes * hidden_size,
        "fn must be [>=8, 4 * H]");
    TORCH_CHECK(hc_scale.dim() == 1 && hc_scale.size(0) >= 2, "hc_scale must be [>=2]");
    TORCH_CHECK(hc_base.dim() == 1 && hc_base.size(0) >= kNumIHCOutputs, "hc_base must be [>=8]");
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.size(0) == hidden_size, "norm_weight must be [H]");
    TORCH_CHECK(soft_clamp_limit >= 0.0, "soft_clamp_limit must be non-negative (0 means disabled)");

    const bool has_fn0 = fn0.has_value() && fn0->defined();
    const bool has_fn1 = fn1.has_value() && fn1->defined();
    TORCH_CHECK(has_fn0 == has_fn1, "fn0 and fn1 must both be provided or both be None");
    if (has_fn0) {
        check_tensor(*fn0, "fn0", at::kBFloat16, expect_meta);
        check_tensor(*fn1, "fn1", at::kBFloat16, expect_meta);
        TORCH_CHECK(
            fn0->sizes() == at::IntArrayRef({kNumIHCOutputs, kNumRoutes * hidden_size}),
            "fn0 must be [8, 4 * H]");
        TORCH_CHECK(
            fn1->sizes() == at::IntArrayRef({kNumIHCOutputs, kNumRoutes * hidden_size}),
            "fn1 must be [8, 4 * H]");
    }

    const bool has_y_fp8 = y_fp8.has_value() && y_fp8->defined();
    const bool has_y_sf = y_sf.has_value() && y_sf->defined();
    TORCH_CHECK(has_y_fp8 == has_y_sf, "y_fp8 and y_sf must both be provided or both be None");
    if (has_y_fp8) {
        check_tensor(*y_fp8, "y_fp8", at::kFloat8_e4m3fn, expect_meta);
        check_tensor(*y_sf, "y_sf", at::kShort, expect_meta);
        TORCH_CHECK(y_fp8->sizes() == at::IntArrayRef({num_tokens, hidden_size}), "y_fp8 must be [T, H]");
        TORCH_CHECK(y_sf->sizes() == at::IntArrayRef({num_tokens, hidden_size / 64}), "y_sf must be [T, H / 64]");
    }
}

void validate_op_a_meta_args(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    double soft_clamp_limit,
    const c10::optional<at::Tensor>& fn0,
    const c10::optional<at::Tensor>& fn1,
    const c10::optional<at::Tensor>& y_fp8,
    const c10::optional<at::Tensor>& y_sf) {
    check_tensor(x, "x", at::kBFloat16, /*expect_meta=*/true);
    check_tensor(residual, "residual", at::kBFloat16, /*expect_meta=*/true);
    check_tensor(post_mix, "post_mix", at::kFloat, /*expect_meta=*/true);
    check_tensor(comb_mix, "comb_mix", at::kFloat, /*expect_meta=*/true);
    check_tensor(fn, "fn", at::kFloat, /*expect_meta=*/true);
    check_tensor(hc_scale, "hc_scale", at::kFloat, /*expect_meta=*/true);
    check_tensor(hc_base, "hc_base", at::kFloat, /*expect_meta=*/true);
    TORCH_CHECK(norm_weight.is_meta(), "norm_weight must be a Meta tensor");
    TORCH_CHECK(norm_weight.is_contiguous(), "norm_weight must be contiguous");
    TORCH_CHECK(
        norm_weight.scalar_type() == at::kBFloat16 || norm_weight.scalar_type() == at::kFloat,
        "norm_weight must be bfloat16 or float32");

    TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
    const c10::SymInt sym_t = x.sym_size(0);
    const c10::SymInt sym_h = x.sym_size(1);
    if (auto h_opt = sym_h.maybe_as_int()) {
        TORCH_CHECK(*h_opt > 0 && *h_opt % 128 == 0, "hidden_size must be a positive multiple of 128");
    }
    const c10::SymInt sym_4h = sym_h * c10::SymInt(kNumRoutes);
    TORCH_CHECK(
        residual.dim() == 3 && residual.sym_size(0) == sym_t && residual.sym_size(1) == kNumRoutes &&
            residual.sym_size(2) == sym_h,
        "residual shape mismatch");
    TORCH_CHECK(
        (post_mix.dim() == 2 && post_mix.sym_size(0) == sym_t && post_mix.sym_size(1) == kNumRoutes) ||
            (post_mix.dim() == 3 && post_mix.sym_size(0) == sym_t && post_mix.sym_size(1) == kNumRoutes &&
             post_mix.sym_size(2) == 1),
        "post_mix must be [T, 4] or [T, 4, 1]");
    TORCH_CHECK(
        comb_mix.dim() == 3 && comb_mix.sym_size(0) == sym_t && comb_mix.sym_size(1) == kNumRoutes &&
            comb_mix.sym_size(2) == kNumRoutes,
        "comb_mix must be [T, 4, 4]");
    TORCH_CHECK(fn.dim() == 2 && fn.size(0) >= kNumIHCOutputs && fn.sym_size(1) == sym_4h, "fn must be [>=8, 4 * H]");
    TORCH_CHECK(hc_scale.dim() == 1 && hc_scale.size(0) >= 2, "hc_scale must be [>=2]");
    TORCH_CHECK(hc_base.dim() == 1 && hc_base.size(0) >= kNumIHCOutputs, "hc_base must be [>=8]");
    TORCH_CHECK(norm_weight.dim() == 1 && norm_weight.sym_size(0) == sym_h, "norm_weight must be [H]");
    TORCH_CHECK(soft_clamp_limit >= 0.0, "soft_clamp_limit must be non-negative (0 means disabled)");

    const bool has_fn0 = fn0.has_value() && fn0->defined();
    const bool has_fn1 = fn1.has_value() && fn1->defined();
    TORCH_CHECK(has_fn0 == has_fn1, "fn0 and fn1 must both be provided or both be None");
    if (has_fn0) {
        check_tensor(*fn0, "fn0", at::kBFloat16, /*expect_meta=*/true);
        check_tensor(*fn1, "fn1", at::kBFloat16, /*expect_meta=*/true);
        TORCH_CHECK(fn0->dim() == 2 && fn0->size(0) == kNumIHCOutputs && fn0->sym_size(1) == sym_4h,
                    "fn0 must be [8, 4 * H]");
        TORCH_CHECK(fn1->dim() == 2 && fn1->size(0) == kNumIHCOutputs && fn1->sym_size(1) == sym_4h,
                    "fn1 must be [8, 4 * H]");
    }

    const bool has_y_fp8 = y_fp8.has_value() && y_fp8->defined();
    const bool has_y_sf = y_sf.has_value() && y_sf->defined();
    TORCH_CHECK(has_y_fp8 == has_y_sf, "y_fp8 and y_sf must both be provided or both be None");
    if (has_y_fp8) {
        check_tensor(*y_fp8, "y_fp8", at::kFloat8_e4m3fn, /*expect_meta=*/true);
        check_tensor(*y_sf, "y_sf", at::kShort, /*expect_meta=*/true);
        TORCH_CHECK(y_fp8->dim() == 2 && y_fp8->sym_size(0) == sym_t && y_fp8->sym_size(1) == sym_h,
                    "y_fp8 must be [T, H]");
        TORCH_CHECK(
            y_sf->dim() == 2 && y_sf->sym_size(0) == sym_t && y_sf->sym_size(1) == sym_h / 64,
            "y_sf must be [T, H / 64]");
    }
}

int64_t get_cached_num_aic_cores(int64_t device_index) {
    static std::mutex cache_mutex;
    static std::unordered_map<int64_t, int64_t> aic_core_cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = aic_core_cache.find(device_index);
    if (it != aic_core_cache.end()) {
        return it->second;
    }
    int64_t num_aic_cores = 0;
    const aclError err = aclrtGetDeviceInfo(
        static_cast<uint32_t>(device_index), ACL_DEV_ATTR_CUBE_CORE_NUM, &num_aic_cores);
    if (err != ACL_SUCCESS || num_aic_cores <= 0) {
        num_aic_cores = 32;
    }
    aic_core_cache.emplace(device_index, num_aic_cores);
    return num_aic_cores;
}

at::Tensor get_cached_workspace(const at::Device& device, int64_t min_bytes) {
    static std::mutex ws_mutex;
    static std::unordered_map<int64_t, at::Tensor> ws_cache;
    std::lock_guard<std::mutex> lock(ws_mutex);
    const int64_t dev_idx = device.index();
    const int64_t alloc_bytes = std::max<int64_t>(min_bytes, 2 * 1024 * 1024);  // >= 2 MB persistent scratch
    auto it = ws_cache.find(dev_idx);
    if (it == ws_cache.end() || it->second.numel() < alloc_bytes) {
        ws_cache[dev_idx] = at::empty({alloc_bytes}, at::TensorOptions().dtype(at::kByte).device(device));
    }
    return ws_cache[dev_idx];
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_mhc_post_ihc_pre_norm_npu(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    double norm_eps,
    double rms_eps,
    double hc_eps,
    double hc_post_mult_value,
    double soft_clamp_limit,
    const c10::optional<at::Tensor>& fn0,
    const c10::optional<at::Tensor>& fn1,
    const c10::optional<at::Tensor>& y_fp8,
    const c10::optional<at::Tensor>& y_sf) {
    validate_op_a_args(
        x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight, soft_clamp_limit, fn0, fn1, y_fp8, y_sf,
        /*expect_meta=*/false);
    const int64_t num_tokens = x.size(0);
    const int64_t hidden_size = x.size(1);

    const c10::OptionalDeviceGuard device_guard(x.device());
    at::Tensor y = at::empty({num_tokens, hidden_size}, x.options());
    at::Tensor residual_mid = at::empty_like(residual);
    at::Tensor post_next = at::empty({num_tokens, kNumRoutes, 1}, x.options().dtype(at::kFloat));

    if (num_tokens == 0) {
        return std::make_tuple(y, residual_mid, post_next);
    }

    const auto npu_stream = c10_npu::getCurrentNPUStream(x.device().index());
    const aclrtStream stream = npu_stream.stream(false);
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");

    const int64_t num_aic_cores = get_cached_num_aic_cores(x.device().index());

    const void* fn0_ptr = (fn0.has_value() && fn0->defined()) ? fn0->data_ptr() : nullptr;
    const void* fn1_ptr = (fn1.has_value() && fn1->defined()) ? fn1->data_ptr() : nullptr;

    const int64_t fn_split_bytes = 2 * kNumIHCOutputs * kNumRoutes * hidden_size * sizeof(uint16_t);
    const int64_t min_ws_bytes = (fn0_ptr != nullptr && fn1_ptr != nullptr)
        ? (256 * 1024)
        : std::max<int64_t>(fn_split_bytes + 65536, 256 * 1024);

    // During ACLGraph/NPUGraph capture, allocate workspace from the graph's private memory pool.
    const bool is_capturing = c10_npu::isStreamCapturingMayInitCtx(stream);
    at::Tensor workspace_tensor = is_capturing
        ? at::empty({min_ws_bytes}, at::TensorOptions().dtype(at::kByte).device(x.device()))
        : get_cached_workspace(x.device(), min_ws_bytes);

    const at::Tensor fn0_keep = (fn0.has_value() && fn0->defined()) ? *fn0 : at::Tensor();
    const at::Tensor fn1_keep = (fn1.has_value() && fn1->defined()) ? *fn1 : at::Tensor();
    const at::Tensor y_fp8_keep = (y_fp8.has_value() && y_fp8->defined()) ? *y_fp8 : at::Tensor();
    const at::Tensor y_sf_keep = (y_sf.has_value() && y_sf->defined()) ? *y_sf : at::Tensor();
    void* y_fp8_ptr = y_fp8_keep.defined() ? y_fp8_keep.data_ptr() : nullptr;
    void* y_sf_ptr = y_sf_keep.defined() ? y_sf_keep.data_ptr() : nullptr;
    void* workspace_ptr = workspace_tensor.data_ptr();
    const uint32_t norm_weight_is_fp32 = (norm_weight.scalar_type() == at::kFloat) ? 1U : 0U;

    auto cmd = [x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight,
                y, residual_mid, post_next, workspace_tensor, fn0_keep, fn1_keep, y_fp8_keep, y_sf_keep,
                workspace_ptr, fn0_ptr, fn1_ptr, y_fp8_ptr, y_sf_ptr, num_tokens, hidden_size,
                norm_eps, rms_eps, hc_eps, hc_post_mult_value, soft_clamp_limit,
                norm_weight_is_fp32, num_aic_cores, stream]() -> int {
        return cce_launch_mhc_post_ihc_pre(
            x.data_ptr(),
            residual.data_ptr(),
            post_mix.data_ptr(),
            comb_mix.data_ptr(),
            fn.data_ptr(),
            hc_scale.data_ptr(),
            hc_base.data_ptr(),
            norm_weight.data_ptr(),
            y.data_ptr(),
            residual_mid.data_ptr(),
            post_next.data_ptr(),
            workspace_ptr,
            static_cast<uint32_t>(num_tokens),
            static_cast<uint32_t>(hidden_size),
            static_cast<float>(norm_eps),
            static_cast<float>(rms_eps),
            static_cast<float>(hc_eps),
            static_cast<float>(hc_post_mult_value),
            static_cast<float>(soft_clamp_limit),
            norm_weight_is_fp32,
            static_cast<uint32_t>(num_aic_cores),
            stream,
            fn0_ptr,
            fn1_ptr,
            y_fp8_ptr,
            y_sf_ptr);
    };
    at_npu::native::OpCommand::RunOpApiV2("fused_mhc_post_ihc_pre_norm", cmd);

    return std::make_tuple(y, residual_mid, post_next);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_mhc_post_ihc_pre_norm_meta(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_mix,
    const at::Tensor& comb_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_weight,
    double /*norm_eps*/,
    double /*rms_eps*/,
    double /*hc_eps*/,
    double /*hc_post_mult_value*/,
    double soft_clamp_limit,
    const c10::optional<at::Tensor>& fn0,
    const c10::optional<at::Tensor>& fn1,
    const c10::optional<at::Tensor>& y_fp8,
    const c10::optional<at::Tensor>& y_sf) {
    validate_op_a_meta_args(
        x, residual, post_mix, comb_mix, fn, hc_scale, hc_base, norm_weight, soft_clamp_limit, fn0, fn1, y_fp8, y_sf);
    const c10::SymInt sym_t = x.sym_size(0);
    const c10::SymInt sym_h = x.sym_size(1);
    auto y = at::empty_symint({sym_t, sym_h}, x.options());
    auto residual_mid = at::empty_like(residual);
    auto post_next = at::empty_symint({sym_t, c10::SymInt(kNumRoutes), c10::SymInt(1)}, x.options().dtype(at::kFloat));
    return std::make_tuple(y, residual_mid, post_next);
}

TORCH_LIBRARY_FRAGMENT(cce, m) {
    m.def(
        "fused_mhc_post_ihc_pre_norm(Tensor x, Tensor residual, Tensor post_mix, Tensor comb_mix, "
        "Tensor fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, "
        "float norm_eps, float rms_eps, float hc_eps, float hc_post_mult_value, float soft_clamp_limit, "
        "Tensor? fn0=None, Tensor? fn1=None, "
        "Tensor(a!)? y_fp8=None, Tensor(b!)? y_sf=None) "
        "-> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m) {
    m.impl("fused_mhc_post_ihc_pre_norm", &fused_mhc_post_ihc_pre_norm_npu);
}

TORCH_LIBRARY_IMPL(cce, Meta, m) {
    m.impl("fused_mhc_post_ihc_pre_norm", &fused_mhc_post_ihc_pre_norm_meta);
}

#ifndef MHC_IHC_STANDALONE_BUILD
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
#endif
