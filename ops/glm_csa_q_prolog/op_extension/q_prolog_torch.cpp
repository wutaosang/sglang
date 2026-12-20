#include "ops.h"
#include "q_prolog_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#if defined(Q_PROLOG_USE_OPCOMMAND) && Q_PROLOG_USE_OPCOMMAND
#include <torch_npu/csrc/framework/OpCommand.h>
#endif

namespace cce_q_prolog {

namespace {

// Zero-copy canonicalization of ModelSlim / sglang MXFP8 weight tensor to physical [N, K] contiguous.
// In sglang linear_method_npu.py:253, layer.weight is a non-contiguous [K, N] transpose(0, 1) view
// over contiguous [N, K] storage; taking .transpose(0, 1) recovers the contiguous [N, K] pointer in O(1)!
at::Tensor canonicalize_weight_2d(
    const at::Tensor& w, int64_t expected_n, int64_t expected_k, bool weight_transposed, const char* name) {
    TORCH_CHECK(w.dim() == 2, "cce::glm_csa_q_prolog: ", name, " must be 2D, got dim=", w.dim());
    TORCH_CHECK(w.element_size() == 1, "cce::glm_csa_q_prolog: ", name, " must be 1-byte FP8_E4M3FN");
    at::Tensor phys;
    if (weight_transposed && w.size(0) == expected_k && w.size(1) == expected_n) {
        phys = w.transpose(0, 1);
    } else if (w.size(0) == expected_n && w.size(1) == expected_k) {
        phys = w;
    } else if (!weight_transposed && w.size(0) == expected_k && w.size(1) == expected_n) {
        phys = w.transpose(0, 1);
    } else {
        TORCH_CHECK(false, "cce::glm_csa_q_prolog: ", name, " shape mismatch; got [",
                    w.size(0), ", ", w.size(1), "], expected [", expected_n, ", ", expected_k,
                    "] or [", expected_k, ", ", expected_n, "]");
    }
    return phys.is_contiguous() ? phys : phys.contiguous();
}

// Zero-copy canonicalization of ModelSlim / sglang MXFP8 E8M0 scale tensor to physical [N, K/64, 2]
// (or [N, K/64] int16/uint16) row-major contiguous bytes.
at::Tensor canonicalize_scale_kmajor(
    const at::Tensor& sf, int64_t expected_n, int64_t expected_k, bool weight_transposed, const char* name) {
    const int64_t sf_pairs = expected_k / 64;
    at::Tensor phys;
    if (sf.dim() == 3) {
        TORCH_CHECK(sf.element_size() == 1 && sf.size(2) == 2,
                    "cce::glm_csa_q_prolog: 3D ", name, " must have 1-byte elements and last dim == 2");
        if (weight_transposed && sf.size(0) == sf_pairs && sf.size(1) == expected_n) {
            phys = sf.transpose(0, 1);
        } else if (sf.size(0) == expected_n && sf.size(1) == sf_pairs) {
            phys = sf;
        } else if (!weight_transposed && sf.size(0) == sf_pairs && sf.size(1) == expected_n) {
            phys = sf.transpose(0, 1);
        } else {
            TORCH_CHECK(false, "cce::glm_csa_q_prolog: 3D ", name, " shape mismatch; got [",
                        sf.size(0), ", ", sf.size(1), ", ", sf.size(2), "]");
        }
    } else if (sf.dim() == 2) {
        TORCH_CHECK(sf.element_size() == 2,
                    "cce::glm_csa_q_prolog: 2D ", name, " must have 2-byte packed UE8M0 pairs");
        if (weight_transposed && sf.size(0) == sf_pairs && sf.size(1) == expected_n) {
            phys = sf.transpose(0, 1);
        } else if (sf.size(0) == expected_n && sf.size(1) == sf_pairs) {
            phys = sf;
        } else {
            TORCH_CHECK(false, "cce::glm_csa_q_prolog: 2D ", name, " shape mismatch");
        }
    } else {
        TORCH_CHECK(false, "cce::glm_csa_q_prolog: ", name, " must be 2D or 3D, got dim=", sf.dim());
    }
    return phys.is_contiguous() ? phys : phys.contiguous();
}

}  // namespace

int64_t glm_csa_q_prolog_workspace_bytes(
    int64_t num_tokens,
    int64_t k_a,
    int64_t r_dim,
    int64_t num_heads,
    int64_t head_dim) {
    TORCH_CHECK(num_tokens >= 0 && k_a > 0 && r_dim > 0 && num_heads > 0 && head_dim > 0,
                "cce::glm_csa_q_prolog_workspace_bytes: invalid shape");
    return static_cast<int64_t>(glm_csa_q_prolog_workspace_bytes_cce(
        num_tokens, static_cast<uint32_t>(k_a), static_cast<uint32_t>(r_dim),
        static_cast<uint32_t>(num_heads), static_cast<uint32_t>(head_dim)));
}

static std::tuple<at::Tensor, at::Tensor> prolog_impl(
    const at::Tensor& x,
    const at::Tensor& w_qa,
    const at::Tensor& w_qa_scale,
    const at::Tensor& gamma_q,
    const at::Tensor& w_qb,
    const at::Tensor& w_qb_scale,
    const c10::optional<at::Tensor>& q_norm_gamma,
    int64_t num_heads,
    int64_t head_dim,
    double eps_lora,
    double eps_q,
    bool weight_transposed,
    bool return_q_lora,
    const c10::optional<at::Tensor>& workspace_in,
    bool weight_block_major,
    at::Tensor index_weight, at::Tensor index_q, at::Tensor index_sf) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1,
                "cce::glm_csa_q_prolog: x must be on NPU");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "cce::glm_csa_q_prolog: x must be bfloat16, got ", x.scalar_type());
    TORCH_CHECK(x.dim() == 2, "cce::glm_csa_q_prolog: x must be 2D [T, K_a], got dim=", x.dim());
    TORCH_CHECK(gamma_q.dim() == 1 && gamma_q.scalar_type() == at::kBFloat16,
                "cce::glm_csa_q_prolog: gamma_q must be 1D bfloat16 [R]");
    TORCH_CHECK(num_heads > 0 && head_dim > 0,
                "cce::glm_csa_q_prolog: num_heads and head_dim must be positive");

    const int64_t num_tokens = x.size(0);
    const int64_t k_a = x.size(1);
    const int64_t r_dim = gamma_q.size(0);
    const int64_t n_b = num_heads * head_dim;

    TORCH_CHECK(k_a > 0 && (k_a % 64) == 0,
                "cce::glm_csa_q_prolog: K_a must be a positive multiple of 64, got ", k_a);
    TORCH_CHECK(r_dim > 0 && (r_dim % 64) == 0,
                "cce::glm_csa_q_prolog: R must be a positive multiple of 64, got ", r_dim);

    const c10::DeviceGuard device_guard(x.device());

    at::Tensor q_out = at::empty({num_tokens, num_heads, head_dim}, x.options());
    at::Tensor q_lora_out = return_q_lora
                                ? at::empty({num_tokens, r_dim}, x.options())
                                : at::empty({0, r_dim}, x.options());
    if (num_tokens == 0) {
        return {q_out, q_lora_out};
    }

    at::Tensor x_contig = x.is_contiguous() ? x : x.contiguous();
    at::Tensor gamma_q_contig = gamma_q.is_contiguous() ? gamma_q : gamma_q.contiguous();
    at::Tensor w_qa_phys = canonicalize_weight_2d(w_qa, r_dim, k_a, weight_transposed, "w_qa");
    at::Tensor w_qa_sf_phys = canonicalize_scale_kmajor(w_qa_scale, r_dim, k_a, weight_transposed, "w_qa_scale");
    // Block-major wq_b: [num_heads, ceil(R/BLOCK_K), BLOCK_N, BLOCK_K] contiguous. The
    // kernel reads each (head, k-block) B tile as ONE contiguous run instead of BLOCK_N
    // strided rows, which removes the per-row ND2NZ transaction overhead.
    at::Tensor w_qb_phys;
    if (weight_block_major) {
        TORCH_CHECK(r_dim % 256 == 0,
                    "cce::glm_csa_q_prolog: weight_block_major requires R % 256 == 0");
        TORCH_CHECK(w_qb.numel() == n_b * r_dim && w_qb.element_size() == 1,
                    "cce::glm_csa_q_prolog: block-major w_qb must hold N*R 1-byte elements");
        w_qb_phys = w_qb.is_contiguous() ? w_qb : w_qb.contiguous();
    } else {
        w_qb_phys = canonicalize_weight_2d(w_qb, n_b, r_dim, weight_transposed, "w_qb");
    }
    at::Tensor w_qb_sf_phys = canonicalize_scale_kmajor(w_qb_scale, n_b, r_dim, weight_transposed, "w_qb_scale");

    at::Tensor q_gamma_contig;
    bool has_q_gamma = false;
    if (q_norm_gamma.has_value() && q_norm_gamma->defined()) {
        TORCH_CHECK(q_norm_gamma->dim() == 1 && q_norm_gamma->size(0) == head_dim &&
                        q_norm_gamma->scalar_type() == at::kBFloat16,
                    "cce::glm_csa_q_prolog: q_norm_gamma must be 1D bfloat16 [head_dim]");
        q_gamma_contig = q_norm_gamma->is_contiguous() ? *q_norm_gamma : q_norm_gamma->contiguous();
        has_q_gamma = true;
    }

    const uint64_t ws_bytes = glm_csa_q_prolog_workspace_bytes_cce(
        num_tokens,
        static_cast<uint32_t>(k_a),
        static_cast<uint32_t>(r_dim),
        static_cast<uint32_t>(num_heads),
        static_cast<uint32_t>(head_dim));
    at::Tensor workspace;
    if (workspace_in.has_value() && workspace_in->defined() && workspace_in->numel() > 0) {
        // Caller-owned, persistent buffer (required under NPUGraph/ACLGraph replay: the graph
        // records the device pointer, so the workspace must be allocated once outside capture
        // and reused on every replay).
        TORCH_CHECK(workspace_in->device() == x.device() && workspace_in->scalar_type() == at::kByte &&
                        workspace_in->is_contiguous() && workspace_in->numel() >= static_cast<int64_t>(ws_bytes),
                    "cce::glm_csa_q_prolog: workspace must be a contiguous uint8 tensor on ", x.device(),
                    " with at least ", ws_bytes, " bytes, got ", workspace_in->numel());
        workspace = *workspace_in;
    } else {
        // Eager fallback: allocate per call (NOT graph-replay safe).
        workspace = at::empty({static_cast<int64_t>(ws_bytes)}, x_contig.options().dtype(at::kByte));
    }

    const uint32_t u_ka = static_cast<uint32_t>(k_a);
    const uint32_t u_r = static_cast<uint32_t>(r_dim);
    const uint32_t u_h = static_cast<uint32_t>(num_heads);
    const uint32_t u_d = static_cast<uint32_t>(head_dim);
    const float f_eps_lora = static_cast<float>(eps_lora);
    const float f_eps_q = static_cast<float>(eps_q);

#if defined(Q_PROLOG_USE_OPCOMMAND) && Q_PROLOG_USE_OPCOMMAND
    // Enqueue asynchronously onto the current NPU stream via OpCommand::RunOpApi
    // (preserves ACLGraph / NPUGraph capture and avoids MakeSureQueueEmpty stalls).
    // Capture every tensor BY VALUE so temporary contiguous/workspace buffers outlive async execution.
    auto launch = [x_contig, w_qa_phys, w_qa_sf_phys, gamma_q_contig, w_qb_phys, w_qb_sf_phys,
                   q_gamma_contig, has_q_gamma, q_out, q_lora_out, return_q_lora, workspace,
                   index_weight, index_q, index_sf,
                   num_tokens, u_ka, u_r, u_h, u_d, f_eps_lora, f_eps_q, weight_block_major]() -> int {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        glm_csa_q_prolog_launch_index_cce(
            stream,
            x_contig.data_ptr(),
            w_qa_phys.data_ptr(),
            w_qa_sf_phys.data_ptr(),
            gamma_q_contig.data_ptr(),
            w_qb_phys.data_ptr(),
            w_qb_sf_phys.data_ptr(),
            has_q_gamma ? q_gamma_contig.data_ptr() : nullptr,
            q_out.data_ptr(),
            return_q_lora ? q_lora_out.data_ptr() : nullptr,
            workspace.data_ptr(),
            num_tokens,
            u_ka,
            u_r,
            u_h,
            u_d,
            f_eps_lora,
            f_eps_q,
            weight_block_major,
            index_weight.defined() ? index_weight.data_ptr() : nullptr,
            index_q.defined() ? index_q.data_ptr() : nullptr,
            index_sf.defined() ? index_sf.data_ptr() : nullptr);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("GlmCsaQProlog", launch);
#else
    // Direct launch on the current NPU stream -- this is what NPUGraph / ACLGraph capture records.
    // Measured 2026-12-09 (torch_npu 2.13, sglang image cann9.2.0-950-B062): wrapping this raw
    // kernel launch in OpCommand::RunOpApi makes the launch execute at capture time but NOT become
    // part of the graph, so every replay returns the capture-time result (stale output). RunOpApi is
    // for aclnn executor calls, not for `<<<>>>` kernel launches.
    const c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream();
    // Inputs may come from other streams / be freed before the async kernel reads them.
    for (const at::Tensor* t : {&x_contig, &w_qa_phys, &w_qa_sf_phys, &gamma_q_contig, &w_qb_phys,
                                &w_qb_sf_phys, &q_out, &q_lora_out, &workspace,
                                &index_weight, &index_q, &index_sf}) {
        if (t->defined() && t->numel() > 0) {
            c10_npu::NPUCachingAllocator::recordStream(t->storage().data_ptr(), npu_stream);
        }
    }
    auto stream = npu_stream.stream();
    glm_csa_q_prolog_launch_index_cce(
        stream,
        x_contig.data_ptr(),
        w_qa_phys.data_ptr(),
        w_qa_sf_phys.data_ptr(),
        gamma_q_contig.data_ptr(),
        w_qb_phys.data_ptr(),
        w_qb_sf_phys.data_ptr(),
        has_q_gamma ? q_gamma_contig.data_ptr() : nullptr,
        q_out.data_ptr(),
        return_q_lora ? q_lora_out.data_ptr() : nullptr,
        workspace.data_ptr(),
        num_tokens,
        u_ka,
        u_r,
        u_h,
        u_d,
        f_eps_lora,
        f_eps_q,
        weight_block_major,
        index_weight.defined() ? index_weight.data_ptr() : nullptr,
        index_q.defined() ? index_q.data_ptr() : nullptr,
        index_sf.defined() ? index_sf.data_ptr() : nullptr);
#endif

    return {q_out, q_lora_out};
}

std::tuple<at::Tensor, at::Tensor> glm_csa_q_prolog_meta(
    const at::Tensor& x,
    const at::Tensor& /*w_qa*/,
    const at::Tensor& /*w_qa_scale*/,
    const at::Tensor& gamma_q,
    const at::Tensor& /*w_qb*/,
    const at::Tensor& /*w_qb_scale*/,
    const c10::optional<at::Tensor>& /*q_norm_gamma*/,
    int64_t num_heads,
    int64_t head_dim,
    double /*eps_lora*/,
    double /*eps_q*/,
    bool /*weight_transposed*/,
    bool return_q_lora,
    const c10::optional<at::Tensor>& /*workspace*/,
    bool /*weight_block_major*/) {
    const int64_t num_tokens = x.size(0);
    const int64_t r_dim = gamma_q.size(0);
    at::Tensor q_out = at::empty({num_tokens, num_heads, head_dim}, x.options());
    at::Tensor q_lora_out = return_q_lora
                                ? at::empty({num_tokens, r_dim}, x.options())
                                : at::empty({0, r_dim}, x.options());
    return {q_out, q_lora_out};
}

std::tuple<at::Tensor, at::Tensor> glm_csa_q_prolog_npu(
    const at::Tensor& x,
    const at::Tensor& w_qa,
    const at::Tensor& w_qa_scale,
    const at::Tensor& gamma_q,
    const at::Tensor& w_qb,
    const at::Tensor& w_qb_scale,
    const c10::optional<at::Tensor>& q_norm_gamma,
    int64_t num_heads,
    int64_t head_dim,
    double eps_lora,
    double eps_q,
    bool weight_transposed,
    bool return_q_lora,
    const c10::optional<at::Tensor>& workspace_in,
    bool weight_block_major) {
    return prolog_impl(x, w_qa, w_qa_scale, gamma_q, w_qb, w_qb_scale, q_norm_gamma,
                       num_heads, head_dim, eps_lora, eps_q, weight_transposed, return_q_lora,
                       workspace_in, weight_block_major, {}, {}, {});
}

IndexOutput glm_csa_q_prolog_index(
    const at::Tensor& index_weight,
    const at::Tensor& x,
    const at::Tensor& w_qa,
    const at::Tensor& w_qa_scale,
    const at::Tensor& gamma_q,
    const at::Tensor& w_qb,
    const at::Tensor& w_qb_scale,
    int64_t num_heads,
    double eps,
    const c10::optional<at::Tensor>& workspace,
    bool weight_block_major) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(0) <= 96 && gamma_q.dim() == 1 &&
                gamma_q.numel() > 0 && gamma_q.numel() % 128 == 0 &&
                index_weight.device() == x.device() && index_weight.is_contiguous() &&
                index_weight.scalar_type() == at::kBFloat16 && index_weight.dim() == 2 &&
                index_weight.size(0) == 8192 && index_weight.size(1) == gamma_q.numel(),
                "glm_csa_q_prolog_index needs 1 <= T <= 96 and BF16 ND weight [8192, R], R aligned to 128");
    auto iq = at::empty({x.size(0), 64, 128}, x.options().dtype(at::kFloat8_e4m3fn));
    auto sf = at::empty({x.size(0) * 64, 4}, x.options().dtype(at::kByte));
    if (x.is_meta()) {
        return {at::empty({x.size(0), num_heads, 512}, x.options()),
                at::empty({x.size(0), gamma_q.numel()}, x.options()), iq, sf};
    }
    auto result = prolog_impl(x, w_qa, w_qa_scale, gamma_q, w_qb, w_qb_scale, c10::nullopt,
                              num_heads, 512, eps, eps, true, true, workspace, weight_block_major,
                              index_weight, iq, sf);
    return {std::get<0>(result), std::get<1>(result), iq, sf};
}

}  // namespace cce_q_prolog
