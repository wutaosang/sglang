#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

#include <tuple>

namespace cce_q_prolog {

// Required device workspace bytes for the given shapes (exposed to Python so the caller can
// allocate the persistent, graph-safe workspace buffer once).
int64_t glm_csa_q_prolog_workspace_bytes(
    int64_t num_tokens,
    int64_t k_a,
    int64_t r_dim,
    int64_t num_heads,
    int64_t head_dim);

// Optional caller-owned workspace (see q_prolog_torch.cpp). Must be a 1-D uint8 NPU tensor with at
// least glm_csa_q_prolog_workspace_bytes_cce(num_tokens, k_a, r_dim, num_heads, head_dim) bytes.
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
    const c10::optional<at::Tensor>& workspace,
    bool weight_block_major);

std::tuple<at::Tensor, at::Tensor> glm_csa_q_prolog_meta(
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
    const c10::optional<at::Tensor>& workspace,
    bool weight_block_major);

using IndexOutput = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;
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
    bool weight_block_major);

}  // namespace cce_q_prolog
