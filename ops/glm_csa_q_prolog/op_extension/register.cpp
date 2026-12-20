#include <ATen/ATen.h>
#include <torch/library.h>

#include "ops.h"

// Pure ATen / torch/library registration (no Python.h dependency -> ABI portable across minor Python versions).
// Uses TORCH_LIBRARY_FRAGMENT(cce, m) so libglm_csa_q_prolog_cce.so coexists seamlessly with
// libihc_post_pre_cce.so, libmhc_ihc_cce.so, libmxfp8_sfa_tnd_cce.so, librmsnorm_without_weight_cce.so.
TORCH_LIBRARY_FRAGMENT(cce, m) {
    m.def(
        "glm_csa_q_prolog("
        "Tensor x, "
        "Tensor w_qa, "
        "Tensor w_qa_scale, "
        "Tensor gamma_q, "
        "Tensor w_qb, "
        "Tensor w_qb_scale, "
        "Tensor? q_norm_gamma=None, "
        "int num_heads=16, "
        "int head_dim=512, "
        "float eps_lora=1e-5, "
        "float eps_q=1e-5, "
        "bool weight_transposed=True, "
        "bool return_q_lora=True, "
        "Tensor? workspace=None, "
        "bool weight_block_major=False"
        ") -> (Tensor, Tensor)");

    m.def(
        "glm_csa_q_prolog_index(Tensor index_weight, Tensor x, Tensor w_qa, "
        "Tensor w_qa_scale, Tensor gamma_q, Tensor w_qb, Tensor w_qb_scale, "
        "int num_heads, float eps, Tensor? workspace, bool weight_block_major)"
        " -> (Tensor, Tensor, Tensor, Tensor)");

    m.def(
        "glm_csa_q_prolog_workspace_bytes("
        "int num_tokens, "
        "int k_a, "
        "int r_dim, "
        "int num_heads, "
        "int head_dim"
        ") -> int");
}

TORCH_LIBRARY_IMPL(cce, PrivateUse1, m) {
    m.impl("glm_csa_q_prolog_index", &cce_q_prolog::glm_csa_q_prolog_index);
    m.impl("glm_csa_q_prolog", &cce_q_prolog::glm_csa_q_prolog_npu);
    m.impl("glm_csa_q_prolog_workspace_bytes", &cce_q_prolog::glm_csa_q_prolog_workspace_bytes);
}

TORCH_LIBRARY_IMPL(cce, CompositeExplicitAutograd, m) {
    m.impl("glm_csa_q_prolog_workspace_bytes", &cce_q_prolog::glm_csa_q_prolog_workspace_bytes);
}

TORCH_LIBRARY_IMPL(cce, Meta, m) {
    m.impl("glm_csa_q_prolog_index", &cce_q_prolog::glm_csa_q_prolog_index);
    m.impl("glm_csa_q_prolog", &cce_q_prolog::glm_csa_q_prolog_meta);
}
