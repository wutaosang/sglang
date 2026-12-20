#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Query required device workspace size in bytes for glm_csa_q_prolog_launch_cce.
// Workspace holds intermediate Stage 1/2/3 buffers (x_fp8, x_sf, z_lora, ql_fp8, ql_sf)
// and only includes q_raw on the generic fallback path (head_dim != 512).
uint64_t glm_csa_q_prolog_workspace_bytes_cce(
    int64_t num_tokens,
    uint32_t k_a,
    uint32_t r_dim,
    uint32_t num_heads,
    uint32_t head_dim);

// Pure C ABI entry point for Interface 3 (GLM-CSA Q-Path Full 12-op Prolog):
//   x          : [T, K_a] BF16 contiguous
//   w_qa       : [R, K_a] FP8_E4M3FN physical row-major contiguous
//   w_qa_sf    : [R, K_a / 64, 2] FP8_E8M0 physical row-major contiguous (uint8/int16 view)
//   gamma_q    : [R] BF16 contiguous
//   w_qb       : [H*D, R] FP8_E4M3FN physical row-major contiguous
//   w_qb_sf    : [H*D, R / 64, 2] FP8_E8M0 physical row-major contiguous
//   q_gamma    : Optional [D] BF16 contiguous (nullptr for GLM-CSA unweighted UnitRmsNorm)
//   q_out      : [T, H, D] BF16 contiguous
//   q_lora_out : Optional [T, R] BF16 contiguous (required by GlmCsaIndexer when non-null)
//   workspace  : Device buffer with >= glm_csa_q_prolog_workspace_bytes_cce(...) bytes
void glm_csa_q_prolog_launch_cce(
    void* stream,
    const void* x,
    const void* w_qa,
    const void* w_qa_sf,
    const void* gamma_q,
    const void* w_qb,
    const void* w_qb_sf,
    const void* q_gamma,
    void* q_out,
    void* q_lora_out,
    void* workspace,
    int64_t num_tokens,
    uint32_t k_a,
    uint32_t r_dim,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps_lora,
    float eps_q,
    bool w_qb_block_major);

void glm_csa_q_prolog_launch_index_cce(
    void* stream,
    const void* x,
    const void* w_qa,
    const void* w_qa_sf,
    const void* gamma_q,
    const void* w_qb,
    const void* w_qb_sf,
    const void* q_gamma,
    void* q_out,
    void* q_lora_out,
    void* workspace,
    int64_t num_tokens,
    uint32_t k_a,
    uint32_t r_dim,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps_lora,
    float eps_q,
    bool w_qb_block_major,
    const void* index_weight,
    void* index_q,
    void* index_sf);

#ifdef __cplusplus
}  // extern "C"
#endif
