// Plain C/C++ ABI between the Torch adapter, host dispatcher, and bisheng CCE
// variants for the FlashKDA forward operator (Ascend 950 / arch 3510).
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#pragma once

#include <acl/acl.h>

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Runtime bitflags in CceFlashKdaLaunchParams::runtime_flags.
static constexpr uint32_t CCE_FLASH_KDA_FLAG_HAS_STATE_INDICES = 1u << 0;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_STATE_IDX_I64 = 1u << 1;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_HAS_INIT_MASK = 1u << 2;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_STRIDED_STATE = 1u << 3;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_CU_SEQLENS_I32 = 1u << 4;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_OUT_L2_NORMAL = 1u << 5;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_STATE_L2_NORMAL = 1u << 6;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_BETA_PREACTIVATED = 1u << 7;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_GATE_PREACTIVATED = 1u << 8;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_SKIP_QK_L2NORM = 1u << 9;
static constexpr uint32_t CCE_FLASH_KDA_FLAG_OUTPUT_H_FP32 = 1u << 10;

// Compiler-independent launch descriptor (shared by host g++ and bisheng CCE).
struct CceFlashKdaLaunchParams {
    int32_t batch;
    int32_t num_heads;
    int32_t head_dim;
    int32_t num_seqs;
    int64_t total_tokens;
    int64_t total_tiles;
    uint64_t workspace_bytes;
    int32_t num_ai_cores;
    uint32_t t_seq;
    uint32_t t_seq_tiles;

    float scale;
    float lower_bound;

    const void *q;         // [T_total, H, 128] bf16
    const void *k;         // [T_total, H, 128] bf16
    const void *v;         // [T_total, H, 128] bf16
    const void *g;         // [T_total, H, 128] bf16
    const void *beta;      // [T_total, H] bf16
    const float *a_log;    // [H] fp32
    const float *dt_bias;  // [H, 128] fp32

    const void *initial_state;  // [N/pool, H, 128, 128] bf16 or fp32, or nullptr
    void *final_state;          // [N/pool, H, 128, 128] bf16 or fp32, or nullptr
    void *out;                  // [T_total, H, 128] bf16
    const void *cu_seqlens;     // [N + 1] int64 or int32, or nullptr
    uint8_t *workspace;         // uint8 workspace buffer

    int32_t exec_path;       // 0=Auto, 1=Fused, 2=SplitVSliced, 3=Recurrent, 4/5=Bench hooks
    uint32_t runtime_flags;  // Bitmask of CCE_FLASH_KDA_FLAG_*
    aclrtStream stream;

    const void *state_indices;         // [>= N] int32 or int64, or nullptr
    const uint8_t *has_initial_state;  // [>= N] bool/uint8, or nullptr
    int64_t init_state_slot_stride;    // dim-0 element stride when STRIDED_STATE
    int64_t final_state_slot_stride;   // dim-0 element stride when STRIDED_STATE

    void *output_h;                    // [B*NC/total_chunks, H, 128, 128] bf16 or fp32, or nullptr
    float *track_state;                // [N, H, 128, 128] fp32, or nullptr
    const int32_t *track_chunk_idx;    // [N] int32, or nullptr
    const int64_t *seq_chunk_offsets;  // [N] int64, or nullptr
};

uint64_t cce_flash_kda_min_meta_bytes(uint64_t num_chains);

int64_t cce_flash_kda_workspace_size(int64_t total_tokens, int64_t num_heads, int64_t num_seqs, int32_t num_ai_cores,
                                     int32_t exec_path);

aclError cce_launch_flash_kda_fwd(const CceFlashKdaLaunchParams *params, bool has_state_in, bool has_state_out,
                                  bool state_fp32, bool is_varlen);

#ifdef __cplusplus
}
#endif
