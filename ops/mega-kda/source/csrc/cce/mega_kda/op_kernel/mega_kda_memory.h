#pragma once

#include <cstddef>
#include <cstdint>

#include "mega_kda_params.h"
#include "mega_kda_sync.h"

namespace megakda {

// =============================================================================
// 1. Unified Buffer (UB) Static Memory Plans per AIV (Capacity = 256 KB)
//    Frontend (Conv1D+SiLU) and Recurrent (KDA+RMSNorm+Gate) execute in disjoint
//    phases separated by global_sync_all, so they cleanly union at UB offset 0!
// =============================================================================

// Phase 1 UB Plan: Fused Conv1D + SiLU
//   - Double-buffered raw_qkv_fp32[2][64 * 128] = 64 KB (32 KB/slot: up to 64 rows per AIV when
//     DUAL_DST_SPLIT_M splits M=128 in half; for rare odd-sequence tail single-target fallback up
//     to 128 rows, aliases both slots as raw_qkv_full[128 * 128] = 64 KB!).
//   - Double-buffered conv_hist_wb[2][(MAX_S + 3) * 128] BF16: holds [H_orig[0..2], raw_bf16[0..S-1]]
//     so [1 .. S+2] is written directly back to conv_state in ONE 2D DMA!
//   - Double-buffered conv_out[2][MAX_S * 128] BF16: holds SiLU(conv)[0..S-1] for ONE 2D DMA to ws!
//   - conv_w[4 * 128] BF16 (1 KB).
struct alignas(64) ConvUBPlan {
    union {
        alignas(64) float raw_qkv_fp32[2][64u * HEAD_DIM];     // 65,536 B (2 x 32 KB ping-pong L0C->UB)
        alignas(64) float raw_qkv_full[128u * HEAD_DIM];       // 65,536 B (odd-B single-AIV fallback)
        alignas(64) float raw_qkv_gm[2][MAX_S * HEAD_DIM];     // 16,384 B (2 x 8 KB ping-pong GM->UB for v2 Step B!)
    };
    union {
        alignas(64) bf16  conv_w[CONV_K * HEAD_DIM];           //  1,024 B (BF16 single-buffer legacy/Step B)
        alignas(64) bf16  conv_w_pp[2][CONV_K * HEAD_DIM];     //  2,048 B (BF16 double-buffered for self-owned panel Conv1D!)
        alignas(64) float conv_w_f32[CONV_K * HEAD_DIM];       //  2,048 B (FP32 single-buffer legacy/Step B)
        alignas(64) float conv_w_f32_pp[2][CONV_K * HEAD_DIM]; //  4,096 B (FP32 double-buffered for self-owned panel Conv1D!)
    };
    union {
        alignas(64) bf16  conv_hist_wb[2][(MAX_S + 3u) * HEAD_DIM];     //  9,728 B (BF16 conv_state)
        alignas(64) float conv_hist_wb_f32[2][(MAX_S + 3u) * HEAD_DIM]; // 19,456 B (FP32 conv_state)
    };
    alignas(64) bf16 conv_out[2][MAX_S * HEAD_DIM];            //  8,192 B
};
static_assert(sizeof(ConvUBPlan) <= 256u * 1024u, "ConvUBPlan exceeds 256 KB UB!");

// Phase 2 UB Plan: Ping-Pong Algebraic-Fused Recurrent KDA + RMSNorm + OutputGate
//   - state_buf[2][128 * 128] FP32 = 128 KB:
//       Eliminates cannbot's separate 64 KB `state` + 128 KB `snapshot[2]` (192 KB -> 128 KB!),
//       cuts UB state VST writes by 50%, and overlaps MTE3(snapshot t) 100% with PIPE_V(token t+1)
//       AND overlaps MTE3(final snapshot item i) 100% with MTE2(init state item i+1)!
//   - Double-buffered per-item inputs io[2]: Q, K, V, decay, gate ([MAX_S, 128] BF16) + beta ([MAX_S, 32] BF16)
//   - Double-buffered y_gated[2][MAX_S * 128] BF16 (overlaps MTE3 write to ws_q with next item!)
//   - Persistent norm_gamma[128] FP32 (loaded ONCE per kernel invocation!)
//   - Double-buffered dt_bias[2][128] FP32
//   - Scratch vectors: kv_buf[128], sq_buf[128], delta_buf[128] FP32
struct alignas(64) RecItemIO {
    alignas(64) bf16 q[MAX_S * HEAD_DIM];         // 4,096 B
    alignas(64) bf16 k[MAX_S * HEAD_DIM];         // 4,096 B
    alignas(64) bf16 v[MAX_S * HEAD_DIM];         // 4,096 B
    alignas(64) bf16 decay[MAX_S * HEAD_DIM];     // 4,096 B
    alignas(64) bf16 gate[MAX_S * HEAD_DIM];      // 4,096 B
    alignas(64) bf16 beta[MAX_S * FRACTAL_W];     //   512 B (16-head slice [h & ~15 .. +15], N-agnostic! Saves 3 KB UB!)
    alignas(64) float dt_bias[HEAD_DIM];          //   512 B
};

static constexpr uint32_t REPLAY_CHUNK = 8u;  // 8 steps per contiguous DMA burst (S=8 in 1 shot!)

struct alignas(64) ReplayBatch8 {
    alignas(64) bf16  rawk[REPLAY_CHUNK * HEAD_DIM];  // 2,048 B
    alignas(64) bf16  rawv[REPLAY_CHUNK * HEAD_DIM];  // 2,048 B
    alignas(64) float g[REPLAY_CHUNK * HEAD_DIM];     // 4,096 B
};

struct alignas(64) RecurrentUBPlan {
    alignas(64) float state_buf[3][HEAD_DIM * HEAD_DIM]; // 196,608 B (192 KB 3-buffer ring: ping-pong cur/alt + prefetch next item!)
    alignas(64) RecItemIO io[2];                         //  46,080 B (2 x 23 KB double-buffered!)
    alignas(64) bf16 y_gated[2][MAX_S * HEAD_DIM];       //   8,192 B (2 x 4 KB double-buffered!)
    alignas(64) float norm_gamma[HEAD_DIM];              //     512 B (resident across all items!)
    alignas(64) float kv_buf[HEAD_DIM];                  //     512 B
    alignas(64) float sq_buf[HEAD_DIM];                  //     512 B
    alignas(64) float delta_buf[HEAD_DIM];               //     512 B
    alignas(64) float beta_act[VEC_F32];                 //     256 B (64 floats for aligned store!)
    union {
        alignas(64) ReplayBatch8 replay_in;              //   8,192 B (Phase R contiguous chunk load)
        alignas(64) float replay_g_out[MAX_S * HEAD_DIM];//   8,192 B (Phase V FP32 log-decay output)
    };
    alignas(64) float replay_beta_in[VEC_F32];           //     256 B (up to 64 replay step betas!)
    alignas(64) uint8_t yg_scale[2][64u];                //     128 B (2 x 64 B ping-pong MXFP8 y_gated E8M0 scales!)
};
static_assert(sizeof(RecurrentUBPlan) <= 256u * 1024u, "RecurrentUBPlan exceeds 256 KB UB!");
static_assert(sizeof(ConvUBPlan) <= offsetof(RecurrentUBPlan, norm_gamma),
              "ConvUBPlan must not overlap persistent RecurrentUBPlan::norm_gamma!");
// Total RecurrentUBPlan = 261,760 B (255.625 KB) <= 256 KB!

// Standalone multi-layer CommitReplaySSM UB plan (3-buffer state ring + double-buffered 8-step replay IO)
struct alignas(64) CommitReplayUBPlan {
    alignas(64) float state_buf[3][HEAD_DIM * HEAD_DIM]; // 196,608 B (192 KB 3-buffer ring: cur + track/commit + next prefetch!)
    alignas(64) ReplayBatch8 replay_in[2];               //  16,384 B (2 x 8 KB double-buffered!)
    alignas(64) float beta_in[2][VEC_F32];               //     512 B (2 x 256 B!)
    alignas(64) float kv_buf[HEAD_DIM];                  //     512 B
    alignas(64) float delta_buf[HEAD_DIM];               //     512 B
};
static_assert(sizeof(CommitReplayUBPlan) <= 256u * 1024u, "CommitReplayUBPlan exceeds 256 KB UB!");
// Total CommitReplayUBPlan = 214,528 B (209.50 KB) <= 256 KB!

// =============================================================================
// 2. AIC On-Chip Buffer Layouts: L1 (512 KB), L0A (64 KB), L0B (64 KB), L0C (256 KB)
// =============================================================================
struct CubeMem {
    static constexpr uint64_t L1_CAPACITY  = 512ull * 1024ull;
    static constexpr uint64_t L0A_CAPACITY = 64ull * 1024ull;
    static constexpr uint64_t L0B_CAPACITY = 64ull * 1024ull;
    static constexpr uint64_t L0C_CAPACITY = 256ull * 1024ull;

    // General GEMM double-buffered L0A / L0B / L0C
    static constexpr uint64_t L0A_SLOT_BYTES = 32ull * 1024ull;  // 2 x 32 KB = 64 KB
    static constexpr uint64_t L0B_SLOT_BYTES = 32ull * 1024ull;  // 2 x 32 KB = 64 KB
    static constexpr uint64_t L0C_SLOT_BYTES = 128ull * 1024ull; // 2 x 128 KB = 256 KB (fits [128,256] or [64,384] f32!)

    // General GEMM L1 layout (KC = 256, max M = 128, max N = 256):
    //   A_l1[2]: 2 x (128 * 256 * 2B = 64 KB) = 128 KB
    //   B_l1[2]: 2 x (256 * 256 * 2B = 128 KB) = 256 KB
    //   Total = 384 KB <= 512 KB!
    // For N = 384 with ANY M <= 128 (full M128 x N384 double-buffered KC=256!):
    //   A_l1[2]: 2 x (128 * 256 * 2B = 64 KB)  = 128 KB  [0 .. 128 KB)
    //   B_l1[2]: 2 x (384 * 256 * 2B = 192 KB) = 384 KB  [128 .. 512 KB)
    //   Total = 512 KB EXACT <= 512 KB!
    static constexpr uint64_t GEMM_A_L1_OFF_0    = 0ull;
    static constexpr uint64_t GEMM_A_L1_OFF_1    = 64ull * 1024ull;
    static constexpr uint64_t GEMM_B_L1_OFF_0    = 128ull * 1024ull;
    static constexpr uint64_t GEMM_B_L1_OFF_1    = 256ull * 1024ull;  // used for N <= 256 (128 KB/slot)

    static constexpr uint64_t GEMM384_A_L1_OFF_0 = 0ull;
    static constexpr uint64_t GEMM384_A_L1_OFF_1 = 64ull * 1024ull;
    static constexpr uint64_t GEMM384_B_L1_OFF_0 = 128ull * 1024ull;
    static constexpr uint64_t GEMM384_B_L1_OFF_1 = 320ull * 1024ull;  // 192 KB/slot, ends at 512 KB EXACT!

    // Fused Aux (Beta + Fa -> L1 -> Fb) L1 Layout (supports full N_pad <= 96, exact 512 KB!):
    //   A_l1[2]      : 2 x (128 * 256 * 2B = 64 KB) = 128 KB   [0   .. 128 KB)
    //   W_fa_l1[2]   : 2 x (128 * 256 * 2B = 64 KB) = 128 KB   [128 .. 256 KB)
    //   W_beta_l1[2] : 2 x (96  * 256 * 2B = 48 KB) =  96 KB   [256 .. 352 KB)
    //   Fa_res_l1    : 128 * 128 * 2B               =  32 KB   [352 .. 384 KB)  (resident BF16 NZ!)
    //   W_fb_l1[2]   : 2 x (256 * 128 * 2B = 64 KB) = 128 KB   [384 .. 512 KB)
    //   Total = 512 KB EXACT <= 512 KB!
    static constexpr uint64_t AUX_A_L1_OFF_0    = 0ull;
    static constexpr uint64_t AUX_A_L1_OFF_1    = 64ull * 1024ull;
    static constexpr uint64_t AUX_WFA_L1_OFF_0  = 128ull * 1024ull;
    static constexpr uint64_t AUX_WFA_L1_OFF_1  = 192ull * 1024ull;
    static constexpr uint64_t AUX_WB_L1_OFF_0   = 256ull * 1024ull;
    static constexpr uint64_t AUX_WB_L1_OFF_1   = 304ull * 1024ull;
    static constexpr uint64_t AUX_FA_RES_L1_OFF = 352ull * 1024ull;
    static constexpr uint64_t AUX_WFB_L1_OFF_0  = 384ull * 1024ull;
    static constexpr uint64_t AUX_WFB_L1_OFF_1  = 448ull * 1024ull;

    // Fused Aux L0C Layout (256 KB):
    //   L0C_FA   : [128, 128] FP32 = 64 KB [0  ..  64 KB)
    //   L0C_BETA : [128, 96]  FP32 = 48 KB [64 .. 112 KB) (supports N_pad <= 96!)
    //   L0C_FB[2]: 2 x [128, 256] FP32 = 256 KB [0 .. 256 KB) AFTER Fa & Beta FixPipe!
    static constexpr uint64_t AUX_L0C_FA_OFF    = 0ull;
    static constexpr uint64_t AUX_L0C_BETA_OFF  = 64ull * 1024ull;

    // L1-Resident Weight O_proj (for TP16 P <= 768, N_col=256 => W_o tile <= 256*768*2 = 384 KB!):
    //   A_l1[2]      : 2 x (128 * 256 * 2B = 64 KB) = 128 KB   [0 .. 128 KB)
    //   W_o_resident : 256 * P * 2B        <= 384 KB           [128 .. 512 KB)
    //   Total <= 512 KB EXACT!
    static constexpr uint64_t OPROJ_RES_A_OFF_0 = 0ull;
    static constexpr uint64_t OPROJ_RES_A_OFF_1 = 64ull * 1024ull;
    static constexpr uint64_t OPROJ_RES_W_OFF   = 128ull * 1024ull;

    // Weight-Stationary Dual-M GEMM L1 Layout (M_batch = 2, N_tile <= 256, KC = 256, KS = 64):
    //   B_l1[2]    : 2 x (256 * 256 * 2B = 128 KB) = 256 KB   [0 .. 256 KB)
    //   A_pair[0]  : 2 x (128 * 256 * 2B =  64 KB) = 128 KB   [256 .. 384 KB)
    //   A_pair[1]  : 2 x (128 * 256 * 2B =  64 KB) = 128 KB   [384 .. 512 KB)
    //   Total = 512 KB EXACT!
    static constexpr uint64_t MM2_B_L1_OFF_0    = 0ull;
    static constexpr uint64_t MM2_B_L1_OFF_1    = 128ull * 1024ull;
    static constexpr uint64_t MM2_A0_L1_OFF_0   = 256ull * 1024ull;
    static constexpr uint64_t MM2_A1_L1_OFF_0   = 320ull * 1024ull;
    static constexpr uint64_t MM2_A0_L1_OFF_1   = 384ull * 1024ull;
    static constexpr uint64_t MM2_A1_L1_OFF_1   = 448ull * 1024ull;

    // Weight-Stationary Quad-M GEMM L1 Layout (M_batch = 4, N_tile = 128, KC = 256, KS = 64):
    //   B_l1[2]    : 2 x (128 * 256 * 2B =  64 KB) = 128 KB   [0 .. 128 KB)
    //   A_pair[0]  : 2 x (128 * 256 * 2B =  64 KB) = 128 KB   [128 .. 256 KB)
    //   A_pair[1]  : 2 x (128 * 256 * 2B =  64 KB) = 128 KB   [256 .. 384 KB)
    //   Total = 384 KB <= 512 KB!
    static constexpr uint64_t MM4_B_L1_OFF_0    = 0ull;
    static constexpr uint64_t MM4_B_L1_OFF_1    = 64ull * 1024ull;
    static constexpr uint64_t MM4_A0_L1_OFF_0   = 128ull * 1024ull;
    static constexpr uint64_t MM4_A1_L1_OFF_0   = 192ull * 1024ull;
    static constexpr uint64_t MM4_A0_L1_OFF_1   = 256ull * 1024ull;
    static constexpr uint64_t MM4_A1_L1_OFF_1   = 320ull * 1024ull;

    // MXFP8 GEMM L1 Layout (fp8_e4m3fn 1B + e8m0 scale 1B/32 elems, C0=32):
    //   1) N <= 256, KC = 512 (396 KB <= 512 KB):
    //      A_l1[2]  : 2 x (128 * 512 * 1B =  64 KB) = 128 KB  [0   .. 128 KB)
    //      B_l1[2]  : 2 x (256 * 512 * 1B = 128 KB) = 256 KB  [128 .. 384 KB)
    //      SA_l1[2] : 2 x (128 *  16 * 1B =   2 KB) =   4 KB  [384 .. 388 KB)
    //      SB_l1[2] : 2 x (256 *  16 * 1B =   4 KB) =   8 KB  [388 .. 396 KB)
    static constexpr uint64_t MX_A_L1_OFF_0     = 0ull;
    static constexpr uint64_t MX_A_L1_OFF_1     = 64ull * 1024ull;
    static constexpr uint64_t MX_B_L1_OFF_0     = 128ull * 1024ull;
    static constexpr uint64_t MX_B_L1_OFF_1     = 256ull * 1024ull;
    static constexpr uint64_t MX_SA_L1_OFF_0    = 384ull * 1024ull;
    static constexpr uint64_t MX_SA_L1_OFF_1    = 386ull * 1024ull;
    static constexpr uint64_t MX_SB_L1_OFF_0    = 388ull * 1024ull;
    static constexpr uint64_t MX_SB_L1_OFF_1    = 392ull * 1024ull;

    //   2) N <= 384, KC = 448 (464 KB <= 512 KB; 7168 = 16 * 448 exact!):
    //      A_l1[2]  : 2 x (128 * 448 * 1B =  56 KB) = 112 KB  [0   .. 112 KB)
    //      B_l1[2]  : 2 x (384 * 448 * 1B = 168 KB) = 336 KB  [112 .. 448 KB)
    //      SA_l1[2] : 2 x (128 *  14 * 1B <=  2 KB) =   4 KB  [448 .. 452 KB)
    //      SB_l1[2] : 2 x (384 *  14 * 1B <=  6 KB) =  12 KB  [452 .. 464 KB)
    static constexpr uint64_t MX384_A_L1_OFF_0  = 0ull;
    static constexpr uint64_t MX384_A_L1_OFF_1  = 56ull * 1024ull;
    static constexpr uint64_t MX384_B_L1_OFF_0  = 112ull * 1024ull;
    static constexpr uint64_t MX384_B_L1_OFF_1  = 280ull * 1024ull;
    static constexpr uint64_t MX384_SA_L1_OFF_0 = 448ull * 1024ull;
    static constexpr uint64_t MX384_SA_L1_OFF_1 = 450ull * 1024ull;
    static constexpr uint64_t MX384_SB_L1_OFF_0 = 452ull * 1024ull;
    static constexpr uint64_t MX384_SB_L1_OFF_1 = 458ull * 1024ull;

    //   3) Dual-M MXFP8 (M_batch = 2, N <= 256, KC = 448 -> 464 KB <= 512 KB):
    //      B_l1[2]   : 2 x (256 * 448 * 1B = 112 KB) = 224 KB  [0   .. 224 KB)
    //      A0_l1[2]  : 2 x (128 * 448 * 1B =  56 KB) = 112 KB  [224 .. 336 KB)
    //      A1_l1[2]  : 2 x (128 * 448 * 1B =  56 KB) = 112 KB  [336 .. 448 KB)
    //      SB_l1[2]  : 2 x (256 *  14 * 1B <=  4 KB) =   8 KB  [448 .. 456 KB)
    //      SA0_l1[2] : 2 x (128 *  14 * 1B <=  2 KB) =   4 KB  [456 .. 460 KB)
    //      SA1_l1[2] : 2 x (128 *  14 * 1B <=  2 KB) =   4 KB  [460 .. 464 KB)
    static constexpr uint64_t MX2_B_L1_OFF_0    = 0ull;
    static constexpr uint64_t MX2_B_L1_OFF_1    = 112ull * 1024ull;
    static constexpr uint64_t MX2_A0_L1_OFF_0   = 224ull * 1024ull;
    static constexpr uint64_t MX2_A0_L1_OFF_1   = 280ull * 1024ull;
    static constexpr uint64_t MX2_A1_L1_OFF_0   = 336ull * 1024ull;
    static constexpr uint64_t MX2_A1_L1_OFF_1   = 392ull * 1024ull;
    static constexpr uint64_t MX2_SB_L1_OFF_0   = 448ull * 1024ull;
    static constexpr uint64_t MX2_SB_L1_OFF_1   = 452ull * 1024ull;
    static constexpr uint64_t MX2_SA0_L1_OFF_0  = 456ull * 1024ull;
    static constexpr uint64_t MX2_SA0_L1_OFF_1  = 458ull * 1024ull;
    static constexpr uint64_t MX2_SA1_L1_OFF_0  = 460ull * 1024ull;
    static constexpr uint64_t MX2_SA1_L1_OFF_1  = 462ull * 1024ull;
};

template <typename T>
__aicore__ inline __ubuf__ T* ub_ptr(uint64_t byte_off) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __cbuf__ T* l1_ptr(uint64_t byte_off) {
    return reinterpret_cast<__cbuf__ T*>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __ca__ T* l0a_ptr(uint64_t byte_off) {
    return reinterpret_cast<__ca__ T*>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __cb__ T* l0b_ptr(uint64_t byte_off) {
    return reinterpret_cast<__cb__ T*>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __cc__ T* l0c_ptr(uint64_t byte_off) {
    return reinterpret_cast<__cc__ T*>(static_cast<uintptr_t>(byte_off));
}

}  // namespace megakda
