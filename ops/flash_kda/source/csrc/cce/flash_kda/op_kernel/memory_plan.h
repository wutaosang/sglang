#pragma once

#include <cstddef>
#include <cstdint>

#include "config.h"
#include "params.h"
#include "platform.h"

namespace kda_ascend {

// Bank-conflict-free NZ row strides in UB (256 KB UB = 64 banks x 32B):
// Adding +1 32B fractal row makes block_stride coprime to 64 banks (gcd(65,64)=1,
// gcd(33,64)=1), eliminating the 8-way / 4-way VSSTB.b16 UB bank stalls.
static constexpr uint32_t KDA_NZ_STRIDE64 = KDA_CHUNK + 1u;       // 65
static constexpr uint32_t KDA_NZ_STRIDE32 = KDA_CHUNK_HALF + 1u;  // 33

// =============================================================================
// 1. Unified Buffer (UB) Memory Plan per AIV core (Capacity = 256 KB)
//    Dedicated bank-conflict-free staging buffers decouple PIPE_V from PIPE_MTE3:
//      - Gram inputs use u_init_fp32 (main_pair), inv_pair_nz (inv_pair), pack_nz_stage (bl_pair)
//      - WY & Recurrence packing uses dedicated wy_pair_nz & rec_pair_nz
//      - StateUpdate uses dedicated h_bf16 (zero alias with GramPack!)
//      - tril(A_qk) uses dedicated aqk_nz_stage
//      - state_init_stage_fp32 aliases {g_cumsum_fp32, wy_pair_nz} (33 KB >= 32 KB)
//        so chain N+1's initial_state GM->UB load overlaps 100% with chain N's
//        final_state UB->GM store from rec_io_fp32!
// =============================================================================
struct UnifiedBufferMemoryPlan {
    // Persistent State (48.25 KB)
    alignas(64) float h_fp32[8 * KDA_D_HALF * FRACTAL_W];      // 32,768 B ([V_SLICE/16][64][16])
    alignas(64) bf16 h_bf16[8 * KDA_NZ_STRIDE64 * FRACTAL_W];  // 16,640 B (dedicated to StateUpdate!)

    // Double-buffered GM -> UB DMA inputs (64 KB, strictly isolated per slot 0/1)
    alignas(64) bf16 q_in[2][KDA_CHUNK * KDA_D_HALF];  // 16,384 B
    alignas(64) bf16 k_in[2][KDA_CHUNK * KDA_D_HALF];  // 16,384 B
    alignas(64) bf16 g_in[2][KDA_CHUNK * KDA_D_HALF];  // 16,384 B
    alignas(64) bf16 v_in[2][KDA_CHUNK * KDA_D_HALF];  // 16,384 B

    // Gate cumsum FP32 + Dedicated non-blocking WY / Recurrence / Gram-Inv / A_qk NZ staging (68.75 KB)
    union {
        struct {
            alignas(64) float g_cumsum_fp32[KDA_CHUNK * KDA_D_HALF];       // 16,384 B
            alignas(64) bf16 wy_pair_nz[8 * KDA_NZ_STRIDE64 * FRACTAL_W];  // 16,640 B ([8][65][16] BF16)
        };
        alignas(64) float state_init_stage_fp32[KDA_D * KDA_D_HALF];  // 32,768 B (chain init staging)
    };
    alignas(64) bf16 rec_pair_nz[8 * KDA_NZ_STRIDE64 * FRACTAL_W];  // 16,640 B ([8][65][16] BF16)
    alignas(64) bf16 aqk_nz_stage[4 * KDA_CHUNK_HALF * FRACTAL_W];  //  4,096 B ([4][32][16] BF16)

    // Strictly causal union (16,640 B):
    //   - inv_pair_nz is written on PIPE_V and drained UB->L1 BEFORE AIV_PRE_IN_READY;
    //   - gram_akk_fp32 & gram_aqk_fp32 are written by AIC AFTER AIV_PRE_IN_READY and
    //     consumed by inv16 + tril_aqk BEFORE next chunk's inv_pair_nz is written.
    union {
        alignas(64) bf16 inv_pair_nz[8 * KDA_NZ_STRIDE64 * FRACTAL_W];  // 16,640 B ([8][65][16] BF16)
        struct {
            alignas(64) float gram_akk_fp32[KDA_CHUNK_HALF * KDA_CHUNK];  //  8,192 B
            alignas(64) float gram_aqk_fp32[KDA_CHUNK_HALF * KDA_CHUNK];  //  8,192 B
        };
    };
    alignas(64) float work_32x32[KDA_CHUNK_HALF * KDA_CHUNK_HALF];  //  4,096 B

    // Padded NZ pair_a buffer [8][65][16] BF16 (16,640 B = 4,160 floats)
    alignas(64) float u_init_fp32[(8 * KDA_NZ_STRIDE64 * FRACTAL_W) / 2];  // 16,640 B

    // Non-overlapping Recurrence & State-Store scratch (32 KB)
    alignas(64) float rec_io_fp32[KDA_D_HALF * KDA_D];  // 32,768 B

    // Padded 32-row NZ staging [8][33][16] BF16 (8,448 B) & Beta DMA staging (8 KB)
    // For H <= 32, beta_stage is split into 2 slots of 2,048 bf16 (0 and +2048).
    alignas(64) bf16 pack_nz_stage[8 * KDA_NZ_STRIDE32 * FRACTAL_W];  //  8,448 B
    alignas(64) bf16 beta_stage[KDA_CHUNK * 64];                      //  8,192 B

    // Scalar/small vector mailboxes & double-buffered dt_bias + 1 KB FP32 -L_off scratch (4 KB)
    alignas(64) float beta_act[2][KDA_CHUNK];       //    512 B
    alignas(64) float g_total_exp[2][KDA_D_HALF];   //    512 B
    alignas(64) float qk_norm_sq[2 * KDA_CHUNK];    //    512 B
    alignas(64) float qk_norm_peer[2 * KDA_CHUNK];  //    512 B
    alignas(64) float q_norm_inv[KDA_CHUNK];        //    256 B
    alignas(64) float k_norm_inv[KDA_CHUNK];        //    256 B
    alignas(64) float dt_bias_ub[2][KDA_D_HALF];    //    512 B
    alignas(64) uint8_t vf_scratch[1024];           //  1,024 B (256 FP32 -L_off)
};

static_assert(sizeof(UnifiedBufferMemoryPlan) <= 256 * 1024, "UB allocation exceeds 256 KB!");

// =============================================================================
// 2. L1 Memory Plan shared between AIC & 2 AIVs (Capacity = 512 KB)
//    Double-buffered s_t[2] enables zero-stall overlap of StateUpdate(c) with
//    AIC Gram(c+1) & Recurrence(c)!
// =============================================================================
struct L1RecurrenceSlot {
    alignas(64) bf16 a_qk[KDA_CHUNK * KDA_CHUNK];  //  8,192 B ([4][64][16] NZ)
    alignas(64) bf16 q_dec[KDA_CHUNK * KDA_D];     // 16,384 B ([8][64][16] NZ)
    alignas(64) bf16 k_res_t[KDA_D * KDA_CHUNK];   // 16,384 B ([4][128][16] NZ, logical [128(K), 64(T)])
    alignas(64) bf16 neg_w[KDA_CHUNK * KDA_D];     // 16,384 B ([8][64][16] NZ, INV @ (-beta*K_dec))
};
static_assert(sizeof(L1RecurrenceSlot) == KdaWorkspaceOffsets::TILE_K1_AIC_BUNDLE_BYTES);

struct L1PrecomputeScratch {
    // Shared-anchor gate-scaled matrices for lower-triangular A_kk and A_qk (72 KB)
    alignas(64) bf16 q_main[KDA_CHUNK * KDA_D];         // 16,384 B ([8][64][16] NZ, rows 0..31@15.5, 32..63@47.5)
    alignas(64) bf16 k_main[KDA_CHUNK * KDA_D];         // 16,384 B ([8][64][16] NZ)
    alignas(64) bf16 k_inv_main[KDA_CHUNK * KDA_D];     // 16,384 B ([8][64][16] NZ)
    alignas(64) bf16 q_bl[KDA_CHUNK_HALF * KDA_D];      //  8,192 B ([8][32][16] NZ, rows 32..63 @ 31.5)
    alignas(64) bf16 k_bl[KDA_CHUNK_HALF * KDA_D];      //  8,192 B ([8][32][16] NZ, rows 32..63 @ 31.5)
    alignas(64) bf16 k_inv_bl[KDA_CHUNK_HALF * KDA_D];  //  8,192 B ([8][32][16] NZ, rows  0..31 @ 31.5)

    // Pre-Decoupled WY inputs & 16->32->64 block-diagonal WY scratch (66 KB)
    alignas(64) bf16 neg_k_beta[KDA_CHUNK * KDA_D];             // 16,384 B ([8][64][16] NZ)
    alignas(64) bf16 v_beta[KDA_CHUNK * KDA_D];                 // 16,384 B ([8][64][16] NZ)
    alignas(64) bf16 b_diag64[KDA_CHUNK * KDA_CHUNK];           //  8,192 B ([4][64][16] NZ, [[B_top,0],[0,B_bot]])
    alignas(64) bf16 b_bot[KDA_CHUNK_HALF * KDA_CHUNK_HALF];    //  2,048 B ([2][32][16] NZ)
    alignas(64) bf16 neg_l21[KDA_CHUNK_HALF * KDA_CHUNK_HALF];  //  2,048 B ([2][32][16] NZ)
    alignas(64) bf16 neg_l_diag16[2 * FRACTAL_ELEMS];           //  1,024 B ([0]: -L10, [1]: -L32)
    alignas(64) bf16 tmp_16x2[2 * FRACTAL_ELEMS];               //  1,024 B ([0]: T10,  [1]: T32)
    alignas(64) bf16 t21_pad64[KDA_CHUNK * KDA_CHUNK_HALF];     //  4,096 B ([2][64][16] NZ, [[0],[T21]])
    alignas(64) bf16 upre_top[KDA_CHUNK_HALF * KDA_D];          //  8,192 B ([8][32][16] NZ)
    alignas(64) bf16 negw_top[KDA_CHUNK_HALF * KDA_D];          //  8,192 B ([8][32][16] NZ)
};
static_assert(sizeof(L1PrecomputeScratch) >= 65536, "Stage 2 K2 expects >= 64 KB in L1.pre!");

struct L1MemoryPlan {
    alignas(64) L1RecurrenceSlot slots[2];      // 114,688 B (double-buffered across chunks)
    alignas(64) bf16 s_t[2][KDA_D * KDA_D];     //  65,536 B (double-buffered [2][V_SLICE/16][128(K)][16(V)] NZ)
    alignas(64) bf16 v_new[KDA_CHUNK * KDA_D];  //  16,384 B ([V_SLICE/16][64(T)][16(V)] NZ)
    alignas(64) L1PrecomputeScratch pre[2];     // 278,528 B (double-buffered across chunks!)
};

static_assert(sizeof(L1MemoryPlan) <= 512 * 1024, "L1 allocation exceeds 512 KB!");

// =============================================================================
// 3. L0A / L0B / L0C Buffer Offset Constants (strictly non-overlapping in Wave 1!)
// =============================================================================
struct L0MemoryOffsets {
    static constexpr uint32_t L0A_PING_BYTES = 32 * 1024;
    static constexpr uint32_t L0B_PING_BYTES = 32 * 1024;

    // Precompute L0C [0 .. 96 KB)
    static constexpr uint32_t L0C_AKK_OFFSET = 0;        // 16,384 B ([64, 64] fp32)
    static constexpr uint32_t L0C_AQK_OFFSET = 16384;    // 16,384 B ([64, 64] fp32)
    static constexpr uint32_t L0C_UINIT_OFFSET = 32768;  // 32,768 B ([64, 128] fp32)
    static constexpr uint32_t L0C_NEGW_OFFSET = 65536;   // 32,768 B ([64, 128] fp32)

    // Recurrence L0C [96 KB .. 224 KB) + Disjoint 32x32 T21 L0C [224 KB .. 228 KB)
    static constexpr uint32_t L0C_NEGWS_OFFSET = 98304;  // 32,768 B ([64, <=128] fp32)
    static constexpr uint32_t L0C_O_OFFSET = 131072;     // 32,768 B ([64, <=128] fp32)
    static constexpr uint32_t L0C_DST_OFFSET = 163840;   // 65,536 B ([128, <=128] fp32)
    static constexpr uint32_t L0C_INV_TMP_OFF = 229376;  //  4,096 B ([32, 32] fp32, disjoint from UINIT/NEGW!)
    static constexpr uint32_t L0C_TOTAL_USED = 233472;   // 228 KB <= 256 KB
};
static_assert(L0MemoryOffsets::L0C_TOTAL_USED <= 256 * 1024);

// =============================================================================
// 4. CrossCore Synchronization Flags (strictly < 16 per direction)
// =============================================================================
struct CrossCoreFlags {
    // AIV -> AIC (mode=4)
    static constexpr uint32_t AIV_PRE_IN_READY = 0;  // [2] (0, 1) Gram inputs ready in L1.pre[slot]
    static constexpr uint32_t AIV_INV_READY = 2;     // [2] (2, 3) inv16 & WY inputs ready in L1.pre[slot]
    static constexpr uint32_t AIV_STATE_READY = 4;   // [2] (4, 5) S_T updated in L1.s_t[st_slot]
    static constexpr uint32_t AIV_AQK_READY = 6;     // [2] (6, 7) tril(A_qk) ready in L1.slots[slot]
    static constexpr uint32_t AIV_REC_IN_READY = 8;  // [2] (8, 9) WY/Rec panels ready in L1.pre & L1.slots

    // AIC -> AIV (mode=4)
    static constexpr uint32_t AIC_GRAM_READY = 0;        // [2] (0, 1) A_kk & A_qk written to UB for slot
    static constexpr uint32_t AIC_UINIT_READY_BASE = 2;  // [2] (2, 3) u_init[ch] ready in UB
    static constexpr uint32_t AIC_NEGWS_READY = 4;       // neg_W_S written to UB
    static constexpr uint32_t AIC_DST_READY = 5;         // Delta_S_T written to UB
    static constexpr uint32_t AIC_O_STORE_DONE = 6;      // O FixPipe finished
    static constexpr uint32_t AIC_PRE_L1_DONE = 7;       // [2] (7, 8) AIC finished reading L1.pre[slot]
    static constexpr uint32_t AIC_STAGE2_PREFETCH = 9;   // [2] (9, 10)
    static constexpr uint32_t AIC_AQK_UB_READY = 11;     // [2] (11, 12) A_qk written to UB
};

// =============================================================================
// 5. Intra-Core Subblock Barrier IDs & Shared SSBUF (16 KB)
// =============================================================================
struct SubblockBarriers {
    static constexpr int64_t L2NORM_EXCHANGE = 0;
};

struct SharedSsbuf {
    float norm_sq[2][2][2][KDA_CHUNK];  // [ch][aiv_id 0..1][0=q, 1=k][64] = 2,048 B
};
static_assert(sizeof(SharedSsbuf) <= 16 * 1024);

template <typename T>
__aicore__ inline __ubuf__ T *ub_offset_ptr(uint64_t byte_off)
{
    return reinterpret_cast<__ubuf__ T *>(static_cast<uintptr_t>(byte_off));
}

__aicore__ inline __ubuf__ bf16 *u_init_split_bf16_ptr(__ubuf__ UnifiedBufferMemoryPlan &ub, uint32_t slot)
{
    return reinterpret_cast<__ubuf__ bf16 *>(ub.u_init_fp32) + static_cast<uint64_t>(slot) * (KDA_CHUNK_HALF * KDA_D);
}

__aicore__ inline __ubuf__ bf16 *u_init_pair_nz_ptr(__ubuf__ UnifiedBufferMemoryPlan &ub)
{
    return reinterpret_cast<__ubuf__ bf16 *>(ub.u_init_fp32);
}

__aicore__ inline __ubuf__ bf16 *pair_b_nz_ptr(__ubuf__ UnifiedBufferMemoryPlan &ub)
{
    return ub.inv_pair_nz;
}

template <typename T>
__aicore__ inline __cbuf__ T *l1_offset_ptr(uint64_t byte_off)
{
    return reinterpret_cast<__cbuf__ T *>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __ca__ T *l0a_offset_ptr(uint64_t byte_off)
{
    return reinterpret_cast<__ca__ T *>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __cb__ T *l0b_offset_ptr(uint64_t byte_off)
{
    return reinterpret_cast<__cb__ T *>(static_cast<uintptr_t>(byte_off));
}

template <typename T>
__aicore__ inline __cc__ T *l0c_offset_ptr(uint64_t byte_off)
{
    return reinterpret_cast<__cc__ T *>(static_cast<uintptr_t>(byte_off));
}

}  // namespace kda_ascend
