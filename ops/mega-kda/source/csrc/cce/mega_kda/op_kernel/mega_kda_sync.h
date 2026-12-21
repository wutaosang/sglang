#pragma once

#include <cstdint>

#include <acl/acl.h>
#include <kernel_operator.h>
#include <c_api/asc_simd.h>

namespace megakda {

using bf16 = bfloat16_t;
using fp8  = fp8_e4m3fn_t;
using e8m0 = fp8_e8m0_t;

__aicore__ inline constexpr uint32_t dev_ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

__aicore__ inline constexpr uint32_t dev_ceil_align(uint32_t a, uint32_t b) {
    return ((a + b - 1u) / b) * b;
}

// =============================================================================
// Hardware Cross-Core & Intra-Core Synchronization for Ascend 950 (dav-3510)
//
// Flag allocation (strictly < 16 per direction; AIV1 uses flag + 16 internally):
//   0, 1   : AIC -> 2*AIV  QKV L0C->UB slice ready (ping-pong slot 0/1)
//   2, 3   : 2*AIV -> AIC  QKV UB slice consumed   (ping-pong slot 0/1)
//   8, 9   : 2*AIV -> AIC  Global barrier arrive   (epoch parity 0/1)
//   10, 11 : AIC -> 2*AIV  Global barrier release  (epoch parity 0/1)
// Inter-AIC flags (separate FFTS mode=0 namespace):
//   0, 1   : AIC <-> AIC   Global chip-wide sync   (epoch parity 0/1)
// =============================================================================

struct SyncFlags {
    static constexpr uint32_t AIC_QKV_READY_BASE  = 0u;   // 0, 1
    static constexpr uint32_t AIV_QKV_FREE_BASE   = 2u;   // 2, 3
    static constexpr uint32_t BARRIER_AIV_TO_AIC  = 8u;   // 8, 9
    static constexpr uint32_t BARRIER_AIC_TO_AIV  = 10u;  // 10, 11
    static constexpr int64_t  INTER_AIC_BARRIER   = 0;    // 0, 1
};

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void pipe_sync(uint32_t ev = 0u) {
    set_flag(SrcPipe, DstPipe, static_cast<event_t>(ev));
    wait_flag(SrcPipe, DstPipe, static_cast<event_t>(ev));
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void pipe_arrive(uint32_t ev = 0u) {
    set_flag(SrcPipe, DstPipe, static_cast<event_t>(ev));
}

template <pipe_t SrcPipe, pipe_t DstPipe>
__aicore__ inline void pipe_wait(uint32_t ev = 0u) {
    wait_flag(SrcPipe, DstPipe, static_cast<event_t>(ev));
}

// Intra-AI-Core: AIC signals BOTH paired AIVs (0 & 1)
template <pipe_t PIPE>
__aicore__ inline void aic_notify_2aiv(uint32_t flag_id) {
    AscendC::CrossCoreSetFlag<4, PIPE>(flag_id);
    AscendC::CrossCoreSetFlag<4, PIPE>(flag_id + 16u);
}

// Intra-AI-Core: AIC waits for BOTH paired AIVs (0 & 1)
template <pipe_t PIPE>
__aicore__ inline void aic_wait_2aiv(uint32_t flag_id) {
    AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id);
    AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id + 16u);
}

// Intra-AI-Core: Each AIV signals its paired AIC
template <pipe_t PIPE>
__aicore__ inline void aiv_notify_aic(uint32_t flag_id) {
    AscendC::CrossCoreSetFlag<4, PIPE>(flag_id);
}

// Intra-AI-Core: Each AIV waits for its paired AIC
template <pipe_t PIPE>
__aicore__ inline void aiv_wait_aic(uint32_t flag_id) {
    AscendC::CrossCoreWaitFlag<4, PIPE>(flag_id);
}

// Chip-wide Global Barrier across ALL AICs & ALL AIVs (modeled directly on CANN 9.3.0 a5 SyncAll.hpp).
// Both AIC and AIV MUST invoke this in lockstep with matching `epoch`.
// Guarantees all prior PIPE_MTE3 (AIV->GM) and PIPE_FIX (AIC->GM) writes are globally visible
// to all subsequent PIPE_MTE2 loads across every core.
__aicore__ inline void global_sync_all(uint32_t& epoch) {
    const uint32_t parity = epoch & 1u;
    epoch += 1u;
    pipe_barrier(PIPE_ALL);
    if ASC_IS_AIC {
        aic_wait_2aiv<PIPE_S>(SyncFlags::BARRIER_AIV_TO_AIC + parity);
        asc_sync_inter_arrive(PIPE_FIX, SyncFlags::INTER_AIC_BARRIER + static_cast<int64_t>(parity));
        asc_sync_inter_wait(PIPE_S, SyncFlags::INTER_AIC_BARRIER + static_cast<int64_t>(parity));
        aic_notify_2aiv<PIPE_S>(SyncFlags::BARRIER_AIC_TO_AIV + parity);
    } else {
        aiv_notify_aic<PIPE_MTE3>(SyncFlags::BARRIER_AIV_TO_AIC + parity);
        aiv_wait_aic<PIPE_S>(SyncFlags::BARRIER_AIC_TO_AIV + parity);
    }
}

// Lightweight AIV-only publish to ALL AICs (used for Head-Panel / Wave O_proj overlap!):
// AIVs flush MTE3 and arrive at AIC, AICs sync across all AICs so every AIC sees ALL AIVs' writes,
// and AIVs do NOT block waiting for AIC — they IMMEDIATELY continue into Wave 1!
// Notice: AIV notifies AIC on `BARRIER_AIV_TO_AIC + parity`; AIC waits both AIVs + inter-AIC sync.
__aicore__ inline void aiv_publish_to_all_aic(uint32_t& epoch) {
    const uint32_t parity = epoch & 1u;
    epoch += 1u;
    if ASC_IS_AIC {
        aic_wait_2aiv<PIPE_S>(SyncFlags::BARRIER_AIV_TO_AIC + parity);
        asc_sync_inter_arrive(PIPE_FIX, SyncFlags::INTER_AIC_BARRIER + static_cast<int64_t>(parity));
        asc_sync_inter_wait(PIPE_S, SyncFlags::INTER_AIC_BARRIER + static_cast<int64_t>(parity));
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    } else {
        pipe_barrier(PIPE_MTE3);
        aiv_notify_aic<PIPE_MTE3>(SyncFlags::BARRIER_AIV_TO_AIC + parity);
    }
}

// Fast AIC-only inter-AIC barrier (ZERO AIV involvement! Uses disjoint FFTS flag_id >= 2).
// Guarantees all AIC PIPE_FIX writes (e.g. parallel Fa/Ga -> ws_fa_tmp/ws_ga_tmp) are visible to all AICs.
__aicore__ inline void aic_sync_all(int64_t flag_id = 2) {
    pipe_barrier(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_FIX, flag_id);
    asc_sync_inter_wait(PIPE_S, flag_id);
}

// =============================================================================
// 1-Way Decoupled Producer-Consumer Synchronization for Head-Panel Streaming
// Disjoint flag namespaces (ZERO aliasing with global_sync_all / Coop QKV):
//   AIC -> 2*AIV panel ready (slot in 0..5):
//     intra fid      : 12, 13, 14, 15, 4, 5  (never touches 0..3, 8..11)
//     inter-AIC id   : 4, 5, 6, 7, 8, 9      (never touches 0, 1, 2)
//   2*AIV -> AIC O_proj chunk ready (c_idx in 0..3):
//     intra aiv_fid  : 0, 1, 2, 3            (100% unused in Head-Panel Streaming!)
//     inter-AIC id   : 10, 11, 12, 13        (disjoint from 0..9)
// =============================================================================
__aicore__ inline uint32_t pc_panel_intra_fid(uint32_t slot) {
    return (slot < 4u) ? (12u + slot) : (4u + (slot - 4u));
}

__aicore__ inline int64_t pc_panel_inter_id(uint32_t slot) {
    return (slot < 6u) ? (4 + static_cast<int64_t>(slot)) : (2 + static_cast<int64_t>(slot - 6u));
}

__aicore__ inline void aic_publish_panel_to_aiv(uint32_t slot, bool fast_pub = false) {
    const uint32_t fid = pc_panel_intra_fid(slot);
    const int64_t inter_id = pc_panel_inter_id(slot);
    if (!fast_pub) {
        pipe_barrier(PIPE_ALL);
    }
    asc_sync_inter_arrive(PIPE_FIX, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    aic_notify_2aiv<PIPE_S>(fid);
}

__aicore__ inline void aiv_wait_panel_from_aic(uint32_t slot, bool tight_sync = false) {
    const uint32_t fid = pc_panel_intra_fid(slot);
    aiv_wait_aic<PIPE_S>(fid);
    if (tight_sync) {
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void aiv_notify_oproj_chunk_to_aic(uint32_t c_idx) {
    pipe_barrier(PIPE_MTE3);
    aiv_notify_aic<PIPE_MTE3>(c_idx);
}

__aicore__ inline void aic_wait_oproj_chunk_from_aiv(uint32_t c_idx, bool tight_sync = false) {
    const int64_t inter_id = 10 + static_cast<int64_t>(c_idx);
    aic_wait_2aiv<PIPE_S>(c_idx);
    asc_sync_inter_arrive(PIPE_FIX, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    if (tight_sync) {
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

// Wave-3 Bidirectional-Disjoint Intra-Core Panel Flags (AIC->2AIV {7, 9..15}, disjoint from 2AIV->AIC {0..6, 8}!)
__aicore__ inline uint32_t w3_panel_intra_fid(uint32_t slot) {
    if (slot < 4u) return 12u + slot;
    if (slot == 4u) return 9u;
    if (slot == 5u) return 10u;
    if (slot == 6u) return 11u;
    return 7u;
}

__aicore__ inline void w3_wait_panel_from_aic(uint32_t slot, bool tight_sync = false) {
    const uint32_t fid = w3_panel_intra_fid(slot);
    aiv_wait_aic<PIPE_S>(fid);
    if (tight_sync) {
        pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

// Zero-Barrier AIC Streaming (ZBAIC — shifts ALL inter-core FFTS barriers off AIC onto AIV!):
//   - AIC executes ZERO asc_sync_inter barriers across QKV panels and O_proj chunks!
__aicore__ inline void aic_publish_panel_zbaic(uint32_t slot) {
    const uint32_t fid = pc_panel_intra_fid(slot);
    aic_notify_2aiv<PIPE_FIX>(fid);
}

__aicore__ inline void aiv_wait_panel_zbaic(uint32_t slot) {
    const uint32_t fid = pc_panel_intra_fid(slot);
    const int64_t inter_id = pc_panel_inter_id(slot);
    aiv_wait_aic<PIPE_S>(fid);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

__aicore__ inline void aiv_wait_panel_zbaic_fast(uint32_t slot) {
    const uint32_t fid = pc_panel_intra_fid(slot);
    const int64_t inter_id = pc_panel_inter_id(slot);
    aiv_wait_aic<PIPE_S>(fid);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
    asc_sync_inter_arrive(PIPE_MTE2, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

__aicore__ inline void aiv_notify_oproj_chunk_zbaic(uint32_t c_idx) {
    const int64_t inter_id = 10 + static_cast<int64_t>(c_idx);
    pipe_barrier(PIPE_MTE3);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    aiv_notify_aic<PIPE_MTE3>(c_idx);
}

__aicore__ inline void aic_wait_oproj_chunk_zbaic(uint32_t c_idx) {
    aic_wait_2aiv<PIPE_S>(c_idx);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

// M8-V6 Zero-Barrier 4-Slot CubeH0 Sync (100% disjoint from panel_zbaic 4..7/12..15 & oproj_zbaic 10..12/0..2!)
//   m7_ch0_kq(s in 0..2): 2AIV->AIC intra 3,4,5 | inter-AIV 9,1,2
//   m7_ch0_uw(s in 0..2): AIC->2AIV intra 4,5,6 | inter-AIV 13,14,15
__aicore__ inline void aiv_notify_m7_ch0_kq(uint32_t s) {
    const uint32_t fid = 3u + s;
    const int64_t inter_id = (s == 0u) ? 9 : static_cast<int64_t>(s);
    pipe_barrier(PIPE_MTE3);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    aiv_notify_aic<PIPE_MTE3>(fid);
}

__aicore__ inline void aic_wait_m7_ch0_kq(uint32_t s) {
    aic_wait_2aiv<PIPE_S>(3u + s);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

__aicore__ inline void aic_publish_m7_ch0_uw(uint32_t s) {
    aic_notify_2aiv<PIPE_FIX>(4u + s);
}

__aicore__ inline void aiv_wait_m7_ch0_uw(uint32_t s) {
    const int64_t inter_id = (s < 3u) ? (13 + static_cast<int64_t>(s)) : 8;
    aiv_wait_aic<PIPE_S>(4u + s);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

// =============================================================================
// TP8 (N=12) Multi-Group Zero-Barrier AIC (ZBAIC) Async Pipeline Primitives
//   AIC runs ZERO asc_sync_inter barriers across ALL groups!
// =============================================================================
__aicore__ inline void n12_aic_pub_to_aiv(uint32_t fid) {
    aic_notify_2aiv<PIPE_FIX>(fid);
}

__aicore__ inline void n12_aiv_wait_from_aic(uint32_t fid, int64_t inter_id) {
    aiv_wait_aic<PIPE_S>(fid);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

__aicore__ inline void n12_aiv_pub_to_aic(uint32_t fid, int64_t inter_id) {
    pipe_barrier(PIPE_ALL);
    asc_sync_inter_arrive(PIPE_MTE3, inter_id);
    asc_sync_inter_wait(PIPE_S, inter_id);
    pipe_sync<PIPE_S, PIPE_MTE3>(7u);
    aiv_notify_aic<PIPE_MTE3>(fid);
}

__aicore__ inline void n12_aic_wait_from_aiv(uint32_t fid) {
    aic_wait_2aiv<PIPE_S>(fid);
    pipe_sync<PIPE_S, PIPE_MTE2>(0u);
}

template <uint32_t LINES = 8u>
__aicore__ inline void icache_preload() {
    int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFFll;
    asc_icache_preload(reinterpret_cast<void*>(pc), LINES);
}

// Targeted PC-relative L1I/L2 instruction preload (v6.6-RC10: exact-fit 2KB-unit sizing
// issued in AIV idle/barrier windows to eliminate cold-L2 & L1I fetch storms without bus bloat).
template <uint32_t LINES = 8u, typename Fn>
__aicore__ inline void icache_preload_fn(Fn fn) {
    const uint64_t addr = reinterpret_cast<uint64_t>(fn) & 0xFFFFFFFFFFFFull;
    asc_icache_preload(reinterpret_cast<const void*>(addr), static_cast<int64_t>(LINES));
}

__aicore__ inline void gm_dcache_invalidate() {
    asc_sync();
    asc_dcci_entire_out();
    asc_sync();
}

// Note: 64B line-level Zero-DCCI guard `gm_dcache_invalidate_range` is canonically
// defined in mega_kda_hw_guards.h (G5).

template <typename T>
__aicore__ inline __gm__ T* to_gm_ptr(__gm__ const void* p) {
    return reinterpret_cast<__gm__ T*>(const_cast<__gm__ void*>(p));
}

template <typename T>
__aicore__ inline __gm__ T* to_gm_ptr(__gm__ void* p) {
    return reinterpret_cast<__gm__ T*>(p);
}

}  // namespace megakda
